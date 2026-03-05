import os
import asyncio
import torch
from glob import glob
from typing import List, Optional, Tuple, Dict
from diffsynth.pipelines.qwen_image import QwenImagePipeline, ModelConfig
from app.core.config import settings
from app.core.logging import logger

class ModelService:
    _instance: Optional['ModelService'] = None
    _pipe: Optional[QwenImagePipeline] = None
    _semaphore: asyncio.Semaphore = asyncio.Semaphore(settings.MAX_CONCURRENCY)

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ModelService, cls).__new__(cls)
        return cls._instance

    def __init__(self):
        # Initialize only once
        if not hasattr(self, 'initialized'):
            self.initialized = True
            self.size_map = {
                "1024x1024": (1024, 1024),
                "512x512": (512, 512),
                "768x768": (768, 768),
                "1024x768": (1024, 768),
                "768x1024": (768, 1024),
            }

    def _parse_size(self, size: str) -> Tuple[int, int]:
        """
        Parse size string and align to multiples of 64.
        """
        if size in self.size_map:
            return self.size_map[size]
        
        try:
            # Handle "1920x1080" or "1920*1080"
            sep = 'x' if 'x' in size else '*'
            if sep not in size:
                logger.warning(f"Invalid size format '{size}', using default 1024x1024")
                return 1024, 1024
                
            w_str, h_str = size.split(sep)
            w, h = int(w_str), int(h_str)
            
            # Align to nearest multiple of 64 as requested
            # 1080 -> 1088 (1080/64 = 16.875 -> 17 * 64 = 1088)
            aligned_w = max(64, int(round(w / 64.0)) * 64)
            aligned_h = max(64, int(round(h / 64.0)) * 64)
            
            if aligned_w != w or aligned_h != h:
                logger.info(f"Aligned requested size {w}x{h} to {aligned_w}x{aligned_h} (multiple of 64)")
                
            return aligned_w, aligned_h
        except Exception as e:
            logger.warning(f"Failed to parse size '{size}': {e}. Using default 1024x1024.")
            return 1024, 1024

    def _must_exist(self, path: str):
        if not os.path.exists(path):
            raise RuntimeError(f"Path not found: {path}")

    def _glob_first(self, patterns: List[str]) -> List[str]:
        for p in patterns:
            hits = glob(p)
            if hits:
                return sorted(hits)
        return []

    def _path_or_list(self, files: List[str]):
        return files if len(files) > 1 else files[0]

    def _detect_local_weights(self):
        model_dir = settings.MODEL_DIR
        transformer_files = self._glob_first([
            os.path.join(model_dir, "transformer", "diffusion_pytorch_model-*-of-*.safetensors"),
            os.path.join(model_dir, "transformer", "diffusion_pytorch_model*.safetensors"),
            os.path.join(model_dir, "transformer", "*.safetensors"),
        ])
        text_encoder_files = self._glob_first([
            os.path.join(model_dir, "text_encoder", "model-*-of-*.safetensors"),
            os.path.join(model_dir, "text_encoder", "model*.safetensors"),
            os.path.join(model_dir, "text_encoder", "*.safetensors"),
        ])
        vae_files = self._glob_first([
            os.path.join(model_dir, "vae", "diffusion_pytorch_model-*-of-*.safetensors"),
            os.path.join(model_dir, "vae", "diffusion_pytorch_model*.safetensors"),
            os.path.join(model_dir, "vae", "*.safetensors"),
        ])
        tokenizer_dir = os.path.join(model_dir, "tokenizer")

        if not transformer_files:
            raise RuntimeError(f"No transformer weights found under {model_dir}/transformer/")
        if not text_encoder_files:
            raise RuntimeError(f"No text_encoder weights found under {model_dir}/text_encoder/")
        if not vae_files:
            raise RuntimeError(f"No vae weights found under {model_dir}/vae/")
        self._must_exist(tokenizer_dir)
        return transformer_files, text_encoder_files, vae_files, tokenizer_dir

    async def load_model(self):
        if self._pipe is not None:
            return

        logger.info(f"Loading model from {settings.MODEL_DIR}")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available.")

        # Optimization settings
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        transformer_files, text_encoder_files, vae_files, tokenizer_dir = self._detect_local_weights()

        # FP8 + CPU Offload Configuration
        vram_config = {
            "offload_dtype": settings.PARAM_DTYPE,
            "offload_device": "cpu",
            "onload_dtype": settings.PARAM_DTYPE,
            "onload_device": "cuda",
            "preparing_dtype": settings.PARAM_DTYPE,
            "preparing_device": "cuda",
            "computation_dtype": settings.COMPUTE_DTYPE,
            "computation_device": "cuda",
        }

        logger.info(f"FP8 params + CPU offload + BF16 compute enabled")
        
        self._pipe = QwenImagePipeline.from_pretrained(
            torch_dtype=settings.COMPUTE_DTYPE,
            device="cuda",
            model_configs=[
                ModelConfig(path=self._path_or_list(transformer_files), **vram_config),
                ModelConfig(path=self._path_or_list(text_encoder_files), **vram_config),
                ModelConfig(path=self._path_or_list(vae_files), **vram_config),
            ],
            tokenizer_config=ModelConfig(path=tokenizer_dir),
        )

        free_b, total_b = torch.cuda.mem_get_info()
        logger.info(f"Model loaded. CUDA free: {free_b/1024**3:.2f} GB / total: {total_b/1024**3:.2f} GB")

    async def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        seed: int = 0,
        num_inference_steps: int = 40,
        cfg_scale: float = 1.0,
        size: str = "1024x1024",
        n: int = 1
    ) -> List[any]:
        if self._pipe is None:
            await self.load_model()

        width, height = self._parse_size(size)
        
        results = []
        async with self._semaphore:
            for i in range(n):
                current_seed = seed + i if seed != -1 else torch.seed()
                logger.info(f"Generating image {i+1}/{n} with seed {current_seed} and size {width}x{height}")
                
                with torch.inference_mode():
                    try:
                        # Pass explicit width and height to the pipeline
                        image = self._pipe(
                            prompt,
                            negative_prompt=negative_prompt,
                            seed=current_seed,
                            num_inference_steps=num_inference_steps,
                            cfg_scale=cfg_scale,
                            width=width,
                            height=height,
                        )
                    except TypeError as e:
                        logger.warning(f"Error calling pipeline with full args: {e}. Falling back to minimal args.")
                        image = self._pipe(prompt, seed=current_seed, num_inference_steps=num_inference_steps)
                
                results.append(image)
        
        return results

    def get_cuda_info(self) -> Dict:
        if not torch.cuda.is_available():
            return {"cuda_available": False}
        free_b, total_b = torch.cuda.mem_get_info()
        return {
            "cuda_available": True,
            "free_gb": round(free_b / 1024**3, 2),
            "total_gb": round(total_b / 1024**3, 2)
        }

model_service = ModelService()
