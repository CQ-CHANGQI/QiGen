from __future__ import annotations

import asyncio
import os
from glob import glob
from typing import Any, Dict, List, Optional

import torch
from diffsynth.pipelines.qwen_image import ModelConfig, QwenImagePipeline

from app.backends.base import BackendCapabilities, GenerationParams
from app.core.logging import logger
from app.utils.size import parse_size


class QwenBackend:
    name = "qwen"
    capabilities = BackendCapabilities(supports_negative_prompt=True, supports_width_height=True, supports_url_response=False)

    def __init__(
        self,
        *,
        model_dir: str,
        max_concurrency: int,
        compute_dtype: torch.dtype,
        param_dtype: torch.dtype,
        align_to: int = 64,
    ):
        self._model_dir = model_dir
        self._compute_dtype = compute_dtype
        self._param_dtype = param_dtype
        self._align_to = align_to
        self._pipe: Optional[QwenImagePipeline] = None
        self._semaphore = asyncio.Semaphore(max_concurrency)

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
        model_dir = self._model_dir
        transformer_files = self._glob_first(
            [
                os.path.join(model_dir, "transformer", "diffusion_pytorch_model-*-of-*.safetensors"),
                os.path.join(model_dir, "transformer", "diffusion_pytorch_model*.safetensors"),
                os.path.join(model_dir, "transformer", "*.safetensors"),
            ]
        )
        text_encoder_files = self._glob_first(
            [
                os.path.join(model_dir, "text_encoder", "model-*-of-*.safetensors"),
                os.path.join(model_dir, "text_encoder", "model*.safetensors"),
                os.path.join(model_dir, "text_encoder", "*.safetensors"),
            ]
        )
        vae_files = self._glob_first(
            [
                os.path.join(model_dir, "vae", "diffusion_pytorch_model-*-of-*.safetensors"),
                os.path.join(model_dir, "vae", "diffusion_pytorch_model*.safetensors"),
                os.path.join(model_dir, "vae", "*.safetensors"),
            ]
        )
        tokenizer_dir = os.path.join(model_dir, "tokenizer")

        if not transformer_files:
            raise RuntimeError(f"No transformer weights found under {model_dir}/transformer/")
        if not text_encoder_files:
            raise RuntimeError(f"No text_encoder weights found under {model_dir}/text_encoder/")
        if not vae_files:
            raise RuntimeError(f"No vae weights found under {model_dir}/vae/")
        self._must_exist(tokenizer_dir)
        return transformer_files, text_encoder_files, vae_files, tokenizer_dir

    async def load(self) -> None:
        if self._pipe is not None:
            return

        logger.info(f"[qwen] Loading model from {self._model_dir}")
        self._must_exist(self._model_dir)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available.")

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        transformer_files, text_encoder_files, vae_files, tokenizer_dir = self._detect_local_weights()

        vram_config = {
            "offload_dtype": self._param_dtype,
            "offload_device": "cpu",
            "onload_dtype": self._param_dtype,
            "onload_device": "cuda",
            "preparing_dtype": self._param_dtype,
            "preparing_device": "cuda",
            "computation_dtype": self._compute_dtype,
            "computation_device": "cuda",
        }

        self._pipe = QwenImagePipeline.from_pretrained(
            torch_dtype=self._compute_dtype,
            device="cuda",
            model_configs=[
                ModelConfig(path=self._path_or_list(transformer_files), **vram_config),
                ModelConfig(path=self._path_or_list(text_encoder_files), **vram_config),
                ModelConfig(path=self._path_or_list(vae_files), **vram_config),
            ],
            tokenizer_config=ModelConfig(path=tokenizer_dir),
        )

        free_b, total_b = torch.cuda.mem_get_info()
        logger.info(f"[qwen] Loaded. CUDA free: {free_b/1024**3:.2f} GB / total: {total_b/1024**3:.2f} GB")

    async def generate(self, params: GenerationParams) -> List[Any]:
        await self.load()
        assert self._pipe is not None

        parsed = parse_size(params.size, presets=None, align_to=self._align_to)
        if parsed.aligned and parsed.original:
            ow, oh = parsed.original
            logger.info(f"[qwen] Aligned requested size {ow}x{oh} to {parsed.width}x{parsed.height} (multiple of {self._align_to})")

        results: List[Any] = []
        async with self._semaphore:
            for i in range(params.n):
                current_seed = params.seed + i if params.seed != -1 else torch.seed()
                logger.info(f"[qwen] Generating {i+1}/{params.n} seed={current_seed} size={parsed.width}x{parsed.height}")

                with torch.inference_mode():
                    try:
                        image = self._pipe(
                            params.prompt,
                            negative_prompt=params.negative_prompt,
                            seed=current_seed,
                            num_inference_steps=params.num_inference_steps,
                            cfg_scale=params.cfg_scale,
                            width=parsed.width,
                            height=parsed.height,
                        )
                    except TypeError as e:
                        logger.warning(f"[qwen] Pipeline args not supported: {e}. Falling back to minimal args.")
                        image = self._pipe(params.prompt, seed=current_seed, num_inference_steps=params.num_inference_steps)
                results.append(image)
        return results

    def health(self) -> Dict[str, Any]:
        if not torch.cuda.is_available():
            cuda_info: Dict[str, Any] = {"cuda_available": False}
        else:
            free_b, total_b = torch.cuda.mem_get_info()
            cuda_info = {"cuda_available": True, "free_gb": round(free_b / 1024**3, 2), "total_gb": round(total_b / 1024**3, 2)}
        return {
            "backend": self.name,
            "model_dir": self._model_dir,
            "compute_dtype": str(self._compute_dtype),
            "param_dtype": str(self._param_dtype),
            "cuda_info": cuda_info,
            "loaded": self._pipe is not None,
        }
