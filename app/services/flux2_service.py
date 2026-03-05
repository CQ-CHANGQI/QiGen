import asyncio
from typing import Any, List, Optional, Tuple, Dict
import os
import torch
from app.core.config import settings
from app.core.logging import logger


class Flux2Service:
    _instance: Optional["Flux2Service"] = None
    _pipe: Optional[Any] = None
    _semaphore: asyncio.Semaphore = asyncio.Semaphore(settings.MAX_CONCURRENCY)

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(Flux2Service, cls).__new__(cls)
        return cls._instance

    def __init__(self):
        if not hasattr(self, "initialized"):
            self.initialized = True
            self._warned_negative_prompt = False
            self.size_map = {
                "1024x1024": (1024, 1024),
                "512x512": (512, 512),
                "768x768": (768, 768),
                "1024x768": (1024, 768),
                "768x1024": (768, 1024),
            }

    def _parse_size(self, size: str) -> Tuple[int, int]:
        if size in self.size_map:
            return self.size_map[size]
        try:
            sep = "x" if "x" in size else "*"
            if sep not in size:
                logger.warning(f"Invalid size format '{size}', using default 1024x1024")
                return 1024, 1024
            w_str, h_str = size.split(sep)
            w, h = int(w_str), int(h_str)
            aligned_w = max(64, int(round(w / 64.0)) * 64)
            aligned_h = max(64, int(round(h / 64.0)) * 64)
            if aligned_w != w or aligned_h != h:
                logger.info(
                    f"Aligned requested size {w}x{h} to {aligned_w}x{aligned_h} (multiple of 64)"
                )
            return aligned_w, aligned_h
        except Exception as e:
            logger.warning(f"Failed to parse size '{size}': {e}. Using default 1024x1024.")
            return 1024, 1024

    def _must_exist(self, path: str):
        if not os.path.exists(path):
            raise RuntimeError(f"Path not found: {path}")

    async def load_model(self):
        if self._pipe is not None:
            return
        logger.info(f"Loading FLUX.2 pipeline from {settings.FLUX2_REPO_ID}")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available for FLUX.2.")

        try:
            from transformers import Mistral3ForConditionalGeneration
        except Exception as e:
            raise RuntimeError(f"Failed to import transformers components for FLUX.2: {e}") from e

        try:
            from diffusers import Flux2Pipeline, AutoModel
        except Exception as e:
            raise RuntimeError(
                "Failed to import diffusers Flux2Pipeline/AutoModel. "
                "Please install a diffusers version that provides Flux2Pipeline."
            ) from e

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        repo_id = settings.FLUX2_REPO_ID
        torch_dtype = settings.FLUX2_DTYPE
        local_files_only = settings.FLUX2_LOCAL_FILES_ONLY

        self._must_exist(repo_id)
        self._must_exist(os.path.join(repo_id, "text_encoder"))
        self._must_exist(os.path.join(repo_id, "transformer"))
        self._must_exist(os.path.join(repo_id, "vae"))
        self._must_exist(os.path.join(repo_id, "tokenizer"))
        self._must_exist(os.path.join(repo_id, "model_index.json"))

        logger.info("Preparing text encoder (bnb-4bit) and transformer on CPU")
        text_encoder = Mistral3ForConditionalGeneration.from_pretrained(
            repo_id,
            subfolder="text_encoder",
            torch_dtype=torch_dtype,
            device_map="cpu",
            local_files_only=local_files_only,
        )
        dit = AutoModel.from_pretrained(
            repo_id,
            subfolder="transformer",
            torch_dtype=torch_dtype,
            device_map="cpu",
            local_files_only=local_files_only,
        )

        logger.info("Building Flux2Pipeline and enabling CPU offload")
        pipe = Flux2Pipeline.from_pretrained(
            repo_id,
            text_encoder=text_encoder,
            transformer=dit,
            torch_dtype=torch_dtype,
            local_files_only=local_files_only,
        )
        pipe.enable_model_cpu_offload()

        self._pipe = pipe
        free_b, total_b = torch.cuda.mem_get_info()
        logger.info(
            f"FLUX.2 loaded. CUDA free: {free_b/1024**3:.2f} GB / total: {total_b/1024**3:.2f} GB"
        )

    async def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        seed: int = 0,
        num_inference_steps: int = 50,
        cfg_scale: float = 4.0,
        size: str = "1024x1024",
        n: int = 1,
    ) -> List:
        if self._pipe is None:
            await self.load_model()

        width, height = self._parse_size(size)
        results = []
        device = settings.FLUX2_DEVICE

        if negative_prompt and not self._warned_negative_prompt:
            logger.info("[FLUX.2] negative_prompt is not supported and will be ignored")
            self._warned_negative_prompt = True

        async with self._semaphore:
            for i in range(n):
                current_seed = seed + i if seed != -1 else torch.seed()
                logger.info(
                    f"[FLUX.2] Generating {i+1}/{n} seed={current_seed} size={width}x{height}"
                )
                generator = torch.Generator(device=device).manual_seed(current_seed)
                with torch.inference_mode():
                    output = self._pipe(
                        prompt=prompt,
                        num_inference_steps=num_inference_steps,
                        guidance_scale=cfg_scale,
                        generator=generator,
                        width=width,
                        height=height,
                    )
                    image = output.images[0]
                results.append(image)
        return results

    def get_cuda_info(self) -> Dict:
        if not torch.cuda.is_available():
            return {"cuda_available": False}
        free_b, total_b = torch.cuda.mem_get_info()
        return {
            "cuda_available": True,
            "free_gb": round(free_b / 1024**3, 2),
            "total_gb": round(total_b / 1024**3, 2),
        }


flux2_service = Flux2Service()
