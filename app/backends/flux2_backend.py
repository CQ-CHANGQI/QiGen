from __future__ import annotations

import asyncio
import os
from typing import Any, Dict, List, Optional

import torch

from app.backends.base import BackendCapabilities, GenerationParams
from app.core.logging import logger
from app.utils.size import parse_size


class Flux2Backend:
    name = "flux2"
    capabilities = BackendCapabilities(supports_negative_prompt=False, supports_width_height=True, supports_url_response=False)

    def __init__(
        self,
        *,
        repo_id: str,
        device: str,
        torch_dtype: torch.dtype,
        local_files_only: bool,
        max_concurrency: int,
        align_to: int = 64,
    ):
        self._repo_id = repo_id
        self._device = device
        self._torch_dtype = torch_dtype
        self._local_files_only = local_files_only
        self._align_to = align_to
        self._pipe: Optional[Any] = None
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._warned_negative_prompt = False

    def _must_exist(self, path: str):
        if not os.path.exists(path):
            raise RuntimeError(f"Path not found: {path}")

    async def load(self) -> None:
        if self._pipe is not None:
            return

        logger.info(f"[flux2] Loading pipeline from {self._repo_id}")
        self._must_exist(self._repo_id)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available for FLUX.")

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        try:
            from transformers import Mistral3ForConditionalGeneration
        except Exception as e:
            raise RuntimeError(f"Failed to import transformers components for FLUX: {e}") from e

        try:
            from diffusers import AutoModel
            try:
                from diffusers import Flux2Pipeline as FluxPipelineClass
            except Exception:
                from diffusers import FluxPipeline as FluxPipelineClass
        except Exception as e:
            raise RuntimeError("Failed to import diffusers Flux pipeline classes") from e

        self._must_exist(os.path.join(self._repo_id, "text_encoder"))
        self._must_exist(os.path.join(self._repo_id, "transformer"))
        self._must_exist(os.path.join(self._repo_id, "vae"))
        self._must_exist(os.path.join(self._repo_id, "tokenizer"))
        self._must_exist(os.path.join(self._repo_id, "model_index.json"))

        text_encoder = Mistral3ForConditionalGeneration.from_pretrained(
            self._repo_id,
            subfolder="text_encoder",
            torch_dtype=self._torch_dtype,
            device_map="cpu",
            local_files_only=self._local_files_only,
        )
        dit = AutoModel.from_pretrained(
            self._repo_id,
            subfolder="transformer",
            torch_dtype=self._torch_dtype,
            device_map="cpu",
            local_files_only=self._local_files_only,
        )

        pipe = FluxPipelineClass.from_pretrained(
            self._repo_id,
            text_encoder=text_encoder,
            transformer=dit,
            torch_dtype=self._torch_dtype,
            local_files_only=self._local_files_only,
        )

        if hasattr(pipe, "enable_model_cpu_offload"):
            pipe.enable_model_cpu_offload()

        self._pipe = pipe
        free_b, total_b = torch.cuda.mem_get_info()
        logger.info(f"[flux2] Loaded. CUDA free: {free_b/1024**3:.2f} GB / total: {total_b/1024**3:.2f} GB")

    async def generate(self, params: GenerationParams) -> List[Any]:
        await self.load()
        assert self._pipe is not None

        parsed = parse_size(params.size, presets=None, align_to=self._align_to)
        if parsed.aligned and parsed.original:
            ow, oh = parsed.original
            logger.info(
                f"[flux2] Aligned requested size {ow}x{oh} to {parsed.width}x{parsed.height} (multiple of {self._align_to})"
            )

        if params.negative_prompt and not self._warned_negative_prompt:
            logger.info("[flux2] negative_prompt is not supported and will be ignored")
            self._warned_negative_prompt = True

        results: List[Any] = []
        async with self._semaphore:
            for i in range(params.n):
                current_seed = params.seed + i if params.seed != -1 else torch.seed()
                logger.info(f"[flux2] Generating {i+1}/{params.n} seed={current_seed} size={parsed.width}x{parsed.height}")
                generator = torch.Generator(device=self._device).manual_seed(current_seed)
                with torch.inference_mode():
                    output = self._pipe(
                        prompt=params.prompt,
                        num_inference_steps=params.num_inference_steps,
                        guidance_scale=params.cfg_scale,
                        generator=generator,
                        width=parsed.width,
                        height=parsed.height,
                    )
                image = getattr(output, "images", [output])[0]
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
            "repo_id": self._repo_id,
            "device": self._device,
            "dtype": str(self._torch_dtype),
            "local_files_only": self._local_files_only,
            "cuda_info": cuda_info,
            "loaded": self._pipe is not None,
        }
