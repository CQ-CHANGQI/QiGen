from __future__ import annotations

import torch

from app.backends.flux2_backend import Flux2Backend
from app.backends.qwen_backend import QwenBackend
from app.core.backend_manager import BackendRegistry
from app.core.settings import Settings


def build_registry(settings: Settings) -> BackendRegistry:
    registry = BackendRegistry()

    registry.register(
        "qwen",
        lambda: QwenBackend(
            model_dir=settings.QWEN_IMAGE_DIR,
            max_concurrency=settings.MAX_CONCURRENCY,
            compute_dtype=settings.COMPUTE_DTYPE,
            param_dtype=settings.PARAM_DTYPE,
            align_to=settings.SIZE_ALIGN_TO,
        ),
    )

    registry.register(
        "flux2",
        lambda: Flux2Backend(
            repo_id=settings.FLUX2_REPO_ID,
            device=settings.FLUX2_DEVICE,
            torch_dtype=settings.FLUX2_DTYPE,
            local_files_only=settings.FLUX2_LOCAL_FILES_ONLY,
            remote_text_encoder_enabled=settings.FLUX2_REMOTE_TEXT_ENCODER_ENABLED,
            remote_text_encoder_url=settings.FLUX2_REMOTE_TEXT_ENCODER_URL,
            remote_timeout_s=settings.FLUX2_REMOTE_TIMEOUT_S,
            max_concurrency=settings.MAX_CONCURRENCY,
            align_to=settings.SIZE_ALIGN_TO,
        ),
    )

    return registry
