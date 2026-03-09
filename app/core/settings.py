from __future__ import annotations

import os
from typing import List

import torch

try:
    from pydantic_settings import BaseSettings, SettingsConfigDict
except Exception:
    BaseSettings = object  # type: ignore[misc,assignment]
    SettingsConfigDict = dict  # type: ignore[misc,assignment]


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def _env_csv(name: str, default: List[str]) -> List[str]:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return list(default)
    return [p.strip().lower() for p in raw.split(",") if p.strip()]


class Settings(BaseSettings):  # type: ignore[misc]
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")  # type: ignore[assignment]

    PROJECT_NAME: str = os.getenv("PROJECT_NAME", "QiGen")
    VERSION: str = os.getenv("VERSION", "1.0.0")
    API_V1_STR: str = os.getenv("API_V1_STR", "/v1")

    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = _env_int("PORT", 8000)

    DEFAULT_BACKEND: str = os.getenv("DEFAULT_BACKEND", os.getenv("ACTIVE_MODEL", "flux2")).strip().lower()
    ENABLED_BACKENDS: List[str] = _env_csv("ENABLED_BACKENDS", ["flux2", "qwen"])
    ALLOW_REQUEST_MODEL: bool = _env_bool("ALLOW_REQUEST_MODEL", True)
    PRELOAD_DEFAULT_BACKEND: bool = _env_bool("PRELOAD_DEFAULT_BACKEND", False)

    MAX_CONCURRENCY: int = _env_int("MAX_CONCURRENCY", 1)
    SIZE_ALIGN_TO: int = _env_int("SIZE_ALIGN_TO", 64)

    COMPUTE_DTYPE: torch.dtype = torch.bfloat16
    PARAM_DTYPE: torch.dtype = torch.float8_e4m3fn

    QWEN_IMAGE_DIR: str = os.getenv("QWEN_IMAGE_DIR", os.getenv("MODEL_DIR", "")).strip()

    FLUX2_REPO_ID: str = os.getenv("FLUX2_REPO_ID", "").strip()
    FLUX2_DEVICE: str = os.getenv("FLUX2_DEVICE", "cuda:0").strip()
    FLUX2_DTYPE: torch.dtype = torch.bfloat16
    FLUX2_LOCAL_FILES_ONLY: bool = _env_bool("FLUX2_LOCAL_FILES_ONLY", True)
    FLUX2_REMOTE_TEXT_ENCODER_ENABLED: bool = _env_bool("FLUX2_REMOTE_TEXT_ENCODER_ENABLED", False)
    FLUX2_REMOTE_TEXT_ENCODER_URL: str = os.getenv(
        "FLUX2_REMOTE_TEXT_ENCODER_URL",
        "https://remote-text-encoder-flux-2.huggingface.co/predict",
    ).strip()
    FLUX2_REMOTE_TIMEOUT_S: int = _env_int("FLUX2_REMOTE_TIMEOUT_S", 60)


def validate_settings(settings: Settings) -> None:
    enabled = [b.lower().strip() for b in settings.ENABLED_BACKENDS if b.strip()]
    if settings.DEFAULT_BACKEND not in enabled:
        raise RuntimeError(
            f"DEFAULT_BACKEND '{settings.DEFAULT_BACKEND}' must be included in ENABLED_BACKENDS={enabled}"
        )

    if settings.DEFAULT_BACKEND == "qwen":
        if not settings.QWEN_IMAGE_DIR:
            raise RuntimeError("QWEN_IMAGE_DIR must be set when DEFAULT_BACKEND=qwen")
        if not os.path.exists(settings.QWEN_IMAGE_DIR):
            raise RuntimeError(f"QWEN_IMAGE_DIR path not found: {settings.QWEN_IMAGE_DIR}")

    if settings.DEFAULT_BACKEND == "flux2":
        if not settings.FLUX2_REPO_ID:
            raise RuntimeError("FLUX2_REPO_ID must be set when DEFAULT_BACKEND=flux2")
        if not os.path.exists(settings.FLUX2_REPO_ID):
            raise RuntimeError(f"FLUX2_REPO_ID path not found: {settings.FLUX2_REPO_ID}")


settings = Settings()
