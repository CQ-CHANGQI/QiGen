from __future__ import annotations

import os
from typing import Any

from app.core.settings import Settings as Settings
from app.core.settings import settings as _settings


class _LegacySettingsProxy:
    def __getattr__(self, name: str) -> Any:
        if name == "ACTIVE_MODEL":
            return _settings.DEFAULT_BACKEND
        if name == "MODEL_DIR":
            return _settings.QWEN_IMAGE_DIR
        return getattr(_settings, name)


settings = _LegacySettingsProxy()


def validate_settings(settings_obj: Any) -> None:
    active = getattr(settings_obj, "ACTIVE_MODEL", "")
    if active == "qwen":
        model_dir = getattr(settings_obj, "MODEL_DIR", "")
        if not model_dir:
            raise RuntimeError("Missing required env var: QWEN_IMAGE_DIR")
        if not os.path.exists(model_dir):
            raise RuntimeError(f"Path not found: {model_dir}")
        return
    if active in ("flux2", "flux"):
        repo_id = getattr(settings_obj, "FLUX2_REPO_ID", "")
        if not repo_id:
            raise RuntimeError("Missing required env var: FLUX2_REPO_ID")
        if not os.path.exists(repo_id):
            raise RuntimeError(f"Path not found: {repo_id}")
        return
    raise RuntimeError(f"Unknown ACTIVE_MODEL '{active}', expected 'flux2' or 'qwen'")
