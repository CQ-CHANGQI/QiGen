from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol


@dataclass(frozen=True)
class BackendCapabilities:
    supports_negative_prompt: bool = True
    supports_width_height: bool = True
    supports_url_response: bool = False


@dataclass(frozen=True)
class GenerationParams:
    prompt: str
    negative_prompt: str
    seed: int
    num_inference_steps: int
    cfg_scale: float
    size: str
    n: int
    response_format: str
    requested_model: Optional[str] = None


class ImageBackend(Protocol):
    name: str
    capabilities: BackendCapabilities

    async def load(self) -> None: ...

    async def generate(self, params: GenerationParams) -> List[Any]: ...

    def health(self) -> Dict[str, Any]: ...
