from pydantic import BaseModel, Field
from typing import List, Optional, Literal

class ImageGenerationRequest(BaseModel):
    prompt: str = Field(..., description="A text description of the desired image(s).")
    model: Optional[str] = Field(None, description="Optional backend selector; will be validated against server allowlist.")
    n: Optional[int] = Field(1, ge=1, le=10, description="The number of images to generate.")
    size: Optional[str] = Field("1024x1024", description="The size of the generated images.")
    response_format: Optional[Literal["url", "b64_json"]] = Field("b64_json", description="The format in which the generated images are returned.")
    
    # Extended parameters (compatible with original server)
    seed: Optional[int] = Field(0, description="Random seed for generation.")
    num_inference_steps: Optional[int] = Field(40, description="Number of denoising steps.")
    negative_prompt: Optional[str] = Field("", description="The prompt not to guide the image generation.")
    cfg_scale: Optional[float] = Field(1.0, description="Guidance scale for generation.")

class ImageData(BaseModel):
    url: Optional[str] = None
    b64_json: Optional[str] = None
    revised_prompt: Optional[str] = None

class ImageGenerationResponse(BaseModel):
    created: int
    data: List[ImageData]

class HealthResponse(BaseModel):
    status: str
    model: str
    cuda_info: dict
    config: dict
