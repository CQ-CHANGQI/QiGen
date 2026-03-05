import time
from fastapi import APIRouter, Depends, HTTPException, Request
from app.backends.base import GenerationParams
from app.schemas.image import ImageGenerationRequest, ImageGenerationResponse, ImageData, HealthResponse
from app.core.backend_manager import BackendManager
from app.utils.image import image_to_base64
from app.core.settings import settings
from app.core.logging import logger

router = APIRouter()


def get_backend_manager(request: Request) -> BackendManager:
    return request.app.state.backend_manager


@router.get("/health", response_model=HealthResponse)
async def health(manager: BackendManager = Depends(get_backend_manager)):
    backend_name = manager.default_backend()
    backend = manager.peek_backend(backend_name)
    info = backend.health()
    model_name = info.get("backend", backend_name)
    cuda_info = info.get("cuda_info", {})
    config = {
        "default_backend": settings.DEFAULT_BACKEND,
        "enabled_backends": settings.ENABLED_BACKENDS,
        "allow_request_model": settings.ALLOW_REQUEST_MODEL,
        "preload_default_backend": settings.PRELOAD_DEFAULT_BACKEND,
        "max_concurrency": settings.MAX_CONCURRENCY,
        "backend": info,
    }
    return HealthResponse(
        status="ok",
        model=model_name,
        cuda_info=cuda_info,
        config=config,
    )

@router.post("/images/generations", response_model=ImageGenerationResponse)
async def generate_image(request: ImageGenerationRequest, manager: BackendManager = Depends(get_backend_manager)):
    try:
        backend_name = manager.resolve_backend_name(request.model)
        if request.model and backend_name != request.model.strip().lower():
            logger.info(f"Ignoring request.model='{request.model}', using '{backend_name}'")

        backend = await manager.get_backend(backend_name)
        images = await backend.generate(
            GenerationParams(
                prompt=request.prompt,
                negative_prompt=request.negative_prompt or "",
                seed=request.seed or 0,
                num_inference_steps=request.num_inference_steps or 40,
                cfg_scale=request.cfg_scale or 1.0,
                size=request.size or "1024x1024",
                n=request.n or 1,
                response_format=request.response_format or "b64_json",
                requested_model=request.model,
            )
        )
        
        data = []
        for img in images:
            if request.response_format == "b64_json":
                b64_data = image_to_base64(img)
                data.append(ImageData(b64_json=b64_data))
            else:
                b64_data = image_to_base64(img)
                data.append(ImageData(b64_json=b64_data, revised_prompt="URL response format not implemented; returning base64 instead."))
        
        return ImageGenerationResponse(
            created=int(time.time()),
            data=data
        )
        
    except Exception as e:
        logger.error(f"Error generating image: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Backward compatibility route
@router.post("/txt2img")
async def txt2img_legacy(request: ImageGenerationRequest, manager: BackendManager = Depends(get_backend_manager)):
    return await generate_image(request, manager)
