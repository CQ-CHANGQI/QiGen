import uvicorn
from fastapi import FastAPI
from contextlib import asynccontextmanager
from app.api.routes import router as api_router
from app.core.backend_manager import BackendManager, BackendManagerConfig
from app.core.backend_registry import build_registry
from app.core.logging import setup_logging, logger
from app.core.settings import settings, validate_settings

@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    logger.info(f"Starting {settings.PROJECT_NAME} v{settings.VERSION}")
    validate_settings(settings)

    registry = build_registry(settings)
    manager = BackendManager(
        registry,
        BackendManagerConfig(
            default_backend=settings.DEFAULT_BACKEND,
            enabled_backends=settings.ENABLED_BACKENDS,
            allow_request_model=settings.ALLOW_REQUEST_MODEL,
            preload_default_backend=settings.PRELOAD_DEFAULT_BACKEND,
        ),
    )
    app.state.backend_manager = manager

    try:
        await manager.preload()
    except Exception as e:
        logger.error(f"Failed to preload backend '{settings.DEFAULT_BACKEND}': {e}")

    yield
    
    logger.info("Shutting down...")

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    lifespan=lifespan
)

# Include API routes
app.include_router(api_router, prefix=settings.API_V1_STR)
# Also include at root for easier access/compatibility if needed
app.include_router(api_router)

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=False  # Set to True for development
    )
