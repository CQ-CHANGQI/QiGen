from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

from app.backends.base import ImageBackend


BackendFactory = Callable[[], ImageBackend]


class BackendRegistry:
    def __init__(self):
        self._factories: Dict[str, BackendFactory] = {}

    def register(self, name: str, factory: BackendFactory) -> None:
        key = name.lower().strip()
        self._factories[key] = factory

    def names(self) -> List[str]:
        return sorted(self._factories.keys())

    def has(self, name: str) -> bool:
        return name.lower().strip() in self._factories

    def create(self, name: str) -> ImageBackend:
        key = name.lower().strip()
        if key not in self._factories:
            raise KeyError(f"Backend not registered: {name}")
        return self._factories[key]()


@dataclass
class BackendManagerConfig:
    default_backend: str
    enabled_backends: List[str]
    allow_request_model: bool
    preload_default_backend: bool


class BackendManager:
    def __init__(self, registry: BackendRegistry, config: BackendManagerConfig):
        self._registry = registry
        self._config = config
        self._instances: Dict[str, ImageBackend] = {}
        self._load_locks: Dict[str, asyncio.Lock] = {}

    @property
    def config(self) -> BackendManagerConfig:
        return self._config

    def enabled_backends(self) -> List[str]:
        return list(self._config.enabled_backends)

    def default_backend(self) -> str:
        return self._config.default_backend

    def resolve_backend_name(self, requested: Optional[str]) -> str:
        requested_name = (requested or "").strip().lower()
        if not requested_name:
            return self._config.default_backend
        if not self._config.allow_request_model:
            return self._config.default_backend
        if requested_name not in self._config.enabled_backends:
            return self._config.default_backend
        return requested_name

    def _get_or_create(self, name: str) -> ImageBackend:
        key = name.lower().strip()
        if key in self._instances:
            return self._instances[key]
        backend = self._registry.create(key)
        self._instances[key] = backend
        return backend

    def peek_backend(self, name: str) -> ImageBackend:
        return self._get_or_create(name)

    async def get_backend(self, name: str) -> ImageBackend:
        backend = self._get_or_create(name)
        key = name.lower().strip()
        lock = self._load_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._load_locks[key] = lock
        async with lock:
            await backend.load()
        return backend

    async def preload(self) -> None:
        if not self._config.preload_default_backend:
            return
        await self.get_backend(self._config.default_backend)
