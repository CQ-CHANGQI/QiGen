import unittest

from app.core.backend_manager import BackendManager, BackendManagerConfig, BackendRegistry


class DummyBackend:
    name = "dummy"

    async def load(self) -> None:
        return None

    async def generate(self, params):
        return []

    def health(self):
        return {"backend": self.name, "cuda_info": {"cuda_available": False}, "loaded": True}


class TestBackendManagerSelection(unittest.TestCase):
    def test_resolve_default_when_no_request(self):
        reg = BackendRegistry()
        reg.register("qwen", lambda: DummyBackend())
        mgr = BackendManager(
            reg,
            BackendManagerConfig(
                default_backend="qwen",
                enabled_backends=["qwen"],
                allow_request_model=True,
                preload_default_backend=False,
            ),
        )
        self.assertEqual(mgr.resolve_backend_name(None), "qwen")
        self.assertEqual(mgr.resolve_backend_name(""), "qwen")

    def test_resolve_default_when_not_allowed(self):
        reg = BackendRegistry()
        reg.register("qwen", lambda: DummyBackend())
        reg.register("flux2", lambda: DummyBackend())
        mgr = BackendManager(
            reg,
            BackendManagerConfig(
                default_backend="qwen",
                enabled_backends=["qwen", "flux2"],
                allow_request_model=False,
                preload_default_backend=False,
            ),
        )
        self.assertEqual(mgr.resolve_backend_name("flux2"), "qwen")

    def test_resolve_default_when_not_enabled(self):
        reg = BackendRegistry()
        reg.register("qwen", lambda: DummyBackend())
        reg.register("flux2", lambda: DummyBackend())
        mgr = BackendManager(
            reg,
            BackendManagerConfig(
                default_backend="qwen",
                enabled_backends=["qwen"],
                allow_request_model=True,
                preload_default_backend=False,
            ),
        )
        self.assertEqual(mgr.resolve_backend_name("flux2"), "qwen")

    def test_resolve_requested_when_enabled(self):
        reg = BackendRegistry()
        reg.register("qwen", lambda: DummyBackend())
        reg.register("flux2", lambda: DummyBackend())
        mgr = BackendManager(
            reg,
            BackendManagerConfig(
                default_backend="qwen",
                enabled_backends=["qwen", "flux2"],
                allow_request_model=True,
                preload_default_backend=False,
            ),
        )
        self.assertEqual(mgr.resolve_backend_name("flux2"), "flux2")


if __name__ == "__main__":
    unittest.main()

