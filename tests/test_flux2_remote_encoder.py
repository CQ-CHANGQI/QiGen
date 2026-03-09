import unittest

import torch

from app.backends.base import GenerationParams
from app.backends.flux2_backend import Flux2Backend


class _FakePipe:
    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        class _Out:
            images = ["ok"]
        return _Out()


class _TestableFlux2Backend(Flux2Backend):
    async def load(self) -> None:
        return None


class TestFlux2RemoteTextEncoder(unittest.TestCase):
    def test_generate_uses_prompt_embeds_when_remote_enabled(self):
        backend = _TestableFlux2Backend(
            repo_id="/tmp",
            device="cuda:0",
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            remote_text_encoder_enabled=True,
            remote_text_encoder_url="http://example.invalid",
            remote_timeout_s=1,
            max_concurrency=1,
            align_to=64,
        )
        fake = _FakePipe()
        backend._pipe = fake
        backend._remote_text_encoder = lambda prompts: {"prompt_embeds": torch.zeros((1, 1, 1), device="cpu")}

        params = GenerationParams(
            prompt="hello",
            negative_prompt="",
            seed=0,
            num_inference_steps=1,
            cfg_scale=1.0,
            size="64x64",
            n=1,
            response_format="b64_json",
        )

        out = torch.get_default_dtype()
        self.assertIsNotNone(out)

        import asyncio

        results = asyncio.run(backend.generate(params))
        self.assertEqual(results, ["ok"])
        self.assertEqual(len(fake.calls), 1)
        call = fake.calls[0]
        self.assertIn("prompt_embeds", call)
        self.assertNotIn("prompt", call)


if __name__ == "__main__":
    unittest.main()
