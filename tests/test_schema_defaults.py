import unittest

from app.schemas.image import ImageGenerationRequest


class TestSchemaDefaults(unittest.TestCase):
    def test_model_default_none(self):
        req = ImageGenerationRequest(prompt="x")
        self.assertIsNone(req.model)


if __name__ == "__main__":
    unittest.main()

