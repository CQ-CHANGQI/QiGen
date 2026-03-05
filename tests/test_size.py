import unittest

from app.utils.size import parse_size


class TestSizeParsing(unittest.TestCase):
    def test_default_when_none(self):
        r = parse_size(None)
        self.assertEqual((r.width, r.height), (1024, 1024))

    def test_default_when_invalid(self):
        r = parse_size("abc")
        self.assertEqual((r.width, r.height), (1024, 1024))

    def test_parse_and_align(self):
        r = parse_size("1920x1080", align_to=64)
        self.assertEqual((r.width, r.height), (1920, 1088))
        self.assertTrue(r.aligned)

    def test_no_align(self):
        r = parse_size("1920x1080", align_to=1)
        self.assertEqual((r.width, r.height), (1920, 1080))


if __name__ == "__main__":
    unittest.main()

