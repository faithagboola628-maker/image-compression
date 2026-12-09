import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import unittest
import numpy as np
from imgcodec.codec import compress_array, decompress_bytes

class TestCodec(unittest.TestCase):
    def test_image_round_trip_shape_and_type(self):
        rng = np.random.default_rng(4)
        image = rng.integers(0, 256, (19, 23, 3), dtype=np.uint8)
        decoded = decompress_bytes(compress_array(image, 90))
        self.assertEqual(decoded.shape, image.shape)
        self.assertEqual(decoded.dtype, np.uint8)

    def test_quality_100_is_close(self):
        rng = np.random.default_rng(7)
        image = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
        decoded = decompress_bytes(compress_array(image, 100))
        self.assertLess(float(np.mean((image.astype(float)-decoded.astype(float))**2)), 20)

    def test_invalid_quality(self):
        with self.assertRaises(ValueError):
            compress_array(np.zeros((8, 8, 3), dtype=np.uint8), 0)

    def test_bad_signature(self):
        with self.assertRaises(ValueError):
            decompress_bytes(b"NOPE")

if __name__ == "__main__":
    unittest.main()
