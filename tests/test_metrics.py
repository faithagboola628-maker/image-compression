import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import unittest
import numpy as np
from imgcodec.metrics import mse, psnr, ssim_global

class TestMetrics(unittest.TestCase):
    def test_identical_images(self):
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        self.assertEqual(mse(image, image), 0)
        self.assertEqual(psnr(image, image), float("inf"))
        self.assertAlmostEqual(ssim_global(image, image), 1.0)

    def test_metrics_detect_error(self):
        a = np.zeros((8, 8, 3), dtype=np.uint8)
        b = np.full((8, 8, 3), 10, dtype=np.uint8)
        self.assertGreater(mse(a, b), 0)
        self.assertLess(psnr(a, b), float("inf"))
        self.assertLess(ssim_global(a, b), 1.0)

if __name__ == "__main__":
    unittest.main()
