import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import unittest
import numpy as np
from imgcodec.dct import dct2, idct2
from imgcodec.zigzag import flatten_zigzag, unflatten_zigzag, run_length_encode, run_length_decode

class TestDCT(unittest.TestCase):
    def test_round_trip(self):
        block = np.arange(64, dtype=float).reshape(8, 8)
        np.testing.assert_allclose(idct2(dct2(block)), block, atol=1e-10)

    def test_constant_block(self):
        block = np.full((8, 8), 42.0)
        coeff = dct2(block)
        self.assertAlmostEqual(coeff[0, 0], 336.0, places=8)
        self.assertTrue(np.allclose(coeff[1:, :], 0, atol=1e-10))

    def test_zigzag_round_trip(self):
        block = np.arange(64).reshape(8, 8)
        np.testing.assert_array_equal(unflatten_zigzag(flatten_zigzag(block)), block)

    def test_rle_round_trip(self):
        values = [5] + [0] * 10 + [-2] + [0] * 52
        self.assertEqual(run_length_decode(run_length_encode(values)), values)

if __name__ == "__main__":
    unittest.main()
