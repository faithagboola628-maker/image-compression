"""Orthonormal 8×8 DCT-II and its inverse."""
import numpy as np

N = 8

def _make_dct_matrix() -> np.ndarray:
    matrix = np.empty((N, N), dtype=np.float64)
    for u in range(N):
        alpha = (1.0 / N) ** 0.5 if u == 0 else (2.0 / N) ** 0.5
        for x in range(N):
            matrix[u, x] = alpha * np.cos(((2 * x + 1) * u * np.pi) / (2 * N))
    return matrix

DCT_MATRIX = _make_dct_matrix()

def dct2(block: np.ndarray) -> np.ndarray:
    block = np.asarray(block, dtype=np.float64)
    if block.shape != (8, 8):
        raise ValueError("DCT expects an 8×8 block")
    return DCT_MATRIX @ block @ DCT_MATRIX.T

def idct2(coefficients: np.ndarray) -> np.ndarray:
    coefficients = np.asarray(coefficients, dtype=np.float64)
    if coefficients.shape != (8, 8):
        raise ValueError("IDCT expects an 8×8 coefficient block")
    return DCT_MATRIX.T @ coefficients @ DCT_MATRIX
