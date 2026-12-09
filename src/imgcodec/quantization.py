"""JPEG-inspired luminance/chrominance quantization tables."""
import numpy as np

LUMA_BASE = np.array([
    [16,11,10,16,24,40,51,61],
    [12,12,14,19,26,58,60,55],
    [14,13,16,24,40,57,69,56],
    [14,17,22,29,51,87,80,62],
    [18,22,37,56,68,109,103,77],
    [24,35,55,64,81,104,113,92],
    [49,64,78,87,103,121,120,101],
    [72,92,95,98,112,100,103,99],
], dtype=np.float64)

CHROMA_BASE = np.array([
    [17,18,24,47,99,99,99,99],
    [18,21,26,66,99,99,99,99],
    [24,26,56,99,99,99,99,99],
    [47,66,99,99,99,99,99,99],
    [99,99,99,99,99,99,99,99],
    [99,99,99,99,99,99,99,99],
    [99,99,99,99,99,99,99,99],
    [99,99,99,99,99,99,99,99],
], dtype=np.float64)

def scaled_table(base: np.ndarray, quality: int) -> np.ndarray:
    if not isinstance(quality, (int, np.integer)) or not 1 <= quality <= 100:
        raise ValueError("Quality must be an integer from 1 to 100")
    scale = 5000 / quality if quality < 50 else 200 - 2 * quality
    table = np.floor((base * scale + 50) / 100)
    return np.clip(table, 1, 255).astype(np.int32)

def tables_for_quality(quality: int):
    return scaled_table(LUMA_BASE, quality), scaled_table(CHROMA_BASE, quality)
