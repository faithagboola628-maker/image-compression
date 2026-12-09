"""RGB/YCbCr conversion using JPEG-style full-range equations."""
import numpy as np

def rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("Expected an H×W×3 RGB image")
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    y  = 0.299000 * r + 0.587000 * g + 0.114000 * b
    cb = -0.168736 * r - 0.331264 * g + 0.500000 * b + 128.0
    cr =  0.500000 * r - 0.418688 * g - 0.081312 * b + 128.0
    return np.stack((y, cb, cr), axis=-1)

def ycbcr_to_rgb(ycbcr: np.ndarray) -> np.ndarray:
    arr = np.asarray(ycbcr, dtype=np.float64)
    y, cb, cr = arr[..., 0], arr[..., 1] - 128.0, arr[..., 2] - 128.0
    r = y + 1.402000 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772000 * cb
    return np.clip(np.stack((r, g, b), axis=-1), 0, 255)
