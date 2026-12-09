"""Image quality metrics."""
import numpy as np

def mse(original, reconstructed) -> float:
    a, b = np.asarray(original, dtype=np.float64), np.asarray(reconstructed, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("Images must have identical shapes")
    return float(np.mean((a - b) ** 2))

def psnr(original, reconstructed) -> float:
    error = mse(original, reconstructed)
    if error == 0:
        return float("inf")
    return float(10.0 * np.log10((255.0 ** 2) / error))

def ssim_global(original, reconstructed) -> float:
    """Global SSIM-style score; useful for experiments, not a full SSIM implementation."""
    x, y = np.asarray(original, dtype=np.float64), np.asarray(reconstructed, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError("Images must have identical shapes")
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    scores = []
    channels = 1 if x.ndim == 2 else x.shape[2]
    if x.ndim == 2:
        x, y = x[..., None], y[..., None]
    for channel in range(channels):
        a, b = x[..., channel], y[..., channel]
        mu_a, mu_b = a.mean(), b.mean()
        var_a, var_b = a.var(), b.var()
        covariance = np.mean((a - mu_a) * (b - mu_b))
        numerator = (2 * mu_a * mu_b + c1) * (2 * covariance + c2)
        denominator = (mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2)
        scores.append(numerator / denominator)
    return float(np.mean(scores))
