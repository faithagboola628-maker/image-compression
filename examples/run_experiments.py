"""Compare codec quality settings on one input image."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from PIL import Image
from imgcodec.codec import compress_array, decompress_bytes
from imgcodec.metrics import psnr, ssim_global

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Path to an image file")
    parser.add_argument("--qualities", nargs="+", type=int, default=[20, 40, 60, 80, 95])
    args = parser.parse_args()
    with Image.open(args.image) as im:
        original = np.asarray(im.convert("RGB"))
    raw_size = original.shape[0] * original.shape[1] * 3
    print(f"{'Quality':>8} {'File bytes':>12} {'Ratio':>10} {'PSNR dB':>10} {'SSIM*':>10}")
    for quality in args.qualities:
        encoded = compress_array(original, quality)
        decoded = decompress_bytes(encoded)
        print(f"{quality:>8} {len(encoded):>12,} {raw_size/len(encoded):>9.2f}:1 "
              f"{psnr(original, decoded):>10.2f} {ssim_global(original, decoded):>10.5f}")
    print("* Global SSIM-style approximation, not full windowed SSIM.")

if __name__ == "__main__":
    main()
