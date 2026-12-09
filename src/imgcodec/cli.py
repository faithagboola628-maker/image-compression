"""Command-line interface."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image

from .codec import compress_file, decompress_file, inspect_file
from .metrics import mse, psnr, ssim_global

def main():
    parser = argparse.ArgumentParser(prog="imgcodec", description="Educational JPEG-inspired image compressor")
    sub = parser.add_subparsers(dest="command", required=True)

    c = sub.add_parser("compress", help="Compress an image into .icl")
    c.add_argument("input")
    c.add_argument("output")
    c.add_argument("--quality", type=int, default=75)

    d = sub.add_parser("decompress", help="Reconstruct an image from .icl")
    d.add_argument("input")
    d.add_argument("output")

    i = sub.add_parser("inspect", help="Display .icl metadata")
    i.add_argument("input")

    m = sub.add_parser("compare", help="Compare two images")
    m.add_argument("original")
    m.add_argument("reconstructed")

    args = parser.parse_args()
    if args.command == "compress":
        encoded_size, raw_size = compress_file(args.input, args.output, args.quality)
        ratio = raw_size / encoded_size if encoded_size else float("inf")
        print(f"Saved: {args.output}")
        print(f"Original RGB data: {raw_size:,} bytes")
        print(f"Compressed file:  {encoded_size:,} bytes")
        print(f"Raw-data/file ratio: {ratio:.2f}:1")
        print("Note: container overhead means small images may not shrink.")
    elif args.command == "decompress":
        decompress_file(args.input, args.output)
        print(f"Reconstructed image saved to {args.output}")
    elif args.command == "inspect":
        for key, value in inspect_file(args.input).items():
            print(f"{key}: {value}")
    elif args.command == "compare":
        with Image.open(args.original) as im:
            original = np.asarray(im.convert("RGB"))
        with Image.open(args.reconstructed) as im:
            reconstructed = np.asarray(im.convert("RGB"))
        if original.shape != reconstructed.shape:
            parser.error("Images must have identical dimensions")
        print(f"MSE:  {mse(original, reconstructed):.4f}")
        print(f"PSNR: {psnr(original, reconstructed):.2f} dB")
        print(f"SSIM-style score: {ssim_global(original, reconstructed):.5f}")
