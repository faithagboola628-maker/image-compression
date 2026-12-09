# Image Compression Lab

A from-scratch, educational JPEG-inspired image compressor in Python. It demonstrates the mathematics behind lossy image compression rather than calling a JPEG encoder.

## Features

- RGB ↔ YCbCr color conversion
- 8×8 block processing
- 2-D Discrete Cosine Transform (DCT) and inverse DCT
- Quality-scaled quantization tables
- Zigzag coefficient ordering
- Zero-run encoding
- zlib entropy-stage compression
- Custom `.icl` file format
- PSNR, MSE, and global SSIM-style quality metrics
- CLI for compressing, decompressing, inspecting, and comparing images
- Unit tests and an experiment runner

> This is an educational codec, not a standards-compliant JPEG implementation. It uses 4:4:4 chroma (no chroma subsampling) and zlib after run-length encoding. The output `.icl` format is specific to this project.

## Install

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start

```bash
python -m imgcodec compress photo.png photo.icl --quality 75
python -m imgcodec inspect photo.icl
python -m imgcodec decompress photo.icl reconstructed.png
python -m imgcodec compare photo.png reconstructed.png
```

Run from the project root with `PYTHONPATH=src` if you have not installed the package:

```bash
PYTHONPATH=src python -m imgcodec --help
```

## Project structure

```text
image_compression_lab/
├── src/imgcodec/
│   ├── __init__.py
│   ├── __main__.py
│   ├── codec.py
│   ├── color.py
│   ├── dct.py
│   ├── metrics.py
│   ├── quantization.py
│   └── zigzag.py
├── tests/
│   ├── test_dct.py
│   ├── test_codec.py
│   └── test_metrics.py
├── examples/
│   └── run_experiments.py
├── requirements.txt
└── README.md
```

## How it works

1. Convert RGB pixels into YCbCr. Y carries brightness; Cb and Cr carry color-difference information.
2. Pad each channel so its dimensions are multiples of eight.
3. Split each channel into 8×8 blocks.
4. Apply the 2-D DCT. This represents each block using spatial frequencies.
5. Divide by a quantization table and round. This is the main lossy step.
6. Traverse coefficients in zigzag order, run-length encode zero sequences, and compress the resulting bytes with zlib.
7. Store dimensions, quality, and compressed coefficient data in a small custom container.
8. Decode by reversing those operations, then convert YCbCr back to RGB.

## Quality and file size

A higher quality setting preserves more DCT information and usually creates a larger file. A lower setting discards more information and usually creates a smaller file. The relationship is not perfectly linear.

The quality setting is an integer from 1 to 100. It changes the quantization step sizes; it does not directly mean "percent of original pixels retained."

## Commands

```bash
python -m imgcodec compress INPUT OUTPUT.icl --quality 85
python -m imgcodec decompress INPUT.icl OUTPUT.png
python -m imgcodec inspect INPUT.icl
python -m imgcodec compare ORIGINAL RECONSTRUCTED
```

## Run tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Run experiments

```bash
PYTHONPATH=src python examples/run_experiments.py photo.png
```

The experiment runner compresses one image at several quality settings and prints file size, compression ratio, PSNR, and SSIM-style score.

## Important limitations

- The codec is intentionally JPEG-inspired, not JPEG-compatible.
- It does not implement JPEG's exact Huffman tables, marker segments, or chroma subsampling.
- Its SSIM-style score is a global approximation, not the full local-window SSIM algorithm.
- For very small images or unusual image content, the custom container can be larger than the source.
