"""Core image encoder/decoder and custom ICL container."""
from __future__ import annotations
import json
import struct
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

from .color import rgb_to_ycbcr, ycbcr_to_rgb
from .dct import dct2, idct2
from .quantization import tables_for_quality
from .zigzag import flatten_zigzag, unflatten_zigzag, run_length_encode, run_length_decode

MAGIC = b"ICL1"
HEADER = struct.Struct(">4sI")

def _pad_channel(channel: np.ndarray):
    height, width = channel.shape
    padded_h = ((height + 7) // 8) * 8
    padded_w = ((width + 7) // 8) * 8
    padded = np.pad(channel, ((0, padded_h-height), (0, padded_w-width)), mode="edge")
    return padded, padded_h, padded_w

def _encode_channel(channel: np.ndarray, table: np.ndarray) -> list[int]:
    padded, _, _ = _pad_channel(channel - 128.0)
    stream = []
    for top in range(0, padded.shape[0], 8):
        for left in range(0, padded.shape[1], 8):
            block = padded[top:top+8, left:left+8]
            quantized = np.rint(dct2(block) / table).astype(np.int32)
            stream.extend(run_length_encode(flatten_zigzag(quantized)))
    return stream

def _decode_channel(stream: list[int], height: int, width: int, table: np.ndarray):
    padded_h, padded_w = ((height + 7)//8)*8, ((width + 7)//8)*8
    blocks_needed = (padded_h // 8) * (padded_w // 8)
    cursor = 0
    output = np.zeros((padded_h, padded_w), dtype=np.float64)
    for block_index in range(blocks_needed):
        # Each RLE block contains an even number of entries plus one trailing run.
        # The stored stream is length-prefixed per block to make parsing unambiguous.
        raise RuntimeError("Internal decoder should use block-length records")

def _encode_channel_records(channel: np.ndarray, table: np.ndarray):
    padded, _, _ = _pad_channel(channel - 128.0)
    records = []
    for top in range(0, padded.shape[0], 8):
        for left in range(0, padded.shape[1], 8):
            quantized = np.rint(dct2(padded[top:top+8, left:left+8]) / table).astype(np.int32)
            rle = run_length_encode(flatten_zigzag(quantized))
            records.append(rle)
    return records

def _decode_channel_records(records, height, width, table):
    padded_h, padded_w = ((height+7)//8)*8, ((width+7)//8)*8
    expected = (padded_h//8) * (padded_w//8)
    if len(records) != expected:
        raise ValueError("Corrupt file: unexpected block count")
    output = np.zeros((padded_h, padded_w), dtype=np.float64)
    index = 0
    for top in range(0, padded_h, 8):
        for left in range(0, padded_w, 8):
            values = run_length_decode(records[index])
            coefficients = unflatten_zigzag(values).astype(np.float64) * table
            output[top:top+8, left:left+8] = idct2(coefficients) + 128.0
            index += 1
    return output[:height, :width]

def compress_array(rgb: np.ndarray, quality: int = 75) -> bytes:
    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an RGB image with three channels")
    if image.shape[0] < 1 or image.shape[1] < 1:
        raise ValueError("Image dimensions must be positive")
    if not 1 <= quality <= 100:
        raise ValueError("Quality must be from 1 to 100")
    ycbcr = rgb_to_ycbcr(image.astype(np.float64))
    luma_table, chroma_table = tables_for_quality(quality)
    channels = [
        _encode_channel_records(ycbcr[..., 0], luma_table),
        _encode_channel_records(ycbcr[..., 1], chroma_table),
        _encode_channel_records(ycbcr[..., 2], chroma_table),
    ]
    metadata = {"width": int(image.shape[1]), "height": int(image.shape[0]),
                "quality": int(quality), "channels": channels}
    raw = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
    payload = zlib.compress(raw, level=9)
    return HEADER.pack(MAGIC, len(payload)) + payload

def decompress_bytes(data: bytes) -> np.ndarray:
    if len(data) < HEADER.size:
        raise ValueError("Not a valid ICL file: header is missing")
    magic, payload_length = HEADER.unpack(data[:HEADER.size])
    if magic != MAGIC:
        raise ValueError("Not a valid ICL file: incorrect signature")
    payload = data[HEADER.size:]
    if len(payload) != payload_length:
        raise ValueError("Corrupt ICL file: payload length mismatch")
    try:
        metadata = json.loads(zlib.decompress(payload).decode("utf-8"))
        width, height, quality = metadata["width"], metadata["height"], metadata["quality"]
        channels = metadata["channels"]
    except Exception as exc:
        raise ValueError("Corrupt ICL file: could not read metadata") from exc
    if not (1 <= width <= 100000 and 1 <= height <= 100000 and 1 <= quality <= 100):
        raise ValueError("Corrupt ICL file: invalid dimensions or quality")
    if not isinstance(channels, list) or len(channels) != 3:
        raise ValueError("Corrupt ICL file: expected three channels")
    luma_table, chroma_table = tables_for_quality(quality)
    decoded = [
        _decode_channel_records(channels[0], height, width, luma_table),
        _decode_channel_records(channels[1], height, width, chroma_table),
        _decode_channel_records(channels[2], height, width, chroma_table),
    ]
    ycbcr = np.stack(decoded, axis=-1)
    rgb = ycbcr_to_rgb(ycbcr)
    return np.rint(rgb).astype(np.uint8)

def compress_file(input_path, output_path, quality=75):
    with Image.open(input_path) as image:
        rgb = np.asarray(image.convert("RGB"))
    encoded = compress_array(rgb, quality)
    Path(output_path).write_bytes(encoded)
    return len(encoded), rgb.shape[1] * rgb.shape[0] * 3

def decompress_file(input_path, output_path):
    rgb = decompress_bytes(Path(input_path).read_bytes())
    Image.fromarray(rgb, mode="RGB").save(output_path)
    return rgb

def inspect_file(path):
    data = Path(path).read_bytes()
    if len(data) < HEADER.size:
        raise ValueError("Not a valid ICL file")
    magic, size = HEADER.unpack(data[:HEADER.size])
    if magic != MAGIC or len(data) != HEADER.size + size:
        raise ValueError("Not a valid or complete ICL file")
    metadata = json.loads(zlib.decompress(data[HEADER.size:]).decode("utf-8"))
    return {k: metadata[k] for k in ("width", "height", "quality")}
