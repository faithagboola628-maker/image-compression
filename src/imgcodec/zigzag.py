"""Zigzag traversal and zero-run coding for 8×8 coefficient blocks."""
import numpy as np

def zigzag_indices(n: int = 8):
    result = []
    for diagonal in range(2 * n - 1):
        cells = []
        start = max(0, diagonal - n + 1)
        end = min(n - 1, diagonal)
        for row in range(start, end + 1):
            col = diagonal - row
            cells.append((row, col))
        if diagonal % 2 == 0:
            cells.reverse()
        result.extend(cells)
    return result

ZIGZAG = zigzag_indices()

def flatten_zigzag(block: np.ndarray) -> list[int]:
    if np.asarray(block).shape != (8, 8):
        raise ValueError("Expected an 8×8 block")
    return [int(block[r, c]) for r, c in ZIGZAG]

def unflatten_zigzag(values) -> np.ndarray:
    if len(values) != 64:
        raise ValueError("A coefficient block must contain 64 values")
    block = np.zeros((8, 8), dtype=np.int32)
    for (r, c), value in zip(ZIGZAG, values):
        block[r, c] = int(value)
    return block

def run_length_encode(values: list[int]) -> list[int]:
    """Encode as [zero_count, nonzero_value, ..., trailing_zero_count]."""
    output, zeros = [], 0
    for value in values:
        if value == 0:
            zeros += 1
        else:
            output.extend((zeros, int(value)))
            zeros = 0
    output.append(zeros)
    return output

def run_length_decode(encoded: list[int]) -> list[int]:
    output = []
    for i in range(0, len(encoded) - 1, 2):
        zeros, value = encoded[i], encoded[i + 1]
        if zeros < 0:
            raise ValueError("Invalid negative zero run")
        output.extend([0] * zeros)
        output.append(value)
    if len(encoded) % 2:
        trailing = encoded[-1]
        if trailing < 0:
            raise ValueError("Invalid negative zero run")
        output.extend([0] * trailing)
    if len(output) > 64:
        raise ValueError("Run-length data exceeds one block")
    return output + [0] * (64 - len(output))
