#!/usr/bin/env python3
"""Create an opset-18 Split with constant unequal sizes [2,4]."""

import struct
import sys
from pathlib import Path


def varint(value: int) -> bytes:
    out = bytearray()
    while value > 0x7F:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def integer(field: int, value: int) -> bytes:
    return varint(field << 3) + varint(value)


def blob(field: int, value: bytes) -> bytes:
    return varint((field << 3) | 2) + varint(len(value)) + value


def text(field: int, value: str) -> bytes:
    return blob(field, value.encode())


def value_info(name: str, shape: list[int]) -> bytes:
    dims = b"".join(blob(1, integer(1, dim)) for dim in shape)
    tensor = integer(1, 1) + blob(2, dims)
    return text(1, name) + blob(2, blob(1, tensor))


sizes = integer(1, 2) + integer(2, 7) + text(8, "sizes") + blob(
    9, struct.pack("<qq", 2, 4)
)
split = (
    text(1, "a")
    + text(1, "sizes")
    + text(2, "c0")
    + text(2, "c1")
    + text(3, "split_unequal")
    + text(4, "Split")
    + blob(5, text(1, "axis") + integer(3, 1) + integer(20, 2))
)
graph = (
    blob(1, split)
    + text(2, "opencl_split_unequal")
    + blob(11, value_info("a", [1, 6]))
    + blob(12, value_info("c0", [1, 2]))
    + blob(12, value_info("c1", [1, 4]))
    + blob(5, sizes)
)
model = integer(1, 9) + text(2, "opencl-ep-split-unequal-smoke") + blob(
    7, graph
) + blob(8, integer(2, 18))
output = Path(sys.argv[1])
output.parent.mkdir(parents=True, exist_ok=True)
output.write_bytes(model)
print(f"Created {output}: Split [1,6] into [1,2] and [1,4] using sizes=[2,4]")
