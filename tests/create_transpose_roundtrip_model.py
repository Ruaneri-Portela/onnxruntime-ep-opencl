#!/usr/bin/env python3
"""Create a static opset-18 Transpose smoke graph."""

import struct
import sys
from pathlib import Path


def varint(value: int) -> bytes:
    data = bytearray()
    while value > 0x7F:
        data.append((value & 0x7F) | 0x80)
        value >>= 7
    data.append(value)
    return bytes(data)


def integer(field: int, value: int) -> bytes:
    return varint(field << 3) + varint(value)


def blob(field: int, value: bytes) -> bytes:
    return varint((field << 3) | 2) + varint(len(value)) + value


def text(field: int, value: str) -> bytes:
    return blob(field, value.encode())


def value_info(name: str, shape: list[int]) -> bytes:
    dims = b"".join(blob(1, integer(1, dim)) for dim in shape)
    tensor_type = integer(1, 1) + blob(2, dims)
    return text(1, name) + blob(2, blob(1, tensor_type))


perm = b"".join(varint(dim) for dim in [0, 2, 1])
attribute = text(1, "perm") + blob(8, perm) + integer(20, 7)
node = (
    text(1, "a")
    + text(2, "c")
    + text(3, "transpose_roundtrip")
    + text(4, "Transpose")
    + blob(5, attribute)
)
graph = (
    blob(1, node)
    + text(2, "opencl_transpose_roundtrip")
    + blob(11, value_info("a", [1, 2, 3]))
    + blob(12, value_info("c", [1, 3, 2]))
)
model = (
    integer(1, 9)
    + text(2, "opencl-ep-transpose-smoke")
    + blob(7, graph)
    + blob(8, integer(2, 18))
)
output = Path(sys.argv[1])
output.parent.mkdir(parents=True, exist_ok=True)
output.write_bytes(model)
print(f"Created {output}: Transpose [1,2,3] -> [1,3,2], perm=[0,2,1]")
