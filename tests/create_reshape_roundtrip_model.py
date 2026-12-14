#!/usr/bin/env python3
"""Create a static opset-18 Reshape graph with a constant target shape."""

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


def int64_tensor(name: str, values: list[int]) -> bytes:
    dims = integer(1, len(values))
    raw = struct.pack("<" + "q" * len(values), *values)
    return dims + integer(2, 7) + text(8, name) + blob(9, raw)


node = (
    text(1, "a")
    + text(1, "target")
    + text(2, "y")
    + text(3, "reshape_roundtrip")
    + text(4, "Reshape")
)
graph = (
    blob(1, node)
    + text(2, "opencl_reshape_roundtrip")
    + blob(11, value_info("a", [1, 6]))
    + blob(12, value_info("y", [2, 3]))
    + blob(5, int64_tensor("target", [2, 3]))
)
model = (
    integer(1, 9)
    + text(2, "opencl-ep-reshape-smoke")
    + blob(7, graph)
    + blob(8, integer(2, 18))
)
output = Path(sys.argv[1])
output.parent.mkdir(parents=True, exist_ok=True)
output.write_bytes(model)
print(f"Created {output}: Reshape [1,6] -> [2,3], constant INT64 target")
