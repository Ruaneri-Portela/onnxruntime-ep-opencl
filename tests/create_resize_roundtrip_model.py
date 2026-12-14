#!/usr/bin/env python3
"""Create a small opset-18 nearest/asymmetric Resize graph."""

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


def float_tensor(name: str, dims: list[int], values: list[float]) -> bytes:
    shape = b"".join(integer(1, dim) for dim in dims)
    raw = struct.pack("<" + "f" * len(values), *values)
    return shape + integer(2, 1) + text(8, name) + blob(9, raw)


def string_attribute(name: str, value: str) -> bytes:
    return text(1, name) + text(4, value) + integer(20, 3)


node = (
    text(1, "a")
    + text(1, "")
    + text(1, "scales")
    + text(2, "y")
    + text(3, "resize_nearest_roundtrip")
    + text(4, "Resize")
    + blob(5, string_attribute("mode", "nearest"))
    + blob(5, string_attribute("coordinate_transformation_mode", "asymmetric"))
    + blob(5, string_attribute("nearest_mode", "floor"))
)
graph = (
    blob(1, node)
    + text(2, "opencl_resize_roundtrip")
    + blob(11, value_info("a", [1, 1, 2, 2]))
    + blob(12, value_info("y", [1, 1, 4, 4]))
    + blob(5, float_tensor("scales", [4], [1.0, 1.0, 2.0, 2.0]))
)
model = (
    integer(1, 9)
    + text(2, "opencl-ep-resize-smoke")
    + blob(7, graph)
    + blob(8, integer(2, 18))
)
output = Path(sys.argv[1])
output.parent.mkdir(parents=True, exist_ok=True)
output.write_bytes(model)
print(f"Created {output}: Resize nearest/asymmetric/floor [1,1,2,2] -> [1,1,4,4]")
