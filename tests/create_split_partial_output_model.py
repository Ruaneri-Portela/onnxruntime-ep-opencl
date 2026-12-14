#!/usr/bin/env python3
"""Create a Split graph where output 1 is public and output 0 feeds Add."""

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


split = (
    text(1, "a")
    + text(2, "s0")
    + text(2, "s1")
    + text(3, "partial_split")
    + text(4, "Split")
    + blob(5, text(1, "axis") + integer(3, 1) + integer(20, 2))
    + blob(5, text(1, "num_outputs") + integer(3, 2) + integer(20, 2))
)
sigmoid = text(1, "s0") + text(2, "y") + text(3, "consume_s0") + text(4, "Sigmoid")
graph = (
    blob(1, split)
    + blob(1, sigmoid)
    + text(2, "opencl_split_partial_output")
    + blob(11, value_info("a", [1, 4]))
    + blob(12, value_info("s1", [1, 2]))
    + blob(12, value_info("y", [1, 2]))
)
model = integer(1, 9) + text(2, "opencl-ep-split-partial-output-smoke") + blob(7, graph) + blob(8, integer(2, 18))
output = Path(sys.argv[1])
output.parent.mkdir(parents=True, exist_ok=True)
output.write_bytes(model)
print(f"Created {output}: Split output 1 is public; output 0 feeds Sigmoid")
