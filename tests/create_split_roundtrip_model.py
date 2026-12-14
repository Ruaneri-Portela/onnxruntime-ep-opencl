#!/usr/bin/env python3
"""Create Split -> parallel Sigmoid -> Concat graph for EP handoff testing."""

import struct
import sys
from pathlib import Path


def varint(value: int) -> bytes:
    result = bytearray()
    while value > 0x7F:
        result.append((value & 0x7F) | 0x80)
        value >>= 7
    result.append(value)
    return bytes(result)


def integer(field: int, value: int) -> bytes:
    return varint(field << 3) + varint(value)


def blob(field: int, value: bytes) -> bytes:
    return varint((field << 3) | 2) + varint(len(value)) + value


def text(field: int, value: str) -> bytes:
    return blob(field, value.encode())


def value_info(name: str, shape: list[int]) -> bytes:
    dims = b"".join(blob(1, integer(1, d)) for d in shape)
    tensor = integer(1, 1) + blob(2, dims)  # FLOAT tensor
    return text(1, name) + blob(2, blob(1, tensor))


def tensor(name: str, shape: list[int], weights: list[float]) -> bytes:
    dims = b"".join(integer(1, d) for d in shape)
    raw = struct.pack("<" + "f" * len(weights), *weights)
    return dims + integer(2, 1) + text(8, name) + blob(9, raw)


def conv_node(
    input_name: str,
    weight_name: str,
    output_name: str,
    node_name: str,
    groups: int = 1,
) -> bytes:
    kernel_shape = b"".join(varint(d) for d in (1, 1))
    attrs = blob(
        5, text(1, "kernel_shape") + blob(8, kernel_shape) + integer(20, 7)
    )
    if groups != 1:
        attrs += blob(
            5, text(1, "group") + integer(3, groups) + integer(20, 2)
        )
    return (
        text(1, input_name)
        + text(1, weight_name)
        + text(2, output_name)
        + text(3, node_name)
        + text(4, "Conv")
        + attrs
    )


split = (
    text(1, "a")
    + text(2, "s0")
    + text(2, "s1")
    + text(3, "split_chain_split")
    + text(4, "Split")
    + blob(5, text(1, "axis") + integer(3, 1) + integer(20, 2))
    + blob(5, text(1, "num_outputs") + integer(3, 2) + integer(20, 2))
)
weights1 = [0.0] * 64
weights2 = [0.0] * 64
weights1[0] = weights2[1] = 1.0
conv1 = conv_node("s1", "w1", "u1", "branch_conv_1")
conv2 = conv_node("s1", "w2", "u2", "branch_conv_2")
chain_length = int(sys.argv[2]) if len(sys.argv) > 2 else 20
chain_nodes = []
chain_input = "u2"
for index in range(chain_length):
    chain_output = f"chain_{index}"
    chain_nodes.append(
        conv_node(chain_input, "w_chain", chain_output, f"delay_conv_{index}")
    )
    chain_input = chain_output
concat = (
    text(1, "s0")
    + text(1, "s1")
    + text(1, "u1")
    + text(1, chain_input)
    + text(2, "y")
    + text(3, "split_chain_concat")
    + text(4, "Concat")
    + blob(5, text(1, "axis") + integer(3, 1) + integer(20, 2))
)
graph = (
    blob(1, split)
    + blob(1, conv1)
    + blob(1, conv2)
    + b"".join(blob(1, node) for node in chain_nodes)
    + blob(1, concat)
    + text(2, "opencl_split_roundtrip")
    + blob(11, value_info("a", [1, 128, 160, 160]))
    + blob(12, value_info("y", [1, 130, 160, 160]))
    + blob(5, tensor("w1", [1, 64, 1, 1], weights1))
    + blob(5, tensor("w2", [1, 64, 1, 1], weights2))
    + blob(5, tensor("w_chain", [1, 1, 1, 1], [1.0]))
)
model = integer(1, 9) + text(2, "opencl-ep-smoke") + blob(7, graph) + blob(8, integer(2, 18))
output = Path(sys.argv[1])
output.parent.mkdir(parents=True, exist_ok=True)
output.write_bytes(model)
print(
    f"Created {output}: Split -> delayed Conv chain -> Concat, "
    "input [1,128,160,160], opset 18"
)
