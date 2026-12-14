from pathlib import Path
import sys


def varint(value: int) -> bytes:
    encoded = bytearray()
    while value > 0x7F:
        encoded.append((value & 0x7F) | 0x80)
        value >>= 7
    encoded.append(value)
    return bytes(encoded)


def integer(field: int, value: int) -> bytes:
    return varint(field << 3) + varint(value)


def blob(field: int, value: bytes) -> bytes:
    return varint((field << 3) | 2) + varint(len(value)) + value


def text(field: int, value: str) -> bytes:
    return blob(field, value.encode())


def tensor_value_info(name: str, dimensions: list[int]) -> bytes:
    shape = b"".join(blob(1, integer(1, size)) for size in dimensions)
    shape = blob(2, shape)
    tensor_type = integer(1, 1) + shape  # FLOAT
    type_proto = blob(1, tensor_type)
    return text(1, name) + blob(2, type_proto)


op_type = sys.argv[2] if len(sys.argv) > 2 else "Add"
if op_type not in {
    "Add",
    "Sub",
    "Mul",
    "Div",
    "Sigmoid",
    "Concat",
    "MaxPool",
    "AveragePool",
    "Conv",
    "ConvSiLU",
    "DivBroadcast",
    "Split",
    "SiLU",
    "Softmax",
    "AddSiLU",
    "AddChain",
    "AddSigmoid",
}:
    raise ValueError(f"Unsupported smoke operator: {op_type}")
node_inputs = text(1, "a")
if op_type not in {"Sigmoid", "MaxPool", "AveragePool", "SiLU", "Softmax"}:
    node_inputs += text(1, "b")
onnx_op_type = "Div" if op_type == "DivBroadcast" else op_type
node = node_inputs + text(2, "c") + text(3, op_type.lower()) + text(4, onnx_op_type)
if op_type == "SiLU":
    sigmoid = (
        text(1, "a")
        + text(2, "s")
        + text(3, "sigmoid")
        + text(4, "Sigmoid")
    )
    mul = (
        text(1, "a")
        + text(1, "s")
        + text(2, "c")
        + text(3, "mul")
        + text(4, "Mul")
    )
    node = b""
elif op_type == "Split":
    node = (
        text(1, "a")
        + text(2, "c0")
        + text(2, "c1")
        + text(3, "split")
        + text(4, "Split")
        + blob(
            5,
            text(1, "axis")
            + integer(3, 1)
            + integer(20, 2),
        )
        + blob(5, text(1, "num_outputs") + integer(3, 2) + integer(20, 2))
    )
elif op_type == "ConvSiLU":
    conv = (
        text(1, "a")
        + text(1, "b")
        + text(2, "v")
        + text(3, "conv")
        + text(4, "Conv")
    )
    conv += blob(5, text(1, "kernel_shape") + blob(8, bytes([2, 2])) + integer(20, 7))
    sigmoid = text(1, "v") + text(2, "s") + text(3, "sigmoid") + text(4, "Sigmoid")
    mul = (
        text(1, "v")
        + text(1, "s")
        + text(2, "c")
        + text(3, "mul")
        + text(4, "Mul")
    )
    node = b""
elif op_type == "AddSiLU":
    add = text(1, "a") + text(1, "b") + text(2, "v") + text(3, "add") + text(4, "Add")
    sigmoid = text(1, "v") + text(2, "s") + text(3, "sigmoid") + text(4, "Sigmoid")
    mul = text(1, "v") + text(1, "s") + text(2, "c") + text(3, "mul") + text(4, "Mul")
    node = b""
elif op_type == "AddChain":
    first = text(1, "a") + text(1, "b") + text(2, "v") + text(3, "add1") + text(4, "Add")
    second = text(1, "v") + text(1, "b") + text(2, "c") + text(3, "add2") + text(4, "Add")
    node = b""
elif op_type == "AddSigmoid":
    first = text(1, "a") + text(1, "b") + text(2, "v") + text(3, "add1") + text(4, "Add")
    second = text(1, "v") + text(2, "c") + text(3, "sigmoid") + text(4, "Sigmoid")
    node = b""
if op_type == "Concat":
    node += blob(5, text(1, "axis") + integer(3, 1) + integer(20, 2))
if op_type == "Softmax":
    node += blob(5, text(1, "axis") + integer(3, 1) + integer(20, 2))
if op_type in {"MaxPool", "AveragePool", "Conv"}:
    def int_attribute(name: str, values: list[int]) -> bytes:
        packed = b"".join(varint(value) for value in values)
        return blob(
            5,
            text(1, name) + blob(8, packed) + integer(20, 7),
        )

    node += int_attribute("kernel_shape", [2, 2])
    if op_type in {"MaxPool", "AveragePool"}:
        node += int_attribute("strides", [2, 2])
shape_a = [16]
shape_b = [16]
shape_c = [16]
if op_type == "Concat":
    shape_a, shape_b, shape_c = [2, 2], [2, 1], [2, 3]
elif op_type == "Split":
    shape_a, shape_c = [1, 4], [1, 2]
elif op_type == "Softmax":
    shape_a, shape_c = [2, 3], [2, 3]
elif op_type == "DivBroadcast":
    shape_a, shape_b, shape_c = [2, 1], [1, 3], [2, 3]
elif op_type in {"Conv", "ConvSiLU"}:
    shape_a, shape_b, shape_c = [1, 1, 3, 3], [1, 1, 2, 2], [1, 1, 2, 2]
elif op_type in {"MaxPool", "AveragePool"}:
    shape_a, shape_c = [1, 1, 4, 4], [1, 1, 2, 2]
graph = (
    (
        blob(1, conv) + blob(1, sigmoid) + blob(1, mul)
        if op_type == "ConvSiLU"
        else (blob(1, sigmoid) + blob(1, mul) if op_type == "SiLU" else blob(1, node))
        if op_type not in {"AddSiLU", "AddChain", "AddSigmoid"}
        else (blob(1, add) + blob(1, sigmoid) + blob(1, mul)
              if op_type == "AddSiLU" else blob(1, first) + blob(1, second))
    )
    + text(2, f"opencl_{op_type.lower()}_smoke")
    + blob(
        11,
        tensor_value_info(
            "a", shape_a
        ),
    )
    + (
        blob(
            11,
            tensor_value_info("b", shape_b),
        )
        if op_type
        not in {"Sigmoid", "MaxPool", "AveragePool", "SiLU", "Split", "Softmax"}
        else b""
    )
    + (
        blob(12, tensor_value_info("c0", shape_c))
        + blob(12, tensor_value_info("c1", shape_c))
        if op_type == "Split"
        else blob(12, tensor_value_info("c", shape_c))
    )
)
opset = integer(2, 18)
model = integer(1, 9) + text(2, "opencl-ep-smoke") + blob(7, graph) + blob(8, opset)

output_path = Path(sys.argv[1])
output_path.parent.mkdir(parents=True, exist_ok=True)
output_path.write_bytes(model)
print(
    f"Created {output_path} ({len(model)} bytes), opset=18, "
    f"node={op_type}, shape="
    f"{'[2,2]+[2,1]->[2,3]' if op_type == 'Concat' else ('[1,1,4,4]->[1,1,2,2]' if op_type == 'MaxPool' else (str(shape_a) + '->' + str(shape_c)))}"
)
