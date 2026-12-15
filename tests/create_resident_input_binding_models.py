"""Create single-input FP32 ONNX regression cases for gpu_baseline_smoke.

Requires onnx. Run with graph optimizations disabled and OPENCL_EP_RESIDENT=1.
"""
import argparse
from pathlib import Path
import struct

from onnx import TensorProto, checker, helper, save

parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)

shape = [1, 1, 2, 2]
x = helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)

def write(name, node, output_shape, initializers=(), input_info=x):
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, output_shape)
    graph = helper.make_graph([node], name, [input_info], [y], list(initializers))
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)],
                              ir_version=9)
    checker.check_model(model)
    save(model, args.output / (name + ".onnx"))

write("duplicate_add", helper.make_node("Add", ["x", "x"], ["y"], name="duplicate_add"), shape)
write("duplicate_mul", helper.make_node("Mul", ["x", "x"], ["y"], name="duplicate_mul"), shape)
write("duplicate_concat", helper.make_node("Concat", ["x", "x", "x"], ["y"],
      axis=1, name="duplicate_concat"), [1, 3, 2, 2])
sizes = helper.make_tensor("sizes", TensorProto.INT64, [4], [1, 1, 4, 4])
write("resize_optional", helper.make_node("Resize", ["x", "", "", "sizes"], ["y"],
      mode="linear", coordinate_transformation_mode="half_pixel", name="resize_optional"),
      [1, 1, 4, 4], [sizes])
(args.output / "input.f32").write_bytes(struct.pack("<4f", -2.0, 0.5, 3.0, 4.0))

# Leave the batch symbolic during session compilation, then feed batch=1 or 2.
dynamic_x = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["runtime_batch", 1, 2, 2])
weight = helper.make_tensor("weight", TensorProto.FLOAT, [1, 1, 1, 1], [2.0])
bias = helper.make_tensor("bias", TensorProto.FLOAT, [1], [0.25])
write("dynamic_conv_bias", helper.make_node("Conv", ["x", "weight", "bias"], ["y"],
      name="dynamic_conv_bias"), ["runtime_batch", 1, 2, 2], [weight, bias], dynamic_x)
write("dynamic_conv_no_bias", helper.make_node("Conv", ["x", "weight"], ["y"],
      name="dynamic_conv_no_bias"), ["runtime_batch", 1, 2, 2], [weight], dynamic_x)
(args.output / "input_batch2.f32").write_bytes(struct.pack("<8f", -2.0, 0.5, 3.0, 4.0, 1.0, -1.0, 2.0, 0.0))

# Gather must preserve zero-sized output dimensions without launching a kernel.
def gather_case(name, data_shape, axis, idx, idx_shape, output_shape, empty_axis=None):
    data = "x"
    nodes = []
    initializers = []
    if empty_axis is not None:
        data = "empty"
        for key, values in (("starts", [0]), ("ends", [0]), ("axes", [empty_axis])):
            initializers.append(helper.make_tensor(key, TensorProto.INT64, [1], values))
        nodes.append(helper.make_node("Slice", ["x", "starts", "ends", "axes"], [data]))
    initializers.append(helper.make_tensor("indices", TensorProto.INT64, idx_shape, idx))
    nodes.append(helper.make_node("Gather", [data, "indices"], ["y"], axis=axis, name=name))
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, output_shape)
    info = [helper.make_tensor_value_info(data, TensorProto.FLOAT, data_shape)] if empty_axis is not None else []
    graph = helper.make_graph(nodes, name, [x], [y], initializers, value_info=info)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=9)
    checker.check_model(model)
    save(model, args.output / (name + ".onnx"))

gather_case("gather_empty_outer", [0, 1, 2, 2], 2, [0], [1], [0, 1, 1, 2], 0)
gather_case("gather_empty_inner", [1, 1, 2, 0], 2, [0], [1], [1, 1, 1, 0], 3)
gather_case("gather_empty_indices", shape, 2, [], [0], [1, 1, 0, 2])
gather_case("gather_empty_axis_and_indices", [1, 1, 0, 2], 2, [], [0], [1, 1, 0, 2], 2)
gather_case("gather_nonempty", shape, -2, [-1, 0], [2], shape)
