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

def write(name, node, output_shape, initializers=()):
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, output_shape)
    graph = helper.make_graph([node], name, [x], [y], list(initializers))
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
