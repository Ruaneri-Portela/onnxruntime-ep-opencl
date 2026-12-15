"""Build a bidirectional LSTM with a symbolic batch for EP validation."""
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sequence, batch, hidden, input_size = 26, 2, 256, 256
rng = np.random.default_rng(0)

x = helper.make_tensor_value_info(
    "X", TensorProto.FLOAT, [sequence, "batch", input_size])
y = helper.make_tensor_value_info(
    "Y", TensorProto.FLOAT, [sequence, 2, "batch", hidden])
initializers = [
    numpy_helper.from_array(
        (rng.standard_normal((2, 4 * hidden, input_size)) * 0.1).astype(np.float32), "W"),
    numpy_helper.from_array(
        (rng.standard_normal((2, 4 * hidden, hidden)) * 0.1).astype(np.float32), "R"),
    numpy_helper.from_array(
        (rng.standard_normal((2, 8 * hidden)) * 0.1).astype(np.float32), "B"),
    numpy_helper.from_array(np.zeros((2, batch, hidden), np.float32), "h0"),
    numpy_helper.from_array(np.zeros((2, batch, hidden), np.float32), "c0"),
]
node = helper.make_node(
    "LSTM", ["X", "W", "R", "B", "", "h0", "c0"], ["Y"],
    hidden_size=hidden, direction="bidirectional")
graph = helper.make_graph([node], "lstm_batch", [x], [y], initializers)
model = helper.make_model(
    graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
onnx.checker.check_model(model)
onnx.save(model, "lstm_batch.onnx")

data = np.sin(np.arange(sequence * batch * input_size) * 0.47).astype(np.float32)
data.tofile("lstm_batch_input.f32")
print("saved lstm_batch.onnx and lstm_batch_input.f32", data.shape)
