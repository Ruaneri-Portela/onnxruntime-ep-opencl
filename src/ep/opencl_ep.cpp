#define ORT_API_MANUAL_INIT
#include "onnxruntime_cxx_api.h"
#undef ORT_API_MANUAL_INIT

#include "opencl_ep/opencl_runtime.h"
#include "opencl_ep/resident_allocator.h"
#include "opencl_ep/resident_transfer.h"
#include "resident_ops.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <stdexcept>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

constexpr char kEpName[] = "OpenCLExecutionProvider";
constexpr char kEpVendor[] = "OpenCL";
bool resident_enabled() {
  const char* setting = std::getenv("OPENCL_EP_RESIDENT");
  if (!setting) setting = std::getenv("OPENCL_EP_RESIDENT_ADD_EXPERIMENT");
  return setting != nullptr && std::strcmp(setting, "1") == 0;
}
std::array<std::atomic<uint64_t>, 18> g_elementwise_compute_counts{};
std::array<std::atomic<uint64_t>, 18> g_node_compile_counts{};

struct HostAccessibleAllocator final : OrtAllocator {
  explicit HostAccessibleAllocator(const OrtMemoryInfo* memory_info)
      : OrtAllocator{}, info(memory_info) {
    version = ORT_API_VERSION;
    Alloc = allocate;
    Free = release;
    Info = get_info;
    Reserve = allocate;
    GetStats = nullptr;
    AllocOnStream = nullptr;
    Shrink = nullptr;
  }

  static void* ORT_API_CALL allocate(OrtAllocator*, size_t size) noexcept {
    return size == 0 ? nullptr : std::malloc(size);
  }
  static void ORT_API_CALL release(OrtAllocator*, void* memory) noexcept {
    std::free(memory);
  }
  static const OrtMemoryInfo* ORT_API_CALL get_info(
      const OrtAllocator* base) noexcept {
    return static_cast<const HostAccessibleAllocator*>(base)->info;
  }

  const OrtMemoryInfo* info;
};

OrtStatus* status(const OrtApi& api, OrtErrorCode code, const char* message) {
  return api.CreateStatus(code, message);
}

bool elementwise_op(const Ort::ConstNode& node,
                    opencl_ep::ElementwiseOp& op,
                    std::vector<int64_t>& lhs_shape,
                    std::vector<int64_t>& rhs_shape,
                    std::vector<int64_t>& output_shape) {
  const std::string name = node.GetOperatorType();
  if (!node.GetDomain().empty() && node.GetDomain() != "ai.onnx") {
    return false;
  }
  const int since_version = node.GetSinceVersion();
  if (name == "Add" && since_version >= 7 && since_version <= 18) {
    op = opencl_ep::ElementwiseOp::Add;
  } else if (name == "Sub" && since_version >= 7 && since_version <= 18) {
    op = opencl_ep::ElementwiseOp::Sub;
  } else if (name == "Mul" && since_version >= 7 && since_version <= 18) {
    op = opencl_ep::ElementwiseOp::Mul;
  } else if (name == "Div" && since_version >= 7 && since_version <= 18) {
    op = opencl_ep::ElementwiseOp::Div;
  } else if (name == "Sigmoid" && since_version >= 1 && since_version <= 18) {
    op = opencl_ep::ElementwiseOp::Sigmoid;
  } else {
    return false;
  }
  const auto inputs = node.GetInputs();
  const auto outputs = node.GetOutputs();
  const bool unary = op == opencl_ep::ElementwiseOp::Sigmoid;
  if (inputs.size() != (unary ? 1U : 2U) || outputs.size() != 1) {
    return false;
  }
  const auto tensor_info = [](Ort::ConstValueInfo value) {
    const auto type_info = value.TypeInfo();
    return type_info.GetONNXType() == ONNX_TYPE_TENSOR
               ? type_info.GetTensorTypeAndShapeInfo()
               : Ort::ConstTensorTypeAndShapeInfo{nullptr};
  };
  const auto lhs = tensor_info(inputs[0]);
  const auto out = tensor_info(outputs[0]);
  if (lhs == nullptr || out == nullptr ||
      lhs.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
      out.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    return false;
  }
  lhs_shape = lhs.GetShape();
  output_shape = out.GetShape();
  if (output_shape.empty() ||
      std::any_of(lhs_shape.begin(), lhs_shape.end(),
                  [](int64_t d) { return d <= 0; }) ||
      std::any_of(output_shape.begin(), output_shape.end(),
                  [](int64_t d) { return d <= 0; })) {
    return false;
  }
  if (unary) {
    if (lhs_shape.empty()) return false;
    rhs_shape = lhs_shape;
    return lhs_shape == output_shape;
  }
  {
    const auto rhs = tensor_info(inputs[1]);
    if (rhs == nullptr ||
        rhs.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
      return false;
    }
    rhs_shape = rhs.GetShape();
  }
  const size_t rank =
      std::max({lhs_shape.size(), rhs_shape.size(), output_shape.size()});
  if (rank != output_shape.size()) return false;
  lhs_shape.insert(lhs_shape.begin(), rank - lhs_shape.size(), 1);
  rhs_shape.insert(rhs_shape.begin(), rank - rhs_shape.size(), 1);
  if (std::any_of(rhs_shape.begin(), rhs_shape.end(),
                  [](int64_t d) { return d <= 0; })) {
    return false;
  }
  std::vector<int64_t> inferred(rank);
  for (size_t i = 0; i < rank; ++i) {
    if (lhs_shape[i] != rhs_shape[i] && lhs_shape[i] != 1 &&
        rhs_shape[i] != 1) {
      return false;
    }
    inferred[i] = std::max(lhs_shape[i], rhs_shape[i]);
  }
  return inferred == output_shape;
}

bool concat_node(const Ort::ConstNode& node, size_t& axis,
                 std::vector<std::vector<int64_t>>& input_shapes,
                 std::vector<size_t>& axis_lengths,
                 std::vector<int64_t>& output_shape) {
  if (node.GetOperatorType() != "Concat" ||
      (!node.GetDomain().empty() && node.GetDomain() != "ai.onnx") ||
      node.GetSinceVersion() < 4 || node.GetSinceVersion() > 18) {
    return false;
  }
  const auto inputs = node.GetInputs();
  const auto outputs = node.GetOutputs();
  if (inputs.empty() || outputs.size() != 1) return false;

  int64_t concat_axis = 0;
  bool has_axis = false;
  for (const auto& attribute : node.GetAttributes()) {
    if (attribute.GetName() == "axis") {
      Ort::ThrowOnError(attribute.GetValue(concat_axis));
      has_axis = true;
      break;
    }
  }
  if (!has_axis) return false;

  const auto get_tensor_info = [](Ort::ConstValueInfo value) {
    const auto type_info = value.TypeInfo();
    return type_info.GetONNXType() == ONNX_TYPE_TENSOR
               ? type_info.GetTensorTypeAndShapeInfo()
               : Ort::ConstTensorTypeAndShapeInfo{nullptr};
  };
  input_shapes.clear();
  axis_lengths.clear();
  for (const auto& input : inputs) {
    const auto info = get_tensor_info(input);
    if (info == nullptr ||
        info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
      return false;
    }
    auto shape = info.GetShape();
    if (shape.empty() ||
        std::any_of(shape.begin(), shape.end(),
                    [](int64_t d) { return d <= 0; })) {
      return false;
    }
    input_shapes.push_back(std::move(shape));
  }
  const size_t rank = input_shapes.front().size();
  if (std::any_of(input_shapes.begin(), input_shapes.end(),
                  [rank](const auto& shape) { return shape.size() != rank; })) {
    return false;
  }
  if (concat_axis < 0) concat_axis += static_cast<int64_t>(rank);
  if (concat_axis < 0 || static_cast<size_t>(concat_axis) >= rank) return false;
  axis = static_cast<size_t>(concat_axis);
  output_shape = input_shapes.front();
  output_shape[axis] = 0;
  for (const auto& shape : input_shapes) {
    for (size_t dim = 0; dim < rank; ++dim) {
      if (dim != axis && shape[dim] != input_shapes.front()[dim]) return false;
    }
    const auto axis_len = static_cast<uint64_t>(shape[axis]);
    if (axis_len > std::numeric_limits<size_t>::max() - output_shape[axis]) {
      return false;
    }
    output_shape[axis] += shape[axis];
    axis_lengths.push_back(static_cast<size_t>(shape[axis]));
  }
  const auto output_info = get_tensor_info(outputs[0]);
  return output_info != nullptr &&
         output_info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
         output_info.GetShape() == output_shape;
}

bool split_node(const Ort::ConstNode& node, size_t& axis,
                std::vector<int64_t>& input_shape,
                std::vector<std::vector<int64_t>>& output_shapes) {
  if (node.GetOperatorType() != "Split" ||
      (!node.GetDomain().empty() && node.GetDomain() != "ai.onnx") ||
      node.GetSinceVersion() < 2 || node.GetSinceVersion() > 18) {
    return false;
  }
  const auto inputs = node.GetInputs();
  const auto outputs = node.GetOutputs();
  if ((inputs.size() != 1 && inputs.size() != 2) || outputs.size() < 2) {
    return false;
  }
  int64_t split_axis = 0;
  for (const auto& attribute : node.GetAttributes()) {
    if (attribute.GetName() == "axis") {
      Ort::ThrowOnError(attribute.GetValue(split_axis));
      break;
    }
  }
  const auto tensor_info = [](Ort::ConstValueInfo value) {
    const auto type_info = value.TypeInfo();
    return type_info.GetONNXType() == ONNX_TYPE_TENSOR
               ? type_info.GetTensorTypeAndShapeInfo()
               : Ort::ConstTensorTypeAndShapeInfo{nullptr};
  };
  const auto input_info = tensor_info(inputs[0]);
  if (input_info == nullptr ||
      input_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    return false;
  }
  input_shape = input_info.GetShape();
  if (input_shape.empty() ||
      std::any_of(input_shape.begin(), input_shape.end(),
                  [](int64_t dimension) { return dimension <= 0; })) {
    return false;
  }
  const auto rank = static_cast<int64_t>(input_shape.size());
  if (split_axis < 0) split_axis += rank;
  if (split_axis < 0 || split_axis >= rank) return false;
  axis = static_cast<size_t>(split_axis);
  std::vector<int64_t> requested_sizes;
  if (inputs.size() == 2) {
    if (node.GetSinceVersion() < 13 || !inputs[1].IsConstantInitializer()) {
      return false;
    }
    Ort::ConstValue sizes_value{nullptr};
    const auto sizes_status = inputs[1].GetInitializer(sizes_value);
    if (!sizes_status.IsOK() || sizes_value == nullptr) return false;
    const auto sizes_info = sizes_value.GetTensorTypeAndShapeInfo();
    if (sizes_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ||
        sizes_info.GetShape().size() != 1 ||
        sizes_info.GetElementCount() != outputs.size()) {
      return false;
    }
    const int64_t* sizes_data = sizes_value.GetTensorData<int64_t>();
    requested_sizes.assign(sizes_data,
                           sizes_data + sizes_info.GetElementCount());
  }
  output_shapes.clear();
  int64_t split_total = 0;
  for (size_t output_index = 0; output_index < outputs.size(); ++output_index) {
    const auto& output = outputs[output_index];
    const auto output_info = tensor_info(output);
    if (output_info == nullptr ||
        output_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
      return false;
    }
    auto shape = output_info.GetShape();
    if (shape.size() != input_shape.size() ||
        std::any_of(shape.begin(), shape.end(),
                    [](int64_t dimension) { return dimension <= 0; })) {
      return false;
    }
    for (size_t dim = 0; dim < shape.size(); ++dim) {
      if (dim != axis && shape[dim] != input_shape[dim]) return false;
    }
    if (!requested_sizes.empty() &&
        (requested_sizes[output_index] <= 0 ||
         shape[axis] != requested_sizes[output_index])) {
      return false;
    }
    if (shape[axis] > std::numeric_limits<int64_t>::max() - split_total) {
      return false;
    }
    split_total += shape[axis];
    output_shapes.push_back(std::move(shape));
  }
  return split_total == input_shape[axis];
}

bool resize_nearest_node(const Ort::ConstNode& node,
                         std::vector<int64_t>& input_shape,
                         std::vector<int64_t>& output_shape,
                         float& scale_height, float& scale_width) {
  if (node.GetOperatorType() != "Resize" ||
      (!node.GetDomain().empty() && node.GetDomain() != "ai.onnx") ||
      node.GetSinceVersion() < 11 || node.GetSinceVersion() > 19) {
    return false;
  }
  const auto inputs = node.GetInputs();
  const auto outputs = node.GetOutputs();
  if (inputs.size() != 3 || outputs.size() != 1 ||
      !inputs[2].IsConstantInitializer()) {
    return false;
  }
  bool supported_attributes = true;
  for (const auto& attribute : node.GetAttributes()) {
    const auto name = attribute.GetName();
    if (name == "mode") {
      std::string value;
      Ort::ThrowOnError(attribute.GetValue(value));
      supported_attributes &= value == "nearest";
    } else if (name == "coordinate_transformation_mode") {
      std::string value;
      Ort::ThrowOnError(attribute.GetValue(value));
      supported_attributes &= value == "asymmetric";
    } else if (name == "nearest_mode") {
      std::string value;
      Ort::ThrowOnError(attribute.GetValue(value));
      supported_attributes &= value == "floor";
    } else if (name == "antialias" || name == "exclude_outside") {
      int64_t value = 0;
      Ort::ThrowOnError(attribute.GetValue(value));
      supported_attributes &= value == 0;
    } else if (name == "keep_aspect_ratio_policy") {
      std::string value;
      Ort::ThrowOnError(attribute.GetValue(value));
      supported_attributes &= value == "stretch";
    } else if (name == "extrapolation_value") {
      float value = 0.0F;
      Ort::ThrowOnError(attribute.GetValue(value));
      supported_attributes &= value == 0.0F;
    }
  }
  if (!supported_attributes) return false;

  const auto get_tensor_info = [](Ort::ConstValueInfo value) {
    const auto type_info = value.TypeInfo();
    return type_info.GetONNXType() == ONNX_TYPE_TENSOR
               ? type_info.GetTensorTypeAndShapeInfo()
               : Ort::ConstTensorTypeAndShapeInfo{nullptr};
  };
  const auto input_info = get_tensor_info(inputs[0]);
  const auto output_info = get_tensor_info(outputs[0]);
  if (input_info == nullptr || output_info == nullptr ||
      input_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
      output_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    return false;
  }
  input_shape = input_info.GetShape();
  output_shape = output_info.GetShape();
  if (input_shape.size() != 4 || output_shape.size() != 4 ||
      std::any_of(input_shape.begin(), input_shape.end(),
                  [](int64_t dim) { return dim <= 0; }) ||
      std::any_of(output_shape.begin(), output_shape.end(),
                  [](int64_t dim) { return dim <= 0; }) ||
      input_shape[0] != output_shape[0] ||
      input_shape[1] != output_shape[1]) {
    return false;
  }
  Ort::ConstValue scales{nullptr};
  const auto initializer_status = inputs[2].GetInitializer(scales);
  if (!initializer_status.IsOK() || scales == nullptr) return false;
  const auto scale_info = scales.GetTensorTypeAndShapeInfo();
  if (scale_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
      scale_info.GetShape() != std::vector<int64_t>{4}) {
    return false;
  }
  const float* scale_data = scales.GetTensorData<float>();
  if (scale_data[0] != 1.0F || scale_data[1] != 1.0F ||
      !std::isfinite(scale_data[2]) || !std::isfinite(scale_data[3]) ||
      scale_data[2] <= 0.0F || scale_data[3] <= 0.0F ||
      std::floor(static_cast<double>(input_shape[2]) * scale_data[2]) !=
          static_cast<double>(output_shape[2]) ||
      std::floor(static_cast<double>(input_shape[3]) * scale_data[3]) !=
          static_cast<double>(output_shape[3])) {
    return false;
  }
  scale_height = scale_data[2];
  scale_width = scale_data[3];
  return true;
}

bool softmax_node(const Ort::ConstNode& node,
                  std::vector<int64_t>& input_shape, size_t& axis) {
  if (node.GetOperatorType() != "Softmax" ||
      (!node.GetDomain().empty() && node.GetDomain() != "ai.onnx") ||
      node.GetSinceVersion() < 13 || node.GetSinceVersion() > 18) {
    return false;
  }
  const auto inputs = node.GetInputs();
  const auto outputs = node.GetOutputs();
  if (inputs.size() != 1 || outputs.size() != 1) return false;
  const auto get_tensor = [](Ort::ConstValueInfo value) {
    const auto type = value.TypeInfo();
    return type.GetONNXType() == ONNX_TYPE_TENSOR
               ? type.GetTensorTypeAndShapeInfo()
               : Ort::ConstTensorTypeAndShapeInfo{nullptr};
  };
  const auto input_info = get_tensor(inputs[0]);
  const auto output_info = get_tensor(outputs[0]);
  if (input_info == nullptr || output_info == nullptr ||
      input_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
      output_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    return false;
  }
  input_shape = input_info.GetShape();
  if (input_shape.empty() ||
      std::any_of(input_shape.begin(), input_shape.end(),
                  [](int64_t dim) { return dim <= 0; }) ||
      output_info.GetShape() != input_shape) {
    return false;
  }
  int64_t softmax_axis = -1;
  for (const auto& attribute : node.GetAttributes()) {
    if (attribute.GetName() == "axis") {
      Ort::ThrowOnError(attribute.GetValue(softmax_axis));
    }
  }
  if (softmax_axis < 0) {
    softmax_axis += static_cast<int64_t>(input_shape.size());
  }
  if (softmax_axis < 0 ||
      softmax_axis >= static_cast<int64_t>(input_shape.size())) {
    return false;
  }
  axis = static_cast<size_t>(softmax_axis);
  return true;
}

bool reshape_node(const Ort::ConstNode& node,
                  std::vector<int64_t>& input_shape,
                  std::vector<int64_t>& output_shape,
                  std::vector<int64_t>& target_shape) {
  if (node.GetOperatorType() != "Reshape" ||
      (!node.GetDomain().empty() && node.GetDomain() != "ai.onnx") ||
      node.GetSinceVersion() < 5 || node.GetSinceVersion() > 18) {
    return false;
  }
  const auto inputs = node.GetInputs();
  const auto outputs = node.GetOutputs();
  if (inputs.size() != 2 || outputs.size() != 1 ||
      !inputs[1].IsConstantInitializer()) {
    return false;
  }
  int64_t allowzero = 0;
  for (const auto& attribute : node.GetAttributes()) {
    if (attribute.GetName() == "allowzero") {
      Ort::ThrowOnError(attribute.GetValue(allowzero));
    }
  }
  if (allowzero != 0 && allowzero != 1) return false;
  const auto get_tensor = [](Ort::ConstValueInfo value) {
    const auto type = value.TypeInfo();
    return type.GetONNXType() == ONNX_TYPE_TENSOR
               ? type.GetTensorTypeAndShapeInfo()
               : Ort::ConstTensorTypeAndShapeInfo{nullptr};
  };
  const auto input_info = get_tensor(inputs[0]);
  const auto output_info = get_tensor(outputs[0]);
  if (input_info == nullptr || output_info == nullptr ||
      input_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
      output_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    return false;
  }
  input_shape = input_info.GetShape();
  output_shape = output_info.GetShape();
  if (input_shape.empty() || output_shape.empty() ||
      std::any_of(input_shape.begin(), input_shape.end(),
                  [](int64_t dim) { return dim <= 0; }) ||
      std::any_of(output_shape.begin(), output_shape.end(),
                  [](int64_t dim) { return dim <= 0; })) {
    return false;
  }
  Ort::ConstValue target{nullptr};
  const auto target_status = inputs[1].GetInitializer(target);
  if (!target_status.IsOK() || target == nullptr) return false;
  const auto target_info = target.GetTensorTypeAndShapeInfo();
  if (target_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ||
      target_info.GetShape().size() != 1 ||
      target_info.GetElementCount() != output_shape.size()) {
    return false;
  }
  const int64_t* target_data = target.GetTensorData<int64_t>();
  target_shape.assign(target_data, target_data + target_info.GetElementCount());
  if (allowzero != 0 &&
      std::find(target_shape.begin(), target_shape.end(), int64_t{0}) !=
          target_shape.end()) {
    return false;
  }
  size_t input_count = 1;
  for (const auto dim : input_shape) {
    if (static_cast<uint64_t>(dim) >
        std::numeric_limits<size_t>::max() / input_count) {
      return false;
    }
    input_count *= static_cast<size_t>(dim);
  }
  size_t known_count = 1;
  size_t inferred_index = target_shape.size();
  std::vector<int64_t> resolved_shape = target_shape;
  for (size_t i = 0; i < resolved_shape.size(); ++i) {
    int64_t dim = resolved_shape[i];
    if (dim == 0) {
      if (i >= input_shape.size()) return false;
      dim = input_shape[i];
      resolved_shape[i] = dim;
    } else if (dim == -1) {
      if (inferred_index != target_shape.size()) return false;
      inferred_index = i;
      continue;
    } else if (dim < 0) {
      return false;
    }
    if (static_cast<uint64_t>(dim) >
        std::numeric_limits<size_t>::max() / known_count) {
      return false;
    }
    known_count *= static_cast<size_t>(dim);
  }
  if (inferred_index != target_shape.size()) {
    if (known_count == 0 || input_count % known_count != 0 ||
        input_count / known_count >
            static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
      return false;
    }
    resolved_shape[inferred_index] =
        static_cast<int64_t>(input_count / known_count);
  } else if (known_count != input_count) {
    return false;
  }
  return resolved_shape == output_shape;
}

bool transpose_node(const Ort::ConstNode& node,
                    std::vector<int64_t>& input_shape,
                    std::vector<int64_t>& output_shape,
                    std::vector<size_t>& permutation) {
  if (node.GetOperatorType() != "Transpose" ||
      (!node.GetDomain().empty() && node.GetDomain() != "ai.onnx") ||
      node.GetSinceVersion() < 1 || node.GetSinceVersion() > 18) {
    return false;
  }
  const auto inputs = node.GetInputs();
  const auto outputs = node.GetOutputs();
  if (inputs.size() != 1 || outputs.size() != 1) return false;
  const auto get_tensor = [](Ort::ConstValueInfo value) {
    const auto type = value.TypeInfo();
    return type.GetONNXType() == ONNX_TYPE_TENSOR
               ? type.GetTensorTypeAndShapeInfo()
               : Ort::ConstTensorTypeAndShapeInfo{nullptr};
  };
  const auto input_info = get_tensor(inputs[0]);
  const auto output_info = get_tensor(outputs[0]);
  if (input_info == nullptr || output_info == nullptr ||
      input_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
      output_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    return false;
  }
  input_shape = input_info.GetShape();
  output_shape = output_info.GetShape();
  const size_t rank = input_shape.size();
  if (rank == 0 || rank > 8 || output_shape.size() != rank ||
      std::any_of(input_shape.begin(), input_shape.end(),
                  [](int64_t dim) { return dim <= 0; })) {
    return false;
  }
  std::vector<int64_t> perm;
  bool has_perm = false;
  for (const auto& attribute : node.GetAttributes()) {
    if (attribute.GetName() == "perm") {
      Ort::ThrowOnError(attribute.GetValueArray(perm));
      has_perm = true;
      break;
    }
  }
  if (!has_perm) {
    perm.resize(rank);
    for (size_t i = 0; i < rank; ++i) {
      perm[i] = static_cast<int64_t>(rank - i - 1);
    }
  }
  if (perm.size() != rank) return false;
  std::vector<bool> seen(rank, false);
  permutation.clear();
  permutation.reserve(rank);
  for (size_t i = 0; i < rank; ++i) {
    if (perm[i] < 0 || static_cast<size_t>(perm[i]) >= rank ||
        seen[static_cast<size_t>(perm[i])]) {
      return false;
    }
    seen[static_cast<size_t>(perm[i])] = true;
    permutation.push_back(static_cast<size_t>(perm[i]));
    if (output_shape[i] != input_shape[permutation.back()]) return false;
  }
  return true;
}

bool unsqueeze_node(const Ort::ConstNode& node,
                    std::vector<int64_t>& input_shape,
                    std::vector<int64_t>& output_shape,
                    std::vector<int64_t>& axes) {
  if (node.GetOperatorType() != "Unsqueeze" ||
      (!node.GetDomain().empty() && node.GetDomain() != "ai.onnx") ||
      node.GetSinceVersion() < 13 || node.GetSinceVersion() > 18) {
    return false;
  }
  const auto inputs = node.GetInputs();
  const auto outputs = node.GetOutputs();
  if (inputs.size() != 2 || outputs.size() != 1 ||
      !inputs[1].IsConstantInitializer()) {
    return false;
  }
  const auto get_tensor = [](Ort::ConstValueInfo value) {
    const auto type = value.TypeInfo();
    return type.GetONNXType() == ONNX_TYPE_TENSOR
               ? type.GetTensorTypeAndShapeInfo()
               : Ort::ConstTensorTypeAndShapeInfo{nullptr};
  };
  const auto input_info = get_tensor(inputs[0]);
  const auto output_info = get_tensor(outputs[0]);
  if (input_info == nullptr || output_info == nullptr ||
      input_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
      output_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    return false;
  }
  input_shape = input_info.GetShape();
  output_shape = output_info.GetShape();
  if (input_shape.empty() || output_shape.size() <= input_shape.size() ||
      output_shape.size() > 8 ||
      std::any_of(input_shape.begin(), input_shape.end(),
                  [](int64_t dim) { return dim <= 0; }) ||
      std::any_of(output_shape.begin(), output_shape.end(),
                  [](int64_t dim) { return dim <= 0; })) {
    return false;
  }
  Ort::ConstValue axes_tensor{nullptr};
  const auto axes_status = inputs[1].GetInitializer(axes_tensor);
  if (!axes_status.IsOK() || axes_tensor == nullptr) {
    return false;
  }
  const auto axes_info = axes_tensor.GetTensorTypeAndShapeInfo();
  if (axes_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ||
      axes_info.GetShape().size() != 1 ||
      axes_info.GetElementCount() != output_shape.size() - input_shape.size()) {
    return false;
  }
  const int64_t* axes_data = axes_tensor.GetTensorData<int64_t>();
  axes.assign(axes_data, axes_data + axes_info.GetElementCount());
  std::vector<bool> inserted(output_shape.size(), false);
  for (auto& axis : axes) {
    if (axis < 0) axis += static_cast<int64_t>(output_shape.size());
    if (axis < 0 || axis >= static_cast<int64_t>(output_shape.size()) ||
      inserted[static_cast<size_t>(axis)]) {
      return false;
    }
    inserted[static_cast<size_t>(axis)] = true;
  }
  size_t input_dim = 0;
  for (size_t output_dim = 0; output_dim < output_shape.size(); ++output_dim) {
    if (inserted[output_dim]) {
        if (output_shape[output_dim] != 1) {
        return false;
      }
    } else if (input_dim >= input_shape.size() ||
               output_shape[output_dim] != input_shape[input_dim++]) {
      return false;
    }
  }
  return input_dim == input_shape.size();
}

bool pool2d_node(const Ort::ConstNode& node, bool average,
                    std::vector<int64_t>& input_shape,
                    std::vector<int64_t>& output_shape,
                    std::vector<int64_t>& kernel,
                    std::vector<int64_t>& strides,
                    std::vector<int64_t>& pads,
                    bool& count_include_pad) {
  if (node.GetOperatorType() != (average ? "AveragePool" : "MaxPool") ||
      (!node.GetDomain().empty() && node.GetDomain() != "ai.onnx") ||
      node.GetSinceVersion() < (average ? 7 : 8) ||
      node.GetSinceVersion() > 18) {
    return false;
  }
  const auto inputs = node.GetInputs();
  const auto outputs = node.GetOutputs();
  if (inputs.size() != 1 || outputs.size() != 1) return false;
  const auto read_ints = [&node](const char* name,
                                  std::vector<int64_t>& values) {
    for (const auto& attribute : node.GetAttributes()) {
      if (attribute.GetName() == name) {
        Ort::ThrowOnError(attribute.GetValueArray(values));
        return true;
      }
    }
    return false;
  };
  const auto read_int = [&node](const char* name, int64_t default_value) {
    for (const auto& attribute : node.GetAttributes()) {
      if (attribute.GetName() == name) {
        int64_t value = 0;
        Ort::ThrowOnError(attribute.GetValue(value));
        return value;
      }
    }
    return default_value;
  };
  for (const auto& attribute : node.GetAttributes()) {
    if (attribute.GetName() == "auto_pad") {
      std::string auto_pad;
      Ort::ThrowOnError(attribute.GetValue(auto_pad));
      if (auto_pad != "NOTSET") return false;
    }
  }
  if (read_int("ceil_mode", 0) != 0 ||
      (!average && read_int("storage_order", 0) != 0)) {
    return false;
  }
  count_include_pad = average && read_int("count_include_pad", 0) != 0;
  if (!read_ints("kernel_shape", kernel) || kernel.size() != 2) return false;
  if (!read_ints("strides", strides)) strides = {1, 1};
  if (strides.size() != 2) return false;
  if (!read_ints("pads", pads)) pads = {0, 0, 0, 0};
  if (pads.size() != 4) return false;
  if (!average) {
    std::vector<int64_t> dilations;
    if (!read_ints("dilations", dilations)) dilations = {1, 1};
    if (dilations != std::vector<int64_t>{1, 1}) return false;
  }
  if (std::any_of(kernel.begin(), kernel.end(),
                  [](int64_t d) { return d <= 0; }) ||
      std::any_of(strides.begin(), strides.end(),
                  [](int64_t d) { return d <= 0; }) ||
      std::any_of(pads.begin(), pads.end(),
                  [](int64_t d) { return d < 0; })) {
    return false;
  }

  const auto tensor_info = [](Ort::ConstValueInfo value) {
    const auto type_info = value.TypeInfo();
    return type_info.GetONNXType() == ONNX_TYPE_TENSOR
               ? type_info.GetTensorTypeAndShapeInfo()
               : Ort::ConstTensorTypeAndShapeInfo{nullptr};
  };
  const auto input_info = tensor_info(inputs[0]);
  const auto output_info = tensor_info(outputs[0]);
  if (input_info == nullptr || output_info == nullptr ||
      input_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
      output_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    return false;
  }
  input_shape = input_info.GetShape();
  output_shape = output_info.GetShape();
  if (input_shape.size() != 4 || output_shape.size() != 4 ||
      std::any_of(input_shape.begin(), input_shape.end(),
                  [](int64_t d) { return d <= 0; }) ||
      std::any_of(output_shape.begin(), output_shape.end(),
                  [](int64_t d) { return d <= 0; })) {
    return false;
  }
  for (size_t i = 0; i < 2; ++i) {
    const int64_t input_dim = input_shape[i + 2];
    if (pads[i] > std::numeric_limits<int64_t>::max() - input_dim ||
        pads[i + 2] >
            std::numeric_limits<int64_t>::max() - input_dim - pads[i]) {
      return false;
    }
    const int64_t padded = input_dim + pads[i] + pads[i + 2];
    if (padded < kernel[i]) return false;
    const int64_t expected =
        (padded - kernel[i]) / strides[i] + 1;
    if (output_shape[i + 2] != expected) return false;
  }
  return output_shape[0] == input_shape[0] &&
         output_shape[1] == input_shape[1];
}

bool conv2d_node(const Ort::ConstNode& node,
                 std::vector<int64_t>& input_shape,
                 std::vector<int64_t>& weight_shape,
                 std::vector<int64_t>& output_shape,
                 std::vector<int64_t>& strides,
                 std::vector<int64_t>& pads,
                 std::vector<int64_t>& dilations, int64_t& groups,
                 bool& has_bias) {
  if (node.GetOperatorType() != "Conv" ||
      (!node.GetDomain().empty() && node.GetDomain() != "ai.onnx") ||
      node.GetSinceVersion() < 1 || node.GetSinceVersion() > 18) {
    return false;
  }
  const auto inputs = node.GetInputs();
  const auto outputs = node.GetOutputs();
  if ((inputs.size() != 2 && inputs.size() != 3) || outputs.size() != 1) {
    return false;
  }
  has_bias = inputs.size() == 3 && !inputs[2].GetName().empty();
  const auto read_ints = [&node](const char* name,
                                 std::vector<int64_t>& values) {
    for (const auto& attribute : node.GetAttributes()) {
      if (attribute.GetName() == name) {
        Ort::ThrowOnError(attribute.GetValueArray(values));
        return true;
      }
    }
    return false;
  };
  const auto read_int = [&node](const char* name, int64_t default_value) {
    for (const auto& attribute : node.GetAttributes()) {
      if (attribute.GetName() == name) {
        int64_t value = 0;
        Ort::ThrowOnError(attribute.GetValue(value));
        return value;
      }
    }
    return default_value;
  };
  for (const auto& attribute : node.GetAttributes()) {
    if (attribute.GetName() == "auto_pad") {
      std::string auto_pad;
      Ort::ThrowOnError(attribute.GetValue(auto_pad));
      if (auto_pad != "NOTSET") return false;
    }
  }
  strides = {1, 1};
  dilations = {1, 1};
  pads = {0, 0, 0, 0};
  std::vector<int64_t> values;
  if (read_ints("strides", values)) strides = std::move(values);
  values.clear();
  if (read_ints("dilations", values)) dilations = std::move(values);
  values.clear();
  if (read_ints("pads", values)) pads = std::move(values);
  groups = read_int("group", 1);
  if (strides.size() != 2 || dilations.size() != 2 || pads.size() != 4 ||
      groups <= 0 ||
      std::any_of(strides.begin(), strides.end(),
                  [](int64_t value) { return value <= 0; }) ||
      std::any_of(dilations.begin(), dilations.end(),
                  [](int64_t value) { return value <= 0; }) ||
      std::any_of(pads.begin(), pads.end(),
                  [](int64_t value) { return value < 0; })) {
    return false;
  }
  const auto tensor_info = [](Ort::ConstValueInfo value) {
    const auto type_info = value.TypeInfo();
    return type_info.GetONNXType() == ONNX_TYPE_TENSOR
               ? type_info.GetTensorTypeAndShapeInfo()
               : Ort::ConstTensorTypeAndShapeInfo{nullptr};
  };
  const auto x_info = tensor_info(inputs[0]);
  const auto w_info = tensor_info(inputs[1]);
  const auto y_info = tensor_info(outputs[0]);
  if (x_info == nullptr || w_info == nullptr || y_info == nullptr ||
      x_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
      w_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
      y_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    return false;
  }
  input_shape = x_info.GetShape();
  weight_shape = w_info.GetShape();
  output_shape = y_info.GetShape();
  if (input_shape.size() != 4 || weight_shape.size() != 4 ||
      output_shape.size() != 4 ||
      std::any_of(input_shape.begin(), input_shape.end(),
                  [](int64_t d) { return d <= 0; }) ||
      std::any_of(weight_shape.begin(), weight_shape.end(),
                  [](int64_t d) { return d <= 0; }) ||
      std::any_of(output_shape.begin(), output_shape.end(),
                  [](int64_t d) { return d <= 0; }) ||
      weight_shape[0] % groups != 0 ||
      input_shape[1] != weight_shape[1] * groups ||
      (has_bias &&
       (tensor_info(inputs[2]) == nullptr ||
        tensor_info(inputs[2]).GetElementType() !=
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        tensor_info(inputs[2]).GetShape() !=
            std::vector<int64_t>{weight_shape[0]}))) {
    return false;
  }
  if (read_ints("kernel_shape", values) &&
      values != std::vector<int64_t>{weight_shape[2], weight_shape[3]}) {
    return false;
  }
  if (input_shape[0] != output_shape[0] ||
      weight_shape[0] != output_shape[1]) {
    return false;
  }
  for (size_t spatial = 0; spatial < 2; ++spatial) {
    const int64_t kernel_extent =
        dilations[spatial] * (weight_shape[spatial + 2] - 1) + 1;
    const int64_t padded =
        input_shape[spatial + 2] + pads[spatial] + pads[spatial + 2];
    if (padded < kernel_extent ||
        output_shape[spatial + 2] !=
            (padded - kernel_extent) / strides[spatial] + 1) {
      return false;
    }
  }
  return true;
}

bool silu_fusion(const Ort::ConstNode& sigmoid, const Ort::ConstNode& mul,
                 std::vector<int64_t>& shape) {
  if (sigmoid.GetOperatorType() != "Sigmoid" ||
      mul.GetOperatorType() != "Mul" ||
      (!sigmoid.GetDomain().empty() && sigmoid.GetDomain() != "ai.onnx") ||
      (!mul.GetDomain().empty() && mul.GetDomain() != "ai.onnx") ||
      sigmoid.GetSinceVersion() < 1 || sigmoid.GetSinceVersion() > 18 ||
      mul.GetSinceVersion() < 7 || mul.GetSinceVersion() > 18) {
    return false;
  }
  const auto sigmoid_inputs = sigmoid.GetInputs();
  const auto sigmoid_outputs = sigmoid.GetOutputs();
  const auto mul_inputs = mul.GetInputs();
  const auto mul_outputs = mul.GetOutputs();
  if (sigmoid_inputs.size() != 1 || sigmoid_outputs.size() != 1 ||
      mul_inputs.size() != 2 || mul_outputs.size() != 1) {
    return false;
  }
  const std::string original_name = sigmoid_inputs[0].GetName();
  const std::string sigmoid_output_name = sigmoid_outputs[0].GetName();
  const bool has_original =
      mul_inputs[0].GetName() == original_name ||
      mul_inputs[1].GetName() == original_name;
  const bool has_sigmoid =
      mul_inputs[0].GetName() == sigmoid_output_name ||
      mul_inputs[1].GetName() == sigmoid_output_name;
  if (!has_original || !has_sigmoid) return false;

  const auto consumers = sigmoid_outputs[0].GetConsumers();
  if (consumers.size() != 1 || consumers[0].node.GetId() != mul.GetId()) {
    return false;
  }
  const auto type = sigmoid_inputs[0].TypeInfo();
  const auto output_type = mul_outputs[0].TypeInfo();
  if (type.GetONNXType() != ONNX_TYPE_TENSOR ||
      output_type.GetONNXType() != ONNX_TYPE_TENSOR) {
    return false;
  }
  const auto input_tensor = type.GetTensorTypeAndShapeInfo();
  const auto output_tensor = output_type.GetTensorTypeAndShapeInfo();
  if (input_tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
      output_tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    return false;
  }
  shape = input_tensor.GetShape();
  return !shape.empty() && shape == output_tensor.GetShape() &&
         std::all_of(shape.begin(), shape.end(),
                     [](int64_t dimension) { return dimension > 0; });
}

class OpenClFactory;

// Bind constant Q/DQ parameters to the lifetime of the compiled partition.
// The in-order queue also orders the first Conv after its two DQ kernels.
struct ResidentConvConstants {
  using Buffer = std::unique_ptr<_cl_mem, decltype(&opencl_ep::release_resident_buffer)>;
  Buffer weights{nullptr,opencl_ep::release_resident_buffer};
  Buffer bias{nullptr,opencl_ep::release_resident_buffer};
  opencl_ep::ResidentOp weight_op, bias_op;
  std::once_flag ready;
  size_t activation{}, arity{};

  void prepare(const opencl_ep::DeviceInfo& device, Ort::KernelContext& ctx) {
    std::call_once(ready, [&] {
      const auto decode = [&](const opencl_ep::ResidentOp& plan, Buffer& target) {
        target.reset(opencl_ep::allocate_resident_buffer(device,plan.global*sizeof(float)));
        std::vector<cl_mem> args;
        for (auto slot : plan.slots)
          args.push_back(static_cast<cl_mem>(const_cast<void*>(ctx.GetInput(slot).GetTensorRawData())));
        args.push_back(target.get());
        opencl_ep::dispatch_resident(device,plan.source,args,plan.global,0);
      };
      decode(weight_op,weights);
      decode(bias_op,bias);
    });
  }
};

// Metadata tensors are usually host values, but a mixed CPU/OpenCL boundary
// can leave them in device memory. Read either representation.
static void read_host_metadata(const opencl_ep::DeviceInfo& device,
                               Ort::ConstValue value, void* out,
                               std::size_t bytes) {
  const void* raw = value.GetTensorRawData();
  if (opencl_ep::is_resident_buffer(
          device, static_cast<cl_mem>(const_cast<void*>(raw)))) {
    opencl_ep::read_resident_buffer(
        device, static_cast<cl_mem>(const_cast<void*>(raw)), out, bytes);
  } else {
    std::memcpy(out, raw, bytes);
  }
}

// Structural Conv support independent of concrete dimensions. The kernel is
// built from the real shapes on first execution, so dynamic OCR batches work.
static bool dynamic_conv_node(const Ort::ConstNode& node,
                              std::vector<int64_t>& weight_shape,
                              std::vector<int64_t>& strides,
                              std::vector<int64_t>& pads,
                              std::vector<int64_t>& dilations,
                              int64_t& groups, bool& has_bias) {
  if (node.GetOperatorType() != "Conv" ||
      (!node.GetDomain().empty() && node.GetDomain() != "ai.onnx") ||
      node.GetSinceVersion() < 1 || node.GetSinceVersion() > 18)
    return false;
  const auto inputs = node.GetInputs();
  const auto outputs = node.GetOutputs();
  if ((inputs.size() != 2 && inputs.size() != 3) || outputs.size() != 1 ||
      !inputs[0] || !inputs[1] || !outputs[0])
    return false;
  has_bias = inputs.size() == 3 && inputs[2] != nullptr &&
             !inputs[2].GetName().empty();
  strides = {1, 1};
  dilations = {1, 1};
  pads = {0, 0, 0, 0};
  groups = 1;
  for (const auto& attribute : node.GetAttributes()) {
    const auto name = attribute.GetName();
    if (name == "auto_pad") {
      std::string value;
      Ort::ThrowOnError(attribute.GetValue(value));
      if (value != "NOTSET") return false;
    } else if (name == "strides") {
      Ort::ThrowOnError(attribute.GetValueArray(strides));
    } else if (name == "dilations") {
      Ort::ThrowOnError(attribute.GetValueArray(dilations));
    } else if (name == "pads") {
      Ort::ThrowOnError(attribute.GetValueArray(pads));
    } else if (name == "group") {
      Ort::ThrowOnError(attribute.GetValue(groups));
    }
  }
  if (strides.size() != 2 || dilations.size() != 2 || pads.size() != 4 ||
      groups <= 0)
    return false;
  const auto tensor = [](const Ort::ConstValueInfo& value) {
    return value.TypeInfo().GetTensorTypeAndShapeInfo();
  };
  const auto x = tensor(inputs[0]);
  const auto w = tensor(inputs[1]);
  const auto y = tensor(outputs[0]);
  constexpr auto fp = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  if (x.GetElementType() != fp || w.GetElementType() != fp ||
      y.GetElementType() != fp)
    return false;
  const auto x_shape = x.GetShape();
  const auto w_shape = w.GetShape();
  if (x_shape.size() != 4 || w_shape.size() != 4 ||
      y.GetShape().size() != 4)
    return false;
  for (auto d : w_shape)
    if (d <= 0) return false;
  if (x_shape[1] > 0 && x_shape[1] != w_shape[1] * groups) return false;
  if (has_bias) {
    const auto b = tensor(inputs[2]);
    if (b.GetElementType() != fp ||
        b.GetShape() != std::vector<int64_t>{w_shape[0]})
      return false;
  }
  weight_shape = w_shape;
  return true;
}

// Structural Gemm/MatMul support independent of concrete dimensions, so the
// kernel can be specialized at run time when shapes are dynamic.
static bool dynamic_gemm_enabled() {
  const char* setting = std::getenv("OPENCL_EP_DYNAMIC");
  return setting == nullptr || std::string(setting) != "0";
}

static bool dynamic_lstm_node(const Ort::ConstNode& node,
                              std::size_t* input_size) {
  const auto reject = [&](const char* reason) {
    if (node.GetOperatorType() == "LSTM" && std::getenv("OPENCL_EP_TRACE"))
      std::fprintf(stderr, "LSTM capability rejected (%s): %s\n", reason,
                   node.GetName().c_str());
    return false;
  };
  if (node.GetOperatorType() != "LSTM" ||
      (!node.GetDomain().empty() && node.GetDomain() != "ai.onnx"))
    return reject("operator/domain");
  const auto inputs = node.GetInputs();
  const auto outputs = node.GetOutputs();
  if (inputs.size() < 6 || inputs.size() > 7 || outputs.empty() || !outputs[0])
    return reject("input/output count");
  for (int i = 0; i < 4; ++i)
    if (!inputs[static_cast<size_t>(i)]) return reject("required input missing");
  const size_t h = inputs.size() - 2;
  if (inputs[h] == nullptr || inputs[h + 1] == nullptr)
    return reject("initial state missing");
  const auto tensor = [](const Ort::ConstValueInfo& value) {
    return value.TypeInfo().GetTensorTypeAndShapeInfo();
  };
  constexpr auto fp = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  const auto x = tensor(inputs[0]);
  const auto w = tensor(inputs[1]);
  const auto r = tensor(inputs[2]);
  const auto b = tensor(inputs[3]);
  if (x.GetElementType() != fp || w.GetElementType() != fp ||
      r.GetElementType() != fp || b.GetElementType() != fp)
    return reject("input element type");
  const auto xs = x.GetShape();
  const auto ws = w.GetShape();
  const auto rs = r.GetShape();
  const auto bs = b.GetShape();
  if (xs.size() != 3 || ws.size() != 3 || rs.size() != 3 || bs.size() != 2)
    return reject("input rank");
  if (ws[0] != 2 || ws[1] != 1024 || rs[0] != 2 || rs[1] != 1024 ||
      rs[2] != 256 || bs[0] != 2 || bs[1] != 2048)
    return reject("weight/bias dimensions");
  if ((xs[0] > 0 && xs[0] != 26) || (xs[2] > 0 && xs[2] != ws[2]) ||
      (ws[2] != 256 && ws[2] != 512))
    return reject("sequence/input dimensions");
  const auto hs = tensor(inputs[h]).GetShape();
  const auto cs = tensor(inputs[h + 1]).GetShape();
  if (hs.size() != 3 || cs.size() != 3 ||
      (hs[0] > 0 && hs[0] != 2) || (cs[0] > 0 && cs[0] != 2) ||
      (hs[2] > 0 && hs[2] != 256) || (cs[2] > 0 && cs[2] != 256) ||
      (hs[1] > 0 && cs[1] > 0 && hs[1] != cs[1])) {
    return reject("initial state dimensions");
  }
  if (opencl_ep::attribute(node, "direction", std::string{}) != "bidirectional" ||
      opencl_ep::attribute(node, "hidden_size", int64_t{0}) != 256 ||
      opencl_ep::attribute(node, "layout", int64_t{0}) != 0 ||
      opencl_ep::attribute(node, "input_forget", int64_t{0}) != 0)
    return reject("unsupported attributes");
  for (const auto& a : node.GetAttributes())
    if (a.GetName() == "clip" || a.GetName() == "activations")
      return reject("clip/activation attributes");
  for (size_t j = 1; j < outputs.size(); ++j)
    if (outputs[j] != nullptr && !outputs[j].GetConsumers().empty())
      return reject("secondary output has consumers");
  *input_size = static_cast<std::size_t>(ws[2]);
  return true;
}

static bool dynamic_gridsample_node(const Ort::ConstNode& node) {
  if (node.GetOperatorType() != "GridSample" ||
      (!node.GetDomain().empty() && node.GetDomain() != "ai.onnx"))
    return false;
  const auto inputs = node.GetInputs();
  const auto outputs = node.GetOutputs();
  if (inputs.size() != 2 || outputs.size() != 1 || !inputs[0] || !inputs[1] ||
      !outputs[0])
    return false;
  const auto tensor = [](const Ort::ConstValueInfo& value) {
    return value.TypeInfo().GetTensorTypeAndShapeInfo();
  };
  constexpr auto fp = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  if (tensor(inputs[0]).GetElementType() != fp ||
      tensor(inputs[1]).GetElementType() != fp)
    return false;
  const auto x = tensor(inputs[0]).GetShape();
  const auto g = tensor(inputs[1]).GetShape();
  if (x.size() != 4 || g.size() != 4) return false;
  if ((x[1] > 0 && x[1] != 1) || (g[3] > 0 && g[3] != 2)) return false;
  if ((x[2] > 0 && g[1] > 0 && x[2] != g[1]) ||
      (x[3] > 0 && g[2] > 0 && x[3] != g[2]))
    return false;
  return opencl_ep::attribute(node, "padding_mode", std::string{}) == "border" &&
         opencl_ep::attribute(node, "mode", std::string{}) == "bilinear" &&
         opencl_ep::attribute(node, "align_corners", int64_t{0}) == 1;
}

static bool dynamic_gemm_node(const Ort::ConstNode& node) {
  const auto op = node.GetOperatorType();
  if ((op != "Gemm" && op != "MatMul") ||
      (!node.GetDomain().empty() && node.GetDomain() != "ai.onnx"))
    return false;
  const auto inputs = node.GetInputs();
  const auto outputs = node.GetOutputs();
  if (inputs.size() < 2 || inputs.size() > 3 || outputs.empty() ||
      !outputs[0] || !inputs[0] || !inputs[1] ||
      inputs[0].GetName() == inputs[1].GetName())
    return false;
  const auto tensor = [](const Ort::ConstValueInfo& value, size_t* rank) {
    const auto info = value.TypeInfo().GetTensorTypeAndShapeInfo();
    if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
      return false;
    *rank = info.GetShape().size();
    return true;
  };
  size_t x_rank = 0, w_rank = 0;
  if (!tensor(inputs[0], &x_rank) || !tensor(inputs[1], &w_rank) ||
      (x_rank != 2 && x_rank != 3) || (w_rank != 2 && w_rank != 3))
    return false;
  if (opencl_ep::attribute(node, "transA", int64_t{0}) != 0 ||
      opencl_ep::attribute(node, "alpha", 1.0f) != 1.0f ||
      opencl_ep::attribute(node, "beta", 1.0f) != 1.0f)
    return false;
  if (op == "MatMul") return inputs.size() == 2;
  if (inputs.size() != 3 || !inputs[2]) return false;
  size_t b_rank = 0;
  return tensor(inputs[2], &b_rank) && b_rank == 1;
}

struct ElementwiseComputeInfo final : OrtNodeComputeInfo {
  opencl_ep::ResidentOp extra;
  std::unique_ptr<ResidentConvConstants> constants;
  // Runtime-specialized Gemm/MatMul for dynamic shapes.
  bool dynamic_gemm{};
  bool gemm_trans{};
  bool gemm_bias{};
  std::vector<size_t> gemm_slots;
  std::mutex dynamic_mutex;
  std::unordered_map<std::string, opencl_ep::ResidentOp> dynamic_plans;
  // Runtime-specialized Conv for dynamic shapes.
  bool dynamic_conv{};
  std::vector<size_t> conv_slots;
  // Runtime-specialized GridSample for dynamic batch.
  bool dynamic_gridsample{};
  std::vector<size_t> gridsample_slots;
  // Runtime-specialized LSTM for dynamic batch.
  bool dynamic_lstm{};
  std::vector<size_t> lstm_slots;
  size_t lstm_input_size{};

  OrtStatus* run_dynamic_gemm(Ort::KernelContext& context) {
    const auto x = context.GetInput(gemm_slots[0]);
    const auto w = context.GetInput(gemm_slots[1]);
    const auto x_info = x.GetTensorTypeAndShapeInfo();
    const auto w_info = w.GetTensorTypeAndShapeInfo();
    constexpr auto fp = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    if (x_info.GetElementType() != fp || w_info.GetElementType() != fp)
      return status(api, ORT_INVALID_ARGUMENT,
                    "OpenCL dynamic Gemm requires FP32 tensors");
    const auto x_shape = x_info.GetShape();
    const auto w_shape = w_info.GetShape();
    const auto matrix = [](const std::vector<int64_t>& s) {
      return s.size() == 2 || s.size() == 3;
    };
    if (!matrix(x_shape) || !matrix(w_shape))
      return status(api, ORT_INVALID_ARGUMENT,
                    "OpenCL dynamic Gemm requires matrix inputs");
    const int64_t rows = x_shape[x_shape.size() - 2];
    const int64_t depth = x_shape.back();
    // A 3D input keeps its (possibly larger than 1) batch dimension.
    const bool batch_rank = x_shape.size() == 3;
    const int64_t batch = batch_rank ? x_shape[0] : 1;
    const int64_t columns =
        gemm_trans ? w_shape[w_shape.size() - 2] : w_shape.back();
    if (rows <= 0 || depth <= 0 || columns <= 0 || batch <= 0 ||
        (w_shape.size() == 3 && w_shape[0] != batch) ||
        w_shape.back() != (gemm_trans ? depth : columns) ||
        w_shape[w_shape.size() - 2] != (gemm_trans ? columns : depth))
      return status(api, ORT_INVALID_ARGUMENT,
                    "OpenCL dynamic Gemm shape mismatch");
    if (gemm_bias) {
      const auto b = context.GetInput(gemm_slots[2]);
      const auto b_info = b.GetTensorTypeAndShapeInfo();
      if (b_info.GetElementType() != fp ||
          b_info.GetShape() != std::vector<int64_t>{columns})
        return status(api, ORT_INVALID_ARGUMENT,
                      "OpenCL dynamic Gemm bias mismatch");
    }
    const std::string key = std::to_string(batch) + "x" +
                            std::to_string(rows) + "x" +
                            std::to_string(columns) + "x" +
                            std::to_string(depth) + (gemm_bias ? "b" : "");
    opencl_ep::ResidentOp plan;
    {
      std::lock_guard<std::mutex> lock(dynamic_mutex);
      auto found = dynamic_plans.find(key);
      if (found == dynamic_plans.end()) {
        plan = opencl_ep::make_gemm_op(
            gemm_trans, static_cast<std::size_t>(rows),
            static_cast<std::size_t>(columns),
            static_cast<std::size_t>(depth), gemm_bias,
            static_cast<std::size_t>(batch), w_shape.size() == 3);
        if (plan.source.empty())
          return status(api, ORT_INVALID_ARGUMENT,
                        "OpenCL dynamic Gemm is unsupported");
        plan.shape = batch_rank
            ? std::vector<int64_t>{batch, rows, columns}
            : std::vector<int64_t>{rows, columns};
        plan.global = static_cast<std::size_t>(batch) *
                      static_cast<std::size_t>(rows) *
                      static_cast<std::size_t>(columns);
        plan.slots = gemm_slots;
        found = dynamic_plans.emplace(key, std::move(plan)).first;
      }
      plan = found->second;
    }
    plan.run(device, context);
    return nullptr;
  }

  ElementwiseComputeInfo(const OrtApi& api_in, opencl_ep::DeviceInfo device_in,
                         opencl_ep::ElementwiseOp op_in)
      : OrtNodeComputeInfo{},
        api(api_in),
        device(std::move(device_in)),
        op(op_in) {
    ort_version_supported = ORT_API_VERSION;
    CreateState = create_state;
    Compute = compute;
    ReleaseState = release_state;
  }

  static OrtStatus* ORT_API_CALL create_state(OrtNodeComputeInfo* self,
                                              OrtNodeComputeContext*,
                                              void** state) noexcept {
    *state = self;
    return nullptr;
  }

  static OrtStatus* ORT_API_CALL compute(OrtNodeComputeInfo* base, void* state,
                                          OrtKernelContext* raw_context) noexcept {
    auto* self = static_cast<ElementwiseComputeInfo*>(base);
    if (state != base) {
      return status(self->api, ORT_EP_FAIL, "Invalid OpenCL compute state");
    }
    try {
      Ort::KernelContext context(raw_context);
      const opencl_ep::HostReadOrigin read_origin(
          self->extra.origin.empty() ? "compute"
                                     : self->extra.origin.c_str());
      if (self->extra.global || self->extra.dynamic_shape_copy ||
          self->extra.dynamic_float_unary ||
          self->extra.dynamic_bool_unary ||
          self->extra.dynamic_float_binary ||
          self->extra.dynamic_integral_binary ||
          self->extra.dynamic_bool_binary ||
          self->extra.dynamic_compare ||
          self->extra.dynamic_shape_concat ||
          self->extra.dynamic_single_concat ||
          self->extra.dynamic_cast_i64_float ||
          self->extra.dynamic_shape_transpose ||
          self->extra.dynamic_argmax || self->extra.dynamic_softmax ||
           self->extra.dynamic_gather || self->extra.dynamic_where ||
           self->extra.dynamic_onehot || self->extra.dynamic_slice ||
          self->extra.dynamic_split || self->extra.dynamic_shape_metadata ||
          self->extra.dynamic_constant_of_shape || self->extra.dynamic_reduce ||
          self->extra.dynamic_clip || self->extra.dynamic_integral_clip ||
          self->extra.dynamic_reshape || self->extra.dynamic_expand ||
           self->extra.dynamic_tile || self->extra.dynamic_maxpool ||
           self->extra.dynamic_gather_nd ||
           self->extra.dynamic_global_average_pool || self->extra.dynamic_size ||
           self->extra.dynamic_cumsum || self->extra.dynamic_range ||
           self->extra.dynamic_nonzero || self->extra.dynamic_pad ||
            self->extra.dynamic_scatter_nd || self->extra.dynamic_roi_align ||
            self->extra.dynamic_resize_linear || self->extra.dynamic_nms) {
        self->extra.run(self->device, context);
        return nullptr;
      }
      if (self->dynamic_gemm) return self->run_dynamic_gemm(context);
      const bool unary = self->op == opencl_ep::ElementwiseOp::Sigmoid ||
                          self->silu ||
                          self->maxpool || self->resize || self->softmax ||
                          self->transpose;
      const size_t expected_inputs =
          self->dynamic_conv ? self->conv_slots.size() :
          self->constants ? self->constants->arity :
          self->split ? self->split_input_count
                      : ((self->resize || self->reshape || self->unsqueeze) ? 2
                      : (self->concat ? self->concat_input_shapes.size()
                        : (self->conv ? (self->conv_has_bias ? 3 : 2)
                                       : (unary ? 1 : 2))));
      // Dynamic Conv uses slots resolved by tensor name, not the default
      // binary elementwise arity (op defaults to Add in its compile path).
      // Repeated logical operands can share a physical context input.
      const bool input_arity_mismatch = self->dynamic_conv
          ? (self->conv_slots.size() != (self->conv_has_bias ? 3u : 2u) ||
             std::any_of(self->conv_slots.begin(), self->conv_slots.end(),
                         [&](size_t slot) { return slot >= context.GetInputCount(); }))
          : context.GetInputCount() != expected_inputs;
      size_t expected_outputs = 1;
      if (self->split) {
        expected_outputs = self->split_output_shapes.size();
        for (const auto index : self->split_context_output_indices)
          if (index == SIZE_MAX) --expected_outputs;
      }
      const bool debug_extra_outputs =
          std::getenv("OPENCL_EP_DUMP_EXTRA") != nullptr && !self->split;
      if (!self->dynamic_lstm && !self->dynamic_gridsample &&
          (input_arity_mismatch ||
           (context.GetOutputCount() != expected_outputs &&
            !(debug_extra_outputs &&
              context.GetOutputCount() > expected_outputs)))) {
        std::ostringstream message;
        message << "OpenCL operator arity mismatch: op="
                << static_cast<int>(self->op)
                << " inputs=" << context.GetInputCount()
                << " expected_inputs=" << expected_inputs
                << " outputs=" << context.GetOutputCount()
                << " split=" << self->split << " concat=" << self->concat
                << " dynamic_conv=" << self->dynamic_conv
                << " conv=" << self->conv << " bias=" << self->conv_has_bias;
        return status(self->api, ORT_INVALID_ARGUMENT,
                      message.str().c_str());
      }
      if (self->split) {
        const auto split_input = context.GetInput(0);
        const auto split_info = split_input.GetTensorTypeAndShapeInfo();
        if (split_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            split_info.GetShape() != self->split_input_shape) {
          return status(self->api, ORT_INVALID_ARGUMENT,
                        "OpenCL Split input differs from compiled shape");
        }
        if (self->split_input_count == 2) {
          const auto sizes = context.GetInput(1);
          const auto sizes_info = sizes.GetTensorTypeAndShapeInfo();
          if (sizes_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ||
              sizes_info.GetShape() != std::vector<int64_t>{
                                           static_cast<int64_t>(
                                               self->split_output_shapes.size())}) {
            return status(self->api, ORT_INVALID_ARGUMENT,
                          "OpenCL Split sizes differ from compiled arity");
          }
          // These metadata inputs are required to be constant initializers at
          // compile time. Never dereference device handles on the host.
          std::vector<int64_t> runtime_sizes(self->split_output_shapes.size());
          read_host_metadata(self->device, sizes, runtime_sizes.data(),
                             runtime_sizes.size() * sizeof(int64_t));
          for (size_t i = 0; !self->device.resident && i < self->split_output_shapes.size(); ++i) {
            if (runtime_sizes[i] !=
                self->split_output_shapes[i][self->split_axis]) {
              return status(self->api, ORT_INVALID_ARGUMENT,
                            "OpenCL Split sizes differ from compiled shapes");
            }
          }
        }
        std::vector<float*> split_outputs;
        std::vector<std::vector<size_t>> output_shapes;
        std::vector<std::unique_ptr<_cl_mem, decltype(
            &opencl_ep::release_resident_buffer)>>
            discarded_buffers;
        std::vector<std::vector<float>> discarded_host;
        split_outputs.reserve(self->split_output_shapes.size());
        output_shapes.reserve(self->split_output_shapes.size());
        for (size_t i = 0; i < self->split_output_shapes.size(); ++i) {
          const size_t context_output_index =
              i < self->split_context_output_indices.size()
                  ? self->split_context_output_indices[i]
                  : i;
          if (context_output_index == SIZE_MAX) {
            size_t elements = 1;
            for (const auto dim : self->split_output_shapes[i])
              elements *= static_cast<size_t>(dim);
            if (self->device.resident) {
              discarded_buffers.emplace_back(
                  opencl_ep::allocate_resident_buffer(
                      self->device, elements * sizeof(float)),
                  opencl_ep::release_resident_buffer);
              split_outputs.push_back(reinterpret_cast<float*>(
                  discarded_buffers.back().get()));
            } else {
              discarded_host.emplace_back(elements, 0.0F);
              split_outputs.push_back(discarded_host.back().data());
            }
            std::vector<size_t> shape;
            for (const auto dim : self->split_output_shapes[i])
              shape.push_back(static_cast<size_t>(dim));
            output_shapes.push_back(std::move(shape));
            continue;
          }
          auto output_value = context.GetOutput(
              context_output_index, self->split_output_shapes[i]);
          split_outputs.push_back(output_value.GetTensorMutableData<float>());
          std::vector<size_t> shape;
          shape.reserve(self->split_output_shapes[i].size());
          for (const auto dimension : self->split_output_shapes[i]) {
            shape.push_back(static_cast<size_t>(dimension));
          }
          output_shapes.push_back(std::move(shape));
        }
        std::vector<size_t> input_shape;
        input_shape.reserve(self->split_input_shape.size());
        for (const auto dimension : self->split_input_shape) {
          input_shape.push_back(static_cast<size_t>(dimension));
        }
        opencl_ep::execute_split(
            self->device, split_input.GetTensorData<float>(), split_outputs,
            output_shapes, input_shape, self->split_axis);
        g_elementwise_compute_counts[
            static_cast<size_t>(opencl_ep::ElementwiseOp::Split)]
            .fetch_add(1, std::memory_order_relaxed);
        return nullptr;
      }
      if (self->resize) {
        const auto input = context.GetInput(0);
        const auto input_info = input.GetTensorTypeAndShapeInfo();
        if (input_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            input_info.GetShape() != self->resize_input_shape) {
          return status(self->api, ORT_INVALID_ARGUMENT,
                        "OpenCL Resize input differs from compiled shape");
        }
        const auto scales = context.GetInput(1);
        const auto scales_info = scales.GetTensorTypeAndShapeInfo();
        if (scales_info.GetElementType() !=
                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            scales_info.GetShape() != std::vector<int64_t>{4}) {
          return status(self->api, ORT_INVALID_ARGUMENT,
                        "OpenCL Resize scales input differs from compiled shape");
        }
        std::array<float, 4> runtime_scales{};
        {
          const void* raw_scales = scales.GetTensorRawData();
          if (opencl_ep::is_resident_buffer(
                  self->device,
                  static_cast<cl_mem>(const_cast<void*>(raw_scales)))) {
            opencl_ep::read_resident_buffer(
                self->device,
                static_cast<cl_mem>(const_cast<void*>(raw_scales)),
                runtime_scales.data(), sizeof(runtime_scales));
          } else {
            std::memcpy(runtime_scales.data(), raw_scales,
                        sizeof(runtime_scales));
          }
        }
        if (!self->device.resident &&
            (runtime_scales[0] != 1.0F || runtime_scales[1] != 1.0F ||
             runtime_scales[2] != self->resize_scales[0] ||
             runtime_scales[3] != self->resize_scales[1])) {
          return status(self->api, ORT_INVALID_ARGUMENT,
                        "OpenCL Resize runtime scales differ from compile-time scales");
        }
        auto output = context.GetOutput(0, self->compiled_shape);
        opencl_ep::execute_resize_nearest_2d(
            self->device, input.GetTensorData<float>(),
            output.GetTensorMutableData<float>(),
            static_cast<size_t>(self->resize_input_shape[0]),
            static_cast<size_t>(self->resize_input_shape[1]),
            static_cast<size_t>(self->resize_input_shape[2]),
            static_cast<size_t>(self->resize_input_shape[3]),
            static_cast<size_t>(self->compiled_shape[2]),
            static_cast<size_t>(self->compiled_shape[3]),
            self->resize_scales[0], self->resize_scales[1]);
        g_elementwise_compute_counts[
            static_cast<size_t>(opencl_ep::ElementwiseOp::Resize)]
            .fetch_add(1, std::memory_order_relaxed);
        return nullptr;
      }
      if (self->softmax) {
        const auto input = context.GetInput(0);
        const auto input_info = input.GetTensorTypeAndShapeInfo();
        if (input_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            input_info.GetShape() != self->softmax_shape) {
          return status(self->api, ORT_INVALID_ARGUMENT,
                        "OpenCL Softmax input differs from compiled shape");
        }
        auto output = context.GetOutput(0, self->compiled_shape);
        std::vector<size_t> shape;
        shape.reserve(self->softmax_shape.size());
        for (const auto dim : self->softmax_shape) {
          shape.push_back(static_cast<size_t>(dim));
        }
        opencl_ep::execute_softmax(self->device, input.GetTensorData<float>(),
                                   output.GetTensorMutableData<float>(), shape,
                                   self->softmax_axis);
        g_elementwise_compute_counts[
            static_cast<size_t>(opencl_ep::ElementwiseOp::Softmax)]
            .fetch_add(1, std::memory_order_relaxed);
        return nullptr;
      }
      if (self->reshape) {
        const auto input = context.GetInput(0);
        const auto input_info = input.GetTensorTypeAndShapeInfo();
        const auto target = context.GetInput(1);
        const auto target_info = target.GetTensorTypeAndShapeInfo();
        if (input_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            input_info.GetShape() != self->reshape_input_shape ||
            target_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ||
            target_info.GetShape() !=
                std::vector<int64_t>{static_cast<int64_t>(
                    self->reshape_target_shape.size())}) {
          return status(self->api, ORT_INVALID_ARGUMENT,
                        "OpenCL Reshape inputs differ from compiled shapes");
        }
        std::vector<int64_t> runtime_target(self->reshape_target_shape.size());
        read_host_metadata(self->device, target, runtime_target.data(),
                           runtime_target.size() * sizeof(int64_t));
        for (size_t i = 0; !self->device.resident && i < self->reshape_target_shape.size(); ++i) {
          if (runtime_target[i] != self->reshape_target_shape[i]) {
            return status(self->api, ORT_INVALID_ARGUMENT,
                          "OpenCL Reshape target differs from compile-time shape");
          }
        }
        auto output = context.GetOutput(0, self->compiled_shape);
        if (input_info.GetElementCount() !=
            output.GetTensorTypeAndShapeInfo().GetElementCount()) {
          return status(self->api, ORT_INVALID_ARGUMENT,
                        "OpenCL Reshape changes the element count");
        }
        opencl_ep::execute_copy(self->device, input.GetTensorData<float>(),
                                output.GetTensorMutableData<float>(),
                                input_info.GetElementCount());
        g_elementwise_compute_counts[
            static_cast<size_t>(opencl_ep::ElementwiseOp::Reshape)]
            .fetch_add(1, std::memory_order_relaxed);
        return nullptr;
      }
      if (self->transpose) {
        const auto input = context.GetInput(0);
        const auto input_info = input.GetTensorTypeAndShapeInfo();
        if (input_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            input_info.GetShape() != self->transpose_input_shape) {
          return status(self->api, ORT_INVALID_ARGUMENT,
                        "OpenCL Transpose input differs from compiled shape");
        }
        auto output = context.GetOutput(0, self->compiled_shape);
        std::vector<size_t> shape;
        shape.reserve(self->transpose_input_shape.size());
        for (const auto dim : self->transpose_input_shape) {
          shape.push_back(static_cast<size_t>(dim));
        }
        if (self->device.resident) {
          // ORT may hand a graph input in host memory straight to the kernel;
          // stage it in a resident buffer for the duration of the dispatch.
          const std::size_t bytes =
              input_info.GetElementCount() * sizeof(float);
          if (bytes == 0) return nullptr;
          cl_mem input_buffer = reinterpret_cast<cl_mem>(
              const_cast<float*>(input.GetTensorData<float>()));
          std::unique_ptr<_cl_mem, decltype(&opencl_ep::release_resident_buffer)>
              staged(nullptr, opencl_ep::release_resident_buffer);
          if (!opencl_ep::is_resident_buffer(self->device, input_buffer)) {
            staged.reset(
                opencl_ep::allocate_resident_buffer(self->device, bytes));
            opencl_ep::write_resident_buffer(
                self->device, staged.get(), input.GetTensorData<float>(),
                bytes);
            input_buffer = staged.get();
          }
          opencl_ep::execute_resident_transpose(
              self->device, input_buffer,
              reinterpret_cast<cl_mem>(output.GetTensorMutableData<float>()),
              shape, self->transpose_permutation);
        } else {
          opencl_ep::execute_transpose(
              self->device, input.GetTensorData<float>(),
              output.GetTensorMutableData<float>(), shape,
              self->transpose_permutation);
        }
        g_elementwise_compute_counts[
            static_cast<size_t>(opencl_ep::ElementwiseOp::Transpose)]
            .fetch_add(1, std::memory_order_relaxed);
        return nullptr;
      }
      if (self->unsqueeze) {
        const auto input = context.GetInput(0);
        const auto input_info = input.GetTensorTypeAndShapeInfo();
        const auto axes = context.GetInput(1);
        const auto axes_info = axes.GetTensorTypeAndShapeInfo();
        if (input_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            input_info.GetShape() != self->unsqueeze_input_shape ||
            axes_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ||
            axes_info.GetShape() !=
                std::vector<int64_t>{static_cast<int64_t>(
                    self->unsqueeze_axes.size())}) {
          return status(self->api, ORT_INVALID_ARGUMENT,
                        "OpenCL Unsqueeze inputs differ from compiled shapes");
        }
        // Axes only describe a view: the copy is driven by the compiled
        // output shape, which ORT validated at session creation. Reading the
        // axes tensor is unsafe when ORT places it in device memory.
        auto output = context.GetOutput(0, self->compiled_shape);
        if (input_info.GetElementCount() !=
            output.GetTensorTypeAndShapeInfo().GetElementCount()) {
          return status(self->api, ORT_INVALID_ARGUMENT,
                        "OpenCL Unsqueeze changes the element count");
        }
        opencl_ep::execute_copy(self->device, input.GetTensorData<float>(),
                                output.GetTensorMutableData<float>(),
                                input_info.GetElementCount());
        g_elementwise_compute_counts[
            static_cast<size_t>(opencl_ep::ElementwiseOp::Unsqueeze)]
            .fetch_add(1, std::memory_order_relaxed);
        return nullptr;
      }
      if (self->maxpool) {
        const auto pool_input = context.GetInput(0);
        const auto info = pool_input.GetTensorTypeAndShapeInfo();
        if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            info.GetShape() != self->maxpool_input_shape) {
          return status(self->api, ORT_INVALID_ARGUMENT,
                        "OpenCL MaxPool input differs from compiled FP32 shape");
        }
        auto output = context.GetOutput(0, self->compiled_shape);
        opencl_ep::execute_pool2d(
            self->device, pool_input.GetTensorData<float>(),
            output.GetTensorMutableData<float>(),
            static_cast<size_t>(self->maxpool_input_shape[0]),
            static_cast<size_t>(self->maxpool_input_shape[1]),
            static_cast<size_t>(self->maxpool_input_shape[2]),
            static_cast<size_t>(self->maxpool_input_shape[3]),
            static_cast<size_t>(self->compiled_shape[2]),
            static_cast<size_t>(self->compiled_shape[3]),
            static_cast<size_t>(self->maxpool_kernel[0]),
            static_cast<size_t>(self->maxpool_kernel[1]),
            static_cast<size_t>(self->maxpool_strides[0]),
            static_cast<size_t>(self->maxpool_strides[1]),
            static_cast<size_t>(self->maxpool_pads[0]),
            static_cast<size_t>(self->maxpool_pads[1]), self->average_pool,
            self->count_include_pad);
        g_elementwise_compute_counts[
            static_cast<size_t>(self->op)]
            .fetch_add(1, std::memory_order_relaxed);
        return nullptr;
      }
      if (self->dynamic_lstm) {
        const auto x = context.GetInput(self->lstm_slots[0]);
        const auto h0 = context.GetInput(self->lstm_slots[4]);
        const auto c0 = context.GetInput(self->lstm_slots[5]);
        const auto info = x.GetTensorTypeAndShapeInfo();
        const auto shape = info.GetShape();
        const auto h_shape = h0.GetTensorTypeAndShapeInfo().GetShape();
        const auto c_shape = c0.GetTensorTypeAndShapeInfo().GetShape();
        if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            shape.size() != 3 || shape[0] != 26 || shape[1] <= 0 ||
            static_cast<std::size_t>(shape[2]) != self->lstm_input_size ||
            h0.GetTensorTypeAndShapeInfo().GetElementType() !=
                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            c0.GetTensorTypeAndShapeInfo().GetElementType() !=
                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            h_shape != std::vector<int64_t>{2, shape[1], 256} ||
            c_shape != std::vector<int64_t>{2, shape[1], 256})
          return status(self->api, ORT_INVALID_ARGUMENT,
                        "OpenCL dynamic LSTM input mismatch");
        const std::string key = "lstm" + std::to_string(shape[1]);
        opencl_ep::ResidentOp plan;
        {
          std::lock_guard<std::mutex> lock(self->dynamic_mutex);
          auto found = self->dynamic_plans.find(key);
          if (found == self->dynamic_plans.end()) {
            plan = opencl_ep::make_lstm_op(
                static_cast<std::size_t>(shape[1]), self->lstm_input_size);
            if (plan.source.empty())
              return status(self->api, ORT_INVALID_ARGUMENT,
                            "OpenCL dynamic LSTM is unsupported");
            plan.slots = self->lstm_slots;
            found = self->dynamic_plans.emplace(key, std::move(plan)).first;
          }
          plan = found->second;
        }
        plan.run(self->device, context);
        return nullptr;
      }
      if (self->dynamic_gridsample) {
        const auto data = context.GetInput(self->gridsample_slots[0]);
        const auto grid = context.GetInput(self->gridsample_slots[1]);
        const auto d_info = data.GetTensorTypeAndShapeInfo();
        const auto g_info = grid.GetTensorTypeAndShapeInfo();
        constexpr auto fp = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        const auto d_shape = d_info.GetShape();
        const auto g_shape = g_info.GetShape();
        if (d_info.GetElementType() != fp || g_info.GetElementType() != fp ||
            d_shape.size() != 4 || g_shape.size() != 4 || d_shape[1] != 1 ||
            d_shape[2] != 32 || d_shape[3] != 100 || g_shape[3] != 2 ||
            g_shape[0] != d_shape[0] || g_shape[1] != 32 || g_shape[2] != 100)
          return status(self->api, ORT_INVALID_ARGUMENT,
                        "OpenCL dynamic GridSample shape mismatch");
        const std::string key = "gs" + std::to_string(d_shape[0]);
        opencl_ep::ResidentOp plan;
        {
          std::lock_guard<std::mutex> lock(self->dynamic_mutex);
          auto found = self->dynamic_plans.find(key);
          if (found == self->dynamic_plans.end()) {
            plan = opencl_ep::make_gridsample_op(
                static_cast<std::size_t>(d_shape[0]));
            if (plan.source.empty())
              return status(self->api, ORT_INVALID_ARGUMENT,
                            "OpenCL dynamic GridSample is unsupported");
            plan.slots = self->gridsample_slots;
            found = self->dynamic_plans.emplace(key, std::move(plan)).first;
          }
          plan = found->second;
        }
        plan.run(self->device, context);
        return nullptr;
      }
      if (self->dynamic_conv) {
        const auto input = context.GetInput(self->conv_slots[0]);
        const auto info = input.GetTensorTypeAndShapeInfo();
        const auto& ws = self->conv_weight_shape;
        if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
          return status(self->api, ORT_INVALID_ARGUMENT,
                        "OpenCL dynamic Conv requires FP32");
        const auto shape = info.GetShape();
        if (shape.size() != 4 || ws.size() != 4 ||
            shape[1] != ws[1] * self->conv_groups)
          return status(self->api, ORT_INVALID_ARGUMENT,
                        "OpenCL dynamic Conv input mismatch");
        const int64_t oh =
            (shape[2] + self->conv_pads[0] + self->conv_pads[2] -
             self->conv_dilations[0] * (ws[2] - 1) - 1) /
                self->conv_strides[0] + 1;
        const int64_t ow =
            (shape[3] + self->conv_pads[1] + self->conv_pads[3] -
             self->conv_dilations[1] * (ws[3] - 1) - 1) /
                self->conv_strides[1] + 1;
        if (oh <= 0 || ow <= 0)
          return status(self->api, ORT_INVALID_ARGUMENT,
                        "OpenCL dynamic Conv output is empty");
        const std::vector<int64_t> out_shape{shape[0], ws[0], oh, ow};
        const auto weights = context.GetInput(self->conv_slots[1]);
        const auto w_info = weights.GetTensorTypeAndShapeInfo();
        if (w_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            w_info.GetShape() != ws)
          return status(self->api, ORT_INVALID_ARGUMENT,
                        "OpenCL dynamic Conv weight mismatch");
        using Staged = std::unique_ptr<_cl_mem,
                                       decltype(&opencl_ep::release_resident_buffer)>;
        Staged staged_weights(nullptr, opencl_ep::release_resident_buffer);
        Staged staged_bias(nullptr, opencl_ep::release_resident_buffer);
        // ORT can hand initializers in host memory at a mixed boundary.
        const auto device_data = [&](const void* raw, std::size_t bytes,
                                     Staged& owner) -> const float* {
          auto handle = static_cast<cl_mem>(const_cast<void*>(raw));
          if (opencl_ep::is_resident_buffer(self->device, handle))
            return reinterpret_cast<const float*>(handle);
          owner.reset(opencl_ep::allocate_resident_buffer(self->device, bytes));
          opencl_ep::write_resident_buffer(self->device, owner.get(), raw, bytes);
          return reinterpret_cast<const float*>(owner.get());
        };
        std::size_t weight_count = 1;
        for (auto d : ws) weight_count *= static_cast<std::size_t>(d);
        const float* weight_data =
            device_data(weights.GetTensorRawData(), weight_count * sizeof(float),
                        staged_weights);
        const float* bias_data = nullptr;
        if (self->conv_has_bias) {
          const auto bias = context.GetInput(self->conv_slots[2]);
          const auto b_info = bias.GetTensorTypeAndShapeInfo();
          if (b_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
              b_info.GetShape() != std::vector<int64_t>{ws[0]})
            return status(self->api, ORT_INVALID_ARGUMENT,
                          "OpenCL dynamic Conv bias mismatch");
          bias_data = device_data(bias.GetTensorRawData(),
                                  static_cast<std::size_t>(ws[0]) * sizeof(float),
                                  staged_bias);
        }
        auto output = context.GetOutput(0, out_shape);
        opencl_ep::execute_conv2d(
            self->device, input.GetTensorData<float>(), weight_data, bias_data,
            output.GetTensorMutableData<float>(),
            static_cast<std::size_t>(shape[0]),
            static_cast<std::size_t>(shape[1]),
            static_cast<std::size_t>(shape[2]),
            static_cast<std::size_t>(shape[3]),
            static_cast<std::size_t>(ws[0]), static_cast<std::size_t>(oh),
            static_cast<std::size_t>(ow), static_cast<std::size_t>(ws[2]),
            static_cast<std::size_t>(ws[3]),
            static_cast<std::size_t>(self->conv_strides[0]),
            static_cast<std::size_t>(self->conv_strides[1]),
            static_cast<std::size_t>(self->conv_pads[0]),
            static_cast<std::size_t>(self->conv_pads[1]),
            static_cast<std::size_t>(self->conv_dilations[0]),
            static_cast<std::size_t>(self->conv_dilations[1]),
            static_cast<std::size_t>(self->conv_groups), self->conv_silu);
        return nullptr;
      }
      if (self->conv) {
        const auto input = context.GetInput(self->constants ? self->constants->activation : 0);
        const auto input_info = input.GetTensorTypeAndShapeInfo();
        if (input_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            input_info.GetShape() != self->conv_input_shape) {
          return status(self->api, ORT_INVALID_ARGUMENT,
                        "OpenCL Conv inputs differ from compiled FP32 shapes");
        }
        Ort::ConstValue bias{nullptr};
        Ort::ConstValue weights{nullptr};
        const float* weight_data = nullptr;
        const float* bias_data = nullptr;
        if (self->constants) {
          self->constants->prepare(self->device,context);
          weight_data = reinterpret_cast<const float*>(self->constants->weights.get());
          bias_data = reinterpret_cast<const float*>(self->constants->bias.get());
        } else {
          weights = context.GetInput(1);
          const auto weight_info = weights.GetTensorTypeAndShapeInfo();
          if (weight_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
              weight_info.GetShape() != self->conv_weight_shape)
            return status(self->api, ORT_INVALID_ARGUMENT, "OpenCL Conv weight shape mismatch");
          weight_data = weights.GetTensorData<float>();
        }
        if (self->conv_has_bias && !self->constants) {
          bias = context.GetInput(2);
          const auto bias_info = bias.GetTensorTypeAndShapeInfo();
          if (bias_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
              bias_info.GetShape() !=
                  std::vector<int64_t>{self->conv_weight_shape[0]}) {
            return status(self->api, ORT_INVALID_ARGUMENT,
                          "OpenCL Conv bias differs from compiled shape");
          }
          bias_data = bias.GetTensorData<float>();
        }
        auto output = context.GetOutput(0, self->compiled_shape);
        if (std::getenv("OPENCL_EP_TRACE")) {
          const auto* output_ptr = output.GetTensorMutableData<float>();
          const auto* input_ptr = input.GetTensorData<float>();
          if (output_ptr == input_ptr)
            std::fprintf(stderr,
                         "OpenCL EP: conv output aliases its data input\n");
          if (weight_data != nullptr &&
              output_ptr == const_cast<float*>(weight_data))
            std::fprintf(stderr,
                         "OpenCL EP: conv output aliases its weight\n");
        }
        opencl_ep::execute_conv2d(
            self->device, input.GetTensorData<float>(),
            weight_data, bias_data,
            output.GetTensorMutableData<float>(),
            static_cast<size_t>(self->conv_input_shape[0]),
            static_cast<size_t>(self->conv_input_shape[1]),
            static_cast<size_t>(self->conv_input_shape[2]),
            static_cast<size_t>(self->conv_input_shape[3]),
            static_cast<size_t>(self->conv_weight_shape[0]),
            static_cast<size_t>(self->compiled_shape[2]),
            static_cast<size_t>(self->compiled_shape[3]),
            static_cast<size_t>(self->conv_weight_shape[2]),
            static_cast<size_t>(self->conv_weight_shape[3]),
            static_cast<size_t>(self->conv_strides[0]),
            static_cast<size_t>(self->conv_strides[1]),
            static_cast<size_t>(self->conv_pads[0]),
            static_cast<size_t>(self->conv_pads[1]),
            static_cast<size_t>(self->conv_dilations[0]),
            static_cast<size_t>(self->conv_dilations[1]),
            static_cast<size_t>(self->conv_groups), self->conv_silu);
        {
          const auto info = output.GetTensorTypeAndShapeInfo();
          opencl_ep::dump_debug_tensor(
              self->device, output.GetTensorMutableData<float>(),
              self->debug_output_name,
              info.GetElementCount() * sizeof(float),
              static_cast<int>(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT),
              self->compiled_shape);
        }
        g_elementwise_compute_counts[
            static_cast<size_t>(self->op)]
            .fetch_add(1, std::memory_order_relaxed);
        return nullptr;
      }
      if (self->silu) {
        const auto input = context.GetInput(0);
        const auto input_info = input.GetTensorTypeAndShapeInfo();
        if (input_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            input_info.GetShape() != self->compiled_shape) {
          return status(self->api, ORT_INVALID_ARGUMENT,
                        "OpenCL SiLU input differs from compiled FP32 shape");
        }
        auto output = context.GetOutput(0, self->compiled_shape);
        const size_t count = input_info.GetElementCount();
        opencl_ep::execute_silu(
            self->device, input.GetTensorData<float>(),
            output.GetTensorMutableData<float>(), count);
        g_elementwise_compute_counts[
            static_cast<size_t>(opencl_ep::ElementwiseOp::Silu)]
            .fetch_add(1, std::memory_order_relaxed);
        return nullptr;
      }
      if (self->concat) {
        std::vector<Ort::ConstValue> input_values;
        std::vector<const float*> input_data;
        input_values.reserve(context.GetInputCount());
        input_data.reserve(context.GetInputCount());
        for (size_t i = 0; i < context.GetInputCount(); ++i) {
          input_values.emplace_back(context.GetInput(i));
          const auto info = input_values.back().GetTensorTypeAndShapeInfo();
          if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
              info.GetShape() != self->concat_input_shapes[i]) {
            return status(self->api, ORT_INVALID_ARGUMENT,
                          "OpenCL Concat input differs from compiled shape");
          }
          input_data.push_back(input_values.back().GetTensorData<float>());
        }
        auto output = context.GetOutput(0, self->compiled_shape);
        const size_t count = output.GetTensorTypeAndShapeInfo().GetElementCount();
        opencl_ep::execute_concat(self->device, input_data,
                                  self->concat_axis_lengths,
                                  self->concat_outer_size,
                                  self->concat_inner_size,
                                  output.GetTensorMutableData<float>(), count);
        g_elementwise_compute_counts[
            static_cast<size_t>(opencl_ep::ElementwiseOp::Concat)]
            .fetch_add(1, std::memory_order_relaxed);
        return nullptr;
      }
      const auto lhs = context.GetInput(self->resident_swap_inputs ? 1 : 0);
      const auto lhs_info = lhs.GetTensorTypeAndShapeInfo();
      const auto normalize_shape = [self](std::vector<int64_t> shape) {
        if (shape.size() > self->compiled_shape.size()) return shape;
        shape.insert(shape.begin(),
                     self->compiled_shape.size() - shape.size(), 1);
        return shape;
      };
      const auto lhs_shape = normalize_shape(lhs_info.GetShape());
      if (lhs_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
          lhs_shape != self->elementwise_lhs_shape) {
        return status(self->api, ORT_INVALID_ARGUMENT,
                      "OpenCL elementwise lhs differs from compiled shape");
      }
      Ort::ConstValue rhs{nullptr};
      std::vector<int64_t> rhs_shape = lhs_shape;
      if (!unary) {
        rhs = context.GetInput(self->resident_swap_inputs ? 0 : 1);
        const auto rhs_info = rhs.GetTensorTypeAndShapeInfo();
        if (rhs_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            (rhs_shape = normalize_shape(rhs_info.GetShape())) !=
                self->elementwise_rhs_shape) {
          return status(self->api, ORT_INVALID_ARGUMENT,
                        "OpenCL elementwise rhs differs from compiled shape");
        }
      }
      auto output = context.GetOutput(0, self->compiled_shape);
      const auto output_info = output.GetTensorTypeAndShapeInfo();
      const auto count = output_info.GetElementCount();
      if (count == 0 || count > UINT32_MAX) {
        return status(self->api, ORT_INVALID_ARGUMENT,
                      "OpenCL Add tensor size is unsupported");
      }
      const float* rhs_data =
          unary ? lhs.GetTensorData<float>() : rhs.GetTensorData<float>();
      const auto to_size = [](const std::vector<int64_t>& shape) {
        std::vector<size_t> result;
        result.reserve(shape.size());
        for (const auto dimension : shape) {
          result.push_back(static_cast<size_t>(dimension));
        }
        return result;
      };
      opencl_ep::execute_elementwise(
          self->device, self->op, lhs.GetTensorData<float>(), rhs_data,
          output.GetTensorMutableData<float>(), to_size(lhs_shape),
          to_size(rhs_shape), to_size(self->compiled_shape));
      g_elementwise_compute_counts[static_cast<size_t>(self->op)].fetch_add(
          1, std::memory_order_relaxed);
      return nullptr;
    } catch (const Ort::Exception& ex) {
      return status(self->api, ex.GetOrtErrorCode(), ex.what());
    } catch (const std::exception& ex) {
      return status(self->api, ORT_EP_FAIL, ex.what());
    } catch (...) {
      return status(self->api, ORT_EP_FAIL,
                    "Unknown OpenCL elementwise failure");
    }
  }

  static void ORT_API_CALL release_state(OrtNodeComputeInfo*, void*) noexcept {}

  const OrtApi& api;
  opencl_ep::DeviceInfo device;
  opencl_ep::ElementwiseOp op;
  bool concat{false};
  bool maxpool{false};
  bool silu{false};
  bool average_pool{false};
  bool count_include_pad{false};
  bool split{false};
  bool resize{false};
  bool softmax{false};
  bool reshape{false};
  bool transpose{false};
  bool unsqueeze{false};
  bool conv{false};
  bool conv_silu{false};
  bool conv_has_bias{false};
  bool resident_swap_inputs{false};
  std::vector<int64_t> compiled_shape;
  std::vector<std::vector<int64_t>> concat_input_shapes;
  std::vector<size_t> concat_axis_lengths;
  size_t concat_outer_size{1};
  size_t concat_inner_size{1};
  std::vector<int64_t> maxpool_input_shape;
  std::vector<int64_t> maxpool_kernel;
  std::vector<int64_t> maxpool_strides;
  std::vector<int64_t> maxpool_pads;
  std::vector<int64_t> conv_input_shape;
  std::vector<int64_t> conv_weight_shape;
  std::vector<int64_t> conv_strides;
  std::vector<int64_t> conv_pads;
  std::vector<int64_t> conv_dilations;
  int64_t conv_groups{1};
  std::vector<int64_t> elementwise_lhs_shape;
  std::vector<int64_t> elementwise_rhs_shape;
  std::size_t split_axis{};
  size_t split_input_count{1};
  std::vector<int64_t> split_input_shape;
  std::vector<std::vector<int64_t>> split_output_shapes;
  std::vector<size_t> split_context_output_indices;
  std::string debug_output_name;
  std::vector<int64_t> resize_input_shape;
  std::vector<float> resize_scales;
  std::vector<int64_t> softmax_shape;
  size_t softmax_axis{};
  std::vector<int64_t> reshape_input_shape;
  std::vector<int64_t> reshape_target_shape;
  std::vector<int64_t> transpose_input_shape;
  std::vector<size_t> transpose_permutation;
  std::vector<int64_t> unsqueeze_input_shape;
  std::vector<int64_t> unsqueeze_axes;
};

class OpenClEp final : public OrtEp {
 public:
  OpenClEp(OpenClFactory& factory, opencl_ep::DeviceInfo device,
           const OrtApi& api);
  ~OpenClEp();
  static const char* ORT_API_CALL get_name(const OrtEp*) noexcept {
    return kEpName;
  }
  static OrtStatus* ORT_API_CALL get_capability(
      OrtEp*, const OrtGraph*, OrtEpGraphSupportInfo*) noexcept;
  static OrtStatus* ORT_API_CALL compile(
      OrtEp*, const OrtGraph**, const OrtNode**, size_t,
      OrtNodeComputeInfo**, OrtNode**) noexcept;
  static void ORT_API_CALL release_compute_infos(
      OrtEp*, OrtNodeComputeInfo**, size_t) noexcept;
  static OrtStatus* ORT_API_CALL get_kernel_registry(
      OrtEp*, const OrtKernelRegistry**) noexcept;
  static OrtStatus* ORT_API_CALL create_if_kernel(
      void*, const OrtKernelInfo*, OrtKernelImpl**) noexcept;

 private:
  OpenClFactory& factory_;
  opencl_ep::DeviceInfo device_;
  const OrtApi& api_;
  OrtKernelRegistry* kernel_registry_{};
};

class OpenClFactory final : public OrtEpFactory {
 public:
  OpenClFactory(const OrtApi& api, const OrtEpApi& ep_api,
                std::vector<opencl_ep::DeviceInfo> devices)
      : OrtEpFactory{},
        api_(api),
        ep_api_(ep_api),
        devices_(std::move(devices)) {
    ort_version_supported = ORT_API_VERSION;
    GetName = get_name;
    GetVendor = get_vendor;
    GetVendorId = get_vendor_id;
    GetVersion = get_version;
    GetSupportedDevices = get_supported_devices;
    CreateEp = create_ep;
    ReleaseEp = release_ep;
    CreateAllocator = create_allocator;
    ReleaseAllocator = release_allocator;
    CreateDataTransfer = create_data_transfer;
    IsStreamAware = is_stream_aware;
    CreateSyncStreamForDevice = create_sync_stream_for_device;
  }

  ~OpenClFactory() {
    for (OrtHardwareDevice* device : owned_hardware_devices_) {
      if (device != nullptr) ep_api_.ReleaseHardwareDevice(device);
    }
  }

  static const char* ORT_API_CALL get_name(const OrtEpFactory*) noexcept {
    return kEpName;
  }
  static const char* ORT_API_CALL get_vendor(const OrtEpFactory*) noexcept {
    return kEpVendor;
  }
  static uint32_t ORT_API_CALL get_vendor_id(const OrtEpFactory*) noexcept {
    return 0xFFFF;
  }
  static const char* ORT_API_CALL get_version(const OrtEpFactory*) noexcept {
    return "0.1.0";
  }
  static OrtStatus* ORT_API_CALL get_supported_devices(
      OrtEpFactory*, const OrtHardwareDevice* const*, size_t,
      OrtEpDevice**, size_t, size_t*) noexcept;
  static OrtStatus* ORT_API_CALL create_ep(
      OrtEpFactory*, const OrtHardwareDevice* const*,
      const OrtKeyValuePairs* const*, size_t, const OrtSessionOptions*,
      const OrtLogger*, OrtEp**) noexcept;
  static void ORT_API_CALL release_ep(OrtEpFactory*, OrtEp*) noexcept;
  static OrtStatus* ORT_API_CALL create_allocator(
      OrtEpFactory*, const OrtMemoryInfo*, const OrtKeyValuePairs*,
      OrtAllocator**) noexcept;
  static void ORT_API_CALL release_allocator(OrtEpFactory*,
                                              OrtAllocator*) noexcept;
  static OrtStatus* ORT_API_CALL create_data_transfer(
      OrtEpFactory*, OrtDataTransferImpl**) noexcept;
  static bool ORT_API_CALL is_stream_aware(const OrtEpFactory*) noexcept;
  static OrtStatus* ORT_API_CALL create_sync_stream_for_device(
      OrtEpFactory*, const OrtMemoryDevice*, const OrtKeyValuePairs*,
      OrtSyncStreamImpl**) noexcept;

  const OrtApi& api_;
  const OrtEpApi& ep_api_;
  std::vector<opencl_ep::DeviceInfo> devices_;
  const bool resident = resident_enabled();
  std::vector<const OrtHardwareDevice*> hardware_devices_;
  std::vector<OrtHardwareDevice*> owned_hardware_devices_;
  std::vector<std::unique_ptr<Ort::MemoryInfo>> host_memory_infos_;
  std::vector<std::unique_ptr<Ort::MemoryInfo>> device_memory_infos_;
};

OpenClEp::OpenClEp(OpenClFactory& factory, opencl_ep::DeviceInfo device,
                   const OrtApi& api)
    : OrtEp{}, factory_(factory), device_(std::move(device)), api_(api) {
  // ORT routes CPU-type hardware devices through its host allocator, so the
  // opaque-handle resident path applies only to GPU-type OpenCL devices.
  device_.resident = factory.resident &&
      (device_.type & CL_DEVICE_TYPE_GPU) != 0;
  ort_version_supported = ORT_API_VERSION;
  GetName = get_name;
  GetCapability = get_capability;
  Compile = compile;
  ReleaseNodeComputeInfos = release_compute_infos;
  // Register If through ORT's kernel registry. ORT orchestrates the branch
  // subgraphs (their nodes are partitioned to this EP as usual) while the
  // kernel itself belongs to the EP, so control flow does not fall back to CPU.
  OrtKernelRegistry* registry = nullptr;
  Ort::ThrowOnError(factory_.ep_api_.CreateKernelRegistry(&registry));
  kernel_registry_ = registry;
  const auto release_registry = [this](OrtKernelRegistry* value) {
    if (value != nullptr) factory_.ep_api_.ReleaseKernelRegistry(value);
  };
  const auto release_builder = [this](OrtKernelDefBuilder* value) {
    if (value != nullptr) factory_.ep_api_.ReleaseKernelDefBuilder(value);
  };
  const auto release_kernel_def = [this](OrtKernelDef* value) {
    if (value != nullptr) factory_.ep_api_.ReleaseKernelDef(value);
  };
  std::unique_ptr<OrtKernelRegistry, decltype(release_registry)>
      registry_guard(registry, release_registry);
  OrtKernelDefBuilder* builder = nullptr;
  Ort::ThrowOnError(factory_.ep_api_.CreateKernelDefBuilder(&builder));
  std::unique_ptr<OrtKernelDefBuilder, decltype(release_builder)>
      builder_guard(builder, release_builder);
  Ort::ThrowOnError(
      factory_.ep_api_.KernelDefBuilder_SetOperatorType(builder, "If"));
  Ort::ThrowOnError(factory_.ep_api_.KernelDefBuilder_SetDomain(builder, ""));
  Ort::ThrowOnError(
      factory_.ep_api_.KernelDefBuilder_SetSinceVersion(builder, 16, 18));
  Ort::ThrowOnError(
      factory_.ep_api_.KernelDefBuilder_SetExecutionProvider(builder, kEpName));
  Ort::ThrowOnError(factory_.ep_api_.KernelDefBuilder_SetInputMemType(
      builder, 0, OrtMemTypeCPUInput));
  Ort::ThrowOnError(factory_.ep_api_.KernelDefBuilder_SetOutputMemType(
      builder, 0, OrtMemTypeDefault));
  const OrtDataType* bool_type = nullptr;
  const OrtDataType* float_type = nullptr;
  Ort::ThrowOnError(factory_.ep_api_.GetTensorDataType(
      ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, &bool_type));
  Ort::ThrowOnError(factory_.ep_api_.GetTensorDataType(
      ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &float_type));
  const OrtDataType* bool_types[] = {bool_type};
  const OrtDataType* float_types[] = {float_type};
  Ort::ThrowOnError(factory_.ep_api_.KernelDefBuilder_AddTypeConstraint(
      builder, "B", bool_types, 1));
  Ort::ThrowOnError(factory_.ep_api_.KernelDefBuilder_AddTypeConstraint(
      builder, "V", float_types, 1));
  OrtKernelDef* kernel_def = nullptr;
  Ort::ThrowOnError(factory_.ep_api_.KernelDefBuilder_Build(builder, &kernel_def));
  std::unique_ptr<OrtKernelDef, decltype(release_kernel_def)>
      kernel_def_guard(kernel_def, release_kernel_def);
  Ort::ThrowOnError(factory_.ep_api_.KernelRegistry_AddKernel(
      registry, kernel_def, create_if_kernel, this));
  registry_guard.release();
  GetKernelRegistry = get_kernel_registry;
}

OpenClEp::~OpenClEp() {
  if (kernel_registry_ != nullptr)
    factory_.ep_api_.ReleaseKernelRegistry(kernel_registry_);
}

OrtStatus* ORT_API_CALL OpenClEp::get_kernel_registry(
    OrtEp* base, const OrtKernelRegistry** kernel_registry) noexcept {
  auto& ep = *static_cast<OpenClEp*>(base);
  if (std::getenv("OPENCL_EP_TRACE"))
    std::fprintf(stderr, "OpenCL EP: GetKernelRegistry called\n");
  *kernel_registry = ep.kernel_registry_;
  return nullptr;
}

OrtStatus* ORT_API_CALL OpenClEp::create_if_kernel(
    void* state, const OrtKernelInfo* info, OrtKernelImpl** kernel_out) noexcept {
  auto& ep = *static_cast<OpenClEp*>(state);
  if (std::getenv("OPENCL_EP_TRACE"))
    std::fprintf(stderr, "OpenCL EP: CreateIfKernel called\n");
  return ep.factory_.ep_api_.CreateIfKernel(info, kernel_out);
}

OrtStatus* ORT_API_CALL OpenClFactory::get_supported_devices(
    OrtEpFactory* base, const OrtHardwareDevice* const* available_devices,
    size_t num_available_devices,
    OrtEpDevice** ep_devices, size_t capacity, size_t* count) noexcept {
  auto& factory = *static_cast<OpenClFactory*>(base);
  *count = 0;
  if (capacity == 0 || factory.devices_.empty()) return nullptr;
  if (num_available_devices != 0 && available_devices == nullptr) {
    return status(factory.api_, ORT_INVALID_ARGUMENT,
                  "ORT hardware device list is null");
  }
  try {
    if (factory.hardware_devices_.size() != factory.devices_.size()) {
      factory.hardware_devices_.assign(factory.devices_.size(), nullptr);
      factory.owned_hardware_devices_.assign(factory.devices_.size(), nullptr);
    }
    size_t emitted = 0;
    const char* allow_cpu_setting = std::getenv("OPENCL_EP_ALLOW_CPU");
    const bool allow_cpu =
        allow_cpu_setting && std::string(allow_cpu_setting) == "1";
    for (size_t i = 0; i < factory.devices_.size() && emitted < capacity; ++i) {
      const auto& opencl_device = factory.devices_[i];
      const bool gpu_device = (opencl_device.type & CL_DEVICE_TYPE_GPU) != 0;
      // CPU-type OpenCL devices (PoCL, Intel CPU runtime) are opt-in.
      if (!gpu_device && !allow_cpu) continue;
      const auto hardware_type = gpu_device ? OrtHardwareDeviceType_GPU
                                            : OrtHardwareDeviceType_CPU;
      const auto memory_device_type = gpu_device
          ? OrtMemoryInfoDeviceType_GPU : OrtMemoryInfoDeviceType_CPU;
      const OrtHardwareDevice* match = nullptr;
      size_t matching_vendor_devices = 0;
      for (size_t j = 0; j < num_available_devices; ++j) {
        const auto* candidate = available_devices[j];
        if (candidate != nullptr &&
            factory.api_.HardwareDevice_Type(candidate) == hardware_type &&
            factory.api_.HardwareDevice_VendorId(candidate) ==
                opencl_device.vendor_id) {
          match = candidate;
          ++matching_vendor_devices;
        }
      }
      // Avoid associating an OpenCL device with the wrong ORT device when
      // multiple physical GPUs from the same vendor are present.
      if (matching_vendor_devices > 1) {
        continue;
      }
      if (match == nullptr) {
        // O build do ORT pode nao registrar nenhum hardware device de GPU
        // (ex.: Android, onde so a CPU aparece). A API do EP permite criar um
        // device virtual dentro de GetSupportedDevices para ancorar o EP.
        // Reutiliza por indice: GetSupportedDevices pode ser chamado de novo
        // para outras sessoes e nao deve duplicar o mesmo device.
        OrtHardwareDevice* created = factory.owned_hardware_devices_[i];
        if (created == nullptr) {
          OrtStatus* create_status = factory.ep_api_.CreateHardwareDevice(
              hardware_type, opencl_device.vendor_id,
              static_cast<uint32_t>(i), opencl_device.vendor_name.c_str(),
              nullptr, &created);
          if (create_status != nullptr) return create_status;
          if (created == nullptr) {
            return status(factory.api_, ORT_EP_FAIL,
                          "Could not create OpenCL hardware device");
          }
          factory.owned_hardware_devices_[i] = created;
        }
        match = created;
      }
      factory.hardware_devices_[i] = match;

      OrtKeyValuePairs* ep_metadata = nullptr;
      factory.api_.CreateKeyValuePairs(&ep_metadata);
      if (ep_metadata == nullptr) {
        return status(factory.api_, ORT_EP_FAIL,
                      "Could not allocate OpenCL EP metadata");
      }
      const std::string index = std::to_string(i);
      factory.api_.AddKeyValuePair(ep_metadata, "opencl_device_index",
                                   index.c_str());
      factory.api_.AddKeyValuePair(ep_metadata, "opencl_device_name",
                                   opencl_device.device_name.c_str());
      OrtEpDevice* ep_device = nullptr;
      OrtStatus* result = factory.ep_api_.CreateEpDevice(
          base, match, ep_metadata, nullptr, &ep_device);
      factory.api_.ReleaseKeyValuePairs(ep_metadata);
      if (result != nullptr) return result;

      // The allocator's OrtMemoryInfo must identify the same ORT device as
      // the OrtEpDevice. The OpenCL enumeration index is not ORT's device id.
      const uint32_t ort_device_id =
          factory.api_.HardwareDevice_DeviceId(match);
      auto host_memory_info = std::make_unique<Ort::MemoryInfo>(
          "OpenCLHost", memory_device_type,
          factory.api_.HardwareDevice_VendorId(match), ort_device_id,
          OrtDeviceMemoryType_HOST_ACCESSIBLE, 0,
          OrtAllocatorType::OrtDeviceAllocator);
      result = factory.ep_api_.EpDevice_AddAllocatorInfo(ep_device,
                                                          *host_memory_info);
      if (result != nullptr) return result;
      factory.host_memory_infos_.push_back(std::move(host_memory_info));
      if (factory.resident && gpu_device) {
        auto device_memory_info = std::make_unique<Ort::MemoryInfo>(
            "OpenCLDevice", memory_device_type,
            factory.api_.HardwareDevice_VendorId(match), ort_device_id,
            OrtDeviceMemoryType_DEFAULT, 0, OrtAllocatorType::OrtDeviceAllocator);
        result = factory.ep_api_.EpDevice_AddAllocatorInfo(ep_device,
                                                            *device_memory_info);
        if (result != nullptr) return result;
        factory.device_memory_infos_.push_back(std::move(device_memory_info));
      }
      ep_devices[emitted++] = ep_device;
    }
    *count = emitted;
    return nullptr;
  } catch (const Ort::Exception& ex) {
    return status(factory.api_, ex.GetOrtErrorCode(), ex.what());
  } catch (const std::exception& ex) {
    return status(factory.api_, ORT_EP_FAIL, ex.what());
  } catch (...) {
    return status(factory.api_, ORT_EP_FAIL,
                  "Unknown error while matching OpenCL devices to ORT hardware");
  }
}

OrtStatus* ORT_API_CALL OpenClFactory::create_ep(
    OrtEpFactory* base, const OrtHardwareDevice* const* devices,
    const OrtKeyValuePairs* const*, size_t count, const OrtSessionOptions*,
    const OrtLogger*, OrtEp** ep) noexcept {
  auto& factory = *static_cast<OpenClFactory*>(base);
  *ep = nullptr;
  if (count != 1 || devices == nullptr) {
    return status(factory.api_, ORT_INVALID_ARGUMENT,
                  "OpenCL EP instance requires its selected GPU device");
  }
  const auto selected = std::find(factory.hardware_devices_.begin(),
                                  factory.hardware_devices_.end(), devices[0]);
  if (selected == factory.hardware_devices_.end()) {
    return status(factory.api_, ORT_INVALID_ARGUMENT,
                  "No unique OpenCL GPU matches the selected ORT device");
  }
  const size_t index = static_cast<size_t>(
      std::distance(factory.hardware_devices_.begin(), selected));
  try {
    *ep = new OpenClEp(factory, factory.devices_[index], factory.api_);
    return nullptr;
  } catch (const std::exception& ex) {
    return status(factory.api_, ORT_EP_FAIL, ex.what());
  } catch (...) {
    return status(factory.api_, ORT_EP_FAIL, "Could not create OpenCL EP");
  }
}

void ORT_API_CALL OpenClFactory::release_ep(OrtEpFactory*, OrtEp* ep) noexcept {
  delete static_cast<OpenClEp*>(ep);
}

OrtStatus* ORT_API_CALL OpenClFactory::create_allocator(
    OrtEpFactory* base, const OrtMemoryInfo* memory_info,
    const OrtKeyValuePairs*, OrtAllocator** allocator) noexcept {
  auto& factory = *static_cast<OpenClFactory*>(base);
  *allocator = nullptr;
  if (memory_info == nullptr) {
    return status(factory.api_, ORT_INVALID_ARGUMENT,
                  "OpenCL allocator requires memory info");
  }
  try {
    const char* name = nullptr;
    OrtStatus* name_status = factory.api_.MemoryInfoGetName(memory_info, &name);
    if (name_status != nullptr) return name_status;
    if (name != nullptr && std::string(name) == "OpenCLDevice") {
      const auto* memory_device =
          factory.ep_api_.MemoryInfo_GetMemoryDevice(memory_info);
      const auto memory_type = memory_device == nullptr
          ? OrtMemoryInfoDeviceType_CPU
          : factory.ep_api_.MemoryDevice_GetDeviceType(memory_device);
      if (memory_device == nullptr ||
          (memory_type != OrtMemoryInfoDeviceType_GPU &&
           memory_type != OrtMemoryInfoDeviceType_CPU) ||
          factory.ep_api_.MemoryDevice_GetMemoryType(memory_device) !=
              OrtDeviceMemoryType_DEFAULT) {
        return status(factory.api_, ORT_INVALID_ARGUMENT,
                      "Invalid OpenCL device memory info");
      }
      const auto vendor =
          factory.ep_api_.MemoryDevice_GetVendorId(memory_device);
      const auto id = factory.ep_api_.MemoryDevice_GetDeviceId(memory_device);
      for (size_t i = 0; i < factory.hardware_devices_.size(); ++i) {
        const auto* hardware = factory.hardware_devices_[i];
        if (hardware != nullptr &&
            factory.api_.HardwareDevice_VendorId(hardware) == vendor &&
            factory.api_.HardwareDevice_DeviceId(hardware) == id &&
            (factory.devices_[i].type &
             (memory_type == OrtMemoryInfoDeviceType_GPU
                  ? CL_DEVICE_TYPE_GPU
                  : CL_DEVICE_TYPE_CPU)) != 0) {
          *allocator =
              new opencl_ep::ResidentAllocator(memory_info, factory.devices_[i]);
          return nullptr;
        }
      }
      return status(factory.api_, ORT_INVALID_ARGUMENT,
                    "No matching OpenCL GPU for resident allocator");
    }
    *allocator = new HostAccessibleAllocator(memory_info);
    return nullptr;
  } catch (const std::exception& ex) {
    return status(factory.api_, ORT_EP_FAIL, ex.what());
  } catch (...) {
    return status(factory.api_, ORT_EP_FAIL,
                  "Could not create OpenCL host allocator");
  }
}

void ORT_API_CALL OpenClFactory::release_allocator(
    OrtEpFactory*, OrtAllocator* allocator) noexcept {
  if (allocator == nullptr) return;
  if (allocator->Alloc == opencl_ep::ResidentAllocator::allocate) {
    delete static_cast<opencl_ep::ResidentAllocator*>(allocator);
    return;
  }
  delete static_cast<HostAccessibleAllocator*>(allocator);
}

namespace {
struct ExperimentalTransfers final : OrtDataTransferImpl {
  explicit ExperimentalTransfers(OpenClFactory& factory_in)
      : OrtDataTransferImpl{}, factory(factory_in) {
    ort_version_supported = ORT_API_VERSION;
    Release = release;
    CanCopy = can_copy;
    CopyTensors = copy;
  }
  static void ORT_API_CALL release(OrtDataTransferImpl* p) noexcept {
    delete static_cast<ExperimentalTransfers*>(p);
  }
  static bool ORT_API_CALL can_copy(const OrtDataTransferImpl* p,
                                   const OrtMemoryDevice* src,
                                   const OrtMemoryDevice* dst) noexcept {
    auto& self = *static_cast<const ExperimentalTransfers*>(p);
    try {
    for (size_t i = 0; i < self.factory.hardware_devices_.size(); ++i) {
      const auto* hw = self.factory.hardware_devices_[i];
      if (!hw) continue;
      opencl_ep::ResidentTransfer transfer(
          self.factory.api_, self.factory.ep_api_, self.factory.devices_[i],
          self.factory.api_.HardwareDevice_DeviceId(hw));
      if (transfer.CanCopy(&transfer, src, dst)) return true;
    }
    } catch (...) { return false; }
    return false;
  }
  static OrtStatus* ORT_API_CALL copy(OrtDataTransferImpl* p,
                                     const OrtValue** src, OrtValue** dst,
                                     OrtSyncStream** streams, size_t count) noexcept {
    auto& self = *static_cast<ExperimentalTransfers*>(p);
    if (count && (!src || !dst))
      return self.factory.api_.CreateStatus(ORT_INVALID_ARGUMENT, "Invalid transfer");
    try {
      for (size_t n = 0; n < count; ++n) {
        if (streams && streams[n])
          return self.factory.api_.CreateStatus(ORT_INVALID_ARGUMENT, "Unsupported transfer stream");
        if (!src[n] || !dst[n])
          return self.factory.api_.CreateStatus(ORT_INVALID_ARGUMENT, "Null tensor");
        const auto* from = self.factory.ep_api_.Value_GetMemoryDevice(src[n]);
        const auto* to = self.factory.ep_api_.Value_GetMemoryDevice(dst[n]);
        bool found = false;
        for (size_t i = 0; i < self.factory.hardware_devices_.size(); ++i) {
          const auto* hw = self.factory.hardware_devices_[i];
          if (!hw) continue;
          opencl_ep::ResidentTransfer transfer(
              self.factory.api_, self.factory.ep_api_, self.factory.devices_[i],
              self.factory.api_.HardwareDevice_DeviceId(hw));
          if (!transfer.CanCopy(&transfer, from, to)) continue;
          OrtStatus* result = transfer.CopyTensors(&transfer, &src[n], &dst[n],
                                                    nullptr, 1);
          if (result) return result;
          found = true;
          break;
        }
        if (!found)
          return self.factory.api_.CreateStatus(ORT_INVALID_ARGUMENT,
                                                 "No matching OpenCL transfer");
      }
      return nullptr;
    } catch (const std::exception& ex) {
      return self.factory.api_.CreateStatus(ORT_EP_FAIL, ex.what());
    } catch (...) {
      return self.factory.api_.CreateStatus(ORT_EP_FAIL, "OpenCL transfer failed");
    }
  }
  OpenClFactory& factory;
};
}  // namespace

OrtStatus* ORT_API_CALL OpenClFactory::create_data_transfer(
    OrtEpFactory* base, OrtDataTransferImpl** data_transfer) noexcept {
  *data_transfer = nullptr;
  if (!static_cast<OpenClFactory*>(base)->resident) return nullptr;
  try {
    *data_transfer = new ExperimentalTransfers(*static_cast<OpenClFactory*>(base));
    return nullptr;
  } catch (...) {
    return static_cast<OpenClFactory*>(base)->api_.CreateStatus(
        ORT_EP_FAIL, "Could not create OpenCL transfer");
  }
}

bool ORT_API_CALL OpenClFactory::is_stream_aware(
    const OrtEpFactory*) noexcept {
  return false;
}

OrtStatus* ORT_API_CALL OpenClFactory::create_sync_stream_for_device(
    OrtEpFactory*, const OrtMemoryDevice*, const OrtKeyValuePairs*,
    OrtSyncStreamImpl** stream) noexcept {
  *stream = nullptr;
  return nullptr;
}

OrtStatus* ORT_API_CALL OpenClEp::get_capability(
    OrtEp* base, const OrtGraph* graph,
    OrtEpGraphSupportInfo* support_info) noexcept {
  auto& ep = *static_cast<OpenClEp*>(base);
  try {
    const auto nodes = Ort::ConstGraph(graph).GetNodes();
    if (ep.device_.resident) {
      for (const auto& node : nodes) {
        if (node.GetOperatorType()=="LSTM" || node.GetOperatorType()=="QuantizeLinear") {
          ep.device_.blocked_sums=true;
        }
        if (node.GetOperatorType()=="QuantizeLinear") {
          // Requantization amplifies tiny rounding differences, so keep the
          // accumulation order of the direct kernels in quantized graphs.
          ep.device_.quantized=true;
        }
      }
    }
    std::unordered_set<size_t> fused_node_ids;
    std::unordered_set<std::string> graph_outputs;
    for (auto& value : Ort::ConstGraph(graph).GetOutputs())
      graph_outputs.insert(value.GetName());
    if (ep.device_.resident) {
      for (const auto& q : nodes) {
        if (q.GetOperatorType()!="QuantizeLinear" || !opencl_ep::make_resident_op(q).global)
          continue;
        const auto inputs=q.GetInputs(), outputs=q.GetOutputs();
        if (!inputs[1].IsConstantInitializer() || !inputs[2].IsConstantInitializer() ||
            graph_outputs.count(outputs[0].GetName())) continue;
        const auto consumers=outputs[0].GetConsumers();
        if (consumers.size()!=1) continue;
        const auto& dq=consumers[0].node;
        if (dq.GetOperatorType()!="DequantizeLinear" || !opencl_ep::make_resident_op(dq).global)
          continue;
        const auto deq=dq.GetInputs();
        if (deq[0].GetName()!=outputs[0].GetName() ||
            deq[1].GetName()!=inputs[1].GetName() || deq[2].GetName()!=inputs[2].GetName()) continue;
        const OrtNode* pair[]={q,dq};
        auto* error=ep.factory_.ep_api_.EpGraphSupportInfo_AddNodesToFuse(support_info,pair,2,nullptr);
        if (error) return error;
        fused_node_ids.insert(q.GetId());
        fused_node_ids.insert(dq.GetId());
      }
    }
    if (std::getenv("OPENCL_EP_TRACE"))
      std::fprintf(stderr,"OpenCL nodes=%zu QDQ pairs=%zu\n",nodes.size(),fused_node_ids.size()/2);
    const auto* cache_setting=std::getenv("OPENCL_EP_DECODE_ONCE");
    if (ep.device_.resident && (!cache_setting || *cache_setting!='0')) {
      std::unordered_map<std::string,const Ort::ConstNode*> constants;
      for (auto& node : nodes) {
        if (node.GetOperatorType()!="DequantizeLinear" ||
            fused_node_ids.count(node.GetId()) || !opencl_ep::make_resident_op(node).global)
          continue;
        const auto inputs=node.GetInputs(), outputs=node.GetOutputs();
        if (outputs[0].GetConsumers().size()!=1 || graph_outputs.count(outputs[0].GetName()) ||
            !std::all_of(inputs.begin(),inputs.end(),[](auto& v){return v.IsConstantInitializer();}))
          continue;
        constants.emplace(outputs[0].GetName(),&node);
      }
      for (auto& conv : nodes) {
        if (conv.GetOperatorType()!="Conv") continue;
        const auto in=conv.GetInputs();
        if (in.size()!=3) continue;
        auto w=constants.find(in[1].GetName()), b=constants.find(in[2].GetName());
        if (w==constants.end() || b==constants.end()) continue;
        std::vector<int64_t> x,weights,y,strides,pads,dilations;
        int64_t groups=1;
        bool bias=false;
        if (!conv2d_node(conv,x,weights,y,strides,pads,dilations,groups,bias)) continue;
        const OrtNode* partition[]={*w->second,*b->second,conv};
        auto* err=ep.factory_.ep_api_.EpGraphSupportInfo_AddNodesToFuse(
            support_info,partition,3,nullptr);
        if (err) return err;
        fused_node_ids.insert(conv.GetId());
        fused_node_ids.insert(w->second->GetId());
        fused_node_ids.insert(b->second->GetId());
      }
    }
    for (const auto& mul : nodes) {
      if (mul.GetOperatorType() != "Mul") continue;
      for (const auto& sigmoid : nodes) {
        std::vector<int64_t> silu_shape;
        if (!silu_fusion(sigmoid, mul, silu_shape)) continue;
        const auto sigmoid_inputs = sigmoid.GetInputs();
        const Ort::ConstNode* producer_add = nullptr;
        for (const auto& candidate : nodes) {
          if (candidate.GetOperatorType() != "Add") continue;
          const auto candidate_outputs = candidate.GetOutputs();
          if (candidate_outputs.size() == 1 &&
              candidate_outputs[0].GetName() == sigmoid_inputs[0].GetName()) {
            producer_add = &candidate;
            break;
          }
        }
        if (producer_add != nullptr) {
          const auto add_consumers =
              producer_add->GetOutputs()[0].GetConsumers();
          const bool exact_consumers =
              add_consumers.size() == 2 &&
              std::any_of(add_consumers.begin(), add_consumers.end(),
                          [&sigmoid](const auto& consumer) {
                            return consumer.node.GetId() == sigmoid.GetId();
                          }) &&
              std::any_of(add_consumers.begin(), add_consumers.end(),
                          [&mul](const auto& consumer) {
                            return consumer.node.GetId() == mul.GetId();
                          });
          opencl_ep::ElementwiseOp add_op{};
          std::vector<int64_t> add_lhs, add_rhs, add_output;
          if (exact_consumers &&
              elementwise_op(*producer_add, add_op, add_lhs, add_rhs,
                             add_output) &&
              add_output == silu_shape) {
            const OrtNode* nodes_to_fuse[] = {
                static_cast<const OrtNode*>(*producer_add),
                static_cast<const OrtNode*>(sigmoid),
                static_cast<const OrtNode*>(mul)};
            OrtStatus* result =
                ep.factory_.ep_api_.EpGraphSupportInfo_AddNodesToFuse(
                    support_info, nodes_to_fuse, 3, nullptr);
            if (result != nullptr) return result;
            fused_node_ids.insert(producer_add->GetId());
            fused_node_ids.insert(sigmoid.GetId());
            fused_node_ids.insert(mul.GetId());
            break;
          }
        }
        if (fused_node_ids.count(mul.GetId()) != 0) break;
        const Ort::ConstNode* producer_conv = nullptr;
        for (const auto& candidate : nodes) {
          if (candidate.GetOperatorType() != "Conv") continue;
          const auto candidate_outputs = candidate.GetOutputs();
          if (candidate_outputs.size() == 1 &&
              candidate_outputs[0].GetName() ==
                  sigmoid_inputs[0].GetName()) {
            producer_conv = &candidate;
            break;
          }
        }
        if (producer_conv == nullptr || fused_node_ids.count(producer_conv->GetId())) {
          continue;
        }
        const auto conv_outputs = producer_conv->GetOutputs();
        const auto conv_consumers = conv_outputs[0].GetConsumers();
        if (conv_consumers.size() != 2 ||
            std::none_of(conv_consumers.begin(), conv_consumers.end(),
                         [&sigmoid](const auto& consumer) {
                           return consumer.node.GetId() == sigmoid.GetId();
                         }) ||
            std::none_of(conv_consumers.begin(), conv_consumers.end(),
                         [&mul](const auto& consumer) {
                           return consumer.node.GetId() == mul.GetId();
                         })) {
          continue;
        }
        std::vector<int64_t> conv_input, conv_weights, conv_output;
        std::vector<int64_t> conv_strides, conv_pads, conv_dilations;
        int64_t conv_groups = 1;
        bool conv_has_bias = false;
        if (!conv2d_node(*producer_conv, conv_input, conv_weights, conv_output,
                         conv_strides, conv_pads, conv_dilations, conv_groups,
                         conv_has_bias) ||
            conv_output != silu_shape) {
          continue;
        }
        const OrtNode* nodes_to_fuse[] = {
            static_cast<const OrtNode*>(*producer_conv),
            static_cast<const OrtNode*>(sigmoid),
            static_cast<const OrtNode*>(mul)};
        OrtStatus* result = ep.factory_.ep_api_.EpGraphSupportInfo_AddNodesToFuse(
            support_info, nodes_to_fuse, 3, nullptr);
        if (result != nullptr) return result;
        fused_node_ids.insert(producer_conv->GetId());
        fused_node_ids.insert(sigmoid.GetId());
        fused_node_ids.insert(mul.GetId());
        break;
      }
    }
    for (const auto& mul : nodes) {
      if (fused_node_ids.count(mul.GetId()) != 0) continue;
      if (mul.GetOperatorType() != "Mul") continue;
      for (const auto& sigmoid : nodes) {
        if (fused_node_ids.count(sigmoid.GetId()) != 0) continue;
        std::vector<int64_t> fused_shape;
        if (!silu_fusion(sigmoid, mul, fused_shape)) continue;
        const OrtNode* nodes_to_fuse[] = {
            static_cast<const OrtNode*>(sigmoid),
            static_cast<const OrtNode*>(mul)};
        OrtStatus* result = ep.factory_.ep_api_.EpGraphSupportInfo_AddNodesToFuse(
            support_info, nodes_to_fuse, 2, nullptr);
        if (result != nullptr) return result;
        fused_node_ids.insert(sigmoid.GetId());
        fused_node_ids.insert(mul.GetId());
        break;
      }
    }
    for (const auto& node : nodes) {
      if (fused_node_ids.count(node.GetId()) != 0) continue;
      if (node.GetOperatorType()=="LSTM") {
        const auto outputs=node.GetOutputs();
        if (outputs.empty() || outputs[0]==nullptr) continue;
        bool extra_output=false;
        for (size_t j=1;j<outputs.size();++j)
          if (outputs[j]!=nullptr && graph_outputs.count(outputs[j].GetName())) extra_output=true;
        if (extra_output) continue;
      }
      opencl_ep::ElementwiseOp op{};
      size_t concat_axis = 0;
      std::vector<std::vector<int64_t>> concat_inputs;
      std::vector<size_t> concat_axis_lengths;
      std::vector<int64_t> concat_output;
      std::vector<int64_t> pool_input;
      std::vector<int64_t> pool_output;
      std::vector<int64_t> pool_kernel;
      std::vector<int64_t> pool_strides;
      std::vector<int64_t> pool_pads;
      std::vector<int64_t> ew_lhs_shape, ew_rhs_shape, ew_output_shape;
      std::vector<int64_t> resize_input, resize_output;
      float resize_height = 0.0F, resize_width = 0.0F;
      std::vector<int64_t> conv_input;
      std::vector<int64_t> conv_weights;
      std::vector<int64_t> conv_output;
      std::vector<int64_t> conv_strides;
      std::vector<int64_t> conv_pads;
      std::vector<int64_t> conv_dilations;
      int64_t conv_groups = 1;
      bool conv_has_bias = false;
      const bool supported_conv =
          conv2d_node(node, conv_input, conv_weights, conv_output,
                      conv_strides, conv_pads, conv_dilations, conv_groups,
                      conv_has_bias);
      size_t split_axis = 0;
      std::vector<int64_t> split_input;
      std::vector<std::vector<int64_t>> split_outputs;
      const bool valid_split =
          split_node(node, split_axis, split_input, split_outputs);
      bool count_include_pad = false;
      const bool is_pool =
          pool2d_node(node, false, pool_input, pool_output, pool_kernel,
                      pool_strides, pool_pads, count_include_pad) ||
           pool2d_node(node, true, pool_input, pool_output, pool_kernel,
                       pool_strides, pool_pads, count_include_pad);
      const bool is_resize =
          resize_nearest_node(node, resize_input, resize_output, resize_height,
                              resize_width);
      std::vector<int64_t> softmax_shape;
      size_t softmax_axis = 0;
      const bool is_softmax =
          softmax_node(node, softmax_shape, softmax_axis);
      std::vector<int64_t> reshape_input, reshape_output, reshape_target;
      const bool is_reshape =
          reshape_node(node, reshape_input, reshape_output, reshape_target);
      std::vector<int64_t> transpose_input, transpose_output;
      std::vector<size_t> transpose_permutation;
      const bool is_transpose =
          transpose_node(node, transpose_input, transpose_output,
                         transpose_permutation);
      std::vector<int64_t> unsqueeze_input, unsqueeze_output, unsqueeze_axes;
      const bool is_unsqueeze =
          unsqueeze_node(node, unsqueeze_input, unsqueeze_output,
                         unsqueeze_axes);
      const bool supported =
          supported_conv ||
          is_resize ||
          is_softmax ||
          is_reshape ||
          is_transpose ||
          is_unsqueeze ||
           valid_split ||
          elementwise_op(node, op, ew_lhs_shape, ew_rhs_shape,
                         ew_output_shape) ||
          concat_node(node, concat_axis, concat_inputs, concat_axis_lengths,
                      concat_output) ||
           is_pool || (ep.device_.resident &&
                       [&] {
                         const auto plan = opencl_ep::make_resident_op(node);
                         return plan.global != 0 || plan.dynamic_shape_copy ||
                                plan.dynamic_float_unary ||
                                plan.dynamic_bool_unary ||
                                plan.dynamic_float_binary ||
                                plan.dynamic_integral_binary ||
                                plan.dynamic_bool_binary ||
                                plan.dynamic_compare ||
                                plan.dynamic_shape_concat ||
                                plan.dynamic_single_concat ||
                                plan.dynamic_cast_i64_float ||
                                plan.dynamic_shape_transpose ||
                                plan.dynamic_argmax || plan.dynamic_softmax ||
                                plan.dynamic_gather || plan.dynamic_where ||
                                plan.dynamic_onehot || plan.dynamic_slice ||
                                plan.dynamic_split ||
                                plan.dynamic_shape_metadata ||
                                plan.dynamic_constant_of_shape ||
                                plan.dynamic_reduce || plan.dynamic_clip ||
                                plan.dynamic_integral_clip ||
                                plan.dynamic_reshape || plan.dynamic_expand ||
                                plan.dynamic_tile || plan.dynamic_maxpool ||
                                plan.dynamic_gather_nd ||
                                plan.dynamic_global_average_pool ||
                                plan.dynamic_size || plan.dynamic_cumsum ||
                                plan.dynamic_range || plan.dynamic_nonzero ||
                                plan.dynamic_pad || plan.dynamic_scatter_nd ||
                                plan.dynamic_roi_align ||
                                plan.dynamic_resize_linear ||
                                plan.dynamic_nms;
                       }()) ||
          (ep.device_.resident && dynamic_gemm_enabled() && dynamic_gemm_node(node) &&
           opencl_ep::make_resident_op(node).global == 0) ||
          (ep.device_.resident && dynamic_gemm_enabled() &&
           [&] {
             std::vector<int64_t> x, w, y, s, p, d;
             int64_t g = 1;
             bool b = false;
             return dynamic_conv_node(node, w, s, p, d, g, b) &&
                    !conv2d_node(node, x, w, y, s, p, d, g, b);
           }()) ||
          (ep.device_.resident && dynamic_gemm_enabled() &&
           dynamic_gridsample_node(node) &&
           opencl_ep::make_resident_op(node).global == 0) ||
          (ep.device_.resident && dynamic_gemm_enabled() &&
           [&] {
             std::size_t size = 0;
             return dynamic_lstm_node(node, &size) &&
                    opencl_ep::make_resident_op(node).global == 0;
           }());
      if (!supported) {
        // Nodes with a registered kernel in this EP's kernel registry (e.g.
        // If, whose subgraph orchestration ORT provides) run as single nodes.
        const OrtKernelDef* kernel_def = nullptr;
        OrtStatus* lookup =
            ep.factory_.ep_api_.EpGraphSupportInfo_LookUpKernel(
                support_info, static_cast<const OrtNode*>(node), &kernel_def);
        if (lookup != nullptr) return lookup;
        if (kernel_def != nullptr) {
          OrtStatus* result = ep.factory_.ep_api_.EpGraphSupportInfo_AddSingleNode(
              support_info, static_cast<const OrtNode*>(node));
          if (result != nullptr) return result;
          continue;
        }
        if (std::getenv("OPENCL_EP_TRACE"))
          std::fprintf(stderr, "Rejected %s v%d resident=%d %s\n",
                       node.GetOperatorType().c_str(), node.GetSinceVersion(),
                       ep.device_.resident ? 1 : 0, node.GetName().c_str());
        continue;
      }
      {
        const OrtNode* nodes_to_fuse[] = {
            static_cast<const OrtNode*>(node)};
        OrtStatus* result = ep.factory_.ep_api_.EpGraphSupportInfo_AddNodesToFuse(
            support_info, nodes_to_fuse, 1, nullptr);
        if (result != nullptr) return result;
        fused_node_ids.insert(node.GetId());
      }
    }
    if (ep.device_.resident) {
      // Fuse consecutive single-consumer elementwise nodes into one kernel.
      const char* chain_setting = std::getenv("OPENCL_EP_CHAIN");
      const auto shape_of = [](const Ort::ConstValueInfo& v) {
        return v.TypeInfo().GetTensorTypeAndShapeInfo().GetShape();
      };
      for (const auto& first : nodes) {
        if (!chain_setting || std::string(chain_setting) != "1") break;
        if (fused_node_ids.count(first.GetId()) != 0 ||
            !opencl_ep::chainable_op(first.GetOperatorType()))
          continue;
        std::vector<int64_t> common = shape_of(first.GetOutputs()[0]);
        if (common.empty()) continue;
        bool compatible = true;
        for (const auto& input : first.GetInputs())
          if (!input || shape_of(input) != common) compatible = false;
        if (!compatible) continue;
        std::vector<const OrtNode*> chain{static_cast<const OrtNode*>(first)};
        const Ort::ConstNode* current = &first;
        while (chain.size() < 4) {
          const auto outputs = current->GetOutputs();
          if (outputs.size() != 1 || outputs[0] == nullptr ||
              graph_outputs.count(outputs[0].GetName()))
            break;
          const auto consumers = outputs[0].GetConsumers();
          if (consumers.size() != 1) break;
          const auto& next = consumers[0].node;
          if (fused_node_ids.count(next.GetId()) != 0 ||
              !opencl_ep::chainable_op(next.GetOperatorType()) ||
              shape_of(next.GetOutputs()[0]) != common)
            break;
          for (const auto& input : next.GetInputs())
            if (!input || shape_of(input) != common) compatible = false;
          if (!compatible) break;
          chain.push_back(static_cast<const OrtNode*>(next));
          current = &next;
        }
        if (chain.size() < 2) continue;
        auto* error = ep.factory_.ep_api_.EpGraphSupportInfo_AddNodesToFuse(
            support_info, chain.data(), chain.size(), nullptr);
        if (error) return error;
        for (const auto* node : chain)
          fused_node_ids.insert(Ort::ConstNode(node).GetId());
      }
    }
    return nullptr;
  } catch (const Ort::Exception& ex) {
    return status(ep.api_, ex.GetOrtErrorCode(), ex.what());
  } catch (const std::exception& ex) {
    return status(ep.api_, ORT_EP_FAIL, ex.what());
  } catch (...) {
    return status(ep.api_, ORT_EP_FAIL, "Unknown OpenCL capability error");
  }
}

OrtStatus* ORT_API_CALL OpenClEp::compile(
    OrtEp* base, const OrtGraph** graphs, const OrtNode** fused_nodes,
    size_t count,
    OrtNodeComputeInfo** infos, OrtNode** context_nodes) noexcept {
  auto& ep = *static_cast<OpenClEp*>(base);
  for (size_t i = 0; i < count; ++i) {
    infos[i] = nullptr;
    if (context_nodes != nullptr) context_nodes[i] = nullptr;
  }
  try {
    for (size_t i = 0; i < count; ++i) {
      const auto nodes = Ort::ConstGraph(graphs[i]).GetNodes();
      opencl_ep::ElementwiseOp op{};
      const bool qdq=nodes.size()==2 && (nodes[0].GetOperatorType()=="QuantizeLinear" ||
                                        nodes[1].GetOperatorType()=="QuantizeLinear");
      if (ep.device_.resident && (nodes.size()==1 || qdq)) {
        const auto& source_node =
            nodes[qdq && nodes[1].GetOperatorType()=="QuantizeLinear" ? 1 : 0];
        auto plan = opencl_ep::make_resident_op(source_node, qdq);
        if (plan.global || plan.dynamic_shape_copy ||
            plan.dynamic_float_unary || plan.dynamic_float_binary ||
            plan.dynamic_integral_binary ||
            plan.dynamic_bool_unary ||
            plan.dynamic_bool_binary ||
            plan.dynamic_compare ||
            plan.dynamic_shape_concat || plan.dynamic_cast_i64_float ||
            plan.dynamic_single_concat ||
            plan.dynamic_shape_transpose || plan.dynamic_argmax ||
            plan.dynamic_softmax || plan.dynamic_gather ||
            plan.dynamic_where || plan.dynamic_onehot ||
            plan.dynamic_slice || plan.dynamic_split ||
            plan.dynamic_shape_metadata ||
            plan.dynamic_constant_of_shape || plan.dynamic_reduce ||
            plan.dynamic_clip || plan.dynamic_integral_clip ||
            plan.dynamic_reshape || plan.dynamic_expand || plan.dynamic_tile ||
            plan.dynamic_maxpool || plan.dynamic_gather_nd ||
            plan.dynamic_global_average_pool || plan.dynamic_size ||
            plan.dynamic_cumsum || plan.dynamic_range ||
            plan.dynamic_nonzero || plan.dynamic_pad ||
            plan.dynamic_scatter_nd || plan.dynamic_roi_align ||
            plan.dynamic_resize_linear || plan.dynamic_nms) {
          auto info = std::make_unique<ElementwiseComputeInfo>(ep.api_, ep.device_, op);
          plan.bind_inputs(source_node, Ort::ConstNode(fused_nodes[i]));
          plan.debug_name = Ort::ConstNode(fused_nodes[i]).GetName();
          if (std::getenv("OPENCL_EP_TRACE")) {
            std::fprintf(stderr, "Resident partition %s: %s logical=%zu\n",
                         Ort::ConstNode(fused_nodes[i]).GetName().c_str(),
                         plan.origin.c_str(), plan.input_map.size());
            for (size_t j = 0; j < plan.input_map.size(); ++j)
              std::fprintf(stderr, "  operand=%zu name=%s context_slot=%zu\n",
                           j, plan.input_names[j].c_str(), plan.input_map[j]);
          }
          // Record output identities so duplicated debug graph outputs can
          // be filled from the tensor that already holds their value.
          const auto partition_outputs =
              Ort::ConstGraph(graphs[i]).GetOutputs();
          plan.output_shapes.resize(partition_outputs.size());
          plan.output_source_indices.resize(partition_outputs.size());
          plan.output_names.reserve(partition_outputs.size());
          for (const auto& value : partition_outputs)
            plan.output_names.push_back(value.GetName());
          for (size_t index = 0; index < partition_outputs.size(); ++index) {
            plan.output_source_indices[index] = index;
            for (size_t prior = 0; prior < index; ++prior)
              if (partition_outputs[prior].GetName() ==
                  partition_outputs[index].GetName()) {
                plan.output_source_indices[index] = prior;
                break;
              }
            const auto value_info = partition_outputs[index].TypeInfo();
            if (value_info.GetONNXType() == ONNX_TYPE_TENSOR)
              plan.output_shapes[index] = value_info
                  .GetTensorTypeAndShapeInfo().GetShape();
          }
          info->extra = std::move(plan);
          infos[i] = info.release();
          continue;
        }
      }
      if (ep.device_.resident && nodes.size() == 1 &&
          dynamic_gemm_enabled() && dynamic_gemm_node(nodes[0]) &&
          opencl_ep::make_resident_op(nodes[0]).global == 0) {
        const auto node_inputs = nodes[0].GetInputs();
        const auto inputs = Ort::ConstNode(fused_nodes[i]).GetInputs();
        const auto slot = [&](const std::string& name) -> size_t {
          for (size_t j = 0; j < inputs.size(); ++j)
            if (inputs[j].GetName() == name) return j;
          throw std::runtime_error("Missing dynamic Gemm input: " + name);
        };
        auto info =
            std::make_unique<ElementwiseComputeInfo>(ep.api_, ep.device_, op);
        info->dynamic_gemm = true;
        info->gemm_trans =
            opencl_ep::attribute(nodes[0], "transB", int64_t{0}) != 0;
        info->gemm_bias =
            node_inputs.size() == 3 && node_inputs[2] != nullptr;
        info->gemm_slots = {slot(node_inputs[0].GetName()),
                            slot(node_inputs[1].GetName())};
        if (info->gemm_bias)
          info->gemm_slots.push_back(slot(node_inputs[2].GetName()));
        infos[i] = info.release();
        continue;
      }
      if (ep.device_.resident && nodes.size() == 1 &&
          dynamic_gemm_enabled() && nodes[0].GetOperatorType() == "Conv") {
        std::vector<int64_t> dw, ds, dp, dd;
        int64_t dg = 1;
        bool db = false;
        std::vector<int64_t> sx, sw, sy, ss, sp, sd;
        int64_t sg = 1;
        bool sb = false;
        if (dynamic_conv_node(nodes[0], dw, ds, dp, dd, dg, db) &&
            !conv2d_node(nodes[0], sx, sw, sy, ss, sp, sd, sg, sb)) {
          const auto node_inputs = nodes[0].GetInputs();
          const auto inputs = Ort::ConstNode(fused_nodes[i]).GetInputs();
          const auto slot = [&](const std::string& name) -> size_t {
            for (size_t j = 0; j < inputs.size(); ++j)
              if (inputs[j].GetName() == name) return j;
            throw std::runtime_error("Missing dynamic Conv input: " + name);
          };
          auto info =
              std::make_unique<ElementwiseComputeInfo>(ep.api_, ep.device_, op);
          info->dynamic_conv = true;
          info->op = opencl_ep::ElementwiseOp::Conv;
          info->conv_weight_shape = dw;
          info->conv_strides = ds;
          info->conv_pads = dp;
          info->conv_dilations = dd;
          info->conv_groups = dg;
          info->conv_has_bias = db;
          info->conv_slots = {slot(node_inputs[0].GetName()),
                              slot(node_inputs[1].GetName())};
          if (db)
            info->conv_slots.push_back(slot(node_inputs[2].GetName()));
          infos[i] = info.release();
          continue;
        }
      }
      if (ep.device_.resident && nodes.size() == 1 &&
          dynamic_gemm_enabled() && dynamic_gridsample_node(nodes[0]) &&
          opencl_ep::make_resident_op(nodes[0]).global == 0) {
        const auto node_inputs = nodes[0].GetInputs();
        const auto inputs = Ort::ConstNode(fused_nodes[i]).GetInputs();
        const auto slot = [&](const std::string& name) -> size_t {
          for (size_t j = 0; j < inputs.size(); ++j)
            if (inputs[j].GetName() == name) return j;
          throw std::runtime_error("Missing dynamic GridSample input: " + name);
        };
        auto info =
            std::make_unique<ElementwiseComputeInfo>(ep.api_, ep.device_, op);
        info->dynamic_gridsample = true;
        info->gridsample_slots = {slot(node_inputs[0].GetName()),
                                  slot(node_inputs[1].GetName())};
        infos[i] = info.release();
        continue;
      }
      if (ep.device_.resident && nodes.size() == 1 &&
          dynamic_gemm_enabled() && nodes[0].GetOperatorType() == "LSTM") {
        std::size_t input_size = 0;
        if (dynamic_lstm_node(nodes[0], &input_size) &&
            opencl_ep::make_resident_op(nodes[0]).global == 0) {
          const auto node_inputs = nodes[0].GetInputs();
          const auto inputs = Ort::ConstNode(fused_nodes[i]).GetInputs();
          const auto slot = [&](const std::string& name) -> size_t {
            for (size_t j = 0; j < inputs.size(); ++j)
              if (inputs[j].GetName() == name) return j;
            throw std::runtime_error("Missing dynamic LSTM input: " + name);
          };
          auto info =
              std::make_unique<ElementwiseComputeInfo>(ep.api_, ep.device_, op);
          info->dynamic_lstm = true;
          info->lstm_input_size = input_size;
          const size_t h = node_inputs.size() - 2;
          info->lstm_slots = {
              slot(node_inputs[0].GetName()), slot(node_inputs[1].GetName()),
              slot(node_inputs[2].GetName()), slot(node_inputs[3].GetName()),
              slot(node_inputs[h].GetName()),
              slot(node_inputs[h + 1].GetName())};
          infos[i] = info.release();
          continue;
        }
      }
      std::vector<int64_t> silu_shape;
      const Ort::ConstNode* conv_silu_conv = nullptr;
      const Ort::ConstNode* conv_silu_sigmoid = nullptr;
      const Ort::ConstNode* conv_silu_mul = nullptr;
      if (nodes.size() == 3) {
        for (const auto& node : nodes) {
          if (node.GetOperatorType() == "Conv") conv_silu_conv = &node;
          if (node.GetOperatorType() == "Sigmoid") conv_silu_sigmoid = &node;
          if (node.GetOperatorType() == "Mul") conv_silu_mul = &node;
        }
      }
      const bool is_conv_silu =
          conv_silu_conv != nullptr && conv_silu_sigmoid != nullptr &&
          conv_silu_mul != nullptr &&
          silu_fusion(*conv_silu_sigmoid, *conv_silu_mul, silu_shape);
      const bool decoded_conv = conv_silu_conv && !conv_silu_sigmoid && !conv_silu_mul;
      const Ort::ConstNode* add_silu_add = nullptr;
      const Ort::ConstNode* add_silu_sigmoid = nullptr;
      const Ort::ConstNode* add_silu_mul = nullptr;
      if (nodes.size() == 3) {
        for (const auto& node : nodes) {
          if (node.GetOperatorType() == "Add") add_silu_add = &node;
          if (node.GetOperatorType() == "Sigmoid") add_silu_sigmoid = &node;
          if (node.GetOperatorType() == "Mul") add_silu_mul = &node;
        }
      }
      const bool is_add_silu =
          add_silu_add != nullptr && add_silu_sigmoid != nullptr &&
          add_silu_mul != nullptr &&
          silu_fusion(*add_silu_sigmoid, *add_silu_mul, silu_shape) &&
          add_silu_add->GetOutputs().size() == 1 &&
          add_silu_add->GetOutputs()[0].GetName() ==
              add_silu_sigmoid->GetInputs()[0].GetName();
      const bool is_silu =
          !is_conv_silu && nodes.size() == 2 &&
          (silu_fusion(nodes[0], nodes[1], silu_shape) ||
           silu_fusion(nodes[1], nodes[0], silu_shape));
      opencl_ep::ResidentOp chain_plan;
      if (ep.device_.resident && nodes.size() >= 2 && !qdq && !is_conv_silu &&
          !is_add_silu && !is_silu) {
        bool all_chainable = true;
        for (const auto& node : nodes)
          if (!opencl_ep::chainable_op(node.GetOperatorType()))
            all_chainable = false;
        if (all_chainable) {
          std::unordered_map<std::string, size_t> slots;
          const auto inputs = Ort::ConstNode(fused_nodes[i]).GetInputs();
          for (size_t j = 0; j < inputs.size(); ++j)
            slots.emplace(inputs[j].GetName(), j);
          chain_plan = opencl_ep::make_chain_op(nodes, slots);
          if (chain_plan.global == 0 && std::getenv("OPENCL_EP_TRACE")) {
            std::fprintf(stderr, "Chain compile failed:");
            for (const auto& node : nodes)
              std::fprintf(stderr, " %s", node.GetOperatorType().c_str());
            std::fprintf(stderr, " inputs=%zu\n", inputs.size());
            for (const auto& input : inputs) {
              std::fprintf(stderr, "  %s:",
                           input.GetName().c_str());
              for (auto d : input.TypeInfo().GetTensorTypeAndShapeInfo().GetShape())
                std::fprintf(stderr, " %lld", static_cast<long long>(d));
              std::fprintf(stderr, "\n");
            }
          }
        }
      }
      const bool is_chain = chain_plan.global != 0;
      size_t concat_axis = 0;
      std::vector<std::vector<int64_t>> concat_inputs;
      std::vector<size_t> concat_axis_lengths;
      std::vector<int64_t> output_shape;
      std::vector<int64_t> pool_input;
      std::vector<int64_t> pool_output;
      std::vector<int64_t> pool_kernel;
      std::vector<int64_t> pool_strides;
      std::vector<int64_t> pool_pads;
      std::vector<int64_t> conv_input;
      std::vector<int64_t> conv_weights;
      std::vector<int64_t> conv_strides;
      std::vector<int64_t> conv_pads;
      std::vector<int64_t> conv_dilations;
      std::vector<int64_t> ew_lhs_shape, ew_rhs_shape, ew_output_shape;
      std::vector<int64_t> resize_input, resize_output;
      float resize_height = 0.0F, resize_width = 0.0F;
      std::vector<int64_t> softmax_shape;
      size_t softmax_axis = 0;
      std::vector<int64_t> reshape_input, reshape_output, reshape_target;
      std::vector<int64_t> transpose_input, transpose_output;
      std::vector<size_t> transpose_permutation;
      std::vector<int64_t> unsqueeze_input, unsqueeze_output, unsqueeze_axes;
      size_t split_axis = 0;
      std::vector<int64_t> split_input_shape;
      std::vector<std::vector<int64_t>> split_output_shapes;
      const bool is_split =
          nodes.size() == 1 &&
          split_node(nodes[0], split_axis, split_input_shape,
                     split_output_shapes);
      std::vector<size_t> split_context_output_indices;
      if (is_split) {
        const auto node_outputs = nodes[0].GetOutputs();
        const auto partition_outputs = Ort::ConstGraph(graphs[i]).GetOutputs();
        split_context_output_indices.reserve(node_outputs.size());
        for (const auto& node_output : node_outputs) {
          const auto found = std::find_if(
              partition_outputs.begin(), partition_outputs.end(),
              [&node_output](const Ort::ConstValueInfo& partition_output) {
                return partition_output.GetName() == node_output.GetName();
              });
          if (found == partition_outputs.end()) {
            // ORT drops Split outputs that no consumer uses; keep the slot so
            // offsets stay aligned but discard the written data.
            split_context_output_indices.push_back(SIZE_MAX);
            continue;
          }
          split_context_output_indices.push_back(static_cast<size_t>(
              std::distance(partition_outputs.begin(), found)));
        }
      }
      int64_t conv_groups = 1;
      bool conv_has_bias = false;
      const bool is_conv =
          ((nodes.size() == 1 && conv2d_node(
                                     nodes[0], conv_input, conv_weights,
                                     output_shape,
                                     conv_strides, conv_pads, conv_dilations,
                                     conv_groups, conv_has_bias)) ||
           ((is_conv_silu || decoded_conv) && conv2d_node(
                                *conv_silu_conv, conv_input, conv_weights,
                                output_shape,
                      conv_strides, conv_pads, conv_dilations, conv_groups,
                                conv_has_bias)));
      const bool valid_conv_silu =
          is_conv_silu && is_conv &&
          output_shape == silu_shape &&
          conv_silu_conv->GetOutputs()[0].GetName() ==
              conv_silu_sigmoid->GetInputs()[0].GetName();
      bool average_pool = false;
      bool count_include_pad = false;
      const bool is_concat =
          nodes.size() == 1 &&
          concat_node(nodes[0], concat_axis, concat_inputs,
                      concat_axis_lengths, output_shape);
      if (is_concat) {
        const auto node_inputs = nodes[0].GetInputs();
        const auto runtime_inputs = Ort::ConstGraph(graphs[i]).GetInputs();
        std::vector<std::vector<int64_t>> ordered_shapes;
        std::vector<size_t> ordered_axis_lengths;
        ordered_shapes.reserve(concat_inputs.size());
        ordered_axis_lengths.reserve(concat_axis_lengths.size());
        for (const auto& runtime_input : runtime_inputs) {
          const auto found = std::find_if(
              node_inputs.begin(), node_inputs.end(),
              [&runtime_input](const Ort::ConstValueInfo& node_input) {
                return node_input.GetName() == runtime_input.GetName();
              });
          if (found != node_inputs.end()) {
            const size_t input_index =
                static_cast<size_t>(std::distance(node_inputs.begin(), found));
            ordered_shapes.push_back(concat_inputs[input_index]);
            ordered_axis_lengths.push_back(
                concat_axis_lengths[input_index]);
          }
        }
        if (ordered_shapes.size() == concat_inputs.size()) {
          concat_inputs = std::move(ordered_shapes);
          concat_axis_lengths = std::move(ordered_axis_lengths);
        }
      }
      const bool is_maxpool =
          nodes.size() == 1 &&
          (pool2d_node(nodes[0], false, pool_input, pool_output, pool_kernel,
                       pool_strides, pool_pads, count_include_pad) ||
           (average_pool = true,
            pool2d_node(nodes[0], true, pool_input, pool_output, pool_kernel,
                        pool_strides, pool_pads, count_include_pad)));
      const bool is_elementwise =
          (nodes.size() == 1 &&
           elementwise_op(nodes[0], op, ew_lhs_shape, ew_rhs_shape,
                          ew_output_shape)) ||
          (is_add_silu &&
           elementwise_op(*add_silu_add, op, ew_lhs_shape, ew_rhs_shape,
                          ew_output_shape) &&
           ew_output_shape == silu_shape);
      const bool is_resize =
          nodes.size() == 1 &&
          resize_nearest_node(nodes[0], resize_input, resize_output,
                              resize_height, resize_width);
      const bool is_softmax =
          nodes.size() == 1 &&
          softmax_node(nodes[0], softmax_shape, softmax_axis);
      const bool is_reshape =
          nodes.size() == 1 &&
          reshape_node(nodes[0], reshape_input, reshape_output, reshape_target);
      const bool is_transpose =
          nodes.size() == 1 &&
          transpose_node(nodes[0], transpose_input, transpose_output,
                         transpose_permutation);
      const bool is_unsqueeze =
          nodes.size() == 1 &&
          unsqueeze_node(nodes[0], unsqueeze_input, unsqueeze_output,
                         unsqueeze_axes);
      if (!is_concat && !is_maxpool && !is_elementwise && !is_silu &&
          !is_conv && !valid_conv_silu && !is_split && !is_resize &&
          !is_softmax && !is_reshape && !is_transpose && !is_unsqueeze &&
          !is_chain) {
        return status(ep.api_, ORT_EP_FAIL,
                      "OpenCL elementwise compile received an unsupported graph");
      }
      if (is_concat) op = opencl_ep::ElementwiseOp::Concat;
      if (is_maxpool) {
        op = average_pool ? opencl_ep::ElementwiseOp::AveragePool
                          : opencl_ep::ElementwiseOp::MaxPool;
      }
      if (is_add_silu) op = opencl_ep::ElementwiseOp::AddSilu;
      else if (is_silu) op = opencl_ep::ElementwiseOp::Silu;
      if (is_split) op = opencl_ep::ElementwiseOp::Split;
      if (is_resize) op = opencl_ep::ElementwiseOp::Resize;
      if (is_softmax) op = opencl_ep::ElementwiseOp::Softmax;
      if (is_reshape) op = opencl_ep::ElementwiseOp::Reshape;
      if (is_transpose) op = opencl_ep::ElementwiseOp::Transpose;
      if (is_unsqueeze) op = opencl_ep::ElementwiseOp::Unsqueeze;
      if (is_conv) {
        op = valid_conv_silu ? opencl_ep::ElementwiseOp::ConvSilu
                             : opencl_ep::ElementwiseOp::Conv;
      }
      auto info =
          std::make_unique<ElementwiseComputeInfo>(ep.api_, ep.device_, op);
      if (is_unsqueeze) {
        info->unsqueeze = true;
        info->unsqueeze_input_shape = std::move(unsqueeze_input);
        info->unsqueeze_axes = std::move(unsqueeze_axes);
        info->compiled_shape = std::move(unsqueeze_output);
      } else if (is_transpose) {
        info->transpose = true;
        info->transpose_input_shape = std::move(transpose_input);
        info->transpose_permutation = std::move(transpose_permutation);
        info->compiled_shape = std::move(transpose_output);
      } else if (is_reshape) {
        info->reshape = true;
        info->reshape_input_shape = std::move(reshape_input);
        info->reshape_target_shape = std::move(reshape_target);
        info->compiled_shape = std::move(reshape_output);
      } else if (is_softmax) {
        info->softmax = true;
        info->softmax_shape = std::move(softmax_shape);
        info->softmax_axis = softmax_axis;
        info->compiled_shape = info->softmax_shape;
      } else if (is_resize) {
        info->resize = true;
        info->resize_input_shape = std::move(resize_input);
        info->compiled_shape = std::move(resize_output);
        info->resize_scales = {resize_height, resize_width};
      } else if (is_split) {
        info->split = true;
        info->split_axis = split_axis;
        info->split_input_shape = std::move(split_input_shape);
        info->split_output_shapes = std::move(split_output_shapes);
        info->split_input_count = nodes[0].GetInputs().size();
        info->split_context_output_indices =
            std::move(split_context_output_indices);
      } else if (is_conv) {
        info->conv = true;
        if (decoded_conv) {
          auto constants=std::make_unique<ResidentConvConstants>();
          const auto inputs=Ort::ConstNode(fused_nodes[i]).GetInputs();
          const auto conv_inputs=conv_silu_conv->GetInputs();
          const auto slot=[&](const std::string& name) -> size_t {
            for (size_t j=0;j<inputs.size();++j)
              if (inputs[j].GetName()==name) return j;
            throw std::runtime_error("Missing fused Conv input: "+name);
          };
          constants->activation=slot(conv_inputs[0].GetName());
          constants->arity=inputs.size();
          for (const auto& node : nodes) {
            if (node.GetOperatorType()!="DequantizeLinear") continue;
            auto plan=opencl_ep::make_resident_op(node);
            const auto params=node.GetInputs();
            for (auto& index : plan.slots) index=slot(params[index].GetName());
            if (node.GetOutputs()[0].GetName()==conv_inputs[1].GetName())
              constants->weight_op=std::move(plan);
            else constants->bias_op=std::move(plan);
          }
          if (constants->weight_op.shape!=conv_weights ||
              constants->bias_op.shape!=std::vector<int64_t>{conv_weights[0]})
            throw std::runtime_error("Fused Conv parameter mismatch");
          info->constants=std::move(constants);
        }
        info->conv_silu = valid_conv_silu;
        info->conv_has_bias = conv_has_bias;
        info->conv_input_shape = std::move(conv_input);
        info->conv_weight_shape = std::move(conv_weights);
        info->compiled_shape = std::move(output_shape);
        info->conv_strides = std::move(conv_strides);
        info->conv_pads = std::move(conv_pads);
        info->conv_dilations = std::move(conv_dilations);
        info->conv_groups = conv_groups;
        info->debug_output_name =
            valid_conv_silu ? conv_silu_mul->GetOutputs()[0].GetName()
                            : nodes[0].GetOutputs()[0].GetName();
      } else if (is_silu) {
        info->silu = true;
        info->compiled_shape = std::move(silu_shape);
      } else if (is_concat) {
        info->concat = true;
        info->concat_input_shapes = std::move(concat_inputs);
        info->concat_axis_lengths = std::move(concat_axis_lengths);
        info->compiled_shape = std::move(output_shape);
        for (size_t dim = 0; dim < concat_axis; ++dim) {
          const size_t dimension =
              static_cast<size_t>(info->concat_input_shapes[0][dim]);
          if (dimension > std::numeric_limits<size_t>::max() /
                              info->concat_outer_size) {
            return status(ep.api_, ORT_INVALID_ARGUMENT,
                          "OpenCL Concat outer size overflows");
          }
          info->concat_outer_size *= dimension;
        }
        for (size_t dim = concat_axis + 1;
             dim < info->concat_input_shapes[0].size(); ++dim) {
          const size_t dimension =
              static_cast<size_t>(info->concat_input_shapes[0][dim]);
          if (dimension > std::numeric_limits<size_t>::max() /
                              info->concat_inner_size) {
            return status(ep.api_, ORT_INVALID_ARGUMENT,
                          "OpenCL Concat inner size overflows");
          }
          info->concat_inner_size *= dimension;
        }
      } else if (is_maxpool) {
        info->maxpool = true;
        info->average_pool = average_pool;
        info->count_include_pad = count_include_pad;
        info->maxpool_input_shape = std::move(pool_input);
        info->compiled_shape = std::move(pool_output);
        info->maxpool_kernel = std::move(pool_kernel);
        info->maxpool_strides = std::move(pool_strides);
        info->maxpool_pads = std::move(pool_pads);
      } else if (is_chain) {
        info->compiled_shape = chain_plan.shape;
        info->extra = std::move(chain_plan);
      } else {
        info->compiled_shape = std::move(ew_output_shape);
        info->elementwise_lhs_shape = std::move(ew_lhs_shape);
        info->elementwise_rhs_shape = std::move(ew_rhs_shape);
        if (ep.device_.resident && is_elementwise && nodes.size() == 1 &&
            (op == opencl_ep::ElementwiseOp::Sub || op == opencl_ep::ElementwiseOp::Div)) {
          const auto node_inputs = nodes[0].GetInputs();
          const auto partition_inputs = Ort::ConstGraph(graphs[i]).GetInputs();
          if (partition_inputs.size() == 2) {
            const auto first = partition_inputs[0].GetName();
            const auto second = partition_inputs[1].GetName();
            if (first == node_inputs[1].GetName() && second == node_inputs[0].GetName()) {
              info->resident_swap_inputs = true;
            } else if (first != node_inputs[0].GetName() || second != node_inputs[1].GetName()) {
              throw std::runtime_error("Resident elementwise input names mismatch");
            }
          }
        }
      }
      infos[i] = info.release();
      g_node_compile_counts[static_cast<size_t>(op)].fetch_add(
          1, std::memory_order_relaxed);
    }
    return nullptr;
  } catch (const Ort::Exception& ex) {
    return status(ep.api_, ex.GetOrtErrorCode(), ex.what());
  } catch (const std::exception& ex) {
    return status(ep.api_, ORT_EP_FAIL, ex.what());
  } catch (...) {
    return status(ep.api_, ORT_EP_FAIL, "Unknown OpenCL compile error");
  }
}

void ORT_API_CALL OpenClEp::release_compute_infos(
    OrtEp*, OrtNodeComputeInfo** infos, size_t count) noexcept {
  for (size_t i = 0; i < count; ++i) {
    delete static_cast<ElementwiseComputeInfo*>(infos[i]);
    infos[i] = nullptr;
  }
}

}  // namespace

#if defined(_WIN32)
#define OPENCL_EP_EXPORT __declspec(dllexport)
#elif defined(__GNUC__)
#define OPENCL_EP_EXPORT __attribute__((visibility("default")))
#else
#define OPENCL_EP_EXPORT
#endif

extern "C" {

OPENCL_EP_EXPORT OrtStatus* ORT_API_CALL CreateEpFactories(
    const char*, const OrtApiBase* api_base, const OrtLogger*,
    OrtEpFactory** factories, size_t max_factories, size_t* num_factories) {
  *num_factories = 0;
  const OrtApi* api = api_base->GetApi(ORT_API_VERSION);
  if (api == nullptr) return nullptr;
  if (max_factories == 0) {
    return api->CreateStatus(ORT_INVALID_ARGUMENT,
                             "OpenCL EP requires at least one factory slot");
  }
  try {
    Ort::InitApi(api);
    const auto devices = opencl_ep::enumerate_devices();
    auto* ep_api = api->GetEpApi();
    factories[0] = new OpenClFactory(*api, *ep_api, devices);
    *num_factories = 1;
    return nullptr;
  } catch (const std::exception& ex) {
    for (size_t i = 0; i < *num_factories; ++i) {
      delete static_cast<OpenClFactory*>(factories[i]);
      factories[i] = nullptr;
    }
    *num_factories = 0;
    return api->CreateStatus(ORT_EP_FAIL, ex.what());
  } catch (...) {
    return api->CreateStatus(ORT_EP_FAIL,
                             "Could not create OpenCL EP factories");
  }
}

OPENCL_EP_EXPORT OrtStatus* ORT_API_CALL ReleaseEpFactory(
    OrtEpFactory* factory) {
  delete static_cast<OpenClFactory*>(factory);
  return nullptr;
}

OPENCL_EP_EXPORT uint64_t ORT_API_CALL OpenClEpGetAddComputeCount() {
  return g_elementwise_compute_counts[
             static_cast<size_t>(opencl_ep::ElementwiseOp::Add)]
      .load(std::memory_order_relaxed);
}

OPENCL_EP_EXPORT uint64_t ORT_API_CALL OpenClEpGetElementwiseComputeCount(
    uint32_t op) {
  if (op >= g_elementwise_compute_counts.size()) {
    return 0;
  }
  return g_elementwise_compute_counts[op].load(std::memory_order_relaxed);
}

OPENCL_EP_EXPORT uint64_t ORT_API_CALL OpenClEpGetNodeCompileCount(
    uint32_t op) {
  if (op >= g_node_compile_counts.size()) {
    return 0;
  }
  return g_node_compile_counts[op].load(std::memory_order_relaxed);
}

OPENCL_EP_EXPORT void ORT_API_CALL OpenClEpGetConvProfile(
    uint32_t vendor_id, uint64_t* calls, uint64_t* pointwise_calls,
    uint64_t* upload_device_ns,
    uint64_t* kernel_device_ns, uint64_t* download_device_ns,
    uint64_t* upload_host_blocking_ns,
    uint64_t* download_host_blocking_ns) {
  const auto stats = opencl_ep::get_conv_profile_stats(vendor_id);
  if (calls) *calls = stats.calls;
  if (pointwise_calls) *pointwise_calls = stats.pointwise_calls;
  if (upload_device_ns) *upload_device_ns = stats.upload_device_ns;
  if (kernel_device_ns) *kernel_device_ns = stats.kernel_device_ns;
  if (download_device_ns) *download_device_ns = stats.download_device_ns;
  if (upload_host_blocking_ns)
    *upload_host_blocking_ns = stats.upload_host_blocking_ns;
  if (download_host_blocking_ns)
    *download_host_blocking_ns = stats.download_host_blocking_ns;
}

OPENCL_EP_EXPORT void ORT_API_CALL OpenClEpGetDeviceProfile(
    uint32_t vendor_id, uint64_t* write_calls, uint64_t* kernel_calls,
    uint64_t* read_calls, uint64_t* upload_device_ns,
    uint64_t* kernel_device_ns, uint64_t* download_device_ns,
    uint64_t* upload_host_ns, uint64_t* kernel_submit_host_ns,
    uint64_t* download_host_ns) {
  const auto stats = opencl_ep::get_device_profile_stats(vendor_id);
  if (write_calls) *write_calls = stats.write_calls;
  if (kernel_calls) *kernel_calls = stats.kernel_calls;
  if (read_calls) *read_calls = stats.read_calls;
  if (upload_device_ns) *upload_device_ns = stats.upload_device_ns;
  if (kernel_device_ns) *kernel_device_ns = stats.kernel_device_ns;
  if (download_device_ns) *download_device_ns = stats.download_device_ns;
  if (upload_host_ns) *upload_host_ns = stats.upload_host_ns;
  if (kernel_submit_host_ns)
    *kernel_submit_host_ns = stats.kernel_submit_host_ns;
  if (download_host_ns) *download_host_ns = stats.download_host_ns;
}

}  // extern "C"
