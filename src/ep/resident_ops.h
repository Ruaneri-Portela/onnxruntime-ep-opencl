#pragma once

#include "onnxruntime_cxx_api.h"
#include "opencl_ep/opencl_runtime.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <sstream>
#include <fstream>
#include <unordered_map>
#include <unordered_set>

namespace opencl_ep {
inline size_t tensor_element_size(ONNXTensorElementDataType type) {
  switch (type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:
      return 4;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
      return 8;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
      return 1;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
      return 2;
    default:
      throw std::runtime_error("Unsupported resident tensor element type");
  }
}

// Debug-only: persist a tensor to OPENCL_EP_DUMP_DIR and log its manifest
// entry so values can be compared against a CPU reference with a tolerance.
inline void dump_debug_tensor(const DeviceInfo& device, const void* data,
                              const std::string& name, size_t tensor_bytes,
                              int element_type,
                              const std::vector<int64_t>& shape) {
  const char* dir = std::getenv("OPENCL_EP_DUMP_DIR");
  if (dir == nullptr || data == nullptr || tensor_bytes == 0) return;
  std::vector<unsigned char> bytes(tensor_bytes);
  cl_mem buffer = static_cast<cl_mem>(const_cast<void*>(data));
  if (is_resident_buffer(device, buffer)) {
    size_t capacity = 0;
    if (clGetMemObjectInfo(buffer, CL_MEM_SIZE, sizeof(capacity), &capacity,
                          nullptr) != CL_SUCCESS ||
        capacity < tensor_bytes)
      return;
    read_resident_buffer(device, buffer, bytes.data(), tensor_bytes);
  } else {
    std::memcpy(bytes.data(), data, tensor_bytes);
  }
  std::string file_name(name);
  std::replace(file_name.begin(), file_name.end(), '/', '_');
  std::ofstream file(std::string(dir) + "/" + file_name + ".bin",
                    std::ios::binary | std::ios::trunc);
  file.write(reinterpret_cast<const char*>(bytes.data()),
             static_cast<std::streamsize>(tensor_bytes));
  file.close();
  std::fprintf(stderr, "DUMP %s %d", name.c_str(), element_type);
  for (const auto dim : shape) std::fprintf(stderr, " %lld", (long long)dim);
  std::fprintf(stderr, " %zu\n", tensor_bytes);
}

// ONNX multidirectional broadcasting: 1 expands to the other dimension,
// including zero. A zero dimension is never expanded to a positive size.
inline int64_t broadcast_dimension(int64_t a, int64_t b, const char* error) {
  if (a < 0 || b < 0 || (a != b && a != 1 && b != 1))
    throw std::runtime_error(error);
  return a == 1 ? b : a;
}

inline size_t checked_shape_elements(const std::vector<int64_t>& shape,
                                     const char* error) {
  if (std::any_of(shape.begin(), shape.end(), [](int64_t d) { return d < 0; }))
    throw std::runtime_error(error);
  if (std::find(shape.begin(), shape.end(), int64_t{0}) != shape.end())
    return 0;
  size_t count = 1;
  for (auto d : shape) {
    if (static_cast<uint64_t>(d) > std::numeric_limits<size_t>::max() / count)
      throw std::runtime_error(error);
    count *= static_cast<size_t>(d);
  }
  return count;
}

// Input slots refer to logical ONNX operands. The compiled partition may
// deduplicate/reorder those operands; input_map binds names to context slots.
// Standalone runtime-generated plans without a map use context indices.
struct ResidentOp {
  std::string source;
  std::string prepare;
  std::vector<size_t> slots;
  std::vector<size_t> input_map;
  std::vector<std::string> input_names;
  std::string origin;
  void bind_inputs(const Ort::ConstNode& node, const Ort::ConstNode& partition) {
    const auto logical = node.GetInputs();
    const auto physical = partition.GetInputs();
    origin = node.GetOperatorType() + " (" + node.GetName() + ")";
    input_map.assign(logical.size(), std::numeric_limits<size_t>::max());
    input_names.resize(logical.size());
    for (size_t i = 0; i < logical.size(); ++i) {
      if (!logical[i]) continue;
      input_names[i] = logical[i].GetName();
      if (input_names[i].empty()) continue;
      for (size_t j = 0; j < physical.size(); ++j) {
        if (physical[j] && physical[j].GetName() == input_names[i]) {
          input_map[i] = j;
          break;
        }
      }
    }
  }
  std::vector<int64_t> shape;
  size_t global{}, local{};
  // Packed LSTM workspace in float4 vectors; zero uses the batch-1 default.
  size_t workspace_vectors{};
  bool dynamic_shape_copy{};
  bool dynamic_float_unary{};
  bool dynamic_bool_unary{};
  bool dynamic_float_binary{};
  bool dynamic_integral_binary{};
  bool dynamic_mod{};
  bool dynamic_bool_binary{};
  bool dynamic_compare{};
  bool dynamic_clip{};
  bool dynamic_integral_clip{};
  bool compare_i64{};
  bool dynamic_shape_concat{};
  bool dynamic_single_concat{};
  bool dynamic_cast_i64_float{};
  ONNXTensorElementDataType cast_input_type{ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED};
  ONNXTensorElementDataType cast_output_type{ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED};
  bool dynamic_shape_transpose{};
  bool dynamic_argmax{};
  bool dynamic_softmax{};
  bool dynamic_gather{};
  bool dynamic_where{};
  bool dynamic_onehot{};
  bool dynamic_slice{};
  bool dynamic_split{};
  bool dynamic_shape_metadata{};
  bool dynamic_constant_of_shape{};
  bool constant_shape_static{};
  bool dynamic_reduce{};
  bool dynamic_global_average_pool{};
  bool dynamic_size{};
  bool dynamic_cumsum{};
  bool dynamic_range{};
  bool dynamic_nonzero{};
  bool dynamic_pad{};
  bool dynamic_scatter_nd{};
  bool dynamic_roi_align{};
  bool dynamic_resize_linear{};
  int resize_sizes_slot{};
  bool resize_from_scales{};
  bool dynamic_nms{};
  int64_t nms_max_output{};
  float nms_iou_threshold{};
  float nms_score_threshold{};
  int64_t nms_boxes{};
  int64_t nms_classes{};
  int64_t roi_align_height{};
  int64_t roi_align_width{};
  float roi_align_scale{1.0f};
  bool dynamic_reshape{};
  bool dynamic_expand{};
  bool dynamic_tile{};
  bool dynamic_maxpool{};
  bool dynamic_gather_nd{};
  int gather_nd_batch_dims{};
  bool reshape_allowzero{};
  bool reshape_target_static{};
  std::vector<int64_t> reshape_target_shape;
  int cumsum_axis{};
  bool cumsum_exclusive{};
  bool cumsum_reverse{};
  std::vector<int64_t> maxpool_kernel;
  std::vector<int64_t> maxpool_strides;
  std::vector<int64_t> maxpool_pads;
  std::vector<int64_t> maxpool_dilations;
  int64_t maxpool_ceil_mode{};
  bool copy_unsqueeze{};
  bool copy_axes_present{};
  std::vector<int64_t> copy_axes;
  int unary_kind{};
  int binary_kind{};
  int concat_axis{};
  int argmax_axis{};
  bool argmax_keepdims{};
  int softmax_axis{};
  int gather_axis{};
  int onehot_axis{};
  int64_t onehot_depth{};
  int64_t shape_start{};
  int64_t shape_end{std::numeric_limits<int64_t>::max()};
  int reduce_kind{};
  bool reduce_keepdims{};
  bool reduce_noop_empty{};
  std::vector<int64_t> reduce_axes;
  ONNXTensorElementDataType constant_value_type{
      ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT};
  std::vector<unsigned char> constant_value{0, 0, 0, 0};
  std::vector<int64_t> slice_axes;
  std::vector<int64_t> slice_starts;
  std::vector<int64_t> slice_ends;
  std::vector<int64_t> slice_steps;
  int split_axis{};
  std::vector<int64_t> split_sizes;
  // Debug-only: for each kernel-context output, the earlier output that holds
  // the same tensor (duplicated graph outputs) and the compile-time shapes.
  std::vector<size_t> output_source_indices;
  std::vector<std::vector<int64_t>> output_shapes;
  std::vector<std::string> output_names;
  std::vector<std::string> logical_output_names;
  std::string debug_name;

  // Debug-only: write each produced output to OPENCL_EP_DUMP_DIR so resident
  // values can be compared against the CPU reference with a tolerance.
  void dump_tensor(const DeviceInfo& device, cl_mem buffer, size_t index,
                   size_t tensor_bytes, int element_type,
                   const std::vector<int64_t>& shape) const {
    const auto name = index < output_names.size() ? output_names[index]
                                                  : debug_name;
    dump_debug_tensor(device, buffer, name, tensor_bytes, element_type,
                      shape);
  }

  void run(const DeviceInfo& device, Ort::KernelContext& ctx) const {
    const HostReadOrigin read_origin(origin.empty() ? "run" : origin.c_str());
    // Extra outputs are graph outputs added for debugging; they alias the
    // primary output and are filled after dispatch (see OPENCL_EP_DUMP_EXTRA).
    const bool extra_outputs =
        std::getenv("OPENCL_EP_DUMP_EXTRA") != nullptr;
    if (dynamic_split ? ctx.GetOutputCount() == 0
                      : (ctx.GetOutputCount() != 1 && !extra_outputs))
      throw std::runtime_error("Unexpected resident output count");
    const size_t context_input_count = ctx.GetInputCount();
    const size_t logical_input_count = input_map.empty() ? context_input_count : input_map.size();
    const auto input_at = [&](size_t logical) {
      const size_t physical = input_map.empty() ? logical :
          logical < input_map.size() ? input_map[logical] : std::numeric_limits<size_t>::max();
      const auto description = [&] {
        return origin + " operand=" + std::to_string(logical) +
            (logical < input_names.size() ? " name=" + input_names[logical] : "") +
            " partition_inputs=" + std::to_string(context_input_count);
      };
      if (physical >= context_input_count)
        throw std::runtime_error("Missing resident input: " + description());
      auto input = ctx.GetInput(physical);
      if (!input) throw std::runtime_error("Null resident input: " + description());
      return input;
    };
    std::vector<cl_mem> args;
    std::string dispatch_source = source;
    // ORT can hand host tensors to an EP kernel at graph boundaries; stage
    // them in resident buffers for the duration of the dispatch.
    std::vector<std::unique_ptr<_cl_mem, decltype(&release_resident_buffer)>>
        staged;
    for (auto slot : slots) {
      auto input = input_at(slot);
      cl_mem buffer =
          static_cast<cl_mem>(const_cast<void*>(input.GetTensorRawData()));
      if (!is_resident_buffer(device, buffer)) {
        const auto info = input.GetTensorTypeAndShapeInfo();
        const size_t bytes =
            info.GetElementCount() * tensor_element_size(info.GetElementType());
        std::unique_ptr<_cl_mem, decltype(&release_resident_buffer)> stage(
            allocate_resident_buffer(device, bytes ? bytes : 1),
            release_resident_buffer);
        if (bytes)
          write_resident_buffer(device, stage.get(), input.GetTensorRawData(),
                                bytes);
        buffer = stage.get();
        staged.push_back(std::move(stage));
      }
      args.push_back(buffer);
    }
    std::unique_ptr<_cl_mem, decltype(&release_resident_buffer)> workspace(nullptr,release_resident_buffer);
    if (!prepare.empty()) {
      const size_t vectors = workspace_vectors ? workspace_vectors : 2048*(26+64);
      workspace.reset(allocate_resident_buffer(device,vectors*sizeof(cl_float4)));
      dispatch_resident(device,prepare,{args[0],args[1],args[2],workspace.get()},vectors,0);
      args.push_back(workspace.get());
    }
    std::vector<int64_t> output_shape = shape;
    size_t dispatch_size = global;
    if (dynamic_nms) {
      const auto boxes_info = input_at(0).GetTensorTypeAndShapeInfo();
      const auto scores_info = input_at(1).GetTensorTypeAndShapeInfo();
      const auto boxes_shape = boxes_info.GetShape();
      const auto scores_shape = scores_info.GetShape();
      if (boxes_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
          scores_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
          boxes_shape != std::vector<int64_t>{1, nms_boxes, 4} ||
          scores_shape != std::vector<int64_t>{1, nms_classes, nms_boxes})
        throw std::runtime_error("NonMaxSuppression runtime shapes unsupported");
      const auto max_rows = static_cast<size_t>(
          std::max<int64_t>(0, nms_max_output) * nms_classes);
      if (max_rows > (std::numeric_limits<size_t>::max() / sizeof(int64_t) - 1) / 3)
        throw std::runtime_error("NonMaxSuppression workspace size overflow");
      auto selected = std::unique_ptr<_cl_mem, decltype(&release_resident_buffer)>(
          allocate_resident_buffer(device,
                                   (1 + max_rows * 3) * sizeof(int64_t)),
          release_resident_buffer);
      auto nms_args = args;
      nms_args.push_back(selected.get());
      dispatch_resident(device, dispatch_source, nms_args, 1, 0);
      int64_t count = 0;
      read_resident_buffer(device, selected.get(), &count, sizeof(count));
      if (count < 0 || static_cast<size_t>(count) > max_rows)
        throw std::runtime_error("NonMaxSuppression returned invalid count");
      output_shape = {count, 3};
      auto output = ctx.GetOutput(0, output_shape);
      auto* output_data = output.GetTensorMutableRawData();
      const auto bytes = static_cast<size_t>(count) * 3 * sizeof(int64_t);
      if (bytes) {
        cl_mem output_buffer = static_cast<cl_mem>(output_data);
        std::unique_ptr<_cl_mem, decltype(&release_resident_buffer)> staged_output(
            nullptr, release_resident_buffer);
        if (!is_resident_buffer(device, output_buffer)) {
          staged_output.reset(allocate_resident_buffer(device, bytes));
          output_buffer = staged_output.get();
        }
        std::ostringstream copy_kernel;
        copy_kernel << "__kernel void apply(__global const long* x,"
                       "__global long* y){size_t i=get_global_id(0);y[i]=x[i+1];}";
        dispatch_resident(device, copy_kernel.str(),
                          {selected.get(), output_buffer}, bytes / sizeof(int64_t),
                          0);
        if (staged_output)
          read_resident_buffer(device, output_buffer, output_data, bytes);
      }
      return;
    } else if (dynamic_resize_linear) {
      const auto input_info = input_at(0).GetTensorTypeAndShapeInfo();
      const auto input_shape = input_info.GetShape();
      if (input_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
          input_shape.size() != 4 || args.size() != 2)
        throw std::runtime_error("Dynamic linear Resize expects NCHW float input");
      const auto sizes_info =
          input_at(resize_sizes_slot).GetTensorTypeAndShapeInfo();
      output_shape.resize(4);
      if (resize_from_scales) {
        if (sizes_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            sizes_info.GetElementCount() != 4)
          throw std::runtime_error("Linear Resize expects four float scales");
        float scales[4]{};
        read_resident_buffer(device, args[1], scales, sizeof(scales));
        for (size_t axis = 0; axis < 4; ++axis)
          output_shape[axis] = axis < 2
              ? input_shape[axis]
              : static_cast<int64_t>(std::floor(
                    static_cast<double>(input_shape[axis]) * scales[axis]));
      } else {
        if (sizes_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ||
            sizes_info.GetElementCount() != 4)
          throw std::runtime_error("Linear Resize expects four int64 output sizes");
        read_resident_buffer(device, args[1], output_shape.data(),
                             output_shape.size() * sizeof(int64_t));
      }
      if (output_shape[0] != input_shape[0] ||
          output_shape[1] != input_shape[1] ||
          std::any_of(output_shape.begin(), output_shape.end(),
                      [](int64_t dim) { return dim < 0; }))
        throw std::runtime_error("Dynamic linear Resize output shape invalid");
      dispatch_size = checked_shape_elements(output_shape, "Resize output size overflow");
      if (dispatch_size == 0) {
        (void)ctx.GetOutput(0, output_shape);
        return;
      }
      if (input_shape[2] <= 0 || input_shape[3] <= 0)
        throw std::runtime_error("Linear Resize cannot sample an empty spatial dimension");
      std::ostringstream kernel;
      kernel << "__kernel void apply(__global const float* x,"
                "__global float* y){ulong i=get_global_id(0),ow=i%"
             << output_shape[3] << "UL,oh=(i/" << output_shape[3]
             << "UL)%" << output_shape[2] << "UL,c=(i/("
             << output_shape[3] << "UL*" << output_shape[2]
             << "UL))%" << output_shape[1] << "UL,n=i/("
             << output_shape[3] << "UL*" << output_shape[2]
             << "UL*" << output_shape[1]
             << "UL);float fy=((float)oh+0.5f)*"
             << input_shape[2] << ".0f/" << output_shape[2]
             << ".0f-0.5f,fx=((float)ow+0.5f)*"
             << input_shape[3] << ".0f/" << output_shape[3]
             << ".0f-0.5f;fy=fmax(fy,0.f);fx=fmax(fx,0.f);"
                "int y0=(int)floor(fy),x0=(int)floor(fx),y1=min(y0+1,"
             << input_shape[2] - 1 << "),x1=min(x0+1,"
             << input_shape[3] - 1
             << ");float ly=fy-(float)y0,lx=fx-(float)x0;"
                "ulong base=(n*"
             << input_shape[1] << "UL+c)*" << input_shape[2]
             << "UL*" << input_shape[3]
             << "UL;float a=x[base+(ulong)y0*" << input_shape[3]
             << "UL+x0],b=x[base+(ulong)y0*" << input_shape[3]
             << "UL+x1],c0=x[base+(ulong)y1*" << input_shape[3]
             << "UL+x0],d=x[base+(ulong)y1*" << input_shape[3]
             << "UL+x1];y[i]=(a*(1.f-lx)+b*lx)*(1.f-ly)+"
                "(c0*(1.f-lx)+d*lx)*ly;}";
      dispatch_source = kernel.str();
      args = {args[0]};
    } else if (dynamic_roi_align) {
      const auto image_info = input_at(0).GetTensorTypeAndShapeInfo();
      const auto rois_info = input_at(1).GetTensorTypeAndShapeInfo();
      const auto batch_info = input_at(2).GetTensorTypeAndShapeInfo();
      const auto image_shape = image_info.GetShape();
      const auto rois_shape = rois_info.GetShape();
      if (image_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
          rois_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
          batch_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ||
          image_shape.size() != 4 || rois_shape.size() != 2 ||
          rois_shape[1] != 4 || image_shape[0] <= 0 ||
          image_shape[1] <= 0 || image_shape[2] <= 0 ||
          image_shape[3] <= 0 || roi_align_height <= 0 ||
          roi_align_width <= 0)
        throw std::runtime_error("Unsupported dynamic RoiAlign tensors");
      const auto boxes = static_cast<size_t>(rois_shape[0]);
      if (batch_info.GetElementCount() != boxes)
        throw std::runtime_error("RoiAlign batch indices do not match ROIs");
      output_shape = {static_cast<int64_t>(boxes), image_shape[1],
                      roi_align_height, roi_align_width};
      dispatch_size = boxes * static_cast<size_t>(image_shape[1]) *
                      static_cast<size_t>(roi_align_height) *
                      static_cast<size_t>(roi_align_width);
      std::ostringstream kernel;
      kernel << "__kernel void apply(__global const float* x,"
                "__global const float* rois,__global const long* batches,"
                "__global float* y){ulong i=get_global_id(0),pw=i%"
             << roi_align_width << "UL,ph=(i/" << roi_align_width
             << "UL)%" << roi_align_height << "UL,c=(i/("
             << roi_align_width << "UL*" << roi_align_height
             << "UL))%" << image_shape[1] << "UL,r=i/("
             << roi_align_width << "UL*" << roi_align_height
             << "UL*" << image_shape[1] << "UL);long b=batches[r];"
                "if(b<0||b>="
             << image_shape[0]
             << "L){y[i]=0.f;return;}float sy=rois[r*4]*"
             << std::to_string(roi_align_scale) << "f-0.5f,sx=rois[r*4+1]*"
             << std::to_string(roi_align_scale) << "f-0.5f,ey=rois[r*4+2]*"
             << std::to_string(roi_align_scale) << "f-0.5f,ex=rois[r*4+3]*"
             << std::to_string(roi_align_scale) << "f-0.5f;float rh=fmax(ey-sy,1.f),rw=fmax(ex-sx,1.f);"
                "float yy=sy+((float)ph+0.5f)*rh/"
             << roi_align_height
             << ".0f,xx=sx+((float)pw+0.5f)*rw/" << roi_align_width
             << ".0f;if(yy< -1.f||yy>"
             << image_shape[2] - 1 << ".f||xx< -1.f||xx>"
             << image_shape[3] - 1
             << ".f){y[i]=0.f;return;}yy=fmax(yy,0.f);xx=fmax(xx,0.f);"
                "int y0=(int)floor(yy),x0=(int)floor(xx),y1,x1;"
                "float ly,lx;if(y0>=("
             << image_shape[2] - 1
             << ")){y0=y1=" << image_shape[2]
             << "-1;ly=0.f;}else{y1=y0+1;ly=yy-(float)y0;}"
                "if(x0>=("
             << image_shape[3] - 1
             << ")){x0=x1=" << image_shape[3]
             << "-1;lx=0.f;}else{x1=x0+1;lx=xx-(float)x0;}"
                "ulong base=((ulong)b*" << image_shape[1]
             << "UL+c)*" << image_shape[2] << "UL*"
             << image_shape[3]
             << "UL;float a=x[base+(ulong)y0*" << image_shape[3]
             << "UL+x0],v=x[base+(ulong)y0*" << image_shape[3]
             << "UL+x1],q=x[base+(ulong)y1*" << image_shape[3]
             << "UL+x0],z=x[base+(ulong)y1*" << image_shape[3]
             << "UL+x1];y[i]=(a*(1.f-lx)+v*lx)*(1.f-ly)+"
                "(q*(1.f-lx)+z*lx)*ly;}";
      dispatch_source = kernel.str();
    } else if (dynamic_scatter_nd) {
      const auto data_info = input_at(0).GetTensorTypeAndShapeInfo();
      const auto indices_info = input_at(1).GetTensorTypeAndShapeInfo();
      const auto updates_info = input_at(2).GetTensorTypeAndShapeInfo();
      const auto data_shape = data_info.GetShape();
      const auto indices_shape = indices_info.GetShape();
      const auto updates_shape = updates_info.GetShape();
      if (data_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
          updates_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
          indices_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ||
          indices_shape.empty() || data_shape.empty())
        throw std::runtime_error("ScatterND requires float data and int64 indices");
      const size_t depth = static_cast<size_t>(indices_shape.back());
      if (depth == 0 || depth > data_shape.size())
        throw std::runtime_error("Invalid ScatterND index depth");
      size_t tuples = 1, suffix = 1, elements = 1;
      for (size_t axis = 0; axis + 1 < indices_shape.size(); ++axis)
        tuples *= static_cast<size_t>(indices_shape[axis]);
      for (size_t axis = depth; axis < data_shape.size(); ++axis)
        suffix *= static_cast<size_t>(data_shape[axis]);
      for (const auto dim : data_shape) {
        if (dim < 0 || (dim && elements >
                                std::numeric_limits<size_t>::max() /
                                    static_cast<size_t>(dim)))
          throw std::runtime_error("ScatterND output size overflow");
        elements *= static_cast<size_t>(dim);
      }
      if (updates_info.GetElementCount() != tuples * suffix)
        throw std::runtime_error("ScatterND updates shape mismatch");
      output_shape = data_shape;
      dispatch_size = elements;
      std::vector<size_t> strides(data_shape.size(), 1);
      for (size_t axis = data_shape.size(); axis > 1; --axis)
        strides[axis - 2] =
            strides[axis - 1] * static_cast<size_t>(data_shape[axis - 1]);
      std::ostringstream kernel;
      kernel << "__kernel void apply(__global const float* x,"
                "__global const long* idx,__global const float* updates,"
                "__global float* y){ulong i=get_global_id(0),"
                "tail=i%" << suffix << "UL,target=i-tail;int found=0;"
                "float value=x[i];for(ulong t=0;t<" << tuples
             << "UL;++t){ulong base=0;";
      for (size_t axis = 0; axis < depth; ++axis) {
        kernel << "long c=idx[t*" << depth << "UL+" << axis
               << "UL];if(c<0)c+=" << data_shape[axis]
               << "L;if(c<0||c>=" << data_shape[axis]
               << "L)continue;base+=(ulong)c*" << strides[axis] << "UL;";
      }
      kernel << "if(base==target){value=updates[t*" << suffix
             << "UL+tail];found=1;}}y[i]=found?value:x[i];}";
      dispatch_source = kernel.str();
    } else if (dynamic_pad) {
      const auto input_info = input_at(0).GetTensorTypeAndShapeInfo();
      const auto input_shape = input_info.GetShape();
      const auto rank = input_shape.size();
      if (input_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
          rank == 0 || logical_input_count != 3)
        throw std::runtime_error("Dynamic Pad expects rank-positive float input");
      const auto pads_info = input_at(1).GetTensorTypeAndShapeInfo();
      if (pads_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ||
          pads_info.GetElementCount() != 2 * rank)
        throw std::runtime_error("Pad expects two int64 values per axis");
      std::vector<int64_t> pads(2 * rank);
      read_resident_buffer(device, args[1], pads.data(),
                           pads.size() * sizeof(int64_t));
      const auto value_info = input_at(2).GetTensorTypeAndShapeInfo();
      if (value_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
          value_info.GetElementCount() != 1)
        throw std::runtime_error("Pad value must be a float scalar");
      output_shape.resize(rank);
      for (size_t axis = 0; axis < rank; ++axis) {
        const auto dim = input_shape[axis] + pads[axis] + pads[axis + rank];
        if (dim < 0)
          throw std::runtime_error("Pad cropping exceeds input dimensions");
        output_shape[axis] = dim;
      }
      size_t elements = 1;
      for (const auto dim : output_shape) {
        if (dim == 0) { elements = 0; break; }
        if (elements > std::numeric_limits<size_t>::max() /
                           static_cast<size_t>(dim))
          throw std::runtime_error("Pad output size overflow");
        elements *= static_cast<size_t>(dim);
      }
      dispatch_size = elements;
      std::ostringstream kernel;
      kernel << "__kernel void apply(__global const float* x,"
                "__global const float* pad_value,__global float* y){"
                "size_t i=get_global_id(0),rem=i,src=0;int valid=1;";
      size_t stride = 1;
      for (size_t reverse = rank; reverse > 0; --reverse) {
        const auto axis = reverse - 1;
        kernel << "ulong q" << axis << "=rem%" << output_shape[axis]
               << "UL;rem/=" << output_shape[axis] << "UL;long p" << axis
               << "=(long)q" << axis << "-" << pads[axis] << "L;"
                  "if(p" << axis << "<0||p" << axis << ">="
               << input_shape[axis] << "L)valid=0;else src+=(ulong)(p"
               << axis << ")*" << stride << "UL;";
        stride *= static_cast<size_t>(input_shape[axis]);
      }
      kernel << "y[i]=valid?x[src]:pad_value[0];}";
      dispatch_source = kernel.str();
      args = {args[0], args[2]};
    } else if (dynamic_nonzero) {
      const auto input_info = input_at(0).GetTensorTypeAndShapeInfo();
      if (input_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL)
        throw std::runtime_error("NonZero requires boolean input");
      const auto input_shape = input_info.GetShape();
      const auto input_count = input_info.GetElementCount();
      auto counter = std::unique_ptr<_cl_mem, decltype(&release_resident_buffer)>(
          allocate_resident_buffer(device, sizeof(int64_t)),
          release_resident_buffer);
      const std::string count_kernel =
          "__kernel void apply(__global const uchar* x,__global long* c){"
          "if(get_global_id(0)==0){long n=0;for(ulong i=0;i<" +
          std::to_string(input_count) +
          "UL;++i)if(x[i])++n;c[0]=n;}}";
      auto count_args = args;
      count_args.push_back(counter.get());
      dispatch_resident(device, count_kernel, count_args, 1, 0);
      int64_t nonzero_count = 0;
      read_resident_buffer(device, counter.get(), &nonzero_count,
                           sizeof(nonzero_count));
      if (nonzero_count < 0)
        throw std::runtime_error("NonZero returned a negative count");
      output_shape = {static_cast<int64_t>(input_shape.size()), nonzero_count};
      dispatch_size = static_cast<size_t>(nonzero_count);
      std::ostringstream kernel;
      kernel << "__kernel void apply(__global const uchar* x,"
                "__global long* y){ulong target=get_global_id(0),found=0;"
                "for(ulong i=0;i<" << input_count
             << "UL;++i)if(x[i]){if(found==target){ulong rem=i;";
      for (size_t reverse = input_shape.size(); reverse > 0; --reverse) {
        const auto axis = reverse - 1;
        kernel << "y[" << axis << "UL*" << nonzero_count
               << "UL+target]=(long)(rem%" << input_shape[axis]
               << "UL);rem/=" << input_shape[axis] << "UL;";
      }
      kernel << "return;}++found;}}";
      dispatch_source = kernel.str();
    } else if (dynamic_range) {
      if (logical_input_count != 3 || args.size() != 3)
        throw std::runtime_error("Range requires start, limit and delta");
      const auto type = input_at(0).GetTensorTypeAndShapeInfo().GetElementType();
      if (type != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64)
        throw std::runtime_error("Dynamic Range currently requires int64");
      int64_t values[3]{};
      for (size_t i = 0; i < 3; ++i) {
        const auto info = input_at(i).GetTensorTypeAndShapeInfo();
        if (info.GetElementType() != type || !info.GetShape().empty())
          throw std::runtime_error("Range inputs must be int64 scalars");
        read_resident_buffer(device, args[i], &values[i], sizeof(int64_t));
      }
      const auto start = values[0], limit = values[1], delta = values[2];
      if (delta == 0)
        throw std::runtime_error("Range delta must not be zero");
      long double range_length = 0;
      if (delta > 0 && start < limit)
        range_length = std::ceil(
            (static_cast<long double>(limit) - start) / delta);
      else if (delta < 0 && start > limit)
        range_length = std::ceil(
            (static_cast<long double>(start) - limit) /
            -static_cast<long double>(delta));
      if (range_length > static_cast<long double>(
                             std::numeric_limits<int64_t>::max()))
        throw std::runtime_error("Range output size overflow");
      const auto count = static_cast<size_t>(range_length);
      output_shape = {static_cast<int64_t>(count)};
      dispatch_size = count;
      std::ostringstream kernel;
      kernel << "__kernel void apply(__global long* y){size_t i=get_global_id(0);"
                "y[i]=" << start << "L+(long)i*(" << delta << "L);}";
      dispatch_source = kernel.str();
      args.clear();
    } else if (dynamic_cumsum) {
      const auto input = input_at(0);
      const auto info = input.GetTensorTypeAndShapeInfo();
      const auto input_shape = info.GetShape();
      int axis = cumsum_axis;
      if (axis < 0) axis += static_cast<int>(input_shape.size());
      if (axis < 0 || axis >= static_cast<int>(input_shape.size()))
        throw std::runtime_error("CumSum axis out of range");
      output_shape = input_shape;
      size_t outer = 1, inner = 1;
      for (int dim = 0; dim < axis; ++dim)
        outer *= static_cast<size_t>(input_shape[dim]);
      for (size_t dim = static_cast<size_t>(axis) + 1;
           dim < input_shape.size(); ++dim)
        inner *= static_cast<size_t>(input_shape[dim]);
      const auto axis_size = static_cast<size_t>(input_shape[axis]);
      if (outer > std::numeric_limits<size_t>::max() / axis_size ||
          outer * axis_size >
              std::numeric_limits<size_t>::max() / inner)
        throw std::runtime_error("CumSum tensor size overflow");
      dispatch_size = outer * axis_size * inner;
      const auto type = info.GetElementType();
      const char* scalar = type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
          ? "long" : type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32
          ? "int" : type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ? "float" : nullptr;
      if (!scalar)
        throw std::runtime_error("Unsupported CumSum element type");
      const auto begin = cumsum_reverse
          ? (cumsum_exclusive ? "(long)coord+1L" : "(long)coord")
          : "0L";
      const auto end = cumsum_reverse
          ? "(long)axis_len"
          : (cumsum_exclusive ? "(long)coord" : "(long)coord+1L");
      std::ostringstream kernel;
      kernel << "__kernel void apply(__global const " << scalar
             << "* x,__global " << scalar
             << "* y){size_t i=get_global_id(0);ulong inner=" << inner
             << "UL,axis_len=" << axis_size
             << "UL,coord=(i/inner)%axis_len,outer_i=i/(axis_len*inner),"
                "inner_i=i%inner;long start="
             << begin << ",end=" << end << ";" << scalar
             << " sum=0;for(long j=start;j"
             << "<end;++j"
             << "){sum+=x[(outer_i*axis_len+(ulong)j)*inner+inner_i];}"
                "y[i]=sum;}";
      dispatch_source = kernel.str();
    } else if (dynamic_gather_nd) {
      const auto data = input_at(0);
      const auto indices = input_at(1);
      const auto data_info = data.GetTensorTypeAndShapeInfo();
      const auto indices_info = indices.GetTensorTypeAndShapeInfo();
      const auto data_shape = data_info.GetShape();
      const auto indices_shape = indices_info.GetShape();
      const auto batch_dims = static_cast<size_t>(gather_nd_batch_dims);
      if (indices_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ||
          indices_shape.empty() || data_shape.size() <= batch_dims ||
          indices_shape.size() <= batch_dims ||
          batch_dims > static_cast<size_t>(gather_nd_batch_dims))
        throw std::runtime_error("Invalid GatherND input ranks/types");
      const auto tuple_size = static_cast<size_t>(indices_shape.back());
      if (tuple_size == 0 || tuple_size > data_shape.size() - batch_dims)
        throw std::runtime_error("Invalid GatherND index tuple size");
      for (size_t axis = 0; axis < batch_dims; ++axis)
        if (data_shape[axis] != indices_shape[axis])
          throw std::runtime_error("GatherND batch dimensions differ");
      output_shape.assign(data_shape.begin(),
                          data_shape.begin() + gather_nd_batch_dims);
      output_shape.insert(output_shape.end(), indices_shape.begin() +
                              gather_nd_batch_dims,
                          indices_shape.end() - 1);
      output_shape.insert(output_shape.end(),
                          data_shape.begin() + gather_nd_batch_dims +
                              static_cast<int64_t>(tuple_size),
                          data_shape.end());
      std::vector<size_t> data_strides(data_shape.size(), 1);
      for (size_t dim = data_shape.size(); dim > 1; --dim)
        data_strides[dim - 2] = data_strides[dim - 1] *
                                static_cast<size_t>(data_shape[dim - 1]);
      const auto index_prefix_rank = indices_shape.size() - 1;
      std::vector<size_t> index_strides(index_prefix_rank, 1);
      for (size_t dim = index_prefix_rank; dim > 1; --dim)
        index_strides[dim - 2] =
            index_strides[dim - 1] *
            static_cast<size_t>(indices_shape[dim - 1]);
      size_t elements = 1;
      for (const auto dim : output_shape) {
        if (dim == 0) {
          elements = 0;
          break;
        }
        if (dim < 0 || elements > std::numeric_limits<size_t>::max() /
                                      static_cast<size_t>(dim))
          throw std::runtime_error("GatherND output size overflow");
        elements *= static_cast<size_t>(dim);
      }
      const auto element_size = tensor_element_size(data_info.GetElementType());
      if (elements > std::numeric_limits<size_t>::max() / element_size)
        throw std::runtime_error("GatherND output byte size overflow");
      dispatch_size = elements * element_size;
      std::ostringstream kernel;
      kernel << "__kernel void apply(__global const uchar* x,"
                "__global const long* idx,__global uchar* y){"
                "size_t gid=get_global_id(0),elem=gid/" << element_size
             << "UL,byte=gid%" << element_size
             << "UL,rem=elem,offset=0,idx_pos=0;";
      for (size_t reverse = output_shape.size(); reverse > 0; --reverse) {
        const auto axis = reverse - 1;
        kernel << "ulong q" << axis << "=rem%"
               << output_shape[axis] << "UL;rem/="
               << output_shape[axis] << "UL;";
        if (axis < index_prefix_rank)
          kernel << "idx_pos+=q" << axis << "*"
                 << index_strides[axis] << "UL;";
        if (axis < batch_dims)
          kernel << "offset+=q" << axis << "*"
                 << data_strides[axis] << "UL;";
        else if (axis >= index_prefix_rank) {
          const auto data_axis =
              batch_dims + tuple_size + axis - index_prefix_rank;
          kernel << "offset+=q" << axis << "*"
                 << data_strides[data_axis] << "UL;";
        }
      }
      for (size_t axis = 0; axis < tuple_size; ++axis) {
        const auto data_axis = batch_dims + axis;
        kernel << "long at" << axis << "=idx[idx_pos*" << tuple_size
               << "UL+" << axis << "UL];if(at" << axis << "<0)at"
               << axis << "+=" << data_shape[data_axis] << "L;offset+=at"
               << axis << "*" << data_strides[data_axis] << "UL;";
      }
      kernel << "y[gid]=x[offset*" << element_size << "UL+byte];}";
      dispatch_source = kernel.str();
    } else if (dynamic_maxpool) {
      const auto input = input_at(0);
      const auto info = input.GetTensorTypeAndShapeInfo();
      const auto input_shape = info.GetShape();
      if (input_shape.size() != 4 ||
          info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
        throw std::runtime_error("Dynamic MaxPool expects NCHW float input");
      const auto height = input_shape[2], width = input_shape[3];
      const auto kh = maxpool_kernel[0], kw = maxpool_kernel[1];
      const auto sh = maxpool_strides[0], sw = maxpool_strides[1];
      const auto dh = maxpool_dilations[0], dw = maxpool_dilations[1];
      const auto ph0 = maxpool_pads[0], pw0 = maxpool_pads[1];
      const auto ph1 = maxpool_pads[2], pw1 = maxpool_pads[3];
      const auto extent_h = dh * (kh - 1) + 1;
      const auto extent_w = dw * (kw - 1) + 1;
      auto out_h = maxpool_ceil_mode
          ? (height + ph0 + ph1 - extent_h + sh - 1) / sh + 1
          : (height + ph0 + ph1 - extent_h) / sh + 1;
      auto out_w = maxpool_ceil_mode
          ? (width + pw0 + pw1 - extent_w + sw - 1) / sw + 1
          : (width + pw0 + pw1 - extent_w) / sw + 1;
      if (maxpool_ceil_mode && (out_h - 1) * sh >= height + ph0) --out_h;
      if (maxpool_ceil_mode && (out_w - 1) * sw >= width + pw0) --out_w;
      if (out_h < 0 || out_w < 0)
        throw std::runtime_error("Dynamic MaxPool has negative spatial output");
      output_shape = {input_shape[0], input_shape[1], out_h, out_w};
      dispatch_size = checked_shape_elements(output_shape, "Dynamic MaxPool output size overflow");
      if (dispatch_size == 0) {
        (void)ctx.GetOutput(0, output_shape);
        return;
      }
      std::ostringstream kernel;
      kernel << "__kernel void apply(__global const float* x,"
                "__global float* y){size_t i=get_global_id(0);"
                "ulong ow=i%" << out_w << "UL,oh=(i/" << out_w
             << "UL)%" << out_h << "UL,c=(i/(" << out_w << "UL*"
             << out_h << "UL))%" << input_shape[1]
             << "UL,n=i/(" << out_w << "UL*" << out_h << "UL*"
             << input_shape[1] << "UL);long h0=(long)(oh*" << sh
             << "UL)-" << ph0 << ",w0=(long)(ow*" << sw << "UL)-"
             << pw0 << ";float best=-3.402823466e+38f;"
                "for(uint r=0;r<" << kh << ";++r)for(uint s=0;s<"
             << kw << ";++s){long h=h0+(long)(r*" << dh
             << "),w=w0+(long)(s*" << dw << ");if(h>=0&&h<"
             << height << "&&w>=0&&w<" << width
             << "){float v=x[((n*" << input_shape[1] << "UL+c)*"
             << height << "UL+(ulong)h)*" << width
             << "UL+(ulong)w];best=fmax(best,v);}}y[i]=best;}";
      dispatch_source = kernel.str();
    } else if (dynamic_expand || dynamic_tile) {
      if (logical_input_count != 2 || args.size() != 2)
        throw std::runtime_error("Expand/Tile require data and shape inputs");
      const auto data_info = input_at(0).GetTensorTypeAndShapeInfo();
      const auto shape_info = input_at(1).GetTensorTypeAndShapeInfo();
      if (shape_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ||
          shape_info.GetShape().size() != 1)
        throw std::runtime_error("Expand/Tile requires a 1D int64 shape input");
      const auto count = shape_info.GetElementCount();
      std::vector<int64_t> parameter(count);
      if (count)
        read_resident_buffer(device, args[1], parameter.data(),
                             count * sizeof(int64_t));
      args.erase(args.begin() + 1);
      const auto input_shape = data_info.GetShape();
      const auto rank = dynamic_expand
          ? std::max(input_shape.size(), parameter.size())
          : input_shape.size();
      if (dynamic_tile && parameter.size() != rank)
        throw std::runtime_error("Tile repeats rank mismatch");
      std::vector<int64_t> input_dims(rank, 1);
      std::copy(input_shape.begin(), input_shape.end(),
                input_dims.begin() + rank - input_shape.size());
      output_shape.resize(rank);
      if (dynamic_expand) {
        std::vector<int64_t> target(rank, 1);
        std::copy(parameter.begin(), parameter.end(), target.begin() + rank - parameter.size());
        for (size_t axis = 0; axis < rank; ++axis)
          output_shape[axis] = broadcast_dimension(input_dims[axis], target[axis],
              "Expand dimensions are not broadcastable");
      } else {
        for (size_t axis = 0; axis < rank; ++axis) {
          if (parameter[axis] < 0 ||
              (parameter[axis] != 0 &&
               static_cast<size_t>(input_dims[axis]) >
                   std::numeric_limits<size_t>::max() /
                       static_cast<size_t>(parameter[axis])))
            throw std::runtime_error("Tile output size overflow");
          output_shape[axis] = input_dims[axis] * parameter[axis];
        }
      }
      size_t elements = 1;
      for (const auto dim : output_shape) {
        if (dim == 0) {
          elements = 0;
          break;
        }
        if (dim < 0 || elements > std::numeric_limits<size_t>::max() /
                                      static_cast<size_t>(dim))
          throw std::runtime_error("Expand/Tile output size overflow");
        elements *= static_cast<size_t>(dim);
      }
      const auto element_size = tensor_element_size(data_info.GetElementType());
      if (elements > std::numeric_limits<size_t>::max() / element_size)
        throw std::runtime_error("Expand/Tile byte size overflow");
      dispatch_size = elements * element_size;
      std::vector<size_t> input_strides(rank, 1);
      for (size_t axis = rank; axis > 1; --axis)
        input_strides[axis - 2] = input_strides[axis - 1] *
                                  static_cast<size_t>(input_dims[axis - 1]);
      std::ostringstream kernel;
      kernel << "__kernel void apply(__global const uchar* x,"
                "__global uchar* y){size_t gid=get_global_id(0),elem=gid/"
             << element_size << "UL,byte=gid%" << element_size
             << "UL,rem=elem,offset=0;";
      for (size_t reverse = rank; reverse > 0; --reverse) {
        const auto axis = reverse - 1;
        kernel << "ulong q" << axis << "=rem%" << output_shape[axis]
               << "UL;rem/=" << output_shape[axis] << "UL;offset+="
               << (dynamic_expand
                       ? (input_dims[axis] == 1 ? "0UL" :
                                                  "q" + std::to_string(axis))
                       : "q" + std::to_string(axis) + "%" +
                             std::to_string(input_dims[axis]) + "UL")
               << "*" << input_strides[axis] << "UL;";
      }
      kernel << "y[gid]=x[offset*" << element_size << "UL+byte];}";
      dispatch_source = kernel.str();
    } else if (dynamic_reshape) {
      const auto data_info = input_at(0).GetTensorTypeAndShapeInfo();
      std::vector<int64_t> requested;
      if (reshape_target_static) {
        if (args.size() != 1)
          throw std::runtime_error("Static-target Reshape expects only data");
        requested = reshape_target_shape;
      } else {
        if (logical_input_count != 2 || args.size() != 2)
          throw std::runtime_error("Reshape requires data and shape inputs");
        const auto shape_info = input_at(1).GetTensorTypeAndShapeInfo();
        if (shape_info.GetElementType() !=
                ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ||
            shape_info.GetShape().size() != 1)
          throw std::runtime_error("Reshape requires a 1D int64 shape input");
        const auto shape_count = shape_info.GetElementCount();
        requested.resize(shape_count);
        if (shape_count)
          read_resident_buffer(device, args[1], requested.data(),
                               shape_count * sizeof(int64_t));
        args.erase(args.begin() + 1);
      }
      const auto input_shape = data_info.GetShape();
      const auto input_count = data_info.GetElementCount();
      int inferred_axis = -1;
      size_t known_product = 1;
      for (size_t axis = 0; axis < requested.size(); ++axis) {
        auto& dim = requested[axis];
        if (dim == 0 && !reshape_allowzero) {
          if (axis >= input_shape.size())
            throw std::runtime_error("Reshape zero dimension has no input axis");
          dim = input_shape[axis];
        } else if (dim == -1) {
          if (inferred_axis >= 0)
            throw std::runtime_error("Reshape has multiple inferred dimensions");
          inferred_axis = static_cast<int>(axis);
          continue;
        } else if (dim < 0) {
          throw std::runtime_error("Reshape has an invalid negative dimension");
        }
        if (dim == 0) {
          known_product = 0;
        } else if (known_product != 0 &&
                   known_product > std::numeric_limits<size_t>::max() /
                                       static_cast<size_t>(dim)) {
          throw std::runtime_error("Reshape output size overflow");
        } else if (known_product != 0) {
          known_product *= static_cast<size_t>(dim);
        }
      }
      if (inferred_axis >= 0) {
        if (input_count == 0)
          requested[static_cast<size_t>(inferred_axis)] = 0;
        else if (known_product == 0 || input_count % known_product != 0)
          throw std::runtime_error("Reshape inferred dimension is ambiguous");
        else
          requested[static_cast<size_t>(inferred_axis)] =
              static_cast<int64_t>(input_count / known_product);
      } else if (known_product != input_count) {
        if (std::getenv("OPENCL_EP_TRACE")) {
          std::fprintf(stderr, "Reshape mismatch: input_count=%zu target=",
                       input_count);
          for (const auto dim : requested)
            std::fprintf(stderr, " %lld", (long long)dim);
          std::fprintf(stderr, " allowzero=%d\n",
                       reshape_allowzero ? 1 : 0);
        }
        throw std::runtime_error("Reshape changes the element count");
      }
      output_shape = std::move(requested);
      dispatch_size = input_count *
                      tensor_element_size(data_info.GetElementType());
    } else if (dynamic_reduce || dynamic_global_average_pool) {
      const auto input = input_at(0);
      const auto info = input.GetTensorTypeAndShapeInfo();
      const auto input_shape = info.GetShape();
      const auto rank = input_shape.size();
      std::vector<bool> reduced(rank, false);
      for (auto axis : reduce_axes) {
        if (axis < 0) axis += static_cast<int64_t>(rank);
        if (axis < 0 || axis >= static_cast<int64_t>(rank) ||
            reduced[static_cast<size_t>(axis)])
          throw std::runtime_error("Invalid runtime reduction axes");
        reduced[static_cast<size_t>(axis)] = true;
      }
      if (reduce_axes.empty() && !reduce_noop_empty)
        std::fill(reduced.begin(), reduced.end(), true);
      output_shape.clear();
      for (size_t axis = 0; axis < rank; ++axis) {
        if (reduced[axis]) {
          if (reduce_keepdims) output_shape.push_back(1);
        } else {
          output_shape.push_back(input_shape[axis]);
        }
      }
      if (checked_shape_elements(output_shape, "Reduction output size overflow") == 0) {
        (void)ctx.GetOutput(0, output_shape);
        return;
      }
      size_t reduction_count = 1, output_count = 1;
      std::vector<size_t> input_strides(rank, 1);
      for (size_t axis = rank; axis > 1; --axis)
        input_strides[axis - 2] =
            input_strides[axis - 1] * static_cast<size_t>(input_shape[axis - 1]);
      for (size_t axis = 0; axis < rank; ++axis) {
        const auto dim = static_cast<size_t>(input_shape[axis]);
        if (reduced[axis]) {
          if (dim != 0 && reduction_count >
                              std::numeric_limits<size_t>::max() / dim)
            throw std::runtime_error("Reduction size overflow");
          reduction_count *= dim;
        } else {
          if (dim != 0 && output_count >
                              std::numeric_limits<size_t>::max() / dim)
            throw std::runtime_error("Reduction output size overflow");
          output_count *= dim;
        }
      }
      const bool integral =
          info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
      std::ostringstream kernel;
      kernel << "__kernel void apply(__global const "
             << (integral ? "long" : "float") << "* x,__global "
             << (integral ? "long" : "float")
             << "* y){size_t i=get_global_id(0),rem=i,base=0;";
      if (reduction_count == 0) kernel << "y[i]=0;return;";
      int output_axis = static_cast<int>(output_shape.size()) - 1;
      for (size_t reverse = rank; reverse > 0; --reverse) {
        const auto axis = reverse - 1;
        if (!reduced[axis]) {
          const auto output_dim = reduce_keepdims
              ? input_shape[axis]
              : output_shape[static_cast<size_t>(output_axis)];
          kernel << "ulong q" << axis << "=rem%" << output_dim
                 << "UL;rem/=" << output_dim << "UL;base+=q" << axis
                 << "*" << input_strides[axis] << "UL;";
          --output_axis;
        }
      }
      kernel << (reduce_kind == 0 || reduce_kind == 1
                     ? std::string(integral ? "long acc=x[base];"
                                            : "float acc=x[base];")
                     : std::string(integral ? "long acc=0L;"
                                            : "float acc=0.f;"))
             << "for(ulong r=0;r<" << reduction_count
             << "UL;++r){ulong rr=r,off=base;";
      for (size_t reverse = rank; reverse > 0; --reverse) {
        const auto axis = reverse - 1;
        if (reduced[axis])
          kernel << "ulong d" << axis << "=rr%"
                 << input_shape[axis] << "UL;rr/="
                 << input_shape[axis] << "UL;off+=d" << axis
                 << "*" << input_strides[axis] << "UL;";
      }
      if (reduce_kind == 0)
        kernel << "acc=max(acc,x[off]);";
      else if (reduce_kind == 1)
        kernel << "acc=min(acc,x[off]);";
      else
        kernel << "acc+=x[off];";
      kernel << "}";
      if (reduce_kind == 3)
        kernel << "acc/=(" << (integral ? "long" : "float")
               << ")" << reduction_count << ";";
      kernel << "y[i]=acc;}";
      dispatch_source = kernel.str();
      dispatch_size = output_count;
    } else if (dynamic_constant_of_shape) {
      std::vector<int64_t> dimensions;
      if (constant_shape_static) {
        // The inferred output shape is fully static; no device read needed.
        dimensions = shape;
        args.clear();
      } else {
        const auto shape_input = input_at(0);
        const auto shape_info = shape_input.GetTensorTypeAndShapeInfo();
        if (shape_info.GetElementType() !=
                ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ||
            shape_info.GetShape().size() != 1)
          throw std::runtime_error(
              "ConstantOfShape requires an int64 shape vector");
        const auto count = shape_info.GetElementCount();
        dimensions.resize(count);
        const auto shape_bytes = count * sizeof(int64_t);
        if (shape_bytes) {
          if (args.empty())
            throw std::runtime_error("Missing ConstantOfShape shape buffer");
          read_resident_buffer(device, args[0], dimensions.data(),
                               shape_bytes);
        }
        args.clear();
      }
      size_t elements = 1;
      for (const auto dim : dimensions) {
        if (dim < 0 || (dim != 0 && elements >
                                      std::numeric_limits<size_t>::max() /
                                          static_cast<size_t>(dim)))
          throw std::runtime_error("Invalid ConstantOfShape dimension");
        elements *= static_cast<size_t>(dim);
      }
      output_shape = dimensions;
      const auto element_size = tensor_element_size(constant_value_type);
      if (elements > std::numeric_limits<size_t>::max() / element_size)
        throw std::runtime_error("ConstantOfShape output size overflow");
      dispatch_size = elements * element_size;
      std::ostringstream kernel;
      kernel << "__kernel void apply(__global uchar* y){"
                "size_t i=get_global_id(0);y[i]=";
      for (size_t i = 0; i < constant_value.size(); ++i) {
        if (i) kernel << ":";
        kernel << "(i%" << element_size << "UL==" << i << "UL)?"
               << static_cast<unsigned>(constant_value[i]);
      }
      kernel << ":0;}";
      dispatch_source = kernel.str();
    } else if (dynamic_size) {
      const auto input_shape =
          input_at(0).GetTensorTypeAndShapeInfo().GetShape();
      size_t count = 1;
      for (const auto dim : input_shape) {
        if (dim < 0 || (dim != 0 && count >
                                      std::numeric_limits<size_t>::max() /
                                          static_cast<size_t>(dim)))
          throw std::runtime_error("Size output overflow");
        count *= static_cast<size_t>(dim);
      }
      output_shape.clear();
      args.clear();
      std::ostringstream kernel;
      kernel << "__kernel void apply(__global long* y){y[0]=" << count << "L;}";
      dispatch_source = kernel.str();
      dispatch_size = 1;
    } else if (dynamic_shape_metadata) {
      const auto input_shape =
          input_at(0).GetTensorTypeAndShapeInfo().GetShape();
      const auto rank = static_cast<int64_t>(input_shape.size());
      int64_t begin = shape_start, end = shape_end;
      if (begin < 0) begin += rank;
      if (end < 0) end += rank;
      begin = std::clamp<int64_t>(begin, 0, rank);
      end = std::clamp<int64_t>(end, begin, rank);
      output_shape = {end - begin};
      std::ostringstream kernel;
      kernel << "__kernel void apply(__global long* y){";
      for (int64_t i = begin; i < end; ++i)
        kernel << "y[" << (i - begin) << "]=" << input_shape[i] << "L;";
      kernel << "}";
      dispatch_source = kernel.str();
      dispatch_size = static_cast<size_t>(end - begin);
    } else if (dynamic_slice) {
      const auto input = input_at(0);
      const auto info = input.GetTensorTypeAndShapeInfo();
      const auto input_shape = info.GetShape();
      const auto rank = input_shape.size();
      if (rank == 0 || slice_starts.size() != slice_ends.size() ||
          slice_axes.size() != slice_starts.size() ||
          slice_steps.size() != slice_starts.size())
        throw std::runtime_error("Invalid dynamic Slice parameters");
      std::vector<int64_t> starts(rank, 0), steps(rank, 1);
      output_shape = input_shape;
      for (size_t i = 0; i < slice_axes.size(); ++i) {
        int64_t axis = slice_axes[i];
        if (axis < 0) axis += static_cast<int64_t>(rank);
        if (axis < 0 || axis >= static_cast<int64_t>(rank) ||
            slice_steps[i] <= 0)
          throw std::runtime_error("Unsupported dynamic Slice axis/step");
        const auto dim = input_shape[static_cast<size_t>(axis)];
        int64_t begin = slice_starts[i], end = slice_ends[i];
        if (begin < 0) begin = std::max<int64_t>(0, begin + dim);
        else begin = std::min(begin, dim);
        if (end < 0) end = std::max<int64_t>(0, end + dim);
        else end = std::min(end, dim);
        end = std::max(end, begin);
        const auto length = (end - begin + slice_steps[i] - 1) /
                            slice_steps[i];
        output_shape[static_cast<size_t>(axis)] = length;
        starts[static_cast<size_t>(axis)] = begin;
        steps[static_cast<size_t>(axis)] = slice_steps[i];
      }
      size_t elements = 1;
      for (const auto dim : output_shape) {
        if (dim < 0 || (dim != 0 && elements >
                                      std::numeric_limits<size_t>::max() /
                                          static_cast<size_t>(dim)))
          throw std::runtime_error("Dynamic Slice output size overflow");
        elements *= static_cast<size_t>(dim);
      }
      const auto element_size = tensor_element_size(info.GetElementType());
      if (elements > std::numeric_limits<size_t>::max() / element_size)
        throw std::runtime_error("Dynamic Slice byte size overflow");
      dispatch_size = elements * element_size;
      std::vector<size_t> input_strides(rank, 1);
      for (size_t dim = rank; dim > 1; --dim)
        input_strides[dim - 2] = input_strides[dim - 1] *
                                 static_cast<size_t>(input_shape[dim - 1]);
      std::ostringstream kernel;
      kernel << "__kernel void apply(__global const uchar* x,"
                "__global uchar* y){size_t gid=get_global_id(0),elem=gid/"
             << element_size << "UL,byte=gid%" << element_size
             << "UL,rem=elem,src=0;";
      for (size_t reverse = rank; reverse > 0; --reverse) {
        const size_t axis = reverse - 1;
        kernel << "ulong q" << axis << "=rem%"
               << output_shape[axis] << "UL;rem/="
               << output_shape[axis] << "UL;src+=(("
               << starts[axis] << "UL+q" << axis << "*"
               << steps[axis] << "UL)*" << input_strides[axis] << "UL);";
      }
      kernel << "y[gid]=x[src*" << element_size << "UL+byte];}";
      dispatch_source = kernel.str();
    } else if (dynamic_onehot) {
      const auto indices = input_at(0);
      const auto indices_info = indices.GetTensorTypeAndShapeInfo();
      if (indices_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64)
        throw std::runtime_error("Dynamic OneHot requires int64 indices");
      const auto index_shape = indices_info.GetShape();
      const auto rank = index_shape.size() + 1;
      int axis = onehot_axis;
      if (axis < 0) axis += static_cast<int>(rank);
      if (axis < 0 || axis >= static_cast<int>(rank) || onehot_depth <= 0)
        throw std::runtime_error("Invalid dynamic OneHot axis/depth");
      output_shape = index_shape;
      output_shape.insert(output_shape.begin() + axis, onehot_depth);
      const auto elements = checked_shape_elements(output_shape, "Dynamic OneHot output size overflow");
      if (elements == 0) {
        (void)ctx.GetOutput(0, output_shape);
        return;
      }
      const auto values_info = input_at(2).GetTensorTypeAndShapeInfo();
      const auto element_size = tensor_element_size(values_info.GetElementType());
      if (elements > std::numeric_limits<size_t>::max() / element_size)
        throw std::runtime_error("Dynamic OneHot byte size overflow");
      dispatch_size = elements * element_size;
      size_t inner = 1;
      for (size_t dim = static_cast<size_t>(axis) + 1; dim < rank; ++dim)
        inner *= static_cast<size_t>(output_shape[dim]);
      std::ostringstream kernel;
      kernel << "__kernel void apply(__global const long* idx,"
                "__global const uchar* values,__global uchar* y){"
                "size_t gid=get_global_id(0);ulong elem=gid/"
             << element_size << "UL,byte=gid%" << element_size
             << "UL,inner=" << inner << "UL,depth=" << onehot_depth
             << "UL,coord=(elem/inner)%depth,index_pos=(elem/(depth*inner))*inner+elem%inner;"
                "long hot=idx[index_pos];if(hot<0)hot+=(long)depth;"
                "ulong value=(hot==(long)coord)?1UL:0UL;"
                "y[gid]=values[value*" << element_size << "UL+byte];}";
      dispatch_source = kernel.str();
    } else if (dynamic_where) {
      const auto condition = input_at(0);
      const auto lhs = input_at(1);
      const auto rhs = input_at(2);
      const auto condition_info = condition.GetTensorTypeAndShapeInfo();
      const auto lhs_info = lhs.GetTensorTypeAndShapeInfo();
      const auto rhs_info = rhs.GetTensorTypeAndShapeInfo();
      if (condition_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL ||
          lhs_info.GetElementType() != rhs_info.GetElementType())
        throw std::runtime_error("Dynamic Where input type mismatch");
      const auto condition_shape = condition_info.GetShape();
      const auto lhs_shape = lhs_info.GetShape();
      const auto rhs_shape = rhs_info.GetShape();
      const auto rank = std::max({condition_shape.size(), lhs_shape.size(),
                                  rhs_shape.size()});
      std::vector<int64_t> cd(rank, 1), ld(rank, 1), rd(rank, 1);
      std::copy(condition_shape.begin(), condition_shape.end(),
                cd.begin() + rank - condition_shape.size());
      std::copy(lhs_shape.begin(), lhs_shape.end(),
                ld.begin() + rank - lhs_shape.size());
      std::copy(rhs_shape.begin(), rhs_shape.end(),
                rd.begin() + rank - rhs_shape.size());
      std::vector<size_t> cs(rank, 1), ls(rank, 1), rs(rank, 1);
      output_shape.resize(rank);
      for (size_t axis = 0; axis < rank; ++axis) {
        const char* error = "Dynamic Where inputs are not broadcastable";
        output_shape[axis] = broadcast_dimension(
            broadcast_dimension(cd[axis], ld[axis], error), rd[axis], error);
      }
      dispatch_size = checked_shape_elements(output_shape, "Dynamic Where output size overflow");
      if (dispatch_size == 0) {
        (void)ctx.GetOutput(0, output_shape);
        return;
      }
      for (size_t axis = rank; axis > 1; --axis) {
        const auto prev = axis - 2;
        cs[prev] = cs[prev + 1] * static_cast<size_t>(cd[prev + 1]);
        ls[prev] = ls[prev + 1] * static_cast<size_t>(ld[prev + 1]);
        rs[prev] = rs[prev + 1] * static_cast<size_t>(rd[prev + 1]);
      }
      const auto element_size = tensor_element_size(lhs_info.GetElementType());
      if (dispatch_size > std::numeric_limits<size_t>::max() / element_size)
        throw std::runtime_error("Dynamic Where output size overflow");
      dispatch_size *= element_size;
      std::ostringstream kernel;
      kernel << "__kernel void apply(__global const uchar* c,"
                "__global const uchar* x,__global const uchar* z,"
                "__global uchar* y){size_t gid=get_global_id(0);ulong elem=gid/"
             << element_size << "UL,byte=gid%" << element_size
             << "UL,rem=elem,ic=0,ix=0,iz=0;";
      for (size_t reverse = rank; reverse > 0; --reverse) {
        const auto axis = reverse - 1;
        kernel << "ulong q" << axis << "=rem%"
               << output_shape[axis] << "UL;rem/="
               << output_shape[axis] << "UL;ic+=q" << axis << "*"
               << (cd[axis] == 1 ? 0 : cs[axis]) << "UL;ix+=q" << axis << "*"
               << (ld[axis] == 1 ? 0 : ls[axis]) << "UL;iz+=q" << axis << "*"
               << (rd[axis] == 1 ? 0 : rs[axis]) << "UL;";
      }
      kernel << "y[gid]=c[ic]?x[ix*" << element_size
             << "UL+byte]:z[iz*" << element_size << "UL+byte];}";
      dispatch_source = kernel.str();
    } else if (dynamic_gather) {
      const auto data = input_at(0);
      const auto indices = input_at(1);
      const auto data_info = data.GetTensorTypeAndShapeInfo();
      const auto indices_info = indices.GetTensorTypeAndShapeInfo();
      if (indices_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64)
        throw std::runtime_error("Dynamic Gather requires int64 indices");
      const auto data_shape = data_info.GetShape();
      const auto indices_shape = indices_info.GetShape();
      const auto rank = data_shape.size();
      int axis = gather_axis;
      if (axis < 0) axis += static_cast<int>(rank);
      if (rank == 0 || axis < 0 || axis >= static_cast<int>(rank))
        throw std::runtime_error("Dynamic Gather axis out of range");
      const auto negative_dim = [](int64_t d) { return d < 0; };
      if (std::any_of(data_shape.begin(), data_shape.end(), negative_dim) ||
          std::any_of(indices_shape.begin(), indices_shape.end(), negative_dim))
        throw std::runtime_error("Dynamic Gather unresolved runtime dimension");
      output_shape.assign(data_shape.begin(), data_shape.begin() + axis);
      output_shape.insert(output_shape.end(), indices_shape.begin(),
                          indices_shape.end());
      output_shape.insert(output_shape.end(), data_shape.begin() + axis + 1,
                          data_shape.end());
      // Empty outputs are valid: avoid dispatch and zero divisors in JIT.
      if (std::find(output_shape.begin(), output_shape.end(), int64_t{0}) !=
          output_shape.end()) {
        (void)ctx.GetOutput(0, output_shape);
        return;
      }
      if (data_shape[axis] == 0)
        throw std::runtime_error("Dynamic Gather cannot index an empty axis");
      size_t outer = 1, inner = 1;
      const auto axis_size = static_cast<size_t>(data_shape[axis]);
      for (int dim = 0; dim < axis; ++dim) {
        const auto size = static_cast<size_t>(data_shape[dim]);
        if (size != 0 && outer > std::numeric_limits<size_t>::max() / size)
          throw std::runtime_error("Dynamic Gather outer size overflow");
        outer *= size;
      }
      for (size_t dim = static_cast<size_t>(axis) + 1; dim < rank; ++dim) {
        const auto size = static_cast<size_t>(data_shape[dim]);
        if (size != 0 && inner > std::numeric_limits<size_t>::max() / size)
          throw std::runtime_error("Dynamic Gather inner size overflow");
        inner *= size;
      }
      size_t indices_count = 1;
      for (const auto dim : indices_shape) {
        const auto size = static_cast<size_t>(dim);
        if (size != 0 && indices_count >
                             std::numeric_limits<size_t>::max() / size)
          throw std::runtime_error("Dynamic Gather indices size overflow");
        indices_count *= size;
      }
      if ((indices_count != 0 && outer >
               std::numeric_limits<size_t>::max() / indices_count) ||
          (inner != 0 && outer * indices_count >
               std::numeric_limits<size_t>::max() / inner))
        throw std::runtime_error("Dynamic Gather output size overflow");
      const auto output_elements = outer * indices_count * inner;
      const auto element_size = tensor_element_size(data_info.GetElementType());
      if (output_elements > std::numeric_limits<size_t>::max() / element_size)
        throw std::runtime_error("Dynamic Gather byte size overflow");
      dispatch_size = output_elements * element_size;
      std::ostringstream kernel;
      kernel << "__kernel void apply(__global const uchar* x,"
                "__global const long* idx,__global uchar* y){"
                "size_t gid=get_global_id(0);ulong elem=gid/"
             << element_size << "UL,byte=gid%" << element_size
             << "UL,inner=" << inner << "UL,indices_count="
             << indices_count << "UL,axis_size=" << axis_size
             << "UL,outer_i=elem/(indices_count*inner),idx_i=(elem/inner)%indices_count,"
                "inner_i=elem%inner;long at=idx[idx_i];"
                "if(at<0)at+=(long)axis_size;"
                "ulong src=(outer_i*axis_size+(ulong)at)*inner+inner_i;"
                "y[gid]=x[src*" << element_size << "UL+byte];}";
      dispatch_source = kernel.str();
    } else if (dynamic_softmax) {
      const auto input = input_at(0);
      const auto info = input.GetTensorTypeAndShapeInfo();
      if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
        throw std::runtime_error("Dynamic Softmax requires float input");
      const auto input_shape = info.GetShape();
      int axis = softmax_axis;
      if (axis < 0) axis += static_cast<int>(input_shape.size());
      if (axis < 0 || axis >= static_cast<int>(input_shape.size()))
        throw std::runtime_error("Dynamic Softmax axis out of range");
      if (checked_shape_elements(input_shape, "Dynamic Softmax tensor size overflow") == 0) {
        (void)ctx.GetOutput(0, input_shape);
        return;
      }
      size_t outer = 1, trailing = 1;
      for (int dim = 0; dim < axis; ++dim) {
        const auto size = static_cast<size_t>(input_shape[dim]);
        if (size == 0 || outer > std::numeric_limits<size_t>::max() / size)
          throw std::runtime_error("Dynamic Softmax outer size overflow");
        outer *= size;
      }
      for (size_t dim = static_cast<size_t>(axis) + 1;
           dim < input_shape.size(); ++dim) {
        const auto size = static_cast<size_t>(input_shape[dim]);
        if (size == 0 ||
            trailing > std::numeric_limits<size_t>::max() / size)
          throw std::runtime_error("Dynamic Softmax inner size overflow");
        trailing *= size;
      }
      const auto axis_size =
          static_cast<size_t>(input_shape[static_cast<size_t>(axis)]);
      if (outer > std::numeric_limits<size_t>::max() / trailing)
        throw std::runtime_error("Dynamic Softmax tensor size overflow");
      output_shape = input_shape;
      dispatch_size = outer * trailing;
      std::ostringstream kernel;
      kernel << "__kernel void apply(__global const float* x,"
                "__global float* y){size_t g=get_global_id(0);"
                "ulong trailing=" << trailing << "UL,axis_size="
             << axis_size << "UL,o=g/trailing,t=g%trailing,"
                "base=o*axis_size*trailing+t;"
                "float m=-3.402823466e+38f;"
                "for(ulong j=0;j<axis_size;++j)"
                "m=fmax(m,x[base+j*trailing]);"
                "float sum=0.f;for(ulong j=0;j<axis_size;++j)"
                "sum+=exp(x[base+j*trailing]-m);"
                "for(ulong j=0;j<axis_size;++j)"
                "y[base+j*trailing]=exp(x[base+j*trailing]-m)/sum;}";
      dispatch_source = kernel.str();
    } else if (dynamic_argmax) {
      const auto input = input_at(0);
      const auto info = input.GetTensorTypeAndShapeInfo();
      if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
        throw std::runtime_error("Dynamic ArgMax requires float input");
      const auto input_shape = info.GetShape();
      const auto rank = input_shape.size();
      int axis = argmax_axis;
      if (axis < 0) axis += static_cast<int>(rank);
      if (axis < 0 || axis >= static_cast<int>(rank))
        throw std::runtime_error("Dynamic ArgMax axis out of range");
      if (input_shape[axis] <= 0)
        throw std::runtime_error("Dynamic ArgMax requires a nonempty reduction axis");
      output_shape = input_shape;
      if (argmax_keepdims)
        output_shape[axis] = 1;
      else
        output_shape.erase(output_shape.begin() + axis);
      if (checked_shape_elements(output_shape, "Dynamic ArgMax output size overflow") == 0) {
        (void)ctx.GetOutput(0, output_shape);
        return;
      }
      size_t outer = 1, inner = 1;
      const auto axis_size = static_cast<size_t>(input_shape[axis]);
      for (int dim = 0; dim < axis; ++dim) {
        const auto size = static_cast<size_t>(input_shape[dim]);
        if (size == 0 || outer > std::numeric_limits<size_t>::max() / size)
          throw std::runtime_error("Dynamic ArgMax outer size overflow");
        outer *= size;
      }
      for (size_t dim = static_cast<size_t>(axis) + 1; dim < rank; ++dim) {
        const auto size = static_cast<size_t>(input_shape[dim]);
        if (size == 0 || inner > std::numeric_limits<size_t>::max() / size)
          throw std::runtime_error("Dynamic ArgMax inner size overflow");
        inner *= size;
      }
      if (inner != 0 && outer >
              std::numeric_limits<size_t>::max() / inner)
        throw std::runtime_error("Dynamic ArgMax output size overflow");
      dispatch_size = outer * inner;
      std::ostringstream kernel;
      if (axis_size == 0) {
        kernel << "__kernel void apply(__global const float* x,"
                  "__global long* y){size_t i=get_global_id(0);y[i]=0;}";
      } else {
        kernel << "__kernel void apply(__global const float* x,"
                  "__global long* y){size_t i=get_global_id(0);"
                  "ulong inner=" << inner << "UL,axis_size=" << axis_size
               << "UL,outer=i/inner,inner_i=i%inner;"
                  "ulong base=outer*axis_size*inner+inner_i,best=0;"
                  "float value=x[base];for(ulong j=1;j<axis_size;++j)"
                  "if(x[base+j*inner]>value){value=x[base+j*inner];best=j;}"
                  "y[i]=(long)best;}";
      }
      dispatch_source = kernel.str();
    } else if (dynamic_shape_transpose) {
      const auto input = input_at(0);
      const auto info = input.GetTensorTypeAndShapeInfo();
      const auto input_shape = info.GetShape();
      const auto rank = input_shape.size();
      if (rank == 0 || rank > 8 || copy_axes.size() != rank)
        throw std::runtime_error("Invalid dynamic Transpose rank/permutation");
      const auto element_size = tensor_element_size(info.GetElementType());
      output_shape.resize(rank);
      std::vector<bool> seen(rank, false);
      for (size_t axis = 0; axis < rank; ++axis) {
        const auto input_axis = static_cast<size_t>(copy_axes[axis]);
        if (input_axis >= rank || seen[input_axis])
          throw std::runtime_error("Dynamic Transpose invalid permutation");
        seen[input_axis] = true;
        output_shape[axis] = input_shape[input_axis];
      }
      const auto elements = checked_shape_elements(output_shape, "Dynamic Transpose element count overflow");
      if (elements == 0) {
        (void)ctx.GetOutput(0, output_shape);
        return;
      }
      std::vector<size_t> input_strides(rank, 1);
      for (size_t dim = rank; dim > 1; --dim)
        input_strides[dim - 2] = input_strides[dim - 1] *
                                static_cast<size_t>(input_shape[dim - 1]);
      if (elements > std::numeric_limits<size_t>::max() / element_size)
        throw std::runtime_error("Dynamic Transpose byte size overflow");
      dispatch_size = elements * element_size;
      std::ostringstream kernel;
      kernel << "__kernel void apply(__global const uchar* x,"
                "__global uchar* y){size_t gid=get_global_id(0);"
                "ulong elem=gid/" << element_size << "UL,byte=gid%"
             << element_size << "UL,rem=elem,offset=0;";
      for (size_t reverse = rank; reverse > 0; --reverse) {
        const auto axis = reverse - 1;
        kernel << "ulong q" << axis << "=rem%"
               << output_shape[axis] << "UL;rem/="
               << output_shape[axis] << "UL;offset+=q" << axis << "*"
               << input_strides[static_cast<size_t>(copy_axes[axis])] << "UL;";
      }
      kernel << "y[gid]=x[offset*" << element_size << "UL+byte];}";
      dispatch_source = kernel.str();
    } else if (dynamic_single_concat) {
      const auto input = input_at(0);
      const auto info = input.GetTensorTypeAndShapeInfo();
      output_shape = info.GetShape();
      dispatch_size = info.GetElementCount() *
                      tensor_element_size(info.GetElementType());
      dispatch_source =
          "__kernel void apply(__global const uchar* x,__global uchar* y){"
          "size_t i=get_global_id(0);y[i]=x[i];}";
    } else if (dynamic_shape_concat) {
      if (logical_input_count == 0 || concat_axis < 0)
        throw std::runtime_error("Invalid dynamic Concat inputs");
      std::vector<Ort::ConstValue> inputs;
      std::vector<std::vector<int64_t>> input_shapes;
      size_t element_size = 0;
      inputs.reserve(logical_input_count);
      input_shapes.reserve(logical_input_count);
      for (size_t i = 0; i < logical_input_count; ++i) {
        inputs.push_back(input_at(i));
        auto info = inputs.back().GetTensorTypeAndShapeInfo();
        const auto bytes = tensor_element_size(info.GetElementType());
        if (i != 0 && bytes != element_size)
          throw std::runtime_error("Dynamic Concat input types differ");
        element_size = bytes;
        input_shapes.push_back(info.GetShape());
      }
      const auto rank = input_shapes.front().size();
      if (static_cast<size_t>(concat_axis) >= rank)
        throw std::runtime_error("Dynamic Concat axis is out of range");
      output_shape = input_shapes.front();
      size_t axis_length = 0;
      for (const auto& in_shape : input_shapes) {
        if (in_shape.size() != rank)
          throw std::runtime_error("Dynamic Concat input ranks differ");
        for (size_t dim = 0; dim < rank; ++dim) {
          if (dim != static_cast<size_t>(concat_axis) &&
              in_shape[dim] != output_shape[dim])
            throw std::runtime_error("Dynamic Concat dimensions differ");
        }
        if (in_shape[concat_axis] < 0 ||
            static_cast<size_t>(in_shape[concat_axis]) >
                std::numeric_limits<size_t>::max() - axis_length)
          throw std::runtime_error("Dynamic Concat axis length overflow");
        axis_length += static_cast<size_t>(in_shape[concat_axis]);
      }
      if (axis_length > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
        throw std::runtime_error("Dynamic Concat axis length overflow");
      output_shape[concat_axis] = static_cast<int64_t>(axis_length);
      if (checked_shape_elements(output_shape, "Dynamic Concat output size overflow") == 0) {
        (void)ctx.GetOutput(0, output_shape);
        return;
      }
      size_t outer = 1, inner = 1;
      for (int dim = 0; dim < concat_axis; ++dim) {
        const auto size = static_cast<size_t>(output_shape[dim]);
        if (size == 0 || outer > std::numeric_limits<size_t>::max() / size)
          throw std::runtime_error("Dynamic Concat outer size overflow");
        outer *= size;
      }
      for (size_t dim = static_cast<size_t>(concat_axis) + 1; dim < rank; ++dim) {
        const auto size = static_cast<size_t>(output_shape[dim]);
        if (size == 0 || inner > std::numeric_limits<size_t>::max() / size)
          throw std::runtime_error("Dynamic Concat inner size overflow");
        inner *= size;
      }
      if ((axis_length != 0 &&
           outer > std::numeric_limits<size_t>::max() / axis_length) ||
          (inner != 0 && outer * axis_length >
              std::numeric_limits<size_t>::max() / inner))
        throw std::runtime_error("Dynamic Concat output size overflow");
      const size_t output_elements = outer * axis_length * inner;
      if (output_elements > std::numeric_limits<size_t>::max() / element_size)
        throw std::runtime_error("Dynamic Concat byte size overflow");
      dispatch_size = output_elements * element_size;
      std::ostringstream kernel;
      kernel << "__kernel void apply(";
      for (size_t i = 0; i < input_shapes.size(); ++i) {
        if (i) kernel << ",";
        kernel << "__global const uchar* x" << i;
      }
      kernel << ",__global uchar* y){size_t gid=get_global_id(0);"
                "ulong elem=gid/" << element_size << "UL,byte=gid%"
             << element_size << "UL,inner="
             << inner << "UL,axis_out=" << axis_length
             << "UL,outer=elem/(axis_out*inner),pos=(elem/inner)%axis_out,"
                "inner_pos=elem%inner;";
      size_t prefix = 0;
      for (size_t i = 0; i < input_shapes.size(); ++i) {
        const auto count = static_cast<size_t>(input_shapes[i][concat_axis]);
        kernel << (i ? "else " : "")
               << "if(pos>=" << prefix << "UL&&pos<" << prefix + count
               << "UL)y[gid]=x" << i << "[(outer*" << count
               << "UL*inner+(pos-" << prefix << "UL)*inner+inner_pos)*"
               << element_size << "UL+byte];";
        prefix += count;
      }
      kernel << "}";
      dispatch_source = kernel.str();
    } else if (dynamic_float_unary || dynamic_bool_unary ||
               dynamic_cast_i64_float) {
      const auto input = input_at(0);
      const auto input_info = input.GetTensorTypeAndShapeInfo();
      const auto expected_type = dynamic_cast_i64_float
          ? cast_input_type
          : dynamic_bool_unary ? ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL
                               : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
      if (input_info.GetElementType() != expected_type)
        throw std::runtime_error("Dynamic unary kernel input type mismatch");
      output_shape = input_info.GetShape();
      dispatch_size = input_info.GetElementCount();
    } else if (dynamic_clip || dynamic_integral_clip) {
      const auto value = input_at(0);
      const auto minimum = input_at(1);
      const auto maximum = input_at(2);
      const auto value_info = value.GetTensorTypeAndShapeInfo();
      const auto min_info = minimum.GetTensorTypeAndShapeInfo();
      const auto max_info = maximum.GetTensorTypeAndShapeInfo();
      const auto expected_type = dynamic_integral_clip
          ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
          : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
      if (value_info.GetElementType() != expected_type ||
          min_info.GetElementType() != expected_type ||
          max_info.GetElementType() != expected_type)
        throw std::runtime_error("Dynamic Clip input type mismatch");
      const auto value_shape = value_info.GetShape();
      const auto min_shape = min_info.GetShape();
      const auto max_shape = max_info.GetShape();
      const auto rank = value_shape.size();
      if (min_shape.size() > rank || max_shape.size() > rank)
        throw std::runtime_error("Dynamic Clip bound rank exceeds input rank");
      std::vector<std::vector<int64_t>> dims(
          3, std::vector<int64_t>(rank, 1));
      const std::vector<std::vector<int64_t>> shapes{
          value_shape, min_shape, max_shape};
      for (size_t t = 0; t < shapes.size(); ++t)
        std::copy(shapes[t].begin(), shapes[t].end(),
                  dims[t].begin() + rank - shapes[t].size());
      std::vector<std::vector<size_t>> strides(3, std::vector<size_t>(rank, 1));
      output_shape.resize(rank);
      for (size_t axis = 0; axis < rank; ++axis) {
        const auto dim = dims[0][axis];
        if (dim < 0 || (dims[1][axis] != 1 && dims[1][axis] != dim) ||
            (dims[2][axis] != 1 && dims[2][axis] != dim))
          throw std::runtime_error("Dynamic Clip bounds are not broadcastable");
        output_shape[axis] = dim;
      }
      dispatch_size = checked_shape_elements(output_shape, "Dynamic Clip output size overflow");
      if (dispatch_size == 0) {
        (void)ctx.GetOutput(0, output_shape);
        return;
      }
      for (size_t t = 0; t < dims.size(); ++t)
        for (size_t axis = rank; axis > 1; --axis)
          strides[t][axis - 2] =
              strides[t][axis - 1] * static_cast<size_t>(dims[t][axis - 1]);
      std::ostringstream kernel;
      const char* cl_type = dynamic_integral_clip ? "long" : "float";
      kernel << "__kernel void apply(__global const " << cl_type
             << "* x,__global const " << cl_type << "* lo,__global const "
             << cl_type << "* hi,__global " << cl_type
             << "* y){size_t i=get_global_id(0),rem=i,"
                "ix=0,il=0,ih=0;";
      for (size_t reverse = rank; reverse > 0; --reverse) {
        const auto axis = reverse - 1;
        kernel << "ulong q" << axis << "=rem%" << output_shape[axis]
               << "UL;rem/=" << output_shape[axis] << "UL;ix+=q" << axis
               << "*" << (dims[0][axis] == 1 ? 0 : strides[0][axis])
               << "UL;il+=q" << axis << "*"
               << (dims[1][axis] == 1 ? 0 : strides[1][axis])
               << "UL;ih+=q" << axis << "*"
               << (dims[2][axis] == 1 ? 0 : strides[2][axis]) << "UL;";
      }
      kernel << (dynamic_integral_clip
                     ? "y[i]=min(max(x[ix],lo[il]),hi[ih]);}"
                     : "y[i]=fmin(fmax(x[ix],lo[il]),hi[ih]);}");
      dispatch_source = kernel.str();
    } else if (dynamic_float_binary || dynamic_integral_binary ||
               dynamic_bool_binary ||
               dynamic_compare) {
      const auto lhs = input_at(0);
      const auto rhs = input_at(1);
      const auto lhs_info = lhs.GetTensorTypeAndShapeInfo();
      const auto rhs_info = rhs.GetTensorTypeAndShapeInfo();
      const auto expected_type = dynamic_bool_binary
          ? ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL
          : dynamic_integral_binary
          ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
          : dynamic_compare && compare_i64
          ? ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64
          : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
      if (lhs_info.GetElementType() != expected_type ||
          rhs_info.GetElementType() != expected_type)
        throw std::runtime_error("Dynamic binary kernel input type mismatch");
      const auto lhs_shape = lhs_info.GetShape();
      const auto rhs_shape = rhs_info.GetShape();
      const auto rank = std::max(lhs_shape.size(), rhs_shape.size());
      std::vector<int64_t> lhs_dims(rank, 1), rhs_dims(rank, 1);
      std::copy(lhs_shape.begin(), lhs_shape.end(),
                lhs_dims.begin() + rank - lhs_shape.size());
      std::copy(rhs_shape.begin(), rhs_shape.end(),
                rhs_dims.begin() + rank - rhs_shape.size());
      std::vector<size_t> lhs_strides(rank, 1), rhs_strides(rank, 1);
      output_shape.resize(rank);
      for (size_t axis = 0; axis < rank; ++axis)
        output_shape[axis] = broadcast_dimension(lhs_dims[axis], rhs_dims[axis],
            "Dynamic binary inputs are not broadcastable");
      dispatch_size = checked_shape_elements(output_shape, "Dynamic binary output size overflow");
      if (dispatch_size == 0) {
        (void)ctx.GetOutput(0, output_shape);
        return;
      }
      for (size_t axis = rank; axis > 1; --axis) {
        const auto prev = axis - 2;
        lhs_strides[prev] = lhs_strides[prev + 1] *
                            static_cast<size_t>(lhs_dims[prev + 1]);
        rhs_strides[prev] = rhs_strides[prev + 1] *
                            static_cast<size_t>(rhs_dims[prev + 1]);
      }
      std::ostringstream kernel;
      kernel << "__kernel void apply(__global const "
             << (dynamic_bool_binary ? "uchar" :
                 dynamic_integral_binary || compare_i64 ? "long" : "float")
             << "* x,__global const "
             << (dynamic_bool_binary ? "uchar" :
                 dynamic_integral_binary || compare_i64 ? "long" : "float")
             << "* z,__global "
             << (dynamic_bool_binary || dynamic_compare ? "uchar" :
                 dynamic_integral_binary ? "long" : "float")
             << "* y){"
                "size_t i=get_global_id(0);ulong rem=i,ix=0,iz=0;";
      for (size_t reverse = rank; reverse > 0; --reverse) {
        const auto axis = reverse - 1;
        kernel << "ulong q" << axis << "=rem%"
               << output_shape[axis] << "UL;rem/="
               << output_shape[axis] << "UL;ix+=q" << axis << "*"
               << (lhs_dims[axis] == 1 ? 0 : lhs_strides[axis])
               << "UL;iz+=q" << axis << "*"
               << (rhs_dims[axis] == 1 ? 0 : rhs_strides[axis]) << "UL;";
      }
      const char* expression = dynamic_compare
          ? (binary_kind == 0 ? "(uchar)(x[ix]==z[iz])"
             : binary_kind == 1 ? "(uchar)(x[ix]>z[iz])"
             : binary_kind == 2 ? "(uchar)(x[ix]>=z[iz])"
                                : "(uchar)(x[ix]<z[iz])")
          : dynamic_bool_binary
          ? (binary_kind == 0 ? "(x[ix]&&z[iz])" : "(x[ix]||z[iz])")
          : dynamic_integral_binary
          ? (binary_kind == 0 ? "x[ix]+z[iz]"
             : binary_kind == 1 ? "x[ix]-z[iz]"
             : binary_kind == 2 ? "x[ix]*z[iz]"
             : binary_kind == 6 ? "((x[ix]%z[iz])!=0L&&(((x[ix]%z[iz])<0L)!=(z[iz]<0L))?(x[ix]%z[iz]+z[iz]):(x[ix]%z[iz]))"
             : binary_kind == 4 ? "max(x[ix],z[iz])"
                                : "min(x[ix],z[iz])")
          : binary_kind == 4 ? "fmax(x[ix],z[iz])"
          : binary_kind == 5 ? "fmin(x[ix],z[iz])"
          : binary_kind == 0
          ? "x[ix]+z[iz]"
          : binary_kind == 1 ? "x[ix]-z[iz]"
                             : binary_kind == 2 ? "x[ix]*z[iz]"
                                                : "x[ix]/z[iz]";
      kernel << "y[i]=" << expression << ";}";
      dispatch_source = kernel.str();
    } else if (dynamic_shape_copy) {
      const auto input = input_at(0);
      const auto input_info = input.GetTensorTypeAndShapeInfo();
      const auto input_shape = input_info.GetShape();
      const auto element_size = tensor_element_size(input_info.GetElementType());
      size_t elements = input_info.GetElementCount();
      if (elements > std::numeric_limits<size_t>::max() / element_size)
        throw std::runtime_error("Dynamic shape-copy tensor size overflow");
      dispatch_size = elements * element_size;
      if (copy_unsqueeze) {
        const auto rank = input_shape.size() + copy_axes.size();
        std::vector<bool> inserted(rank, false);
        for (auto axis : copy_axes) {
          if (axis < 0) axis += static_cast<int64_t>(rank);
          if (axis < 0 || axis >= static_cast<int64_t>(rank) ||
              inserted[static_cast<size_t>(axis)])
            throw std::runtime_error("Invalid runtime Unsqueeze axes");
          inserted[static_cast<size_t>(axis)] = true;
        }
        output_shape.clear();
        size_t input_dim = 0;
        for (size_t axis = 0; axis < rank; ++axis)
          output_shape.push_back(inserted[axis] ? 1 : input_shape[input_dim++]);
      } else if (!copy_axes_present) {
        output_shape.clear();
        for (const auto dim : input_shape)
          if (dim != 1) output_shape.push_back(dim);
      } else {
        std::vector<bool> removed(input_shape.size(), false);
        for (auto axis : copy_axes) {
          if (axis < 0) axis += static_cast<int64_t>(input_shape.size());
          if (axis < 0 || axis >= static_cast<int64_t>(input_shape.size()) ||
              input_shape[static_cast<size_t>(axis)] != 1 ||
              removed[static_cast<size_t>(axis)])
            throw std::runtime_error("Invalid runtime Squeeze axes");
          removed[static_cast<size_t>(axis)] = true;
        }
        output_shape.clear();
        for (size_t axis = 0; axis < input_shape.size(); ++axis)
          if (!removed[axis]) output_shape.push_back(input_shape[axis]);
      }
    }
    if (dynamic_split) {
      const auto input = input_at(0);
      const auto info = input.GetTensorTypeAndShapeInfo();
      const auto input_shape = info.GetShape();
      int axis = split_axis;
      if (axis < 0) axis += static_cast<int>(input_shape.size());
      if (axis < 0 || axis >= static_cast<int>(input_shape.size()))
        throw std::runtime_error("Dynamic Split axis out of range");
      const auto output_count = ctx.GetOutputCount();
      std::vector<int64_t> lengths = split_sizes;
      if (lengths.empty()) {
        const auto axis_size = input_shape[static_cast<size_t>(axis)];
        if (axis_size % static_cast<int64_t>(output_count) != 0)
          throw std::runtime_error("Dynamic Split dimension is not divisible");
        lengths.assign(output_count, axis_size /
                                       static_cast<int64_t>(output_count));
      }
      // ORT drops Split outputs without consumers, so map each logical output
      // to the context output that actually exists (by name).
      std::vector<size_t> context_indices(lengths.size(), SIZE_MAX);
      if (output_names.empty()) {
        if (lengths.size() != output_count)
          throw std::runtime_error("Dynamic Split size count mismatch");
        for (size_t index = 0; index < lengths.size(); ++index)
          context_indices[index] = index;
      } else {
        for (size_t logical = 0;
             logical < lengths.size() && logical < logical_output_names.size();
             ++logical)
          for (size_t context_index = 0; context_index < output_names.size();
               ++context_index)
            if (output_names[context_index] == logical_output_names[logical]) {
              context_indices[logical] = context_index;
              break;
            }
      }
      size_t inner = 1, outer = 1, offset = 0;
      for (size_t dim = static_cast<size_t>(axis) + 1;
           dim < input_shape.size(); ++dim)
        inner *= static_cast<size_t>(input_shape[dim]);
      for (int dim = 0; dim < axis; ++dim)
        outer *= static_cast<size_t>(input_shape[dim]);
      const auto element_size = tensor_element_size(info.GetElementType());
      std::vector<int64_t> out_shape = input_shape;
      for (size_t output_index = 0; output_index < lengths.size();
           ++output_index) {
        const auto axis_length = lengths[output_index];
        if (axis_length < 0 ||
            offset + static_cast<size_t>(axis_length) >
                static_cast<size_t>(input_shape[axis]))
          throw std::runtime_error("Dynamic Split sizes exceed axis length");
        out_shape[static_cast<size_t>(axis)] = axis_length;
        if (context_indices[output_index] == SIZE_MAX) {
          offset += static_cast<size_t>(axis_length);
          continue;
        }
        auto output = ctx.GetOutput(context_indices[output_index], out_shape);
        void* output_data = output.GetTensorMutableRawData();
        const auto elements = output.GetTensorTypeAndShapeInfo().GetElementCount();
        if (elements > std::numeric_limits<size_t>::max() / element_size)
          throw std::runtime_error("Dynamic Split output size overflow");
        const auto bytes = elements * element_size;
        cl_mem output_buffer = static_cast<cl_mem>(output_data);
        std::unique_ptr<_cl_mem, decltype(&release_resident_buffer)> staged_output(
            nullptr, release_resident_buffer);
        const bool copy_to_host = !is_resident_buffer(device, output_buffer);
        if (copy_to_host) {
          staged_output.reset(allocate_resident_buffer(device, bytes ? bytes : 1));
          output_buffer = staged_output.get();
        }
        std::ostringstream kernel;
        kernel << "__kernel void apply(__global const uchar* x,"
                  "__global uchar* y){size_t gid=get_global_id(0),elem=gid/"
               << element_size << "UL,byte=gid%" << element_size
               << "UL,inner=" << inner << "UL,axis_len=" << axis_length
               << "UL,outer_i=elem/(axis_len*inner),axis_i=(elem/inner)%axis_len,"
                  "inner_i=elem%inner,src=(outer_i*"
               << input_shape[axis] << "UL*inner+(axis_i+" << offset
               << "UL)*inner+inner_i);y[gid]=x[src*" << element_size
               << "UL+byte];}";
        auto dispatch_args = args;
        dispatch_args.push_back(output_buffer);
        if (bytes)
          dispatch_resident(device, kernel.str(), dispatch_args, bytes, 0);
        if (copy_to_host && bytes)
          read_resident_buffer(device, output_buffer, output_data, bytes);
        offset += static_cast<size_t>(axis_length);
      }
      if (offset != static_cast<size_t>(input_shape[axis]))
        throw std::runtime_error("Dynamic Split sizes do not cover axis");
      return;
    }
    auto output = ctx.GetOutput(0, output_shape);
    if (dispatch_size == 0 && output.GetTensorTypeAndShapeInfo().GetElementCount() == 0)
      return;
    void* output_data = output.GetTensorMutableRawData();
    cl_mem output_buffer = static_cast<cl_mem>(output_data);
    if (std::getenv("OPENCL_EP_TRACE")) {
      for (size_t slot = 0; slot < args.size(); ++slot)
        if (args[slot] == output_buffer)
          std::fprintf(stderr,
                       "OpenCL EP: output aliases input slot %zu\n", slot);
    }
    std::unique_ptr<_cl_mem, decltype(&release_resident_buffer)> staged_output(
        nullptr, release_resident_buffer);
    bool copy_output_to_host = !is_resident_buffer(device, output_buffer);
    if (copy_output_to_host) {
      const auto info = output.GetTensorTypeAndShapeInfo();
      const auto bytes =
          info.GetElementCount() * tensor_element_size(info.GetElementType());
      staged_output.reset(
          allocate_resident_buffer(device, bytes ? bytes : 1));
      output_buffer = staged_output.get();
    }
    args.push_back(output_buffer);
    if (dispatch_size != 0)
      dispatch_resident(device, dispatch_source, args, dispatch_size, local);
    if (copy_output_to_host) {
      const auto info = output.GetTensorTypeAndShapeInfo();
      const auto bytes =
          info.GetElementCount() * tensor_element_size(info.GetElementType());
      if (bytes)
        read_resident_buffer(device, output_buffer, output_data, bytes);
    }
    if (extra_outputs && ctx.GetOutputCount() > 1) {
      const auto primary_info = output.GetTensorTypeAndShapeInfo();
      const auto primary_bytes =
          primary_info.GetElementCount() *
          tensor_element_size(primary_info.GetElementType());
      std::vector<unsigned char> staging(primary_bytes);
      if (primary_bytes)
        read_resident_buffer(device, output_buffer, staging.data(),
                             primary_bytes);
      for (size_t index = 1; index < ctx.GetOutputCount(); ++index) {
        if (index >= output_shapes.size()) continue;
        const auto source_index = index < output_source_indices.size()
                                      ? output_source_indices[index]
                                      : 0;
        // No earlier duplicate: ORT expects the kernel to compute it directly.
        if (source_index == index) continue;
        auto extra = ctx.GetOutput(index, output_shapes[index]);
        void* extra_data = extra.GetTensorMutableRawData();
        const auto extra_info = extra.GetTensorTypeAndShapeInfo();
        const auto extra_bytes =
            extra_info.GetElementCount() *
            tensor_element_size(extra_info.GetElementType());
        if (extra_bytes == 0) continue;
        const unsigned char* source_data = nullptr;
        std::vector<unsigned char> source_staging;
        if (source_index == 0) {
          if (primary_bytes != extra_bytes)
            throw std::runtime_error(
                "Extra output size differs from primary output");
          source_data = staging.data();
        } else {
          auto source_value =
              ctx.GetOutput(source_index, output_shapes[source_index]);
          void* source_raw = source_value.GetTensorMutableRawData();
          const auto source_info =
              source_value.GetTensorTypeAndShapeInfo();
          const auto source_bytes =
              source_info.GetElementCount() *
              tensor_element_size(source_info.GetElementType());
          if (source_bytes < extra_bytes)
            throw std::runtime_error("Extra output larger than its source");
          source_staging.resize(source_bytes);
          cl_mem source_buffer = static_cast<cl_mem>(source_raw);
          if (is_resident_buffer(device, source_buffer))
            read_resident_buffer(device, source_buffer,
                                 source_staging.data(), source_bytes);
          else
            std::memcpy(source_staging.data(), source_raw, source_bytes);
          source_data = source_staging.data();
        }
        cl_mem extra_buffer = static_cast<cl_mem>(extra_data);
        if (is_resident_buffer(device, extra_buffer)) {
          write_resident_buffer(device, extra_buffer, source_data,
                                extra_bytes);
        } else {
          std::memcpy(extra_data, source_data, extra_bytes);
        }
      }
    }
    const auto dump_info = output.GetTensorTypeAndShapeInfo();
    dump_tensor(device, output_buffer, 0,
                dump_info.GetElementCount() *
                    tensor_element_size(dump_info.GetElementType()),
                static_cast<int>(dump_info.GetElementType()),
                dump_info.GetShape());
  }
};

template<class T>
T attribute(const Ort::ConstNode& n, const char* name, T fallback) {
  for (auto& a : n.GetAttributes())
    if (a.GetName() == name) Ort::ThrowOnError(a.GetValue(fallback));
  return fallback;
}

// GridSample kernel shared by the static path and the runtime JIT. The data
// tensor is [n,1,32,100] and the grid [n,32,100,2], both flattened, so one
// work-item per data element works for any batch size.
inline ResidentOp make_gridsample_op(std::size_t n) {
  ResidentOp plan;
  if (n == 0 || n > static_cast<std::size_t>(INT32_MAX) / 3200) return plan;
  plan.shape = {static_cast<int64_t>(n), 1, 32, 100};
  plan.global = n * 3200;
  plan.slots = {0, 1};
  plan.source = R"(__kernel void apply(__global const float* x,__global const float* g,__global float* y){uint i=get_global_id(0),n=i/3200;
      float u=clamp((g[2*i]+1.f)*49.5f,0.f,99.f),v=clamp((g[2*i+1]+1.f)*15.5f,0.f,31.f);
      int a=(int)u,b=(int)v,c=min(99,a+1),d=min(31,b+1);
      y[i]=mix(mix(x[n*3200+b*100+a],x[n*3200+b*100+c],u-a),mix(x[n*3200+d*100+a],x[n*3200+d*100+c],u-a),v-b);})";
  return plan;
}

// Gemm/MatMul kernel shared by the static capability path and the
// runtime JIT used for dynamic shapes. Slots are [x, w, (b)].
inline ResidentOp make_gemm_op(bool trans, std::size_t rows, std::size_t N,
                               std::size_t K, bool bias,
                               std::size_t batch = 1,
                               bool weight_batched = false) {
  ResidentOp plan;
  if (batch == 0 || rows == 0 || N == 0 || K == 0 ||
      batch > std::numeric_limits<std::size_t>::max() / rows ||
      batch * rows > std::numeric_limits<uint32_t>::max() / N ||
      batch * rows * K > std::numeric_limits<uint32_t>::max() ||
      K > std::numeric_limits<uint32_t>::max() / N ||
      (weight_batched &&
       batch * K * N > std::numeric_limits<uint32_t>::max()))
    return plan;
  plan.slots = {0, 1};
  std::string args = "__global const float* x,__global const float* w,";
  if (bias) {
    args += "__global const float* b,";
    plan.slots.push_back(2);
  }
  std::ostringstream body;
  body << "uint N=" << N << ",K=" << K << ",M=" << rows
       << ",MN=" << rows * N
       << ",i0=i%MN,bi=i/MN,r=i0/N,c=i0%N;float s=0;";
  if (bias) body << "s=b[c];";
  const std::string w_index = weight_batched
      ? (trans ? "(bi*N+c)*K+j" : "(bi*K+j)*N+c")
      : (trans ? "c*K+j" : "j*N+c");
  const char* vector_setting = std::getenv("OPENCL_EP_GEMM_VEC");
  const bool vector_loads =
      trans && K % 4 == 0 &&
      (!vector_setting || std::string(vector_setting) != "0");
  if (vector_loads) {
    // Same FMA order as the scalar loop, with float4 loads.
    body << "for(uint k=0;k<K;k+=256){float part=0.f;uint e=min(K,k+256u);"
            "for(uint j=k;j<e;j+=4){float4 a4=vload4(0,x+(bi*M+r)*K+j),"
            "w4=vload4(0,w+" << w_index << ");"
            "part=fma(a4.s0,w4.s0,part);part=fma(a4.s1,w4.s1,part);"
            "part=fma(a4.s2,w4.s2,part);part=fma(a4.s3,w4.s3,part);}s+=part;}y[i]=s;";
  } else {
    body << "for(uint k=0;k<K;k+=256){float part=0.f;"
            "for(uint j=k;j<min(K,k+256u);++j)part=fma(x[(bi*M+r)*K+j],w["
         << w_index << "],part);s+=part;}y[i]=s;";
  }
  plan.source = "__kernel void apply(" + args + "__global float* y){" +
                "uint i=get_global_id(0);" + body.str() + "}";
  return plan;
}

// LSTM kernel (26 steps, hidden 256, bidirectional IOFC) for any batch.
// `source` holds the main body and `prepare` projects inputs and packs the
// recurrent weights; slots are assigned by the caller.
inline ResidentOp make_lstm_op(std::size_t batch, std::size_t input_size) {
  ResidentOp plan;
  if (batch == 0 || (input_size != 512 && input_size != 256) ||
      batch > static_cast<std::size_t>(INT32_MAX) / 2048)
    return plan;
  const std::string n = std::to_string(batch);
  const std::string n26 = std::to_string(batch * 26);
  plan.shape = {26, 2, static_cast<int64_t>(batch), 256};
  plan.global = batch * 512;
  plan.local = 256;
  plan.workspace_vectors = (batch * 26 + 64) * 2048;
  plan.prepare = R"(
      __kernel void apply(__global const float* x,__global const float* w,
                          __global const float* r,__global float4* packed){
        uint i=get_global_id(0),q=i%2048,t=i/2048;
        if(t>=)" + n26 + R"(){packed[i]=vload4(t-)" + n26 + R"(,r+q*256);return;}
        uint nb=t/26,step=t%26;
        const uint K=)" + std::to_string(input_size) + R"(;
        float4 a=0.f;
        for(uint k=0;k<K;k+=4)a=fma(vload4(0,x+(step*)" + n + R"(+nb)*K+k),vload4(0,w+q*K+k),a);
        packed[i]=a;
      })";
  plan.source = "__kernel void apply(__global const float* x,__global const float* w,"
      "__global const float* r,__global const float* b,__global const float* h0,"
      "__global const float* c0,__global const float4* packed,__global float* y){"
      "uint i=get_global_id(0);" + std::string(R"(
      uint j=i%256,nb=i/512,d=(i/256)%2;
      __local float h[256];
      float cell=c0[(d*)" + n + R"(+nb)*256+j];
      h[j]=h0[(d*)" + n + R"(+nb)*256+j];
      for(uint step=0;step<26;++step){
        barrier(CLK_LOCAL_MEM_FENCE);
        uint t=d?25-step:step;
        float gate[4];
        for(uint g=0;g<4;++g){
          uint q=d*1024+g*256+j;
          float4 a=packed[(nb*26+t)*2048+q],z=0.f;
          for(uint k=0;k<64;++k)z=fma(vload4(k,h),packed[()" + n26 + R"(+k)*2048+q],z);
          float v=dot(a+z,(float4)(1.f))+b[d*1024+q]+b[d*1024+q+1024];
          gate[g]=g==3?tanh(v):1.f/(1.f+exp(-v));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        cell=cell*gate[2]+gate[0]*gate[3];
        h[j]=gate[1]*tanh(cell);y[((t*2+d)*)" + n + R"(+nb)*256+j]=h[j];
      })") + "}";
  return plan;
}

inline ResidentOp make_resident_op(const Ort::ConstNode& n, bool requantize=false) {
  using Shape = std::vector<int64_t>;
  const auto op = n.GetOperatorType();
  // Schema revisions resolved by ONNX for the tested opsets 17 and 18.
  static const std::unordered_map<std::string, int> supported{
      {"Relu",14},{"Tanh",13},{"Sigmoid",13},{"GlobalAveragePool",1},{"Squeeze",13},
      {"Gemm",13},{"MatMul",13},{"GridSample",16},{"LSTM",14},{"ArgMax",13},
      {"OneHot",11},{"Cast",13},{"QuantizeLinear",13},{"DequantizeLinear",13},
      {"Unsqueeze",13},{"Add",14},{"Sub",14},{"Mul",14},{"Div",14},
      {"Concat",13},{"Transpose",13},{"Softmax",13},{"Gather",13},
      {"Where",16},
      {"And",7},{"Or",7},{"Not",1},{"Equal",13},{"Greater",13},
      {"GreaterOrEqual",16},{"Less",13},{"Slice",13},{"Split",13},
      {"Max",13},{"Min",13},{"Shape",15},{"ConstantOfShape",9},{"Clip",13},
      {"ReduceMax",18},{"ReduceMin",18},{"ReduceSum",13},{"ReduceMean",18},
      {"Reshape",14},{"Expand",13},{"Tile",13},{"MaxPool",12},
      {"GatherND",13},{"Sqrt",13},{"Size",13},{"Mod",13},{"CumSum",14},
      {"NonZero",13},{"Pad",18},{"ScatterND",18},{"RoiAlign",16},
      {"Resize",18},{"NonMaxSuppression",11},
      {"Range",11}};
  const auto schema = supported.find(op);
  // Split-18 is the same kernel as Split-13 apart from the num_outputs
  // attribute, which the planner already derives from the outputs.
  const bool version_matches =
      schema != supported.end() &&
      (n.GetSinceVersion() == schema->second ||
       (op == "Split" && n.GetSinceVersion() == 18));
  if (!version_matches ||
      (!n.GetDomain().empty() && n.GetDomain() != "ai.onnx")) return {};
  const auto in = n.GetInputs(), out = n.GetOutputs();
  if (in.empty() || out.empty() || in[0]==nullptr || out[0]==nullptr) return {};
  const auto shape = [](const Ort::ConstValueInfo& v) {
    return v.TypeInfo().GetTensorTypeAndShapeInfo().GetShape();
  };
  const auto type = [](const Ort::ConstValueInfo& v) {
    return v.TypeInfo().GetTensorTypeAndShapeInfo().GetElementType();
  };
  constexpr auto fp = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  constexpr auto i64 = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
  ResidentOp plan;
  const bool shape_copy = op == "Squeeze" || op == "Unsqueeze";
  const bool float_unary =
      op == "Relu" || op == "Tanh" || op == "Sigmoid" || op == "Sqrt";
  const bool float_binary = op == "Add" || op == "Sub" || op == "Mul" || op == "Div";
  const bool maxmin_binary = op == "Max" || op == "Min";
  const bool shape_concat = op == "Concat";
  const bool cast_i64_float = op == "Cast";
  const bool shape_transpose = op == "Transpose";
  const bool dynamic_argmax = op == "ArgMax";
  const bool dynamic_softmax = op == "Softmax";
  const bool dynamic_gather = op == "Gather";
  const bool dynamic_where = op == "Where";
  const bool dynamic_onehot = op == "OneHot";
  const bool dynamic_slice = op == "Slice";
  const bool dynamic_split = op == "Split";
  const bool shape_metadata = op == "Shape";
  const bool constant_of_shape = op == "ConstantOfShape";
  const bool reduce = op == "ReduceMax" || op == "ReduceMin" ||
                      op == "ReduceSum" || op == "ReduceMean";
  const bool global_average_pool = op == "GlobalAveragePool";
  const bool reshape = op == "Reshape";
  const bool expand = op == "Expand";
  const bool tile = op == "Tile";
  const bool bool_binary = op == "And" || op == "Or";
  const bool bool_unary = op == "Not";
  const bool dynamic_compare =
      op == "Equal" || op == "Greater" || op == "GreaterOrEqual" ||
      op == "Less";
  const bool dynamic_clip = op == "Clip";
  const bool dynamic_maxpool = op == "MaxPool";
  const bool gather_nd = op == "GatherND";
  const bool dynamic_size = op == "Size";
  const bool dynamic_mod = op == "Mod";
  const bool dynamic_cumsum = op == "CumSum";
  const bool dynamic_range = op == "Range";
  const bool dynamic_nonzero = op == "NonZero";
  const bool dynamic_pad = op == "Pad";
  const bool dynamic_scatter_nd = op == "ScatterND";
  const bool dynamic_roi_align = op == "RoiAlign";
  const bool dynamic_resize_linear = op == "Resize";
  const bool dynamic_nms = op == "NonMaxSuppression";
  plan.shape = shape(out[0]);
  plan.global = 1;
  for (auto d : plan.shape) {
    if (d <= 0) {
      if (!shape_copy && !float_unary && !float_binary && !maxmin_binary && !shape_concat &&
          !cast_i64_float && !shape_transpose && !dynamic_argmax &&
          !dynamic_softmax && !dynamic_gather && !bool_binary &&
          !dynamic_where && !dynamic_onehot && !dynamic_compare &&
          !dynamic_slice && !dynamic_split && !shape_metadata &&
          !constant_of_shape && !reduce && !reshape && !expand && !tile &&
          !bool_unary && !dynamic_clip && !dynamic_maxpool && !gather_nd &&
          !global_average_pool && !dynamic_size && !dynamic_mod &&
          !dynamic_cumsum && !dynamic_range && !dynamic_nonzero &&
          !dynamic_pad && !dynamic_scatter_nd && !dynamic_roi_align &&
          !dynamic_resize_linear && !dynamic_nms) return {};
      plan.global = 0;
      break;
    }
    if (plan.global > size_t(INT32_MAX / d)) return {};
    plan.global *= d;
  }
  const auto x = shape(in[0]);
  size_t input_count=1;
  for (auto d : x) {
    if (d<=0) {
      if (!shape_copy && !float_unary && !float_binary && !maxmin_binary && !shape_concat &&
          !cast_i64_float && !shape_transpose && !dynamic_argmax &&
          !dynamic_softmax && !dynamic_gather && !bool_binary &&
          !dynamic_where && !dynamic_onehot && !dynamic_compare &&
          !dynamic_slice && !dynamic_split && !shape_metadata &&
          !constant_of_shape && !reduce && !reshape && !expand && !tile &&
          !bool_unary && !dynamic_clip && !dynamic_maxpool && !gather_nd &&
          !global_average_pool && !dynamic_size && !dynamic_mod &&
          !dynamic_cumsum && !dynamic_range && !dynamic_nonzero &&
          !dynamic_pad && !dynamic_scatter_nd && !dynamic_roi_align &&
          !dynamic_resize_linear && !dynamic_nms) return {};
      input_count = 0;
      break;
    }
    if (input_count>size_t(INT32_MAX/d)) return {};
    input_count*=d;
  }
  const auto integer = [&](const char* key, int64_t def) { return attribute(n,key,def); };
  const auto text = [&](const char* key) { return attribute(n,key,std::string{}); };
  std::ostringstream body;
  std::string args = "__global const float* x,";
  std::string result = "float";
  plan.slots = {0};
  if (op=="QuantizeLinear" || op=="DequantizeLinear") {
    const bool quant = op=="QuantizeLinear";
    if (in.size()!=3 || in[2]==nullptr || type(in[1])!=fp || shape(in[1])!=shape(in[2]) ||
        (quant ? type(in[0])!=fp || type(out[0])!=type(in[2]) :
                 type(out[0])!=fp || type(in[0])!=type(in[2])) ||
        x!=plan.shape || integer("block_size",0)!=0) return {};
    const auto z = type(in[2]);
    if (z!=ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 && z!=ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8 &&
        (quant || z!=ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32)) return {};
    const std::string t = z==ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8?"uchar":
                          z==ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8?"char":"int";
    const auto scale = shape(in[1]);
    if (scale.empty()) body << "uint j=0;";
    else if (scale.size()==1 && integer("axis",1)==0 && !x.empty() && scale[0]==x[0])
      body << "uint j=i/" << plan.global/x[0] << ";";
    else return {};
    plan.slots={0,1,2};
    args="__global const "+(quant?std::string("float"):t)+"* x,__global const float* s,__global const "+t+"* z,";
    if (quant) {
      if (!requantize) result=t;
      body << "float q=quotient(x[i],s[j]);int v=convert_" << t << "_sat_rte(rint(q)+(float)z[j]);"
           << (requantize ? "y[i]=(float)(v-z[j])*s[j];" : "y[i]=v;");
    } else body << "y[i]=(float)((long)x[i]-(long)z[j])*s[j];";
  } else if (gather_nd) {
    const auto batch_dims = integer("batch_dims", 0);
    if (in.size() != 2 || !in[1] || out.size() != 1 ||
        type(in[1]) != i64 || type(out[0]) != type(in[0]) ||
        batch_dims < 0 ||
        batch_dims > static_cast<int64_t>(shape(in[0]).size()))
      return {};
    plan.dynamic_gather_nd = true;
    plan.gather_nd_batch_dims = static_cast<int>(batch_dims);
    plan.slots = {0, 1};
    plan.global = 0;
    plan.source =
        "__kernel void apply(__global const uchar* x,"
        "__global const long* idx,__global uchar* y){"
        "size_t i=get_global_id(0);y[i]=x[i];}";
  } else if (dynamic_nms) {
    if (in.size() != 5 || !in[1] || !in[2] || !in[3] || !in[4] ||
        type(in[0]) != fp || type(in[1]) != fp || type(out[0]) != i64 ||
        !in[2].IsConstantInitializer() || !in[3].IsConstantInitializer() ||
        !in[4].IsConstantInitializer() ||
        integer("center_point_box", 0) != 1)
      return {};
    const auto boxes_shape = shape(in[0]);
    const auto scores_shape = shape(in[1]);
    if (boxes_shape.size() != 3 || scores_shape.size() != 3 ||
        boxes_shape[0] != 1 || boxes_shape[2] != 4 ||
        scores_shape[0] != 1 || scores_shape[2] != boxes_shape[1] ||
        boxes_shape[1] <= 0 || scores_shape[1] <= 0)
      return {};
    Ort::ConstValue max_value{nullptr}, iou_value{nullptr}, score_value{nullptr};
    if (!in[2].GetInitializer(max_value).IsOK() ||
        !in[3].GetInitializer(iou_value).IsOK() ||
        !in[4].GetInitializer(score_value).IsOK() ||
        max_value == nullptr || iou_value == nullptr || score_value == nullptr ||
        max_value.GetTensorTypeAndShapeInfo().GetElementType() != i64 ||
        iou_value.GetTensorTypeAndShapeInfo().GetElementType() != fp ||
        score_value.GetTensorTypeAndShapeInfo().GetElementType() != fp)
      return {};
    plan.nms_max_output = max_value.GetTensorData<int64_t>()[0];
    plan.nms_iou_threshold = iou_value.GetTensorData<float>()[0];
    plan.nms_score_threshold = score_value.GetTensorData<float>()[0];
    plan.nms_boxes = boxes_shape[1];
    plan.nms_classes = scores_shape[1];
    plan.dynamic_nms = true;
    plan.slots = {0, 1};
    plan.global = 0;
    const auto max_rows = std::max<int64_t>(0, plan.nms_max_output) *
                          plan.nms_classes;
    std::ostringstream kernel;
    kernel << "__kernel void apply(__global const float* boxes,"
              "__global const float* scores,__global long* out){"
              "if(get_global_id(0)!=0)return;long written=0;for(int c=0;c<"
           << plan.nms_classes << ";++c){__private uchar suppressed["
           << plan.nms_boxes << "];for(int z=0;z<" << plan.nms_boxes
           << ";++z)suppressed[z]=0;for(int selected=0;selected<"
           << std::max<int64_t>(0, plan.nms_max_output)
           << ";++selected){float best=" << plan.nms_score_threshold
           << "f;long best_i=-1;for(int b=0;b<" << plan.nms_boxes
           << ";++b){float s=scores[c*" << plan.nms_boxes
           << "+b];if(!suppressed[b]&&s>best){best=s;best_i=b;}}"
              "if(best_i<0)break;out[1+written*3]=0;out[2+written*3]=c;"
              "out[3+written*3]=best_i;++written;float cx=boxes[best_i*4],"
              "cy=boxes[best_i*4+1],w=boxes[best_i*4+2],h=boxes[best_i*4+3];"
              "float ax0=cx-w*0.5f,ay0=cy-h*0.5f,ax1=cx+w*0.5f,ay1=cy+h*0.5f;"
              "float area_a=fmax(0.f,ax1-ax0)*fmax(0.f,ay1-ay0);"
              "for(int b=0;b<" << plan.nms_boxes
           << ";++b){if(suppressed[b])continue;float bx=boxes[b*4],"
              "by=boxes[b*4+1],bw=boxes[b*4+2],bh=boxes[b*4+3];"
              "float iw=fmax(0.f,fmin(ax1,bx+bw*0.5f)-fmax(ax0,bx-bw*0.5f));"
              "float ih=fmax(0.f,fmin(ay1,by+bh*0.5f)-fmax(ay0,by-bh*0.5f));"
              "float inter=iw*ih,area_b=fmax(0.f,bw)*fmax(0.f,bh);"
              "float uni=area_a+area_b-inter;if(uni>0.f&&inter/uni>"
           << plan.nms_iou_threshold << "f)suppressed[b]=1;}}}"
              "out[0]=written;}";
    plan.source = kernel.str();
  } else if (dynamic_resize_linear) {
    if (in.size() != 4 || !in[0] || type(in[0]) != fp || type(out[0]) != fp ||
        text("mode") != "linear" ||
        text("coordinate_transformation_mode") != "half_pixel" ||
        integer("antialias", 0) != 0)
      return {};
    // Sizes (opset 13+) win when present; otherwise use scales.
    int sizes_index = 3;
    bool from_scales = false;
    if (in[3] == nullptr || in[3].GetName().empty()) {
      if (in[2] == nullptr || in[2].GetName().empty() ||
          type(in[2]) != fp)
        return {};
      sizes_index = 2;
      from_scales = true;
    } else if (type(in[3]) != i64) {
      return {};
    }
    // Keep logical ONNX positions; bind_inputs resolves optional and repeated
    // values against the actual fused partition.
    plan.dynamic_resize_linear = true;
    plan.resize_from_scales = from_scales;
    plan.resize_sizes_slot = sizes_index;
    plan.slots = {0, static_cast<size_t>(sizes_index)};
    plan.global = 0;
    plan.source =
        "__kernel void apply(__global const float* x,__global float* y){"
        "size_t i=get_global_id(0);y[i]=x[i];}";
  } else if (dynamic_roi_align) {
    if (in.size() != 3 || !in[1] || !in[2] ||
        type(in[0]) != fp || type(in[1]) != fp || type(in[2]) != i64 ||
        type(out[0]) != fp || text("mode") != "avg" ||
        text("coordinate_transformation_mode") != "half_pixel" ||
        integer("sampling_ratio", 0) != 1)
      return {};
    plan.dynamic_roi_align = true;
    plan.roi_align_height = integer("output_height", 0);
    plan.roi_align_width = integer("output_width", 0);
    plan.roi_align_scale = attribute(n, "spatial_scale", 1.0f);
    if (plan.roi_align_height <= 0 || plan.roi_align_width <= 0 ||
        plan.roi_align_scale <= 0.f)
      return {};
    plan.slots = {0, 1, 2};
    plan.global = 0;
    plan.source =
        "__kernel void apply(__global const float* x,"
        "__global const float* r,__global const long* b,__global float* y){"
        "size_t i=get_global_id(0);y[i]=x[i]+r[i]+(float)b[i];}";
  } else if (dynamic_scatter_nd) {
    if (in.size() != 3 || !in[1] || !in[2] ||
        type(in[0]) != fp || type(in[1]) != i64 || type(in[2]) != fp ||
        type(out[0]) != fp)
      return {};
    plan.dynamic_scatter_nd = true;
    plan.slots = {0, 1, 2};
    plan.global = 0;
    plan.source =
        "__kernel void apply(__global const float* x,"
        "__global const long* i,__global const float* u,__global float* y){"
        "size_t p=get_global_id(0);y[p]=x[p];}";
  } else if (dynamic_pad) {
    if (in.size() != 3 || !in[1] || !in[2] ||
        type(in[0]) != fp || type(in[1]) != i64 || type(in[2]) != fp ||
        type(out[0]) != fp || text("mode") != "constant")
      return {};
    plan.dynamic_pad = true;
    plan.slots = {0, 1, 2};
    plan.global = 0;
    plan.source =
        "__kernel void apply(__global const float* x,"
        "__global const float* p,__global float* y){size_t i=get_global_id(0);y[i]=x[i]+p[0];}";
  } else if (dynamic_nonzero) {
    if (type(in[0]) != ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL ||
        type(out[0]) != i64)
      return {};
    plan.dynamic_nonzero = true;
    plan.slots = {0};
    plan.global = 0;
    plan.source =
        "__kernel void apply(__global const uchar* x,__global long* y){"
        "size_t i=get_global_id(0);y[i]=x[i];}";
  } else if (dynamic_range) {
    if (in.size() != 3 || !in[1] || !in[2] ||
        type(in[0]) != i64 || type(in[1]) != i64 || type(in[2]) != i64 ||
        type(out[0]) != i64)
      return {};
    plan.dynamic_range = true;
    plan.slots = {0, 1, 2};
    plan.global = 0;
    plan.source =
        "__kernel void apply(__global long* y){size_t i=get_global_id(0);"
        "y[i]=(long)i;}";
  } else if (dynamic_cumsum) {
    if (in.size() != 2 || !in[1] || !in[1].IsConstantInitializer() ||
        type(in[1]) != i64 || type(in[0]) != type(out[0]))
      return {};
    Ort::ConstValue axis_value{nullptr};
    const auto axis_status = in[1].GetInitializer(axis_value);
    if (!axis_status.IsOK() || axis_value == nullptr ||
        axis_value.GetTensorTypeAndShapeInfo().GetElementCount() != 1)
      return {};
    plan.dynamic_cumsum = true;
    plan.cumsum_axis = static_cast<int>(axis_value.GetTensorData<int64_t>()[0]);
    plan.cumsum_exclusive = integer("exclusive", 0) != 0;
    plan.cumsum_reverse = integer("reverse", 0) != 0;
    plan.slots = {0};
    plan.global = 0;
    plan.source =
        "__kernel void apply(__global const long* x,__global long* y){"
        "size_t i=get_global_id(0);y[i]=x[i];}";
  } else if (global_average_pool) {
    if (x.size() != 4 || type(in[0]) != fp || type(out[0]) != fp ||
        plan.shape.size() != 4 || plan.shape[2] != 1 || plan.shape[3] != 1)
      return {};
    plan.dynamic_global_average_pool = true;
    plan.reduce_kind = 3;
    plan.reduce_keepdims = true;
    plan.reduce_axes = {2, 3};
    plan.slots = {0};
    plan.global = 0;
    plan.source =
        "__kernel void apply(__global const float* x,__global float* y){"
        "size_t i=get_global_id(0);y[i]=x[i];}";
  } else if (dynamic_size) {
    if (type(out[0]) != i64) return {};
    plan.dynamic_size = true;
    plan.slots.clear();
    plan.global = 0;
    plan.source = "__kernel void apply(__global long* y){y[0]=0;}";
  } else if (dynamic_mod) {
    if (in.size() != 2 || !in[1] || type(in[0]) != i64 ||
        type(in[1]) != i64 || type(out[0]) != i64)
      return {};
    plan.dynamic_integral_binary = true;
    plan.dynamic_mod = true;
    plan.binary_kind = 6;
    plan.slots = {0, 1};
    plan.global = 0;
    plan.source =
        "__kernel void apply(__global const long* x,__global const long* z,"
        "__global long* y){size_t i=get_global_id(0);y[i]=x[i]%z[i];}";
  } else if (dynamic_maxpool) {
    if (in.size() != 1 || out.size() != 1 || type(in[0]) != fp ||
        type(out[0]) != fp ||
        integer("storage_order", 0) != 0 ||
        text("auto_pad") != "NOTSET")
      return {};
    const auto array_attribute = [&](const char* name,
                                     std::vector<int64_t> fallback) {
      for (const auto& attr : n.GetAttributes())
        if (attr.GetName() == name) {
          if (!attr.GetValueArray(fallback).IsOK()) return std::vector<int64_t>{};
          return fallback;
        }
      return fallback;
    };
    plan.maxpool_kernel = array_attribute("kernel_shape", {});
    plan.maxpool_strides = array_attribute("strides", {1, 1});
    plan.maxpool_pads = array_attribute("pads", {0, 0, 0, 0});
    plan.maxpool_dilations = array_attribute("dilations", {1, 1});
    if (plan.maxpool_kernel.size() != 2 ||
        plan.maxpool_strides.size() != 2 ||
        plan.maxpool_pads.size() != 4 ||
        plan.maxpool_dilations.size() != 2 ||
        std::any_of(plan.maxpool_kernel.begin(), plan.maxpool_kernel.end(),
                    [](int64_t value) { return value <= 0; }) ||
        std::any_of(plan.maxpool_strides.begin(), plan.maxpool_strides.end(),
                    [](int64_t value) { return value <= 0; }) ||
        std::any_of(plan.maxpool_dilations.begin(),
                    plan.maxpool_dilations.end(),
                    [](int64_t value) { return value <= 0; }))
      return {};
    plan.maxpool_ceil_mode = integer("ceil_mode", 0);
    plan.dynamic_maxpool = true;
    plan.slots = {0};
    plan.global = 0;
    plan.source =
        "__kernel void apply(__global const float* x,__global float* y){"
        "size_t i=get_global_id(0);y[i]=x[i];}";
  } else if (dynamic_clip) {
    if (in.size() != 3 || !in[1] || !in[2] ||
        type(in[0]) != type(in[1]) || type(in[0]) != type(in[2]) ||
        type(out[0]) != type(in[0]) ||
        (type(in[0]) != fp && type(in[0]) != i64))
      return {};
    plan.dynamic_clip = type(in[0]) == fp;
    plan.dynamic_integral_clip = type(in[0]) == i64;
    plan.slots = {0, 1, 2};
    plan.global = 0;
    plan.source = type(in[0]) == fp
        ?
        "__kernel void apply(__global const float* x,"
        "__global const float* lo,__global const float* hi,"
        "__global float* y){size_t i=get_global_id(0);y[i]=fmin(fmax(x[i],lo[0]),hi[0]);}"
        :
        "__kernel void apply(__global const long* x,"
        "__global const long* lo,__global const long* hi,"
        "__global long* y){size_t i=get_global_id(0);y[i]=min(max(x[i],lo[0]),hi[0]);}";
  } else if (expand || tile) {
    if (in.size() != 2 || !in[1] || type(in[1]) != i64 ||
        type(out[0]) != type(in[0]))
      return {};
    plan.dynamic_expand = expand;
    plan.dynamic_tile = tile;
    plan.slots = {0, 1};
    plan.global = 0;
    plan.source =
        "__kernel void apply(__global const uchar* x,__global uchar* y){"
        "size_t i=get_global_id(0);y[i]=x[i];}";
  } else if (reshape) {
    if (in.size() != 2 || !in[1] || type(in[1]) != i64 ||
        type(out[0]) != type(in[0]))
      return {};
    plan.dynamic_reshape = true;
    plan.reshape_allowzero = integer("allowzero", 0) != 0;
    // A fully static inferred output shape needs no device-side read of the
    // shape tensor at runtime.
    const auto output_shape = shape(out[0]);
    if (!output_shape.empty() &&
        std::all_of(output_shape.begin(), output_shape.end(),
                    [](int64_t dim) { return dim > 0; })) {
      plan.reshape_target_static = true;
      plan.reshape_target_shape = output_shape;
      plan.slots = {0};
    } else {
      plan.slots = {0, 1};
    }
    plan.global = 0;
    plan.source =
        "__kernel void apply(__global const uchar* x,__global uchar* y){"
        "size_t i=get_global_id(0);y[i]=x[i];}";
  } else if (reduce) {
    if (in.size() > 2 || (type(in[0]) != fp && type(in[0]) != i64) ||
        type(out[0]) != type(in[0]) ||
        (op == "ReduceMean" && type(in[0]) != fp))
      return {};
    plan.dynamic_reduce = true;
    plan.reduce_kind = op == "ReduceMax" ? 0 : op == "ReduceMin" ? 1 :
                       op == "ReduceSum" ? 2 : 3;
    plan.reduce_keepdims = integer("keepdims", 1) != 0;
    plan.reduce_noop_empty = integer("noop_with_empty_axes", 0) != 0;
    if (in.size() == 2 && in[1] != nullptr) {
      if (!in[1].IsConstantInitializer()) return {};
      Ort::ConstValue axes_value{nullptr};
      const auto axes_status = in[1].GetInitializer(axes_value);
      if (!axes_status.IsOK() || axes_value == nullptr) return {};
      const auto axes_info = axes_value.GetTensorTypeAndShapeInfo();
      if (axes_info.GetElementType() != i64 ||
          axes_info.GetShape().size() != 1)
        return {};
      const auto count = axes_info.GetElementCount();
      const auto* axes = axes_value.GetTensorData<int64_t>();
      if (count) plan.reduce_axes.assign(axes, axes + count);
    }
    plan.slots = {0};
    plan.global = 0;
    plan.source = "__kernel void apply(__global const float* x,"
                  "__global float* y){size_t i=get_global_id(0);y[i]=x[i];}";
  } else if (constant_of_shape) {
    if (in.size() != 1 || type(in[0]) != i64) return {};
    plan.constant_value_type = fp;
    for (const auto& attr : n.GetAttributes()) {
      if (attr.GetName() != "value") continue;
      Ort::Value value{nullptr};
      const auto status = attr.GetTensorAttributeAsOrtValue(value);
      if (!status.IsOK() || value == nullptr) return {};
      const auto info = value.GetTensorTypeAndShapeInfo();
      if (info.GetElementCount() != 1) return {};
      plan.constant_value_type = info.GetElementType();
      const auto size = tensor_element_size(plan.constant_value_type);
      const auto* data = static_cast<const unsigned char*>(
          value.GetTensorRawData());
      plan.constant_value.assign(data, data + size);
      break;
    }
    if (plan.constant_value_type != type(out[0])) return {};
    plan.dynamic_constant_of_shape = true;
    if (!plan.shape.empty() &&
        std::all_of(plan.shape.begin(), plan.shape.end(),
                    [](int64_t dim) { return dim > 0; })) {
      plan.constant_shape_static = true;
      plan.slots.clear();
    } else {
      plan.slots = {0};
    }
    plan.global = 0;
    plan.source = "__kernel void apply(__global uchar* y){y[0]=0;}";
  } else if (shape_metadata) {
    if (type(out[0]) != i64 || type(in[0]) ==
                                    ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED)
      return {};
    plan.dynamic_shape_metadata = true;
    plan.shape_start = integer("start", 0);
    plan.shape_end = integer("end", std::numeric_limits<int64_t>::max());
    plan.slots.clear();
    plan.global = 0;
    plan.source = "__kernel void apply(__global long* y){y[0]=0;}";
  } else if (dynamic_split) {
    if (in.empty() || in[0] == nullptr || out.size() < 2 ||
        type(out[0]) != type(in[0]) || type(out[1]) != type(in[0]))
      return {};
    plan.dynamic_split = true;
    plan.split_axis = static_cast<int>(integer("axis", 0));
    for (const auto& output : out)
      plan.logical_output_names.push_back(output.GetName());
    if (in.size() > 1 && in[1] != nullptr) {
      if (!in[1].IsConstantInitializer()) return {};
      Ort::ConstValue split_value{nullptr};
      const auto split_status = in[1].GetInitializer(split_value);
      if (!split_status.IsOK() || split_value == nullptr) return {};
      const auto split_info = split_value.GetTensorTypeAndShapeInfo();
      if (split_info.GetElementType() != i64 ||
          split_info.GetShape().size() != 1 ||
          split_info.GetElementCount() != out.size())
        return {};
      const auto* sizes = split_value.GetTensorData<int64_t>();
      plan.split_sizes.assign(sizes, sizes + out.size());
    }
    plan.slots = {0};
    plan.global = 0;
    plan.source =
        "__kernel void apply(__global const uchar* x,__global uchar* y){"
        "size_t i=get_global_id(0);y[i]=x[i];}";
  } else if (dynamic_slice) {
    if (in.size() < 3 || in.size() > 5 || type(out[0]) != type(in[0]))
      return {};
    const auto read_i64_initializer = [&](size_t slot,
                                           std::vector<int64_t>& values,
                                           bool required) {
      if (slot >= in.size() || in[slot] == nullptr)
        return !required;
      if (!in[slot].IsConstantInitializer())
        return false;
      Ort::ConstValue tensor{nullptr};
      const auto status = in[slot].GetInitializer(tensor);
      if (!status.IsOK() || tensor == nullptr) return false;
      const auto info = tensor.GetTensorTypeAndShapeInfo();
      if (info.GetElementType() != i64 || info.GetShape().size() > 1)
        return false;
      const auto count = info.GetElementCount();
      const auto* data = tensor.GetTensorData<int64_t>();
      if (count) values.assign(data, data + count);
      return true;
    };
    std::vector<int64_t> starts, ends, axes, steps;
    if (!read_i64_initializer(1, starts, true) ||
        !read_i64_initializer(2, ends, true) ||
        (in.size() > 3 && in[3] != nullptr &&
         !read_i64_initializer(3, axes, false)) ||
        (in.size() > 4 && in[4] != nullptr &&
         !read_i64_initializer(4, steps, false)) ||
        starts.size() != ends.size())
      return {};
    if (axes.empty()) {
      axes.resize(starts.size());
      for (size_t i = 0; i < axes.size(); ++i)
        axes[i] = static_cast<int64_t>(i);
    }
    if (steps.empty()) steps.assign(starts.size(), 1);
    if (axes.size() != starts.size() || steps.size() != starts.size())
      return {};
    for (auto step : steps)
      if (step <= 0) return {};
    plan.dynamic_slice = true;
    plan.slice_starts = std::move(starts);
    plan.slice_ends = std::move(ends);
    plan.slice_axes = std::move(axes);
    plan.slice_steps = std::move(steps);
    plan.slots = {0};
    plan.global = 0;
    plan.source =
        "__kernel void apply(__global const uchar* x,__global uchar* y){"
        "size_t i=get_global_id(0);y[i]=x[i];}";
  } else if (op == "OneHot") {
    if (in.size() != 3 || type(in[0]) != i64 || type(in[1]) != i64 ||
        !in[1].IsConstantInitializer() || !in[2] ||
        shape(in[2]) != Shape{2} || type(out[0]) != type(in[2]))
      return {};
    Ort::ConstValue depth_value{nullptr};
    const auto depth_status = in[1].GetInitializer(depth_value);
    if (!depth_status.IsOK() || depth_value == nullptr ||
        depth_value.GetTensorTypeAndShapeInfo().GetElementCount() != 1)
      return {};
    const auto depth = depth_value.GetTensorData<int64_t>()[0];
    const auto rank = x.size() + 1;
    auto axis = integer("axis", -1);
    if (axis < 0) axis += static_cast<int64_t>(rank);
    if (axis < 0 || axis >= static_cast<int64_t>(rank) || depth <= 0)
      return {};
    plan.dynamic_onehot = true;
    plan.onehot_depth = depth;
    plan.onehot_axis = static_cast<int>(axis);
    plan.slots = {0, 2};
    plan.global = 0;
    plan.source =
        "__kernel void apply(__global const long* idx,"
        "__global const uchar* values,__global uchar* y){"
        "size_t i=get_global_id(0);y[i]=values[i];}";
  } else if (op == "Cast") {
    const auto source_type = type(in[0]);
    const auto target_type = type(out[0]);
    const bool supported_cast =
        (source_type == i64 &&
         (target_type == fp || target_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL)) ||
        (source_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL &&
         target_type == i64) ||
        (source_type == fp &&
         (target_type == i64 || target_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8)) ||
        (source_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 && target_type == fp);
    if (!supported_cast) return {};
    const auto cl_type = [](ONNXTensorElementDataType t) -> const char* {
      if (t == fp) return "float";
      if (t == i64) return "long";
      return "uchar";
    };
    std::string expression;
    if (target_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL)
      expression = "(uchar)(x[i]!=0)";
    else if (target_type == i64 && source_type == fp)
      expression = "convert_long_sat_rtz(x[i])";
    else if (target_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 &&
             source_type == fp)
      expression = "convert_uchar_sat_rtz(x[i])";
    else
      expression = "(" + std::string(cl_type(target_type)) + ")x[i]";
    plan.dynamic_cast_i64_float = true;
    plan.cast_input_type = source_type;
    plan.cast_output_type = target_type;
    plan.global = 0;
    plan.source = "__kernel void apply(__global const " +
        std::string(cl_type(source_type)) + "* x,__global " +
        cl_type(target_type) + "* y){size_t i=get_global_id(0);y[i]=" +
        expression + ";}";
  } else if (shape_copy) {
    if (type(in[0]) != type(out[0]) ||
        (op == "Unsqueeze" &&
         (in.size() != 2 || in[1] == nullptr ||
          !in[1].IsConstantInitializer())) ||
        (op == "Squeeze" && in.size() > 2))
      return {};
    if (op == "Squeeze" && in.size() == 2 && in[1] != nullptr &&
        !in[1].IsConstantInitializer())
      return {};
    if (op == "Unsqueeze" || (in.size() == 2 && in[1] != nullptr)) {
      Ort::ConstValue axes_value{nullptr};
      const auto axes_status = in[1].GetInitializer(axes_value);
      if (!axes_status.IsOK() || axes_value == nullptr) return {};
      const auto axes_info = axes_value.GetTensorTypeAndShapeInfo();
      if (axes_info.GetElementType() != i64 || axes_info.GetShape().size() != 1)
        return {};
      const auto* axes_data = axes_value.GetTensorData<int64_t>();
      const auto axes_count = axes_info.GetElementCount();
      if (axes_count != 0)
        plan.copy_axes.assign(axes_data, axes_data + axes_count);
      plan.copy_axes_present = true;
    }
    plan.dynamic_shape_copy = true;
    plan.copy_unsqueeze = op == "Unsqueeze";
    plan.global = 0;
    plan.source =
        "__kernel void apply(__global const uchar* x,__global uchar* y){"
        "size_t i=get_global_id(0);y[i]=x[i];}";
  } else if (float_unary) {
    if (type(in[0]) != fp || type(out[0]) != fp) return {};
    plan.dynamic_float_unary = true;
    plan.unary_kind = op == "Relu" ? 0 : op == "Tanh" ? 1 :
                      op == "Sigmoid" ? 2 : 3;
    plan.global = 0;
    const char* expression = plan.unary_kind == 0
        ? "y[i]=fmax(0.f,x[i]);"
        : plan.unary_kind == 1 ? "y[i]=tanh(x[i]);"
        : plan.unary_kind == 2 ? "y[i]=1.f/(1.f+exp(-x[i]));"
                               : "y[i]=sqrt(x[i]);";
    plan.source =
        "__kernel void apply(__global const float* x,__global float* y){"
        "size_t i=get_global_id(0);" + std::string(expression) + "}";
  } else if (bool_unary) {
    if (type(in[0]) != ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL ||
        type(out[0]) != ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL)
      return {};
    plan.dynamic_bool_unary = true;
    plan.global = 0;
    plan.source =
        "__kernel void apply(__global const uchar* x,__global uchar* y){"
        "size_t i=get_global_id(0);y[i]=!x[i];}";
  } else if (float_binary) {
    if (in.size() != 2 || in[1] == nullptr || type(in[0]) != type(in[1]) ||
        type(out[0]) != type(in[0]) ||
        (type(in[0]) != fp && type(in[0]) != i64) ||
        (type(in[0]) == i64 && op == "Div"))
      return {};
    plan.dynamic_float_binary = type(in[0]) == fp;
    plan.dynamic_integral_binary = type(in[0]) == i64;
    plan.binary_kind = op == "Add" ? 0 : op == "Sub" ? 1 : op == "Mul" ? 2 : 3;
    plan.slots = {0, 1};
    plan.global = 0;
    plan.source = type(in[0]) == fp
        ? "__kernel void apply(__global const float* x,__global const float* z,"
          "__global float* y){size_t i=get_global_id(0);y[i]=x[i]+z[i];}"
        : "__kernel void apply(__global const long* x,__global const long* z,"
          "__global long* y){size_t i=get_global_id(0);y[i]=x[i]+z[i];}";
  } else if (maxmin_binary) {
    if (in.size() != 2 || !in[1] || type(in[0]) != type(in[1]) ||
        (type(in[0]) != fp && type(in[0]) != i64) ||
        type(out[0]) != type(in[0]))
      return {};
    plan.dynamic_float_binary = type(in[0]) == fp;
    plan.dynamic_integral_binary = type(in[0]) == i64;
    plan.binary_kind = op == "Max" ? 4 : 5;
    plan.slots = {0, 1};
    plan.global = 0;
    plan.source = type(in[0]) == fp
        ? "__kernel void apply(__global const float* x,__global const float* z,"
          "__global float* y){size_t i=get_global_id(0);y[i]=fmax(x[i],z[i]);}"
        : "__kernel void apply(__global const long* x,__global const long* z,"
          "__global long* y){size_t i=get_global_id(0);y[i]=max(x[i],z[i]);}";
  } else if (bool_binary) {
    if (in.size() != 2 || in[1] == nullptr ||
        type(in[0]) != ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL ||
        type(in[1]) != ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL ||
        type(out[0]) != ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL)
      return {};
    plan.dynamic_bool_binary = true;
    plan.binary_kind = op == "And" ? 0 : 1;
    plan.slots = {0, 1};
    plan.global = 0;
    plan.source =
        "__kernel void apply(__global const uchar* x,__global const uchar* z,"
        "__global uchar* y){size_t i=get_global_id(0);y[i]=x[i]&&z[i];}";
  } else if (dynamic_compare) {
    if (in.size() != 2 || !in[1] || type(in[0]) != type(in[1]) ||
        (type(in[0]) != fp && type(in[0]) != i64) ||
        type(out[0]) != ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL)
      return {};
    plan.dynamic_compare = true;
    plan.compare_i64 = type(in[0]) == i64;
    plan.binary_kind = op == "Equal" ? 0 : op == "Greater" ? 1 :
                       op == "GreaterOrEqual" ? 2 : 3;
    plan.slots = {0, 1};
    plan.global = 0;
    plan.source =
        "__kernel void apply(__global const float* x,__global const float* z,"
        "__global uchar* y){size_t i=get_global_id(0);y[i]=(uchar)(x[i]>z[i]);}";
  } else if (shape_concat) {
    if (in.empty()) return {};
    if (in.size() == 1) {
      if (type(in[0]) != type(out[0]) || shape(in[0]) != plan.shape)
        return {};
      plan.dynamic_single_concat = true;
      plan.slots = {0};
      plan.global = 0;
      plan.source =
          "__kernel void apply(__global const uchar* x,__global uchar* y){"
          "size_t i=get_global_id(0);y[i]=x[i];}";
      return plan;
    }
    const auto rank = shape(in[0]).size();
    if (rank == 0 || type(out[0]) != type(in[0])) return {};
    auto axis = integer("axis", 0);
    if (axis < 0) axis += static_cast<int64_t>(rank);
    if (axis < 0 || axis >= static_cast<int64_t>(rank)) return {};
    plan.slots.clear();
    for (size_t i = 0; i < in.size(); ++i) {
      if (in[i] == nullptr || type(in[i]) != type(in[0]) ||
          shape(in[i]).size() != rank)
        return {};
      plan.slots.push_back(i);
    }
    plan.dynamic_shape_concat = true;
    plan.concat_axis = static_cast<int>(axis);
    plan.global = 0;
    plan.source =
        "__kernel void apply(__global const uchar* x,__global const uchar* z,"
        "__global uchar* y){size_t i=get_global_id(0);y[i]=x[i]+z[i];}";
  } else if (shape_transpose) {
    const auto rank = x.size();
    if (rank == 0 || rank > 8 || type(in[0]) != type(out[0])) return {};
    std::vector<int64_t> permutation;
    bool has_permutation = false;
    for (const auto& attr : n.GetAttributes()) {
      if (attr.GetName() == "perm") {
        Ort::ThrowOnError(attr.GetValueArray(permutation));
        has_permutation = true;
        break;
      }
    }
    if (!has_permutation) {
      permutation.resize(rank);
      for (size_t i = 0; i < rank; ++i)
        permutation[i] = static_cast<int64_t>(rank - i - 1);
    }
    if (permutation.size() != rank) return {};
    std::vector<bool> seen(rank, false);
    for (const auto axis : permutation) {
      if (axis < 0 || axis >= static_cast<int64_t>(rank) ||
          seen[static_cast<size_t>(axis)])
        return {};
      seen[static_cast<size_t>(axis)] = true;
    }
    plan.dynamic_shape_transpose = true;
    plan.copy_axes = std::move(permutation);
    plan.global = 0;
    plan.source =
        "__kernel void apply(__global const uchar* x,__global uchar* y){"
        "size_t i=get_global_id(0);y[i]=x[i];}";
  } else if (dynamic_argmax) {
    if (type(in[0]) != fp || type(out[0]) != i64 ||
        integer("select_last_index", 0) != 0)
      return {};
    plan.dynamic_argmax = true;
    plan.argmax_axis = static_cast<int>(integer("axis", 0));
    plan.argmax_keepdims = integer("keepdims", 1) != 0;
    plan.global = 0;
    plan.source =
        "__kernel void apply(__global const float* x,__global long* y){"
        "size_t i=get_global_id(0);y[i]=0;}";
  } else if (dynamic_softmax) {
    if (type(in[0]) != fp || type(out[0]) != fp) return {};
    plan.dynamic_softmax = true;
    plan.softmax_axis = static_cast<int>(integer("axis", -1));
    plan.global = 0;
    plan.source =
        "__kernel void apply(__global const float* x,__global float* y){"
        "size_t i=get_global_id(0);y[i]=x[i];}";
  } else if (dynamic_gather) {
    if (in.size() != 2 || in[1] == nullptr ||
        type(in[1]) != i64 || type(in[0]) != type(out[0]))
      return {};
    plan.dynamic_gather = true;
    plan.gather_axis = static_cast<int>(integer("axis", 0));
    plan.slots = {0, 1};
    plan.global = 0;
    plan.source =
        "__kernel void apply(__global const uchar* x,"
        "__global const long* idx,__global uchar* y){"
        "size_t i=get_global_id(0);y[i]=x[i];}";
  } else if (dynamic_where) {
    if (in.size() != 3 || in[1] == nullptr || in[2] == nullptr ||
        type(in[0]) != ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL ||
        type(in[1]) != type(in[2]) || type(out[0]) != type(in[1]))
      return {};
    plan.dynamic_where = true;
    plan.slots = {0, 1, 2};
    plan.global = 0;
    plan.source =
        "__kernel void apply(__global const uchar* c,"
        "__global const uchar* x,__global const uchar* z,"
        "__global uchar* y){size_t i=get_global_id(0);y[i]=c[i]?x[i]:z[i];}";
  } else if (op == "ArgMax") {
    if (type(in[0])!=fp || x.size()!=2 || x[1]<=0 || integer("axis",0)!=1 ||
        integer("select_last_index",0)!=0 || plan.global!=size_t(x[0])) return {};
    result = "long";
    body << "uint N=" << x[1] << ",best=0;for(uint j=1;j<N;++j)"
            "if(x[i*N+j]>x[i*N+best])best=j;y[i]=best;";
  } else if (type(in[0])!=fp || type(out[0])!=fp) return {};
  else if (op=="Relu") body << "y[i]=fmax(0.0f,x[i]);";
  else if (op=="Tanh") body << "y[i]=tanh(x[i]);";
  else if (op=="GlobalAveragePool") {
    if (x.size()!=4 || plan.shape!=Shape{x[0],x[1],1,1}) return {};
    body << "uint N=" << x[2]*x[3] << ";float4 a=0.f;uint j=0;"
            "for(;j+4<=N;j+=4)a+=vload4(0,x+i*N+j);"
            "float s=(a.x+a.z)+(a.y+a.w);for(;j<N;++j)s+=x[i*N+j];y[i]=quotient(s,(float)N);";
  } else if (op=="Gemm" || op=="MatMul") {
    const bool bias = op=="Gemm";
    if (in.size()!=(bias?3u:2u) || type(in[1])!=fp || integer("transA",0) ||
        attribute(n,"alpha",1.f)!=1.f || attribute(n,"beta",1.f)!=1.f) return {};
    const auto w = shape(in[1]);
    const auto matrix = [](const Shape& s) { return s.size()==2 || (s.size()==3 && s[0]==1); };
    if (!matrix(x) || !matrix(w) || !matrix(plan.shape) ||
        in[0].GetName()==in[1].GetName()) return {};
    const auto N = plan.shape.back(), K = x.back();
    const bool trans = integer("transB",0)!=0;
    if (w.back()!=(trans?K:N) || w[w.size()-2]!=(trans?N:K) ||
        K>INT32_MAX/N || plan.shape[plan.shape.size()-2]!=x[x.size()-2]) return {};
    if (bias && (in[2]==nullptr || shape(in[2])!=Shape{N} || type(in[2])!=fp)) return {};
    auto gemm_plan = make_gemm_op(
        trans, static_cast<std::size_t>(plan.shape[plan.shape.size() - 2]),
        static_cast<std::size_t>(N), static_cast<std::size_t>(K), bias);
    if (gemm_plan.source.empty()) return {};
    plan.source = std::move(gemm_plan.source);
    plan.slots = std::move(gemm_plan.slots);
  } else if (op=="GridSample") {
    if (x!=Shape{1,1,32,100} || in.size()!=2 || type(in[1])!=fp || shape(in[1])!=Shape{1,32,100,2} ||
        text("padding_mode")!="border" || text("mode")!="bilinear" || integer("align_corners",0)!=1) return {};
    auto gridsample = make_gridsample_op(1);
    plan.source = std::move(gridsample.source);
    plan.slots = std::move(gridsample.slots);
  } else if (op=="LSTM") {
    // ONNX IOFC order, one synchronized workgroup per direction.
    if (x.size()!=3 || x[0]!=26 || x[1]!=1 || (x[2]!=512 && x[2]!=256) ||
        text("direction")!="bidirectional" || integer("hidden_size",0)!=256 ||
        integer("layout",0) || integer("input_forget",0) || in.size()<6 || in.size()>7 ||
        in[3]==nullptr || shape(in[1])!=Shape{2,1024,x[2]} || shape(in[2])!=Shape{2,1024,256} ||
        shape(in[3])!=Shape{2,2048} || plan.shape!=Shape{26,2,1,256}) return {};
    for (auto& a : n.GetAttributes())
      if (a.GetName()=="clip" || a.GetName()=="activations") return {};
    for (size_t j=1;j<out.size();++j)
      if (out[j]!=nullptr && !out[j].GetConsumers().empty()) return {};
    size_t h=in.size()-2;
    if (h==5 && in[4]!=nullptr && !in[4].GetName().empty()) return {};
    if (in[h]==nullptr || in[h+1]==nullptr || shape(in[h])!=Shape{2,1,256} ||
        shape(in[h+1])!=Shape{2,1,256}) return {};
    auto lstm = make_lstm_op(1, static_cast<std::size_t>(x[2]));
    if (lstm.source.empty()) return {};
    plan.source = std::move(lstm.source);
    plan.prepare = std::move(lstm.prepare);
    plan.workspace_vectors = lstm.workspace_vectors;
    plan.global = lstm.global;
    plan.local = lstm.local;
    plan.slots={0,1,2,3,h,h+1};
  } else return {};
  if (plan.source.empty())
    plan.source="#pragma OPENCL FP_CONTRACT OFF\n__kernel void apply("+args+"__global "+result+
        "* y){uint i=get_global_id(0);"+body.str()+"}";
  if (op=="QuantizeLinear" || op=="GlobalAveragePool") {
    // Correct reciprocal rounding on devices without correctly-rounded divide.
    plan.source=R"(
      inline float quotient(float x,float d){
        float inv=1.f/d,q=x*inv;
        if(!isfinite(q))return x/d;
        q=fma(fma(-q,d,x),inv,q);
        return fma(fma(-q,d,x),inv,q);
      }
    )"+plan.source;
  }
  return plan;
}

// Consecutive single-consumer elementwise nodes compile to one kernel.
inline bool chainable_op(const std::string& op) {
  static const std::unordered_set<std::string> ops{
      "Add","Sub","Mul","Div","Tanh","Sigmoid","Relu","Sqrt"};
  return ops.count(op) != 0;
}

inline std::string chain_expression(const std::string& op,
                                    const std::vector<std::string>& in) {
  if (op=="Add") return "("+in[0]+"+"+in[1]+")";
  if (op=="Sub") return "("+in[0]+"-"+in[1]+")";
  if (op=="Mul") return "("+in[0]+"*"+in[1]+")";
  if (op=="Div") return "("+in[0]+"/"+in[1]+")";
  if (op=="Tanh") return "tanh("+in[0]+")";
  if (op=="Sigmoid") return "(1.f/(1.f+exp(-"+in[0]+")))";
  if (op=="Relu") return "fmax("+in[0]+",0.f)";
  if (op=="Sqrt") return "sqrt("+in[0]+")";
  return {};
}

// `slots` maps each partition input name to its kernel argument index.
inline ResidentOp make_chain_op(
    const std::vector<Ort::ConstNode>& nodes,
    const std::unordered_map<std::string, std::size_t>& slots) {
  ResidentOp plan;
  if (nodes.size() < 2 || nodes.size() > 4) return {};
  const auto shape = [](const Ort::ConstValueInfo& v) {
    return v.TypeInfo().GetTensorTypeAndShapeInfo().GetShape();
  };
  const auto type = [](const Ort::ConstValueInfo& v) {
    return v.TypeInfo().GetTensorTypeAndShapeInfo().GetElementType();
  };
  constexpr auto fp = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  plan.shape = shape(nodes[0].GetOutputs()[0]);
  plan.global = 1;
  for (auto d : plan.shape) {
    if (d <= 0 || plan.global > size_t(INT32_MAX / d)) return {};
    plan.global *= static_cast<size_t>(d);
  }
  std::unordered_map<std::string, std::string> values;
  std::ostringstream body;
  std::vector<const Ort::ConstNode*> pending;
  for (const auto& node : nodes) pending.push_back(&node);
  std::string last_output;
  while (!pending.empty()) {
    bool progress = false;
    for (size_t index = 0; index < pending.size() && !progress; ++index) {
      const auto& node = *pending[index];
      bool ready = true;
      for (const auto& input : node.GetInputs()) {
        if (!input) { ready = false; break; }
        if (values.count(input.GetName())) continue;
        const auto found = slots.find(input.GetName());
        if (found == slots.end() || shape(input) != plan.shape ||
            type(input) != fp) {
          ready = false;
          break;
        }
        values[input.GetName()] = "i" + std::to_string(found->second);
      }
      if (!ready) continue;
      std::vector<std::string> in;
      for (const auto& input : node.GetInputs())
        in.push_back(values[input.GetName()]);
      const auto outputs = node.GetOutputs();
      if (outputs.empty() || !outputs[0] ||
          shape(outputs[0]) != plan.shape)
        return {};
      const std::string expression =
          chain_expression(node.GetOperatorType(), in);
      if (expression.empty()) return {};
      const std::string name = "n" + std::to_string(values.size());
      body << "float " << name << "=" << expression << ";";
      last_output = outputs[0].GetName();
      values[last_output] = name;
      pending.erase(pending.begin() + index);
      progress = true;
    }
    if (!progress) return {};
  }
  std::string args;
  for (std::size_t slot = 0; slot < slots.size(); ++slot)
    args += "__global const float* i" + std::to_string(slot) + ",";
  plan.source = "__kernel void apply(" + args + "__global float* y){" +
                "uint i=get_global_id(0);" + body.str() + "y[i]=" +
                values[last_output] + ";}";
  plan.slots.resize(slots.size());
  for (std::size_t slot = 0; slot < slots.size(); ++slot)
    plan.slots[slot] = slot;
  return plan;
}
} // namespace opencl_ep
