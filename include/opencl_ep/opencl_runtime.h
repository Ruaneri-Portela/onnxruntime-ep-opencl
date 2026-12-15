#pragma once

#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 120
#endif
#if defined(__APPLE__) && __has_include(<OpenCL/cl.h>)
#include <OpenCL/cl.h>
#else
#include <CL/cl.h>
#endif

#include <cstddef>
#include <cstdint>

#include <string>
#include <vector>

namespace opencl_ep {

struct DeviceInfo {
  cl_platform_id platform{};
  cl_device_id device{};
  std::string platform_name;
  std::string device_name;
  std::string vendor_name;
  cl_uint vendor_id{};
  cl_device_type type{};
  cl_uint compute_units{};
  std::string device_version;
  std::string opencl_c_version;
  bool resident{};
  bool blocked_sums{};
  bool quantized{};
};

struct ConvProfileStats {
  uint64_t calls{};
  uint64_t pointwise_calls{};
  uint64_t upload_device_ns{};
  uint64_t kernel_device_ns{};
  uint64_t download_device_ns{};
  uint64_t upload_host_blocking_ns{};
  uint64_t download_host_blocking_ns{};
};

struct DeviceProfileStats {
  uint64_t write_calls{};
  uint64_t kernel_calls{};
  uint64_t read_calls{};
  uint64_t upload_device_ns{};
  uint64_t kernel_device_ns{};
  uint64_t download_device_ns{};
  uint64_t upload_host_ns{};
  uint64_t kernel_submit_host_ns{};
  uint64_t download_host_ns{};
  // Host-side driver work outside the enqueue: program lookup/build and
  // clCreateKernel.
  uint64_t program_host_ns{};
  uint64_t kernel_create_host_ns{};
};

enum class ElementwiseOp : uint32_t {
  Add,
  Sub,
  Mul,
  Div,
  Sigmoid,
  Concat,
  MaxPool,
  Silu,
  AveragePool,
  Conv,
  ConvSilu,
  Split,
  Resize,
  Softmax,
  Reshape,
  Transpose,
  Unsqueeze,
  AddSilu
};

std::vector<DeviceInfo> enumerate_devices();
void dispatch_resident(const DeviceInfo&, const std::string& source,
                       const std::vector<cl_mem>& buffers, size_t global, size_t local);
// Experimental device allocations belong to the cached context of one device.
// Transfers are synchronous. The caller owns each returned cl_mem reference.
cl_mem allocate_resident_buffer(const DeviceInfo& device, std::size_t bytes);
void write_resident_buffer(const DeviceInfo& device, cl_mem buffer,
                           const void* source, std::size_t bytes);
void read_resident_buffer(const DeviceInfo& device, cl_mem buffer,
                          void* destination, std::size_t bytes);
void execute_resident_add(const DeviceInfo& device, cl_mem lhs, cl_mem rhs,
                          cl_mem output, std::size_t element_count);
void execute_resident_elementwise(const DeviceInfo& device, ElementwiseOp op,
                                  cl_mem lhs, cl_mem rhs, cl_mem output,
                                  std::size_t element_count);
// True when buffer is a live allocation owned by this device's cached runtime.
bool is_resident_buffer(const DeviceInfo& device, cl_mem buffer);
// Debug-only: labels host reads with the partition currently executing so
// OPENCL_EP_TRACE_READS can attribute GPU-to-CPU copies.
inline thread_local const char* host_read_origin = "other";

class HostReadOrigin {
 public:
  explicit HostReadOrigin(const char* origin) : previous_(host_read_origin) {
    if (origin != nullptr) host_read_origin = origin;
  }
  ~HostReadOrigin() { host_read_origin = previous_; }
  HostReadOrigin(const HostReadOrigin&) = delete;
  HostReadOrigin& operator=(const HostReadOrigin&) = delete;

 private:
  const char* previous_;
};

void release_resident_buffer(cl_mem buffer) noexcept;
ConvProfileStats get_conv_profile_stats(uint32_t vendor_id);
DeviceProfileStats get_device_profile_stats(uint32_t vendor_id);
double run_add_probe(const DeviceInfo& device, std::size_t element_count,
                     std::size_t iterations);
void execute_add(const DeviceInfo& device, const float* lhs, const float* rhs,
                 float* output, std::size_t element_count);
void execute_elementwise(const DeviceInfo& device, ElementwiseOp op,
                         const float* lhs, const float* rhs, float* output,
                         const std::vector<std::size_t>& lhs_shape,
                         const std::vector<std::size_t>& rhs_shape,
                         const std::vector<std::size_t>& output_shape);
void execute_silu(const DeviceInfo& device, const float* input, float* output,
                  std::size_t element_count);
void execute_concat(const DeviceInfo& device,
                    const std::vector<const float*>& inputs,
                    const std::vector<std::size_t>& axis_lengths,
                    std::size_t outer_size, std::size_t inner_size,
                    float* output, std::size_t output_count);
void execute_split(const DeviceInfo& device, const float* input,
                   const std::vector<float*>& outputs,
                   const std::vector<std::vector<std::size_t>>& output_shapes,
                   const std::vector<std::size_t>& input_shape,
                   std::size_t axis);
void execute_pool2d(const DeviceInfo& device, const float* input, float* output,
                    std::size_t batches, std::size_t channels,
                    std::size_t input_height, std::size_t input_width,
                    std::size_t output_height, std::size_t output_width,
                    std::size_t kernel_height, std::size_t kernel_width,
                    std::size_t stride_height, std::size_t stride_width,
                     std::size_t pad_top, std::size_t pad_left, bool average,
                     bool count_include_pad);
void execute_resize_nearest_2d(const DeviceInfo& device, const float* input,
                               float* output, std::size_t batches,
                               std::size_t channels, std::size_t input_height,
                               std::size_t input_width,
                               std::size_t output_height,
                               std::size_t output_width, float scale_height,
                               float scale_width);
void execute_softmax(const DeviceInfo& device, const float* input,
                     float* output, const std::vector<std::size_t>& shape,
                     std::size_t axis);
void execute_copy(const DeviceInfo& device, const float* input, float* output,
                  std::size_t element_count);
void execute_transpose(const DeviceInfo& device, const float* input,
                       float* output,
                       const std::vector<std::size_t>& input_shape,
                       const std::vector<std::size_t>& permutation);
void execute_resident_transpose(const DeviceInfo& device, cl_mem input,
                                cl_mem output,
                                const std::vector<std::size_t>& input_shape,
                                const std::vector<std::size_t>& permutation);
void execute_conv2d(const DeviceInfo& device, const float* input,
                    const float* weights, const float* bias, float* output,
                    std::size_t batches, std::size_t input_channels,
                    std::size_t input_height, std::size_t input_width,
                    std::size_t output_channels, std::size_t output_height,
                    std::size_t output_width, std::size_t kernel_height,
                    std::size_t kernel_width, std::size_t stride_height,
                    std::size_t stride_width, std::size_t pad_top,
                    std::size_t pad_left, std::size_t dilation_height,
                    std::size_t dilation_width, std::size_t groups,
                    bool apply_silu = false);

}  // namespace opencl_ep
