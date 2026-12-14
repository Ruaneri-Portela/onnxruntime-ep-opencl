#include "opencl_ep/opencl_runtime.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void check(cl_int status, const char* operation) {
  if (status != CL_SUCCESS) {
    throw std::runtime_error(std::string(operation) + " failed: " +
                             std::to_string(status));
  }
}

struct Resources {
  cl_context context{};
  cl_command_queue queue{};
  cl_program program{};
  cl_kernel add{};
  cl_kernel silu{};
  cl_mem a{}, b{}, intermediate{}, result{};
  ~Resources() {
    if (result) clReleaseMemObject(result);
    if (intermediate) clReleaseMemObject(intermediate);
    if (b) clReleaseMemObject(b);
    if (a) clReleaseMemObject(a);
    if (silu) clReleaseKernel(silu);
    if (add) clReleaseKernel(add);
    if (program) clReleaseProgram(program);
    if (queue) clReleaseCommandQueue(queue);
    if (context) clReleaseContext(context);
  }
};

void run(const opencl_ep::DeviceInfo& device) {
  constexpr size_t count = 65536;
  constexpr size_t bytes = count * sizeof(float);
  std::vector<float> a(count), b(count), actual(count);
  for (size_t i = 0; i < count; ++i) {
    a[i] = static_cast<float>(static_cast<int>(i % 101) - 50) / 10.0f;
    b[i] = static_cast<float>(static_cast<int>(i % 37) - 18) / 10.0f;
  }
  Resources r;
  cl_int error = CL_SUCCESS;
  r.context = clCreateContext(nullptr, 1, &device.device, nullptr, nullptr, &error);
  check(error, "clCreateContext");
  r.queue = clCreateCommandQueue(r.context, device.device, 0, &error);
  check(error, "clCreateCommandQueue");
  const char* source =
      "__kernel void add(__global const float* a,__global const float* b,"
      "__global float* t){size_t i=get_global_id(0);t[i]=a[i]+b[i];}"
      "__kernel void silu(__global const float* t,__global float* y){"
      "size_t i=get_global_id(0);float v=t[i];y[i]=v/(1.0f+exp(-v));}";
  r.program = clCreateProgramWithSource(r.context, 1, &source, nullptr, &error);
  check(error, "clCreateProgramWithSource");
  error = clBuildProgram(r.program, 1, &device.device, nullptr, nullptr, nullptr);
  if (error != CL_SUCCESS) {
    size_t length = 0;
    clGetProgramBuildInfo(r.program, device.device, CL_PROGRAM_BUILD_LOG, 0,
                          nullptr, &length);
    std::string log(length, '\0');
    if (length) clGetProgramBuildInfo(r.program, device.device,
                                      CL_PROGRAM_BUILD_LOG, length,
                                      log.data(), nullptr);
    throw std::runtime_error("OpenCL build failed: " + log);
  }
  r.add = clCreateKernel(r.program, "add", &error);
  check(error, "clCreateKernel(add)");
  r.silu = clCreateKernel(r.program, "silu", &error);
  check(error, "clCreateKernel(silu)");
  r.a = clCreateBuffer(r.context, CL_MEM_READ_WRITE, bytes, nullptr, &error);
  check(error, "clCreateBuffer(a)");
  r.b = clCreateBuffer(r.context, CL_MEM_READ_WRITE, bytes, nullptr, &error);
  check(error, "clCreateBuffer(b)");
  r.intermediate = clCreateBuffer(r.context, CL_MEM_READ_WRITE, bytes, nullptr, &error);
  check(error, "clCreateBuffer(intermediate)");
  r.result = clCreateBuffer(r.context, CL_MEM_READ_WRITE, bytes, nullptr, &error);
  check(error, "clCreateBuffer(result)");
  check(clSetKernelArg(r.add, 0, sizeof(r.a), &r.a), "add arg 0");
  check(clSetKernelArg(r.add, 1, sizeof(r.b), &r.b), "add arg 1");
  check(clSetKernelArg(r.add, 2, sizeof(r.intermediate), &r.intermediate), "add arg 2");
  check(clSetKernelArg(r.silu, 0, sizeof(r.intermediate), &r.intermediate), "silu arg 0");
  check(clSetKernelArg(r.silu, 1, sizeof(r.result), &r.result), "silu arg 1");
  check(clEnqueueWriteBuffer(r.queue, r.a, CL_TRUE, 0, bytes, a.data(),
                             0, nullptr, nullptr), "upload a");
  check(clEnqueueWriteBuffer(r.queue, r.b, CL_TRUE, 0, bytes, b.data(),
                             0, nullptr, nullptr), "upload b");
  check(clEnqueueNDRangeKernel(r.queue, r.add, 1, nullptr, &count, nullptr,
                               0, nullptr, nullptr), "enqueue add");
  check(clEnqueueNDRangeKernel(r.queue, r.silu, 1, nullptr, &count, nullptr,
                               0, nullptr, nullptr), "enqueue silu");
  check(clEnqueueReadBuffer(r.queue, r.result, CL_TRUE, 0, bytes, actual.data(),
                            0, nullptr, nullptr), "download result");
  float max_error = 0.0f;
  for (size_t i = 0; i < count; ++i) {
    const float v = a[i] + b[i];
    const float expected = v / (1.0f + std::exp(-v));
    if (!std::isfinite(actual[i])) throw std::runtime_error("non-finite output");
    max_error = std::max(max_error, std::abs(actual[i] - expected));
    if (std::abs(actual[i] - expected) > 1e-5f)
      throw std::runtime_error("resident chain output mismatch");
  }
  std::cout << "PASS resident OpenCL chain vendor_id=0x" << std::hex
            << device.vendor_id << std::dec << " device=\"" << device.device_name
            << "\" elements=" << count
            << " uploads=2 kernels=2 downloads=1 max_abs_error=" << max_error
            << '\n';
}
}  // namespace

int main() {
  try {
    bool intel = false, nvidia = false;
    for (const auto& device : opencl_ep::enumerate_devices()) {
      if ((device.type & CL_DEVICE_TYPE_GPU) == 0) continue;
      if (device.vendor_id == 0x8086 && !intel) {
        run(device);
        intel = true;
      } else if (device.vendor_id == 0x10de && !nvidia) {
        run(device);
        nvidia = true;
      }
    }
    if (!intel || !nvidia) throw std::runtime_error("both GPUs are required");
  } catch (const std::exception& ex) {
    std::cerr << "resident chain smoke failed: " << ex.what() << '\n';
    return 1;
  }
}
