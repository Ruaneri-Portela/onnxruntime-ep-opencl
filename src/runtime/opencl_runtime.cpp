#include "opencl_ep/opencl_runtime.h"
#include "kernel_sources.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <initializer_list>
#include <stdexcept>
#include <limits>
#include <functional>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__APPLE__) || defined(__linux__)
#include <execinfo.h>
#endif

namespace opencl_ep {
namespace {

std::string platform_string(cl_platform_id platform, cl_platform_info key) {
  std::size_t size = 0;
  if (clGetPlatformInfo(platform, key, 0, nullptr, &size) != CL_SUCCESS ||
      size == 0) {
    return {};
  }
  std::string value(size, '\0');
  if (clGetPlatformInfo(platform, key, size, value.data(), nullptr) !=
      CL_SUCCESS) {
    return {};
  }
  if (!value.empty() && value.back() == '\0') {
    value.pop_back();
  }
  return value;
}

std::string device_string(cl_device_id device, cl_device_info key) {
  std::size_t size = 0;
  if (clGetDeviceInfo(device, key, 0, nullptr, &size) != CL_SUCCESS ||
      size == 0) {
    return {};
  }
  std::string value(size, '\0');
  if (clGetDeviceInfo(device, key, size, value.data(), nullptr) != CL_SUCCESS) {
    return {};
  }
  if (!value.empty() && value.back() == '\0') {
    value.pop_back();
  }
  return value;
}

template <typename T>
T device_value(cl_device_id device, cl_device_info key) {
  T value{};
  if (clGetDeviceInfo(device, key, sizeof(value), &value, nullptr) !=
      CL_SUCCESS) {
    return {};
  }
  return value;
}

uint64_t event_duration_ns(cl_event event) {
  cl_ulong start = 0;
  cl_ulong end = 0;
  if (event == nullptr ||
      clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_START, sizeof(start),
                              &start, nullptr) != CL_SUCCESS ||
      clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_END, sizeof(end),
                              &end, nullptr) != CL_SUCCESS ||
      end < start) {
    return 0;
  }
  return static_cast<uint64_t>(end - start);
}

struct WinogradWeight {
  cl_mem buffer{};
  std::size_t bytes{};
};

struct CachedDeviceRuntime {
  cl_context context{};
  cl_command_queue queue{};
  cl_uint vendor_id{};
  ConvProfileStats conv_profile{};
  DeviceProfileStats profile{};
  std::vector<std::pair<cl_event, uint64_t>> pending_kernel_events;
  std::vector<cl_event> pending_upload_events;
  bool async_uploads{};
  bool profiling_enabled{};
  bool kernel_cache_enabled{};
  bool host_pinned_buffers{};
  std::unordered_map<std::string, cl_kernel> kernels;
  std::unordered_map<std::string, cl_program> programs;
  std::unordered_map<std::size_t, std::vector<cl_mem>> free_buffers;
  std::unordered_map<std::string, cl_mem> constant_buffers;
  // F(2x2,3x3) transforms of immutable weights, evicted with their source.
  std::unordered_map<cl_mem, std::unordered_map<std::string, WinogradWeight>>
      winograd_weights;
  std::size_t pooled_bytes{};
  std::size_t constant_bytes{};

  cl_ulong max_allocation{};
  cl_device_id device_id{};
  std::size_t pool_limit = 256U * 1024U * 1024U;

  explicit CachedDeviceRuntime(cl_device_id device)
      : max_allocation(device_value<cl_ulong>(device, CL_DEVICE_MAX_MEM_ALLOC_SIZE)),
        device_id(device) {
    if (!max_allocation) throw std::runtime_error("Cannot determine OpenCL allocation limit");
    if (const char* setting = std::getenv("OPENCL_EP_POOL_MB")) {
      const char* end = setting + std::strlen(setting);
      std::size_t mb{};
      const auto result = std::from_chars(setting, end, mb);
      constexpr std::size_t mib = 1024U * 1024U;
      if (result.ec != std::errc{} || result.ptr != end ||
          mb > std::numeric_limits<std::size_t>::max() / mib)
        throw std::invalid_argument("OPENCL_EP_POOL_MB must be a nonnegative integer in MiB");
      pool_limit = mb * mib;
    }
  }

  ~CachedDeviceRuntime() {
    for (const auto& pending : pending_kernel_events) {
      clReleaseEvent(pending.first);
    }
    for (const auto event : pending_upload_events) clReleaseEvent(event);
    for (const auto& entry : kernels) clReleaseKernel(entry.second);
    for (const auto& entry : free_buffers) {
      for (const auto buffer : entry.second) clReleaseMemObject(buffer);
    }
    for (const auto& entry : constant_buffers) clReleaseMemObject(entry.second);
    for (const auto& source : winograd_weights)
      for (const auto& entry : source.second)
        clReleaseMemObject(entry.second.buffer);
    for (const auto& entry : programs) clReleaseProgram(entry.second);
    if (queue) clReleaseCommandQueue(queue);
    if (context) clReleaseContext(context);
  }

  // Only live allocations from this context may be borrowed by an ORT kernel.
  std::unordered_map<cl_mem, std::size_t> resident_sizes;

  cl_mem tensor_buffer(const DeviceInfo& device, const void* data,
                       std::size_t bytes, cl_int* status) {
    if (!device.resident) return acquire_buffer(bytes, status);
    auto handle = static_cast<cl_mem>(const_cast<void*>(data));
    auto it = resident_sizes.find(handle);
    if (it == resident_sizes.end() || it->second < bytes) {
      *status = CL_INVALID_MEM_OBJECT;
      return nullptr;
    }
    return handle;
  }

  // Resolve ORT's tensor storage without ever treating a host pointer as a
  // cl_mem. Callers stage data when `staged` is true and copy results back only
  // for staged outputs.
  cl_mem tensor_buffer_or_stage(const DeviceInfo& device, const void* data,
                                std::size_t bytes, cl_int* status,
                                bool* staged) {
    if (staged == nullptr) {
      *status = CL_INVALID_VALUE;
      return nullptr;
    }
    *staged = false;
    if (!device.resident) return acquire_buffer(bytes, status);
    const auto handle = static_cast<cl_mem>(const_cast<void*>(data));
    const auto found = resident_sizes.find(handle);
    if (found != resident_sizes.end() && found->second >= bytes) return handle;
    *staged = true;
    return acquire_buffer(bytes, status);
  }

  cl_mem acquire_buffer(std::size_t bytes, cl_int* status) {
    if (!bytes || bytes > max_allocation) {
      *status = CL_INVALID_BUFFER_SIZE;
      return nullptr;
    }
    auto found = free_buffers.find(bytes);
    if (found != free_buffers.end() && !found->second.empty()) {
      const cl_mem buffer = found->second.back();
      found->second.pop_back();
      pooled_bytes -= bytes;
      if (found->second.empty()) free_buffers.erase(found);
      *status = CL_SUCCESS;
      return buffer;
    }
    const cl_mem_flags flags =
        CL_MEM_READ_WRITE |
        (host_pinned_buffers ? CL_MEM_ALLOC_HOST_PTR : 0);
    cl_mem buffer = clCreateBuffer(context, flags, bytes, nullptr, status);
    // Idle allocations should not starve a new shape on memory-constrained GPUs.
    if (!buffer && (*status == CL_MEM_OBJECT_ALLOCATION_FAILURE ||
                    *status == CL_OUT_OF_RESOURCES) && pooled_bytes) {
      for (const auto& entry : free_buffers)
        for (const auto idle : entry.second) clReleaseMemObject(idle);
      free_buffers.clear();
      pooled_bytes = 0;
      buffer = clCreateBuffer(context, flags, bytes, nullptr, status);
    }
    return buffer;
  }

  cl_kernel kernel_for(cl_program program, const std::string& source,
                       const char* name, cl_int* status) {
    const auto start = std::chrono::steady_clock::now();
    cl_kernel kernel = create_kernel(program, source, name, status);
    profile.kernel_create_host_ns += static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start).count());
    return kernel;
  }
  cl_kernel create_kernel(cl_program program, const std::string& source,
                          const char* name, cl_int* status) {
    if (!kernel_cache_enabled) return clCreateKernel(program, name, status);
    std::string key = name;
    key.push_back('\0');
    key += source;
    const auto found = kernels.find(key);
    if (found != kernels.end()) {
      *status = clRetainKernel(found->second);
      return *status == CL_SUCCESS ? found->second : nullptr;
    }
    cl_kernel kernel = clCreateKernel(program, name, status);
    if (*status != CL_SUCCESS || kernel == nullptr) return nullptr;
    try {
      kernels.emplace(std::move(key), kernel);
    } catch (...) {
      clReleaseKernel(kernel);
      *status = CL_OUT_OF_HOST_MEMORY;
      return nullptr;
    }
    *status = clRetainKernel(kernel);
    if (*status != CL_SUCCESS) {
      // The cache retains the original reference and will release it at teardown.
      return nullptr;
    }
    return kernel;
  }

  void recycle_buffer(cl_mem buffer, std::size_t bytes) noexcept {
    if (!buffer || resident_sizes.count(buffer)) return;
    if (bytes > pool_limit - pooled_bytes - constant_bytes) {
      clReleaseMemObject(buffer);
      return;
    }
    try {
      free_buffers[bytes].push_back(buffer);
      pooled_bytes += bytes;
    } catch (...) {
      clReleaseMemObject(buffer);
    }
  }

  cl_mem constant_buffer(const float* host_data, std::size_t bytes,
                         cl_int* status, bool* persistent,
                          bool* recyclable) {
    if (!bytes || bytes > max_allocation) {
      *status = CL_INVALID_BUFFER_SIZE;
      return nullptr;
    }
    uint64_t hash = 1469598103934665603ULL;
    const auto* raw = reinterpret_cast<const unsigned char*>(host_data);
    for (std::size_t i = 0; i < bytes; ++i) {
      hash ^= raw[i];
      hash *= 1099511628211ULL;
    }
    const std::string key =
        std::to_string(bytes) + ":" + std::to_string(hash);
    const auto found = constant_buffers.find(key);
    if (found != constant_buffers.end()) {
      *status = CL_SUCCESS;
      *persistent = true;
      *recyclable = false;
      return found->second;
    }
    if (bytes <= pool_limit - pooled_bytes - constant_bytes) {
      cl_mem buffer =
          clCreateBuffer(context, CL_MEM_READ_ONLY, bytes, nullptr, status);
      if (*status == CL_SUCCESS && buffer != nullptr) {
        if (!profiling_enabled) {
          *status = clEnqueueWriteBuffer(queue, buffer, CL_TRUE, 0, bytes,
                                         host_data, 0, nullptr, nullptr);
        } else {
        cl_event upload_event = nullptr;
        const auto upload_start = std::chrono::steady_clock::now();
        *status = clEnqueueWriteBuffer(queue, buffer, CL_TRUE, 0, bytes,
                                       host_data, 0, nullptr, &upload_event);
        const auto upload_end = std::chrono::steady_clock::now();
        if (*status == CL_SUCCESS) {
          ++profile.write_calls;
          profile.upload_device_ns += event_duration_ns(upload_event);
          profile.upload_host_ns += static_cast<uint64_t>(
              std::chrono::duration_cast<std::chrono::nanoseconds>(upload_end -
                                                                    upload_start)
                  .count());
        }
        if (upload_event) clReleaseEvent(upload_event);
        }
      }
      if (*status == CL_SUCCESS && buffer != nullptr) {
        try {
          constant_buffers.emplace(key, buffer);
          constant_bytes += bytes;
          *persistent = true;
          *recyclable = false;
          return buffer;
        } catch (...) {
          clReleaseMemObject(buffer);
          *status = CL_OUT_OF_HOST_MEMORY;
          return nullptr;
        }
      }
      if (buffer) clReleaseMemObject(buffer);
      return nullptr;
    }
    *persistent = false;
    *recyclable = false;
    return clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                          bytes, const_cast<float*>(host_data), status);
  }
};

void collect_kernel_profiles(CachedDeviceRuntime& runtime) {
  for (const auto& pending : runtime.pending_kernel_events) {
    const auto duration = event_duration_ns(pending.first);
    runtime.profile.kernel_device_ns += duration;
    if (pending.second) runtime.conv_profile.kernel_device_ns += duration;
    clReleaseEvent(pending.first);
  }
  runtime.pending_kernel_events.clear();
  for (const auto event : runtime.pending_upload_events) {
    runtime.profile.upload_device_ns += event_duration_ns(event);
    clReleaseEvent(event);
  }
  runtime.pending_upload_events.clear();
}

cl_int profiled_write(CachedDeviceRuntime& runtime, cl_mem buffer,
                      cl_bool blocking, std::size_t offset, std::size_t size,
                      const void* data, cl_uint wait_count,
                      const cl_event* wait_list, cl_event* event_out) {
  if (data == buffer && runtime.resident_sizes.count(buffer)) return CL_SUCCESS;
  // At a mixed CPU/OpenCL boundary the "host" tensor may really be a device
  // allocation; copy it instead of dereferencing it as host memory.
  if (const auto device_source = static_cast<cl_mem>(const_cast<void*>(data));
      runtime.resident_sizes.count(device_source)) {
    cl_event event = nullptr;
    const cl_int status = clEnqueueCopyBuffer(
        runtime.queue, device_source, buffer, 0, offset, size, wait_count,
        wait_list, event_out ? &event : nullptr);
    if (event_out) *event_out = event;
    else if (event) clReleaseEvent(event);
    return status;
  }
  cl_event event = nullptr;
  const auto start = std::chrono::steady_clock::now();
  const cl_bool actual_blocking =
      runtime.async_uploads ? CL_FALSE : blocking;
  if (!runtime.profiling_enabled) {
    if (runtime.host_pinned_buffers) {
      cl_int status = CL_SUCCESS;
      void* mapped = clEnqueueMapBuffer(
          runtime.queue, buffer, CL_TRUE, CL_MAP_WRITE, offset, size,
          wait_count, wait_list, nullptr, &status);
      if (status != CL_SUCCESS) return status;
      if (mapped == nullptr) return CL_MAP_FAILURE;
      std::memcpy(mapped, data, size);
      return clEnqueueUnmapMemObject(runtime.queue, buffer, mapped, 0, nullptr,
                                     nullptr);
    }
    if (event_out) *event_out = nullptr;
    return clEnqueueWriteBuffer(
        runtime.queue, buffer, actual_blocking, offset, size, data, wait_count,
        wait_list, nullptr);
  }
  const cl_int status = clEnqueueWriteBuffer(
      runtime.queue, buffer, actual_blocking, offset, size, data, wait_count,
      wait_list, &event);
  if (status == CL_SUCCESS) {
    ++runtime.profile.write_calls;
    runtime.profile.upload_host_ns += static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start)
            .count());
    if (actual_blocking == CL_TRUE || event_out != nullptr) {
      runtime.profile.upload_device_ns += event_duration_ns(event);
    } else {
      try {
        runtime.pending_upload_events.push_back(event);
        event = nullptr;
      } catch (...) {
        clReleaseEvent(event);
        throw;
      }
    }
  }
  if (event_out) *event_out = event;
  else if (event) clReleaseEvent(event);
  return status;
}

// Debug-only: log one stack per unique large-read site so GPU-to-CPU copies
// that are not attributed to a resident partition can be identified.
static void trace_read_stack(std::size_t size) {
#if defined(__APPLE__) || defined(__linux__)
  if (std::getenv("OPENCL_EP_TRACE_READ_STACKS") == nullptr) return;
  static std::mutex mutex;
  static std::unordered_set<std::string> seen;
  void* frames[16];
  const int count = backtrace(frames, 16);
  char** symbols = backtrace_symbols(frames, count);
  if (symbols == nullptr) return;
  std::string key;
  for (int i = 0; i < count; ++i) {
    key += symbols[i] ? symbols[i] : "?";
    key.push_back('\n');
  }
  {
    std::lock_guard<std::mutex> lock(mutex);
    if (!seen.insert(key).second) {
      free(symbols);
      return;
    }
  }
  std::fprintf(stderr, "READ size=%zu first-time stack:\n%s", size,
               key.c_str());
  free(symbols);
#endif
}

cl_int profiled_read(CachedDeviceRuntime& runtime, cl_mem buffer,
                     cl_bool blocking, std::size_t offset, std::size_t size,
                     void* data, cl_uint wait_count,
                     const cl_event* wait_list, cl_event* event_out) {
  if (data == buffer && runtime.resident_sizes.count(buffer)) return CL_SUCCESS;
  // Mirror of the write-side boundary: the destination may be a device
  // allocation even though the caller treats it as host memory.
  if (const auto device_destination = static_cast<cl_mem>(data);
      runtime.resident_sizes.count(device_destination)) {
    cl_event event = nullptr;
    const cl_int status = clEnqueueCopyBuffer(
        runtime.queue, buffer, device_destination, offset, 0, size, wait_count,
        wait_list, event_out ? &event : nullptr);
    if (event_out) *event_out = event;
    else if (event) clReleaseEvent(event);
    return status;
  }
  cl_event event = nullptr;
  if (std::getenv("OPENCL_EP_TRACE_READS"))
    std::fprintf(stderr, "READ size=%zu blocking=%d origin=%s\n", size,
                 static_cast<int>(blocking), opencl_ep::host_read_origin);
  trace_read_stack(size);
  const auto start = std::chrono::steady_clock::now();
  if (!runtime.profiling_enabled) {
    if (runtime.host_pinned_buffers) {
      cl_int status = CL_SUCCESS;
      void* mapped = clEnqueueMapBuffer(
          runtime.queue, buffer, CL_TRUE, CL_MAP_READ, offset, size,
          wait_count, wait_list, nullptr, &status);
      if (status != CL_SUCCESS) return status;
      if (mapped == nullptr) return CL_MAP_FAILURE;
      std::memcpy(data, mapped, size);
      return clEnqueueUnmapMemObject(runtime.queue, buffer, mapped, 0, nullptr,
                                     nullptr);
    }
    if (event_out) *event_out = nullptr;
    return clEnqueueReadBuffer(runtime.queue, buffer, blocking, offset, size,
                               data, wait_count, wait_list, nullptr);
  }
  const cl_int status = clEnqueueReadBuffer(
      runtime.queue, buffer, blocking, offset, size, data, wait_count,
      wait_list, &event);
  if (status == CL_SUCCESS) {
    if (blocking == CL_TRUE) collect_kernel_profiles(runtime);
    ++runtime.profile.read_calls;
    runtime.profile.download_device_ns += event_duration_ns(event);
    runtime.profile.download_host_ns += static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start)
            .count());
  }
  if (event_out) *event_out = event;
  else if (event) clReleaseEvent(event);
  return status;
}

cl_int profiled_kernel(CachedDeviceRuntime& runtime, cl_kernel kernel,
                       cl_uint dimensions, const std::size_t* offset,
                       const std::size_t* global,
                       const std::size_t* local, cl_uint wait_count,
                       const cl_event* wait_list, cl_event* event_out) {
  cl_event event = nullptr;
  // An empty tensor needs no work; a zero global size is an invalid enqueue.
  for (cl_uint dimension = 0; dimension < dimensions; ++dimension) {
    if (global[dimension] == 0) {
      if (event_out) *event_out = nullptr;
      return CL_SUCCESS;
    }
  }
  const auto start = std::chrono::steady_clock::now();
  if (!runtime.profiling_enabled) {
    if (event_out) *event_out = nullptr;
    const cl_int status = clEnqueueNDRangeKernel(
        runtime.queue, kernel, dimensions, offset, global, local, wait_count,
        wait_list, nullptr);
    // Diagnostic: serialize every dispatch to rule out async hazards.
    if (status == CL_SUCCESS && std::getenv("OPENCL_EP_SYNC"))
      clFinish(runtime.queue);
    return status;
  }
  const cl_int status = clEnqueueNDRangeKernel(
      runtime.queue, kernel, dimensions, offset, global, local, wait_count,
      wait_list, &event);
  if (status == CL_SUCCESS) {
    ++runtime.profile.kernel_calls;
    runtime.profile.kernel_submit_host_ns += static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start)
            .count());
    if (event_out == nullptr) {
      try {
        runtime.pending_kernel_events.emplace_back(event, 0);
      } catch (...) {
        clReleaseEvent(event);
        throw;
      }
    }
  }
  if (event_out) *event_out = event;
  return status;
}

struct RuntimeCache {
  std::mutex mutex;
  std::unordered_map<cl_device_id, std::unique_ptr<CachedDeviceRuntime>> devices;

  ~RuntimeCache() {
    const char* setting = std::getenv("OPENCL_EP_PROFILE_PRINT");
    if (!setting || std::string(setting) != "1") return;
    for (const auto& entry : devices) {
      const auto& device = *entry.second;
      const auto& p = device.profile;
      std::fprintf(
          stderr,
          "OpenCL profile vendor=0x%x writes=%llu kernels=%llu reads=%llu "
          "kernel_device_ms=%.3f submit_host_ms=%.3f upload_host_ms=%.3f "
          "download_host_ms=%.3f conv_calls=%llu conv_device_ms=%.3f "
          "program_host_ms=%.3f kernel_create_host_ms=%.3f\n",
          device.vendor_id, static_cast<unsigned long long>(p.write_calls),
          static_cast<unsigned long long>(p.kernel_calls),
          static_cast<unsigned long long>(p.read_calls),
          p.kernel_device_ns / 1e6, p.kernel_submit_host_ns / 1e6,
          p.upload_host_ns / 1e6, p.download_host_ns / 1e6,
          static_cast<unsigned long long>(device.conv_profile.calls),
          device.conv_profile.kernel_device_ns / 1e6,
          p.program_host_ns / 1e6, p.kernel_create_host_ns / 1e6);
    }
  }

  CachedDeviceRuntime& for_device(const DeviceInfo& device) {
    const auto found = devices.find(device.device);
    if (found != devices.end()) return *found->second;
    {
      auto runtime = std::make_unique<CachedDeviceRuntime>(device.device);
      cl_int status = CL_SUCCESS;
      const char* async_uploads = std::getenv("OPENCL_EP_ASYNC_UPLOADS");
      const char* profiling = std::getenv("OPENCL_EP_PROFILE");
      const char* kernel_cache = std::getenv("OPENCL_EP_KERNEL_CACHE");
      const char* pinned_buffers = std::getenv("OPENCL_EP_PINNED_HOST_BUFFERS");
      runtime->vendor_id = device.vendor_id;
      runtime->profiling_enabled =
          profiling != nullptr && std::string(profiling) == "1";
      runtime->kernel_cache_enabled =
          kernel_cache == nullptr || std::string(kernel_cache) == "1";
      runtime->host_pinned_buffers =
          pinned_buffers != nullptr && std::string(pinned_buffers) == "1";
      const std::string async_setting =
          async_uploads == nullptr ? "" : async_uploads;
      runtime->async_uploads =
          async_setting == "1" ||
          (async_setting == "intel" && device.vendor_id == 0x8086);
      const cl_context_properties properties[] = {
          CL_CONTEXT_PLATFORM, reinterpret_cast<cl_context_properties>(device.platform), 0};
      runtime->context = clCreateContext(properties, 1, &device.device,
                                         nullptr, nullptr, &status);
      if (status != CL_SUCCESS || runtime->context == nullptr) {
        throw std::runtime_error("OpenCL cache: clCreateContext failed");
      }
      runtime->queue = clCreateCommandQueue(
          runtime->context, device.device,
          runtime->profiling_enabled ? CL_QUEUE_PROFILING_ENABLE : 0, &status);
      if (status != CL_SUCCESS || runtime->queue == nullptr) {
        throw std::runtime_error("OpenCL cache: clCreateCommandQueue failed");
      }
      return *devices.emplace(device.device, std::move(runtime)).first->second;
    }
  }

  cl_program program_for(CachedDeviceRuntime& runtime,
                         const DeviceInfo& device,
                         const std::string& source) {
    const auto start = std::chrono::steady_clock::now();
    cl_program program = build_program(runtime, device, source);
    runtime.profile.program_host_ns += static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start).count());
    return program;
  }
  cl_program build_program(CachedDeviceRuntime& runtime,
                           const DeviceInfo& device,
                           const std::string& source) {
    const auto found = runtime.programs.find(source);
    if (found != runtime.programs.end()) return found->second;
    const char* trace = std::getenv("OPENCL_EP_TRACE_KERNELS");
    if (trace != nullptr && std::string(trace) == "1") {
      std::string head = source.substr(0, 220);
      for (char& c : head)
        if (c == '\n' || c == '\r') c = ' ';
      std::fprintf(stderr, "PROG hash=%zx len=%zu src=%s\n",
                   std::hash<std::string>{}(source), source.size(),
                   head.c_str());
    }
    const char* source_ptr = source.c_str();
    const std::size_t source_size = source.size();
    cl_int status = CL_SUCCESS;
    cl_program program = clCreateProgramWithSource(
        runtime.context, 1, &source_ptr, &source_size, &status);
    if (status == CL_SUCCESS && program != nullptr) {
      const char* options = "-cl-std=CL1.2";
      if (source.find("sat_rte") != std::string::npos || source.find("y[i]=s/N") != std::string::npos) {
        cl_device_fp_config fp{};
        clGetDeviceInfo(device.device,CL_DEVICE_SINGLE_FP_CONFIG,sizeof(fp),&fp,nullptr);
        if (fp & CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT)
          options = "-cl-std=CL1.2 -cl-fp32-correctly-rounded-divide-sqrt";
      }
      status = clBuildProgram(program, 1, &device.device, options, nullptr,
                              nullptr);
    }
    if (status != CL_SUCCESS || program == nullptr) {
      std::string build_log;
      if (program != nullptr) {
        std::size_t log_size = 0;
        clGetProgramBuildInfo(program, device.device, CL_PROGRAM_BUILD_LOG, 0,
                              nullptr, &log_size);
        if (log_size != 0) {
          build_log.resize(log_size);
          clGetProgramBuildInfo(program, device.device, CL_PROGRAM_BUILD_LOG,
                                log_size, build_log.data(), nullptr);
        }
      }
      if (program) clReleaseProgram(program);
      if (const char* dump = std::getenv("OPENCL_EP_DUMP_SOURCE")) {
        std::ofstream out(dump);
        out << source;
      }
      throw std::runtime_error("OpenCL cache: program build failed: " +
                               build_log);
    }
    runtime.programs.emplace(source, program);
    return program;
  }
};

RuntimeCache& runtime_cache() {
  static RuntimeCache cache;
  return cache;
}

}  // namespace

std::vector<DeviceInfo> enumerate_devices() {
  cl_uint platform_count = 0;
  const cl_int platform_status =
      clGetPlatformIDs(0, nullptr, &platform_count);
  if (platform_count == 0) {
    return {};
  }
  if (platform_status != CL_SUCCESS) {
    throw std::runtime_error("clGetPlatformIDs failed");
  }

  std::vector<cl_platform_id> platforms(platform_count);
  if (clGetPlatformIDs(platform_count, platforms.data(), nullptr) !=
      CL_SUCCESS) {
    throw std::runtime_error("Could not enumerate OpenCL platforms");
  }

  std::vector<DeviceInfo> result;
  for (const auto platform : platforms) {
    cl_uint device_count = 0;
    const cl_int device_status =
        clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, 0, nullptr, &device_count);
    if (device_status == CL_DEVICE_NOT_FOUND || device_count == 0) {
      continue;
    }
    if (device_status != CL_SUCCESS) {
      continue;
    }
    std::vector<cl_device_id> devices(device_count);
    if (clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, device_count,
                       devices.data(), nullptr) != CL_SUCCESS) {
      continue;
    }
    for (const auto device : devices) {
      if (!device_value<cl_bool>(device, CL_DEVICE_AVAILABLE) ||
          !device_value<cl_bool>(device, CL_DEVICE_COMPILER_AVAILABLE)) continue;
      const auto language = device_string(device, CL_DEVICE_OPENCL_C_VERSION);
      unsigned major = 0, minor = 0;
      if (std::sscanf(language.c_str(), "OpenCL C %u.%u", &major, &minor) != 2 ||
          major < 1 || (major == 1 && minor < 2)) continue;
      result.push_back({platform, device,
                        platform_string(platform, CL_PLATFORM_NAME),
                        device_string(device, CL_DEVICE_NAME),
                        device_string(device, CL_DEVICE_VENDOR),
                        device_value<cl_uint>(device, CL_DEVICE_VENDOR_ID),
                        device_value<cl_device_type>(device, CL_DEVICE_TYPE),
                        device_value<cl_uint>(device, CL_DEVICE_MAX_COMPUTE_UNITS),
                        device_string(device, CL_DEVICE_VERSION),
                        language});
    }
  }
  return result;
}

cl_mem allocate_resident_buffer(const DeviceInfo& device, std::size_t bytes) {
  if (bytes == 0)
    throw std::invalid_argument("Resident allocation requires a nonzero size");
  auto& cache = runtime_cache();
  std::lock_guard<std::mutex> lock(cache.mutex);
  auto& runtime = cache.for_device(device);
  cl_int error = CL_SUCCESS;
  cl_mem buffer = runtime.acquire_buffer(bytes, &error);
  if (error != CL_SUCCESS || buffer == nullptr)
    throw std::runtime_error("OpenCL resident buffer allocation failed: " +
                             std::to_string(error));
  try {
    runtime.resident_sizes.emplace(buffer, bytes);
  } catch (...) {
    clReleaseMemObject(buffer);
    throw;
  }
  if (std::getenv("OPENCL_EP_TRACE_ALLOC"))
    std::fprintf(stderr, "ALLOC %p %zu\n", static_cast<void*>(buffer), bytes);
  return buffer;
}

namespace {
void validate_resident_buffer(const CachedDeviceRuntime& runtime, cl_mem buffer,
                              const void* host, std::size_t bytes) {
  if (buffer == nullptr || !runtime.resident_sizes.count(buffer) ||
      (host == nullptr && bytes != 0))
    throw std::invalid_argument("Invalid resident buffer transfer");
  cl_context context = nullptr;
  std::size_t capacity = 0;
  if (clGetMemObjectInfo(buffer, CL_MEM_CONTEXT, sizeof(context), &context,
                         nullptr) != CL_SUCCESS ||
      clGetMemObjectInfo(buffer, CL_MEM_SIZE, sizeof(capacity), &capacity,
                         nullptr) != CL_SUCCESS ||
      context != runtime.context || bytes > capacity)
    throw std::invalid_argument("Resident buffer context or size mismatch");
}
}  // namespace

void write_resident_buffer(const DeviceInfo& device, cl_mem buffer,
                           const void* source, std::size_t bytes) {
  auto& cache = runtime_cache();
  std::lock_guard<std::mutex> lock(cache.mutex);
  auto& runtime = cache.for_device(device);
  validate_resident_buffer(runtime, buffer, source, bytes);
  const auto start = std::chrono::steady_clock::now();
  cl_event event = nullptr;
  const cl_int error = clEnqueueWriteBuffer(runtime.queue, buffer, CL_TRUE, 0,
                           bytes, source, 0, nullptr, runtime.profiling_enabled ? &event : nullptr);
  if (event) {
    ++runtime.profile.write_calls;
    runtime.profile.upload_host_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - start).count();
    runtime.profile.upload_device_ns += event_duration_ns(event);
    clReleaseEvent(event);
  }
  if (error != CL_SUCCESS)
    throw std::runtime_error("OpenCL resident upload failed: " +
                             std::to_string(error));
}

void read_resident_buffer(const DeviceInfo& device, cl_mem buffer,
                          void* destination, std::size_t bytes) {
  auto& cache = runtime_cache();
  std::lock_guard<std::mutex> lock(cache.mutex);
  auto& runtime = cache.for_device(device);
  validate_resident_buffer(runtime, buffer, destination, bytes);
  const cl_int error = profiled_read(runtime, buffer, CL_TRUE, 0,
                                     bytes, destination, 0, nullptr, nullptr);
  if (error != CL_SUCCESS)
    throw std::runtime_error("OpenCL resident download failed: " +
                             std::to_string(error));
  if (runtime.profiling_enabled) collect_kernel_profiles(runtime);
}

void dispatch_resident(const DeviceInfo& device, const std::string& source,
                       const std::vector<cl_mem>& buffers, size_t global, size_t local) {
  auto& cache = runtime_cache();
  std::lock_guard<std::mutex> lock(cache.mutex);
  auto& runtime = cache.for_device(device);
  for (auto buffer : buffers)
    if (!runtime.resident_sizes.count(buffer))
      throw std::invalid_argument("Unregistered OpenCL tensor handle");
  const auto program = cache.program_for(runtime, device, source);
  cl_int error = CL_SUCCESS;
  auto kernel = runtime.kernel_for(program, source, "apply", &error);
  if (!kernel || error) throw std::runtime_error("Cannot create resident kernel");
  std::unique_ptr<_cl_kernel, decltype(&clReleaseKernel)> owner(kernel, clReleaseKernel);
  for (cl_uint i = 0; i < buffers.size() && !error; ++i)
    error = clSetKernelArg(kernel, i, sizeof(cl_mem), &buffers[i]);
  cl_event kernel_event = nullptr;
  const char* trace_setting = std::getenv("OPENCL_EP_TRACE_KERNELS");
  const bool trace =
      trace_setting != nullptr && std::string(trace_setting) == "1";
  if (!error) error = profiled_kernel(runtime, kernel, 1, nullptr, &global,
                                      local ? &local : nullptr, 0, nullptr,
                                      trace ? &kernel_event : nullptr);
  if (kernel_event != nullptr) {
    if (clWaitForEvents(1, &kernel_event) == CL_SUCCESS) {
      cl_ulong private_bytes = 0;
      clGetKernelWorkGroupInfo(kernel, runtime.device_id,
                               CL_KERNEL_PRIVATE_MEM_SIZE,
                               sizeof(private_bytes), &private_bytes, nullptr);
      std::fprintf(stderr, "KERNEL hash=%zx global=%zu priv=%llu ms=%.3f\n",
                   std::hash<std::string>{}(source), global,
                   static_cast<unsigned long long>(private_bytes),
                   static_cast<double>(event_duration_ns(kernel_event)) / 1e6);
    }
    clReleaseEvent(kernel_event);
  }
  if (error) throw std::runtime_error("Resident kernel failed: " + std::to_string(error));
}

void execute_resident_add(const DeviceInfo& device, cl_mem lhs, cl_mem rhs,
                          cl_mem output, std::size_t element_count) {
  execute_resident_elementwise(device, ElementwiseOp::Add, lhs, rhs, output,
                               element_count);
}

void execute_resident_elementwise(const DeviceInfo& device, ElementwiseOp op,
                                  cl_mem lhs, cl_mem rhs, cl_mem output,
                                  std::size_t element_count) {
  if (op != ElementwiseOp::Add && op != ElementwiseOp::Sub &&
      op != ElementwiseOp::Mul && op != ElementwiseOp::Div &&
      op != ElementwiseOp::Sigmoid)
    throw std::invalid_argument("Unsupported resident elementwise operation");
  if (element_count == 0 ||
      element_count > std::numeric_limits<std::size_t>::max() / sizeof(float))
    throw std::invalid_argument("Invalid resident Add tensor size");
  auto& cache = runtime_cache();
  std::lock_guard<std::mutex> lock(cache.mutex);
  auto& runtime = cache.for_device(device);
  const std::size_t bytes = element_count * sizeof(float);
  // The validator checks context and bounds; host is a non-null sentinel here.
  validate_resident_buffer(runtime, lhs, &element_count, bytes);
  validate_resident_buffer(runtime, rhs, &element_count, bytes);
  validate_resident_buffer(runtime, output, &element_count, bytes);
  const std::string source =
      "__kernel void resident_add(__global const float* a,"
      "__global const float* b,__global float* y,uint op){size_t i=get_global_id(0);"
      "float x=a[i],z=b[i];"
      "if(op==0)y[i]=x+z;else if(op==1)y[i]=x-z;"
      "else if(op==2)y[i]=x*z;else if(op==3)y[i]=x/z;"
      "else y[i]=1.0f/(1.0f+exp(-x));}";
  const cl_program program = cache.program_for(runtime, device, source);
  cl_int error = CL_SUCCESS;
  cl_kernel kernel = runtime.kernel_for(program, source, "resident_add", &error);
  if (error != CL_SUCCESS || kernel == nullptr)
    throw std::runtime_error("OpenCL resident Add kernel creation failed");
  error = clSetKernelArg(kernel, 0, sizeof(lhs), &lhs);
  if (error == CL_SUCCESS) error = clSetKernelArg(kernel, 1, sizeof(rhs), &rhs);
  if (error == CL_SUCCESS) error = clSetKernelArg(kernel, 2, sizeof(output), &output);
  const cl_uint op_code = static_cast<cl_uint>(op);
  if (error == CL_SUCCESS) error = clSetKernelArg(kernel, 3, sizeof(op_code), &op_code);
  if (error == CL_SUCCESS)
    error = profiled_kernel(runtime, kernel, 1, nullptr, &element_count, nullptr,
                            0, nullptr, nullptr);
  clReleaseKernel(kernel);
  if (error != CL_SUCCESS)
    throw std::runtime_error("OpenCL resident Add enqueue failed: " +
                             std::to_string(error));
}

bool is_resident_buffer(const DeviceInfo& device, cl_mem buffer) {
  if (!buffer) return false;
  auto& cache = runtime_cache();
  std::lock_guard<std::mutex> lock(cache.mutex);
  const auto found = cache.devices.find(device.device);
  return found != cache.devices.end() &&
         found->second->resident_sizes.count(buffer) != 0;
}

void release_resident_buffer(cl_mem buffer) noexcept {
  if (!buffer) return;
  auto& cache = runtime_cache();
  std::lock_guard<std::mutex> lock(cache.mutex);
  for (auto& entry : cache.devices) {
    auto& runtime = *entry.second;
    auto it = runtime.resident_sizes.find(buffer);
    if (it == runtime.resident_sizes.end()) continue;
    const auto bytes = it->second;
    if (std::getenv("OPENCL_EP_TRACE_ALLOC"))
      std::fprintf(stderr, "FREE %p\n", static_cast<void*>(buffer));
    runtime.resident_sizes.erase(it);
    const auto transformed = runtime.winograd_weights.find(buffer);
    if (transformed != runtime.winograd_weights.end()) {
      for (const auto& entry : transformed->second) {
        runtime.resident_sizes.erase(entry.second.buffer);
        clReleaseMemObject(entry.second.buffer);
      }
      runtime.winograd_weights.erase(transformed);
    }
    runtime.recycle_buffer(buffer, bytes);
    return;
  }
}

ConvProfileStats get_conv_profile_stats(uint32_t vendor_id) {
  auto& cache = runtime_cache();
  std::lock_guard<std::mutex> lock(cache.mutex);
  ConvProfileStats result{};
  for (const auto& entry : cache.devices) {
    if (entry.second->vendor_id != vendor_id) continue;
    const auto& stats = entry.second->conv_profile;
    result.calls += stats.calls;
    result.pointwise_calls += stats.pointwise_calls;
    result.upload_device_ns += stats.upload_device_ns;
    result.kernel_device_ns += stats.kernel_device_ns;
    result.download_device_ns += stats.download_device_ns;
    result.upload_host_blocking_ns += stats.upload_host_blocking_ns;
    result.download_host_blocking_ns += stats.download_host_blocking_ns;
  }
  return result;
}

DeviceProfileStats get_device_profile_stats(uint32_t vendor_id) {
  auto& cache = runtime_cache();
  std::lock_guard<std::mutex> lock(cache.mutex);
  DeviceProfileStats result{};
  for (const auto& entry : cache.devices) {
    if (entry.second->vendor_id != vendor_id) continue;
    const auto& stats = entry.second->profile;
    result.write_calls += stats.write_calls;
    result.kernel_calls += stats.kernel_calls;
    result.read_calls += stats.read_calls;
    result.upload_device_ns += stats.upload_device_ns;
    result.kernel_device_ns += stats.kernel_device_ns;
    result.download_device_ns += stats.download_device_ns;
    result.upload_host_ns += stats.upload_host_ns;
    result.kernel_submit_host_ns += stats.kernel_submit_host_ns;
    result.download_host_ns += stats.download_host_ns;
  }
  return result;
}

double run_add_probe(const DeviceInfo& device, std::size_t element_count,
                     std::size_t iterations) {
  if (element_count == 0 || element_count > std::numeric_limits<cl_uint>::max() ||
      iterations == 0 ||
      element_count > static_cast<std::size_t>(-1) / sizeof(float)) {
    throw std::invalid_argument("Invalid probe dimensions");
  }
  cl_int status = CL_SUCCESS;
  cl_context context = clCreateContext(nullptr, 1, &device.device, nullptr,
                                       nullptr, &status);
  if (status != CL_SUCCESS || context == nullptr) {
    throw std::runtime_error("clCreateContext failed");
  }
  const auto release_context = [&] { clReleaseContext(context); };
  cl_command_queue queue =
      clCreateCommandQueue(context, device.device, CL_QUEUE_PROFILING_ENABLE,
                           &status);
  if (status != CL_SUCCESS || queue == nullptr) {
    release_context();
    throw std::runtime_error("clCreateCommandQueue failed");
  }
  const char* source = kernels::add_probe;
  const std::size_t source_size = std::char_traits<char>::length(source);
  cl_program program =
      clCreateProgramWithSource(context, 1, &source, &source_size, &status);
  cl_kernel kernel = nullptr;
  cl_mem a = nullptr;
  cl_mem b = nullptr;
  cl_mem c = nullptr;
  cl_event event = nullptr;
  const auto cleanup = [&] {
    if (event) clReleaseEvent(event);
    if (c) clReleaseMemObject(c);
    if (b) clReleaseMemObject(b);
    if (a) clReleaseMemObject(a);
    if (kernel) clReleaseKernel(kernel);
    if (program) clReleaseProgram(program);
    clReleaseCommandQueue(queue);
    release_context();
  };
  if (status != CL_SUCCESS || program == nullptr ||
      clBuildProgram(program, 1, &device.device, "-cl-std=CL1.2", nullptr, nullptr) !=
          CL_SUCCESS) {
    cleanup();
    throw std::runtime_error("Could not build the OpenCL Add probe kernel");
  }
  kernel = clCreateKernel(program, "add", &status);
  const std::size_t bytes = element_count * sizeof(float);
  std::vector<float> input_a(element_count, 1.25F);
  std::vector<float> input_b(element_count, 2.5F);
  std::vector<float> output(element_count);
  if (status == CL_SUCCESS) a = clCreateBuffer(context, CL_MEM_READ_ONLY, bytes, nullptr, &status);
  if (status == CL_SUCCESS) b = clCreateBuffer(context, CL_MEM_READ_ONLY, bytes, nullptr, &status);
  if (status == CL_SUCCESS) c = clCreateBuffer(context, CL_MEM_WRITE_ONLY, bytes, nullptr, &status);
  if (status != CL_SUCCESS || !a || !b || !c ||
      clEnqueueWriteBuffer(queue, a, CL_TRUE, 0, bytes, input_a.data(), 0, nullptr, nullptr) != CL_SUCCESS ||
      clEnqueueWriteBuffer(queue, b, CL_TRUE, 0, bytes, input_b.data(), 0, nullptr, nullptr) != CL_SUCCESS) {
    cleanup();
    throw std::runtime_error("OpenCL Add probe buffer setup failed");
  }
  const cl_uint count = static_cast<cl_uint>(element_count);
  status = clSetKernelArg(kernel, 0, sizeof(a), &a);
  if (status == CL_SUCCESS) status = clSetKernelArg(kernel, 1, sizeof(b), &b);
  if (status == CL_SUCCESS) status = clSetKernelArg(kernel, 2, sizeof(c), &c);
  if (status == CL_SUCCESS) status = clSetKernelArg(kernel, 3, sizeof(count), &count);
  if (status != CL_SUCCESS) {
    cleanup();
    throw std::runtime_error("clSetKernelArg failed");
  }
  const std::size_t global = element_count;
  constexpr std::size_t kWarmupIterations = 20;
  cl_ulong elapsed_ns = 0;
  for (std::size_t iteration = 0;
       iteration < kWarmupIterations + iterations; ++iteration) {
    if (event) {
      clReleaseEvent(event);
      event = nullptr;
    }
    if (clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, &global, nullptr, 0,
                               nullptr, &event) != CL_SUCCESS ||
        clWaitForEvents(1, &event) != CL_SUCCESS) {
      cleanup();
      throw std::runtime_error("OpenCL Add probe dispatch failed");
    }
    cl_ulong start = 0;
    cl_ulong end = 0;
    if (clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_START,
                                sizeof(start), &start, nullptr) != CL_SUCCESS ||
        clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_END, sizeof(end),
                                &end, nullptr) != CL_SUCCESS) {
      cleanup();
      throw std::runtime_error("OpenCL event profiling failed");
    }
    if (iteration >= kWarmupIterations) {
      elapsed_ns += end - start;
    }
  }
  if (clEnqueueReadBuffer(queue, c, CL_TRUE, 0, bytes, output.data(), 0,
                          nullptr, nullptr) != CL_SUCCESS) {
    cleanup();
    throw std::runtime_error("OpenCL Add probe readback failed");
  }
  for (std::size_t i = 0; i < element_count; ++i) {
    if (output[i] != 3.75F) {
      cleanup();
      throw std::runtime_error("OpenCL Add probe returned an incorrect result");
    }
  }
  cleanup();
  return static_cast<double>(elapsed_ns) /
         static_cast<double>(iterations) / 1000.0;
}

void execute_add(const DeviceInfo& device, const float* lhs, const float* rhs,
                 float* output, std::size_t element_count) {
  const std::vector<std::size_t> shape{element_count};
  execute_elementwise(device, ElementwiseOp::Add, lhs, rhs, output,
                      shape, shape, shape);
}

void execute_silu(const DeviceInfo& device, const float* input, float* output,
                  std::size_t element_count) {
  if (input == nullptr || output == nullptr || element_count == 0 ||
      element_count > std::numeric_limits<cl_uint>::max() ||
      element_count > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
    throw std::invalid_argument("Invalid OpenCL SiLU tensor");
  }
  const std::string source =
      "__kernel void silu(__global const float* x,__global float* y,uint n){"
      "size_t i=get_global_id(0);if(i<n){float v=x[i];"
      "y[i]=v/(1.0f+exp(-v));}}";
  auto& cache = runtime_cache();
  std::lock_guard<std::mutex> lock(cache.mutex);
  auto& runtime = cache.for_device(device);
  const cl_program program = cache.program_for(runtime, device, source);
  cl_int status = CL_SUCCESS;
  cl_kernel kernel = runtime.kernel_for(program, source, "silu", &status);
  const std::size_t bytes = element_count * sizeof(float);
  bool input_staged = false;
  bool output_staged = false;
  const auto buffer_for = [&](const void* data, bool& staged) {
    if (status != CL_SUCCESS) return static_cast<cl_mem>(nullptr);
    if (!device.resident)
      return runtime.tensor_buffer(device, data, bytes, &status);
    const auto handle = static_cast<cl_mem>(const_cast<void*>(data));
    const auto found = runtime.resident_sizes.find(handle);
    if (found != runtime.resident_sizes.end() && found->second >= bytes)
      return handle;
    staged = true;
    return runtime.acquire_buffer(bytes, &status);
  };
  cl_mem input_buffer = buffer_for(input, input_staged);
  cl_mem output_buffer = buffer_for(output, output_staged);
  const auto cleanup = [&] {
    if (runtime.async_uploads && status != CL_SUCCESS) {
      clFinish(runtime.queue);
      collect_kernel_profiles(runtime);
    }
    runtime.recycle_buffer(output_buffer, bytes);
    runtime.recycle_buffer(input_buffer, bytes);
    if (kernel) clReleaseKernel(kernel);
  };
  if (status != CL_SUCCESS || !kernel || !input_buffer || !output_buffer) {
    cleanup();
    throw std::runtime_error("OpenCL SiLU kernel/buffer setup failed");
  }
  const cl_uint count = static_cast<cl_uint>(element_count);
  status = clSetKernelArg(kernel, 0, sizeof(input_buffer), &input_buffer);
  if (status == CL_SUCCESS) {
    status = clSetKernelArg(kernel, 1, sizeof(output_buffer), &output_buffer);
  }
  if (status == CL_SUCCESS) {
    status = clSetKernelArg(kernel, 2, sizeof(count), &count);
  }
  if (status == CL_SUCCESS && (!device.resident || input_staged)) {
    status = profiled_write(runtime, input_buffer, CL_TRUE, 0,
                                  bytes, input, 0, nullptr, nullptr);
  }
  const std::size_t global = element_count;
  if (status == CL_SUCCESS) {
    status = profiled_kernel(runtime, kernel, 1, nullptr, &global,
                                    nullptr, 0, nullptr, nullptr);
  }
  if (status == CL_SUCCESS && (!device.resident || output_staged)) {
    status = profiled_read(runtime, output_buffer, CL_TRUE, 0,
                                 bytes, output, 0, nullptr, nullptr);
  }
  cleanup();
  if (status != CL_SUCCESS) {
    throw std::runtime_error("OpenCL SiLU execution failed");
  }
}

void execute_elementwise(const DeviceInfo& device, ElementwiseOp op,
                         const float* lhs, const float* rhs, float* output,
                         const std::vector<std::size_t>& lhs_shape,
                         const std::vector<std::size_t>& rhs_shape,
                         const std::vector<std::size_t>& output_shape) {
  if (lhs == nullptr || rhs == nullptr || output == nullptr ||
      lhs_shape.empty() || lhs_shape.size() != rhs_shape.size() ||
      lhs_shape.size() != output_shape.size()) {
    throw std::invalid_argument("Invalid OpenCL elementwise inputs");
  }
  const auto product = [](const std::vector<std::size_t>& shape) {
    std::size_t count = 1;
    for (const auto dimension : shape) {
      if (dimension == 0 ||
          dimension > std::numeric_limits<std::size_t>::max() / count) {
        throw std::invalid_argument("Invalid OpenCL elementwise shape");
      }
      count *= dimension;
    }
    return count;
  };
  const std::size_t lhs_count = product(lhs_shape);
  const std::size_t rhs_count = product(rhs_shape);
  const std::size_t output_count = product(output_shape);
  if (output_count > std::numeric_limits<cl_uint>::max() ||
      lhs_count > std::numeric_limits<std::size_t>::max() / sizeof(float) ||
      rhs_count > std::numeric_limits<std::size_t>::max() / sizeof(float) ||
      output_count > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
    throw std::invalid_argument("OpenCL elementwise tensor is too large");
  }
  for (std::size_t i = 0; i < output_shape.size(); ++i) {
    if ((lhs_shape[i] != 1 && lhs_shape[i] != output_shape[i]) ||
        (rhs_shape[i] != 1 && rhs_shape[i] != output_shape[i])) {
      throw std::invalid_argument("Invalid OpenCL broadcast dimensions");
    }
  }
  const char* fastpath_setting =
      std::getenv("OPENCL_EP_ELEMENTWISE_FASTPATH");
  const bool linear_fastpath =
      lhs_shape == rhs_shape && rhs_shape == output_shape &&
      fastpath_setting != nullptr && std::string(fastpath_setting) == "1";
  std::ostringstream source_builder;
  source_builder << "__kernel void elt(__global const float* a,"
                    "__global const float* b,__global float* c,"
                    "uint n,uint op){size_t gid=get_global_id(0);"
                    "if(gid>=n)return;";
  if (linear_fastpath) {
    source_builder << "float x=a[gid],y=b[gid];";
  } else {
    source_builder << "ulong rem=gid,ia=0,ib=0;";
    std::size_t a_stride = 1;
    std::size_t b_stride = 1;
    for (std::size_t reverse = output_shape.size(); reverse > 0; --reverse) {
      const std::size_t dim = reverse - 1;
      source_builder << "ulong q" << dim << "=rem%" << output_shape[dim]
                     << "UL;rem/=" << output_shape[dim] << "UL;"
                     << "ia+=q" << dim << "*"
                     << (lhs_shape[dim] == 1 ? 0 : a_stride) << "UL;"
                     << "ib+=q" << dim << "*"
                     << (rhs_shape[dim] == 1 ? 0 : b_stride) << "UL;";
      a_stride *= lhs_shape[dim];
      b_stride *= rhs_shape[dim];
    }
    source_builder << "float x=a[ia],y=b[ib];";
  }
  source_builder
      <<
                     "if(op==0)c[gid]=x+y;else if(op==1)c[gid]=x-y;"
                     "else if(op==2)c[gid]=x*y;else if(op==3)c[gid]=x/y;"
                     "else if(op==17){float v=x+y;c[gid]=v/(1.0f+exp(-v));}"
                     "else c[gid]=1.0f/(1.0f+exp(-x));}";
  const std::string source = source_builder.str();
  auto& cache = runtime_cache();
  std::lock_guard<std::mutex> lock(cache.mutex);
  auto& runtime = cache.for_device(device);
  cl_program program = cache.program_for(runtime, device, source);
  cl_int status = CL_SUCCESS;
  cl_kernel kernel = nullptr;
  cl_mem a = nullptr;
  cl_mem b = nullptr;
  cl_mem c = nullptr;
  bool a_staged = false;
  bool b_staged = false;
  bool c_staged = false;
  const std::size_t lhs_bytes = lhs_count * sizeof(float);
  const std::size_t rhs_bytes = rhs_count * sizeof(float);
  const std::size_t output_bytes = output_count * sizeof(float);
  const auto cleanup = [&] {
    if (runtime.async_uploads && status != CL_SUCCESS) {
      clFinish(runtime.queue);
      collect_kernel_profiles(runtime);
    }
    runtime.recycle_buffer(c, output_bytes);
    runtime.recycle_buffer(b, rhs_bytes);
    runtime.recycle_buffer(a, lhs_bytes);
    if (kernel) clReleaseKernel(kernel);
  };
  if (status == CL_SUCCESS)
    kernel = runtime.kernel_for(program, source, "elt", &status);
  // In resident mode ORT may hand host tensors to the kernel at graph
  // boundaries; stage them into pooled buffers that cleanup() recycles.
  const auto load = [&](const float* data, std::size_t bytes, cl_mem* target,
                        bool* staged) {
    if (!device.resident) {
      *target = runtime.acquire_buffer(bytes, &status);
      return;
    }
    auto handle = static_cast<cl_mem>(const_cast<void*>(
        static_cast<const void*>(data)));
    const auto found = runtime.resident_sizes.find(handle);
    if (found != runtime.resident_sizes.end() && found->second >= bytes) {
      *target = handle;
      return;
    }
    *staged = true;
    *target = runtime.acquire_buffer(bytes, &status);
    if (status == CL_SUCCESS)
      status = clEnqueueWriteBuffer(runtime.queue, *target, CL_TRUE, 0, bytes,
                                    data, 0, nullptr, nullptr);
  };
  if (status == CL_SUCCESS) load(lhs, lhs_bytes, &a, &a_staged);
  if (status == CL_SUCCESS) load(rhs, rhs_bytes, &b, &b_staged);
  if (status == CL_SUCCESS) load(output, output_bytes, &c, &c_staged);
  if (status != CL_SUCCESS || !kernel || !a || !b || !c) {
    cleanup();
    throw std::runtime_error("OpenCL Add: program or buffer creation failed");
  }
  const cl_uint count = static_cast<cl_uint>(output_count);
  status = clSetKernelArg(kernel, 0, sizeof(a), &a);
  if (status == CL_SUCCESS) status = clSetKernelArg(kernel, 1, sizeof(b), &b);
  if (status == CL_SUCCESS) status = clSetKernelArg(kernel, 2, sizeof(c), &c);
  if (status == CL_SUCCESS) status = clSetKernelArg(kernel, 3, sizeof(count), &count);
  const cl_uint op_code = static_cast<cl_uint>(op);
  if (status == CL_SUCCESS) status = clSetKernelArg(kernel, 4, sizeof(op_code), &op_code);
  if (status == CL_SUCCESS && (!device.resident || a_staged))
    status = profiled_write(runtime, a, CL_TRUE, 0, lhs_bytes, lhs, 0, nullptr, nullptr);
  if (status == CL_SUCCESS && (!device.resident || b_staged))
    status = profiled_write(runtime, b, CL_TRUE, 0, rhs_bytes, rhs, 0, nullptr, nullptr);
  const std::size_t global = output_count;
  if (status == CL_SUCCESS) status = profiled_kernel(runtime, kernel, 1, nullptr, &global, nullptr, 0, nullptr, nullptr);
  if (status == CL_SUCCESS && (!device.resident || c_staged))
    status = profiled_read(runtime, c, CL_TRUE, 0, output_bytes, output, 0, nullptr, nullptr);
  cleanup();
  if (status != CL_SUCCESS) {
    throw std::runtime_error("OpenCL Add: enqueue or synchronization failed");
  }
}

void execute_concat(const DeviceInfo& device,
                    const std::vector<const float*>& inputs,
                    const std::vector<std::size_t>& axis_lengths,
                    std::size_t outer_size, std::size_t inner_size,
                    float* output, std::size_t output_count) {
  if (inputs.empty() || inputs.size() != axis_lengths.size() ||
      output == nullptr || output_count == 0 || outer_size == 0 ||
      inner_size == 0 ||
      output_count > std::numeric_limits<cl_uint>::max() ||
      output_count > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
    throw std::invalid_argument("Invalid OpenCL Concat dimensions");
  }
  std::size_t axis_output = 0;
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    if (inputs[i] == nullptr || axis_lengths[i] == 0 ||
        axis_lengths[i] > std::numeric_limits<std::size_t>::max() - axis_output) {
      throw std::invalid_argument("Invalid OpenCL Concat input");
    }
    axis_output += axis_lengths[i];
  }
  if (outer_size > std::numeric_limits<std::size_t>::max() / axis_output ||
      outer_size * axis_output >
          std::numeric_limits<std::size_t>::max() / inner_size ||
      outer_size * axis_output * inner_size != output_count) {
    throw std::invalid_argument("OpenCL Concat output size mismatch");
  }

  std::ostringstream source;
  source << "__kernel void concat(";
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    if (i != 0) source << ",";
    source << "__global const float* x" << i;
  }
  source << ",__global float* out,ulong total){"
         << "size_t gid=get_global_id(0);if(gid>=total)return;"
         << "ulong inner=" << inner_size << "UL, axis_out=" << axis_output
         << "UL;ulong outer=gid/(axis_out*inner);"
         << "ulong pos=(gid/inner)%axis_out;ulong inner_pos=gid%inner;";
  std::size_t axis_offset = 0;
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    source << "if(pos>=" << axis_offset << "UL&&pos<"
           << axis_offset + axis_lengths[i] << "UL){"
           << "out[gid]=x" << i << "[outer*" << axis_lengths[i]
           << "UL*inner+(pos-" << axis_offset
           << "UL)*inner+inner_pos];}";
    axis_offset += axis_lengths[i];
  }
  source << "}";
  const std::string kernel_source = source.str();
  auto& cache = runtime_cache();
  std::lock_guard<std::mutex> lock(cache.mutex);
  auto& runtime = cache.for_device(device);
  cl_program program = cache.program_for(runtime, device, kernel_source);
  cl_int status = CL_SUCCESS;
  cl_kernel kernel = nullptr;
  std::vector<cl_mem> buffers(inputs.size(), nullptr);
  std::vector<std::size_t> buffer_bytes(inputs.size(), 0);
  std::vector<bool> input_staged(inputs.size(), false);
  cl_mem output_buffer = nullptr;
  bool output_staged = false;
  const std::size_t output_bytes = output_count * sizeof(float);
  const auto cleanup = [&] {
    if (runtime.async_uploads && status != CL_SUCCESS) {
      clFinish(runtime.queue);
      collect_kernel_profiles(runtime);
    }
    runtime.recycle_buffer(output_buffer, output_bytes);
    for (std::size_t i = 0; i < buffers.size(); ++i) {
      runtime.recycle_buffer(buffers[i], buffer_bytes[i]);
    }
    if (kernel) clReleaseKernel(kernel);
  };
  if (status == CL_SUCCESS)
    kernel = runtime.kernel_for(program, kernel_source, "concat", &status);
  if (status != CL_SUCCESS || !kernel) {
    cleanup();
    throw std::runtime_error("OpenCL Concat kernel setup failed");
  }

  std::size_t arg_index = 0;
  for (std::size_t i = 0; i < inputs.size() && status == CL_SUCCESS; ++i) {
    const std::size_t element_count = outer_size * axis_lengths[i] * inner_size;
    const std::size_t bytes = element_count * sizeof(float);
    buffer_bytes[i] = bytes;
    if (device.resident) {
      const auto handle = reinterpret_cast<cl_mem>(
          const_cast<float*>(inputs[i]));
      const auto found = runtime.resident_sizes.find(handle);
      if (found != runtime.resident_sizes.end() && found->second >= bytes) {
        buffers[i] = handle;
      } else {
        input_staged[i] = true;
        buffers[i] = runtime.acquire_buffer(bytes, &status);
      }
    } else {
      buffers[i] = runtime.tensor_buffer(device, inputs[i], bytes, &status);
    }
    if (status == CL_SUCCESS &&
        (!device.resident || input_staged[i])) {
      status = profiled_write(runtime, buffers[i], CL_TRUE, 0, bytes,
                                    inputs[i], 0, nullptr, nullptr);
    }
    if (status == CL_SUCCESS) {
      status = clSetKernelArg(kernel, static_cast<cl_uint>(arg_index),
                              sizeof(cl_mem), &buffers[i]);
      ++arg_index;
    }
  }
  if (status == CL_SUCCESS) {
    if (device.resident) {
      const auto handle = reinterpret_cast<cl_mem>(output);
      const auto found = runtime.resident_sizes.find(handle);
      if (found != runtime.resident_sizes.end() &&
          found->second >= output_bytes) {
        output_buffer = handle;
      } else {
        output_staged = true;
        output_buffer = runtime.acquire_buffer(output_bytes, &status);
      }
    } else {
      output_buffer =
          runtime.tensor_buffer(device, output, output_bytes, &status);
    }
  }
  if (status == CL_SUCCESS) {
    status = clSetKernelArg(kernel, static_cast<cl_uint>(arg_index),
                            sizeof(cl_mem), &output_buffer);
    ++arg_index;
  }
  const cl_ulong total = static_cast<cl_ulong>(output_count);
  if (status == CL_SUCCESS) {
    status = clSetKernelArg(kernel, static_cast<cl_uint>(arg_index),
                            sizeof(total), &total);
  }
  const std::size_t global = output_count;
  if (status == CL_SUCCESS) {
    status = profiled_kernel(runtime, kernel, 1, nullptr, &global, nullptr,
                                    0, nullptr, nullptr);
  }
  if (status == CL_SUCCESS && (!device.resident || output_staged)) {
    status = profiled_read(runtime, output_buffer, CL_TRUE, 0, output_bytes,
                                  output, 0, nullptr, nullptr);
  }
  cleanup();
  if (status != CL_SUCCESS) {
    throw std::runtime_error("OpenCL Concat execution failed");
  }
}

void execute_split(const DeviceInfo& device, const float* input,
                   const std::vector<float*>& outputs,
                   const std::vector<std::vector<std::size_t>>& output_shapes,
                   const std::vector<std::size_t>& input_shape,
                   std::size_t axis) {
  if (input == nullptr || outputs.size() < 2 ||
      outputs.size() != output_shapes.size() || input_shape.empty() ||
      axis >= input_shape.size()) {
    throw std::invalid_argument("Invalid OpenCL Split arguments");
  }
  const auto product = [](const std::vector<std::size_t>& shape) {
    std::size_t count = 1;
    for (const auto dimension : shape) {
      if (dimension == 0 ||
          dimension > std::numeric_limits<std::size_t>::max() / count) {
        throw std::invalid_argument("Invalid OpenCL Split tensor shape");
      }
      count *= dimension;
    }
    return count;
  };
  std::vector<std::size_t> output_counts;
  std::vector<std::size_t> axis_offsets;
  std::size_t total = 0;
  std::size_t axis_offset = 0;
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    if (outputs[i] == nullptr || output_shapes[i].size() != input_shape.size()) {
      throw std::invalid_argument("Invalid OpenCL Split output");
    }
    for (std::size_t dim = 0; dim < input_shape.size(); ++dim) {
      if (dim != axis && output_shapes[i][dim] != input_shape[dim]) {
        throw std::invalid_argument("OpenCL Split non-axis dimensions differ");
      }
    }
    const std::size_t count = product(output_shapes[i]);
    if (count > std::numeric_limits<std::size_t>::max() - total ||
        output_shapes[i][axis] >
            std::numeric_limits<std::size_t>::max() - axis_offset) {
      throw std::invalid_argument("OpenCL Split output size overflow");
    }
    output_counts.push_back(count);
    axis_offsets.push_back(axis_offset);
    total += count;
    axis_offset += output_shapes[i][axis];
  }
  if (axis_offset != input_shape[axis] ||
      total > std::numeric_limits<cl_uint>::max()) {
    throw std::invalid_argument("OpenCL Split output sizes do not match input");
  }
  const std::size_t input_count = product(input_shape);
  if (input_count > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
    throw std::invalid_argument("OpenCL Split input is too large");
  }
  std::ostringstream source;
  source << "__kernel void split(__global const float* x";
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    source << ",__global float* y" << i;
  }
  source << ",ulong total){size_t gid=get_global_id(0);"
            "if(gid>=total)return;";
  std::size_t start = 0;
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    source << "if(gid<" << start + output_counts[i]
           << "UL){ulong idx=gid-" << start << "UL,rem=idx,off=0;";
    for (std::size_t reverse = input_shape.size(); reverse > 0; --reverse) {
      const std::size_t dim = reverse - 1;
      const std::size_t input_stride =
          std::accumulate(input_shape.begin() + dim + 1, input_shape.end(),
                          std::size_t{1}, std::multiplies<std::size_t>());
      source << "ulong q" << dim << "=rem%" << output_shapes[i][dim]
             << "UL;rem/=" << output_shapes[i][dim] << "UL;off+=(q" << dim;
      if (dim == axis) source << "+" << axis_offsets[i] << "UL";
      source << ")*" << input_stride << "UL;";
    }
    source << "y" << i << "[idx]=x[off];return;}";
    start += output_counts[i];
  }
  source << "}";
  const std::string kernel_source = source.str();
  auto& cache = runtime_cache();
  std::lock_guard<std::mutex> lock(cache.mutex);
  auto& runtime = cache.for_device(device);
  const cl_program program =
      cache.program_for(runtime, device, kernel_source);
  cl_int status = CL_SUCCESS;
  cl_kernel kernel = runtime.kernel_for(program, kernel_source, "split", &status);
  const std::size_t input_bytes = input_count * sizeof(float);
  bool input_staged = false;
  cl_mem input_buffer = nullptr;
  if (status == CL_SUCCESS && device.resident) {
    const auto handle = reinterpret_cast<cl_mem>(const_cast<float*>(input));
    const auto found = runtime.resident_sizes.find(handle);
    if (found != runtime.resident_sizes.end() && found->second >= input_bytes)
      input_buffer = handle;
    else {
      input_staged = true;
      input_buffer = runtime.acquire_buffer(input_bytes, &status);
    }
  } else if (status == CL_SUCCESS) {
    input_buffer = runtime.tensor_buffer(device, input, input_bytes, &status);
  }
  std::vector<cl_mem> output_buffers(outputs.size(), nullptr);
  std::vector<std::size_t> output_bytes(outputs.size());
  std::vector<bool> output_staged(outputs.size(), false);
  for (std::size_t i = 0; i < outputs.size() && status == CL_SUCCESS; ++i) {
    output_bytes[i] = output_counts[i] * sizeof(float);
    if (device.resident) {
      const auto handle = reinterpret_cast<cl_mem>(outputs[i]);
      const auto found = runtime.resident_sizes.find(handle);
      if (found != runtime.resident_sizes.end() &&
          found->second >= output_bytes[i]) {
        output_buffers[i] = handle;
      } else {
        output_staged[i] = true;
        output_buffers[i] =
            runtime.acquire_buffer(output_bytes[i], &status);
      }
    } else {
      output_buffers[i] =
          runtime.tensor_buffer(device, outputs[i], output_bytes[i], &status);
    }
  }
  const auto cleanup = [&] {
    if (runtime.async_uploads && status != CL_SUCCESS) {
      clFinish(runtime.queue);
      collect_kernel_profiles(runtime);
    }
    for (std::size_t i = 0; i < output_buffers.size(); ++i) {
      runtime.recycle_buffer(output_buffers[i], output_bytes[i]);
    }
    runtime.recycle_buffer(input_buffer, input_bytes);
    if (kernel) clReleaseKernel(kernel);
  };
  if (status != CL_SUCCESS || !kernel || !input_buffer ||
      std::any_of(output_buffers.begin(), output_buffers.end(),
                  [](cl_mem buffer) { return buffer == nullptr; })) {
    cleanup();
    throw std::runtime_error("OpenCL Split kernel/buffer setup failed");
  }
  status = clSetKernelArg(kernel, 0, sizeof(input_buffer), &input_buffer);
  cl_uint argument = 1;
  for (const auto buffer : output_buffers) {
    if (status == CL_SUCCESS) {
      status = clSetKernelArg(kernel, argument, sizeof(buffer), &buffer);
    }
    ++argument;
  }
  const cl_ulong global_count = static_cast<cl_ulong>(total);
  if (status == CL_SUCCESS) {
    status = clSetKernelArg(kernel, argument, sizeof(global_count),
                            &global_count);
  }
  if (status == CL_SUCCESS && (!device.resident || input_staged)) {
    status = profiled_write(runtime, input_buffer, CL_TRUE, 0,
                                  input_bytes, input, 0, nullptr, nullptr);
  }
  const std::size_t global = total;
  if (status == CL_SUCCESS) {
    status = profiled_kernel(runtime, kernel, 1, nullptr, &global,
                                    nullptr, 0, nullptr, nullptr);
  }
  for (std::size_t i = 0; i < output_buffers.size() && status == CL_SUCCESS;
       ++i) {
    if (device.resident && !output_staged[i]) continue;
    status = profiled_read(runtime, output_buffers[i], CL_TRUE, 0,
                                 output_bytes[i], outputs[i], 0, nullptr,
                                 nullptr);
  }
  cleanup();
  if (status != CL_SUCCESS) {
    throw std::runtime_error("OpenCL Split execution failed");
  }
}

void execute_pool2d(const DeviceInfo& device, const float* input, float* output,
                    std::size_t batches, std::size_t channels,
                    std::size_t input_height, std::size_t input_width,
                    std::size_t output_height, std::size_t output_width,
                    std::size_t kernel_height, std::size_t kernel_width,
                    std::size_t stride_height, std::size_t stride_width,
                    std::size_t pad_top, std::size_t pad_left, bool average,
                    bool count_include_pad) {
  if (input == nullptr || output == nullptr || batches == 0 || channels == 0 ||
      input_height == 0 || input_width == 0 || output_height == 0 ||
      output_width == 0 || kernel_height == 0 || kernel_width == 0 ||
      stride_height == 0 || stride_width == 0) {
    throw std::invalid_argument("Invalid OpenCL Pool2D dimensions");
  }
  const auto checked_product = [](std::initializer_list<std::size_t> dims) {
    std::size_t product = 1;
    for (const auto dim : dims) {
      if (dim > std::numeric_limits<std::size_t>::max() / product) {
        throw std::invalid_argument("OpenCL Pool2D tensor size overflow");
      }
      product *= dim;
    }
    return product;
  };
  const std::size_t input_count =
      checked_product({batches, channels, input_height, input_width});
  const std::size_t output_count =
      checked_product({batches, channels, output_height, output_width});
  if (output_count > std::numeric_limits<cl_uint>::max()) {
    throw std::invalid_argument("OpenCL Pool2D tensor is too large");
  }
  std::ostringstream kernel_source;
  kernel_source << "__kernel void pool2d(__global const float* x,"
                   "__global float* y,ulong total){"
                   "size_t gid=get_global_id(0);if(gid>=total)return;"
      "ulong ow=" << output_width << "UL,oh=" << output_height
      << "UL,c=" << channels << "UL,iw=" << input_width
      << "UL,ih=" << input_height
      << "UL;ulong ow_i=gid%ow;ulong oh_i=(gid/ow)%oh;"
         "ulong channel=(gid/(ow*oh))%c;ulong batch=gid/(ow*oh*c);"
      "long h0=(long)(oh_i*" << stride_height << "UL)-(long)" << pad_top
      << "UL;long w0=(long)(ow_i*" << stride_width << "UL)-(long)"
      << pad_left << "UL;float acc="
      << (average ? "0.0f;" : "-3.402823466e+38f;")
      << "uint valid=0;for(uint kh=0;kh<" << kernel_height
      << "U;++kh){long h=h0+(long)kh;if(h<0||h>=(long)ih)continue;"
      "for(uint kw=0;kw<" << kernel_width
      << "U;++kw){long w=w0+(long)kw;if(w<0||w>=(long)iw)continue;"
      "ulong offset=((batch*c+channel)*ih+(ulong)h)*iw+(ulong)w;";
  if (average) {
    kernel_source << "acc+=x[offset];++valid;";
  } else {
    kernel_source << "acc=fmax(acc,x[offset]);";
  }
  kernel_source << "}}";
  if (average) {
    kernel_source << "uint divisor="
                  << (count_include_pad
                          ? std::to_string(kernel_height * kernel_width) + "U"
                          : "valid")
                  << ";y[gid]=divisor?acc/(float)divisor:0.0f;";
  } else {
    kernel_source << "y[gid]=acc;";
  }
  kernel_source << "}";
  if (average && kernel_height==2 && kernel_width==2 && stride_width==1 &&
      stride_height==1 && !pad_top && !pad_left && input_width==output_width+1 &&
      input_height==output_height+1) {
    // Sum each column before the horizontal reduction. Rounding at ties
    // matters for a following QuantizeLinear.
    kernel_source.str("");
    kernel_source << "__kernel void pool2d(__global const float* x,__global float* y,ulong total){"
                     "uint i=get_global_id(0);if(i>=total)return;uint W=" << input_width
                  << ",H=" << input_height << ",r=i/(W-1),p=i+r+r/(H-1)*W;"
                     "y[i]=((x[p]+x[p+W])+(x[p+1]+x[p+W+1]))*0.25f;}";
  }
  const std::string source = kernel_source.str();
  auto& cache = runtime_cache();
  std::lock_guard<std::mutex> lock(cache.mutex);
  auto& runtime = cache.for_device(device);
  cl_program program = cache.program_for(runtime, device, source);
  cl_int status = CL_SUCCESS;
  cl_kernel kernel = nullptr;
  cl_mem input_buffer = nullptr;
  cl_mem output_buffer = nullptr;
  bool input_staged = false;
  bool output_staged = false;
  const std::size_t input_bytes = input_count * sizeof(float);
  const std::size_t output_bytes = output_count * sizeof(float);
  const auto cleanup = [&] {
    if (runtime.async_uploads && status != CL_SUCCESS) {
      clFinish(runtime.queue);
      collect_kernel_profiles(runtime);
    }
    runtime.recycle_buffer(output_buffer, output_bytes);
    runtime.recycle_buffer(input_buffer, input_bytes);
    if (kernel) clReleaseKernel(kernel);
  };
  if (status == CL_SUCCESS)
    kernel = runtime.kernel_for(program, source, "pool2d", &status);
  if (status == CL_SUCCESS) {
    input_buffer = runtime.tensor_buffer_or_stage(
        device, input, input_bytes, &status, &input_staged);
  }
  if (status == CL_SUCCESS) {
    output_buffer = runtime.tensor_buffer_or_stage(
        device, output, output_bytes, &status, &output_staged);
  }
  if (status != CL_SUCCESS || !kernel || !input_buffer ||
      !output_buffer) {
    cleanup();
    throw std::runtime_error("OpenCL Pool2D kernel/buffer setup failed");
  }
  status = clSetKernelArg(kernel, 0, sizeof(input_buffer), &input_buffer);
  if (status == CL_SUCCESS) {
    status = clSetKernelArg(kernel, 1, sizeof(output_buffer), &output_buffer);
  }
  const cl_ulong total = static_cast<cl_ulong>(output_count);
  if (status == CL_SUCCESS) {
    status = clSetKernelArg(kernel, 2, sizeof(total), &total);
  }
  if (status == CL_SUCCESS && (!device.resident || input_staged)) {
    status = profiled_write(runtime, input_buffer, CL_TRUE, 0,
                                  input_bytes, input, 0,
                                  nullptr, nullptr);
  }
  const std::size_t global = output_count;
  if (status == CL_SUCCESS) {
    status = profiled_kernel(runtime, kernel, 1, nullptr, &global, nullptr,
                                    0, nullptr, nullptr);
  }
  if (status == CL_SUCCESS && (!device.resident || output_staged)) {
    status = profiled_read(runtime, output_buffer, CL_TRUE, 0,
                                  output_bytes, output, 0,
                                 nullptr, nullptr);
  }
  cleanup();
  if (status != CL_SUCCESS) {
    throw std::runtime_error("OpenCL Pool2D execution failed");
  }
}

void execute_resize_nearest_2d(const DeviceInfo& device, const float* input,
                               float* output, std::size_t batches,
                               std::size_t channels, std::size_t input_height,
                               std::size_t input_width,
                               std::size_t output_height,
                               std::size_t output_width, float scale_height,
                               float scale_width) {
  if (!input || !output || batches == 0 || channels == 0 || input_height == 0 ||
      input_width == 0 || output_height == 0 || output_width == 0 ||
      !std::isfinite(scale_height) || !std::isfinite(scale_width) ||
      scale_height <= 0.0F || scale_width <= 0.0F) {
    throw std::invalid_argument("Invalid OpenCL Resize dimensions or scales");
  }
  const auto checked_product = [](std::initializer_list<std::size_t> dims) {
    std::size_t result = 1;
    for (const auto dim : dims) {
      if (dim > std::numeric_limits<std::size_t>::max() / result) {
        throw std::invalid_argument("OpenCL Resize tensor size overflow");
      }
      result *= dim;
    }
    return result;
  };
  const std::size_t input_count =
      checked_product({batches, channels, input_height, input_width});
  const std::size_t output_count =
      checked_product({batches, channels, output_height, output_width});
  if (output_count > std::numeric_limits<cl_uint>::max()) {
    throw std::invalid_argument("OpenCL Resize output is too large");
  }
  std::ostringstream source;
  source << "__kernel void resize_nearest(__global const float* x,"
            "__global float* y,ulong total){"
            "size_t gid=get_global_id(0);if(gid>=total)return;"
         << "ulong iw=" << input_width << "UL,ih=" << input_height
         << "UL,ow=" << output_width << "UL,oh=" << output_height
         << "UL,plane=ow*oh;ulong batch_channel=gid/plane;"
            "ulong oy=(gid/ow)%oh,ox=gid%ow;"
            "ulong iy=min((ulong)floor((float)oy/"
         << std::fixed << std::setprecision(9) << scale_height
         << "f),(ulong)(ih-1));"
            "ulong ix=min((ulong)floor((float)ox/"
         << std::setprecision(9) << scale_width
         << "f),(ulong)(iw-1));"
            "y[gid]=x[(batch_channel*ih+iy)*iw+ix];}";
  const std::string kernel_source = source.str();
  auto& cache = runtime_cache();
  std::lock_guard<std::mutex> lock(cache.mutex);
  auto& runtime = cache.for_device(device);
  const cl_program program = cache.program_for(runtime, device, kernel_source);
  cl_int status = CL_SUCCESS;
  cl_kernel kernel =
      runtime.kernel_for(program, kernel_source, "resize_nearest", &status);
  const std::size_t input_bytes = input_count * sizeof(float);
  const std::size_t output_bytes = output_count * sizeof(float);
  bool input_staged = false;
  bool output_staged = false;
  cl_mem input_buffer = status == CL_SUCCESS
      ? runtime.tensor_buffer_or_stage(device, input, input_bytes, &status,
                                       &input_staged)
      : nullptr;
  cl_mem output_buffer = status == CL_SUCCESS
      ? runtime.tensor_buffer_or_stage(device, output, output_bytes, &status,
                                       &output_staged)
      : nullptr;
  const auto cleanup = [&] {
    if (runtime.async_uploads && status != CL_SUCCESS) {
      clFinish(runtime.queue);
      collect_kernel_profiles(runtime);
    }
    runtime.recycle_buffer(output_buffer, output_bytes);
    runtime.recycle_buffer(input_buffer, input_bytes);
    if (kernel) clReleaseKernel(kernel);
  };
  if (status == CL_SUCCESS && input_buffer && output_buffer) {
    status = clSetKernelArg(kernel, 0, sizeof(input_buffer), &input_buffer);
  }
  if (status == CL_SUCCESS && input_buffer && output_buffer) {
    status = clSetKernelArg(kernel, 1, sizeof(output_buffer), &output_buffer);
  }
  const cl_ulong total = static_cast<cl_ulong>(output_count);
  if (status == CL_SUCCESS && input_buffer && output_buffer) {
    status = clSetKernelArg(kernel, 2, sizeof(total), &total);
  }
  if (status == CL_SUCCESS && input_buffer && output_buffer &&
      (!device.resident || input_staged)) {
    status = profiled_write(runtime, input_buffer, CL_TRUE, 0,
                                  input_bytes, input, 0, nullptr, nullptr);
  }
  const std::size_t global = output_count;
  if (status == CL_SUCCESS && input_buffer && output_buffer) {
    status = profiled_kernel(runtime, kernel, 1, nullptr, &global,
                                    nullptr, 0, nullptr, nullptr);
  }
  if (status == CL_SUCCESS && input_buffer && output_buffer &&
      (!device.resident || output_staged)) {
    status = profiled_read(runtime, output_buffer, CL_TRUE, 0,
                                  output_bytes, output, 0, nullptr, nullptr);
  }
  cleanup();
  if (status != CL_SUCCESS) {
    throw std::runtime_error("OpenCL nearest Resize execution failed");
  }
}

void execute_softmax(const DeviceInfo& device, const float* input,
                     float* output, const std::vector<std::size_t>& shape,
                     std::size_t axis) {
  if (!input || !output || shape.empty() || axis >= shape.size() ||
      std::any_of(shape.begin(), shape.end(),
                  [](std::size_t dim) { return dim == 0; })) {
    throw std::invalid_argument("Invalid OpenCL Softmax tensor or axis");
  }
  const auto checked_product = [](auto begin, auto end) {
    std::size_t result = 1;
    for (auto it = begin; it != end; ++it) {
      if (*it > std::numeric_limits<std::size_t>::max() / result) {
        throw std::invalid_argument("OpenCL Softmax tensor size overflow");
      }
      result *= *it;
    }
    return result;
  };
  const std::size_t outer = checked_product(shape.begin(), shape.begin() + axis);
  const std::size_t inner = checked_product(shape.begin() + axis + 1, shape.end());
  const std::size_t axis_size = shape[axis];
  if (outer > std::numeric_limits<std::size_t>::max() / inner) {
    throw std::invalid_argument("OpenCL Softmax group count overflow");
  }
  const std::size_t groups = outer * inner;
  const std::size_t element_count =
      checked_product(shape.begin(), shape.end());
  if (groups > std::numeric_limits<cl_uint>::max() ||
      element_count > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
    throw std::invalid_argument("OpenCL Softmax tensor is too large");
  }
  std::ostringstream source;
  source << "__kernel void softmax(__global const float* x,__global float* y,"
            "uint groups){size_t g=get_global_id(0);if(g>=groups)return;"
         << "ulong inner=" << inner << "UL,axis_size=" << axis_size
         << "UL,outer=g/inner,inner_i=g%inner;"
            "ulong base=outer*axis_size*inner+inner_i;"
            "float m=-3.402823466e+38f;"
            "for(ulong i=0;i<axis_size;++i)m=fmax(m,x[base+i*inner]);"
            "float sum=0.0f;for(ulong i=0;i<axis_size;++i)"
            "sum+=exp(x[base+i*inner]-m);"
            "for(ulong i=0;i<axis_size;++i)"
            "y[base+i*inner]=exp(x[base+i*inner]-m)/sum;}";
  auto& cache = runtime_cache();
  std::lock_guard<std::mutex> lock(cache.mutex);
  auto& runtime = cache.for_device(device);
  const cl_program program = cache.program_for(runtime, device, source.str());
  cl_int status = CL_SUCCESS;
  cl_kernel kernel =
      runtime.kernel_for(program, source.str(), "softmax", &status);
  const std::size_t bytes = element_count * sizeof(float);
  bool input_staged = false;
  bool output_staged = false;
  cl_mem input_buffer = status == CL_SUCCESS
      ? runtime.tensor_buffer_or_stage(device, input, bytes, &status,
                                       &input_staged)
      : nullptr;
  cl_mem output_buffer = status == CL_SUCCESS
      ? runtime.tensor_buffer_or_stage(device, output, bytes, &status,
                                       &output_staged)
      : nullptr;
  const auto cleanup = [&] {
    if (runtime.async_uploads && status != CL_SUCCESS) {
      clFinish(runtime.queue);
      collect_kernel_profiles(runtime);
    }
    runtime.recycle_buffer(output_buffer, bytes);
    runtime.recycle_buffer(input_buffer, bytes);
    if (kernel) clReleaseKernel(kernel);
  };
  if (status == CL_SUCCESS && input_buffer && output_buffer) {
    status = clSetKernelArg(kernel, 0, sizeof(input_buffer), &input_buffer);
  }
  if (status == CL_SUCCESS && input_buffer && output_buffer) {
    status = clSetKernelArg(kernel, 1, sizeof(output_buffer), &output_buffer);
  }
  const cl_uint group_count = static_cast<cl_uint>(groups);
  if (status == CL_SUCCESS && input_buffer && output_buffer) {
    status = clSetKernelArg(kernel, 2, sizeof(group_count), &group_count);
  }
  if (status == CL_SUCCESS && input_buffer && output_buffer &&
      (!device.resident || input_staged)) {
    status = profiled_write(runtime, input_buffer, CL_TRUE, 0,
                                  bytes, input, 0, nullptr, nullptr);
  }
  const std::size_t global = groups;
  if (status == CL_SUCCESS && input_buffer && output_buffer) {
    status = profiled_kernel(runtime, kernel, 1, nullptr, &global,
                                    nullptr, 0, nullptr, nullptr);
  }
  if (status == CL_SUCCESS && input_buffer && output_buffer &&
      (!device.resident || output_staged)) {
    status = profiled_read(runtime, output_buffer, CL_TRUE, 0,
                                  bytes, output, 0, nullptr, nullptr);
  }
  cleanup();
  if (status != CL_SUCCESS) {
    throw std::runtime_error("OpenCL Softmax execution failed");
  }
}

void execute_copy(const DeviceInfo& device, const float* input, float* output,
                  std::size_t element_count) {
  if (!input || !output || element_count == 0 ||
      element_count > std::numeric_limits<cl_uint>::max() ||
      element_count > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
    throw std::invalid_argument("Invalid OpenCL copy tensor");
  }
  const std::string source =
      "__kernel void copy_tensor(__global const float* x,__global float* y,"
      "uint n){size_t i=get_global_id(0);if(i<n)y[i]=x[i];}";
  auto& cache = runtime_cache();
  std::lock_guard<std::mutex> lock(cache.mutex);
  auto& runtime = cache.for_device(device);
  const cl_program program = cache.program_for(runtime, device, source);
  cl_int status = CL_SUCCESS;
  cl_kernel kernel = runtime.kernel_for(program, source, "copy_tensor", &status);
  const std::size_t bytes = element_count * sizeof(float);
  bool input_staged = false;
  bool output_staged = false;
  cl_mem input_buffer = status == CL_SUCCESS
      ? runtime.tensor_buffer_or_stage(device, input, bytes, &status,
                                       &input_staged)
      : nullptr;
  cl_mem output_buffer = status == CL_SUCCESS
      ? runtime.tensor_buffer_or_stage(device, output, bytes, &status,
                                       &output_staged)
      : nullptr;
  const auto cleanup = [&] {
    if (runtime.async_uploads && status != CL_SUCCESS) {
      clFinish(runtime.queue);
      collect_kernel_profiles(runtime);
    }
    runtime.recycle_buffer(output_buffer, bytes);
    runtime.recycle_buffer(input_buffer, bytes);
    if (kernel) clReleaseKernel(kernel);
  };
  if (status == CL_SUCCESS && input_buffer && output_buffer) {
    status = clSetKernelArg(kernel, 0, sizeof(input_buffer), &input_buffer);
  }
  if (status == CL_SUCCESS && input_buffer && output_buffer) {
    status = clSetKernelArg(kernel, 1, sizeof(output_buffer), &output_buffer);
  }
  const cl_uint count = static_cast<cl_uint>(element_count);
  if (status == CL_SUCCESS && input_buffer && output_buffer) {
    status = clSetKernelArg(kernel, 2, sizeof(count), &count);
  }
  if (status == CL_SUCCESS && input_buffer && output_buffer &&
      (!device.resident || input_staged)) {
    status = profiled_write(runtime, input_buffer, CL_TRUE, 0,
                                  bytes, input, 0, nullptr, nullptr);
  }
  const std::size_t global = element_count;
  if (status == CL_SUCCESS && input_buffer && output_buffer) {
    status = profiled_kernel(runtime, kernel, 1, nullptr, &global,
                                    nullptr, 0, nullptr, nullptr);
  }
  if (status == CL_SUCCESS && input_buffer && output_buffer &&
      (!device.resident || output_staged)) {
    status = profiled_read(runtime, output_buffer, CL_TRUE, 0,
                                  bytes, output, 0, nullptr, nullptr);
  }
  cleanup();
  if (status != CL_SUCCESS) {
    throw std::runtime_error("OpenCL copy execution failed");
  }
}

static void execute_transpose_impl(const DeviceInfo& device, const void* input,
                                   void* output,
                                   const std::vector<std::size_t>& input_shape,
                                   const std::vector<std::size_t>& permutation,
                                   bool resident) {
  const std::size_t rank = input_shape.size();
  if (!input || !output || rank == 0 || rank > 8 ||
      permutation.size() != rank ||
      std::any_of(input_shape.begin(), input_shape.end(),
                  [](std::size_t dim) { return dim == 0; })) {
    throw std::invalid_argument("Invalid OpenCL Transpose tensor or permutation");
  }
  std::vector<bool> seen(rank, false);
  std::vector<std::size_t> output_shape(rank);
  std::vector<std::size_t> input_strides(rank, 1);
  for (std::size_t dim = rank; dim > 1; --dim) {
    const std::size_t index = dim - 2;
    if (input_strides[index + 1] >
        std::numeric_limits<std::size_t>::max() / input_shape[index + 1]) {
      throw std::invalid_argument("OpenCL Transpose stride overflow");
    }
    input_strides[index] =
        input_strides[index + 1] * input_shape[index + 1];
  }
  std::size_t output_count = 1;
  for (std::size_t i = 0; i < rank; ++i) {
    if (permutation[i] >= rank || seen[permutation[i]]) {
      throw std::invalid_argument("Invalid OpenCL Transpose permutation");
    }
    seen[permutation[i]] = true;
    output_shape[i] = input_shape[permutation[i]];
    if (output_shape[i] >
        std::numeric_limits<std::size_t>::max() / output_count) {
      throw std::invalid_argument("OpenCL Transpose output size overflow");
    }
    output_count *= output_shape[i];
  }
  if (output_count > std::numeric_limits<cl_uint>::max() ||
      output_count > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
    throw std::invalid_argument("OpenCL Transpose tensor is too large");
  }
  if (output_count == 0) return;
  std::ostringstream source;
  source << "__kernel void transpose_tensor(__global const float* x,"
            "__global float* y,uint total){size_t gid=get_global_id(0);"
            "if(gid>=total)return;ulong rem=gid,offset=0;";
  for (std::size_t reverse = rank; reverse > 0; --reverse) {
    const std::size_t out_dim = reverse - 1;
    source << "ulong c" << out_dim << "=rem%" << output_shape[out_dim]
           << "UL;rem/=" << output_shape[out_dim] << "UL;offset+=c"
           << out_dim << "*" << input_strides[permutation[out_dim]] << "UL;";
  }
  source << "y[gid]=x[offset];}";
  auto& cache = runtime_cache();
  std::lock_guard<std::mutex> lock(cache.mutex);
  auto& runtime = cache.for_device(device);
  const cl_program program =
      cache.program_for(runtime, device, source.str());
  cl_int status = CL_SUCCESS;
  cl_kernel kernel =
      runtime.kernel_for(program, source.str(), "transpose_tensor", &status);
  const std::size_t bytes = output_count * sizeof(float);
  cl_mem input_buffer = resident ? reinterpret_cast<cl_mem>(const_cast<void*>(input))
                                 : (status == CL_SUCCESS ? runtime.acquire_buffer(bytes, &status) : nullptr);
  cl_mem output_buffer = resident ? reinterpret_cast<cl_mem>(output)
                                  : (status == CL_SUCCESS ? runtime.acquire_buffer(bytes, &status) : nullptr);
  if (resident) {
    try {
      if (!runtime.resident_sizes.count(input_buffer) ||
          !runtime.resident_sizes.count(output_buffer))
        throw std::invalid_argument(
            "Unknown resident Transpose allocation: bytes=" +
            std::to_string(bytes) + " inputs_known=" +
            std::to_string(runtime.resident_sizes.count(input_buffer)) +
            " outputs_known=" +
            std::to_string(runtime.resident_sizes.count(output_buffer)));
      validate_resident_buffer(runtime, input_buffer, input, bytes);
      validate_resident_buffer(runtime, output_buffer, output, bytes);
      if (input_buffer == output_buffer)
        throw std::invalid_argument("Resident Transpose cannot be in-place");
    } catch (...) {
      if (kernel) clReleaseKernel(kernel);
      throw;
    }
  }
  const auto cleanup = [&] {
    if (runtime.async_uploads && status != CL_SUCCESS) {
      clFinish(runtime.queue);
      collect_kernel_profiles(runtime);
    }
    if (!resident) {
      runtime.recycle_buffer(output_buffer, bytes);
      runtime.recycle_buffer(input_buffer, bytes);
    }
    if (kernel) clReleaseKernel(kernel);
  };
  if (status == CL_SUCCESS && input_buffer && output_buffer) {
    status = clSetKernelArg(kernel, 0, sizeof(input_buffer), &input_buffer);
  }
  if (status == CL_SUCCESS && input_buffer && output_buffer) {
    status = clSetKernelArg(kernel, 1, sizeof(output_buffer), &output_buffer);
  }
  const cl_uint count = static_cast<cl_uint>(output_count);
  if (status == CL_SUCCESS && input_buffer && output_buffer) {
    status = clSetKernelArg(kernel, 2, sizeof(count), &count);
  }
  if (!resident && status == CL_SUCCESS && input_buffer && output_buffer) {
    status = profiled_write(runtime, input_buffer, CL_TRUE, 0,
                                  bytes, input, 0, nullptr, nullptr);
  }
  const std::size_t global = output_count;
  if (status == CL_SUCCESS && input_buffer && output_buffer) {
    status = profiled_kernel(runtime, kernel, 1, nullptr, &global,
                                    nullptr, 0, nullptr, nullptr);
  }
  if (!resident && status == CL_SUCCESS && input_buffer && output_buffer) {
    status = profiled_read(runtime, output_buffer, CL_TRUE, 0,
                                 bytes, output, 0, nullptr, nullptr);
  }
  cleanup();
  if (status != CL_SUCCESS) {
    throw std::runtime_error("OpenCL Transpose execution failed");
  }
}

void execute_transpose(const DeviceInfo& device, const float* input,
                       float* output,
                       const std::vector<std::size_t>& input_shape,
                       const std::vector<std::size_t>& permutation) {
  execute_transpose_impl(device, input, output, input_shape, permutation, false);
}

void execute_resident_transpose(const DeviceInfo& device, cl_mem input,
                                cl_mem output,
                                const std::vector<std::size_t>& input_shape,
                                const std::vector<std::size_t>& permutation) {
  execute_transpose_impl(device, input, output, input_shape, permutation, true);
}

namespace {

// Winograd F(2x2,3x3) for stride-1, pad-1, group-1 convolutions.
// One workgroup has 128 lanes = 16 transform positions x 8 channel blocks.
// Each lane accumulates kTiles tiles x kChannelBlock channels in registers.
// The weight transform is cached per weight buffer and evicted when ORT
// releases it.
bool winograd_conv2d(const DeviceInfo& device, const float* input,
                     const float* weights, const float* bias, float* output,
                     std::size_t input_channels, std::size_t output_channels,
                     std::size_t input_height, std::size_t input_width,
                     std::size_t output_height, std::size_t output_width,
                     bool apply_silu) {
  constexpr std::size_t kTiles = 8;
  constexpr std::size_t kChannelBlock = 8;
  const std::size_t tiles_x = (output_width + 1) / 2;
  const std::size_t tile_count = ((output_height + 1) / 2) * tiles_x;
  const std::size_t tile_groups = (tile_count + kTiles - 1) / kTiles;
  const std::size_t channel_groups = (output_channels + 63) / 64;
  const std::size_t input_bytes =
      input_channels * input_height * input_width * sizeof(float);
  const std::size_t weight_bytes =
      output_channels * input_channels * 9 * sizeof(float);
  const std::size_t output_bytes =
      output_channels * output_height * output_width * sizeof(float);

  auto& cache = runtime_cache();
  std::lock_guard<std::mutex> lock(cache.mutex);
  auto& runtime = cache.for_device(device);
  cl_int status = CL_SUCCESS;
  cl_mem input_buffer =
      runtime.tensor_buffer(device, input, input_bytes, &status);
  cl_mem weight_buffer = status == CL_SUCCESS
      ? runtime.tensor_buffer(device, weights, weight_bytes, &status) : nullptr;
  cl_mem output_buffer = status == CL_SUCCESS
      ? runtime.tensor_buffer(device, output, output_bytes, &status) : nullptr;
  cl_mem bias_buffer = nullptr;
  const bool has_bias = bias != nullptr;
  if (has_bias && status == CL_SUCCESS) {
    const std::size_t bias_bytes = output_channels * sizeof(float);
    bias_buffer = runtime.tensor_buffer(device, bias, bias_bytes, &status);
    if (status != CL_SUCCESS) {
      status = CL_SUCCESS;
      bool persistent = false;
      bool recyclable = false;
      bias_buffer = runtime.constant_buffer(bias, bias_bytes, &status,
                                            &persistent, &recyclable);
    }
  }

  WinogradWeight* transformed = nullptr;
  const std::string key =
      std::to_string(input_channels) + "x" + std::to_string(output_channels);
  if (status == CL_SUCCESS) {
    auto& slot = runtime.winograd_weights[weight_buffer][key];
    if (!slot.buffer) {
      slot.bytes = 16 * input_channels * output_channels * sizeof(float);
      cl_mem buffer = runtime.acquire_buffer(slot.bytes, &status);
      if (status == CL_SUCCESS) {
        runtime.resident_sizes.emplace(buffer, slot.bytes);
        const std::string source =
            "__kernel void winograd_weights(__global const float* g,"
            "__global float* u,uint icn,uint ocn){"
            "uint i=get_global_id(0),p=i%16,pair=i/16,oc=pair%ocn,ic=pair/ocn;"
            "__global const float* w=g+((oc*icn+ic)*9);"
            "float g00=w[0],g01=w[1],g02=w[2],g10=w[3],g11=w[4],g12=w[5],"
            "g20=w[6],g21=w[7],g22=w[8];"
            "uint ri=p/4,q=p%4;float r0,r1,r2;"
            "if(ri==0){r0=g00;r1=g01;r2=g02;}"
            "else if(ri==1){r0=.5f*(g00+g10+g20);r1=.5f*(g01+g11+g21);r2=.5f*(g02+g12+g22);}"
            "else if(ri==2){r0=.5f*(g00-g10+g20);r1=.5f*(g01-g11+g21);r2=.5f*(g02-g12+g22);}"
            "else{r0=g20;r1=g21;r2=g22;}"
            "u[(ic*16+p)*ocn+oc]=q==0?r0:(q==1?.5f*(r0+r1+r2):(q==2?.5f*(r0-r1+r2):r2));}";
        cl_program program = cache.program_for(runtime, device, source);
        cl_kernel kernel =
            runtime.kernel_for(program, source, "winograd_weights", &status);
        if (kernel) {
          const cl_mem weight_arg = weight_buffer;
          const cl_uint icn = static_cast<cl_uint>(input_channels);
          const cl_uint ocn = static_cast<cl_uint>(output_channels);
          status = clSetKernelArg(kernel, 0, sizeof(weight_arg), &weight_arg);
          if (status == CL_SUCCESS)
            status = clSetKernelArg(kernel, 1, sizeof(buffer), &buffer);
          if (status == CL_SUCCESS)
            status = clSetKernelArg(kernel, 2, sizeof(icn), &icn);
          if (status == CL_SUCCESS)
            status = clSetKernelArg(kernel, 3, sizeof(ocn), &ocn);
          const std::size_t global = input_channels * output_channels * 16;
          if (status == CL_SUCCESS)
            status = profiled_kernel(runtime, kernel, 1, nullptr, &global,
                                     nullptr, 0, nullptr, nullptr);
          clReleaseKernel(kernel);
        }
        if (status != CL_SUCCESS) {
          runtime.resident_sizes.erase(buffer);
          runtime.recycle_buffer(buffer, slot.bytes);
          slot = {};
        } else {
          slot.buffer = buffer;
        }
      }
    }
    if (slot.buffer) {
      transformed = &slot;
    } else {
      runtime.winograd_weights[weight_buffer].erase(key);
    }
  }
  if (status != CL_SUCCESS || !input_buffer || !weight_buffer ||
      !output_buffer || !transformed)
    throw std::runtime_error("Winograd convolution setup failed");

  std::ostringstream s;
  s << "__kernel void conv2d(__global const float* x,__global const float* u,"
    << (has_bias ? "__global const float* b," : "")
    << "__global float* y){"
    << "const uint IC=" << input_channels << ",OC=" << output_channels
    << ",H=" << input_height << ",W=" << input_width
    << ",OH=" << output_height << ",OW=" << output_width
    << ",TX=" << tiles_x << ",TG=" << tile_groups << ";"
       "uint t=get_local_id(0),g=get_group_id(0),p=t/8,ocb=t%8;"
       "uint tb=g%TG,og=g/TG;"
       "__local float V[8][16][9];"
       "__local float Ml[16][2][65];"
       "float m[8][8]={{0}};"
       "for(uint c0=0;c0<IC;c0+=8){"
       "if(t<64){uint ch=t/8,tt=t%8,tile=tb*8+tt;"
       "uint oy=(tile/TX)*2,ox=(tile%TX)*2;int iy=(int)oy-1,ix=(int)ox-1;";
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      const int index = i * 4 + j;
      s << "int yy" << index << "=iy+" << i << ",xx" << index << "=ix+" << j
        << ";float d" << index << "=(yy" << index << ">=0&&yy" << index
        << "<(int)H&&xx" << index << ">=0&&xx" << index
        << "<(int)W)?x[(c0+ch)*H*W+yy" << index << "*(int)W+xx" << index
        << "]:0.f;";
    }
  }
  for (int i = 0; i < 4; ++i) {
    s << "float e" << i << "0=d" << i * 4 << "-d" << i * 4 + 2 << ",e" << i
      << "1=d" << i * 4 + 1 << "+d" << i * 4 + 2 << ",e" << i << "2=d"
      << i * 4 + 2 << "-d" << i * 4 + 1 << ",e" << i << "3=d" << i * 4 + 1
      << "-d" << i * 4 + 3 << ";";
  }
  const int pair[4][2] = {{0, 2}, {1, 2}, {2, 1}, {1, 3}};
  const char signs[4] = {'-', '+', '-', '-'};
  for (int j = 0; j < 4; ++j) {
    for (int i = 0; i < 4; ++i) {
      s << "V[ch][" << i * 4 + j << "][tt]=e" << pair[i][0] << j << signs[i]
        << "e" << pair[i][1] << j << ";";
    }
  }
  s << "}"
       "barrier(CLK_LOCAL_MEM_FENCE);"
       "for(uint ch=0;ch<8;++ch){if(c0+ch<IC){";
  for (std::size_t o = 0; o < kChannelBlock; ++o) {
    s << "float u" << o << "=u[((c0+ch)*16+p)*OC+min(og*64+ocb*8+" << o
      << ",OC-1)];";
  }
  for (std::size_t tt = 0; tt < kTiles; ++tt) {
    s << "float v" << tt << "=V[ch][p][" << tt << "];";
    for (std::size_t o = 0; o < kChannelBlock; ++o) {
      s << "m[" << tt << "][" << o << "]=fma(u" << o << ",v" << tt << ",m["
        << tt << "][" << o << "]);";
    }
  }
  s << "}}barrier(CLK_LOCAL_MEM_FENCE);}";
  for (int half = 0; half < 4; ++half) {
    s << "{";
    for (int tt = 0; tt < 2; ++tt) {
      for (int o = 0; o < 8; ++o) {
        s << "Ml[p][" << tt << "][ocb*8+" << o << "]=m[" << half * 2 + tt
          << "][" << o << "];";
      }
    }
    s << "barrier(CLK_LOCAL_MEM_FENCE);"
         "uint tt=t/64,ol=t%64,oc=og*64+ol;"
         "float M00=Ml[0][tt][ol],M01=Ml[1][tt][ol],M02=Ml[2][tt][ol],M03=Ml[3][tt][ol];"
         "float M10=Ml[4][tt][ol],M11=Ml[5][tt][ol],M12=Ml[6][tt][ol],M13=Ml[7][tt][ol];"
         "float M20=Ml[8][tt][ol],M21=Ml[9][tt][ol],M22=Ml[10][tt][ol],M23=Ml[11][tt][ol];"
         "float M30=Ml[12][tt][ol],M31=Ml[13][tt][ol],M32=Ml[14][tt][ol],M33=Ml[15][tt][ol];"
         "float T00=M00+M10+M20,T01=M01+M11+M21,T02=M02+M12+M22,T03=M03+M13+M23;"
         "float T10=M10-M20-M30,T11=M11-M21-M31,T12=M12-M22-M32,T13=M13-M23-M33;"
         "float y00=T00+T01+T02,y01=T01-T02-T03,y10=T10+T11+T12,y11=T11-T12-T13;";
    if (has_bias) {
      s << "float bv=b[min(oc,OC-1)];y00+=bv;y01+=bv;y10+=bv;y11+=bv;";
    }
    if (apply_silu) {
      s << "y00/=(1.f+exp(-y00));y01/=(1.f+exp(-y01));"
           "y10/=(1.f+exp(-y10));y11/=(1.f+exp(-y11));";
    }
    s << "if(oc<OC){uint tile=tb*8+" << half * 2
      << "+tt,oy=(tile/TX)*2,ox=(tile%TX)*2;__global float* base=y+oc*OH*OW;"
         "if(oy<OH&&ox<OW)base[oy*OW+ox]=y00;"
         "if(oy<OH&&ox+1<OW)base[oy*OW+ox+1]=y01;"
         "if(oy+1<OH&&ox<OW)base[(oy+1)*OW+ox]=y10;"
         "if(oy+1<OH&&ox+1<OW)base[(oy+1)*OW+ox+1]=y11;}"
         "barrier(CLK_LOCAL_MEM_FENCE);}";
  }
  s << "}";

  const std::string source = s.str();
  cl_program program = cache.program_for(runtime, device, source);
  cl_kernel kernel = runtime.kernel_for(program, source, "conv2d", &status);
  if (!kernel || status != CL_SUCCESS)
    throw std::runtime_error("Winograd kernel creation failed");
  cl_uint argument = 0;
  status = clSetKernelArg(kernel, argument++, sizeof(input_buffer), &input_buffer);
  const cl_mem transformed_buffer = transformed->buffer;
  if (status == CL_SUCCESS)
    status = clSetKernelArg(kernel, argument++, sizeof(transformed_buffer),
                            &transformed_buffer);
  if (status == CL_SUCCESS && has_bias)
    status = clSetKernelArg(kernel, argument++, sizeof(bias_buffer), &bias_buffer);
  if (status == CL_SUCCESS)
    status = clSetKernelArg(kernel, argument++, sizeof(output_buffer), &output_buffer);
  const std::size_t local = 128;
  const std::size_t global = tile_groups * channel_groups * local;
  if (status == CL_SUCCESS)
    status = profiled_kernel(runtime, kernel, 1, nullptr, &global, &local, 0,
                             nullptr, nullptr);
  clReleaseKernel(kernel);
  if (status != CL_SUCCESS)
    throw std::runtime_error("Winograd conv enqueue failed");
  ++runtime.conv_profile.calls;
  return true;
}

}  // namespace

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
                    bool apply_silu) {
  if (!input || !weights || !output || batches == 0 || input_channels == 0 ||
      output_channels == 0 || groups == 0 ||
      input_channels % groups != 0 || output_channels % groups != 0 ||
      input_height == 0 || input_width == 0 || output_height == 0 ||
      output_width == 0 || kernel_height == 0 || kernel_width == 0 ||
      stride_height == 0 || stride_width == 0 || dilation_height == 0 ||
      dilation_width == 0) {
    throw std::invalid_argument("Invalid OpenCL Conv2D dimensions");
  }
  const auto product = [](std::initializer_list<std::size_t> dims) {
    std::size_t result = 1;
    for (const auto dim : dims) {
      if (dim > std::numeric_limits<std::size_t>::max() / result) {
        throw std::invalid_argument("OpenCL Conv2D tensor size overflow");
      }
      result *= dim;
    }
    return result;
  };
  const std::size_t input_count =
      product({batches, input_channels, input_height, input_width});
  const std::size_t weight_count =
      product({output_channels, input_channels / groups, kernel_height,
               kernel_width});
  const std::size_t output_count =
      product({batches, output_channels, output_height, output_width});
  const std::size_t blocks_x = (output_width + 3) / 4;
  const char* winograd_setting = std::getenv("OPENCL_EP_WINOGRAD");
  if (device.resident && !device.quantized && winograd_setting &&
      std::string(winograd_setting) != "0" && batches == 1 && groups == 1 &&
      kernel_height == 3 && kernel_width == 3 && stride_height == 1 &&
      stride_width == 1 && dilation_height == 1 && dilation_width == 1 &&
      pad_top == 1 && pad_left == 1 && output_channels % 8 == 0 &&
      input_count <= INT32_MAX && weight_count <= INT32_MAX &&
      output_count <= INT32_MAX) {
    winograd_conv2d(device, input, weights, bias, output, input_channels,
                    output_channels, input_height, input_width, output_height,
                    output_width, apply_silu);
    return;
  }
  const char* pointwise_setting =
      std::getenv("OPENCL_EP_CONV_POINTWISE");
  const bool pointwise_tiled_enabled =
      pointwise_setting == nullptr || std::string(pointwise_setting) != "0";
  const bool pointwise_tiled =
      pointwise_tiled_enabled &&
      kernel_height == 1 && kernel_width == 1 && groups == 1 &&
      stride_width == 1 && dilation_height == 1 && dilation_width == 1;
  const char* channel_tile_setting =
      std::getenv("OPENCL_EP_CONV_CHANNEL_TILE");
  const bool channel_tiled =
      channel_tile_setting != nullptr &&
      std::string(channel_tile_setting) == "1" && groups == 1 &&
      output_channels >= 4 && (kernel_height > 1 || kernel_width > 1);
  const auto* spatial_setting = std::getenv("OPENCL_EP_SPATIAL");
  const bool spatial_shape = device.resident && (!spatial_setting || *spatial_setting != '0') &&
      groups == 1 && batches == 1 && output_channels % 4 == 0 &&
      kernel_width == 3 && kernel_height == 3 && dilation_height == 1 &&
      dilation_width == 1 && pad_top == 1 && pad_left == 1 &&
      stride_width == stride_height && stride_width <= 2 &&
      (input_width-1)/stride_width+1 == output_width && (input_height-1)/stride_height+1 == output_height &&
      input_count <= INT32_MAX && weight_count <= INT32_MAX;
  const bool spatial = spatial_shape && output_width % 4 == 0 &&
      input_width == output_width * stride_width && input_height == output_height * stride_height;
  const bool use_channel_tiled = pointwise_tiled || channel_tiled || spatial;
  const auto* flat_setting = std::getenv("OPENCL_EP_FLAT");
  const bool flat = device.resident && pointwise_tiled && flat_setting && *flat_setting != '0' &&
      batches == 1 && stride_height == 1 && pad_top == 0 && pad_left == 0 &&
      input_width == output_width && input_height == output_height &&
      output_width % 4 == 0 && output_channels % 8 == 0 &&
      input_count <= UINT32_MAX && weight_count <= UINT32_MAX;
  const auto* gemm_setting = std::getenv("OPENCL_EP_GEMM");
  const auto* spatial_min_k_setting = std::getenv("OPENCL_EP_SPATIAL_MIN_K");
  // Deep 3x3 layers looked much faster with the sliding-window kernel while
  // the machine was throttled, but isolated measurements in a normal state are
  // neutral (-1.5% on the RTX, 0% on the Iris) and negative on the 5090, so
  // this stays opt-in via OPENCL_EP_SPATIAL_MIN_K.
  const std::size_t spatial_min_k = spatial_min_k_setting
      ? static_cast<std::size_t>(std::atoi(spatial_min_k_setting))
      : 0u;
  // Per-layer traces show the sliding-window kernel winning only on tiny
  // layers, where the GEMM launches very few workgroups.
  const auto* spatial_groups_setting =
      std::getenv("OPENCL_EP_SPATIAL_MAX_GROUPS");
  const std::size_t spatial_max_groups = spatial_groups_setting
      ? static_cast<std::size_t>(std::atoi(spatial_groups_setting))
      : 0u;
  const bool use_gemm = !gemm_setting || (*gemm_setting == '1' ||
      (pointwise_tiled && *gemm_setting == 'p') || (spatial && *gemm_setting == 's'));
  const auto* wide_setting = std::getenv("OPENCL_EP_WIDE");
  const auto* rows_setting = std::getenv("OPENCL_EP_ROWS");
  // Wider channel tiles reduce weight reloads; Intel's 96 CUs lose
  // occupancy with the larger register footprint.
  const bool rows32 = rows_setting && std::string(rows_setting) == "32" &&
      output_channels % 256 == 0;
  const bool rows16 = output_channels % 128 == 0 &&
      (rows_setting ? std::string(rows_setting) == "16" : device.vendor_id == 0x10de);
  const int rows = rows32 ? 32 : rows16 ? 16
      : (rows_setting && std::string(rows_setting) == "2") ? 2
      : (!wide_setting || *wide_setting != '0') && output_channels % 64 == 0 ? 8 : 4;
  const bool blocked = device.blocked_sums && weight_count / output_channels > 128;
  const unsigned block_k = output_height * output_width <= 64 ? 256 : 128;
  const std::size_t output_channel_tiles = flat ? output_channels / 8 : (output_channels + 3) / 4;
  const std::size_t work_count =
      use_channel_tiled
          ? product({batches, output_channel_tiles, output_height, blocks_x})
          : product({batches, output_channels, output_height, blocks_x});
  if (output_count > std::numeric_limits<cl_uint>::max() ||
      work_count > std::numeric_limits<cl_uint>::max()) {
    throw std::invalid_argument("OpenCL Conv2D output is too large");
  }
  const auto* tile_pos_setting = std::getenv("OPENCL_EP_TILE_POS");
  int tile_pos = 64;
  if (tile_pos_setting) {
    if (std::strcmp(tile_pos_setting, "128") == 0) tile_pos = 128;
    else if (std::strcmp(tile_pos_setting, "32") == 0) tile_pos = 32;
  }
  const int tile_lanes = tile_pos * 2;
  const std::size_t gemm_channel_groups = output_channels / (rows * 8);
  const bool prefer_spatial =
      spatial_shape && !device.quantized &&
      ((spatial_min_k != 0 &&
        weight_count / output_channels >= spatial_min_k) ||
       (spatial_max_groups != 0 &&
        ((output_height * output_width + tile_pos - 1) / tile_pos) *
                gemm_channel_groups <= spatial_max_groups));
  const auto max_group = device_value<std::size_t>(device.device, CL_DEVICE_MAX_WORK_GROUP_SIZE);
  const auto max_dims = device_value<cl_uint>(device.device, CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS);
  std::vector<std::size_t> max_items(max_dims);
  const bool item_limits_ok = max_dims != 0 && clGetDeviceInfo(
      device.device, CL_DEVICE_MAX_WORK_ITEM_SIZES,
      max_items.size() * sizeof(std::size_t), max_items.data(), nullptr) == CL_SUCCESS;
  const auto local_memory = device_value<cl_ulong>(device.device, CL_DEVICE_LOCAL_MEM_SIZE);
  // Conservatively budget the requested depth and optional double buffering.
  const auto* depth_option = std::getenv("OPENCL_EP_TILE_K");
  const unsigned max_depth = depth_option && std::strcmp(depth_option, "32") == 0 ? 32 :
      depth_option && std::strcmp(depth_option, "16") == 0 ? 16 : 8;
  const auto* pipeline_option = std::getenv("OPENCL_EP_PIPELINE");
  const unsigned stages = pipeline_option && std::string(pipeline_option) != "0" ? 2 : 1;
  const auto required_local = static_cast<cl_ulong>(max_depth) *
      (tile_pos + rows * 8) * sizeof(float) * stages;
  const bool gemm = device.resident && use_gemm && !prefer_spatial &&
      item_limits_ok && static_cast<std::size_t>(tile_lanes) <= max_group &&
      static_cast<std::size_t>(tile_lanes) <= max_items[0] && required_local <= local_memory &&
      (spatial_shape || (pointwise_tiled && stride_height == 1 && !pad_top && !pad_left &&
                   batches == 1 && input_width == output_width && input_height == output_height)) &&
      input_channels % 8 == 0 && output_channels % 32 == 0 &&
      input_count <= INT32_MAX && weight_count <= INT32_MAX && output_count <= INT32_MAX;
  int split_factor = 1;
  std::string reduce_source;
  std::ostringstream source;
  if (gemm) {
    const auto* depth_setting = std::getenv("OPENCL_EP_TILE_K");
    // Keep deeper tiles opt-in until the long-run NVIDIA fault is isolated.
    int requested = 8;
    if (depth_setting) {
      if (std::strcmp(depth_setting,"32")==0) requested=32;
      if (std::strcmp(depth_setting,"16")==0) requested=16;
      if (std::strcmp(depth_setting,"8")==0) requested=8;
      if (std::strcmp(depth_setting,"4")==0) requested=4;
      if (std::strcmp(depth_setting,"4")==0) requested=4;
    }
    int depth = input_channels % requested == 0 ? requested : 8;
    // The 512-channel 20x20 layer triggered a driver fault at depth 16
    // (nvlddmkm 153); keep it at 8 until the cause is understood.
    if (depth > 8 && input_channels >= 512 &&
        output_height * output_width <= 400)
      depth = 8;
    // Split-K across workgroups for layers that launch too few of them.
    const int k_total = static_cast<int>(weight_count / output_channels);
    const auto* split_setting = std::getenv("OPENCL_EP_SPLITK");
    int requested_split = 1;
    const bool auto_mode =
        !split_setting || std::string(split_setting) == "auto";
    if (auto_mode) {
      // "auto" applies the heuristic on any device; the default only on
      // large GPUs, where split-K measured 33% faster.
      if (split_setting != nullptr || device.compute_units >= 128) {
        const std::size_t groups =
            ((output_height * output_width + tile_pos - 1) / tile_pos) *
            (output_channels / (rows * 8));
        const char* target_setting = std::getenv("OPENCL_EP_SPLITK_TARGET");
        const std::size_t target = target_setting
            ? static_cast<std::size_t>(std::atoi(target_setting))
            : static_cast<std::size_t>(device.compute_units) * 4;
        requested_split = groups >= target ? 1 : groups * 2 >= target ? 2 : 4;
      }
    } else {
      requested_split = std::atoi(split_setting);
    }
    requested_split = std::max(1, std::min(4, requested_split));
    if (!blocked && requested_split > 1 && k_total % requested_split == 0 &&
        (k_total / requested_split) % depth == 0)
      split_factor = requested_split;
    const int split_k = split_factor;
    const int k_slice = k_total / split_k;
    const auto* pipeline_setting = std::getenv("OPENCL_EP_PIPELINE");
    const bool pipeline =
        split_k == 1 && pipeline_setting && std::string(pipeline_setting) != "0";
    const int cols = tile_pos / 4;
    const std::string next_k = "k+" + std::to_string(depth);
    // Implicit im2col: tile_lanes lanes stage a tile_pos-position tile and
    // 32, 64 or 128 channels of weights per K tile, without a global im2col buffer.
    source << "__kernel void conv2d(__global const float* x,__global const float* w,"
              "__global const float* b,__global float* y,ulong total){"
           << "const uint P=" << output_height * output_width
           << ",K=" << weight_count / output_channels
           << ",W=" << input_width << ",H=" << input_height
           << ",S=" << stride_width << ",OW=" << output_width << ";"
              "uint t=get_local_id(0),g=get_group_id(0),";
    if (split_k > 1)
      source << "sp=g%" << split_k << ",g2=g/" << split_k << ",";
    source << "base=" << (split_k > 1 ? "g2" : "g") << "%((P+"
           << tile_pos - 1 << ")/" << tile_pos << ")*" << tile_pos
           << ",oc=" << (split_k > 1 ? "g2" : "g") << "/((P+"
           << tile_pos - 1 << ")/" << tile_pos << ")*" << rows*8
           << ",r=t/" << cols << "*" << rows << ",col=t%" << cols
           << ",p=base+col*4,wr=t/" << depth << ",wk=t%" << depth << ";"
              "__local float X0[" << depth << "][" << tile_pos
           << "];__local float A0[" << rows*8 << "][" << depth << "];";
    if (pipeline)
      source << "__local float X1[" << depth << "][" << tile_pos
             << "];__local float A1[" << rows*8 << "][" << depth << "];";
    for (int c = 0; c < rows; ++c) source << "float4 a" << c << "=0.f;";
    if (blocked) {
      for (int c=0;c<rows;++c) source << "float4 sum" << c << "=0.f;";
    }
    const auto emit_weights = [&](const char* target, const std::string& k) {
      for (int offset = 0; offset < rows*8; offset += tile_lanes/depth)
        source << "if(" << offset << "+wr<" << rows*8 << ")"
               << target << "[" << offset << "+wr][wk]=w[(oc+" << offset
               << "+wr)*K+" << k << "+wk];";
    };
    const auto emit_input = [&](const char* target, const std::string& k) {
      source << "\n#pragma unroll\nfor(uint xi=t/" << cols << ";xi<" << depth
             << ";xi+=8){uint j=" << k << "+xi;";
      if (spatial_shape && !spatial) {
        source << "for(uint d=0;d<4;++d){uint u=p+d;"
                  "uint iy=u/OW*S+j%9/3-1,ix=u%OW*S+j%3-1;"
               << target << "[xi][col*4+d]=(iy<H&&ix<W&&u<P)?x[(j/9*H+iy)*W+ix]:0.f;}";
      } else if (spatial) {
        source << "uint iy=p/(W/S)*S+j%9/3-1,ix=p%(W/S)*S+j%3-1;"
                  "uint row=(j/9*H+iy)*W;"
                  "for(uint d=0;d<4;++d){uint u=ix+d*S;"
               << target << "[xi][col*4+d]=(iy<H&&u<W&&p<P)?x[row+u]:0.0f;}";
      } else {
        if (output_height * output_width % 4 == 0)
          source << "vstore4(p<P?vload4(0,x+j*P+p):(float4)(0.0f),0," << target
                 << "[xi]+col*4);";
        else
          source << "for(uint d=0;d<4;++d)" << target
                 << "[xi][col*4+d]=p+d<P?x[j*P+p+d]:0.0f;";
      }
      source << "}";
    };
    const auto emit_accumulate = [&](const char* x, const char* a) {
      source << "\n#pragma unroll\nfor(uint i=0;i<" << depth << ";++i){"
                "float4 v=vload4(0," << x << "[i]+col*4);";
      for (int c=0;c<rows;++c)
        source << "a" << c << "=fma(v,(float4)(" << a << "[r+" << c
               << "][i]),a" << c << ");";
      source << "}";
    };
    const auto emit_block_flush = [&] {
      source << "if((" << next_k << ")%" << block_k << "==0||" << next_k
             << "==K){";
      for (int c=0;c<rows;++c)
        source << "sum" << c << "+=a" << c << ";a" << c << "=0.f;";
      source << "}";
    };
    if (pipeline) {
      emit_weights("A0", "0u");
      emit_input("X0", "0u");
      source << "for(uint k=0,ph=0;k<K;k+=" << depth << ",ph^=1){"
                "barrier(CLK_LOCAL_MEM_FENCE);if(" << next_k << "<K){if(ph==0){";
      emit_weights("A1", next_k);
      emit_input("X1", next_k);
      source << "}else{";
      emit_weights("A0", next_k);
      emit_input("X0", next_k);
      source << "}}if(ph==0){";
      emit_accumulate("X0", "A0");
      source << "}else{";
      emit_accumulate("X1", "A1");
      source << "}";
      if (blocked) emit_block_flush();
      source << "}";
    } else {
      if (split_k > 1)
        source << "for(uint k=sp*" << k_slice << ";k<(sp+1)*" << k_slice
               << ";k+=" << depth << "){";
      else
        source << "for(uint k=0;k<K;k+=" << depth << "){";
      emit_weights("A0", "k");
      emit_input("X0", "k");
      source << "barrier(CLK_LOCAL_MEM_FENCE);";
      emit_accumulate("X0", "A0");
      source << "barrier(CLK_LOCAL_MEM_FENCE);";
      if (blocked) emit_block_flush();
      source << "}";
    }
    source << "uint pos=base+col*4;";
    for (int c = 0; c < rows; ++c) {
      if (blocked) source << "a" << c << "=sum" << c << ";";
      if (split_k > 1) {
        // No bias or SiLU here: the reduction applies them once.
        if (output_height * output_width % 4 == 0)
          source << "if(pos<P)vstore4(a" << c << ",0,y+sp*" << output_count
                 << "u+(oc+r+" << c << ")*P+pos);";
        else
          source << "for(uint d=0;d<4;++d)if(pos+d<P)y[sp*" << output_count
                 << "u+(oc+r+" << c << ")*P+pos+d]=a" << c << "[d];";
      } else {
        source << "a" << c << "+=b[oc+r+" << c << "];";
        if (apply_silu) source << "a" << c << "/=(1.0f+exp(-a" << c << "));";
        if (output_height * output_width % 4 == 0)
          source << "if(pos<P)vstore4(a" << c << ",0,y+(oc+r+" << c << ")*P+pos);";
        else
          source << "for(uint d=0;d<4;++d)if(pos+d<P)y[(oc+r+" << c << ")*P+pos+d]=a" << c << "[d];";
      }
    }
    if (split_k > 1) {
      std::ostringstream reduce;
      reduce << "__kernel void reduce(__global const float* part,"
                "__global const float* b,__global float* y){"
             << "uint i=get_global_id(0),P=" << output_height * output_width
             << ",OC=" << output_channels << ";float v=part[i];"
             << "for(uint s=1;s<" << split_k << ";++s)v+=part[s*OC*P+i];"
                "v+=b[(i/P)%OC];";
      if (apply_silu) reduce << "v/=(1.f+exp(-v));";
      reduce << "y[i]=v;}";
      reduce_source = reduce.str();
    }
    source << "}";
  } else if (flat) {
    source << "__kernel void conv2d(__global const float* x,__global const float* w,"
              "__global const float* b,__global float* y,ulong total){"
              "uint id=get_global_id(0);if(id>=total)return;"
           << "const uint P=" << output_height * output_width << ",C=" << input_channels
           << ";uint pos=id%(P/4)*4,oc=id/(P/4)*8;";
    for (int c = 0; c < 8; ++c)
      source << "float4 a" << c << "=b[oc+" << c << "];";
    source << "for(uint ic=0;ic<C;++ic){float4 v=vload4(0,x+ic*P+pos);";
    for (int c = 0; c < 8; ++c)
      source << "a" << c << "=fma(v,(float4)(w[(oc+" << c << ")*C+ic]),a" << c << ");";
    source << "}";
    for (int c = 0; c < 8; ++c) {
      if (apply_silu) source << "a" << c << "/=(1.0f+exp(-a" << c << "));";
      source << "vstore4(a" << c << ",0,y+(oc+" << c << ")*P+pos);";
    }
    source << "}";
  } else if (spatial) {
    // Four adjacent outputs share a row window. Shift registers instead of
    // reloading the overlapping columns for every filter tap and channel.
    source << "__kernel void conv2d(__global const float* x,__global const float* w,"
              "__global const float* b,__global float* y,ulong total){"
              "uint id=get_global_id(0);if(id>=total)return;"
           << "const uint W=" << input_width << ",H=" << input_height
           << ",C=" << input_channels << ",S=" << stride_width
           << ",B=" << blocks_x << ",P=" << output_width * output_height << ";"
              "uint ox=id%B*4,oy=id/B%(H/S),oc=id/(P/4)*4;"
              "uint ix=ox*S;float4 a0=0.f,a1=0.f,a2=0.f,a3=0.f;"
              "for(uint ic=0;ic<C;++ic){for(uint ky=0;ky<3;++ky){"
              "uint iy=oy*S+ky-1;if(iy>=H)continue;"
              "__global const float* row=x+(ic*H+iy)*W+ix;"
              "float left=ix?row[-1]:0.0f;";
    if (stride_width == 1) {
      source << "float4 v1=vload4(0,row);float right=ix+4<W?row[4]:0.0f;"
                "float4 v0=(float4)(left,v1.xyz),v2=(float4)(v1.yzw,right);";
    } else {
      source << "float8 p=vload8(0,row);float4 v1=p.even,v2=p.odd;"
                "float4 v0=(float4)(left,v2.xyz);";
    }
    for (int c = 0; c < 4; ++c) {
      source << "{float3 wt=vload3(0,w+((oc+" << c << ")*C+ic)*9+ky*3);";
      for (int k = 0; k < 3; ++k)
        source << "a" << c << "=fma(v" << k << ",(float4)(wt.s" << k << "),a" << c << ");";
      source << "}";
    }
    source << "}}";
    for (int c = 0; c < 4; ++c) {
      source << "a" << c << "+=b[oc+" << c << "];";
      if (apply_silu) source << "a" << c << "/=(1.0f+exp(-a" << c << "));";
      source << "vstore4(a" << c << ",0,y+(oc+" << c << ")*P+oy*(W/S)+ox);";
    }
    source << "}";
  } else if (use_channel_tiled) {
    source << "__kernel void conv2d(__global const float* x,"
              "__global const float* w,__global const float* b,"
              "__global float* y,ulong total){"
              "size_t gid=get_global_id(0);if(gid>=total)return;"
            << "ulong ow=" << output_width << "UL,oh=" << output_height
            << "UL,iw=" << input_width << "UL,ih=" << input_height
            << "UL,icn=" << input_channels << "UL,ocn=" << output_channels
            << "UL,khn=" << kernel_height << "UL,kwn=" << kernel_width
            << "UL,blocks=" << blocks_x << "UL,octiles="
            << output_channel_tiles << "UL;ulong bx=gid%blocks;"
               "ulong oy=(gid/blocks)%oh;"
               "ulong oct=(gid/(blocks*oh))%octiles;"
               "ulong n=gid/(blocks*oh*octiles);ulong ox=bx*4,oc0=oct*4;"
               "long iy0=(long)(oy*"
            << stride_height << "UL)-(long)" << pad_top
            << "UL;float4 a0=(float4)(oc0<ocn?b[oc0]:0.0f);"
               "float4 a1=(float4)(oc0+1<ocn?b[oc0+1]:0.0f);"
               "float4 a2=(float4)(oc0+2<ocn?b[oc0+2]:0.0f);"
               "float4 a3=(float4)(oc0+3<ocn?b[oc0+3]:0.0f);"
               "for(ulong ic=0;ic<icn;++ic){for(ulong ky=0;ky<khn;++ky){"
               "long iy=iy0+(long)(ky*"
            << dilation_height << "UL);if(iy<0||iy>=(long)ih)continue;"
               "for(ulong kx=0;kx<kwn;++kx){float4 v=(float4)(0.0f);"
               "long ix0=(long)(ox*"
            << stride_width << "UL)-(long)" << pad_left
            << "UL+(long)(kx*" << dilation_width
            << "UL);ulong xi=((n*icn+ic)*ih+(ulong)iy)*iw+(ulong)ix0;";
    if (stride_width == 1) {
      source << "if(ox+3<ow&&ix0>=0&&ix0+3<(long)iw&&(xi&3UL)==0){"
                "v=vload4(0,x+xi);}else{";
    }
    for (std::size_t lane = 0; lane < 4; ++lane) {
      source << "if(ox+" << lane
             << "<ow){long ix=ix0+(long)(" << lane << "UL*"
             << stride_width
             << "UL);if(ix>=0&&ix<(long)iw){ulong idx=((n*icn+ic)*ih+"
                 "(ulong)iy)*iw+(ulong)ix;v.s"
             << lane << "=x[idx];}}";
    }
    if (stride_width == 1) source << "}";
    for (std::size_t channel = 0; channel < 4; ++channel) {
      source << "if(oc0+" << channel
             << "<ocn){float wt" << channel
             << "=w[(((oc0+" << channel << ")*icn+ic)*khn+ky)*kwn+kx];a"
             << channel
             << "=fma(v,(float4)(wt" << channel << "),a" << channel
             << ");}";
    }
    source << "}}}";
    if (apply_silu) {
      for (std::size_t channel = 0; channel < 4; ++channel) {
        source << "a" << channel << "=a" << channel
               << "/((float4)(1.0f)+exp(-a" << channel << "));";
      }
    }
    for (std::size_t channel = 0; channel < 4; ++channel) {
      source << "if(oc0+" << channel << "<ocn){";
      for (std::size_t lane = 0; lane < 4; ++lane) {
        source << "if(ox+" << lane
               << "<ow){ulong yi=((n*ocn+oc0+" << channel
               << ")*oh+oy)*ow+ox+" << lane << ";y[yi]=a" << channel
               << ".s" << lane << ";}";
      }
      source << "}";
    }
    source << "}";
  } else {
  source << "__kernel void conv2d(__global const float* x,"
             "__global const float* w,__global const float* b,"
             "__global float* y,ulong total){"
            "size_t gid=get_global_id(0);if(gid>=total)return;"
         << "ulong ow=" << output_width << "UL,oh=" << output_height
         << "UL,ocn=" << output_channels << "UL,iw=" << input_width
         << "UL,ih=" << input_height << "UL,icn=" << input_channels
         << "UL,icpg=" << input_channels / groups << "UL,ocpg="
          << output_channels / groups << "UL,kh_n=" << kernel_height
          << "UL,kw_n=" << kernel_width << "UL,blocks=" << blocks_x
          << "UL;ulong block_x=gid%blocks;ulong ox=block_x*4;"
             "ulong oy=(gid/blocks)%oh;ulong oc=(gid/(blocks*oh))%ocn;"
             "ulong n=gid/(blocks*oh*ocn);ulong group=oc/ocpg;"
             "long iy0=(long)(oy*"
          << stride_height << "UL)-(long)" << pad_top
          << "UL;float4 acc=(float4)(0.f);for(ulong ic=0;ic<icpg;++ic){"
             "ulong global_ic=group*icpg+ic;for(ulong ky=0;ky<kh_n;++ky){"
             "long iy=iy0+(long)(ky*"
          << dilation_height
          << "UL);if(iy<0||iy>=(long)ih)continue;for(ulong kx=0;kx<kw_n;++kx){"
             "long ix0=(long)(ox*"
          << stride_width << "UL)-(long)" << pad_left
          << "UL+(long)(kx*" << dilation_width
          << "UL);ulong wi=((oc*icpg+ic)*kh_n+ky)*kw_n+kx;"
             "float4 values=(float4)(0.0f);";
   if (stride_width == 1) {
     source << "ulong xi=((n*icn+global_ic)*ih+(ulong)iy)*iw+(ulong)ix0;"
               "if(ox+3<ow&&ix0>=0&&ix0+3<(long)iw&&(xi&3UL)==0){"
               "values=vload4(0,x+xi);}else{";
  }
  for (size_t lane = 0; lane < 4; ++lane) {
    source << "if(ox+" << lane << "<ow){long ix_lane" << lane
           << "=ix0+(long)(" << lane << "UL*" << stride_width
           << "UL);if(ix_lane" << lane << ">=0&&ix_lane" << lane
           << "<(long)iw){ulong xi_lane" << lane
           << "=((n*icn+global_ic)*ih+(ulong)iy)*iw+(ulong)ix_lane"
           << lane << ";values.s" << lane << "=x[xi_lane" << lane
           << "];}}";
  }
  if (stride_width == 1) source << "}";
  source << "acc=fma(values,(float4)(w[wi]),acc);}}}acc+=b[oc];"
         << (apply_silu ? "acc=acc/(1.0f+exp(-acc));" : "");
  for (size_t lane = 0; lane < 4; ++lane) {
    source << "if(ox+" << lane << "<ow){ulong yi=((n*ocn+oc)*oh+oy)*ow+ox+"
           << lane << ";y[yi]=acc.s" << lane << ";}";
   }
   source << "}";
  }
  const std::string kernel_source = source.str();
  auto& cache = runtime_cache();
  std::lock_guard<std::mutex> lock(cache.mutex);
  auto& runtime = cache.for_device(device);
  const cl_program program =
      cache.program_for(runtime, device, kernel_source);
  cl_int status = CL_SUCCESS;
  cl_kernel kernel =
      runtime.kernel_for(program, kernel_source, "conv2d", &status);
  const std::size_t input_bytes = input_count * sizeof(float);
  const std::size_t weight_bytes = weight_count * sizeof(float);
  const std::size_t bias_bytes = output_channels * sizeof(float);
  const std::size_t output_bytes = output_count * sizeof(float);
  std::vector<float> zero_bias;
  if (bias == nullptr) {
    zero_bias.assign(output_channels, 0.0F);
    bias = zero_bias.data();
  }
  bool input_staged = false;
  bool weight_staged = false;
  bool bias_staged = false;
  bool output_staged = false;
  const auto conv_tensor_buffer = [&](const void* data, std::size_t bytes,
                                      bool& staged) -> cl_mem {
    if (status != CL_SUCCESS) return nullptr;
    if (!device.resident)
      return runtime.tensor_buffer(device, data, bytes, &status);
    const auto handle = static_cast<cl_mem>(const_cast<void*>(data));
    const auto found = runtime.resident_sizes.find(handle);
    if (found != runtime.resident_sizes.end() && found->second >= bytes)
      return handle;
    // ORT may provide host-owned tensors at partition boundaries. They are
    // not cl_mem handles; stage them instead of passing their address to CL.
    staged = true;
    return runtime.acquire_buffer(bytes, &status);
  };
  cl_mem input_buffer = conv_tensor_buffer(input, input_bytes, input_staged);
  bool weight_persistent = device.resident;
  bool weight_recyclable = false;
  cl_mem weight_buffer =
      status == CL_SUCCESS
          ? device.resident ? conv_tensor_buffer(weights, weight_bytes, weight_staged)
          : runtime.constant_buffer(weights, weight_bytes, &status,
                                    &weight_persistent, &weight_recyclable)
          : nullptr;
  if (weight_staged) weight_persistent = false;
  const bool borrowed_bias = device.resident && zero_bias.empty();
  bool bias_persistent = borrowed_bias;
  bool bias_recyclable = false;
  cl_mem bias_buffer =
      status == CL_SUCCESS
          ? borrowed_bias ? conv_tensor_buffer(bias, bias_bytes, bias_staged)
          : runtime.constant_buffer(bias, bias_bytes, &status,
                                    &bias_persistent, &bias_recyclable)
          : nullptr;
  if (bias_staged) bias_persistent = false;
  cl_mem output_buffer =
      status == CL_SUCCESS
          ? conv_tensor_buffer(output, output_bytes, output_staged)
          : nullptr;
  const std::size_t partial_bytes =
      static_cast<std::size_t>(split_factor) * output_bytes;
  cl_mem partial_buffer = nullptr;
  if (status == CL_SUCCESS && split_factor > 1)
    partial_buffer = runtime.acquire_buffer(partial_bytes, &status);
  cl_event upload_event = nullptr;
  cl_event kernel_event = nullptr;
  cl_event download_event = nullptr;
  const auto cleanup = [&] {
    if (partial_buffer) runtime.recycle_buffer(partial_buffer, partial_bytes);
    if (runtime.async_uploads && status != CL_SUCCESS) {
      clFinish(runtime.queue);
      collect_kernel_profiles(runtime);
    }
    if (download_event) clReleaseEvent(download_event);
    if (kernel_event) clReleaseEvent(kernel_event);
    if (upload_event) clReleaseEvent(upload_event);
    runtime.recycle_buffer(output_buffer, output_bytes);
    if (!bias_persistent) {
      if (bias_recyclable) runtime.recycle_buffer(bias_buffer, bias_bytes);
      else if (bias_buffer) clReleaseMemObject(bias_buffer);
    }
    if (!weight_persistent) {
      if (weight_recyclable) runtime.recycle_buffer(weight_buffer, weight_bytes);
      else if (weight_buffer) clReleaseMemObject(weight_buffer);
    }
    runtime.recycle_buffer(input_buffer, input_bytes);
    if (kernel) clReleaseKernel(kernel);
  };
  if (status != CL_SUCCESS || !kernel || !input_buffer || !weight_buffer ||
      !bias_buffer || !output_buffer ||
      (split_factor > 1 && !partial_buffer)) {
    cleanup();
    std::ostringstream message;
    message << "OpenCL Conv2D kernel/buffer setup failed: status=" << status
            << " kernel=" << (kernel != nullptr)
            << " input=" << (input_buffer != nullptr)
            << " weight=" << (weight_buffer != nullptr)
            << " bias=" << (bias_buffer != nullptr)
            << " output=" << (output_buffer != nullptr);
    throw std::runtime_error(message.str());
  }
  status = clSetKernelArg(kernel, 0, sizeof(input_buffer), &input_buffer);
  if (status == CL_SUCCESS)
    status = clSetKernelArg(kernel, 1, sizeof(weight_buffer), &weight_buffer);
  if (status == CL_SUCCESS)
    status = clSetKernelArg(kernel, 2, sizeof(bias_buffer), &bias_buffer);
  const cl_mem kernel_output = partial_buffer ? partial_buffer : output_buffer;
  if (status == CL_SUCCESS)
    status = clSetKernelArg(kernel, 3, sizeof(kernel_output), &kernel_output);
  const cl_ulong total = static_cast<cl_ulong>(work_count);
  if (status == CL_SUCCESS)
    status = clSetKernelArg(kernel, 4, sizeof(total), &total);
  const auto upload_start = std::chrono::steady_clock::now();
  if (status == CL_SUCCESS && weight_staged)
    status = profiled_write(runtime, weight_buffer, CL_TRUE, 0,
                            weight_bytes, weights, 0, nullptr, nullptr);
  if (status == CL_SUCCESS && bias_staged)
    status = profiled_write(runtime, bias_buffer, CL_TRUE, 0,
                            bias_bytes, bias, 0, nullptr, nullptr);
  const bool upload_input = !device.resident || input_staged;
  if (status == CL_SUCCESS && upload_input)
    status = profiled_write(runtime, input_buffer, CL_TRUE, 0,
                                  input_bytes, input, 0, nullptr, &upload_event);
  const auto upload_end = std::chrono::steady_clock::now();
  const std::size_t local = gemm ? std::size_t(tile_lanes) : 128;
  const std::size_t global = gemm
      ? ((output_height * output_width + tile_pos - 1) / tile_pos) *
            (output_channels / (rows * 8)) * local *
            static_cast<std::size_t>(split_factor)
      : work_count;
  const char* trace_setting = std::getenv("OPENCL_EP_TRACE_KERNELS");
  const bool trace =
      trace_setting != nullptr && std::string(trace_setting) == "1";
  if (status == CL_SUCCESS)
    status = profiled_kernel(runtime, kernel, 1, nullptr, &global,
                            gemm ? &local : nullptr, 0, nullptr,
                            trace ? &kernel_event
                                  : (device.resident ? nullptr : &kernel_event));
  if (trace && kernel_event != nullptr) {
    if (clWaitForEvents(1, &kernel_event) == CL_SUCCESS) {
      cl_ulong private_bytes = 0;
      clGetKernelWorkGroupInfo(kernel, runtime.device_id,
                               CL_KERNEL_PRIVATE_MEM_SIZE,
                               sizeof(private_bytes), &private_bytes, nullptr);
      std::string signature = source.str();
      const auto begin = signature.find("const uint");
      if (begin != std::string::npos) {
        const auto end = signature.find(';', begin);
        signature = signature.substr(
            begin, end == std::string::npos ? 140 : end - begin);
      } else if (signature.size() > 140) {
        signature.resize(140);
      }
      for (char& c : signature)
        if (c == '\n' || c == '\r') c = ' ';
      std::fprintf(stderr,
                   "CONV global=%zu local=%zu priv=%llu ms=%.3f oc=%zu %s\n", global,
                   local, static_cast<unsigned long long>(private_bytes),
                   static_cast<double>(event_duration_ns(kernel_event)) / 1e6,
                   output_channels, signature.c_str());
    }
  }
  if (!trace && device.resident && runtime.profiling_enabled &&
      status == CL_SUCCESS)
    runtime.pending_kernel_events.back().second = 1;
  if (status == CL_SUCCESS && split_factor > 1) {
    const cl_program reduce_program =
        cache.program_for(runtime, device, reduce_source);
    cl_kernel reduce_kernel =
        runtime.kernel_for(reduce_program, reduce_source, "reduce", &status);
    if (reduce_kernel) {
      const cl_mem partial_arg = partial_buffer;
      status = clSetKernelArg(reduce_kernel, 0, sizeof(partial_arg), &partial_arg);
      if (status == CL_SUCCESS)
        status = clSetKernelArg(reduce_kernel, 1, sizeof(bias_buffer), &bias_buffer);
      if (status == CL_SUCCESS)
        status = clSetKernelArg(reduce_kernel, 2, sizeof(output_buffer), &output_buffer);
      const std::size_t reduce_global = output_count;
      if (status == CL_SUCCESS)
        status = profiled_kernel(runtime, reduce_kernel, 1, nullptr,
                                 &reduce_global, nullptr, 0, nullptr, nullptr);
      clReleaseKernel(reduce_kernel);
    }
  }
  const auto download_start = std::chrono::steady_clock::now();
  const bool download_output = !device.resident || output_staged;
  if (status == CL_SUCCESS && download_output)
    status = profiled_read(runtime, output_buffer, CL_TRUE, 0,
                                  output_bytes, output, 0, nullptr,
                                  &download_event);
  const auto download_end = std::chrono::steady_clock::now();
  if (status == CL_SUCCESS) {
    ++runtime.conv_profile.calls;
    if (pointwise_tiled) ++runtime.conv_profile.pointwise_calls;
    const uint64_t upload_ns = upload_event ? event_duration_ns(upload_event) : 0;
    runtime.conv_profile.upload_device_ns += upload_ns;
    if (runtime.async_uploads) runtime.profile.upload_device_ns += upload_ns;
    const uint64_t kernel_ns = event_duration_ns(kernel_event);
    runtime.conv_profile.kernel_device_ns += kernel_ns;
    runtime.profile.kernel_device_ns += kernel_ns;
    if (download_event)
      runtime.conv_profile.download_device_ns +=
          event_duration_ns(download_event);
    runtime.conv_profile.upload_host_blocking_ns += static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(upload_end -
                                                              upload_start)
            .count());
    runtime.conv_profile.download_host_blocking_ns += static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(download_end -
                                                              download_start)
            .count());
  }
  cleanup();
  if (status != CL_SUCCESS) {
    throw std::runtime_error("OpenCL Conv2D execution failed");
  }
}

}  // namespace opencl_ep
