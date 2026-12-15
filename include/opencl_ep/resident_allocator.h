#pragma once

#include "onnxruntime_c_api.h"
#include "opencl_ep/opencl_runtime.h"

#include <utility>

namespace opencl_ep {

// Opaque OpenCL handles require ORT memory patterns to be disabled.
struct ResidentAllocator final : OrtAllocator {
  ResidentAllocator(const OrtMemoryInfo* memory_info, DeviceInfo gpu)
      : OrtAllocator{}, info(memory_info), device(std::move(gpu)) {
    version = ORT_API_VERSION;
    Alloc = allocate;
    Free = release;
    Info = get_info;
    Reserve = allocate;
  }

  static void* ORT_API_CALL allocate(OrtAllocator* base, size_t size) noexcept {
    // ORT expects a valid handle even for empty tensors, while
    // clCreateBuffer rejects a zero size.
    if (size == 0) size = 1;
    try {
      return allocate_resident_buffer(
          static_cast<ResidentAllocator*>(base)->device, size);
    } catch (...) {
      return nullptr;
    }
  }

  static void ORT_API_CALL release(OrtAllocator*, void* memory) noexcept {
    release_resident_buffer(static_cast<cl_mem>(memory));
  }

  static const OrtMemoryInfo* ORT_API_CALL get_info(
      const OrtAllocator* base) noexcept {
    return static_cast<const ResidentAllocator*>(base)->info;
  }

  const OrtMemoryInfo* info;
  DeviceInfo device;
};
}  // namespace opencl_ep
