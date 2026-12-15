#include "opencl_ep/resident_allocator.h"

#include <iostream>
#include <stdexcept>
#include <vector>

struct Buffer {
  cl_mem value{};
  ~Buffer() { opencl_ep::release_resident_buffer(value); }
};

int main() {
  try {
    std::vector<opencl_ep::DeviceInfo> gpus;
    for (const auto& device : opencl_ep::enumerate_devices()) {
      if ((device.type & CL_DEVICE_TYPE_GPU) &&
          (device.vendor_id == 0x8086 || device.vendor_id == 0x10de))
        gpus.push_back(device);
    }
    const opencl_ep::DeviceInfo* intel = nullptr;
    const opencl_ep::DeviceInfo* nvidia = nullptr;
    for (const auto& gpu : gpus) {
      if (gpu.vendor_id == 0x8086) intel = &gpu;
      if (gpu.vendor_id == 0x10de) nvidia = &gpu;
    }
    if (!intel || !nvidia) throw std::runtime_error("both GPUs are required");
    for (const auto* device : {nvidia, intel}) {
      const auto* other = device == nvidia ? intel : nvidia;
      const std::vector<float> input{1.0f, -2.0f, 3.5f, 0.0f};
      std::vector<float> output(input.size());
      const size_t bytes = input.size() * sizeof(float);
      opencl_ep::ResidentAllocator allocator(nullptr, *device);
      cl_ulong limit{};
      if (clGetDeviceInfo(device->device, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(limit),
                          &limit, nullptr) != CL_SUCCESS || !limit || limit >= SIZE_MAX)
        throw std::runtime_error("Invalid device allocation limit");
      if (allocator.Alloc(&allocator, static_cast<size_t>(limit) + 1) != nullptr)
        throw std::runtime_error("Allocation exceeding device limit accepted");
      if (allocator.Info(&allocator) != nullptr ||
          allocator.Reserve == nullptr)
        throw std::runtime_error("incorrect OrtAllocator callbacks");
      Buffer empty{static_cast<cl_mem>(allocator.Alloc(&allocator, 0))};
      if (!empty.value)
        throw std::runtime_error("empty tensor allocation returned null");
      Buffer buffer{static_cast<cl_mem>(allocator.Alloc(&allocator, bytes))};
      if (!buffer.value) throw std::runtime_error("OrtAllocator Alloc failed");
      opencl_ep::write_resident_buffer(*device, buffer.value, input.data(), bytes);
      opencl_ep::read_resident_buffer(*device, buffer.value, output.data(), bytes);
      if (output != input) throw std::runtime_error("round-trip mismatch");
      bool rejected_size = false;
      try {
        opencl_ep::read_resident_buffer(*device, buffer.value, output.data(),
                                        bytes + sizeof(float));
      } catch (const std::invalid_argument&) { rejected_size = true; }
      bool rejected_context = false;
      try {
        opencl_ep::read_resident_buffer(*other, buffer.value, output.data(), bytes);
      } catch (const std::invalid_argument&) { rejected_context = true; }
      if (!rejected_size || !rejected_context)
        throw std::runtime_error("unsafe transfer accepted");
      Buffer rhs{static_cast<cl_mem>(allocator.Alloc(&allocator, bytes))};
      Buffer intermediate{static_cast<cl_mem>(allocator.Alloc(&allocator, bytes))};
      Buffer result{static_cast<cl_mem>(allocator.Alloc(&allocator, bytes))};
      if (!rhs.value || !intermediate.value || !result.value)
        throw std::runtime_error("resident Add allocation failed");
      const std::vector<float> input_rhs{2.0f, 3.0f, -1.5f, 4.0f};
      opencl_ep::write_resident_buffer(*device, rhs.value, input_rhs.data(), bytes);
      opencl_ep::execute_resident_add(*device, buffer.value, rhs.value,
                                      intermediate.value, input.size());
      opencl_ep::execute_resident_add(*device, intermediate.value, rhs.value,
                                      result.value, input.size());
      opencl_ep::read_resident_buffer(*device, result.value, output.data(), bytes);
      for (size_t i = 0; i < input.size(); ++i) {
        if (output[i] != input[i] + 2.0f * input_rhs[i])
          throw std::runtime_error("resident Add chain mismatch");
      }
      bool add_cross_gpu_rejected = false;
      try {
        opencl_ep::execute_resident_add(*other, buffer.value, rhs.value,
                                        result.value, input.size());
      } catch (const std::invalid_argument&) { add_cross_gpu_rejected = true; }
      if (!add_cross_gpu_rejected)
        throw std::runtime_error("resident Add accepted cross-GPU buffers");
      allocator.Free(&allocator, buffer.value);
      buffer.value = nullptr;
      auto reserved = static_cast<cl_mem>(allocator.Reserve(&allocator, bytes));
      if (!reserved) throw std::runtime_error("OrtAllocator Reserve failed");
      allocator.Free(&allocator, reserved);
      std::cout << "PASS resident allocator vendor_id=0x" << std::hex
                << device->vendor_id << std::dec
                << " ort_callbacks=1 roundtrip=1 resident_add_chain=2"
                   " oversized_rejected=1 allocation_limit_checked=1"
                   " cross_gpu_rejected=1\n";
    }
  } catch (const std::exception& ex) {
    std::cerr << "resident allocator smoke failed: " << ex.what() << '\n';
    return 1;
  }
}
