#pragma once

#include "onnxruntime_cxx_api.h"
#include "opencl_ep/opencl_runtime.h"

#include <utility>

namespace opencl_ep {

// Boundary transfers for one registered OpenCL GPU.
struct ResidentTransfer final : OrtDataTransferImpl {
  ResidentTransfer(const OrtApi& api_in, const OrtEpApi& ep_api_in,
                   DeviceInfo device_in, uint32_t ort_device_id)
      : OrtDataTransferImpl{}, api(api_in), ep_api(ep_api_in),
        device(std::move(device_in)), device_id(ort_device_id) {
    ort_version_supported = ORT_API_VERSION;
    Release = release;
    CanCopy = can_copy;
    CopyTensors = copy_tensors;
  }

  bool is_ep_memory(const OrtMemoryDevice* memory) const {
    if (!memory) return false;
    const auto expected = (device.type & CL_DEVICE_TYPE_GPU) != 0
                              ? OrtMemoryInfoDeviceType_GPU
                              : OrtMemoryInfoDeviceType_CPU;
    return ep_api.MemoryDevice_GetDeviceType(memory) == expected &&
           ep_api.MemoryDevice_GetMemoryType(memory) == OrtDeviceMemoryType_DEFAULT &&
           ep_api.MemoryDevice_GetVendorId(memory) == device.vendor_id &&
           ep_api.MemoryDevice_GetDeviceId(memory) == device_id;
  }
  bool is_cpu(const OrtMemoryDevice* memory) const {
    return memory &&
           ep_api.MemoryDevice_GetDeviceType(memory) == OrtMemoryInfoDeviceType_CPU &&
           !is_ep_memory(memory);
  }
  static void ORT_API_CALL release(OrtDataTransferImpl* base) noexcept {
    delete static_cast<ResidentTransfer*>(base);
  }
  static bool ORT_API_CALL can_copy(const OrtDataTransferImpl* base,
                                    const OrtMemoryDevice* src,
                                    const OrtMemoryDevice* dst) noexcept {
    const auto& self = *static_cast<const ResidentTransfer*>(base);
    return (self.is_cpu(src) && self.is_ep_memory(dst)) ||
           (self.is_ep_memory(src) && self.is_cpu(dst));
  }
  static OrtStatus* ORT_API_CALL copy_tensors(
      OrtDataTransferImpl* base, const OrtValue** src, OrtValue** dst,
      OrtSyncStream** streams, size_t count) noexcept {
    auto& self = *static_cast<ResidentTransfer*>(base);
    try {
      if (count != 0 && (!src || !dst))
        return self.api.CreateStatus(ORT_INVALID_ARGUMENT,
                                     "Invalid resident transfer arguments");
      for (size_t i = 0; i < count; ++i) {
        if (streams && streams[i])
          return self.api.CreateStatus(ORT_INVALID_ARGUMENT,
                                       "Resident transfer does not support streams");
        if (!src[i] || !dst[i])
          return self.api.CreateStatus(ORT_INVALID_ARGUMENT, "Null tensor");
        const auto* src_device = self.ep_api.Value_GetMemoryDevice(src[i]);
        const auto* dst_device = self.ep_api.Value_GetMemoryDevice(dst[i]);
        if (!can_copy(base, src_device, dst_device))
          return self.api.CreateStatus(ORT_INVALID_ARGUMENT,
                                       "Unsupported resident transfer devices");
        Ort::ConstValue source(src[i]);
        Ort::UnownedValue destination(dst[i]);
        const auto source_info = source.GetTensorTypeAndShapeInfo();
        const auto destination_info = destination.GetTensorTypeAndShapeInfo();
        if (source_info.GetElementType() != destination_info.GetElementType() ||
            source_info.GetShape() != destination_info.GetShape() ||
            source_info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING)
          return self.api.CreateStatus(ORT_INVALID_ARGUMENT,
                                       "Resident transfer tensor mismatch");
        size_t src_bytes = 0, dst_bytes = 0;
        Ort::ThrowOnError(self.api.GetTensorSizeInBytes(src[i], &src_bytes));
        Ort::ThrowOnError(self.api.GetTensorSizeInBytes(dst[i], &dst_bytes));
        if (src_bytes != dst_bytes)
          return self.api.CreateStatus(ORT_INVALID_ARGUMENT, "Tensor size mismatch");
        if (src_bytes == 0) continue;
        if (std::getenv("OPENCL_EP_TRACE_READS")) {
          std::fprintf(stderr, "XFER %s shape=[",
                       self.is_ep_memory(dst_device) ? "H2D" : "D2H");
          const auto shape = source_info.GetShape();
          for (size_t d = 0; d < shape.size(); ++d)
            std::fprintf(stderr, "%s%lld", d ? "," : "", (long long)shape[d]);
          std::fprintf(stderr, "] bytes=%zu\n", src_bytes);
        }
        void* src_data = nullptr;
        void* dst_data = nullptr;
        Ort::ThrowOnError(self.api.GetTensorMutableData(
            const_cast<OrtValue*>(src[i]), &src_data));
        Ort::ThrowOnError(self.api.GetTensorMutableData(dst[i], &dst_data));
        if (self.is_ep_memory(dst_device))
          write_resident_buffer(self.device, static_cast<cl_mem>(dst_data),
                                src_data, src_bytes);
        else
          read_resident_buffer(self.device, static_cast<cl_mem>(src_data),
                               dst_data, src_bytes);
      }
      return nullptr;
    } catch (const Ort::Exception& ex) {
      return self.api.CreateStatus(ex.GetOrtErrorCode(), ex.what());
    } catch (const std::exception& ex) {
      return self.api.CreateStatus(ORT_EP_FAIL, ex.what());
    } catch (...) {
      return self.api.CreateStatus(ORT_EP_FAIL, "Resident transfer failed");
    }
  }
  const OrtApi& api;
  const OrtEpApi& ep_api;
  DeviceInfo device;
  uint32_t device_id;
};
}  // namespace opencl_ep
