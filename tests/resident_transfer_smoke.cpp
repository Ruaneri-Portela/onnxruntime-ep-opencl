#define ORT_API_MANUAL_INIT
#include "opencl_ep/resident_transfer.h"

#include <windows.h>
#include <filesystem>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const auto path = std::filesystem::u8path(argv[1]);
  SetDllDirectoryW(path.parent_path().c_str());
  HMODULE module = LoadLibraryW(path.c_str());
  if (!module) return 1;
  auto get_base = reinterpret_cast<decltype(OrtGetApiBase)*>(
      GetProcAddress(module, "OrtGetApiBase"));
  if (!get_base) return 1;
  const OrtApi* api = get_base()->GetApi(ORT_API_VERSION);
  if (!api) return 1;
  Ort::InitApi(api);
  try {
    bool intel = false, nvidia = false;
    for (const auto& device : opencl_ep::enumerate_devices()) {
      if (!(device.type & CL_DEVICE_TYPE_GPU) ||
          (device.vendor_id != 0x10de && device.vendor_id != 0x8086))
        continue;
      bool& seen = device.vendor_id == 0x10de ? nvidia : intel;
      if (seen) continue;
      seen = true;
      constexpr uint32_t device_id = 42;
      Ort::MemoryInfo cpu = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,
                                                       OrtMemTypeDefault);
      Ort::MemoryInfo gpu("OpenCLDevice", OrtMemoryInfoDeviceType_GPU,
                          device.vendor_id, device_id, OrtDeviceMemoryType_DEFAULT,
                          0, OrtDeviceAllocator);
      std::vector<float> input{1.0f, -2.0f, 3.5f, 4.0f}, output(4);
      constexpr int64_t shape[] = {4};
      const size_t bytes = input.size() * sizeof(float);
      cl_mem buffer = opencl_ep::allocate_resident_buffer(device, bytes);
      try {
        auto src = Ort::Value::CreateTensor<float>(cpu, input.data(), input.size(),
                                                   shape, 1);
        auto dst = Ort::Value::CreateTensor<float>(cpu, output.data(), output.size(),
                                                   shape, 1);
        auto dev = Ort::Value::CreateTensor(gpu, buffer, bytes, shape, 1,
                                            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
        opencl_ep::ResidentTransfer transfer(*api, *api->GetEpApi(), device,
                                              device_id);
        const OrtValue* srcs[] = {src};
        OrtValue* dests[] = {dev};
        Ort::ThrowOnError(transfer.CopyTensors(&transfer, srcs, dests, nullptr, 1));
        const OrtValue* srcs2[] = {dev};
        OrtValue* dests2[] = {dst};
        Ort::ThrowOnError(transfer.CopyTensors(&transfer, srcs2, dests2, nullptr, 1));
        if (output != input) throw std::runtime_error("ORT tensor round-trip mismatch");
        auto bad_gpu = Ort::MemoryInfo("OpenCLDevice", OrtMemoryInfoDeviceType_GPU,
                                      device.vendor_id, device_id + 1,
                                      OrtDeviceMemoryType_DEFAULT, 0,
                                      OrtDeviceAllocator);
        const auto* bad = api->GetEpApi()->MemoryInfo_GetMemoryDevice(bad_gpu);
        const auto* host = api->GetEpApi()->MemoryInfo_GetMemoryDevice(cpu);
        if (transfer.CanCopy(&transfer, host, bad))
          throw std::runtime_error("wrong GPU accepted");
        constexpr int64_t wrong_shape[] = {2, 2};
        auto wrong = Ort::Value::CreateTensor<float>(cpu, output.data(),
                                                      output.size(), wrong_shape, 2);
        OrtValue* bad_dest[] = {wrong};
        OrtStatus* mismatch =
            transfer.CopyTensors(&transfer, srcs2, bad_dest, nullptr, 1);
        if (!mismatch) throw std::runtime_error("shape mismatch accepted");
        api->ReleaseStatus(mismatch);
        std::cout << "PASS ORT resident transfer vendor_id=0x" << std::hex
                  << device.vendor_id << std::dec
                  << " upload=1 download=1 wrong_gpu_rejected=1"
                     " shape_mismatch_rejected=1\n";
      } catch (...) {
        opencl_ep::release_resident_buffer(buffer);
        throw;
      }
      opencl_ep::release_resident_buffer(buffer);
    }
    if (!intel || !nvidia) throw std::runtime_error("both GPUs are required");
  } catch (const std::exception& ex) {
    std::cerr << "resident transfer smoke failed: " << ex.what() << '\n';
    return 1;
  }
  return 0;
}
