#define ORT_API_MANUAL_INIT
#include "onnxruntime_cxx_api.h"
#undef ORT_API_MANUAL_INIT

#include <Windows.h>

#include <filesystem>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
  if (argc != 4) {
    std::cerr << "Usage: ep_provider_probe ORT_DLL EP_DLL EP_REGISTRATION_NAME\n";
    return 2;
  }
  const auto ort_path = std::filesystem::u8path(argv[1]);
  const auto ep_path = std::filesystem::u8path(argv[2]);
  const std::string registration_name = argv[3];
  SetDllDirectoryW(ort_path.parent_path().c_str());
  HMODULE ort_module = LoadLibraryW(ort_path.c_str());
  if (!ort_module) {
    std::cerr << "Could not load ONNX Runtime DLL\n";
    return 1;
  }
  const auto get_api_base = reinterpret_cast<decltype(OrtGetApiBase)*>(
      GetProcAddress(ort_module, "OrtGetApiBase"));
  if (!get_api_base) {
    std::cerr << "Could not locate OrtGetApiBase\n";
    return 1;
  }
  const OrtApi* api = get_api_base()->GetApi(ORT_API_VERSION);
  if (!api) {
    std::cerr << "ORT API version is incompatible\n";
    return 1;
  }
  Ort::InitApi(api);
  try {
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "GPU provider availability probe");
    env.RegisterExecutionProviderLibrary(registration_name.c_str(),
                                         ep_path.wstring());
    size_t matching_devices = 0;
    for (const auto& device : env.GetEpDevices()) {
      std::cout << "EP_DEVICE name=\"" << device.EpName()
                << "\" vendor=\"" << device.EpVendor() << "\"";
      const auto& hardware = device.Device();
      std::cout << " vendor_id=0x" << std::hex << hardware.VendorId()
                << std::dec << " device_id=" << hardware.DeviceId() << '\n';
      if (registration_name == device.EpName() ||
          std::string(device.EpName()) == "WebGpuExecutionProvider") {
        ++matching_devices;
      }
    }
    std::cout << "matching_ep_devices=" << matching_devices << '\n';
    return matching_devices ? 0 : 1;
  } catch (const Ort::Exception& exception) {
    std::cerr << "ORT provider probe failed: " << exception.what() << '\n';
    return 1;
  } catch (const std::exception& exception) {
    std::cerr << "Provider probe failed: " << exception.what() << '\n';
    return 1;
  }
}
