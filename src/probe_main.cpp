#include "opencl_ep/opencl_runtime.h"

#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
  try {
    const auto devices = opencl_ep::enumerate_devices();
    if (argc == 1 || std::string(argv[1]) == "--list") {
      for (std::size_t i = 0; i < devices.size(); ++i) {
        const auto& device = devices[i];
        std::cout << i << ": " << device.platform_name << " | "
                  << device.device_name << " | " << device.device_version
                  << " | " << device.opencl_c_version << " | "
                  << device.compute_units << " CUs | type=0x" << std::hex
                  << device.type << std::dec << '\n';
      }
      return devices.empty() ? 2 : 0;
    }
    if (argc != 5 || std::string(argv[1]) != "--add") {
      std::cerr << "Usage: opencl_ep_probe [--list | --add DEVICE_INDEX "
                   "ELEMENTS ITERATIONS]\n";
      return 2;
    }
    const auto index = static_cast<std::size_t>(std::stoul(argv[2]));
    const auto elements = static_cast<std::size_t>(std::stoull(argv[3]));
    const auto iterations = static_cast<std::size_t>(std::stoull(argv[4]));
    if (index >= devices.size()) {
      throw std::out_of_range("OpenCL device index is out of range");
    }
    const double mean_us =
        opencl_ep::run_add_probe(devices[index], elements, iterations);
    std::cout << "PASS device=\"" << devices[index].device_name
              << "\" elements=" << elements << " iterations=" << iterations
              << " mean_kernel_us=" << mean_us << '\n';
  } catch (const std::exception& error) {
    std::cerr << "OpenCL probe failed: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
