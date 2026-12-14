#define ORT_API_MANUAL_INIT
#include "onnxruntime_cxx_api.h"
#undef ORT_API_MANUAL_INIT

#include <windows.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <vector>

int main(int argc, char** argv) {
  if (argc != 5 && argc != 6) {
    std::cerr << "Usage: ep_registration_smoke ORT_DLL EP_DLL MODEL OP [YOLO_INPUT_F32]\n";
    return 2;
  }
  const auto ort_path = std::filesystem::u8path(argv[1]);
  const auto ep_path = std::filesystem::u8path(argv[2]);
  const auto model_path = std::filesystem::u8path(argv[3]);
  const std::string op_name = argv[4];
  const std::unordered_map<std::string, uint32_t> op_codes{
      {"Add", 0}, {"Sub", 1}, {"Mul", 2}, {"Div", 3},
      {"Sigmoid", 4}, {"Concat", 5}, {"MaxPool", 6}, {"SiLU", 7},
      {"AveragePool", 8}, {"Conv", 9}, {"ConvSiLU", 10},
      {"DivBroadcast", 3}, {"Split", 11}, {"SplitRoundTrip", 11},
      {"SplitUnequal", 11},
      {"SplitPartialOutput", 11},
      {"ResizeRoundTrip", 12}, {"Softmax", 13}, {"ReshapeRoundTrip", 14},
       {"TransposeRoundTrip", 15}, {"UnsqueezeRoundTrip", 16},
       {"AddSiLU", 17}, {"AddChain", 0}, {"AddSigmoid", 0}};
  const auto op_code = op_codes.find(op_name);
  const char* resident_setting = std::getenv("OPENCL_EP_RESIDENT_ADD_EXPERIMENT");
  const bool resident_binary =
      resident_setting != nullptr && std::strcmp(resident_setting, "1") == 0 &&
      (op_name == "Add" || op_name == "Sub" || op_name == "Mul" ||
       op_name == "Div" || op_name == "Sigmoid" || op_name == "AddSigmoid" ||
       op_name == "TransposeRoundTrip");
  const bool load_only = op_name == "LoadOnly" ||
                         op_name == "LoadOnlyNoOpt" ||
                         op_name == "LoadOnlyNoOptNoFallback";
  const bool disable_cpu_fallback =
      resident_binary ||
      op_name == "AddChain" ||
      op_name == "LoadOnlyNoOptNoFallback" ||
      op_name == "YoloImageNoFallbackNoOptRun" ||
      op_name == "YoloNoFallbackNoOptRun";
  const bool yolo_split_run = op_name == "YoloImageSplitRun";
  const bool yolo_split_boundary_run = op_name == "YoloImageSplitBoundaryRun";
  const bool yolo_split_all_run = op_name == "YoloImageSplitAllRun";
  const bool yolo_split_all_zero_run = op_name == "YoloSplitAllRun";
  const bool yolo_no_fallback_no_opt_image =
      op_name == "YoloImageNoFallbackNoOptRun";
  const bool yolo_no_fallback_no_opt_zero =
      op_name == "YoloNoFallbackNoOptRun";
  const bool yolo_gpu_only =
      yolo_no_fallback_no_opt_image || yolo_no_fallback_no_opt_zero;
  const bool yolo_image_run =
      op_name == "YoloImageRun" || yolo_split_run || yolo_split_boundary_run ||
      yolo_split_all_run || yolo_no_fallback_no_opt_image;
  const bool yolo_run =
      op_name == "YoloRun" || yolo_image_run || yolo_split_all_zero_run ||
      yolo_no_fallback_no_opt_zero;
  const bool yolo_no_opt =
      resident_binary ||
      op_name == "AddChain" ||
      op_name == "LoadOnlyNoOpt" || op_name == "LoadOnlyNoOptNoFallback" ||
      yolo_no_fallback_no_opt_image || yolo_no_fallback_no_opt_zero;
  if (op_code == op_codes.end() && !load_only && !yolo_run) {
    std::cerr << "Unsupported smoke operator: " << op_name << '\n';
    return 2;
  }
  if ((yolo_image_run && argc != 6) || (!yolo_image_run && argc != 5)) {
    std::cerr << "YoloImageRun requires a preprocessed FP32 input file\n";
    return 2;
  }
  SetDllDirectoryW(ort_path.parent_path().c_str());
  HMODULE ort_module = LoadLibraryW(ort_path.c_str());
  if (ort_module == nullptr) {
    std::cerr << "Could not load precompiled ONNX Runtime DLL\n";
    return 1;
  }
  using GetApiBaseFn = const OrtApiBase* (ORT_API_CALL*)();
  auto get_api_base =
      reinterpret_cast<GetApiBaseFn>(GetProcAddress(ort_module, "OrtGetApiBase"));
  if (get_api_base == nullptr) {
    std::cerr << "OrtGetApiBase export was not found\n";
    return 1;
  }
  const OrtApi* api = get_api_base()->GetApi(ORT_API_VERSION);
  if (api == nullptr) {
    std::cerr << "Precompiled ORT does not support this API version\n";
    return 1;
  }
  Ort::InitApi(api);
  try {
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "OpenCL EP registration smoke");
    size_t hardware_count = 0;
    Ort::ThrowOnError(api->GetNumHardwareDevices(env, &hardware_count));
    std::vector<const OrtHardwareDevice*> hardware(hardware_count);
    if (hardware_count != 0) {
      Ort::ThrowOnError(api->GetHardwareDevices(env, hardware.data(),
                                                hardware.size()));
    }
    for (const auto* device : hardware) {
      std::cerr << "ORT_HARDWARE type=" << api->HardwareDevice_Type(device)
                << " vendor_id=0x" << std::hex
                << api->HardwareDevice_VendorId(device) << std::dec
                << " vendor=\"" << api->HardwareDevice_Vendor(device)
                << "\" id=" << api->HardwareDevice_DeviceId(device) << '\n';
    }
    env.RegisterExecutionProviderLibrary("opencl", ep_path.wstring());
    const auto devices = env.GetEpDevices();
    std::size_t opencl_devices = 0;
    for (const auto& device : devices) {
      if (std::string(device.EpName()) == "OpenCLExecutionProvider") {
        ++opencl_devices;
        std::cout << "EP_DEVICE name=\"" << device.EpName()
                  << "\" vendor=\"" << device.EpVendor() << "\"\n";
      }
    }
    if (opencl_devices < 2) {
      std::cerr << "Expected OpenCL EP devices for Intel and NVIDIA; found "
                << opencl_devices << '\n';
      return 1;
    }
    HMODULE ep_module = LoadLibraryW(ep_path.c_str());
    if (ep_module == nullptr) {
      std::cerr << "Could not load OpenCL EP DLL for execution counter\n";
      return 1;
    }
    using ComputeCountFn = uint64_t (ORT_API_CALL*)(uint32_t);
    auto compute_count = reinterpret_cast<ComputeCountFn>(
        GetProcAddress(ep_module, "OpenClEpGetElementwiseComputeCount"));
    if (compute_count == nullptr) {
      std::cerr << "OpenCL EP compute counter export was not found\n";
      return 1;
    }
    auto compile_count = reinterpret_cast<ComputeCountFn>(
        GetProcAddress(ep_module, "OpenClEpGetNodeCompileCount"));
    if (compile_count == nullptr) {
      std::cerr << "OpenCL EP compile counter export was not found\n";
      return 1;
    }
    using ConvProfileFn = void (ORT_API_CALL*)(
        uint32_t, uint64_t*, uint64_t*, uint64_t*, uint64_t*, uint64_t*,
        uint64_t*, uint64_t*);
    auto conv_profile = reinterpret_cast<ConvProfileFn>(
        GetProcAddress(ep_module, "OpenClEpGetConvProfile"));
    if (conv_profile == nullptr) {
      std::cerr << "OpenCL EP Conv profile export was not found\n";
      return 1;
    }
    using DeviceProfileFn = void (ORT_API_CALL*)(
        uint32_t, uint64_t*, uint64_t*, uint64_t*, uint64_t*, uint64_t*,
        uint64_t*, uint64_t*, uint64_t*, uint64_t*);
    auto device_profile = reinterpret_cast<DeviceProfileFn>(
        GetProcAddress(ep_module, "OpenClEpGetDeviceProfile"));
    if (device_profile == nullptr) {
      std::cerr << "OpenCL EP device profile export was not found\n";
      return 1;
    }
    Ort::MemoryInfo memory =
        Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<int64_t> left_shape{16};
    std::vector<int64_t> right_shape{16};
    std::vector<int64_t> output_shape{16};
    std::vector<float> left(16);
    std::vector<float> right(16);
    for (size_t i = 0; i < left.size(); ++i) {
      left[i] = static_cast<float>(i);
      right[i] = 2.0F;
    }
    if (op_name == "Concat") {
      left_shape = {2, 2};
      right_shape = {2, 1};
      output_shape = {2, 3};
      left = {1.0F, 2.0F, 3.0F, 4.0F};
      right = {5.0F, 6.0F};
    } else if (op_name == "MaxPool" || op_name == "AveragePool") {
      left_shape = {1, 1, 4, 4};
      output_shape = {1, 1, 2, 2};
      left.resize(16);
      for (size_t i = 0; i < left.size(); ++i) {
        left[i] = static_cast<float>(i + 1);
      }
    } else if (op_name == "Conv") {
      left_shape = {1, 1, 3, 3};
      right_shape = {1, 1, 2, 2};
      output_shape = {1, 1, 2, 2};
      left = {1, 2, 3, 4, 5, 6, 7, 8, 9};
      right = {1, 1, 1, 1};
    } else if (op_name == "ConvSiLU") {
      left_shape = {1, 1, 3, 3};
      right_shape = {1, 1, 2, 2};
      output_shape = {1, 1, 2, 2};
      left = {1, 2, 3, 4, 5, 6, 7, 8, 9};
      right = {1, 1, 1, 1};
    } else if (op_name == "DivBroadcast") {
      left_shape = {2, 1};
      right_shape = {1, 3};
      output_shape = {2, 3};
      left = {12, 24};
      right = {2, 3, 4};
    } else if (op_name == "Split") {
      left_shape = {1, 4};
      output_shape = {1, 2};
      left = {10, 20, 30, 40};
    } else if (op_name == "SplitPartialOutput") {
      left_shape = {1, 4};
      output_shape = {1, 2};
      left = {1, 2, 3, 4};
    } else if (op_name == "SplitUnequal") {
      left_shape = {1, 6};
      output_shape = {1, 2};
      left = {10, 20, 30, 40, 50, 60};
    } else if (op_name == "Softmax") {
      left_shape = {2, 3};
      output_shape = {2, 3};
      left = {1.0F, 2.0F, 3.0F, 2.0F, 1.0F, 0.0F};
    } else if (op_name == "ReshapeRoundTrip") {
      left_shape = {1, 6};
      output_shape = {2, 3};
      left = {1.0F, -2.0F, 3.5F, 4.0F, 0.0F, -6.0F};
    } else if (op_name == "TransposeRoundTrip") {
      left_shape = {1, 2, 3};
      output_shape = {1, 3, 2};
      left = {1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F};
    } else if (op_name == "UnsqueezeRoundTrip") {
      left_shape = {2, 3};
      output_shape = {1, 2, 3};
      left = {1.0F, -2.0F, 3.5F, 4.0F, 0.0F, -6.0F};
    } else if (op_name == "ResizeRoundTrip") {
      left_shape = {1, 1, 2, 2};
      output_shape = {1, 1, 4, 4};
      left = {1.0F, 2.0F, 3.0F, 4.0F};
    } else if (op_name == "SplitRoundTrip") {
      left_shape = {1, 128, 160, 160};
      output_shape = {1, 130, 160, 160};
      left.resize(128 * 160 * 160);
      for (size_t i = 0; i < left.size(); ++i) {
        left[i] = (static_cast<float>(i % 41) - 20.0F) * 0.05F;
      }
    }
    std::vector<const char*> input_names{"a"};
    if (op_name != "Sigmoid" && op_name != "MaxPool" &&
        op_name != "AveragePool" && op_name != "SiLU" &&
        op_name != "Softmax" && op_name != "ReshapeRoundTrip" &&
        op_name != "TransposeRoundTrip" &&
        op_name != "UnsqueezeRoundTrip" &&
        op_name != "Split" && op_name != "SplitRoundTrip" &&
        op_name != "SplitPartialOutput" && op_name != "SplitUnequal" &&
        op_name != "ResizeRoundTrip") {
      input_names.push_back("b");
    }
    std::vector<const char*> output_names =
        (op_name == "Split" || op_name == "SplitUnequal")
            ? std::vector<const char*>{"c0", "c1"}
        : op_name == "SplitPartialOutput" ? std::vector<const char*>{"s1", "y"}
        : (op_name == "SplitRoundTrip" || op_name == "ResizeRoundTrip")
              ? std::vector<const char*>{"y"}
        : op_name == "ReshapeRoundTrip" ? std::vector<const char*>{"y"}
                                      : std::vector<const char*>{"c"};
    for (const auto& ep_device : devices) {
      if (std::string(ep_device.EpName()) != "OpenCLExecutionProvider") {
        continue;
      }
      Ort::SessionOptions options;
      // ORT memory patterns use byte offsets into one allocation; cl_mem is opaque.
      const char* resident = std::getenv("OPENCL_EP_RESIDENT");
      if (resident ? std::strcmp(resident, "1") == 0 :
                     resident_setting && std::strcmp(resident_setting, "1") == 0)
        options.DisableMemPattern();
      if (yolo_no_opt) {
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
      }
      if (disable_cpu_fallback) {
        options.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
      }
      options.AppendExecutionProvider_V2(env, {ep_device},
                                         std::unordered_map<std::string, std::string>{});
      const uint32_t observed_op =
          (load_only || yolo_run) ? 5U : op_code->second;
      const uint64_t compile_before = compile_count(observed_op);
      const uint64_t sigmoid_before =
          op_name == "AddSigmoid" ? compute_count(4) : 0;
      const uint64_t maxpool_compile_before =
          yolo_run ? compile_count(6) : 0;
       std::array<uint64_t, 18> compile_counts_before{};
      if (yolo_run || load_only) {
        for (uint32_t i = 0; i < compile_counts_before.size(); ++i) {
          compile_counts_before[i] = compile_count(i);
        }
      }
      Ort::Session session(env, model_path.wstring().c_str(), options);
      if (load_only || yolo_run) {
        const uint64_t compile_after = compile_count(observed_op);
        if (compile_after <= compile_before) {
          throw std::runtime_error(
              "YOLO session loaded, but no Concat node was compiled by OpenCL EP");
        }
        std::cout << "PASS ORT model session creation vendor_id=0x" << std::hex
                  << ep_device.Device().VendorId() << std::dec
                  << " OpenCL_Concat_partitions="
                  << compile_after - compile_before << '\n';
        if (load_only) {
           const char* op_names[] = {"Add", "Sub", "Mul", "Div", "Sigmoid",
                                     "Concat", "MaxPool", "SiLU",
                                      "AveragePool", "Conv", "ConvSiLU", "Split",
                                      "Resize", "Softmax", "Reshape",
                                      "Transpose", "Unsqueeze", "AddSiLU"};
           for (uint32_t op = 0; op < 18; ++op) {
            std::cout << "YOLO compiled " << op_names[op] << '='
                      << compile_count(op) - compile_counts_before[op] << '\n';
          }
          continue;
        }
        const uint64_t maxpool_compile_after = compile_count(6);
        if (maxpool_compile_after <= maxpool_compile_before) {
          throw std::runtime_error(
              "YOLO session loaded, but no MaxPool node was compiled by OpenCL EP");
        }
        std::cout << "PASS ORT MaxPool partitions vendor_id=0x" << std::hex
                  << ep_device.Device().VendorId() << std::dec
                  << " count="
                  << maxpool_compile_after - maxpool_compile_before << '\n';
         const char* op_names[] = {"Add", "Sub", "Mul", "Div", "Sigmoid",
                                   "Concat", "MaxPool", "SiLU", "AveragePool",
                                   "Conv", "ConvSiLU", "Split", "Resize",
                                   "Softmax", "Reshape", "Transpose", "Unsqueeze",
                                   "AddSiLU"};
        for (uint32_t i = 0; i < compile_counts_before.size(); ++i) {
          const uint64_t after = compile_count(i);
          std::cout << "YOLO compiled " << op_names[i] << '='
                    << after - compile_counts_before[i] << '\n';
        }

        Ort::SessionOptions cpu_options;
        Ort::Session cpu_session(env, model_path.wstring().c_str(),
                                 cpu_options);
        Ort::AllocatorWithDefaultOptions allocator;
        std::vector<Ort::AllocatedStringPtr> input_name_storage;
        std::vector<const char*> input_names;
        std::vector<std::vector<int64_t>> input_shapes;
        std::vector<std::vector<float>> input_data;
        std::vector<Ort::Value> model_inputs;
        const size_t input_count = cpu_session.GetInputCount();
        input_name_storage.reserve(input_count);
        input_names.reserve(input_count);
        input_shapes.reserve(input_count);
        input_data.reserve(input_count);
        model_inputs.reserve(input_count);
        for (size_t i = 0; i < input_count; ++i) {
          input_name_storage.emplace_back(
              cpu_session.GetInputNameAllocated(i, allocator));
          input_names.push_back(input_name_storage.back().get());
          auto type_info = cpu_session.GetInputTypeInfo(i);
          auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
          if (tensor_info.GetElementType() !=
              ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            throw std::runtime_error("YOLO test runner only accepts FP32 inputs");
          }
          auto shape = tensor_info.GetShape();
          size_t element_count = 1;
          for (const int64_t dim : shape) {
            if (dim <= 0 ||
                static_cast<uint64_t>(dim) >
                    std::numeric_limits<size_t>::max() / element_count) {
              throw std::runtime_error(
                  "YOLO test runner requires fixed, non-empty input shapes");
            }
            element_count *= static_cast<size_t>(dim);
          }
          input_shapes.push_back(std::move(shape));
          input_data.emplace_back(element_count, 0.0F);
          if (yolo_image_run && i == 0) {
            std::ifstream input_file(argv[5], std::ios::binary | std::ios::ate);
            if (!input_file ||
                input_file.tellg() != static_cast<std::streamoff>(
                    element_count * sizeof(float))) {
              throw std::runtime_error(
                  "YOLO input file size does not match model input tensor");
            }
            input_file.seekg(0);
            input_file.read(
                reinterpret_cast<char*>(input_data.back().data()),
                static_cast<std::streamsize>(element_count * sizeof(float)));
            if (!input_file) {
              throw std::runtime_error("Could not read YOLO input tensor");
            }
          }
          model_inputs.emplace_back(Ort::Value::CreateTensor<float>(
              memory, input_data.back().data(), input_data.back().size(),
              input_shapes.back().data(), input_shapes.back().size()));
        }

        std::vector<Ort::AllocatedStringPtr> output_name_storage;
        std::vector<const char*> output_names;
        const size_t output_count = cpu_session.GetOutputCount();
        output_name_storage.reserve(output_count);
        output_names.reserve(output_count);
        for (size_t i = 0; i < output_count; ++i) {
          output_name_storage.emplace_back(
              cpu_session.GetOutputNameAllocated(i, allocator));
          output_names.push_back(output_name_storage.back().get());
        }
        const auto cpu_start = std::chrono::steady_clock::now();
        auto cpu_outputs = cpu_session.Run(
            Ort::RunOptions{nullptr}, input_names.data(), model_inputs.data(),
            model_inputs.size(), output_names.data(), output_names.size());
        const auto cpu_end = std::chrono::steady_clock::now();
        const uint64_t concat_before = compute_count(5);
        const uint64_t maxpool_before = compute_count(6);
        const uint64_t silu_before = compute_count(7);
        const uint64_t averagepool_before = compute_count(8);
        const uint64_t conv_before = compute_count(9) + compute_count(10);
        const uint64_t conv_silu_before = compute_count(10);
        const uint64_t mul_before = compute_count(2);
        const uint64_t div_before = compute_count(3);
        const uint64_t split_before = compute_count(11);
        const uint64_t resize_before = compute_count(12);
        const uint64_t softmax_before = compute_count(13);
        const uint64_t reshape_before = compute_count(14);
        const uint64_t transpose_before = compute_count(15);
        const uint64_t unsqueeze_before = compute_count(16);
        const uint32_t profile_vendor_id = ep_device.Device().VendorId();
        uint64_t conv_calls_before = 0, pointwise_calls_before = 0;
        uint64_t upload_device_before = 0;
        uint64_t kernel_device_before = 0, download_device_before = 0;
        uint64_t upload_host_before = 0, download_host_before = 0;
        conv_profile(profile_vendor_id, &conv_calls_before,
                     &pointwise_calls_before,
                     &upload_device_before, &kernel_device_before,
                     &download_device_before, &upload_host_before,
                     &download_host_before);
        uint64_t writes_before = 0, kernels_before = 0, reads_before = 0;
        uint64_t all_upload_device_before = 0, all_kernel_device_before = 0;
        uint64_t all_download_device_before = 0, all_upload_host_before = 0;
        uint64_t kernel_submit_host_before = 0, all_download_host_before = 0;
        device_profile(profile_vendor_id, &writes_before, &kernels_before,
                       &reads_before, &all_upload_device_before,
                       &all_kernel_device_before,
                       &all_download_device_before, &all_upload_host_before,
                       &kernel_submit_host_before, &all_download_host_before);
        const auto ep_start = std::chrono::steady_clock::now();
        auto ep_outputs = session.Run(
            Ort::RunOptions{nullptr}, input_names.data(), model_inputs.data(),
            model_inputs.size(), output_names.data(), output_names.size());
        const auto ep_end = std::chrono::steady_clock::now();
        std::cout << "YOLO OpenCL executed Split callbacks="
                  << compute_count(11) - split_before << '\n';
        uint64_t conv_calls_after = 0, pointwise_calls_after = 0;
        uint64_t upload_device_after = 0;
        uint64_t kernel_device_after = 0, download_device_after = 0;
        uint64_t upload_host_after = 0, download_host_after = 0;
        conv_profile(profile_vendor_id, &conv_calls_after,
                     &pointwise_calls_after,
                     &upload_device_after, &kernel_device_after,
                     &download_device_after, &upload_host_after,
                     &download_host_after);
        uint64_t writes_after = 0, kernels_after = 0, reads_after = 0;
        uint64_t all_upload_device_after = 0, all_kernel_device_after = 0;
        uint64_t all_download_device_after = 0, all_upload_host_after = 0;
        uint64_t kernel_submit_host_after = 0, all_download_host_after = 0;
        device_profile(profile_vendor_id, &writes_after, &kernels_after,
                       &reads_after, &all_upload_device_after,
                       &all_kernel_device_after, &all_download_device_after,
                       &all_upload_host_after, &kernel_submit_host_after,
                       &all_download_host_after);
        const auto ns_to_ms = [](uint64_t value) {
          return static_cast<double>(value) / 1.0e6;
        };
        std::cout << "YOLO Conv profile calls="
                  << conv_calls_after - conv_calls_before
                  << " pointwise_calls="
                  << pointwise_calls_after - pointwise_calls_before
                  << " upload_device_ms="
                  << ns_to_ms(upload_device_after - upload_device_before)
                  << " kernel_device_ms="
                  << ns_to_ms(kernel_device_after - kernel_device_before)
                  << " download_device_ms="
                  << ns_to_ms(download_device_after - download_device_before)
                  << " upload_host_blocking_ms="
                  << ns_to_ms(upload_host_after - upload_host_before)
                  << " download_host_blocking_ms="
                  << ns_to_ms(download_host_after - download_host_before)
                  << '\n';
        std::cout << "YOLO all-op profile writes="
                  << writes_after - writes_before << " kernels="
                  << kernels_after - kernels_before << " reads="
                  << reads_after - reads_before << " upload_device_ms="
                  << ns_to_ms(all_upload_device_after -
                              all_upload_device_before)
                  << " kernel_device_ms="
                  << ns_to_ms(all_kernel_device_after -
                              all_kernel_device_before)
                  << " download_device_ms="
                  << ns_to_ms(all_download_device_after -
                              all_download_device_before)
                  << " upload_host_ms="
                  << ns_to_ms(all_upload_host_after - all_upload_host_before)
                  << " kernel_submit_host_ms="
                  << ns_to_ms(kernel_submit_host_after -
                              kernel_submit_host_before)
                  << " download_host_ms="
                  << ns_to_ms(all_download_host_after -
                              all_download_host_before)
                  << '\n';
        const auto verify_outputs = [&](const auto& actual) {
        const std::vector<Ort::Value>& ep_outputs = actual;
        if (ep_outputs.size() != cpu_outputs.size()) {
          throw std::runtime_error("YOLO OpenCL and CPU output counts differ");
        }
        for (size_t output_index = 0; output_index < ep_outputs.size();
             ++output_index) {
          auto ep_info = ep_outputs[output_index].GetTensorTypeAndShapeInfo();
          auto cpu_info = cpu_outputs[output_index].GetTensorTypeAndShapeInfo();
          if (ep_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
              cpu_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
              ep_info.GetShape() != cpu_info.GetShape()) {
            throw std::runtime_error(
                "YOLO output dtype/shape differs from ORT CPU baseline");
          }
          const float* ep_data =
              ep_outputs[output_index].GetTensorData<float>();
          const float* cpu_data =
              cpu_outputs[output_index].GetTensorData<float>();
          const size_t count = ep_info.GetElementCount();
          for (size_t j = 0; j < count; ++j) {
            const float tolerance = 1e-4F + 1e-4F * std::abs(cpu_data[j]);
            if (!std::isfinite(ep_data[j]) || !std::isfinite(cpu_data[j]) ||
                std::abs(ep_data[j] - cpu_data[j]) > tolerance) {
              std::ostringstream detail;
              detail << "YOLO OpenCL output " << output_index << " ("
                     << output_names[output_index] << ") element "
                     << j << " differs from ORT CPU baseline: EP="
                     << ep_data[j] << " CPU=" << cpu_data[j];
              throw std::runtime_error(detail.str());
            }
          }
        }
        };
        verify_outputs(ep_outputs);
        const uint64_t concat_after = compute_count(5);
        if (concat_after <= concat_before) {
          throw std::runtime_error(
              "YOLO inference completed without an OpenCL Concat execution");
        }
        const uint64_t maxpool_after = compute_count(6);
        if (maxpool_after <= maxpool_before) {
          throw std::runtime_error(
              "YOLO inference completed without an OpenCL MaxPool execution");
        }
        const uint64_t silu_after = compute_count(7);
        const uint64_t averagepool_after = compute_count(8);
        const uint64_t conv_after = compute_count(9) + compute_count(10);
        const uint64_t mul_after = compute_count(2);
        const uint64_t div_after = compute_count(3);
        const uint64_t split_after = compute_count(11);
        const uint64_t resize_after = compute_count(12);
        const uint64_t softmax_after = compute_count(13);
        const uint64_t reshape_after = compute_count(14);
        const uint64_t transpose_after = compute_count(15);
        const uint64_t unsqueeze_after = compute_count(16);
        if (conv_after <= conv_before) {
          throw std::runtime_error("YOLO inference executed no OpenCL Conv nodes");
        }
        if (mul_after <= mul_before || div_after <= div_before) {
          throw std::runtime_error(
              "YOLO Mul/Div partitions were compiled but not executed by OpenCL");
        }
        const uint64_t split_callbacks = split_after - split_before;
        if (split_callbacks != 15) {
          throw std::runtime_error(
              "YOLO Split callback count differs from the selected validation mode");
        }
        if (resize_after - resize_before != 2) {
          throw std::runtime_error(
              "YOLO inference did not execute both Resize callbacks in OpenCL");
        }
        if (softmax_after - softmax_before != 1) {
          throw std::runtime_error(
              "YOLO inference did not execute its Softmax callback in OpenCL");
        }
        if (reshape_after - reshape_before != 5) {
          throw std::runtime_error(
              "YOLO inference did not execute all five Reshape callbacks in OpenCL");
        }
        if (transpose_after - transpose_before != 1) {
          throw std::runtime_error(
              "YOLO inference did not execute its Transpose callback in OpenCL");
        }
        if ((yolo_no_fallback_no_opt_image || yolo_no_fallback_no_opt_zero) &&
            unsqueeze_after - unsqueeze_before != 1) {
          throw std::runtime_error(
              "GPU-only YOLO run did not execute the Unsqueeze callback");
        }
        constexpr size_t kWarmupRuns = 2;
        const size_t kMeasuredRuns = std::getenv("YOLO_LONG_BENCH") ? 20 : 5;
        for (size_t i = 0; i < kWarmupRuns; ++i) {
          auto warm_cpu = cpu_session.Run(
              Ort::RunOptions{nullptr}, input_names.data(), model_inputs.data(),
              model_inputs.size(), output_names.data(), output_names.size());
        }
        const auto cpu_repeat_start = std::chrono::steady_clock::now();
        for (size_t i = 0; i < kMeasuredRuns; ++i) {
          auto measured_cpu = cpu_session.Run(
              Ort::RunOptions{nullptr}, input_names.data(), model_inputs.data(),
              model_inputs.size(), output_names.data(), output_names.size());
        }
        const auto cpu_repeat_end = std::chrono::steady_clock::now();
        for (size_t i = 0; i < kWarmupRuns; ++i) {
          auto warm_ep = session.Run(
              Ort::RunOptions{nullptr}, input_names.data(), model_inputs.data(),
              model_inputs.size(), output_names.data(), output_names.size());
          verify_outputs(warm_ep);
        }
        uint64_t repeat_writes_before = 0, repeat_kernels_before = 0;
        uint64_t repeat_reads_before = 0, repeat_upload_device_before = 0;
        uint64_t repeat_kernel_device_before = 0;
        uint64_t repeat_download_device_before = 0;
        uint64_t repeat_upload_host_before = 0;
        uint64_t repeat_kernel_submit_host_before = 0;
        uint64_t repeat_download_host_before = 0;
        device_profile(profile_vendor_id, &repeat_writes_before,
                       &repeat_kernels_before, &repeat_reads_before,
                       &repeat_upload_device_before,
                       &repeat_kernel_device_before,
                       &repeat_download_device_before,
                       &repeat_upload_host_before,
                       &repeat_kernel_submit_host_before,
                       &repeat_download_host_before);
        std::vector<double> run_ms;
        double ep_total_ms = 0;
        for (size_t i = 0; i < kMeasuredRuns; ++i) {
          const auto start = std::chrono::steady_clock::now();
          auto measured_ep = session.Run(
              Ort::RunOptions{nullptr}, input_names.data(), model_inputs.data(),
              model_inputs.size(), output_names.data(), output_names.size());
          run_ms.push_back(std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - start).count());
          ep_total_ms += run_ms.back();
          if (i + 1 == kMeasuredRuns) verify_outputs(measured_ep);
        }
        std::sort(run_ms.begin(), run_ms.end());
        std::cout << "OpenCL p50_ms=" << run_ms[(kMeasuredRuns-1)/2]
                  << " p95_ms=" << run_ms[(95*kMeasuredRuns-1)/100] << '\n';
        uint64_t repeat_writes_after = 0, repeat_kernels_after = 0;
        uint64_t repeat_reads_after = 0, repeat_upload_device_after = 0;
        uint64_t repeat_kernel_device_after = 0;
        uint64_t repeat_download_device_after = 0;
        uint64_t repeat_upload_host_after = 0;
        uint64_t repeat_kernel_submit_host_after = 0;
        uint64_t repeat_download_host_after = 0;
        device_profile(profile_vendor_id, &repeat_writes_after,
                       &repeat_kernels_after, &repeat_reads_after,
                       &repeat_upload_device_after,
                       &repeat_kernel_device_after,
                       &repeat_download_device_after,
                       &repeat_upload_host_after,
                       &repeat_kernel_submit_host_after,
                       &repeat_download_host_after);
        const double profile_runs = static_cast<double>(kMeasuredRuns);
        if (resident && std::strcmp(resident, "1") == 0 && yolo_no_fallback_no_opt_image &&
            repeat_kernels_after > repeat_kernels_before &&
            (repeat_writes_after - repeat_writes_before != model_inputs.size() * kMeasuredRuns ||
             repeat_reads_after - repeat_reads_before != output_names.size() * kMeasuredRuns))
          throw std::runtime_error("Resident YOLO transferred intermediate tensors");
        std::cout << "YOLO warmed all-op profile per_run writes="
                  << (repeat_writes_after - repeat_writes_before) /
                         kMeasuredRuns
                  << " kernels="
                  << (repeat_kernels_after - repeat_kernels_before) /
                         kMeasuredRuns
                  << " reads="
                  << (repeat_reads_after - repeat_reads_before) /
                         kMeasuredRuns
                  << " upload_device_ms="
                  << ns_to_ms(repeat_upload_device_after -
                              repeat_upload_device_before) /
                         profile_runs
                  << " kernel_device_ms="
                  << ns_to_ms(repeat_kernel_device_after -
                              repeat_kernel_device_before) /
                         profile_runs
                  << " download_device_ms="
                  << ns_to_ms(repeat_download_device_after -
                              repeat_download_device_before) /
                         profile_runs
                  << " upload_host_ms="
                  << ns_to_ms(repeat_upload_host_after -
                              repeat_upload_host_before) /
                         profile_runs
                  << " kernel_submit_host_ms="
                  << ns_to_ms(repeat_kernel_submit_host_after -
                              repeat_kernel_submit_host_before) /
                         profile_runs
                  << " download_host_ms="
                  << ns_to_ms(repeat_download_host_after -
                              repeat_download_host_before) /
                         profile_runs
                  << '\n';
        std::cout << "PASS YOLO "
                  << (yolo_image_run ? "image-input" : "synthetic-zero")
                  << " inference vendor_id=0x"
                  << std::hex << ep_device.Device().VendorId() << std::dec
                  << " outputs=" << ep_outputs.size()
                  << " OpenCL_Concat_compute_calls="
                  << concat_after - concat_before
                  << " OpenCL_MaxPool_compute_calls="
                  << maxpool_after - maxpool_before
                  << " OpenCL_SiLU_compute_calls="
                  << silu_after - silu_before
                  << " OpenCL_AveragePool_compute_calls="
                  << averagepool_after - averagepool_before
                  << " OpenCL_Conv_compute_calls="
                  << conv_after - conv_before
                  << " OpenCL_ConvSiLU_compute_calls="
                  << compute_count(10) - conv_silu_before
                  << " OpenCL_Mul_compute_calls=" << mul_after - mul_before
                  << " OpenCL_Div_compute_calls=" << div_after - div_before
                  << " OpenCL_Resize_compute_calls="
                  << resize_after - resize_before
                  << " OpenCL_Softmax_compute_calls="
                  << softmax_after - softmax_before
                  << " OpenCL_Reshape_compute_calls="
                  << reshape_after - reshape_before
                  << " OpenCL_Transpose_compute_calls="
                  << transpose_after - transpose_before
                  << " OpenCL_Unsqueeze_compute_calls="
                  << unsqueeze_after - unsqueeze_before
                  << " OpenCL_Split_compute_calls="
                  << split_after - split_before
                  << " (OpenCL)"
                  << '\n';
        const auto cpu_ms =
            std::chrono::duration<double, std::milli>(cpu_end - cpu_start)
                .count();
        const auto ep_ms =
            std::chrono::duration<double, std::milli>(ep_end - ep_start)
                .count();
        std::cout << "YOLO one-shot latency_ms CPU=" << cpu_ms
                  << (yolo_gpu_only ? " OpenCL_EP_gpu_only=" :
                                       " OpenCL_EP_mixed=")
                  << ep_ms
                  << (yolo_gpu_only ? " speedup_CPU_over_gpu_only=" :
                                       " speedup_CPU_over_mixed=")
                  << cpu_ms / ep_ms << '\n';
        const double cpu_mean_ms =
            std::chrono::duration<double, std::milli>(cpu_repeat_end -
                                                       cpu_repeat_start)
                .count() /
            kMeasuredRuns;
        const double ep_mean_ms =
            ep_total_ms / kMeasuredRuns;
        std::cout << "YOLO warmed_mean_latency_ms runs=" << kMeasuredRuns
                  << " CPU=" << cpu_mean_ms
                  << (yolo_gpu_only ? " OpenCL_EP_gpu_only=" :
                                       " OpenCL_EP_mixed=")
                  << ep_mean_ms
                  << (yolo_gpu_only ? " speedup_CPU_over_gpu_only=" :
                                       " speedup_CPU_over_mixed=")
                  << cpu_mean_ms / ep_mean_ms
                  << '\n';
        continue;
      }
      const uint64_t count_before = compute_count(op_code->second);
      const uint64_t branch_concat_before =
          op_name == "SplitRoundTrip" ? compute_count(5) : 0;
      const uint64_t branch_conv_before =
          op_name == "SplitRoundTrip" ? compute_count(9) : 0;
      std::vector<Ort::Value> inputs;
      inputs.emplace_back(Ort::Value::CreateTensor<float>(
          memory, left.data(), left.size(), left_shape.data(), left_shape.size()));
      if (op_name != "Sigmoid" && op_name != "MaxPool" &&
          op_name != "AveragePool" && op_name != "SiLU" &&
        op_name != "Softmax" && op_name != "ReshapeRoundTrip" &&
        op_name != "TransposeRoundTrip" &&
        op_name != "UnsqueezeRoundTrip" &&
        op_name != "Split" && op_name != "SplitRoundTrip" &&
        op_name != "SplitPartialOutput" && op_name != "SplitUnequal" &&
        op_name != "ResizeRoundTrip") {
        inputs.emplace_back(Ort::Value::CreateTensor<float>(
            memory, right.data(), right.size(), right_shape.data(),
            right_shape.size()));
      }
      auto outputs = session.Run(Ort::RunOptions{nullptr}, input_names.data(),
                                 inputs.data(), inputs.size(),
                                 output_names.data(), output_names.size());
      if (op_name == "Split" || op_name == "SplitUnequal") {
        const std::vector<int64_t> first_shape{1, 2};
        const std::vector<int64_t> second_shape =
            op_name == "Split" ? std::vector<int64_t>{1, 2}
                               : std::vector<int64_t>{1, 4};
        if (outputs.size() != 2 ||
            outputs[0].GetTensorTypeAndShapeInfo().GetShape() != first_shape ||
            outputs[1].GetTensorTypeAndShapeInfo().GetShape() != second_shape) {
          throw std::runtime_error("ORT OpenCL Split returned incorrect outputs");
        }
        const float* first = outputs[0].GetTensorData<float>();
        const float* second = outputs[1].GetTensorData<float>();
        bool split_values_correct = first[0] == left[0] && first[1] == left[1];
        for (size_t i = 0; i < static_cast<size_t>(second_shape[1]); ++i) {
          split_values_correct &= second[i] == left[2 + i];
        }
        if (!split_values_correct) {
          throw std::runtime_error("ORT OpenCL Split returned incorrect data");
        }
        if (compute_count(op_code->second) <= count_before) {
          throw std::runtime_error(
              "Split output was correct but no OpenCL compute was observed");
        }
        std::cout << "PASS ORT Split vendor_id=0x" << std::hex
                  << ep_device.Device().VendorId() << std::dec
                  << " OpenCL_EP_compute_calls="
                  << compute_count(op_code->second) - count_before << '\n';
        continue;
      }
      if (op_name == "SplitPartialOutput") {
        if (outputs.size() != 2 ||
            outputs[0].GetTensorTypeAndShapeInfo().GetShape() !=
                std::vector<int64_t>{1, 2} ||
            outputs[1].GetTensorTypeAndShapeInfo().GetShape() !=
                std::vector<int64_t>{1, 2}) {
          throw std::runtime_error(
              "ORT OpenCL partial-output Split returned incorrect shapes");
        }
        const float* public_split = outputs[0].GetTensorData<float>();
        const float* consumed_split =
            outputs[1].GetTensorData<float>();
        if (public_split[0] != 3.0F || public_split[1] != 4.0F ||
            std::abs(consumed_split[0] -
                     1.0F / (1.0F + std::exp(-1.0F))) > 1e-5F ||
            std::abs(consumed_split[1] -
                     1.0F / (1.0F + std::exp(-2.0F))) > 1e-5F) {
          std::ostringstream detail;
          detail << "ORT OpenCL partial-output Split returned incorrect data "
                 << "vendor_id=0x" << std::hex << ep_device.Device().VendorId()
                 << std::dec << " s1=[" << public_split[0] << ","
                 << public_split[1] << "] sigmoid(s0)=[" << consumed_split[0]
                 << "," << consumed_split[1] << "]";
          throw std::runtime_error(detail.str());
        }
        if (compute_count(op_code->second) <= count_before) {
          throw std::runtime_error(
              "Partial-output Split was correct but no OpenCL compute was observed");
        }
        std::cout << "PASS ORT SplitPartialOutput vendor_id=0x" << std::hex
                  << ep_device.Device().VendorId() << std::dec
                  << " OpenCL_EP_compute_calls="
                  << compute_count(op_code->second) - count_before << '\n';
        continue;
      }
      const float* result = outputs[0].GetTensorData<float>();
      std::vector<float> expected_values;
      if (op_name == "Concat") {
        expected_values = {1.0F, 2.0F, 5.0F, 3.0F, 4.0F, 6.0F};
      } else if (op_name == "MaxPool") {
        expected_values = {6.0F, 8.0F, 14.0F, 16.0F};
      } else if (op_name == "AveragePool") {
        expected_values = {3.5F, 5.5F, 11.5F, 13.5F};
      } else if (op_name == "Conv") {
        expected_values = {12.0F, 16.0F, 24.0F, 28.0F};
      } else if (op_name == "ConvSiLU") {
        for (const float conv : {12.0F, 16.0F, 24.0F, 28.0F}) {
          expected_values.push_back(conv / (1.0F + std::exp(-conv)));
        }
      } else if (op_name == "DivBroadcast") {
        expected_values = {6, 4, 3, 12, 8, 6};
      } else if (op_name == "TransposeRoundTrip") {
        expected_values = {1.0F, 4.0F, 2.0F, 5.0F, 3.0F, 6.0F};
      } else if (op_name == "UnsqueezeRoundTrip") {
        expected_values = left;
      } else if (op_name == "ReshapeRoundTrip") {
        expected_values = left;
      } else if (op_name == "Softmax") {
        for (size_t row = 0; row < 2; ++row) {
          const size_t base = row * 3;
          const float max_value =
              std::max({left[base], left[base + 1], left[base + 2]});
          float sum = 0.0F;
          for (size_t col = 0; col < 3; ++col) {
            sum += std::exp(left[base + col] - max_value);
          }
          for (size_t col = 0; col < 3; ++col) {
            expected_values.push_back(
                std::exp(left[base + col] - max_value) / sum);
          }
        }
      } else if (op_name == "ResizeRoundTrip") {
        expected_values = {1.0F, 1.0F, 2.0F, 2.0F, 1.0F, 1.0F, 2.0F, 2.0F,
                           3.0F, 3.0F, 4.0F, 4.0F, 3.0F, 3.0F, 4.0F, 4.0F};
      } else if (op_name == "SplitRoundTrip") {
        const size_t plane = 160 * 160;
        expected_values.resize(130 * plane);
        for (size_t output_channel = 0; output_channel < 130; ++output_channel) {
          size_t source_channel;
          if (output_channel < 128) {
            source_channel = output_channel;
          } else {
            const size_t branch_channel = output_channel - 128;
            source_channel = branch_channel == 0 ? 0 : 63 + branch_channel;
          }
          for (size_t pixel = 0; pixel < plane; ++pixel) {
            const float value = left[source_channel * plane + pixel];
            expected_values[output_channel * plane + pixel] = value;
          }
        }
      } else {
        expected_values.resize(left.size());
        for (size_t i = 0; i < left.size(); ++i) {
          float expected = 0.0F;
           if (op_name == "Add") expected = left[i] + right[i];
           else if (op_name == "AddChain") expected = left[i] + 2.0F * right[i];
           else if (op_name == "AddSigmoid")
             expected = 1.0F / (1.0F + std::exp(-(left[i] + right[i])));
          else if (op_name == "Sub") expected = left[i] - right[i];
          else if (op_name == "Mul") expected = left[i] * right[i];
          else if (op_name == "Div") expected = left[i] / right[i];
           else if (op_name == "SiLU") {
             expected = left[i] / (1.0F + std::exp(-left[i]));
           } else if (op_name == "AddSiLU") {
             const float sum = left[i] + right[i];
             expected = sum / (1.0F + std::exp(-sum));
           } else {
            expected = 1.0F / (1.0F + std::exp(-left[i]));
          }
          expected_values[i] = expected;
        }
      }
      const auto actual_shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
      if (actual_shape != output_shape) {
        throw std::runtime_error("ORT OpenCL " + op_name +
                                 " returned an incorrect output shape");
      }
      for (size_t i = 0; i < expected_values.size(); ++i) {
        if (std::abs(result[i] - expected_values[i]) > 1e-5F) {
          throw std::runtime_error("ORT OpenCL " + op_name +
                                   " returned incorrect data at " +
                                   std::to_string(i) + ": got " +
                                   std::to_string(result[i]) + " expected " +
                                   std::to_string(expected_values[i]));
        }
      }
      const uint64_t count_after = compute_count(op_code->second);
      if (count_after <= count_before) {
        throw std::runtime_error(
            "Correct output but no OpenCL EP compute was observed for " +
            op_name + "; compiled_partitions=" +
            std::to_string(compile_count(op_code->second) - compile_before));
      }
      if (op_name == "AddChain" && count_after - count_before != 2)
        throw std::runtime_error("AddChain requires two OpenCL callbacks");
      if (op_name == "AddSigmoid" && compute_count(4) - sigmoid_before != 1)
        throw std::runtime_error("AddSigmoid requires an OpenCL Sigmoid callback");
      if (op_name == "SplitRoundTrip" &&
          (compute_count(5) - branch_concat_before != 1 ||
           compute_count(9) - branch_conv_before < 2)) {
        throw std::runtime_error(
            "Split branch test did not execute Split consumers in OpenCL");
      }
      std::cout << "PASS ORT " << op_name << " vendor_id=0x" << std::hex
                << ep_device.Device().VendorId() << std::dec
                << " OpenCL_EP_compute_calls=" << count_after - count_before
                << '\n';
    }
    FreeLibrary(ep_module);
    std::cout << "PASS registered OpenCL EP devices=" << opencl_devices << '\n';
  } catch (const Ort::Exception& ex) {
    std::cerr << "ORT registration failed: " << ex.what() << '\n';
    return 1;
  } catch (const std::exception& ex) {
    std::cerr << "OpenCL EP smoke failed: " << ex.what() << '\n';
    return 1;
  }
  FreeLibrary(ort_module);
  return 0;
}
