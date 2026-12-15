#define ORT_API_MANUAL_INIT
#include "onnxruntime_cxx_api.h"
#undef ORT_API_MANUAL_INIT

#if defined(_WIN32)
#include <Windows.h>
#else
#include <dlfcn.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

int main(int argc, char** argv) {
  if (argc != 7 && argc != 8) {
    std::cerr << "Usage: gpu_baseline_smoke ORT_DLL EP_DLL MODEL INPUT_F32 "
                 "VENDOR_ID_HEX ADAPTER_INDEX [disable-graph-optimization]\n";
    return 2;
  }
  const auto ort_path = std::filesystem::u8path(argv[1]);
  const auto ep_path = std::filesystem::u8path(argv[2]);
  const auto model_path = std::filesystem::u8path(argv[3]);
  const auto input_path = std::filesystem::u8path(argv[4]);
  const auto vendor_id = static_cast<uint32_t>(
      std::strtoul(argv[5], nullptr, 16));
  const auto adapter_index = std::string(argv[6]);

  const OrtApiBase* api_base = nullptr;
#if defined(_WIN32)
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
  api_base = get_api_base();
#else
  (void)ort_path;
  api_base = OrtGetApiBase();
#endif
  const OrtApi* api = api_base->GetApi(ORT_API_VERSION);
  if (!api) {
    std::cerr << "ORT API version is incompatible\n";
    return 1;
  }
  Ort::InitApi(api);
  try {
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "GPU baseline smoke");
    const bool cpu_mode = adapter_index == "cpu";
    const bool cl = adapter_index == "opencl";
    const std::string provider =
        cpu_mode ? "CPU" : (cl ? "OpenCL" : "WebGPU");
    if (!cpu_mode) {
#if defined(_WIN32)
    env.RegisterExecutionProviderLibrary(cl ? "opencl" : "webgpu", ep_path.wstring());
#else
    env.RegisterExecutionProviderLibrary(cl ? "opencl" : "webgpu", ep_path.string());
#endif
    }
    const auto devices = env.GetEpDevices();
    size_t selected_index = devices.size();
    if (!cpu_mode) {
    for (size_t i = 0; i < devices.size(); ++i) {
      const auto& device = devices[i];
      if (std::string(device.EpName()) == (cl ? "OpenCLExecutionProvider" : "WebGpuExecutionProvider") &&
          device.Device().VendorId() == vendor_id) {
        selected_index = i;
        break;
      }
    }
    if (selected_index == devices.size()) {
      for (size_t i = 0; i < devices.size(); ++i) {
        const auto& device = devices[i];
        std::cerr << "Available EP device: ep=" << device.EpName()
                  << " vendor=0x" << std::hex << device.Device().VendorId()
                  << std::dec << '\n';
      }
      throw std::runtime_error("No EP device matches requested vendor");
    }
    }

    Ort::SessionOptions options;
    if (const char* dump = std::getenv("MISA_SAVE_OPTIMIZED"))
      options.SetOptimizedModelFilePath(std::filesystem::u8path(dump).c_str());
    const bool disable_graph_optimization =
        argc == 8 && std::string(argv[7]) == "disable-graph-optimization";
    if (cl) {
      options.DisableMemPattern();
      // Preserve Q/DQ semantics while avoiding ORT's replication of DQ consumers.
      options.AddConfigEntry("session.disable_quant_qdq","1");
      options.AddConfigEntry("session.disable_qdq_constant_folding","1");
    }
    const bool ocr = argc == 8 && std::string(argv[7]) == "ocr";
    if (const char* batch = std::getenv("MISA_BATCH")) {
      Ort::ThrowOnError(api->AddFreeDimensionOverrideByName(
          options, "batch", std::atoi(batch)));
    }
    if (ocr) {
      Ort::ThrowOnError(api->AddFreeDimensionOverrideByName(options, "batch", 1));
      options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_BASIC);
    } else if (disable_graph_optimization) {
      options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
    }
    if (!cpu_mode) {
      options.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
      options.AppendExecutionProvider_V2(
          env, {devices[selected_index]},
          cl ? std::unordered_map<std::string, std::string>{} :
               std::unordered_map<std::string, std::string>{{"adapterIndex", adapter_index}});
    }
    const bool guide = std::getenv("OPENCL_EP_GUIDE_BENCH") != nullptr;
    const auto session_start = std::chrono::steady_clock::now();
    #if defined(_WIN32)
    Ort::Session session(env, model_path.wstring().c_str(), options);
#else
    Ort::Session session(env, model_path.string().c_str(), options);
#endif
    const auto session_end = std::chrono::steady_clock::now();

    Ort::AllocatorWithDefaultOptions allocator;
    std::vector<Ort::AllocatedStringPtr> input_name_storage;
    std::vector<const char*> input_names;
    std::vector<Ort::AllocatedStringPtr> output_name_storage;
    std::vector<const char*> output_names;
    for (size_t i = 0; i < session.GetInputCount(); ++i) {
      input_name_storage.push_back(session.GetInputNameAllocated(i, allocator));
      input_names.push_back(input_name_storage.back().get());
    }
    for (size_t i = 0; i < session.GetOutputCount(); ++i) {
      output_name_storage.push_back(
          session.GetOutputNameAllocated(i, allocator));
      output_names.push_back(output_name_storage.back().get());
    }
    if (input_names.size() != 1) {
      throw std::runtime_error("Expected one YOLO input");
    }

    std::ifstream input_file(input_path, std::ios::binary | std::ios::ate);
    if (!input_file) throw std::runtime_error("Cannot open YOLO input tensor");
    const auto byte_count = input_file.tellg();
    if (byte_count <= 0 ||
        static_cast<uint64_t>(byte_count) % sizeof(float) != 0) {
      throw std::runtime_error("Invalid YOLO input tensor file");
    }
    std::vector<float> input(static_cast<size_t>(byte_count) / sizeof(float));
    input_file.seekg(0);
    input_file.read(reinterpret_cast<char*>(input.data()), byte_count);
    if (!input_file) throw std::runtime_error("Cannot read YOLO input tensor");

    const auto type_info = session.GetInputTypeInfo(0);
    const auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
    auto shape = tensor_info.GetShape();
    // Resolve the input batch only at Run time, leaving the session graph
    // symbolic so dynamic Conv dispatch is actually exercised.
    if (const char* batch = std::getenv("MISA_RUNTIME_BATCH")) {
      if (shape.empty() || shape[0] != -1)
        throw std::runtime_error("MISA_RUNTIME_BATCH requires a symbolic first dimension");
      const auto value = std::stoll(batch);
      if (value <= 0) throw std::runtime_error("Invalid runtime batch");
      shape[0] = value;
    }
    size_t elements = 1;
    for (auto dim : shape) {
      if (dim <= 0 || static_cast<uint64_t>(dim) > SIZE_MAX / elements)
        throw std::runtime_error("Unresolved or oversized input shape");
      elements *= static_cast<size_t>(dim);
    }
    if (tensor_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        elements != input.size()) {
      throw std::runtime_error("YOLO input tensor shape/type mismatch");
    }
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,
                                              OrtMemTypeDefault);
    auto input_value = Ort::Value::CreateTensor<float>(
        memory, input.data(), input.size(), shape.data(), shape.size());
    Ort::RunOptions run_options{nullptr};
    Ort::SessionOptions cpu_options;
    cpu_options.SetIntraOpNumThreads(1);
    if (ocr) {
      Ort::ThrowOnError(api->AddFreeDimensionOverrideByName(cpu_options,"batch",1));
      cpu_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_BASIC);
    }
    if (disable_graph_optimization) cpu_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
    #if defined(_WIN32)
    Ort::Session cpu_session(env, model_path.wstring().c_str(), cpu_options);
#else
    Ort::Session cpu_session(env, model_path.string().c_str(), cpu_options);
#endif
    auto cpu_outputs = cpu_session.Run(run_options, input_names.data(),
                                       &input_value, 1, output_names.data(),
                                       output_names.size());
    const auto first_start = std::chrono::steady_clock::now();
    auto gpu_check_outputs = session.Run(
        run_options, input_names.data(), &input_value, 1, output_names.data(),
        output_names.size());
    const auto first_end = std::chrono::steady_clock::now();
    if (cpu_outputs.size() != gpu_check_outputs.size()) {
      throw std::runtime_error("GPU and ORT CPU output counts differ");
    }
    bool numeric_match = true;
    for (size_t output_index = 0; output_index < cpu_outputs.size();
         ++output_index) {
      const auto cpu_info =
          cpu_outputs[output_index].GetTensorTypeAndShapeInfo();
      const auto gpu_info =
          gpu_check_outputs[output_index].GetTensorTypeAndShapeInfo();
      if (cpu_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
          gpu_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
          cpu_info.GetShape() != gpu_info.GetShape()) {
        throw std::runtime_error("GPU and ORT CPU output shape/type differs");
      }
      const float* cpu_data = cpu_outputs[output_index].GetTensorData<float>();
      const float* gpu_data =
          gpu_check_outputs[output_index].GetTensorData<float>();
      float max_error=0;
      size_t mismatches=0;
      for (size_t element = 0; element < cpu_info.GetElementCount(); ++element) {
        if (!std::isfinite(cpu_data[element]) || !std::isfinite(gpu_data[element]))
          throw std::runtime_error("Non-finite model output");
        max_error=std::max(max_error,std::abs(cpu_data[element]-gpu_data[element]));
        const float tolerance = 1e-4F + 1e-4F * std::abs(cpu_data[element]);
        if (std::abs(cpu_data[element] - gpu_data[element]) > tolerance) {
          ++mismatches;
        }
      }
      std::cout << "output=" << output_index << " max_abs_error=" << max_error
                << " outside_1e-4_atol_rtol=" << mismatches << '\n';
      if (ocr && output_index == 0) {
        if (cpu_info.GetShape()!=std::vector<int64_t>{1,26,38})
          throw std::runtime_error("Unexpected OCR output");
        size_t matches=0;
        for(size_t i=0;i<26*38;i+=38) {
          const auto best=[](const float* p){return std::max_element(p,p+38)-p;};
          matches+=best(cpu_data+i)==best(gpu_data+i);
        }
        std::cout << "OCR top1=" << matches << "/26\n";
        if (matches!=26) throw std::runtime_error("OCR sequence mismatch");
      }
      if (mismatches) numeric_match=false;
    }
    if (numeric_match) std::cout << "PASS " << provider << " outputs match ORT CPU\n";
    if (std::getenv("OPENCL_EP_CHECK_ONLY")) return numeric_match ? 0 : 1;
    const int warmups = guide ? 20 : 2;
    for (int i = 0; i < warmups; ++i) {
      auto warmup = session.Run(run_options, input_names.data(),
                                &input_value, 1, output_names.data(),
                                output_names.size());
    }
    const int measured_runs = guide ? 100 : (std::getenv("YOLO_LONG_BENCH") ? 20 : 5);
    using Profile = void(ORT_API_CALL*)(uint32_t,uint64_t*,uint64_t*,uint64_t*,
        uint64_t*,uint64_t*,uint64_t*,uint64_t*,uint64_t*,uint64_t*);
    Profile profile=nullptr;
    uint64_t w0=0,k0=0,r0=0;
    const char* setting=std::getenv("OPENCL_EP_PROFILE");
    if (cl && setting && std::string(setting)=="1") {
#if defined(_WIN32)
      profile=reinterpret_cast<Profile>(GetProcAddress(GetModuleHandleW(ep_path.filename().c_str()),
                                                       "OpenClEpGetDeviceProfile"));
#else
      void* ep_module = dlopen(ep_path.c_str(), RTLD_NOW);
      profile = ep_module ? reinterpret_cast<Profile>(
          dlsym(ep_module, "OpenClEpGetDeviceProfile")) : nullptr;
#endif
      if (!profile) throw std::runtime_error("Missing OpenCL profile");
      profile(vendor_id,&w0,&k0,&r0,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr);
    }
    std::vector<double> run_ms;
    run_ms.reserve(measured_runs);
    size_t output_elements = 0;
    for (int i = 0; i < measured_runs; ++i) {
      const auto start = std::chrono::steady_clock::now();
      auto outputs = session.Run(run_options, input_names.data(),
                                 &input_value, 1, output_names.data(),
                                 output_names.size());
      const auto end = std::chrono::steady_clock::now();
      run_ms.push_back(
          std::chrono::duration<double, std::milli>(end - start).count());
      output_elements = 0;
      for (const auto& output : outputs) {
        output_elements +=
            output.GetTensorTypeAndShapeInfo().GetElementCount();
      }
      if (i + 1 == measured_runs) {
        // Recheck after all pool and constant-cache reuse, outside the timer.
        for (size_t j=0;j<outputs.size();++j) {
          const auto* ref=cpu_outputs[j].GetTensorData<float>();
          const auto* actual=outputs[j].GetTensorData<float>();
          const size_t count=cpu_outputs[j].GetTensorTypeAndShapeInfo().GetElementCount();
          if (outputs[j].GetTensorTypeAndShapeInfo().GetElementCount()!=count)
            throw std::runtime_error("Warmed output size changed");
          for (size_t k=0;k<count;++k)
            if (!std::isfinite(actual[k]) || std::abs(actual[k]-ref[k])>1e-4f+1e-4f*std::abs(ref[k]))
              numeric_match=false;
        }
      }
    }
    if (profile) {
      uint64_t w,k,r;
      profile(vendor_id,&w,&k,&r,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr);
      std::cout << "OpenCL per inference writes=" << (w-w0)/measured_runs
                << " kernels=" << (k-k0)/measured_runs << " reads=" << (r-r0)/measured_runs << '\n';
      if (w-w0!=uint64_t(measured_runs) ||
          r-r0<measured_runs*output_names.size() || k<=k0)
        throw std::runtime_error("Unexpected OpenCL transfer or kernel counts");
    }
    const double mean_ms =
        std::accumulate(run_ms.begin(), run_ms.end(), 0.0) / run_ms.size();
    if (guide) {
      using Milliseconds = std::chrono::duration<double, std::milli>;
      std::cout << "ORT=" << api_base->GetVersionString()
                << " session_ms=" << Milliseconds(session_end-session_start).count()
                << " first_run_ms=" << Milliseconds(first_end-first_start).count()
                << " warmups=" << warmups << "\nsamples_ms";
      for (double ms : run_ms) std::cout << ',' << ms;
      std::cout << '\n';
    }
    std::sort(run_ms.begin(), run_ms.end());
    std::cout << provider << " p50_ms=" << run_ms[(measured_runs-1)/2]
              << " p95_ms=" << run_ms[(95*measured_runs-1)/100]
              << " p99_ms=" << run_ms[(99*measured_runs-1)/100]
              << " runs_per_s=" << 1000.0/mean_ms << '\n';
    std::cout << (numeric_match ? "PASS" : "MISMATCH") << " GPU-only " << provider << " inference vendor_id=0x" << std::hex
              << vendor_id << std::dec << " adapterIndex=" << adapter_index
              << " graph_optimization="
              << (ocr ? "basic" : disable_graph_optimization ? "disabled" : "default")
              << " outputs=" << output_names.size()
              << " output_elements=" << output_elements
              << " warmed_mean_ms=" << mean_ms
              << " runs=" << measured_runs << '\n';
    if (!numeric_match) throw std::runtime_error("GPU output exceeds FP32 tolerance");
    return 0;
  } catch (const Ort::Exception& exception) {
    std::cerr << "GPU baseline ORT error: " << exception.what() << '\n';
    return 1;
  } catch (const std::exception& exception) {
    std::cerr << "GPU baseline error: " << exception.what() << '\n';
    return 1;
  }
}
