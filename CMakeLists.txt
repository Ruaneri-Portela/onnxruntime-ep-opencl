cmake_minimum_required(VERSION 3.20)
project(onnxruntime_ep_opencl VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(OPENCL_EP_RUNTIME_ONLY "Build standalone OpenCL runtime and tests without ORT SDK" OFF)
include(CTest)

find_package(OpenCL REQUIRED)

# Embed OpenCL C sources in the provider; no runtime source-file dependency.
set(OPENCL_EP_ADD_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/Generic/CL12/add.c")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${OPENCL_EP_ADD_SOURCE}")
file(READ "${OPENCL_EP_ADD_SOURCE}" OPENCL_EP_ADD_KERNEL)
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
configure_file(src/kernels/kernel_sources.h.in
  "${CMAKE_CURRENT_BINARY_DIR}/generated/kernel_sources.h" @ONLY)
add_library(opencl_ep_runtime STATIC src/runtime/opencl_runtime.cpp)
target_include_directories(opencl_ep_runtime PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
set_target_properties(opencl_ep_runtime PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(opencl_ep_runtime PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(opencl_ep_runtime PUBLIC OpenCL::OpenCL)
target_compile_definitions(opencl_ep_runtime PUBLIC CL_TARGET_OPENCL_VERSION=120)
target_compile_options(opencl_ep_runtime PRIVATE
  $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall;-Wextra;-Wpedantic>)

add_executable(opencl_ep_probe src/probe_main.cpp)
target_link_libraries(opencl_ep_probe PRIVATE opencl_ep_runtime)
if(BUILD_TESTING)
  add_executable(opencl_portability_smoke tests/opencl_portability_smoke.cpp)
  target_link_libraries(opencl_portability_smoke PRIVATE opencl_ep_runtime)
  add_test(NAME opencl_portability COMMAND opencl_portability_smoke)
  add_test(NAME opencl_portability_pinned COMMAND opencl_portability_smoke)
  set_tests_properties(opencl_portability_pinned PROPERTIES ENVIRONMENT "OPENCL_EP_PINNED_HOST_BUFFERS=1")
  add_test(NAME opencl_portability_uncached COMMAND opencl_portability_smoke)
  set_tests_properties(opencl_portability_uncached PROPERTIES ENVIRONMENT "OPENCL_EP_KERNEL_CACHE=0")
  add_test(NAME opencl_portability_profile COMMAND opencl_portability_smoke)
  set_tests_properties(opencl_portability_profile PROPERTIES ENVIRONMENT "OPENCL_EP_PROFILE=1;OPENCL_EP_ASYNC_UPLOADS=1")
endif()
if(OPENCL_EP_RUNTIME_ONLY)
  return()
endif()

set(ONNXRUNTIME_ROOT "" CACHE PATH "ONNX Runtime 1.32.0 SDK root")
if(NOT EXISTS "${ONNXRUNTIME_ROOT}/include/onnxruntime_ep_c_api.h")
  message(FATAL_ERROR
    "Set ONNXRUNTIME_ROOT to an ONNX Runtime SDK containing onnxruntime_ep_c_api.h")
endif()

if(EXISTS "${ONNXRUNTIME_ROOT}/VERSION_NUMBER")
  file(STRINGS "${ONNXRUNTIME_ROOT}/VERSION_NUMBER" ORT_SDK_VERSION LIMIT_COUNT 1)
  if(NOT ORT_SDK_VERSION STREQUAL "1.32.0")
    message(FATAL_ERROR "Expected ORT SDK 1.32.0, found '${ORT_SDK_VERSION}'")
  endif()
endif()

add_library(onnxruntime_providers_opencl SHARED src/ep/opencl_ep.cpp)
target_include_directories(onnxruntime_providers_opencl PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${ONNXRUNTIME_ROOT}/include")
target_link_libraries(onnxruntime_providers_opencl PRIVATE opencl_ep_runtime)
# Keep the plugin self-contained when loaded by an MSVC application: no
# libstdc++/libgcc/libwinpthread DLLs are searched on PATH by LoadLibraryEx.
if(MINGW)
  target_link_options(onnxruntime_providers_opencl PRIVATE -static)
endif()
target_compile_options(onnxruntime_providers_opencl PRIVATE
  $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall;-Wextra;-Wpedantic>)
set_target_properties(onnxruntime_providers_opencl PROPERTIES
  OUTPUT_NAME onnxruntime_providers_opencl
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES)
install(TARGETS onnxruntime_providers_opencl opencl_ep_probe
  RUNTIME DESTINATION bin LIBRARY DESTINATION lib)

add_executable(resident_chain_smoke tests/resident_chain_smoke.cpp)
target_link_libraries(resident_chain_smoke PRIVATE opencl_ep_runtime)

add_executable(resident_allocator_smoke tests/resident_allocator_smoke.cpp)
target_include_directories(resident_allocator_smoke PRIVATE
  "${ONNXRUNTIME_ROOT}/include")
target_link_libraries(resident_allocator_smoke PRIVATE opencl_ep_runtime)

if(WIN32)
  add_executable(resident_transfer_smoke tests/resident_transfer_smoke.cpp)
  target_include_directories(resident_transfer_smoke PRIVATE
    "${ONNXRUNTIME_ROOT}/include")
  target_link_libraries(resident_transfer_smoke PRIVATE opencl_ep_runtime)
  add_executable(ep_registration_smoke tests/ep_registration_smoke.cpp)
  target_include_directories(ep_registration_smoke PRIVATE
    "${ONNXRUNTIME_ROOT}/include")
  add_executable(ep_provider_probe tests/ep_provider_probe.cpp)
  target_include_directories(ep_provider_probe PRIVATE
    "${ONNXRUNTIME_ROOT}/include")
  add_executable(gpu_baseline_smoke tests/gpu_baseline_smoke.cpp)
  target_include_directories(gpu_baseline_smoke PRIVATE
    "${ONNXRUNTIME_ROOT}/include")
endif()
if(NOT WIN32)
  find_library(ONNXRUNTIME_LIBRARY NAMES onnxruntime
    HINTS
      "${ONNXRUNTIME_ROOT}/../lib"
      "${ONNXRUNTIME_ROOT}/lib"
      "/opt/homebrew/opt/onnxruntime/lib"
      "/usr/local/opt/onnxruntime/lib")
  if(NOT ONNXRUNTIME_LIBRARY)
    message(FATAL_ERROR "Could not locate the ONNX Runtime shared library")
  endif()
  add_executable(gpu_baseline_smoke tests/gpu_baseline_smoke.cpp)
  target_include_directories(gpu_baseline_smoke PRIVATE
    "${ONNXRUNTIME_ROOT}/include")
  target_link_libraries(gpu_baseline_smoke PRIVATE
    ${CMAKE_DL_LIBS}
    "${ONNXRUNTIME_LIBRARY}")
endif()
