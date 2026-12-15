#include "opencl_ep/opencl_runtime.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
struct Buffer {
  cl_mem handle;
  Buffer(const opencl_ep::DeviceInfo& d, size_t count)
      : handle(opencl_ep::allocate_resident_buffer(d, count * sizeof(float))) {}
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() { opencl_ep::release_resident_buffer(handle); }
};

void verify(const std::vector<float>& actual, const std::vector<float>& expected) {
  for (size_t i = 0; i < expected.size(); ++i)
    if (!std::isfinite(actual[i]) ||
        std::abs(actual[i] - expected[i]) > 1e-4f * (1.f + std::abs(expected[i])))
      throw std::runtime_error("Mismatch at element " + std::to_string(i));
}

void test(opencl_ep::DeviceInfo d) {
  constexpr size_t count = 259;
  std::vector<float> a(count), b(count), actual(count), expected(count);
  for (size_t i = 0; i < count; ++i) {
    a[i] = static_cast<float>(static_cast<int>(i % 19) - 9) / 8.f;
    b[i] = static_cast<float>(i % 13) / 4.f;
    expected[i] = a[i] + b[i];
  }
  d.resident = false;
  opencl_ep::execute_add(d, a.data(), b.data(), actual.data(), count);
  verify(actual, expected);
  d.resident = true;
  Buffer da(d, count), db(d, count), dc(d, count);
  opencl_ep::write_resident_buffer(d, da.handle, a.data(), count * sizeof(float));
  opencl_ep::write_resident_buffer(d, db.handle, b.data(), count * sizeof(float));
  for (int i = 0; i < 3; ++i)
    opencl_ep::execute_resident_add(d, da.handle, db.handle, dc.handle, count);
  opencl_ep::read_resident_buffer(d, dc.handle, actual.data(), count * sizeof(float));
  verify(actual, expected);

  constexpr size_t ic = 8, oc = 32, h = 5, w = 7, p = h * w;
  std::vector<float> x(ic*p), weights(oc*ic), bias(oc), y(oc*p), ref(oc*p);
  for (size_t i = 0; i < x.size(); ++i) x[i] = (static_cast<int>(i % 17)-8)/8.f;
  for (size_t i = 0; i < weights.size(); ++i) weights[i] = (static_cast<int>(i % 11)-5)/16.f;
  for (size_t c = 0; c < oc; ++c) {
    bias[c] = static_cast<float>(c) / 32.f;
    for (size_t j = 0; j < p; ++j) {
      float v = bias[c];
      for (size_t k = 0; k < ic; ++k) v += x[k*p+j]*weights[c*ic+k];
      ref[c*p+j] = v;
    }
  }
  d.resident = false;
  opencl_ep::execute_conv2d(d, x.data(), weights.data(), bias.data(), y.data(),
                            1, ic, h, w, oc, h, w, 1, 1, 1, 1, 0, 0, 1, 1, 1);
  verify(y, ref);
  d.resident = true;
  Buffer dx(d, x.size()), dw(d, weights.size()), dbias(d, bias.size()), dy(d, y.size());
  opencl_ep::write_resident_buffer(d, dx.handle, x.data(), x.size()*sizeof(float));
  opencl_ep::write_resident_buffer(d, dw.handle, weights.data(), weights.size()*sizeof(float));
  opencl_ep::write_resident_buffer(d, dbias.handle, bias.data(), bias.size()*sizeof(float));
  for (int i = 0; i < 3; ++i)
    opencl_ep::execute_conv2d(d, reinterpret_cast<const float*>(dx.handle),
        reinterpret_cast<const float*>(dw.handle), reinterpret_cast<const float*>(dbias.handle),
        reinterpret_cast<float*>(dy.handle), 1, ic, h, w, oc, h, w, 1, 1, 1, 1, 0, 0, 1, 1, 1);
  opencl_ep::read_resident_buffer(d, dy.handle, y.data(), y.size()*sizeof(float));
  verify(y, ref);
  std::cout << "PASS " << d.device_name << " (" << d.opencl_c_version << ")\n";
}
} // namespace

int main() {
  try {
    const auto devices = opencl_ep::enumerate_devices();
    if (devices.empty()) throw std::runtime_error("No compatible OpenCL device");
    for (auto d : devices) test(d);
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
