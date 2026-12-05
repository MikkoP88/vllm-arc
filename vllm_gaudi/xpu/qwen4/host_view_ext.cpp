// PORT r355 (P7.2, 2026-12-05): verbatim from the radiance donor
// vllm_gaudi/models/qwen4_exp/xpu/host_view_ext.cpp (LF-native bytes kept; donor read-only
// per the fork-model law; source sha256 in results/2026-12-05-p72-r355-qwen4-radiance-port/port_manifest.txt).
// Rewrites: none.
// host_view_ext.cpp — wrap a PINNED HOST pointer as an XPU tensor.
//
// The W8b cold tier: non-resident experts stay in pinned host rows and the
// cold GEMM reads them in place over the interconnect (the 2xR9700 recipe's
// UVA trick, verified on XPU: bit-exact reads, see usm_probe2). at::from_blob
// refuses host pointers for device options ("ptr is not a device type
// pointer"), so the Storage/DataPtr is built by hand with device kXPU. The
// caller owns the host tensor and must keep it alive for the view's lifetime.
#include <torch/extension.h>
#include <ATen/ATen.h>

torch::Tensor host_view_xpu(int64_t ptr, c10::IntArrayRef sizes,
                            at::ScalarType dtype, int64_t device_index) {
  auto opts = at::TensorOptions().dtype(dtype).device(at::kXPU);
  int64_t bytes = c10::elementSize(dtype);
  for (auto s : sizes) bytes *= s;
  c10::Device dev(c10::DeviceType::XPU, (c10::DeviceIndex)device_index);
  at::DataPtr dp(reinterpret_cast<void*>(ptr), reinterpret_cast<void*>(ptr),
                 [](void*) {}, dev);
  c10::Storage storage(c10::Storage::use_byte_size_t(), bytes, std::move(dp),
                       /*allocator=*/nullptr, /*resizable=*/false);
  auto t = at::empty({0}, opts);
  auto strides = c10::contiguous_strides(sizes);
  t.set_(std::move(storage), 0, sizes, strides);
  return t;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("host_view_xpu", &host_view_xpu,
        "Wrap a pinned host pointer as an XPU tensor (W8b cold tier)");
}
