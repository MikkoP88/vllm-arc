import torch

# r393 fix probe (run on the p74j image, CPU-only, --rm): prove the
# portable dtype->bytes form BEFORE re-shipping the kit. The r392 cell-A
# boot death located the defect at vllm_v1_adapter.py:1924 -- the r390
# pool-sizing block guards hasattr(kv_dtype, "element_size") and the
# wheel's torch.dtype objects DO NOT carry it (the raise fired with
# kv_dtype=torch.uint8, the fp8-KV storage dtype under the r370 posture).
# This probe decides the fix form: the tensor form if torch.empty((),
# dtype=dt).element_size() works for every dtype the sizing can read
# (uint8 main-KV storage, bfloat16 spec rows, fp8 idx posture, fp16/fp32
# dense forms), else a static map.
print("torch", torch.__version__)
print("hasattr_dtype_element_size:", hasattr(torch.uint8, "element_size"))
print("hasattr_dtype_itemsize:", hasattr(torch.uint8, "itemsize"))
for name, dt in (("uint8", torch.uint8),
                 ("bfloat16", torch.bfloat16),
                 ("float16", torch.float16),
                 ("float32", torch.float32),
                 ("fp8_e4m3fn", torch.float8_e4m3fn),
                 ("fp8_e5m2", torch.float8_e5m2)):
    try:
        es = torch.empty((), dtype=dt).element_size()
        print("TENSOR_FORM_OK", name, int(es))
    except Exception as exc:  # noqa: BLE001
        print("TENSOR_FORM_FAIL", name, repr(exc))
print("PROBE_DONE")
