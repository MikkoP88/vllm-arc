#!/usr/bin/env python3
"""r362_dtype_probe.py — the live adapter probe for the r360 re-leg RED
(defect 4: the first real forward dies at hyperconnection.py:144,
`expected mat1 and mat2 to have the same dtype, but got: c10::Half !=
c10::BFloat16` -- engine dtype fp16, the HC linears' weights bf16).

The official NVIDIA reference (r354 extraction, nvidia/model.py:353/:561)
HARDCODES params_dtype=torch.bfloat16 for every HyperConnectionConfig --
our port is byte-faithful, so the port is NOT the defect; the official
engine must therefore resolve a bf16 dtype for this checkpoint. The
released config.json declares its native dtype via the NEW transformers
field name: text_config.dtype = 'bfloat16' (no torch_dtype anywhere).

The pinned core's ModelArchConfigConvertorBase.get_torch_dtype reads
exactly that: hf_config.dtype, then get_text_config().dtype, then
vision/encoder, then the safetensors params metadata. The r360 boot
resolved fp16, so the parse must be dropping the field before the engine
read. This probe isolates the adapter alone: parse the released
config.json through the REAL adapter bytes installed in the p74b image,
then report every dtype attribute the engine would read -- ending with
the engine's own get_torch_dtype call.

Run (throwaway container, CPU-only, W14 undisturbed):
  docker run --rm --entrypoint /bin/bash \\
    -v /models/qwen4-35b-a3b-fp8:/models/target:ro \\
    -v /root/build/r362_dtype_probe.py:/probe.py:ro \\
    vllm-arc:v0.30.0-b70-p74b -c '/opt/venv/bin/python3 /probe.py'
"""
import vllm_gaudi.models as m

assert m._HPU_AVAILABLE is False, "expected no habana on the arc image"
m.register_model()
import vllm_gaudi.xpu.patches.qwen4_moe_config as ad  # noqa: E402 -- the lazy-path + adapter registration MUST precede the parse (the probe's whole subject)

ad.apply()
ad.apply()  # idempotence (registry-key guard)

from vllm.transformers_utils.config import get_config  # noqa: E402 -- after register_model/apply: parse through the REAL registered wiring
from vllm.transformers_utils.model_arch_config_convertor import (  # noqa: E402
    ModelArchConfigConvertorBase,
)

cfg = get_config("/models/target", trust_remote_code=True)
print("R362_TYPE", type(cfg).__name__, "mro:", type(cfg).__mro__[1].__name__)
print("R362_CFG_DTYPE", getattr(cfg, "dtype", "ATTR_ABSENT"))
print("R362_CFG_TORCH_DTYPE", getattr(cfg, "torch_dtype", "ATTR_ABSENT"))
tc = cfg.get_text_config() if hasattr(cfg, "get_text_config") else None
print("R362_TEXT_TYPE", type(tc).__name__ if tc is not None else "NO_TEXT")
print(
    "R362_TEXT_DTYPE",
    getattr(tc, "dtype", "ATTR_ABSENT") if tc is not None else "NO_TEXT",
)
print(
    "R362_TEXT_TORCH_DTYPE",
    getattr(tc, "torch_dtype", "ATTR_ABSENT") if tc is not None else "NO_TEXT",
)
# the raw parsed dict: does the 'dtype' kwarg survive to_dict at all?
d = cfg.to_dict() if hasattr(cfg, "to_dict") else {}
print(
    "R362_DICT_DTYPE_KEYS",
    {k: d.get(k) for k in d if "dtype" in k},
)
print(
    "R362_TEXT_DICT_DTYPE_KEYS",
    {k: (d.get("text_config") or {}).get(k) for k in (d.get("text_config") or {}) if "dtype" in k},
)
# the EXACT call the engine's _get_and_verify_dtype makes:
eng = ModelArchConfigConvertorBase.get_torch_dtype(cfg, "/models/target", None, "hf")
print("R362_ENGINE_DTYPE_READ", eng)
print("R362_PROBE_DONE")
