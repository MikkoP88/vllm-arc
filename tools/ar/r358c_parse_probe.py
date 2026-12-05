#!/usr/bin/env python3
"""r358c_parse_probe.py — the live adapter probe for the r358b RED
finding: does the checkpoint's top-level quantization_config survive
our qwen4_moe config adapter (the r356 class form, delegating to the
core's Qwen4ExpConfig)?

The r358b paged re-leg boot printed `quantization=fp8,
quantization_config=None` in the engine config -- but that boot passed
--quantization fp8 (the qwen38 lane default), which overrides the
parsed scheme.  This probe isolates the adapter alone: parse the
released config.json through the REAL adapter bytes installed in the
p74 image, then report the surviving quantization_config.

Run (throwaway container, CPU-only, W14 undisturbed):
  docker run --rm --entrypoint /bin/bash \\
    -v /models/qwen4-35b-a3b-fp8:/models/target:ro \\
    -v /root/build/r358c_parse_probe.py:/probe.py:ro \\
    vllm-arc:v0.30.0-b70-p74 -c '/opt/venv/bin/python3 /probe.py'
"""
import vllm_gaudi.models as m

assert m._HPU_AVAILABLE is False, "expected no habana on the arc image"
m.register_model()
import vllm_gaudi.xpu.patches.qwen4_moe_config as ad  # noqa: E402 -- the lazy-path + adapter registration MUST precede the parse (the probe's whole subject)

ad.apply()
ad.apply()  # idempotence (registry-key guard)

from vllm.transformers_utils.config import get_config  # noqa: E402 -- after register_model/apply: parse through the REAL registered wiring

cfg = get_config("/models/target", trust_remote_code=True)
print("R358C_TYPE", type(cfg).__name__, "mro:", type(cfg).__mro__[1].__name__)
print("R358C_MODEL_TYPE", cfg.model_type)
print("R358C_ARCH", getattr(cfg, "architectures", None))
qc = getattr(cfg, "quantization_config", "ATTR_ABSENT")
print("R358C_TOP_QC", qc)
t = getattr(cfg, "text_config", None)
tqc = getattr(t, "quantization_config", "ATTR_ABSENT") if t is not None else "NO_TEXT"
print("R358C_TEXT_QC", tqc)
print("R358C_PROBE_DONE")
