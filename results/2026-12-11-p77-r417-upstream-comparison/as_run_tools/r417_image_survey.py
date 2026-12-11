"""r417_image_survey.py -- the upstream image FEATURE census (from the
IMAGE BYTES; OWNER DIRECTIVE 2026-12-11 comparison, the features axis).

Runs INSIDE a transient CPU-only container of the upstream image
(docker run --rm --entrypoint python3 <image> /leg/r417_image_survey.py)
-- no GPU, no engine boot. Every line is a fact read from the image's own
installed bytes, never from release notes. The local clone (main) is 800+
commits past the v0.35.0 release; the image is the release, so the image
is the only authoritative source for what the release ships.

Prints one `SURVEY <key> <value>` line per fact; a fact whose probe
raises prints `SURVEY <key> ERROR <type>` (kept honest, never hidden).
"""

import inspect
import sys
from typing import get_args


def fact(key: str, fn) -> None:
    try:
        print(f"SURVEY {key} {fn()!r}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"SURVEY {key} ERROR {type(e).__name__}: {e}", flush=True)


def main() -> int:
    fact("python", lambda: sys.version.split()[0])
    import torch

    fact("torch", lambda: torch.__version__)
    fact("torch_xpu_attr", lambda: hasattr(torch, "xpu"))

    def _triton():
        import triton

        return triton.__version__

    fact("triton", _triton)

    def _xpu_kernels():
        import vllm_xpu_kernels

        return getattr(vllm_xpu_kernels, "__version__", "no-__version__")

    fact("vllm_xpu_kernels", _xpu_kernels)

    def _lmcache():
        try:
            import lmcache  # noqa: F401

            return "PRESENT " + getattr(lmcache, "__version__", "?")
        except Exception as e:  # noqa: BLE001
            return f"ABSENT ({type(e).__name__})"

    fact("lmcache", _lmcache)

    import vllm

    fact("vllm", lambda: vllm.__version__)
    fact("vllm_file", lambda: vllm.__file__)

    def _arch(arch: str):
        from vllm.model_executor.models.registry import ModelRegistry

        return arch in ModelRegistry.get_supported_archs()

    for arch in (
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5ForCausalLM",
        "Qwen3_5MTP",
        "Qwen3_5MoeMTP",
        "Qwen3NextForCausalLM",
        "Qwen4ForCausalLM",
        "DSparkDraftModel",
        "Qwen3DSparkModel",
        "DFlashDraftModel",
    ):
        fact("arch_" + arch, lambda a=arch: _arch(a))

    def _spec_modules():
        import importlib.util

        base = "vllm.v1.worker.gpu.spec_decode."
        out = {}
        for name in ("mtp", "dspark", "dflash", "ngram", "eagle"):
            try:
                out[name] = importlib.util.find_spec(base + name) is not None
            except Exception as e:  # noqa: BLE001
                out[name] = f"ERROR {type(e).__name__}"
        return out

    fact("spec_decode_modules", _spec_modules)

    def _spec_src():
        import vllm.config.speculative as s

        src = inspect.getsource(s)
        return {k: src.count(k) for k in ("qwen3_5_mtp", "Qwen3_5MTP", "mtp_num_hidden_layers")}

    fact("spec_source_counts", _spec_src)

    def _spec_methods():
        from vllm.config.speculative import SpeculativeConfig

        for name in ("method", "methods"):
            ann = SpeculativeConfig.__annotations__.get(name)
            if ann is not None:
                vals = get_args(ann)
                if vals:
                    keys = ("mtp", "ngram", "eagle", "dflash", "dspark", "fly")
                    hits = sorted(v for v in vals if any(k in v for k in keys))
                    return name, "total", len(vals), hits
        return "no-method-annotation"

    fact("spec_method_literal", _spec_methods)

    def _kv_literal():
        from vllm.config.cache import CacheDType

        return list(get_args(CacheDType))

    fact("cache_dtype_literal", _kv_literal)

    def _kv_supported(modpath: str, cls: str):
        mod = __import__(modpath, fromlist=[cls])
        c = getattr(mod, cls)
        return list(getattr(c, "supported_kv_cache_dtypes", []))

    fact("fa_kv_dtypes", lambda: _kv_supported("vllm.v1.attention.backends.flash_attn", "FlashAttentionBackend"))
    fact(
        "xpu_attn_kv_dtypes",
        lambda: _kv_supported("vllm.v1.attention.backends.xpu_attn", "XpuAttentionBackend"),
    )

    def _xpu_quant():
        from vllm.platforms.xpu import XpuPlatform

        return sorted(XpuPlatform.supported_quantization)

    fact("xpu_supported_quantization", _xpu_quant)

    def _attn_selector():
        import vllm.platforms.xpu as x

        src = inspect.getsource(x)
        keys = ("XPU_ATTN", "FLASH_ATTN", "TRITON_ATTN", "TURBOQUANT", "cudagraph")
        return {k: src.count(k) for k in (*keys, "VLLM_XPU")}

    fact("xpu_platform_source_counts", _attn_selector)

    def _gdn_src():
        import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as g

        return g.__file__

    fact("gdn_module", _gdn_src)

    def _xpu_doc():
        # the docs are not shipped in the wheel image; the recipes are not
        # either -- recorded so the census never implies they were read here
        return "docs-not-in-image"

    fact("xpu_docs", _xpu_doc)
    print("R417_SURVEY_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
