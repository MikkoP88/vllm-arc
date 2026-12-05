# SPDX-License-Identifier: Apache-2.0
"""qwen4_moe_config.py — the qwen4_moe -> qwen4_exp config adapter
(P7.3 wiring delta 2, vllm_gaudi/xpu/patches/).

Provenance: the recipe image (``vllm/vllm-openai:qwen4``, vllm
0.1.dev26393, digest sha256:63a160daa7b2...) carries this as an ``elif
model_type == "qwen4_moe"`` branch in its own
``vllm/transformers_utils/config.py`` (image config.py:444-455,
self-described "Temporary adapter until Transformers supports
qwen4_moe configs"), extracted byte-exact at r354
(results/2026-12-05-p71-r354-qwen4-reference-extraction/). The released
Qwen4-35B-A3B checkpoints name ``model_type: qwen4_moe``; the adapter
rewrites it to ``qwen4_exp`` (plus the nested ``text_config`` /
``vision_config`` model_types) so the qwen4_exp config family parses
it. It never touches ``architectures`` — the
``Qwen4MoeForConditionalGeneration`` dispatch key survives.

Our vehicle differs in shape, not in law: our core (vllm 0.30.0,
ced6857) already ships its own ``Qwen4ExpConfig``
(``vllm.transformers_utils.configs.qwen4_exp``; the core's
``_CONFIG_REGISTRY`` already carries ``qwen4_exp`` / ``qwen4_exp_text``),
and its config loader resolves through ``_CONFIG_REGISTRY[model_type]
-> _register_config_class -> AutoConfig.from_pretrained``. So the same
rewrite lands here as a config CLASS: registering it under
``"qwen4_moe"`` lets the core's own flow construct it, and its
``from_dict`` applies the rewrite then delegates to the core's
``Qwen4ExpConfig.from_dict`` — the exact composition
P71_CONFIG_PARSE_VERIFIED proved on this core (all 40 layers, the
expert/PLE/indexer fields, the mtp block, and the nested text+vision
configs present; two advisory mrope warnings, non-fatal). The image's
``kwargs.setdefault("name_or_path", str(model))`` line has no class-form
counterpart: ``AutoConfig.from_pretrained`` supplies ``name_or_path``
itself on this path.

Wired from ``vllm_gaudi.models.register_model`` (the general-plugin
entry), so it applies in every process that can construct a ModelConfig,
including vLLM's model-inspection subprocess. Idempotent.
"""

from __future__ import annotations


def apply() -> None:
    """Register the adapter class under "qwen4_moe" in the core's own
    ``_CONFIG_REGISTRY`` (and thereby in transformers' AutoConfig via
    the core's ``_register_config_class``)."""

    from vllm.transformers_utils.config import _CONFIG_REGISTRY
    from vllm.transformers_utils.configs.qwen4_exp import Qwen4ExpConfig

    if "qwen4_moe" in _CONFIG_REGISTRY:
        return

    class Qwen4MoeConfig(Qwen4ExpConfig):
        """The image config.py:444-455 adapter, class form (see module
        docstring). from_dict applies the rewrite and delegates; the
        constructed object is a plain core ``Qwen4ExpConfig``."""

        model_type = "qwen4_moe"

        @classmethod
        def from_dict(cls, config_dict, **kwargs):
            for section in ("text", "vision"):
                if f"{section}_config" in config_dict:
                    config_dict[f"{section}_config"]["model_type"] = (
                        f"qwen4_exp_{section}"
                    )
            config_dict["model_type"] = "qwen4_exp"
            return Qwen4ExpConfig.from_dict(config_dict, **kwargs)

    _CONFIG_REGISTRY["qwen4_moe"] = Qwen4MoeConfig
