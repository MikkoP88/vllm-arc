# SPDX-License-Identifier: Apache-2.0
"""sched_kv_config_handoff.py — scheduler-side worker-config handoff
(r421, the wrong-slot-plan fix, vllm_gaudi/xpu/patches/).

Exec-hook target: ``vllm.v1.engine.core``. Upstream v0.30.0's
``generate_scheduler_kv_cache_config`` deep-copies the worker
``KVCacheConfig`` and FLATTENS every ``UniformTypeKVCacheSpecs`` wrapper
group to its FIRST per-layer spec (``next(iter(...))``). On the qwen4
hybrid lane the wrapper over the 22 per-layer attention specs has the
11 compressed idx ``MLAAttentionSpec`` members FIRST in its dict, so the
EngineCore-side config carries group 5 as a bare idx spec -- a walker
that classifies per group sees NO full-attention group, and the
installed lmcint adapter's scheduler-role walk addressed every
attention/idx store and load through the MAMBA group-0 tracker table
(the r420 wrong-slot-plan defect: p2-SALAD output + 0-of-1536 MTP
acceptance over byte-true transfers -- the seam proved faithful, the
plan wrong).

The upstream flatten itself is removed by 43c1db8c (#61452, first
released v0.35.0). This hook is the fork's scoped fix on the v0.30.0
base -- NOT a backport of that commit: the flatten stays (the
scheduler's own consumers rely on the bare-spec form) and the ORIGINAL
unflattened worker config is attached to the returned scheduler config.
The adapter's scheduler-role walk reads the handoff (its log line reads
``LMCache scheduler walk source=handoff``); the proof
``tools/ar/r421_schedproof_p74s.py`` gates the pair.

Idempotent: the wrapper carries a marker attribute and re-installs are
no-ops; the attribute set on the config is a plain dataclass setattr
(KVCacheConfig is not frozen).
"""

from __future__ import annotations

import functools

from vllm.logger import init_logger

logger = init_logger("vllm.platforms.arc")

WORKER_CONFIG_ATTR = "arc_worker_kv_cache_config"
"""Attribute the wrapper sets on the returned scheduler config, holding
the ORIGINAL unflattened worker KVCacheConfig. The lmcint adapter's
scheduler-role walk reads this attribute (same literal there and in
tools/ar/r421_schedproof_p74s.py)."""

_HOOK_MARKER = "_arc_r421_handoff"


def _install(mod) -> None:
    """Wrap ``mod.generate_scheduler_kv_cache_config``. Idempotent."""
    fn = getattr(mod, "generate_scheduler_kv_cache_config", None)
    if fn is None:
        # vllm.v1.engine.core imports the function at module exec (line
        # 50); absence is wheel drift, and the adapter's fail-loud walk
        # gate would fire at boot -- say so here too.
        raise AttributeError(
            "sched_kv_config_handoff: target module has no "
            "generate_scheduler_kv_cache_config (wheel drift -- re-survey "
            "before re-pointing this hook)"
        )
    if getattr(fn, _HOOK_MARKER, False):
        return
    orig = fn

    @functools.wraps(orig)
    def _sched_cfg_with_worker_cfg(kv_cache_configs, *args, **kwargs):
        cfg = orig(kv_cache_configs, *args, **kwargs)
        if not kv_cache_configs:
            return cfg
        # The scheduler config is a deepcopy of the worker config with
        # the wrapper groups flattened; attach the worker ORIGINAL for
        # consumers that need the unflattened per-layer view (the lmcint
        # scheduler-role walk). kv_cache_configs[0] is the very config
        # the wheel deep-copies from (kv_cache_utils.py:2362 -- "all
        # workers have the same kv_cache_config except layer names"), so
        # the handoff is the scheduler config's own source, not a
        # parallel view. Guarded setattr: KVCacheConfig is a plain
        # dataclass today -- raise loud here if that ever changes.
        try:
            setattr(cfg, WORKER_CONFIG_ATTR, kv_cache_configs[0])
        except Exception as e:  # noqa: BLE001 — loud, at the single seam
            raise RuntimeError(
                "arc r421: sched_kv_config_handoff could not attach "
                f"{WORKER_CONFIG_ATTR} to the scheduler KVCacheConfig "
                f"({e!r}) -- the lmcint scheduler walk would use the "
                "FLATTENED config and misaddress every attention "
                "store/load (the r420 wrong-slot-plan defect)"
            ) from e
        return cfg

    setattr(_sched_cfg_with_worker_cfg, _HOOK_MARKER, True)
    mod.generate_scheduler_kv_cache_config = _sched_cfg_with_worker_cfg
    logger.info(
        "arc r421: generate_scheduler_kv_cache_config wrapped -- worker "
        "config handoff attached as %s",
        WORKER_CONFIG_ATTR,
    )
