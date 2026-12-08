#!/usr/bin/env python3
"""arc r396 structure probe (NO GPU, NO rig contact).

Asserts every r396 instrument/branch/ordering law of the gemma
two-head-size fix is present on disk in the fork kit adapter, with the
expected multiplicity. Companion to the full-diff end-to-end read (the
r389/r390 pre-ship law); a printed table + exit code are the gate.
"""

import sys

PATH = "vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py"

# (label, needle, expected_count)
CHECKS = [
    # -- ReqMeta + factory ---------------------------------------------
    ("ReqMeta field attn_extra_slot_mappings", "attn_extra_slot_mappings: list[torch.Tensor] | None = None", 1),
    ("factory param attn_block_size", "attn_block_size: int | None = None,\n        attn_extra_groups", 1),
    ("factory param attn_extra_groups", "attn_extra_groups: list[tuple[int, int]] | None = None", 1),
    ("factory _attn_bs resolution", "_attn_bs = attn_block_size if attn_block_size is not None else block_size", 1),
    ("factory extra mapping loop", "enumerate(request.attn_extra_slot_mappings)", 1),
    ("factory extra sm append", "attn_extra_slot_mappings.append(_xsm)", 1),
    ("factory extra size error", '"Attention group %d: the number of tokens is "', 1),
    ("constructor pass-through", "attn_extra_slot_mappings=attn_extra_slot_mappings", 1),
    # -- _init_lmcache_engine -------------------------------------------
    ("init signature engine_name", "engine_name: str | None = None", 1),
    ("init signature kvh override", "num_kv_heads_override: int | None = None", 1),
    ("init signature hs override", "head_size_override: int | None = None", 1),
    ("init signature pool ratio", "pool_scale_ratio: int | None = None", 1),
    ("identity-keyed builder name", "_lm_name = engine_name or ENGINE_NAME", 1),
    ("extras config deepcopy", "_build_cfg = _copy.deepcopy(lmcache_config)", 1),
    ("extras async loading off", "_build_cfg.enable_async_loading = False", 1),
    ("extras no disk", "_build_cfg.local_disk = None", 1),
    ("extras pool scale log", '"Attn extra engine CPU pool scaled %d GB -> %d GB "', 1),
    ("engine_id suffix law", "rpc_engine_id = engine_name.replace(ENGINE_NAME, rpc_engine_id, 1)", 1),
    ("builder call keyed name", "_lm_name,", 1),
    ("head_size override resolution",
     "head_size_override\n        if head_size_override is not None\n"
     "        else model_config.get_head_size()", 1),
    ("num_kv_head override resolution",
     "num_kv_heads_override\n        if num_kv_heads_override is not None\n"
     "        else model_config.get_num_kv_heads(parallel_config)", 1),
    # -- __init__ bookkeeping + walk -----------------------------------
    ("bookkeeping _attn_groups", "self._attn_groups: list[dict] = []", 1),
    ("bookkeeping primary geom", "self._attn_primary_geom: tuple | None = None", 1),
    ("bookkeeping attn block size", "self._attn_block_size: int | None = None", 1),
    ("bookkeeping extra groups", "self._attn_extra_groups: list[tuple[int, int]] = []", 1),
    ("bookkeeping extra engines", "self._attn_extra_engines: list = []", 1),
    ("bookkeeping extra kvcaches", "self._attn_extra_kvcaches: list = []", 1),
    ("walk-entry widening", 'len(getattr(kv_cache_config, "kv_cache_groups", [])) > 1', 1),
    ("walk needed gate", "if _walk_needed:", 1),
    ("per-group census append", "attn_groups.append(", 2),
    ("wrapper census geom capture", "group_attn_geom = (", 1),
    ("primary layer names law", 'attn_groups[0]["layer_names"]', 2),
    ("extra groups derived", '(g["group_idx"], g["block_size"])', 1),
    ("chunk LCM law raise", "chunk-shrink class", 1),
    ("chunk LCM modulo check", 'config.chunk_size % int(_ag["block_size"]) != 0', 1),
    ("multi-group layerwise disable", "Multi-group attention models do not support", 1),
    ("multi-group census log", "LMCache multi-group attention:", 1),
    ("plain-arm idx subclass guard", 'getattr(spec, "tokens_per_state", 1) > 1', 1),
    # -- scheduler + worker init ----------------------------------------
    ("scheduler primary mirror", "_sched_kvh, _sched_hs = self._attn_primary_geom", 1),
    ("worker init extras loop", 'f"{ENGINE_NAME}-attn{_xg[\'group_idx\']}"', 1),
    ("extra engine built log", "LMCache attn extra engine built:", 1),
    # -- register --------------------------------------------------------
    ("per-group p628 gate", "carries mixed per-layer", 1),
    ("per-group gate new raise text", "bug, not a model limitation", 1),
    ("walk-less else gate verbatim", "boot with ARC_LMC=0 for this model.", 1),
    ("pure-attention register branch", "if self._attn_layer_names and self._mamba_group_idx is None:", 1),
    ("multi-group register log", '"Multi-group register_kv_caches: %d primary attn "', 1),
    ("extras registration block", "self._attn_extra_kvcaches.append(_xkvs)", 1),
    ("extras registration log", "LMCache extra attn register:", 1),
    ("extras missing raise", "'s tensors missing from ", 1),
    ("generalized vacuity guard", "extra attention engines built but not all", 1),
    # -- store paths -----------------------------------------------------
    ("lag ax tuple kind", '"ax",', 1),
    ("flush extras replay set", "extra_failed: set[str] = set()", 1),
    ("flush attn skip law", "or rid in extra_failed", 1),
    ("immediate extras-first flag", "_extra_imm_failed = False", 1),
    ("immediate consistency law", "Immediate extra attn store failed", 1),
    ("flush consistency law", "dropping its pending primary attn", 1),
    # -- load path --------------------------------------------------------
    ("load extras retrieve", "x_ret = _xeng.retrieve(", 1),
    ("load extras slot slice", "slot_mapping=_xms[_xi].to(device)[", 1),
    ("load equality raise", "Extra attn retrieve mismatch", 1),
    ("load extras served counter", "extras_served = 0", 1),
    ("instrument extras arg", "extras_served,", 1),
    ("instrument extras form", '"extras=%d tokens",', 1),
    # -- call sites -------------------------------------------------------
    ("call-site attn_block_size x4", "attn_block_size=self._attn_block_size,", 4),
    ("call-site attn_extra_groups x4", "attn_extra_groups=(self._attn_extra_groups or None),", 4),
    # -- r43 view guard ---------------------------------------------------
    ("r43 layout-drift guard", "attn pool view permute is not contiguous", 1),
    ("r43 guard refusal law", "refusing to reshape a silent copy", 1),
]

# ordering laws: (label, earlier needle, later needle)
ORDER_CHECKS = [
    ("flush order: extras AFTER idx replay",
     "idx_failed: set[str] = set()",
     "extra_failed: set[str] = set()"),
    ("flush order: extras BEFORE primary attn loop",
     "extra_failed: set[str] = set()",
     '_slice_budget = int(os.environ.get("LMC_STORE_SLICE_TOKENS"'),
    ("immediate order: extras BEFORE primary store",
     "_extra_imm_failed = False", 'if _extra_imm_failed:'),
    ("walk order: census BEFORE bookkeeping",
     "self._attn_groups = attn_groups",
     "self._attn_extra_groups = ["),
    ("register order: gate BEFORE branch chain",
     "if self._attn_layer_names and self._mamba_group_idx is None:",
     "self._attn_extra_kvcaches.append(_xkvs)"),
]


def main() -> int:
    with open(PATH, encoding="utf-8", newline="") as fh:
        text = fh.read()
    lines = text.splitlines()
    fails = 0
    print("== r396 structure probe:", PATH)
    for label, needle, expect in CHECKS:
        got = text.count(needle)
        status = "OK" if got == expect else "FAIL"
        if got != expect:
            fails += 1
        print(f"[{status}] {label}: {got}/{expect}")
    for label, early, late in ORDER_CHECKS:
        el = next((i for i, ln in enumerate(lines) if early in ln), None)
        ll = next((i for i, ln in enumerate(lines) if late in ln), None)
        ok = el is not None and ll is not None and el < ll
        if not ok:
            fails += 1
        print(f"[{'OK' if ok else 'FAIL'}] {label}: {el} < {ll}")
    print(f"== probe done: {len(CHECKS) + len(ORDER_CHECKS)} checks, {fails} fails")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
