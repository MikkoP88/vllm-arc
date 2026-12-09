"""r398 structure probe -- the mamba per-group pool-view fix (P7.7b).

Presence/multiplicity + ordering laws for the arc r398 forms in the fork
kit adapter (vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py). Derived
from the landed bytes (every expected count re-derived by grep before
encoding); the probe pins the layout so any later drift fails loudly.

Run from the repo root:
    python results/2026-12-09-p77-r398-mamba-pool-view/probe_r398_structure.py

stdlib only. Writes its report with newline="n" next to itself and exits
nonzero on any failure.
"""

from __future__ import annotations

import sys
from pathlib import Path

KIT = Path("vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py")
HERE = Path(__file__).resolve().parent
OUT = HERE / "probe_r398_structure.out"

# form -> expected substring count in the kit file
FORMS: list[tuple[str, str, int]] = [
    # __init__ fields
    ("init_field_group_layers",
     "self._mamba_group_layers: list[list[str]] = []", 1),
    ("init_field_psb_padded",
     "self._mamba_page_size_padded: int | None = None", 1),
    # walk locals + captures (the 12-space indented walk local, not the field)
    ("walk_local_group_layers",
     "\n            mamba_group_layers: list[list[str]] = []", 1),
    ("walk_group_mamba_names_init",
     "group_mamba_names: list[str] = []", 1),
    ("walk_wrapper_psb_capture",
     "self._mamba_page_size_padded = (\n", 1),
    ("walk_wrapper_name_append",
     "group_mamba_names.append(layer_name)", 1),
    ("walk_wrapper_group_append",
     "mamba_group_layers.append(list(group_mamba_names))", 1),
    ("walk_plain_group_append",
     "mamba_group_layers.append(list(group.layer_names))", 1),
    ("walk_plain_psb_capture",
     "self._mamba_page_size_padded = spec.page_size_bytes", 1),
    ("walk_tail_assign",
     "self._mamba_group_layers = mamba_group_layers", 1),
    # register site: the gated legacy view + the per-group derivation
    ("reg_psb_local",
     "_psb_padded = self._mamba_page_size_padded", 1),
    ("reg_psb_assert",
     "assert _psb_padded is not None", 1),
    ("reg_exact_divisibility",
     "num_blocks * page_bytes == storage.nbytes()", 1),
    ("reg_exact_psb_match",
     "page_bytes == _psb_padded", 1),
    ("reg_legacy_view_gated",
     "raw.view(torch.uint8).view(num_blocks, page_bytes)", 1),
    ("reg_else_pool_views",
     "\n                    pool_views = []", 1),
    ("reg_raw_u8",
     "_raw_u8 = raw.view(torch.uint8)", 1),
    ("reg_group_loop",
     "for g_layers in self._mamba_group_layers:", 1),
    ("reg_psb_from_tensors",
     "int(_t1.storage_offset()) * _eb - _off0_b", 1),
    ("reg_psb_crosscheck",
     "_g_psb == _psb_padded", 1),
    ("reg_stride_assert",
     "_stride0_b in (", 1),
    ("reg_region_bound_assert",
     "_off0_b + _region <= storage.nbytes()", 1),
    ("reg_region_view",
     ".view(_npages * len(g_layers), _g_psb)", 1),
    ("reg_assign_pool_views",
     "self._mamba_kvcaches = pool_views", 1),
    ("reg_post_init",
     "self.mamba_engine.post_init(kvcaches=pool_views)", 1),
    ("reg_kvcaches_pool_views_both",
     "kvcaches=pool_views", 2),
    ("reg_ptr_init_once",
     "self.mamba_engine.gpu_connector.initialize_kvcaches_ptr(", 1),
    ("reg_log_line",
     "Mamba pool (arc r398 per-group regions)", 1),
    # connector dedup tuple key
    ("dedup_ptr",
     "t.untyped_storage().data_ptr(),", 1),
    ("dedup_offset",
     "int(t.storage_offset()),", 1),
    ("dedup_shape",
     "tuple(t.shape),", 1),
    # seedless pool-path fail-loud guards
    ("guard_count",
     "if len(self.kvcaches or []) != 1:", 2),
    ("guard_store_msg",
     "arc r398: seedless mamba store", 1),
    ("guard_load_msg",
     "arc r398: seedless mamba load", 1),
    # fail-loud assert texts
    ("assert_derived_psb",
     "arc r398: derived mamba padded page", 1),
    ("assert_head_missing",
     "arc r398: mamba group head tensor missing", 1),
    ("assert_second_missing",
     "arc r398: mamba group second tensor", 1),
    ("assert_stride_text",
     "arc r398: mamba layer page stride", 1),
    ("assert_region_text",
     "arc r398: mamba group region", 1),
]

# name -> ordered needles (strictly increasing file positions required)
ORDERING: list[tuple[str, list[str]]] = [
    ("register_exact_branch", [
        "assert _psb_padded is not None",
        "num_blocks * page_bytes == storage.nbytes()",
        "page_bytes == _psb_padded",
        "raw.view(torch.uint8).view(num_blocks, page_bytes)",
    ]),
    ("register_else_branch_chain", [
        "num_blocks * page_bytes == storage.nbytes()",
        "\n                    pool_views = []",
        "_raw_u8 = raw.view(torch.uint8)",
        "for g_layers in self._mamba_group_layers:",
        "int(_t1.storage_offset()) * _eb - _off0_b",
        "_g_psb == _psb_padded",
        "_stride0_b in (",
        "_off0_b + _region <= storage.nbytes()",
        ".view(_npages * len(g_layers), _g_psb)",
        "self.mamba_engine.post_init(kvcaches=pool_views)",
        "self.mamba_engine.gpu_connector.initialize_kvcaches_ptr(",
    ]),
    ("walk_capture_chain", [
        "group_mamba_names: list[str] = []",
        "group_mamba_names.append(layer_name)",
        "mamba_group_layers.append(list(group_mamba_names))",
        "mamba_group_layers.append(list(group.layer_names))",
        "self._mamba_group_layers = mamba_group_layers",
    ]),
    ("dedup_tuple_order", [
        "t.untyped_storage().data_ptr(),",
        "int(t.storage_offset()),",
        "tuple(t.shape),",
    ]),
]


def main() -> int:
    text = KIT.read_text(encoding="utf-8")
    lines: list[str] = []
    fails = 0
    for name, needle, expected in FORMS:
        got = text.count(needle)
        ok = got == expected
        fails += 0 if ok else 1
        lines.append(
            f"{'PASS' if ok else 'FAIL'} {name}: "
            f"count {got} expected {expected} ({needle!r})"
        )
    for name, needles in ORDERING:
        positions: list[int] = []
        chain_ok = True
        for needle in needles:
            idx = text.find(needle)
            if idx < 0:
                chain_ok = False
                positions.append(-1)
            else:
                positions.append(idx)
        strictly_increasing = all(
            positions[i] < positions[i + 1]
            for i in range(len(positions) - 1)
        )
        ok = chain_ok and strictly_increasing
        fails += 0 if ok else 1
        lines.append(
            f"{'PASS' if ok else 'FAIL'} {name}: positions {positions}"
        )
    # the to_gpu/from_gpu guards each precede their method's pool access
    store_guard = text.find("arc r398: seedless mamba store")
    load_guard = text.find("arc r398: seedless mamba load")
    pool_togpu = text.find("pool = self.kvcaches[0]  # ")
    pool_positions = []
    start = 0
    while True:
        idx = text.find("pool = self.kvcaches[0]", start)
        if idx < 0:
            break
        pool_positions.append(idx)
        start = idx + 1
    guard_ok = (
        len(pool_positions) == 2
        and 0 <= store_guard < pool_positions[0]
        and 0 <= load_guard < pool_positions[1]
        and 0 <= pool_togpu == pool_positions[0]
    )
    fails += 0 if guard_ok else 1
    lines.append(
        f"{'PASS' if guard_ok else 'FAIL'} seedless_guards_precede_pool: "
        f"store_guard {store_guard} load_guard {load_guard} "
        f"pool_positions {pool_positions}"
    )
    total = len(FORMS) + len(ORDERING) + 1
    lines.append(
        f"R398_PROBE_{'OK' if fails == 0 else 'FAIL'} "
        f"{total - fails}/{total} checks"
    )
    with OUT.open("w", newline="\n", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
