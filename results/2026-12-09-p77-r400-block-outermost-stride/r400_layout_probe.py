"""r400 layout probe: reconstruct the qwen4 hybrid spec topology (TP2 rank)
and dump the wheel's OWN KVCacheTensors (group offsets + strides).

CPU-only (spec objects + pure-python assembly; no engine, no GPU).
Answers: do the four mamba groups alias from byte 0 (per-group byte_offset
reset) or tile within the block pitch?
"""
import sys
import traceback
from types import SimpleNamespace

import torch
from vllm.v1.core import kv_cache_utils as kcu
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    MLAAttentionSpec,
    MambaSpec,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

FP8 = torch.float8_e4m3fn

spec = {}
# 11 attn layers (10 target + 1 draft), page 589824 = 1 * 1152 * (256+256)*1
for i in range(11):
    spec[f"model.layers.{i}.self_attn"] = FullAttentionSpec(
        block_size=1152, num_kv_heads=1, head_size=256, dtype=FP8
    )
# 11 QSA idx layers, page 36864 = 1 * (1152//4) * 128
for i in range(11):
    spec[f"model.layers.{i}.qsa_idx"] = MLAAttentionSpec(
        block_size=1152, num_kv_heads=1, head_size=128, dtype=FP8,
        tokens_per_state=4, head_size_v=0,
    )
# 30 GDN layers, content 573440 (286720 bf16) padded to 589824
gdn = MambaSpec(
    block_size=1152, shapes=((286720,),), dtypes=(torch.bfloat16,),
    page_size_padded=589824, mamba_cache_mode="align",
)
for i in range(30):
    spec[f"model.layers.{i}.linear_attn"] = gdn
# 1 PLE layer: distinct content (conv + ssm), same padded page, replicated
ple = MambaSpec(
    block_size=1152, shapes=((4, 128), (2, 256)),
    dtypes=(FP8, torch.bfloat16), page_size_padded=589824,
    mamba_cache_mode="align", tp_replicated=True,
)
spec["model.layers.30.linear_attn"] = ple

vc = SimpleNamespace(
    cache_config=SimpleNamespace(
        get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLNHC,
        num_gpu_blocks_override=None,
        prefix_cache_retention_interval=0,
        mamba_cache_mode="align",
    ),
    scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
    attention_config=SimpleNamespace(hisparse_config=None),
    speculative_config=None,
    model_config=SimpleNamespace(
        max_model_len=262144,
        hf_config=SimpleNamespace(model_type="qwen4_moe"),
    ),
    parallel_config=SimpleNamespace(decode_context_parallel_size=1),
)


def main() -> int:
    groups = kcu.get_kv_cache_groups(vc, dict(spec))
    print(f"GROUPS: {len(groups)}")
    for gi, g in enumerate(groups):
        names = list(g.layer_names)
        print(
            f"  g{gi}: {len(names):2d} layers "
            f"spec={type(g.kv_cache_spec).__name__} "
            f"head={names[0]} page_b={g.kv_cache_spec.page_size_bytes}"
        )

    avail = 2074963968  # the live r394b allocation
    cfg = kcu.get_kv_cache_config_from_groups(vc, groups, avail)
    bpb = kcu._get_kv_cache_bytes_per_block(groups)
    print(
        f"bytes_per_block={bpb} num_blocks={cfg.num_blocks} "
        f"tensors={len(cfg.kv_cache_tensors)} "
        f"buffer={bpb * cfg.num_blocks}"
    )
    for gi, g in enumerate(groups):
        gnames = set(g.layer_names)
        for t in cfg.kv_cache_tensors:
            if set(t.layers) & gnames:
                print(
                    f"  g{gi} tensor: nlay={len(t.layers)} "
                    f"head={t.layers[0]} off={t.offset} "
                    f"lstride={t.layer_stride} bstride={t.block_stride} "
                    f"size={t.size}"
                )

    # Cross-group overlap census at block 0: the byte ranges each group's
    # tensors cover inside one block pitch.
    print("BLOCK-0 REGIONS (addr ranges [start, end) per group):")
    regions = []
    for gi, g in enumerate(groups):
        gnames = set(g.layer_names)
        for t in cfg.kv_cache_tensors:
            if set(t.layers) & gnames:
                n = len(t.layers)
                for l in range(n):
                    s = t.offset + l * t.layer_stride
                    # page bytes of this tensor's spec class
                    ps = kcu._get_per_layer_spec(g, t.layers[l]).page_size_bytes
                    regions.append((gi, t.layers[l], s, s + ps))
    regions.sort(key=lambda r: r[2])
    for gi, name, s, e in regions:
        print(f"  g{gi} {name}: [{s}, {e})")
    # pairwise overlaps
    overlaps = 0
    for i in range(len(regions)):
        for j in range(i + 1, len(regions)):
            if regions[i][3] > regions[j][2] and regions[j][3] > regions[i][2]:
                overlaps += 1
                if overlaps <= 12:
                    print(
                        f"  OVERLAP: g{regions[i][0]} {regions[i][1]} "
                        f"[{regions[i][2]},{regions[i][3]}) x "
                        f"g{regions[j][0]} {regions[j][1]} "
                        f"[{regions[j][2]},{regions[j][3]})"
                    )
    print(f"TOTAL_PAIRWISE_OVERLAPS={overlaps}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(3)
