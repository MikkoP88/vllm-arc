#!/usr/bin/env python3
"""r358b_stage_ple_qwen4.py — stage the PLE n-gram int6 store for the
qwen4-35b-a3b checkpoint (the P7.4 PLE-pager enablement).

WHY (the r358 first-serve finding): the checkpoint ships the n-gram
table as 128 raw F8_E4M3 shards of [1250028, 128] plus ONE BF16
per-tensor weight_scale — 160,003,584 rows x 128 values = the recipe's
own 20.5 GB table. The dense path CANNOT serve it (the r358 dense boot
died boot-loud: the core's PLEVocabParallelEmbedding allocates `weight`
only, so `ngram_embedding.weight_scale` had no home — and the fp16
table could not be dense on 32 GB B70s anyway). The port's own design
(ple_layer.py, PLE-NVMe offload) serves the table from a staged int6
store: packed-LE 3-byte/4-value words, 6-bit two's complement, value =
code * scale_g, scale_g = amax(|x_g|)/31 in fp16, 4 groups of 32 per
128-value row.

WHAT THIS WRITES: <out>/ple_ngram.int6 (96 B/row flat, shards
concatenated in shard-id order — row g = shard g//SH, row-in-shard
g%SH, the same law the dense loader's checkpoint_start maps) and
<out>/ple_ngram.scales.f16 (8 B/row: 4 consecutive LE fp16 group
scales, same row order). Both flat, no header — exactly what
PleNvmePager/PleScalesFile read.

GATES (all LOUD, all abort):
  - census: exactly 128 shards, every one [1250028, 128] F8_E4M3,
    plus the BF16 [1] per-tensor scale
  - per-chunk content gate: the staged bytes re-dequanted with the
    FORK'S OWN dequant_rows vs the fp8-dequanted parent rows
    (cos < 0.999 aborts; radiance's same-form rebuild measured
    cos >= 0.99973 per shard)
  - final sizes byte-exact
  - post-write random-2000-row re-read gate from the WRITTEN files
    (never from in-memory state)

PROVENANCE: the quant form is the exact inverse of the ported
int6_table.dequant_rows, following the radiance rig-side staging pair
(ple_fix_build.py + ple_restage.py, the 2026-10-23 flash-next rebuild
record) — generalized from their 160-value rows (5 groups) to ours
(128 values = 4 groups). Run in a throwaway container from the p74
image (CPU-only, W14 undisturbed):

  docker run --rm --entrypoint /bin/bash \
    -v /models/qwen4-35b-a3b-fp8:/models/target:ro \
    -v /pleoffload_q4a3b:/out \
    -v /root/build/r358b_stage_ple_qwen4.py:/stage.py:ro \
    vllm-arc:v0.30.0-b70-p74 -c \
    '/opt/venv/bin/python3 /stage.py [test]'

  test  = shard 0 only, NO file written (the fast-cycle first step);
  full  = all 128 shards -> /out.
"""
from __future__ import annotations

import json
import os
import struct
import sys
import time

import torch
from safetensors.torch import safe_open

torch.set_grad_enabled(False)
torch.set_num_threads(48)
from vllm_gaudi.xpu.qwen4.offload.int6_table import dequant_rows as dq6  # noqa: E402

MODEL = os.environ.get("Q4_PLE_MODEL", "/models/target")
OUT = os.environ.get("Q4_PLE_OUT", "/out")
L = "model.language_model.layers.1.ple"
N_SHARDS = 128
SH = 1_250_028                 # rows per shard
ROW_VALUES = 128               # values per row (the PLE head dim)
GROUP = 32
GROUPS = ROW_VALUES // GROUP    # 4
WORDS = ROW_VALUES // 4         # 32 LE 3-byte words per row
ROW_BYTES = WORDS * 3           # 96
SCALE_BYTES = GROUPS * 2        # 8 (4 LE fp16 group scales)
TABLE_TOTAL = N_SHARDS * SH * ROW_BYTES
SCALES_TOTAL = N_SHARDS * SH * SCALE_BYTES
CHUNK = 100_000
COS_FLOOR = 0.999

TEST = sys.argv[1:2] == ["test"]


def die(msg: str) -> None:
    print(f"R358B_STAGE_ABORT: {msg}", flush=True)
    sys.exit(1)


def read_header(path: str) -> dict:
    with open(path, "rb") as fh:
        hlen = struct.unpack("<Q", fh.read(8))[0]
        return json.loads(fh.read(hlen).decode("utf-8"))


# ---- census: the checkpoint must carry exactly the expected table ----
idx_path = os.path.join(MODEL, "model.safetensors.index.json")
with open(idx_path) as fh:
    idx = json.load(fh)["weight_map"]
GS_KEY = f"{L}.ple_embedding.ngram_embedding.weight_scale"
SHARD_KEY = f"{L}.ple_embedding.ngram_embedding.shard_{{s}}.weight"

shard_file: dict[int, str] = {}
for name, fname in idx.items():
    pre = f"{L}.ple_embedding.ngram_embedding.shard_"
    if name.startswith(pre) and name.endswith(".weight"):
        sid = int(name[len(pre): -len(".weight")])
        shard_file[sid] = fname
if sorted(shard_file) != list(range(N_SHARDS)):
    die(f"census: {len(shard_file)} shards found, expected ids 0..{N_SHARDS - 1}")

headers: dict[str, dict] = {}
for sid in range(N_SHARDS):
    fname = shard_file[sid]
    if fname not in headers:
        headers[fname] = read_header(os.path.join(MODEL, fname))
    spec = headers[fname].get(SHARD_KEY.format(s=sid))
    if spec is None:
        die(f"census: shard_{sid} missing from {fname}")
    if spec.get("dtype") != "F8_E4M3" or spec.get("shape") != [SH, ROW_VALUES]:
        die(f"census: shard_{sid} is {spec.get('dtype')} {spec.get('shape')}, "
            f"expected F8_E4M3 [{SH}, {ROW_VALUES}]")

gs_spec = idx.get(GS_KEY)
if gs_spec is None:
    die(f"census: {GS_KEY} absent from the index")
with safe_open(os.path.join(MODEL, gs_spec), framework="pt", device="cpu") as f:
    gs_t = f.get_tensor(GS_KEY)
if gs_t.dtype != torch.bfloat16 or tuple(gs_t.shape) != (1,):
    die(f"census: global scale is {gs_t.dtype} {tuple(gs_t.shape)}, expected BF16 [1]")
GS = gs_t.float().reshape(-1)[0]
print(f"R358B_CENSUS_OK 128 shards x [{SH}, {ROW_VALUES}] F8_E4M3 + BF16[1] "
      f"global_scale={GS.item():.6e}", flush=True)

_slices: dict[int, object] = {}


def shard_slice(sid: int):
    if sid not in _slices:
        key = SHARD_KEY.format(s=sid)
        _slices[sid] = safe_open(
            os.path.join(MODEL, shard_file[sid]), framework="pt", device="cpu"
        ).get_slice(key)
    return _slices[sid]


def load_rows(sid: int, st: int, n: int) -> torch.Tensor:
    """Parent rows, dequantized to fp32 by the per-tensor scale."""
    try:
        raw = shard_slice(sid)[st:st + n]
    except Exception:  # slice indexing may fall back row-by-row
        raw = torch.stack([shard_slice(sid)[st + i] for i in range(n)])
    return raw.float() * GS


def quant_chunk(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The exact inverse of int6_table.dequant_rows for ROW_VALUES=128."""
    n = x.shape[0]
    g = x.view(n, GROUPS, GROUP)
    amax = g.abs().amax(-1)
    sc = (amax / 31.0).clamp_min(1e-30).half()
    codes = (g / sc.float().unsqueeze(-1)).round().clamp_(-31, 31).to(torch.int64)
    c = codes.reshape(n, WORDS, 4)
    word = ((c[..., 0] & 0x3F) | ((c[..., 1] & 0x3F) << 6)
            | ((c[..., 2] & 0x3F) << 12) | ((c[..., 3] & 0x3F) << 18))
    packed = torch.stack([(word & 0xFF).to(torch.uint8),
                          ((word >> 8) & 0xFF).to(torch.uint8),
                          ((word >> 16) & 0xFF).to(torch.uint8)],
                         dim=-1).reshape(n, ROW_BYTES)
    return packed, sc


def build_shard(sid: int, on_chunk) -> tuple[float, float]:
    """Quant one shard chunk-by-chunk; on_chunk(packed, sc) consumes it.

    Returns (cos_min, rel_max) over the per-chunk content gates.
    """
    cos_min, rel_max = 1.0, 0.0
    for st in range(0, SH, CHUNK):
        n = min(CHUNK, SH - st)
        x = load_rows(sid, st, n)
        packed, sc = quant_chunk(x)
        t = dq6(packed, sc, out_dtype=torch.float32)
        cos = torch.cosine_similarity(t.flatten(), x.flatten(), dim=0).item()
        rel = ((t - x).abs().max() / x.abs().max().clamp_min(1e-12)).item()
        if cos < COS_FLOOR:
            die(f"content gate: shard_{sid} chunk@{st} cos={cos:+.5f} < {COS_FLOOR}")
        cos_min = min(cos_min, cos)
        rel_max = max(rel_max, rel)
        on_chunk(packed, sc)
    return cos_min, rel_max


if TEST:
    t0 = time.time()
    cm, rm = build_shard(0, lambda p, s: None)
    dt = time.time() - t0
    print(f"R358B_TEST_OK shard_0 rows={SH} cos_min={cm:+.5f} "
          f"rel_max={rm:.3e} {dt:.0f}s -> full-128 estimate {dt * N_SHARDS / 60:.0f} min "
          f"(NO file written)", flush=True)
    sys.exit(0)

os.makedirs(OUT, exist_ok=True)
tbl_path = os.path.join(OUT, "ple_ngram.int6")
sc_path = os.path.join(OUT, "ple_ngram.scales.f16")
t0 = time.time()
written_t = written_s = 0
worst = (1.0, -1, 0.0)
with open(tbl_path, "wb") as ft, open(sc_path, "wb") as fs:
    for sid in range(N_SHARDS):
        ts = time.time()

        def on_chunk(packed: torch.Tensor, sc: torch.Tensor) -> None:
            global written_t, written_s
            ft.write(packed.numpy().tobytes())
            fs.write(sc.numpy().tobytes())
            written_t += packed.numel()
            written_s += sc.numel() * 2

        cm, rm = build_shard(sid, on_chunk)
        if cm < worst[0]:
            worst = (cm, sid, rm)
        if sid % 16 == 0 or sid == N_SHARDS - 1:
            print(f"  shard_{sid:3d}: cos_min={cm:+.5f} rel_max={rm:.3e} "
                  f"({time.time() - t0:.0f}s total)", flush=True)

if written_t != TABLE_TOTAL:
    die(f"packed size {written_t} != expected {TABLE_TOTAL}")
if written_s != SCALES_TOTAL:
    die(f"scales size {written_s} != expected {SCALES_TOTAL}")
if os.path.getsize(tbl_path) != TABLE_TOTAL:
    die(f"int6 file size {os.path.getsize(tbl_path)} != {TABLE_TOTAL}")
if os.path.getsize(sc_path) != SCALES_TOTAL:
    die(f"scales file size {os.path.getsize(sc_path)} != {SCALES_TOTAL}")
print(f"R358B_SIZES_OK int6={TABLE_TOTAL} B scales={SCALES_TOTAL} B "
      f"({time.time() - t0:.0f}s)", flush=True)

# ---- post-write re-read gate: WRITTEN files -> fork dequant -> parent ----
torch.manual_seed(0)
gids = torch.randint(0, N_SHARDS * SH, (2000,)).tolist()
p_buf = bytearray()
s_buf = bytearray()
with open(tbl_path, "rb") as ft, open(sc_path, "rb") as fs:
    for g in gids:
        ft.seek(g * ROW_BYTES)
        p_buf += ft.read(ROW_BYTES)
        fs.seek(g * SCALE_BYTES)
        s_buf += fs.read(SCALE_BYTES)
P = torch.frombuffer(bytes(p_buf), dtype=torch.uint8).view(len(gids), ROW_BYTES)
S = torch.frombuffer(bytes(s_buf), dtype=torch.float16).view(len(gids), GROUPS)
T = dq6(P, S, out_dtype=torch.float32)

X = torch.empty(len(gids), ROW_VALUES)
for i, g in enumerate(gids):
    sid, ris = divmod(g, SH)
    X[i] = shard_slice(sid)[ris].float() * GS
cos = torch.cosine_similarity(T.flatten(), X.flatten(), dim=0).item()
rel = ((T - X).abs().max() / X.abs().max().clamp_min(1e-12)).item()
print(f"R358B_REREAD_GATE random2000: cos={cos:+.5f} rel_max={rel:.3e}", flush=True)
if cos < COS_FLOOR:
    die(f"re-read gate: cos={cos:+.5f} < {COS_FLOOR}")

print(f"R358B_STAGE_OK worst_shard={worst[1]} cos_min={worst[0]:+.5f} "
      f"rel_max={worst[2]:.3e} reread_cos={cos:+.5f} "
      f"table={tbl_path} scales={sc_path} ({time.time() - t0:.0f}s)", flush=True)
