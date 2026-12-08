#!/usr/bin/env python3
"""r380_stage_ple_bf16.py — stage the PLE n-gram int6 store for the
BF16 BASE checkpoint /models/qwen4-35b-a3b-bf16 (the P7.6b D2
online-mxfp4 leg's table vehicle).

WHY THIS VARIANT EXISTS (the r379 staging record + the r358b law): the
champion's store /pleoffload_q4a3b was staged by r358b_stage_ple_qwen4.py
from the FP8 CHECKPOINT's table — 128 raw F8_E4M3 shards + ONE BF16
per-tensor weight_scale, dequantized to fp32 by the per-tensor scale
before the int6 pack. The BF16 base's table is a DIFFERENT value set:
128 raw BF16 shards (the r379 census: R379_INDEX_NGRAM_TENSORS 128,
shard-1 dtypes {'BF16': 12}), NO per-tensor scale (the native values
are the bf16 bytes themselves). Pointing the BF16-base serve at the
FP8-derived store would feed the fp8-quantized table values to the
bf16-native model — a VALUE defect that would confound the D2 A/B
(the lane's axis is the online experts quant, never a silent table
substitution). The dense path CANNOT serve the table either way (the
r358 first-serve finding: 41 GB dense on 2x32 GB B70s is impossible,
and the port's ple_layer design serves the table ONLY from the staged
store). So the BF16 base needs its OWN store, quantized from its OWN
native table — one quantization hop LESS than the champion's
(fp8->int6 becomes bf16->int6).

THE DELTAS VS r358b (everything else is the r358b bytes verbatim —
the exact-inverse law):
  - census: 128 shards x [1250028, 128] must be BF16;
  - the global-scale gate INVERTS: the weight_scale key must be ABSENT
    from the index (the source-difference proof — its absence is the
    recorded evidence the values are raw bf16, never scale-multiplied);
  - load_rows: raw.float() with NO scale multiply.

WHAT THIS WRITES: <out>/ple_ngram.int6 (96 B/row flat, shards
concatenated in shard-id order — row g = shard g//SH, row-in-shard
g%SH, the same law the dense loader's checkpoint_start maps) and
<out>/ple_ngram.scales.f16 (8 B/row: 4 consecutive LE fp16 group
scales, same row order). Both flat, no header — exactly what
PleNvmePager/PleScalesFile read. The row count is IDENTICAL to the
FP8 twin's (the same model), so the store sizes are byte-exact the
champion's: int6 15,360,344,064 B + scales 1,280,028,672 B — the
r380 leg preflight pins those exact sizes for BOTH stores.

GATES (all LOUD, all abort):
  - census: exactly 128 BF16 shards of [1250028, 128] AND the
    weight_scale key ABSENT
  - per-chunk content gate: the staged bytes re-dequanted with the
    FORK'S OWN dequant_rows vs the bf16 parent rows (cos < 0.999
    aborts; the r358b fp8-source record measured cos >= 0.99973 per
    shard — the bf16 source expects the same class)
  - final sizes byte-exact
  - post-write random-2000-row re-read gate from the WRITTEN files
    (never from in-memory state)

Run in a throwaway container from the p74i image (CPU-only, W14
undisturbed — the r358b pattern):

  docker run --rm --entrypoint /bin/bash \
    -v /models/qwen4-35b-a3b-bf16:/models/target:ro \
    -v /pleoffload_q4a3b-bf16:/out \
    -v /root/build/r380_stage_ple_bf16.py:/stage.py:ro \
    vllm-arc:v0.30.0-b70-p74i -c \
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
    print(f"R380_PLE_STAGE_ABORT: {msg}", flush=True)
    sys.exit(1)


def read_header(path: str) -> dict:
    with open(path, "rb") as fh:
        hlen = struct.unpack("<Q", fh.read(8))[0]
        return json.loads(fh.read(hlen).decode("utf-8"))


# ---- census: the BF16 base must carry exactly the expected native table ----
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
    if spec.get("dtype") != "BF16" or spec.get("shape") != [SH, ROW_VALUES]:
        die(f"census: shard_{sid} is {spec.get('dtype')} {spec.get('shape')}, "
            f"expected BF16 [{SH}, {ROW_VALUES}] (the BASE checkpoint's "
            f"native table — this tool must NOT run against the FP8 twin)")

# THE SOURCE-DIFFERENCE GATE (inverted vs r358b): the BF16 base carries
# NO per-tensor weight_scale — its ABSENCE is the recorded proof the
# staged values are the raw bf16 natives, never scale-multiplied.
if GS_KEY in idx:
    die(f"census: {GS_KEY} PRESENT in the index — this is not the BF16 "
        f"BASE table (the FP8 twin carries the scale; refusing to stage "
        f"the wrong source)")
print(f"R380_PLE_CENSUS_OK 128 shards x [{SH}, {ROW_VALUES}] BF16 + "
      f"weight_scale ABSENT (the native bf16 table, no scale multiply — "
      f"the source-difference proof)", flush=True)

_slices: dict[int, object] = {}


def shard_slice(sid: int):
    if sid not in _slices:
        key = SHARD_KEY.format(s=sid)
        _slices[sid] = safe_open(
            os.path.join(MODEL, shard_file[sid]), framework="pt", device="cpu"
        ).get_slice(key)
    return _slices[sid]


def load_rows(sid: int, st: int, n: int) -> torch.Tensor:
    """Parent rows: the native bf16 values, widened to fp32 (NO scale
    multiply — the BF16 base's table is raw; the delta vs r358b)."""
    try:
        raw = shard_slice(sid)[st:st + n]
    except Exception:  # slice indexing may fall back row-by-row
        raw = torch.stack([shard_slice(sid)[st + i] for i in range(n)])
    return raw.float()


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
    print(f"R380_PLE_TEST_OK shard_0 rows={SH} cos_min={cm:+.5f} "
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
print(f"R380_PLE_SIZES_OK int6={TABLE_TOTAL} B scales={SCALES_TOTAL} B "
      f"({time.time() - t0:.0f}s) -- byte-exact the champion store's sizes "
      f"(the row count drives them; the VALUES differ: bf16-native source, "
      f"one quantization hop less)", flush=True)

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
    X[i] = shard_slice(sid)[ris].float()
cos = torch.cosine_similarity(T.flatten(), X.flatten(), dim=0).item()
rel = ((T - X).abs().max() / X.abs().max().clamp_min(1e-12)).item()
print(f"R380_PLE_REREAD_GATE random2000: cos={cos:+.5f} rel_max={rel:.3e}", flush=True)
if cos < COS_FLOOR:
    die(f"re-read gate: cos={cos:+.5f} < {COS_FLOOR} (the WRITTEN files do "
        f"not reproduce the bf16 parent within the int6 fidelity floor)")
print(f"R380_PLE_STAGE_DONE worst_cos={worst[0]:+.5f} worst_shard={worst[1]} "
      f"model={MODEL} out={OUT}", flush=True)
