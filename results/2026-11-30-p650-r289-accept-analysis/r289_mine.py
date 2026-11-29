#!/usr/bin/env python3
"""r289_mine.py -- P6.50 r289 the phase-4 analysis-leg extraction (bank-mined;
zero rig time, the r236/r238 precedent). Reads the r287 completion bank's
face JSONs and derives, per (lane, rung, pass):
  acceptance (tok/step) = max_tokens / n_stream_chunks
    (every SSE chunk carries one engine step's emitted tokens -- the
    derivation validated against the r287 VERDICT's banked 3.87-3.90
    steady readings and kvm4's called-out 3.53 at 32K)
  decode tok/s = max_tokens / (total_s - ttft_s)
  steps/s      = n_stream_chunks / (total_s - ttft_s)
  n_max        = pool // (ctx + max_tokens + 64)   (the r288 group() clamp)
Pools parsed from each cell's banked serve.log (the engine's own
"XPU KV cache size" echo -- one per boot; the r287 posture.txt carries
no pool line, the P139_R287 supplement precedent).
Output: the full surface table (stdout) -- banked as surface.txt.
"""
import glob
import json
import os
import re

B = os.environ.get("R289_BANK", "results/2026-11-29-p649-r287-complete")
LANES = ["qf3", "q43", "kvm4", "kvm8", "kvmk"]
KVS = {"qf3": "fp8_e4m3", "q43": "fp8_e4m3 (mxfp4 wts)",
       "kvm4": "e2m1 K + e2m1 V", "kvm8": "e4m3 K + e4m3 V",
       "kvmk": "e4m3 K + e2m1 V"}
CTXS = [1024, 8192, 32768, 65536, 131072]

pools = {}
for lane in LANES:
    lp = os.path.join(B, lane, "serve.log")
    with open(lp, encoding="utf-8") as fh:
        m = re.search(r"XPU KV cache size: ([\d,]+) tokens", fh.read())
    pools[lane] = int(m.group(1).replace(",", "")) if m else 0

hdr = ("lane                 KV dtype                 pool  ctx  "
       "acc_cold acc_warm  dec_cold dec_warm  steps/s  n_max")
print(hdr)
for lane in LANES:
    for ctx in CTXS:
        row = {}
        for p in glob.glob(os.path.join(
                B, lane, "p138_face_{}_c{}_t0.0*.json".format(lane, ctx))):
            with open(p, encoding="utf-8") as fh:
                d = json.load(fh)
            dec = d["max_tokens"] / (d["total_s"] - d["ttft_s"])
            row[d["pass"]] = (d["max_tokens"] / d["n_stream_chunks"], dec,
                              d["n_stream_chunks"] / (d["total_s"] - d["ttft_s"]))
        if "cold" not in row:
            continue
        ac, dc, sc = row["cold"]
        aw = row.get("warm", (float("nan"),))[0]
        dw = row.get("warm", (float("nan"), 0))[1]
        print("{:<6} {:>15} {:>9} {:>5} {:>8.2f} {:>8.2f} {:>9.1f} {:>8.1f} {:>8.2f} {:>6}".format(
            lane, KVS[lane], pools[lane], ctx // 1024, ac, aw, dc, dw, sc,
            pools[lane] // (ctx + 664)))
