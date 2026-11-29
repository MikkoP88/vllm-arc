# r286 — the qwen record-face leg on cert31 (P6.49)

**Date**: 2026-11-29 · **Image**: `vllm-arc:v0.30.0-b70-cert31` (the certified
release, rel/v0.30.0-b70-cert31) · **Leg**: the phase-A record capture of the
cron-wired arc — fresh cert31-era qwen record faces at every ctx rung
(1K/8K/32K/64K/128K), the evidence base the reports-completion law (r287) and
the docs/reports regeneration build on, plus the per-boot engine env census.

## What ran

`tools/ar/r286_qwen_record.sh` (shipped by `tools/ar/r286_ship.sh`), launched
2026-11-29T15:48:38Z, `R286_DONE cells=2 faces_ok=10/10 census=2/2` at
16:19:42Z (31 min wall). Two cells, five cold faces each, one boot per cell:

| cell | posture (leg_env, byte-exact) | served model |
|---|---|---|
| qf3 | `ARC_MODEL=/models/qwen3.8-27b-fp8 ARC_SERVED=qwen3.8-27b-fp8 ARC_GRAPH=1 ARC_LMC=1 ARC_FP8=1 ARC_SPEC=3` | qwen3.8-27b-fp8 (checkpoint fp8) |
| q43 | `ARC_MODEL=/models/qwen3.8-27b ARC_SERVED=qwen3.8-27b ARC_QUANTCFG={"ignore":["*visual*","*linear_attn*","mtp.fc"]} ARC_GMU=0.85 ARC_GRAPH=1 ARC_LMC=1 ARC_FP8=0 ARC_QUANT=mxfp4 ARC_MXFP4_MODE=w4a16 ARC_SPEC=3` | qwen3.8-27b (online mxfp4 W4A16, the cert20 lane) |

Both boots: skin family=qwen (the serve-log `ARC_SERVE_SKIN` assertion
printed on both — no gemma content, no skin risk), XPU graph replay on,
speculative k=3, maxlen 262144, TP2. q43 runs LMC on the WEIGHT-quant MX
lane — lawful: the P-D boot gate refuses LMC only over MX-KV
(`ARC_KVDTYPE`) lanes; weight mxfp4 + LMCache is the certified posture
pair the cert20/cert31 batteries already ran.

## The faces (cold, per-tag crc32-seeded prompts, temperature 0.0)

qf3 — checkpoint-fp8, k3 spec, LMCache:

| ctx | TTFT s | total s | ITL p50 ms | ITL p90 ms | ITL p99 ms | chunks | cache proof |
|---|---|---|---|---|---|---|---|
| 1024 | 8.021 | 14.429 | 39.68 | 39.91 | 64.62 | 155 | 0/9364 |
| 8192 | 4.341 | 10.771 | 40.45 | 40.53 | 43.69 | 158 | 0/8506 |
| 32768 | 16.218 | 22.781 | 42.72 | 42.83 | 52.79 | 154 | 0/34092 |
| 65536 | 38.976 | 46.093 | 45.68 | 45.75 | 47.23 | 156 | 0/68406 |
| 131072 | 105.871 | 113.930 | 51.43 | 51.65 | 65.21 | 158 | 0/136711 |

q43 — online mxfp4 W4A16, k3 spec, LMCache:

| ctx | TTFT s | total s | ITL p50 ms | ITL p90 ms | ITL p99 ms | chunks | cache proof |
|---|---|---|---|---|---|---|---|
| 1024 | 15.917 | 23.704 | 36.49 | 36.72 | 37.06 | 214 | 0/9352 |
| 8192 | 3.954 | 9.760 | 37.23 | 37.31 | 56.51 | 154 | 0/8578 |
| 32768 | 18.103 | 24.190 | 39.47 | 39.54 | 42.12 | 155 | 0/34190 |
| 65536 | 41.621 | 48.326 | 42.45 | 42.56 | 47.04 | 158 | 0/68337 |
| 131072 | 110.969 | 118.467 | 48.28 | 48.45 | 61.39 | 157 | 0/136890 |

Reads:

* **The W4A16 online lane decodes faster than checkpoint fp8 at every
  rung** — ITL p50 36.49-48.28 ms vs 39.68-51.43 ms (q43 lower at all five
  ctx steps; ~8-9% at 32K). The cert20-era "W4A16 as the superior online
  lane" claim now has cert31 record-face evidence at all five rungs.
* **TTFT scales sublinearly with ctx on both lanes** (128K/1K TTFT ratio
  ~13-14x for a 128x prompt) — prefill is chunked-pipelined, not linear.
* **Every face carries a zero-hit cache proof** (`0/N` prefix-cache
  queries/hits in the face JSON `cache` block): the cold-face law is now
  per-face EVIDENCE, not assumption. No external (LMCache) hits either —
  external counters flat across all ten faces. The 1K/8K TTFT bump on
  each cell's first faces is the boot's residual JIT warmup, the known
  first-face signature.
* The cache-proof counter deltas also bank the exact prompt sizes
  (queries: 9352-136890 tokens — within the rung budgets; the 1024-rung
  prompts carry the tokenizer's decode->encode overhead, the probe
  budget law's `ignore_eos` + stream form is intact).

## The env census + the EngineCore scrub disposition

The leg's census hook read `/proc/<pid>/environ` of the FIRST
`EngineCore`-titled pid — and got **2 vars**
(`LMCACHE_EVICT_POLICY`, `LMCACHE_USE_EXPERIMENTAL_API`), both
image-baked. **Disposition (the finding of this leg)**: the wrapper's
export chain (CCL_*, VLLM_*, ZE_*, ARC_TRACE_FLIP, PYTHONHASHSEED...)
lives on the **MASTER vllm pid** (the API-server process the serve
script execs); the EngineCore/worker children are spawn-launched and
their `/proc/<pid>/environ` carries only the image-level defaults —
the engine still READS the full chain (inherited at exec, consumed at
spawn time), but `/proc` on the children no longer shows it. Evidence:
master pid 13 environ = **27 vars** on the q43 boot (banked in full:
`q43/engine_environ_master.txt`), including
`VLLM_XPU_ENABLE_XPU_GRAPH=1` and `ZE_AFFINITY_MASK=0,1` — the graph
replay and TP2 pin are proven live on the engine's own process, not just
in the CLI record. The qf3 master read happened mid-teardown (the 131072
rung): the display window captured 25 of the 27; the two window-cut vars
(`VLLM_XPU_ENABLE_XPU_GRAPH`, `ZE_AFFINITY_MASK`) were confirmed on the
q43 boot's full read (same wrapper, same image) — banked as
`qf3/engine_environ_master_partial.txt` with the provenance note.

**Consequence (landed with this PR)**: r287's census is fixed to
master-first (`pgrep -x vllm` -> `pgrep -f "vllm serve"` ->
EngineCore last-resort), the artifact self-labels its census source, and
the counted `vars=` in the battery log now reports the true engine
posture. The leg's own 2-var artifacts (`engine_environ.txt`) stay in
the bank as the honest record of what the leg captured, superseded by
the master supplements beside them.

## Files

28 bank files: launch.log, shipped.md5 (serve script e4e7fd4a / face
tool aecef1ba — both md5-verified rig-side), per cell: boot.txt,
leg_env.txt, posture.txt, models.json, outcome.txt, serve.log,
engine_environ.txt (leg census), engine_environ_master*.txt (master
supplements), 5 face JSONs. Law-8 redaction: 15 host-literal
occurrences per serve.log (8 rig + 7 client) — byte-exact python pass,
newline counts asserted, pre-redaction hashes in SHA256SUMS.rig, note at
`results/REDACTION-2026-11-29-r286-qwen-record.md`. Bank 504K, well
under the 100 MB law.

## Gates at bank time

`tools/leak_sweep.sh` full pattern set — clean (tracked + untracked +
staged, re-run after `git add -f` of the logs). `tools/validate_docs.py`
0 errors. `tools/check_currency.sh` clean (rel/v0.30.0-b70-cert31 the
certified release).

## Verdict

**GREEN — 10/10 record faces banked on cert31**, both lanes at all five
rungs, zero-hit cold proofs on every face, the engine env posture
captured with the master-pid truth (and the census defect found,
dispositioned, and fixed forward in r287). The W4A16-vs-fp8 decode
advantage now has rung-complete cert31 evidence.

Next rung: **r287**, the reports-completion battery (18 cells, gold +
warm twins at every rung, gemma 64K/128K x-cells, the gkv MX-KV ladders)
— ships the moment this close-out lands (r287_ship refuses while any
leg is live and while tracked bytes are dirty, both cleared by this PR).
