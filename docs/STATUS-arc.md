# vllm-arc — status

Current-state holder: the certified release and the improvement-lane
disposition. History lives in dedicated archives:
[`history/STATUS_HISTORY.md`](history/STATUS_HISTORY.md) (prior certs +
phase ledger), the changelog [`../CHANGELOG.md`](../CHANGELOG.md)
(per-cert/per-phase entries), and per-release summaries
[`release_notes.md`](release_notes.md). Every claim traces
to banked `results/` legs.

**Currency: `rel/v0.30.0-b70-cert31`** (`vllm-arc:v0.30.0-b70-cert31`).
At every certification close-out the anchors repoint (checklist in
`tools/check_currency.sh`) and this page is rewritten in the same
change.

## Certified release — `rel/v0.30.0-b70-cert31`

Every gate GREEN with banked evidence. The image carries the certified
engine plus the **MX KV decode lane for both models** (P6.47): the
`vllm_gaudi/xpu/patches/mx_kv/` family at the r278 windowed-Triton
fix (`triton_mx_decode.py` d02d703e, `engine.py` 59ceed49 — fork_sha
e6d87de9), the build34 arc7mx wheel with in-image `.so` md5 asserts,
the page-64/pool-page resolution (cert30), the P-D LMCache×MX boot
gate, and the P-H2 packed-row interop fix (cert29). Full inventory:
[`PATCHES-arc.md`](PATCHES-arc.md).

What the certified stack delivers:

- **Both gemma MX-KV decode defects are FIXED and certified** —
  the two-pool page-64 walk (root cause r268c: gemma's slide/glob pools
  page differently — 64 vs 128 — and the default-64 walk read past the
  glob table's valid prefix; fix r269, cert30) and the native windowed
  decode nan birth (r277 seed: the native windowed kernel births nan
  from ALL-FINITE inputs; fix r278: the Triton base carries the flash
  window law and both windowed engine sites reroute to it — cert31).
  The battery ran the byte-exact r274 disc face on every gemma MX leg:
  **red=0 on 24/24 cells, t0_clean=True on all three lanes**;
  logprobs finite (LP_NAN=0) everywhere. Gemma now serves all three
  MX dtypes natively (m8g/m4g/mkg GREEN at the r280 battery) under its
  lawful skin (g3 template + empty parsers, `ARC_LMC=0`,
  `ARC_RPC_TIMEOUT=1200`).
- **The REP-LOOP comparative verdict is dispositioned** — the
  simple-class flags on m4g/mkg are ATTRACTOR-CLASS, not corruption:
  the census leg (r281) pinned the raw rambles to the battery bytes
  and showed all four lanes — the native g0 control included — run
  the same conversational-echo attractor on the same ride (the flagged
  lanes in a tighter, grid-stable cycle form; content-channel, not
  think-spam; hash-deterministic across rides and images). The
  gate-side rule (r283): a NEW REP-LOOP mode on a degenerate
  finish=length ride is informational when the lane's
  corruption-objective faces are green, the census bank carries the
  pinned deterministic captures, and the baseline itself flags
  REP-LOOP on its own classes — any missing condition leaves it a
  failed check.
- **MX KV decode line (the P6.47 record)** — all three MX dtypes
  native-certified on qwen (postures `ARC_MXKV_NATIVE=1`): the n1 ITL
  five-face record (mxfp4 43.4→58.1 ms at 2→32K vs the fp8 ctrl's
  flat 40.1–42.5), battery agg8 ctrl 307.8 / m4q 0.84× / m8q 0.82× /
  mkq 0.81×, n8 steady-state long-ctx 32K ss MX 1.10–1.18× ctrl
  (r237), and the acceptance K-precision law (e2m1 K −10 % acc/step,
  e2m1 V free; r238). Net: MX KV decode at 0.81–0.84× fp8 with
  1.28–1.88× KV-token capacity.
- **LMCache lane** — certified GREEN on the battery's lmc leg under
  the P-H2 interop posture; on MX-KV lanes the combination is
  structurally refused (`ARC_LMC_MX_REFUSED` at connector construction
  — the engine-level law; `VLLM_ARC_LMC_MX_GATE=0` bypasses for A/B
  evidence only).
- **Decode postures** — **MTP k3 is the certified, overall-best depth**
  (acceptance 83.7 % strict-gate at t0; deeper drafts measured and
  dropped — decision record in the CHANGELOG). Certified lanes: qwen
  fp8 + k3 = 93.8 tok/s @ 1K (the default posture, `ARC_SPEC=3
  ARC_FP8=1`); **qwen mxfp4-W4A16 + k3 = 103.3 tok/s @ 8K, the best
  online-quant lane** (BASE checkpoint); W4A16's edge widens
  monotonically with context. Gemma boots spec-off (`ARC_SPEC=0`).
- **Per-config performance reports** —
  [`docs/reports/`](reports/README.md): model × quant × MTP,
  decode/TTFT/prefill/ITL at 1K–128K context, the MTP-k3 temperature
  sweep, the kv-cache-dtype comparison, line charts, and the copyable
  configuration for every cell.
- **Host compatibility** — 64 GB-RAM hosts run the recommended configs
  (`--shm-size 16g`, 16 GB LMCache CPU tier).
- **KV-cache dtype knob** — `ARC_KVDTYPE`: `fp8` ≈ the incumbent;
  the three MX lanes above (both models); `auto` (fp16 KV) refuses at
  `max_model_len=262144` but serves at 131072; `fp8_e5m2` hard-refused
  (no e5m2 KV path in esimd FA2 on Xe2); the four `turboquant_*`
  presets servable on qwen (comparison:
  [`reports/qwen3.8-27b-fp8-kv-cache-dtype.md`](reports/qwen3.8-27b-fp8-kv-cache-dtype.md)).
- **Patch inventory** — [`PATCHES-arc.md`](PATCHES-arc.md): every
  module with purpose, mechanism, knob, and evidence.

## Project status

P6.47 (the MX KV decode goal) is delivered and certified through
cert31 on both models: the full eleven-leg battery (r280: gref m8g
m4g mkg g0 compare ctrl m8q m4q mkq lmc) passed with every
corruption-objective face green — the certificate precondition
`R264_CERT_PRECONDITION gemma_mx+lmcache=[ m8g:GREEN m4g:GREEN
mkg:GREEN lmc:GREEN ] ... gate_fail=0 -> CERT_CUT_ALLOWED` under the
r283 amended comparative rule (evidence
`results/2026-11-29-p647-cert31-battery-r280/` +
`results/2026-11-29-p647-r281-ramble/` +
`results/2026-11-29-p647-r283-amended/`). The per-phase ledger:
[`history/STATUS_HISTORY.md`](history/STATUS_HISTORY.md); per-phase
changelog entries: [`../CHANGELOG.md`](../CHANGELOG.md).

## Improvement-lane status

Prefill: the in-scope ledger is CLOSED — every device slice
dispositioned by measurement (GEMM 39.7 %, the fastest on-image route
deployed, ~99 % of the per-card dense ceiling; allreduce ~30 %
(quantized e4m3 wire available opt-in at 1.65× the dominant AR, 82 %
of the measured wire floor); FA ~20 % (ESIMD v2 ceiling-bound at
0.33× stock); GDN ~5 %, norms/act ~5 %, host path clean;
cross-stream AR∥GEMM co-tenancy closed measured — the device
time-slices the two kernel families, overlap slower than serial at
every k on both wires). **No remaining lawful lever ≥ 10 %**; residual
headroom bounded ≤1–2 % class. Transport proven clean (direct P2P,
10.23 GB/s D2D). Decode: the MX KV hunt idles on closed channels —
engine-shape (no new lineage), workload-shape (all face classes
measured), counters (the acceptance channel closed by r238);
reopening requires a NEW channel. Measurements:
[`PERFORMANCE-arc.md`](PERFORMANCE-arc.md); route-by-route closure
history: [`../CHANGELOG.md`](../CHANGELOG.md) (per-phase entries).
