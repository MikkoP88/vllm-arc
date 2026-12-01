# VERDICT — r301: the cert32 full battery (2026-12-01)

Image: `vllm-arc:v0.30.0-b70-cert32` (candidate, cut from content
commit 39302ee1 = PR #260 the r299 fp8-KV continuation override in-tree
landing; base lineage cert31/e6d87de9). Gate:
`tools/ar/r301_cert32_gate.sh` (the r280 pattern + the cert32 deltas
+ THE FPC CELL) on the rig, bank `/root/build/p649/cert32_r301`,
launched 2026-12-01T03:55:32Z, closed
`R301_GATE_END 2026-12-01T09:02:08Z image=vllm-arc:v0.30.0-b70-cert32
fork_sha=39302ee15879b9b2a3c9ab860a22277f82cb751f
bank=/root/build/p649/cert32_r301 gate_fail=1 cert_cut=BLOCKED`.

## Leg table (12/12 ran — the r280 eleven + the fpc validation cell)

| Leg   | Face                                            | Verdict |
|-------|-------------------------------------------------|---------|
| gref  | gemma MX native-at-boot refusal (P-C2 posture)  | GREEN 2026-12-01T03:58:13Z |
| m8g   | gemma MX-KV m8 (disc face + logprobs + probe)  | GREEN 2026-12-01T04:53:40Z |
| m4g   | gemma MX-KV m4 (disc face + logprobs + probe)   | GREEN 2026-12-01T05:46:06Z |
| mkg   | gemma MX-KV mkg (disc face + logprobs + probe)   | GREEN 2026-12-01T06:42:20Z |
| g0    | gemma native control                            | GREEN 2026-12-01T07:35:17Z |
| compare | gemma MX-vs-native classifier (r283-amended)  | GREEN 2026-12-01T07:35:17Z |
| ctrl  | cert-refresh control (cert31 incumbent bytes)   | GREEN 2026-12-01T07:47:12Z |
| m8q   | qwen m8 (target model, MX KV)                  | GREEN 2026-12-01T08:02:16Z |
| m4q   | qwen m4                                        | GREEN 2026-12-01T08:16:41Z |
| mkq   | qwen mkg                                       | GREEN 2026-12-01T08:30:33Z |
| lmc   | LMCache lane (Law-11 named lane)               | GREEN 2026-12-01T08:41:13Z |
| fpc   | the cert32 delta cell: fp8-KV continuation override (ARC_FP8_CONT=1) | **RED failed_checks=1** 2026-12-01T09:01:45Z |

## The corruption question: CLOSED GREEN

- **Disc faces**: `P274_MKG_DISC cells=8 red=0 t0_clean=True` on all
  three gemma MX lanes (m8g/m4g/mkg) — **24/24 disc cells CLEAN** on
  the cut image.
- **Logprobs**: LP_NAN=0 (LP_N=64 per prompt) on every probe-bearing
  leg.
- **T1_SEED: PASS** on all five suite legs (m8g/m4g/mkg/g0/fpc).
- **Kernel health**: 0 faults leg-wide + battery-wide
  (`KERNEL_HEALTH[battery]: OK fault_lines=0`); garbage 15/15 on all
  eight garbage legs; tracebacks 0.

## The compare face: GREEN on cert32 (the r283 amendment form)

- GEMMA_COMPARE: PASS — no new modes, no amplification; known-class
  churn banked for review; attractor-class dispositions
  informational.
- Byte-stable classes reproduce the cert31 picture exactly: code
  649bca8253f1, multi f9ad3d0d4d1d, simple 0c1750eb4ee9 —
  post_churn_rehit_identical=True on all three (both rehit hashes
  equal).
- Churn classified KNOWN-CLASS on 8 lane/class pairs (m8g/essay,
  m8g/multi, m4g/essay, m4g/code, m4g/multi, mkg/essay, mkg/code,
  mkg/multi) — banked for review, hash-pinned per lane.
- The two simple-class REP-LOOP flags (m4g, mkg) dispositioned
  ATTRACTOR-CLASS per the r283 amendment: r281 census evidence +
  objective faces green in this bank; informational — the same
  flagged-class hashes the cert31 battery carried, now classified
  rather than blocking.
- NOT corruption by every corruption-objective face on this battery:
  disc red=0 (24/24), LP_NAN=0, T1_SEED PASS, garbage 15/15, kernel
  health 0.

## The fpc cell — the cert32 delta's objective faces ALL GREEN; one
## T1 garble-classifier flag REDs the leg

`FP8_CONT_FACE[fpc]: R299_CODEWORD_OK (both codewords survive the
continuation paths) act_route_lines=1 act_impl_lines=1`

- **Both activation census lines**: act_route_lines=1 (the
  platform.py:664 route line) + act_impl_lines=1 (the fp8_cont.py:111
  impl line) — the override engaged and the logger-tree law holds.
- **MX backend OFF on the fp8 lane**: mx_backend_lines=0; the LMC-on
  posture held: lmcache_lines=7; tracebacks=0.
- **The r299 codeword corruption face**: `R299_CODEWORD_OK (both
  codewords survive the continuation paths)` — BOTH override data
  paths proven on the cut image (cached-prefix dequant-gather +
  final-chunk live rows).
- **The 131072 TTFT face**: `FPC_TTFT131072_OK n_ok=1
  ttft_mean_s=75.35686235805042` — 75.36 s on the cut image,
  consistent with the r299 launch-5 read (75.42 s) and the −23.3% vs
  the r290 qf3 base (98.29 s) (banked for the record; single-sample
  cross-image A/B is never a gate).
- **Garbage 15/15, LP_NAN=0, kernel health 0** — the leg's full
  battery-depth suite.

### The single failed check (failed_checks=1)

`LONGRETURN: FAIL code: garble flags [['REP-LOOP']]` — the qwen
absolute-suite gate (any garble flag = FAIL). The flag's precise
shape, from the banked `fpc/longprobe_c32fpc_full.json`:

- The flag is on the **T1 (temperature-1, seed=1234) sampled pair**
  (`t1_garble: ["REP-LOOP"]`), NOT on the greedy path: the T0 code
  generation is clean — `garble: {cold: [], rehit: [], rehit2: []}`,
  hash-stable `a7d34c8b1646` across all three cycles AND all three
  churn rehits, natural `finish=stop` (not degenerate length-riding),
  `t0_identical=True`.
- The T1 pair is **seed-deterministic**: `t1_seed_identical=True`,
  both draws hash `dcd30e997792` — the flagged text is a
  deterministic sample, not a flaky corruption event.
- The REP-LOOP heuristic (p618 detect_garble): a 25-char window
  sampled at stride 5 appearing **≥4 times** — a threshold coherent
  generated code can trip (repeated idioms/lines) without any content
  defect. essay/multi/simple: all clean at both T0 and T1.
- The probe banks hashes + flags but **not the raw T1 text** — the
  pinned-bytes classification needs a capture leg (the r281 pattern).

### The disposition: census pending (the r281→r283 template)

Every corruption-objective face on this lane is green; the RED is one
classifier flag on one temperature-1 sampled draw. The cert31 compare
RED followed exactly this shape and was resolved by the evidence
template: **r281** (the pinned-bytes census) → **r283** (the
evidence-backed amendment + the banked-evidence verdict replay) →
`CERT_CUT_ALLOWED`. The cert32 analog:

- **r303 (the census leg)**: boot the cert32 image at the fpc posture
  and at the ctrl (default fp8) posture; capture the raw T1 code text
  at the pinned seed (byte-identity assert vs `dcd30e997792`), the
  clean T0 text (assert vs `a7d34c8b1646`), and a multi-seed T1
  base-rate sample on both postures (the differential: if the override
  lane's REP-LOOP hit rate is NOT elevated vs the default lane, the
  flag is a sampling lottery, not a KV-path signal).
- **r304 (the amendment + replay)**: if the census classifies the
  flagged draw as a coherent generation with a repeated window and no
  base-rate elevation, the T1-garble disposition rule lands in the
  gate (the r283 form — fail-loud conditions, never a silent pass)
  and the verdict replays on this banked evidence → the cut decision.
  If the census shows real degradation (junk text, hash instability,
  or an elevated base rate), the RED stands as corruption and the
  override gets fixed instead — the amendment is EARNED by evidence,
  never assumed.

## The Law-11 posture: the named lanes are ALL GREEN

`R264_CERT_PRECONDITION gemma_mx+lmcache=[ m8g:GREEN m4g:GREEN
mkg:GREEN lmc:GREEN ] rest=[ gref:GREEN g0:GREEN compare:GREEN
ctrl:GREEN m8q:GREEN m4q:GREEN mkq:GREEN fpc:RED ] gate_fail=1 ->
CERT_CUT_BLOCKED`

All four Law-11 named lanes GREEN on the cut image. The block is the
single T1 garble-classifier check inside the fpc validation cell —
the same single-check-blocked shape as the cert31 cut (the compare
face), resolved by evidence, not by re-running.

## Next bottleneck (the improvement loop's standing section)

The fused dequant-gather question stands CLOSED-DEFERRED (the
pre-cut arithmetic): the recoverable gap is b 0.114e-9 s/token² (vs
the MX midpoint 1.50e-9) = a **2.60% ceiling at 131072** (1.96 s of
75.42 s), 1.60% at 65536, 0.88% at 32768, 0.26% at 8192 — zero on
decode, zero on non-continuation shapes, zero on default lanes. The
cost side is a Triton kernel arc under the oracle laws + another
certification cycle. Reopen triggers: the override lane becoming a
DEFAULT posture, or a pre-stage-plus-others bundle ≥5%. (Derived
arithmetic from the r299 bank's b-refit table + face values; this
bank's fpc 131072 read 75.36 s confirms the r299 value under the
single-sample law.)

## Posture

- **cert31 remains the certified release** until the census
  disposition lands and a future amended replay prints
  `CERT_CUT_ALLOWED`.
- W14 restored by the EXIT trap: `W14_RESTORE rc=0 2026-12-01T09:06:41Z`
  (health-200 at 09:06:35 + one real generation — log
  `/root/build/logs/w14_restore_r301.log`).
- Host-address redaction pass documented in
  `results/REDACTION-2026-12-01-r301-battery.md` (179 rig + 175
  client occurrences across the 11 serve.logs; SHA256SUMS split per
  the r280 convention: SHA256SUMS.rig pre-redaction anchor + SHA256SUMS
  regenerated for the 11 changed entries; 279/279 verify; VERDICT.md
  appended to the manifest at close-out per the r299 convention).

Fill provenance: every read above is grepped from this bank's own
bytes (`_battery/leg_verdicts.txt`, the per-leg markers/probe/disc/
longreturn files, `logs/launch.log`) — the launch log's
`R301_GATE_END` line is the gate's own echo.
