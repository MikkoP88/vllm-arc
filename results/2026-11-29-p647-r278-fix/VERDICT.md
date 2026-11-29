# VERDICT — P6.47 r278: the windowed-Triton fix leg (2026-11-29)

**R278_DONE rc=0 2026-11-29T05:22:25Z · red=0 · THE FIX HOLDS.**
The mkg severe disc face — red=5 on BOTH prior banks (r276, r277) —
is GREEN on the fixed posture: **8/8 cells CLEAN, lp_nan=0 in every
cell, T5 stability identical.** This bank is the intervention A/B the
r277 bank pre-registered: same image (cert30), same disc (the r274
cells, byte-exact), same posture (mkg k8v4, g3 skin, graph=0, native
env), the ONLY delta = the r278 fix overlay.

## 0. Run record

| gate | value |
|---|---|
| begin | 2026-11-29T05:13:22Z (relaunch; run 1 aborted at the canary rc=5, rig untouched — the ladder working as designed) |
| image | vllm-arc:v0.30.0-b70-cert30 (the r276/r277 bank's own image) |
| serve script md5 | 892f298c6d4c52d136b72fe361b2b75d (known-good pin) |
| overlay source | the image's OWN `mx_kv` module copy, triton pre-asserted `e33aa7b7` (the r269-fixed in-tree bytes) |
| fix build | `P278_FIX_BUILD_OK engine_md5=59ceed49 triton_md5=d02d703e` (pre: engine `d1fa3c17`, triton `e33aa7b7`) — byte-identical to the local self-test |
| smoke | `P278_SMOKE_OK n_fail=0` (xpu) — the harness byte chain |
| canary | `P278_CANARY_OK n_faces=22` — the offline floor-oracle |
| health | 05:21:44Z identity-verified (gemma4-31b on /v1/models) |
| disc | `P274_MKG_DISC cells=8 red=0 t0_clean=True` |
| W14 | `W14_RESTORE rc=0 05:26:59Z` (health-200 + real generation) |
| order gate | R277_DONE + W14_RESTORE rc=0 in the r277 log (refused to launch otherwise) |

A note on the first run (05:05:56Z): the canary aborted rc=1 on a
harness bug (a CPU-cache/xpu-index scatter in the pool builder) and
the runner exited rc=5 BEFORE the W14 quiesce with
`W14_RESTORE_SKIP_ALREADY_UP` — the incumbent never bounced. The two
harness bugs were fixed and the in-image harness smoke stage added
(PR #215); run 2 is this bank.

## 1. The ladder below the engine: smoke + canary

The smoke (`out/canary/p278_smoke.json`, on-device, NO kernel
launches) proves the harness itself: pool scatter byte-equality,
kb/vb slice boundaries (== the direct encode→cat→decode roundtrip),
MX bands (slide/glob k_err 0.0455, v_err 0.179/0.185 — e4m3/e2m1
quantization magnitudes), and ref_attn == a hand-rolled windowed fp64
loop. `n_fail=0`.

The canary (`out/canary/p278_canary.json`, 22 faces, all ok) proves
the r278 window floor is EXACT on every kernel the engine's windowed
branch can reach:

- **wide** (W=1024 < sl=2048, THE floor face): d≈1.1e-8 vs the fp64
  window-masked reference on v2, v3, and v1 lanes, both geometries
  (slide D=256 p64; glob D=512 p128 — the page-128 interplay).
- **ident** (W=8192 ≥ sl): d=0.0 vs the W=0 base — the floor is a
  bitwise no-op when inactive (the certified bytes).
- **expand** (stride-0 shared block-table view vs its own
  materialized copy): d=0.0 — the Triton lane honors the stride
  (the r262 law; the synth reroute's precondition).
- **edge/mixed**: per-row floors exact at the W boundary (sl=1024,
  1025, 1) and across heterogeneous rows.

The window law is flash's own (`window_size=(W-1,0)` → keys
[seq_len−W, seq_len) attend) — the same mask the r277 preout oracle
used to exonerate the prefill path.

## 2. THE RESULT: red=5 → red=0

Every cell the r276/r277 banks ran RED is CLEAN on the fixed posture:

| cell | r276/r277 | r278 |
|---|---|---|
| T0_france_control | clean | CLEAN (control intact) |
| T1_fib_red_face | RED (the birth window) | **CLEAN** status=200 lp_n=64 lp_nan=0, coherent fibonacci code |
| T2_gases_red_face | RED | **CLEAN**, correct 3-element answer |
| T3_france_replay | RED (byte-exact cross-boot repro) | **CLEAN** |
| T4a_fib / T4a_france | shared-batch flagging | CLEAN, own rows finite |
| T5a/T5b health hits | T5a RED, T5b cached-prefix poisoned | CLEAN both, `T5_STABILITY identical=True` |

The T5b observation is the structural confirmation: with ZERO
births, no nonfinite bytes ever enter ANY pool — the cached-prefix
poisoning class cannot even form. The r277 amplification anatomy
(birth → nan residual → nan K/V stores → cascade → garbage token →
per-step re-birth) is decapitated at the first link.

## 3. Why this was the predicted outcome

The r277 bank pinned the seed: the NATIVE windowed decode kernel
births nan from ALL-FINITE inputs — 530/530 births lane=nat, 0 on the
r269-fixed Triton base (which never had a window surface — the P-C2
hard-fork's own stated reason for native-only routing). The fix does
the two things that evidence dictated:

1. **Give the Triton base the window surface** (WINDOW constexpr on
   the solo/v2/v3 kernels; solo walk starts at max(seq_len−W, 0);
   v2/v3 splits clamp split_start to the floor — below-floor splits
   park empty via the existing guard, the straddling split starts
   AT the floor, disjoint coverage of [floor, seq_len); W ≥ seq_len =
   clamp no-op).
2. **Reroute BOTH windowed engine sites to it** (the
   `_decode_attention` solo branch and the synth eager-continuation
   branch → `mx_decode` with `sliding_window=`; the
   native-windowed-raises guard goes with the lane; the env-dormant
   verify-batch native site deliberately untouched — spec-off on
   gemma).

The canary's ident faces (d=0.0) prove the W≥seq_len path is the
certified bytes — m8g/m4g (no window on these layers' geometry in
the disc face) are structurally unchanged when W=0.

## 4. What this bank closes — and what remains

CLOSED: the mkg severe disc face, the corruption that survived the
r269 page fix. Both gemma MX-KV defects are now fixed at the engine
level: the page-64 walk (r269, in-tree) and the native windowed
decode nan birth (r278, validated here on the r274 disc).

REMAINING (Law-11 order, per the standing battery discipline):

1. **In-tree landing** of the r278 fix (the validated overlay bytes
   → `vllm_gaudi/xpu/patches/mx_kv/`, the r269 precedent).
2. **The full battery on the landed bytes**: m8g / m4g / mkg
   re-gates WITH logprobs (the r269 discipline) + the disc faces +
   the lmc lane — on a fresh image cut from the landed tree.
3. **Cert cut** only on `CERT_CUT_ALLOWED` (the R264 gate: gemma MX
   lanes + lmc ALL green on every check).
4. Open instrument items carried from the r277 verdict §7: the
   dtype-axis disc controls (m8g/m4g discs have never run — the disc
   face only ever ran on mkg; the engine-level reroute now protects
   all lanes, so the prediction is all-green, but the battery must
   SHOW it); the birth-capture dumper + offline native-kernel repro
   (defense-in-depth — the defective kernel is no longer reachable
   in the engine, but the instruction-level birth mechanism remains
   undiagnosed); decxchk ref-side finiteness; the cached-continuation
   pool monitor.

Law-11 posture at this bank: **m8g GREEN · m4g GREEN · mkg disc face
GREEN on the fixed posture** (battery re-gate pending; no cert cut
until the landed-bytes battery + lmc are green and the gate prints
CERT_CUT_ALLOWED).

## 5. Bank record

10 files (SHA256SUMS at the bank root; serve.log scrubbed pre-bank —
1 rig-address occurrence redacted byte-exact, see
`results/REDACTION-2026-11-29-r278.md`):

- `out/serve.log` — the fixed-posture mkg boot (engine init 241.55 s,
  compile 115.59 s — the patched kernels' fresh Triton compile;
  `kv_cache_dtype=mxk8v4`, skin `family=gemma` asserted)
- `out/disc.json` / `out/disc.out` — the 8-cell r274 disc, red=0
- `out/canary/p278_smoke.json` / `p278_canary.json` — the ladder
- `logs/launch.log` — the full leg with every gate line
- `logs/boot.out`, `logs/canary.out`, `logs/smoke.out` — stage logs
- `logs/w14_restore_r278.log` — the incumbent restore evidence
