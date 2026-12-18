# VERDICT 2026-12-18 — r433: the qwen3.8 kv-fp8 x LMC validation leg — GREEN

## Class

The rig validation leg the r432 census named as leg #1 of the fp8-both
matrix (the 2026-12-18 FP8-BOTH LMC RE-PLAN directive, law 12; plan: the
fp8-both matrix completion). ONE boot of the certified image at the
certified default posture, the lmc lane's own battery at full depth —
a validation leg, never a bring-up leg: the r301 ctrl/fpc legs already
proved the BOOT posture at this exact combination, and this leg closed
the one proven-absent face.

## The cell and why it needed this leg

The r432 census (banked 0e1f99c8) classified the qwen3.8 kv-fp8 x LMC
cell NEEDS LEG by two byte readers: the ctrl bank holds no
`aa_times.txt` AND its battery corpus carries no retrieval-face line —
the boot posture (gate=on connector=LMCacheConnectorV1 kv_dtype=fp8_e4m3,
lmcache_lines=7, tracebacks=0, battery green) was proven, but the
LOAD-PATH validation face never ran at fp8_e4m3. This leg is that face.

## The run

| Item | Value |
|---|---|
| Image | `vllm-arc:v0.30.0-b70-cert32` (manifest `cert32_fork_sha` verified) |
| Serve build | `e344f6fa` (the CURRENT committed `tools/serve_arc_b70.sh`) |
| Probes | p139 `da39fb15` (committed bytes), r113 + r262 rig-side (ship-verified) |
| Posture | the ctrl posture VERBATIM: `ARC_MODEL=/models/qwen3.8-27b-fp8 ARC_SERVED=qwen3.8-27b-fp8 ARC_GRAPH=1 ARC_SPEC=3 ARC_FP8=1` — NO `ARC_KVDTYPE` (serve default `fp8_e4m3`), NO `ARC_LMC` (default ON) |
| Launched | 2026-12-18T11:58:29Z; health 12:09:21Z (10.7 min — the ctrl-normal timeline); verdict 12:14:25Z |
| Verdict | **`R433_KVFP8_LMC_VERDICT GREEN GATE_FAIL=0`** |
| W14 | stopped cleanly (port 8000 verified unbound pre-boot), restored CLEAN at close: `W14_FINAL rc=0 GEN_OK 12:22:56Z`, identity `qwen3.8-flashnext`, one real generation |

## The evidence, face by face (every census value byte-compared to the ctrl/r301 banked forms)

| Face | Reading | Verdict |
|---|---|---|
| Identity gate | the responder on host port 8000 is this leg's own live EngineCore at `qwen3.8-27b-fp8` | OK |
| Boot census | `lmcache_lines=7` (byte-equal ctrl), `gate_on_lines=3` (2 workers + EngineCore, the banked form), `interop_live_lines=0`, `mx_backend_lines=0`, `native_lines=0`, `tracebacks=0` | OK |
| Pool line | `XPU KV cache size: 398,363 tokens, Maximum concurrency for 262,144 tokens per request: 1.52x` (byte-equal ctrl) | OK |
| KV-shape oracle | `(17, 2, 832, 2, 256), num_mtp_layers: 1` — the ctrl-proven standard geometry at fp8_e4m3 (the mxfp4 packed-row form would red) | OK |
| Posture boot-lines | `ARC_SERVE_LAUNCHED ... quant=fp8 ... fp8=1`, `ARC_SERVE_KNOBS ... kvdtype=fp8_e4m3`, `ARC_SERVE_SKIN family=qwen`; NO LMC NOTE line (the MX-lane classifier never fired — a non-MX lane) | OK |
| Text battery | 3/3 `PROMPT_OK`, Paris present, `LP_NAN 0` on all three, no vacuous-logprob arm | OK |
| Decode battery | `DECODE_BATTERY_DONE` — solo conc1 tps 64.7/68.7/60.6, agg8 conc8 tps 296.1/305.1/295.8 | OK |
| G2 clean face | p139 through the LMC lane: `n_ok=1` | OK |
| **G3 warm/cold retrieval face** | `t1=7.034608 t2=1.639261` (4.3x wall), texts byte-equal, `retrieve_before=4 retrieve_after=4` — the QUIETLOG form, the SAME SHAPE as the banked r301 lmc lane's own face (`6.213852 -> 1.882537`, retrieve `4 -> 4`, delta 0 + the wall proof): the earlier faces' stores+re-hits own the pre-existing retrieve lines, the byte-equal texts + the >=2x wall speedup are the hit proof | OK |
| G4 death sequence | 4/4 cells clean at c32768: `n1 run1 n_ok=1`, `n1 run2 n_ok=1` (the re-hit), `n2 run3 n_ok=2`, `n4 run4 n_ok=4` — no wedge, no device-lost, no watchdog | OK |
| G5 clean transfers | zero Traceback, zero `LMCache ERROR` | OK |
| POST census (re-counted AFTER the suite) | `store_lines=196` (the battery stored 196 chunks through the LMC path), `retrieve_lines=4`, `lmc_error_lines=0`, `gate_on_lines_post=3` (the posture HELD through the faces), `interop_live_lines_post=0` (the mxfp4-only form never fired), `tracebacks_post=0`, `mx_backend_lines_post=0` | OK |
| Kernel census | `kernel_fault_lines=0` (dmesg since the leg's uptime mark) | OK |

## What this closes

The qwen3.8 model's fp8-both matrix is now COMPLETE: weights-fp8 x LMC
(the r301 lmc lane, banked) + kv-fp8 x LMC (this leg, GREEN). Per law 12
both seats are SUPPORT-and-VALIDATION seats (LMCache stays DEFAULT OFF
for the certified posture; this leg proves the seat, it does not change
any default). The seats join the law-11 cert-cut enumeration for every
later certificate cut.

## Hygiene

Born redacted (see `../REDACTION-2026-12-18-p77-r433-kvfp8-lmc.md`: 8
rig-form occurrences in `serve.log`, byte-exact pass, the native CR
census untouched); SUMS regen LAST; bank born complete (the 20-file leg
artifact set: the censuses, the battery corpora, the A/A face pair, the
p139 jsons, the boot + serve logs, kernel_faults, metrics).

## NEXT

r434 — the gemma fp8-both x LMC leg (the g0 posture + `ARC_LMC=1` + the
r431-committed overlay shipped; ONE leg covers both gemma cells by the
r429 one-posture precedent, and doubles as the r431 fix bytes' first
on-rig live validation) — then the P7.9 law-11 enumeration amendment
naming the fp8-both seats per model.
