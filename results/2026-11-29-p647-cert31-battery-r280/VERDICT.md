# VERDICT — r280: the cert31 full battery (2026-11-29)

Image: `vllm-arc:v0.30.0-b70-cert31` (candidate, cut from content
commit e6d87de9 = PR #217 the r278 windowed-Triton in-tree landing;
base lineage cert30/906e8326). Gate: `tools/ar/r280_cert31_gate.sh`
on the rig, bank `/root/build/p647/cert31_r280`, launched
2026-11-29T05:00:xxZ, closed `R280_GATE_END 2026-11-29T10:44:26Z
gate_fail=1 cert_cut=BLOCKED`.

## Leg table (11/11 ran; 10 GREEN, 1 RED)

| Leg   | Face                                            | Verdict |
|-------|-------------------------------------------------|---------|
| gref  | gemma MX native-at-boot refusal (P-C2 posture)  | GREEN   |
| m8g   | gemma MX-KV m8 (disc face + logprobs + probe)  | GREEN   |
| m4g   | gemma MX-KV m4 (disc face + logprobs + probe)   | GREEN   |
| mkg   | gemma MX-KV mkg (disc face + logprobs + probe)  | GREEN   |
| g0    | gemma native control                            | GREEN   |
| compare | gemma MX-vs-native classifier                | RED (failed_checks=1) |
| ctrl  | cert-refresh control (cert28 incumbent bytes)   | GREEN   |
| m8q   | qwen m8 (target model, MX KV)                  | GREEN   |
| m4q   | qwen m4                                        | GREEN   |
| mkq   | qwen mkg                                       | GREEN   |
| lmc   | LMCache lane (Law-11 named lane)               | GREEN   |

## The corruption question: CLOSED GREEN

- **Disc faces**: every gemma MX leg ran the byte-exact r274 disc
  FIRST on its fresh boot (T0 = the leg's first request = the r278
  fix-gate's own conditions): **red=0, cells=8, t0_clean=True on all
  three lanes** (m8g/m4g/mkg) — 24/24 disc cells CLEAN on the cut
  image. The r278 windowed-Triton fix holds at battery scale; the
  native nan-birth path is unreachable from the engine (reroute).
- **Logprobs**: LP_NAN=0 + LP_N>=1 on every gemma leg.
- **Kernel health**: 0 faults; garbage 15/15; T1_SEED PASS.

## The Law-11 posture: the named lanes are ALL GREEN

`R264_CERT_PRECONDITION gemma_mx+lmcache=[ m8g:GREEN m4g:GREEN
mkg:GREEN lmc:GREEN ] ... -> CERT_CUT_BLOCKED`

The block is a single check outside the Law-11 set: the compare face.

## The compare RED — standing, classified, evidence-captured (r281)

- The REP-LOOP flag is NATIVE to gemma on essay/code/multi — all four
  lanes (g0 native control included) flag those three classes; the
  classifier's own note says the native LONGRETURN fails these same
  classes. That is the documented think-spam attractor on degenerate
  finish=length content (the r271 cert30 banked the identical
  picture).
- The DELTA is simple-class only: m4g/simple and mkg/simple flag
  REP-LOOP where g0/simple and m8g/simple are clean. Hash-stable
  within each lane across cold/rehit/all-churn-rehits and across
  cert30 AND cert31 (m4g c01e5824 at 7399 chars on BOTH images).
- NOT corruption by every corruption-objective face on this battery:
  disc red=0 (24/24), LP_NAN=0, T1_SEED PASS, garbage 15/15, kernel
  health 0. Where generations are stable the MX lanes reproduce the
  control exactly (code class byte-identical m8g=mkg=g0=649bca82;
  m8g==g0 on simple=0c1750eb).
- Disposition: OPEN — the r281 evidence-capture leg (launched
  2026-11-29T11:00:51Z, same image, hash-pinned per lane) banks the
  raw rambles + the per-channel window census so the classification
  call (think-spam attractor vs a new defect) is made on evidence,
  not on the flag alone. No cert31 cut until that call lands
  (`CERT_CUT_BLOCKED` stands; Law 11 requires the named lanes green —
  they are — and the gate's zero-failed-checks bar; the compare face
  is what r281 dispositions).

## Posture

- cert31 remains a CANDIDATE; **cert28 remains the certified
  release** until a future `CERT_CUT_ALLOWED`.
- W14 restored by the EXIT trap: `W14_RESTORE rc=0
  2026-11-29T10:49:00Z` (health-200 + one real generation).
- Host-address redaction pass documented in
  `results/REDACTION-2026-11-29-r280-battery.md` (bank SHA256SUMS
  regenerated for the 10 serve.logs; 248/248 verify).
