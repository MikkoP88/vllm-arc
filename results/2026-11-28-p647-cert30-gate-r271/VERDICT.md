# VERDICT — r271 cert30 full battery (9/11 GREEN; BLOCKED on mkg corruption + the e2m1-V compare face)

Banked 2026-11-28 from rig bank `/root/build/p647/cert30_r271` after
`R271_GATE_END 18:52:23Z` + `R271_DONE rc=1` (rc=1 = the gate verdict
GATE_FAIL=5, not a crash — the battery completed and closed out) +
`W14_RESTORE rc=0 18:56:57Z` (incumbent health 200 verified after the
pull). Transfer oracle byte-match, address audit clean (zero host
literals in the pulled set). Image `vllm-arc:v0.30.0-b70-cert30`,
fork_sha `906e8326661a447d1c0cec49575aad3249912f49`, serve script pin
`c2db7775` (r271 pin; the r272 law bytes `892f298c` ship only now that
the battery is done).

## The verdict ledger

| leg | verdict | note |
|---|---|---|
| gref | GREEN 13:49:14Z | gemma fp8 reference |
| m8g | GREEN 14:51:37Z | mxfp8 native; byte-identical to g0 on `simple` |
| m4g | GREEN 15:49:08Z | mxfp4 (e2m1 K+V); deterministic |
| **mkg** | **RED failed_checks=4 16:53:37Z** | mxk8v4 (e4m3 K + e2m1 V) — the corruption lane |
| g0 | GREEN 17:46:34Z | fp8 baseline (native KV) |
| **compare** | **RED failed_checks=1 17:46:34Z** | e2m1-V quality face (below) |
| ctrl | GREEN 17:58:27Z | control |
| m8q | GREEN 18:13:18Z | qwen mxfp8 |
| m4q | GREEN 18:27:32Z | qwen mxfp4 |
| mkq | GREEN 18:41:21Z | **qwen mxk8v4 GREEN — the format is healthy at qwen geometry** |
| lmc | GREEN 18:52:01Z | **LMCache gemma lane GREEN — Law 11's lmc half is satisfied on cert30** |

`R264_CERT_PRECONDITION gemma_mx+lmcache=[m8g:GREEN m4g:GREEN mkg:RED
lmc:GREEN] rest=[all GREEN except compare:RED] gate_fail=5 ->
CERT_CUT_BLOCKED` — cert30 is blocked by exactly two lanes: mkg (4
failed checks) + compare (1). Everything else, including the Law 11
gemma MX siblings and the LMCache lane, is green.

## Blocker 1 — mkg (the k8v4 gemma corruption class)

TEXT_BATTERY: FAIL ×3 (missing answers / 1-of-3 empty / traceback) —
prompts 2/3 died the 400-nan class (KeyError 'choices' = API-rejected
nan), prompt 1 'Paris' clean; probe logprobs: LP_NAN0=1 of 3 prompts
completed clean (the other two died as HTTP 400s before returning
logprobs); state_stability: first-hit 'HEALTH our our our' with a
clean re-hit (state-conditional); erraudit ERROR=0 TRACEBACK=0
(API-rejected, not a Python-side crash). Markers: skin + posture all
lawful (skin_template_lines=1, materialized_lines_post=20,
native_lines_post=64, tracebacks_post=0, device_lost_lines_post=0,
kernel_fault_lines=0) — the wrong-ADDRESS read class, not a posture
artifact.

Scoping facts banked this session: **mkq GREEN** — mxk8v4 at qwen
geometry (Triton windowless D=512 page 128 + the wheel's windowed
twin on the slide layers) is clean end-to-end, so the k8v4 format and
both decode paths are healthy; the mkg RED is gemma-GEOMETRY-specific
(slide window 1024, D=256 slide / D=512 glob split, g3 skin). Static
scoping already eliminated the shared page walk, intra-slot offsets,
pool allocation, the stride bridge, and the skin. Next rungs are
staged: the r273 offline voracle (static question) and the r274
engine-routing trace (the decx overlay names the wrong metadata
value).

## Blocker 2 — compare (the e2m1-V quality face)

`GEMMA_COMPARE: FAIL m4g/simple: NEW flag modes ['REP-LOOP'] (g0 []);
mkg/simple: NEW flag modes ['REP-LOOP'] (g0 [])` — and `simple` is the
ONLY class where the fp8 baseline is stable: g0 itself trips REP-LOOP
on code/essay/multi and is cold≠rehit-divergent on essay/multi (even
m8g drifts code rehits — classified KNOWN-CLASS churn by the compare's
own churn section), which is why compare flags exactly on simple.

Second-level facts (full four-class hash grid):

- **m8g == g0 byte-identical on simple** (`0c1750eb4ee9`×3 both) —
  all-e4m3 MX is generation-transparent.
- **m4g** deterministic in a different continuation (`c01e5824b6f7`×3,
  7399 ch) — a pure quality-class REP-LOOP, no corruption signature.
- **mkg** cold `12c0e71e5be4` (6156 ch) vs rehits `cf75d9ad1812`×2
  (7192 ch) — breaks the one class every other lane holds
  deterministic; consistent-with the corruption class leaking into
  the quality probe (cold≠rehit alone is baseline-common on 2 of 4
  classes, so this is corroboration, not proof).

**The disposition gap**: the gate derives its longprobe from p618
(`r271_cert30_gate.sh:684`) — a revision that banks no window stats
and no raw text — so the banked REP-LOOP flags cannot be
distinguished as pathological loop vs benign ≥4 quoting. The r275
capture leg (landed PR #201) re-generates this face under byte-exact
p618 conditions and banks the raw text + window topology for the
engineer-away vs re-classify decision. Note the stride-5 sampling
law: the probe's window counter only samples phase-aligned hits, so a
flagged max≥4 implies a 5-divisible-period loop (or accumulation) —
the true repeat count can be far above the sampled n.

## lmc lane detail (GREEN)

G1_PACKED_METADATA_OK; G2_CLEAN_FACE_OK n_ok=1 store_lines=12;
G3_REHIT_AA_OK_QUIETLOG (texts equal, wall 1.887 s < 50% of 6.179 s =
functional hit); G4_DEATH_SEQUENCE_CLEAN; G5_CLEAN_TRANSFERS_OK
(zero tracebacks, zero LMCache ERROR lines); store_lines=168
retrieve_lines=4 lmc_error_lines=0; kernel health OK.

## Next (staged, in order)

r272_ship (serve-script law bytes) → r273 voracle (static k8v4
question, offline) → r274 trace (engine-routing discriminator —
names the wrong metadata value) → r275 capture (e2m1-V disposition
evidence) → fix → mkg re-gate → e2m1-V compare-face decision →
cert30 cut ONLY on CERT_CUT_ALLOWED (Law 11).
