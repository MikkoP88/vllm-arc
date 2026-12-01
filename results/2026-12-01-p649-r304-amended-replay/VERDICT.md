# VERDICT — 2026-12-01: r304 amended-verdict replay — CERT_CUT_ALLOWED

## What ran

`tools/ar/r304_amended_verdict.sh` on the rig (2026-12-01T12:54:14Z) —
the r283-form amended-verdict replay for the r301 cert32 battery's single
RED check. A pure banked-evidence replay: **no container boots** (the
rig stayed on W14 throughout; the only rig-side writes were the copies
under `/root/build/p649/r304_amended` and the shipped tools under
`/root/build/p304`).

The replay never re-derives the disposition rule — it EXTRACTS the
amended python from the shipped amended gate
(`/root/build/p304/r301_cert32_gate.sh`, md5-verified at ship) at
runtime (the ONE-home law) and runs it on a COPY of the battery bank's
fpc leg dir. The battery bank itself was never written.

## The four stages (banked in `logs/launch.log`)

1. **Refuse stack — OK.** The battery bank
   (`/root/build/p649/cert32_r301`) with its `R301_GATE_END` line
   (fork_sha `39302ee15879b9b2a3c9ab860a22277f82cb751f`, cert_cut=BLOCKED
   as-run), the r303 census bank
   (`/root/build/p649/r303_t1census`) with its `R303_DONE` line, the
   AMENDED gate carrying the disposition rule, no live arc container,
   the image `vllm-arc:v0.30.0-b70-cert32` present, and the banked
   picture exactly 11-GREEN/1-fpc-RED
   (`_battery/leg_verdicts.txt`: fpc green=0 failed_checks=1, all
   others green=1 failed_checks=0). The banked RED line proved the
   single-clause t1 form byte-exact:
   `LONGRETURN: FAIL code: garble flags [['REP-LOOP']]`.

2. **Positive replay — disposition=1 oracle=1.** On the copied fpc leg
   dir with `R303_BANK` pointed at the census bank: the four per-class
   print lines byte-match the banked `fpc/longreturn_summary.txt`
   exactly; the FAIL line is replaced by

   ```
   [code] T1_GARBLE_DISPOSITION: KNOWN-CLASS (r303 census: base rate
   fpc 0/12 <= ctrl 2/12 (not elevated); 2 ctrl flagged draws,
   coherent-enumeration trip-shape; leg corruption-objective faces
   green) -- informational, not a failed check
   LONGRETURN: PASS
   T1_SEED: PASS
   ```

   The oracle: every banked line appears byte-exact in the replay output
   EXCEPT the disposition-replaced FAIL line (proved absent).

3. **Negative control — byte-matched.** The same replay with the census
   bank pointed away reproduces every banked RED line byte-exact plus
   its loud refusal (`T1_GARBLE_DISPOSITION: REFUSED (census bank
   missing at /nonexistent.r304-negative-control)`). Missing evidence
   keeps the original RED — never a silent pass.

4. **States + precondition.** The 12 leg states recomputed from the
   banked verdict lines with the EARNED fpc disposition (legality: the
   banked RED was EXACTLY one failed check — the t1-garble flag the
   amendment dispositions; every other check green):

   ```
   R304_AMENDMENT fpc_t1_garble=KNOWN-CLASS (r303 census
   /root/build/p649/r303_t1census; amended gate
   /root/build/p304/r301_cert32_gate.sh; PR #262 evidence)
   R264_CERT_PRECONDITION gemma_mx+lmcache=[ m8g:GREEN m4g:GREEN
   mkg:GREEN lmc:GREEN ] rest=[ gref:GREEN g0:GREEN compare:GREEN
   ctrl:GREEN m8q:GREEN m4q:GREEN mkq:GREEN fpc:GREEN ] gate_fail=0 ->
   CERT_CUT_ALLOWED
   ```

   The Law-11 lanes (m8g/m4g/mkg + lmc) are GREEN in the banked battery,
   the rest of the battery GREEN, and the single fpc RED is
   dispositioned KNOWN-CLASS on the r303 census evidence (PR #262:
   the pin pattern, the not-elevated base rate fpc 0/12 vs ctrl 2/12,
   the coherent-enumeration trip-mode, and the cert6-era DEFAULT-lane
   precedent with the r280/r301 gate-consistency first-hit).

## The decision

**`R304_END rc=0 cert_cut=ALLOWED`** — the cert32 cut is UNBLOCKED per
the cert-cut precondition (the standing directive's
`R264_CERT_PRECONDITION ... -> CERT_CUT_ALLOWED` now prints on the
amended replay of the banked battery). The cut proceeds per
cert-release-sequence: docs PR → annotated tag
`rel/v0.30.0-b70-cert32` on the docs merge commit → release + cert31
retitle → currency updates → W14 verify last.

## Local rehearsal (pre-ship, the evidence the tooling is sound)

The full mock-rig run (`R304_R`/`R304_PY`/`R304_NO_DOCKER` rehearsal
hooks — rig runs defaults) reproduced all four stages and printed
CERT_CUT_ALLOWED before any rig byte moved. Fail-loud drills, all green:
missing census bank → REFUSED + the original byte-exact RED;
synthesized elevated base rate (fpc 5/12 vs ctrl 2/12) → REFUSED +
RED; missing census evidence file → refuse stack; one-shot guard →
refuses a prior-evidence bank; CRLF-normalized class lines byte-match.

## Posture

- W14 radiance-test: untouched throughout (the replay boots nothing);
  health-200 before and after the run.
- First launch attempt (12:53Z rig time) self-refused: the launch form
  pre-mkdirs `$OUT/logs` for the nohup redirect and the original
  one-shot guard read any existing dir as a prior run — banked as
  `logs/launch_attempt1_refused.log`, fixed (the guard now refuses
  prior EVIDENCE, not the pre-mkdir'd dir; commit 2c9e0868), re-shipped
  md5-verified, and the second attempt ran clean.
- Bank integrity: 23/23 files verified byte-exact against the rig-side
  fresh manifest before staging (`SHA256SUMS.rig` anchored rig-side);
  the tool's own SHA256SUMS was captured mid-write (its launch.log
  entry stale) — the close-out SHA256SUMS regenerates the final set.
- **No redaction required**: zero host/client address occurrences in
  the bank's bytes (the replay copies only the fpc leg's probe faces —
  no serve.log rides along, unlike the battery/census banks).
- cert31 remains the certified release until the cert32 cut completes
  (tag + release + docs currency per cert-release-sequence).
