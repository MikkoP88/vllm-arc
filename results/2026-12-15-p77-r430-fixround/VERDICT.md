# VERDICT — r430 fix round: the D18+O1 reader fixes proven over the banked mxfp8 bytes

**`R430_FIXROUND_REPLAY GREEN proofs=4/4` — 2026-12-15T19:18:50Z (two
consecutive runs byte-identical)**

The offline closure replay for the r430 honest RED's two root-caused
reader defects. No rig, no engine: the corpus is the banked mxfp8 lane
itself (`results/2026-12-15-p77-r430-lmc-mxfp8/`, as-run tool md5
`5409d954c9e4c35a57aa3b883ab3a428` asserted at entry). Every reader
runs EXTRACTED from its own tool bytes — the never-retype law — with
the docker seat stubbed onto the banked corpus files, so the reader
bytes that shipped (and the reader bytes that banked the RED) are the
bytes that ran here, verbatim.

## The two defects closed

- **O1 — the BOOT-INV reader, two parts.** (a) The seat: the `[fmreg]`
  announce is a FIRST-STORE event (`_FM_REG_SAID`, once per process) —
  the fp8 lanes store at the boot probe, the MX lanes first store at
  the pass-1 chunk window, so the boot-seat census read `tot=0` on
  mxfp8 and false-red'd a CLEAN engine. The gate now lives INSIDE the
  churn cell, immediately after the pass-1 chunk gate (the
  post-first-store seat), with `FMREG_TOT` propagating to the same
  verdict term; the boot seat keeps a capture-only diagnostic
  (`bootinv_boot_capture`, banking `fmreg_shapes_boot.txt`, never a
  gate). (b) The law: the awk read `stride[-2] x stride[-1]` (264 x 1
  = 264, the fp8-element view) — WRONG for the observed form. The true
  law is `strides[1] == slot_bytes`, holding on BOTH lane forms (fp8
  `strides=(6893568, 512, 256, 1)`, mxfp8
  `strides=(7096320, 528, 264, 1)`, the banked announce at
  `chunkwin/pre.log` L816-817). The reader is FORM-TOLERANT (parse the
  observed tuples, never a pinned geometry — the r427 lesson) and
  RANK-JOINED (both TP ranks must announce exactly once each:
  `tp0=1 tp1=1`; absent, duplicated or malformed = FAIL).
- **D18 — the kvtag CAPS judge's max() mask.** The cap3 aggregation
  rolled the per-object verdict up with `max()`, so one good TP0
  object masked a bad TP1 object at the same seat. The census now
  counts per-object `cap3_bad` (judged < 1 or rt != 1) and the rank
  join `cap3_ranks` (distinct prefix names among judged >= 1 lines
  only); the CAPS gate adds `bad3=0` + `ranks >= 2`; the gate line
  carries `bad3= ranks= capranks=` naming who judged.

## The four proofs (the banked bytes as oracle)

- **`R430_REPLAY_OLD_SEAT_OK`** — the OLD reader (extracted from the
  banked as-run tool) over the banked boot window (`bootC.txt`, zero
  `[fmreg]` lines) reproduces the saved RED's own terms:
  `ok=0 of tot=0` — the seat half of the defect, re-derived, not
  retold. The banked `fmreg_shapes_boot.txt` (0 lines) is the same
  empty capture.
- **`R430_REPLAY_OLD_LAW_OK`** — the OLD reader over the banked pass-1
  window (`chunkwin/pre.log`) reads `tot=2` but the product law
  `264 x 1 != 528` bads BOTH rank lines: `ok=0 of tot=2 bad=2` — even
  seated right, the OLD law reds a clean engine. The law half of the
  defect, closed the same way.
- **`R430_REPLAY_NEW_OK`** — the NEW reader over the SAME pass-1
  bytes: `strides[1]=528 == slot_bytes` on both ranks, `tp0=1 tp1=1`,
  its own gate prints `R430_C_BOOTINV_OK` — the triad HELD; the honest
  red was a reader defect, now closed on the very bytes that banked
  it.
- **`R430_REPLAY_CAP3_OK`** — the NEW kvtag census (the D18 judge)
  over the banked serve log + the 42 window logs reproduces EVERY
  banked `kvtag_gate` term (the two-reader proof over the same bytes:
  keys=6714, cap3=966, pfx=16904, the whole line) AND adds the
  per-object verdict the OLD form could not carry: `bad3=0 ranks=2
  capranks=Worker_TP0:483,Worker_TP1:483` — the banked corpus reads
  clean PER OBJECT, where the banked OLD census could only say
  `judged=1 rt=1` (the max() roll-up). The D18 mask is proven closed
  on real bytes, and proven NOT to have been masking anything on this
  corpus.

## The replay tool's own laws

- The never-retype extractions: each anchor asserted exactly-one, each
  extraction parse-gated (`bash -n`) before it runs, the census heredoc
  proven whole (`PYEOF`).
- The anchors ride the environment, never `awk -v` (`-v` processes
  escape sequences and would mangle the literal `\[fmreg\]` classes);
  the end anchors are bare (`^}$`, `^fi$`) because a dynamic-regex
  `\$` matches a literal dollar.
- The docker seat is stubbed onto the banked corpus (the reader bytes
  verbatim); `python3` maps to the local `python` where the Store alias
  is inert (environment mapping only — the shipped runner keeps
  `python3`, the rig container has the real one).
- Two consecutive runs byte-identical (dir diff + stdout diff); the
  three run dirs self-reset at entry so the `tee -a` markers stay
  single-run.
- The banked as-run tool's md5 is asserted at entry — the replay
  refuses a corpus it did not bank.

## The re-emitted authoring chain (both fixes through the chain, never
a retype of the emitted runners)

- r429 chain (D18): runner `47668b9e3e75438b5ffc093ef2166f8e`, ship
  `2d97822869ace914d5952bbe49e93b48`; the r430 chain (O1) over it:
  runner `1c063a2eec995b48ed7ae8e69acd5dee`, ship
  `420177e8f02dd7c0ffd0047f2bbb31c5`, derivation diffs
  `319ec7d3e282d4f482824ceef41f9cdd` (runner) /
  `d43bdf4a402a6a589a7c87cb9532dfdb` (ship). Emit `--measure
  problems=0` → strict `R430_EMIT_OK`, idempotent x2, ruff 0.17.5
  All-checks-passed over the four authoring files, the emitted-tool
  parse gate green.
- This replay tool: `0fdb1a01e870431693a65ad14c6cab36`, the as-run
  copy byte-identical in `as_run_tools/`.

## NEXT

The mxfp8 re-leg on the rig with the fixed readers (ship + launch in
separate ssh calls, md5 both sides), then the mxk8v4 (400/25600) and
mxfp4 (272/17408) lanes; the fp8_e4m3 lane is r429's own banked GREEN,
never re-run. The MTPACC arm's sample-dependence (the REPETITION
covariate, the r423 discriminator working as designed) is told in the
r430 bank's verdict and needs no fix — the battery contract
HELD-NONINF is the robust verdict.
