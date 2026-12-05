# r366 — the residue freeze for the r364 REDACTION note (the r350
# no-growth arm repair)

VERDICT: GREEN — the uncovered byte pinned, the chained re-freeze
absorbed, check_currency back to RC 0.

## What happened

The r364 close-out landed `results/REDACTION-2026-12-05-p74.md` as a
tracked `results/` byte that no manifest listed and no residue pin
covered. The r342 bank-digest verify (the r350 no-growth arm) fails on
exactly that class: a tracked byte under `results/` must be either born
into a complete bank (listed in that bank's SHA256SUMS) or consciously
re-frozen into FROZEN_RESIDUE. First gate run of the r366 increment
(2026-12-06) caught it: `check_currency` RC 1, `NEW UNCOVERED TRACKED
BYTE (r350)`.

## How it escaped the r364 close-out

The note was created at pull time — bank-time, before any `git add` —
as a sibling of the bank dir (the r281/r287 convention: redaction notes
live at `results/` root, outside the bank). The close-out's bankchain
ran its r342 verify leg while the note was still UNTRACKED (the verifier
walks tracked bytes only), and the bankchain's one-shot guard then
refused the post-staging re-run ("pre-chain state already carries an
r364 pin -- refusing") — so the window the no-growth arm was written to
close stayed open: the note was staged and committed after the last
verify. The r364 narrative's "check_currency clean" was true of the
pre-staging runs and did not cover the staged note. This freeze is the
honest correction of the record: the landed commit b5fef1e1 carries one
uncovered byte, and this increment pins it.

## The fix (the r350 convention)

- The byte consciously re-frozen into FROZEN_RESIDUE:
  `results/REDACTION-2026-12-05-p74.md` pinned at its current tracked
  bytes (`b7540ac5ea30...`, 566 -> 567 residue pins) — the same
  convention as the 64 prior results/-root REDACTION notes, joining
  their pin class in the same block.
- The chained r348 re-freeze (the legitimate-move set's first clause:
  the bankchain re-freezes r342, then re-freezes r348): the r342 tool
  pin moved `bf06545e10a0...` -> `517cc971c50c...` and then once more
  for this bank's own FROZEN_SUMS pin (the final sha in the landed
  r348 block); r348 verify clean at every step.
- This bank is born complete: every file under this dir is listed in
  its SHA256SUMS, and its manifest pin joins FROZEN_SUMS at landing
  (256 -> 257 SUMS files, 168 -> 169 complete).

## Proofs

- r342 bank-digest verify: FAIL(1) pre-fix -> clean post-pin (567
  residue files pinned / 24 working dirs), clean again post-bank (257
  SUMS files / 169 complete).
- r348 gate-wiring verify: clean (4 wiring entries, 10 tool files).
- r346 guide-block verify / r347 history-block verify: untouched, clean.
- The standing instruments: r293 truthcheck OK (16 reports), r318
  fixreverify OK (12/12), r319 form census RC 0.
- validate_docs: 0 errors / 0 advisories across 29 fork docs.
- leak_sweep: clean (tracked + untracked + staged).
- check_currency: RC 0, clean (rel/v0.30.0-b70-cert32 /
  vllm-arc:v0.30.0-b70-cert32).

- Date: 2026-12-06
- Phase: P7.4 follow-on (the fused-kernel rung's gate repair; banked
  ahead of the r366 oracle run in the same increment)
- Files changed: tools/ar/r342_bank_digests.py (the residue pin + this
  bank's manifest pin), tools/ar/r348_gate_wiring.py (the two chained
  r342 pin moves), this bank.
- The sibling scope of the r366 increment (the fused-kernel fix in
  vllm_gaudi/xpu/qwen4/ops/qsa.py + the oracle tools) is NOT this
  bank's subject; it lands in the same commit and is proven by the rig
  oracle at its own rung.
