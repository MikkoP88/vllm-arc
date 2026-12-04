# r352 — the MANUAL-class triage: the r351 eyeball closed by measurement

**Increment:** P6.52 r352 (the FINAL DEEP TRUTH-SWEEP, docs/gates-quality)
**Date:** 2026-12-04
**Landing:** no tool bytes, no gate wiring — the bank + records only
**Universe:** 478 MANUAL rows (the r351 frozen scanner v5, imported
UNTOUCHED)

## The always-loop question

r351 closed the pipefail/SIGPIPE class at corpus scope: every tracked
shell byte carrying a piped early-exit consumer classified into the
six-class taxonomy, the mechanism measured to its boundary, the one
live-fireable instance (the r350 gate) already fixed. But the r351
VERDICT's disposition of the sixth class — the 477+1 MANUAL rows —
rests on an eyeball: *"The LIVE-tool MANUAL rows were eyeballed:
57/58 in tools/ar are the dead p147_mxkv family; the rest are
bounded/dead as recorded above."* The always-loop question after
r351: **who checks the eyeball?** The r351 census measured the other
five classes by rule; the sixth was dispositioned by inspection, and
inspections undercount.

## The honest erratum (the r338→r337 precedent)

The r351 bank is immutable, so the correction is recorded here. The
r351 disposition's **conclusion was right** — zero live-fireable
sites — but its population phrasing was wrong: the live-path MANUAL
rows are **446 rows across 225 files**, not "57/58 in tools/ar"
(that phrasing counted a file subset of one directory and silently
treated it as the row population). The 446 break into 421 rows in
files outside any current recipe + 24 rows in live files + 1 upstream
row. r352 proves the same conclusion **per row, by mechanical rule,
with the boundary enumerated** — the same shape as the r338
erratum (a summary-table claim whose site count was undercounted;
conclusion right, population corrected, the proof re-derived
mechanically).

## The discovery

The frozen r351 scanner (imported byte-untouched; its own controls
proven at r351) was re-run over the full tracked-.sh universe. Every
MANUAL row enumerated and grouped by producer form: 478 total — 32
under results/ (banked rig scripts), 446 in live paths, 1 upstream.
The dominant producer forms: the `ss -tln` socket-table pull (218
rows, nearly all in dead one-shot boot/probe scripts), the
`echo "${c:-0}"` counter pattern (64), the `docker exec ... grep -E
"GPU KV cache size|Maximum concurrency"` boot-marker pulls (33), and
the tool banners (`icpx --version`, 10). The p147_mxkv family alone
holds 89 rows — the dead MX-KV research lane, both defects fixed
in-tree at PR #217.

## The disposition rules

Order matters — first match wins:

1. **BANKED** — path under results/ (32 rows). The r350 immutable
   disclosed class: banks never run again; the corpus layer itself
   is digest-held (FROZEN_RESIDUE).
2. **UPSTREAM-BOUND** — path in the bd1a278 set (1 row:
   tools/update-dockerfile-graph.sh:11, the r346 boundary — never
   edited). The row's own bound recorded: its producer is the hook's
   argv array (`FILES=("$@")`), a handful of paths per invocation.
3. **DEAD-ONESHOT** — file outside the LIVE set (421 rows). The r348
   disclosed boundary: a one-shot historical script never runs
   again, so its rows cannot fire; git watches the provenance, and
   r348's FROZEN_TOOLS digest-watches the standing subset.
4. **Live-file bound rules** (24 rows, every note tracing to its
   bytes in the census):
   - **GUARDED** (1) — `r299_fastcycle.sh:147`, an `|| true` join
     swallows the status regardless of producer.
   - **BANNER** (12) — `icpx/icx/cmake --version | head -1` across
     the current build inners + build_oneccl_arc.sh: tool banners,
     under 10 lines.
   - **SOCKET-TABLE / DOCKER-PS / CURL-RESPONSE** (0 live rows) —
     the rules exist and fire on crafted rows (controls C2); no live
     MANUAL row carries those producers (the scanner itself
     pre-classifies `ss -tln` / `docker ps` rows FORM-BOUNDED, so
     they never reach the MANUAL class in live files).
   - **SINGLE-LINE-VAR** (7) — the `echo "${c:-0}"` counters whose
     capture is a single-line `grep -c` (r286/r287/r288/r290/r291/
     r301), plus r299:156's `echo "$M"` with its single-line curl
     /v1/models capture — the r351 shape-A law: a single-line value
     cannot fire at ANY size (grep can only early-exit on a
     COMPLETE LINE).
   - **MATCH-BOUNDED-GREP** (4) — r301:843/1150's
     `"GPU KV cache size|Maximum concurrency"` boot-marker pulls
     (once-per-boot engine emission lines) and vxk_v017_inner:35/38's
     `'torch =='` pyproject probe (a pinned dependency line, one
     match): the match volume is the marker's own emission count,
     and the pattern is quoted in the census row so the bound claim
     is auditable.
5. **LIVE-UNBOUNDED** — anything left in a live file. **ZERO rows.**

## The LIVE set (22 files, conservative by design)

Every member named by a current recipe; doubtful files go IN the set
(the safe direction — a live row must be scrutinized, never waved
into the dead class):

| member | liveness source |
|---|---|
| tools/check_currency.sh, tools/leak_sweep.sh | CLAUDE.local laws 8/9/10 — the standing push gates (zero MANUAL rows themselves; named so the set is checkable, not partial) |
| tools/ar/r262_w14_restore.sh | CLAUDE.local — the standing W14 CLEAN recipe, named verbatim |
| tools/ar/r286_qwen_record.sh | the standing plan item A — the current record-face instrument (improvement-convergence law) |
| tools/ar/r287_battery.sh, r288/r290_conc_battery.sh | the standing plan item B — the reports-completion battery + its conc rungs (owner directive 2026-11-29, the current operational record instruments) |
| tools/ar/r291_probe_battery.sh | the standing plan item C closure — the phase-4 decisive acceptance probe |
| tools/ar/r299_fastcycle.sh | the standing improvement fast-cycle recipe (the r299 leg that landed fp8-KV, PR #260; the ≤30-min-cycle directive's instrument) |
| tools/ar/r300_build_cert32.sh + r301_cert32_gate.sh | the CURRENT cert32 build/gate pair (cert32 = the certified release; the cert-cut precondition directive keeps the gate recipe standing) |
| tools/build_oneccl_arc.sh | the oneCCL component rebuild recipe (the AR-cliff law: same-version rebuild + swap only) |
| external_patches/lmcache/lmc_arc1_inner.sh | invoked by external_patches/lmcache/build_lmcache_arc.sh (mechanical) — the current LMCache component build chain |
| external_patches/vllm-xpu-kernels/vxk_arc2/3/4_inner.sh, arc6_skinny_v017bp/vxk_arc6_inner.sh, arc7_jm_gemm/vxk_arc7_inner.sh, arc7_mx_attn/vxk_arc7mx_inner.sh | each invoked by its outer build_vxk_wheel_*.sh (mechanical) — the current vllm-xpu-kernels component build chains |
| tools/ar/vxk_arc9_inner.sh, vxk_v017_inner.sh, vxk_v017_probe.sh | the current kernel-iteration lane (the kit-vs-live-tree ship law's live-tree recipes; conservative LIVE — no dead proof exists, they are the newest lane) |

## The dead-side audit (the converse risk, measured)

The LIVE_SET's error direction is checkable, not assumed: a file
wrongly outside the LIVE set is a missed finding only if BOTH its
rows are unbounded AND the file is truly live. The audit re-applied
the live-rule chain to all 421 DEAD-ONESHOT rows: **53 rows across
37 files would classify LIVE-UNBOUNDED if their files were live** —
and every one of the 37 is provably historical (deadside_audit.txt,
the full list): the p147_mxkv family, the cert10-era mxfp4/mxfp8
recon legs (r100–r106), the closed MXKV/K2/K3/shift research lanes
(r153–r187), the closed interop/W4A8 legs (r249/r252), and the
superseded cert10/29-era gates and trace tools (r97/r99/r105t/
r264/r268/r269). No file in the list has any current invoker — the
r348 one-shot census class, and the newest are 63 increments
superseded. The boundary is enumerated file-by-file: if any of the
37 ever revives, the audit names exactly which rows to re-triage.

## The rev-1 honest record

The triage instrument's own first run **fired its designed LOUD
fail** — the terminal-class assertion reported 4 LIVE-UNBOUNDED
rows, proving LIVE-UNBOUNDED is not vacuous. Two rule defects, both
caught by that first-run assertion, both replayed mechanically in
controls C7:

1. **The pipe-inside-pattern truncation** — the rev-1 producer
   extraction split at the FIRST pipe, truncating
   `docker exec $CNAME grep -E "GPU KV cache size|Maximum
   concurrency" ...` inside its own pattern (no closing quote left
   for the multiword rule). Fixed by locating the true consumer pipe
   with the frozen scanner's own CONSUMER regex.
2. **The word-space-word requirement** — the rev-1 multiword rule
   demanded a word character after the space, missing
   `'torch =='` (`==` is not `\w`). Fixed to "a word char then a
   space inside a quoted segment."

One further honest record: the census note format and the LIVE-set
header prose were corrected after the first emission (the header had
conflated the 22-file set with the 24-row live count); the census
was regenerated before banking, and controls C6 proves the shipped
emission is a byte-identical fixed point.

## The standing-guard decision (carried from r351)

NO new standing law, NO gate wiring lands at r352. The r351
decision governs: a standing re-census would duplicate r348's
watch at the cost of a gate edit (the r349 cross-pin chain) and a
670-file walk per push, for zero new coverage — the disposition
below is a completed census of a frozen corpus, not a live check.
Future .sh tools get the class law applied at write time. The r348
FROZEN_TOOLS watch already digest-holds every standing tool file,
so a weakened bound rule in a live tool cannot land silently.

## The controls (C1–C7, ALL FIRST-RUN GREEN — no battery revisions)

- **C1** the terminal-class sensitivity: the canonical unbounded
  MANUAL form in a live file classifies LIVE-UNBOUNDED (not
  vacuous).
- **C2** the rule-discrimination battery: 9 crafted rows — all 7
  bound rules fire (GUARDED / BANNER / SOCKET-TABLE / DOCKER-PS /
  CURL-RESPONSE / SINGLE-LINE-VAR / MATCH-BOUNDED-GREP) and both
  negative discriminators stay LIVE-UNBOUNDED (the echo-var with a
  multiline-capable capture; the grep with a class-only pattern —
  the false-positive direction).
- **C3** scope precedence: the same unbounded row under results/ is
  BANKED (a banked row can never be a finding); the real upstream
  row classifies UPSTREAM-BOUND.
- **C4** the LIVE_SET boundary: the same unbounded row in a file
  outside the LIVE set classifies DEAD-ONESHOT (the r348 disclosed
  boundary, proven live in the triage layer).
- **C5** the r351-bank reconciliation: universe 478 == the frozen
  census MANUAL 477 fork + 1 upstream; 32 banked;
  R352_TRIAGE_SELFOK.
- **C6** idempotence: two consecutive full-census emissions
  byte-identical (sha256 ae770bd4...8900e).
- **C7** the rev-1 MISS replay: the four real rows under the rev-1
  rule forms → 4 false LIVE-UNBOUNDED findings; under the shipped
  forms → 4 MATCH-BOUNDED-GREP. The battery never greened a wrong
  mechanism.

## The bank

- `census.txt` — the full per-row disposition (every class section,
  every row with its note; the p147 family footer).
- `deadside_audit.txt` — the 53-row/37-file converse-risk
  enumeration.
- `controls.txt` — the C1–C7 transcript.
- `instruments.txt` — the standing-instrument capture at the final
  tree (the r345 convention: the capture lands before SUMS v1 so
  its own r346/r347/r348 legs run green).
- `changed_files.txt`, `SHA256SUMS` — the bankchain products.

Zero docs/reports corpus bytes; no law-10 oracle legs (no generator
touched); both evidence-count claim sites re-told in the same PR
(333 evidence dirs / 304 VERDICTs of record — check_currency derives
them from the tree, 333/304 verified).

## The bankchain

The records re-tells move exactly the r347 living set (the
Standing-state prose pin + the three ledger table pins; the r352
bullet figure-free — its numbers are integer counts outside the
DEC/INT_UNIT census net — adds no pin). Two chain steps run EARLY,
before the instruments capture, so the capture's r347/r348 legs run
green at an all-green tree: the r347 living-set re-splice, then the
r348 stage-1 re-freeze absorbing the moved r347 pin. The chain that
runs after: instruments.txt lands first (a covered file) → SUMS v1
→ r342 pass 1 (this bank's manifest pin, FROZEN_SUMS 250 → 251,
+1 exactly) → r348 pass 1 (FROZEN_TOOLS absorbs ONLY the moved r342
pin) → changed_files v2 + SUMS v2 → r342 pass 2 → r348 pass 2 → the
fixed point byte-identical → the r342 fixed-point leg at the final
tree → the verifier clean at 251 → the FULL gate RC 0.

## The verdict

**LIVE-UNBOUNDED = 0, proven per row.** Every MANUAL row the r351
census left to inspection is now dispositioned by mechanical rule:
32 banked (immutable, digest-held), 1 upstream (the never-edited
boundary), 421 dead one-shot (the r348 boundary, with the 37-file
would-be-unbounded converse enumerated), and 24 live rows every one
of which carries its own measured bound — a guard join, a tool
banner, a single-line value, or a marker pattern whose match volume
is the marker's own emission count. The r351 eyeball is closed by
measurement; its conclusion stands, now with the row population
corrected and every row traced to its bytes. With r352 the r350
class is closed at full mechanical depth: every consumer row in the
tracked shell universe is classified, and the residue class is
dispositioned per row rather than trusted.
