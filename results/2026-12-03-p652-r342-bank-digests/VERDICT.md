# VERDICT — r342: the bank-digest layer of the deep-truth sweep

**Leg**: r342 (P6.52 docs/gates-quality increment 35)
**Date**: 2026-12-03
**Phase**: (F) THE FINAL DEEP TRUTH-SWEEP — extended to the banks themselves
**Status**: CLOSED — instrument standing, law wired, all 11 controls green

## 1. The gap

The deep-truth sweep names the evidence chain as "results/ banks + SHA256SUMS +
rig artifacts". A `grep SHA256SUMS` across every standing gate and instrument —
`tools/check_currency.sh`, `tools/validate_docs.py`, `tools/ar/r293_truthcheck.py`,
`tools/leak_sweep.sh` — returns ZERO coverage (grep rc=1): no standing tool
verified a single banked digest. The layer was prose-deep and byte-shallow:
at discovery the corpus held 224 SUMS files whose 8,044 digest lines included
156 lines whose listed digest no longer equaled the tree bytes and 22 lines
unresolvable to any file — every one of them silent to every push gate, and
118 of the 293 VERDICT-bearing banks carried no SHA256SUMS at all.

## 2. The discovery census (machine-captured, `census_discovery.txt`)

- **224 SUMS files / 8,044 lines verified OK / 156 digest mismatches /
  22 unresolvable lines.**
- **Coverage**: 175 VERDICT banks with SUMS; 118 without = 102 pre-convention
  (lawful: the 2026-11-11 law-10 banking convention post-dates them) + **16
  post-convention gaps** (2026-11-12 decode-perf-research through 2026-11-29
  r285-code-audit — the convention violated 16 times with nothing standing
  to catch it).
- **All 156 mismatches classified by git-history walk** (every line hashed
  against every historical blob, first-commit equality, in-file redaction
  markers):
  - **133 BORN-REDACTED (tracked)** + **10 BORN-REDACTED (untracked)** = 143:
    the SUMS was cut on the rig, then the lawful host-address redaction pass
    (the one sanctioned bank-byte exception, law 8) ran before landing —
    proven per line by zero byte drift since the first commit + the in-file
    REDACTED marker + the 65-note `results/REDACTION-*.md` series. The 10
    untracked ones were additionally missed force-adds (below).
  - **5 EDITED-POST-SUMS**: all amended by ONE commit (1090ce0e, PR #113,
    whose message documents the "professional language sweep across ~95
    banked documents") — the 5 broken digests are that amendment's collateral.
  - **3 SUPERSEDED-BY-RERUN**: the r140c re-run overwrote the r140 gemma
    c131072 faces after that bank's SUMS was cut (the bank ships both eras'
    run logs).
  - **2 PRE-FINAL-VERDICT-CUT**: r212b and r304 (whose own title is
    "amended-verdict replay") edited their final VERDICT bytes after the
    bank's SUMS was cut.
  - **3 SELF-LISTING-PRE-APPEND**: a SUMS listing its own pre-append digest
    (t1A26, r229, r234/bank) — structurally self-breaking when a SUMS is
    edited after cutting.
- **The 22 unresolvable lines**: 5 RIG-HOMED absolutes (p147/p242/p243x2/p244
  `/root/build/...` — the lawful digest-only class per the 100 MB law:
  digest banked, artifact rig-homed) + 6 p135_prof profiling dumps never
  shipped (excerpts only) + 5 vstride `serve_full.log` (excerpts shipped,
  full logs rig-side) + 1 cert27 `./SHA256SUMS.new` stale cut-time temp +
  5 parent-dir cross-refs (legA6→legA5, legA8→legA7) that the tool's anchor
  set resolves and verifies — the discovery script's narrower anchor set
  counted them missing; the standing instrument resolves all 5.

## 3. The tree fixes (all disclosed as the sanctioned restoration class)

1. **16 standard-form SHA256SUMS cut** for the post-convention gap banks
   (668 digest lines; all 16 verify first-run). Cut per the r339-r341
   convention: `<hex> *<rel>`, bank-dir-relative, recursive, sorted,
   excluding the SUMS itself, `newline="\n"`. Additive metadata only — no
   banked byte modified.
2. **96 evidence files force-added** (`forceadded_96.txt`): restoring
   intended tracked state — every one is already listed in a bank's SUMS.
   Split: **10 born-redacted missed force-adds** (`forceadd_untracked10.txt`
   — the UNTRACKED mismatch class, all serve.logs, all with in-file REDACTED
   markers) + **86 listed-and-verifying untracked files** (their digests
   matched their bytes at force-add time — post-redaction cuts and
   non-address artifacts; 35 redaction-marked + 51 unmarked; largest
   568 KB, none near the 100 MB law). The 361 other ignored files under
   results/ are NOT SUMS-listed and were deliberately untouched.
3. **The law-8 redaction pass at add time** (the leak_sweep bank-time run —
   law 10's gate trio — caught the class BEFORE anything landed): 20 of the
   51 unmarked files (the cert24-gate `raw/cert24/*` serve logs + the
   r212a-dispatch `ctl/*` serve logs and snapshots) still carried REAL host
   addresses, 724 scan hits — the original landings' redaction passes had
   only ever run on files being added, and these were the never-added
   stragglers. All 20 took the byte-exact r281/r287 pass (python bytes,
   digit-form regex, newline counts asserted, zero-survivor post-asserts):
   rig → `10.20.3.REDACTED` (125 hits), client → `10.100.8.REDACTED`
   (112 hits); loopback/any-bind untouched. **Every file's pre-redaction
   sha256 equals its banked listed digest (verified 20/20)** — so the
   banks' SUMS lines are untouched and stand as the permanent
   pre-redaction record; the post-redaction digests are pinned in the
   instrument (the 20 lines join the BORN-REDACTED class, pins 157–176)
   and the per-file divergence table is banked as `redaction_20.txt`,
   with `results/REDACTION-2026-12-03-r342.md` as the series note.
   Post-pass leak_sweep: clean (tracked + untracked + staged).
4. **Zero banked bytes modified**: no listed digest was edited to make
   anything verify — the 20 redactions are the law-8 sanctioned
   bank-byte exception (the pass every redacted banked log in the corpus
   already carries), recorded as BORN-REDACTED pins, not as silent
   re-cuts. Banks are immutable; the exceptions are held by the
   classification pins below, and the original listed digests remain in
   git history.

## 4. The standing instrument — `tools/ar/r342_bank_digests.py`

Gate mode (default) enforces five rules:

1. Every listed line resolves under the lawful anchor set — **first
   EXISTING candidate wins, never scanning past one** (the r234
   self-listing enumerator lesson made structural) — and digests to its
   listed value, OR carries a frozen expected-mismatch pin whose digest
   equals the CURRENT bytes (any further drift of an excepted file fails
   loudly as a STALE pin).
2. Every unresolved line carries a frozen expected-missing pin (classified
   rig-homed / never-shipped / stale-temp).
3. Every VERDICT-bearing bank dated >= 2026-11-11 holds a SHA256SUMS (the
   16-gap class can never silently recur).
4. The pre-convention VERDICT banks are exactly the pinned 102, set-equality
   in both directions.
5. **The manifest layer** (the discovery within the discovery): every SUMS
   file's OWN bytes carry a frozen digest pin — a dropped, added, or edited
   LISTED line is drift even when every surviving line still verifies — no
   unpinned SUMS file exists (a new bank's manifest joins the registry by a
   conscious re-freeze), and a manifest frozen as recursively complete
   still covers every file under its bank (completeness derived
   mechanically at freeze time: walked files ⊆ listed resolutions, never
   hand-asserted).

Frozen blocks: **176 mismatch pins** (sums_dir | listed rel | current digest |
class; the 156 discovery pins + the 20 law-8 redaction pins added at add
time), **17 missing pins** (classified), **241 manifest pins** (153
mechanically complete), **102 pre-convention banks**. The anchor set covers
the corpus's five cut forms: bank-dir relative; parent-of-bank (sub-banks
cut from their parent); repo-root for both results/-prefixed and
bank-name-prefixed lines; bank-dir basename; bank-dir `logs/`; absolutes
never (rig-homed class).

`--census` reports the full state; `--freeze` re-emits the blocks for a
conscious re-freeze only. The gate is wired into `tools/check_currency.sh`
as the r342 law: every push re-derives the whole bank-digest state (~15 s
over the 753 MB corpus).

`pyproject.toml` gains a scoped per-file E501 ignore for the tool (the r278
SIM108 precedent): the frozen blocks carry sha256 digests (64 hex) plus
provenance paths per pin — data lines that structurally exceed 120 columns;
no code line in the file does (verified: all E501 hits live inside the
frozen string blocks).

## 5. The controls — 11 negative controls, rev-2 green (`controls.txt`)

Per the r331-r341 convention: every tamper verified ON DISK before its tool
run (a failed tamper marks MISS and skips the run), FULL tool output
captured per control, every restore sha-verified byte-identical,
clean-state re-proof of the tool AND check_currency RC 0 at the end,
transcript ends R342_CONTROLS_OK.

| # | Tamper | Proves |
|---|--------|--------|
| C1 | byte-tamper a BORN-REDACTED-pinned serve.log | frozen pin STALE fires (isolated; no NEW MISMATCH) — pins hold CURRENT bytes |
| C2 | byte-tamper the r341 bank's VERDICT.md | NEW DIGEST MISMATCH fires naming bank + rel; the check_currency r342 law co-fires at push time |
| C3 | flip a LISTED digest in a new-cut SUMS | NEW DIGEST MISMATCH + MANIFEST DRIFTED — listed-value drift, file bytes untouched (the C2 mirror side) |
| C4 | delete a new bank's SUMS | coverage fail (bare bank name) + pinned-SUMS-vanished co-fire |
| C5 | drop the self-listing line from r234/bank's SUMS | MANIFEST DRIFTED isolated — completeness NOT tripped (walked excludes the SUMS itself), no NEW MISMATCH; currency co-fires |
| C6 | create an unlisted file under a COMPLETE manifest | completeness fires naming the file; manifest pin untouched (isolated) |
| C7 | create a new bank with a well-formed SUMS | "unpinned SUMS file" fires; no false coverage/unparsable fires |
| C8 | flip the legA5_wrap.log listed digest in legA6's SUMS | the parent anchor RESOLVES (NEW DIGEST MISMATCH naming the file — a failed anchor would print LISTED FILE GONE) — the anchor-set discrimination |
| C9 | append a garbage line to a new-cut SUMS | unparsable-line fail + manifest drift co-fire |
| C10 | delete a pre-convention bank's VERDICT.md | "pinned pre-convention bank vanished" fires (isolated; p0 has no SUMS) |
| C11 | append a bogus unresolvable line | LISTED FILE GONE fires naming it; manifest drift co-fires |

**Battery state, disclosed**: the 11 controls ran at the pre-redaction
tree — their clean lines quote the 156-exception state, none of the 20
redacted files is a control target (every tamper was sha-restored
before the redaction pass ran), and the pass adds pins byte-additively
to the same BORN-REDACTED class the C1 control proves (pin-staleness
is class-agnostic). The post-pass final-tree re-proofs are §6. The
redaction sequence itself produced a SECOND live completeness firing
on non-control state: adding `redaction_20.txt` to this bank made it
an unlisted file under the bank's own complete manifest — the census
derived completeness flag flipped 1 → 0 at the next freeze, and until
the bank's SUMS was re-cut the gate's "stopped covering its bank"
rule stood armed on the r342 bank itself (the same rule the rev-1 C5
scaffolding incident proved).

**Bank finalization incidents (caught at the final-tree verification,
before any landing)**: `forceadded_96.txt` shipped with a stray 97th
line (the tool's own path listed among the evidence files — the staged
set is exactly the 96; the line removed), and
`forceadd_untracked10.txt` was cut EMPTY (its digest in the bank SUMS
was the empty-string sha) — its contents re-derived mechanically from
the original 156-pin block (the 96 staged files whose current digest
is an old-block pin: exactly 10, all serve.logs, all BORN-REDACTED)
and written; both re-verified against the staged set.

**rev-1 incidents (recorded honestly, `controls_rev1_incident.txt`; the
instrument was right both times):**

- **C4 (capture defect)**: the expected string carried a bogus `results/`
  prefix — the gate prints the bare top-level bank name in the coverage
  fail. The instrument fired both classes correctly (the co-fire signature
  matched); only the expectation was wrong.
- **C5 (scaffolding caught live)**: the rev-1 controls script copied backups
  BESIDE their targets; under the complete-manifest r234 top bank the
  `.r342c7bak` file was itself an unlisted new file — the instrument
  correctly fired the C6 completeness class on my own scaffolding, and the
  C5 `forbid` then saw that line and marked the control BAD. Fixed by moving
  backups outside the gated tree. This is the completeness rule PROVEN
  against a real unlisted file that was not its own control's tamper.

**Tool-development incidents (all pre-green, caught by the instrument's own
guards or first runs):**

- The anchor double-prefix defect: the first `_anchors` built
  `results/ + rp` for rels already starting with `results/` — 9 r212z/
  r212aa/r212ab offline-JSON lines went falsely missing. Caught by the
  freeze's unclassified-missing refusal (it exits naming the first
  unclassified line) plus the reconciliation arithmetic against the
  discovery classifier (8044 + 668 + 5 legA resolutions = 8717 exact).
- The CRLF freeze output: `print()` on this console emits `\r\n`; injected
  raw it would have put `\r` inside pin keys so no pin could ever match.
  LF-normalized before injecting.
- `_load_frozen` crashed on the single-field PRE_CONVENTION block
  (unconditional `parts[1]` index) — caught by the first gate run.
- The pin-digest field-index bug: gate compared the CLASS string (`[1]`)
  against the digest — first run fired pin-STALE on all 156 lines. Fixed to
  `[0]`; the discriminating C1 control now proves the compare works.
- The block-injection mislabel: one Edit landed the FROZEN_SUMS placeholder
  before the mismatch block, relabeling it PRE_CONVENTION — caught by
  reading the file after the edit, repaired before any run.

**Unexercised-but-faithful branch, disclosed**: the "pre-convention set
grew" fail cannot fire — a bank dated before 2026-11-11 cannot be born
(banks are immutable); the exercisable direction (vanished) is C10-proven.
Every other gate branch is exercised by a live control.

## 6. Instruments + gates at the final tree

- `r342 bank-digest verify: clean (241 SUMS files, 8709 lines verified,
  176 classified exceptions, 17 rig-homed/stale lines, 102 pre-convention
  banks pinned, 241 manifests pinned / 153 complete)` — the final-state
  line (arithmetic: the pre-redaction state held 8728 verified / 156
  classified; the pass moved the 20 lines to classified exceptions and
  the bank's re-cut SUMS added one new verified line — redaction_20.txt
  itself now listed: 8728 − 20 + 1 = 8709, 156 + 20 = 176, total listed
  lines 8901 on both sides).
  **The bootstrap re-freeze**: this bank's own SHA256SUMS is
  a NEW manifest, so the gate's no-unpinned-SUMS rule fires on it by design
  until the conscious re-freeze joins it as the 241st pin (recursive-complete,
  like the 16 new cuts) — the registry's own growth path exercised live in
  the increment that creates it. **Freeze determinism proven across all
  three freezes** (the census freeze, the bootstrap, the redaction
  re-freeze): the missing and pre-convention blocks byte-identical every
  pass; the mismatch block grew by EXACTLY the 20 redaction pins in the
  second re-freeze (verified mechanically: +20 / −0, every added line a
  BORN-REDACTED pin, no old pin lost); the SUMS block changed only in this
  bank's own pin.
- **The redaction-pass firing, recorded**: after the 20-file pass the tool
  fired exactly 20 NEW DIGEST MISMATCH (listed = the pre-redaction
  digests, current = the post-redaction digests of `redaction_20.txt`)
  until the conscious re-freeze pinned them — the gate catching the
  sanctioned exception and demanding its classification, live.
- `check_currency: clean (rel/v0.30.0-b70-cert32)` — with the r342 law wired,
  re-proven at the final tree (the standing trio runs at push time; the
  count-free clean line and the gate RCs are the PR's gate block)
- `validate_docs`: 0 errors / 0 advisories
- `ruff`: clean on the new tool (repo face, scoped E501 ignore)
- `leak_sweep`: the bank-time run CAUGHT the 20 raw-address files (724
  hits — law 10's trio doing its job before anything landed); post-pass
  clean (tracked + untracked + staged), re-run after the final staging
- `r293_truthcheck`: R293_TRUTHCHECK_OK, 16 reports

## 7. Changed files (this increment)

- `tools/ar/r342_bank_digests.py` — NEW: the standing verifier
- `tools/check_currency.sh` — the r342 law
- `pyproject.toml` — the scoped E501 per-file-ignore (justified in place)
- `results/<16 banks>/SHA256SUMS` — NEW additive manifests
- `results/<96 evidence files>` — force-added (intended tracked state);
  20 of them law-8 redacted at add time (the byte-exact pass, their
  listed digests preserved as the pre-redaction record)
- `results/REDACTION-2026-12-03-r342.md` — NEW: the series note for the pass
- `results/2026-12-03-p652-r342-bank-digests/` — this bank

## 8. Evidence-count re-tell

323 evidence dirs / 294 VERDICTs of record (both claim sites re-told in the
same PR: README + docs/TESTING-arc.md; check_currency derives them from the
tree — 323/294 verified).

With r342 the deep-truth sweep holds the evidence chain at EVERY layer:
docs/reports values trace bank-ward through r293 (r336-r341), and the banks
themselves now verify digest-for-digest — every listed line either digests
true or carries a classified, drift-guarded exception; every manifest is
byte-pinned; every post-convention bank is covered.
