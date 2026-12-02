# r319 — pass 3 of the owner's three-pass total-document re-sweep: the form/best-practice review + the final three-pass completion ledger

**Phase**: P6.52 · **Date**: 2026-12-02 · **Image**: cert32 (docs-only increment —
`rel/v0.30.0-b70-cert32`, fork_sha `39302ee15879b9b2a3c9ab860a22277f82cb751f`)

## VERDICT: GREEN — the three-pass directive ("EVERY DOCUMENTS AND
DOCUMENTS CONTENTS HAS TO BE RESWEEPED AT LEAST THREE TIMES SO ALL ARE
SUPERIOR!") is COMPLETE: all 29 fork docs swept by all three passes, one
form defect found and fixed at 12 sites, every other censused dimension
green, and the per-doc completion ledger banked.

## The pass-3 form/best-practice instruments (all banked here)

- **`form_census.txt`** — the mechanical form census across the 29 fork
  docs: trailing whitespace (0), tabs (0), 3+ blank runs (0), missing final
  newlines (0), doubled words (2 hits = the banked `'Paris our our'`
  corruption-quote bytes CHANGELOG cites from the longprobe evidence —
  legitimate quotes, byte-kept), common typos (0), mid-prose double spaces
  (0 prose; the 108 raw hits are bash-fence-interior command alignment —
  legitimate bytes), bare URLs (3 = `curl http://127.0.0.1:8000/health`
  health-probe commands inside bash code fences — commands, not markdown
  links), "here" link text (0).
- **Convention censuses**: the em-dash ` — ` prose separator is the corpus
  convention (2155 sites; the `--`/`-` hits in generated reports are
  `| - | - |` empty-slot table cells and negative-number signs —
  generator-owned table bytes); `tok/s` is the dominant throughput unit
  (711 sites); `cert32` lowercase is uniform (110/111 — the one
  `CERT32` is the `P139_CERT32` generator-gate token, a legitimate
  identifier); `tokens/s` appears only as the long-form metric definition
  in TESTING-arc's suite specs and in append-only archive rows.
- **Navigation completeness**: every fork doc is reachable from the README
  `## Documentation` map, each with a descriptive one-line annotation —
  the r312 doc map re-verified current.
- **Holds re-proven at HEAD**: `r293_truthcheck.txt` (11 reports, 132
  traced values, 0 FAIL — re-run fresh after the pass-3 edits) and
  `threepass_holds.txt` (the r318 reverify instrument re-run at HEAD:
  **12/12** pass-1 fixes still hold against their artifacts).

## The one form defect — the `t/s` → `tok/s` unit drift (12 sites, fixed)

The hand docs (CONFIGURATION, PERFORMANCE) carried the shorthand `t/s` for
token throughput at 12 sites while: (a) the corpus's dominant form is
`tok/s` (711 sites), (b) the generator-owned reports use `tok/s`
exclusively (the two doc families disagreed on the same physical unit),
(c) vLLM's own canonical unit is `tok/s` for both faces (`vllm bench
serve` prints "Input/Output token throughput (tok/s)" — the harness banks
our report corpus derives from), and (d) two of the 12 sites used `t/s`
for DECODE-context rates (`decode t/s −39 %` CONFIGURATION:175;
`182/52 t/s` draft/verify PERFORMANCE:623), violating the hand docs' own
implicit prefill-only use of the shorthand. Fixed at all 12:
CONFIGURATION:175/:481/:639; PERFORMANCE:489–492 (the U-bar prefill
table), :623, :768, :938 (the close-out matrix column header), :975,
:981. The one remaining `t/s` in the corpus is PERFORMANCE_HISTORY:147 —
a banked-era archive row, byte-kept per the append-only law. No
check_currency anchor carries the unit form (verified before the edits);
numbers were not touched, only the unit label; r293 re-run green after.

## Honest classifications (no change made — each verified, each recorded)

- **`2x` vs `dual Intel Arc Pro B70`**: the generated-reports family
  uniformly says `2x` (every report H1, the Accelerators rows, the
  prose, the bank-stamp comment lines) while the hand-doc family
  uniformly says `dual` — two internally-consistent families, not a
  drift inside either; the bank-stamp lines (`# image ... ; TP2 on 2x
  Arc Pro B70`) are bank-provenance bytes. No churn.
- **Title-order variance** (`<Topic> — vllm-arc` in 5 docs vs
  `vllm-arc — <topic>` in 3): clear, professional, zero H1-anchor
  cross-links exist anywhere in the corpus (censused). No churn.
- **The r318 cross-doc matrix is a derivation-of-record instrument**: a
  fresh re-run at r319 was made and NOT banked — its doc-side
  expectations are the frozen pre-repair snapshot (298/269), so its FAIL
  count can only grow by re-timing (28 = the 25 classified r318 FAILs +
  3 C3 sequence artifacts from the r319 bank dir existing). The live
  cross-doc truth at HEAD is proven by the live gates: check_currency
  (derives both evidence counts from the tree, anchors both claim
  sites + the phase ledger + both archive anchors, all green),
  validate_docs (0/0 across 29 docs), r293 (132 ok), and the 12/12
  reverify.

## The final three-pass completion ledger

`threepass_ledger.txt` — the 29-doc × 3-pass matrix with per-pass
verdicts (FIXED/CLEAN/APPENDED), the per-pass defect totals
(12 → 5 → 1 — diminishing yields, the directive working), and the
holding-instrument statement: r293 + reverify + census + the standing
gates re-prove the whole corpus at every future HEAD.

## Gates

- `tools/leak_sweep.sh` (full pattern set): clean at bank time and
  re-run after staging. This bank carries no paths beyond repo-relative
  forms (the r315/r318 identity-scrub precedent held — no local-absolute
  paths in any banked file).
- `tools/check_currency.sh`: clean (`rel/v0.30.0-b70-cert32`) — with the
  re-derived evidence counts.
- `tools/validate_docs.py`: 0 errors / 0 advisories across 29 fork docs.
- Evidence totals at bank close: **300 evidence dirs / 271 VERDICTs of
  record**; both counted claim sites re-told in this same change
  (`README.md`, `docs/TESTING-arc.md`).

## Files

- Changed (4 tracked): `README.md` (evidence-count re-tell),
  `docs/CONFIGURATION-arc.md` (3 unit sites), `docs/PERFORMANCE-arc.md`
  (9 unit sites), `docs/TESTING-arc.md` (evidence-count re-tell),
  `docs/history/STATUS_HISTORY.md` (P6.52 row extended for r319).
- Bank: `VERDICT.md`, `form_census.txt`, `r293_truthcheck.txt`,
  `threepass_holds.txt`, `threepass_ledger.txt`, `changed_files.txt`,
  `SHA256SUMS`.

The three-pass directive is closed at this bank; the standing gates
(check_currency's live anchors, validate_docs, r293, the census) now hold
the corpus against every future drift class this sweep found.
