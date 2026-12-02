# r332 — the PATCHES era-residue sweep: the r328 restatement's
Layer-2/3/4 survivors, fixed + gated by three derivable laws

**Phase**: P6.52 · **Date**: 2026-12-02 · **Image**: cert32 (docs-only
increment — `rel/v0.30.0-b70-cert32`, fork_sha
`39302ee15879b9b2a3c9ab860a22277f82cb751f`)

## VERDICT: GREEN — the r328 PATCHES claim re-proven on its own record
a second time: the restatement stopped at the fp8_cont entry, leaving
six origin-cert stamps, five heading origin-cert parens, and three
prose origin-cert mentions in the tq / Layer-3 / oneCCL entries while
the landed record claimed "per-file Cert stamps now state the current
certified release". All fixed with the r328-established forms, and the
stamp/heading/prose laws are now DERIVABLE checks — immune to future
forms no byte-ban list can enumerate.

## The find (the full-token-net census, one tick after r331)

The r331 census pattern was `cert3[01] | cert2[0-9] | cert5 | cert6 |
-era | pre-cert | post-cert` — a curated net. The net itself had a
blind spot: **cert3–cert19 were never swept**. A full-token-net
census (every certNN 1–31, older buildNN, and the bare era-words
older/previous/prior/versus/vs/legacy/superseded/incumbent) across the
twelve main docs found 190 hits, and classification from the SHOWN
match token exposed 15 origin-cert hits (14 sites) in
`docs/PATCHES-arc.md` — every one a token the r331 net could not see:

1. `tq_spec_fix.py` heading `(cert8)` + stamp `**Cert**: **cert8**`
2. `tq_mq_aos.py` stamp `cert8 (opt-in lane)`
3. `lmc_kvfmt_detector.py` body `cert17 hardening`
4. `patch_arc_xpu_attn_launcher.py` heading `(cert12)` + stamp `cert12+`
5. `patch_arc_xpu_warmup_gate.py` heading `(cert13/cert16)` + stamp
   `cert16+` (the heading carried two tokens)
6. `patch_arc_xpu_fa2_route.py` heading `(cert18)` + stamp `**cert18**`
7. `patch_arc_xpu_fa2_slide_route.py` heading `(cert19)` + stamp
   `**cert19**` + body `asserts cert18 v3 bytes`
8. the oneCCL entry `the cert10 quantized-AR layer`

The r328 diff restated every Layer-1/quant/MX/fp8_cont entry and
stopped there — Layers 3–4 and the tq entries were never reached. The
r328 subject's claim "per-file Cert stamps now state the current
certified release" was therefore over-claimed at six stamps + five
headings, the same class r331 caught behind the census display
truncation, this time hiding behind the census NET rather than the
census DISPLAY: a curated token net repeats the display-truncation
trap one level up.

## The fix (14 sites, the r328-established forms)

- Stamps → `- **Cert**: **cert32** — in the current certified release`
  (the `(in every image since introduction)` paren on the two entries
  whose prior stamps claimed `+`, matching r328's per-entry forms).
- Headings → origin-cert parens dropped (the r328 heading form).
- Prose → `cert17 hardening` → `the small-block hardening`;
  `asserts cert18 v3 bytes` → `asserts the fa2_route patch's v3
  bytes`; `the cert10 quantized-AR layer` → `the quantized-AR layer`.

**The lossless law, verified before every drop**: the CHANGELOG holds
every dropped fact — cert12 (launcher table + warmup gate) / cert16
(warm-gate v4 cache-key fix) / cert17 (KVGATE hardening: KV-format
detector BS floor 16 + the fail-loud gate) in the cert17 entry;
cert8 (P6.19 tq_spec_fix default-ON), cert10 (quantized-AR layer),
cert18/cert19 (the FA2 routes) in their own entries. The fa2_route
evidence line keeps its `results/` bank paths; nothing lost.

## The gate (check_currency r332 block): three derivable laws

Byte bans cannot enumerate future forms (a new `cert25` stamp would
slip past any list of yesterday's forms), so the r332 block derives
from the doc itself:

- **(a) the stamp law**: every `- **Cert**:` line in PATCHES states
  `**cert32**` or is the `—` probe/tooling form; an empty stamp
  derivation fails LOUD (the r314 vacuity family).
- **(b) the heading law**: no PATCHES heading carries an origin-cert
  paren — `(cert32)` and the r328 prose paren are the allowed forms.
- **(c) the prose law**: every other certNN token (NN ≠ 32) in PATCHES
  must sit on a legitimate residue-class line — a `results/` bank
  path, a CHANGELOG provenance pointer, or a `*_certNN.sh` tool name.

## Controls (`controls.txt`, machine-captured)

Three reintroduction controls, every tamper byte-verified before its
gate run, every restore byte-identical to the pre-tamper tree:
C1 an origin-cert stamp (`**cert18**`) reintroduced on the fa2_route
entry → laws (a) and (c) both fire, RC 1; C2 the heading paren
`(cert19)` reintroduced → laws (b) and (c) both fire, RC 1; C3 the
`cert17 hardening` prose reintroduced → law (c) fires alone, RC 1.
All three laws proven non-vacuous; clean RC 0 re-proven at the final
tree. (The r310 count-anchor HITs in the banking PR's gate runs are
the mid-increment state — bank dir before VERDICT + counts — re-told
in this same PR.)

## The census (`census.txt`, match-token display)

After-state: 175 hits across the twelve main docs, every one
classified from its shown match token — vs (95, lane/config
measurement comparisons), certNN (37, bank paths + tool names +
CHANGELOG pointers + the gated lineage + the CONFIGURATION 365/367
evidence-provenance gate cite), incumbent (18, the fp8-lane term +
the W14 stack in MIGRATION), prior (9), superseded (7), legacy (3,
code-path/alias names), older (3, data-provenance notes), buildNN
(2, wheels.pins.md5 tag-rebuild provenance), post-cert (1, the
current arc's name). ZERO era-framing members remain.

## Gates + instruments at the final tree

- `tools/check_currency.sh`: clean RC 0 (the r332 block green first
  pass; the r329 span gate and r331 ban block green through all
  control tampers).
- `tools/validate_docs.py`: 0 errors / 0 advisories.
- `tools/leak_sweep.sh`: clean at bank time and re-run after staging.
- Instruments (`instruments_at_head.txt`): R293_TRUTHCHECK_OK 11
  reports / R318_FIXREVERIFY_OK 12/12 / census TOTAL_KINDS=3, hit
  kinds unchanged.
- Evidence totals at bank close: **313 evidence dirs / 284 VERDICTs
  of record**; both counted claim sites re-told in this same change
  (`README.md`, `docs/TESTING-arc.md`).

## Files

- Changed (8): `docs/PATCHES-arc.md` (14 sites),
  `tools/check_currency.sh` (the r332 block), the record re-tells
  (`CHANGELOG.md`, `docs/history/STATUS_HISTORY.md`,
  `docs/history/TESTING_HISTORY.md`,
  `docs/history/MIGRATION_HISTORY.md`), and the counts pair
  (`README.md`, `docs/TESTING-arc.md`).
- Bank: `VERDICT.md`, `controls.txt`, `census.txt`,
  `instruments_at_head.txt`, `changed_files.txt`, `SHA256SUMS`.
