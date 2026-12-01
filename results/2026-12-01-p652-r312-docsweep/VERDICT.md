# P6.52 r312 — deep README/docs best-practices + old-era sweep + docs/reports validity

- Date: 2026-12-01
- Image of record: `vllm-arc:v0.30.0-b70-cert32` (`rel/v0.30.0-b70-cert32`)
- Tree: `d0d9c3f7` (main, clean at sweep start)
- Owner ask (2026-12-01): (1) deep analysis of GitHub README/docs best
  practices and bring this fork in line; (2) deep sweep of ALL documents
  for old non-current or old-era information and values — remove or
  update ("no need to compare current certificate image to older era
  images and etc."); (3) all building tutorials and config information
  latest and in line with best practices; (4) deep sweep of all
  `docs/reports/` contents — data real, valid, nothing missing.

## Method

Census: every `certNN` mention across the living docs grepped and read
in context (README 8, CONFIGURATION 6, MIGRATION 5, PERFORMANCE 10,
STATUS 7, TESTING 2, PATCHES 47, envs 3, MX-RESEARCH 12) plus a
forward-looking-stale-phrase class sweep (`until the cert`, `blocks the
cert`, `no certNN from`, `stays until`, `will ship`, `pre-certNN` — the
r309 prescription class), line-wrap-aware. Classification law: a mention
is a FIX when it states a stale current-claim (a current pointer or
posture fact superseded by a later cert); it is LOAD-BEARING PROVENANCE
when it records where/when a shipped fact was measured or fixed (the
config-parity law: the era IS the artifact pointer) — verified current
by reading the context, then kept byte-stable. Append-only archives
(CHANGELOG, `docs/release_notes.md`, `docs/history/*`) are byte-untouched.

## Fixes — 8 doc edits (stale current-claims)

| Site | Stale value | Fix |
|---|---|---|
| `README.md:5` | release badge `rel%2Fv0.30.0--b70--cert31` — the URL-encoded byte form escaped every r305 anchor through the whole cert32 cut | `cert32` |
| `README.md:42` | "the auto-off stays until the cert29 image ships the fixed adapter" — cert29 shipped 2026-11-24 with the P-H2 packed-row interop fix | the current certified posture (canonical `CONFIGURATION-arc.md:13` / `MIGRATION-arc.md:20` language): MX lanes are certified LMCache-free, the combination is structurally refused by the engine (`ARC_LMC_MX_REFUSED`), ctrl keeps LMC-on |
| README Documentation index | `docs/MX-RESEARCH-arc.md` missing from the doc map (linked only from the capabilities bullet) | index line added — the map is now complete |
| `docs/CONFIGURATION-arc.md:15` | "build34 for cert29–cert31" — cert32 inherits build34 verbatim (zero wheel bytes changed) | `cert29–cert32` |
| `docs/CONFIGURATION-arc.md:18` | "superseded by cert31" — the supersession boundary was one cert stale with no gate owning it | `superseded by cert32` (+ sentence reflowed so the phrase is contiguous on one line for the new anchor — the r310 byte-form law) |
| `docs/MX-RESEARCH-arc.md:16` | "Currency: cert31" — reads as a current pointer, was one cert stale | "Currency: cert32" + the zero-wheel-byte-inheritance note (the build34 wheel lineage inherited verbatim from cert31) |
| `docs/MX-RESEARCH-arc.md:105` | "no cert32 from the phase-4/5 arc" — pre-cert32 framing | completed framing: neither phase produced a certified image (both arcs closed measured-negative); cert32 later came from P6.49, the fp8-KV continuation override |
| `docs/MX-RESEARCH-arc.md:124-126` | "nothing here blocks the cert29 cut — every blocking issue is closed … the improvement phase is complete" — pre-cert29 scheduling note (the r309 prescription class; the phrase spans a line wrap, which a line-based class sweep must catch) | past tense: blocked / was closed / completed |

## Classified keep — load-bearing provenance, verified current

- README: `:12/:13/:342` cert32 headlines; `:76` pin-inventory pointer
  (cert32 inherits the wheel set verbatim — the cert31 CHANGELOG entry
  introduced it); `:122` TurboQuant root-cause narrative (cert7/cert8
  entries); `:163-215` the quickstart build→boot→serve→health tutorial
  (cert32 tag, cert32 image, the two-file-delta explanation — current
  builder guidance); dependencies pin table; performance tables.
- `docs/envs.md`: `:5` cert32 chain currency; `:87` cert23 kill-switch
  record; `:111/:123/:137` per-knob provenance (`ARC_FP8_CONT`
  cert32-shipped).
- `docs/CONFIGURATION-arc.md`: `:13` image row, `:14` manifest stamp,
  `:49/:546/:753` cert32 boot lines, `:615-626` the cert32 opt-in
  override, `:938-944` wheel-lineage fix record.
- `docs/PERFORMANCE-arc.md`: `:37` cert32 engine row; `:99-142` the
  current record; `:170` cert28 battery provenance.
- `docs/STATUS-arc.md`: `:11/:16/:25-56/:135-143` cert32-current +
  lineage; `:86` the cert6-era T1 flag precedent (a measured record
  fact, not a currency claim).
- `docs/PATCHES-arc.md` per-patch "baked since certNN" (the census by
  design); `docs/MIGRATION-arc.md` cert32 identity + migration note
  (current guidance: existing cert28–cert31 deployments need only
  re-pull); `docs/TESTING-arc.md` bank pointers; MX-RESEARCH
  disposition rows (measured-era records).
- `CHANGELOG.md`, `docs/release_notes.md`, `docs/history/*` —
  append-only archives, byte-untouched.

## Best-practices verdict (README)

The README already carries the full best-practice structure: title +
tagline + badges; certified-release headline; capability matrix with
file pointers; pinned dependency table; measured performance tables
with provenance links; annotated quick start (build → boot → serve →
health, cert32-current); optional postures; documentation map
(now complete at 12 entries); contributing; repository model;
upstream + license. Structural gaps found: one (the doc map missed
MX-RESEARCH) — fixed. The one stale byte (the badge) is fixed and now
gated. Build tutorials verified cert32-current in substance: the
quickstart build flow (git archive of the tagged commit →
`tools/build_image.sh` → `IMAGE_MANIFEST` fork_sha verify), the boot
and serve blocks (the 25-var chain, posture laws), and the optional
postures match `CONFIGURATION-arc.md` Step 1/Step 2.

## docs/reports/ validity sweep — all three instruments GREEN

1. **r293 truth instrument** (`r293_reports_sweep.txt`):
   `python tools/ar/r293_truthcheck.py` → `R293_TRUTHCHECK_OK: 11
   reports, every traced value re-derives from the banked artifacts`
   (0 FAILs) — every headline number is REAL and VALID, independently
   of the generator.
2. **Regen oracle** (`oracle_and_controls.txt`): flag-on regen with
   `P139_R287=1 P139_CERT32=1` (docs_out at argv[3] per the argv law)
   → 213/213 files both sides (counts verified equal first — the
   vacuity law), `diff -r docs/reports <OUT>` exit 0 with no output,
   md5 `3b41731dfa4aa3d50c275ab131d6cb20` on the flagship qwen
   kv-cache-dtype report both sides. The shipped corpus is
   byte-identical to what the seven banks derive: NOTHING MISSING
   (no regen-only file), nothing stale (no byte differs), no orphan
   (no tree-only file).
3. **Citation existence** (`reports_cites_existence.txt`): every
   `results/…` path cited anywhere in `docs/reports/**` exists
   in-tree — 9 unique banks (the 7 derivation banks + the r299 and
   r301 evidence cites), `MISSING_COUNT=0`; the backtick and raw-path
   greps produce identical sets.

## New currency anchors (r312) — the drift class stays at zero ungated members

`tools/check_currency.sh` gains three anchors, each owning a
current-pointer this sweep caught one cert stale with no gate on it:

- README release badge, URL-encoded form (`badge=${latest//-/--}`;
  `badge=${badge//\//%2F}` — the byte form that escaped every r305
  anchor);
- MX-RESEARCH `Currency: certNN (` line;
- CONFIGURATION superseded-images boundary (`superseded by certNN and
  must never`).

All three are byte-delimited against cert-number prefix collisions
(`cert32` is never a substring of `cert320` followed by its next char).

Negative controls, both directions, recorded in
`oracle_and_controls.txt`: baseline clean (RC=0); badge tamper →
cert31 = HIT + RC=1, restored; MX-currency tamper = HIT + RC=1,
restored; supersession tamper = HIT + RC=1, restored; cut direction
(temporary LOCAL-ONLY tag `rel/v0.30.0-b70-cert99`, never pushed,
deleted after) = RC=1 with 15 HITs — every existing anchor AND all
three new anchors fire together, exactly the cert33-cut behavior
(the docs PR must repoint all before the tag lands); final clean
(RC=0).

## VERDICT

**GREEN.** Every stale current-claim in the living docs is fixed;
the load-bearing provenance is verified and kept byte-stable; the
build/config tutorials are cert32-current and match the canonical
run docs; the `docs/reports/` corpus is proven real, valid, and
complete by three independent instruments; and the three newly
gated current-pointers leave the drift class at zero ungated
members.
