# R422 VERDICT — THE p74t R421-FIX CANDIDATE IMAGE BUILT GREEN ON THE SECOND SHIP: EVERY TEXT GATE WAS GREEN AND TWO OF THREE TOOLS DID NOT PARSE — CAUGHT BEFORE THE FIRST ssh

- **Leg**: `r422` — the validation image carrying the r421 wrong-slot-plan
  fix on the p74s base (the improvement-convergence law: the live cell-C
  re-leg must run on the kit that fixes the slot-plan defect the r420 leg
  convicted — the p2-SALAD + 0-of-1536 MTP acceptance over a byte-true
  seam). Built + banked: `vllm-arc:v0.30.0-b70-p74t` = p74s + the **3-FILE**
  overlay of the `fad813da` content commit (the r421 fix, landed as PR
  #408). Image id
  `sha256:654c35512c20aa6ea40e3ee50ef2a3983e0c2dbf37b85cd86b743cfc1f4fe63a`
  (the exported manifest-list digest), created
  `2026-12-12T22:39:27.409052036Z`, 16,264,146,866 bytes, 185 layers (p74s
  182). The build tool's manifest lines (build-log lines 460-467 — written
  INSIDE the RUN step to the image's `/etc/vllm-arc/IMAGE_MANIFEST`; the
  image's docker labels are only the inherited upstream ones):
  `p74t_fork_sha=fad813dae7e9aa82b0123c46dc614f4a6b6a99f3`,
  `p74t_built=2026-12-12T22:38:24Z`, `p74t_built_by=r422`, parent p74s
  (`0646e706`, built by r419), grandparent p74r (`166e69b8`),
  great-grandparent p74q (`5b724a4f`), great-great-grandparent p74p
  (`c95a9744`). `R422_P74T_BUILT 2026-12-12T22:39:28Z`,
  **`R422_DONE 2026-12-12T22:40:34Z`**. WORKING CANDIDATE, not a
  certificate (law 11,
  the WIDENED all-models precondition stands; the champion posture is
  unchanged — the r370-established fp8 main-KV + the r372-established fp8
  idx; this leg booted no engine). All times in this verdict are UTC.
- **The overlay is 3 files**, one of them a file NO earlier generation
  has: the adapter `vllm_v1_adapter.py` (md5 `1c4ae5e9` -> `49f4d10b`,
  5431 -> 5514 lines), the NEW wheel hook `sched_kv_config_handoff.py`
  (md5 `83b4baa1`, 98 lines by `wc -l`) and the platform `platform.py`
  (md5 `c92d5dc2` -> `6dc9ad4b`, 672 -> 677 lines, +1 `_WHEEL_HOOKS`
  entry — 11 entries, the r421 entry LAST). The detector (`56383217`) and
  the shadow (`6c4dd9f4`) are BYTE-IDENTICAL to the p74s bytes — proven by
  the derivation, never assumed — so they leave the overlay for the
  INHERITED set, which is now **8 files** (the r387-proven 6 + the
  detector + the shadow).
- **As-run**: `p74t_r422_build.log` (md5 `e32e79f8fceb133f85fcecb511f48671`,
  184320 bytes, 849 lines), `p74t_r422_ship.log`
  (`afccd52e74a2aeb9a69d4dab56b81ea4`, 22 lines), `p74t_r422_probe.log`
  (`b66afcf1f995cc663d7686d34418fe45`, 9 lines) and the probe's in-image
  `p74probe_r422_assert_final.log` (`99cd3638d621d405576fb1effb09b58f`, 378
  lines) — the three rig-born logs md5-verified against their rig-side
  md5s, the ship log the ship tool's own local stdout; all four born-CLEAN
  (zero rig-address hits, zero CR bytes). All **32** in-image assert markers fired exactly once, **THREE
  times**: in the PRE-BUILD PROBE (the p74s base + the overlay bound
  read-only), INSIDE the docker build (the RUN step, 62.1 s, build-log lines
  47-424) and AGAIN in the post-build re-run on the image's own installed
  bytes (lines 469-846). `build_log_marker_census.txt` derives all three
  censuses from the banked logs (`CENSUS_OK` x3):
  `P74T_BYTES_OK` (3 files installed byte-identical) +
  `P74T_INHERITED_OK` (the 8 inherited kit md5s) + `P74T_KIT_FORM_OK` (410
  forms at expected counts) + `P74T_AST_OK` + the ten ordering chains
  (`P74T_R398_ORDER_OK` .. `P74T_R418_SHADOW_ORDER_OK` + **the NEW
  `P74T_R421_ORDER_OK`** — the hook's own chain, from the future import
  through THE HANDOFF try/setattr, the loud seam and THE INSTALL to the
  wrap announce) + `P74T_PYCOMPILE_OK` + `P74T_ITEMSIZE_OK` (the r393 law
  on this image's torch) + `P74T_REGISTRATION_OK` (4 lazy paths) +
  `P74T_ADAPTER_OK` (qwen4_moe) + `P74T_IMPORT_OK` (the ENGINE path) +
  `P74T_DETECTOR_OK` + the three r418 route proofs (`P74T_PUBLISH_OK`,
  `P74T_SHADOW_OK`, `P74T_HANDSHAKE_OK`) + `P74T_IDXDTYPE_OK` (the r372
  resolver) + **the seven handoff slice gates** (`P74T_HANDOFF_REG_OK`,
  `_LIVEORDER_OK`, `_ROUTE_OK`, `_IDENTITY_OK`, `_WALK_OK`, `_LOUD_OK`,
  `_DENSE_OK` — the r421 handoff proof's own 47-check region embedded
  VERBATIM, slice md5 `74cf3e5b`; its 47 `[handoff] PASS H<n><letter>`
  lines, 36 distinct — the H7 group repeats per assembly case by design —
  and its own `R422_HANDOFFPROOF_OK (markers=7 checks=47 fails=0 cp0=1)`) —
  + `P74T_IMAGE_ASSERTS_OK` last. The kit read DIRECTLY from the image at
  close-out (`p74tctx_r422_installed_kit.md5`): the 5 kit files — adapter
  `49f4d10b`, hook `83b4baa1`, platform `6dc9ad4b`, detector `56383217`,
  shadow `6c4dd9f4`.
- **The bank (56 SUMS members; 58 at close-out, the NEXT addendum)**: VERDICT; `as_run_tools/` 11 — the six
  as-run tools, each byte-identical to the tree at close-out (the
  generator `1a5c927e`, the deriver `f99b85f3`, the ship `d9812fee`, the
  build `14f99350`, the probe `30b20239`, the H 12 self-test `c038614d`),
  plus `attempts/` 5 — the dead first-cut trio and its generator as the
  exact `d32e3b39` blobs (ship `f03830c6`, build `1ccae4f9`, probe
  `30b20239`, generator `adfa51ae`) and the self-test that passed them as
  the exact `d3617854` blob (`5b71d3c9`, no H section); `derivation/` 17
  (the census, the report, the eight emitted python blocks, the three
  derivation diffs, the emitted-bash + emitted-echo blocks, the shell
  census, the local dry-run output); `dev/` 8 (the as-run records of the
  dead ship, the `bash -n` conviction, the wrong-form invocation — the
  one redacted member — the stale push, the G2 vacuity + its two debug
  scripts, the held-open ssh launch); `gates/` 5 (the deriver's, the
  generator's and the self-test's outputs — the H 7 form and the H 12
  form — and the close-out re-run oracle); and 14 top-level records —
  the two attempt-vs-final diffs, the build-log marker census, the four
  as-run logs, the probe's extracted assert (`a354e09c`), the
  build-context trio (the Dockerfile + the overlay and installed-kit md5
  lists), the two rig-state records and the pre-leg W14 census.

## The two-ship record — every text gate green, two of three tools dead at the bash parse

Both ships of this leg ran the SAME local gates to GREEN. The difference
between them is not a gate result: it is that the first trio did not parse.

1. **Ship attempt 1** (the `d32e3b39` trio: ship `f03830c6`, build
   `1ccae4f9`, probe `30b20239`), 2026-12-12T22:04:23Z -> 22:05:03Z: the
   local gates
   `R422_DELTA_OK` (exactly 3 `vllm_gaudi` files) and `R422_PIN_KIT_OK`
   (the 383 + 27 set on the pinned bytes) printed GREEN, then
   `tools/ar/r422_ship_p74t.sh: line 730: syntax error near unexpected
   token 'poll'` (`dev/dev_ship_attempt1_run.txt`). No `R422_SERVE_FORM_OK`,
   no `R422_DONE_SHIP`, NOT ONE ssh. The rig was verified untouched after
   it (`w14_pre_leg_census.txt`: no stage dir, no r422 runner, no p74t
   log, and p74s still the newest image). No probe, no build.
2. **The conviction** (`dev/dev_bash_n_attempt1.txt`): `bash -n` over the
   trio — ship rc=2 at line 730, build rc=2 at line 85, probe rc=0. Two of
   the three tools every text gate had passed did not parse. Three defect
   classes in five lines (`ship_attempt1_vs_final.diff` +
   `build_attempt1_vs_final.diff` — EXACTLY five changed lines between the
   dead trio and the trio that built the image, nothing else moved):
   - **Four dropped slice heads.** `slice_once` returns its middle WITHOUT
     the start marker, and its own docstring carries the r419 lesson; four
     carry sites forgot the re-emission — a per-site discipline, not a
     structure (the fifth site, `build_probe_gate`, carried the law's own
     comment and obeyed it). In the ship: the stage banner echo (line 692,
     a blank where `echo "== shipping ..."` belongs) and the serve-law
     comment header (line 671 — its `# ` gone, the line left as
     ` (the r388/r391 precedent: the r386 build`). In the build: the
     base-refuses header (line 60) and the staged-delta header (line 85).
   - **Two drops FATAL by remainder.** A dropped COMMENT header leaves its
     ` (...` continuation unquoted — an unclosed subshell whose only `)`
     sits inside the next comment line; bash swallows everything to the
     first unquoted `)` as ONE command and executes none of it. In the
     ship that swallowed region ran from line 671 to 730, where the parser
     met `poll` from the NEXT hint line — hence "unexpected token `poll'".
   - **The masked third defect.** The build's base-refuses remainder was
     the bare word line ` p74s built on the 0646e706 content commit ---` —
     a command-not-found death under `set -e` at line 60 that would have
     fired had the parse death at 85 not masked it.
   - **The one-backslash-short tail** (ship line 728): the authored tail
     emitted a lone backslash before the closing quote where the r419
     template emits two (a non-raw python triple-quoted source needs FOUR
     where it carries two) — an escaped quote; the string runs on past its
     newline; quote parity flips through the rest of the file.
   - **No parse gate.** Neither the generator nor the self-test had ever
     run `bash -n` over the emitted bytes; the name census is blind to
     quote parity.
3. **The fix** (commit `5ab272a8`, the branch's part-1 commit: 4 files,
   +328 / -52): probe md5 `30b20239` UNCHANGED, assert `a354e09c` and slice
   `74cf3e5b` unchanged (the fixes touch no probe or assert byte); ship
   `f03830c6` -> `d9812fee`, build `1ccae4f9` -> `14f99350`.
4. **An invocation error of the operator's own — NOT a tool defect.** The
   first run of the fixed ship was invoked with the bare host as `ARC_RIG`;
   the tool's own line 70 documents the `<user>@<rig-host>` form. The same
   two local gates printed, then ssh tried the LOCAL username and was
   refused — `Permission denied (publickey,password)`, rc=255 — at its
   first ssh (`dev/dev_ship_invocation_wrong_arc_rig_form.log`, the one
   redacted bank member). Nothing changed on the rig.
5. **Ship attempt 2** (the `5ab272a8` trio, 2026-12-12T22:35:40Z ->
   22:36:26Z): GREEN, `R422_DONE_SHIP`, rc=0, 22 lines. The re-emitted
   stage banner `== shipping (md5 verified in separate ssh calls)` stands
   on line 5 — the head fix seen as-run. The tarball `p74t_delta_r422.tar`
   (317440 bytes, md5 `2e19614b04b7824e1d0181129baad242`) was cut from the
   COMMITTED bytes via `git archive` (the r300 content-pin law), the
   ok-marker DELETED, and the md5s verified in a separate ssh call.

## The structural closure — from a per-site discipline to a construction

Three laws entered the generator (`tools/ar/r422_make_tool_pair.py`,
`main()` steps 5f / 5g, each refusing BEFORE the first tool is written):

- **`slice_with_head`** — a carry re-emits its own first line BY
  CONSTRUCTION. All five carry sites switched; the raw `slice_once` is for
  reading a block OUT.
- **`_head_gate`** — three checks in order. THE READER LAW: a raw
  `slice_once` is legal only at the frozen `SLICE_READERS`, so a carry
  reverted to a raw slice refuses where a table census cannot mask it. THE
  CENSUS OF THE CENSUS: the `SLICE_HEADS` call-site markers are EXACTLY the
  file's own `slice_with_head` start markers, read off its own AST — a
  carry without a row, a row without a carry and a non-literal marker each
  refuse. THE COUNT: every head stands in its tool exactly once (0 is a
  dropped head, 2 a doubled carry).
- **`_parse_gate`** — `bash -n` over stdin for the exact bytes about to be
  written, through `_bash_exe`: an ABSOLUTE path, never the bare name (on
  Windows CreateProcess reaches the System32 WSL shim before the PATH —
  the bare-bash law; `ARC_BASH` may name one; proven by its own
  `--version`).

## The commit restructure — an honest record (law 9)

The first form of the fix commit (`0b18b711`) tracked the attempt-1 trio
ahead of any manifest — three bank files in the index with no SHA256SUMS to
cover them — and its push to the private origin FEATURE branch was CHAINED
after `check_currency` in one command. The gate printed STALE
(`dev/dev_stale_push_run.txt`) and the push went out ungated. A slip
against law 9, on a feature branch of the private origin only: nothing
reached main or github. Two causes, both structural:

- the bank bytes entered the index before their manifest (the
  bank-born-complete law — r342 fired on the uncovered tracked bytes);
- `check_currency`'s evidence-count claims count directories ON DISK
  (`find results -mindepth 1 -maxdepth 1 -type d`), so a bank dir merely
  EXISTING, untracked or not, makes the README and TESTING claims STALE.

Corrected before anything else moved. The attempt bytes returned to
untracked; the bank dir was held OUTSIDE the tree for the tool commit (an
md5 manifest, then restored byte-identical and re-verified by
`md5sum -c`); `check_currency` exit 0 was proven ON ITS OWN (r342 / r346 /
r347 / r348 clean, `check_currency: clean (rel/v0.30.0-b70-cert32 ...)`);
and the lease push `--force-with-lease=...:0b18b711` replaced the
stale-form commit on the branch (forced update `0b18b711...5ab272a8`). The
stale-form commit is reachable from the local reflog alone. The ordering is
the r419 one, now explicit: tool commit -> rig phase -> the bank born
complete -> docs.

## The gate self-test

`tools/ar/r422_gate_selftest.py` — **`R422_GATES_OK` (A 6 + B 7 + C 13 +
F 7 + G 3 + H 12 + the 56-snippet real-bash oracle; D 66 runners silent /
3 arithmetic, 69 parse-swept clean; E wired over the 9 gates)**
(`gates/gates_selftest.txt`). Three forms of the tool are banked: the one
that passed the dead trio (`as_run_tools/attempts/attempt1_selftest.py`,
the exact `d3617854` blob — no H section: its gates were blind to quote
parity by construction), the part-1 commit's (`5ab272a8`, the H 7 form the
rig phase ran under — `gates/gates_selftest_part1.txt`) and the full H 12 form
(`as_run_tools/r422_gate_selftest.py`, md5 `c038614d`). The full form is
EXACTLY the part-1 bytes plus the deferred H7-H11 block, proven by
re-deriving the part-1 text from the full text with counted cuts
(byte-identical to the `5ab272a8` blob, 37803 -> 40969 bytes).

- **A / B / C** (the extraction gate, the transient-mirror gate, the
  shell-name gate + the 56-snippet oracle: 32 legal snippets survive with
  the census silent, 18 flagged die `unbound variable`, 4 arithmetic forms
  refused while alive) — carried from r419 with COUNTED RENAMES.
- **F — the slice gates (7).** F0: the shipped assert + slice pass the
  ambient, collision and env contracts. F1: a free name beyond the AMBIENT
  five. F2: the carrier losing an ambient bind (`torch`). F3: a
  slice-owned `_ho_` name in the carrier — the except-as class the handoff
  proof itself had to fix at `85a4f283`. F4: the slice rebinding a carrier
  module name (`subprocess`). F5: the env block landing after the first
  engine import (the singleton would read the lane's posture too late).
  F6: the carrier env dict drifting one item from the slice's own.
- **G — the machinery gate (3).** The generator's own carried region
  re-derives from the `fad813da` blob + the counted renames; a one-byte
  hand edit inside it refuses; a drifted `MACHINERY_RENAMES` new form
  refuses.
- **H — the slice-head + parse gates (12, NEW).** H0: the shipped trio —
  every slice head stands once, all three tools parse. H1: the short tail
  (line 730, the run's own death). H2 / H3: each dropped header by BOTH
  gates (head 0 != 1; parse: end of file / line 85). H4: a doubled head.
  H5: a head-table row without its carry (the census of the census). H6: a
  carry reverted to a raw `slice_once` (the reader law). **H7-H11 — the
  REAL bytes**, the attempt-1 trio at its md5s, read from THIS bank: the
  real ship refusing at 730 (H7), the real build at 85 (H8), exactly the
  four carry heads missing (H9), and the two INDEPENDENCE arms — the tail
  repaired ALONE still dies at end of file (H10), the header repaired
  ALONE still dies at 730 (H11).
- **D — the parse sweep (NEW).** Every shipped runner in the corpus goes
  through a real `bash -n` (69 clean): a name-clean runner can still fail
  to parse — quote parity is invisible to the census.
- **THE LOADER DEFECT the re-run itself caught.** `G2 PASSED -- the gate is
  VACUOUS` (`dev/dev_g2_vacuous_run.txt`, `dev/g2/`): `_mutated_generator`
  loaded the mutated copy through a path loader, whose bytecode cache is
  keyed by (source mtime to the SECOND, source size). The G1 and G2
  mutations are both +1 byte and were written within one second, so G2's
  module got G1's BYTECODE — its `MACHINERY_RENAMES` table unmutated —
  while the gate read the NEW source off the disk by path: table intact in
  memory, region intact on disk, no drift, the arm vacuous on timing (it
  had passed at `d3617854` by a second's luck). Fixed by `compile()` +
  `exec()` over the mutated text — no loader, no cache, and no
  `__pycache__` entries beside the banked tools.

The oracle across the fix and at close-out: the deriver re-run and the
generator re-run reproduce 12 / 12 and 4 / 4 outputs byte-identical
against the final tree, 0 tracked files moved (`gates/gates_oracle.txt`;
their outputs `gates/gates_derive.txt`, `gates/gates_regen.txt`);
lint-clean under the repo ruff face (0.17.5),
`py_compile` to temp cfiles, 0 CR bytes, and the only non-ASCII bytes the
carried r419 section-mark class (44 at HEAD, none in this leg's edits).

## The needle set DERIVED NOT ASSERTED (the r397 law)

`tools/ar/r422_derive_needles.py` (md5 `f99b85f3`, banked with its census +
report + emitted blocks) re-derived the r419 312-pin set against FOUR
generations — p74q `5b724a4f`, p74r `166e69b8`, p74s `0646e706` (the
installed base) and NEW `fad813da`:

- **383 positive forms** = adapter 237 (201 carried byte-exact at identical
  counts + 0 count-moved + 19 NEW r421 + 17 coverage-remainder) + hook 37
  (26 curated + 11 surface-remainder — every one of the hook's 38 code
  lines under a form) + platform 24 (the 11-entry `_WHEEL_HOOKS` AST
  census incl. the r421 entry + 13 installer-route forms) + detector 47 +
  shadow 38.
- **27 stale forms GONE** = adapter 17 (the 16 r419-era + **the retired
  p74s FLATTENED-config walk loop** — the r420 wrong-slot-plan defect
  itself) + detector 9 + shadow 1 (the convicted stride-blind from-ptr
  reconstruction).
- **THE TWO-READER LAW (new at r422).** The ship's `grep -cF` counts
  MATCHING LINES and the in-image assert's `str.count` counts OCCURRENCES,
  so every pin carries BOTH numbers and `derivation_census.json` records
  all. 0 pins diverge in this set — the law is a gate, not an assumption.
- **The diff-accounting identity.** The `-U0` hunks applied to the old
  lines rebuild the new adapter byte-exact; per pin, lines added - removed
  and occurrences added - removed cross-check against `git numstat`
  (+87 / -4: 36 code + 45 comment + 5 trivial + 1 blank added; 1 code + 3
  comment removed). The platform: 1 hunk, +5 / -0. **The diff-coverage
  law:** all 36 added code lines pinned (19 under a curated form + 17
  mechanical — the stripped line itself); the 45 comment lines are
  reported unpinned — the md5 byte law owns prose.
- **8 cross-file wiring laws** (adapter <-> hook <-> platform), each
  mechanical: the adapter's handoff attribute literal == the hook's; the
  hook's literal is the banked r421 literal; the platform entry's patch
  name == the hook file stem; the entry's module == the hook docstring's
  exec-hook target; the hook binds `_install` at module scope (the name
  both platform routes call); the hook is a top-level patch (no dot) — the
  `import_module` route; the adapter's fail-loud text cites the hook
  module; the adapter reads the attribute by its constant.
- **The stale-image refusal, MECHANICAL and two-sided.** The p74q bytes
  fail 120 positive missing + 7 wrong-count + 5 stale still present; p74r
  102 + 7 + 4; p74s 67 + 7 + 1 (the retired walk loop); p74t 0 / 0 / 0.
- The detector and the shadow blocks re-emitted byte-identical to the r419
  assert's own (CARRIED BY PROOF: byte-identical base -> new).

## The local embedded-assert dry-run

Before ANY rig contact the generator's `dry_run` extracted the build
tool's in-image assert VERBATIM and ran it against a materialized
`git archive fad813da` tree, cut before the torch import (the ITEMSIZE
probe and the route proofs need the rig image's torch): **15 `P74T_*_OK`
markers**, BYTES .. PYCOMPILE (`derivation/p74t_dryrun.out`; the generator
refuses unless the count is exactly its `DRYRUN_MARKERS`). The handoff
slice is 6-land and first executes in the probe. The banked record is
LF-normalized (15 CRLF -> LF at bank time: the Windows child prints CRLF to
a pipe; content otherwise exact). What the dry-run does NOT cover is the
class this leg convicted: it proves the assert's BYTES, never the tools'
own shell — the parse gate now holds that.

## The rig-side sequence (all gates green, as-run logs banked)

md5-verified in separate ssh calls; ship -> probe -> build each its own
launch.

- **ship** (`tools/ar/r422_ship_p74t.sh` — `R422_DELTA_OK` exactly 3
  `vllm_gaudi` files, the 8 inherited kit files gated byte-unchanged +
  `R422_PIN_KIT_OK` the 383 + 27 set on the pinned bytes +
  `R422_SERVE_FORM_OK` the rig's serve vehicle, the r386 build `c02fa7a2`,
  VERIFIED IN PLACE, never re-shipped + the tarball cut from the COMMITTED
  bytes + the ok-marker DELETED — a re-generated assert can never ride an
  earlier probe's pass).
- **probe** (`tools/ar/r422_probe_p74t.sh`, 2026-12-12T22:36:50Z ->
  `R422_DONE_PROBE`) — `R422_BASE_ERA_OK` the base is p74s, built by r419
  -> `R422_PROBE_TARBALL_OK` -> `R422_PROBE_CTX_OK` the 3 overlay files
  at the committed md5s -> `R422_PROBE_ASSERT_OK` the embedded assert
  extracts byte-identical (`a354e09c`) -> the FULL assert inside a
  CPU-only `--network none` transient on the BASE image, the overlay bound
  read-only: 32 markers, the exact name set, each once -> the marker
  written with BOTH md5s (`2e19614b... 14f99350...`, the tarball + the
  build runner).
- **build** (`tools/ar/r422_build_p74t.sh`, launched 22:38:16Z) —
  `R422_STAGE_OK` -> `R422_BASE_ERA_OK`: the base holds the CONVICTED
  bytes (the adapter `1c4ae5e9` WITH the retired walk loop, the platform
  `c92d5dc2` with NO r421 entry, the hook file ABSENT) — the exact
  starting state the r420 conviction names -> `R422_PROBE_GATE_OK` the
  marker == this tarball's md5 + this runner's OWN md5 (the front gate's
  second real execution) -> the staged-context preflight: the 3 overlay
  files + the base adapter / detector / shadow / platform extracted and
  the full 410-check set run on the EXTRACTED bytes -> `docker build`, 4
  steps (FROM p74s, COPY `vllm_gaudi`, COPY `overlay.md5` + the assert,
  RUN `#8 DONE 62.1s` with the in-image assert) -> `R422_P74T_BUILT
  2026-12-12T22:39:28Z` -> the manifest lineage + the 5-file name-keyed
  set verify `R422_INSTALLED_KIT_OK` -> the POST-BUILD assert re-run on
  the built image's own installed bytes -> `R422_INSTALLED_ASSERT_OK` ->
  `R422_IMAGE_OK` -> `R422_DONE 2026-12-12T22:40:34Z`.

One honest note on the build tool: its staged-context preflight (the 410
checks on the extracted bytes) is DIE-ONLY — real, but silent on pass,
with no `R422_CONTEXT_OK` line of the r419 form. Its pass evidence is the
build's continuation to the docker step and the same 410 forms re-proven
in-image (`P74T_KIT_FORM_OK`, three times).

## Hygiene

- NO container stopped or started: CPU-only `docker run --rm --network
  none` transients, each exited (`p74t containers still present: 0`); NO
  engine boot, NO GPU.
- W14 health-200 on identity `qwen3.8-flashnext` BEFORE the leg
  (`w14_pre_leg_census.txt`, 22:34:12Z) and AFTER it (`rigstate_final.txt`,
  22:43:38Z — models_http=200 AND a real generation, `finish=stop
  content='W14 alive'`); radiance-test / vxk-arc3-builder / litellm-proxy
  untouched in both censuses. Honest scope: NO between-step W14 census was
  taken — the between-step polls watched the leg's own logs and the leg's
  own transients only, and none is claimed here.
- The rig never served an arc image — no restore owed. It holds the p74t
  image UNGATED: law 11 allows a candidate, the certificate is the cut.
- **ONE redaction owed** (`results/REDACTION-2026-12-12-p77-r422.md`):
  `dev/dev_ship_invocation_wrong_arc_rig_form.log` carried one
  `user@host` literal -> `<local-user>@<rig-ip>`. Every other bank member
  scanned by byte for both address classes, identity strings, the secret
  and CR bytes — zero hits.
- **The locally generated text records are LF-pure** (a Windows
  text-mode child prints CRLF to a pipe; content otherwise exact): the
  transcript-extracted `dev/` records are written LF-only by their
  extractor, and the five records that carried CRLF were normalized — the
  dry-run output (15 line ends), the three gate records in `gates/`
  (`gates_regen.txt` 1, `gates_selftest.txt` 59, `gates_selftest_part1.txt`
  52) and the one redacted dev log (3; its note). The three gate outputs
  were RE-RUN against the final tree and the final bank at close-out — the
  deriver, the generator and the H 12 self-test all GREEN again, 0 tracked
  files moved, and each LF-normalized copy byte-identical to its
  predecessor.
- **The operator's own stumbles (honest record; none changed the rig's
  state beyond one ssh held open):**
  - the `&`-list launch — `ssh ... 'cd D && rm -f L && nohup setsid bash S
    > L 2>&1 < /dev/null & sleep 2; ...'`: the `&` backgrounds the WHOLE
    `cd && rm && nohup` list in a subshell that inherits the session's
    pipes (the redirects bind only to the inner command), so the ssh
    stayed open until the probe ended (~61 s;
    `dev/dev_probe_launch_ssh_held_open.txt`: three pid lines +
    `22:36:53Z`, exit 0). The probe itself was GREEN. The build launch
    used `;` separators and returned at once.
  - the first leak scan listed 3 files, not the set — a VACUOUS clean:
    its candidate globs were rooted at a path derived from the `TEMP`
    environment variable, which under Git Bash does not resolve to the
    harness temp dir for the Windows python child, so they matched
    nothing and only the 3 hardcoded candidates were scanned. The small
    count gave it away; re-run with an explicit path over every candidate
    — and THAT scan is the one that found the redaction owed.
  - a retyped copy of the pre-leg census differed from the extracted
    record by ONE byte (the trailing LF) — caught by `cmp`, replaced by
    the byte copy.
  - `difflib.unified_diff` yields content lines WITHOUT terminators: a
    `"".join` concatenated the hunks of the two diffs; caught on
    read-back, regenerated with `lineterm=""` + an explicit join.
  - `bash tools/validate_docs.py` (rc=2) — a python file run under bash;
    re-run with `python`.

## NEXT

- **The LIVE cell-C re-leg on THIS image (r423)** — the engine-side proof
  this leg deliberately did not attempt: the PRESENCE gates (`arc r421:
  generate_scheduler_kv_cache_config wrapped` + `LMCache scheduler walk
  source=handoff (fa_gidx=5 fa_gidxs=[5] idx_layers=11)` in the EngineCore
  process only) + the ABSENCE gates (the r421 fail-loud ValueError, the
  r418 unregistered-fallback line, any `wheel hook ... FAILED` line) + the
  FM overlay through the REGISTERED view + no null-block attention label +
  the score-level identity contract + the MTP acceptance discriminator +
  the EXTHR pattern -> the frozen-snapshot compare -> the EXTHR
  window-accounting capture point + the MIX1 CPU-LRU class -> the per-lane
  LMC matrix (fp8/mxfp8/mxfp4/mxk8v4) -> the dense qwen3.8 churn-cell load
  proof -> the NEW gemma LMC leg -> the multimodal + compile-lane rungs ->
  P7.8 the faces battery (the pre-upgrade baseline) -> P8 the v0.33.0 base
  upgrade (P8.0-P8.6) -> P7.8b the professionalization sweep -> P7.9 cert
  (the WIDENED all-models precondition, ON THE UPGRADED BASE) -> P7.10 the
  docs-currency final phase (the LAST phase).
- **The generator law backlog for the NEXT image leg** (none of it may
  touch this leg's as-run identity — the tracked tools stay the tools that
  cut the image):
  - emitted prose numbers DERIVED from the deriver's census. Two prose
    imprecisions ride the emitted Dockerfile comment and the image's
    manifest text (both hand-authored literals, both baked into the p74t
    image's manifest FILE; no gate reads either): "the NEW hook 99 lines"
    — `wc -l` is 98; the deriver's own kind census sums to 99 because
    `text.split("\n")` counts the terminator's empty tail as a blank line
    (its "blank 14" is 13) — and "the 410 pins ... + the 27 stale forms"
    (410 = 383 + 27; the assert's own `P74T_KIT_FORM_OK` marker is
    precise).
  - restore the r419 `CONTEXT_OK` pass marker for the staged-context
    preflight.
  - the ship's NEXT hint prints the full SAFE launch line (`;` separators,
    `< /dev/null`) — the form the build launch used.
- **A mechanical law-9 guard** — a gated-push wrapper (the gates and the
  push in ONE tool that refuses to push on any non-zero gate); this leg's
  slip is its validating evidence.
- **DELIVERED at close-out (2026-12-13) — `tools/ar/r422_land_gated.py`,
  THE GATED LANDING** (banked byte-identical at `closeout_tools/`, its md5
  in its record `gates/gates_land_selftest.txt`): every stage
  (`push-branch`, `pr`, `merge`, `verify`, `sync-main`, `delete-branch`)
  runs the gate trio THROUGH the tool before a remote is contacted (re-run
  between the two remotes, never remembered; a non-zero rc OR a success
  marker absent from the gate's own output refuses); no shell — argv lists
  and an ABSOLUTE bash path; the three-way subject sha256 proof in front
  of the squash form with the explicit `--body ""` and
  `--match-head-commit`; THE LANDED GATE behind it (ONE non-empty line,
  ZERO trailers, the subject sha256, the tree, the attribution markers,
  the identity continuity with the parent landing); a tree with
  uncommitted bytes refused, never auto-stashed. The selftest:
  `R422_LAND_SELFTEST_OK` 41 arms (two bare remotes + a fake gh — the
  happy path incl. the 504 class and every refusal arm; the seventh trap
  proven non-vacuous by an independent read of the sandbox main). The
  REAL wiring run on THIS tree before any remote:
  `R422_LAND_GATES_REFUSED GATE_FAIL check_currency rc=1` — exactly the
  state in which the slip above pushed. First real use: this lane's own
  landing (a commit cannot carry the record of its own merge — the r423
  write-up carries the stage log).
- **A RECORD CORRECTION carried at close-out (the r421 landing)**:
  `fad813da` (PR #408) is NOT the subject-only form — 5 non-empty lines:
  the subject (byte-identical), GitHub's server-default squash body (the
  two-commit list and a rule), the auto-appended `Co-authored-by` trailer
  for the unlinked author email; zero harness markers; the tree exact.
  Cause: the merge command rebuilt from a compacted summary that had
  dropped the explicit `--body ""` (the six `--body ""` landings
  `02c2bddf` / `ab33ff3d` / `5a5026b3` / `0646e706` / `fdc42cab` /
  `52e7f74a` are subject-only; never an identity effect). Disposition:
  accept-and-record — main is PR-protected, and the auto-appended-trailer
  class already sits on main (`166e69b8`, r412, PR #398; `c95a9744`,
  r394e+r407, PR #390 — 2 non-empty lines each). The tool's landed gate
  refuses this class (the seventh-trap arm).
- The bank grew 56 -> 58 SUMS members at close-out (`closeout_tools/` 1,
  `gates/` 6); the landing tool's records are LF-only by construction (it
  reconfigures its own streams).
- **A between-step W14 census** in the rig recipe — the law says
  before / between / after; this leg took before and after only.

(r422) (2026-12-13)
