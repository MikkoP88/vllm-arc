# R419 VERDICT — THE p74s R418-KIT IMAGE BUILT GREEN ON THE THIRD ATTEMPT: TWO TOOL DEFECTS CAUGHT BY THE LEG'S OWN GATES, NO IMAGE LAYER CUT BY EITHER

- **Leg**: `r419` — the validation image carrying the r418 tenth-defect-fix
  kit on the p74r base (the improvement-convergence law: the r420 re-leg must
  run on the kit that fixes the ptrs-form stride loss the r394g/r394i legs
  convicted). Built + banked: `vllm-arc:v0.30.0-b70-p74s` = p74r + the
  **2-FILE** lmcint kit overlay (the detector + the r43 transfer shadow) of the
  `0646e706` content commit (the r418 tenth-defect fix). Image id
  `sha256:4c00bae9ae65cba3424cbc695feb2b95c525015886958ee03b13aa5fc942ed5d`,
  created `2026-12-12T03:31:34.210271558Z`, 16,263,768,691 bytes. The build
  tool's manifest lines (log lines 156-162; they are LOG lines, not docker
  labels — the image carries only the inherited upstream labels):
  `p74s_fork_sha=0646e7066dceae57a1454660de5d1b714f6371eb`,
  `p74s_built=2026-12-12T03:31:14Z`, `p74s_built_by=r419`, parent p74r
  (`166e69b8`, built by r413), grandparent p74q (`5b724a4f`, built by r411),
  great-grandparent p74p (`c95a9744`). **R419_DONE 2026-12-12T03:31:57Z**.
  WORKING CANDIDATE, not a certificate (law 11, the WIDENED all-models
  precondition stands; the champion posture is unchanged — the r370-established
  fp8 main-KV + the r372-established fp8 idx; this leg booted no engine).
- **The overlay is 2 files** (the p74q form): the detector
  `lmc_kvfmt_detector.py` (md5 `ed68d379` -> `56383217`, 155 -> 220 lines) and
  the shadow `lmc_twohs_transfer.py` (md5 `51c89c63` -> `6c4dd9f4`, 130 -> 191
  lines). The adapter `vllm_v1_adapter.py` (md5 `1c4ae5e9`) is BYTE-IDENTICAL
  to the p74r bytes — proven by the derivation (`adapter_old == adapter_new`),
  not assumed — and returns to the INHERITED set (7 files).
- **As-run**: `p74s_r419_build.log` (md5 `e6e6534b9fc299c12a37657a70f343ca`,
  verified BOTH sides; 243 lines, born-CLEAN — zero rig-address hits both
  forms, zero CR bytes, LF-pure, NO redaction owed). All **24** in-image assert
  markers fired exactly once INSIDE the docker build (the RUN step, 18.9 s) and
  AGAIN in the post-build re-run on the image's own installed bytes (lines
  164-240): `P74S_BYTES_OK` (2 files installed byte-identical) +
  `P74S_INHERITED_OK` (the 7 inherited kit md5s) + `P74S_KIT_FORM_OK` (the
  312-form set) + `P74S_AST_OK` + the nine ordering chains (`P74S_R398_ORDER_OK`
  .. `P74S_R412_ORDER_OK` + the two NEW r418 chains:
  `P74S_R418_DET_ORDER_OK` — import -> tenth-defect comment -> connector cite
  -> live-form law -> registry attr -> getter -> registry read -> registry
  create -> publish def -> page-view reshape -> copy refusal -> registry write
  -> correction note -> r412 note rewrap -> honest-correction tail -> publish
  comment -> announce; `P74S_R418_SHADOW_ORDER_OK` — the r43 header ->
  tenth-defect comment -> connector cite -> import -> capture slot ->
  unregistered flag -> registry attr -> getter -> registry read -> registry
  create -> page-view def -> unregistered decl -> registry lookup -> fallback
  announce -> fallback return -> shape guard -> refusal -> list-form branch ->
  certified-view comment -> consumption -> store source) + `P74S_PYCOMPILE_OK`
  + `P74S_ITEMSIZE_OK` (the r393 law on this image's torch) +
  `P74S_REGISTRATION_OK` (4 lazy paths) + `P74S_ADAPTER_OK` (qwen4_moe) +
  `P74S_IMPORT_OK` (the ENGINE path) + `P74S_DETECTOR_OK` + **the three NEW
  r418 route proofs** — `P74S_PUBLISH_OK` (the registry on lmcache_native
  created ON DEMAND + shared by both kit halves, which run in SEPARATE kit
  namespaces) + `P74S_SHADOW_OK` (the from-ptr reconstruction GONE from the
  installed bytes) + `P74S_HANDSHAKE_OK` (the real stock register path ->
  the installed detector publishing -> the installed shadow's ptrs branch:
  byte-true D2H with ZERO from-ptr reconstructions, the geometry mismatch
  refusing loudly, the registered H2D == residue + exactly the true-law
  writes, the unregistered fallback LOUD once) — + `P74S_IDXDTYPE_OK` (the
  r372 resolver) + `P74S_IMAGE_ASSERTS_OK`. The kit read DIRECTLY from the
  image at close-out (`rigstate_final.txt`): detector `56383217` (220 lines),
  shadow `6c4dd9f4` (191 lines), adapter `1c4ae5e9`.

## The three-attempt record — the first-attempt streak ENDS at r419

r413's verdict recorded the SEVENTH consecutive first-attempt rig build (r399,
r401, r403, r406, r408, r411, r413). r419 took three attempts. Both failures
were TOOL defects, both were caught by the rig before any image layer was cut
(no `docker build` started in either), and both now have a generation-time
gate so neither can recur. The as-run bytes of every attempt are banked
(`as_run_tools/attempts/`, each an exact git blob, md5-verified).

1. **Attempt 1** (commit `fe5b23f2`): ship GREEN -> the probe died
   `R419_PROBE_FAILED rc=127` after four green gates
   (`p74s_r419_probe_attempt1.log`, md5 `191bf0c9`): its transient named
   `--entrypoint /opt/venv/bin/bash`, a path the image never has —
   `exec: "/opt/venv/bin/bash": stat /opt/venv/bin/bash: no such file or
   directory` (`p74probe_r419_attempt1_assert.log`, md5 `410df8b3`). No build
   was attempted. THE PROBE DID ITS JOB: the same token in the build tool
   would have failed inside `docker build`, after layers.
2. **Attempt 2** (commit `fdae65d7`): the probe GREEN 24/24 on the base
   (`p74s_r419_probe_attempt2.log`, md5 `02d1151e`; its ok-marker bound the
   tarball md5 + the build-runner md5 `53adb371`) -> the build passed four
   gates (STAGE, BASE_ERA, PROBE_GATE — the front gate's FIRST real execution
   compared BOTH md5s and matched — CONTEXT, the 312 forms proven on the
   extracted bytes) and died at its banner:
   `/root/build/r419_build_p74s.sh: line 1858: BUILT: unbound variable`
   (`p74s_r419_build_attempt1.log`, md5 `a523fe78`, 5 lines). Before docker
   build; no image cut, no cleanup owed.
3. **Attempt 3** (commit `f24901cc`): re-ship GREEN under the strict mode (the
   ship's FIRST strict-mode as-run, `SHIP_RC=0`); every ship deletes the
   ok-marker, so the re-probe had to run again — GREEN in one 15 s poll, 24/24,
   its log BYTE-IDENTICAL to attempt 2's (md5 `02d1151e`) and its in-image
   assert log different in timestamps ONLY (`assert_attempt2_vs_final.diff`:
   78 lines each, 4 hunks, 76 changed lines, none non-timestamp); the marker
   re-written `45c6ace3365cff57aced33da2356611b
   c2030691fb3a5cdc92016235983a976a` (the tarball + the NEW build runner —
   the stale-marker law proven as-run: the attempt-2 marker bound
   `53adb371`, a different runner) -> the build GREEN.

**The root cause of the BUILT death** is a helper convention drift: the r413
`slice_once` returned its middle WITH the start marker, the r419
re-implementation returns it WITHOUT, and four sites carried from r413 still
read the inclusive convention — each silently dropped its first line. Two were
cosmetic (a header comment in the ship and one in the build). Two were
functional: the build's `BUILT=` stamp (the fatal read) and the ship's
`set -euo pipefail`.

**A RECORD CORRECTION.** The body of commit `f24901cc` says the ship "ran
three times without errexit, nounset and pipefail". The session transcript's
tool results show exactly THREE ship invocations in the whole leg and only TWO
of them before that commit: attempt 1 and attempt 2 (the byte-identical
`36985b04` ship tool, each gate carrying its own `exit 1` arm, each verifying
its md5s). The third ship was the first UNDER the strict mode. The committed
body overcounts by one; this verdict and the changelog carry the true count.
No history was rewritten for it (the law-9 squash lands an empty body).

## The needle set DERIVED NOT ASSERTED (the r397 law)

`tools/ar/r419_derive_needles.py` (md5 `d26b3a85`, banked with its census +
report + emitted blocks) re-derived the r413 255-pin set against THREE
generations — OLD `166e69b8` (the installed p74r kit), PRIOR `5b724a4f` (p74q)
and NEW `0646e706`:

- **201 adapter pins CARRIED at identical counts** (the file byte-identical
  p74r -> pin), + 16 adapter GONE forms still gone, each re-proven on the NEW
  bytes both ways (occurrences + lines).
- **The detector: 47 pins = 31 carried + 16 NEW r418.** r413's 31 split
  exactly: 30 stay carried (12 r410 + 18 r412); ONE — the r412
  honest-correction note head — was RETIRED by the r418 rewrap (the claim now
  starts `the pointer. r412 correction: this note originally`) and became a
  GONE form; and ONE carried-class form is newly pinned, the `lmcache_native`
  import (the registry's shared object). Each of the 16 NEW forms is proven
  `new == expected AND old == 0 AND prior == 0`.
- **The shadow: 38 pins = 19 carried r43 + 19 NEW r418**, each new form proven
  present in NEW and absent in both priors.
- **26 GONE forms**: 16 carried adapter (3 p74j + 3 p74k + 4 p74l + 3 p74m +
  2 p74n + 1 p74o) + 9 detector (7 carried: 4 p74p-era + 3 p74q-era; **2 NEW
  p74r-era**: the r412 note head the r418 rewrap retired, and the
  honest-correction note head's p74r line form) + **1 shadow** — the convicted
  stride-blind from-ptr reconstruction, `paged = _TENSOR_FROM_PTR(ptr, ...)`,
  the tenth defect itself.
- **The derivation overruled the hand twice** (the law working as intended):
  two forms hand-authored as NEW r418 pins — the detector's `lmcache_native`
  import and the shadow's install global decl (the OLD shadow's `_install`
  already declared it) — were proven present in the OLD bytes and
  RECLASSIFIED as carried.
- **312 pins** = 286 positive + 26 stale. **Stale-image refusal arithmetic
  (mechanical)**: the p74r bytes fail 35 positive missing + 3 stale still
  present; the p74q bytes fail 53 + 4.

## The tracked generator and its three generation-time gates

`tools/ar/r419_make_tool_pair.py` assembles the ship/build/probe trio from
mechanically EXTRACTED verbatim blocks plus emitted blocks, and refuses
generation (`R419_MAKE_FAIL`) before any tool is written when:

- **5c — the extraction gate**: the probe's own awk program is LIFTED from its
  emitted bytes and RUN on the emitted build tool; its md5 must equal the pin.
  This gate exists because an authoring-time fence pattern
  (`p74s_image_assert\.py <<.ASSERT_EOF`) would have extracted NOTHING — the
  fence line closes with a quote — and only a REAL gawk run caught it.
- **5d — the transient-mirror gate**: a probe transient may ride only the
  docker-run forms the build tool carries (the entrypoint and the RUN seat
  statements). Written after attempt 1. Strengthened at close-out by the gate
  self-test's first run (below): the entrypoint law is now PER TRANSIENT.
- **5e — the shell-name gate**: each emitted tool opens with the strict mode,
  reads no name it never assigns, refuses arithmetic it cannot census, and
  must flag exactly its own canonical dropped line (a census that flags
  nothing is refused as VACUOUS). Written after attempt 2. The census needed
  three corrections, each caught by its own proof: an UNQUOTED heredoc expands
  its body (the first draft skipped every body; the Dockerfile's own `ARG
  BUILT=unknown` must never count as an assignment); a PREFIX assignment binds
  only the command it precedes; and a `${NAME<op>...}` word is an expansion
  context whose message words are not shell words.

### The honest authoring-time record (pre-commit; none of it reached the rig)

- The first probe draft claimed "the byte-identical in-image assert" in its
  headers while running a CUT assert (sections 1-5, 14 markers); corrected to
  the FULL assert, 24 markers, the file mounted and run whole.
- The awk fence-pattern defect above.
- A desk-check of the assert's publish proof against the kit's real semantics
  convicted three things before any rig contact: the registry is created ON
  DEMAND (never at import or `_install`); a bare `lmcint.<name>` module key is
  never registered — the wheel hook installs under
  `vllm_gaudi.xpu.patches.lmcint.<name>`, proven through the installed
  functions' own `__globals__`; and the handshake indexed a tensor with a
  tuple subscript (`exp2[11, :, (2, 5, 9)]`), which writes ONE scalar per
  layer — replaced by an explicit index tensor. One suspected "defect" (the
  publish call) was WITHDRAWN: a false conviction from a stand-in that
  returned more than the real API does.
- The extraction pin is `277c32398c34a552ea210b584bf28329`, and attempt 1's
  own extracted assert (banked, `p74probe_r419_attempt1_assert_full.py`)
  carries the SAME md5: the assert text never changed across the three
  attempts — only the tools around it did.

## The local embedded-assert dry-run (before ANY rig contact)

`p74s_dryrun.out` (DRYRUN_RC=0, **14** `P74S_*_OK` markers) — the build tool's
in-image assert extracted VERBATIM, run against a materialized `git archive
0646e706` tree, cut before the torch import (the ITEMSIZE probe and the route
proofs need the rig image's torch): BYTES + INHERITED (7 md5s) + KIT_FORM
(312 forms) + AST + the nine ordering chains + PYCOMPILE green locally.

## The rig-side sequence (all gates green, as-run logs banked)

- **Ship** (`tools/ar/r419_ship_p74s.sh`, final md5 `f25806d4`):
  `R419_DELTA_OK` (the p74r -> pin delta names exactly 2 `vllm_gaudi` files;
  the 7 inherited kit files gated byte-unchanged) + `R419_PIN_KIT_OK` (the 312
  forms at expected counts + the 26 GONE on the pinned bytes) +
  `R419_SERVE_FORM_OK` (the rig's serve vehicle — the r386 build `c02fa7a2`,
  never re-shipped) + the tarball `p74s_delta_r419.tar` (30,720 bytes, md5
  `45c6ace3365cff57aced33da2356611b`) cut from the COMMITTED bytes
  (`git archive`, the r300 content-pin law) + the ok-marker DELETED (a
  re-generated assert can never ride an earlier probe's pass).
- **Probe** (`r419_probe_p74s.sh`, md5 `b68c8541`): `R419_BASE_ERA_OK` (the
  base is p74r, built by r413) -> `R419_PROBE_TARBALL_OK` ->
  `R419_PROBE_CTX_OK` (the 2 overlay files at the committed md5s) ->
  `R419_PROBE_ASSERT_OK` (the embedded assert extracts byte-identical) ->
  the FULL assert inside a CPU-only `--network none` transient on the BASE
  image, the overlay bound read-only -> `R419_PROBE_ASSERT_RUN_OK` (24
  markers, the exact name set, each once) -> the marker written with BOTH
  md5s -> `R419_PROBE_OK`.
- **Build** (`r419_build_p74s.sh`, md5 `c2030691`): `R419_STAGE_OK` ->
  `R419_BASE_ERA_OK` (NEW: the base's installed detector + shadow pinned at
  the PRE-r418 md5s with the convicted forms PRESENT — the exact starting
  state the tenth-defect conviction names) -> `R419_PROBE_GATE_OK` (the marker
  == this tarball's md5 + this runner's OWN md5) -> `R419_CONTEXT_OK` (2 files
  extracted at the overlay md5s; the base adapter extracted and pinned BEFORE
  any needle reads it; the full needle preflight on the EXTRACTED bytes) ->
  docker build (4 steps) with the in-image assert -> `R419_P74S_BUILT` -> the
  manifest lineage gate + the 3-file name-keyed awk set verify ->
  `R419_INSTALLED_KIT_OK` -> the POST-BUILD assert re-run on the image's own
  bytes -> `R419_INSTALLED_ASSERT_OK` -> `R419_IMAGE_OK` -> `R419_DONE`.

## The gate self-test (the branch's fourth commit, `2ed392c2`)

`tools/ar/r419_gate_selftest.py` puts the three gates under a tracked test:
**`R419_GATES_OK` — A 6 + B 7 + C 13 + the 56-snippet real-bash oracle**
(32 legal snippets survive with the census silent, 18 flagged die "unbound
variable", 4 arithmetic forms refused while alive, the 2-snippet floor held as
a tripwire: flow order + positional parameters), **D** the census silent on 62
shipped ship/build/probe runners (3 arithmetic refusals), **E** each gate
called exactly once in `main()` before the first tool write. Its refusal arms
read the AS-RUN bytes — the bank's md5-verified attempt copies — so the
rc=127 probe, the BUILT-death build and the strict-less ship are each refused
in the words of their own rig failure. `gates_selftest.txt`,
`gates_mirror_mutations.txt` (5 mutations), `gates_name_mutations.txt`
(T0-T8 + the oracle) are banked.

**What its first run found.** My own B5 mutation was wrong (it removed one
entrypoint, not all) — but the debug exposed two real weaknesses in the
mirror gate: it refused an entrypoint-less probe with a message that blamed
the BUILD, and it was SET-level, so a probe with ONE entrypoint-less
`docker run` among clean siblings PASSED (that transient would have ridden
the image's own entrypoint). The gate now answers per arm in its own words
and enforces the entrypoint law per transient (every docker-run statement,
followed across its backslash continuations). The fix is behavior-preserving:
regeneration with the fixed generator emits the trio BYTE-IDENTICAL to the
bytes that built the image (`gates_regen.txt`: ship `f25806d4`, build
`c2030691`, probe `b68c8541`). The bank's top-level generator copy is the
fixed tree (md5 `796c2274`); the as-run blob is `attempts/attempt3_generator.py`
(md5 `5aee2ce1`).

**The test's own authoring, as it happened.** Section C ran for the first time
only after the B fix and failed four times on MY side, never on the gate's: a
dropped label argument; a vacuity arm passing the canonical line as its drop
(that mutation rightly flags exactly the canonical name); a brace word
`${X:-d}` offered as a bare read (it is legal under `set -u`); and a mutation
that assigned the very name it claimed to remove. The corpus also lacked the
quoted heredoc — the form the build's assert fence uses (31 legal against the
scratch proof's 32). Each is fixed in the test.

## Hygiene

NO engine boot, NO GPU, no arc image ever served: every transient was CPU-only
(`docker run --rm --network none`, entrypoint override) and exited. W14
health-200 on identity `qwen3.8-flashnext` verified BEFORE the leg, between
attempts, AFTER it and at close-out (`rigstate_final.txt`); `radiance-test`
(W14) / `vxk-arc3-builder` / `litellm-proxy` untouched in the same censuses.
No restore owed. The rig holds the p74s image ungated (law 11 allows a
candidate; the certificate is the cut). Disk at close-out: 133G free of 2.9T
(96% used) — a watch item, not yet a constraint.

NO redaction owed: every bank member was scanned by byte for both address
classes and for identity strings (zero hits; the build and probe logs were
born-clean on the rig) and for CR bytes (zero; the three LOCALLY generated
text outputs were LF-normalized from Windows text-mode stdout — they are not
rig-sourced). Two close-out stumbles of my own, neither of which touched the
rig's state: a shell-tool `$'\r'` needle collapsed to an EMPTY pattern, so a
CR scan reported every line of every file as a hit (counts equal to line
counts gave it away; re-run through Python by byte); and one capture script
carried an apostrophe inside a quoted transient body (quoting broke, the
transient exited, the script fixed and re-run).

## NEXT (the r418 chain, on THIS image)

1. **r420 — the live cell-C re-leg on p74s**: the regenerated FM overlay (the
   new detector pin; the FM readback through the REGISTERED view — the r416
   FM3 twin reads RED over a fixed pool because its own readback view is the
   stride-blind one) + the derived runner (from the banked r394i as-run, the
   r409b derivation law): the churn cell, the score-level identity contract,
   the MTP acceptance discriminator, the EXTHR pattern fix
   (`grep -v "External prefix cache hit rate: 0.0%"`), the UNREGISTERED-fallback
   ABSENCE gate — the live XPU proof of strided advanced indexing and the
   verdict on the three r418 hypotheses.
2. The frozen-snapshot compare (FM2) -> the EXTHR window-accounting capture
   point -> the MIX1 CPU-LRU class -> the per-lane LMC matrix (fp8 / mxfp8 /
   mxfp4 / mxk8v4) -> the dense qwen3.8 churn-cell load proof -> the NEW gemma
   LMC leg (the excluded-layer register census + the gemma skin law) -> the
   multimodal + compile-lane rungs -> P7.8 the faces battery (the pre-upgrade
   baseline) -> P8 the v0.33.0 base upgrade (P8.0-P8.6) -> P7.8b the
   professionalization sweep -> P7.9 cert (the WIDENED all-models
   precondition, ON THE UPGRADED BASE) -> P7.10 the docs-currency final phase
   (the LAST phase).

(r419) (2026-12-12)
