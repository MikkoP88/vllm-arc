#!/usr/bin/env python3
"""r394h - the re-leg runner generator (derived from the r394g as-run).

The r394h leg proves the r412 ninth-defect fix LIVE on the p74r image
(the r413 build = p74q + the 1-FILE lmcint kit overlay of the 166e69b8
content commit: the detector accepting BOTH singleton-NH positions +
the metadata-only dim1rec canonicalization + the form= announce tail).
ALL FOUR offline prerequisites of the 2026-12-10 owner directive are
complete (the r414 increment): the round-trip transfer proof green
17/17 on THIS image's own environment -- NO TENTH DEFECT AT THE SEAM.
This tool derives the runner from the r394g as-run runner (the leg whose
honest RED located the ninth defect) by:

  - global count-asserted swaps: the R394G_ gate tag -> R394H_ (298),
    every r394g path/label -> r394h (25 -- covers the bank dir, the
    runner name, the overlay paths, the comment labels), the IMG/CNAME
    image pins, the runner filename p74q -> p74r (4);
  - the NARRATIVE header replace (only the story block before the
    carried gates doc -- the gates doc, THE HONEST-RISKS NOTE, and the
    W14 discipline are CARRIED bytes, post-swap; the launch recipe is
    needle-EDITED for the new overlay md5, not dropped);
  - count-asserted needle edits: the p74r manifest quintet + the r412
    detector kit gate re-tells, the constants re-pin (PIN/PARENT/GRAND/
    GREAT/KIT_MD5/DET_MD5), the cell-C overlay pins + preflight md5,
    the CELL_C seam-comment re-tells (the fix CHAIN, not the r410 fix
    alone), the A/B phrase, the overlay-doc md5;
  - THE PRESENCE-GATE EXTENSION: the NEW form=dim1rec tail gate (the
    ninth-defect fix's canonicalization engagement proof) + the NEW
    r414-map gates (the glue drop-warning ABSENT -- the ONE soft path
    the research synthesis found; the external hit rate NON-ZERO -- the
    false-pass law);
  - full-line replaces: the BEGIN echo, the verdict lines (+ the
    STRIDED/FORM/SEEDDROP/EXTHR fields), the two NEXT lines.

Every carried gate stays byte-identical modulo the tag/path swaps --
the derivation diff (banked beside the runner) is the proof. The
churn_cell function is REUSED VERBATIM by cell C (the same
store->churn->load recipe under the probe overlay) with cell A's
artifacts + globals preserved around the call -- the probe cross-check
rides the proven recipe, never a re-implementation.
"""

import difflib
import hashlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join("results", "2026-12-11-p77-r394g-lmc-releg",
                   "as_run_tools", "r394g_lmc_releg_p74q.sh")
OUT = os.path.join("tools", "ar", "r394h_lmc_releg_p74r.sh")
DIFF = os.path.join("tools", "ar", "r394h_overlays",
                    "DERIVATION-r394h_lmc_releg_p74r.sh.diff")

R394G_MD5 = "480b6185ae719b27bc294a2d55c9daff"
OVERLAY_MD5 = "969c259b03f0a8c6afbae6efb4ab5805"

# ---------------------------------------------------------------------------
# the narrative header (everything before the carried gates doc)
# ---------------------------------------------------------------------------
HEADER_TOP = r'''#!/bin/bash
# r394h_lmc_releg_p74r.sh -- THE P7.7b LMCache RE-LEG (THE NINTH-DEFECT
# FIX PROOF) on the p74r CONVERGED IMAGE (the r413 build = p74q + the
# 1-FILE lmcint kit overlay of the 166e69b8 content commit [PR #398,
# the r412 fix]: the detector accepting BOTH singleton-NH positions
# [the _nh2 r410 triple EXACTLY + the _nh1 stock-recovered form] with
# the metadata-only dim1rec canonicalization + the form= announce tail
# -- the ONLY vllm_gaudi bytes that differ from the p74q content
# commit 5b724a4f; the adapter byte-identical, inherited at its
# 1c4ae5e9 pin).
#
# THE STORY: the eighth defect (the retrieved-CONTENT salad class) was
# convicted at its route (r409/r409b: the byte-true r43 machinery never
# engaged) and closed by the r410 view + the p74q build -- and the r394g
# re-leg then located the NINTH defect LIVE: the register-time stock
# recovery (initialize_kvcaches_ptr -> attempt_permute_to_contiguous_view,
# gpu_connectors.py:137-145) re-sorts the kit's strided views BEFORE
# discover() ever sees them (the size-1 head axis carries the torch-2.13
# natural stride bs*row = 589,824 > the token stride 512, so the
# descending stride sort moves NH dim-2 -> dim-1), the recovered form
# fell PAST the r410 guard to stock discovery -> ValueError at
# detection.py:68 -> the first attn store died inside the kit's
# lagged-store wrapper -> zero external stores -> zero loads, all six
# LMC-path FAILs one root cause (GATE_FAIL=11, the honest RED banked;
# the workers SURVIVED -- the mamba + idx engines kept storing). The
# r412 fix admits BOTH positions and canonicalizes the dim-1 form back
# (data_ptr preserved, view-proven; the r396 silent-copy law forbids
# reshape on the strided class), construction-proven 25/25 on the exact
# banked geometry; the p74r image built green on the first attempt (19
# in-image asserts, r413 -- the SEVENTH consecutive first-attempt
# build).
#
# ALL FOUR OFFLINE PREREQUISITES COMPLETE (the 2026-12-10 owner
# directive: deep + comprehensive research BEFORE deploying the fix to
# the live leg) -- the r414 increment closed them ALL, banked at
# results/2026-12-11-p77-r414-xferproof/:
#   (1) THE ROUND-TRIP TRANSFER PROOF green 17/17 on THIS image's own
#       environment: the REAL installed shadow through the live
#       wheel-hook route, a VALUE capture point at every phase
#       boundary (CP0 the write-side ground truth md5 d5081a9d + the
#       algebra gate -> CP1 the D2H store-out bundle md5 5eefa90c ->
#       CP2 the storage clone -> CP3 the H2D scatter into a fresh
#       residue backing -> CP4 the ghost rows untouched -> CP5 the
#       full round trip), byte-true on BOTH register forms (the
#       canonical AND the dim1rec recovery periodicity) -- NO TENTH
#       DEFECT AT THE SEAM;
#   (2) THE FM2/FM3 SEAM CENSUS: the wrap seat proven OVER the
#       installed shadow -- a zero-capture on cell C means NO TRANSFER
#       RAN, never a broken probe;
#   (3) THE FAILURE-MODE -> CAPTURE-POINT MAP (the standing telemetry
#       law): the glue drop branch + the external-hit-rate false-pass
#       law + the completion==max_tokens degenerate-repetition
#       discriminator (already the carried 512-cap term) land as the
#       NEW r394h gates;
#   (4) THE EXTERNAL RESEARCH SYNTHESIS (#4247 the silent shared-prefix
#       salad class / #4984 the MTP step-merge scratch-page class /
#       #4160 the packed-layout forward direction / #2206 the MP
#       save_unfull_chunk gap -- all mapped to this fork's
#       divergences: the fail-loud load chain, the CPU-seed store
#       unreachable BY CONSTRUCTION, the #4247 degenerate-repetition
#       lesson feeding the 512-cap term).
#
# THE CONTRACT (four legs, the honest expected shape GREEN GATE_FAIL=0):
#   1. THE CHURN CELL with the CALIBRATED identity contract (cell A,
#      the CLEAN image): pass 1 store -> CHURN to LRU eviction ->
#      pass 2 local hit 0, external full, THE LOAD FIRES -> the
#      score contract: BOTH records coherent by the script-class bands
#      + answer(pass-2) == answer(pass-1's OWN answer) + pass-2 did
#      NOT run to the 512 cap (the #4247 degenerate-repetition
#      discriminator). The KNOWN ANSWER 1400 is demoted to BANKED
#      secondary evidence per the r409b greedy-divergence finding (the
#      native record answered 1001 on the r409b leg and 1001==1001 is
#      load-faithful GREEN -- the contract gates answer-IDENTITY,
#      never the literal). The byte comparison stays BANKED never
#      gated (the twice-confirmed not-bit-exact law). The carried
#      MIXED-SOURCE ARM gates the SAME calibrated contract.
#   2. THE r43 PRESENCE GATES + THE FORM/MAP GATES (cell A): the
#      [r43kvfmt] announce with its strided=True tail + its
#      form=dim1rec tail (the ninth-defect fix's canonicalization
#      ENGAGED live -- the register-time recovery's re-sorted form
#      admitted + permuted back metadata-only) + the [r43xfer] TWO_HS
#      branch announce -- REQUIRED PRESENT; plus the NEW r414-map
#      gates: the glue drop-warning ABSENT (the ONE soft path the
#      research synthesis found) + the external hit rate NON-ZERO
#      (the false-pass law: zero external hits = no retrieval engaged
#      = every load-side gate vacuous).
#   3. CELL C -- THE FM2/FM3 SEAM PROBE: a SEPARATE boot carrying the
#      probe overlay (the committed r412 detector bytes + the appended
#      capture block, md5-gated) mounted container-layer via the
#      serve script's ARC_PD_LMCDIAG_DET knob (the r409b mechanism,
#      probe-proven live; the r414 proof check-7 proved the wrap seat
#      on THIS image class). The wrap ADDS capture, never behavior;
#      installed AFTER the wheel hook (shadow=True is the seam gate);
#      every store transfer [fm2 D2H] and every load transfer [fm3
#      H2D] byte-verified per layer (the pool rows re-read at the
#      same slots == the object rows, the view-ness law enforced).
#      Cell A stays CLEAN-IMAGE (the probe-tax law: the A/B pool-cost
#      delta must stay clean). The CPU store is container-local:
#      the fresh boot starts EMPTY, pass 1 native.
#   4. CELL B -- the LMC-off control VERBATIM (the standing 2026-12-10
#      compare-test law: every compare test runs ALSO without LMCache;
#      the native base proven corruption-free, so any corruption
#      isolates to the LMC path).
#
# THE CAPTURE POINTS (one per failure mode, recorded before the run
# per the 2026-12-10 owner directive): the fix-never-engaged class ->
# the presence gates (KVFMT/STRIDED/FORM/XFER); the glue soft path ->
# the SEEDDROP gate; the false-pass class -> the EXTHR gate; the seam
# scramble class -> cell C's [fm2]/[fm3] per-layer eq + fails entries;
# the probe-instrument class -> the [fmcap] capture-fail lines
# (gated); the base-corruption class -> cell B's carried LMC-absence +
# battery gates; the known-answer divergence class -> the churn_class +
# mix_class calibration lines (banked in markers.txt) + the banked 1400
# figures as secondary evidence; the seed-sizing class -> the r407
# seed-guard pass-by-absence (carried, cell A) + the cell-C re-read.
#
# THE HONEST VERDICT LAW: this is the FIX-PROVING leg -- the expected
# shape is GREEN end-to-end; every FAIL is an honest recorded RED with
# its capture point naming the class (read the gate text: it names
# its own window). The churn_cell function is REUSED by cell C under
# the probe: its internal gate lines re-fire (the _A_-tagged echoes
# appear a SECOND time -- the leg.log sequence separates them); the
# LEG's contract gates are cell A's, cell C's re-firings are the
# probe cross-check. Cell A's churn artifacts + globals are preserved
# and restored around the cell-C call (the cellC_* copies stay
# banked as the probe evidence).
#
'''

GATES_DOC_ANCHOR = "# Gates (GATE_FAIL is a count; R394H_LMC_VERDICT GREEN = zero):"

# ---------------------------------------------------------------------------
# the count-asserted needle edits (post-swap text; every needle exactly once)
# ---------------------------------------------------------------------------

# the gates-doc MANIFEST entry: re-told to the p74r quintet + the r412 kit
GATES_DOC_MANIFEST_OLD = """#   R394H_MANIFEST_OK     the p74q manifest quintet (fork_sha
#                         5b724a4f / built_by=r411 / p74p parent
#                         c95a9744 / p74o grandparent 6281109a /
#                         p74n great-grandparent 9e0cbbe1) + the
#                         installed
#                         FORM pins (the r383 trio + THE W13B ARM SET)
#                         + THE LMC KIT SET (the r410 adapter md5
#                         1c4ae5e9 + the NEW r410 detector md5
#                         bc109e47 +
#                         the unchanged HMA connector -- the stale-
#                         image refusal)
"""
GATES_DOC_MANIFEST_NEW = """#   R394H_MANIFEST_OK     the p74r manifest quintet (fork_sha
#                         166e69b8 / built_by=r413 / p74q parent
#                         5b724a4f / p74p grandparent c95a9744 /
#                         p74o great-grandparent 6281109a) + the
#                         installed
#                         FORM pins (the r383 trio + THE W13B ARM SET)
#                         + THE LMC KIT SET (the r410 adapter md5
#                         1c4ae5e9 + the r412 detector md5 ed68d379 +
#                         the unchanged HMA connector -- the stale-
#                         image refusal)
"""

# the new gate doc entries, inserted before the ABTHEO entry
NEEDLE_ABTHEO = (
    "#   R394H_ABTHEO_OK       the A/B record (pool delta + the acceptance"
)
GATES_DOC_ENTRIES = """#   R394H_A_FORM_PRESENT_OK  the ninth-defect fix's canonicalization
#                         ENGAGED live (the [r43kvfmt] announce's
#                         form=dim1rec tail: the register-time
#                         recovery's re-sorted dim-1 form admitted
#                         through the _nh1 flag + canonicalized back
#                         metadata-only -- the r394g banked hand-off
#                         geometry makes dim1rec the live expectation
#                         on this lane)
#   R394H_A_SEEDDROP_QUIET   the glue soft path ABSENT (zero
#                         _lmc_seed_write drop-warnings -- the ONE
#                         soft path the r414 research synthesis
#                         found: a dropped seed = the mamba resume
#                         reads unseeded pages = RED)
#   R394H_A_EXTHR_OK         the external hit rate NON-ZERO (the
#                         false-pass law: zero external hits = no
#                         retrieval engaged = every load-side gate
#                         vacuous; the r394f bank ticked 1.6-2.8% on
#                         the post-churn window)
"""

# the launch recipe: the overlay md5 comment re-told (the filename came
# from the global p74q->p74r swap)
NEEDLE_LAUNCH_MD5 = (
    "#   ssh rig: md5sum /root/build/r394h/r394h_probe_det.py  # 43267e9e...")
LAUNCH_MD5_NEW = (
    "#   ssh rig: md5sum /root/build/r394h/r394h_probe_det.py  # 969c259b...")

# the constants quintet: re-pinned to the p74r chain + the r412 detector
NEEDLE_CONSTS = (
    "PIN=5b724a4fdef693300955621df4530ac93311d148      "
    "# p74q (the r411 build)\n"
    "PARENT=c95a9744eddb61184c7d3530bd8e1e24491ee8a5   # p74p\n"
    "GRAND=6281109abd73a764179be7429bb4136c20d39298   # p74o\n"
    "GREAT=9e0cbbe10dbe9c635cfd5b861c141529a06671e8   # p74n\n"
    "KIT_MD5=1c4ae5e92f6179db074c93952d89a869         "
    "# the CONVERGED kit adapter "
    "(r393+r396+r398+r400+r402+r405+r407+r410)\n"
    "DET_MD5=bc109e4751473fc6eae9f2d360fd54dc          "
    "# the r410 kit detector (the pair-row guard + the strided= announce)"
)
CONSTS_NEW = (
    "PIN=166e69b8f10557c14e3796fff67d6f8352dff0e8      "
    "# p74r (the r413 build)\n"
    "PARENT=5b724a4fdef693300955621df4530ac93311d148   # p74q\n"
    "GRAND=c95a9744eddb61184c7d3530bd8e1e24491ee8a5   # p74p\n"
    "GREAT=6281109abd73a764179be7429bb4136c20d39298   # p74o\n"
    "KIT_MD5=1c4ae5e92f6179db074c93952d89a869         "
    "# the CONVERGED kit adapter "
    "(r393+r396+r398+r400+r402+r405+r407+r410)\n"
    "DET_MD5=ed68d3793e481417bd5cfd8977b88169         "
    "# the r412 kit detector (the BOTH-positions guard + the dim1rec "
    "canonicalization + the form= announce)"
)

# the overlay pins: the derivation md5 re-told (the paths came from the
# global r394g->r394h swap)
NEEDLE_PINS_MD5 = "OVERLAY_DET_MD5=43267e9ec8f83193596c025701f1ac47"
PINS_MD5_NEW = "OVERLAY_DET_MD5=" + OVERLAY_MD5

# the gates-doc overlay entry: the derivation md5 re-told
NEEDLE_DOC_OVMD5 = "overlay at its derivation md5 43267e9e, in"
DOC_OVMD5_NEW = "overlay at its derivation md5 969c259b, in"

# the trio comment: the p74r-era history line re-told
NEEDLE_TRIO = (
    "# trio verbatim (unchanged bytes -- the p74m/p74n/p74o/p74p/p74q\n"
    "# overlays touched only the lmcint kit [p74q: the adapter + the\n"
    "# detector])"
)
TRIO_NEW = (
    "# trio verbatim (unchanged bytes -- the\n"
    "# p74m/p74n/p74o/p74p/p74q/p74r\n"
    "# overlays touched only the lmcint kit [p74q: the adapter + the\n"
    "# detector; p74r: the detector only -- the 1-FILE form back, the\n"
    "# p74j-through-p74p convention])"
)

# the manifest quintet gates: re-pinned to p74r / r413 / the p74q chain
NEEDLE_MANIFEST = (
    'docker run --rm --entrypoint /bin/bash "$IMG" -c \\\n'
    "  'grep -o \"p74q_fork_sha=.*\" /etc/vllm-arc/IMAGE_MANIFEST' "
    "2>/dev/null \\\n"
    '  | grep -q "p74q_fork_sha=$PIN" \\\n'
    '  || { echo "R394H_MANIFEST_STALE '
    "(no p74q_fork_sha=$PIN -- not the r411 build)\"; exit 1; }\n"
    'docker run --rm --entrypoint /bin/bash "$IMG" -c \\\n'
    "  'grep -o \"p74q_built_by=.*\" /etc/vllm-arc/IMAGE_MANIFEST' "
    "2>/dev/null \\\n"
    '  | grep -q "p74q_built_by=r411" \\\n'
    '  || { echo "R394H_NOT_THE_R411_BUILD"; exit 1; }\n'
    'docker run --rm --entrypoint /bin/bash "$IMG" -c \\\n'
    "  'grep -o \"p74q_parent=.*\" /etc/vllm-arc/IMAGE_MANIFEST' "
    "2>/dev/null \\\n"
    '  | grep -q "p74q_parent=p74p_fork_sha=$PARENT" \\\n'
    '  || { echo "R394H_PARENT_PIN_MISMATCH '
    "(need the p74p parent pin c95a9744)\"; exit 1; }\n"
    'docker run --rm --entrypoint /bin/bash "$IMG" -c \\\n'
    "  'grep -o \"p74q_grandparent=.*\" /etc/vllm-arc/IMAGE_MANIFEST' "
    "2>/dev/null \\\n"
    '  | grep -q "p74q_grandparent=p74o_fork_sha=$GRAND" \\\n'
    '  || { echo "R394H_GRANDPARENT_PIN_MISMATCH '
    "(need the p74o grandparent pin 6281109a)\"; exit 1; }\n"
    'docker run --rm --entrypoint /bin/bash "$IMG" -c \\\n'
    "  'grep -o \"p74q_greatgrandparent=.*\" "
    "/etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \\\n"
    '  | grep -q "p74q_greatgrandparent=p74n_fork_sha=$GREAT" \\\n'
    '  || { echo "R394H_GREATGRANDPARENT_PIN_MISMATCH '
    "(need the p74n great-grandparent pin 9e0cbbe1)\"; exit 1; }"
)
MANIFEST_NEW = (
    'docker run --rm --entrypoint /bin/bash "$IMG" -c \\\n'
    "  'grep -o \"p74r_fork_sha=.*\" /etc/vllm-arc/IMAGE_MANIFEST' "
    "2>/dev/null \\\n"
    '  | grep -q "p74r_fork_sha=$PIN" \\\n'
    '  || { echo "R394H_MANIFEST_STALE '
    "(no p74r_fork_sha=$PIN -- not the r413 build)\"; exit 1; }\n"
    'docker run --rm --entrypoint /bin/bash "$IMG" -c \\\n'
    "  'grep -o \"p74r_built_by=.*\" /etc/vllm-arc/IMAGE_MANIFEST' "
    "2>/dev/null \\\n"
    '  | grep -q "p74r_built_by=r413" \\\n'
    '  || { echo "R394H_NOT_THE_R413_BUILD"; exit 1; }\n'
    'docker run --rm --entrypoint /bin/bash "$IMG" -c \\\n'
    "  'grep -o \"p74r_parent=.*\" /etc/vllm-arc/IMAGE_MANIFEST' "
    "2>/dev/null \\\n"
    '  | grep -q "p74r_parent=p74q_fork_sha=$PARENT" \\\n'
    '  || { echo "R394H_PARENT_PIN_MISMATCH '
    "(need the p74q parent pin 5b724a4f)\"; exit 1; }\n"
    'docker run --rm --entrypoint /bin/bash "$IMG" -c \\\n'
    "  'grep -o \"p74r_grandparent=.*\" /etc/vllm-arc/IMAGE_MANIFEST' "
    "2>/dev/null \\\n"
    '  | grep -q "p74r_grandparent=p74p_fork_sha=$GRAND" \\\n'
    '  || { echo "R394H_GRANDPARENT_PIN_MISMATCH '
    "(need the p74p grandparent pin c95a9744)\"; exit 1; }\n"
    'docker run --rm --entrypoint /bin/bash "$IMG" -c \\\n'
    "  'grep -o \"p74r_greatgrandparent=.*\" "
    "/etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \\\n"
    '  | grep -q "p74r_greatgrandparent=p74o_fork_sha=$GREAT" \\\n'
    '  || { echo "R394H_GREATGRANDPARENT_PIN_MISMATCH '
    "(need the p74o great-grandparent pin 6281109a)\"; exit 1; }"
)

# the kit-set comment: the r413 build's needle census re-told
NEEDLE_KITCOMMENT = (
    "# THE LMC KIT SET (the stale-image refusal): the r410 adapter md5 +\n"
    "# the NEW r410 detector md5 + the unchanged HMA connector -- the r411\n"
    "# build's in-image asserts re-proved the full set (the 169 carried\n"
    "# adapter forms + 31 new adapter + 15 new detector + the count law +\n"
    "# the 20 stale forms GONE); the runner spot-checks the three files\n"
    "# the register walk itself depends on"
)
KITCOMMENT_NEW = (
    "# THE LMC KIT SET (the stale-image refusal): the r410 adapter md5 +\n"
    "# the r412 detector md5 + the unchanged HMA connector -- the r413\n"
    "# build's in-image asserts re-proved the full set (the 201 carried\n"
    "# adapter forms + 31 detector [12 carried r410 + 19 new r412] + the\n"
    "# count law + the 23 stale forms GONE); the runner spot-checks the\n"
    "# three files the register walk itself depends on"
)

# the adapter-stale echo: the r412 chain re-tell
NEEDLE_ADSTALE = "+r407+r410 converged kit did NOT land; the stale-kit arm fired)"
ADSTALE_NEW = ("+r407+r410+r412 converged kit did NOT land; the stale-kit arm "
               "fired)")

# the kit-echo block: the detector gate re-pinned + the echo re-told
NEEDLE_KITECHO = (
    'KITMD5_C=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \\\n'
    "  'md5sum "
    "/opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/"
    "lmcint/lmc_kvfmt_detector.py 2>/dev/null | cut -d\" \" -f1' "
    "2>/dev/null | head -1)\n"
    '[ "${KITMD5_C:-x}" = "$DET_MD5" ] \\\n'
    '  || { echo "R394H_LMCKIT_STALE '
    "(lmcint/lmc_kvfmt_detector.py md5='$KITMD5_C' != $DET_MD5 -- the "
    "r410 detector [the pair-row guard + the strided= announce] did NOT "
    "land; the stale-kit arm fired)\"; exit 1; }\n"
    'echo "R394H_MANIFEST_OK (p74q @ $PIN, the r411 build, p74p parent, '
    "p74o grandparent, p74n great-grandparent; the lane's installed-byte "
    "dependencies re-proven: the r383 trio + THE W13B ARM SET + THE LMC "
    "KIT SET [the r410 adapter $KIT_MD5 + the NEW r410 detector $DET_MD5 "
    '+ the HMA connector $HMA_MD5])"'
)
KITECHO_NEW = (
    'KITMD5_C=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \\\n'
    "  'md5sum "
    "/opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/"
    "lmcint/lmc_kvfmt_detector.py 2>/dev/null | cut -d\" \" -f1' "
    "2>/dev/null | head -1)\n"
    '[ "${KITMD5_C:-x}" = "$DET_MD5" ] \\\n'
    '  || { echo "R394H_LMCKIT_STALE '
    "(lmcint/lmc_kvfmt_detector.py md5='$KITMD5_C' != $DET_MD5 -- the "
    "r412 detector [the BOTH-positions guard + the dim1rec "
    "canonicalization + the form= announce] did NOT land; the stale-kit "
    "arm fired)\"; exit 1; }\n"
    'echo "R394H_MANIFEST_OK (p74r @ $PIN, the r413 build, p74q parent, '
    "p74p grandparent, p74o great-grandparent; the lane's installed-byte "
    "dependencies re-proven: the r383 trio + THE W13B ARM SET + THE LMC "
    "KIT SET [the r410 adapter $KIT_MD5 + the r412 detector $DET_MD5 "
    '+ the HMA connector $HMA_MD5])"'
)

# the presence-gate block: EXTENDED with the form tail + the r414 map gates
NEEDLE_PRESENCE = (
    "# ---- THE r43 PRESENCE GATES (NEW r394h -- the r410 fix's\n"
    "# ENGAGEMENT PROOF, read POST-CHURN where the stores/loads fired:\n"
    "# the byte-true attn-tier route the fix opened. Both announces\n"
    "# were ABSENT from all nine prior qwen4 leg banks (the convicted\n"
    "# silent fall-through route -- the r409/r409b chain); on the FIXED\n"
    "# bytes they are REQUIRED PRESENT; their absence = the fix never\n"
    "# engaged = RED, never a gate fudge) ----\n"
    "KVF=$(gcount \"\\[r43kvfmt\\] arc interleaved attn pool\")\n"
    "KVFS=$(gcount \"strided=True\")\n"
    "if [ \"${KVF:-0}\" -ge 1 ] && [ \"${KVFS:-0}\" -ge 1 ]; then\n"
    "  echo \"R394H_A_KVFMT_PRESENT_OK (the detector's [r43kvfmt] "
    "announce x$KVF + the strided=True tail x$KVFS -- the FA2 pool "
    "class ADMITTED through the extended pair-row guard: the byte-true "
    "5-D view branch ran, the convicted raw-pool fall-through route "
    "CLOSED on the fixed bytes)\"\n"
    "else\n"
    "  echo \"R394H_A_KVFMT_PRESENT: FAIL (kvfmt=$KVF strided=$KVFS -- "
    "the announce ABSENT = the fix's detector half never engaged: "
    "read the discovery window in the serve log + the kit-md5 "
    "preflight [the pinned kit is the r410 bytes])\"; "
    "GATE_FAIL=$((GATE_FAIL+1))\n"
    "fi\n"
    "XFERP=$(gcount \"\\[r43xfer\\] TWO_HS interleaved branch live\")\n"
    "if [ \"${XFERP:-0}\" -ge 1 ]; then\n"
    "  echo \"R394H_A_XFER_PRESENT_OK (the shadow's [r43xfer] announce "
    "x$XFERP -- the fork's byte-true transfer branch FIRED: the "
    "store/load rode the r43 shadow, not the stock CS path [the "
    "r409b convicted route: 0 xfer lines in 22 hand-offs])\"\n"
    "else\n"
    "  echo \"R394H_A_XFER_PRESENT: FAIL (zero [r43xfer] lines -- the "
    "shadow never fired a transfer: the route regressed or the "
    "announce latch mis-fires; read the transfer window + cell C's "
    "[fmwrap] line)\"; GATE_FAIL=$((GATE_FAIL+1))\n"
    "fi"
)
PRESENCE_NEW = (
    "# ---- THE r43 PRESENCE GATES (NEW r394h -- the fix chain's\n"
    "# ENGAGEMENT PROOF, read POST-CHURN where the stores/loads fired:\n"
    "# the byte-true attn-tier route the r410 view opened + the r412\n"
    "# guard keeps open THROUGH the register-time recovery's re-sort.\n"
    "# The [r43kvfmt] + [r43xfer] announces were ABSENT from all nine\n"
    "# prior qwen4 leg banks (the convicted silent fall-through route\n"
    "# -- the r409/r409b chain); on the FIXED bytes they are REQUIRED\n"
    "# PRESENT; their absence = the fix never engaged = RED, never a\n"
    "# gate fudge) ----\n"
    "KVF=$(gcount \"\\[r43kvfmt\\] arc interleaved attn pool\")\n"
    "KVFS=$(gcount \"strided=True\")\n"
    "if [ \"${KVF:-0}\" -ge 1 ] && [ \"${KVFS:-0}\" -ge 1 ]; then\n"
    "  echo \"R394H_A_KVFMT_PRESENT_OK (the detector's [r43kvfmt] "
    "announce x$KVF + the strided=True tail x$KVFS -- the FA2 pool "
    "class ADMITTED through the extended pair-row guard: the byte-true "
    "5-D view branch ran, the convicted raw-pool fall-through route "
    "CLOSED on the fixed bytes)\"\n"
    "else\n"
    "  echo \"R394H_A_KVFMT_PRESENT: FAIL (kvfmt=$KVF strided=$KVFS -- "
    "the announce ABSENT = the fix's detector half never engaged: "
    "read the discovery window in the serve log + the kit-md5 "
    "preflight [the pinned detector is the r412 bytes])\"; "
    "GATE_FAIL=$((GATE_FAIL+1))\n"
    "fi\n"
    "# ---- THE FORM TAIL GATE (NEW r394h -- the ninth-defect fix's\n"
    "# canonicalization ENGAGEMENT proof: the r394g banked hand-off\n"
    "# [the register-time recovery re-sorts the strided views NH\n"
    "# dim-2 -> dim-1 before discover()] makes form=dim1rec the LIVE\n"
    "# expectation on this lane: the _nh1 flag admitted the recovered\n"
    "# form + the metadata-only permute canonicalized it back [data_ptr\n"
    "# preserved] so get_num_blocks/get_block_size read 301/1152\n"
    "# through the format spec) ----\n"
    "KVFF=$(gcount \"form=dim1rec\")\n"
    "if [ \"${KVFF:-0}\" -ge 1 ]; then\n"
    "  echo \"R394H_A_FORM_PRESENT_OK (the [r43kvfmt] announce's "
    "form=dim1rec tail x$KVFF -- the register-time recovery's re-sorted "
    "dim-1 form admitted through the _nh1 flag AND canonicalized back "
    "metadata-only: the ninth defect's exact live geometry handled end "
    "to end, the store-time recovery re-runs on the same periodic law; "
    "the full announce lines are in the serve log)\"\n"
    "else\n"
    "  echo \"R394H_A_FORM_PRESENT: FAIL (form=dim1rec absent -- the "
    "r412 canonicalization never engaged on the live lane: read the "
    "[r43kvfmt] announce lines + the kit-md5 preflight [the pinned "
    "detector is the r412 bytes]; NOTE a form=dim2 tail with the rest "
    "green = the AS-HANDED class [this boot's register recovery did "
    "NOT re-sort] -- cross-read cell C + the banked r394g hand-off "
    "record before touching anything)\"; GATE_FAIL=$((GATE_FAIL+1))\n"
    "fi\n"
    "XFERP=$(gcount \"\\[r43xfer\\] TWO_HS interleaved branch live\")\n"
    "if [ \"${XFERP:-0}\" -ge 1 ]; then\n"
    "  echo \"R394H_A_XFER_PRESENT_OK (the shadow's [r43xfer] announce "
    "x$XFERP -- the fork's byte-true transfer branch FIRED: the "
    "store/load rode the r43 shadow, not the stock CS path [the "
    "r409b convicted route: 0 xfer lines in 22 hand-offs])\"\n"
    "else\n"
    "  echo \"R394H_A_XFER_PRESENT: FAIL (zero [r43xfer] lines -- the "
    "shadow never fired a transfer: the route regressed or the "
    "announce latch mis-fires; read the transfer window + cell C's "
    "[fmwrap] line)\"; GATE_FAIL=$((GATE_FAIL+1))\n"
    "fi\n"
    "# ---- THE r414 MAP GATES (NEW r394h -- the offline capture-point\n"
    "# map's two NEW discriminators, read POST-CHURN where the loads\n"
    "# fired: (a) the ONE soft path the external research synthesis\n"
    "# found = the glue _lmc_seed_write drop branch\n"
    "# [mamba_lmcache_glue.py -- warns-and-returns on a want_idx\n"
    "# mismatch, the resume seed silently DROPPED -> the mamba state\n"
    "# resumes from unseeded pages: gated ABSENT]; (b) the FALSE-PASS\n"
    "# law = the external hit rate must tick NON-ZERO (zero external\n"
    "# hits = no retrieval ever engaged = every load-side gate\n"
    "# vacuous; the r394f bank ticked 1.6-2.8% on the post-churn\n"
    "# window) ----\n"
    "SEEDDROP=$(gcount \"LMC seed mismatch\")\n"
    "if [ \"${SEEDDROP:-1}\" = \"0\" ]; then\n"
    "  echo \"R394H_A_SEEDDROP_QUIET (zero glue drop-warnings -- the "
    "_lmc_seed_write want_idx branch never fired: every retrieved "
    "mamba seed written through, the resume seeds real)\"\n"
    "else\n"
    "  echo \"R394H_A_SEEDDROP: FAIL (${SEEDDROP:-NA} drop-warning "
    "lines -- the ONE soft path the r414 map found: a seed was "
    "silently dropped and the resume reads unseeded pages = RED; read "
    "the drop window + $D/load_event_lines.txt)\"; "
    "GATE_FAIL=$((GATE_FAIL+1))\n"
    "fi\n"
    "EXTHR_OKV=0\n"
    "EXTHR1=$(docker exec $CNAME grep \"External prefix cache hit rate\" "
    "/root/serve_full.log 2>/dev/null | grep -v \"rate: 0.0%\" | head -1 "
    "|| true)\n"
    "if [ -n \"$EXTHR1\" ]; then\n"
    "  EXTHR_OKV=1\n"
    "  echo \"R394H_A_EXTHR_OK (the external hit rate ticked NON-ZERO "
    "-- a retrieval genuinely engaged, the load-side gates are "
    "NON-VACUOUS: $EXTHR1)\"\n"
    "else\n"
    "  echo \"R394H_A_EXTHR: FAIL (every External prefix cache hit "
    "rate line reads 0.0% -- the false-pass law: no external "
    "retrieval ever engaged, every load gate vacuous = RED; read "
    "$D/churn_hitrate.txt + $D/load_event_lines.txt)\"; "
    "GATE_FAIL=$((GATE_FAIL+1))\n"
    "fi"
)

# the cell-C seam comments: the fix CHAIN re-tell (r410 view + r412 guard)
NEEDLE_CELLC_SEAM = (
    "# The r410 fix's live-seam proof: the probe overlay (the committed")
CELLC_SEAM_NEW = (
    "# The fix chain's live-seam proof (the r410 view + the r412 guard): "
    "the\n# probe overlay (the committed")
NEEDLE_CELLC_FID = (
    "# ---- THE FM2/FM3 FIDELITY GATES (the r410 fix's live seam proof:")
CELLC_FID_NEW = (
    "# ---- THE FM2/FM3 FIDELITY GATES (the fix chain's live seam proof "
    "[the\n# r410 view + the r412 guard]:")

# the cell-C overlay-preflight comment: the image name re-told
NEEDLE_CELLC_IMG = "the p74q IMAGE bytes are never touched,"
CELLC_IMG_NEW = "the p74r IMAGE bytes are never touched,"

# the A/B phrase: the image name re-told
NEEDLE_ABPHRASE = "+ARC_LMC=1 on the CONVERGED kit p74q vs cell B"
ABPHRASE_NEW = "+ARC_LMC=1 on the CONVERGED kit p74r vs cell B"

EDITS = [
    (GATES_DOC_MANIFEST_OLD, GATES_DOC_MANIFEST_NEW),
    (NEEDLE_ABTHEO, GATES_DOC_ENTRIES + NEEDLE_ABTHEO),
    (NEEDLE_LAUNCH_MD5, LAUNCH_MD5_NEW),
    (NEEDLE_CONSTS, CONSTS_NEW),
    (NEEDLE_PINS_MD5, PINS_MD5_NEW),
    (NEEDLE_DOC_OVMD5, DOC_OVMD5_NEW),
    (NEEDLE_TRIO, TRIO_NEW),
    (NEEDLE_MANIFEST, MANIFEST_NEW),
    (NEEDLE_KITCOMMENT, KITCOMMENT_NEW),
    (NEEDLE_ADSTALE, ADSTALE_NEW),
    (NEEDLE_KITECHO, KITECHO_NEW),
    (NEEDLE_PRESENCE, PRESENCE_NEW),
    (NEEDLE_CELLC_SEAM, CELLC_SEAM_NEW),
    (NEEDLE_CELLC_FID, CELLC_FID_NEW),
    (NEEDLE_CELLC_IMG, CELLC_IMG_NEW),
    (NEEDLE_ABPHRASE, ABPHRASE_NEW),
]

BEGIN_LINE = (
    'echo "R394H_LMC_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG '
    "cellA=$MODELM+ARC_SPEC=3+ARC_SPEC_INDEX_SHARE=1+IEXP_W13B=1+"
    "ARC_GRAPH=1+ARC_LMC=1 (the r412 FIX KIT p74r: the BOTH-positions "
    "detector guard + the metadata-only dim1rec canonicalization + the "
    "form= announce, on the r393+r396+r398+r400+r402+r405+r407+r410 "
    "converged base) "
    "cellB=the-r386-cellA-posture(LMC-off) "
    "cellC=+the-FM2/FM3-probe-overlay(ARC_PD_LMCDIAG_DET) "
    "kv=fp8_e4m3 idx=fp8 bank=$D (the P7.7b LMCache RE-LEG: THE "
    "NINTH-DEFECT FIX PROVEN LIVE -- ALL FOUR offline prerequisites "
    "complete per the 2026-12-10 owner directive [the r414 round-trip "
    "proof 17/17 + the seam census + the capture-point map + the "
    "research synthesis] -- the CALIBRATED identity contract + THE "
    "r43 PRESENCE GATES + THE FORM/MAP GATES + THE FM2/FM3 SEAM PROOF "
    "+ the carried r394g gate set [the 11/31/11 censuses, the churn "
    'cell, the mixed arm, the LMC-off control])"'
)

VERDICT_GREEN = (
    '  echo "R394H_LMC_VERDICT GREEN GATE_FAIL=0 '
    "CELL_A=lmc_tokens_${TOKA:-NA}_mean_${ACMEAN_A:-NA}_"
    "pos1_${ACPOS1_A:-NA} "
    "CELL_B=lmcoff_tokens_${TOKB:-NA}_mean_${ACMEAN_B:-NA}_"
    "pos1_${ACPOS1_B:-NA} "
    "CHURN=cum_${CHURN_CUM:-NA}_loads_${LOADS2:-NA}_"
    "pre_${LOADS0:-NA}_seedguard_${SEEDGUARD:-NA} "
    "KVFMT=${KVF:-NA} STRIDED=${KVFS:-NA} FORM=${KVFF:-NA} "
    "XFER=${XFERP:-NA} SEEDDROP=${SEEDDROP:-NA} EXTHR=${EXTHR_OKV:-NA} "
    "CELLC=fm2_${FM2_OKN:-NA}/${FM2_TOT:-NA}_"
    "fm3_${FM3_OKN:-NA}/${FM3_TOT:-NA}_loads_${LOADS2_C:-NA} "
    "MIX=churn_${MIX_CUM:-NA}_m1loads_${MIX1_LOADS:-NA}_"
    "m2loads_${MIX2_LOADS:-NA}_arith_${PASS2_ATTN:-NA}-${MIX2_ATTN:-NA}-"
    "${MIX1_ATTN:-NA}"
    '$( [ -n "${TOKA:-}" ] && [ -n "${TOKB:-}" ] '
    "&& echo _lmc_cost_delta_$((TOKA - TOKB)) ) "
    '$(date -u +%Y-%m-%dT%H:%M:%SZ)"'
)

VERDICT_RED = (
    '  echo "R394H_LMC_VERDICT RED GATE_FAIL=$GATE_FAIL '
    "CELL_A=lmc_tokens_${TOKA:-NA}_loads_${LOADS2:-NA}_"
    "MIX_m1_${MIX1_LOADS:-NA}_m2_${MIX2_LOADS:-NA} "
    "CELL_B=lmcoff_tokens_${TOKB:-NA} "
    "KVFMT=${KVF:-NA} STRIDED=${KVFS:-NA} FORM=${KVFF:-NA} "
    "XFER=${XFERP:-NA} SEEDDROP=${SEEDDROP:-NA} EXTHR=${EXTHR_OKV:-NA} "
    "CELLC=${FM2_OKN:-NA}/${FM2_TOT:-NA}-${FM3_OKN:-NA}/${FM3_TOT:-NA} "
    '$(date -u +%Y-%m-%dT%H:%M:%SZ)"'
)

NEXT_GREEN = (
    '  echo "R394H_NEXT: the GREEN close-out (pull, bank, VERDICT + '
    "SHA256SUMS + born-redaction [the serve logs carry the "
    "mq_connect_ip class -- BOTH forms: the main-LAN + the "
    "container-bridge class the r394f/r394g banks caught by the STAGED "
    "leak_sweep re-run, the sweep is the arbiter] + the docs re-tells "
    "with the span law + the freeze chain + instruments + the banking "
    "PR) -- THE FIX-PROOF LEG'S DELIVERABLES: THE NINTH DEFECT CLOSED "
    "LIVE (the calibrated identity contract held on the clean image: "
    "pass-2 coherent + answer-identical to pass-1's OWN answer + no "
    "salad run-to-cap; the [r43kvfmt] strided=True form=dim1rec + "
    "[r43xfer] presence gates green = the byte-true route ENGAGED "
    "THROUGH the register-time recovery; the SEEDDROP quiet + the "
    "EXTHR non-zero = the r414 map gates green; cell C's FM2/FM3 "
    "markers prove the store/load byte fidelity AT THE SEAM per "
    "layer, zero capture fails; the carried r394g gate set green "
    "[the 11/31/11 censuses, the seed guard quiet, the mixed arm, "
    "the A/B delta, cell B the control]) -- then the per-lane LMC "
    "matrix per the all-MX-and-FP8 lane directive (fp8/mxfp8/mxfp4/"
    "mxk8v4 -- the r405+r407 fixes dtype-general + the r410+r412 "
    "fixes riding all lanes), then the dense qwen3.8 churn-cell load "
    "proof (the zero-ring expectation), then the NEW gemma LMC leg "
    "(the excluded-layer register census + the gemma skin law), then "
    "the multimodal + compile-lane rungs, P7.8 the faces battery, "
    "P7.8b the professionalization sweep (the 2026-12-10 directive), "
    "P7.9 cert (the WIDENED all-models precondition), P7.10 the "
    "docs-currency final phase (the LAST phase)"
    '"'
)

NEXT_RED = (
    '  echo "R394H_NEXT: read the corpora FIRST -- $D/markers.txt '
    "[the churn_class calibration line + the fm_census line + the "
    "cellC_record] + $D/churn_pass1.out + $D/churn_pass2.out + "
    "$D/serveA_final.log + $D/serveC_final.log + "
    "$D/fm_capture_lines.txt + $D/load_event_lines.txt + "
    "$D/bootC.txt + $D/ab_compare.txt -- the honest decomposition: "
    "the KVFMT/STRIDED/FORM/XFER presence FAIL = the fix never "
    "engaged (read the kit-md5 preflight + the discovery window; a "
    "form=dim2 tail = the as-handed class -- the banked r394g "
    "hand-off says the recovery re-sorts, so a dim2 tail is the "
    "ANOMALY to explain, never a gate fudge); the SEEDDROP FAIL = "
    "the glue soft path fired (a mamba seed dropped -- the resume "
    "reads unseeded pages); the EXTHR FAIL = zero external hits "
    "(the false-pass law -- no retrieval engaged, every load gate "
    "vacuous); the CHURNSCORE FAIL with a SALAD p2 = a "
    "post-transfer consumer [seam-clean cell C + score-broken "
    "names the consumer class, the r409 candidate set re-read]; "
    "the CHURNSCORE FAIL with a SALAD p1 = the BASE corrupt (the "
    "cell-B cross-read per the 2026-12-10 compare-test law); the "
    "fm2/fm3 FAIL = the seam itself (read the fails= entries + the "
    "view-ness lines); a cell-C boot death = the overlay/mount "
    "class (the preflight md5 + the knob), fix, re-leg (the honest "
    "record; the capture points name the class)"
    '"'
)


def swap(text, old, new, expect):
    n = text.count(old)
    if n != expect:
        raise SystemExit(
            f"R394H_DERIVE_FAIL: swap {old!r} count {n} != {expect}"
        )
    return text.replace(old, new)


def replace_line_starting_with(lines, prefix, new_line, expect=1):
    hits = [i for i, ln in enumerate(lines) if ln.startswith(prefix)]
    if len(hits) != expect:
        raise SystemExit(
            f"R394H_DERIVE_FAIL: line prefix {prefix!r} count "
            f"{len(hits)} != {expect}"
        )
    for i in hits:
        lines[i] = new_line
    return lines


def main():
    path = os.path.join(ROOT, SRC)
    with open(path, "rb") as fh:
        raw = fh.read()
    if b"\r" in raw:
        raise SystemExit("R394H_DERIVE_FAIL: CR bytes in the r394g source")
    src_text = raw.decode("utf-8")
    src_md5 = hashlib.md5(raw).hexdigest()
    if src_md5 != R394G_MD5:
        raise SystemExit(
            f"R394H_DERIVE_FAIL: r394g md5 {src_md5} != {R394G_MD5}"
        )

    text = src_text
    # global count-asserted swaps (before the header cut so the
    # carried gates doc + risks note + launch recipe carry the new tags)
    text = swap(text, "R394G_", "R394H_", 298)
    text = swap(text, "r394g", "r394h", 25)
    text = swap(text, "IMG=vllm-arc:v0.30.0-b70-p74q",
                "IMG=vllm-arc:v0.30.0-b70-p74r", 1)
    text = swap(text, "CNAME=arc-p74q", "CNAME=arc-p74r", 1)
    text = swap(text, "r394h_lmc_releg_p74q", "r394h_lmc_releg_p74r", 4)

    # the narrative-header replace: ONLY the story block before the
    # carried gates doc (the gates doc + THE HONEST-RISKS NOTE + the W14
    # discipline are carried bytes; the launch recipe is needle-edited)
    if text.count(GATES_DOC_ANCHOR) != 1:
        raise SystemExit("R394H_DERIVE_FAIL: the gates-doc anchor is not unique")
    idx = text.index(GATES_DOC_ANCHOR)
    text = HEADER_TOP + text[idx:]

    # the count-asserted needle edits
    for needle, repl in EDITS:
        n = text.count(needle)
        if n != 1:
            raise SystemExit(
                f"R394H_DERIVE_FAIL: needle count {n} != 1 for "
                f"{needle[:60]!r}..."
            )
        text = text.replace(needle, repl)

    # the full-line replaces
    lines = text.split("\n")
    lines = replace_line_starting_with(
        lines, 'echo "R394H_LMC_BEGIN', BEGIN_LINE
    )
    lines = replace_line_starting_with(
        lines, '  echo "R394H_LMC_VERDICT GREEN', VERDICT_GREEN
    )
    lines = replace_line_starting_with(
        lines, '  echo "R394H_LMC_VERDICT RED', VERDICT_RED
    )
    # the two NEXT lines in order: the GREEN branch first, the RED branch
    hits = [i for i, ln in enumerate(lines) if ln.startswith('  echo "R394H_NEXT:')]
    if len(hits) != 2:
        raise SystemExit(
            f"R394H_DERIVE_FAIL: NEXT line count {len(hits)} != 2"
        )
    lines[hits[0]] = NEXT_GREEN
    lines[hits[1]] = NEXT_RED
    text = "\n".join(lines)

    # the honest census gates: the residual p74q references must be
    # exactly the 10 legitimate parent-chain mentions (the header's
    # build-chain narrative x3, the manifest entry, the CONSTS pin
    # comment, the manifest gate grep+echo, the TRIO chain x2, the
    # kit echo) -- printed for the derivation record; any drift = a
    # missed needle
    p74q_lines = [ln for ln in text.split("\n") if "p74q" in ln]
    if len(p74q_lines) != 10:
        raise SystemExit(
            "R394H_DERIVE_FAIL: residual p74q lines "
            f"{len(p74q_lines)} != 10 (each must be a legitimate "
            "parent-chain mention):\n" + "\n".join(p74q_lines)
        )

    out_path = os.path.join(ROOT, OUT)
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    with open(out_path, "rb") as fh:
        out_md5 = hashlib.md5(fh.read()).hexdigest()

    diff = difflib.unified_diff(
        src_text.splitlines(keepends=True),
        text.splitlines(keepends=True),
        fromfile="r394g_lmc_releg_p74q.sh (as-run)",
        tofile="r394h_lmc_releg_p74r.sh",
    )
    dpath = os.path.join(ROOT, DIFF)
    os.makedirs(os.path.dirname(dpath), exist_ok=True)
    with open(dpath, "w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(diff)

    print("R394H_RUNNER_OK")
    print(f"  runner md5={out_md5} lines={len(text.splitlines())}")
    print("  residual p74q lines (the parent-pin mentions):")
    for ln in p74q_lines:
        print(f"    {ln.strip()[:100]}")
    print(f"  derivation diff: {DIFF}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
