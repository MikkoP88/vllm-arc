#!/usr/bin/env python3
"""r394g - the re-leg runner generator (derived from the r394f as-run).

The r394g leg proves the r410 eighth-defect fix LIVE on the p74q image
(the r411 build = p74p + the 2-file lmcint kit overlay of the 5b724a4f
content commit: the FA2 pool-class byte-true 5-D view + the fail-loud
unknown-class refusal + the detector pair-row guard). This tool derives
the runner from the r394f as-run runner (the leg whose honest RED
located the eighth defect) by:

  - global count-asserted swaps: the R394F_ gate tag -> R394G_, the bank
    dir p77_r394f_lmc_releg -> p77_r394g_lmc_releg, the runner name,
    the IMG/CNAME image pins;
  - the NARRATIVE header replace (only the story block before the
    carried gates doc -- the gates doc, THE HONEST-RISKS NOTE, and the
    W14 discipline are CARRIED bytes, post-swap; the launch recipe is
    needle-EXTENDED with the overlay ship, not dropped);
  - count-asserted needle edits: the p74q manifest quintet + the NEW
    detector kit gate, the constants re-pin (PIN/PARENT/GRAND/GREAT/
    KIT_MD5 + the NEW DET_MD5), the cell-C overlay pins + preflight,
    the CALIBRATED identity-contract rewrite of the churn + mixed-source
    score gates (the r409b greedy-divergence finding: answer-IDENTITY,
    never the known-answer literal), the r43 presence gates, the
    cell-C FM2/FM3 probe block, the A/B phrase;
  - full-line replaces: the BEGIN echo, the verdict lines (+ the
    KVFMT/XFER/CELLC fields), the two NEXT lines.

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
SRC = os.path.join("tools", "ar", "r394f_lmc_releg_p74p.sh")
OUT = os.path.join("tools", "ar", "r394g_lmc_releg_p74q.sh")
DIFF = os.path.join("tools", "ar", "r394g_overlays",
                    "DERIVATION-r394g_lmc_releg_p74q.sh.diff")

R394F_MD5 = "1fd9162a7176d5ed30c6a3472287971f"
OVERLAY_DET_MD5 = "43267e9ec8f83193596c025701f1ac47"

# ---------------------------------------------------------------------------
# the narrative header (everything before the carried gates doc)
# ---------------------------------------------------------------------------
HEADER_TOP = r'''#!/bin/bash
# r394g_lmc_releg_p74q.sh -- THE P7.7b LMCache RE-LEG (THE EIGHTH-DEFECT
# FIX PROOF) on the p74q CONVERGED IMAGE (the r411 build = p74p + the
# 2-FILE lmcint kit overlay of the 5b724a4f content commit [PR #395,
# the r410 fix]: the FA2 pool-class byte-true 5-D view taught to
# _arc_attn_pool_view + the fail-loud refusal for unknown classes +
# the detector pair-row guard extension -- the ONLY vllm_gaudi bytes
# that differ from the p74p content commit c95a9744).
#
# THE STORY: the seventh register->load mechanical era closed at r394f
# (seven defects, all fixed, the load fired x2 and the workers
# survived) -- and the EIGHTH defect surfaced one step further: the
# retrieved-CONTENT class (the pass-2 LMC-loaded record total
# multilingual salad from token 1 while every load instrument stayed
# green). The r409/r409b chain convicted the TRANSFER ROUTE: the
# byte-true r43 machinery NEVER ENGAGED on any qwen4 leg (22/22 raw
# pools fell through the silent `return t`, shadow=False, the stock
# CS-format discovery mapping the wrong layout -- self-consistent
# store/load over bytes the kernel never reads). The r410 fix taught
# the adapter the FA2 pool class's byte-true 5-D view (17/17
# construction proof on the exact r409b geometry), the p74q image
# built green on the first attempt (18/18 in-image asserts, r411).
# THIS LEG proves the fix LIVE, end to end.
#
# THE CONTRACT (four legs, the honest expected shape GREEN GATE_FAIL=0):
#   1. THE CHURN CELL with the CALIBRATED identity contract (cell A,
#      the CLEAN image): pass 1 store -> CHURN to LRU eviction ->
#      pass 2 local hit 0, external full, THE LOAD FIRES -> the
#      score contract: BOTH records coherent by the script-class bands
#      + answer(pass-2) == answer(pass-1's OWN answer) + pass-2 did
#      NOT run to the 512 cap. The KNOWN ANSWER 1400 is demoted to
#      BANKED secondary evidence per the r409b greedy-divergence
#      finding (the native record answered 1001 on the r409b leg and
#      1001==1001 is load-faithful GREEN -- the contract gates
#      answer-IDENTITY, never the literal). The byte comparison stays
#      BANKED never gated (the twice-confirmed not-bit-exact law).
#      The carried MIXED-SOURCE ARM (the #4247 class probe, the same
#      probe file) gates the SAME calibrated contract: the native
#      anchor + the mixed record coherent + answer(MIX2) == answer
#      (churn1's OWN) + no run-to-cap; its 1400 figures demoted with
#      the churn cell's (a coherent native 1001 boot would false-red
#      a literal gate -- the exact r409b class).
#   2. THE r43 PRESENCE GATES (cell A): the [r43kvfmt] announce with
#      its strided=True tail + the [r43xfer] TWO_HS branch announce --
#      both ABSENT from all nine prior qwen4 leg banks (the convicted
#      route); on the fixed bytes they are REQUIRED PRESENT. Their
#      absence = the fix never engaged = RED, never a gate fudge.
#   3. CELL C -- THE FM2/FM3 SEAM PROBE: a SEPARATE boot carrying the
#      probe overlay (the committed detector bytes + the appended
#      capture block, md5-gated) mounted container-layer via the
#      serve script's ARC_PD_LMCDIAG_DET knob (the r409b mechanism,
#      probe-proven live). The wrap ADDS capture, never behavior;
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
# the presence gates (KVFMT/XFER); the seam scramble class -> cell C's
# [fm2]/[fm3] per-layer eq + fails entries; the probe-instrument class
# -> the [fmcap] capture-fail lines (gated); the base-corruption class
# -> cell B's carried LMC-absence + battery gates; the known-answer
# divergence class -> the churn_class + mix_class calibration lines
# (banked in markers.txt) + the banked 1400 figures as secondary
# evidence; the
# seed-sizing class -> the r407 seed-guard pass-by-absence (carried,
# cell A) + the cell-C re-read.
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

GATES_DOC_ANCHOR = "# Gates (GATE_FAIL is a count; R394G_LMC_VERDICT GREEN = zero):"

# ---------------------------------------------------------------------------
# the count-asserted needle edits (post-swap text; every needle exactly once)
# ---------------------------------------------------------------------------

# the gates-doc MANIFEST entry: re-told to the p74q quintet + the 2-file kit
GATES_DOC_MANIFEST_OLD = """#   R394G_MANIFEST_OK     the p74p manifest quintet (fork_sha
#                         c95a9744 / built_by=r408 / p74o parent
#                         6281109a / p74n grandparent 9e0cbbe1 /
#                         p74m great-grandparent 9f644424) + the
#                         installed
#                         FORM pins (the r383 trio + THE W13B ARM SET)
#                         + THE LMC KIT SET (the converged adapter md5
#                         7454b639 +
#                         the unchanged HMA connector -- the stale-
#                         image refusal)
"""
GATES_DOC_MANIFEST_NEW = """#   R394G_MANIFEST_OK     the p74q manifest quintet (fork_sha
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

# the new gate doc entries, inserted before the ABTHEO entry
NEEDLE_ABTHEO = (
    "#   R394G_ABTHEO_OK       the A/B record (pool delta + the acceptance"
)
GATES_DOC_ENTRIES = """#   R394G_OVERLAY_OK      the cell-C probe kit preflight (the
#                         overlay at its derivation md5 43267e9e, in
#                         place at $R/r394g/ before the cell-C boot:
#                         the committed detector bytes + the appended
#                         capture block and NOTHING else)
#   R394G_A_KVFMT_PRESENT_OK   the fix's detector half ENGAGED (the
#                         [r43kvfmt] announce + the strided=True tail
#                         in the cell-A serve log -- the FA2 pool
#                         class admitted through the pair-row guard;
#                         ABSENT on all nine prior qwen4 legs = the
#                         convicted route; REQUIRED PRESENT here)
#   R394G_A_XFER_PRESENT_OK    the fix's transfer half ENGAGED (the
#                         [r43xfer] TWO_HS branch announce -- the
#                         store/load rode the byte-true r43 shadow,
#                         never the stock CS path)
#   R394G_C_*             cell C (the FM2/FM3 probe boot): the wrap
#                         installed OVER the shadow (shadow=True,
#                         post-wheel-hook) + every store transfer
#                         [fm2 D2H] and every load transfer [fm3 H2D]
#                         byte-true per layer (layers=11/11
#                         views=11/11, zero capture fails) -- the
#                         r410 fix's live seam proof; the identity
#                         contract re-runs under the probe as the
#                         cross-check (its re-fired gate lines are
#                         cell C's; the LEG's contract gates are
#                         cell A's)
#                         NOTE: the churn-cell score gate carries the
#                         r394g CALIBRATED identity contract
#                         (script-class bands + answer-identity +
#                         the 512-cap term; the known-answer 1400
#                         demoted to banked secondary evidence per
#                         the r409b greedy-divergence finding)
"""

# the launch recipe: needle-EXTENDED with the overlay ship (never dropped)
LAUNCH_OLD = r'''#   local:  scp tools/ar/r394g_lmc_releg_p74q.sh <rig>:/root/build/
#           (the ship + the launch NEVER one ssh call -- the
#            ssh-ship-race law; md5 verify both sides)
#   ssh rig: md5sum /root/build/r394g_lmc_releg_p74q.sh   # == the
#             local md5; and /root/build/serve_arc_b70.sh == c02fa7a2
#   ssh rig: mkdir -p /root/build/p77_r394g_lmc_releg
#   ssh rig: nohup setsid bash /root/build/r394g_lmc_releg_p74q.sh \
#     > /root/build/p77_r394g_lmc_releg/leg.log 2>&1 &'''
LAUNCH_NEW = r'''#   local:  scp tools/ar/r394g_overlays/r394g_probe_det.py <rig>:/root/build/r394g/
#   local:  scp tools/ar/r394g_lmc_releg_p74q.sh <rig>:/root/build/
#           (each ship + the launch NEVER one ssh call -- the
#            ssh-ship-race law; md5 verify both sides)
#   ssh rig: md5sum /root/build/r394g/r394g_probe_det.py  # 43267e9e...
#   ssh rig: md5sum /root/build/r394g_lmc_releg_p74q.sh   # == the
#             local md5; and /root/build/serve_arc_b70.sh == c02fa7a2
#   ssh rig: mkdir -p /root/build/r394g /root/build/p77_r394g_lmc_releg
#   ssh rig: nohup setsid bash /root/build/r394g_lmc_releg_p74q.sh \
#     > /root/build/p77_r394g_lmc_releg/leg.log 2>&1 &'''

# the constants quintet: re-pinned to the p74q chain + the NEW DET_MD5
NEEDLE_CONSTS = (
    "PIN=c95a9744eddb61184c7d3530bd8e1e24491ee8a5      "
    "# p74p (the r408 build)\n"
    "PARENT=6281109abd73a764179be7429bb4136c20d39298   # p74o\n"
    "GRAND=9e0cbbe10dbe9c635cfd5b861c141529a06671e8   # p74n\n"
    "GREAT=9f64442479d0bea3efdcfd8b4abb4f010683e9fd   # p74m\n"
    "KIT_MD5=7454b6392fc3825c4317a7a6e44d6d2b         "
    "# the CONVERGED kit adapter (r393+r396+r398+r400+r402+r405+r407)"
)
CONSTS_NEW = (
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

# the overlay pins, appended after the HMA pin (the r409b PINS pattern)
NEEDLE_HMA = (
    "HMA_MD5=8348b5bbf3d1ea1d318594d2e7740ccf          "
    "# the unchanged HMA connector"
)
PINS = (
    "\n"
    "OVERLAY_DET=$R/r394g/r394g_probe_det.py  # the cell-C FM2/FM3\n"
    "                        # probe overlay (the committed detector\n"
    "                        # bytes + the appended capture block;\n"
    "                        # container-layer bind, the image bytes\n"
    "                        # never touched)\n"
    "OVERLAY_DET_MD5=43267e9ec8f83193596c025701f1ac47"
)

# the trio comment: the overlay-era history line re-told
NEEDLE_TRIO = (
    "# trio verbatim (unchanged bytes -- the p74m/p74n/p74o/p74p "
    "overlays touched only\n"
    "# the kit adapter)"
)
TRIO_NEW = (
    "# trio verbatim (unchanged bytes -- the p74m/p74n/p74o/p74p/p74q\n"
    "# overlays touched only the lmcint kit [p74q: the adapter + the\n"
    "# detector])"
)

# the manifest quintet gates: re-pinned to p74q / r411 / the p74p chain
NEEDLE_MANIFEST = (
    'docker run --rm --entrypoint /bin/bash "$IMG" -c \\\n'
    "  'grep -o \"p74p_fork_sha=.*\" /etc/vllm-arc/IMAGE_MANIFEST' "
    "2>/dev/null \\\n"
    '  | grep -q "p74p_fork_sha=$PIN" \\\n'
    '  || { echo "R394G_MANIFEST_STALE '
    "(no p74p_fork_sha=$PIN -- not the r408 build)\"; exit 1; }\n"
    'docker run --rm --entrypoint /bin/bash "$IMG" -c \\\n'
    "  'grep -o \"p74p_built_by=.*\" /etc/vllm-arc/IMAGE_MANIFEST' "
    "2>/dev/null \\\n"
    '  | grep -q "p74p_built_by=r408" \\\n'
    '  || { echo "R394G_NOT_THE_R408_BUILD"; exit 1; }\n'
    'docker run --rm --entrypoint /bin/bash "$IMG" -c \\\n'
    "  'grep -o \"p74p_parent=.*\" /etc/vllm-arc/IMAGE_MANIFEST' "
    "2>/dev/null \\\n"
    '  | grep -q "p74p_parent=p74o_fork_sha=$PARENT" \\\n'
    '  || { echo "R394G_PARENT_PIN_MISMATCH '
    "(need the p74o parent pin 6281109a)\"; exit 1; }\n"
    'docker run --rm --entrypoint /bin/bash "$IMG" -c \\\n'
    "  'grep -o \"p74p_grandparent=.*\" /etc/vllm-arc/IMAGE_MANIFEST' "
    "2>/dev/null \\\n"
    '  | grep -q "p74p_grandparent=p74n_fork_sha=$GRAND" \\\n'
    '  || { echo "R394G_GRANDPARENT_PIN_MISMATCH '
    "(need the p74n grandparent pin 9e0cbbe1)\"; exit 1; }\n"
    'docker run --rm --entrypoint /bin/bash "$IMG" -c \\\n'
    "  'grep -o \"p74p_greatgrandparent=.*\" "
    "/etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \\\n"
    '  | grep -q "p74p_greatgrandparent=p74m_fork_sha=$GREAT" \\\n'
    '  || { echo "R394G_GREATGRANDPARENT_PIN_MISMATCH '
    "(need the p74m great-grandparent pin 9f644424)\"; exit 1; }"
)
MANIFEST_NEW = (
    'docker run --rm --entrypoint /bin/bash "$IMG" -c \\\n'
    "  'grep -o \"p74q_fork_sha=.*\" /etc/vllm-arc/IMAGE_MANIFEST' "
    "2>/dev/null \\\n"
    '  | grep -q "p74q_fork_sha=$PIN" \\\n'
    '  || { echo "R394G_MANIFEST_STALE '
    "(no p74q_fork_sha=$PIN -- not the r411 build)\"; exit 1; }\n"
    'docker run --rm --entrypoint /bin/bash "$IMG" -c \\\n'
    "  'grep -o \"p74q_built_by=.*\" /etc/vllm-arc/IMAGE_MANIFEST' "
    "2>/dev/null \\\n"
    '  | grep -q "p74q_built_by=r411" \\\n'
    '  || { echo "R394G_NOT_THE_R411_BUILD"; exit 1; }\n'
    'docker run --rm --entrypoint /bin/bash "$IMG" -c \\\n'
    "  'grep -o \"p74q_parent=.*\" /etc/vllm-arc/IMAGE_MANIFEST' "
    "2>/dev/null \\\n"
    '  | grep -q "p74q_parent=p74p_fork_sha=$PARENT" \\\n'
    '  || { echo "R394G_PARENT_PIN_MISMATCH '
    "(need the p74p parent pin c95a9744)\"; exit 1; }\n"
    'docker run --rm --entrypoint /bin/bash "$IMG" -c \\\n'
    "  'grep -o \"p74q_grandparent=.*\" /etc/vllm-arc/IMAGE_MANIFEST' "
    "2>/dev/null \\\n"
    '  | grep -q "p74q_grandparent=p74o_fork_sha=$GRAND" \\\n'
    '  || { echo "R394G_GRANDPARENT_PIN_MISMATCH '
    "(need the p74o grandparent pin 6281109a)\"; exit 1; }\n"
    'docker run --rm --entrypoint /bin/bash "$IMG" -c \\\n'
    "  'grep -o \"p74q_greatgrandparent=.*\" "
    "/etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \\\n"
    '  | grep -q "p74q_greatgrandparent=p74n_fork_sha=$GREAT" \\\n'
    '  || { echo "R394G_GREATGRANDPARENT_PIN_MISMATCH '
    "(need the p74n great-grandparent pin 9e0cbbe1)\"; exit 1; }"
)

# the KIT SET: the NEW third kit gate (the detector md5) + the re-told echo
NEEDLE_KITECHO = (
    'echo "R394G_MANIFEST_OK (p74p @ $PIN, the r408 build, p74o parent, '
    "p74n grandparent, p74m great-grandparent; the lane's installed-byte "
    "dependencies re-proven: the r383 trio + THE W13B ARM SET + THE LMC "
    "KIT SET [the converged adapter $KIT_MD5 + the HMA connector "
    '$HMA_MD5])"'
)
KITECHO_NEW = (
    'KITMD5_C=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \\\n'
    "  'md5sum "
    "/opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/"
    "lmcint/lmc_kvfmt_detector.py 2>/dev/null | cut -d\" \" -f1' "
    "2>/dev/null | head -1)\n"
    '[ "${KITMD5_C:-x}" = "$DET_MD5" ] \\\n'
    '  || { echo "R394G_LMCKIT_STALE '
    "(lmcint/lmc_kvfmt_detector.py md5='$KITMD5_C' != $DET_MD5 -- the "
    "r410 detector [the pair-row guard + the strided= announce] did NOT "
    "land; the stale-kit arm fired)\"; exit 1; }\n"
    'echo "R394G_MANIFEST_OK (p74q @ $PIN, the r411 build, p74p parent, '
    "p74o grandparent, p74n great-grandparent; the lane's installed-byte "
    "dependencies re-proven: the r383 trio + THE W13B ARM SET + THE LMC "
    "KIT SET [the r410 adapter $KIT_MD5 + the NEW r410 detector $DET_MD5 "
    '+ the HMA connector $HMA_MD5])"'
)

# the kit-set comment + the adapter-stale echo: the r410 re-tells
NEEDLE_KITCOMMENT = (
    "# THE LMC KIT SET (the stale-image refusal): the converged adapter md5 +\n"
    "# the unchanged HMA connector -- the r408 build's in-image asserts\n"
    "# re-proved the full set (the 169-form needles + the 16 stale forms GONE);\n"
    "# the runner spot-checks the two files the register walk itself depends on"
)
KITCOMMENT_NEW = (
    "# THE LMC KIT SET (the stale-image refusal): the r410 adapter md5 +\n"
    "# the NEW r410 detector md5 + the unchanged HMA connector -- the r411\n"
    "# build's in-image asserts re-proved the full set (the 169 carried\n"
    "# adapter forms + 31 new adapter + 15 new detector + the count law +\n"
    "# the 20 stale forms GONE); the runner spot-checks the three files\n"
    "# the register walk itself depends on"
)
NEEDLE_ADSTALE = "+r407 converged kit did NOT land; the stale-kit arm fired)"
ADSTALE_NEW = "+r407+r410 converged kit did NOT land; the stale-kit arm fired)"

# the overlay preflight, inserted before the W14-stop comment
NEEDLE_W14STOP = "# ---- W14 stop (owns host port 8000; stopped, never killed) ----"
PREFLIGHT = (
    "# ---- THE r394g OVERLAY PREFLIGHT (the cell-C probe vehicle: the\n"
    "# derived file must be in place at its derivation md5 BEFORE the\n"
    "# cell-C boot -- the docker file-bind on a missing source\n"
    "# auto-creates an EMPTY DIR and the boot dies loud [the\n"
    "# rig-model-dir-names law]; the p74q IMAGE bytes are never touched,\n"
    "# every image-side gate below still runs against the image) ----\n"
    "OMD=$(md5sum \"$OVERLAY_DET\" 2>/dev/null | cut -d' ' -f1)\n"
    'if [ "$OMD" = "$OVERLAY_DET_MD5" ]; then\n'
    '  echo "R394G_OVERLAY_OK (the probe kit in place: detector $OMD '
    "-- container-layer bind over the installed detector path, the "
    'image bytes untouched)"\n'
    "else\n"
    '  echo "R394G_OVERLAY: FAIL (detector=$OMD want=$OVERLAY_DET_MD5 '
    "-- ship tools/ar/r394g_overlays/r394g_probe_det.py to $R/r394g/ "
    "first, md5-verified, in its own ssh call; the cell-C boot will "
    "die loud on the missing bind without it)\"; "
    'GATE_FAIL=$((GATE_FAIL+1))\n'
    "fi\n\n"
)

# the CALIBRATED identity contract: the churn score gate rewrite
NEEDLE_SCORE = (
    "  # THE SCORE-LEVEL IDENTITY GATE (the r404 audit law F.1,\n"
    "  # twice-confirmed upstream: the canon Caveat \"Generation is not\n"
    "  # bit-exact between a cached and a fresh run: GDN backends do not\n"
    "  # support vLLM's batch-invariant mode. Validate with a score-level\n"
    "  # comparison, not a token-level diff\" + the upstream XPU CI lane\n"
    "  # #7186 \"On XPU, full and cached prefill can choose different\n"
    "  # greedy tokens. RR_COMPARE_COMPLETIONS: 0\"). The probe's KNOWN\n"
    "  # ANSWER: the manifest carries 1400 items -- BOTH records must\n"
    "  # carry it (the banked r394c pass-2 record proves the ground\n"
    "  # truth; the 512 cap lets the native reasoning COMPLETE). The\n"
    "  # nan canary gates each pass separately; the salad gate is the\n"
    "  # LMC record's run to the cap. The BYTE comparison is BANKED,\n"
    "  # never gated (the r394c CHURNIDENT record: native-under-churn\n"
    "  # diverges on this 8K probe class with loads=0).\n"
    "  P1C=$(grep -m1 \"^CHURN1_FULL\" \"$D/churn_pass1.out\" 2>/dev/null "
    "|| true)\n"
    "  P2C=$(grep -m1 \"^CHURN2_FULL\" \"$D/churn_pass2.out\" 2>/dev/null "
    "|| true)\n"
    "  if [ \"$P1C\" = \"CHURN1_FULL${P2C#CHURN2_FULL}\" ]; then\n"
    "    echo \"churn_identity: BYTE-IDENTICAL (the strongest signal -- "
    "banked, never gated)\" | tee -a \"$D/markers.txt\"\n"
    "  else\n"
    "    echo \"churn_identity: byte-diverged (BANKED never gated -- the "
    "twice-confirmed not-bit-exact law; native='$P1C' lmc='$P2C')\" | "
    "tee -a \"$D/markers.txt\"\n"
    "  fi\n"
    "  CT1C=$(grep -m1 \"^CHURN1_OK\" \"$D/churn_pass1.out\" 2>/dev/null "
    "| grep -o \"completion_tokens [0-9]*\" | cut -d' ' -f2 || true)\n"
    "  CT2C=$(grep -m1 \"^CHURN2_OK\" \"$D/churn_pass2.out\" 2>/dev/null "
    "| grep -o \"completion_tokens [0-9]*\" | cut -d' ' -f2 || true)\n"
    "  echo \"churn_completion_tokens: native=$CT1C lmc=$CT2C (BANKED -- "
    "lengths may differ natively; the salad gate is the lmc run to the "
    "512 cap)\" | tee -a \"$D/markers.txt\"\n"
    "  S1C=$(printf '%s\\n' \"$P1C\" | grep -c \"1400\" || true)\n"
    "  S2C=$(printf '%s\\n' \"$P2C\" | grep -c \"1400\" || true)\n"
    "  SCOREOK=1\n"
    "  [ -n \"$P1C\" ] || SCOREOK=0\n"
    "  [ -n \"$P2C\" ] || SCOREOK=0\n"
    "  [ \"${S1C:-0}\" -ge 1 ] || SCOREOK=0\n"
    "  [ \"${S2C:-0}\" -ge 1 ] || SCOREOK=0\n"
    "  [ \"${CT2C:-0}\" != \"512\" ] || SCOREOK=0\n"
    "  if [ \"$SCOREOK\" = \"1\" ]; then\n"
    "    echo \"R394G_A_CHURNSCORE_OK (the score-level identity contract "
    "held: the native record carries the KNOWN ANSWER 1400, the "
    "LMC-served record carries it, no salad run -- the loaded "
    "attn+idx+mamba rows preserved the ANSWER through the external "
    "path; the byte comparison banked per the twice-confirmed "
    "not-bit-exact law)\"\n"
    "  else\n"
    "    echo \"R394G_A_CHURNSCORE: FAIL (score-level identity broke: "
    "native_1400='${S1C:-0}' lmc_1400='${S2C:-0}' lmc_ct='$CT2C' -- the "
    "loaded rows corrupted the ANSWER or salad = RED; read "
    "$D/churn_pass1.out $D/churn_pass2.out)\"; "
    "GATE_FAIL=$((GATE_FAIL+1))\n"
    "  fi"
)

# the embedded calibration script (single-quoted -c body: NO single
# quotes inside -- the quote char is built via chr(39); ASCII-digit
# answer runs only)
PY_CAL = """import sys, unicodedata
def extract(line):
    i = line.find("FULL ")
    s = line[i + 5:] if i >= 0 else line
    q = chr(39)
    if s.startswith(q):
        s = s[1:]
    if s.endswith(q):
        s = s[:-1]
    return s
def sclass(ch):
    o = ord(ch)
    if o < 128:
        return "A"
    try:
        name = unicodedata.name(ch)
    except ValueError:
        return "O"
    if "LATIN" in name:
        return "L"
    for k in ("CJK", "HIRAGANA", "KATAKANA", "HANGUL", "YI", "TANGUT"):
        if k in name:
            return "C"
    for k, tag in (("ARABIC", "R"), ("CYRILLIC", "Y"),
                   ("GREEK", "G"), ("HEBREW", "H")):
        if k in name:
            return tag
    for k in ("THAI", "LAO", "DEVANAGARI"):
        if k in name:
            return "T"
    return "O"
def metrics(text):
    seq = []
    for ch in text:
        s = sclass(ch)
        if s != "A":
            seq.append(s)
    trans = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
    return len(seq), len(set(seq)), trans
def answer(text):
    best = None
    cur = ""
    for ch in text:
        if "0" <= ch <= "9":
            cur = cur + ch
        else:
            if cur:
                best = cur
            cur = ""
    if cur:
        best = cur
    return best
p1 = extract(sys.argv[1] if len(sys.argv) > 1 else "")
p2 = extract(sys.argv[2] if len(sys.argv) > 2 else "")
n1, d1, t1 = metrics(p1)
n2, d2, t2 = metrics(p2)
c1 = t1 < 8 and d1 <= 2
c2 = t2 < 8 and d2 <= 2
a1 = answer(p1)
a2 = answer(p2)
ct2 = sys.argv[3] if len(sys.argv) > 3 else ""
tag = sys.argv[4] if len(sys.argv) > 4 else "churn_class"
ok = (c1 and c2 and a1 is not None and a1 == a2
      and ct2 != "" and ct2 != "512")
def fmt(tag, n, d, t, c, a):
    return (tag + " nonascii=" + str(n) + " distinct=" + str(d)
            + " trans=" + str(t)
            + " class=" + ("coherent" if c else "SALAD")
            + " answer=" + str(a))
print(tag + ": "
      + fmt("p1", n1, d1, t1, c1, a1) + " | "
      + fmt("p2", n2, d2, t2, c2, a2)
      + " | p2_ct=" + ct2
      + " | contract=" + ("HELD" if ok else "BROKEN"))
sys.exit(0 if ok else 1)"""

SCORE_NEW = (
    "  # THE SCORE-LEVEL IDENTITY GATE, r394g-CALIBRATED (the r404 audit\n"
    "  # law F.1 + the r409b greedy-divergence finding): the contract is\n"
    "  # CLASS + ANSWER-IDENTITY, never the known-answer literal -- the\n"
    "  # native pass-1 record on this probe class answered 1400 (r394f)\n"
    "  # and 1001 (r409b: the coherent greedy-divergence class upstream\n"
    "  # XPU CI tolerates by disabling completion comparison), so the\n"
    "  # load-faithful proof is: BOTH records COHERENT by the CALIBRATED\n"
    "  # script-class detector + answer(pass-2) == answer(pass-1's OWN\n"
    "  # answer) + pass-2 did NOT run to the 512 cap (the salad\n"
    "  # run-to-cap signature). THE CLASS DETECTOR is calibrated on the\n"
    "  # four banked records (the replay-band law: bands from full\n"
    "  # populations, ZERO overlap): coherent == (script transitions\n"
    "  # < 8 AND distinct non-ascii script classes <= 2) -- the\n"
    "  # coherent pair 0/1 transitions with <=1 distinct class, the\n"
    "  # salad pair 31/32 transitions with 5 distinct classes. The\n"
    "  # KNOWN ANSWER 1400 figures stay BANKED secondary evidence; the\n"
    "  # BYTE comparison stays BANKED, never gated (the twice-confirmed\n"
    "  # not-bit-exact law).\n"
    "  P1C=$(grep -m1 \"^CHURN1_FULL\" \"$D/churn_pass1.out\" 2>/dev/null "
    "|| true)\n"
    "  P2C=$(grep -m1 \"^CHURN2_FULL\" \"$D/churn_pass2.out\" 2>/dev/null "
    "|| true)\n"
    "  if [ \"$P1C\" = \"CHURN1_FULL${P2C#CHURN2_FULL}\" ]; then\n"
    "    echo \"churn_identity: BYTE-IDENTICAL (the strongest signal -- "
    "banked, never gated)\" | tee -a \"$D/markers.txt\"\n"
    "  else\n"
    "    echo \"churn_identity: byte-diverged (BANKED never gated -- the "
    "twice-confirmed not-bit-exact law; native='$P1C' lmc='$P2C')\" | "
    "tee -a \"$D/markers.txt\"\n"
    "  fi\n"
    "  CT1C=$(grep -m1 \"^CHURN1_OK\" \"$D/churn_pass1.out\" 2>/dev/null "
    "| grep -o \"completion_tokens [0-9]*\" | cut -d' ' -f2 || true)\n"
    "  CT2C=$(grep -m1 \"^CHURN2_OK\" \"$D/churn_pass2.out\" 2>/dev/null "
    "| grep -o \"completion_tokens [0-9]*\" | cut -d' ' -f2 || true)\n"
    "  echo \"churn_completion_tokens: native=$CT1C lmc=$CT2C (BANKED -- "
    "lengths may differ natively; the 512-cap term is the contract's "
    "third leg)\" | tee -a \"$D/markers.txt\"\n"
    "  S1C=$(printf '%s\\n' \"$P1C\" | grep -c \"1400\" || true)\n"
    "  S2C=$(printf '%s\\n' \"$P2C\" | grep -c \"1400\" || true)\n"
    "  echo \"churn_known_answer_1400: native=${S1C:-0} lmc=${S2C:-0} "
    "(BANKED secondary evidence, never gated -- the r409b "
    "greedy-divergence law: the load-faithful proof is "
    "answer-IDENTITY, not the literal)\" | tee -a \"$D/markers.txt\"\n"
    "  PYOUT=$(python3 -c '" + PY_CAL + "' \"$P1C\" \"$P2C\" \"$CT2C\" "
    "2>&1 || true)\n"
    "  printf '%s\\n' \"$PYOUT\" | tee -a \"$D/markers.txt\" >/dev/null\n"
    "  case \"$PYOUT\" in\n"
    "    *\"contract=HELD\"*)\n"
    "      echo \"R394G_A_CHURNSCORE_OK (the CALIBRATED identity contract "
    "held: both records coherent by the script-class bands + "
    "answer-identity + no salad run-to-cap -- the loaded "
    "attn+idx+mamba rows preserved the ANSWER through the external "
    "path; the calibration line banked in markers.txt; the KNOWN "
    "ANSWER figures banked as secondary evidence)\"\n"
    "      ;;\n"
    "    *)\n"
    "      echo \"R394G_A_CHURNSCORE: FAIL (the calibrated contract broke: "
    "read the churn_class line in markers.txt -- a SALAD class on p2 "
    "[or p1: the base itself, cross-read cell B per the 2026-12-10 "
    "compare-test law] or an answer split or the 512 cap = the eighth "
    "defect's residue or a NEW class = RED)\"; "
    "GATE_FAIL=$((GATE_FAIL+1))\n"
    "      ;;\n"
    "  esac"
)

# the MIXED-SOURCE score gate: the same r394g calibration (MIX2 is the
# SAME probe file -- a coherent native 1001 boot would false-red the
# carried literal-1400 gate; the answer-identity law applies equally)
NEEDLE_MIXSCORE = (
    "  # THE SALAD DISCRIMINATOR, SCORE-LEVEL (the same r404 law): the\n"
    "  # mixed-assembled record must carry the KNOWN ANSWER (1400) + the\n"
    "  # nan canary (gated at the pass) + no run to the 512 cap; the\n"
    "  # byte + length comparisons vs the native record are BANKED\n"
    "  # (native-under-churn divergence applies to MIX2 equally -- the\n"
    "  # #4247 corruption class is caught by the ANSWER + the salad\n"
    "  # signature + the canaries, never by byte equality)\n"
    "  P1C_MX=$(grep -m1 \"^CHURN1_FULL\" \"$D/churn_pass1.out\" 2>/dev/null "
    "|| true)\n"
    "  MIX2C=$(grep -m1 \"^MIX2_FULL\" \"$D/mix2_pass.out\" 2>/dev/null "
    "|| true)\n"
    "  if [ \"$P1C_MX\" = \"CHURN1_FULL${MIX2C#MIX2_FULL}\" ]; then\n"
    "    echo \"mix_identity: BYTE-IDENTICAL (banked -- the strongest "
    "signal)\" | tee -a \"$D/markers.txt\"\n"
    "  else\n"
    "    echo \"mix_identity: byte-diverged (BANKED never gated -- the "
    "not-bit-exact law; native='$P1C_MX' mixed='$MIX2C')\" | "
    "tee -a \"$D/markers.txt\"\n"
    "  fi\n"
    "  CT1=$(grep -m1 \"^CHURN1_OK\" \"$D/churn_pass1.out\" 2>/dev/null "
    "| grep -o \"completion_tokens [0-9]*\" | cut -d' ' -f2 || true)\n"
    "  CT2=$(grep -m1 \"^MIX2_OK\" \"$D/mix2_pass.out\" 2>/dev/null "
    "| grep -o \"completion_tokens [0-9]*\" | cut -d' ' -f2 || true)\n"
    "  echo \"mix_completion_tokens: native=$CT1 mixed=$CT2 (BANKED -- "
    "lengths may differ natively)\" | tee -a \"$D/markers.txt\"\n"
    "  S2M=$(printf '%s\\n' \"$MIX2C\" | grep -c \"1400\" || true)\n"
    "  MIXSCOREOK=1\n"
    "  [ -n \"$MIX2C\" ] || MIXSCOREOK=0\n"
    "  [ \"${S2M:-0}\" -ge 1 ] || MIXSCOREOK=0\n"
    "  [ \"${CT2:-0}\" != \"512\" ] || MIXSCOREOK=0\n"
    "  if [ \"$MIXSCOREOK\" = \"1\" ]; then\n"
    "    echo \"R394G_A_MIXSCORE_OK (the mixed-assembled record carries "
    "the KNOWN ANSWER 1400 + no salad run -- the #4247 corruption class "
    "closed at the score level on the fork kit; byte + length "
    "comparisons banked)\"\n"
    "  else\n"
    "    echo \"R394G_A_MIXSCORE: FAIL (the mixed record lost the ANSWER "
    "or ran to the cap: mixed_1400='${S2M:-0}' ct='$CT2' -- the #4247 "
    "signature = RED; read $D/mix2_pass.out + $D/load_event_all.txt)\"; "
    "GATE_FAIL=$((GATE_FAIL+1))\n"
    "  fi"
)

MIXSCORE_NEW = (
    "  # THE MIXED-SOURCE SALAD DISCRIMINATOR, r394g-CALIBRATED (the\n"
    "  # same contract as the churn cell -- the r409b greedy-divergence\n"
    "  # law applies to MIX2 identically: it is the SAME probe file, and\n"
    "  # a coherent native answer of 1001 [the r409b record class]\n"
    "  # would false-red a literal-1400 gate while a load-faithful\n"
    "  # mixed assembly answers p1's OWN answer; the nan canary stays\n"
    "  # gated at the pass, the #4247 corruption class caught by the\n"
    "  # CLASS bands + the answer split + the run-to-cap signature,\n"
    "  # never byte equality)\n"
    "  P1C_MX=$(grep -m1 \"^CHURN1_FULL\" \"$D/churn_pass1.out\" 2>/dev/null "
    "|| true)\n"
    "  MIX2C=$(grep -m1 \"^MIX2_FULL\" \"$D/mix2_pass.out\" 2>/dev/null "
    "|| true)\n"
    "  if [ \"$P1C_MX\" = \"CHURN1_FULL${MIX2C#MIX2_FULL}\" ]; then\n"
    "    echo \"mix_identity: BYTE-IDENTICAL (banked -- the strongest "
    "signal)\" | tee -a \"$D/markers.txt\"\n"
    "  else\n"
    "    echo \"mix_identity: byte-diverged (BANKED never gated -- the "
    "not-bit-exact law; native='$P1C_MX' mixed='$MIX2C')\" | "
    "tee -a \"$D/markers.txt\"\n"
    "  fi\n"
    "  CT1=$(grep -m1 \"^CHURN1_OK\" \"$D/churn_pass1.out\" 2>/dev/null "
    "| grep -o \"completion_tokens [0-9]*\" | cut -d' ' -f2 || true)\n"
    "  CT2=$(grep -m1 \"^MIX2_OK\" \"$D/mix2_pass.out\" 2>/dev/null "
    "| grep -o \"completion_tokens [0-9]*\" | cut -d' ' -f2 || true)\n"
    "  echo \"mix_completion_tokens: native=$CT1 mixed=$CT2 (BANKED -- "
    "lengths may differ natively)\" | tee -a \"$D/markers.txt\"\n"
    "  S2M=$(printf '%s\\n' \"$MIX2C\" | grep -c \"1400\" || true)\n"
    "  echo \"mix_known_answer_1400: mixed=${S2M:-0} (BANKED secondary "
    "evidence, never gated -- the same greedy-divergence law as the "
    "churn cell)\" | tee -a \"$D/markers.txt\"\n"
    "  PYMIX=$(python3 -c '" + PY_CAL + "' \"$P1C_MX\" \"$MIX2C\" "
    "\"$CT2\" mix_class 2>&1 || true)\n"
    "  printf '%s\\n' \"$PYMIX\" | tee -a \"$D/markers.txt\" >/dev/null\n"
    "  case \"$PYMIX\" in\n"
    "    *\"contract=HELD\"*)\n"
    "      echo \"R394G_A_MIXSCORE_OK (the CALIBRATED mixed-source "
    "contract held: the native anchor + the mixed-assembled record both "
    "coherent by the script-class bands + answer-identity + no salad "
    "run-to-cap -- the #4247 corruption class closed at the score "
    "level on the fork kit; byte + length comparisons banked)\"\n"
    "      ;;\n"
    "    *)\n"
    "      echo \"R394G_A_MIXSCORE: FAIL (the calibrated mixed-source "
    "contract broke: read the mix_class line in markers.txt -- a SALAD "
    "class on MIX2 [or the anchor p1: the base itself, cross-read cell "
    "B per the 2026-12-10 compare-test law] or an answer split or the "
    "512 cap = the #4247 signature = RED; read $D/mix2_pass.out + "
    "$D/load_event_all.txt)\"; GATE_FAIL=$((GATE_FAIL+1))\n"
    "      ;;\n"
    "  esac"
)

# the r43 presence gates, inserted before the store-worker gate
NEEDLE_STOREW = "# ---- THE STORE-WORKER GATE (re-pointed POST-CHURN -- the worker"
PRESENCE_GATES = (
    "# ---- THE r43 PRESENCE GATES (NEW r394g -- the r410 fix's\n"
    "# ENGAGEMENT PROOF, read POST-CHURN where the stores/loads fired:\n"
    "# the byte-true attn-tier route the fix opened. Both announces\n"
    "# were ABSENT from all nine prior qwen4 leg banks (the convicted\n"
    "# silent fall-through route -- the r409/r409b chain); on the FIXED\n"
    "# bytes they are REQUIRED PRESENT; their absence = the fix never\n"
    "# engaged = RED, never a gate fudge) ----\n"
    "KVF=$(gcount \"\\[r43kvfmt\\] arc interleaved attn pool\")\n"
    "KVFS=$(gcount \"strided=True\")\n"
    "if [ \"${KVF:-0}\" -ge 1 ] && [ \"${KVFS:-0}\" -ge 1 ]; then\n"
    "  echo \"R394G_A_KVFMT_PRESENT_OK (the detector's [r43kvfmt] "
    "announce x$KVF + the strided=True tail x$KVFS -- the FA2 pool "
    "class ADMITTED through the extended pair-row guard: the byte-true "
    "5-D view branch ran, the convicted raw-pool fall-through route "
    "CLOSED on the fixed bytes)\"\n"
    "else\n"
    "  echo \"R394G_A_KVFMT_PRESENT: FAIL (kvfmt=$KVF strided=$KVFS -- "
    "the announce ABSENT = the fix's detector half never engaged: "
    "read the discovery window in the serve log + the kit-md5 "
    "preflight [the pinned kit is the r410 bytes])\"; "
    "GATE_FAIL=$((GATE_FAIL+1))\n"
    "fi\n"
    "XFERP=$(gcount \"\\[r43xfer\\] TWO_HS interleaved branch live\")\n"
    "if [ \"${XFERP:-0}\" -ge 1 ]; then\n"
    "  echo \"R394G_A_XFER_PRESENT_OK (the shadow's [r43xfer] announce "
    "x$XFERP -- the fork's byte-true transfer branch FIRED: the "
    "store/load rode the r43 shadow, not the stock CS path [the "
    "r409b convicted route: 0 xfer lines in 22 hand-offs])\"\n"
    "else\n"
    "  echo \"R394G_A_XFER_PRESENT: FAIL (zero [r43xfer] lines -- the "
    "shadow never fired a transfer: the route regressed or the "
    "announce latch mis-fires; read the transfer window + cell C's "
    "[fmwrap] line)\"; GATE_FAIL=$((GATE_FAIL+1))\n"
    "fi\n\n"
)

# the A/B phrase: the image name re-told
NEEDLE_ABPHRASE = "+ARC_LMC=1 on the CONVERGED kit p74p vs cell B"
ABPHRASE_NEW = "+ARC_LMC=1 on the CONVERGED kit p74q vs cell B"

# cell C: the FM2/FM3 seam probe, inserted after the cell-B teardown
# (the A/B record reads banked files only; the anchor's rm already
# removed cell B's container -- cell C boots its own)
NEEDLE_CELLC_ANCHOR = (
    "docker rm -f $CNAME >/dev/null 2>&1\n"
    "free -g > \"$D/ram_after.txt\" 2>/dev/null || true\n"
)
CELL_C = (
    "# ===================== CELL C (NEW r394g): THE FM2/FM3 SEAM PROBE =====================\n"
    "# The r410 fix's live-seam proof: the probe overlay (the committed\n"
    "# detector bytes + the appended capture block, md5-gated at the\n"
    "# preflight) mounted container-layer via the serve script's\n"
    "# ARC_PD_LMCDIAG_DET knob (the r409b mechanism, probe-proven live).\n"
    "# The wrap ADDS capture, never behavior; the shadow itself runs\n"
    "# UNMODIFIED; installed AFTER the wheel hook (the wrap sits OVER\n"
    "# the r43 shadow -- shadow=True is the seam gate). CELL A STAYS\n"
    "# CLEAN-IMAGE (the probe-tax law: the A/B pool-cost delta must\n"
    "# stay clean) -- this is a SEPARATE boot. The CPU store is\n"
    "# container-local (LMCACHE_LOCAL_CPU=True in the serve environ):\n"
    "# the fresh boot starts EMPTY, pass 1 native. The store->churn->\n"
    "# load cycle RE-RUNS the same churn_cell recipe; its internal\n"
    "# gate lines re-fire (the _A_-tagged echoes appear a SECOND time\n"
    "# -- the leg.log sequence separates them; the LEG's contract gates\n"
    "# are cell A's, cell C's re-firings are the probe cross-check);\n"
    "# cell A's artifacts + globals are preserved + restored around the\n"
    "# call (the cellC_* copies stay banked as the probe evidence).\n"
    "free -g > \"$D/ram_between_cellsBC.txt\" 2>/dev/null || true\n"
    "echo \"R394G_CELLC_BEGIN (the FM2/FM3 byte-fidelity probe boot: the "
    "cell-A posture + ARC_LMC=1 + the probe overlay via "
    "ARC_PD_LMCDIAG_DET; the image untouched, the bind over the "
    "installed detector path)\"\n"
    "env ARC_IMAGE=$IMG ARC_NAME=$CNAME \\\n"
    "    ARC_MODEL=$MODELM ARC_SERVED=$SERVED \\\n"
    "    ARC_TEXTONLY=1 ARC_SPEC=3 ARC_SPEC_INDEX_SHARE=1 ARC_GRAPH=1 "
    "ARC_LMC=1 \\\n"
    "    IEXP_W13B=1 \\\n"
    "    ARC_PLE_NVME=$PLE \\\n"
    "    ARC_PLE_CACHE_GB=$CACHE_GB \\\n"
    "    ARC_QSA_FUSED=1 \\\n"
    "    ARC_INDEXER_KV_DTYPE=fp8 \\\n"
    "    ARC_KVDTYPE=fp8_e4m3 \\\n"
    "    ARC_PD_LMCDIAG_DET=$OVERLAY_DET \\\n"
    "    bash $R/serve_arc_b70.sh > \"$D/bootC.txt\" 2>&1\n"
    "grep -q \"ARC_SERVE_P7 textonly=1 compile=graph topk=fused "
    "plecache=15g idxdtype=fp8\" \"$D/bootC.txt\" \\\n"
    "  || { echo \"R394G_C_P7LINE: FAIL\"; GATE_FAIL=$((GATE_FAIL+1)); }\n"
    "grep -q \"ARC_SERVE_LAUNCHED .*graph=1 spec=3 gmu=\" "
    "\"$D/bootC.txt\" \\\n"
    "  || { echo \"R394G_C_LAUNCH: FAIL\"; GATE_FAIL=$((GATE_FAIL+1)); }\n"
    "grep -q \"ARC_SERVE_SKIN family=qwen4\" \"$D/bootC.txt\" \\\n"
    "  || { echo \"R394G_C_SKIN: FAIL (the skin law: family=qwen4 "
    "REQUIRED on every boot)\"; GATE_FAIL=$((GATE_FAIL+1)); }\n"
    "grep -q \"ARC_SERVE_LAUNCHED .*quant=<config-driven> qcfg= graph=1\" "
    "\"$D/bootC.txt\" \\\n"
    "  || { echo \"R394G_C_QCFG_BOOT: FAIL\"; GATE_FAIL=$((GATE_FAIL+1)); }\n"
    "if boot_wait \"cellC_probe_fmfid\"; then\n"
    "  echo \"R394G_C_BOOT_OK (cell C health-200 -- the probe overlay "
    "mounted: the detector bind over the installed kit path, the image "
    "bytes untouched) $(date -u +%H:%M:%SZ)\"\n"
    "else\n"
    "  echo \"R394G_C_BOOT: FAIL (cell C did not reach health -- the "
    "probe-overlay class: read $D/bootC.txt; the overlay derives from "
    "the COMMITTED detector bytes [the preflight md5-gated], so a "
    "boot death here is the knob/mount class, never the image) "
    "$(date -u +%H:%M:%SZ)\"; GATE_FAIL=$((GATE_FAIL+1))\n"
    "fi\n"
    "if curl -sf -m 10 http://127.0.0.1:8000/v1/models | grep -q "
    "\"$SERVED\"; then\n"
    "  echo \"R394G_C_IDENTITY_OK\"\n"
    "else\n"
    "  echo \"R394G_C_IDENTITY: FAIL\"; GATE_FAIL=$((GATE_FAIL+1))\n"
    "fi\n"
    "# preserve cell A's churn artifacts + globals (churn_cell "
    "re-writes them)\n"
    "CHURN_CUM_A=$CHURN_CUM; STORES1_A=$STORES1; LOADS0_A=$LOADS0; "
    "LOADS2_A=$LOADS2\n"
    "for f in churn_pass1.out churn_pass2.out churn_cum.txt "
    "churn_hitrate.txt churn_store_lines.txt spec_metrics_churn.txt "
    "churn_probe.sha256 load_event_lines.txt; do\n"
    "  [ -f \"$D/$f\" ] && mv \"$D/$f\" \"$D/cellA_$f\" 2>/dev/null "
    "|| true\n"
    "done\n"
    "[ -d \"$D/churn\" ] && mv \"$D/churn\" \"$D/cellA_churn\" "
    "2>/dev/null || true\n"
    "# the store->churn->load cycle under the probe (the markers fire\n"
    "# at the seam: [fmwrap] at the first store's overlay import, "
    "[fm2] per store transfer, [fm3] per load transfer)\n"
    "churn_cell\n"
    "CHURN_CUM_C=$CHURN_CUM; STORES1_C=$STORES1; LOADS0_C=$LOADS0; "
    "LOADS2_C=$LOADS2\n"
    "# ---- THE FMWRAP GATE (the seam: the wrap installed OVER the r43\n"
    "# shadow, AFTER the wheel hook -- shadow=True; the r409b "
    "shadow=False\n"
    "# was the probe overlay's own early-import artifact, structurally\n"
    "# impossible for THIS overlay [the DET-knob import fires deep in\n"
    "# the first-store path, long after the torch_ops import]) ----\n"
    "FMW=$(gcount \"\\[fmwrap\\] installed shadow=True\")\n"
    "if [ \"${FMW:-0}\" -ge 1 ]; then\n"
    "  echo \"R394G_C_FMWRAP_OK (the probe wrap installed OVER the r43 "
    "shadow x$FMW -- the seam engaged, post-wheel-hook)\"\n"
    "else\n"
    "  FMP=$(gcount \"\\[fmwrap\\]\")\n"
    "  echo \"R394G_C_FMWRAP: FAIL (no installed-shadow=True line; "
    "total [fmwrap] lines=${FMP:-0} -- the probe landed pre-shadow "
    "[shadow=False: the early-import class] or never mounted: read "
    "$D/fm_capture_lines.txt + $D/serveC_final.log)\"; "
    "GATE_FAIL=$((GATE_FAIL+1))\n"
    "fi\n"
    "# ---- THE FM2/FM3 FIDELITY GATES (the r410 fix's live seam proof:\n"
    "# every store transfer [fm2 D2H] and every load transfer [fm3 H2D]\n"
    "# byte-true per layer -- the pool rows re-read at the same slots\n"
    "# == the object rows, the view-ness law enforced [views==layers];\n"
    "# a capture-fail line is the probe's own failure class, gated) ----\n"
    "FM2_TOT=$(gcount \"\\[fm2\\]\")\n"
    "FM2_OKN=$(gcount \"\\[fm2\\] D2H layers=11/11 views=11/11\")\n"
    "FM3_TOT=$(gcount \"\\[fm3\\]\")\n"
    "FM3_OKN=$(gcount \"\\[fm3\\] H2D layers=11/11 views=11/11\")\n"
    "FMCAPN=$(gcount \"\\[fmcap\\]\")\n"
    "FMSKIPN=$(gcount \"\\[fmskip\\]\")\n"
    "FMRTN=$(gcount \"\\[fmroute\\]\")\n"
    "echo \"fm_census fm2=$FM2_TOT clean=$FM2_OKN fm3=$FM3_TOT "
    "clean3=$FM3_OKN fmcap=$FMCAPN fmskip=$FMSKIPN fmroute=$FMRTN\" "
    "| tee -a \"$D/markers.txt\"\n"
    "if [ \"${FM2_TOT:-0}\" -ge 1 ] && [ \"${FM2_TOT:-0}\" = "
    "\"${FM2_OKN:-0}\" ] && [ \"${FMCAPN:-1}\" = \"0\" ]; then\n"
    "  echo \"R394G_C_FM2_OK (the STORE fidelity: x$FM2_TOT store "
    "transfers, ALL byte-true [layers=11/11 views=11/11] -- the "
    "stored object rows == the pool rows the shadow gathered, per "
    "layer; the view-ness law held; zero capture fails)\"\n"
    "else\n"
    "  echo \"R394G_C_FM2: FAIL (fm2 lines=${FM2_TOT:-0} "
    "clean=${FM2_OKN:-0} fmcap=${FMCAPN:-NA} -- a store-side "
    "scramble, a view-copy, or a capture fail fired: read "
    "$D/fm_capture_lines.txt)\"; GATE_FAIL=$((GATE_FAIL+1))\n"
    "fi\n"
    "if [ \"${FM3_TOT:-0}\" -ge 1 ] && [ \"${FM3_TOT:-0}\" = "
    "\"${FM3_OKN:-0}\" ]; then\n"
    "  echo \"R394G_C_FM3_OK (the LOAD fidelity: x$FM3_TOT load "
    "transfers, ALL byte-true -- the written pool rows == the source "
    "bytes; the load-side misplacement class ABSENT at the seam)\"\n"
    "else\n"
    "  echo \"R394G_C_FM3: FAIL (fm3 lines=${FM3_TOT:-0} "
    "clean=${FM3_OKN:-0} -- a load-side misplacement fired at the "
    "seam: read $D/fm_capture_lines.txt)\"; "
    "GATE_FAIL=$((GATE_FAIL+1))\n"
    "fi\n"
    "# ---- the cell-C seed-guard read (the r407 fix under the probe) ----\n"
    "SEEDGUARD_C=$(gcount \"Mamba seed size\")\n"
    "[ \"${SEEDGUARD_C:-1}\" = \"0\" ] \\\n"
    "  && echo \"R394G_C_SEEDGUARD_QUIET (zero raises under the probe "
    "cell too -- the r407 fix green under the overlay)\" \\\n"
    "  || { echo \"R394G_C_SEEDGUARD: FAIL (${SEEDGUARD_C:-NA} raise "
    "lines under the probe -- the r394e death class on the FIXED "
    "bytes: read the raise window)\"; GATE_FAIL=$((GATE_FAIL+1)); }\n"
    "# the corpus bank (the seam evidence)\n"
    "docker exec $CNAME grep \"\\[fm\" /root/serve_full.log > "
    "\"$D/fm_capture_lines.txt\" 2>/dev/null || true\n"
    "echo \"fm_captures=$(wc -l < \"$D/fm_capture_lines.txt\" "
    "2>/dev/null || echo 0)\" | tee -a \"$D/markers.txt\"\n"
    "docker cp $CNAME:/root/serve_full.log \"$D/serveC_final.log\" "
    ">/dev/null 2>&1 || true\n"
    "TBC=$(grep -c \"Traceback (most recent call last)\" "
    "\"$D/serveC_final.log\" 2>/dev/null || true)\n"
    "TBC=$(echo \"${TBC:-0}\" | head -1)\n"
    "[ \"$TBC\" = \"0\" ] \\\n"
    "  || { echo \"R394G_C_TRACEBACK: FAIL ($TBC in the probe cell serve "
    "log -- the overlay window)\"; GATE_FAIL=$((GATE_FAIL+1)); }\n"
    "docker rm -f $CNAME >/dev/null 2>&1\n"
    "free -g > \"$D/ram_after_cellC.txt\" 2>/dev/null || true\n"
    "# restore cell A's churn artifacts + globals (the verdict + the\n"
    "# A/B record read cell A's; cell C's copies stay banked as cellC_*)\n"
    "for f in churn_pass1.out churn_pass2.out churn_cum.txt "
    "churn_hitrate.txt churn_store_lines.txt spec_metrics_churn.txt "
    "churn_probe.sha256 load_event_lines.txt; do\n"
    "  mv \"$D/$f\" \"$D/cellC_$f\" 2>/dev/null || true\n"
    "  mv \"$D/cellA_$f\" \"$D/$f\" 2>/dev/null || true\n"
    "done\n"
    "[ -d \"$D/churn\" ] && mv \"$D/churn\" \"$D/cellC_churn\" "
    "2>/dev/null || true\n"
    "[ -d \"$D/cellA_churn\" ] && mv \"$D/cellA_churn\" \"$D/churn\" "
    "2>/dev/null || true\n"
    "CHURN_CUM=$CHURN_CUM_A; STORES1=$STORES1_A; LOADS0=$LOADS0_A; "
    "LOADS2=$LOADS2_A\n"
    "echo \"cellC_record: fm2=${FM2_OKN:-NA}/${FM2_TOT:-NA} "
    "fm3=${FM3_OKN:-NA}/${FM3_TOT:-NA} fmwrap=$FMW "
    "loads_c=${LOADS2_C:-NA} churn_cum_c=${CHURN_CUM_C:-NA} (the "
    "seam-fidelity cross-check record)\" | tee -a \"$D/markers.txt\"\n\n"
)

EDITS = [
    (GATES_DOC_MANIFEST_OLD, GATES_DOC_MANIFEST_NEW),
    (NEEDLE_ABTHEO, GATES_DOC_ENTRIES + NEEDLE_ABTHEO),
    (LAUNCH_OLD, LAUNCH_NEW),
    (NEEDLE_CONSTS, CONSTS_NEW),
    (NEEDLE_HMA, NEEDLE_HMA + PINS),
    (NEEDLE_TRIO, TRIO_NEW),
    (NEEDLE_MANIFEST, MANIFEST_NEW),
    (NEEDLE_KITCOMMENT, KITCOMMENT_NEW),
    (NEEDLE_ADSTALE, ADSTALE_NEW),
    (NEEDLE_KITECHO, KITECHO_NEW),
    (NEEDLE_W14STOP, PREFLIGHT + NEEDLE_W14STOP),
    (NEEDLE_SCORE, SCORE_NEW),
    (NEEDLE_MIXSCORE, MIXSCORE_NEW),
    (NEEDLE_STOREW, PRESENCE_GATES + NEEDLE_STOREW),
    (NEEDLE_ABPHRASE, ABPHRASE_NEW),
    (NEEDLE_CELLC_ANCHOR, NEEDLE_CELLC_ANCHOR + "\n" + CELL_C),
]

BEGIN_LINE = (
    'echo "R394G_LMC_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG '
    "cellA=$MODELM+ARC_SPEC=3+ARC_SPEC_INDEX_SHARE=1+IEXP_W13B=1+"
    "ARC_GRAPH=1+ARC_LMC=1 (the r410 FIX KIT p74q: the FA2 pool-class "
    "byte-true 5-D view + the fail-loud unknown-class refusal + the "
    "detector pair-row guard, on the r393+r396+r398+r400+r402+r405+r407 "
    "converged base) "
    "cellB=the-r386-cellA-posture(LMC-off) "
    "cellC=+the-FM2/FM3-probe-overlay(ARC_PD_LMCDIAG_DET) "
    "kv=fp8_e4m3 idx=fp8 bank=$D (the P7.7b LMCache RE-LEG: THE "
    "EIGHTH-DEFECT FIX PROVEN LIVE -- the CALIBRATED identity contract "
    "+ THE r43 PRESENCE GATES + THE FM2/FM3 SEAM PROOF + the carried "
    "r394f gate set [the 11/31/11 censuses, the churn cell, the mixed "
    'arm, the LMC-off control])"'
)

VERDICT_GREEN = (
    '  echo "R394G_LMC_VERDICT GREEN GATE_FAIL=0 '
    "CELL_A=lmc_tokens_${TOKA:-NA}_mean_${ACMEAN_A:-NA}_"
    "pos1_${ACPOS1_A:-NA} "
    "CELL_B=lmcoff_tokens_${TOKB:-NA}_mean_${ACMEAN_B:-NA}_"
    "pos1_${ACPOS1_B:-NA} "
    "CHURN=cum_${CHURN_CUM:-NA}_loads_${LOADS2:-NA}_"
    "pre_${LOADS0:-NA}_seedguard_${SEEDGUARD:-NA} "
    "KVFMT=${KVF:-NA} XFER=${XFERP:-NA} "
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
    '  echo "R394G_LMC_VERDICT RED GATE_FAIL=$GATE_FAIL '
    "CELL_A=lmc_tokens_${TOKA:-NA}_loads_${LOADS2:-NA}_"
    "MIX_m1_${MIX1_LOADS:-NA}_m2_${MIX2_LOADS:-NA} "
    "CELL_B=lmcoff_tokens_${TOKB:-NA} "
    "KVFMT=${KVF:-NA} XFER=${XFERP:-NA} "
    "CELLC=${FM2_OKN:-NA}/${FM2_TOT:-NA}-${FM3_OKN:-NA}/${FM3_TOT:-NA} "
    '$(date -u +%Y-%m-%dT%H:%M:%SZ)"'
)

NEXT_GREEN = (
    '  echo "R394G_NEXT: the GREEN close-out (pull, bank, VERDICT + '
    "SHA256SUMS + born-redaction [the serve logs carry the "
    "mq_connect_ip class -- BOTH forms: the main-LAN + the "
    "container-bridge class the r394f/r409b banks caught by the STAGED "
    "leak_sweep re-run, the sweep is the arbiter] + the docs re-tells "
    "with the span law + the freeze chain + instruments + the banking "
    "PR) -- THE FIX-PROOF LEG'S DELIVERABLES: THE EIGHTH DEFECT CLOSED "
    "LIVE (the calibrated identity contract held on the clean image: "
    "pass-2 coherent + answer-identical to pass-1's OWN answer + no "
    "salad run-to-cap; the [r43kvfmt] strided=True + [r43xfer] "
    "presence gates green = the byte-true route ENGAGED; cell C's "
    "FM2/FM3 markers prove the store/load byte fidelity AT THE SEAM "
    "per layer, zero capture fails; the carried r394f gate set green "
    "[the 11/31/11 censuses, the seed guard quiet, the mixed arm, the "
    "A/B delta, cell B the control]) -- then the per-lane LMC matrix "
    "per the all-MX-and-FP8 lane directive (fp8/mxfp8/mxfp4/mxk8v4 -- "
    "the r405+r407 fixes dtype-general + the r410 fix riding all "
    "lanes), then the dense qwen3.8 churn-cell load proof (the "
    "zero-ring expectation), then the NEW gemma LMC leg (the "
    "excluded-layer register census + the gemma skin law), then the "
    "multimodal + compile-lane rungs, P7.8 the faces battery, P7.8b "
    "the professionalization sweep (the 2026-12-10 directive), P7.9 "
    "cert (the WIDENED all-models precondition), P7.10 the "
    "docs-currency final phase (the LAST phase)"
    '"'
)

NEXT_RED = (
    '  echo "R394G_NEXT: read the corpora FIRST -- $D/markers.txt '
    "[the churn_class calibration line + the fm_census line + the "
    "cellC_record] + $D/churn_pass1.out + $D/churn_pass2.out + "
    "$D/serveA_final.log + $D/serveC_final.log + "
    "$D/fm_capture_lines.txt + $D/load_event_lines.txt + "
    "$D/bootC.txt + $D/ab_compare.txt -- the honest decomposition: "
    "the KVFMT/XFER presence FAIL = the fix never engaged (read the "
    "kit-md5 preflight + the discovery window); the CHURNSCORE FAIL "
    "with a SALAD p2 = the eighth defect's residue OUTSIDE the seam "
    "[a post-transfer consumer: read cell C's fm3 markers -- "
    "seam-clean + score-broken names the consumer class, the r409 "
    "candidate set re-read]; the CHURNSCORE FAIL with a SALAD p1 = "
    "the BASE corrupt (the cell-B cross-read per the 2026-12-10 "
    "compare-test law); the fm2/fm3 FAIL = the seam itself (read the "
    "fails= entries + the view-ness lines); a cell-C boot death = "
    "the overlay/mount class (the preflight md5 + the knob), fix, "
    "re-leg (the honest record; the capture points name the class)"
    '"'
)


def swap(text, old, new, expect):
    n = text.count(old)
    if n != expect:
        raise SystemExit(
            f"R394G_DERIVE_FAIL: swap {old!r} count {n} != {expect}"
        )
    return text.replace(old, new)


def replace_line_starting_with(lines, prefix, new_line, expect=1):
    hits = [i for i, ln in enumerate(lines) if ln.startswith(prefix)]
    if len(hits) != expect:
        raise SystemExit(
            f"R394G_DERIVE_FAIL: line prefix {prefix!r} count "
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
        raise SystemExit("R394G_DERIVE_FAIL: CR bytes in the r394f source")
    src_text = raw.decode("utf-8")
    src_md5 = hashlib.md5(raw).hexdigest()
    if src_md5 != R394F_MD5:
        raise SystemExit(
            f"R394G_DERIVE_FAIL: r394f md5 {src_md5} != {R394F_MD5}"
        )

    text = src_text
    # global count-asserted swaps (before the header cut so the
    # carried gates doc + risks note + launch recipe carry the new tags)
    text = swap(text, "R394F_", "R394G_", 269)
    text = swap(text, "p77_r394f_lmc_releg", "p77_r394g_lmc_releg", 3)
    text = swap(text, "r394f_lmc_releg_p74p", "r394g_lmc_releg_p74q", 4)
    text = swap(text, "IMG=vllm-arc:v0.30.0-b70-p74p",
                "IMG=vllm-arc:v0.30.0-b70-p74q", 1)
    text = swap(text, "CNAME=arc-p74p", "CNAME=arc-p74q", 1)

    # the narrative-header replace: ONLY the story block before the
    # carried gates doc (the gates doc + THE HONEST-RISKS NOTE + the W14
    # discipline are carried bytes; the launch recipe is needle-extended)
    if text.count(GATES_DOC_ANCHOR) != 1:
        raise SystemExit("R394G_DERIVE_FAIL: the gates-doc anchor is not unique")
    idx = text.index(GATES_DOC_ANCHOR)
    text = HEADER_TOP + text[idx:]

    # the count-asserted needle edits
    for needle, repl in EDITS:
        n = text.count(needle)
        if n != 1:
            raise SystemExit(
                f"R394G_DERIVE_FAIL: needle count {n} != 1 for "
                f"{needle[:60]!r}..."
            )
        text = text.replace(needle, repl)

    # the full-line replaces
    lines = text.split("\n")
    lines = replace_line_starting_with(
        lines, 'echo "R394G_LMC_BEGIN', BEGIN_LINE
    )
    lines = replace_line_starting_with(
        lines, '  echo "R394G_LMC_VERDICT GREEN', VERDICT_GREEN
    )
    lines = replace_line_starting_with(
        lines, '  echo "R394G_LMC_VERDICT RED', VERDICT_RED
    )
    # the two NEXT lines in order: the GREEN branch first, the RED branch
    hits = [i for i, ln in enumerate(lines) if ln.startswith('  echo "R394G_NEXT:')]
    if len(hits) != 2:
        raise SystemExit(
            f"R394G_DERIVE_FAIL: NEXT line count {len(hits)} != 2"
        )
    lines[hits[0]] = NEXT_GREEN
    lines[hits[1]] = NEXT_RED
    text = "\n".join(lines)

    out_path = os.path.join(ROOT, OUT)
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    with open(out_path, "rb") as fh:
        out_md5 = hashlib.md5(fh.read()).hexdigest()

    diff = difflib.unified_diff(
        src_text.splitlines(keepends=True),
        text.splitlines(keepends=True),
        fromfile="r394f_lmc_releg_p74p.sh (as-run)",
        tofile="r394g_lmc_releg_p74q.sh",
    )
    dpath = os.path.join(ROOT, DIFF)
    os.makedirs(os.path.dirname(dpath), exist_ok=True)
    with open(dpath, "w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(diff)

    print("R394G_RUNNER_OK")
    print(f"  runner md5={out_md5} lines={len(text.splitlines())}")
    print(f"  derivation diff: {DIFF}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
