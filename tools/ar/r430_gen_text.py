#!/usr/bin/env python3
"""r430 -- the r430 runner's text constants (THE QWEN4 PER-LANE LMC MATRIX).

The header re-tells the matrix leg: the r429 chain (cell C + the battery
v2 + THE MX CENSUS v2 + THE KVTAG CENSUS) rides VERBATIM under the r430
id, and this leg's own axis rides ON TOP of it -- ONE KV-dtype lane per
invocation (mxfp8 | mxk8v4 | mxfp4; the fp8_e4m3 lane is r429's own
banked GREEN verdict, never re-run here). The lane-form gates + THE
BOOT-INV ROW-WIDTH TRIAD + THE F2 SCALE-COVERAGE RECORD are authored in
r430_shell_blocks; the anchors + the banner + the launch + the ship texts
live here. The vehicles, the proofs, the patched adapter and the serve
build are ALL byte-identical to r429's -- the header says so, and the
census in r430_make_runner proves it (every vehicle row carried with its
r429-era identity intact under the SENTINEL law).
"""

import r429_gen_text as gt29  # noqa: E402,F401  (the r429 header's derivation source)

# ---- the leg's own ids -------------------------------------------------------
LEG = "r430"
RUNNER_REL = "tools/ar/r430_lmc_matrix_p74t.sh"
LEGDIR_BASE = "/root/build/p77_r430_lmc"
VERDICT = "R430_LMC_VERDICT"

# ---- THE HEADER (the runner's own docstring; SRC_MD5 + LAUNCH filled) -------
HEAD_A = """# r430_lmc_matrix_p74t.sh -- THE r430 QWEN4 PER-LANE LMC MATRIX ON p74t
# (cell C + the battery v2 + THE MX CENSUS v2 + THE KVTAG CENSUS carried
# VERBATIM from the r429 chain under the r430 id), ONE lane, ONE verdict.
# DERIVED, NEVER HAND-EDITED: the output of tools/ar/r430_make_runner.py
# over the tracked r429 runner (md5 @@SRC_MD5@@) -- the derivation diff
# ships at tools/ar/r430_overlays/DERIVATION-r430_lmc_matrix_p74t.sh.diff
#
# THE LANE AXIS (this leg's own deliverable): ONE KV-dtype lane per
# invocation -- the lane is the FIRST argv: mxfp8 | mxk8v4 | mxfp4, one
# lane per leg; the fp8_e4m3 lane is r429's own banked GREEN verdict and
# is NEVER re-run here. THE EXPECTED packed-slot constants are the BANKED
# QSA construction records (law 6): r375 mxfp8 528/33792 + r376 mxk8v4
# 400/25600 + r377a mxfp4 272/17408 -- the record line 'QSA main-KV cache:
# format=%s slot_bytes=%d page_bytes=%d source=cache_dtype' x2 TP ranks
# (once per worker process, the _mx_kv_dtype_recorded global) at head_size
# 256, 64 KV heads, page_bytes = block_size(1, the PRE-alignment
# phase-truth law) x 64 x slot_bytes -- qwen4/qsa.py:585-600 derives every
# constant from mx_layout, never a transcribed number. These are the
# FIRST MX packed-row ARC_LMC=1 boots on the qwen4 lane.
#   THE LEGALITY CHAIN (every term on the record): the r168 REP-LOOP
#   garble reason REPEALED at r249 -- the root cause was the adapter's
#   standard-geometry misclassification of MX packed-row pools (a 32
#   B/token cumulative store/restore misaddress), fixed in the
#   fork-owned adapter and validated byte-exact (re-hit A/A, zero
#   transfer errors); LEGAL since the r253 P-H4 posture-aware engine
#   gate; the serve tool's MX auto-off default is the r176 PERF posture
#   ONLY (ITL unchanged, the 26/259 ms TTFT store tax saved) -- this leg
#   overrides it with EXPLICIT ARC_LMC=1, and the serve tool's own NOTE
#   line is gated as the posture's receipt.
#   THE r429 DELIVERABLE rides under the lane: the engine KV-dtype
#   identity tag (lmcache.tag.kv_dtype=<signature>) -- and the cross-lane
#   isolation it exists for is now STRUCTURAL on this leg by
#   construction: the signature composes the cache_dtype name VERBATIM
#   (kv-mxfp8 vs kv-mxk8v4 vs kv-mxfp4 vs kv-fp8e4m3), so two lanes of
#   the same model NEVER share a key space -- a store under one dtype is
#   not loadable by an engine running another, the cross-load conviction
#   the tag exists to make impossible.
#   THE r430 DELIVERABLES at the boot gate seat + THE POST-FIRST-STORE SEAT:
#   - THE LANE-FORM GATES (at the boot seat): the KNOBS render (the lane
#     reached the engine args), the serve tool's explicit-ARC_LMC=1 NOTE
#     line, the QSA packed-row construction record x2 TP ranks EXACT.
#   - THE BOOT-INV ROW-WIDTH TRIAD (the r248 triage law as a standing gate
#     on every LMC lane, seated POST-FIRST-STORE -- the r430 mxfp8 bank's
#     own honest red closed: the [fmreg] announce is a FIRST-STORE EVENT
#     [_FM_REG_SAID, once per process]; the fp8 lanes store at the boot
#     probe, the MX lanes first store at the pass-1 chunk window, so the
#     boot-seat census read tot=0 there and false-red'd a CLEAN engine
#     -- the banked announce proved the triad HELD): the image's OWN
#     mx_layout slot_bytes read LIVE in-container == the QSA construction
#     record's slot_bytes == every [fmreg] announce's strides[1] (the
#     row IS strides[1] on the observed fp8-element pool view: the r430
#     mxfp8 announce strides=(7096320, 528, 264, 1), strides[1]=528 ==
#     slot_bytes; the r429 fp8 form (6893568, 512, 256, 1),
#     strides[1]=512 -- the law holds on BOTH lane forms; the OLD
#     stride[-2] x stride[-1] product law read 264 x 1 and was WRONG for
#     this view). The reader is FORM-TOLERANT (the r427 lesson: parse the
#     observed tuples, never a pinned geometry) and RANK-JOINED (the D18
#     law's own form: BOTH TP ranks must announce, exactly once each --
#     the rank read from the live prefix, missing/duplicate/malformed =
#     FAIL), every observed announce banked (the boot seat's capture to
#     fmreg_shapes_boot.txt, the gate seat's census to fmreg_shapes.txt),
#     the x2 law the banked r429 fp8 census (fmreg_census tot=2 ok=2
#     fail=0).
#   - THE F2 SCALE-COVERAGE RECORD: the MX slots pack K + K-scales +
#     V + V-scales per (token, head) BY CONSTRUCTION
#     (vllm_gaudi/xpu/patches/mx_kv/mx_layout.py:8-19 -- the slot packing
#     law, each block immediately followed by its own E8M0 scale bytes,
#     no separate scale tensor; carried symmetric by the adapter's packed
#     pool view, vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py:
#     1030-1093 -- 'Store/load stay symmetric => byte-true roundtrip of
#     the packed representation'), so the store/load byte copies carry
#     the scales and every byte-exactness proof covers them; the record
#     banks the running image's OWN mx_layout composition bytes per lane,
#     never a retyped arithmetic.
#   THE VEHICLES: ALL byte-identical to r429's (the r429 probe overlay +
#     the r429-patched adapter + the four offline proofs + the serve
#     build) -- no new vehicle this leg; the census proves every vehicle
#     row carried with its r429-era identity intact.
# W14 is restored CLEAN at close-out (the EXIT trap; never left on an
# arc image).
#
# THE RECIPE (TWO steps -- the r429 serve build is ALREADY the rig's
# persisted file, verified in place by the ship's own gate; the lane
# rides the LAUNCH argv):
#   ARC_RIG=<user>@<rig-host> tools/ar/r430_ship_lmc_matrix.sh
#   ssh <user>@<rig-host> '@@LAUNCH@@' < /dev/null
#
"""
HEAD_B = """#   (the lane is the argv: mxfp8 | mxk8v4 | mxfp4, ONE lane per launch --
#   never a second leg while one is live; the log dirs for all three
#   lanes are pre-made by the ship [the launch-window law]; poll
#   /root/build/p77_r430_lmc_<lane>/leg.log for R430_LMC_VERDICT)
#
"""

# the launch line (ONE command, stdin from /dev/null, the & binding to
# nohup setsid alone -- the ship pre-makes all three lane dirs; the first
# lane of the matrix is mxfp8)
LAUNCH = ("nohup setsid bash /root/build/r430_lmc_matrix_p74t.sh mxfp8 > "
          + LEGDIR_BASE + "_mxfp8/leg.log 2>&1 < /dev/null &")

# ---- the leg banner (the r429 banner line re-told whole, POST-SWAP: the
# lrep anchor is the swapped R430_ prefix; the arm env keeps its r429
# identity [the overlay's own, sentinel-protected]; the lane seat +
# the matrix narrative are this leg's own) ------------------------------------
BEGIN = ('echo "R430_LMC_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG'
         ' lane=$KVD cellC=$MODELM+ARC_SPEC=3+ARC_SPEC_INDEX_SHARE=1'
         ' +IEXP_W13B=1+ARC_GRAPH=1+ARC_LMC=1'
         '+ARC_PD_LMCDIAG_DET(the-r420-probe+the-r424-round-trip-registry'
         ' +the-r427-idx-mamba-registry+the-r429-kvtag-registry:instance-attr-wrap)'
         '+ARC_PD_LMCDIAG_AD(the-r429-patched-adapter)'
         ' +VLLM_ARC_R429_LADDER=1 kv=$KVD slot=$EXP_SLOT idx=fp8 bank=$D'
         ' PROBE_CAP=$PROBE_CAP (THE r430 QWEN4 PER-LANE LMC MATRIX ON p74t:'
         ' CELL C = the r429 chain carried VERBATIM [the r423 gates + the FM'
         ' census + the fix-round reader laws + the warm trigger + the'
         ' chunk-plan gate + the battery v2 + THE MX CENSUS v2 + THE KVTAG'
         ' LADDER] + THE r430 DELIVERABLE [the lane axis: the FIRST MX'
         ' packed-row ARC_LMC=1 boots on the qwen4 lane -- the r249-repealed'
         ' legality + the r176 perf posture overridden by EXPLICIT ARC_LMC=1,'
         ' the QSA packed-row construction record x2 TP ranks + THE BOOT-INV'
         ' ROW-WIDTH TRIAD + THE F2 SCALE-COVERAGE RECORD per lane, the'
         ' cross-lane isolation STRUCTURAL by construction: the tag composes'
         ' the cache_dtype name VERBATIM so kv-mxfp8 / kv-mxk8v4 / kv-mxfp4'
         ' never share a key space] -- the fp8_e4m3 lane r429\'s own banked'
         ' GREEN, never re-run; ONE lane, ONE verdict per invocation; FOUR'
         ' offline proof preflights gate the vehicles BEFORE the boot [the'
         ' mx + tag proofs mount THIS runner: their own lines through the'
         ' image\'s OWN log prefixer, read back by the extracted censuses])"\n')
BEGIN_OLD_PREFIX = 'echo "R430_LMC_BEGIN '   # the post-swap anchor

# ---- the begin-echo lane term (the cell-C begin echo carries the lane) ------
CELLC_BEGIN_LANE_OLD = ("R429_CELLC_BEGIN (the FM2/FM3 byte-fidelity probe boot"
                        " + the r424 round-trip registry + the r427 idx/mamba"
                        " registry + THE r429 KVTAG REGISTRY: t")
CELLC_BEGIN_LANE_NEW = ("R429_CELLC_BEGIN lane=$KVD (the FM2/FM3 byte-fidelity"
                        " probe boot + the r424 round-trip registry + the r427"
                        " idx/mamba registry + THE r429 KVTAG REGISTRY: t")

# ---- the NEXT lines (POST-SWAP surgical seats: the r429 runner's own NEXT
# bytes, id-swapped, then the two stale clauses + the corpora/decomposition
# additions re-told; every anchor asserted unique by rep1) ---------------------

# the GREEN close-out line's deliverable clause (the kvtag ladder is now a
# CARRIED verdict; the leg's deliverable is the lane matrix)
NEXT_GREEN_DELIV_OLD = (
    "-- THE LEG'S DELIVERABLES: THE KVTAG LADDER GREEN LIVE [every key"
    " through every seat tagged, untagged=0 lost=0; the mamba tier ONE key"
    " space (the MXPOSMAM record's named successor term); the CAP ladder"
    " rt=1 -- THE BYTE ROUND TRIP EXACT; the role-symmetric signature in"
    " both roles]")
NEXT_GREEN_DELIV_NEW = (
    "-- THE LEG'S DELIVERABLES: THE LANE MATRIX GREEN LIVE [the lane's MX"
    " packed-row ARC_LMC=1 boot: the QSA construction record x2 TP ranks"
    " EXACT at the banked constants, THE BOOT-INV ROW-WIDTH TRIAD held"
    " (metadata row == pool-view row == mx_layout.slot_bytes), THE F2"
    " SCALE-COVERAGE RECORD banked, the cross-lane isolation STRUCTURAL by"
    " construction (the tag composes the cache_dtype name VERBATIM: kv-mxfp8"
    " / kv-mxk8v4 / kv-mxfp4 never share a key space)] + the r429 chain's"
    " carried verdicts [THE KVTAG LADDER: every key through every seat"
    " tagged, untagged=0 lost=0; the mamba tier ONE key space; the CAP"
    " ladder rt=1 -- THE BYTE ROUND TRIP EXACT; the role-symmetric"
    " signature in both roles]")

# the GREEN close-out line's ladder tail (r430 is THIS leg now; the
# remaining lanes are the next rungs)
NEXT_GREEN_TAIL_OLD = (
    "-- then r430 the qwen4 per-lane LMC matrix (fp8 / mxfp8 / mxfp4 /"
    " mxk8v4) -> r431 the NEW gemma LMC leg")
NEXT_GREEN_TAIL_NEW = (
    "-- then the REMAINING matrix lanes (ONE lane per launch: mxk8v4 ->"
    " mxfp4; the fp8_e4m3 lane r429's own banked GREEN; all four lanes"
    " GREEN on the matrix verdict) -> r431 the NEW gemma LMC leg")

# the RED read line's corpora list (the r430 evidence files join the list)
NEXT_RED_CORPORA_OLD = (" + $D/mx_census.txt + $D/kvtag_census.txt +")
NEXT_RED_CORPORA_NEW = (" + $D/mx_census.txt + $D/kvtag_census.txt +"
                        " $D/f2_record.txt [the F2 scale-coverage record: the"
                        " running image's own mx_layout composition bytes] +"
                        " $D/fmreg_shapes.txt [the POST-FIRST-STORE BOOT-INV"
                        " census: both TP ranks' [fmreg] announce rows] +"
                        " $D/fmreg_shapes_boot.txt [the BOOT-SEAT CAPTURE: what"
                        " the boot window held, diagnostic only -- the announce"
                        " is a first-store event] +")

# the RED read line's decomposition insert (the r430 lane classes, after
# the TAG_BOOT clause and before the MX census decomposition)
NEXT_RED_DECOMP_OLD = (" R430_TAG_BOOT: FAIL = the boot log carries neither"
                       " the [kvwrap] seat nor the [kvtag] role line [the arm"
                       " env, either bind -- read $D/bootC.txt];")
NEXT_RED_DECOMP_NEW = (
    " R430_TAG_BOOT: FAIL = the boot log carries neither the [kvwrap] seat"
    " nor the [kvtag] role line [the arm env, either bind -- read"
    " $D/bootC.txt]; the R430_LANE_REFUSED = the lane argv is not a matrix"
    " lane (mxfp8 | mxk8v4 | mxfp4, ONE lane per leg; the fp8_e4m3 lane is"
    " r429's own banked GREEN); the R430_C_KNOBS / R430_C_LMCFORCE FAILs ="
    " the lane selection did not reach the engine args / the MX auto-off"
    " posture was not overridden by EXPLICIT ARC_LMC=1 [read $D/bootC.txt:"
    " the KNOBS render must show kvdtype=<lane> + the serve tool's own NOTE"
    " line]; the R430_C_MXREC FAIL = the QSA packed-row construction record"
    " absent or off-constant [want x2 TP ranks EXACT at the banked"
    " slot/page -- read the QSA main-KV cache lines in the engine log]; the"
    " R430_C_F2REC FAIL = the running image's own mx_layout diverged from"
    " the banked record [read $D/f2_record.txt]; the R430_C_BOOTINV FAIL ="
    " the row-width triad broke at the post-first-store seat [a strides[1]"
    " != the lane's slot width, a TP rank absent or duplicated [the"
    " tp0/tp1 terms name who announced], or the announce never fired -- no"
    " store reached the pool [read the R430_A_CHURNSTORE line]; read"
    " $D/fmreg_shapes.txt + $D/fmreg_shapes_boot.txt + the [fmreg] lines"
    " in the engine log];")

# ---- the ship texts ----------------------------------------------------------
# The r430 ship: the r429 ship's own bytes under the id swap + the runner
# pin re-emit + the lane launch. The header bullets (the vehicles) ride
# VERBATIM -- the vehicles are the same bytes; only the derived-runner
# bullet + the launch block + the intro re-tell.
SHIP_INTRO = """#!/bin/bash
# r430_ship_lmc_matrix.sh -- THE SHIP GATE for the r430 per-lane LMC matrix
# leg (the qwen4 MX packed lanes at ARC_LMC=1 under the r429 tag + the
# ladder). DERIVED, NEVER HAND-EDITED: the output of
# tools/ar/r430_make_runner.py over the tracked r429 ship (md5
# @@SHIP_SRC_MD5@@) -- every vehicle byte-identical to r429's, the runner
# re-emitted, the launch re-told with the lane argv. The ships are
# idempotent; the rig-side verify re-reads every md5 after the scp.
"""
