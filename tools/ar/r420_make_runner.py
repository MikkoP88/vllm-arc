#!/usr/bin/env python3
"""r420 - the cell-C REGISTERED-READBACK re-leg runner generator
(derived from the banked r394i as-run).

THE r418 CONVICTION this leg closes live: the stock XPU connector
hands a uint64 POINTER TENSOR to multi_layer_kv_transfer (the live
form is ALWAYS ptrs); the pre-fix shadow rebuilt every layer through
_tensor_from_ptr whose e01 form is the C-contiguous stride product
(address'(l, p, t) = (l + p) * 589,824 + t * 512) over a pool whose
true page pitch is 6,893,568 -- the engine's own address ONLY at
block 0, the misaddressed writes colliding across layers. The fix
(the p74s image's installed kit): the detector publishes the
certified page views (NB, BS, 2, HS) keyed by data_ptr into
lmcache_native._arc_pool_page_views; the shadow's ptrs branch
consumes them shape-guarded with a LOUD once-only C-contiguous
fallback for unregistered pointers.

THE PROBE BLIND SPOT (the honest conviction): the r394i FM2/FM3
probe re-read the pool through the SAME stride-blind from-ptr view
the transfer used -- comparing the transfer with itself (FM3 22/22
GREEN over a load that restored 0 of the engine's 12,672 rows;
FM2's sporadic-EQ failures were the misaddressed reads touching
foreign rows). The r420 overlay (tools/ar/r420_overlays/
r420_probe_det.py, md5 e249f56e1db9ce48e5cafa6ac78c93c6) reads
back through three INDEPENDENT oracles -- the registered page view
[reg=], basic-indexing slices of contiguous token runs [slice=],
and the pre-transfer D2H snapshot [frozen=; H2D lines print
frozen=0/0] -- with nz=1 the non-vacuity term (block 0 is the ONE
block both views address alike, so a clean line at nz=0 is NOT a
stride proof).

THIS tool derives the r420 runner from the BANKED r394i as-run
(results/2026-12-11-p77-r394i-lmc-cellc/as_run_tools/
r394i_lmc_cellc_p74r.sh, md5-gated at 463821d8d7c06e679c78d638bdee2eda)
per the r409b derivation law -- never a re-implementation:

  - global count-asserted swaps, longest-first: R394I_ -> R420_
    (108), p77_r394i_lmc_cellc -> p77_r420_lmc_cellc (1), $R/r394i/
    -> $R/r420/ (2), r416_probe_det.py -> r420_probe_det.py (2),
    r416_overlays -> r420_overlays (1), the image tag + CNAME to
    p74s, then the residual r394i -> r420 (6: the BEGIN echo's
    re-leg label, the CELL C banner, and the four carried-convention
    comment labels -- the r394h/r414/r412 history references are
    NEVER swept, and the r394h-CALIBRATED labels ride the swaps
    untouched because no r394h swap exists).
  - count-asserted needle edits (each exactly once): the FIVE
    manifest stanzas re-pinned to the p74s generation (fork_sha
    0646e706, built_by r419, parent p74r 166e69b8, grandparent p74q
    5b724a4f, great-grandparent p74p c95a9744 -- the generation
    SHIFT, never a blanket p74r sweep), the PIN block, the KIT_MD5
    block (+ the NEW XFER_MD5 pin -- the r418 transfer shadow), the
    KITMD5 preamble + the KITMD5_C echo re-tell + the NEW KITMD5_D
    gate (the 4th kit-md5 gate), the MANIFEST_OK echo, the
    FORM-pins lineage comment, the OVERLAY_DET block (+ the
    R416_DET control pin + the PROOF pin), the overlay preflight
    block (+ the r416-control gate + the OFFLINE CPU-PROOF PREFLIGHT
    -- the r418 recipe: docker run --rm --network none, NO engine
    boot, NO GPU, its FAIL a REFUSAL), the CELL C section comment,
    the FMWRAP comment's overlay attribution, the MTP window marks +
    the discriminator helpers insert, the four marks inside
    churn_cell (S1/E1 around pass 1, S2/E2 + sleep 12 + the window
    extraction around pass 2), the EXTHR pattern fix (the r394i
    substring-collision conviction: grep -v "rate: 0.0%" killed
    every line via the NATIVE hit-rate field), and the FM2/FM3
    fidelity gates -> the REGISTERED-READBACK gates + the FMREG
    geometry gate + the UNREGISTERED-fallback ABSENCE gate + the MTP
    acceptance discriminator + the HYPOTHESIS LEDGER (the three
    r418 unproven inferences get their verdicts from this leg's own
    counts).
  - full-line replaces: the BEGIN echo, the two verdict lines, the
    two NEXT lines.
  - the header replace: everything before `set -uo pipefail`
    re-authored (the r420 story, the oracle, the hypotheses, the
    decision point, the pin set, the launch recipe).
  - the honest census: the final text carries ZERO R394I_/r413/
    b70-p74r/arc-p74r/ed68d379 residues and exactly one of every
    new gate marker; the survivors are exactly the intended
    historical attributions (14 r394i + 6 r394h, printed for the
    derivation record).
"""

import difflib
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "results/2026-12-11-p77-r394i-lmc-cellc/as_run_tools/r394i_lmc_cellc_p74r.sh"
SRC_MD5 = "463821d8d7c06e679c78d638bdee2eda"
OUT = ROOT / "tools/ar/r420_lmc_cellc_p74s.sh"
DIFF = ROOT / "tools/ar/r420_overlays/DERIVATION-r420_lmc_cellc_p74s.sh.diff"

# the p74s pin set (the r419 build record)
PIN_P74S = "0646e7066dceae57a1454660de5d1b714f6371eb"
PIN_P74R = "166e69b8f10557c14e3796fff67d6f8352dff0e8"
PIN_P74Q = "5b724a4fdef693300955621df4530ac93311d148"
PIN_P74P = "c95a9744eddb61184c7d3530bd8e1e24491ee8a5"
DET_MD5_R418 = "563832177444610436af5d15639ed46c"
XFER_MD5_R418 = "6c4dd9f4372b895a8bfa7811b3ab9619"
OVERLAY_MD5_R420 = "e249f56e1db9ce48e5cafa6ac78c93c6"
R416_MD5 = "eb7a54157215e5c90bc9b72cd5237bbe"
PROOF_MD5 = "c79136a8be650be7059fea1a45be73da"

HEADER = r"""#!/usr/bin/env bash
# ==========================================================================
# r420_lmc_cellc_p74s.sh -- THE r420 CELL-C REGISTERED-READBACK RE-LEG
# (derived: NEVER hand-edited -- the tracked generator
# tools/ar/r420_make_runner.py derives this runner from the BANKED r394i
# as-run results/2026-12-11-p77-r394i-lmc-cellc/as_run_tools/
# r394i_lmc_cellc_p74r.sh @ md5 463821d8d7c06e679c78d638bdee2eda; the
# derivation diff + the honest needle census are banked beside the
# generator at tools/ar/r420_overlays/DERIVATION-r420_lmc_cellc_p74s.sh.diff)
# ==========================================================================
# THE LEG: the live cell-C re-leg on THE p74s IMAGE (the r419 build @
# p74s_fork_sha 0646e706, built_by r419, parent p74r 166e69b8,
# grandparent p74q 5b724a4f, great-grandparent p74p c95a9744) -- the
# image whose lmcint kit carries the r418 PTRS-FORM STRIDE-LOSS FIX
# (the detector publishes the certified page views (NB, BS, 2, HS)
# keyed by data_ptr into lmcache_native._arc_pool_page_views; the
# transfer shadow's ptrs branch consumes them shape-guarded, with a
# LOUD once-only C-contiguous fallback for unregistered pointers) --
# and the r420 probe overlay (the committed r418 detector bytes + the
# appended SEAT-FIXED + REGISTERED-READBACK capture block, md5
# e249f56e1db9ce48e5cafa6ac78c93c6) rides the container-layer bind
# (ARC_PD_LMCDIAG_DET, the image bytes never touched).
#
# THE ORACLE FINDING THIS LEG CLOSES (r418, convicted in bytes on the
# p74r image): the stock XPU connector hands a uint64 POINTER TENSOR
# to multi_layer_kv_transfer (the live form is ALWAYS ptrs); the
# pre-fix shadow rebuilt every layer through _tensor_from_ptr whose
# e01 form is the C-contiguous stride product -- address'(l, p, t) =
# (l + p) * 589,824 + t * 512 over a pool whose true page pitch is
# 6,893,568 (the pitch ratio 11.6875): the whole 301-block pool
# folded into super-pages 0-26, the engine's own address correct
# ONLY at block 0, the misaddressed writes COLLIDING ACROSS LAYERS.
# THE PROBE BLIND SPOT (the honest conviction): the r394i FM2/FM3
# probe re-read the pool through the SAME stride-blind from-ptr view
# the transfer used -- comparing the transfer with itself (FM3 22/22
# GREEN over a load that restored 0 of the engine's 12,672 rows);
# FM2's sporadic-EQ failures were the misaddressed reads touching
# foreign rows.
#
# THE r420 ORACLE (three independent readbacks, no from-ptr anywhere):
#   reg=    the REGISTERED page view (the r418 registry -- the one
#           seat that still sees the certified tensors)
#   slice=  basic-indexing slices of contiguous token runs (no
#           advanced-indexing kernel)
#   frozen= the pre-transfer D2H snapshot (store transfers only; the
#           H2D lines print frozen=0/0)
#   nz=1    the NON-VACUITY term: max block >= 1 -- block 0 is the
#           ONE block both the true and the C-contiguous view address
#           alike, so a clean line at nz=0 is NOT a stride proof
#
# THE THREE r418 UNPROVEN INFERENCES GET THEIR VERDICTS:
#   H1  the store-side sporadic-EQ class was the blind view's own
#       misread -> proven by the frozen+registered+slice readbacks
#       all clean (the r394i 708/714 shape never re-fires on the
#       true view)
#   H2  the registry publish covers the whole live path -> proven by
#       the UNREGISTERED-FALLBACK ABSENCE gate (zero fallback lines,
#       zero readback gaps)
#   H3  the zero draft acceptance on the loaded pass was the
#       misaddressed load corrupting the draft's KV -> decided by the
#       NEW MTP ACCEPTANCE DISCRIMINATOR (the serve-log window marks
#       bound inside churn_cell; the 10s SpecDecoding interval deltas
#       per window sum to accepted/drafted; RECOVERED [>= half the
#       native rate] vs DEGENERATE [< a tenth] vs UNRESOLVED [thin
#       windows, never green]; the calibration measured on the banked
#       r394i serve log: p1 native 238-of-426 accepted [rate 0.559]
#       vs p2 loaded 1-of-1,338 [rate 0.0008])
#
# THE DECISION POINT: the churn-cell score-level identity contract
# (carried verbatim) -- p2 coherent + answer-identity = the p2-SALAD
# class CLOSED BY THE r418 FIX (the corruption was the stride loss);
# p2 still SALAD over a byte-true seam = the r409b consumer set
# RE-OPENS on real evidence. The hypothesis ledger line
# (r420_hypotheses: H1 | H2 | H3 | identity_contract) is the bank's
# primary record; the docs re-tell reads it verbatim.
#
# THE EXTHR PATTERN FIX (the r394i conviction): the substring
# collision (grep -v "rate: 0.0%" killed every line via the NATIVE
# hit-rate field on the same line) is fixed in this derivation:
# grep -v "External prefix cache hit rate: 0.0%" -- the gate now
# sees the real non-zero external lines.
#
# THE OFFLINE PROOF PREFLIGHT (NEW, the r418 recipe): the probe
# vehicle gets its complete CPU proof ON THIS IMAGE'S OWN BYTES
# BEFORE the live leg (docker run --rm --network none -- NO engine
# boot, NO GPU, W14 still up): tools/ar/r420_probeproof_p74s.py @
# md5 c79136a8be650be7059fea1a45be73da over the shipped overlay +
# the committed r416 control (tools/ar/r416_overlays/
# r416_probe_det.py @ eb7a54157215e5c90bc9b72cd5237bbe -- the N2
# inertness + RED twin); its FAIL is a REFUSAL (no live leg on a
# broken vehicle).
#
# THE PIN SET (every image-side dependency verified before the boot):
#   image  vllm-arc:v0.30.0-b70-p74s (CNAME arc-p74s)
#   p74s_fork_sha=0646e7066dceae57a1454660de5d1b714f6371eb (built_by r419)
#   KIT_MD5=1c4ae5e9 (adapter, INHERITED) / DET_MD5=56383217 (the r418
#   detector) / XFER_MD5=6c4dd9f4 (the r418 transfer shadow -- the NEW
#   4th kit-md5 gate) / HMA_MD5=8348b5bb (unchanged)
#   SERVE_MD5=c02fa7a2 + backup 3039353f (verified in place, never re-shipped)
#   OVERLAY_DET=$R/r420/r420_probe_det.py @ e249f56e1db9ce48e5cafa6ac78c93c6
#   R416_DET=$R/r420/r416_probe_det.py @ eb7a54157215e5c90bc9b72cd5237bbe
#   PROOF=$R/r420/r420_probeproof_p74s.py @ c79136a8be650be7059fea1a45be73da
#
# THE RECIPE (ship and launch in SEPARATE ssh calls, md5-verified):
#   ship: tools/ar/r420_ship_cellc.sh (the overlay + the r416 control +
#             the proof -> /root/build/r420/, the runner -> /root/build/;
#             pre-mkdir /root/build/p77_r420_lmc_cellc)
#   ssh rig: mkdir -p /root/build/r420 /root/build/p77_r420_lmc_cellc
#   ssh rig: nohup setsid bash /root/build/r420_lmc_cellc_p74s.sh \
#     > /root/build/p77_r420_lmc_cellc/leg.log 2>&1 &
# the EXIT trap restores W14 (the r262 CLEAN recipe); never a second
# arc leg while one is live; never kill the foreign containers.
"""

# ---------------------------------------------------------------------------
# the five manifest stanzas (the generation SHIFT -- needle edits, never a
# blanket p74r sweep: the parent chain SHIFTS one generation)
# ---------------------------------------------------------------------------
STANZA_FORK_OLD = """docker run --rm --entrypoint /bin/bash "$IMG" -c \\
  'grep -o "p74r_fork_sha=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \\
  | grep -q "p74r_fork_sha=$PIN" \\
  || { echo "R420_MANIFEST_STALE (no p74r_fork_sha=$PIN -- not the r413 build)"; exit 1; }"""
STANZA_FORK_NEW = """docker run --rm --entrypoint /bin/bash "$IMG" -c \\
  'grep -o "p74s_fork_sha=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \\
  | grep -q "p74s_fork_sha=$PIN" \\
  || { echo "R420_MANIFEST_STALE (no p74s_fork_sha=$PIN -- not the r419 build)"; exit 1; }"""
STANZA_BUILT_OLD = """docker run --rm --entrypoint /bin/bash "$IMG" -c \\
  'grep -o "p74r_built_by=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \\
  | grep -q "p74r_built_by=r413" \\
  || { echo "R420_NOT_THE_R413_BUILD"; exit 1; }"""
STANZA_BUILT_NEW = """docker run --rm --entrypoint /bin/bash "$IMG" -c \\
  'grep -o "p74s_built_by=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \\
  | grep -q "p74s_built_by=r419" \\
  || { echo "R420_NOT_THE_R419_BUILD"; exit 1; }"""
STANZA_PARENT_OLD = """docker run --rm --entrypoint /bin/bash "$IMG" -c \\
  'grep -o "p74r_parent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \\
  | grep -q "p74r_parent=p74q_fork_sha=$PARENT" \\
  || { echo "R420_PARENT_PIN_MISMATCH (need the p74q parent pin 5b724a4f)"; exit 1; }"""
STANZA_PARENT_NEW = """docker run --rm --entrypoint /bin/bash "$IMG" -c \\
  'grep -o "p74s_parent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \\
  | grep -q "p74s_parent=p74r_fork_sha=$PARENT" \\
  || { echo "R420_PARENT_PIN_MISMATCH (need the p74r parent pin 166e69b8)"; exit 1; }"""
STANZA_GRAND_OLD = """docker run --rm --entrypoint /bin/bash "$IMG" -c \\
  'grep -o "p74r_grandparent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \\
  | grep -q "p74r_grandparent=p74p_fork_sha=$GRAND" \\
  || { echo "R420_GRANDPARENT_PIN_MISMATCH (need the p74p grandparent pin c95a9744)"; exit 1; }"""
STANZA_GRAND_NEW = """docker run --rm --entrypoint /bin/bash "$IMG" -c \\
  'grep -o "p74s_grandparent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \\
  | grep -q "p74s_grandparent=p74q_fork_sha=$GRAND" \\
  || { echo "R420_GRANDPARENT_PIN_MISMATCH (need the p74q grandparent pin 5b724a4f)"; exit 1; }"""
STANZA_GREAT_OLD = """docker run --rm --entrypoint /bin/bash "$IMG" -c \\
  'grep -o "p74r_greatgrandparent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \\
  | grep -q "p74r_greatgrandparent=p74o_fork_sha=$GREAT" \\
  || { echo "R420_GREATGRANDPARENT_PIN_MISMATCH (need the p74o great-grandparent pin 6281109a)"; exit 1; }"""
STANZA_GREAT_NEW = """docker run --rm --entrypoint /bin/bash "$IMG" -c \\
  'grep -o "p74s_greatgrandparent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \\
  | grep -q "p74s_greatgrandparent=p74p_fork_sha=$GREAT" \\
  || { echo "R420_GREATGRANDPARENT_PIN_MISMATCH (need the p74p great-grandparent pin c95a9744)"; exit 1; }"""

PIN_BLOCK_OLD = """PIN=166e69b8f10557c14e3796fff67d6f8352dff0e8      # p74r (the r413 build)
PARENT=5b724a4fdef693300955621df4530ac93311d148   # p74q
GRAND=c95a9744eddb61184c7d3530bd8e1e24491ee8a5   # p74p
GREAT=6281109abd73a764179be7429bb4136c20d39298   # p74o"""
PIN_BLOCK_NEW = """PIN=0646e7066dceae57a1454660de5d1b714f6371eb      # p74s (the r419 build)
PARENT=166e69b8f10557c14e3796fff67d6f8352dff0e8   # p74r
GRAND=5b724a4fdef693300955621df4530ac93311d148   # p74q
GREAT=c95a9744eddb61184c7d3530bd8e1e24491ee8a5   # p74p"""

KIT_BLOCK_OLD = """KIT_MD5=1c4ae5e92f6179db074c93952d89a869         # \
the CONVERGED kit adapter (r393+r396+r398+r400+r402+r405+r407+r410)
DET_MD5=ed68d3793e481417bd5cfd8977b88169         # the r412 kit detector (the BOTH-positions guard + the dim1rec \
canonicalization + the form= announce)
HMA_MD5=8348b5bbf3d1ea1d318594d2e7740ccf          # the unchanged HMA connector"""
KIT_BLOCK_NEW = """KIT_MD5=1c4ae5e92f6179db074c93952d89a869         # \
the CONVERGED kit adapter (r393+r396+r398+r400+r402+r405+r407+r410) \
-- the INHERITED set (byte-identical at p74s)
DET_MD5=563832177444610436af5d15639ed46c         # the r418 kit detector (the registry publish: the certified page \
views keyed by data_ptr into lmcache_native._arc_pool_page_views)
XFER_MD5=6c4dd9f4372b895a8bfa7811b3ab9619        # the r418 transfer shadow (the ptrs-branch page-view consume, \
shape-guarded + the loud unregistered fallback)
HMA_MD5=8348b5bbf3d1ea1d318594d2e7740ccf          # the unchanged HMA connector"""

OVERLAY_BLOCK_OLD = """OVERLAY_DET=$R/r420/r420_probe_det.py  # the cell-C FM2/FM3
                        # probe overlay (the committed detector
                        # bytes + the appended capture block;
                        # container-layer bind, the image bytes
                        # never touched)
OVERLAY_DET_MD5=""" + R416_MD5
OVERLAY_BLOCK_NEW = """OVERLAY_DET=$R/r420/r420_probe_det.py  # the cell-C FM2/FM3
                        # probe overlay (the committed r418
                        # detector bytes + the appended SEAT-FIXED
                        # + REGISTERED-READBACK capture block;
                        # container-layer bind, the image bytes
                        # never touched)
OVERLAY_DET_MD5=""" + OVERLAY_MD5_R420 + """
R416_DET=$R/r420/r416_probe_det.py   # the committed r416 control
                        # overlay (the N2 twin: the offline proof's
                        # inertness + RED controls -- the stride-
                        # blind readback stays inert beside the r420
                        # wrap)
R416_DET_MD5=""" + R416_MD5 + """
PROOF=$R/r420/r420_probeproof_p74s.py  # the offline CPU proof (the
                        # r418 recipe: docker run --rm --network
                        # none, NO engine boot, NO GPU -- the proof
                        # of the probe vehicle on the image's own
                        # bytes BEFORE the live leg)
PROOF_MD5=""" + PROOF_MD5

LINEAGE_COMMENT_OLD = """# the installed FORM pins the lane DEPENDS ON (the r363b law): the r383
# trio verbatim (unchanged bytes -- the
# p74m/p74n/p74o/p74p/p74q/p74r
# overlays touched only the lmcint kit [p74q: the adapter + the
# detector; p74r: the detector only -- the 1-FILE form back, the
# p74j-through-p74p convention])"""
LINEAGE_COMMENT_NEW = """# the installed FORM pins the lane DEPENDS ON (the r363b law): the r383
# trio verbatim (unchanged bytes -- the
# p74m/p74n/p74o/p74p/p74q/p74r/p74s
# overlays touched only the lmcint kit [p74q: the adapter + the
# detector; p74r: the detector only; p74s: the detector + the
# transfer shadow -- the 2-FILE lmcint overlay of the r418 fix])"""

KITMD5_PREAMBLE_OLD = """# the r412 detector md5 + the unchanged HMA connector -- the r413
# build's in-image asserts re-proved the full set (the 201 carried
# adapter forms + 31 detector [12 carried r410 + 19 new r412] + the
# count law + the 23 stale forms GONE); the runner spot-checks the
# three files the register walk itself depends on"""
KITMD5_PREAMBLE_NEW = """# the r418 detector + transfer shadow md5s + the unchanged HMA
# connector -- the r419 build's in-image asserts re-proven the full
# derived needle set (312 pins = 286 positive + 26 GONE, derived
# not asserted); the runner spot-checks the FOUR files the register
# walk itself depends on"""

KITMD5_C_OLD = """[ "${KITMD5_C:-x}" = "$DET_MD5" ] \\
  || { echo "R420_LMCKIT_STALE (lmcint/lmc_kvfmt_detector.py md5='$KITMD5_C' != $DET_MD5 -- the r412 detector [the \
BOTH-positions guard + the dim1rec canonicalization + the form= announce] did NOT land; the stale-kit arm fired)"; \
exit 1; }"""
KITMD5_C_NEW = """[ "${KITMD5_C:-x}" = "$DET_MD5" ] \\
  || { echo "R420_LMCKIT_STALE (lmcint/lmc_kvfmt_detector.py md5='$KITMD5_C' != $DET_MD5 -- the r418 detector [the \
registry publish: the certified page views keyed by data_ptr] did NOT land; the stale-kit arm fired)"; exit 1; }
KITMD5_D=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \\
  'md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py 2>/dev/null | \
cut -d" " -f1' 2>/dev/null | head -1)
[ "${KITMD5_D:-x}" = "$XFER_MD5" ] \\
  || { echo "R420_LMCKIT_STALE (lmcint/lmc_twohs_transfer.py md5='$KITMD5_D' != $XFER_MD5 -- the r418 transfer \
shadow [the ptrs-branch page-view consume + the loud unregistered fallback] did NOT land; the stale-kit arm fired)"; \
exit 1; }"""

MANIFEST_OK_OLD = """echo "R420_MANIFEST_OK (p74r @ $PIN, the r413 build, p74q parent, \
p74p grandparent, p74o great-grandparent; the lane's installed-byte dependencies \
re-proven: the r383 trio + THE W13B ARM SET + THE LMC KIT SET [the r410 adapter \
$KIT_MD5 + the r412 detector $DET_MD5 + the HMA connector $HMA_MD5])\""""
MANIFEST_OK_NEW = """echo "R420_MANIFEST_OK (p74s @ $PIN, the r419 build, p74r parent, \
p74q grandparent, p74p great-grandparent; the lane's installed-byte dependencies \
re-proven: the r383 trio + THE W13B ARM SET + THE LMC KIT SET [the r410-lineage \
adapter $KIT_MD5 + the r418 detector $DET_MD5 + the r418 transfer shadow $XFER_MD5 \
+ the HMA connector $HMA_MD5])\""""

PREFLIGHT_OLD = """# ---- THE r416 OVERLAY PREFLIGHT (the cell-C probe vehicle: the
# derived file must be in place at its derivation md5 BEFORE the
# cell-C boot -- the docker file-bind on a missing source
# auto-creates an EMPTY DIR and the boot dies loud [the
# rig-model-dir-names law]; the p74r IMAGE bytes are never touched,
# every image-side gate below still runs against the image) ----
OMD=$(md5sum "$OVERLAY_DET" 2>/dev/null | cut -d' ' -f1)
if [ "$OMD" = "$OVERLAY_DET_MD5" ]; then
  echo "R420_OVERLAY_OK (the probe kit in place: detector $OMD -- container-layer bind over the installed detector \
path, the image bytes untouched)"
else
  echo "R420_OVERLAY: FAIL (detector=$OMD want=$OVERLAY_DET_MD5 -- ship tools/ar/r420_overlays/r420_probe_det.py to \
$R/r420/ first, md5-verified, in its own ssh call; the cell-C boot will die loud on the missing bind without it)"; \
GATE_FAIL=$((GATE_FAIL+1))
fi"""
PREFLIGHT_NEW = """# ---- THE r420 OVERLAY + CONTROL + PROOF PREFLIGHT (the cell-C
# probe vehicle: the derived files must be in place at their
# derivation md5s BEFORE the cell-C boot -- the docker file-bind on
# a missing source auto-creates an EMPTY DIR and the boot dies loud
# [the rig-model-dir-names law]; the p74s IMAGE bytes are never
# touched, every image-side gate below still runs against the
# image) ----
OMD=$(md5sum "$OVERLAY_DET" 2>/dev/null | cut -d' ' -f1)
if [ "$OMD" = "$OVERLAY_DET_MD5" ]; then
  echo "R420_OVERLAY_OK (the probe kit in place: detector $OMD -- container-layer bind over the installed detector \
path, the image bytes untouched)"
else
  echo "R420_OVERLAY: FAIL (detector=$OMD want=$OVERLAY_DET_MD5 -- ship tools/ar/r420_overlays/r420_probe_det.py to \
$R/r420/ first, md5-verified, in its own ssh call; the cell-C boot will die loud on the missing bind without it)"; \
GATE_FAIL=$((GATE_FAIL+1))
fi
RMD=$(md5sum "$R416_DET" 2>/dev/null | cut -d' ' -f1)
if [ "$RMD" = "$R416_DET_MD5" ]; then
  echo "R420_R416CONTROL_OK (the committed r416 control overlay in place @ $RMD -- the offline proof's N2 twin: the \
inertness + RED controls)"
else
  echo "R420_R416CONTROL: FAIL (r416=$RMD want=$R416_DET_MD5 -- ship tools/ar/r416_overlays/r416_probe_det.py to \
$R/r420/ too; the offline proof REFUSES without it)"; GATE_FAIL=$((GATE_FAIL+1))
fi
# ---- THE OFFLINE CPU PROOF (the r418 recipe: a docker run --rm
# --network none transient over the image's OWN bytes -- NO engine
# boot, NO GPU, W14 still up): the probe vehicle's complete offline
# proof BEFORE the live leg; its FAIL is a REFUSAL (no live leg on
# a broken vehicle -- the proof is deterministic on the shipped
# bytes; a RAM-class death is distinguishable in the output [the
# allocation error], re-run once after checking free -g) ----
PMD=$(md5sum "$PROOF" 2>/dev/null | cut -d' ' -f1)
if [ "$PMD" != "$PROOF_MD5" ]; then
  echo "R420_PROBEPROOF: REFUSED (proof=$PMD want=$PROOF_MD5 -- ship tools/ar/r420_probeproof_p74s.py to $R/r420/ \
first, md5-verified, in its own ssh call)"; exit 1
fi
docker run --rm --network none \\
  -v "$PROOF":/tmp/x.py:ro \\
  -v "$OVERLAY_DET":/tmp/ov.py:ro \\
  -v "$R416_DET":/tmp/r416.py:ro \\
  --entrypoint /bin/bash "$IMG" -c \\
  'SP=/opt/venv/lib/python3.12/site-packages; find $SP/vllm_gaudi -name __pycache__ -type d -exec rm -rf {} + \
2>/dev/null || true; export LD_LIBRARY_PATH=/opt/venv/lib:$SP/torch/lib; /opt/venv/bin/python /tmp/x.py --overlay \
/tmp/ov.py --overlay-md5 '"$OVERLAY_DET_MD5"' --r416 /tmp/r416.py --r416-md5 '"$R416_DET_MD5" \\
  > "$D/probeproof.txt" 2>&1 || true
tail -3 "$D/probeproof.txt" 2>/dev/null || true
if grep -q "^R420_PROBEPROOF_OK" "$D/probeproof.txt" 2>/dev/null; then
  echo "R420_PROBEPROOF_OK (the offline CPU proof GREEN on this image's own bytes + the shipped overlay + the r416 \
control -- the wheel-hook route, the registry geometry, the D2H/H2D byte classes, the registered readback, the \
unregistered loud fallback, the r416 inertness + RED twin, the shape refusal; the full run banked at \
$D/probeproof.txt)"
else
  echo "R420_PROBEPROOF: REFUSED (the offline proof did not reach R420_PROBEPROOF_OK -- read $D/probeproof.txt; NO \
live leg on a broken vehicle: a deterministic byte-class FAIL convicts the shipped bytes [fix + re-ship], a \
RAM-class death shows as the allocation error [re-run after free -g])"; exit 1
fi"""

CELLC_OLD = """# ===================== CELL C (NEW r420): THE FM2/FM3 SEAM PROBE =====================
# THE SEAT-FIXED RE-LEG (the r416 overlay): the probe derives from
# the COMMITTED detector bytes + the appended SEAT-FIXED capture
# block, md5-gated at the preflight, mounted container-layer via
# the serve script's ARC_PD_LMCDIAG_DET knob (the r409b mechanism,
# probe-proven live; the image bytes untouched). The wrap ADDS
# capture, never behavior; the shadow runs UNMODIFIED; the seat is
# the DeviceOps INSTANCE attribute (the e01 re-pin's own bind
# point, the route the stock caller walks -- the r394h conviction
# closed here). The CPU store is container-local
# (LMCACHE_LOCAL_CPU=True in the serve environ): the fresh boot
# starts EMPTY, pass 1 native. The store->churn->load cycle runs
# the carried churn_cell recipe VERBATIM (the single call site);
# its internal gate echoes keep the _A_-tagged convention VERBATIM
# from r394h -- the labels are cosmetic at a single call site (the
# carried-convention record; the attribution is the call position);
# the cellA_* preserve/restore guards around the call are NO-OPS by
# construction (the cell never ran; every move is [ -f ]-guarded)
# and the cellC_* copies stay banked as the probe evidence. THE
# EXPECTED HONEST SHAPE: the churn-cell score gate re-fires the
# KNOWN-OPEN p2-SALAD consumer class (the probe adds capture never
# behavior -- the class cannot move on this leg); every OTHER gate
# green = the seam proven byte-true live."""
CELLC_NEW = """# ===================== CELL C (NEW r420): THE FM2/FM3 SEAM PROBE =====================
# THE REGISTERED-READBACK RE-LEG (the r420 overlay): the probe
# derives from the COMMITTED r418 detector bytes + the appended
# SEAT-FIXED + REGISTERED-READBACK capture block, md5-gated at the
# preflight, mounted container-layer via the serve script's
# ARC_PD_LMCDIAG_DET knob (the r409b mechanism, probe-proven live;
# the image bytes untouched). The wrap ADDS capture, never
# behavior; the shadow runs as installed (the r418 fix pair); the
# seat is the DeviceOps INSTANCE attribute (the e01 re-pin's own
# bind point, the route the stock caller walks -- the r394h
# conviction closed at r394i). THE r418 ORACLE FINDING CLOSED HERE:
# the r394i probe re-read the pool through the SAME stride-blind
# from-ptr view the transfer used -- comparing the transfer with
# itself (FM3 22/22 GREEN over a load that restored 0 of 12,672
# rows); the r420 overlay reads back through the REGISTERED page
# view [reg=], the independent basic-indexing slices [slice=], and
# -- D2H only -- the frozen pre-transfer snapshot [frozen=], so a
# green line is a TRUE byte-fidelity proof and nz=1 is the
# non-vacuity term (block 0 is the one block both views address
# alike). The CPU store is container-local
# (LMCACHE_LOCAL_CPU=True in the serve environ): the fresh boot
# starts EMPTY, pass 1 native. The store->churn->load cycle runs
# the carried churn_cell recipe VERBATIM (the single call site)
# with the NEW MTP window marks + the discriminator at the cell
# gates; its internal gate echoes keep the _A_-tagged convention
# VERBATIM from r394h -- the labels are cosmetic at a single call
# site (the carried-convention record; the attribution is the call
# position); the cellA_* preserve/restore guards around the call
# are NO-OPS by construction (the cell never ran; every move is
# [ -f ]-guarded) and the cellC_* copies stay banked as the probe
# evidence. THE EXPECTED HONEST SHAPE: the churn-cell score contract
# is THE DECISION POINT (held = the p2-SALAD class CLOSED by the
# r418 fix; p2 still SALAD over a byte-true seam = the r409b
# consumer set re-opens on real evidence) + the MTP acceptance
# discriminator decides H3; every OTHER gate green = the seam
# proven byte-true live on the TRUE readbacks."""

FMWRAP_ATTR_OLD = "r416 overlay's own bytes, md5-gated at the preflight) ----"
FMWRAP_ATTR_NEW = "r420 overlay's own bytes [the r416-lineage seat mechanism], md5-gated at the preflight) ----"

MTP_HELPERS_NEW = """# ---- THE MTP WINDOW MARKS + THE DISCRIMINATOR (r420 NEW: the
# third r418 UNPROVEN inference -- the zero draft acceptance on
# the loaded pass [the r394i bank: p1 native 238-of-426 accepted
# vs p2 loaded 1-of-1,338] -- gets its deciding gate: logmark takes
# the serve log's line count, the marks inside churn_cell bound the
# pass-1 [native] + pass-2 [loaded] windows, spec_window extracts
# each window's SpecDecoding interval lines, and mtp_class sums
# accepted/drafted per window and discriminates RECOVERED [>= half
# the native rate] from DEGENERATE [< a tenth] from UNRESOLVED [a
# thin window -- never green over thin evidence]) ----
logmark() {  # the serve log's current line count (a window bound)
  docker exec $CNAME wc -l /root/serve_full.log 2>/dev/null | awk '{print $1}' | head -1
}
spec_window() {  # $1 from-line $2 to-line $3 out: the window's SpecDecoding lines
  docker exec $CNAME sed -n "${1},${2}p" /root/serve_full.log 2>/dev/null \\
    | grep "SpecDecoding metrics" > "$D/$3" || true
}
mtp_class() {  # $1 $2 window files, $3 $4 window spans -> the discriminator line
  python3 -c '
import re, sys
def rd(p):
    acc = dr = 0
    try:
        with open(p, "r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                a = re.search(r"Accepted: (\\d+) tokens", ln)
                d = re.search(r"Drafted: (\\d+) tokens", ln)
                if a and d:
                    acc += int(a.group(1))
                    dr += int(d.group(1))
    except OSError:
        pass
    return acc, dr
a1, d1 = rd(sys.argv[1])
a2, d2 = rd(sys.argv[2])
r1 = (a1 / d1) if d1 else 0.0
r2 = (a2 / d2) if d2 else 0.0
ratio = (r2 / r1) if r1 else 0.0
if d1 >= 60 and d2 >= 60 and ratio >= 0.5:
    cls = "RECOVERED"
elif d1 >= 60 and d2 >= 60 and ratio < 0.1:
    cls = "DEGENERATE"
else:
    cls = "UNRESOLVED"
print("p1_acc={} p1_dr={} p1_rate={:.4f} p1_win={} | p2_acc={} p2_dr={} p2_rate={:.4f} p2_win={} | ratio={:.4f} | \
class={}".format(a1, d1, r1, sys.argv[3], a2, d2, r2, sys.argv[4], ratio, cls))' "$1" "$2" "$3" "$4"
}
churn_cell() {  # THE CHURN-CELL GATE: pass 1 (native + store) ->"""

CHURN_CELL_HEAD = "churn_cell() {  # THE CHURN-CELL GATE: pass 1 (native + store) ->"

MARK_S1_NEEDLE = '  churn_probe_pass CHURN1 "$D/churn_pass1.out"'
MARK_S1_NEW = """  MTP_S1=$(logmark)
  echo "mtp_mark s1=$MTP_S1 (the pass-1 native window opens)" | tee -a "$D/markers.txt"
""" + MARK_S1_NEEDLE

MARK_E1_NEEDLE = "  sleep 20   # the lag-path store flush (off-thread) completes"
MARK_E1_NEW = """  sleep 20   # the lag-path store flush (off-thread) completes
  MTP_E1=$(logmark)
  echo "mtp_mark e1=$MTP_E1 (the pass-1 native window closes; the banked shape: rate ~0.5x)" | tee -a \
"$D/markers.txt" """

MARK_S2_NEEDLE = '  churn_probe_pass CHURN2 "$D/churn_pass2.out"'
MARK_S2_NEW = """  MTP_S2=$(logmark)
  echo "mtp_mark s2=$MTP_S2 (the pass-2 loaded window opens)" | tee -a "$D/markers.txt"
""" + MARK_S2_NEEDLE

MARK_E2_NEEDLE = ('  docker exec $CNAME grep -n "LMCache load event: req=" '
                  '/root/serve_full.log > "$D/load_event_lines.txt" 2>/dev/null || true')
MARK_E2_NEW = """  sleep 12   # the loaded pass's last 10s spec interval flushes
  MTP_E2=$(logmark)
  echo "mtp_mark e2=$MTP_E2 (the pass-2 loaded window closes; the discriminator reads it)" | tee -a "$D/markers.txt"
  spec_window "$(( ${MTP_S1:-0} + 1 ))" "${MTP_E1:-0}" "spec_win_p1.txt"
  spec_window "$(( ${MTP_S2:-0} + 1 ))" "${MTP_E2:-0}" "spec_win_p2.txt"
""" + MARK_E2_NEEDLE

FM_BLOCK_OLD = """# ---- THE FM2/FM3 FIDELITY GATES (the fix chain's live seam proof [the
# r410 view + the r412 guard]:
# every store transfer [fm2 D2H] and every load transfer [fm3 H2D]
# byte-true per layer -- the pool rows re-read at the same slots
# == the object rows, the view-ness law enforced [views==layers];
# a capture-fail line is the probe's own failure class, gated) ----
FM2_TOT=$(gcount "\\[fm2\\]")
FM2_OKN=$(gcount "\\[fm2\\] D2H layers=11/11 views=11/11")
FM3_TOT=$(gcount "\\[fm3\\]")
FM3_OKN=$(gcount "\\[fm3\\] H2D layers=11/11 views=11/11")
FMCAPN=$(gcount "\\[fmcap\\]")
FMSKIPN=$(gcount "\\[fmskip\\]")
FMRTN=$(gcount "\\[fmroute\\]")
echo "fm_census fm2=$FM2_TOT clean=$FM2_OKN fm3=$FM3_TOT clean3=$FM3_OKN fmcap=$FMCAPN fmskip=$FMSKIPN \
fmroute=$FMRTN" | tee -a "$D/markers.txt"
if [ "${FM2_TOT:-0}" -ge 1 ] && [ "${FM2_TOT:-0}" = "${FM2_OKN:-0}" ] && [ "${FMCAPN:-1}" = "0" ]; then
  echo "R420_C_FM2_OK (the STORE fidelity: x$FM2_TOT store transfers, ALL byte-true [layers=11/11 views=11/11] -- \
the stored object rows == the pool rows the shadow gathered, per layer; the view-ness law held; zero capture fails)"
else
  echo "R420_C_FM2: FAIL (fm2 lines=${FM2_TOT:-0} clean=${FM2_OKN:-0} fmcap=${FMCAPN:-NA} -- a store-side scramble, \
a view-copy, or a capture fail fired: read $D/fm_capture_lines.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${FM3_TOT:-0}" -ge 1 ] && [ "${FM3_TOT:-0}" = "${FM3_OKN:-0}" ]; then
  echo "R420_C_FM3_OK (the LOAD fidelity: x$FM3_TOT load transfers, ALL byte-true -- the written pool rows == the \
source bytes; the load-side misplacement class ABSENT at the seam)"
else
  echo "R420_C_FM3: FAIL (fm3 lines=${FM3_TOT:-0} clean=${FM3_OKN:-0} -- a load-side misplacement fired at the seam: \
read $D/fm_capture_lines.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi"""

FM_BLOCK_NEW = """# ---- THE FM2/FM3 FIDELITY GATES (r420: THE REGISTERED-READBACK
# RE-LEG -- the r418 oracle finding: the r394i probe re-read the
# pool through the SAME stride-blind from-ptr view the transfer
# used, comparing the transfer with itself; the r420 overlay reads
# back through the REGISTERED page view [reg=], the independent
# basic-indexing slices [slice=], and -- D2H only -- the frozen
# pre-transfer snapshot [frozen=; H2D lines print frozen=0/0]; nz=1
# is the NON-VACUITY term [max block >= 1: block 0 is the one
# block both the true and the C-contiguous view address alike, so
# a clean line at nz=0 is NOT a stride proof]; green iff every
# line of the family is fully clean AND non-vacuous AND zero
# capture fails) ----
FM2_TOT=$(gcount "\\[fm2\\]")
FM2_OKN=$(gcount "\\[fm2\\] D2H layers=11/11 views=11/11 n=[0-9]* form=ptrs readback=reg=11/11 slice=11/11 \
frozen=11/11 nz=1 blk=[0-9]*-[0-9]*of[0-9]* fails=\\[\\]")
FM2_NZN=$(gcount "\\[fm2\\] D2H .*nz=1 blk=")
FM3_TOT=$(gcount "\\[fm3\\]")
FM3_OKN=$(gcount "\\[fm3\\] H2D layers=11/11 views=11/11 n=[0-9]* form=ptrs readback=reg=11/11 slice=11/11 \
frozen=0/0 nz=1 blk=[0-9]*-[0-9]*of[0-9]* fails=\\[\\]")
FM3_NZN=$(gcount "\\[fm3\\] H2D .*nz=1 blk=")
FMCAPN=$(gcount "\\[fmcap\\]")
FMSKIPN=$(gcount "\\[fmskip\\]")
FMRTN=$(gcount "\\[fmroute\\]")
echo "fm_census fm2=$FM2_TOT clean=$FM2_OKN nz=$FM2_NZN fm3=$FM3_TOT clean3=$FM3_OKN nz3=$FM3_NZN fmcap=$FMCAPN \
fmskip=$FMSKIPN fmroute=$FMRTN" | tee -a "$D/markers.txt"
if [ "${FM2_TOT:-0}" -ge 1 ] && [ "${FM2_TOT:-0}" = "${FM2_OKN:-0}" ] && [ "${FM2_OKN:-0}" = "${FM2_NZN:-0}" ] && [ \
"${FMCAPN:-1}" = "0" ]; then
  echo "R420_C_FM2_OK (the STORE fidelity on the REGISTERED readback: x$FM2_TOT store transfers, ALL byte-true per \
layer [layers=11/11 views=11/11, the registered view + the independent slices + the frozen snapshot all 11/11, nz=1] \
-- the stored object rows == the pool rows on every TRUE readback; the r394i sporadic-EQ class decided by this line)"
else
  echo "R420_C_FM2: FAIL (fm2 lines=${FM2_TOT:-0} clean=${FM2_OKN:-0} nz=${FM2_NZN:-0} fmcap=${FMCAPN:-NA} -- a \
store-side divergence, a registry miss, a frozen divergence, or a capture fail fired: read \
$D/fm_capture_lines.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${FM3_TOT:-0}" -ge 1 ] && [ "${FM3_TOT:-0}" = "${FM3_OKN:-0}" ] && [ "${FM3_OKN:-0}" = "${FM3_NZN:-0}" ]; then
  echo "R420_C_FM3_OK (the LOAD fidelity on the REGISTERED readback: x$FM3_TOT load transfers, ALL byte-true per \
layer [the registered view + the independent slices, nz=1] -- the written pool rows == the source bytes on every \
TRUE readback; the load-side misplacement class ABSENT at the seam -- THE LIVE XPU PROOF OF STRIDED ADVANCED \
INDEXING)"
else
  echo "R420_C_FM3: FAIL (fm3 lines=${FM3_TOT:-0} clean=${FM3_OKN:-0} nz=${FM3_NZN:-0} -- a load-side misplacement \
fired at the seam on the true readbacks: read $D/fm_capture_lines.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
# ---- THE FMREG GEOMETRY GATE (r420: the registry's once-per-process
# announce -- every [fmreg] line must carry the TRUE pool geometry,
# strides (6893568, 512, 256, 1) [the per-token interleave page
# pitch, NOT the C-contiguous 589,824 the from-ptr reconstruction
# assumed]; a FROMPTR-FAIL/ANNOUNCE-FAIL line is the announce's own
# failure class, gated) ----
FMREG_TOT=$(gcount "\\[fmreg\\] reg_n=")
FMREG_OK=$(gcount "\\[fmreg\\] reg_n=[0-9]* shape=(301, 1152, 2, 256) strides=(6893568, 512, 256, 1)")
FMREG_FAILN=$(gcount "\\[fmreg\\] .*-FAIL")
echo "fmreg_census tot=$FMREG_TOT ok=$FMREG_OK fail=$FMREG_FAILN" | tee -a "$D/markers.txt"
if [ "${FMREG_TOT:-0}" -ge 1 ] && [ "${FMREG_TOT:-0}" = "${FMREG_OK:-0}" ] && [ "${FMREG_FAILN:-1}" = "0" ]; then
  echo "R420_C_FMREG_OK (the registry announce x$FMREG_TOT, every line carrying the TRUE strides (6893568, 512, 256, \
1) -- the registered views ARE the certified page views, never from-ptr reconstructions)"
else
  echo "R420_C_FMREG: FAIL (fmreg lines=${FMREG_TOT:-0} true-stride=${FMREG_OK:-0} fail=${FMREG_FAILN:-NA} -- the \
registry geometry diverged or the announce failed: read $D/fm_capture_lines.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
# ---- THE UNREGISTERED-FALLBACK ABSENCE GATE (r420: the r418 fix's
# loud C-contiguous fallback [the shadow's once-only line] + the
# overlay's readback gap marker [UNREG-READBACK in a fails list] --
# on the live path EVERY pool pointer must carry a REGISTERED page
# view [the detector publishes them at discover]; any fallback line
# = a pointer the registry never saw = the misaddressing class LIVE
# = RED) ----
UNREG_C=$(gcount "UNREGISTERED pool ptr")
UNREGV_C=$(gcount "UNREG-READBACK")
echo "unreg_census shadow_fallback=$UNREG_C readback_gap=$UNREGV_C" | tee -a "$D/markers.txt"
if [ "${UNREG_C:-1}" = "0" ] && [ "${UNREGV_C:-1}" = "0" ]; then
  echo "R420_C_UNREGISTERED_QUIET (zero unregistered-pool-ptr fallbacks + zero readback gaps -- every live pool \
pointer carried a REGISTERED page view: the r418 registry publish covered the whole live path)"
else
  echo "R420_C_UNREGISTERED: FAIL (shadow_fallback=${UNREG_C:-NA} readback_gap=${UNREGV_C:-NA} -- a pool pointer \
reached the transfer UNREGISTERED: the loud C-contiguous fallback fired [byte-true only on a per-layer-contiguous \
pool -- NOT this pool] or the probe's own readback hit a registry miss; read $D/fm_capture_lines.txt)"; \
GATE_FAIL=$((GATE_FAIL+1))
fi
# ---- THE MTP ACCEPTANCE DISCRIMINATOR GATE (r420 NEW: the marks bound
# the windows inside churn_cell; the class decides H3 -- RECOVERED =
# the r418 fix restored the draft's KV [H3 CONFIRMED]; DEGENERATE =
# the collapse persists [cross-read the FM gates: a byte-true seam +
# DEGENERATE = a NEW class, the load path breaking the draft by a
# non-corruption mechanism -- the next hunt's input; a broken seam
# = the fix never engaged live]; UNRESOLVED = thin windows, never
# green over thin evidence) ----
MTPCLS=$(mtp_class "$D/spec_win_p1.txt" "$D/spec_win_p2.txt" "$(( ${MTP_E1:-0} - ${MTP_S1:-0} ))" "$(( ${MTP_E2:-0} \
- ${MTP_S2:-0} ))" 2>&1 | tail -1)
printf '%s\\n' "$MTPCLS" | tee -a "$D/markers.txt" >/dev/null
MTP_CLS_C=$(printf '%s\\n' "$MTPCLS" | grep -o "class=[A-Z]*$" || true)
case "$MTP_CLS_C" in
  "class=RECOVERED")
    echo "R420_C_MTPACC_OK (the loaded path RESTORED the draft acceptance -- the r418 H3 inference CONFIRMED live: \
the pre-fix collapse was the misaddressed load corrupting the draft's KV; $MTPCLS)"
    ;;
  "class=DEGENERATE")
    echo "R420_C_MTPACC: FAIL (the acceptance collapse PERSISTED on the fixed kit -- cross-read the FM gates: a \
byte-true seam + DEGENERATE = a NEW class [the load path breaks the draft by a non-corruption mechanism -- the next \
hunt's input]; a broken seam = the fix never engaged live; $MTPCLS)"; GATE_FAIL=$((GATE_FAIL+1))
    ;;
  *)
    echo "R420_C_MTPACC: FAIL (the windows are too thin to discriminate -- never green over thin evidence; \
$MTPCLS)"; GATE_FAIL=$((GATE_FAIL+1))
    ;;
esac
# ---- THE HYPOTHESIS LEDGER (r420: the three r418 UNPROVEN inferences +
# the identity contract, each verdict DERIVED from this leg's own
# counts -- the bank's primary record; the docs re-tell reads it
# verbatim) ----
if [ "${FM2_TOT:-0}" -ge 1 ] && [ "${FM2_TOT:-0}" = "${FM2_OKN:-0}" ]; then
  H1V="CLEAN (every store transfer byte-true on the registered+slice+frozen readbacks -- the r394i sporadic-EQ class \
was the stride-blind view's own misread: H1 CONFIRMED)"
else
  H1V="FIRED (non-clean fm2 lines -- read the fails= entries: a FROZEN-only divergence with reg+slice clean = the \
concurrent-writer race class LIVE on the true view; an EQ divergence = a real store-side scramble)"
fi
if [ "${UNREG_C:-1}" = "0" ] && [ "${UNREGV_C:-1}" = "0" ]; then
  H2V="COMPLETE (zero unregistered fallbacks -- every live pool ptr registered: H2 CONFIRMED)"
else
  H2V="FIRED (an unregistered pointer reached the shadow -- the loud fallback class: H2 REFUTED on the live path)"
fi
case "$MTP_CLS_C" in
  "class=RECOVERED") H3V="CONFIRMED (the loaded path restored the draft acceptance -- the zero-acceptance collapse \
WAS the misaddressed load)";;
  "class=DEGENERATE") H3V="REFUTED-on-the-seam-verdict (the collapse persists on the fixed kit -- with the FM gates \
green a NEW class opens; with them RED the fix never engaged live)";;
  *) H3V="UNRESOLVED (thin windows)";;
esac
case "${PYOUT:-}" in
  *"contract=HELD"*) IDV="HELD (p2 coherent + answer-identity + no run-to-cap -- the p2-SALAD class CLOSED by the \
r418 fix)";;
  *) IDV="OPEN (the contract broke or fired partially -- with the FM gates green the r409b consumer set re-opens on \
real evidence; read the churn_class line)";;
esac
echo "r420_hypotheses: H1_frozen_snapshot=$H1V | H2_registration=$H2V | H3_mtp_acceptance=$H3V | \
identity_contract=$IDV" | tee -a "$D/markers.txt" """

BEGIN_NEW = ('echo "R420_LMC_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG cellC='
             + '$MODELM+ARC_SPEC=3+ARC_SPEC_INDEX_SHARE=1+IEXP_W13B=1+ARC_GRAPH=1+ARC_LMC=1'
             + '+ARC_PD_LMCDIAG_DET(the-r420-REGISTERED-READBACK-probe:instance-attr-wrap)'
             + ' kv=fp8_e4m3 idx=fp8 bank=$D (the r420 CELL-C RE-LEG ON p74s: THE LIVE XPU PROOF'
             + ' OF STRIDED ADVANCED INDEXING -- the FM2/FM3 transfers byte-true on the TRUE'
             + ' readbacks [the registered page view + the independent slices + the frozen'
             + ' pre-transfer snapshot] + the three r418 hypothesis verdicts [H1 the'
             + ' frozen-snapshot sporadic-EQ inference / H2 the registration completeness /'
             + ' H3 the MTP acceptance discriminator] + the identity contract as THE DECISION'
             + ' POINT [held = the p2-SALAD class closed by the r418 fix; broken over a'
             + ' byte-true seam = the r409b consumer set re-opens]; the offline proof preflight'
             + ' gates the vehicle BEFORE the boot)"')

VERDICT_GREEN = ('  echo "R420_LMC_VERDICT GREEN GATE_FAIL=0 CELLC=fm2_${FM2_OKN:-NA}/${FM2_TOT:-NA}'
                 '_fm3_${FM3_OKN:-NA}/${FM3_TOT:-NA}_reg=${FMREG_TOT:-NA}_unreg=${UNREG_C:-NA}'
                 '_mtp=${MTP_CLS_C:-NA}_seat_instance_${FMW:-NA}_module_${FMSM:-NA}_pending_${FMSP:-NA}'
                 ' loads_c=${LOADS2_C:-NA}_churn_cum_c=${CHURN_CUM_C:-NA}_churn_target=${CHURN_TARGET:-NA}'
                 '_pool_c=${TOKC:-NA} KVFMT_C=${KVF_C:-NA}_STRIDED_C=${KVFS_C:-NA}_FORM_C=${KVFF_C:-NA}'
                 '_XFER_C=${XFERP_C:-NA} SEEDDROP_C=${SEEDDROP_C:-NA}_EXTHR_C=${EXTHR_OKV_C:-NA}'
                 '_SEEDGUARD_C=${SEEDGUARD_C:-NA} $(date -u +%Y-%m-%dT%H:%M:%SZ)"')

VERDICT_RED = ('  echo "R420_LMC_VERDICT RED GATE_FAIL=$GATE_FAIL CELLC=fm2_${FM2_OKN:-NA}/${FM2_TOT:-NA}'
               '_fm3_${FM3_OKN:-NA}/${FM3_TOT:-NA}_reg=${FMREG_TOT:-NA}_unreg=${UNREG_C:-NA}'
               '_mtp=${MTP_CLS_C:-NA}_seat_instance_${FMW:-NA}_module_${FMSM:-NA}_pending_${FMSP:-NA}'
               ' loads_c=${LOADS2_C:-NA} KVFMT_C=${KVF_C:-NA}_FORM_C=${KVFF_C:-NA}_XFER_C=${XFERP_C:-NA}'
               ' SEEDDROP_C=${SEEDDROP_C:-NA}_EXTHR_C=${EXTHR_OKV_C:-NA} $(date -u +%Y-%m-%dT%H:%M:%SZ)"')

NEXT_GREEN = ('  echo "R420_NEXT: the GREEN close-out (pull, bank, VERDICT + SHA256SUMS +'
              ' born-redaction [the serve log carries BOTH address classes -- the STAGED'
              ' leak_sweep re-run is the arbiter] + the docs re-tells with the span law + the'
              ' freeze chain + the banking PR) -- THE RE-LEG\'S DELIVERABLES: THE LIVE XPU'
              ' PROOF OF STRIDED ADVANCED INDEXING (the [fmwrap] installed seat=instance'
              ' shadow=True + the [fm2]/[fm3] transfers ALL byte-true on the registered view'
              ' + the independent slices + the frozen pre-transfer snapshot, nz=1'
              ' non-vacuous, the [fmreg] true strides, zero unregistered fallbacks -- the'
              ' r418 fix proven at the live seam) + THE THREE HYPOTHESIS VERDICTS (the'
              ' r420_hypotheses ledger line: H1 the frozen-snapshot sporadic-EQ inference,'
              ' H2 the registration completeness, H3 the MTP acceptance discriminator) + the'
              ' identity contract\'s p2-SALAD verdict -- then the EXTHR window-accounting'
              ' capture point + the MIX1 CPU-LRU class, then the per-lane LMC matrix'
              ' (fp8/mxfp8/mxfp4/mxk8v4), then the dense qwen3.8 churn-cell load proof, then'
              ' the NEW gemma LMC leg, then the multimodal + compile-lane rungs, P7.8 the'
              ' faces battery (the pre-upgrade baseline), P8 the v0.33.0 base upgrade'
              ' (P8.0-P8.6), P7.8b the professionalization sweep, P7.9 cert (the WIDENED'
              ' all-models precondition, ON THE UPGRADED BASE), P7.10 the docs-currency final'
              ' phase (the LAST phase)"')

NEXT_RED = ('  echo "R420_NEXT: read the corpora FIRST -- $D/probeproof.txt [the preflight'
            ' proof] + $D/markers.txt [the fmwrap_seat + fm_census + fmreg_census +'
            ' unreg_census + the mtp marks + the discriminator line + the r420_hypotheses'
            ' ledger + the r43_presence_c record + the cellC_record] + $D/fm_capture_lines.txt'
            ' + $D/serveC_final.log + $D/spec_win_p1.txt + $D/spec_win_p2.txt +'
            ' $D/churn_pass1.out + $D/churn_pass2.out + $D/load_event_lines.txt +'
            ' $D/bootC.txt -- the honest decomposition: a PROBEPROOF REFUSAL = the shipped'
            ' bytes (fix + re-ship, no boot happened); the FMWRAP seat FAIL with module>0 ='
            ' the class-delegate window (the e01 re-pin ABSENT); pending>0 = the shadow never'
            ' landed; the FM2/FM3 FAIL with fails= entries = the seam itself on the TRUE'
            ' readbacks (EQ = the registered-view compare, SLICE = the independent slices,'
            ' FROZEN = the pre-transfer snapshot -- a FROZEN-only divergence with reg+slice'
            ' clean = the concurrent-writer race class LIVE on the true view, the next'
            ' hunt\'s input; UNREG-READBACK in fails = a registry miss in the probe\'s own'
            ' readback); the FMREG FAIL = the registry geometry or the announce class; the'
            ' UNREGISTERED FAIL = the loud fallback FIRED (a pool ptr the registry never saw'
            ' -- the C-contiguous class LIVE = RED); the MTPACC DEGENERATE with the seam'
            ' green = a NEW class (the load path breaks the draft by a non-corruption'
            ' mechanism); MTPACC UNRESOLVED = thin windows (never green); the CHURNSCORE RED'
            ' with the seam green = the r409b consumer set re-opens on real evidence (the'
            ' identity contract is the decision point); the CHURNSCORE green = the p2-SALAD'
            ' class CLOSED by the r418 fix; the KVFMT/FORM/XFER presence FAIL = the fix'
            ' never engaged (read the kit-md5 preflight); the SEEDDROP/SEEDGUARD/EXTHR/'
            ' traceback/RAM/KHEALTH classes carry the r394i capture points; a boot death ='
            ' the overlay/mount class (the preflight md5 + the knob), fix, re-leg (the honest'
            ' record; the capture points name the class)"')


def swap(text, old, new, expect):
    n = text.count(old)
    if n != expect:
        raise SystemExit(f"R420_DERIVE_FAIL: swap {old[:60]!r} count={n} expect={expect}")
    return text.replace(old, new)


def _nearby(text, needle):
    """The source line sharing the longest common prefix with the needle's
    first line -- printed on a mismatch so every transcription slip is
    self-diagnosing (needle first line vs the real source bytes, repr'd)."""
    first = needle.split("\n", 1)[0]
    best, n = "", -1
    for ln in text.split("\n"):
        k = 0
        for a, b in zip(ln, first):
            if a != b:
                break
            k += 1
        if k > n:
            best, n = ln, k
    return best


def replace_once(text, needle, repl, what):
    n = text.count(needle)
    if n != 1:
        raise SystemExit(
            f"R420_DERIVE_FAIL: {what}: needle count={n} expect=1\n"
            f"    needle[0] = {needle.split(chr(10), 1)[0]!r}\n"
            f"    source   = {_nearby(text, needle)!r}")
    return text.replace(needle, repl)


def line_replace(text, prefix, new_line, what):
    lines = text.split("\n")
    hits = [i for i, ln in enumerate(lines) if ln.startswith(prefix)]
    if len(hits) != 1:
        raise SystemExit(f"R420_DERIVE_FAIL: {what}: prefix hits={len(hits)} expect=1: {prefix!r}")
    lines[hits[0]] = new_line
    return "\n".join(lines)


def census(text, pairs, report):
    bad = []
    for needle, expect in pairs:
        got = text.count(needle)
        report.append(f"    {needle[:56]!r:<60} got={got} expect={expect}")
        if got != expect:
            bad.append(f"    {needle[:56]!r:<60} got={got} expect={expect}")
    if bad:
        raise SystemExit("R420_DERIVE_FAIL: census mismatches:\n" + "\n".join(bad))


def main():
    src_bytes = SRC.read_bytes()
    if b"\r" in src_bytes:
        raise SystemExit("R420_DERIVE_FAIL: CR bytes in the banked source")
    src_md5 = hashlib.md5(src_bytes).hexdigest()
    if src_md5 != SRC_MD5:
        raise SystemExit(f"R420_DERIVE_FAIL: source md5 {src_md5} != {SRC_MD5}")
    src = src_bytes.decode("utf-8")
    cut = src.index("set -uo pipefail")
    body = src[cut:]

    # ---- the count-asserted swaps (longest-first; the residual r394i last) ----
    body = swap(body, "R394I_", "R420_", 108)
    body = swap(body, "p77_r394i_lmc_cellc", "p77_r420_lmc_cellc", 1)
    body = swap(body, "$R/r394i/", "$R/r420/", 2)
    body = swap(body, "r416_probe_det.py", "r420_probe_det.py", 2)
    body = swap(body, "r416_overlays", "r420_overlays", 1)
    body = swap(body, "vllm-arc:v0.30.0-b70-p74r", "vllm-arc:v0.30.0-b70-p74s", 1)
    body = swap(body, "CNAME=arc-p74r", "CNAME=arc-p74s", 1)
    body = swap(body, "r394i", "r420", 6)

    # ---- the needle edits (the generation SHIFT first) ----
    body = replace_once(body, STANZA_FORK_OLD, STANZA_FORK_NEW, "the fork_sha stanza")
    body = replace_once(body, STANZA_BUILT_OLD, STANZA_BUILT_NEW, "the built_by stanza")
    body = replace_once(body, STANZA_PARENT_OLD, STANZA_PARENT_NEW, "the parent stanza")
    body = replace_once(body, STANZA_GRAND_OLD, STANZA_GRAND_NEW, "the grandparent stanza")
    body = replace_once(body, STANZA_GREAT_OLD, STANZA_GREAT_NEW, "the greatgrandparent stanza")
    body = replace_once(body, PIN_BLOCK_OLD, PIN_BLOCK_NEW, "the PIN block")
    body = replace_once(body, KIT_BLOCK_OLD, KIT_BLOCK_NEW, "the KIT_MD5 block")
    body = replace_once(body, OVERLAY_BLOCK_OLD, OVERLAY_BLOCK_NEW, "the OVERLAY_DET block")
    body = replace_once(body, LINEAGE_COMMENT_OLD, LINEAGE_COMMENT_NEW, "the FORM-pins lineage comment")
    body = replace_once(body, KITMD5_PREAMBLE_OLD, KITMD5_PREAMBLE_NEW, "the KITMD5 preamble")
    body = replace_once(body, KITMD5_C_OLD, KITMD5_C_NEW, "the KITMD5_C gate + the KITMD5_D insert")
    body = replace_once(body, MANIFEST_OK_OLD, MANIFEST_OK_NEW, "the MANIFEST_OK echo")
    body = replace_once(body, PREFLIGHT_OLD, PREFLIGHT_NEW, "the overlay/control/proof preflight")
    body = replace_once(body, CELLC_OLD, CELLC_NEW, "the CELL C section comment")
    body = replace_once(body, FMWRAP_ATTR_OLD, FMWRAP_ATTR_NEW, "the FMWRAP comment attribution")
    body = replace_once(body, CHURN_CELL_HEAD, MTP_HELPERS_NEW, "the MTP helpers insert")
    body = replace_once(body, MARK_S1_NEEDLE, MARK_S1_NEW, "the MTP_S1 mark")
    body = replace_once(body, MARK_E1_NEEDLE, MARK_E1_NEW, "the MTP_E1 mark")
    body = replace_once(body, MARK_S2_NEEDLE, MARK_S2_NEW, "the MTP_S2 mark")
    body = replace_once(body, MARK_E2_NEEDLE, MARK_E2_NEW, "the MTP_E2 mark + the window extraction")
    body = replace_once(body, 'grep -v "rate: 0.0%"',
                        'grep -v "External prefix cache hit rate: 0.0%"', "the EXTHR pattern fix")
    body = replace_once(body, FM_BLOCK_OLD, FM_BLOCK_NEW, "the FM fidelity gates block")

    # ---- the full-line replaces ----
    body = line_replace(body, 'echo "R420_LMC_BEGIN ', BEGIN_NEW, "the BEGIN echo")
    body = line_replace(body, '  echo "R420_LMC_VERDICT GREEN', VERDICT_GREEN, "the GREEN verdict")
    body = line_replace(body, '  echo "R420_LMC_VERDICT RED', VERDICT_RED, "the RED verdict")
    body = line_replace(body, '  echo "R420_NEXT: the GREEN close-out', NEXT_GREEN, "the GREEN NEXT")
    body = line_replace(body, '  echo "R420_NEXT: read the corpora FIRST', NEXT_RED, "the RED NEXT")

    text = HEADER + body
    if "\r" in text:
        raise SystemExit("R420_DERIVE_FAIL: CR bytes in the derived runner")

    # ---- the honest census (full text: header + body) ----
    report = []
    census(text, [
        ("R394I_", 0),
        ("r413", 0),
        ("b70-p74r", 0),
        ("arc-p74r", 0),
        ("ed68d3793e481417bd5cfd8977b88169", 0),
        ("p77_r394i", 0),
        ("$R/r394i/", 0),
        # the carried history: 14 r394i references (the header narrative +
        # the CELL C / FM comments + the FM2 echo + H1V + NEXT_RED) and 6
        # r394h references (the two CALIBRATED labels + the CELL C /
        # FMWRAP comments + the FMWRAP_OK echo) -- all intentional
        # historical attributions, never swept
        ("r394i", 14),
        ("r394h", 6),
        ("r394h-CALIBRATED", 2),
        # the header DOCUMENTS the r394i conviction pattern (1) beside the
        # fixed pattern itself (1: the gate line) -- the defective form
        # operates NOWHERE in the script
        ('grep -v "rate: 0.0%"', 1),
        ('grep -v "External prefix cache hit rate: 0.0%"', 2),
        ("r416_probe_det.py", 4),   # header x2 + the R416_DET pin + the control-gate ship message
        ("r416_overlays", 2),       # header + the control-gate ship message
        ("seat=instance shadow=True", 3),
        ("pool_c=", 2),
        ("contract=HELD", 3),
        ("MIXMIXW", 5),
        ("R420_LMC_BEGIN", 1),
        ("R420_LMC_VERDICT", 2),
        ("R420_C_FMWRAP_OK", 1),
        ("R420_C_FM2_OK", 1),
        ("R420_C_FM3_OK", 1),
        ("R420_C_FMREG_OK", 1),
        ("R420_C_UNREGISTERED_QUIET", 1),
        ("R420_C_MTPACC", 3),
        ("r420_hypotheses", 4),     # header + the ledger + both NEXT lines
        ("readback=reg=11/11 slice=11/11 frozen=11/11 nz=1 blk=", 1),
        ("readback=reg=11/11 slice=11/11 frozen=0/0 nz=1 blk=", 1),
        ("mtp_class", 3),           # the helper comment + the def + the gate call
        ("MTP_S1", 4),
        ("MTP_E1", 4),
        ("MTP_S2", 4),
        ("MTP_E2", 4),
        ("spec_win_p1.txt", 3),
        ("spec_win_p2.txt", 3),
        ("R420_PROBEPROOF_OK", 3),
        ("R420_R416CONTROL_OK", 1),
        ("p74s_fork_sha", 5),
        ("p74s_built_by=r419", 1),
        ("p74s_parent=p74r_fork_sha", 1),
        ("p74s_grandparent=p74q_fork_sha", 1),
        ("p74s_greatgrandparent=p74p_fork_sha", 1),
        ("XFER_MD5", 5),
        (PIN_P74S, 2),
        (PIN_P74R, 1),
        (PIN_P74Q, 1),
        (PIN_P74P, 1),
        (DET_MD5_R418, 1),
        (XFER_MD5_R418, 1),
        (OVERLAY_MD5_R420, 3),
        (R416_MD5, 3),
        (PROOF_MD5, 3),
        ("1c4ae5e92f6179db074c93952d89a869", 1),
        ("8348b5bbf3d1ea1d318594d2e7740ccf", 1),
        ("c02fa7a2ea0b999eb6c74b3316e53ecc", 1),
        ("3039353f870d7912c489d1ee00357833", 1),
        ("p77_r420_lmc_cellc", 4),
    ], report)

    OUT.write_text(text, encoding="utf-8", newline="\n")
    diff = "".join(difflib.unified_diff(
        src.splitlines(keepends=True),
        text.splitlines(keepends=True),
        fromfile="results/2026-12-11-p77-r394i-lmc-cellc/as_run_tools/r394i_lmc_cellc_p74r.sh",
        tofile="tools/ar/r420_lmc_cellc_p74s.sh",
    ))
    DIFF.write_text(diff, encoding="utf-8", newline="\n")

    out_md5 = hashlib.md5(OUT.read_bytes()).hexdigest()
    nlines = text.count("\n") + (0 if text.endswith("\n") else 1)
    print("R420_RUNNER_OK")
    print(f"  source md5={src_md5} (the banked r394i as-run)")
    print(f"  runner  md5={out_md5} lines={nlines} -> {OUT.relative_to(ROOT)}")
    print(f"  derivation diff ({diff.count(chr(10))} lines) -> {DIFF.relative_to(ROOT)}")
    print("  the honest census (every needle, got==expect):")
    for row in report:
        print(row)
    hist = sorted({ln.strip()[:100] for ln in text.split("\n")
                   if "r394h" in ln or "r394i" in ln})
    print(f"  the carried history lines (r394h/r394i survivors, {len(hist)} lines):")
    for ln in hist:
        print(f"    {ln}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
