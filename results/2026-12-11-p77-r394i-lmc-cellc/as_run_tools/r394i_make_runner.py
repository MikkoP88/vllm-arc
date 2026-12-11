#!/usr/bin/env python3
"""r394i - the cell-C FM2/FM3 seam-proof runner generator (derived
from the banked r394h as-run).

The r394h leg convicted C_FM2/C_FM3 as a PROBE-SEAT DEFECT, not a
seam verdict: the stock caller invokes device_ops.multi_layer_kv_transfer
-- the DeviceOps INSTANCE attribute -- which the fork's own e01 wheel
patch re-pins at ensure_native; the r394h probe wrapped the torch_ops
MODULE attribute the live call never reads (zero [fm2]/[fm3] captures
while [r43xfer] x2 + loads x2 proved the shadow transfers ran). The
r416 overlay (tools/ar/r416_overlays/r416_probe_det.py, md5
eb7a54157215e5c90bc9b72cd5237bbe) is the seat-fixed probe: the
INSTANCE-dict discriminator, the module seat for the class-delegate
window, the pending wrap over the twohs _install, the idempotence
mark at def time.

THIS tool derives the r394i runner from the BANKED r394h as-run
(results/2026-12-11-p77-r394h-lmc-releg/as_run_tools/..., md5-gated)
per the r409b derivation law -- never a re-implementation:

  - THE EXCISION (the scope law, the improvement-convergence law: a
    re-leg measures the DELTA): cells A+B drop from the CELL A
    banner through the line before the CELL C banner, plus the A/B
    traceback tail gates. Their verdicts are BANKED on THIS SAME
    IMAGE at r394h (cell B fully green; cell A's p2-SALAD +
    EXTHR-window + MIX1 classes honestly open -- three separate
    hunts, none probe-seat-dependent). The leg's deliverable is
    THE SEAM: the FM2/FM3 captures at the fixed seat. The
    derivation diff banks the excision; every carried byte stays
    proven.
  - global count-asserted swaps: the bank dir, the overlay file +
    overlay dir + preflight title, the historical-label protection
    (r394h-CALIBRATED x2 -- historical labels NEVER re-date), the
    remaining r394h -> r394i (3), R394H_ -> R394I_ (98), the
    overlay md5, the khealth label, the TOKA -> TOKC message
    re-point (5: 3 live in churn_cell's messages + 2 in the
    replaced verdict lines).
  - the header replace: everything before `set -uo pipefail`
    re-authored (the r394i story, the scope law, the expected
    honest shape, the gates doc, the risks, the launch recipe).
  - count-asserted needle edits (each exactly once): the cell-C
    section comment re-tell, the FMWRAP gate -> THE FMWRAP SEAT
    GATE (seat=instance shadow=True + the fmwrap_seat census), the
    cell-A global preserve -> the :-guarded form (the first-run
    set -u death the failed leg banked at the bare reads: cell A
    excised, CHURN_CUM unbound before the first churn -- the
    [ -f ] guards cover the artifact copies, never the bare
    global preserves), the pre-churn pool-read insert (the
    churn-target pool*5/4 derivation RE-HOMED from the excised
    cell A to this boot's own read), the post-churn presence/map
    gates insert (cell A's [r43kvfmt]/[r43xfer]/form gates + the
    r414 map gates re-homed to the probe cell's own log).
  - full-line replaces: the BEGIN echo, the two verdict lines, the
    two NEXT lines.
  - the honest census: the final body carries ZERO R394H_/969c259b/
    TOKA/lmc_releg_ab residues; the r394h survivors are exactly the
    2 carried r394h-CALIBRATED historical labels + the 7 authored
    historical references in the re-told narrative (printed for the
    derivation record).

The churn_cell machinery + every shared function + the preflight +
the W14 discipline + the EXIT trap are carried VERBATIM (modulo the
declared swaps) -- the proven recipe rides, never a re-write.
"""

import difflib
import hashlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join("results", "2026-12-11-p77-r394h-lmc-releg",
                   "as_run_tools", "r394h_lmc_releg_p74r.sh")
OUT = os.path.join("tools", "ar", "r394i_lmc_cellc_p74r.sh")
DIFF = os.path.join("tools", "ar", "r394i_overlays",
                    "DERIVATION-r394i_lmc_cellc_p74r.sh.diff")

R394H_MD5 = "b2f81a63dbf7cf6bbc54ad2a62381229"
OVERLAY_MD5 = "eb7a54157215e5c90bc9b72cd5237bbe"
SENTINEL = "\x00CALIBRATED\x00"

CELLA_BANNER = "# ===================== CELL A:"
CELLB_BANNER = "# ===================== CELL B"
CELLC_BANNER = "# ===================== CELL C"
TBA_FIRST = 'TBA=$(grep -c "Traceback'
TBB_LAST = "R394H_B_TRACEBACK"
BODY_ANCHOR = "set -uo pipefail"

# ---------------------------------------------------------------------------
# the new header (everything before `set -uo pipefail`)
# ---------------------------------------------------------------------------
HEADER = r'''#!/bin/bash
# r394i_lmc_cellc_p74r.sh -- THE P7.7b CELL-C FM2/FM3 LIVE SEAM PROOF
# (THE SEAT-FIXED RE-LEG) on the p74r CONVERGED IMAGE (the r413 build:
# p74q + the 1-FILE lmcint kit overlay of the 166e69b8 content commit
# [PR #398, the r412 fix] -- the image bytes IDENTICAL to the r394h
# leg's; no image change this leg).
#
# THE STORY: the r394h leg convicted C_FM2/C_FM3 as a PROBE-SEAT
# DEFECT, not a seam verdict: the stock caller invokes
# device_ops.multi_layer_kv_transfer -- the DeviceOps INSTANCE
# attribute -- which the fork's own e01 wheel patch re-pins at
# ensure_native (setattr(self, _op, getattr(torch_ops, _op))); the
# r394h probe wrapped the torch_ops MODULE attribute the live call
# never reads: [fmwrap] installed shadow=True x3 with ZERO [fm2]/
# [fm3] captures while [r43xfer] x2 + loads x2 proved the shadow
# transfers RAN. The r414 offline zero-capture law ("no capture =
# no transfer") does NOT transfer to the live path (the offline
# proof called through the module attr). The r416 overlay is the
# SEAT-FIXED probe: the INSTANCE-dict discriminator (never a bare
# getattr -- the class-delegate fallback would nest the funnel into
# itself), the module seat for the class-delegate window, the
# pending wrap over the twohs _install, and the idempotence mark
# moved to the WRAPPER at def time. THIS leg re-runs cell C with the
# r416 overlay mounted -- the LIVE store/load byte-fidelity verdict
# the r394h honest RED could not deliver.
#
# THE SCOPE LAW (cells A/B NOT re-run -- the improvement-convergence
# law): a re-leg measures the DELTA. The r394h leg banked cells A/B
# on THIS SAME IMAGE (results/2026-12-11-p77-r394h-lmc-releg): cell
# B (the LMC-off control) FULLY GREEN end-to-end per the 2026-12-10
# compare-test law; cell A's p2-SALAD consumer class + the EXTHR
# 10s-window artifact + the MIX1 CPU-LRU class recorded honestly
# OPEN (three separate hunts, none probe-seat-dependent). The
# r394i leg's deliverable is THE SEAM: the FM2/FM3 captures at the
# fixed seat. Cells A/B carry no probe seat -- re-running them
# re-banks nothing new and costs two boots; this runner derives
# from the r394h as-run with cells A/B excised (the derivation
# diff banks the excision) and every carried byte proven.
#
# THE EXPECTED HONEST SHAPE: RED on the churn-cell score gate is
# the KNOWN-OPEN p2-SALAD consumer class re-firing (the probe adds
# capture, never behavior -- the class cannot move on this leg; its
# fresh captures under the probe are the p2-SALAD hunt's input).
# GREEN expected on: the FMWRAP SEAT gate ([fmwrap] installed
# seat=instance shadow=True), the FM2/FM3 fidelity gates (per-layer
# byte-true, zero capture fails), the r43 presence gates re-homed
# to the probe cell's own log, the map gates, the seed guard, the
# traceback scan, RAM + kernel health + the W14 restore.
#
# THE CAPTURE POINTS (one per failure mode): the seat classes ->
# the fmwrap_seat census (module>0 = the class-delegate window
# [the e01 re-pin absent]; pending>0 = the shadow never landed;
# PROBE-FAIL = the mount/import class); the seam scramble class ->
# the [fm2]/[fm3] per-layer eq + fails entries; the
# probe-instrument class -> the [fmcap] capture-fail lines
# (gated); the fix-never-engaged class -> the [r43kvfmt]/
# [r43xfer] presence gates (this cell's own log); the glue soft
# path -> the SEEDDROP gate; the false-pass class -> the EXTHR
# gate; the churn-target class -> the pool_c read + the pool*5/4
# re-derivation (re-homed from the excised cell A).
#
# THE HONEST VERDICT LAW: every FAIL is an honest recorded RED with
# its capture point naming the class (read the gate text: it names
# its own window). The churn_cell function is carried VERBATIM from
# r394h: its internal gate echoes keep the _A_-tagged convention
# (cosmetic at a single call site -- the r394h carried-convention
# record; the attribution is the call position).
#
# Gates (GATE_FAIL is a count; R394I_LMC_VERDICT GREEN = zero):
#   R394I_MANIFEST_OK     the p74r manifest quintet (fork_sha
#                         166e69b8 / built_by=r413 / p74q parent
#                         5b724a4f / p74p grandparent c95a9744 /
#                         p74o great-grandparent 6281109a) + the
#                         installed FORM pins + THE LMC KIT SET (the
#                         r410 adapter md5 1c4ae5e9 + the r412
#                         detector md5 ed68d379 + the unchanged HMA
#                         connector -- the stale-image refusal)
#   R394I_SERVESCRIPT_OK  the rig's r386 build (c02fa7a2) + the
#                         passthrough FORM byte-checked + the r383
#                         backup on disk
#   R394I_NLAYERS/MTPCFG/FACOUNT/PLESTORE_OK   the staged-checkpoint
#                         preflight
#   R394I_OVERLAY_OK      the cell-C probe kit preflight (the r416
#                         SEAT-FIXED overlay at its derivation md5
#                         ''' + OVERLAY_MD5[:8] + r''', in place at
#                         $R/r394i/ before the boot: the committed
#                         detector bytes + the appended seat-fixed
#                         capture block)
#   R394I_C_BOOT/IDENTITY the probe boot health + served identity
#   R394I_C_FMWRAP_OK     the wrap installed at THE INSTANCE SEAT
#                         over the r43 shadow (seat=instance
#                         shadow=True) + the fmwrap_seat census
#                         banked
#   R394I_C_FM2/FM3       every store transfer [fm2 D2H] and every
#                         load transfer [fm3 H2D] byte-true per
#                         layer (layers=11/11 views=11/11, zero
#                         capture fails) -- THE LEG'S DELIVERABLE
#   R394I_C_KVFMT/FORM/XFER_PRESENT_OK   the fix chain's engagement
#                         on the PROBE CELL'S OWN LOG (read
#                         POST-CHURN: [r43kvfmt] arc interleaved
#                         attn pool + strided=True + form=dim1rec +
#                         [r43xfer] TWO_HS interleaved branch live)
#   R394I_C_SEEDDROP_QUIET / R394I_C_EXTHR_OK   the r414 map gates
#                         re-homed (the glue drop-warning ABSENT +
#                         the external hit rate NON-ZERO)
#   R394I_C_SEEDGUARD_QUIET   zero Mamba-seed-size raises
#   R394I_C_TRACEBACK     zero tracebacks in the probe serve log
#   the churn-cell gates  carried VERBATIM (CHURN1/CHURN2/NAN/
#                         CHURNSTORE/LOADVACUITY/CHURNLOAD/LOADEQ/
#                         CHURNSCORE under the _A_-tagged convention)
#   R394I_RAM_OK/KHEALTH  zero oom/kill + zero kernel-fault dmesg
#   R394I_W14_RESTORE_OK  the trap restore reached HEALTH_OK/GEN_OK
#                         or ALREADY_HEALTHY
# Banked evidence (no gate): the LMC window bytes, the load-event
# lines, the churn corpus arithmetic + the hit-rate lines, the fm
# capture lines, the capture windows, the memory lines, the full
# serve log docker-cp'd, the pool_c read, the seat census.
#
# THE HONEST-RISKS NOTE (the r388 protocol): a cell-C boot death =
# the overlay/mount class (the preflight md5 gates the overlay
# bytes; the knob gates the bind -- read bootC.txt; the overlay
# derives from the COMMITTED detector bytes, so a death here is
# never the image). The FMWRAP seat FAIL classes are named by the
# census. A [fmcap] line = the probe's own failure class (gated);
# zero [fm2]/[fm3] with the seat green = NO TRANSFER RAN (the r414
# zero-capture law -- never a broken probe once the seat is
# proven). The FM2/FM3 FAIL with fails= entries = a REAL byte
# divergence at the seam: read the fails= lines, compare the r414
# offline proof (17/17 -- a live divergence here names a class the
# offline proof's environment could not reach). If the load never
# fires in pass 2: the churn-target arithmetic (pool_c read) or
# the external path. Every failure is an honest recorded RED,
# never a gate fudge.
#
# W14 discipline: docker stop radiance-test before the leg (it owns
# host port 8000); the EXIT trap restores W14 via the CLEAN recipe
# (r262_w14_restore.sh). Foreign containers (radiance-test,
# vxk-arc3-builder, litellm-proxy) are never killed.
#
# Launch (ship + launch in SEPARATE ssh calls, md5-verified;
# pre-mkdir the log dir BEFORE the launch):
#   local:  scp tools/ar/r416_overlays/r416_probe_det.py <rig>:/root/build/r394i/
#   local:  scp tools/ar/r394i_lmc_cellc_p74r.sh <rig>:/root/build/
#           (each ship + the launch NEVER one ssh call -- the
#            ssh-ship-race law; md5 verify both sides)
#   ssh rig: md5sum /root/build/r394i/r416_probe_det.py  # ''' + OVERLAY_MD5[:8] + r'''...
#   ssh rig: md5sum /root/build/r394i_lmc_cellc_p74r.sh   # == the
#             local md5; and /root/build/serve_arc_b70.sh == c02fa7a2
#   ssh rig: mkdir -p /root/build/r394i /root/build/p77_r394i_lmc_cellc
#   ssh rig: nohup setsid bash /root/build/r394i_lmc_cellc_p74r.sh \
#     > /root/build/p77_r394i_lmc_cellc/leg.log 2>&1 &
'''

# ---------------------------------------------------------------------------
# the needle edits (post-swap text; every needle exactly once)
# ---------------------------------------------------------------------------

# the cell-C section comment: the stale CELL A references re-told
CELLC_COMMENT_OLD = r'''# ===================== CELL C (NEW r394i): THE FM2/FM3 SEAM PROBE =====================
# The fix chain's live-seam proof (the r410 view + the r412 guard): the
# probe overlay (the committed
# detector bytes + the appended capture block, md5-gated at the
# preflight) mounted container-layer via the serve script's
# ARC_PD_LMCDIAG_DET knob (the r409b mechanism, probe-proven live).
# The wrap ADDS capture, never behavior; the shadow itself runs
# UNMODIFIED; installed AFTER the wheel hook (the wrap sits OVER
# the r43 shadow -- shadow=True is the seam gate). CELL A STAYS
# CLEAN-IMAGE (the probe-tax law: the A/B pool-cost delta must
# stay clean) -- this is a SEPARATE boot. The CPU store is
# container-local (LMCACHE_LOCAL_CPU=True in the serve environ):
# the fresh boot starts EMPTY, pass 1 native. The store->churn->
# load cycle RE-RUNS the same churn_cell recipe; its internal
# gate lines re-fire (the _A_-tagged echoes appear a SECOND time
# -- the leg.log sequence separates them; the LEG's contract gates
# are cell A's, cell C's re-firings are the probe cross-check);
# cell A's artifacts + globals are preserved + restored around the
# call (the cellC_* copies stay banked as the probe evidence).
'''

CELLC_COMMENT_NEW = r'''# ===================== CELL C (NEW r394i): THE FM2/FM3 SEAM PROBE =====================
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
# green = the seam proven byte-true live.
'''

# the FMWRAP gate -> the seat gate + the census
FMWRAP_OLD = (
    r'''# ---- THE FMWRAP GATE (the seam: the wrap installed OVER the r43''' "\n"
    r'''# shadow, AFTER the wheel hook -- shadow=True; the r409b shadow=False''' "\n"
    r'''# was the probe overlay's own early-import artifact, structurally''' "\n"
    r'''# impossible for THIS overlay [the DET-knob import fires deep in''' "\n"
    r'''# the first-store path, long after the torch_ops import]) ----''' "\n"
    r'''FMW=$(gcount "\[fmwrap\] installed shadow=True")''' "\n"
    r'''if [ "${FMW:-0}" -ge 1 ]; then''' "\n"
    r'''  echo "R394I_C_FMWRAP_OK (the probe wrap installed OVER the r43 shadow x$FMW -- the seam engaged,'''
    r''' post-wheel-hook)"''' "\n"
    r'''else''' "\n"
    r'''  FMP=$(gcount "\[fmwrap\]")''' "\n"
    r'''  echo "R394I_C_FMWRAP: FAIL (no installed-shadow=True line; total [fmwrap] lines=${FMP:-0} -- the probe'''
    r''' landed pre-shadow [shadow=False: the early-import class] or never mounted: read $D/fm_capture_lines.txt'''
    r''' + $D/serveC_final.log)"; GATE_FAIL=$((GATE_FAIL+1))''' "\n"
    r'''fi'''
    "\n"
)

FMWRAP_NEW = (
    r'''# ---- THE FMWRAP SEAT GATE (r394i: the wrap installed at THE''' "\n"
    r'''# INSTANCE SEAT -- the r416 seat law: the stock connector invokes''' "\n"
    r'''# the DeviceOps INSTANCE attribute, which the e01 re-pin binds at''' "\n"
    r'''# ensure_native [setattr(self, _op, getattr(torch_ops, _op))]; the''' "\n"
    r'''# r394h probe wrapped the torch_ops MODULE attribute the live call''' "\n"
    r'''# never read -- zero captures while [r43xfer] x2 proved the''' "\n"
    r'''# transfers ran, the conviction; the instance-dict discriminator''' "\n"
    r'''# [never a bare getattr: the class-delegate fallback would nest''' "\n"
    r'''# the funnel into itself] + the def-time idempotence mark are the''' "\n"
    r'''# r416 overlay's own bytes, md5-gated at the preflight) ----''' "\n"
    r'''FMW=$(gcount "\[fmwrap\] installed seat=instance shadow=True")''' "\n"
    r'''FMSI=$(gcount "\[fmwrap\] installed seat=instance")''' "\n"
    r'''FMSM=$(gcount "\[fmwrap\] installed seat=module")''' "\n"
    r'''FMSP=$(gcount "\[fmwrap\] pending")''' "\n"
    r'''FMSPF=$(gcount "\[fmwrap\] PROBE-FAIL")''' "\n"
    r'''echo "fmwrap_seat instance=$FMSI module=$FMSM pending=$FMSP probe_fail=$FMSPF (the seat census: the'''
    r''' instance seat is the live route; module = the class-delegate window; pending = the shadow not yet'''
    r''' landed)" | tee -a "$D/markers.txt"''' "\n"
    r'''if [ "${FMW:-0}" -ge 1 ]; then''' "\n"
    r'''  echo "R394I_C_FMWRAP_OK (the seat-fixed probe wrap installed at THE INSTANCE SEAT over the r43 shadow'''
    r''' x$FMW -- the live route the stock caller walks; the r394h module-seat conviction CLOSED live: the'''
    r''' captures can now fire)"''' "\n"
    r'''else''' "\n"
    r'''  FMP=$(gcount "\[fmwrap\]")''' "\n"
    r'''  echo "R394I_C_FMWRAP: FAIL (no seat=instance shadow=True line; total=${FMP:-0} instance=$FMSI'''
    r''' module=$FMSM pending=$FMSP probe_fail=$FMSPF -- seat=module = the class-delegate window [the e01 re-pin'''
    r''' ABSENT: the ImportError branch fired]; pending = the shadow never landed [the twohs _install path];'''
    r''' NO-ATTR/PROBE-FAIL = the mount/import class: read $D/fm_capture_lines.txt + $D/serveC_final.log)";'''
    r''' GATE_FAIL=$((GATE_FAIL+1))''' "\n"
    r'''fi'''
    "\n"
)

# the pre-churn insert anchor: the identity gate block (post-swap)
IDENTITY_BLOCK = r'''if curl -sf -m 10 http://127.0.0.1:8000/v1/models | grep -q "$SERVED"; then
  echo "R394I_C_IDENTITY_OK"
else
  echo "R394I_C_IDENTITY: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi
'''

# the cell-A global preserve: cell A excised -> the four bare reads die
# under set -u BEFORE the first churn (the first-run death the failed leg
# banked: "line 1213: CHURN_CUM: unbound variable" -- the [ -f ] guards
# cover the ARTIFACT copies, not the bare global preserves; the
# :-guarded form carries NA when no prior cell ran -- the restore below
# + the _C capture are the only readers, both set by the time they fire)
PRESERVE_OLD = r'''# preserve cell A's churn artifacts + globals (churn_cell re-writes them)
CHURN_CUM_A=$CHURN_CUM; STORES1_A=$STORES1; LOADS0_A=$LOADS0; LOADS2_A=$LOADS2
'''

PRESERVE_NEW = r'''# preserve cell A's churn artifacts + globals (churn_cell re-writes them;
# r394i: cell A excised -> the four bare reads die under set -u before the
# first churn [the first-run death the failed leg banked: CHURN_CUM:
# unbound variable; the [ -f ] guards cover the ARTIFACT copies, not the
# bare global preserves]; the :-guarded form carries NA when no prior cell
# ran -- the restore below + the _C capture are the only readers, both set
# by the time they fire)
CHURN_CUM_A=${CHURN_CUM:-NA}; STORES1_A=${STORES1:-NA}; LOADS0_A=${LOADS0:-NA}; LOADS2_A=${LOADS2:-NA}
'''

# the churn-target derivation RE-HOMED from the excised cell A
POOL_INSERT = (
    r'''''' "\n"
    r'''# ---- THE CHURN-TARGET RE-HOME (r394i: cell A's pool-read derivation''' "\n"
    r'''# [pool*5/4, the LRU eviction arithmetic self-calibrates to the''' "\n"
    r'''# measured pool] excised with the cell -- re-homed to THIS boot's own''' "\n"
    r'''# read: the static 400,000 default is the floor, the measured pool''' "\n"
    r'''# drives the true target; the probe boot's posture + kit are''' "\n"
    r'''# identical to the banked cell A's) ----''' "\n"
    r'''docker exec $CNAME grep -m2 "XPU KV cache size" /root/serve_full.log > "$D/kv_pool_cellC.txt'''
    r'''" 2>/dev/null || true''' "\n"
    r'''TOKC=$(kv_tokens "$D/kv_pool_cellC.txt")''' "\n"
    r'''echo "pool_c=${TOKC:-NA} tokens (the probe boot's own pool read)" | tee -a "$D/markers.txt"''' "\n"
    r'''if [ -n "${TOKC:-}" ] && [ "$TOKC" -ge 250000 ]; then''' "\n"
    r'''  CHURN_TARGET=$(( TOKC * 5 / 4 ))''' "\n"
    r'''  echo "churn_target=pool*5/4=$CHURN_TARGET tokens (the LRU eviction margin, cell C's own read)" | tee'''
    r''' -a "$D/markers.txt"''' "\n"
    r'''fi'''
    "\n"
)

# the post-churn insert anchor: the FM3 gate tail (post-swap)
FM3_TAIL = (
    r'''  echo "R394I_C_FM3: FAIL (fm3 lines=${FM3_TOT:-0} clean=${FM3_OKN:-0} -- a load-side misplacement fired'''
    r''' at the seam: read $D/fm_capture_lines.txt)"; GATE_FAIL=$((GATE_FAIL+1))''' "\n"
    r'''fi'''
    "\n"
)

# the presence + form/map gates RE-HOMED from the excised cell A
PRESENCE_INSERT = (
    r'''''' "\n"
    r'''# ---- THE r43 PRESENCE + FORM/MAP GATES RE-HOMED (r394i: cell A's''' "\n"
    r'''# post-churn gates excised with the cell -- re-homed to THIS cell's''' "\n"
    r'''# own log: the fix chain's ENGAGEMENT proof must fire in the leg's''' "\n"
    r'''# ONLY boot, read POST-CHURN where the stores/loads fired [the''' "\n"
    r'''# announces fire at the first store inside churn_cell; the overlay''' "\n"
    r'''# carries the byte-identical detector prefix so the [r43kvfmt]''' "\n"
    r'''# announce is the overlay's own bytes]) ----''' "\n"
    r'''KVF_C=$(gcount "\[r43kvfmt\] arc interleaved attn pool")''' "\n"
    r'''KVFS_C=$(gcount "strided=True")''' "\n"
    r'''KVFF_C=$(gcount "form=dim1rec")''' "\n"
    r'''XFERP_C=$(gcount "\[r43xfer\] TWO_HS interleaved branch live")''' "\n"
    r'''echo "r43_presence_c kvfmt=$KVF_C strided=$KVFS_C form=$KVFF_C xfer=$XFERP_C" | tee -a "$D/markers.txt"''' "\n"
    r'''if [ "${KVF_C:-0}" -ge 1 ] && [ "${KVFS_C:-0}" -ge 1 ]; then''' "\n"
    r'''  echo "R394I_C_KVFMT_PRESENT_OK (the detector's [r43kvfmt] announce x$KVF_C + the strided=True tail'''
    r''' x$KVFS_C in the PROBE cell's own log -- the FA2 pool class ADMITTED through the extended pair-row'''
    r''' guard)"''' "\n"
    r'''else''' "\n"
    r'''  echo "R394I_C_KVFMT_PRESENT: FAIL (kvfmt=$KVF_C strided=$KVFS_C -- the announce ABSENT in the probe'''
    r''' boot = the fix's detector half never engaged: read the discovery window + the kit-md5 preflight)";'''
    r''' GATE_FAIL=$((GATE_FAIL+1))''' "\n"
    r'''fi''' "\n"
    r'''if [ "${KVFF_C:-0}" -ge 1 ]; then''' "\n"
    r'''  echo "R394I_C_FORM_PRESENT_OK (the form=dim1rec tail x$KVFF_C -- the ninth-defect fix's'''
    r''' canonicalization ENGAGED in the probe cell: the register-time recovery's re-sorted dim-1 form admitted'''
    r''' through the _nh1 flag + canonicalized back metadata-only)"''' "\n"
    r'''else''' "\n"
    r'''  echo "R394I_C_FORM_PRESENT: FAIL (form=dim1rec absent -- the r412 canonicalization never engaged on'''
    r''' the probe boot; NOTE a form=dim2 tail with the rest green = the AS-HANDED class [this boot's register'''
    r''' recovery did NOT re-sort] -- cross-read the banked r394g hand-off record before touching anything)";'''
    r''' GATE_FAIL=$((GATE_FAIL+1))''' "\n"
    r'''fi''' "\n"
    r'''if [ "${XFERP_C:-0}" -ge 1 ]; then''' "\n"
    r'''  echo "R394I_C_XFER_PRESENT_OK (the shadow's [r43xfer] announce x$XFERP_C in the probe cell -- the'''
    r''' fork's byte-true transfer branch FIRED under the wrap: the captures ride a REAL transfer)"''' "\n"
    r'''else''' "\n"
    r'''  echo "R394I_C_XFER_PRESENT: FAIL (zero [r43xfer] lines in the probe boot -- the shadow never fired a'''
    r''' transfer: the FM gates would be vacuous; read the transfer window + the [fmwrap] seat census)";'''
    r''' GATE_FAIL=$((GATE_FAIL+1))''' "\n"
    r'''fi''' "\n"
    r'''SEEDDROP_C=$(gcount "LMC seed mismatch")''' "\n"
    r'''if [ "${SEEDDROP_C:-1}" = "0" ]; then''' "\n"
    r'''  echo "R394I_C_SEEDDROP_QUIET (zero glue drop-warnings under the probe -- the _lmc_seed_write want_idx'''
    r''' branch never fired: every retrieved mamba seed written through)"''' "\n"
    r'''else''' "\n"
    r'''  echo "R394I_C_SEEDDROP: FAIL (${SEEDDROP_C:-NA} drop-warning lines -- the ONE soft path the r414 map'''
    r''' found: a seed silently dropped, the resume reads unseeded pages = RED; read the drop window +'''
    r''' $D/load_event_lines.txt)"; GATE_FAIL=$((GATE_FAIL+1))''' "\n"
    r'''fi''' "\n"
    r'''EXTHR_OKV_C=0''' "\n"
    r'''EXTHR1_C=$(docker exec $CNAME grep "External prefix cache hit rate" /root/serve_full.log 2>/dev/null |'''
    r''' grep -v "rate: 0.0%" | head -1 || true)''' "\n"
    r'''if [ -n "$EXTHR1_C" ]; then''' "\n"
    r'''  EXTHR_OKV_C=1''' "\n"
    r'''  echo "R394I_C_EXTHR_OK (the external hit rate ticked NON-ZERO under the probe -- the load-side gates'''
    r''' NON-VACUOUS: $EXTHR1_C)"''' "\n"
    r'''else''' "\n"
    r'''  echo "R394I_C_EXTHR: FAIL (every External prefix cache hit rate line reads 0.0% -- the false-pass law:'''
    r''' no external retrieval engaged, every load gate vacuous = RED; read $D/churn_hitrate.txt +'''
    r''' $D/load_event_lines.txt)"; GATE_FAIL=$((GATE_FAIL+1))''' "\n"
    r'''fi'''
    "\n"
)

# the full-line replaces
BEGIN_LINE = (
    r'''echo "R394I_LMC_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG'''
    r''' cellC=$MODELM+ARC_SPEC=3+ARC_SPEC_INDEX_SHARE=1+IEXP_W13B=1+ARC_GRAPH=1+ARC_LMC=1+ARC_PD_LMCDIAG_DET(th'''
    r'''e-r416-SEAT-FIXED-probe:instance-attr-wrap) kv=fp8_e4m3 idx=fp8 bank=$D (the r394i CELL-C RE-LEG: THE'''
    r''' LIVE STORE/LOAD BYTE-FIDELITY VERDICT -- cells A/B NOT re-run: their verdicts are banked on THIS image'''
    r''' at r394h [cell B fully green; cell A's p2-SALAD/EXTHR-window/MIX1 classes honestly open]; this leg's'''
    r''' deliverable = the FM2/FM3 captures at the FIXED seat + the fix-chain presence gates re-homed to the'''
    r''' probe cell's own log; the honest expected shape: the churn-cell score gate RE-FIRES the KNOWN-OPEN'''
    r''' p2-SALAD consumer class [the probe adds capture never behavior -- the class cannot move here; its'''
    r''' captures steer the NEXT hunt], every OTHER gate green)"'''
)

VERDICT_GREEN = (
    r'''  echo "R394I_LMC_VERDICT GREEN GATE_FAIL=0'''
    r''' CELLC=fm2_${FM2_OKN:-NA}/${FM2_TOT:-NA}_fm3_${FM3_OKN:-NA}/${FM3_TOT:-NA}_seat_instance_${FMW:-NA}_modu'''
    r'''le_${FMSM:-NA}_pending_${FMSP:-NA}'''
    r''' loads_c=${LOADS2_C:-NA}_churn_cum_c=${CHURN_CUM_C:-NA}_churn_target=${CHURN_TARGET:-NA}_pool_c=${TOKC:-'''
    r'''NA} KVFMT_C=${KVF_C:-NA}_STRIDED_C=${KVFS_C:-NA}_FORM_C=${KVFF_C:-NA}_XFER_C=${XFERP_C:-NA}'''
    r''' SEEDDROP_C=${SEEDDROP_C:-NA}_EXTHR_C=${EXTHR_OKV_C:-NA}_SEEDGUARD_C=${SEEDGUARD_C:-NA} $(date -u'''
    r''' +%Y-%m-%dT%H:%M:%SZ)"'''
)

VERDICT_RED = (
    r'''  echo "R394I_LMC_VERDICT RED GATE_FAIL=$GATE_FAIL'''
    r''' CELLC=fm2_${FM2_OKN:-NA}/${FM2_TOT:-NA}_fm3_${FM3_OKN:-NA}/${FM3_TOT:-NA}_seat_instance_${FMW:-NA}_modu'''
    r'''le_${FMSM:-NA}_pending_${FMSP:-NA} loads_c=${LOADS2_C:-NA}'''
    r''' KVFMT_C=${KVF_C:-NA}_FORM_C=${KVFF_C:-NA}_XFER_C=${XFERP_C:-NA}_SEEDDROP_C=${SEEDDROP_C:-NA}_EXTHR_C=${'''
    r'''EXTHR_OKV_C:-NA} $(date -u +%Y-%m-%dT%H:%M:%SZ)"'''
)

NEXT_GREEN = (
    r'''  echo "R394I_NEXT: the GREEN close-out (pull, bank, VERDICT + SHA256SUMS + born-redaction [the serve'''
    r''' log carries BOTH address classes -- the main-LAN + the container-bridge form the r394f/r394g/r394h'''
    r''' banks caught by the STAGED leak_sweep re-run, the sweep is the arbiter] + the docs re-tells with the'''
    r''' span law + the freeze chain + the banking PR) -- THE SEAM-PROOF LEG'S DELIVERABLES: THE SEAT CONVICTION'''
    r''' CLOSED LIVE (the [fmwrap] installed seat=instance shadow=True + the [fm2]/[fm3] per-layer byte-true'''
    r''' captures + zero [fmcap] fails: the store/load seam proven byte-fidelity LIVE at the instance seat, the'''
    r''' r414 offline proof's live twin) + the fix chain engaged in the probe cell (the [r43kvfmt] strided=True'''
    r''' form=dim1rec + [r43xfer] presence + the seed-guard + the map gates) + the churn cell's loads re-fired'''
    r''' with the workers surviving -- then the p2-SALAD hunt on THESE captures (the r409b consumer candidate'''
    r''' set), then the EXTHR window-accounting capture point + the MIX1 CPU-LRU class, then the per-lane LMC'''
    r''' matrix (fp8/mxfp8/mxfp4/mxk8v4), then the dense qwen3.8 churn-cell load proof, then the NEW gemma LMC'''
    r''' leg, then the multimodal + compile-lane rungs, P7.8 the faces battery (the pre-upgrade baseline), P8'''
    r''' the v0.33.0 base upgrade (P8.0-P8.6), P7.8b the professionalization sweep, P7.9 cert (the WIDENED'''
    r''' all-models precondition, ON THE UPGRADED BASE), P7.10 the docs-currency final phase (the LAST phase)"'''
)

NEXT_RED = (
    r'''  echo "R394I_NEXT: read the corpora FIRST -- $D/markers.txt [the fmwrap_seat census + the fm_census +'''
    r''' the r43_presence_c record + the churn_class calibration line + the cellC_record] +'''
    r''' $D/fm_capture_lines.txt + $D/serveC_final.log + $D/churn_pass1.out + $D/churn_pass2.out +'''
    r''' $D/load_event_lines.txt + $D/bootC.txt -- the honest decomposition: the FMWRAP seat FAIL with module>0'''
    r''' = the class-delegate window (the e01 re-pin ABSENT -- the ImportError branch fired: read the'''
    r''' lmcache.xpu_ops import window in the serve log); pending>0 = the shadow never landed (the twohs'''
    r''' _install path: read the wheel-hook window); PROBE-FAIL = the overlay mount/import class (read the'''
    r''' ARC_PD_LMCDIAG_DET bind + bootC.txt); the FM2/FM3 FAIL with fails= entries = the seam itself (a REAL'''
    r''' byte divergence: read the fails= lines + the view-ness lines, compare the r414 offline proof); zero'''
    r''' [fm2]/[fm3] with the seat green = NO TRANSFER RAN (the r414 zero-capture law -- never a broken probe'''
    r''' once the seat is proven); the churn-cell score gate p2-SALAD = the KNOWN-OPEN consumer class (the r394h'''
    r''' isolation: the seam byte-true + the base clean + the route engaged -- the p2-SALAD hunt is the NEXT'''
    r''' chain item on these captures); the KVFMT/FORM/XFER presence FAIL = the fix never engaged in the probe'''
    r''' boot (read the kit-md5 preflight + the discovery window); the SEEDDROP FAIL = the glue soft path fired;'''
    r''' the EXTHR FAIL = zero external hits (the false-pass law); a boot death = the overlay/mount class (the'''
    r''' preflight md5 + the knob), fix, re-leg (the honest record; the capture points name the class)"'''
)


def swap(text, old, new, expect):
    n = text.count(old)
    if n != expect:
        raise SystemExit(
            "R394I_DERIVE_FAIL: swap {!r} count {} != {}".format(
                old[:60], n, expect)
        )
    return text.replace(old, new)


def replace_once(text, needle, repl):
    n = text.count(needle)
    if n != 1:
        raise SystemExit(
            "R394I_DERIVE_FAIL: needle count {} != 1 for {!r}...".format(
                n, needle[:60])
        )
    return text.replace(needle, repl)


def main():
    path = os.path.join(ROOT, SRC)
    with open(path, "rb") as fh:
        raw = fh.read()
    if b"\r" in raw:
        raise SystemExit("R394I_DERIVE_FAIL: CR bytes in the r394h source")
    src_text = raw.decode("utf-8")
    src_md5 = hashlib.md5(raw).hexdigest()
    if src_md5 != R394H_MD5:
        raise SystemExit(
            "R394I_DERIVE_FAIL: r394h md5 {} != {}".format(src_md5, R394H_MD5)
        )

    # ---- the excision: cells A+B (banner-to-banner), then the A/B
    # traceback tail. Content-anchored, never line-numbered.
    lines = src_text.split("\n")
    ia = next(i for i, ln in enumerate(lines)
              if ln.startswith(CELLA_BANNER))
    ic = next(i for i, ln in enumerate(lines)
              if ln.startswith(CELLC_BANNER))
    if not (ia < ic):
        raise SystemExit("R394I_DERIVE_FAIL: cell banners out of order")
    span = lines[ia:ic]
    if not any(ln.startswith(CELLB_BANNER) for ln in span):
        raise SystemExit(
            "R394I_DERIVE_FAIL: the excised span carries no CELL B banner"
        )
    lines = lines[:ia] + lines[ic:]
    s = next(i for i, ln in enumerate(lines)
             if ln.startswith(TBA_FIRST))
    e = next(i for i, ln in enumerate(lines) if TBB_LAST in ln)
    if not (s < e):
        raise SystemExit("R394I_DERIVE_FAIL: TBA/TBB block out of order")
    end = e
    while lines[end + 1].strip() == "":
        end += 1
    del lines[s:end + 1]
    body = "\n".join(lines)

    # ---- the header/body split at the anchor
    if body.count(BODY_ANCHOR) != 1:
        raise SystemExit(
            "R394I_DERIVE_FAIL: the body anchor is not unique"
        )
    idx = body.index(BODY_ANCHOR)
    text = body[idx:]

    # ---- the count-asserted swaps (measured on the excised body)
    text = swap(text, "p77_r394h_lmc_releg", "p77_r394i_lmc_cellc", 1)
    text = swap(text, "r394h_probe_det.py", "r416_probe_det.py", 2)
    text = swap(text, "r394h_overlays", "r416_overlays", 1)
    text = swap(text, "THE r394h OVERLAY PREFLIGHT",
                "THE r416 OVERLAY PREFLIGHT", 1)
    # historical labels never re-date: protect, swap, restore
    text = swap(text, "r394h-CALIBRATED", SENTINEL, 2)
    text = swap(text, "r394h", "r394i", 3)
    text = swap(text, SENTINEL, "r394h-CALIBRATED", 2)
    text = swap(text, "R394H_", "R394I_", 98)
    text = swap(text, "969c259b03f0a8c6afbae6efb4ab5805", OVERLAY_MD5, 1)
    text = swap(text, "lmc_releg_ab", "lmc_cellc", 1)
    # the pool var re-point: the excised cell's read -> this boot's own
    # (3 live in churn_cell's messages + 2 inside the replaced verdicts)
    text = swap(text, "${TOKA:-NA}", "${TOKC:-NA}", 5)

    # ---- the needle edits (each exactly once)
    text = replace_once(text, CELLC_COMMENT_OLD, CELLC_COMMENT_NEW)
    text = replace_once(text, FMWRAP_OLD, FMWRAP_NEW)
    text = replace_once(text, PRESERVE_OLD, PRESERVE_NEW)
    text = replace_once(text, IDENTITY_BLOCK, IDENTITY_BLOCK + POOL_INSERT)
    text = replace_once(text, FM3_TAIL, FM3_TAIL + PRESENCE_INSERT)

    # ---- the full-line replaces
    out_lines = text.split("\n")

    def line_replace(prefix, new_line):
        hits = [i for i, ln in enumerate(out_lines)
                if ln.startswith(prefix)]
        if len(hits) != 1:
            raise SystemExit(
                "R394I_DERIVE_FAIL: line prefix {!r} count {} != 1".format(
                    prefix, len(hits))
            )
        out_lines[hits[0]] = new_line

    line_replace('echo "R394I_LMC_BEGIN', BEGIN_LINE)
    line_replace('  echo "R394I_LMC_VERDICT GREEN', VERDICT_GREEN)
    line_replace('  echo "R394I_LMC_VERDICT RED', VERDICT_RED)
    hits = [i for i, ln in enumerate(out_lines)
            if ln.startswith('  echo "R394I_NEXT:')]
    if len(hits) != 2:
        raise SystemExit(
            "R394I_DERIVE_FAIL: NEXT line count {} != 2".format(len(hits))
        )
    out_lines[hits[0]] = NEXT_GREEN
    out_lines[hits[1]] = NEXT_RED
    text = HEADER + "\n".join(out_lines)

    # ---- the honest census (the final body: zero stale residues; the
    # r394h survivors are exactly the 2 carried r394h-CALIBRATED
    # historical labels + the 7 authored historical references in the
    # re-told narrative -- printed for the derivation record)
    body_final = "\n".join(out_lines)
    for needle, expect in [
        ("R394H_", 0), ("r394h", 9), ("969c259b", 0),
        ("TOKA", 0), ("p77_r394h_lmc_releg", 0), ("lmc_releg_ab", 0),
        ("r394h-CALIBRATED", 2), ("seat=instance shadow=True", 3),
        (OVERLAY_MD5, 1), ("R394I_C_FMWRAP_OK", 1),
        ("R394I_C_KVFMT_PRESENT_OK", 1), ("pool_c=", 2),
    ]:
        n = body_final.count(needle)
        if n != expect:
            raise SystemExit(
                "R394I_DERIVE_FAIL: census {!r} count {} != {}".format(
                    needle, n, expect)
            )

    out_path = os.path.join(ROOT, OUT)
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    with open(out_path, "rb") as fh:
        out_md5 = hashlib.md5(fh.read()).hexdigest()

    diff = difflib.unified_diff(
        src_text.splitlines(keepends=True),
        text.splitlines(keepends=True),
        fromfile="r394h_lmc_releg_p74r.sh (as-run)",
        tofile="r394i_lmc_cellc_p74r.sh",
    )
    dpath = os.path.join(ROOT, DIFF)
    os.makedirs(os.path.dirname(dpath), exist_ok=True)
    with open(dpath, "w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(diff)

    print("R394I_RUNNER_OK")
    print("  runner md5={} lines={}".format(
        out_md5, len(text.splitlines())))
    print("  residual r394h lines (2 CALIBRATED labels + the authored"
          " historical references):")
    for ln in body_final.split("\n"):
        if "r394h" in ln:
            print("    {}".format(ln.strip()[:100]))
    print("  derivation diff: {}".format(DIFF))
    return 0


if __name__ == "__main__":
    sys.exit(main())
