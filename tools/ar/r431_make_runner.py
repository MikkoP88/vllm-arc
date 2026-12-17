#!/usr/bin/env python3
"""r431_make_runner.py -- derive THE r431 GEMMA LMC LEG runner + its ship
over the tracked r430 qwen4 per-lane LMC-matrix runner + ship.

INPUTS (md5-gated by the splice): the tracked r430 runner (the qwen4
per-lane matrix -- fp8_e4m3 GREEN r429 / mxfp8 GREEN / mxk8v4 engine RED
x2 / mxfp4 honest RED) + the tracked r430 ship. The r430 chain (the churn
cell + the FM census + the round-trip census + the warm trigger + the
chunk-plan gate + the battery v2 + the KVTAG LADDER) rides VERBATIM under
the r431 id swap; this leg's own axis (the gemma face: gemma4-31b, the
m8g champion lane FIXED at kv=mxfp8 native, MTP structurally absent, NO
PLE, the r396 per-group assembly's first live test) rides on top. The
vehicles, the proofs, the patched adapter and the serve build are ALL
byte-identical -- the r429 chain's own derivations re-prove them at emit
time; the ONE new vehicle is the r431 gemma extension overlay.

OUTPUTS: tools/ar/r431_gemma_lmc_p74t.sh + tools/ar/r431_ship_gemma_lmc.sh
+ both derivation diffs under tools/ar/r431_overlays/.

  --measure   the lenient report: every census row's got= printed, anchor
              failures COUNTED in problems=N, nothing written -- the
              authoring aid (a failed anchor is recorded, never chained)
  (default)   strict: any failed anchor or census term refuses the write
"""
import hashlib
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import r430_make_runner as mr30  # noqa: E402  (the carried census)
import r431_gen_splice as gs  # noqa: E402  (chains r430 -> r429 -> ... -> r425)

base = gs.base  # r424_make_runner: fill / parse gate / udiff / plus_law
prev = gs.prev  # r425_make_runner: the helpers + LENIENT / PROBLEMS / RAW
sb = gs.sb  # r431_shell_blocks
text = gs.text  # r431_gen_text
import r429_shell_blocks as sb29  # noqa: E402  (the carried census readers)

# the splice chain re-set the shared markers at import time; THIS leg's
# failures speak r431:
base.FAIL = "R431_DERIVE_FAIL"
base.OK = "R431_RUNNER_OK"

KV_GATES = sb29.KV_GATES  # the eight carried tag gates (the re-id rides the swap)

# the two sentinel strings protect the carried vehicles' identities in the
# maker's own embed swaps (the splice itself is SENTINEL-FREE -- its swap
# pattern is disjoint from the R429_/R428_ identities BY CONSTRUCTION; the
# maker's _swap re-ids the R430-AUTHORED embed blocks the same way)
_SENT_TAG = "\x01R431MAKER_TAGPROOF\x01"
_SENT_ENV = "\x01R431MAKER_LADDERENV\x01"


def _swap(blk):
    """The splice's own id swap over an r430-authored block: the two
    sentinels protect the carried vehicles' identities (the tag proof's
    own marker + the overlay's own arm env), every other R430_ re-ids --
    the exact transformation the splice applies to those bytes in the
    runner, so the verbatim-embed law proves the blocks survived whole."""
    blk = blk.replace("R429_TAGPROOF_OK", _SENT_TAG)
    blk = blk.replace("VLLM_ARC_R429_LADDER", _SENT_ENV)
    blk = re.sub(r"R430_", "R431_", blk)
    blk = blk.replace(_SENT_ENV, "VLLM_ARC_R429_LADDER")
    blk = blk.replace(_SENT_TAG, "R429_TAGPROOF_OK")
    return blk


# the swapped embed forms (KV_MAIN + KV_BOOT carry the arm env -- the
# sentinel law is what keeps their carried identity)
KV_FUNC31 = _swap(mr30.KV_FUNC30)
KV_MAIN31 = _swap(mr30.KV_MAIN30)
# THE CAPS SEAT: the r431 splice's CAPS slice cut INSIDE this block (the
# tier-absent gemma gate replaces the r430 CAPS arm) -- the embed form is
# the r430 block with the SAME slice the splice applied, byte-mirrored
# here so the verbatim-embed law proves the carried bytes around it
_CAPS_HEAD = 'if [ "${TGC1:-0}" -ge 1 ] && [ "${TGC2:-0}" -ge 1 ]'
_CAPS_NEXT = 'KTV="keys_${TGK:-NA}_tagged_'
_i, _j = KV_MAIN31.index(_CAPS_HEAD), KV_MAIN31.index(_CAPS_NEXT)
KV_MAIN31 = KV_MAIN31[:_i] + sb.CAPS_GATE_GEMMA + KV_MAIN31[_j:]
KV_BOOT31 = _swap(mr30.KV_BOOT30)

# ---- THE CARRIED CENSUS: every r430 row rides with its R430_ id swapped
# (the two carried vehicles' own identities excepted -- the SENTINEL law)
# EXCEPT the rows the r431 edits retire by NAME (each one restated in the
# r431 rows with its stale form pinned at 0 and its new form measured) ----
RUNNER_DROP = frozenset(set(mr30.RUNNER_DROP) | {
    # THE LANE AXIS RETIRED (the gemma face is FIXED, no argv): the case
    # arms, the lane D line, the lane refusal, the lane-argv launch, the
    # ARC_KVDTYPE=$KVD env bind
    "R430_LANE_REFUSED",
    "mxfp8)  EXP_SLOT=528; EXP_PAGE=33792",
    "mxk8v4) EXP_SLOT=400; EXP_PAGE=25600",
    "mxfp4)  EXP_SLOT=272;  EXP_PAGE=17408",
    "D=$R/p77_r430_lmc_$KVD",
    "nohup setsid bash /root/build/r430_lmc_matrix_p74t.sh mxfp8",
    "ARC_KVDTYPE=$KVD",
    # THE LANE-FORM GATES re-told inside the r431 six-engine census block
    "R430_C_KNOBS_OK", "R430_C_KNOBS: FAIL",
    "R430_C_LMCFORCE_OK", "R430_C_LMCFORCE: FAIL",
    "R430_C_MXREC_OK", "R430_C_MXREC: FAIL",
    "R430_C_F2REC_OK", "R430_C_F2REC: FAIL",
    "R430_C_BOOTINV_OK", "R430_C_BOOTINV: FAIL",
    "lane_census rec_exact=$MXREC rec_fmt=$MXRECN rec_nosrc=$MXRECSRC",
    "bootinv_boot_capture lines=",
    "bootinv_census fmreg_row_ok=$FM_OKN fmreg_tot=$FM_TOTN tp0=$FM_TP0 tp1=$FM_TP1",
    "FMREG_TOT=$FM_TOTN",
    "seat=post-first-store",
    "R430_CELLC_BEGIN lane=$KVD",
    # THE r421 GATES re-told for the dense gemma walk (the structural
    # needles + the fa cross-checks are the gemma block's own forms)
    "fa_gidx=[1-9][0-9]* fa_gidxs=\\[[1-9][0-9]*\\] idx_layers=11)",
    "mamba layers=31 (fa_gidx=[1-9][0-9]* fa_gidxs=\\[[1-9][0-9]*\\] ",
    "R421_WALK_FA=$(sed -n",
    "R421_HM_FA=$(sed -n",
    "walk_fa=$R421_WALK_FA hm_fa=$R421_HM_FA",
    '[ "${R421_WALK_FA:-}" = "${R421_HM_FA:-}" ]; then',
    "cross-checked EQUAL to the hybrid sibling",
    "the index itself is lane geometry -- the equality is the invariant",
    "fa_gidx=$R421_WALK_FA, the REAL full-attention table",
    "walk_fa=${R421_WALK_FA:-NA} hm_fa=${R421_HM_FA:-NA}",
    # THE CAP LADDER GATE re-told for the tier-absent gemma lane
    "R430_TAG_CAPS_OK", "R430_TAG_CAPS: FAIL",
    # THE MTP VERDICT BLOCK re-told (the MTPVACUITY gate)
    "R430_C_MTPACC_OK",
    # THE GATE-FAIL census re-measured (the gemma region arms differ)
    "GATE_FAIL=$((GATE_FAIL+1))",
    # THE CHUNK TRIO re-told wholesale by the r431 gemma blocks (the
    # structural chunk form replaces the r430 chunk-plan prose + the
    # mam/idx python seats inside all three functions)
    "P = 1152", "B = 8192", "KS = [11]",
    "def mtail(lines):",
    'exp3 = exp + collections.Counter({("mam", P): 1})',
    "exp3 = ilk\n",
    'cross = "LAND"', 'cross = "SPLIT"', 'cross = "OTHER"',
    'cross = "SKIP" if kind == "plan" else "NA"',
    'm3 = sum(1 for w in (w0, w1) if w.get(("mam", P), 0) == 3)',
    "mam3={} mtail={} cross={}",
    "cross=${crs:-NA}",
    "crs=$(sed -n 's/^chunk_class P1WIN ",
    # THE DIAG DET BIND re-pointed (the gemma env binds ARC_PD_LMCDIAG_DET
    # at the r431 overlay, never the r429 kit's own det)
    "ARC_PD_LMCDIAG_DET=$OVERLAY_DET",
    # THE MX CENSUS region re-told (the absent-class gemma block replaces
    # the tier prose + the r427 bank citation + the position-term seats)
    "the r427 bank: 134 mam stores at start=0, 42 mam loads pos=0 hit=1",
    "posk_idx=${MXPOSKI} posm_idx=0",
    "posk_idx=0 = the position term UNREADABLE",
    "R430_C_MXPOSMAM",
    # THE CARRIED LOWERCASE r430 FORMS (the carried() swap is the
    # uppercase R430_ class; these lower-form rows are restated by the
    # r431 rows below -- each one restated with its stale form pinned 0)
    "gemma",  # the bare word is 76x on this leg's own face -- the r430's
    #          1x row pinned the ONE qwen-lane gemma mention, retired here
    "r430_hypotheses",
    "p77_r430_lmc",
    "r430_lmc_matrix_p74t.sh",
    "THE r430 QWEN4 PER-LANE LMC MATRIX",
    "RUNNER_SH=/root/build/r430_lmc_matrix_p74t.sh",
    # THE SERVE PIN BLOCK re-pinned (the r431 build + its r429 backup --
    # the r430's own pins are this leg's BACKUP pin now)
    "SERVE_MD5=24017a9544c43d3b0397e3003bfcdbd3",
    "SERVE_BAK_MD5=c02fa7a2ea0b999eb6c74b3316e53ecc",
    # THE ADAPTER PIN row retired by name (mr29's composed
    # "ADAPTER_PATCH_MD5=" + gs.ADAPTER_MD5 census row -- the frozen
    # r429 pin baked at import, carried mr29 -> mr30 -> here; the
    # adapter bytes MOVED this round, so the carried expect=1 reads 0
    # over the new bytes -- restated in the r431 rows below with the
    # stale pin pinned 0 and the r431 pin measured)
    "ADAPTER_PATCH_MD5=a7b3bbf6ac5d6f5270550bdc09dd444e",
    # THE BOOT-INV TRIAD region re-told (the per-pool census replaces the
    # fmreg_census reader entirely)
    "fmreg_census",
    # THE MTP layer-count gate re-told (the ABSENT class)
    "R430_MTPCFG_OK", "R430_MTPCFG_REFUSED",
})


def carried(rows, drop):
    """The r430 census under the r431 id: an R430_ needle is swapped
    unless it names a carried vehicle's own identity (the tag proof's
    marker or the overlay's arm env -- the SENTINEL law); a dropped row
    is restated by name in the leg's own rows."""
    out = []
    for needle, expect in rows:
        if needle in drop:
            continue
        if "R430_" in needle and "R429_TAGPROOF_OK" not in needle \
                and "VLLM_ARC_R429_LADDER" not in needle and "R428_" not in needle:
            needle = needle.replace("R430_", "R431_")
        out.append((needle, expect))
    return tuple(out)


RUNNER_CENSUS = carried(mr30.RUNNER_CENSUS, RUNNER_DROP) + (
    # ---- THE GEMMA FACE (the lane IS the certified m8g champion face) ----
    ("KVD=mxfp8", 1),
    ("D=" + gs.LEGDIR_BASE.replace("/root/build", "$R"), 1),
    ("MODELM=/models/gemma4-31b", 1), ("SERVED=gemma4-31b", 1),
    ("[ \"$NL\" = \"60\" ]", 1), ("num_hidden_layers='$NL' != 60", 1),
    ("R431_MTPCFG_VACUOUS_OK", 1), ("R431_MTPCFG_REFUSED", 1),
    # the never-retype law pinned live: all three config derivations
    # (NLAYERS + MTPN + the register-census expectation) carry the r430
    # quoting form; the retyped extra '-pair (the launch-1 abort class:
    # python read /models/gemma4-31b'/config.json) is pinned ABSENT
    ("c = json.load(open(\"'\"$MODELM\"'/config.json\"))", 3),
    ("c = json.load(open(\"'\"\"$MODELM\"'\"'/config.json\"))", 0),
    ("R431_TEMPLATE_OK", 1), ("R431_TEMPLATE_REFUSED", 1),
    ("R431_GEMMAOVERLAY_OK", 1), ("R431_GEMMAOVERLAY: FAIL", 1),
    ("GEMMA_DET_MD5=" + sb.GEMMA_DET_MD5, 1),
    ("GEMMA_DET=" + sb.GEMMA_DET_RIG, 1),
    ("PASS_FORM_G31='" + sb.PASS_FORM_G31 + "'", 1),
    ("PASSN_G31=$(grep -Fc \"$PASS_FORM_G31\"", 1),
    ("kvtag='$PASSN_KT' gemma='$PASSN_G31' != 1/1/1", 1),
    ("ARC_PD_LMCDIAG_DET=$GEMMA_DET", 3),  # the env bind + the GDM echo's re-tell + the cell-C record
    ("BAKM=$(md5sum $R/serve_arc_b70.sh.r429bak 2>/dev/null | cut -d' ' -f1)", 1),
    (".r386bak", 0),
    # THE SPAN-SEAM NEGATIVES (the r431 NEXT-line span rewrites: the
    # duplicated-tail defect the first measure caught -- the seam must
    # reconstruct the original prose BYTE-EXACT, never doubling a clause)
    ("records;classes carry", 0),
    (");read $D/chunk_load", 0),
    ("churn-window covariate]; the R431_BAT_*", 1),  # the launch-7 chunk
    # span tail moved past the whole CHUNKLOAD clause (the gate re-seated
    # post-battery; the join rides the re-told covariate clause)
    ("KHEALTH classes carry the r425/r423 records; a boot death", 1),
    ("the skin law: family=gemma REQUIRED on every boot", 1),
    ("R431_CELLC_BEGIN (gemma4-31b the m8g face", 1),
    ("the dense attn flush replay through the repaired walk", 1),
    ("VLLM_ARC_R431_GEMMA=1", 4),  # the INERT-unless comment + the banner + the GDM echo + the env
    ("ARC_MXKV_NATIVE=1", 2),  # the m8g champion-lane comment + the env term
    # ---- THE SERVE PIN BLOCK (the r431 build + its r429 backup) ----
    ("SERVE_MD5=" + sb.SERVE_MD5_GEMMA, 1),
    ("SERVE_BAK_MD5=" + sb.SERVE_BAK_MD5_GEMMA, 1),
    # ---- the leg's own big-block markers (each block embedded exactly
    # once -- the verbatim-embed law below holds the bytes) ----
    ("R431_ID_SWAP_OK", 0),  # the report line lives in the maker, never the runner
    ("R431_C_MXPOSMAM", 1),  # the RECORDED form only (the r430's second seat died with its gate)
    ("THE r431 GEMMA LMC LEG ON p74t", 2),  # the title + the body's own cite of it
    ("fmreg_census", 0),  # the triad reader retired with the per-pool census
    ("R430_", 0),  # the id swap is total on the runner
    ("GATE_FAIL=$((GATE_FAIL+1))", 84),  # re-measured at the launch-7 round:
    # nine mid-leg load-family arms retire to covariate echoes + nine
    # post-battery arms rise in the LOADFAM block -- the count holds
    # ---- the verdict terms (both verdict lines share the fragments) ----
    # the lane label re-told to the LIVE page bytes (the launch-2
    # conviction: 64x8x528 == 128x2x1056 == 270336 B, never the pre-leg
    # paper form 135168)
    ("lane=gemma4-31b_${KVD}_528_1056_270336", 2),
    ("lane=gemma4-31b_${KVD}_528_1056_135168", 0),
    # ---- THE ADAPTER RE-TELLS (the launch-2 fix round): every seat that
    # names the live-bind artifact says r431-patched (the 5 "the "-form
    # body seats + the 1 split-across-lines bare body seat [the source's
    # MXPROOF comment breaks mid-phrase: "...over the" then "# r429-patched
    # adapter's two connector" -- gs31 swaps it with its own _rep1] +
    # HEAD_A's authored vehicle seat); the pin row moves to the r431
    # bytes (the carried mr29 composed row retired by name in
    # RUNNER_DROP); the report line lives in the maker, never the runner ----
    ("the r431-patched adapter", 6), ("the r429-patched adapter", 0),
    ("r431-patched adapter's two connector", 1),
    ("r429-patched adapter's two connector", 0),
    ("r431-patched adapter", 7), ("r429-patched adapter", 0),
    ("THE r431-PATCHED ADAPTER", 1), ("THE r429-PATCHED ADAPTER", 0),
    ("ADAPTER_PATCH_MD5=" + gs.ADAPTER_MD5_R431, 1),
    ("ADAPTER_PATCH_MD5=a7b3bbf6ac5d6f5270550bdc09dd444e", 0),
    ("the r431 multi-head LBNHC view", 1),
    ("R431_ADAPTER_RETELL_OK", 0),
    ("reg=${BOOTPL_PAGES:-NA}_pcls_${BOOTPL_CLS:-NA}", 2),
    ("_hmany_${R421_HM_ANY:-NA}_ng_${R421_WALK_NG:-NA}_", 2),
    ("_mtpv_spec_${SPECLINES:-NA}_", 2),
    # ---- THE LAUNCH-4 LOAD-PATH FIX (the caller-coherent registry): the
    # shared-pool collision's own gate + the fix's live-proof line, the
    # [r431side] forms counted at every seat (the two escaped gcount
    # patterns + the gate comment + the FAIL prose's unclassed-form
    # reads + the NEXT decomposition's clause -- plain-form total 5;
    # the escaped forms never match the plain row by construction)
    ("R431_C_SIDE_OK", 1), ("R431_C_SIDE: FAIL", 1),
    ('R431_SIDE_C=$(gcount "\\[r431side\\] coerced")', 1),
    ('R431_SIDE_TOT=$(gcount "\\[r431side\\]")', 1),
    ("[r431side]", 5),
    # the launch-5 WRAP-SEAT fix rows (the seat re-bind + its proof line)
    ("[r431seat]", 3),
    ("the WRAP never reached the live call seat", 2),
    ("[r431seat] reseat n=", 0),  # the [r431seat] PRINTED form lives in the
    # overlay block, never the runner -- pinned ABSENT here, PRESENT in
    # the overlay's own bytes (the two-pass law, one pin per corpus)
    ("the shared-pool registry collision repaired at the transfer wrap seat", 1),
    ("THE CALLER-COHERENT REGISTRY (the launch-4 LOAD-PATH root cause", 1),
    # the launch-6 RE-SITE rows (the reader-timing fix: the C_SIDE gate
    # now rides the post-first-store block, never the post-HEALTH seat
    # -- the gate's own RE-SITE comment + the NEXT decomposition's
    # clause, measured over the emitted bytes)
    ("THE RE-SITE LAW (the launch-6 conviction)", 1),
    ("the launch-6 RE-SITE LAW: the gate's first seat was", 1),
    ("the gate at health+34s reded coerced=0", 1),
    ("timing-vacuously", 5),  # re-measured at the launch-7 round: the C_SIDE
    # re-site comment + the NEXT clause (2) + the CHUNK_LOAD / FM_GATES /
    # LOADFAM header re-site prose (3) -- all five name the same conviction
    ("where the first transfers have already coerced", 1),
    # ---- THE LAUNCH-7 POST-BATTERY LOADFAM ROWS (the re-seated load
    # family + its covariate seats, measured over the emitted bytes; the
    # GATE_FAIL arm count is UNCHANGED: nine mid-leg arms retire to
    # covariate echoes + nine post-battery arms rise in the LOADFAM block
    # [CHURNLOAD / LOADEQ / CHUNKLOAD / FM2 / FM3 / RTCOUNT / RTMISS /
    # EXTHR re-seated + the LOADFAM corpus-absence arm] -- 84 holds)
    ("R431_C_LOADFAM: FAIL", 2),  # the gate arm + the NEXT decomposition clause
    ("R431_A_CHURNLOAD_OK", 1), ("R431_A_CHURNLOAD: FAIL", 1),
    ("R431_A_LOADEQ_OK", 1), ("R431_A_CHUNKLOAD_OK", 1),
    ("R431_C_FM2_OK", 1), ("R431_C_FM2: FAIL", 1),
    ("R431_C_FM3_OK", 1), ("R431_C_FM3: FAIL", 1),
    ("R431_C_RTCOUNT_OK", 1), ("R431_C_RTCOUNT: FAIL", 1),
    ("R431_C_RTMISS_OK", 1), ("R431_C_RTMISS: FAIL", 1),
    ("R431_C_EXTHR_OK", 1), ("R431_C_EXTHR: FAIL", 1),
    # the covariate seats (each mid-leg gate's retirement echo, 1x)
    ("R431_A_CHURNLOAD_COV (", 1), ("R431_A_LOADEQ_COV (", 1),
    ("R431_A_CHUNKLOAD_COV (", 1), ("R431_C_RTCOUNT_COV (", 1),
    ("R431_C_RTMISS_COV (", 1), ("R431_C_EXTHR_COV (", 1),
    ("R431_C_FMGATES_RESEATED (", 1), ("R431_C_RTLINE_COV (", 2),
    # (the paren form pins the ECHO + the RTMISS_OK prose cite; the bare
    # token rides 4 more prose seats -- the markers bracket row, the
    # RTLG_CLS comment, the decomp clause, the block header)
    # the LOADFAM block's own record lines (each exactly once)
    ("loadfam_census loads=", 1), ("fm_census_all fm2=", 1),
    ("rt_census_all store=", 1), ("loadfam_verdict slot_plan=", 1),
    ("CHURNPOP_COVARIATE", 1),
    # the two named LAWS, measured over the emitted bytes (the gate prose
    # + the census prose + the NEXT decomposition's clauses)
    ("THE CONFINEMENT LAW", 5), ("THE ARBITRATION LAW", 4),
    # the launch-7 re-tell seats (the RED-next line + the tail-class
    # disjunction + the verdict terms, measured)
    ("the launch-7 covariate + LOADFAM records", 1),
    ("the R431_C_RTLINE class RETIRED with its churn-population seat", 1),
    ("THE TAIL-CLASS DISJUNCTION", 2),
    ('KVD2_C=$(gcount "strided=False form=dim2")', 1),
    ("KVFMT_C=${KVF_C:-NA}_STRIDED_C=${KVFS_C:-NA}_DIM2_C=", 2),
    ("_loads_all=${LOADS2:-NA}_", 1),
    # the retired pre-round forms (must be ABSENT: the r430 chunk join +
    # the carried-classes lump -- FM2 / FM3 / EXTHR are this leg's own
    # re-seated gates now, told as their own clauses)
    ("(read $D/chunk_load.txt); the R431_BAT_*", 0),
    ("the FM2 / FM3 / SEEDDROP / SEEDGUARD / EXTHR / traceback / RAM / KHEALTH ", 0),
    ("the RTCOUNT / RTMISS / RTLINE FAILs = the r425 record", 0),
    # ---- the banner + the launch ----
    ("nohup setsid bash /root/build/r431_gemma_lmc_p74t.sh >", 1),
    ("r430_lmc_matrix_p74t.sh", 0), ("r431_gemma_lmc_p74t.sh", 4),
    ("p77_r430_lmc", 0), ("p77_r431_gemma_lmc", 3),
    ("RUNNER_SH=" + gs.RUNNER_SH, 1),
    ("r430_hypotheses", 0), ("r431_hypotheses", 2),
)

# ---- THE SHIP CENSUS: the r430 ship's rows under the r431 id, the retired
# rows dropped by name and restated ----
SHIP_DROP = frozenset(set(mr30.SHIP_DROP) | {
    "r430_lmc_matrix_p74t.sh",
    "p77_r430_lmc",
    "tools/ar/r430_ship_lmc_matrix.sh",
    "R430_",
    "an r430 runner process is live",
    "pgrep -fc '[r]430_lmc_matrix_p74t.sh'",
    "mkdir -p $DST $DST427 $DST428 $DST429 ${LEGDIR}_mxfp8"
    " ${LEGDIR}_mxk8v4 ${LEGDIR}_mxfp4",
    "poll the launched lane's ${LEGDIR}_<lane>/leg.log"
    " [mxfp8 | mxk8v4 | mxfp4] for R430_LMC_VERDICT",
    "the eleven files",
    "the eleven shipped/plumbed files TRACKED-COMMITTED-CLEAN: ls-files",
    "the eleven files are TRACKED-COMMITTED-CLEAN",
    "the eleven shipped/plumbed files TRACKED-COMMITTED-CLEAN",
    "10 files",
    # THE r429 SERVE-DELTA CITATION re-told (the r431 delta owns the
    # passthrough; the r429 delta's own mentions drop from 5 to 2)
    "tools/ar/r429_serve_delta.sh",
    # THE BAK NAME moved one rung down the chain (.r386bak -> .r429bak)
    ".r386bak",
    # THE SHIP CENSUS counts re-measured (the gemma overlay is the
    # TWELFTH vehicle: one more local check_md5 + one more rig-side
    # MISMATCH echo)
    "check_md5 \"",
    "R430_SHIP_MD5_MISMATCH",
    # THE LEGDIR re-told (the gemma legdir)
    "LEGDIR=/root/build/p77_r430_lmc",
})

SHIP_CENSUS = carried(mr30.SHIP_CENSUS, SHIP_DROP) + (
    ("r430_lmc_matrix_p74t.sh", 0), ("r431_gemma_lmc_p74t.sh", 7),
    ("p77_r430_lmc", 0), ("p77_r431_gemma_lmc", 3),
    ("tools/ar/r430_ship_lmc_matrix.sh", 0),
    ("tools/ar/r431_ship_gemma_lmc.sh", 2),
    ("an r430 runner process is live", 0), ("an r431 runner process is live", 1),
    ("pgrep -fc '[r]430_lmc_matrix_p74t.sh'", 0),
    ("pgrep -fc '[r]431_gemma_lmc_p74t.sh'", 1),
    ("the twelve files", 1),
    ("the twelve shipped/plumbed files TRACKED-COMMITTED-CLEAN: ls-files", 1),
    # the twelve-file committed-clean loop's own membership row (the
    # GEMMAOVERLAY sits between the adapter and the runner)
    ('"$ADAPTER" "$GEMMAOVERLAY" "$RUNNER" tools/ar/r431_ship_gemma_lmc.sh; do', 1),
    ('check_md5 "$GEMMAOVERLAY" "$GEMMAOVERLAY_MD5" "the r431 gemma extension overlay"', 1),
    ("GEMMAOVERLAY=tools/ar/r431_overlays/r431_gemma_probe_det.py", 1),
    ("GEMMAOVERLAY_MD5=" + sb.GEMMA_DET_MD5, 1),
    ("DST431=/root/build/r431", 1),
    ('scp -q "$REPO/$GEMMAOVERLAY" "$RIG:$DST431/r431_gemma_probe_det.py"', 1),
    ("md5sum $DST431/r431_gemma_probe_det.py", 1),
    # ---- THE ADAPTER RE-TELLS (the launch-2 fix round): the ship banner
    # names the r431-patched adapter; the ship's pin row carries the r431
    # bytes (the fill moved it from the r429 source's own line) ----
    ("the r431-patched adapter", 1), ("the r429-patched adapter", 0),
    ("ADAPTER_MD5=" + gs.ADAPTER_MD5_R431, 1),
    ("ADAPTER_MD5=a7b3bbf6ac5d6f5270550bdc09dd444e", 0),
    ("11 files: the r429 overlay $TAGOVERLAY_MD5 + the tag proof $TAGPROOF_MD5"
     " + the patched adapter $ADAPTER_MD5 + the r431 gemma extension overlay"
     " $GEMMAOVERLAY_MD5", 1),
    ("poll ${LEGDIR}/leg.log for R431_LMC_VERDICT", 1),
    ("mkdir -p $DST $DST427 $DST428 $DST429 $DST431 $LEGDIR", 1),
    ("LEGDIR=" + gs.LEGDIR_BASE, 1),
    ("LEGDIR=/root/build/p77_r430_lmc", 0),
    ("SERVE_MD5=" + sb.SERVE_MD5_GEMMA + "   # the rig-side r431 build pin", 1),
    ("SERVE_BAK_MD5=" + sb.SERVE_BAK_MD5_GEMMA + "  # the rig-side r429 backup (.r429bak)", 1),
    ("serve_arc_b70.sh.r429bak", 1),
    (".r386bak", 0),
    # the serve-delta citation re-measured (the r431 delta owns the
    # passthrough prose; the r429 delta keeps its two carried cites)
    ("tools/ar/r429_serve_delta.sh", 2), ("tools/ar/r431_serve_delta.sh", 5),
    # the twelve-vehicle count rows (the gemma overlay is the twelfth)
    ("check_md5 \"", 11), ("R431_SHIP_MD5_MISMATCH", 11),
    ("R430_", 0),
)

# the prior-leg ancestry mentions are REPORTED (r430 is this leg's own
# provenance cite -- the header names its source runner; the rest are
# the carried chain's own narrative riding deliberately)
STALE_RE = mr30.STALE_RE
OLD_RE = re.compile(r"(?m)^.*(?:\br423\b|\br424\b|\br426\b|\br427\b|\br428\b|\br429\b|\br430\b).*$")


def judge(out, report):
    runner, ship = out["runner"], out["ship"]
    for label, body, pairs in (("runner", runner, RUNNER_CENSUS), ("ship", ship, SHIP_CENSUS)):
        for needle, expect in pairs:
            got = body.count(needle)
            report.append(f"    {needle[:48]!r:<52} got={got} expect={expect}")
            if got != expect:
                prev._fail(f"the {label} census", f"{needle!r} got={got} expect={expect}")
        for i, ln in enumerate(STALE_RE.findall(body), 1):
            report.append(f"    {label} stale {i}: {ln.strip()[:100]}")
        for i, ln in enumerate(OLD_RE.findall(body), 1):
            report.append(f"    {label} old {i}: {ln.strip()[:100]}")
    # THE VERBATIM-EMBED LAW: the oracle v2 (id-free) + the mx census
    # reader (id-free) + the r431's own region blocks (authored R431_) +
    # the carried kvtag census function + its gate blocks (under the
    # maker's own id swap) ride the runner BYTE-EXACT
    embedded = (
        ("the oracle v2", out["oracle_v2"]),
        ("the mx census reader", sb29.MX + "\nPYEOF\n"),
        ("the six-engine census", sb.SIXENG_CENSUS),
        ("the r421 gemma gates", sb.R421_GATES_GEMMA),
        ("the FM fidelity gates", sb.FM_GATES_GEMMA),
        ("the MX gemma gates", sb.MX_GATES_GEMMA),
        ("the CAP ladder gate", sb.CAPS_GATE_GEMMA),
        ("the boot-inv per-page census", sb.BOOTINV_PERPOOL),
        ("the MTP vacuity gate", sb.MTPVACUITY),
        ("the chunk read census", sb.CHUNK_READ_GEMMA),
        ("the chunk gate", sb.CHUNK_GATE_GEMMA),
        ("the chunk load term", sb.CHUNK_LOAD_GEMMA),
        ("the post-battery LOADFAM block", sb.LOADFAM_GEMMA),
        ("the kvtag census function", KV_FUNC31),
        ("the kvtag gate block", KV_MAIN31),
        ("the kvtag boot gate", KV_BOOT31),
    )
    for what, blk in embedded:
        got = runner.count(blk)
        report.append(f"    [embedded] {what:<26} got={got} expect=1")
        if got != 1:
            prev._fail("the verbatim-embed law", f"{what} embedded {got}x (want exactly 1)")
    # THE PROOF COMMAND LINES (carried verbatim from the r430 judge: the
    # four preflight blocks ride the swap untouched -- their python lines
    # INSIDE the -c command strings keep their operand forms)
    laws = (
        ("/tmp/x.py ", 4, '--overlay /tmp/ov.py --overlay-md5 \'"$OVERLAY_DET_MD5"\' --r416 /tmp/r416.py'
                       ' --r416-md5 \'"$R416_DET_MD5" \\'),
        ("/tmp/rt.py ", 2, '--overlay /tmp/ov.py --overlay-md5 \'"$OVERLAY_DET_MD5" \\'),
        ("/tmp/mx.py ", 8, '--overlay /tmp/ov.py --overlay-md5 \'"$VEHICLE_DET_MD5"\' --r424 /tmp/r424.py'
                       ' --r424-md5 \'"$R424_DET_MD5"\' --adapter /tmp/adapter.py --adapter-md5'
                       ' \'"$ADAPTER_PATCH_MD5"\' --runner /tmp/runner.sh --runner-md5 \'"$RSMD" \\'),
        ("/tmp/tag.py ", 8, '--overlay /tmp/ov.py --overlay-md5 \'"$OVERLAY_DET_MD5"\' --vehicle /tmp/veh.py'
                        ' --vehicle-md5 \'"$VEHICLE_DET_MD5"\' --adapter /tmp/adapter.py --adapter-md5'
                        ' \'"$ADAPTER_PATCH_MD5"\' --runner /tmp/runner.sh --runner-md5 \'"$RSMD" \\'),
    )
    for token, quotes_want, tail in laws:
        cmd = [ln for ln in runner.split("\n") if "/opt/venv/bin/python " + token in ln]
        if len(cmd) != 1:
            prev._fail("the proof command lines", f"{len(cmd)} lines carry {token!r} (want 1)")
            continue
        quotes = cmd[0].count("'")
        ok = cmd[0].startswith("  'SP=") and cmd[0].endswith(tail) and quotes == quotes_want
        report.append(f"    [cmd] {token!r} quotes={quotes} (want {quotes_want}) tail={cmd[0][-48:]!r}")
        if not ok:
            prev._fail("the proof command lines",
                       f"{token!r} quotes={quotes} head={cmd[0][:12]!r} tail={cmd[0][-90:]!r}")
    raws = list(prev.RAW) + list(out["raw_extra"]) + list(getattr(sb, "RAW_NEW", ()))
    strays = base.plus_law(runner, out["carried"], [(None, b) for b in raws])
    if strays:
        prev._fail("the plus law", f"{len(strays)} stray indented + lines: {strays[:3]}")
    for name, t in (("runner", runner), ("ship", ship)):
        if "@@" in t:
            prev._fail("the fill", f"an unresolved @@PLACEHOLDER@@ survived in {name}")
        if "\r" in t:
            prev._fail("the byte law", f"a CR byte in {name}")


def main():
    measure = "--measure" in sys.argv[1:]
    prev.LENIENT = measure
    out = gs.derive()
    report = list(out["report"])
    judge(out, report)
    if prev.PROBLEMS:
        report.append(f"PROBLEMS ({len(prev.PROBLEMS)}):")
        report += ["  " + p for p in prev.PROBLEMS]
    if measure:
        print("\n".join(report))
        print("R431_MEASURE_DONE problems=" + str(len(prev.PROBLEMS)))
        return 0
    if prev.PROBLEMS:
        print("\n".join(report))
        raise SystemExit(f"{base.FAIL}: {len(prev.PROBLEMS)} anchor problems (the report above)")
    runner, ship = out["runner"], out["ship"]
    tools = [("r431_gemma_lmc_p74t.sh", runner), ("r431_ship_gemma_lmc.sh", ship)]
    base._parse_gate(tools)
    diff_dir = ROOT / gs.DIFF_DIR_REL
    diff_dir.mkdir(parents=True, exist_ok=True)
    src = (ROOT / gs.SRC_REL).read_text(encoding="utf-8")
    ssrc = (ROOT / gs.SHIP_SRC_REL).read_text(encoding="utf-8")
    (ROOT / gs.OUT_REL).write_bytes(runner.encode("utf-8"))
    (ROOT / gs.SHIP_OUT_REL).write_bytes(ship.encode("utf-8"))
    (ROOT / gs.DIFF_RUNNER_REL).write_bytes(
        base.udiff(src, runner, "a/" + gs.SRC_REL, "b/" + gs.OUT_REL).encode("utf-8"))
    (ROOT / gs.DIFF_SHIP_REL).write_bytes(
        base.udiff(ssrc, ship, "a/" + gs.SHIP_SRC_REL, "b/" + gs.SHIP_OUT_REL).encode("utf-8"))
    print("\n".join(report))
    print("R431_EMIT_OK md5 runner=" + out["md5"]
          + " ship=" + hashlib.md5(ship.encode("utf-8")).hexdigest())
    print(base.OK + " (the gemma-lmc runner + the ship tool + both derivation diffs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
