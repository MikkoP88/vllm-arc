#!/usr/bin/env python3
"""r429_gen_text.py -- the narrative constants of THE KVTAG LADDER (r429):
the runner's header + banner + NEXT lines, the pin blocks [the serve
chain, the r429 vehicles], the serve gates, the offline-proof preflight
texts, the cell-C bind + arm + the stale-container law, the verdict term,
the ship's header texts, and the serve-delta wrapper.

THE AUTHORING LAW (the r425-r428 lineage): every carried narrative is
DERIVED from the r428 constants by counted edits (base.replace_once dies
on a needle that is not unique); every new text is authored here, in ONE
place, and the maker fills every @@PIN@@ from bytes on disk -- a typed
md5 never reaches a vehicle (the r429 authoring caught its own ea5b/ea0b
transcription against the real bytes before any rig contact).

The serve chain is the leg's own discovery: the rig's serve build composes
the serve process env from EXPLICIT ${VAR:+...} passthrough lines and the
rig-host env never crosses a docker exec -- the arm knob
VLLM_ARC_R429_LADDER had no passthrough, so the registry would have sat
unarmed through a whole boot. The r386 precedent closes it: a serve-script
delta (tools/ar/r429_serve_delta.py, applied by the emitted wrapper
tools/ar/r429_serve_delta.sh) adds the two default-identical passthroughs;
the build lineage r372 -> r383 -> r386 -> r429 is REPRODUCED from tracked
bytes by the splice module, each stage cross-read against the next tool's
own CURRENT_MD5 pin.
"""

import r425_make_runner as prev
import r428_gen_text as gt28

base = prev.base
J = prev.J


def _ids(text):
    """The r428 -> r429 gate-id swap for a carried narrative."""
    return text.replace("R428_", "R429_")


# ---------------------------------------------------------------- the head
HEAD_A = """# r429_kvtag_ladder_p74t.sh -- THE r429 KVTAG LADDER ON p74t (cell C +
# the battery v2 + THE MX CENSUS v2 + THE KVTAG CENSUS), ONE verdict.
# DERIVED, NEVER HAND-EDITED: the output of tools/ar/r429_make_runner.py
# over the tracked r428 runner (md5 @@SRC_MD5@@) -- the derivation diff
# ships at tools/ar/r429_overlays/DERIVATION-r429_kvtag_ladder_p74t.sh.diff
#
# CELL C -- the r428 cell-C leg carried VERBATIM (the r423 gates + the FM
# census + the fix-round reader laws + the warm trigger + the chunk-plan
# gate + the battery v2 + THE MX CENSUS v2) with THE r429 DELIVERABLE --
# the engine KV-dtype identity tag, LIVE:
#   THE DEFECT CLASS (upstream LMCache 8452df01 / #6701: "The server
#   cannot derive it from a registration, so each integration reports the
#   dtype it actually writes through the request tags"): with a shared or
#   persistent store a lane reads another lane's objects as its own --
#   mxfp4 slots read as fp8 rows, a bf16 idx row read as fp8 -- SILENTLY,
#   because every transfer is byte-true, every hash matches, and nothing
#   in a request's lmcache.* tags names the engine. THE FIX: every key
#   this engine builds carries lmcache.tag.kv_dtype=<signature> (the
#   stored-byte identity: the launch config + the walk of the same worker
#   KVCacheConfig, composed in BOTH roles from the same sources -- the
#   scheduler's lookup keys and the worker's store keys one string by
#   construction; the mamba tier unified to ONE key space at its five
#   seats; the engine value WINS over a caller tag; a compose failure
#   DEGRADES to the pre-r429 key space with one WARNING, never kills a
#   boot -- and the leg's R429_TAG_BOOT gate reads the missing tag as RED).
#   THE EVIDENCE CHAIN (every term a capture point over the WHOLE serve
#   log + its window slices -- the windows are the log's own slices, the
#   double-read is the accounting law): [kvkey] every key through every
#   seat tagged / untagged / lost (lost = the tag the configs carried
#   that the made key DROPPED); [kvop] the engine ops through their seats
#   (kn == kt + ku on every line); [kvhit] the scheduler's promised depth
#   answered; [cap1-4] THE CAP LADDER (the armed pass-1 stores' gather +
#   digest, the gets' readback judged against the armed registry, the
#   loads' pool readback, the mamba seed writes -- rt=1 = the stored
#   digest == the retrieved bytes, THE BYTE ROUND TRIP the whole ladder
#   exists to catch); [kvwrap] / [kvseedwrap] the overlay's own boot
#   seats; [kvtag] the patched adapter's boot line per role; [kvtag-true]
#   the registry inventory per worker (the metadata row == the pool row
#   [the r248 triage law], the lane's dtype claim held).
#   THE VEHICLES: the r429 probe overlay (DERIVED by tools/ar/
#   r429_kvtag_block.py from the committed r427 vehicle -- its bytes
#   BYTE-IDENTICAL + ONE blank line + the appended r429 block; INERT
#   unless VLLM_ARC_R429_LADDER=1) via the ARC_PD_LMCDIAG_DET bind + the
#   r429-patched adapter (vllm_gaudi/xpu/patches/lmcint/
#   vllm_v1_adapter.py: the r421 kit adapter + the tag funnel) via the
#   ARC_PD_LMCDIAG_AD bind -- container-layer binds, the image bytes
#   never touched.
#   THE ARM CHANNEL (caught BEFORE the runner was authored -- the no-op
#   class): the rig's serve build composes the serve process env from
#   EXPLICIT ${VAR:+...} passthrough lines and the rig-host env never
#   crosses a docker exec; VLLM_ARC_R429_LADDER had NO passthrough -- the
#   registry would have sat unarmed through a whole boot + a W14 outage.
#   The r386 precedent: a serve-script delta (tools/ar/r429_serve_delta.py
#   -- two default-identical passthroughs, the ${VAR:+} set -u-safe form,
#   proven executably under the target's own posture over the whole knob
#   matrix, the r386 build backed up at .r386bak; the build lineage r372
#   -> r383 -> r386 -> r429 REPRODUCED from tracked bytes by the
#   generator, every stage md5 cross-read against the next tool's own
#   pin). The runner verifies the serve build by md5 + BOTH passthrough
#   FORMs before anything boots; the wrapper tools/ar/r429_serve_delta.sh
#   applies it (one-shot, idempotent, rollback-armed) BEFORE the ship.
#   Downstream of the serve script the channel is the image's own:
#   ray_env.get_env_vars_to_copy copies every VLLM_-prefixed name into the
#   EngineCore; the spawned workers inherit.
#   THE STALE-CONTAINER LAW: the serve build's freshness check keys on
#   the image id + the model mount + the skin / PLE labels ONLY -- the
#   detector + adapter binds are creation-time. A stopped arc-p74t left
#   by a killed leg would be REUSED with its old binds and the adapter
#   seat silently absent; the runner removes the container before the
#   cell-C serve so this boot always CREATES it with this leg's binds.
#   FOUR offline CPU proofs gate the vehicles BEFORE the boot (each a
#   docker run --rm --network none transient, NO engine boot, NO GPU; a
#   FAIL = REFUSAL): the r420 vehicle proof + the r424 rt registry proof
#   over the r429 overlay (its unarmed r429 block inert), the r428 mx
#   registry proof over the r427 VEHICLE + the r429-PATCHED adapter (the
#   live bind's own bytes -- the leg runs no other adapter) + THIS
#   runner (arm T: the prefix coupling), and the r429 tagproof over the
#   r429 overlay + the r427 vehicle + the patched adapter + THIS runner
#   (the adapter funnel extracted verbatim, the identity-isolation A/B on
#   a REAL LMCacheEngine, the lookup server, the CAP ladder on marked
#   stub seats, the line-form census, arm T: THIS runner's kvtag census
#   seat read back through the image's own prefix law).
# W14 is restored CLEAN at close-out (the EXIT trap; never left on an
# arc image).
#
# THE RECIPE (THREE steps -- the serve delta FIRST: without it the arm
# never crosses docker exec):
#   ARC_RIG=<user>@<rig-host> tools/ar/r429_serve_delta.sh
#   ARC_RIG=<user>@<rig-host> tools/ar/r429_ship_kvtag.sh
#   ssh <user>@<rig-host> '@@LAUNCH@@' < /dev/null
#
"""
HEAD_B = """#   (poll /root/build/p77_r429_kvtag_ladder/leg.log for R429_KVTAG_VERDICT)
#
"""

# ------------------------------------------------------- the banner + NEXT
BEGIN = base.replace_once(
    base.replace_once(
        _ids(gt28.BEGIN),
        "ARC_PD_LMCDIAG_DET(the-r420-probe+the-r424-round-trip-registry"
        " +the-r427-idx-mamba-registry:instance-attr-wrap)",
        "ARC_PD_LMCDIAG_DET(the-r420-probe+the-r424-round-trip-registry"
        " +the-r427-idx-mamba-registry+the-r429-kvtag-registry:instance-attr-wrap)"
        "+ARC_PD_LMCDIAG_AD(the-r429-patched-adapter) +VLLM_ARC_R429_LADDER=1",
        "the banner detector term"),
    "(THE r428 GENERATOR FIX ROUND ON p74t: CELL C = the r427 cell-C leg carried VERBATIM [the r423 gates"
    " + the FM census + the fix-round reader laws + the warm trigger + the chunk-plan gate + the battery v2"
    " + THE MX REGISTRY] + the r428 fixes [THE PREFIX LAW: the census strips the vllm log prefix once per"
    " line, every tagged registry line accounted, the ninth gate MXFORM; MXPOS idx-scoped + the mamba"
    " seat's start geometry RECORDED; the crossing-step class named (cross=SKIP / LAND, both EXACT)] --"
    " cell F retired, GREEN in the r426 bank; ONE verdict; THREE offline proof preflights gate the vehicles"
    " BEFORE the boot [the mx proof mounts THIS runner: its own lines through the image's OWN log prefixer,"
    " read back by the extracted census])",
    "(THE r429 KVTAG LADDER ON p74t: CELL C = the r428 cell-C leg carried VERBATIM [the r423 gates + the FM"
    " census + the fix-round reader laws + the warm trigger + the chunk-plan gate + the battery v2 + THE MX"
    " CENSUS v2] + THE r429 DELIVERABLE [the engine KV-dtype identity tag: every key tagged, the mamba tier"
    " one key space, the CAP ladder rt=1, the role-symmetric signature in both roles] -- cell F retired,"
    " GREEN in the r426 bank; ONE verdict; FOUR offline proof preflights gate the vehicles BEFORE the boot"
    " [the mx + tag proofs mount THIS runner: their own lines through the image's OWN log prefixer, read"
    " back by the extracted censuses])",
    "the banner narrative")

NEXT_GREEN = base.replace_once(
    base.replace_once(
        base.replace_once(
            _ids(gt28.NEXT_GREEN),
            "+ the mx census: the 42 window files + mx_census.txt + the mx_boot / mx_gate lines + the prefix"
            " census + the mx_stray lines] + the docs re-tells with the span law + the freeze chain)",
            "+ the mx census: the 42 window files + mx_census.txt + the mx_boot / mx_gate lines + the prefix"
            " census + the mx_stray lines + THE KVTAG CENSUS: kvtag_census.txt + the kvtag_gate / kvtag_boot"
            " lines + the kvtag_stray lines + the tagproof preflight] + the docs re-tells with the span law"
            " + the freeze chain)",
            "the GREEN recount list"),
        "-- THE LEG'S DELIVERABLES: THE GENERATOR FIX ROUND PROVEN LIVE [THE PREFIX LAW: every tagged registry"
        " line READ, stray=0, the eight carried gates over the TRUE census; MXPOS idx-scoped + the mamba"
        " seat's start geometry RECORDED; the P1WINDOW EXACT with the crossing class named (cross=SKIP or"
        " LAND)] + the battery v2's carried verdict",
        "-- THE LEG'S DELIVERABLES: THE KVTAG LADDER GREEN LIVE [every key through every seat tagged,"
        " untagged=0 lost=0; the mamba tier ONE key space (the MXPOSMAM record's named successor term); the"
        " CAP ladder rt=1 -- THE BYTE ROUND TRIP EXACT; the role-symmetric signature in both roles] + the"
        " r428 generator-fix round's carried verdicts [THE PREFIX LAW: every tagged registry line READ,"
        " stray=0; MXPOS idx-scoped; the crossing class named (cross=SKIP or LAND)] + the battery v2's"
        " carried verdict",
        "the GREEN deliverables"),
    "+ cell C's carried verdicts [the round-trip + lineage + the MTP discriminator + the r421 gates + the FM"
    " census] -- then r429 the dtype-identity tag + the ladder + the mamba key-lineage registry -> the"
    " frozen-snapshot compare -> the EXTHR window-accounting capture point + the MIX1 CPU-LRU class (armed:"
    " mix1_probe.json) -> the per-lane LMC matrix (fp8 / mxfp8 / mxfp4 / mxk8v4) -> the dense qwen3.8"
    " churn-cell load proof -> the NEW gemma LMC leg -> the multimodal + compile-lane rungs -> P7.8",
    "+ cell C's carried verdicts [the round-trip + lineage + the MTP discriminator + the r421 gates + the FM"
    " census] -- then r430 the qwen4 per-lane LMC matrix (fp8 / mxfp8 / mxfp4 / mxk8v4) -> r431 the NEW"
    " gemma LMC leg -> r432 the qwen3.8 MX-lane ladder re-proof -> the frozen-snapshot compare -> the EXTHR"
    " window-accounting capture point + the MIX1 CPU-LRU class (armed: mix1_probe.json) -> the dense qwen3.8"
    " churn-cell load proof -> the multimodal + compile-lane rungs -> P7.8",
    "the GREEN ladder tail")

NEXT_RED = base.replace_once(
    base.replace_once(
        base.replace_once(
            base.replace_once(
                base.replace_once(
                    _ids(gt28.NEXT_RED),
                    "-- $D/mxproof.txt [the mx registry's preflight proof incl. arm T: the prefix coupling]"
                    " + $D/rtproof.txt",
                    "-- $D/tagproof.txt [THE KVTAG LADDER's preflight proof incl. arm T: THIS runner's census"
                    " seat through the image's own prefix law] + $D/mxproof.txt [the mx registry's preflight"
                    " proof incl. arm T: the prefix coupling] + $D/rtproof.txt",
                    "the RED proof list"),
                "+ the mx_census / mx_stray / mx_boot / mx_gate lines + the R429_C_MX* lines + R429_MX_END"
                " + r428_hypotheses]",
                "+ the mx_census / mx_stray / mx_boot / mx_gate lines + the R429_C_MX* lines + R429_MX_END"
                " + the kvtag_census / kvtag_stray / kvtag_boot / kvtag_gate lines + the R429_TAG_* lines"
                " + R429_TAG_END + r429_hypotheses]",
                "the RED markers glossary"),
            "+ $D/mx_census.txt + $D/churn_pass1.out",
            "+ $D/mx_census.txt + $D/kvtag_census.txt + $D/churn_pass1.out",
            "the RED corpora list"),
        "an MXPROOF / RTPROOF / PROBEPROOF REFUSAL = the shipped bytes (fix + re-ship, no boot happened);",
        "a TAGPROOF / MXPROOF / RTPROOF / PROBEPROOF REFUSAL = the shipped bytes (fix + re-ship, no boot"
        " happened); an R429_SERVESCRIPT_REFUSED = the serve build [the r429 chain's md5 or a passthrough"
        " FORM -- run tools/ar/r429_serve_delta.sh, re-ship];",
        "the RED refusal classes"),
    "the R429_C_MX* FAILs = the mx census's own decomposition [",
    "the R429_TAG_* FAILs = the kvtag census's own decomposition [FORM = stray>0: a tagged kvtag registry"
    " line no known form parsed -- the census PARTIALLY BLIND, read the kvtag_stray lines; WRAP = the"
    " overlay's boot seats absent or degraded [the arm env VLLM_ARC_R429_LADDER=1 or the"
    " ARC_PD_LMCDIAG_DET bind]; ADAPTER = the funnel's boot lines absent or degraded [the"
    " ARC_PD_LMCDIAG_AD bind, a role's line missing, a compose_error or the VLLM_ARC_LMC_KVTAG=0 switch];"
    " TRUE = the [kvtag-true] inventory absent or a row off [rows_bad = a metadata row != its pool row;"
    " dt_bad = an engine's kv_dtype is not the lane's claim]; KEYS = untagged>0 [a key-making path OUTSIDE"
    " the funnel -- the pre-r429 counterfactual class, LIVE] or lost>0 [a tag the configs carried that the"
    " made key DROPPED] or keyfail>0 [the key seat raised]; OPS = an op_bad>0 kn==kt+ku conservation break,"
    " an op seat raised, or no lookup answered; HITS = the [kvhit] seat absent or raised; CAPS = a capture"
    " seat never fired [cap1/cap2 need the armed pass-1 window: the /root/rt_p1.on flag; cap3 the gets;"
    " cap4 the loads], judged=0 [no get of an armed-stored object], or rt!=1 [THE BYTE ROUND TRIP BROKEN"
    " -- the corruption the whole ladder exists to catch]]; R429_TAG_BOOT: FAIL = the boot log carries"
    " neither the [kvwrap] seat nor the [kvtag] role line [the arm env, either bind -- read $D/bootC.txt];"
    " the R429_C_MX* FAILs = the mx census's own decomposition [",
    "the RED kvtag glossary")

# ------------------------------------------------------------ the pins
D_OLD = "D=$R/p77_r428_genfix_mxrt\n"
D_NEW = "D=$R/p77_r429_kvtag_ladder\n"

SERVE_PINS_OLD = (
    "SERVE_MD5=c02fa7a2ea0b999eb6c74b3316e53ecc   # the rig's r386 build\n"
    "                      # (the r372 repo form + the r383 rig-side delta +\n"
    "                      # the default-identical IEXP_W13B passthrough) --\n"
    "                      # VERIFIED IN PLACE, never re-shipped\n"
    "SERVE_BAK_MD5=3039353f870d7912c489d1ee00357833  # the r383 backup\n"
    "PASS_FORM='${IEXP_W13B:+export IEXP_W13B=${IEXP_W13B};}'\n"
)
SERVE_PINS_NEW = (
    "SERVE_MD5=@@SERVE_MD5@@   # the rig's r429 build (the r386 build + the\n"
    "                      # two default-identical r429 passthroughs\n"
    "                      # [VLLM_ARC_R429_LADDER + VLLM_ARC_LMC_KVTAG;\n"
    "                      # tools/ar/r429_serve_delta.py] -- the build\n"
    "                      # lineage r372 -> r383 -> r386 -> r429 REPRODUCED\n"
    "                      # from tracked bytes by the generator) -- VERIFIED\n"
    "                      # IN PLACE, never re-shipped\n"
    "SERVE_BAK_MD5=@@SERVE_BAK_MD5@@  # the r386 backup (.r386bak)\n"
    "PASS_FORM='${IEXP_W13B:+export IEXP_W13B=${IEXP_W13B};}'\n"
    "PASS_FORM_KV='${VLLM_ARC_R429_LADDER:+export VLLM_ARC_R429_LADDER=${VLLM_ARC_R429_LADDER};}'\n"
    "PASS_FORM_KT='${VLLM_ARC_LMC_KVTAG:+export VLLM_ARC_LMC_KVTAG=${VLLM_ARC_LMC_KVTAG};}'\n"
)

PINS_OVERLAY_OLD = (
    "OVERLAY_DET=$R/r427/r427_mxrt_probe_det.py  # the cell-C FM2/FM3\n"
    "                        # probe overlay + THE r424 ROUND-TRIP\n"
    "                        # REGISTRY + THE r427 IDX/MAMBA REGISTRY\n"
    "                        # (DERIVED by tools/ar/\n"
    "                        # r427_mxrt_block.py from the committed\n"
    "                        # r424 vehicle, md5-gated: its committed\n"
    "                        # bytes + ONE blank line + the appended\n"
    "                        # registry block; the P0c prefix law\n"
    "                        # asserted by the maker; container-layer\n"
    "                        # bind, the image bytes never touched)\n"
    "OVERLAY_DET_MD5=52cef638be7e194a0e3baacf780c246f\n"
)
PINS_OVERLAY_NEW = (
    "OVERLAY_DET=$R/r429/r429_kvtag_probe_det.py  # the cell-C FM2/FM3\n"
    "                        # probe overlay + THE r424 ROUND-TRIP\n"
    "                        # REGISTRY + THE r427 IDX/MAMBA REGISTRY + THE\n"
    "                        # r429 KVTAG REGISTRY (DERIVED by tools/ar/\n"
    "                        # r429_kvtag_block.py from the committed r427\n"
    "                        # vehicle, md5-gated: its committed bytes +\n"
    "                        # ONE blank line + the appended r429 block;\n"
    "                        # INERT unless VLLM_ARC_R429_LADDER=1;\n"
    "                        # container-layer bind, the image bytes never\n"
    "                        # touched)\n"
    "OVERLAY_DET_MD5=@@OVERLAY_DET_MD5@@\n"
    "VEHICLE_DET=$R/r427/r427_mxrt_probe_det.py  # the r429 overlay's\n"
    "                        # DERIVATION SOURCE, shipped beside it: the mx\n"
    "                        # proof reads it (its P0c prefix law is the\n"
    "                        # r424 bytes + the r427 block, never the r429\n"
    "                        # overlay) + the tag proof mounts it for the\n"
    "                        # overlay's own derivation law\n"
    "VEHICLE_DET_MD5=@@VEHICLE_DET_MD5@@\n"
    "TAGPROOF=$R/r429/r429_tagproof.py  # THE KVTAG LADDER's offline CPU\n"
    "                        # proof (the same transient recipe -- NO\n"
    "                        # engine boot, NO GPU; the patched adapter's\n"
    "                        # funnel extracted verbatim from its source,\n"
    "                        # the identity-isolation A/B on a REAL\n"
    "                        # LMCacheEngine, the lookup server, the CAP\n"
    "                        # ladder on marked stub seats, the line-form\n"
    "                        # census; it ALSO mounts THIS runner -- its\n"
    "                        # kvtag census seat extracted, its own\n"
    "                        # registry lines printed through the IMAGE'S\n"
    "                        # OWN log prefixer, read back by that census)\n"
    "TAGPROOF_MD5=@@TAGPROOF_MD5@@\n"
    "ADAPTER_PATCH=$R/r429/vllm_v1_adapter.py  # THE r429-PATCHED ADAPTER\n"
    "                        # (the committed vllm_gaudi/xpu/patches/\n"
    "                        # lmcint/vllm_v1_adapter.py: the r421 kit\n"
    "                        # adapter + the engine KV-dtype identity tag\n"
    "                        # funnel); bound over the installed adapter\n"
    "                        # path by the serve script's ARC_PD_LMCDIAG_AD\n"
    "                        # knob -- the image bytes never touched, the\n"
    "                        # image's own installed adapter stays the\n"
    "                        # r421 kit bytes ($KIT_MD5)\n"
    "ADAPTER_PATCH_MD5=@@ADAPTER_PATCH_MD5@@\n"
)

MXPROOF_PIN_OLD = "# installed kit adapter's two connector\n"
MXPROOF_PIN_NEW = "# r429-patched adapter's two connector\n"

RUNNER_SH_PREFIX = "RUNNER_SH=/root/build/r428_genfix_mxrt_p74t.sh "
RUNNER_SH = "RUNNER_SH=/root/build/r429_kvtag_ladder_p74t.sh  # the LAUNCH path: the ship"
RUNNER_SH_NOTE_OLD = (
    "                                # the mx proof's arm T reads the census\n"
    "                                # seat from THESE bytes\n")
RUNNER_SH_NOTE_NEW = (
    "                                # the mx + tag proofs' arm T read the\n"
    "                                # census seats from THESE bytes\n")

# --------------------------------------------------------- the serve gate
SERVE_HEAD_OLD = (
    "# ---- the serve build: the rig's r386 build (ZERO serve delta this leg;\n"
    "# the r388 precedent -- verified in place, never re-shipped) ----\n")
SERVE_HEAD_NEW = (
    "# ---- the serve build: the rig's r429 build (the r386 build + the two\n"
    "# default-identical r429 passthroughs -- tools/ar/r429_serve_delta.sh\n"
    "# applied it BEFORE the ship; verified in place, never re-shipped) ----\n")
SERVE_REFUSE_OLD = (
    "-- the r386 build is the leg's pin; if drifted, restore from .r383bak + re-apply the r383 spec-flag"
    " delta + the r386 passthrough [the banked as-run tools]; NEVER ship")
SERVE_REFUSE_NEW = (
    "-- the r429 build is the leg's pin [the r386 build + the two r429 passthroughs]; if drifted, restore"
    " from .r386bak + re-apply tools/ar/r429_serve_delta.py [tools/ar/r429_serve_delta.sh]; NEVER ship")
PASSN_LINE_OLD = (
    "  || { echo \"R429_SERVESCRIPT_REFUSED (the passthrough FORM count='$PASSN' != 1 -- the pinned md5"
    " without the passthrough bytes is impossible; the script drifted)\"; exit 1; }\n")
PASSN_KV_GATE = (
    "PASSN_KV=$(grep -Fc \"$PASS_FORM_KV\" $R/serve_arc_b70.sh 2>/dev/null || true)\n"
    "PASSN_KV=$(echo \"${PASSN_KV:-0}\" | head -1)\n"
    "PASSN_KT=$(grep -Fc \"$PASS_FORM_KT\" $R/serve_arc_b70.sh 2>/dev/null || true)\n"
    "PASSN_KT=$(echo \"${PASSN_KT:-0}\" | head -1)\n"
    "[ \"$PASSN_KV\" = \"1\" ] && [ \"$PASSN_KT\" = \"1\" ] \\\n"
    "  || { echo \"R429_SERVESCRIPT_REFUSED (the r429 passthrough FORM counts ladder='$PASSN_KV'"
    " kvtag='$PASSN_KT' != 1/1 -- without the LADDER passthrough line the arm env NEVER crosses docker"
    " exec: the registry would sit UNARMED through a whole boot [the no-op class the r429 authoring"
    " caught]; run tools/ar/r429_serve_delta.sh first)\"; exit 1; }\n")
BAK_OLD = "BAKM=$(md5sum $R/serve_arc_b70.sh.r383bak 2>/dev/null | cut -d' ' -f1)\n"
BAK_NEW = "BAKM=$(md5sum $R/serve_arc_b70.sh.r386bak 2>/dev/null | cut -d' ' -f1)\n"
BAKTXT_OLD = "(the r383 backup md5='$BAKM' != $SERVE_BAK_MD5"
BAKTXT_NEW = "(the r386 backup md5='$BAKM' != $SERVE_BAK_MD5"
SERVE_OK_PREFIX = 'echo "R429_SERVESCRIPT_OK ('
SERVE_OK = (
    "echo \"R429_SERVESCRIPT_OK ($SERVE_MD5 the rig's r429 build [the r386 build + the two"
    " default-identical r429 passthroughs, both FORMs counted == 1] + the r386 backup restorable @"
    " $SERVE_BAK_MD5 -- the build lineage r372 -> r383 -> r386 -> r429 reproduced from tracked bytes by"
    " the generator; the LMC block is the base script's own ARC_LMC-gated model-agnostic path)\"")

# --------------------------------------------------- the overlay preflight
OVERLAY_FAIL_OLD = (
    "ship tools/ar/r427_overlays/r427_mxrt_probe_det.py to $R/r427/ first, md5-verified, in its own ssh"
    " call; the cell-C boot will die loud on the missing bind without it)")
OVERLAY_FAIL_NEW = (
    "ship tools/ar/r429_overlays/r429_kvtag_probe_det.py to $R/r429/ first, md5-verified, in its own ssh"
    " call; the cell-C boot will die loud on the missing bind without it)")
R420_GREP_OLD = 'if grep -q "^R420_PROBEPROOF_OK" "$D/probeproof.txt" 2>/dev/null; then'
R420_GREP_NEW = 'if grep -q "^R420_PROBEPROOF_OK checks=[0-9]* fails=0$" "$D/probeproof.txt" 2>/dev/null; then'
RT_GREP_OLD = 'if grep -q "^R424_RTPROOF_OK" "$D/rtproof.txt" 2>/dev/null; then'
RT_GREP_NEW = 'if grep -q "^R424_RTPROOF_OK checks=[0-9]* fails=0$" "$D/rtproof.txt" 2>/dev/null; then'

# -------------------------------------------------- the mx proof preflight
MX_HEAD_COMMENT_OLD = (
    "# preflight's OWN bytes re-derived by the generator [the r427 overlay +\n"
    "# its r424 derivation source + the installed adapter's md5 mounted beside\n"
    "# it, the script + proof names swapped; r428 mounts THIS RUNNER too --\n")
MX_HEAD_COMMENT_NEW = (
    "# preflight's OWN bytes re-derived by the generator [the r427 VEHICLE +\n"
    "# its r424 derivation source + the r429-PATCHED adapter's bytes mounted\n"
    "# beside it (the live bind's own: the leg runs no other adapter); the\n"
    "# r429 leg mounts THIS RUNNER too --\n")
R4MD_GATE_END = (
    "if [ \"$R4MD\" != \"$R424_DET_MD5\" ]; then\n"
    "  echo \"R429_MXPROOF: REFUSED (the r424 derivation source=$R4MD want=$R424_DET_MD5 -- ship"
    " tools/ar/r424_overlays/r424_rt_probe_det.py to $R/r424/ first, md5-verified; the mx proof mounts it"
    " for the prefix law)\"; exit 1\n"
    "fi\n")
VEHMD_ADMD_GATES = (
    "VEHMD=$(md5sum \"$VEHICLE_DET\" 2>/dev/null | cut -d' ' -f1)\n"
    "if [ \"$VEHMD\" != \"$VEHICLE_DET_MD5\" ]; then\n"
    "  echo \"R429_MXPROOF: REFUSED (the r427 vehicle=$VEHMD want=$VEHICLE_DET_MD5 -- ship"
    " tools/ar/r427_overlays/r427_mxrt_probe_det.py to $R/r427/ first, md5-verified; the mx proof's P0c"
    " prefix law reads THE r427 vehicle, never the r429 overlay)\"; exit 1\n"
    "fi\n"
    "ADMD=$(md5sum \"$ADAPTER_PATCH\" 2>/dev/null | cut -d' ' -f1)\n"
    "if [ \"$ADMD\" != \"$ADAPTER_PATCH_MD5\" ]; then\n"
    "  echo \"R429_MXPROOF: REFUSED (the r429-patched adapter=$ADMD want=$ADAPTER_PATCH_MD5 -- ship"
    " vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py to $R/r429/ first, md5-verified; the seat census"
    " reads the LIVE bind's own bytes)\"; exit 1\n"
    "fi\n")
MX_MOUNT_START = '  -v "$MXPROOF":/tmp/mx.py:ro \\'
MX_MOUNT_END = '  > "$D/mxproof.txt" 2>&1 || true'
MX_OK_OLD = "+ the shipped overlay + its committed r424 source + the installed kit adapter -- the store"
MX_OK_NEW = ("+ the r427 vehicle [the proof's own P0c operand] + its committed r424 source + the r429-patched"
             " adapter [the live bind's own bytes] -- the store")
MX_GREP_OLD = 'if grep -q "^R428_MXPROOF_OK" "$D/mxproof.txt" 2>/dev/null; then'
MX_GREP_NEW = 'if grep -q "^R428_MXPROOF_OK checks=[0-9]* fails=0$" "$D/mxproof.txt" 2>/dev/null; then'


def mx_mount_new(mx_prefix):
    """The r429 mx proof docker block (mounts + the command line): the r427
    VEHICLE as the overlay operand, the PATCHED adapter beside it, THIS
    runner -- the same quoting form as the r428 block (the single-quoted
    command ENDS on the runner-md5 argument, its md5 double-quoted
    outside, the host redirect on the continued line)."""
    return (
        "  -v \"$MXPROOF\":/tmp/mx.py:ro \\\n"
        "  -v \"$VEHICLE_DET\":/tmp/ov.py:ro \\\n"
        "  -v \"$R424_DET\":/tmp/r424.py:ro \\\n"
        "  -v \"$ADAPTER_PATCH\":/tmp/adapter.py:ro \\\n"
        "  -v \"$RUNNER_SH\":/tmp/runner.sh:ro \\\n"
        "  --entrypoint /bin/bash \"$IMG\" -c \\\n"
        "  '" + mx_prefix + "/opt/venv/bin/python /tmp/mx.py --overlay /tmp/ov.py --overlay-md5"
        " '\"$VEHICLE_DET_MD5\"' --r424 /tmp/r424.py --r424-md5 '\"$R424_DET_MD5\"'"
        " --adapter /tmp/adapter.py --adapter-md5 '\"$ADAPTER_PATCH_MD5\"'"
        " --runner /tmp/runner.sh --runner-md5 '\"$RSMD\" \\\n"
        "  > \"$D/mxproof.txt\" 2>&1 || true")


# ----------------------------------------------- the tagproof preflight
TAG_BLOCK_HEAD = (
    "# ---- THE r429 TAGPROOF PREFLIGHT (THE KVTAG LADDER's own offline CPU\n"
    "# proof: the same transient class -- docker run --rm --network none, NO\n"
    "# engine boot, NO GPU; its FAIL is a REFUSAL: no live leg on an\n"
    "# unproven tag funnel. The docker block is the mx proof preflight's\n"
    "# OWN bytes re-derived by the generator [the r429 overlay + the r427\n"
    "# VEHICLE + the r429-PATCHED adapter mounted beside it; r429 mounts\n"
    "# THIS RUNNER too -- the tag proof's arm T extracts THIS leg's kvtag\n"
    "# census seat, prints the proof's OWN registry lines through the\n"
    "# IMAGE'S OWN log prefixer and reads them back by that census] -- the\n"
    "# same quoting form: the single-quoted command ENDS on the runner-md5\n"
    "# argument [a fourth span], the host redirect sits on the continued\n"
    "# line) ----\n")
TAG_BLOCK_GATES = (
    "TAGMD=$(md5sum \"$TAGPROOF\" 2>/dev/null | cut -d' ' -f1)\n"
    "if [ \"$TAGMD\" != \"$TAGPROOF_MD5\" ]; then\n"
    "  echo \"R429_TAGPROOF: REFUSED (tag proof=$TAGMD want=$TAGPROOF_MD5 -- ship"
    " tools/ar/r429_tagproof.py to $R/r429/ first, md5-verified, in its own ssh call)\"; exit 1\n"
    "fi\n"
    "OMD=$(md5sum \"$OVERLAY_DET\" 2>/dev/null | cut -d' ' -f1)\n"
    "if [ \"$OMD\" != \"$OVERLAY_DET_MD5\" ]; then\n"
    "  echo \"R429_TAGPROOF: REFUSED (the r429 overlay=$OMD want=$OVERLAY_DET_MD5 -- ship"
    " tools/ar/r429_overlays/r429_kvtag_probe_det.py to $R/r429/ first, md5-verified; the tag proof"
    " mounts it for the overlay's own derivation law)\"; exit 1\n"
    "fi\n"
    + VEHMD_ADMD_GATES.replace("R429_MXPROOF: REFUSED", "R429_TAGPROOF: REFUSED").replace(
        "the mx proof's P0c prefix law reads THE r427 vehicle, never the r429 overlay",
        "the tag proof mounts it for the overlay's derivation law").replace(
        "the seat census reads the LIVE bind's own bytes",
        "the proof extracts the funnel from THESE bytes")
)
TAG_BLOCK_TAIL_OK = (
    "tail -3 \"$D/tagproof.txt\" 2>/dev/null || true\n"
    "if grep -q \"^R429_TAGPROOF_OK checks=[0-9]* fails=0$\" \"$D/tagproof.txt\" 2>/dev/null; then\n"
    "  echo \"R429_TAGPROOF_OK (THE KVTAG LADDER's offline CPU proof GREEN on this image's own bytes +"
    " the shipped r429 overlay + its committed r427 vehicle + the r429-patched adapter -- the overlay's"
    " own derivation law, the adapter funnel extracted verbatim, the factory contract arm D0, the"
    " identity-isolation A/B D1-D6 on a REAL LMCacheEngine [the same-tag hit, the mxfp8 cross-tag and"
    " the untagged lookup MISS ALWAYS, the pre-tag counterfactual HITS the untagged space -- the"
    " pre-r429 cross-load class live, additive never destructive], the lookup server E1, the CAP ladder"
    " R1-R6 on marked stub seats, KEYMAX exact, the line-form census + the stream law; ARM T = THE"
    " PREFIX COUPLING: THIS runner's kvtag census seat extracted, the proof's OWN registry lines printed"
    " through the image's system_utils._add_prefix and read back by that census; the full run banked at"
    " $D/tagproof.txt)\"\n"
    "else\n"
    "  echo \"R429_TAGPROOF: REFUSED (the tag proof did not reach R429_TAGPROOF_OK -- read"
    " $D/tagproof.txt; NO live leg on an unproven tag funnel: a deterministic FAIL convicts the shipped"
    " bytes [fix + re-ship], a RAM-class death shows as the allocation error [re-run after free -g])\";"
    " exit 1\n"
    "fi\n")
W14_STOP_ANCHOR = "# ---- W14 stop (owns host port 8000; stopped, never killed) ----\n"


def tag_docker_new(mx_prefix):
    return (
        "docker run --rm --network none \\\n"
        "  -v \"$TAGPROOF\":/tmp/tag.py:ro \\\n"
        "  -v \"$OVERLAY_DET\":/tmp/ov.py:ro \\\n"
        "  -v \"$VEHICLE_DET\":/tmp/veh.py:ro \\\n"
        "  -v \"$ADAPTER_PATCH\":/tmp/adapter.py:ro \\\n"
        "  -v \"$RUNNER_SH\":/tmp/runner.sh:ro \\\n"
        "  --entrypoint /bin/bash \"$IMG\" -c \\\n"
        "  '" + mx_prefix + "/opt/venv/bin/python /tmp/tag.py --overlay /tmp/ov.py --overlay-md5"
        " '\"$OVERLAY_DET_MD5\"' --vehicle /tmp/veh.py --vehicle-md5 '\"$VEHICLE_DET_MD5\"'"
        " --adapter /tmp/adapter.py --adapter-md5 '\"$ADAPTER_PATCH_MD5\"'"
        " --runner /tmp/runner.sh --runner-md5 '\"$RSMD\" \\\n"
        "  > \"$D/tagproof.txt\" 2>&1 || true\n")


def tag_block(mx_prefix):
    """The whole r429 tagproof preflight, inserted before the W14 stop."""
    return (
        TAG_BLOCK_HEAD + TAG_BLOCK_GATES
        + tag_docker_new(mx_prefix) + TAG_BLOCK_TAIL_OK + "\n")


# ----------------------------------------------------- the cell-C serve
CELLC_BEGIN_PREFIX = 'echo "R429_CELLC_BEGIN ('
CELLC_BEGIN = (
    "echo \"R429_CELLC_BEGIN (the FM2/FM3 byte-fidelity probe boot + the r424 round-trip registry + the"
    " r427 idx/mamba registry + THE r429 KVTAG REGISTRY: the cell-A posture + ARC_LMC=1 + the probe"
    " overlay via ARC_PD_LMCDIAG_DET + the r429-patched adapter via ARC_PD_LMCDIAG_AD + the arm env"
    " VLLM_ARC_R429_LADDER=1; the image untouched, both binds over the installed paths; a stale $CNAME"
    " removed first [the serve build's freshness law keys on image + model + labels ONLY -- the binds are"
    " creation-time])\"")
SERVE_ENV_ANCHOR = "env ARC_IMAGE=$IMG ARC_NAME=$CNAME \\\n"
STALE_CONTAINER = (
    "# THE STALE-CONTAINER LAW (r429): the serve build's freshness check\n"
    "# keys on the image id + the model mount + the skin / PLE labels\n"
    "# ONLY -- the detector + adapter binds are creation-time. A stopped\n"
    "# $CNAME left by a killed leg would be REUSED with its OLD binds and\n"
    "# the adapter seat silently absent; this leg's boot always CREATES\n"
    "# the container with THIS leg's binds.\n"
    "docker rm -f $CNAME >/dev/null 2>&1 || true\n")
SERVE_ENV_OLD = (
    "    ARC_PD_LMCDIAG_DET=$OVERLAY_DET \\\n"
    "    bash $R/serve_arc_b70.sh > \"$D/bootC.txt\" 2>&1\n")
SERVE_ENV_NEW = (
    "    ARC_PD_LMCDIAG_DET=$OVERLAY_DET \\\n"
    "    ARC_PD_LMCDIAG_AD=$ADAPTER_PATCH \\\n"
    "    VLLM_ARC_R429_LADDER=1 \\\n"
    "    bash $R/serve_arc_b70.sh > \"$D/bootC.txt\" 2>&1\n")

# ------------------------------------------------------ the verdict term
VERDICT_TERM_OLD = "_mx_${MXV:-NA}_idv_${IDV_CLS:-NA}_seat_instance_"
VERDICT_TERM_NEW = "_mx_${MXV:-NA}_kvtag_${KTV:-NA}_idv_${IDV_CLS:-NA}_seat_instance_"

# -------------------------------------------------------------- the ship
SHIP_INTRO = (
    "# r429_ship_kvtag.sh -- ship the r429 KVTAG LADDER leg tool set to the\n"
    "# rig. NO image, NO engine bytes: the p74t image is BUILT and in place\n"
    "# (r422, PR #409); this ship moves only the leg's own instruments:\n")
SHIP_429_BULLETS = (
    "#   - THE r429 probe overlay (tools/ar/r429_overlays/\n"
    "#     r429_kvtag_probe_det.py: DERIVED by tools/ar/r429_kvtag_block.py\n"
    "#     from the committed r427 vehicle -- its bytes BYTE-IDENTICAL + ONE\n"
    "#     blank line + THE KVTAG REGISTRY BLOCK [the engine KV-dtype\n"
    "#     identity tag's capture seats: kvkey / kvop / kvhit / the CAP\n"
    "#     ladder / the seed wrap]; INERT unless VLLM_ARC_R429_LADDER=1 --\n"
    "#     the arm crosses docker exec only through the serve build's own\n"
    "#     passthrough line [tools/ar/r429_serve_delta.sh applied it BEFORE\n"
    "#     this ship]) -- container-layer bind, the image bytes never touched\n"
    "#   - THE r429-PATCHED ADAPTER (vllm_gaudi/xpu/patches/lmcint/\n"
    "#     vllm_v1_adapter.py: the r421 kit adapter + the engine KV-dtype\n"
    "#     identity tag funnel -- every LMCache key seat composes ONE\n"
    "#     role-symmetric signature; the mamba tier one key space); bound\n"
    "#     over the installed adapter by the serve script's\n"
    "#     ARC_PD_LMCDIAG_AD knob -- the image bytes never touched, the\n"
    "#     image's own installed adapter stays the r421 kit bytes\n"
    "#   - THE KVTAG LADDER's offline CPU proof (r429_tagproof.py: the same\n"
    "#     transient recipe, docker run --rm --network none, NO engine boot,\n"
    "#     NO GPU; the adapter funnel extracted verbatim, the identity-\n"
    "#     isolation A/B on a REAL LMCacheEngine, the lookup server, the CAP\n"
    "#     ladder on marked stub seats, the line-form census, ARM T: THE\n"
    "#     PREFIX COUPLING -- the proof mounts THIS LEG'S RUNNER, extracts\n"
    "#     its kvtag census seat, prints its OWN registry lines through the\n"
    "#     image's OWN system_utils._add_prefix and reads them back by that\n"
    "#     census; it prints ITS OWN R429_TAGPROOF_OK marker, which the\n"
    "#     runner greps by that name; a FAIL = REFUSAL, no live leg on an\n"
    "#     unproven tag funnel)\n")
SHIP_VMX_BULLETS = (
    "#   - the r427 probe VEHICLE (tools/ar/r427_overlays/\n"
    "#     r427_mxrt_probe_det.py: DERIVED by tools/ar/r427_mxrt_block.py from\n"
    "#     the committed r424 vehicle -- its bytes BYTE-IDENTICAL + ONE blank\n"
    "#     line + THE IDX/MAMBA ROUND-TRIP REGISTRY BLOCK; the r429 overlay's\n"
    "#     DERIVATION SOURCE, shipped beside it: the mx proof mounts it for\n"
    "#     the prefix law, the tag proof for the overlay's own derivation\n"
    "#     law) -- a read-only mount for the proofs here, never the cell-C\n"
    "#     bind (the r429 overlay is)\n"
    "#   - the mx registry's offline CPU proof (r428_mxproof.py: the r428\n"
    "#     derivation of the r427 proof + ARM T THE PREFIX COUPLING -- the\n"
    "#     same transient recipe, docker run --rm --network none, NO engine\n"
    "#     boot, NO GPU; the proof mounts THIS LEG'S RUNNER, extracts its\n"
    "#     census seat, prints its OWN registry lines through the image's\n"
    "#     OWN system_utils._add_prefix and reads them back by that census\n"
    "#     [plain + colored + bare]; r429 runs it over the r427 VEHICLE +\n"
    "#     the r429-PATCHED adapter -- the live bind's own bytes; it prints\n"
    "#     ITS OWN R428_MXPROOF_OK marker, which the runner greps by that\n"
    "#     name; a FAIL = REFUSAL, no live leg on a registry the census\n"
    "#     cannot read)\n"
    "#   - the r424 probe overlay (tools/ar/r424_overlays/r424_rt_probe_det.py\n"
    "#     -- the r427 vehicle's DERIVATION SOURCE, shipped beside it: the mx\n"
    "#     proof mounts both for the prefix law; the r420 + r424 proofs run\n"
    "#     over the r429 overlay in the runner's own preflight)\n")
SHIP_RUNNER_BULLET = (
    "#   - the derived runner (r429_kvtag_ladder_p74t.sh, the r428 derivation:\n"
    "#     the r428 cell-C leg VERBATIM [the churn cell + the r421 slot-plan\n"
    "#     gates + the FM census + the round-trip census under the fix-round\n"
    "#     reader laws + the warm trigger + the chunk-plan gate + the battery\n"
    "#     v2 (the oracle v2 BYTE-IDENTICAL) + THE MX CENSUS v2] + THE r429\n"
    "#     DELIVERABLE [the engine KV-dtype identity tag: the r429 overlay +\n"
    "#     the patched adapter bound, the arm env through the serve build's\n"
    "#     own passthrough, THE KVTAG CENSUS + its eight gates, the stale-\n"
    "#     container law, FOUR offline proof preflights] -- ONE verdict)\n")
SHIP_DERIVED = base.replace_once(
    base.replace_once(
        gt28.SHIP_DERIVED,
        "tools/ar/r428_make_runner.py (over the tracked r427 ship tool",
        "tools/ar/r429_make_runner.py (over the tracked r428 ship tool",
        "the ship derivation tool id"),
    "tools/ar/r428_overlays/DERIVATION-r428_ship_genfix.sh.diff",
    "tools/ar/r429_overlays/DERIVATION-r429_ship_kvtag.sh.diff",
    "the ship derivation diff id")
REFUSE_START = "# The ship REFUSES unless: the eight files are TRACKED-COMMITTED-CLEAN\n"
REFUSE_END = "#   ARC_RIG=<user>@<rig-host> tools/ar/r428_ship_genfix.sh\n"
REFUSE_EDITS = (
    ("the eight files are TRACKED-COMMITTED-CLEAN",
     "the eleven files are TRACKED-COMMITTED-CLEAN"),
    ("# serve build is byte-verified in place (the r386 build, NEVER\n"
     "# re-shipped). Rig address from the caller's environment (law 8).\n",
     "# serve build is byte-verified in place (the r429 build: the r386\n"
     "# build + the two r429 passthroughs -- tools/ar/r429_serve_delta.sh\n"
     "# applies it BEFORE this ship; NEVER re-shipped). Rig address from the\n"
     "# caller's environment (law 8).\n"
     "#   ARC_RIG=<user>@<rig-host> tools/ar/r429_serve_delta.sh\n"),
    ("tools/ar/r428_ship_genfix.sh\n",
     "tools/ar/r429_ship_kvtag.sh\n"),
)
LAUNCH_START = "# Then the LAUNCH in a SEPARATE ssh call (the ssh-ship-race law; the\n"
LAUNCH_END = "#   EXIT-trap W14 CLEAN restore fires at the runner's close-out)\n"
SHIP_BANNER = (
    "echo \"== r429 kvtag-ladder ship (the r429 overlay [the r420 probe + the r424 round-trip registry +"
    " the r427 idx/mamba registry + THE r429 KVTAG REGISTRY] + the r429-patched adapter + the r427"
    " vehicle + the r416 control + the FOUR offline proofs + the r428 cell-C leg carried + THE BATTERY"
    " v2 + THE MX CENSUS v2 -- cell F retired, GREEN in the r426 bank)\"")
SHIP_FILES_COMMENT_OLD = "# the eight shipped/plumbed files TRACKED-COMMITTED-CLEAN"
SHIP_FILES_COMMENT_NEW = "# the eleven shipped/plumbed files TRACKED-COMMITTED-CLEAN"
SHIP_LOOP_OLD = '"$MXPROOF" "$RUNNER" tools/ar/r428_ship_genfix.sh; do'
SHIP_LOOP_NEW = '"$MXPROOF" "$TAGOVERLAY" "$TAGPROOF" "$ADAPTER" "$RUNNER" tools/ar/r429_ship_kvtag.sh; do'
SHIP_MD5_OK = (
    "echo \"R429_SHIP_MD5_OK (10 files: the r429 overlay $TAGOVERLAY_MD5 + the tag proof $TAGPROOF_MD5 +"
    " the patched adapter $ADAPTER_MD5 + the r427 overlay $MXOVERLAY_MD5 + the mx proof $MXPROOF_MD5 +"
    " the r424 overlay $OVERLAY_MD5 + the r416 control $R416_MD5 + the r420 proof $PROOF_MD5 + the rt"
    " proof $RTPROOF_MD5 + the runner $RUNNER_MD5)\"")
SHIP_PREFLIGHTS_OLD = (
    "the runner runs THREE offline CPU proof preflights itself [the r420 vehicle proof + the rt registry"
    " proof + the r428 mx registry proof incl. arm T: the prefix coupling -- the proof mounts THIS"
    " runner's census seat]")
SHIP_PREFLIGHTS_NEW = (
    "the runner runs FOUR offline CPU proof preflights itself [the r420 vehicle proof + the rt registry"
    " proof + the r428 mx registry proof + the r429 tag proof, the last two incl. arm T: the prefix"
    " coupling -- the proofs mount THIS runner's census seats]")
SHIP_HARDSTOP = _ids(gt28.SHIP_HARDSTOP)

# ------------------------------------------------ the serve-delta wrapper
DELTA_SH = (
    '#!/bin/bash\n'
    '# r429_serve_delta.sh -- apply the r429 serve-script delta on the rig (the\n'
    '# LMCache KV-dtype identity tag\'s two engine-side arm passthroughs) BEFORE\n'
    '# the r429 ship. DERIVED, NEVER HAND-EDITED: the output of\n'
    '# tools/ar/r429_make_runner.py -- it ships tools/ar/r429_serve_delta.py\n'
    '# (md5 @@TOOL_MD5@@) to the rig and runs it there on the HOST python3\n'
    '# (stdlib only). ONE-SHOT (the tool refuses a build that already carries\n'
    '# the knob), IDEMPOTENT (a rig already on the r429 build passes), ROLLBACK-\n'
    '# ARMED (the tool backs the r386 build up at .r386bak before the write\n'
    '# and restores it on any failure; this wrapper restores it if the rig\'s\n'
    '# file is left at neither pin).\n'
    '# THE BUILD LINEAGE (reproduced from tracked bytes by the generator, each\n'
    '# stage md5 cross-read against the next tool\'s own pin): the r372 repo\n'
    '# form (tools/serve_arc_b70.sh) + the r383 delta\n'
    '# (tools/ar/r383_serve_delta.py) -> the r383 build + the r386 delta\n'
    '# (results/2026-12-08-p77-r386-specgraph/r386_serve_delta.py) -> the r386\n'
    '# build (@@SERVE_BAK_MD5@@, the rig\'s file before this delta) + the r429\n'
    '# delta (tools/ar/r429_serve_delta.py) -> THE r429 BUILD (@@SERVE_MD5@@)\n'
    '# -- the r429 runner\'s and ship\'s serve pins. NEVER ship the repo\'s\n'
    '# r372-lineage copy over the rig\'s build (it is verified in place).\n'
    '# REFUSES unless: W14 radiance-test is healthy at identity\n'
    '# qwen3.8-flashnext, NO arc container is live, no r429 runner process is\n'
    '# live, the delta tool is TRACKED-COMMITTED-CLEAN at its pin, and the\n'
    '# rig\'s serve script is EITHER the r386 build (the delta applies) OR\n'
    '# already the r429 build with its .r386bak at the r386 pin (already\n'
    '# applied); a foreign .r386bak refuses.\n'
    '#   ARC_RIG=<user>@<rig-host> tools/ar/r429_serve_delta.sh\n'
    'set -euo pipefail\n'
    'export SSH_ASKPASS=/tmp/askpass.sh SSH_ASKPASS_REQUIRE=force DISPLAY=:0\n'
    'RIG=${ARC_RIG:?set ARC_RIG=<user>@<rig-host> before running}\n'
    'REPO=$(cd "$(dirname "$0")/../.." && pwd)\n'
    'DST=/root/build/r429\n'
    'TOOL=tools/ar/r429_serve_delta.py\n'
    'TOOL_MD5=@@TOOL_MD5@@\n'
    'SERVE_MD5=@@SERVE_MD5@@        # the r429 build (the rig\'s file AFTER the delta)\n'
    'SERVE_BAK_MD5=@@SERVE_BAK_MD5@@  # the r386 build (the rig\'s file BEFORE the delta)\n'
    'SERVE=/root/build/serve_arc_b70.sh\n'
    'BAK=/root/build/serve_arc_b70.sh.r386bak\n'
    '\n'
    'echo "== r429 serve delta (the r386 build + the two r429 passthroughs -> the r429 build $SERVE_MD5)"\n'
    '[ -f "$REPO/$TOOL" ] || { echo "R429_DELTA_SHIP_NO_FILE $TOOL"; exit 1; }\n'
    'git -C "$REPO" ls-files --error-unmatch -- "$TOOL" >/dev/null 2>&1 \\\n'
    '  || { echo "R429_DELTA_SHIP_REFUSED ($TOOL untracked -- commit first)"; exit 1; }\n'
    'git -C "$REPO" diff --quiet HEAD -- "$TOOL" \\\n'
    '  || { echo "R429_DELTA_SHIP_REFUSED ($TOOL differs from HEAD -- commit first)"; exit 1; }\n'
    'LMD=$(md5sum "$REPO/$TOOL" | cut -d" " -f1)\n'
    '[ "$LMD" = "$TOOL_MD5" ] \\\n'
    '  || { echo "R429_DELTA_SHIP_REFUSED (the delta tool md5 $LMD != $TOOL_MD5 -- regenerate this wrapper with the '
    'generator)"; exit 1; }\n'
    'echo "R429_DELTA_LOCAL_MD5_OK $LMD"\n'
    '\n'
    '# ---- the rig-state gates (each its own ssh call, < /dev/null) ----\n'
    'W=$(ssh "$RIG" "docker exec radiance-test curl -s -m 10 http://127.0.0.1:8000/v1/models 2>/dev/null | grep -c '
    'qwen3.8-flashnext" < /dev/null || true)\n'
    '[ "${W:-0}" -ge 1 ] \\\n'
    '  || { echo "R429_DELTA_SHIP_REFUSED (W14 radiance-test not serving qwen3.8-flashnext -- restore per the CLEAN '
    'recipe BEFORE this delta)"; exit 1; }\n'
    'echo "R429_DELTA_W14_OK (identity qwen3.8-flashnext)"\n'
    'N=$(ssh "$RIG" "docker ps --format \'{{.Names}}\' | grep -c \'^arc-\'" < /dev/null || true)\n'
    '[ "${N:-0}" = "0" ] \\\n'
    '  || { echo "R429_DELTA_SHIP_REFUSED ($N arc container(s) live -- never touch the serve build under a live leg)"; '
    'exit 1; }\n'
    'N=$(ssh "$RIG" "pgrep -fc \'[r]429_kvtag_ladder_p74t.sh\'" < /dev/null || true)\n'
    '[ "${N:-0}" = "0" ] \\\n'
    '  || { echo "R429_DELTA_SHIP_REFUSED (an r429 runner process is live)"; exit 1; }\n'
    'echo "R429_DELTA_NO_LEG_LIVE"\n'
    '\n'
    '# ---- the serve build state BEFORE the delta: the r386 build (the delta\n'
    '# applies) or already the r429 build with its backup at the r386 pin\n'
    '# (idempotent); anything else refuses ----\n'
    'RSV=$(ssh "$RIG" "md5sum $SERVE 2>/dev/null | cut -d\' \' -f1" < /dev/null)\n'
    'RBAK=$(ssh "$RIG" "md5sum $BAK 2>/dev/null | cut -d\' \' -f1" < /dev/null)\n'
    'if [ "$RSV" = "$SERVE_MD5" ] && [ "$RBAK" = "$SERVE_BAK_MD5" ]; then\n'
    '  echo "R429_SERVE_DELTA_ALREADY (the rig\'s serve_arc_b70.sh is already the r429 build $SERVE_MD5 + the r386 '
    'backup @ $SERVE_BAK_MD5 -- idempotent, nothing to do)"\n'
    '  exit 0\n'
    'fi\n'
    '[ "$RSV" = "$SERVE_BAK_MD5" ] \\\n'
    '  || { echo "R429_SERVE_DELTA_REFUSED (the rig\'s serve_arc_b70.sh md5 \'$RSV\' is neither the r386 build '
    '$SERVE_BAK_MD5 nor the r429 build $SERVE_MD5 -- reconcile the rig\'s serve build first; never ship the repo\'s '
    'r372-lineage copy over it)"; exit 1; }\n'
    'if [ -n "$RBAK" ] && [ "$RBAK" != "$SERVE_BAK_MD5" ]; then\n'
    '  echo "R429_SERVE_DELTA_REFUSED (a foreign .r386bak exists on the rig: md5 \'$RBAK\' != $SERVE_BAK_MD5 -- the '
    'tool\'s backup path must be free or carry the r386 build)"\n'
    '  exit 1\n'
    'fi\n'
    'echo "R429_SERVE_STATE_OK (the rig\'s serve_arc_b70.sh is the r386 build $SERVE_BAK_MD5 -- the delta applies; no '
    'foreign .r386bak)"\n'
    '\n'
    '# ---- the ship + the apply (mkdir, scp, the md5 verify in SEPARATE ssh\n'
    '# calls; then the tool on the rig HOST python3) ----\n'
    'ssh "$RIG" "mkdir -p $DST" < /dev/null\n'
    'scp -q "$REPO/$TOOL" "$RIG:$DST/r429_serve_delta.py"\n'
    'R=$(ssh "$RIG" "md5sum $DST/r429_serve_delta.py | cut -d\' \' -f1" < /dev/null)\n'
    '[ "$R" = "$TOOL_MD5" ] \\\n'
    '  || { echo "R429_DELTA_SHIP_MD5_MISMATCH r429_serve_delta.py rig=$R local=$TOOL_MD5"; exit 1; }\n'
    'echo "R429_DELTA_SHIP_MD5_OK (r429_serve_delta.py $TOOL_MD5)"\n'
    'OUT=$(ssh "$RIG" "python3 $DST/r429_serve_delta.py" < /dev/null 2>&1) || true\n'
    'echo "$OUT"\n'
    'NEWM=$(printf \'%s\\n\' "$OUT" | sed -n \'s/^R429_DELTA_OK backup=\\S* new_md5=\\([0-9a-f]*\\) .*/\\1/p\' | head '
    '-1)\n'
    'if [ "$NEWM" != "$SERVE_MD5" ]; then\n'
    '  RSV=$(ssh "$RIG" "md5sum $SERVE 2>/dev/null | cut -d\' \' -f1" < /dev/null)\n'
    '  if [ "$RSV" != "$SERVE_MD5" ] && [ "$RSV" != "$SERVE_BAK_MD5" ]; then\n'
    '    ssh "$RIG" "cp -p $BAK $SERVE" < /dev/null || true\n'
    '    RSV=$(ssh "$RIG" "md5sum $SERVE 2>/dev/null | cut -d\' \' -f1" < /dev/null)\n'
    '    echo "R429_SERVE_DELTA_ROLLBACK (the serve script was left at neither pin; restored from .r386bak -> '
    '\'$RSV\')"\n'
    '  fi\n'
    '  echo "R429_SERVE_DELTA_REFUSED (the tool did not report the pinned r429 build: new_md5=\'${NEWM:-absent}\' '
    'want=$SERVE_MD5 -- read the tool output above; the rig\'s serve script is at \'$RSV\')"\n'
    '  exit 1\n'
    'fi\n'
    '# the post-verify from the rig\'s OWN bytes: the new build + the backup\n'
    'RSV=$(ssh "$RIG" "md5sum $SERVE 2>/dev/null | cut -d\' \' -f1" < /dev/null)\n'
    'RBAK=$(ssh "$RIG" "md5sum $BAK 2>/dev/null | cut -d\' \' -f1" < /dev/null)\n'
    '[ "$RSV" = "$SERVE_MD5" ] && [ "$RBAK" = "$SERVE_BAK_MD5" ] \\\n'
    '  || { echo "R429_SERVE_DELTA_REFUSED (post-verify: serve=\'$RSV\' backup=\'$RBAK\' want $SERVE_MD5 / '
    '$SERVE_BAK_MD5)"; exit 1; }\n'
    'echo "R429_SERVE_DELTA_DONE (the rig\'s serve_arc_b70.sh is the r429 build $SERVE_MD5 + the r386 backup '
    'restorable @ $SERVE_BAK_MD5 -- the r429 ship may run now)"\n'
)
