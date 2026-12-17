#!/usr/bin/env python3
"""tools/ar/r431_gen_splice.py -- THE r431 SPLICE: the r430 qwen4 per-lane
LMC-matrix runner + ship -> THE r431 GEMMA LMC LEG (gemma4-31b, the m8g
champion face FIXED at kv=mxfp8 native + dtype float16 + ARC_SPEC=0, NO
PLE, NO MoE) -- the ALL-MODELS LMCache directive's gemma seat + the r396
per-group assembly's FIRST LIVE TEST (six LMC engines; the page-equality
law 64x8x528 == 128x2x1056 == 270336 B -- the LIVE per-rank announce,
corrected by the launch-2 conviction 2026-12-17; the pre-leg paper form
16x16x528 == 32x4x1056 == 135168 B read spec kvh pre-TP with a bs-16
base guess).

THE LAUNCH-2 FIX ROUND (2026-12-17): the multi-head MX LBNHC view branch
(vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py, _arc_attn_pool_view)
moves the patched-adapter bytes -- the launch-2 boot built all six
engines (the announces), then the primary g0 register hit the r410
fail-loud refusal on shape (2239, 8, 64, 528) uint8 [the multi-head
class no branch recognized; H_kv 2 keeps r43, H_kv 1 keeps r410]. The
branch adds the p614 law at multi-head: permute(0,2,1,3) contiguous ->
reshape (NB, BS, 1, TWO=2, H_kv*slot//2) -- the halves-not-K/V row
split _init_lmcache_engine's MX branch already builds the metadata for
(the r248 triad law: metadata row == view row). The adapter pin moves
a7b3bbf6... -> ADAPTER_MD5_R431 (the re-pin idiom: SCOPED + RESTORED
over the frozen r429 derivations, never a silent pin swap), every
carried seat that names the live-bind artifact re-tells "the r429-
patched adapter" -> "the r431-patched adapter" (5 "the "-form body
seats + the 1 split-across-lines bare body seat + the HEAD_A vehicle
seat + the ship banner), and the wrong paper geometry
re-tells at every seat.

THE ORDER OF EDITS (every seat asserts its anchor count on the live body --
a drifted anchor kills the emit, never a silent splice):
  (1) the pin-line re-tells FIRST (the SERVE_MD5/SERVE_BAK_MD5 pin block +
      the GEMMA_DET/GEMMA_DET_MD5 constant inserts) so derive_pins's
      CONST_RE reads the NEW values; then the repin-append idiom
      (SERVE_MD5 -> sb.SERVE_MD5_GEMMA, SERVE_BAK_MD5 ->
      sb.SERVE_BAK_MD5_GEMMA, GEMMA_DET_MD5 appended, the ADAPTER kit row
      dropped -- gs29.derive_adapter proves it), derive_pins, gs29.
      derive_adapter + gs29.derive_vehicles_r429, and the LOCAL five-stage
      serve chain: gs29.derive_serve stops at stage 4 and returns only
      md5s, but the r431 delta needs the r429 BYTES -- stages 1-4
      replicated + stage 5 -> (m431, m429) = the runner's serve pins.
  (2) the pre-swap typed seats (all id-free anchors): the model/served/
      PLE/CACHE_GB constants; the lane-argv slice -> the fixed gemma face;
      the INT6/SCALES retirement; the RUNNER_SH re-tell; the PASS_FORM_G31
      insert; the NL 40->60 re-tell; the MTPN vacuity slice; the chat-
      template gate insert; the PLE-store region retirement; the serve-
      build gates (the comment slice, the RM prose, the PASSN_KT slice
      with the G31 count, the BAKM line + prose); the GEMMA_DET preflight
      gate (GDM); the four boot needles; the CELLC_BEGIN re-tell; the
      churn-store prose; the cell-C env slice (the composed term sequence
      PROVEN equal to the banked champion face GEMMA_NAT).
  (3) the region swaps (each a head/next index slice): SIXENG, R421, FM,
      MX, CAPS, the BOOT-INV per-page region, MTPVACUITY, the chunk trio.
  (4) the SENTINEL-FREE id swap re.sub(R430_ -> R431_) -- no sentinels:
      the r430 source's R429_TAGPROOF_OK x3 + VLLM_ARC_R429_LADDER x12 +
      R428_MXPROOF_OK x3 survive BY CONSTRUCTION (disjoint from the
      pattern) + the census (R430_==0, R429_==15, R428_==3) + the
      r430_hypotheses -> r431_hypotheses rep_n x2.
  (4a) THE ADAPTER RE-TELLS (the launch-2 fix round): the five carried
      "the r429-patched adapter" seats -> "the r431-patched adapter" +
      the ONE bare continuation seat (the source's MXPROOF comment
      breaks mid-phrase: "...over the" then "# r429-patched adapter's
      two connector" -- the plain replace never sees it, its own _rep1);
      the staging label + the staging prose; the ADAPTER_PATCH_MD5 pin
      moves to the r431 bytes (CONST_RE-asserted post-swap).
  (5) the post-swap seats (R431_-prefixed by construction): the BEGIN
      banner, the NEXT_* families, the RED_NEXT_SERVE re-tell, the
      GREEN_MXPOS clause.
  (6) gs29.quote_law (the FOUR 'SP= docker seats -- this leg adds NO
      docker -c seat; the F2G record's docker exec feeds a heredoc).
  (7) the head assembly + build_ship (the ship seats + both witnesses:
      the LAUNCH-WINDOW three-way + the RUNNER_SH three-way).

Every hash is composed from a measured pin, never typed: the source md5s,
the serve pins (gs29 + sb), the kit md5s (prev.KIT_ROWS), the overlay
pins (gs29.OVERLAY_MD5 + sb.GEMMA_DET_MD5). The companion modules carry
the big blocks (sb31) + the header/verdict/NEXT prose (gt31) -- this file
composes them with the small typed seats, nothing retyped."""

import hashlib
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import r383_serve_delta as delta383
import r429_serve_delta as delta429
import r431_serve_delta as delta431
import r425_make_runner as prev
import r427_gen_splice as gs27
import r429_gen_splice as gs29
import r431_gen_text as text
import r431_shell_blocks as sb

base = prev.base

# ---- the source pins (byte-measured against the tracked files) ----
SRC_REL = "tools/ar/r430_lmc_matrix_p74t.sh"
SRC_MD5 = "3e9db35a66023a88e216f193f4e0b0b9"
SHIP_SRC_REL = "tools/ar/r430_ship_lmc_matrix.sh"
SHIP_SRC_MD5 = "29fc43903c10966a3fcd9ff49bca9c9e"

# ---- THE r431-PATCHED ADAPTER pin (the launch-2 fix round, 2026-12-17).
# The multi-head MX LBNHC view branch in _arc_attn_pool_view moves the
# patched-adapter bytes (r429 patch -> r431 patch). The pin is the
# EXPECTATION; the tracked file's own bytes are the truth -- gs29's
# derive_adapter/derive_vehicles_r429 re-prove disk == HEAD-blob == pin at
# emit time under the SCOPED re-pin below (the repin idiom: restored in a
# finally, never a silent pin swap over the frozen module). The image's
# INSTALLED adapter stays the r421 kit bytes (gs29.INSTALLED_ADAPTER_MD5,
# unchanged -- the bind is creation-time over the installed path).
ADAPTER_MD5_R431 = "3f16604588d11a3286b13baedf225c1f"

OUT_REL = text.RUNNER_REL          # tools/ar/r431_gemma_lmc_p74t.sh
SHIP_OUT_REL = "tools/ar/r431_ship_gemma_lmc.sh"
DIFF_DIR_REL = "tools/ar/r431_overlays"
DIFF_RUNNER_REL = DIFF_DIR_REL + "/DERIVATION-r431_gemma_lmc_p74t.sh.diff"
DIFF_SHIP_REL = DIFF_DIR_REL + "/DERIVATION-r431_ship_gemma_lmc.sh.diff"
LEGDIR_BASE = text.LEGDIR_BASE     # /root/build/p77_r431_gemma_lmc
RUNNER_SH = sb.GEMMA_RUNNER_SH     # /root/build/r431_gemma_lmc_p74t.sh
LAUNCH = text.LAUNCH

# the r431 delta tool (the serve build's stage-5 delta)
DELTA431_TOOL_REL = "tools/ar/r431_serve_delta.py"
DELTA431_TOOL_MD5 = "186bfcfeff5d616450c6c108b957899e"

# the gemma face constants (the m8g champion lane)
MODEL_GEMMA = "/models/gemma4-31b"
SERVED_GEMMA = "gemma4-31b"


def derive_serve_r431(report):
    """THE FIVE-STAGE SERVE CHAIN reproduced from tracked bytes: the r372
    repo form + the r383 delta -> the r383 build + the r386 delta -> the
    r386 build + the r429 delta -> the r429 build + THE r431 DELTA ->
    THE r431 BUILD.  Stages 1-4 are gs29.derive_serve's own body
    replicated (it returns only md5s; the r431 delta needs the r429
    BYTES); stage 5 applies tools/ar/r431_serve_delta.py.  Each stage's
    md5 cross-reads the NEXT tool's own CURRENT_MD5 pin, then the typed
    pins here (the second reader).  -> (the r431 build md5, the r429
    build md5) = the runner's serve + serve-bak pins."""
    for rel, pin, what in ((gs29.R372_REL, gs29.R372_TOOL_MD5, "the r372 repo form"),
                           (gs29.R383_REL, gs29.R383_TOOL_MD5, "the r383 delta tool"),
                           (gs29.R386_REL, gs29.R386_TOOL_MD5, "the r386 delta tool"),
                           (DELTA431_TOOL_REL, DELTA431_TOOL_MD5, "the r431 delta tool")):
        got = base._md5_file(prev.ROOT / rel)
        if got != pin:
            prev._fail(what, "md5 {} != the pinned {}".format(got, pin))
    delta386 = gs29._load(gs29.R386_REL, "r386_serve_delta")
    b372 = (prev.ROOT / gs29.R372_REL).read_bytes()
    b383 = gs29._delta(b372, ((delta383.OLD_SPEC, delta383.NEW_SPEC),
                              (delta383.OLD_DOC, delta383.NEW_DOC)), "the r383 delta")
    m383 = hashlib.md5(b383).hexdigest()
    if m383 != delta386.CURRENT_MD5:
        prev._fail("the r386 tool's own pin",
                   "CURRENT_MD5={} != the replayed r383 build {}".format(delta386.CURRENT_MD5, m383))
    b386 = gs29._delta(b383, ((delta386.OLD_ENV, delta386.NEW_ENV),
                              (delta386.OLD_DOC, delta386.NEW_DOC)), "the r386 delta")
    m386 = hashlib.md5(b386).hexdigest()
    if m386 != delta429.CURRENT_MD5:
        prev._fail("the r429 tool's own pin",
                   "CURRENT_MD5={} != the replayed r386 build {}".format(delta429.CURRENT_MD5, m386))
    b429 = gs29._delta(b386, ((delta429.OLD_ENV, delta429.NEW_ENV),
                              (delta429.OLD_DOC, delta429.NEW_DOC)), "the r429 delta")
    m429 = hashlib.md5(b429).hexdigest()
    if (m383, m386, m429) != (gs29.SERVE_R383_MD5, gs29.SERVE_R386_MD5, gs29.SERVE_R429_MD5):
        prev._fail("the typed serve pins",
                   "replayed r383/r386/r429 = {}/{}/{}".format(m383, m386, m429))
    # the r429 build's own FORM census + the two bind knobs the env chain
    # rides (each exactly once in the r429 build)
    for form in (delta429.LADDER_FORM, delta429.KVTAG_FORM,
                 "${IEXP_W13B:+export IEXP_W13B=${IEXP_W13B};}",
                 "${ARC_PD_LMCDIAG_DET:+", "${ARC_PD_LMCDIAG_AD:+"):
        n = b429.count(form.encode("utf-8"))
        if n != 1:
            prev._fail("the r429 build", "the form {!r} occurs {}x (want 1)".format(form, n))
    if b"\r" in b429:
        prev._fail("the r429 build", "CR bytes")
    # ---- STAGE 5: the r431 delta (the ONE gemma passthrough) ----
    b431 = gs29._delta(b429, ((delta431.OLD_ENV, delta431.NEW_ENV),
                              (delta431.OLD_DOC, delta431.NEW_DOC)), "the r431 delta")
    m431 = hashlib.md5(b431).hexdigest()
    if m429 != delta431.CURRENT_MD5:
        prev._fail("the r431 tool's own pin",
                   "CURRENT_MD5={} != the replayed r429 build {}".format(delta431.CURRENT_MD5, m429))
    if m431 != sb.SERVE_MD5_GEMMA:
        prev._fail("the r431 typed serve pin",
                   "the replayed r431 build {} != the pinned {}".format(m431, sb.SERVE_MD5_GEMMA))
    # the r431 build's FORM census: the r429 forms all survive + the new
    # GEMMA passthrough appears exactly once (the delta's own form bytes,
    # cross-read against the sb31 constant at derive() time)
    if sb.PASS_FORM_G31 != delta431.GEMMA_FORM:
        prev._fail("the gemma passthrough form",
                   "sb31 {!r} != the delta's own {!r}".format(sb.PASS_FORM_G31, delta431.GEMMA_FORM))
    for form in (delta429.LADDER_FORM, delta429.KVTAG_FORM,
                 "${IEXP_W13B:+export IEXP_W13B=${IEXP_W13B};}",
                 "${ARC_PD_LMCDIAG_DET:+", "${ARC_PD_LMCDIAG_AD:+",
                 delta431.GEMMA_FORM):
        n = b431.count(form.encode("utf-8"))
        if n != 1:
            prev._fail("the r431 build", "the form {!r} occurs {}x (want 1)".format(form, n))
    if b"\r" in b431:
        prev._fail("the r431 build", "CR bytes")
    report.append("R431_SERVE_CHAIN_OK r372={} r383={} r386={} r429={} r431={} "
                  "bytes={}/{}/{}/{}/{}".format(hashlib.md5(b372).hexdigest(), m383, m386, m429,
                                                 m431, len(b372), len(b383), len(b386), len(b429),
                                                 len(b431)))
    return m431, m429


# ---- the typed pre-swap seat blocks (small, verbatim-anchored) ----

# the lane-argv slice -> the fixed gemma face (the lane IS the champion)
GEMMA_LANE_BLOCK = (
    "# ---- THE GEMMA FACE (r431: the ALL-MODELS LMC directive's gemma seat\n"
    "# -- the r396 per-group assembly's FIRST LIVE TEST. NO lane argv: the\n"
    "# lane IS the certified m8g champion face, FIXED at kv=mxfp8 native\n"
    "# [ARC_MXKV_NATIVE=1, the banked cert31 posture] + dtype float16 +\n"
    "# ARC_SPEC=0 [MTP structurally absent -- the MTPVACUITY gate below]\n"
    "# + the base-checkpoint chat template [the gemma4-31b-is-base-checkpoint\n"
    "# law] + NO PLE [the PLE store gates retired below] + NO mamba/idx\n"
    "# tiers [the r421 absent-class gates]; the legdir is WHOLE, no\n"
    "# per-lane suffix -- the ship pre-makes it [the launch-window law])\n"
    "# ----\n"
    "KVD=mxfp8\n"
    "D=" + LEGDIR_BASE.replace("/root/build", "$R") + "\n"
)

# the MTPN block: the derivation CARRIED BYTE-DERIVED from the r430's own
# seat bytes (the never-retype law, proven LIVE at the first rig launch:
# the retyped derivation line carried an extra '-pair around $MODELM, so
# python read the config path WITH the apostrophes
# [/models/gemma4-31b'/config.json], the derivation died FileNotFoundError,
# MTPN != ABSENT -> R431_MTPCFG_REFUSED -> exit 1 15s into the launch, no
# engine boot -- the derivation is now sliced from the pinned r430 source,
# only the gate is authored); the ==1 gate retires -> the gemma ABSENT gate
# (MTP structurally absent on the staged config)
_r430src = prev.read_src(SRC_REL, SRC_MD5)
_mtpn_h = "MTPN=$(python3 -c 'import json\n"
_mtpn_t = "print(v)' 2>&1 | tail -1)\n"
if _r430src.count(_mtpn_h) != 1:
    raise SystemExit("MTPN_NEW: the derivation head must occur exactly once in the r430 source")
if _r430src.count(_mtpn_t) != 1:
    raise SystemExit("MTPN_NEW: the derivation tail must occur exactly once in the r430 source")
MTPN_DERIVED = _r430src[_r430src.index(_mtpn_h): _r430src.index(_mtpn_t) + len(_mtpn_t)]
MTPN_NEW = MTPN_DERIVED + (
    "[ \"$MTPN\" = \"ABSENT\" ] \\\n"
    "  || { echo \"R430_MTPCFG_REFUSED (the mtp key derivation='$MTPN' != ABSENT -- gemma4-31b ships NO mtp config"
    " [the MTP structurally absent law; ARC_SPEC=0]: anything else is the wrong model staged or a face drift)\"; exit"
    " 1; }\n"
    "echo \"R430_MTPCFG_VACUOUS_OK (the mtp key ABSENT at the staged bytes -- MTP structurally absent on the gemma"
    " face; the MTPVACUITY gate holds the verdict seat)\"\n"
)

# the PASSN block: the KT count + the NEW G31 count (the gemma arm env
# crosses docker exec only through its own passthrough line)
PASSN_NEW = (
    "PASSN_KT=$(grep -Fc \"$PASS_FORM_KT\" $R/serve_arc_b70.sh 2>/dev/null || true)\n"
    "PASSN_KT=$(echo \"${PASSN_KT:-0}\" | head -1)\n"
    "PASSN_G31=$(grep -Fc \"$PASS_FORM_G31\" $R/serve_arc_b70.sh 2>/dev/null || true)\n"
    "PASSN_G31=$(echo \"${PASSN_G31:-0}\" | head -1)\n"
    "[ \"$PASSN_KV\" = \"1\" ] && [ \"$PASSN_KT\" = \"1\" ] && [ \"$PASSN_G31\" = \"1\" ] \\\n"
    "  || { echo \"R430_SERVESCRIPT_REFUSED (the passthrough FORM counts ladder='$PASSN_KV' kvtag='$PASSN_KT'"
    " gemma='$PASSN_G31' != 1/1/1 -- without the GEMMA passthrough line the arm env NEVER crosses docker exec: the"
    " extension registry would sit UNARMED through a whole boot [the no-op class]; run tools/ar/r431_serve_delta.sh"
    " first)\"; exit 1; }\n"
)

# the serve-build comment (the r430 3-line comment -> the r431 lineage)
SERVE_COMMENT_NEW = (
    "# ---- the serve build: the rig's r431 build (the r429 build + the ONE\n"
    "# gemma passthrough -- tools/ar/r431_serve_delta.sh applied it BEFORE\n"
    "# the ship; verified in place, never re-shipped) ----\n"
)

# the GEMMA_DET preflight gate (a NEW kit gate, the gemma overlay's own
# md5 -- the ship scp'd it to $DST431; the cell-C bind rides the
# ARC_PD_LMCDIAG_DET knob, a missing bind source auto-creates an EMPTY
# DIR and the boot dies loud [the rig-model-dir-names law])
GDM_BLOCK = (
    "GDM=$(md5sum \"$GEMMA_DET\" 2>/dev/null | cut -d' ' -f1)\n"
    "if [ \"$GDM\" = \"$GEMMA_DET_MD5\" ]; then\n"
    "  echo \"R430_GEMMAOVERLAY_OK (the gemma extension kit in place: detector $GDM -- the r431 cell-C bind"
    " [ARC_PD_LMCDIAG_DET=$GEMMA_DET], container-layer over the installed detector path, the image bytes untouched;"
    " INERT unless VLLM_ARC_R431_GEMMA=1)\"\n"
    "else\n"
    "  echo \"R430_GEMMAOVERLAY: FAIL (gemma-det=$GDM want=$GEMMA_DET_MD5 -- ship"
    " tools/ar/r431_overlays/r431_gemma_probe_det.py to $R/r431/ first, md5-verified, in its own ssh call; the cell-C"
    " boot will die loud on the missing bind without it)\"; GATE_FAIL=$((GATE_FAIL+1))\n"
    "fi\n"
)

# the base-checkpoint chat-template gate (the gemma skin law: the champion
# face's jinja ships at /root/build -- the config carries no chat_template)
TEMPLATE_BLOCK = (
    "[ -f /root/build/chat_template_gemma4.jinja ] \\\n"
    "  || { echo \"R430_TEMPLATE_REFUSED (the gemma base-checkpoint law: NO chat_template at $MODELM -- the champion"
    " face's jinja at /root/build/chat_template_gemma4.jinja is ABSENT; restore the r288 banked face's own file BEFORE"
    " this leg)\"; exit 1; }\n"
    "echo \"R430_TEMPLATE_OK (the m8g champion face's chat template in place at"
    " /root/build/chat_template_gemma4.jinja)\"\n"
)

# the PLE-store retirement note (the region the slice removes)
PLE_NOTE = (
    "# ---- the PLE store RETIRED at this leg (gemma4-31b ships NO MoE/PLE\n"
    "# -- the champion face's own store gates never fire; the $PLE/$CACHE_GB\n"
    "# + INT6_BYTES/SCALES_BYTES constants retired with it) ----\n"
    "\n"
)

# the cell-C env block: the runner's own launch terms + the champion face
# (the composed term sequence PROVEN equal to the banked GEMMA_NAT) + the
# two container-layer binds (the gemma extension detector + the patched
# adapter)
ENV_NEW = (
    "env ARC_IMAGE=$IMG ARC_NAME=$CNAME \\\n"
    "    ARC_MODEL=$MODELM ARC_SERVED=$SERVED \\\n"
    "    ARC_GMU=0.8 ARC_GRAPH=1 ARC_SPEC=0 ARC_LMC=1 \\\n"
    "    ARC_RPC_TIMEOUT=1200 ARC_MAXLEN=65536 ARC_FP8=0 \\\n"
    "    ARC_TEMPLATE=/root/build/chat_template_gemma4.jinja \\\n"
    "    ARC_RPARSER= ARC_TPARSER= ARC_QUANT=fp8 \\\n"
    "    ARC_KVDTYPE=mxfp8 ARC_MXKV_NATIVE=1 \\\n"
    "    VLLM_ARC_R431_GEMMA=1 VLLM_ARC_R429_LADDER=1 \\\n"
    "    ARC_PD_LMCDIAG_DET=$GEMMA_DET \\\n"
    "    ARC_PD_LMCDIAG_AD=$ADAPTER_PATCH \\\n"
    "    bash $R/serve_arc_b70.sh > \"$D/bootC.txt\" 2>&1\n"
)


def _rep1(body, old, new, what):
    return prev.rep1(body, old, new, what)


def _rep_n(body, old, new, n, what):
    return prev.rep_n(body, old, new, n, what)


def _slice(body, head, nxt, block, what, inclusive_tail=0):
    """the region slice: [head .. nxt) -> block (or [head .. nxt] when
    inclusive_tail -- the nxt bytes consumed by the block's own tail)."""
    if body.count(head) != 1:
        prev._fail(what, "the head anchor occurs {}x (want 1): {!r}".format(body.count(head), head[:60]))
    if body.count(nxt) != 1:
        prev._fail(what, "the next anchor occurs {}x (want 1): {!r}".format(body.count(nxt), nxt[:60]))
    i0 = body.index(head)
    i1 = body.index(nxt, i0)
    if i1 <= i0:
        prev._fail(what, "the next anchor precedes the head")
    if inclusive_tail:
        i1 += len(nxt)
    return body[:i0] + block + body[i1:]


def derive():
    src = prev.read_src(SRC_REL, SRC_MD5)
    stext = prev.read_src(SHIP_SRC_REL, SHIP_SRC_MD5)
    report = []
    body = src[src.index("set -uo pipefail"):]
    carried = body

    # ================= (1) the pins + the vehicles + the serve chain =================
    # the pin-line re-tells BEFORE derive_pins (the CONST_RE reads the
    # body's column-0 pin lines -- the r431 values seat first)
    serve_pin_old = (
        "SERVE_MD5=" + gs29.SERVE_R429_MD5 + "   # the rig's r429 build (the r386 build + the\n"
        "                      # two default-identical r429 passthroughs\n"
        "                      # [VLLM_ARC_R429_LADDER + VLLM_ARC_LMC_KVTAG;\n"
        "                      # tools/ar/r429_serve_delta.py] -- the build\n"
        "                      # lineage r372 -> r383 -> r386 -> r429 REPRODUCED\n"
        "                      # from tracked bytes by the generator) -- VERIFIED\n"
        "                      # IN PLACE, never re-shipped\n"
        "SERVE_BAK_MD5=" + gs29.SERVE_R386_MD5 + "  # the r386 backup (.r386bak)\n"
    )
    serve_pin_new = (
        "SERVE_MD5=" + sb.SERVE_MD5_GEMMA + "   # the rig's r431 build (the r429 build + the\n"
        "                      # ONE gemma passthrough [VLLM_ARC_R431_GEMMA over\n"
        "                      # the r429 build's own VLLM_ARC_R429_LADDER +\n"
        "                      # VLLM_ARC_LMC_KVTAG; tools/ar/r431_serve_delta.py]\n"
        "                      # -- the build lineage r372 -> r383 -> r386 -> r429\n"
        "                      # -> r431 REPRODUCED from tracked bytes by the\n"
        "                      # generator) -- VERIFIED IN PLACE, never re-shipped\n"
        "SERVE_BAK_MD5=" + sb.SERVE_BAK_MD5_GEMMA + "  # the r429 backup (.r429bak)\n"
    )
    body = _rep1(body, serve_pin_old, serve_pin_new, "the serve pin block")

    gemma_pin_block = (
        "GEMMA_DET=" + sb.GEMMA_DET_RIG + "  # THE r431 GEMMA EXTENSION\n"
        "                        # OVERLAY (DERIVED by tools/ar/\n"
        "                        # r431_overlay_block.py from the committed r429\n"
        "                        # vehicle + the r396 per-group assembly law;\n"
        "                        # md5-gated, INERT unless VLLM_ARC_R431_GEMMA=1;\n"
        "                        # container-layer bind at the cell-C seat\n"
        "                        # [ARC_PD_LMCDIAG_DET=$GEMMA_DET], the image\n"
        "                        # bytes never touched)\n"
        "GEMMA_DET_MD5=" + sb.GEMMA_DET_MD5 + "\n"
    )
    body = _rep1(body, "OVERLAY_DET_MD5=" + gs29.OVERLAY_MD5 + "\n",
                 "OVERLAY_DET_MD5=" + gs29.OVERLAY_MD5 + "\n" + gemma_pin_block,
                 "the gemma-det pin block")

    # the repin-append idiom (the r430 pattern): derive_pins reads prev's
    # expected pin set -- repin the three diverged rows + append the gemma
    # pin + drop the ADAPTER kit row (gs29.derive_adapter proves it), then
    # restore
    rc = list(prev.RUNNER_CONSTS)
    rows = list(prev.KIT_ROWS)
    for nm in ("OVERLAY_DET_MD5", "SERVE_MD5", "SERVE_BAK_MD5"):
        if sum(1 for n, _ in rc if n == nm) != 1:
            prev._fail("the pin set", nm + " is not exactly one r425 runner constant")
    if sum(1 for r, _ in rows if r == gs29.ADAPTER_REL) != 1:
        prev._fail("the kit rows", "the adapter is not exactly one r425 kit row")
    repin = {"OVERLAY_DET_MD5": gs29.OVERLAY_MD5,
             "SERVE_MD5": sb.SERVE_MD5_GEMMA,
             "SERVE_BAK_MD5": sb.SERVE_BAK_MD5_GEMMA}
    prev.RUNNER_CONSTS = tuple((n, repin.get(n, m)) for n, m in rc) \
        + (("GEMMA_DET_MD5", sb.GEMMA_DET_MD5),)
    prev.KIT_ROWS = tuple((r, m) for r, m in rows if r != gs29.ADAPTER_REL)
    try:
        prev.derive_pins(body, report)
    finally:
        prev.RUNNER_CONSTS = tuple(rc)
        prev.KIT_ROWS = tuple(rows)
    # THE r431 ADAPTER RE-PIN over the frozen r429 derivations (the repin
    # idiom at the RUNNER_CONSTS block above -- SCOPED + RESTORED, never
    # silent): both r429 adapter derivations read gs29.ADAPTER_MD5 at call
    # time and this leg's adapter bytes MOVED (the launch-2 fix round:
    # the r429 patch + the r431 multi-head LBNHC view branch). Re-pin for
    # the two calls, restore byte-exactly in the finally (any later r429
    # chain emit in this process still proves the r429 pin). The
    # no-op guard: an equal pin means the bytes did not move -- the fix
    # round's whole premise, fail loudly.
    if ADAPTER_MD5_R431 == gs29.ADAPTER_MD5:
        prev._fail("the adapter re-pin",
                   "the r431 pin equals the r429 pin -- the adapter bytes did not move")
    _saved_adapter_pin = gs29.ADAPTER_MD5
    gs29.ADAPTER_MD5 = ADAPTER_MD5_R431
    try:
        gs29.derive_adapter(body, report)
        gs29.derive_vehicles_r429(report)
    finally:
        gs29.ADAPTER_MD5 = _saved_adapter_pin
    serve_md5, bak_md5 = derive_serve_r431(report)
    if (serve_md5, bak_md5) != (sb.SERVE_MD5_GEMMA, gs29.SERVE_R429_MD5):
        prev._fail("the serve chain", "the replayed pins {}/{} != the r431 pins".format(serve_md5, bak_md5))
    report.append("R431_ONE_VEHICLE_OK (this leg ships ONE new vehicle: the r431 "
                  "gemma extension overlay -- every other vehicle the r429 chain's "
                  "own, re-proven byte-identical above; the runner + the serve "
                  "delta are the leg's own derivations)")

    # ================= (2) the pre-swap typed seats =================
    body = _rep1(body, "MODELM=/models/qwen4-35b-a3b-fp8\n", "MODELM=" + MODEL_GEMMA + "\n",
                 "the model constant")
    body = _rep1(body, "SERVED=qwen4-35b-a3b-fp8\n", "SERVED=" + SERVED_GEMMA + "\n",
                 "the served identity")
    body = _rep1(body, "PLE=/pleoffload_q4a3b\nCACHE_GB=15\n", "",
                 "the PLE constants retire")
    # the lane-argv slice: the r430 lane comment + case + the D line -> the
    # fixed gemma face
    body = _slice(body,
                  "# ---- THE LANE ARGUMENT (r430: the matrix axis -- ONE KV-dtype lane per\n",
                  "D=$R/p77_r430_lmc_$KVD\n",
                  GEMMA_LANE_BLOCK,
                  "the lane-argv region", inclusive_tail=1)
    body = _rep1(body, "INT6_BYTES=15360344064\nSCALES_BYTES=1280028672\n", "",
                 "the PLE store bytes retire")

    body = _rep1(body,
                 "RUNNER_SH=/root/build/r430_lmc_matrix_p74t.sh  # the LAUNCH path: the ship\n"
                 "                                # asserts it == the shipped runner (md5);\n"
                 "                                # the mx + tag proofs' arm T read the\n"
                 "                                # census seats from THESE bytes\n",
                 "RUNNER_SH=" + sb.GEMMA_RUNNER_SH + "  # the LAUNCH path: the ship\n"
                 "                                # asserts it == the shipped runner (md5);\n"
                 "                                # the mx + tag proofs' arm T read the\n"
                 "                                # census seats from THESE bytes\n",
                 "the RUNNER_SH pin")

    body = _rep1(body,
                 "PASS_FORM_KT='${VLLM_ARC_LMC_KVTAG:+export VLLM_ARC_LMC_KVTAG=${VLLM_ARC_LMC_KVTAG};}'\n",
                 "PASS_FORM_KT='${VLLM_ARC_LMC_KVTAG:+export VLLM_ARC_LMC_KVTAG=${VLLM_ARC_LMC_KVTAG};}'\n"
                 "PASS_FORM_G31='" + sb.PASS_FORM_G31 + "'\n",
                 "the gemma passthrough FORM pin")

    # the staged-config seats: NL 40 -> 60; the MTPN block -> the ABSENT
    # gate; the chat-template gate inserts before the safetensors check
    body = _rep1(body, '[ "$NL" = "40" ] \\', '[ "$NL" = "60" ] \\', "the gemma layer count")
    body = _rep1(body, "num_hidden_layers='$NL' != 40", "num_hidden_layers='$NL' != 60",
                 "the gemma layer prose")
    body = _slice(body, "MTPN=$(python3 -c 'import json\n",
                  "# THE REGISTER-CENSUS EXPECTATION derivation",
                  MTPN_NEW, "the MTPN block")
    body = _rep1(body, '[ -f "$MODELM/model.safetensors.index.json" ] \\',
                 TEMPLATE_BLOCK + '[ -f "$MODELM/model.safetensors.index.json" ] \\',
                 "the chat-template gate")

    # the PLE-store region retirement (the block + its gates)
    body = _slice(body, "# ---- the PLE store ----\n",
                  "if docker ps --format '{{.Names}}' | grep -q '^arc-'; then\n",
                  PLE_NOTE, "the PLE-store region")

    # the serve-build gates: the comment slice, the RM prose, the PASSN_KT
    # slice (+ the G31 count), the BAKM line + prose re-tells
    body = _slice(body, "# ---- the serve build: the rig's r429 build (the r386 build + the two\n",
                  "RM=$(md5sum $R/serve_arc_b70.sh 2>/dev/null | cut -d' ' -f1)",
                  SERVE_COMMENT_NEW, "the serve-build comment")
    body = _rep1(body,
                 "[the r386 build + the two r429 passthroughs]; if drifted, restore from .r386bak + re-apply"
                 " tools/ar/r429_serve_delta.py [tools/ar/r429_serve_delta.sh]; NEVER ship",
                 "[the r429 build + the ONE gemma passthrough]; if drifted, restore from .r429bak + re-apply"
                 " tools/ar/r431_serve_delta.py [tools/ar/r431_serve_delta.sh]; NEVER ship",
                 "the RM refusal prose")
    body = _slice(body, 'PASSN_KT=$(grep -Fc "$PASS_FORM_KT" $R/serve_arc_b70.sh 2>/dev/null || true)\n',
                  "BAKM=$(md5sum $R/serve_arc_b70.sh.r386bak 2>/dev/null | cut -d' ' -f1)",
                  PASSN_NEW, "the passthrough counts")
    body = _rep1(body,
                 "BAKM=$(md5sum $R/serve_arc_b70.sh.r386bak 2>/dev/null | cut -d' ' -f1)",
                 "BAKM=$(md5sum $R/serve_arc_b70.sh.r429bak 2>/dev/null | cut -d' ' -f1)",
                 "the serve-bak line")
    body = _rep1(body,
                 "the r386 backup md5='$BAKM' != $SERVE_BAK_MD5 -- the restore path must stay byte-exact",
                 "the r429 backup md5='$BAKM' != $SERVE_BAK_MD5 -- the restore path must stay byte-exact",
                 "the serve-bak prose")
    if body.count(".r386bak"):
        prev._fail("the serve-bak retirement", "a .r386bak reference survived the re-tells")

    # the GEMMA_DET preflight gate (after the r416 control gate)
    body = _rep1(body,
                 'echo "R430_R416CONTROL: FAIL (r416=$RMD want=$R416_DET_MD5 -- ship'
                 ' tools/ar/r416_overlays/r416_probe_det.py to $R/r424/ too; the offline proof REFUSES without it)";'
                 ' GATE_FAIL=$((GATE_FAIL+1))\nfi\n',
                 'echo "R430_R416CONTROL: FAIL (r416=$RMD want=$R416_DET_MD5 -- ship'
                 ' tools/ar/r416_overlays/r416_probe_det.py to $R/r424/ too; the offline proof REFUSES without it)";'
                 ' GATE_FAIL=$((GATE_FAIL+1))\nfi\n'
                 + GDM_BLOCK,
                 "the gemma-det preflight gate")

    # the four boot needles (the gemma face's own serve-log forms)
    body = _rep1(body,
                 'grep -q "ARC_SERVE_P7 textonly=1 compile=graph topk=fused plecache=15g idxdtype=fp8" "$D/bootC.txt"'
                 ' \\',
                 'grep -q "' + sb.P7_NEEDLE_GEMMA + '" "$D/bootC.txt" \\', "the gemma P7 needle")
    body = _rep1(body,
                 'grep -q "ARC_SERVE_LAUNCHED .*graph=1 spec=3 gmu=" "$D/bootC.txt" \\',
                 'grep -q "' + sb.LAUNCHED_NEEDLE_GEMMA + '" "$D/bootC.txt" \\', "the gemma launch needle")
    body = _rep1(body,
                 'grep -q "ARC_SERVE_SKIN family=qwen4" "$D/bootC.txt" \\',
                 'grep -q "' + sb.SKIN_NEEDLE_GEMMA + '" "$D/bootC.txt" \\', "the gemma skin needle")
    body = _rep1(body, "the skin law: family=qwen4 REQUIRED on every boot",
                 "the skin law: family=gemma REQUIRED on every boot", "the skin law prose")
    body = _rep1(body,
                 'grep -q "ARC_SERVE_LAUNCHED .*quant=<config-driven> qcfg= graph=1" "$D/bootC.txt" \\',
                 'grep -q "' + sb.QCFG_NEEDLE_GEMMA + '" "$D/bootC.txt" \\', "the gemma qcfg needle")

    body = _rep1(body, text.CELLC_BEGIN_LANE_OLD, text.CELLC_BEGIN_LANE_NEW,
                 "the cell-C begin prose")
    body = _rep1(body, "the mamba -> idx -> attn flush replay through the repaired walk",
                 "the dense attn flush replay through the repaired walk",
                 "the churn-store prose")

    # the cell-C env slice (the composed GEMMA_NAT term sequence PROVEN
    # equal to the banked champion face)
    gn = " ".join(sb.GEMMA_NAT.split())
    seq = " ".join(ENV_NEW[ENV_NEW.index("ARC_MODEL="):ENV_NEW.index("ARC_PD_LMCDIAG_DET=")]
                   .replace("\\\n", " ").split())
    seq = seq.replace("ARC_MODEL=$MODELM", "ARC_MODEL=" + MODEL_GEMMA) \
             .replace("ARC_SERVED=$SERVED", "ARC_SERVED=" + SERVED_GEMMA)
    if seq != gn:
        prev._fail("the gemma env",
                   "the composed term sequence diverged from the banked GEMMA_NAT: {!r}".format(seq[:120]))
    body = _slice(body, "env ARC_IMAGE=$IMG ARC_NAME=$CNAME \\\n",
                  '    bash $R/serve_arc_b70.sh > "$D/bootC.txt" 2>&1\n',
                  ENV_NEW, "the cell-C env block", inclusive_tail=1)
    # the PLE retirement's own census (AFTER the env slice -- the cell-C
    # env block carried the last $PLE/$CACHE_GB references).  Comment
    # lines are exempt (the retirement note names its own constants);
    # an EXECUTABLE reference is a dangling use = a set -u kill mid-leg
    danglers = [ln for ln in body.split("\n")
                if not ln.lstrip().startswith("#")
                and ("$PLE" in ln or "CACHE_GB" in ln or "INT6_BYTES" in ln or "SCALES_BYTES" in ln)]
    if danglers:
        prev._fail("the PLE retirement",
                   "dangling PLE references survived the retirement: {!r}".format(danglers[:3]))

    # ================= (3) the region swaps =================
    body = _slice(body, "# ---- THE r430 LANE-FORM GATES", "# ---- the r421 BOOT census",
                  sb.SIXENG_CENSUS, "the six-engine census region")
    body = _slice(body, "R421_HOOK=$(gcount", "# ---- THE FM2/FM3 FIDELITY GATES",
                  sb.R421_GATES_GEMMA, "the r421 slot-plan gates")
    body = _slice(body, "# ---- THE FM2/FM3 FIDELITY GATES", "# ---- THE r430 FMREG RETIREMENT",
                  sb.FM_GATES_GEMMA, "the FM fidelity gates")
    body = _slice(body,
                  "# ==================== THE MX CENSUS (r428: the idx/mamba round-trip gates"
                  " + the line-form law) ================",
                  "# ---- THE KVTAG CENSUS + GATES",
                  sb.MX_GATES_GEMMA, "the MX census region")
    body = _slice(body, 'if [ "${TGC1:-0}" -ge 1 ] && [ "${TGC2:-0}" -ge 1 ]',
                  'KTV="keys_${TGK:-NA}_tagged_',
                  sb.CAPS_GATE_GEMMA, "the CAP ladder gate")
    body = _slice(body, "  # THE BOOT-INV ROW-WIDTH TRIAD, seated POST-FIRST-STORE (the r430 mxfp8\n",
                  '  [ "${STORES1:-0}" -ge 1 ] \\',
                  sb.BOOTINV_PERPOOL, "the boot-inv per-page census")
    body = _slice(body,
                  'case "$MTP_CLS_C:$REP_CLS" in\n  "class=RECOVERED:class=CLEAN")\n    echo "R430_C_MTPACC_OK',
                  "esac\n# ---- THE HYPOTHESIS LEDGER, CLASS-ROUTED (r425: the r424 content round\n",
                  sb.MTPVACUITY, "the MTP verdict block", inclusive_tail=1)
    body = _slice(body,
                  "chunk_read() {  # chunk_read <tag>=<kind>:<path>[:<rec>] | load:<path> -- ONE window census",
                  "chunk_gate() {  # chunk_gate <s1> <e1> <stores1> <rec> -- the pass-1 window vs the chunk plan",
                  sb.CHUNK_READ_GEMMA, "the chunk_read census")
    body = _slice(body,
                  "chunk_gate() {  # chunk_gate <s1> <e1> <stores1> <rec> -- the pass-1 window vs the chunk plan",
                  "chunk_load_term() {  # the load term over the pass-2 load capture (load_event_lines.txt)",
                  sb.CHUNK_GATE_GEMMA, "the chunk gate")
    body = _slice(body,
                  "chunk_load_term() {  # the load term over the pass-2 load capture (load_event_lines.txt)",
                  "build_battery_payloads()",
                  sb.CHUNK_LOAD_GEMMA, "the chunk load term")


    # ================= (3b) the launch-6 RE-SITE seats (the load family) =================
    # THE READER-TIMING CONVICTION (launch 6, the two-reader proof): the
    # loads fire in the WARM phase + the battery -- the first load event
    # fired 17:40:42Z, AFTER the mid-leg census seats read (~17:39Z) -- so
    # every load-family gate at the churn census seat reded
    # timing-vacuously while the engine ran green. The mid-leg seats
    # RETIRE to COVARIATE echoes here (the counts stay banked in the
    # cellC_record + the census echoes); the GATES re-seat POST-BATTERY
    # in sb.LOADFAM_GEMMA over the host-side full corpus, spliced at the
    # TAG_END seat below. The KVFMT/FORM gates re-tell to the tail-class
    # disjunction (the as-handed dim2 class the boot's own announce
    # carries); the ledger re-tells its covariate-seat law.
    body = _rep1(body,
                 '  [ "${LOADS2:-0}" -ge 1 ] \\\n'
                 '    && echo "R430_A_CHURNLOAD_OK (THE LOAD FIRED x$LOADS2 -- the churn cell\'s non-vacuity proof: the'
                 ' probe served from the LMC store AND the workers SURVIVED the load -- the r394e death site passed,'
                 ' the seventh defect closed live; the r388b vacuity era CLOSED)" \\\n'
                 '    || { echo "R430_A_CHURNLOAD: FAIL (the load never fired: cum=$cum vs pool=${TOKC:-NA} -- either'
                 ' the eviction fell short [honest: record + raise the churn target] or the external path broke; read'
                 ' $D/churn_cum.txt + the serve log)"; GATE_FAIL=$((GATE_FAIL+1)); }\n',
                 '  echo "R431_A_CHURNLOAD_COV (RECORDED mid-churn covariate, never gated -- loads=${LOADS2:-0} over'
                 ' the churn-window capture; THE GATE RE-SEATED POST-BATTERY at the LOADFAM block over the full corpus'
                 ' [the launch-6 RE-SITE LAW: the loads fire in the warm phase + the battery, never at the churn census'
                 ' seat])"\n',
                 'the churn-load gate retirement (the launch-6 re-site)')
    body = _rep1(body,
                 '  [ "${MISM:-0}" = "0" ] \\\n'
                 '    && echo "R430_A_LOADEQ_OK (every fired load event carries idx == attn -- the lockstep'
                 ' store/retrieve invariant held)" \\\n'
                 '    || { echo "R430_A_LOADEQ: FAIL ($MISM mismatched load-event lines)"; GATE_FAIL=$((GATE_FAIL+1));'
                 ' }\n',
                 '  echo "R431_A_LOADEQ_COV (RECORDED mid-churn covariate, never gated -- mismatches=${MISM:-0} over'
                 ' the churn-window capture; the gate re-seated post-battery at the LOADFAM block over the full'
                 ' corpus)"\n',
                 'the LOADEQ gate retirement (the launch-6 re-site)')
    body = _rep1(body,
                 'if [ "$RTC" = "1" ]; then\n'
                 '  echo "R430_C_RTCOUNT_OK (the registry saw EVERY transfer: rt store lines == the fm2 census AND rt'
                 ' load lines == the fm3 census, zero skip / RT-FAIL / empty / uncounted lines -- the identity verdict'
                 ' is non-vacuous; read the rt_census line in markers.txt)"\nelse\n'
                 '  echo "R430_C_RTCOUNT: FAIL (the registry did not see every transfer -- read the rt_census line +'
                 ' $D/rt_lines.txt: store != fm2 or load != fm3 = a transfer without its registry line [cross-read the'
                 ' FM2/FM3 census]; skip>0 = a store without a frozen snapshot; rtfail>0 = the capture raised [read the'
                 ' RT-FAIL lines]; empty>0 = an armed transfer with an empty valid set; uncounted>0 = a line form this'
                 ' census cannot read)"; GATE_FAIL=$((GATE_FAIL+1))\nfi\n',
                 'echo "R431_C_RTCOUNT_COV (RECORDED mid-leg covariate, never gated -- rtc=$RTC'
                 ' [store=$RT_STORE/$FM2_TOT load=$RT_LOAD/$FM3_TOT] over the churn-window census; THE GATE RE-SEATED'
                 ' POST-BATTERY at the LOADFAM block over the full corpus [the launch-6 RE-SITE LAW])"\n',
                 'the RTCOUNT gate retirement (the launch-6 re-site)')
    body = _rep1(body,
                 'if [ "$RTM" = "1" ]; then\n'
                 '  echo "R430_C_RTMISS_OK (THE CONTENT ROUND TRIP IS IDENTITY at the armed attention tier: every'
                 ' loaded row HIT a row this worker stored [$RT_HITS of $RT_ROWS over $RT_LOAD load events; $RT_ZHIT'
                 ' all-zero hits of $RT_SZERO all-zero rows stored -- $(( ${RT_HITS:-0} - ${RT_ZHIT:-0} )) non-zero row'
                 ' identities], zero misses, zero offset misses -- the external store handed back WHAT IT WAS GIVEN'
                 ' [PER PROCESS: R430_C_RTLINE holds the per-request lineage]; SCOPE: idx + mamba tiers ride other'
                 ' routes [a green registry NARROWS, never clears])"\nelse\n'
                 '  echo "R430_C_RTMISS: FAIL (THE WRONG-OBJECT CLASS AT THE STORE -- or a census the gate cannot read:'
                 ' miss>0 = rows HANDED BACK THAT THIS PROCESS NEVER STORED [zero_miss = all-zero rows: unwritten'
                 ' memory; distinct_miss]; read $D/rt_lines.txt + $D/rt_map.txt: src= names each hit\'s store event +'
                 ' block]; off_miss>0 = non-zero hit rows stored at ANOTHER intra-block position; hit less than'
                 ' zero_hit+1 = the identity is VACUOUS (only all-zero rows matched: zeros stored, zeros returned); hit'
                 ' != rows = a census/line-form drift; load=0 or the census not green = cross-read the rt_census'
                 ' line)"; GATE_FAIL=$((GATE_FAIL+1))\nfi\n',
                 'echo "R431_C_RTMISS_COV (RECORDED mid-leg covariate, never gated -- rtm=$RTM [hit=$RT_HITS'
                 ' rows=$RT_ROWS miss=$RT_MISS] over the churn-window census; the gate re-seated post-battery at the'
                 ' LOADFAM block over the full corpus)"\n',
                 'the RTMISS gate retirement (the launch-6 re-site)')
    body = _rep1(body,
                 'if [ "$RTC" = "1" ] && [ "$RTLG_CLS" = "IDENTITY" ]; then\n'
                 '  echo "R430_C_RTLINE_OK (THE HITS ARE THE PROBE\'S OWN ROWS: every hit was CARRIED by an ARMED'
                 ' pass-1 store event [p1 == hits; the armed store indices == the store-line window at both bounds --'
                 ' an ABSENT bound row read as the count 0 it represents, the zero-count-bound law; each bound table'
                 ' cross-checked against its boundary\'s own store-line count; the arm signal read 1 then 0] [$RTLINE]'
                 ' -- no loaded row came from a store outside the probe\'s own pass 1; with R430_C_RTMISS this closes'
                 ' THE CONTENT ROUND TRIP PER LINEAGE at the armed attention tier: stored-object == retrieved-object,'
                 ' THE PROBE\'S ROWS, across the external store)"\nelse\n'
                 '  echo "R430_C_RTLINE: FAIL (read the rt_lineage line in markers.txt: lineage=FOREIGN = hits an ARMED'
                 ' pass-1 store did NOT carry [nonp1 > 0: a row another request stored through this same worker, or a'
                 ' row the probe\'s pass 1 never stored -- THE SAME-WORKER WRONG-OBJECT CLASS; rt_map.txt names each'
                 ' load + its sources; the record terms early / late count the hits whose FIRST store lies outside the'
                 ' window]; lineage=VACUOUS = no hit at all [cross-read R430_C_RTMISS]; UNREADABLE = a READER STATE,'
                 ' never a verdict on the engine -- the line names it: nofile > 0 [a bound or arm file unreadable];'
                 ' sumbad > 0 [a bound table\'s row counts do not sum to its boundary\'s own store-line count];'
                 ' tbl_extra > 0 [a table names a worker the registry never saw]; unread > 0 [a load line with an'
                 ' unreadable field or an out-of-range p1n]; seq_bad > 0 [si is not the line ordinal among its'
                 ' worker\'s store lines]; wbad > 0 [the armed store indices != the store-line window: a store raced a'
                 ' bound]; sig=0 [an arm file is not 1 idle at lo / 0 idle at hi]; loads=0; NA = no class read; RTCOUNT'
                 ' not green = never evaluated over an unproven census)"\n  GATE_FAIL=$((GATE_FAIL+1))\nfi\n',
                 'echo "R431_C_RTLINE_COV (the armed-window lineage instrument RETIRED WITH ITS SEAT -- the launch-6'
                 ' RE-SITE LAW: the bound/arm files describe the churn\'s own pass-1 window and the battery\'s stores'
                 ' are DISARMED [rt_p1.on off after churn pass 1 -> p1n=0], so a full-corpus lineage read would'
                 ' false-red FOREIGN by construction; the record is this cell\'s rt_lineage line'
                 ' [lineage=${RTLG_CLS:-NA} over the churn corpus]; the battery-side lineage protection is the kvtag'
                 ' CAPS ladder\'s own: judged>=1 + rt=1, the byte round trip over the battery\'s gets)"\n',
                 'the RTLINE gate retirement (the churn-population instrument law)')
    body = _rep1(body,
                 'KVF_C=$(gcount "\\[r43kvfmt\\] arc interleaved attn pool")\nKVFS_C=$(gcount "strided=True")\n'
                 'KVFF_C=$(gcount "form=dim1rec")\nXFERP_C=$(gcount "\\[r43xfer\\] TWO_HS interleaved branch live")\n'
                 'echo "r43_presence_c kvfmt=$KVF_C strided=$KVFS_C form=$KVFF_C xfer=$XFERP_C" | tee -a'
                 ' "$D/markers.txt"\n',
                 'KVF_C=$(gcount "\\[r43kvfmt\\] arc interleaved attn pool")\nKVFS_C=$(gcount "strided=True")\n'
                 'KVD2_C=$(gcount "strided=False form=dim2")\nKVFF_C=$(gcount "form=dim1rec")\n'
                 'XFERP_C=$(gcount "\\[r43xfer\\] TWO_HS interleaved branch live")\n'
                 'echo "r43_presence_c kvfmt=$KVF_C strided=$KVFS_C dim2=$KVD2_C form=$KVFF_C xfer=$XFERP_C" | tee -a'
                 ' "$D/markers.txt"\n',
                 'the r43 presence reads gain the dim2 class (the launch-6 class-3 re-tell)')
    body = _rep1(body,
                 'if [ "${KVF_C:-0}" -ge 1 ] && [ "${KVFS_C:-0}" -ge 1 ]; then\n'
                 '  echo "R430_C_KVFMT_PRESENT_OK (the detector\'s [r43kvfmt] announce x$KVF_C + the strided=True tail'
                 ' x$KVFS_C in the PROBE cell\'s own log -- the FA2 pool class ADMITTED through the extended pair-row'
                 ' guard)"\nelse\n'
                 '  echo "R430_C_KVFMT_PRESENT: FAIL (kvfmt=$KVF_C strided=$KVFS_C -- the announce ABSENT in the probe'
                 ' boot = the fix\'s detector half never engaged: read the discovery window + the kit-md5 preflight)";'
                 ' GATE_FAIL=$((GATE_FAIL+1))\nfi\n',
                 'if [ "${KVF_C:-0}" -ge 1 ] && { [ "${KVFS_C:-0}" -ge 1 ] || [ "${KVD2_C:-0}" -ge 1 ]; }; then\n'
                 '  echo "R431_C_KVFMT_PRESENT_OK (the detector\'s [r43kvfmt] announce x$KVF_C ENGAGED -- THE'
                 ' TAIL-CLASS DISJUNCTION [the launch-6 class-3 re-tell]: the strided=True re-sorted tail x$KVFS_C [the'
                 ' qwen-skin canonicalization class] OR the dim2 AS-HANDED tail x$KVD2_C [the gemma class this boot\'s'
                 ' register recovery did NOT re-sort -- the announce\'s own strided=False form=dim2 bytes, the exact'
                 ' class the old gate\'s FAIL text named; cross-read the banked r394g hand-off record])"\nelse\n'
                 '  echo "R431_C_KVFMT_PRESENT: FAIL (kvfmt=$KVF_C strided=$KVFS_C dim2=$KVD2_C -- the announce ABSENT'
                 ' in the probe boot = the fix\'s detector half never engaged: read the discovery window + the kit-md5'
                 ' preflight)"; GATE_FAIL=$((GATE_FAIL+1))\nfi\n',
                 'the KVFMT gate tail-class disjunction (the launch-6 class-3 re-tell)')
    body = _rep1(body,
                 'if [ "${KVFF_C:-0}" -ge 1 ]; then\n'
                 '  echo "R430_C_FORM_PRESENT_OK (the form=dim1rec tail x$KVFF_C -- the ninth-defect fix\'s'
                 ' canonicalization ENGAGED in the probe cell: the register-time recovery\'s re-sorted dim-1 form'
                 ' admitted through the _nh1 flag + canonicalized back metadata-only)"\nelse\n'
                 '  echo "R430_C_FORM_PRESENT: FAIL (form=dim1rec absent -- the r412 canonicalization never engaged on'
                 ' the probe boot; NOTE a form=dim2 tail with the rest green = the AS-HANDED class [this boot\'s'
                 ' register recovery did NOT re-sort] -- cross-read the banked r394g hand-off record before touching'
                 ' anything)"; GATE_FAIL=$((GATE_FAIL+1))\nfi\n',
                 'if [ "${KVFF_C:-0}" -ge 1 ] || [ "${KVD2_C:-0}" -ge 1 ]; then\n'
                 '  echo "R431_C_FORM_PRESENT_OK (THE TAIL-CLASS DISJUNCTION [the launch-6 class-3 re-tell]:'
                 ' form=dim1rec x$KVFF_C [the ninth-defect fix\'s canonicalization ENGAGED: the register-time'
                 ' recovery\'s re-sorted dim-1 form admitted through the _nh1 flag + canonicalized back metadata-only]'
                 ' OR the dim2 AS-HANDED tail x$KVD2_C [this boot\'s register recovery did NOT re-sort -- the class the'
                 ' old gate\'s own FAIL text named; cross-read the banked r394g hand-off record]; the announce itself'
                 ' [kvfmt x$KVF_C] is the engagement proof either way)"\nelse\n'
                 '  echo "R431_C_FORM_PRESENT: FAIL (neither tail class present -- form=$KVFF_C dim2=$KVD2_C: no'
                 ' [r43kvfmt] announce carried ANY form tail; read the discovery window + $D/bootC.txt)";'
                 ' GATE_FAIL=$((GATE_FAIL+1))\nfi\n',
                 'the FORM gate tail-class disjunction (the launch-6 class-3 re-tell)')
    body = _rep1(body,
                 'EXTHR_OKV_C=0\n'
                 'EXTHR1_C=$(docker exec $CNAME grep "External prefix cache hit rate" /root/serve_full.log 2>/dev/null'
                 ' | grep -v "External prefix cache hit rate: 0.0%" | head -1 || true)\nif [ -n "$EXTHR1_C" ]; then\n'
                 '  EXTHR_OKV_C=1\n'
                 '  echo "R430_C_EXTHR_OK (the external hit rate ticked NON-ZERO under the probe -- the load-side gates'
                 ' NON-VACUOUS: $EXTHR1_C)"\nelse\n'
                 '  echo "R430_C_EXTHR: FAIL (every External prefix cache hit rate line reads 0.0% -- the false-pass'
                 ' law: no external retrieval engaged, every load gate vacuous = RED; read $D/churn_hitrate.txt +'
                 ' $D/load_event_lines.txt)"; GATE_FAIL=$((GATE_FAIL+1))\nfi\n',
                 'EXTHR_OKV_C=0\n'
                 'EXTHR1_C=$(docker exec $CNAME grep "External prefix cache hit rate" /root/serve_full.log 2>/dev/null'
                 ' | grep -v "External prefix cache hit rate: 0.0%" | head -1 || true)\n'
                 'if [ -n "$EXTHR1_C" ]; then EXTHR_OKV_C=1; fi\n'
                 'echo "R431_C_EXTHR_COV (RECORDED mid-leg covariate, never gated -- the churn-window hit-rate read'
                 ' [okv=$EXTHR_OKV_C line=${EXTHR1_C:-none}]; THE GATE RE-SEATED POST-BATTERY at the LOADFAM block over'
                 ' the full corpus [the hit-rate lines tick through the battery: launch 6\'s full log read 27.7% while'
                 ' the churn-window read 0.0%])"\n',
                 'the EXTHR gate retirement (the launch-6 re-site)')
    body = _rep1(body,
                 '# primary record; the docs re-tell reads it verbatim) ----\n',
                 "# primary record; the docs re-tell reads it verbatim -- THE LAUNCH-6\n"
                 "# RE-SITE LAW: this ledger reads the MID-LEG COVARIATE values [the\n"
                 "# loads fire in the warm phase + the battery, POST-census-seat], so\n"
                 "# the SPFIX / round_trip arms route on the churn-window reads and\n"
                 "# NEVER gate; the post-battery primary record is the LOADFAM block's\n"
                 "# loadfam_verdict line + the re-derived canonical variables the\n# verdict terms read) ----\n",
                 'the ledger covariate-seat law re-tell')
    body = _rep1(body,
                 '  SPV="BROKEN (walk_enginecore=${R421_WALK_EC:-NA} walk=${R421_WALK:-NA} nullblk2=${FM2_NULL:-NA}'
                 ' nullblk3=${FM3_NULL:-NA} nz2=${FM2_NZN:-NA}/${FM2_TOT:-NA} nz3=${FM3_NZN:-NA}/${FM3_TOT:-NA} -- the'
                 ' wrong plan or an unhooked walk: read the r421_census line)"\n',
                 '  SPV="BROKEN (walk_enginecore=${R421_WALK_EC:-NA} walk=${R421_WALK:-NA} nullblk2=${FM2_NULL:-NA}'
                 ' nullblk3=${FM3_NULL:-NA} nz2=${FM2_NZN:-NA}/${FM2_TOT:-NA} nz3=${FM3_NZN:-NA}/${FM3_TOT:-NA} -- the'
                 ' wrong plan or an unhooked walk: read the r421_census line; THE COVARIATE-SEAT LAW [the launch-6'
                 ' RE-SITE LAW]: this arm reads the MID-LEG covariates -- the loads fire post-census-seat, so the'
                 ' post-battery primary is the LOADFAM block\'s loadfam_verdict slot_plan term)"\n',
                 'the SPV BROKEN covariate-seat clause')
    body = _rep1(body,
                 '  RTV="UNRESOLVED (the rt census not green: store=$RT_STORE/$FM2_TOT load=$RT_LOAD/$FM3_TOT'
                 ' skip=$RT_SKIP rtfail=$RT_RTF empty=$RT_EMPTY uncounted=$RT_UNF -- no identity verdict over an unread'
                 ' registry)"\n',
                 '  RTV="UNRESOLVED (the rt census not green: store=$RT_STORE/$FM2_TOT load=$RT_LOAD/$FM3_TOT'
                 ' skip=$RT_SKIP rtfail=$RT_RTF empty=$RT_EMPTY uncounted=$RT_UNF -- no identity verdict over an unread'
                 ' registry; THE COVARIATE-SEAT LAW: the mid-leg covariate routing -- the post-battery reads are the'
                 ' LOADFAM block\'s loadfam_verdict rtcount/rtmiss terms)"\n',
                 'the RTV UNRESOLVED covariate-seat clause')
    # the LOADFAM insertion at the TAG_END seat (the block re-derives the
    # canonical variables post-battery so the verdict terms read the
    # full-corpus truth; the authored bytes live in sb.LOADFAM_GEMMA)
    body = _rep1(body,
                 'echo "R430_TAG_END $(date -u +%Y-%m-%dT%H:%M:%SZ) $KTV"\n',
                 'echo "R430_TAG_END $(date -u +%Y-%m-%dT%H:%M:%SZ) $KTV"\n\n' + "".join(sb.LOADFAM_GEMMA),
                 "the post-battery LOADFAM insertion (the launch-6 re-site)")
    # the RED-next RT clause re-tell (id-free needle, byte-derived from the
    # r430 source :4548 -- the RTCOUNT/RTMISS gates re-seated post-battery;
    # the RTLINE class retired with its churn-population seat)
    body = _rep1(body,
                 'the RTCOUNT / RTMISS / RTLINE FAILs = the r425 record [read rt_census + rt_map + the lineage'
                 ' states];',
                 'the R431_C_RTCOUNT / R431_C_RTMISS FAILs (read at the POST-BATTERY LOADFAM seat -- the launch-7'
                 ' re-site) = the full-log registry census broke [read the rt_census_all line + $D/rt_lines_all.txt +'
                 ' $D/rt_map_all.txt: store != fm2 or load != fm3 = a transfer without its registry line [cross-read'
                 ' the fm_census_all line]; skip>0 = a store without a frozen snapshot; rtfail>0 = the capture raised'
                 ' [read the RT-FAIL lines]; empty>0 = an armed transfer with an empty valid set; uncounted>0 = a line'
                 ' form this census cannot read]; the R431_C_RTLINE class RETIRED with its churn-population seat [the'
                 ' R431_C_RTLINE_COV line names the law: the armed-window lineage instrument reads the CHURN pass-1'
                 ' window and the battery stores are DISARMED [rt_p1.on off after churn pass 1], so a full-corpus'
                 ' lineage read would false-red FOREIGN by construction; the battery-side lineage protection rides the'
                 ' kvtag CAPS ladder (judged>=1 + rt=1)];',
                 'the RED-next RT clause re-tell (the launch-7 re-site)')
    # the RED-next markers.txt bracket extension (the corpora line map gains
    # the launch-7 covariate + LOADFAM records; the needle tail bytes carry
    # the id-swap + the lowercase hypotheses swap untouched, count 2 held)
    body = _rep1(body,
                 '+ the R430_TAG_* lines + R430_TAG_END + r430_hypotheses]',
                 '+ the R430_TAG_* lines + R430_TAG_END + the launch-7 covariate + LOADFAM records (the'
                 ' R431_A_CHURNLOAD_COV / R431_A_LOADEQ_COV / R431_A_CHUNKLOAD_COV / R431_C_RTCOUNT_COV /'
                 ' R431_C_RTMISS_COV / R431_C_EXTHR_COV / R431_C_FMGATES_RESEATED / R431_C_RTLINE_COV covariate echoes'
                 ' + the loadfam_census / fm_census_all / rt_census_all / loadfam_verdict lines -- the POST-BATTERY'
                 ' LOADFAM block record over the host-side full corpus) + r430_hypotheses]',
                 'the RED-next markers bracket extension (the launch-7 re-site)')

    # ================= (4) the sentinel-free id swap + the ledger =================
    pre430 = body.count("R430_")
    body = re.sub(r"R430_", "R431_", body)
    if body.count("R430_"):
        prev._fail("the id swap", "R430_ tokens survived: {}".format(body.count("R430_")))
    if body.count("R429_") != 15 or body.count("R428_") != 3:
        prev._fail("the id swap",
                   "the carried pins diverged: R429_={} (want 15: the tagproof marker x3"
                   " + the ladder arm env x12), R428_={} (want 3: the mxproof marker)"
                   .format(body.count("R429_"), body.count("R428_")))
    body = _rep_n(body, "r430_hypotheses", "r431_hypotheses", 2, "the hypothesis ledger path")
    report.append("R431_ID_SWAP_OK pre_swap_R430_={} post_swap_R429_={} post_swap_R428_={}"
                  .format(pre430, body.count("R429_"), body.count("R428_")))

    # the verdict lane terms (both verdict lines carry the same fragments)
    body = _rep_n(body, text.V_LANE_OLD, text.V_LANE_NEW, 2, "the verdict lane term")
    body = _rep_n(body, text.V_REG_OLD, text.V_REG_NEW, 2, "the verdict reg term")
    body = _rep_n(body, text.V_HM_OLD, text.V_HM_NEW, 2, "the verdict walk term")
    body = _rep_n(body, text.V_MTP_OLD, text.V_MTP_NEW, 2, "the verdict mtp term")

    # ================= (4b) the launch-6 verdict-term seats =================
    # the re-sited load family feeds the verdict terms: the loads_all term
    # carries the post-battery full-corpus load count (the canonical
    # LOADS2 re-derived at the LOADFAM block; the loads_c covariate stays),
    # and the KVFMT/FORM terms gain STRIDED_C + DIM2_C (the tail-class
    # disjunction the presence gates now read). M1 before M2: the GREEN
    # fragment is the longer one and would double-match after the RED
    # gains its STRIDED_C + DIM2_C terms.
    body = _rep1(body, "loads_c=${LOADS2_C:-NA}_churn_cum_c=",
                 "loads_c=${LOADS2_C:-NA}_loads_all=${LOADS2:-NA}_churn_cum_c=",
                 "the GREEN verdict loads_all term")
    body = _rep1(body, "loads_c=${LOADS2_C:-NA} KVFMT_C=",
                 "loads_c=${LOADS2_C:-NA}_loads_all=${LOADS2:-NA} KVFMT_C=",
                 "the RED verdict loads_all term")
    body = _rep1(body, "KVFMT_C=${KVF_C:-NA}_STRIDED_C=${KVFS_C:-NA}_FORM_C=",
                 "KVFMT_C=${KVF_C:-NA}_STRIDED_C=${KVFS_C:-NA}_DIM2_C=${KVD2_C:-NA}_FORM_C=",
                 "the GREEN verdict KVFMT dim2 term")
    body = _rep1(body, "KVFMT_C=${KVF_C:-NA}_FORM_C=",
                 "KVFMT_C=${KVF_C:-NA}_STRIDED_C=${KVFS_C:-NA}_DIM2_C=${KVD2_C:-NA}_FORM_C=",
                 "the RED verdict KVFMT dim2 term")

    # ================= (4a) the adapter re-tells (the launch-2 fix round)
    # Every carried seat that names the live-bind artifact re-tells from
    # the r429 name to the r431 name (the bytes moved: the r429 patch +
    # THE r431 multi-head LBNHC view branch), the staging prose extends,
    # and the ADAPTER_PATCH_MD5 pin moves to the r431 bytes. The carried
    # body holds the "the "-prefixed phrase at FIVE seats; the SIXTH body
    # seat is the SPLIT-ACROSS-LINES form (the source's MXPROOF comment
    # breaks mid-phrase: the prior line ends "...over the" and the seat
    # line reads "# r429-patched adapter's two connector" -- the plain
    # replace never sees "the r429-patched adapter" there, so the bare
    # seat gets its own _rep1; the first --measure caught exactly this
    # class); the source's own seventh seat rides its head comment,
    # which dies with the r430 head at the body slice; HEAD_A's authored
    # vehicle seat (gt31) carries the sixth "the "-form occurrence into
    # the final runner.
    _adap_n = body.count("the r429-patched adapter")
    if _adap_n != 5:
        prev._fail("the adapter phrase re-tell",
                   "the carried body holds the phrase {}x (want 5)".format(_adap_n))
    body = body.replace("the r429-patched adapter", "the r431-patched adapter")
    if body.count("the r429-patched adapter") or \
            body.count("the r431-patched adapter") != _adap_n:
        prev._fail("the adapter phrase re-tell", "the swap lost or duplicated a seat")
    body = _rep1(body, "# r429-patched adapter's two connector",
                 "# r431-patched adapter's two connector",
                 "the adapter phrase re-tell (the bare continuation seat)")
    if body.count("r429-patched adapter"):
        prev._fail("the adapter phrase re-tell",
                   "a stale r429-patched adapter form survives the swaps")
    body = _rep1(body,
                 "ADAPTER_PATCH=$R/r429/vllm_v1_adapter.py  # THE r429-PATCHED ADAPTER",
                 "ADAPTER_PATCH=$R/r429/vllm_v1_adapter.py  # THE r431-PATCHED ADAPTER",
                 "the adapter staging label")
    body = _rep1(body,
                 "                        # adapter + the engine KV-dtype identity tag\n"
                 "                        # funnel); bound over the installed adapter\n",
                 "                        # adapter + the engine KV-dtype identity tag\n"
                 "                        # funnel + the r431 multi-head LBNHC view\n"
                 "                        # branch); bound over the installed adapter\n",
                 "the adapter staging prose")
    body = _rep1(body, "ADAPTER_PATCH_MD5=" + gs29.ADAPTER_MD5 + "\n",
                 "ADAPTER_PATCH_MD5=" + ADAPTER_MD5_R431 + "\n",
                 "the runner adapter pin")
    _adap_consts = dict(gs29.CONST_RE.findall(body))
    if _adap_consts.get("ADAPTER_PATCH_MD5") != ADAPTER_MD5_R431:
        prev._fail("the runner adapter pin",
                   "post-swap ADAPTER_PATCH_MD5={!r} != the r431 pin (two readers, "
                   "one pin: the ship's check_md5 seat + this row)".format(
                       _adap_consts.get("ADAPTER_PATCH_MD5")))
    report.append("R431_ADAPTER_RETELL_OK carried_phrase={} bare_seat=1 pin={}".format(
        _adap_n, ADAPTER_MD5_R431))

    # ================= (5) the post-swap seats =================
    body = prev.lrep(body, text.BEGIN_OLD_PREFIX, text.BEGIN, "the leg banner")
    body = _rep1(body, text.NEXT_GREEN_DELIV_OLD, text.NEXT_GREEN_DELIV_NEW,
                 "the green deliverables prose")
    body = _rep1(body, text.NEXT_GREEN_TAIL_OLD, text.NEXT_GREEN_TAIL_NEW,
                 "the green tail prose")
    body = _rep1(body, text.NEXT_RED_CORPORA_OLD, text.NEXT_RED_CORPORA_NEW,
                 "the red corpora prose")
    # the extended red-decomposition span [head .. tail)
    if body.count(text.NEXT_RED_DECOMP_OLD) != 1:
        prev._fail("the red decomposition prose",
                   "the head occurs {}x (want 1)".format(body.count(text.NEXT_RED_DECOMP_OLD)))
    i0 = body.index(text.NEXT_RED_DECOMP_OLD)
    i1 = body.index(text.NEXT_RED_DECOMP_OLD_TAIL, i0)
    if i1 <= i0:
        prev._fail("the red decomposition prose", "the tail precedes the head")
    body = body[:i0] + text.NEXT_RED_DECOMP_NEW + body[i1:]
    if body.count(text.NEXT_RED_CHUNK_OLD_HEAD) != 1:
        prev._fail("the red chunk prose",
                   "the head occurs {}x (want 1)".format(body.count(text.NEXT_RED_CHUNK_OLD_HEAD)))
    i0 = body.index(text.NEXT_RED_CHUNK_OLD_HEAD)
    i1 = body.index(text.NEXT_RED_CHUNK_OLD_TAIL, i0)
    if i1 <= i0:
        prev._fail("the red chunk prose", "the tail precedes the head")
    body = body[:i0] + text.NEXT_RED_CHUNK_NEW + body[i1:]
    body = _rep1(body, "an R431_SERVESCRIPT_REFUSED = the serve build [the r429 chain",
                 "an R431_SERVESCRIPT_REFUSED = the serve build [the r431 chain",
                 "the red serve prose")
    body = _rep1(body, text.GREEN_MXPOS_CLAUSE_OLD, text.GREEN_MXPOS_CLAUSE_NEW,
                 "the green mxpos clause")

    # ================= (6) the quote law =================
    gs29.quote_law(body, report)

    # ================= (7) the head assembly + build_ship =================
    head = base.fill(text.HEAD_A, {"SRC_MD5": SRC_MD5, "LAUNCH": LAUNCH}, set()) + text.HEAD_B
    runner = "#!/bin/bash\n" + head + body
    ship, runner_md5 = build_ship(stext, runner)

    oracle_v2 = gs27._oracle_text()
    raw_extra = [text.HEAD_A, text.HEAD_B, text.BEGIN, text.SHIP_INTRO,
                 text.NEXT_GREEN_DELIV_NEW, text.NEXT_GREEN_TAIL_NEW,
                 text.NEXT_RED_CORPORA_NEW, text.NEXT_RED_DECOMP_NEW,
                 text.NEXT_RED_CHUNK_NEW, text.GREEN_MXPOS_CLAUSE_NEW,
                 sb.SIXENG_CENSUS, sb.R421_GATES_GEMMA, sb.FM_GATES_GEMMA,
                 sb.MX_GATES_GEMMA, sb.CAPS_GATE_GEMMA, sb.BOOTINV_PERPOOL,
                 sb.MTPVACUITY, sb.CHUNK_READ_GEMMA, sb.CHUNK_GATE_GEMMA,
                 sb.CHUNK_LOAD_GEMMA, sb.LOADFAM_GEMMA, GEMMA_LANE_BLOCK, MTPN_NEW, PASSN_NEW,
                 SERVE_COMMENT_NEW, GDM_BLOCK, TEMPLATE_BLOCK, PLE_NOTE,
                 ENV_NEW, serve_pin_new, gemma_pin_block, oracle_v2]

    report.append("R431_DERIVE_BODY_OK carried={} body={} runner_md5={}"
                  .format(len(carried), len(body), runner_md5))
    report.append("R431_DERIVE_OK runner={} ship={} serve_md5={} bak_md5={}"
                  .format(OUT_REL, SHIP_OUT_REL, serve_md5, bak_md5))
    return {"runner": runner, "ship": ship, "md5": runner_md5, "carried": carried,
            "report": report, "raw_extra": raw_extra, "oracle_v2": oracle_v2,
            "serve_md5": serve_md5, "bak_md5": bak_md5}


def build_ship(stext, runner):
    """THE SHIP: the r430 ship source -> the r431 gemma ship (the header
    wholesale + the seat re-tells + the twelve-file law + both
    witnesses).  -> (the ship text, the emitted runner md5)."""
    runner_md5 = hashlib.md5(runner.encode()).hexdigest()
    # the r431-patched adapter (the launch-2 fix round: the r429 patch +
    # the multi-head LBNHC view branch; NOT the installed kit bytes)
    adapter_md5 = ADAPTER_MD5_R431
    s = stext

    # the header: [top .. the first vehicle bullet) -> the r431 intro (its
    # own shebang; the r430's duplicated-prose artifact at the source's
    # :6-8 dies with the block it sat in).  THE VEHICLE BULLETS CARRY --
    # every vehicle byte-identical to the r429 chain's own, their
    # R429_TAGPROOF_OK / R428_MXPROOF_OK / VLLM_ARC_R429_LADDER markers
    # are the census the id swap below asserts
    if s.count("#   - THE r429 probe overlay (") != 1:
        prev._fail("the ship header", "the first vehicle bullet occurs {}x (want 1)"
                   .format(s.count("#   - THE r429 probe overlay (")))
    s = text.SHIP_INTRO + s[s.index("#   - THE r429 probe overlay ("):]

    # the intro's own @@SHIP_SRC_MD5@@ seat (the fill law: no placeholder
    # survives the emit) + the banner re-tell (the body's ONE stale-face
    # line: the r430 lane-axis banner is this leg's provenance, not its
    # face -- the first measure caught it riding verbatim)
    s = _rep1(s, "@@SHIP_SRC_MD5@@", SHIP_SRC_MD5, "the ship source md5 fill")
    s = _rep1(
        s,
        'echo "== r430 lmc-matrix ship (the r429 chain\'s own vehicles byte-identical '
        '[the r429 overlay + the r429-patched adapter + the r427 vehicle + the r416 '
        'control + the FOUR offline proofs] + the r430 runner [the r429 derivation + '
        'THE LANE AXIS: the qwen4 MX packed lanes at ARC_LMC=1 -- ONE lane per launch, '
        'the fp8_e4m3 lane r429\'s own banked GREEN])"\n',
        'echo "== r431 gemma-lmc ship (the r429 chain\'s own vehicles byte-identical '
        '[the r429 overlay + the r431-patched adapter + the r427 vehicle + the r416 '
        'control + the FOUR offline proofs] + the r431 runner [the r430 derivation '
        'carried VERBATIM + THE GEMMA FACE: gemma4-31b the m8g champion lane FIXED '
        'at kv=mxfp8 native + ARC_LMC=1 + ARC_SPEC=0, the r396 per-group assembly\'s '
        'FIRST LIVE TEST -- six LMC engines, the page equality 64x8x528 == '
        '128x2x1056 == 270336 B (the LIVE per-rank announce, the launch-2 '
        'conviction), MTP structurally absent -- no spec decoding this '
        'leg] + THE r431 GEMMA EXTENSION OVERLAY shipped to /root/build/r431/)"\n',
        "the ship banner")

    # the r431 gemma extension overlay's own bullet (the ONE new vehicle,
    # seated beside the adapter bullet it extends)
    gemma_bullet = (
        "#   - THE r431 GEMMA EXTENSION OVERLAY (tools/ar/r431_overlays/\n"
        "#     r431_gemma_probe_det.py: DERIVED by tools/ar/r431_overlay_block.py\n"
        "#     from the committed r429 vehicle + the r396 per-group assembly\n"
        "#     law -- the per-pool [fmreg] announce + the per-store-event\n"
        "#     [fmcap1] record; the cell-C bind rides the serve script's\n"
        "#     ARC_PD_LMCDIAG_DET knob, the gemma env block pointing it at\n"
        "#     $R/r431/; INERT unless VLLM_ARC_R431_GEMMA=1 -- the arm\n"
        "#     crosses docker exec only through the build's own passthrough\n"
        "#     line [tools/ar/r431_serve_delta.sh applied it BEFORE this\n"
        "#     ship]) -- container-layer bind, the image bytes never\n"
        "#     touched; the runner's GDM preflight gate checks its md5\n"
    )
    s = _rep1(s, "#   - THE KVTAG LADDER's offline CPU proof (r429_tagproof.py: the same\n",
              gemma_bullet + "#   - THE KVTAG LADDER's offline CPU proof (r429_tagproof.py: the same\n",
              "the gemma overlay bullet")

    # the derived-runner bullet re-told
    s = _rep1(s,
              "#   - the derived runner (r430_lmc_matrix_p74t.sh, the r429 derivation:\n"
              "#     the r429 chain carried VERBATIM [the churn cell + the r421 slot-plan\n"
              "#     gates + the FM census + the round-trip census + the warm trigger +\n"
              "#     the chunk-plan gate + the battery v2 + THE MX CENSUS v2 + THE KVTAG\n"
              "#     LADDER] + THE r430 DELIVERABLE [the lane axis: ONE KV-dtype lane\n"
              "#     per invocation -- mxfp8 | mxk8v4 | mxfp4, the FIRST MX packed-row\n"
              "#     ARC_LMC=1 boots on the qwen4 lane; the lane-form gates + THE\n"
              "#     BOOT-INV ROW-WIDTH TRIAD + THE F2 SCALE-COVERAGE RECORD; the\n"
              "#     stale-container law, FOUR offline proof preflights] -- ONE\n"
              "#     verdict per lane)\n",
              "#   - the derived runner (r431_gemma_lmc_p74t.sh, the r430 derivation: the\n"
              "#     r430 chain carried VERBATIM [the churn cell + the FM census + the\n"
              "#     round-trip census + the warm trigger + the chunk-plan gate + the\n"
              "#     battery v2 + the KVTAG LADDER] + THE r431 DELIVERABLE [the gemma\n"
              "#     face: gemma4-31b, the m8g champion lane FIXED at kv=mxfp8 native +\n"
              "#     dtype float16 + ARC_SPEC=0 [MTP structurally absent]; the r396\n"
              "#     per-group assembly's FIRST LIVE TEST [six LMC engines, the page\n"
              "#     equality 64x8x528 == 128x2x1056 == 270336 B -- the LIVE per-rank\n"
              "#     announce, corrected by the launch-2 conviction]; the per-page BOOT-INV\n"
              "#     census; the MTPVACUITY + dense-walk absent-class gates; the\n"
              "#     stale-container law, FOUR offline proof preflights + the GDM gemma\n"
              "#     overlay gate] -- ONE verdict, the legdir WHOLE)\n",
              "the derived-runner bullet")

    # the maker cite re-told (the r431 maker over the tracked r430 ship tool)
    s = _rep1(s,
              "# DERIVED, NEVER HAND-EDITED: this file too is the output of\n"
              "# tools/ar/r430_make_runner.py (over the tracked r429 ship tool, md5\n"
              "# 2d97822869ace914d5952bbe49e93b48) -- the runner md5 pin below is computed from the\n"
              "# EMITTED runner bytes, never typed; the derivation diff ships at\n"
              "# tools/ar/r430_overlays/DERIVATION-r430_ship_lmc_matrix.sh.diff\n",
              "# DERIVED, NEVER HAND-EDITED: this file too is the output of\n"
              "# tools/ar/r431_make_runner.py (over the tracked r430 ship tool, md5\n"
              "# " + SHIP_SRC_MD5 + ") -- the runner md5 pin below is computed from the\n"
              "# EMITTED runner bytes, never typed; the derivation diff ships at\n"
              "# tools/ar/" + DIFF_SHIP_REL.split("tools/ar/", 1)[1] + "\n",
              "the maker cite")

    # the REFUSES prose (twelve files + the r431 build law)
    s = _rep1(s, "The ship REFUSES unless: the eleven files",
              "The ship REFUSES unless: the twelve files", "the refuses count")
    s = _rep1(s,
              "# serve build is byte-verified in place (the r429 build: the r386\n"
              "# build + the two r429 passthroughs -- tools/ar/r429_serve_delta.sh\n"
              "# applies it BEFORE this ship; NEVER re-shipped)",
              "# serve build is byte-verified in place (the r431 build: the r429\n"
              "# build + the ONE gemma passthrough -- tools/ar/r431_serve_delta.sh\n"
              "# applies it BEFORE this ship; NEVER re-shipped)",
              "the refuses serve prose")
    s = _rep1(s,
              "#   (the serve build gate below verifies the r429 build IN PLACE --\n"
              "#   applied at the r429 leg; run tools/ar/r429_serve_delta.sh ONLY\n"
              "#   if that gate refuses)",
              "#   (the serve build gate below verifies the r431 build IN PLACE --\n"
              "#   applied before this leg; run tools/ar/r431_serve_delta.sh ONLY\n"
              "#   if that gate refuses)",
              "the serve note")
    s = _rep1(s, "#   ARC_RIG=<user>@<rig-host> tools/ar/r430_ship_lmc_matrix.sh\n",
              "#   ARC_RIG=<user>@<rig-host> tools/ar/" + SHIP_OUT_REL.split("tools/ar/", 1)[1] + "\n",
              "the ship's own invocation")

    # the launch block re-told (NO argv; the whole legdir; the gemma verdict)
    s = _rep1(s,
              "# Then the LAUNCH in a SEPARATE ssh call (the ssh-ship-race law; the\n"
              "# ship and the launch are never one call) -- ONE command, stdin from\n"
              "# /dev/null, the & binds to nohup setsid alone (never over a whole\n"
              "# &&-list):\n"
              "#   ssh <user>@<rig-host> 'nohup setsid bash /root/build/r430_lmc_matrix_p74t.sh mxfp8 >"
              " /root/build/p77_r430_lmc_mxfp8/leg.log 2>&1 < /dev/null &' < /dev/null\n"
              "#   (the lane is the argv: mxfp8 | mxk8v4 | mxfp4, ONE lane per\n"
              "#   launch -- never a second leg while one is live; the log dirs\n"
              "#   for all three lanes are pre-made by this ship [the\n"
              "#   launch-window law]; poll\n"
              "#   /root/build/p77_r430_lmc_<lane>/leg.log for R430_LMC_VERDICT;\n"
              "#   the EXIT-trap W14 CLEAN restore fires at the runner's close-out)\n"
              "#   (a HARD STOP -- R430_W14_STOP: FAIL [W14 still running or host port\n"
              "#   8000 still held after the stop] or R430_C_IDENTITY: FAIL [the port's\n"
              "#   responder is not this leg's own live EngineCore] -- ends the leg\n"
              "#   BEFORE the verdict line; the leg log's last line is the trap's\n"
              "#   W14_RESTORE rc=; fix the chain, re-leg)\n",
              "# Then the LAUNCH in a SEPARATE ssh call (the ssh-ship-race law; the\n"
              "# ship and the launch are never one call) -- ONE command, stdin from\n"
              "# /dev/null, the & binds to nohup setsid alone (never over a whole\n"
              "# &&-list):\n"
              "#   ssh <user>@<rig-host> 'nohup setsid bash " + RUNNER_SH
              + " > " + LEGDIR_BASE + "/leg.log 2>&1 < /dev/null &' < /dev/null\n"
              "#   (NO argv: the lane IS the certified m8g champion face, FIXED at\n"
              "#   kv=mxfp8 native; never a second leg while one is live; the log\n"
              "#   dir is pre-made by this ship [the launch-window law]; poll\n"
              "#   " + LEGDIR_BASE + "/leg.log for R431_LMC_VERDICT;\n"
              "#   the EXIT-trap W14 CLEAN restore fires at the runner's close-out)\n"
              "#   (a HARD STOP -- R431_W14_STOP: FAIL [W14 still running or host port\n"
              "#   8000 still held after the stop] or R431_C_IDENTITY: FAIL [the port's\n"
              "#   responder is not this leg's own live EngineCore] -- ends the leg\n"
              "#   BEFORE the verdict line; the leg log's last line is the trap's\n"
              "#   W14_RESTORE rc=; fix the chain, re-leg)\n",
              "the launch block")

    # the constants: LEGDIR, DST431, the GEMMAOVERLAY pins
    s = _rep1(s, "LEGDIR=/root/build/p77_r430_lmc\n", "LEGDIR=" + sb.GEMMA_LEGDIR + "\n",
              "the legdir pin")
    s = _rep1(s, "DST429=/root/build/r429\n", "DST429=/root/build/r429\nDST431=/root/build/r431\n",
              "the dst431 pin")
    # the fill needle reads the r430 SHIP SOURCE's carried pin (gs29's,
    # the r429 bytes) -- the fill moves it to the r431 pin and appends the
    # gemma overlay pins (the launch-2 fix round: the adapter bytes moved)
    s = _rep1(s, "ADAPTER_MD5=" + gs29.ADAPTER_MD5 + "\n",
              "ADAPTER_MD5=" + adapter_md5 + "\n"
              "GEMMAOVERLAY=tools/ar/r431_overlays/r431_gemma_probe_det.py\n"
              "GEMMAOVERLAY_MD5=" + sb.GEMMA_DET_MD5 + "\n",
              "the gemma overlay pins")

    # the launch echo (its own seat: the lane argv dies here, then the
    # runname rep_n lands on the remaining four sites)
    s = _rep1(s,
              "echo \"  ssh <user>@<rig-host> 'nohup setsid bash /root/build/r430_lmc_matrix_p74t.sh mxfp8 >"
              " ${LEGDIR}_mxfp8/leg.log 2>&1 < /dev/null &' < /dev/null\"",
              "echo \"  ssh <user>@<rig-host> 'nohup setsid bash " + RUNNER_SH
              + " > ${LEGDIR}/leg.log 2>&1 < /dev/null &' < /dev/null\"",
              "the launch echo")
    s = _rep_n(s, "r430_lmc_matrix_p74t.sh", "r431_gemma_lmc_p74t.sh", 4, "the runner runname")

    # the md5 pins (post-emit: RUNNER_MD5 computed; the serve pins from sb)
    s = prev.lrep(s, "RUNNER_MD5=",
                 "RUNNER_MD5=" + runner_md5 + "  # the computed EMITTED runner md5 (never typed)",
                 "the runner md5 pin")
    s = prev.lrep(s, "SERVE_MD5=", "SERVE_MD5=" + sb.SERVE_MD5_GEMMA + "   # the rig-side r431 build pin",
                 "the serve md5 pin")
    s = prev.lrep(s, "SERVE_BAK_MD5=",
                 "SERVE_BAK_MD5=" + sb.SERVE_BAK_MD5_GEMMA + "  # the rig-side r429 backup (.r429bak)",
                 "the serve-bak md5 pin")

    # the twelve-file law: the loop + the banner + the check_md5 insert
    s = _rep1(s, "# the eleven shipped/plumbed files TRACKED-COMMITTED-CLEAN: ls-files",
              "# the twelve shipped/plumbed files TRACKED-COMMITTED-CLEAN: ls-files",
              "the committed-clean prose")
    s = _rep1(s, '"$ADAPTER" "$RUNNER" tools/ar/r430_ship_lmc_matrix.sh; do',
              '"$ADAPTER" "$GEMMAOVERLAY" "$RUNNER" tools/ar/' + SHIP_OUT_REL.split("tools/ar/", 1)[1] + "; do",
              "the committed-clean loop")
    s = _rep1(s, 'check_md5 "$ADAPTER" "$ADAPTER_MD5" "the patched adapter"\n',
              'check_md5 "$ADAPTER" "$ADAPTER_MD5" "the patched adapter"\n'
              'check_md5 "$GEMMAOVERLAY" "$GEMMAOVERLAY_MD5" "the r431 gemma extension overlay"\n',
              "the gemma overlay check")

    # the rig-state gates: the pgrep + the live-leg refusal + the serve law
    s = _rep1(s, "pgrep -fc '[r]430_lmc_matrix_p74t.sh'",
              "pgrep -fc '[r]431_gemma_lmc_p74t.sh'", "the live-leg pgrep")
    s = _rep1(s, "(an r430 runner process is live)", "(an r431 runner process is live)",
              "the live-leg refusal")
    s = _rep1(s,
              "R430_SERVE_REFUSED (the rig's serve_arc_b70.sh md5 '$RSV' != the r429 build $SERVE_MD5 -- run"
              " tools/ar/r429_serve_delta.sh BEFORE this ship [the r386 build + the two r429 passthroughs]; never ship"
              " the repo's r372-lineage copy over it)",
              "R430_SERVE_REFUSED (the rig's serve_arc_b70.sh md5 '$RSV' != the r431 build $SERVE_MD5 -- run"
              " tools/ar/r431_serve_delta.sh BEFORE this ship [the r429 build + the ONE gemma passthrough]; never ship"
              " the repo's r372-lineage copy over it)",
              "the serve refusal prose")
    s = _rep1(s, "md5sum /root/build/serve_arc_b70.sh.r386bak",
              "md5sum /root/build/serve_arc_b70.sh.r429bak", "the rbak line")
    s = _rep1(s,
              "R430_SERVE_BAK_REFUSED (the rig's .r386bak md5 '$RBAK' != $SERVE_BAK_MD5 -- the restore path must stay"
              " byte-exact)",
              "R430_SERVE_BAK_REFUSED (the rig's .r429bak md5 '$RBAK' != $SERVE_BAK_MD5 -- the restore path must stay"
              " byte-exact)",
              "the rbak prose")
    s = _rep1(s,
              "R430_SERVE_FORM_OK (the rig's serve_arc_b70.sh == the r429 build $SERVE_MD5 [the r386 build + the two"
              " default-identical r429 passthroughs -- the runner counts both FORMs] + the r386 backup restorable @"
              " $SERVE_BAK_MD5 -- VERIFIED IN PLACE, never re-shipped)",
              "R430_SERVE_FORM_OK (the rig's serve_arc_b70.sh == the r431 build $SERVE_MD5 [the r429 build + the ONE"
              " gemma passthrough -- the runner counts all three FORMs] + the r429 backup restorable @ $SERVE_BAK_MD5"
              " -- VERIFIED IN PLACE, never re-shipped)",
              "the serve form ok prose")

    # the ship section: the mkdir (the whole legdir), the scp + the verify
    # inserts, the SHIP_MD5_OK + the NEXT echo
    s = _rep1(s, "mkdir -p $DST $DST427 $DST428 $DST429 ${LEGDIR}_mxfp8 ${LEGDIR}_mxk8v4 ${LEGDIR}_mxfp4",
              "mkdir -p $DST $DST427 $DST428 $DST429 $DST431 $LEGDIR", "the mkdir")
    s = _rep1(s, 'scp -q "$REPO/$TAGPROOF" "$RIG:$DST429/r429_tagproof.py"\n',
              'scp -q "$REPO/$TAGPROOF" "$RIG:$DST429/r429_tagproof.py"\n'
              'scp -q "$REPO/$GEMMAOVERLAY" "$RIG:$DST431/r431_gemma_probe_det.py"\n',
              "the gemma scp")
    s = _rep1(s,
              'R=$(ssh "$RIG" "md5sum $DST429/r429_tagproof.py | cut -d\' \' -f1" < /dev/null)\n'
              '[ "$R" = "$TAGPROOF_MD5" ] \\\n'
              '  || { echo "R430_SHIP_MD5_MISMATCH r429_tagproof.py rig=$R local=$TAGPROOF_MD5"; exit 1; }\n',
              'R=$(ssh "$RIG" "md5sum $DST429/r429_tagproof.py | cut -d\' \' -f1" < /dev/null)\n'
              '[ "$R" = "$TAGPROOF_MD5" ] \\\n'
              '  || { echo "R430_SHIP_MD5_MISMATCH r429_tagproof.py rig=$R local=$TAGPROOF_MD5"; exit 1; }\n'
              'R=$(ssh "$RIG" "md5sum $DST431/r431_gemma_probe_det.py | cut -d\' \' -f1" < /dev/null)\n'
              '[ "$R" = "$GEMMAOVERLAY_MD5" ] \\\n'
              '  || { echo "R430_SHIP_MD5_MISMATCH r431_gemma_probe_det.py rig=$R local=$GEMMAOVERLAY_MD5"; exit 1;'
              ' }\n',
              "the gemma verify")
    s = _rep1(s,
              'echo "R430_SHIP_MD5_OK (10 files: the r429 overlay $TAGOVERLAY_MD5 + the tag proof $TAGPROOF_MD5 + the'
              ' patched adapter $ADAPTER_MD5 + the r427 overlay $MXOVERLAY_MD5 + the mx proof $MXPROOF_MD5 + the r424'
              ' overlay $OVERLAY_MD5 + the r416 control $R416_MD5 + the r420 proof $PROOF_MD5 + the rt proof'
              ' $RTPROOF_MD5 + the runner $RUNNER_MD5)"',
              'echo "R430_SHIP_MD5_OK (11 files: the r429 overlay $TAGOVERLAY_MD5 + the tag proof $TAGPROOF_MD5 + the'
              ' patched adapter $ADAPTER_MD5 + the r431 gemma extension overlay $GEMMAOVERLAY_MD5 + the r427 overlay'
              ' $MXOVERLAY_MD5 + the mx proof $MXPROOF_MD5 + the r424 overlay $OVERLAY_MD5 + the r416 control'
              ' $R416_MD5 + the r420 proof $PROOF_MD5 + the rt proof $RTPROOF_MD5 + the runner $RUNNER_MD5)"',
              "the ship md5 ok")
    s = _rep1(s,
              "poll the launched lane's ${LEGDIR}_<lane>/leg.log [mxfp8 | mxk8v4 | mxfp4] for R430_LMC_VERDICT",
              "poll ${LEGDIR}/leg.log for R431_LMC_VERDICT", "the next-echo poll")

    # ---- THE SHIP ID SWAP (sentinel-free, the same pattern as the runner) ----
    s = re.sub(r"R430_", "R431_", s)
    if s.count("R430_"):
        prev._fail("the ship id swap", "R430_ tokens survived: {}".format(s.count("R430_")))
    if s.count("R429_") != 2 or s.count("R428_") != 1:
        prev._fail("the ship id swap",
                   "the carried pins diverged: R429_={} (want 2: the tagproof + ladder"
                   " markers in the vehicle bullets), R428_={} (want 1: the mxproof"
                   " marker)".format(s.count("R429_"), s.count("R428_")))

    # ---- WITNESS 1 -- THE LAUNCH-WINDOW LAW (three readers of ONE payload) ----
    hl = [ln for ln in s.split("\n") if ln.startswith("#   ssh <user>@<rig-host> 'nohup setsid")]
    sl = [ln for ln in s.split("\n") if ln.startswith(base.LAUNCH_ECHO_PREFIX)]
    rhl = [ln for ln in runner.split("\n") if ln.startswith("#   ssh <user>@<rig-host> 'nohup setsid")]
    if len(hl) != 1 or len(sl) != 1 or len(rhl) != 1:
        prev._fail("the launch window",
                   "comment={} echo={} runner={} (want 1/1/1)".format(len(hl), len(sl), len(rhl)))
    payload = sl[0][sl[0].index('"') + 1:sl[0].rindex('"')]
    if not payload.startswith("  "):
        prev._fail("the launch window", "the payload lost its 2-space lead: {!r}".format(payload[:40]))
    want = "#   " + payload[2:].replace("${LEGDIR}", LEGDIR_BASE)
    if hl[0] != want:
        prev._fail("the launch window",
                   "the ship's launch comment != the echo payload:\n  {}\n  {}".format(hl[0], want))
    if rhl[0] != want:
        prev._fail("the launch window",
                   "the runner's header launch comment != the echo payload:\n  {}\n  {}".format(rhl[0], want))

    # ---- WITNESS 2 -- THE RUNNER_SH THREE-WAY (pin == scp == LAUNCH) ----
    pin = [ln for ln in runner.split("\n") if ln.startswith("RUNNER_SH=")]
    scp_l = [ln for ln in s.split("\n") if ln.startswith('scp -q "$REPO/$RUNNER" ')]
    if len(pin) != 1 or len(scp_l) != 1:
        prev._fail("the runner-sh witness",
                   "pin={} scp={} (want 1/1)".format(len(pin), len(scp_l)))
    pin_path = pin[0].split()[0].split("=", 1)[1]
    scp_path = scp_l[0].split('"')[-2].split(":", 1)[1]
    if pin_path != RUNNER_SH or scp_path != RUNNER_SH:
        prev._fail("the runner-sh witness",
                   "pin={} scp={} want={}".format(pin_path, scp_path, RUNNER_SH))
    if not LAUNCH.startswith("nohup setsid bash " + RUNNER_SH + " "):
        prev._fail("the runner-sh witness",
                   "the LAUNCH does not start with the pinned path: {!r}".format(LAUNCH[:80]))

    return s, runner_md5
