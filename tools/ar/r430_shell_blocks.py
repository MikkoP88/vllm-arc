#!/usr/bin/env python3
"""r430 -- the runner's r430 shell blocks (THE QWEN4 PER-LANE LMC MATRIX).

The r429 census machinery rides BYTE-IDENTICAL in the source runner's own
bytes (the kvtag census body + KV_FUNC + KV_MAIN + the eight gates + the
boot gate + the four proof blocks): the splice swaps the leg id R429_ ->
R430_ wholesale under the SENTINEL law (the proof markers' own identities
+ the overlay's own arm env VLLM_ARC_R429_LADDER + the rig serve build's
r429-delta prose survive the swap; the vehicles, the proofs, the patched
adapter and the serve build are ALL byte-identical to r429's -- no new
vehicle this leg). The NEW bytes this module authors:

  LANE_ARG     the lane-argument block (the matrix axis: ONE KV-dtype
               lane per invocation; the fp8_e4m3 lane is r429's own
               banked GREEN verdict, never re-run here; the expected
               packed-slot constants are the BANKED QSA construction
               records -- r375 mxfp8 528/33792 + r376 mxk8v4 400/25600
               + r377a mxfp4 272/17408; law 6: every expected form
               cites its bank)
  LANE_GATES   the lane-form gates: the KNOBS render (the lane reached
               the engine args), the serve tool's own explicit
               ARC_LMC=1 NOTE line (the MX auto-off posture overridden
               -- the r249-repealed legality + the r176 perf posture
               both on the record), the QSA packed-row construction
               record x2 TP ranks EXACT; then THE BOOT-SEAT ANNOUNCE
               CAPTURE (diagnostic ONLY, never a gate: the [fmreg]
               announce is a FIRST-STORE event [_FM_REG_SAID, once per
               process] -- the fp8 lanes store at the boot probe, the
               MX lanes first store at the pass-1 chunk window, so the
               r430 mxfp8 bank's boot-seat census read tot=0 and
               false-red'd a CLEAN engine; the capture banks what the
               boot window holds, either posture legible)
  LANE_BOOTINV_LATE
               THE r430 BOOT-INV ROW-WIDTH TRIAD seated POST-FIRST-STORE
               (the r248 triage law as a standing gate on every LMC
               lane): the image's OWN mx_layout slot_bytes read LIVE
               in-container (the F2 record at the boot seat), the QSA
               construction record's slot_bytes, and every [fmreg]
               announce's strides[1] -- the row IS strides[1] on the
               observed fp8-element pool view (the r430 mxfp8 bank's own
               announce: both ranks strides=(7096320, 528, 264, 1),
               strides[1]=528 == slot_bytes; the r429 fp8 form
               (6893568, 512, 256, 1), strides[1]=512 -- the law holds
               on BOTH lane forms; the OLD stride[-2] x stride[-1]
               product read 264 x 1 and was WRONG for this view). The
               reader is FORM-TOLERANT (the r427 lesson: parse the
               observed tuples, never a pinned geometry) and
               RANK-JOINED (the D18 law's own form: BOTH TP ranks must
               announce, exactly once each, the rank read from the live
               prefix -- missing / duplicate / malformed = FAIL);
               every observed announce is banked to fmreg_shapes.txt so
               a divergence NAMES its seat. The x2 law is the banked
               r429 fp8 census (fmreg_census tot=2 ok=2 fail=0).
               SEATED inside the churn cell, immediately after the
               pass-1 chunk gate (the first-store seat -- the earliest
               seat at which both ranks' announces are guaranteed in
               the log); the verdict's reg= term rides on the late
               census's own total.
  FMREG_RETIRE the note that replaces the r429 pinned-geometry FMREG
               gate at its own site (the block is REMOVED whole by the
               anchor slice in r430_gen_splice -- FMREG_HEAD through
               the next block's header; the BOOT-INV triad subsumes its
               law: the fail term rides, the geometry term is the
               lane's own slot width)
  VERDICT_LANE the verdict's lane term (lane_$KVD_$EXP_SLOT_$EXP_PAGE
               riding the CELLC composition on both verdict lines, so
               the poll line names the lane without a second read)

THE CRASH-EVIDENCE SALVAGE ROUND (the mxk8v4 honest red, 2026-12-15: the
EngineCore died at the FIRST LMC store attempt on the 400-B asymmetric
row [the warm generation hung its full 300 s with zero store lines; pass
1 got an instant 0-byte refusal -- the port already closed, the process
dead], and the --rm container took /root/serve_full.log and the
traceback with it; the runner then died at the bare C-preserve seat
BEFORE its own verdict line -- TWO runner defects + ONE instrument):

  TAIL_MIRROR  the live serve-log mirror -- a HOST-side redirect over
               `docker exec tail -n +1 -F`, started at the launcher
               seat (immediately after the serve launch: the maximal-
               coverage seat -- the boot window AND every later phase;
               the tail -F retry swallows the file-open race silently,
               stderr hidden). Every byte the engine already wrote is
               on the host when the engine dies, so a mid-leg crash
               leaves its traceback IN THE LEG DIR. The trap kills the
               mirror at close-out and reports the byte count; the file
               joins the bank either way -- on a clean leg it
               cross-checks the close-out captures byte for byte.
  TAIL_TRAP    the trap's mirror close-out: the kill lands BEFORE the
               restore's docker rm (the bytes already survive the
               container, the kill only stops the stream), then the
               salvage line with the byte count. EVERY deref of the
               round's own variables is guarded: the lane-refusal path
               exits before D is set (the trap must not die on its own
               unbound variable), TAIL_PID may be unset on an early-
               failure path, and never `kill 0` -- that would signal
               the process group.
  CHURN_GUARD  the C-preserve guard: the post-churn _C captures read
               the churn globals BARE while the pre-churn _A row is
               :-guarded -- and churn_cell's FAIL arms (the pass-1
               CHURN1 refusal + the pass-2 CHURN2 refusal) return
               with the store/load counters unset, so set -u killed
               the runner at exactly this seat on the mxk8v4 leg
               (STORES1: unbound, the verdict line never printed). The
               guarded form carries NA -- the honest record on a FAIL
               arm; every reader of the _C row is itself :-guarded
               (the cellC_record + both verdict lines), so NA reads
               NA. A FAIL arm MUST reach the verdict line (the honest-
               record law; the r420 cell-A lesson, now closed at the
               cell-C seat).

r430_gen_splice.py splices these over the tracked r429 runner's bytes;
r430_make_runner.py judges the emitted runner. The eight r429 gates are
imported UNCHANGED from r429_shell_blocks (sb29.KV_GATES) -- under the
id swap their markers speak r430 in the emitted runner.
"""

import r429_shell_blocks as sb29  # noqa: E402  (the carried census rows)

KV_GATES = sb29.KV_GATES  # the eight gates ride; the splice re-ids them

# ---- THE LANE ARGUMENT (replaces the r429 runner's fixed legdir line;
# the runner's own poll instructions + the launch line carry the lane
# arg -- see r430_gen_text.HEAD) --------------------------------------------
LANE_ARG = (
    '# ---- THE LANE ARGUMENT (r430: the matrix axis -- ONE KV-dtype lane per\n'
    '# invocation; the fp8_e4m3 lane is r429\'s own banked GREEN verdict, never\n'
    '# re-run here. THE EXPECTED packed-slot constants are the BANKED QSA\n'
    '# construction records [law 6]: r375 mxfp8 528/33792 + r376 mxk8v4\n'
    '# 400/25600 + r377a mxfp4 272/17408 -- the record line \'QSA main-KV cache:\n'
    '# format=%s slot_bytes=%d page_bytes=%d source=cache_dtype\' x2 TP ranks;\n'
    '# head_size 256 [the r375 banked arithmetic: 64 KV heads x 528 = 33792\n'
    '# page bytes, 528 = 2 x (256 + 8) with the e8m0 scale groups]) ----\n'
    'KVD=${1:-}\n'
    'case "$KVD" in\n'
    '  mxfp8)  EXP_SLOT=528; EXP_PAGE=33792 ;;\n'
    '  mxk8v4) EXP_SLOT=400; EXP_PAGE=25600 ;;\n'
    '  mxfp4)  EXP_SLOT=272;  EXP_PAGE=17408 ;;\n'
    '  *) echo "R430_LANE_REFUSED (lane=\'${KVD:-absent}\' -- the matrix lanes are mxfp8 | mxk8v4 | mxfp4, one lane '
    'per leg; the fp8_e4m3 lane is r429\'s own banked GREEN verdict)"; exit 1 ;;\n'
    'esac\n'
    'D=$R/p77_r430_lmc_$KVD\n'
    ''
)

D_OLD = "D=$R/p77_r429_kvtag_ladder\n"
D_NEW = LANE_ARG  # the lane block replaces the fixed legdir line whole

# ---- THE SERVE ENV SEAT (the runner's ONE fp8-hardcoded lane seat) --------
KVD_OLD = "    ARC_KVDTYPE=fp8_e4m3 \\\n"
KVD_NEW = "    ARC_KVDTYPE=$KVD \\\n"

# ---- THE FMREG GATE RETIREMENT (the anchor pair the splice slices OUT;
# the r429 pinned-geometry gate's law is subsumed by the BOOT-INV triad) ----
FMREG_HEAD = "# ---- THE FMREG GEOMETRY GATE (r420: the registry's once-per-process\n"
FMREG_NEXT = "# ---- THE UNREGISTERED-FALLBACK ABSENCE GATE (r420: the r418 fix's\n"
FMREG_RETIRE = '''# ---- THE r430 FMREG RETIREMENT (the r420 pinned-geometry announce gate is
# RETIRED at this leg: its fp8-lane pin -- shape=(301, 1152, 2, 256)
# strides=(6893568, 512, 256, 1) -- is lane-specific, and this leg runs the
# MX packed lanes whose registered pool view is the uint8 LBNHC
# (NB, H_kv, N, slot_bytes) form. Its LAW is subsumed and lane-generalized
# by THE BOOT-INV ROW-WIDTH TRIAD seated POST-FIRST-STORE (inside the churn
# cell, after the pass-1 chunk gate -- the announce is a FIRST-STORE event,
# [_FM_REG_SAID, once per process]: the fp8 lanes store at the boot probe,
# the MX lanes first store at the pass-1 window, so a boot-seat census reads
# tot=0 on the MX lanes -- the r430 mxfp8 bank's own honest red): every
# [fmreg] announce's strides[1] must equal the lane's mx_layout.slot_bytes
# (the row IS strides[1] on the observed fp8-element pool view -- the
# banked mxfp8 announce strides=(7096320, 528, 264, 1), strides[1]=528 ==
# slot_bytes; the fp8 form (6893568, 512, 256, 1), strides[1]=512 -- the
# law holds on BOTH lane forms), BOTH TP ranks announcing exactly once each
# (the rank read from the live prefix -- missing / duplicate / malformed =
# FAIL), zero FROMPTR-FAIL / ANNOUNCE-FAIL lines -- the same fail term the
# retired gate carried, the geometry term now the lane's own constant. The
# verdict line's reg= census term rides LIVE on the successor count
# [the BOOT-INV triad sets FMREG_TOT from its own parsed announce census];
# the boot seat's own capture banks to fmreg_shapes_boot.txt either way.)
'''

# ---- THE LANE-FORM GATES + THE BOOT-INV TRIAD + THE F2 RECORD --------------
# Inserted after the identity gate (the responder on host port 8000 is
# THIS leg's own live EngineCore) and before the r421 boot census.
LANE_GATES = (
    '# ---- THE r430 LANE-FORM GATES (the matrix leg\'s own axis: the FIRST MX\n'
    '# packed-row ARC_LMC=1 boots on the qwen4 lane. THE LEGALITY CHAIN: the\n'
    '# r168 garble reason REPEALED at r249 [the root cause was the adapter\'s\n'
    '# standard-geometry misclassification of MX packed-row pools -- fixed +\n'
    '# validated byte-exact, re-hit A/A]; LEGAL since the r253 P-H4\n'
    '# posture-aware gate; the serve default auto-off is the r176 PERF\n'
    '# posture ONLY, overridden here by EXPLICIT ARC_LMC=1) ----\n'
    'grep -q "ARC_SERVE_KNOBS dtype=<config-driven> kvdtype=$KVD" "$D/bootC.txt" \\\n'
    '  || { echo "R430_C_KNOBS: FAIL (the KNOBS line does not show kvdtype=$KVD -- the lane selection did not reach '
    'the engine args; read $D/bootC.txt)"; GATE_FAIL=$((GATE_FAIL+1)); }\n'
    'grep -q "ARC_SERVE_KNOBS dtype=<config-driven> kvdtype=$KVD" "$D/bootC.txt" \\\n'
    '  && echo "R430_C_KNOBS_OK (bootC: kvdtype=$KVD -- the lane\'s KV dtype resolved at the serve layer, '
    '--kv-cache-dtype $KVD)"\n'
    'grep -q "NOTE: ARC_LMC=1 forced on ARC_KVDTYPE=$KVD" "$D/bootC.txt" \\\n'
    '  || { echo "R430_C_LMCFORCE: FAIL (the serve tool\'s explicit-ARC_LMC=1 NOTE line absent -- the MX auto-off '
    'posture was not overridden; read $D/bootC.txt)"; GATE_FAIL=$((GATE_FAIL+1)); }\n'
    'grep -q "NOTE: ARC_LMC=1 forced on ARC_KVDTYPE=$KVD" "$D/bootC.txt" \\\n'
    '  && echo "R430_C_LMCFORCE_OK (the serve tool\'s own NOTE line: ARC_LMC=1 forced on the MX lane -- the '
    'r249-repealed legality + the r176 perf posture, both on the record)"\n'
    'MXREC=$(gcount "QSA main-KV cache: format=$KVD slot_bytes=$EXP_SLOT page_bytes=$EXP_PAGE source=cache_dtype")\n'
    'MXRECN=$(gcount "QSA main-KV cache: format=$KVD ")\n'
    'MXRECSRC=$(gcount "QSA main-KV cache: format=$KVD slot_bytes=$EXP_SLOT page_bytes=$EXP_PAGE source=")\n'
    'echo "lane_census rec_exact=$MXREC rec_fmt=$MXRECN rec_nosrc=$MXRECSRC exp_slot=$EXP_SLOT exp_page=$EXP_PAGE" | '
    'tee -a "$D/markers.txt" >/dev/null\n'
    'if [ "${MXREC:-0}" -ge 2 ] && [ "${MXRECN:-0}" = "${MXREC:-0}" ] && [ "${MXRECSRC:-0}" = "${MXREC:-0}" ]; then\n'
    '  echo "R430_C_MXREC_OK (the QSA packed-row construction record x$MXREC -- format=$KVD slot_bytes=$EXP_SLOT '
    'page_bytes=$EXP_PAGE source=cache_dtype, both TP ranks, zero divergent $KVD constructions [the r375/r376/r377a '
    'banked form])"\n'
    'else\n'
    '  echo "R430_C_MXREC: FAIL (exact=$MXREC of fmt=$MXRECN nosrc=$MXRECSRC -- the packed construction record must '
    'appear x2 TP ranks EXACT; read the QSA main-KV cache lines in the engine log)"\n'
    '  GATE_FAIL=$((GATE_FAIL+1))\n'
    'fi\n'
    '# THE F2 SCALE-COVERAGE RECORD (the r430 plan finding): the MX slots pack\n'
    '# K + K-scales + V + V-scales per (token, head) BY CONSTRUCTION\n'
    '# (vllm_gaudi/xpu/patches/mx_kv/mx_layout.py:8-19 -- the slot packing law:\n'
    '# [K x D][Ks x D/32][V x D][Vs x D/32], each block immediately followed by\n'
    '# its own E8M0 scale bytes, no separate scale tensor, no gather; carried\n'
    '# symmetric by the adapter\'s packed pool view,\n'
    '# vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py:\n'
    '# 1030-1093 -- "Store/load stay symmetric => byte-true roundtrip of the\n'
    '# packed representation"), so the store/load byte copies carry the scales\n'
    '# and every byte-exactness proof covers them; the record below banks the\n'
    '# running image\'s OWN mx_layout composition bytes for THIS lane (the module\n'
    '# source excerpt + the slot_bytes it derives at head_size 256 -- the import\n'
    '# the engine itself uses, qwen4/qsa.py:585), never a retyped arithmetic. The\n'
    '# docker-exec env is the proven in-image probe form (the r429 role probe\'s\n'
    '# oneAPI chain); the lane rides ARGV (the r224 law: docker exec -i passes\n'
    '# the heredoc stdin, the argv never crosses a quote seat).\n'
    'docker exec -e LD_LIBRARY_PATH=/opt/venv/lib:/opt/venv/lib/python3.12/site-packages/torch/lib \\\n'
    '  -i $CNAME /opt/venv/bin/python - "$KVD" > "$D/f2_record.txt" 2>&1 <<\'PYEOF\' || true\n'
    'import inspect\n'
    'import sys\n'
    'from vllm_gaudi.xpu.patches.mx_kv.mx_layout import slot_bytes\n'
    'fmt = sys.argv[1]\n'
    'mod = inspect.getmodule(slot_bytes)\n'
    'src = inspect.getsource(mod)\n'
    'comp = [ln.strip() for ln in src.splitlines() if "scale" in ln or "slot" in ln]\n'
    'print("f2_record fmt=%s head_size=256 slot_bytes=%d" % (fmt, slot_bytes(256, fmt)))\n'
    'print("f2_module_bytes=%d" % len(src))\n'
    'for ln in comp[:12]:\n'
    '    print("f2_src " + ln)\n'
    'PYEOF\n'
    'grep -E "^f2_" "$D/f2_record.txt" | tee -a "$D/markers.txt" >/dev/null\n'
    'MXLAY_SLOT=$(grep -m1 -oE \'^f2_record .*slot_bytes=[0-9]+\' "$D/f2_record.txt" | grep -oE \'[0-9]+$\')\n'
    'if [ "${MXLAY_SLOT:-0}" = "$EXP_SLOT" ]; then\n'
    '  echo "R430_C_F2REC_OK (the running image\'s own mx_layout derives slot_bytes=$MXLAY_SLOT for $KVD at head_size '
    '256 -- the scales ride the slot BY CONSTRUCTION; the composition source banked to markers.txt + '
    '$D/f2_record.txt)"\n'
    'else\n'
    '  echo "R430_C_F2REC: FAIL (the image\'s own mx_layout printed slot_bytes=\'${MXLAY_SLOT:-absent}\' != $EXP_SLOT '
    '-- the module + the banked record diverge; read the f2_ lines in $D/markers.txt + $D/f2_record.txt)"\n'
    '  GATE_FAIL=$((GATE_FAIL+1))\n'
    'fi\n'
    '# THE BOOT-SEAT ANNOUNCE CAPTURE (diagnostic ONLY, never a gate -- the\n'
    '# r430 mxfp8 bank\'s honest red: the [fmreg] announce is a FIRST-STORE\n'
    '# event [_FM_REG_SAID, once per process]; the fp8 lanes store at the\n'
    '# boot probe so this seat reads tot=2 there [the banked r429 census],\n'
    '# the MX lanes first store at the pass-1 chunk window so this seat\n'
    '# reads tot=0 and the OLD boot-seat GATE false-red\'d a CLEAN engine\n'
    '# while the banked announce proved the triad HELD. The GATE now lives\n'
    '# POST-FIRST-STORE [the BOOT-INV block inside the churn cell, after\n'
    '# the pass-1 chunk gate]; THIS capture banks what the boot window\n'
    '# holds -- either posture legible, never gated)\n'
    'docker exec $CNAME sh -c "grep -E \'\\[fmreg\\]\' /root/serve_full.log" > "$D/fmreg_shapes_boot.txt" '
    '2>/dev/null || true\n'
    'BOOTCAP=$(wc -l < "$D/fmreg_shapes_boot.txt" 2>/dev/null || echo 0)\n'
    'echo "bootinv_boot_capture lines=${BOOTCAP:-0} (BANKED diagnostic, never a gate -- the announce is a '
    'first-store event; the MX lanes fire it at the pass-1 window)" | tee -a "$D/markers.txt" >/dev/null\n'
    ''
)

# ---- THE BOOT-INV TRIAD AT THE POST-FIRST-STORE SEAT (spliced INSIDE the
# churn cell, immediately after the pass-1 chunk gate -- the first-store
# seat: the earliest point at which both ranks' [fmreg] announces are
# guaranteed in the live log) -----------------------------------------------
LANE_BOOTINV_LATE = (
    '  # THE BOOT-INV ROW-WIDTH TRIAD, seated POST-FIRST-STORE (the r430 mxfp8\n'
    '  # bank\'s honest red closed: the [fmreg] announce is a FIRST-STORE event\n'
    '  # [_FM_REG_SAID, once per process] -- the fp8 lanes store at the boot\n'
    '  # probe, the MX lanes first store at THIS pass-1 chunk window, so the\n'
    '  # boot-seat census read tot=0 on the mxfp8 lane and false-red\'d a CLEAN\n'
    '  # engine while the banked announce proved the triad HELD; THIS seat --\n'
    '  # immediately after the pass-1 chunk gate -- is the earliest seat at\n'
    '  # which both ranks\' announces are guaranteed in the live log). The r248\n'
    '  # triage law: metadata row == pool-view row == mx_layout.slot_bytes --\n'
    '  # the three seats: the image\'s own mx_layout (the F2 record at the boot\n'
    '  # seat), the QSA construction record (the MXREC gate at the boot seat),\n'
    '  # and every [fmreg] announce\'s strides[1] here (the row IS strides[1]\n'
    '  # on the observed fp8-element pool view: the banked mxfp8 announce\n'
    '  # strides=(7096320, 528, 264, 1) -- strides[1]=528 == slot_bytes; the\n'
    '  # fp8 form (6893568, 512, 256, 1) -- strides[1]=512; the OLD\n'
    '  # stride[-2] x stride[-1] product law read 264 x 1 and was WRONG for\n'
    '  # this view). The reader is FORM-TOLERANT (the r427 lesson: the\n'
    '  # observed tuple parsed generically, never a pinned geometry) and\n'
    '  # RANK-JOINED (the D18 law\'s own form: the rank read from the live\n'
    '  # prefix -- BOTH TP ranks must announce exactly once each; missing /\n'
    '  # duplicate / malformed = FAIL). Every observed announce banks to\n'
    '  # fmreg_shapes.txt; the verdict\'s reg= term reads this census\'s total.\n'
    '  docker exec $CNAME sh -c "grep -E \'\\[fmreg\\] reg_n=[0-9]+ '
    'shape=\\([0-9, ]+\\) strides=\\([0-9, ]+\\)\' /root/serve_full.log" > '
    '"$D/fmreg_shapes.txt" 2>/dev/null || true\n'
    '  FM_ROW=$(awk -v want="$EXP_SLOT" \'\n'
    '    {tot++\n'
    '     rk = "?"\n'
    '     if (match($0, /\\(Worker_TP[0-9]+ pid=/)) {\n'
    '       rk = substr($0, RSTART + 1, RLENGTH - 6)\n'
    '     }\n'
    '     n = index($0, "strides=(")\n'
    '     if (n == 0 || rk == "?") { bad++; next }\n'
    '     s = substr($0, n + 9)\n'
    '     sub(/\\).*/, "", s)\n'
    '     m = split(s, d, ",")\n'
    '     if (m < 2) { bad++; next }\n'
    '     gsub(/[^0-9]/, "", d[2]); b = d[2] + 0\n'
    '     if (b > 0 && b == want) { ok++; cnt[rk]++ } else bad++\n'
    '    }\n'
    '    END { printf "%d/%d/%d/%d/%d", ok, tot, bad, cnt["Worker_TP0"], '
    'cnt["Worker_TP1"] }\' "$D/fmreg_shapes.txt" 2>/dev/null || echo '
    '"0/0/1/0/0")\n'
    '  FM_OKN=${FM_ROW%%/*}\n'
    '  FM_TAIL=${FM_ROW#*/}\n'
    '  FM_TOTN=${FM_TAIL%%/*}\n'
    '  FM_TAIL2=${FM_TAIL#*/}\n'
    '  FM_BADN=${FM_TAIL2%%/*}\n'
    '  FM_TAIL3=${FM_TAIL2#*/}\n'
    '  FM_TP0=${FM_TAIL3%%/*}\n'
    '  FM_TP1=${FM_TAIL3#*/}\n'
    '  FM_FAILN=$(gcount "\\[fmreg\\] .*-FAIL")\n'
    '  FMREG_TOT=$FM_TOTN\n'
    '  echo "bootinv_census fmreg_row_ok=$FM_OKN fmreg_tot=$FM_TOTN '
    'tp0=$FM_TP0 tp1=$FM_TP1 fmreg_bad=$FM_BADN fmreg_fail=$FM_FAILN '
    'want_slot=$EXP_SLOT seat=post-first-store" | tee -a "$D/markers.txt" '
    '>/dev/null\n'
    '  if [ "${FM_TP0:-0}" = "1" ] && [ "${FM_TP1:-0}" = "1" ] && '
    '[ "${FM_OKN:-0}" = "${FM_TOTN:-0}" ] && [ "${FM_FAILN:-1}" = "0" ]; '
    'then\n'
    '    echo "R430_C_BOOTINV_OK (the row-width triad held at the '
    'post-first-store seat: the image\'s mx_layout slot_bytes == the QSA '
    'construction record == every [fmreg] announce\'s strides[1] [x$FM_OKN, '
    'both TP ranks exactly once each: tp0=$FM_TP0 tp1=$FM_TP1], zero '
    'announce failures -- metadata row == pool-view row == '
    'mx_layout.slot_bytes at $EXP_SLOT B)"\n'
    '  else\n'
    '    echo "R430_C_BOOTINV: FAIL (fmreg strides[1] ok=$FM_OKN of '
    'tot=$FM_TOTN tp0=$FM_TP0 tp1=$FM_TP1 bad=$FM_BADN fail=$FM_FAILN '
    'want=$EXP_SLOT -- the registered pool view\'s row diverged from the '
    'lane\'s slot width, a rank absent or duplicated, or the announce never '
    'fired [no store reached the pool -- read the R430_A_CHURNSTORE line]; '
    'read $D/fmreg_shapes.txt + the [fmreg] lines in the engine log)"\n'
    '    GATE_FAIL=$((GATE_FAIL+1))\n'
    '  fi\n'
)

# ---- THE VERDICT LANE TERM (prepended to the CELLC composition on both
# verdict lines; the poll reader names the lane without a second read) ----
V_OLD = "R429_KVTAG_VERDICT GREEN GATE_FAIL=0 CELLC=fm2_"
V_NEW = "R429_KVTAG_VERDICT GREEN GATE_FAIL=0 lane=${KVD}_${EXP_SLOT}_${EXP_PAGE} CELLC=fm2_"
VR_OLD = "R429_KVTAG_VERDICT RED GATE_FAIL=$GATE_FAIL CELLC=fm2_"
VR_NEW = "R429_KVTAG_VERDICT RED GATE_FAIL=$GATE_FAIL lane=${KVD}_${EXP_SLOT}_${EXP_PAGE} CELLC=fm2_"

# ---- THE CRASH-EVIDENCE SALVAGE ROUND (the mxk8v4 honest red: the engine
# died at the first LMC store attempt and the --rm container took the
# traceback with it, the runner died at the bare C-preserve seat before its
# verdict line -- two runner defects + one instrument) ----------------------
# THE LIVE MIRROR (spliced immediately after the serve launch -- the maximal
# coverage seat: the boot window and every later phase; the -F retry swallows
# the file-open race, stderr hidden):
TAIL_SEAT_OLD = '    bash $R/serve_arc_b70.sh > "$D/bootC.txt" 2>&1\n'
TAIL_MIRROR = (
    '# ---- THE r430 LIVE SERVE-LOG MIRROR (the crash-evidence salvage: the\n'
    '# mxk8v4 honest red -- the EngineCore died at the first LMC store attempt\n'
    '# and the --rm container took /root/serve_full.log and the traceback with\n'
    '# it; the close-out captures read the container LIVE, so a mid-leg engine\n'
    '# death banked NOTHING. THIS mirror is a HOST-side redirect over docker\n'
    '# exec tail -F: every byte the engine already wrote is on the host when it\n'
    '# dies -- the traceback, the boot window and the whole serve log all\n'
    '# survive the container. Started at the launcher seat [the maximal-\n'
    '# coverage seat]; killed by the EXIT trap BEFORE the restore\'s docker rm;\n'
    '# joins the leg bank either way -- on a clean leg it cross-checks the\n'
    '# close-out captures byte for byte.) ----\n'
    'docker exec $CNAME tail -n +1 -F /root/serve_full.log > "$D/serve_live_tail.log" 2>/dev/null &\n'
    'TAIL_PID=$!\n'
)

# THE TRAP CLOSE-OUT (spliced at the head of w14_restore, before the docker
# rm -- the kill stops the stream, the bytes already survive):
TRAP_HEAD_OLD = "w14_restore() {\n"
TAIL_TRAP = (
    '  # r430: THE LIVE MIRROR CLOSE-OUT (the crash-evidence salvage -- the\n'
    '  # kill lands BEFORE the docker rm: the host-side bytes survive the\n'
    '  # container\'s death, the kill only stops the stream. Every deref of\n'
    '  # this round\'s own variables guarded -- the lane-refusal path exits\n'
    '  # before D is set, TAIL_PID may never have been assigned, and never\n'
    '  # `kill 0` -- that would signal the process group)\n'
    '  if [ -n "${TAIL_PID:-}" ]; then kill "$TAIL_PID" >/dev/null 2>&1 || true; fi\n'
    '  if [ -n "${D:-}" ] && [ -f "$D/serve_live_tail.log" ]; then\n'
    '    echo "SERVE_TAIL_MIRROR bytes=$(wc -c < "$D/serve_live_tail.log") (the live serve-log '
    'mirror banked at $D/serve_live_tail.log -- the crash-evidence salvage)"\n'
    '  fi\n'
)

# THE C-PRESERVE GUARD (the bare post-churn captures -> the :-NA class of the
# pre-churn A row; churn_cell's FAIL arms return with the counters unset):
CHURN_GUARD_OLD = "CHURN_CUM_C=$CHURN_CUM; STORES1_C=$STORES1; LOADS0_C=$LOADS0; LOADS2_C=$LOADS2\n"
CHURN_GUARD_NEW = (
    '# r430: the C captures are :-guarded like the A row -- churn_cell\'s FAIL\n'
    '# arms (the pass-1 CHURN1 refusal + the pass-2 CHURN2 refusal) return with\n'
    '# the store/load counters unset and set -u killed the runner HERE on the\n'
    '# mxk8v4 leg (STORES1: unbound, the verdict line never printed); NA is the\n'
    '# honest record on a FAIL arm, every reader of the _C row is itself\n'
    '# :-guarded (the cellC_record + both verdict lines), and a FAIL arm MUST\n'
    '# reach the verdict line\n'
    'CHURN_CUM_C=${CHURN_CUM:-NA}; STORES1_C=${STORES1:-NA}; LOADS0_C=${LOADS0:-NA}; LOADS2_C=${LOADS2:-NA}\n'
)

# ---- THE D19+D21 FIX ROUND 2 (the mxk8v4 run-2 red, 2026-12-16) ----
# D19, THE FORM-INTOLERANT WALK NEEDLES: the r421 full-census needles
# hard-pinned the fp8/mxfp8 group layout (fa_gidx=5) and false-red'd the
# mxk8v4 lane whose full-attention group legitimately lands at index 6
# -- the kv-cache group list is page-size ordered, so the attn group
# index is LANE GEOMETRY (the 25600-B attn page crosses the idx group's
# own page where the 33792-B page does not), never a truth. The walk
# itself fired CORRECTLY on both lanes (source=handoff, exactly once,
# in the EngineCore, idx_layers=11, the hybrid sibling printing the
# SAME index -- 5 on mxfp8, 6 on mxk8v4: the banked run-2
# r421_lines.txt). The fixed needles pin the STRUCTURAL invariants
# (source, once, EngineCore, idx_layers=11, attn 11 + mamba 31, the
# single-member fa_gidxs) and CROSS-CHECK the walk's own fa_gidx equal
# to the hybrid sibling's -- the equality is the truth, the r427
# form-tolerance law again (parse the observed form, never a pinned
# geometry). [1-9] leading digit: the only excluded value is the KNOWN
# bad class fa_gidx=0 fa_gidxs=[] (the not-found form, the HM_BAD
# needle's own definition).
# D21, THE BAT_CENSUS WINDOW GUARDS: the MTP window markers read BARE
# under set -u and the mxk8v4 crash arm killed the runner at its line
# 1322 (MTP_E1: unbound variable -- the engine died before the P1
# window opened, so the markers were never set; the verdict line never
# printed AGAIN, one defect past the C-preserve guard). The honest fix
# is the skip-if-unset form -- NOT the naive ${MTP_E1:-0} of the
# spec_window seats: a backward sed range 1,0 captures serve-log line
# 1, a vacuity trap -- an UNSET marker banks a truly EMPTY window
# file, the honest vacuous record; a FAIL arm MUST reach the verdict
# line.

BATC_GUARD_OLD = (
    '  sed -n "$((MTP_S1 + 1)),${MTP_E1}p" "$D/serveC_afterbat.log" > "$D/bat/win/P1.log" 2>/dev/null || true\n'
    '  sed -n "$((MTP_S2 + 1)),${MTP_E2}p" "$D/serveC_afterbat.log" > "$D/bat/win/P2.log" 2>/dev/null || true\n'
)
BATC_GUARD_NEW = (
    '  # r430 fix round 2: the MTP window markers read BARE under set -u and the\n'
    '  # mxk8v4 crash arm killed the runner here (MTP_E1: unbound variable at the\n'
    '  # old line 1322 -- the engine died before the P1 window opened, the\n'
    '  # verdict line never printed again). An unset marker banks a truly EMPTY\n'
    '  # window (NOT the naive ${MTP_E1:-0}: a backward sed range 1,0 captures\n'
    '  # serve-log line 1 -- a vacuity trap); a FAIL arm MUST reach the verdict\n'
    '  if [ -n "${MTP_S1:-}" ] && [ -n "${MTP_E1:-}" ]; then\n'
    '    sed -n "$((MTP_S1 + 1)),${MTP_E1}p" "$D/serveC_afterbat.log" > "$D/bat/win/P1.log" 2>/dev/null || true\n'
    '  else\n'
    '    : > "$D/bat/win/P1.log" 2>/dev/null || true\n'
    '  fi\n'
    '  if [ -n "${MTP_S2:-}" ] && [ -n "${MTP_E2:-}" ]; then\n'
    '    sed -n "$((MTP_S2 + 1)),${MTP_E2}p" "$D/serveC_afterbat.log" > "$D/bat/win/P2.log" 2>/dev/null || true\n'
    '  else\n'
    '    : > "$D/bat/win/P2.log" 2>/dev/null || true\n'
    '  fi\n'
)

WALK_NEEDLE_OLD = ('R421_WALK=$(gcount "LMCache scheduler walk source=handoff '
                   '(fa_gidx=5 fa_gidxs=\\[5\\] idx_layers=11)")\n')
WALK_NEEDLE_NEW = ('R421_WALK=$(gcount "LMCache scheduler walk source=handoff '
                   '(fa_gidx=[1-9][0-9]* fa_gidxs=\\[[1-9][0-9]*\\] idx_layers=11)")\n')

HM_NEEDLE_OLD = ('R421_HM_OK=$(gcount "LMCache hybrid mode: attn layers=11 mamba '
                 'layers=31 (fa_gidx=5 fa_gidxs=\\[5\\] ")\n')
HM_NEEDLE_NEW = ('R421_HM_OK=$(gcount "LMCache hybrid mode: attn layers=11 mamba '
                 'layers=31 (fa_gidx=[1-9][0-9]* fa_gidxs=\\[[1-9][0-9]*\\] ")\n')

# the fa cross-check extractions -- appended at the r421_lines.txt
# docker-exec seat (the extraction reads the LOCAL census file, so it
# must follow the file's creation; the walk fires once, the hybrid
# line x3 with one fa_gidx -- head -1 is unambiguous on both)
FA_ANCHOR = ('docker exec $CNAME grep -E "arc r421: |LMCache scheduler walk '
             'source|LMCache hybrid mode|LMCache compressed idx layers|'
             'ArcXpuPlatform: .*wheel hook" /root/serve_full.log > '
             '"$D/r421_lines.txt" 2>/dev/null || true\n')
FA_EXTRACT = (
    'R421_WALK_FA=$(sed -n "s/.*LMCache scheduler walk source=handoff '
    '(fa_gidx=\\([1-9][0-9]*\\).*/\\1/p" "$D/r421_lines.txt" 2>/dev/null | head -1)\n'
    'R421_HM_FA=$(sed -n "s/.*LMCache hybrid mode: attn layers=11 mamba layers=31 '
    '(fa_gidx=\\([1-9][0-9]*\\).*/\\1/p" "$D/r421_lines.txt" 2>/dev/null | head -1)\n'
)

CENSUS_ECHO_OLD = 'attach_failed=$R421_ATTRFAIL lines='
CENSUS_ECHO_NEW = 'attach_failed=$R421_ATTRFAIL walk_fa=$R421_WALK_FA hm_fa=$R421_HM_FA lines='

GATE_COND_OLD = '[ "${R421_IDX11:-0}" = "3" ]; then'
GATE_COND_NEW = ('[ "${R421_IDX11:-0}" = "3" ] && [ -n "${R421_WALK_FA:-}" ] && '
                 '[ "${R421_WALK_FA:-}" = "${R421_HM_FA:-}" ]; then')

OK_PROSE_OLD = ('walk source=handoff, fa_gidx=5 [the REAL full-attention group], '
                'fa_gidxs=[5], idx_layers=11 -- exactly once, in the EngineCore;')
OK_PROSE_NEW = ('walk source=handoff, fa_gidx=$R421_WALK_FA [the lane\'s own '
                'full-attention group index -- the kv-cache group list is '
                'page-size ordered, so the index is LANE GEOMETRY '
                '(fp8/mxfp8 5, mxk8v4 6), never pinned; cross-checked EQUAL '
                'to the hybrid sibling\'s own fa_gidx], idx_layers=11 -- '
                'exactly once, in the EngineCore;')

FAIL_TERMS_OLD = 'hybrid_prefix=${R421_HM_BAD:-NA} idx11=${R421_IDX11:-NA}'
FAIL_TERMS_NEW = ('hybrid_prefix=${R421_HM_BAD:-NA} walk_fa=${R421_WALK_FA:-NA} '
                  'hm_fa=${R421_HM_FA:-NA} idx11=${R421_IDX11:-NA}')

FAIL_PROSE_OLD = ('source_fallback>0 or the prefix shape = the WRONG-SLOT-PLAN '
                  'CLASS LIVE [the walk consumed the flattened config]')
FAIL_PROSE_NEW = ('source_fallback>0 or the prefix shape = the WRONG-SLOT-PLAN '
                  'CLASS LIVE [the walk consumed the flattened config]; '
                  'walk_fa=/hm_fa= empty or UNEQUAL = the walk and the hybrid '
                  'sibling disagree on the attention group index [D19: the '
                  'index itself is lane geometry -- the equality is the '
                  'invariant]')

SPV_OLD = 'fa_gidx=5, the REAL full-attention table'
SPV_NEW = 'fa_gidx=$R421_WALK_FA, the REAL full-attention table'

RAW_NEW = (LANE_ARG, LANE_GATES, LANE_BOOTINV_LATE,
           TAIL_MIRROR, TAIL_TRAP, CHURN_GUARD_NEW,
           BATC_GUARD_NEW, WALK_NEEDLE_NEW, HM_NEEDLE_NEW, FA_EXTRACT,
           CENSUS_ECHO_NEW, GATE_COND_NEW, OK_PROSE_NEW, FAIL_TERMS_NEW,
           FAIL_PROSE_NEW, SPV_NEW)

# the r429 census rows this leg RETIRES by name (the pinned-geometry
# gate's rows; every other r429 row rides the id swap -- restated with
# the r430 id by r430_gen_splice.census_rows)
CENSUS_DROP = frozenset({
    "R429_C_FMREG_OK",  # the pinned-geometry announce gate -> the BOOT-INV triad
    "shape=(301, 1152, 2, 256) strides=(6893568, 512, 256, 1)",  # the pinned form
    "fmreg_census tot=",  # the retired census echo (bootinv_census replaces it)
})
