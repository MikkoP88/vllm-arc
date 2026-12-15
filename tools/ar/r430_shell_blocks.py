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
               record x2 TP ranks EXACT; then THE r430 BOOT-INV
               ROW-WIDTH TRIAD (the r248 triage law as a standing boot
               gate on every LMC lane) -- the image's OWN mx_layout
               slot_bytes read LIVE in-container (the F2 scale-coverage
               record riding the same read), the QSA construction
               record's slot_bytes, and the [fmreg] announce's row
               bytes (stride[-2] x stride[-1] -- on the packed uint8
               LBNHC view the row IS the slot): all three must equal
               the lane's EXP_SLOT. The reader is FORM-TOLERANT (the
               r427 lesson: parse the observed tuples, never a pinned
               geometry -- the fp8 lane's pinned (301, 1152, 2, 256)/
               (6893568, 512, 256, 1) form is RETIRED, a
               lane-parameterized consistency law) and every observed
               announce is banked to fmreg_shapes_boot.txt so a
               divergence NAMES its seat. The x2 law is the banked r429
               fp8 census (fmreg_census tot=2 ok=2 fail=0).
  FMREG_RETIRE the note that replaces the r429 pinned-geometry FMREG
               gate at its own site (the block is REMOVED whole by the
               anchor slice in r430_gen_splice -- FMREG_HEAD through
               the next block's header; the BOOT-INV triad subsumes its
               law: the fail term rides, the geometry term is the
               lane's own slot width)
  VERDICT_LANE the verdict's lane term (lane_$KVD_$EXP_SLOT_$EXP_PAGE
               riding the CELLC composition on both verdict lines, so
               the poll line names the lane without a second read)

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
# by THE BOOT-INV ROW-WIDTH TRIAD at the boot gate seat: every [fmreg]
# announce's row bytes (stride[-2] x stride[-1]) must equal the lane's
# mx_layout.slot_bytes, every announce identical, x2 TP ranks, zero
# FROMPTR-FAIL / ANNOUNCE-FAIL lines -- the same fail term the retired
# gate carried, the geometry term now the lane's own constant. The
# verdict line's reg= census term rides LIVE on the successor count
# [the BOOT-INV triad sets FMREG_TOT from its own parsed announce census];
# the announce bytes bank to fmreg_shapes_boot.txt either way.)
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
    '# THE BOOT-INV ROW-WIDTH TRIAD (the r248 triage law as a standing boot\n'
    '# gate: metadata row == pool-view row == mx_layout.slot_bytes). The\n'
    '# three seats that print on this lane: the image\'s own mx_layout (the\n'
    '# F2 record gate above), the QSA construction record (the MXREC gate\n'
    '# above), and the [fmreg] announce -- the registered pool view\'s row\n'
    '# BYTES (stride[-2] x stride[-1]; on the packed uint8 LBNHC view the\n'
    '# row IS the slot). The reader is FORM-TOLERANT (the r427 lesson):\n'
    '# every observed announce is parsed generically and BANKED to\n'
    '# fmreg_shapes_boot.txt, never matched against a pinned geometry; the\n'
    '# announce count law is the banked r429 fp8 census (fmreg_census\n'
    '# tot=2 ok=2 fail=0 -- both TP ranks). A divergence NAMES its seat.\n'
    'docker exec $CNAME sh -c "grep -oE \'\\[fmreg\\] reg_n=[0-9]+ shape=\\([0-9, ]+\\) strides=\\([0-9, ]+\\)\' '
    '/root/serve_full.log" > "$D/fmreg_shapes.txt" 2>/dev/null || true\n'
    'FM_ROW=$(awk -v want="$EXP_SLOT" \'\n'
    '  {tot++\n'
    '   n = index($0, "strides=(")\n'
    '   if (n == 0) { bad++; next }\n'
    '   s = substr($0, n + 9)\n'
    '   sub(/\\).*/, "", s)\n'
    '   m = split(s, d, ",")\n'
    '   if (m < 2) { bad++; next }\n'
    '   a = d[m-1] + 0\n'
    '   gsub(/[^0-9]/, "", d[m]); b = d[m] + 0\n'
    '   if (a > 0 && b > 0 && a * b == want) ok++\n'
    '   else bad++\n'
    '  }\n'
    '  END { printf "%d/%d/%d", ok, tot, bad }\' "$D/fmreg_shapes.txt" 2>/dev/null || echo "0/0/1")\n'
    'FM_OKN=${FM_ROW%%/*}\n'
    'FM_TAIL=${FM_ROW#*/}\n'
    'FM_TOTN=${FM_TAIL%%/*}\n'
    'FM_BADN=${FM_TAIL#*/}\n'
    'FM_FAILN=$(gcount "\\[fmreg\\] .*-FAIL")\n'
    'FMREG_TOT=$FM_TOTN\n'
    'echo "bootinv_census fmreg_row_ok=$FM_OKN fmreg_tot=$FM_TOTN fmreg_bad=$FM_BADN fmreg_fail=$FM_FAILN '
    'want_slot=$EXP_SLOT" | tee -a "$D/markers.txt" >/dev/null\n'
    'cp "$D/fmreg_shapes.txt" "$D/fmreg_shapes_boot.txt" 2>/dev/null || true\n'
    'if [ "${FM_OKN:-0}" -ge 2 ] && [ "${FM_OKN:-0}" = "${FM_TOTN:-0}" ] && [ "${FM_FAILN:-1}" = "0" ]; then\n'
    '  echo "R430_C_BOOTINV_OK (the row-width triad held at boot: the image\'s mx_layout slot_bytes == the QSA '
    'construction record == every [fmreg] announce\'s row bytes [x$FM_OKN, both ranks], zero announce failures -- '
    'metadata row == pool-view row == mx_layout.slot_bytes at $EXP_SLOT B)"\n'
    'else\n'
    '  echo "R430_C_BOOTINV: FAIL (fmreg row-bytes ok=$FM_OKN of tot=$FM_TOTN bad=$FM_BADN fail=$FM_FAILN '
    'want=$EXP_SLOT -- the registered pool view\'s row diverged from the lane\'s slot width; read '
    '$D/fmreg_shapes_boot.txt + the [fmreg] lines in the engine log)"\n'
    '  GATE_FAIL=$((GATE_FAIL+1))\n'
    'fi\n'
    ''
)

# ---- THE VERDICT LANE TERM (prepended to the CELLC composition on both
# verdict lines; the poll reader names the lane without a second read) ----
V_OLD = "R429_KVTAG_VERDICT GREEN GATE_FAIL=0 CELLC=fm2_"
V_NEW = "R429_KVTAG_VERDICT GREEN GATE_FAIL=0 lane=${KVD}_${EXP_SLOT}_${EXP_PAGE} CELLC=fm2_"
VR_OLD = "R429_KVTAG_VERDICT RED GATE_FAIL=$GATE_FAIL CELLC=fm2_"
VR_NEW = "R429_KVTAG_VERDICT RED GATE_FAIL=$GATE_FAIL lane=${KVD}_${EXP_SLOT}_${EXP_PAGE} CELLC=fm2_"

RAW_NEW = (LANE_ARG, LANE_GATES)

# the r429 census rows this leg RETIRES by name (the pinned-geometry
# gate's rows; every other r429 row rides the id swap -- restated with
# the r430 id by r430_gen_splice.census_rows)
CENSUS_DROP = frozenset({
    "R429_C_FMREG_OK",  # the pinned-geometry announce gate -> the BOOT-INV triad
    "shape=(301, 1152, 2, 256) strides=(6893568, 512, 256, 1)",  # the pinned form
    "fmreg_census tot=",  # the retired census echo (bootinv_census replaces it)
})
