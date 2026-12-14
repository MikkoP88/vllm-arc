"""r428 -- the runner's r428 shell blocks (THE GENERATOR FIX ROUND).

MX_PY and MX_MAIN are DERIVED from the tracked r427 constants by counted
exact-once edits (never a retype of a carried byte): the census strips the
vllm log prefix once per line (THE CENSUS LINE-FORM DEFECT -- the r427
census matched its forms at column 0 and read 0 of 2392 registry lines),
accounts every tagged line as pfx / nopfx / stray, scopes the position term
per tier, and the gate block gains the ninth gate MXFORM (stray == 0) with
MXPOS re-scoped to the idx tier and the mamba seat's geometry RECORDED.
BAT_EDITS restate the three r427 battery texts the live record retired (the
oracle v2 bytes are UNTOUCHED -- the runner applies each pair to the body).
r428_gen_splice.py splices; r428_make_runner.py judges the emitted bytes."""

import r424_make_runner as base
import r427_shell_blocks as sb27

MX_PY = sb27.MX_PY
MX_MAIN = sb27.MX_MAIN

# ---- MX_PY: the prefix law + the accounting + the tier-scoped terms -------
MX_PY = base.replace_once(
    MX_PY, "import os\nimport sys\n", "import os\nimport re\nimport sys\n",
    "the census imports")
MX_PY = base.replace_once(
    MX_PY,
    '         | {"R%dN" % n for n in range(1, 5)}\n',
    '         | {"R%dN" % n for n in range(1, 5)}\n'
    + r'''# THE PREFIX LAW (r428; the r427 census read 0 of 2392 registry lines):
# every worker print() in the live serve log carries the vllm log prefix at
# column 0 -- "(Worker_TP0 pid=963) [r427mx] store tier=idx ..." -- written
# by vllm/utils/system_utils.py:_add_prefix (installed on stdout AND stderr
# by decorate_logs: the EngineCore + every TP worker; the plain form on a
# redirected stream, the CYAN/RESET-wrapped form on a tty). The prefix is
# stripped ONCE per line (ANSI first); pfx / nopfx / stray account EVERY
# tagged line [pfx = prefixed and parsed; nopfx = bare and parsed -- the
# offline proof's form; stray = tagged but NO known form parsed -- the
# silent-shortfall class the r427 escape was]; names = the prefix census.
ANSI = re.compile(r"\x1b\[[0-9;]*m")
PFX = re.compile(r"\((?P<name>[^()\s]+) pid=(?P<pid>\d+)\) ")
''',
    "the census prefix law")
MX_PY = base.replace_once(
    MX_PY,
    '          "mam_zhit": 0, "wrap": 0, "wfail": 0, "deferred": 0, "notinst": 0}\n',
    '          "mam_zhit": 0, "wrap": 0, "wfail": 0, "deferred": 0, "notinst": 0,\n'
    '          "pfx": 0, "nopfx": 0, "stray": 0, "names": {}, "stray_lines": [],\n'
    '          "posk_idx": 0, "posm_idx": 0, "posunk_idx": 0, "posk_mam": 0,\n'
    '          "posm_mam": 0, "posunk_mam": 0, "mam_s0": 0, "mam_s1": 0}\n',
    "the census state")
MX_PY = base.block_replace(
    MX_PY, '    for raw in data.split(b"\\n"):\n', '    return st, "ok"\n', r'''    for raw in data.split(b"\n"):
        s = ANSI.sub("", raw.decode("utf-8", "replace")).strip()
        m = PFX.match(s)
        if m:
            s = s[m.end():]
        if "[r427mx]" not in s and "[mxwrap]" not in s:
            continue
        parsed = False
        if s.startswith("[mxwrap] "):
            # the boot lines: installed (the full 4-method seat set) counts a
            # wrap; SEAT-MISSING / PROBE-FAIL are failures; deferred and
            # NOT-INSTALLED are a process with no adapter to instrument (a
            # worker that never installs shows up as wrap < 2, never here)
            rest = s[len("[mxwrap] "):]
            if rest.startswith("installed methods="):
                m2 = rest.split("methods=")[1].split()[0]
                st["wrap" if m2 == "4" else "wfail"] += 1
                parsed = True
            elif rest.startswith("SEAT-MISSING") or rest.startswith("PROBE-FAIL"):
                st["wfail"] += 1
                parsed = True
            elif rest.startswith("deferred"):
                st["deferred"] += 1
                parsed = True
            elif rest.startswith("NOT-INSTALLED"):
                st["notinst"] += 1
                parsed = True
        elif s.startswith("[r427mx] store"):
            d = kv(s)
            tier = d.get("tier")
            st["stores"] += 1
            ar = int(d.get("p1", "0"))
            st["armed"] += ar
            st["zero_store"] += int(d.get("zero", "0"))
            parsed = True
            if tier in ("idx", "mam"):
                st[tier + "_stores"] += 1
                st["a_" + tier] += ar
                if tier == "mam":
                    # THE MAMBA SEAT'S START GEOMETRY: start=0 = the adapter's
                    # hashes-branch dummy span; start>0 = a true chunk start
                    if d.get("start") == "0":
                        st["mam_s0"] += 1
                    elif d.get("start", "-1") != "-1":
                        st["mam_s1"] += 1
        elif s.startswith("[r427mx] load"):
            d = kv(s)
            tier = d.get("tier")
            st["loads"] += 1
            hit = int(d.get("hit", "0"))
            zh = int(d.get("zhit", "0"))
            st["hit"] += hit
            st["miss"] += int(d.get("miss", "0"))
            st["pos"] += int(d.get("pos", "0"))
            st["zhit"] += zh
            st["p1n"] += int(d.get("p1n", "0"))
            parsed = True
            # the position term reads NON-ZERO hits only (a zero hit carries
            # no position): posk = stored under THIS chunk start, posm = a
            # known start never stored for these bytes, posunk = the
            # connector passed no start (never a position miss); r428 scopes
            # the three per tier (posk_idx / posm_idx / ... posunk_mam)
            if hit and not zh:
                if d.get("start", "-1") == "-1":
                    st["posunk"] += 1
                    pcls = "posunk"
                elif int(d.get("pos", "0")):
                    st["posk"] += 1
                    pcls = "posk"
                else:
                    st["posm"] += 1
                    pcls = "posm"
                if tier in ("idx", "mam"):
                    st[pcls + "_" + tier] += 1
            if tier in ("idx", "mam"):
                st[tier + "_loads"] += 1
                st[tier + "_hit"] += hit
                st[tier + "_zhit"] += zh
        elif "[r427mx] RT-FAIL" in s:
            st["rtfail"] += 1
            parsed = True
        # THE ACCOUNTING LAW: every tagged line is exactly one of pfx (the
        # live form, parsed), nopfx (the bare offline form, parsed) or stray
        # (no known form parsed -- counted whatever its prefix)
        if parsed:
            if m:
                st["pfx"] += 1
                nm = m.group("name")
                st["names"][nm] = st["names"].get(nm, 0) + 1
            else:
                st["nopfx"] += 1
        else:
            st["stray"] += 1
            if len(st["stray_lines"]) < 4:
                st["stray_lines"].append(s[:200])
    return st, "ok"
''',
    "the census loop")
MX_PY = base.block_replace(
    MX_PY,
    "tot = dict(lw=0, lwin0=0, lloads=0, lhit=0, lmiss=0, lposk=0, lposm=0, lposunk=0,\n",
    '          boot["rtfail"], tot["missing"]))\n',
    r'''tot = dict(lw=0, lwin0=0, lloads=0, lhit=0, lmiss=0, lposk=0, lposm=0, lposunk=0,
           lp1n=0, nloads=0, idx_hit=0, idx_zhit=0, mam_hit=0, mam_zhit=0, aidx=0,
           amam=0, p2l=0, p2p=0, missing=0, lposki=0, lposmi=0, lposuki=0, lposkm=0,
           lposmm=0, lposukm=0, pfx=0, nopfx=0, stray=0)
names = {}
p1w = {}
for tag in sorted(LOADED | NATIVE, key=lambda t: (t not in LOADED, t)):
    st, state = census(os.path.join(windir, tag + ".log"))
    if state == "missing":
        tot["missing"] += 1
    if tag in LOADED:
        tot["lw"] += 1
        tot["lwin0"] += int(st["loads"] == 0)
        tot["lloads"] += st["loads"]
        tot["lhit"] += st["hit"]
        tot["lmiss"] += st["miss"]
        tot["lposk"] += st["posk"]
        tot["lposm"] += st["posm"]
        tot["lposunk"] += st["posunk"]
        tot["lp1n"] += st["p1n"]
        tot["lposki"] += st["posk_idx"]
        tot["lposmi"] += st["posm_idx"]
        tot["lposuki"] += st["posunk_idx"]
        tot["lposkm"] += st["posk_mam"]
        tot["lposmm"] += st["posm_mam"]
        tot["lposukm"] += st["posunk_mam"]
    else:
        tot["nloads"] += st["loads"]
    if tag == "P2":
        tot["p2l"] = st["loads"]
        tot["p2p"] = st["p1n"]
    if tag == "P1":
        p1w = st
    tot["aidx"] += st["a_idx"]
    tot["amam"] += st["a_mam"]
    tot["idx_hit"] += st["idx_hit"]
    tot["idx_zhit"] += st["idx_zhit"]
    tot["mam_hit"] += st["mam_hit"]
    tot["mam_zhit"] += st["mam_zhit"]
    # the read census over EVERY file read: each window + the whole serve
    # log (a line inside a window is read twice by construction)
    for k in ("pfx", "nopfx", "stray"):
        tot[k] += st[k]
    for nm, c in st["names"].items():
        names[nm] = names.get(nm, 0) + c
    print("mx_census {} {} stores={} loads={} hit={} miss={} pos={} posk={} posm={} posunk={} "
          "zhit={} p1n={} idx_stores={} idx_loads={} mam_stores={} mam_loads={} zero_store={} "
          "armed={} rtfail={} pfx={} nopfx={} stray={} posk_idx={} posm_idx={} posunk_idx={} "
          "posk_mam={} posm_mam={} posunk_mam={}".format(
              tag, state, st["stores"], st["loads"], st["hit"], st["miss"], st["pos"],
              st["posk"], st["posm"], st["posunk"], st["zhit"], st["p1n"], st["idx_stores"],
              st["idx_loads"], st["mam_stores"], st["mam_loads"], st["zero_store"],
              st["armed"], st["rtfail"], st["pfx"], st["nopfx"], st["stray"],
              st["posk_idx"], st["posm_idx"], st["posunk_idx"], st["posk_mam"],
              st["posm_mam"], st["posunk_mam"]))
    for smp in st["stray_lines"]:
        print("mx_stray {} {}".format(tag, smp))
boot, boot_state = census(servelog)
for k in ("pfx", "nopfx", "stray"):
    tot[k] += boot[k]
for nm, c in boot["names"].items():
    names[nm] = names.get(nm, 0) + c
boot_names = ",".join("{}:{}".format(k, v) for k, v in sorted(boot["names"].items())) or "-"
for smp in boot["stray_lines"]:
    print("mx_stray SERVE {}".format(smp))
print("mx_boot {} wrap_installed={} wfail={} deferred={} notinst={} wholelog_stores={} "
      "wholelog_loads={} rtfail={} pfx={} nopfx={} stray={} names={} mam_s0={} mam_s1={} (the [mxwrap] "
      "seat lines per process + the whole-log registry totals + the line forms [pfx = the live prefixed "
      "lines read; nopfx = the bare offline form; stray = tagged but unparsed; names = the prefix census "
      "per process])".format(
          boot_state, boot["wrap"], boot["wfail"], boot["deferred"], boot["notinst"],
          boot["stores"], boot["loads"], boot["rtfail"], boot["pfx"], boot["nopfx"],
          boot["stray"], boot_names, boot["mam_s0"], boot["mam_s1"]))
all_names = ",".join("{}:{}".format(k, v) for k, v in sorted(names.items())) or "-"
print("mx_gate lw={} lwin0={} lloads={} lhit={} lmiss={} lposk={} lposm={} lposunk={} lp1n={} "
      "nloads={} idx_hit={} idx_zhit={} mam_hit={} mam_zhit={} a_idx={} a_mam={} "
      "p1_stores={} p1_armed={} p1_idx={} p1_mam={} p2_loads={} p2_p1n={} wrap={} wfail={} "
      "rtfail={} missing={} lposki={} lposmi={} lposuki={} lposkm={} lposmm={} lposukm={} "
      "pfx={} nopfx={} stray={} names={} bnames={} mam_s0={} mam_s1={}".format(
          tot["lw"], tot["lwin0"], tot["lloads"], tot["lhit"], tot["lmiss"], tot["lposk"],
          tot["lposm"], tot["lposunk"], tot["lp1n"], tot["nloads"], tot["idx_hit"],
          tot["idx_zhit"], tot["mam_hit"], tot["mam_zhit"], tot["aidx"], tot["amam"],
          p1w.get("stores", 0), p1w.get("armed", 0), p1w.get("idx_stores", 0),
          p1w.get("mam_stores", 0), tot["p2l"], tot["p2p"], boot["wrap"], boot["wfail"],
          boot["rtfail"], tot["missing"], tot["lposki"], tot["lposmi"], tot["lposuki"],
          tot["lposkm"], tot["lposmm"], tot["lposukm"], tot["pfx"], tot["nopfx"],
          tot["stray"], all_names, boot_names, boot["mam_s0"], boot["mam_s1"]))
''',
    "the census totals")

# ---- MX_MAIN: the ninth gate MXFORM + MXPOS idx-scoped + the record -------
MX_MAIN = base.replace_once(
    MX_MAIN,
    "# ==================== THE MX CENSUS (r427: the idx/mamba round-trip gates) ====================\n",
    "# ==================== THE MX CENSUS (r428: the idx/mamba round-trip gates + the line-form law) "
    "================\n",
    "the mx census title")
MX_MAIN = base.replace_once(
    MX_MAIN,
    "# capture-only: an RT-FAIL line is recorded, never a raised engine.\n",
    "# capture-only: an RT-FAIL line is recorded, never a raised engine.\n"
    "# THE PREFIX LAW (r428): the r427 census matched its forms at column 0\n"
    "# and the live serve log carries the vllm log prefix there -- \"(Worker_TP0\n"
    "# pid=963) [r427mx] store ...\" (vllm/utils/system_utils.py:_add_prefix,\n"
    "# decorate_logs on stdout AND stderr) -- so it read 0 of 2392 registry\n"
    "# lines and six of its eight gates FAILED over the empty read (the r427\n"
    "# escape analysis: the offline proof printed bare lines). The r428 census\n"
    "# strips the prefix once per line and accounts EVERY tagged line as pfx /\n"
    "# nopfx / stray; MXFORM gates stray == 0 (a tagged line no form parsed is\n"
    "# the silent-shortfall class itself). MXPOS is scoped to the idx tier: the\n"
    "# mamba store seat rides the adapter's hashes-branch store (lmcache 0.5.6\n"
    "# ChunkedTokenDatabase.process_tokens yields a CUMULATIVE DUMMY span per\n"
    "# (hash, offset) pair -- start_idx = 0 -- while every mamba LOAD carries\n"
    "# the true chunk start), so pos=0 is STRUCTURAL at that tier and is\n"
    "# RECORDED (R428_C_MXPOSMAM), never gated; the mamba key-lineage term is\n"
    "# r429's mamba key-lineage registry.\n",
    "the mx census comment")
MX_MAIN = base.replace_once(
    MX_MAIN,
    'MXMIS=$(vfield "$MXG" missing)\n',
    'MXMIS=$(vfield "$MXG" missing)\n'
    'MXSTRAY=$(vfield "$MXG" stray)\n'
    'MXPFX=$(vfield "$MXG" pfx)\n'
    'MXNOPFX=$(vfield "$MXG" nopfx)\n'
    'MXNAMES=$(vfield "$MXG" names)\n'
    'MXPOSKI=$(vfield "$MXG" lposki)\n'
    'MXPOSMI=$(vfield "$MXG" lposmi)\n'
    'MXPOSUKI=$(vfield "$MXG" lposuki)\n'
    'MXPOSKM=$(vfield "$MXG" lposkm)\n'
    'MXPOSMM=$(vfield "$MXG" lposmm)\n'
    'MXPOSUKM=$(vfield "$MXG" lposukm)\n'
    'MXS0=$(vfield "$MXG" mam_s0)\n'
    'MXS1=$(vfield "$MXG" mam_s1)\n',
    "the mx gate reads")
MX_MAIN = base.replace_once(
    MX_MAIN,
    'if [ "${MXWRAP:-0}" -ge 2 ] && [ "${MXWFAIL:-1}" = "0" ] && [ "${MXRTF:-1}" = "0" ]; then\n',
    r'''if [ "${MXSTRAY:-1}" = "0" ]; then
'''
    '  echo "R427_C_MXFORM_OK (pfx=${MXPFX:-NA} nopfx=${MXNOPFX:-NA} stray=0 names=${MXNAMES:-NA} '
    '-- every tagged registry line\n'
    r'''+ READ: the vllm 0.30.0 log prefix '(<process> pid=<pid>) ' stripped once per line [the r427 census matched
+ column 0 and read 0 of 2392 lines]; the counts cover every file read [each window + the whole serve log:
+ a window's lines are read twice by construction]; nopfx = the bare offline-proof form; stray = a tagged
+ line NO form parsed [0 = the silent-shortfall class CLOSED]; names = the per-process prefix census over
+ every file read, bnames = the serve log's own])"
else
  echo "R427_C_MXFORM: FAIL (stray=${MXSTRAY:-NA} pfx=${MXPFX:-NA} nopfx=${MXNOPFX:-NA} -- a tagged registry line no
+ known form parsed: the census is PARTIALLY BLIND [the r427 class was 2392 of 2392]; read the mx_stray lines
+ in $D/mx_census.txt)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${MXWRAP:-0}" -ge 2 ] && [ "${MXWFAIL:-1}" = "0" ] && [ "${MXRTF:-1}" = "0" ]; then
''',
    "the MXFORM gate")
MX_MAIN = base.block_replace(
    MX_MAIN,
    'if [ "${MXPOSM:-1}" = "0" ] && [ "${MXPOSK:-0}" -ge 1 ]; then\n',
    '+ load ever matched its start, or none carried one]; read the mx_census lines in $D/mx_census.txt)"\n'
    '  GATE_FAIL=$((GATE_FAIL+1))\nfi\n',
    r'''if [ "${MXPOSMI:-1}" = "0" ] && [ "${MXPOSKI:-0}" -ge 1 ]; then
  echo "R427_C_MXPOS_OK (posk_idx=${MXPOSKI} posm_idx=0 posunk_idx=${MXPOSUKI:-NA} -- every NON-ZERO idx hit was stored
+ under THIS load's chunk start: the key lineage held at the idx tier [zero objects are position-vacuous; posunk =
+ no start passed]; the mam tier's position term is RECORDED below, never gated: its store seat carries the
+ hashes-branch dummy span)"
else
  echo "R427_C_MXPOS: FAIL (posk_idx=${MXPOSKI:-NA} posm_idx=${MXPOSMI:-NA} posunk_idx=${MXPOSUKI:-NA} -- posm_idx>0 =
+ an idx hit stored under ANOTHER chunk start [the key-lineage class]; posk_idx=0 = the position term UNREADABLE
+ on this leg [no idx load ever matched its start, or none carried one]; read the mx_census lines in
+ $D/mx_census.txt)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
'''
    'echo "R427_C_MXPOSMAM (RECORDED, never a gate: mam loads pos=1 ${MXPOSKM:-NA} pos=0 ${MXPOSMM:-NA} '
    'posunk ${MXPOSUKM:-NA}\n'
    r'''+ over the loaded windows; mam stores start=0 ${MXS0:-NA} start>0 ${MXS1:-NA} whole-log -- THE MAMBA SEAT'S
+ START GEOMETRY: the adapter's mamba store rides the hashes branch [mamba_engine.store(None, hashes=, offsets=,
+ slot_mapping=dummy_slots)]; lmcache 0.5.6 ChunkedTokenDatabase.process_tokens yields a CUMULATIVE DUMMY span
+ per (hash, offset) pair [start_idx = 0, then the offsets], so a one-hash store logs start=0 while the load
+ carries the true chunk start -> pos=0 STRUCTURAL at that seat; the mamba boundary's identity is the HASH KEY
+ [the prefix hash through the boundary]; the r427 bank: 134 mam stores at start=0, 42 mam loads pos=0 hit=1;
+ the key-lineage term at this tier is r429's mamba key-lineage registry)"
''',
    "the MXPOS gate")
MX_MAIN = base.block_replace(
    MX_MAIN,
    'MXV="loaded_win_${MXLW:-NA}_empty_${MXL0:-NA}_loads_${MXLL:-NA}_miss_${MXMISS:-NA}_posk_${MXPOSK:-NA}\n',
    '+_p2_${MXP2L:-NA}_${MXP2P:-NA}_p1win_${MXP1S:-NA}_${MXP1A:-NA}_${MXP1I:-NA}_${MXP1M:-NA}_wrap_${MXWRAP:-NA}"\n',
    r'''MXV="loaded_win_${MXLW:-NA}_empty_${MXL0:-NA}_loads_${MXLL:-NA}_miss_${MXMISS:-NA}_posk_${MXPOSK:-NA}
+_posm_${MXPOSM:-NA}_posunk_${MXPOSU:-NA}_p1n_${MXP1N:-NA}_nat_${MXNL:-NA}_armed_idx_${MXAI:-NA}_armed_mam_${MXAM:-NA}
+_p2_${MXP2L:-NA}_${MXP2P:-NA}_p1win_${MXP1S:-NA}_${MXP1A:-NA}_${MXP1I:-NA}_${MXP1M:-NA}_wrap_${MXWRAP:-NA}
+_poski_${MXPOSKI:-NA}_posmi_${MXPOSMI:-NA}_poskm_${MXPOSKM:-NA}_posmm_${MXPOSMM:-NA}_pfx_${MXPFX:-NA}_nopfx_${MXNOPFX:-NA}
+_stray_${MXSTRAY:-NA}_mam_s0_${MXS0:-NA}_mam_s1_${MXS1:-NA}"
''',
    "the MXV terms")
MX_MAIN = MX_MAIN.replace("R427_C_MX", "R428_C_MX")

MX_GATES = ("MXFORM", "MXWRAP", "MXARM", "MXLOAD", "MXPOS", "MXP1", "MXNAT", "MXVAC", "MXWINDOWS")

# ---- the three r427 battery texts the live record retired -------------------
BAT_EDITS = (
    ("the payload-builder contract comment",
     "  # full recompute every repeat). A deterministic loaded-content class\n"
     "  # reproduces 4/4 loaded and 0/4 native (ISOLATION-CONVICTED); a\n"
     "  # per-request coin fires natively at its own rate and the Fisher arm\n"
     "  # arbitrates. Greedy = temperature 0 with logprobs 2; sampled =\n",
     "  # full recompute every repeat). The contract class is SIDE-SPECIFIC:\n"
     "  # ISOLATION-CONVICTED = the R*L repeats degenerate 4/4 loaded and the\n"
     "  # R*N repeats 0/4 native (a deterministic loaded-content class); its\n"
     "  # REVERSE is a NATIVE-side class -- RECORDED, never a loaded-lane defect\n"
     "  # (the r427 bank read iso_l_deg=0/4 vs iso_n_deg=2/4: degeneracy is not\n"
     "  # a loaded-side monopoly); a per-request coin fires at its own rate\n"
     "  # and the Fisher arm arbitrates. Greedy = temperature 0 with logprobs\n"
     "  # 2; sampled =\n"),
    ("the battery_cell contract comment",
     "  # UNREADABLE / SIGNATURE-BROKEN / ISOLATION-CONVICTED (the R*L repeats\n"
     "  # degenerate 4/4 loaded and the R*N repeats 0/4 native -- the deterministic\n"
     "  # loaded-content class isolated) / BROKEN-DEGENERATE-RATE (the loaded-side\n"
     "  # degenerate enrichment real at the one-sided hypergeometric p < 0.05 over\n"
     "  # the 17+17 Fisher population) / ORACLE-UNSTABLE / HELD-KNOWN /\n",
     "  # UNREADABLE / SIGNATURE-BROKEN / ISOLATION-CONVICTED (the R*L repeats\n"
     "  # degenerate 4/4 loaded and the R*N repeats 0/4 native -- the deterministic\n"
     "  # loaded-content class isolated; its REVERSE a native-side class, RECORDED\n"
     "  # [the r427 bank: 0/4 loaded vs 2/4 native]) / BROKEN-DEGENERATE-RATE (the\n"
     "  # loaded-side degenerate enrichment real at the one-sided hypergeometric\n"
     "  # p < 0.05 over the 17+17 Fisher population) / ORACLE-UNSTABLE / HELD-KNOWN /\n"),
    ("the contract FAIL echo",
     "ISOLATION-CONVICTED = the L4 class reproduced 4/4 loaded and 0/4 native [a deterministic loaded-content defect]",
     "ISOLATION-CONVICTED = the R*L repeats degenerate 4/4 loaded and 0/4 native [a deterministic "
     "loaded-content class]"),
)
