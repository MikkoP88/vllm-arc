"""r429 -- the runner's r429 shell blocks (THE KVTAG LADDER).

KV_PY is the NEW kvtag census body: the carried census LAWS (the prefix
law, the kv() parser, the bare-CR + missing-file law, the accounting law,
the sorted window walk) are SLICED byte-identical out of the tracked r428
census body (sb28.MX_PY -- never a retype of a carried byte); the
form-specific state + branches + totals are NEW authored blocks over the
r429 overlay's OWN print forms (every form read from the emitted overlay
bytes and the patched adapter's logger lines; the tag proof's LINE_FORMS /
BOOT_FORMS are the binding population and arm T the binding contract: the
seat's third argv selects the mode, the readback lines kvtag_census P2 /
P1, kvtag_boot, kvtag_gate carry the pfx / nopfx / stray / names fields).
KV_FUNC is the census function (its seat line byte-equal to the tag
proof's CENSUS_SEAT -- the proof's arm T extracts it from the runner's
bytes and calls the body back). KV_MAIN is the census call + the vfield
reads + the eight R429_TAG gates + the KTV record. r429_gen_splice.py
splices; r429_make_runner.py judges the emitted bytes."""

import r428_shell_blocks as sb28

MX = sb28.MX_PY  # the derivation source: the r428 census body (rides verbatim)


def _seg(start, end):
    """Slice MX_PY from its first ``start`` to the first ``end`` (the law
    bytes ride by construction -- the maker re-proves each against MX).
    End-EXCLUSIVE: the end line belongs to the next segment (or, for the
    accounting law, is appended as the function's own return)."""
    i = MX.index(start)
    j = MX.index(end, i)
    return MX[i:j]


# ---- the carried segments (sliced, never retyped) ---------------------------
SEG_HEAD = MX[:MX.index('LOADED = {"P2"}')]  # the imports + the argv read
SEG_SETS = _seg('LOADED = {"P2"}', "# THE PREFIX LAW (r428;")
SEG_KV = _seg("ANSI = re.compile", "def census(path):")  # ANSI + PFX + kv()
SEG_CENSUS_HEAD = _seg("def census(path):", "    st = {")  # the def + the bare-CR law
SEG_CENSUS_OPEN = _seg('    try:\n        data = open', "    for raw in data.split")
SEG_LOOP_HEAD = _seg("    for raw in data.split", '        if "[r427mx]" not in s')
SEG_PARSED = _seg("        parsed = False\n", '        if s.startswith("[mxwrap] ")')
_RETURN_OK = '    return st, "ok"\n'
SEG_ACCOUNTING = _seg("        # THE ACCOUNTING LAW:", _RETURN_OK) + _RETURN_OK
SEG_SORT = _seg("for tag in sorted(", "    st, state = census(")
SEG_CENSUS_CALL = _seg("    st, state = census(", '    if state == "missing":')
SEG_MISS = _seg('    if state == "missing":', "    if tag in LOADED:")
SEG_ACC = _seg('    for k in ("pfx", "nopfx", "stray"):', '    for nm, c in st["names"].items():')
SEG_NAMES = _seg('    for nm, c in st["names"].items():', '    print("mx_census')
SEG_STRAY_LOOP = _seg('    for smp in st["stray_lines"]:', "boot, boot_state = census(servelog)")
SEG_BOOT = _seg("boot, boot_state = census(servelog)", "boot_names = ")
SEG_JOIN_BOOT = _seg("boot_names = ", 'for smp in boot["stray_lines"]:')
SEG_JOIN_ALL = _seg("all_names = ", 'print("mx_gate ')

# the stray loop rides with ONE re-labelled token (its print names this
# census); everything else is a verbatim slice
STRAY_REPL = ('print("mx_stray {} {}".format(tag, smp))',
              'print("kvtag_stray {} {}".format(tag, smp))')
SEG_STRAY_KV = SEG_STRAY_LOOP.replace(*STRAY_REPL)

# the carried-segment witnesses: (the KV_PY text, the MX bytes it derives
# from) -- the maker re-proves each pair (the KV text once in KV_PY, the MX
# bytes once in MX, and the pair equal or the documented re-label)
SEGMENTS = tuple(
    (t, t) for t in (SEG_HEAD, SEG_SETS, SEG_KV, SEG_CENSUS_HEAD, SEG_CENSUS_OPEN,
                     SEG_LOOP_HEAD, SEG_PARSED, SEG_ACCOUNTING, SEG_SORT,
                     SEG_CENSUS_CALL, SEG_MISS, SEG_ACC, SEG_NAMES, SEG_BOOT,
                     SEG_JOIN_BOOT, SEG_JOIN_ALL)) + ((SEG_STRAY_KV, SEG_STRAY_LOOP),)

# ---- the authored blocks -----------------------------------------------------
NEW_ARGV = '''\
# THE MODE ARGV (r429): the seat's third argv selects THIS census -- the
# tag proof's arm T extracts the seat + body and calls them back with
# "kvtag"; any other argv REFUSES (a census is mode-named by contract,
# never a fallback read)
if len(sys.argv) < 4 or sys.argv[3] != "kvtag":
    print("kvtag_refuse mode="
          + (sys.argv[3] if len(sys.argv) > 3 else "absent"), file=sys.stderr)
    sys.exit(2)
'''

NEW_COMMENT = '''\
# THE PREFIX LAW (the r429 block's registry rides the law the r428 census
# proved over 2392 live lines): every worker print() in the live serve
# log carries the vllm log prefix at column 0 -- "(Worker_TP0 pid=963)
# [kvkey] n=0 ..." -- written by vllm/utils/system_utils.py:_add_prefix
# (installed on stdout AND stderr by decorate_logs: the EngineCore + every
# TP worker; the plain form on a redirected stream, the CYAN/RESET-wrapped
# form on a tty). The prefix is stripped ONCE per line (ANSI first); the
# patched adapter's own [kvtag] / [kvtag-true] logger lines carry their
# tag MID-LINE (substring branches below). pfx / nopfx / stray account
# EVERY tagged line [pfx = prefixed and parsed; nopfx = bare and parsed
# -- the offline proof's form; stray = tagged but NO known form parsed
# -- the silent-shortfall class the r427 escape was]; names = the prefix
# census per process.
'''

NEW_HELPER = '''\


def _int(v, default=0):
    # a tolerant int: a malformed field never kills the census (the gate
    # line is the census's own contract -- a dead census is every gate NA,
    # the vacuous class this leg exists to close)
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


'''

NEW_STATE = '''\
    st = {"keys": 0, "keys_tagged": 0, "keys_untagged": 0, "keys_lost": 0,
          "keycap": 0, "keyfail": 0, "ops": 0, "op_store": 0, "op_lookup": 0,
          "op_retrieve": 0, "opfail": 0, "op_tagged": 0, "op_bad": 0,
          "op_kn": 0, "op_ret": 0, "hits": 0, "hit_sum": 0, "hit_zero": 0,
          "hitfail": 0, "cap1": 0, "cap2": 0, "cap3": 0, "cap3_miss": 0,
          "cap4": 0, "capfail": 0, "cap3_judged": 0, "cap3_rt": 0,
          "cap3_bad": 0, "cap3_ranks": {}, "wrap": 0,
          "wrap_full": 0, "wrap_fail": 0, "wrap_deferred": 0, "seed": 0,
          "seed_seats": 0, "seed_fail": 0, "seed_deferred": 0, "adapter": 0,
          "role_worker": 0, "role_sched": 0, "sig_none": 0, "compose_err": 0,
          "true": 0, "true_sig_none": 0, "true_rows_bad": 0, "true_dt_bad": 0,
          "true_engines": 0, "pfx": 0, "nopfx": 0, "stray": 0, "names": {},
          "sigs": set(), "stray_lines": []}
'''

NEW_FILTER = '''\
        if not any(t in s for t in ("[kvkey]", "[kvop]", "[kvhit]", "[cap1]",
                                    "[cap2]", "[cap3]", "[cap4]", "[kvwrap]",
                                    "[kvseedwrap]", "[kvtag")):
            continue
'''

NEW_BRANCHES = '''\
        if s.startswith("[kvwrap] "):
            # THE r429 BLOCK'S BOOT LINES (the key seat + the engine ops +
            # the storage-manager seats + the 4/4 connector seats):
            # installed = armed, the full set; deferred = a mid-import
            # process that re-tries; NOT-INSTALLED / PROBE-FAIL = failures
            rest = s[len("[kvwrap] "):]
            if rest.startswith("installed"):
                st["wrap"] += 1
                st["wrap_full"] += int("conn=4/4" in rest)
                parsed = True
            elif rest.startswith("deferred"):
                st["wrap_deferred"] += 1
                parsed = True
            elif (rest.startswith("NOT-INSTALLED")
                  or rest.startswith("PROBE-FAIL")):
                st["wrap_fail"] += 1
                parsed = True
        elif s.startswith("[kvseedwrap] "):
            # the p41 seed-write glue seats over the real module functions
            rest = s[len("[kvseedwrap] "):]
            if rest.startswith("installed"):
                st["seed"] += 1
                st["seed_seats"] = max(st["seed_seats"],
                                       _int(kv(s).get("seats")))
                parsed = True
            elif rest.startswith("deferred"):
                st["seed_deferred"] += 1
                parsed = True
            elif (rest.startswith("NOT-INSTALLED")
                  or rest.startswith("PROBE-FAIL")):
                st["seed_fail"] += 1
                parsed = True
        elif s.startswith("[kvkey] "):
            # THE KEY SEAT (TokenDatabase._make_key_by_hash: the ABC + every
            # subclass override): one n= line per key made -- tag=1 the tag
            # rode the key, tag=0 a key-making path OUTSIDE the funnel;
            # lost=1 the F1-class (the configs carried a tag the made key
            # DROPPED); CAP once at the KEYMAX ceiling
            rest = s[len("[kvkey] "):]
            if rest.startswith("n="):
                d = kv(s)
                st["keys"] += 1
                tagged = _int(d.get("tag"))
                st["keys_tagged"] += int(tagged == 1)
                st["keys_untagged"] += int(tagged == 0)
                st["keys_lost"] += int(_int(d.get("lost")) != 0)
                parsed = True
            elif rest.startswith("CAP "):
                st["keycap"] += 1
                parsed = True
            elif rest.startswith("KEY-FAIL"):
                st["keyfail"] += 1
                parsed = True
        elif s.startswith("[kvop] "):
            # THE ENGINE OPS (store / lookup / retrieve through their seats,
            # the lookup-server thread included): kn == kt + ku is the
            # per-op conservation law; ret= the lookup's answer length
            rest = s[len("[kvop] "):]
            if rest.startswith("op="):
                d = kv(s)
                st["ops"] += 1
                if d.get("op") in ("store", "lookup", "retrieve"):
                    st["op_" + d["op"]] += 1
                st["op_tagged"] += int(_int(d.get("tag")) > 0)
                kn, kt, ku = d.get("kn"), d.get("kt"), d.get("ku")
                if kn is not None and kt is not None and ku is not None:
                    st["op_bad"] += int(_int(kt) + _int(ku) != _int(kn))
                    st["op_kn"] = max(st["op_kn"], _int(kn))
                if d.get("ret") is not None:
                    st["op_ret"] = max(st["op_ret"], _int(d["ret"]))
                parsed = True
            elif rest.startswith("OP-FAIL"):
                st["opfail"] += 1
                parsed = True
        elif s.startswith("[kvhit] "):
            # THE PREFIX-HIT AUTHORITY (batched_contains: hit= the promised
            # depth, n= the queried length)
            if s[len("[kvhit] "):].startswith("CAP-FAIL"):
                st["hitfail"] += 1
            else:
                d = kv(s)
                st["hits"] += 1
                h = _int(d.get("hit"))
                st["hit_sum"] += h
                st["hit_zero"] += int(h == 0)
            parsed = True
        elif s.startswith("[cap1] ") or s.startswith("[cap4] "):
            # the idx-tier gather (cap1: from_gpu) + the load readback
            # (cap4: to_gpu) + the mamba seed seats -- the tier= line
            # classes (a blocks= value may carry a space: counted, never
            # kv-parsed -- the space-in-value law)
            if s[7:].startswith("CAP-FAIL"):
                st["capfail"] += 1
            else:
                st[s[1:5]] += 1
            parsed = True
        elif s.startswith("[cap2] "):
            # THE ARMED-PUT DIGEST (the pass-1 window's stores, the digest
            # taken BEFORE the put: the registry the loads are judged against)
            if s[len("[cap2] "):].startswith("CAP-FAIL"):
                st["capfail"] += 1
            else:
                st["cap2"] += 1
            parsed = True
        elif s.startswith("[cap3] "):
            # THE GET READBACK (batched_get: judged = the object was in the
            # armed registry; rt = 1 the stored digest == the retrieved
            # bytes -- THE BYTE ROUND TRIP; a miss= line = a get the armed
            # registry never answered). THE D18 JUDGE LAW (the r430 bank's
            # review): every judged object counts its OWN verdict -- a max()
            # roll-up lets one good TP0 object mask a broken TP1 readback
            # (cap3_bad, summed per object, closes the mask) -- and the
            # rank join (cap3_ranks) names WHICH TP ranks READ BACK [a
            # judged>=1 line -- a judged=0 line never read back, it counts
            # bad + stays out of the join]: the CAPS gate demands BOTH TP
            # ranks (an absent rank = FAIL). The max terms judged / rt stay
            # on the gate line as the recorded covariates they always
            # were; the gate no longer trusts them alone.
            rest = s[len("[cap3] "):]
            if rest.startswith("CAP-FAIL"):
                st["capfail"] += 1
            else:
                d = kv(s)
                if "judged" in d:
                    st["cap3"] += 1
                    j = _int(d.get("judged"))
                    if j >= 1 and m:
                        nm = m.group("name")
                        st["cap3_ranks"][nm] = st["cap3_ranks"].get(nm, 0) + 1
                    st["cap3_judged"] = max(st["cap3_judged"], j)
                    rt = _int(d.get("rt"), -1)
                    if rt >= 0:
                        st["cap3_rt"] = max(st["cap3_rt"], rt)
                    if j < 1 or rt != 1:
                        st["cap3_bad"] += 1
                else:
                    st["cap3_miss"] += 1
            parsed = True
        elif "[kvtag-true] sig=" in s:
            # THE REGISTRY INVENTORY (the patched adapter's [kvtag-true], one
            # line per worker process: sig= the composed signature, engines=
            # the builder registry's rows, rows_eq / dt_ok the r248 row law +
            # the lane's dtype claim measured at the seat)
            d = kv(s)
            st["true"] += 1
            st["true_sig_none"] += int(d.get("sig", "none") == "none")
            if d.get("sig") not in (None, "none"):
                st["sigs"].add(d["sig"])
            st["true_rows_bad"] += int(_int(d.get("rows_eq"), -1) != 1)
            st["true_dt_bad"] += int(_int(d.get("dt_ok"), -1) != 1)
            st["true_engines"] = max(st["true_engines"], _int(d.get("engines")))
            parsed = True
        elif "[kvtag] compose_error=" in s:
            st["compose_err"] += 1
            parsed = True
        elif "[kvtag] role=" in s:
            # THE FUNNEL'S OWN BOOT LINE (printed in BOTH roles: the
            # scheduler's lookup keys and the worker's store / retrieve keys
            # are one string by construction; sig=none = the degrade law or
            # the VLLM_ARC_LMC_KVTAG=0 falsification switch)
            d = kv(s)
            st["adapter"] += 1
            st["role_worker"] += int(d.get("role") == "worker")
            st["role_sched"] += int(d.get("role") == "scheduler")
            st["sig_none"] += int(d.get("sig", "none") == "none")
            # THE ROLE-SYMMETRY TERM: every real sig over the role lines AND
            # the [kvtag-true] inventory lines joins ONE set -- the
            # scheduler's lookup keys and the worker's store keys are one
            # string by construction, so a healthy engine reports nsigs=1
            if d.get("sig") not in (None, "none"):
                st["sigs"].add(d["sig"])
            parsed = True
'''

_WIN_PRINT = '''    print("kvtag_census {} {} keys={} tagged={} untagged={} lost={} keycap={} "
          "keyfail={} ops={} store={} lookup={} retrieve={} opfail={} "
          "op_tagged={} op_bad={} hits={} hit_sum={} hit_zero={} cap1={} "
          "cap2={} cap3={} cap4={} capfail={} wrap={} seed={} adapter={} "
          "pfx={} nopfx={} stray={}".format(
              tag, state, st["keys"], st["keys_tagged"], st["keys_untagged"],
              st["keys_lost"], st["keycap"], st["keyfail"], st["ops"],
              st["op_store"], st["op_lookup"], st["op_retrieve"],
              st["opfail"], st["op_tagged"], st["op_bad"], st["hits"],
              st["hit_sum"], st["hit_zero"], st["cap1"], st["cap2"],
              st["cap3"], st["cap4"], st["capfail"], st["wrap"], st["seed"],
              st["adapter"], st["pfx"], st["nopfx"], st["stray"]))
'''

_BOOT_PRINT = '''\
for smp in boot["stray_lines"]:
    print("kvtag_stray SERVE {}".format(smp))
print("kvtag_boot {} wrap={} wrap_full={} wrap_fail={} wrap_deferred={} "
      "seed={} seed_seats={} seed_fail={} seed_deferred={} adapter={} "
      "role_worker={} role_sched={} sig_none={} compose_err={} nsigs={} sigs={} true={} "
      "true_sig_none={} true_rows_bad={} true_dt_bad={} true_engines={} keys={} "
      "tagged={} untagged={} lost={} ops={} pfx={} nopfx={} stray={} names={} "
      "(the r429 registry's boot lines [kvwrap / kvseedwrap] + the patched "
      "adapter's [kvtag] role / [kvtag-true] inventory + the whole-log key / "
      "op counts over the serve log [pfx = the live prefixed lines read; "
      "nopfx = the bare offline form; stray = tagged but unparsed; names = "
      "the prefix census per process; nsigs / sigs = the DISTINCT real "
      "signatures over the role + inventory lines -- ONE in a healthy "
      "engine])".format(
          boot_state, boot["wrap"], boot["wrap_full"], boot["wrap_fail"],
          boot["wrap_deferred"], boot["seed"], boot["seed_seats"],
          boot["seed_fail"], boot["seed_deferred"], boot["adapter"],
          boot["role_worker"], boot["role_sched"], boot["sig_none"],
          boot["compose_err"], len(boot["sigs"]),
          "|".join(sorted(boot["sigs"])) or "-", boot["true"], boot["true_sig_none"],
          boot["true_rows_bad"], boot["true_dt_bad"], boot["true_engines"],
          boot["keys"], boot["keys_tagged"], boot["keys_untagged"],
          boot["keys_lost"], boot["ops"], boot["pfx"], boot["nopfx"],
          boot["stray"], boot_names))
'''

_GATE_PRINT = '''\
print("kvtag_gate keys={} tagged={} untagged={} lost={} keycap={} "
      "keyfail={} ops={} store={} lookup={} retrieve={} opfail={} "
      "op_tagged={} op_bad={} op_kn={} op_ret={} hits={} hit_sum={} "
      "hit_zero={} hitfail={} cap1={} cap2={} cap3={} cap4={} capfail={} "
      "judged={} rt={} miss3={} bad3={} ranks={} capranks={} wrap={} "
      "wrap_full={} wrap_fail={} seed={} "
      "seed_seats={} seed_fail={} adapter={} role_worker={} role_sched={} "
      "sig_none={} compose_err={} nsigs={} sigs={} true={} true_sig_none={} "
      "true_rows_bad={} true_dt_bad={} true_engines={} missing={} "
      "pfx={} nopfx={} stray={} names={} bnames={}".format(
          boot["keys"], boot["keys_tagged"], boot["keys_untagged"],
          boot["keys_lost"], boot["keycap"], boot["keyfail"], boot["ops"],
          boot["op_store"], boot["op_lookup"], boot["op_retrieve"],
          boot["opfail"], boot["op_tagged"], boot["op_bad"], boot["op_kn"],
          boot["op_ret"], boot["hits"], boot["hit_sum"], boot["hit_zero"],
          boot["hitfail"], boot["cap1"], boot["cap2"], boot["cap3"],
          boot["cap4"], boot["capfail"], boot["cap3_judged"], boot["cap3_rt"],
          boot["cap3_miss"], boot["cap3_bad"], len(boot["cap3_ranks"]),
          ",".join("{}:{}".format(nm, c) for nm, c in
                   sorted(boot["cap3_ranks"].items())) or "-",
          boot["wrap"], boot["wrap_full"], boot["wrap_fail"],
          boot["seed"], boot["seed_seats"], boot["seed_fail"], boot["adapter"],
          boot["role_worker"], boot["role_sched"], boot["sig_none"],
          boot["compose_err"], len(boot["sigs"]),
          "|".join(sorted(boot["sigs"])) or "-", boot["true"], boot["true_sig_none"],
          boot["true_rows_bad"], boot["true_dt_bad"], boot["true_engines"],
          tot["missing"], tot["pfx"], tot["nopfx"],
          tot["stray"], all_names, boot_names))
'''

NEW_TOTALS = (
    'tot = dict(keys=0, keys_tagged=0, keys_untagged=0, keys_lost=0, keycap=0,\n'
    "           keyfail=0, ops=0, op_store=0, op_lookup=0, op_retrieve=0,\n"
    "           opfail=0, op_tagged=0, op_bad=0, op_kn=0, op_ret=0, hits=0,\n"
    "           hit_sum=0, hit_zero=0, hitfail=0, cap1=0, cap2=0, cap3=0,\n"
    "           cap3_miss=0, cap4=0, capfail=0, cap3_judged=0, cap3_rt=0,\n"
    "           cap3_bad=0,\n"
    "           wrap=0, wrap_full=0, wrap_fail=0, wrap_deferred=0, seed=0,\n"
    "           seed_seats=0, seed_fail=0, seed_deferred=0, adapter=0,\n"
    "           role_worker=0, role_sched=0, sig_none=0, compose_err=0,\n"
    "           true=0, true_sig_none=0, true_rows_bad=0, true_dt_bad=0,\n"
    "           true_engines=0, missing=0, pfx=0, nopfx=0, stray=0)\n"
    "names = {}\n"
    + SEG_SORT + SEG_CENSUS_CALL + SEG_MISS
    + '''    for k in ("keys", "keys_tagged", "keys_untagged", "keys_lost",
              "keycap", "keyfail", "ops", "op_store", "op_lookup",
              "op_retrieve", "opfail", "op_tagged", "op_bad", "hits",
              "hit_sum", "hit_zero", "hitfail", "cap1", "cap2", "cap3",
              "cap3_miss", "cap4", "capfail", "cap3_bad", "wrap", "wrap_full", "wrap_fail",
              "wrap_deferred", "seed", "seed_fail", "seed_deferred",
              "adapter", "role_worker", "role_sched", "sig_none",
              "compose_err", "true", "true_sig_none", "true_rows_bad",
              "true_dt_bad"):
        tot[k] += st[k]
    for k in ("op_kn", "op_ret", "cap3_judged", "cap3_rt", "seed_seats",
              "true_engines"):
        tot[k] = max(tot[k], st[k])
'''
    + SEG_ACC + SEG_NAMES + _WIN_PRINT + SEG_STRAY_KV
    + SEG_BOOT + SEG_JOIN_BOOT + _BOOT_PRINT + SEG_JOIN_ALL + _GATE_PRINT)

# the raw authored parts (the maker's plus_law census registers each)
RAW_NEW = (NEW_ARGV, NEW_COMMENT, NEW_HELPER, NEW_STATE, NEW_FILTER, NEW_BRANCHES,
           NEW_TOTALS)

# ---- KV_PY: the assembled census body ---------------------------------------
# the helper sits BETWEEN kv() and census(): a def inside census() would end
# the function before its body
KV_PY = (SEG_HEAD + NEW_ARGV + SEG_SETS + NEW_COMMENT + SEG_KV + NEW_HELPER
         + SEG_CENSUS_HEAD + NEW_STATE + SEG_CENSUS_OPEN + SEG_LOOP_HEAD
         + NEW_FILTER + SEG_PARSED + NEW_BRANCHES + SEG_ACCOUNTING + "\n\n"
         + NEW_TOTALS)

# the fusion witness: the heredoc closes with a blank line + PYEOF right
# after the gate print's close (the same shape as the mx census heredoc)
KV_LAST = '          tot["stray"], all_names, boot_names))\n'
KV_REFUSE = "kvtag_refuse"

# ---- KV_FUNC: the census function -------------------------------------------
# the seat line is the tag proof's own CENSUS_SEAT byte-form; the mx census
# seat (no third argv) stays DISTINCT so both heredocs coexist -- the r428
# proof's arm T extracts the mx census from THESE bytes at the leg preflight
KV_SEAT = '  python3 - "$D/bat/win" "$D/serveC_afterbat.log" kvtag <<\'PYEOF\'\n'
KV_FUNC = (
    'kvtag_census_all() {  # THE KVTAG CENSUS: the engine KV-dtype identity tag\n'
    "  # over the banked windows (the r429 block's registry + the patched\n"
    "  # adapter's own lines). Runs AFTER mx_census_all over the same window\n"
    "  # set + the whole serve log; the seat's third argv selects the kvtag\n"
    "  # mode -- the tag proof's arm T contract. A FAIL here is a census /\n"
    "  # registry read, never an engine state.\n"
    + KV_SEAT + KV_PY + "\nPYEOF\n}\n")

# ---- KV_MAIN: the census call + the vfield reads + the eight gates ----------
KV_MAIN = (
    '# ---- THE KVTAG CENSUS + GATES (the r429 deliverable: the engine KV-dtype\n'
    '# identity tag\'s whole-log truth over the same window set the mx census\n'
    '# read; the gate line\'s content terms come from the WHOLE SERVE LOG\'s own\n'
    '# census -- the windows are its slices, the double-read is the accounting\n'
    '# law) ----\n'
    'kvtag_census_all > "$D/kvtag_census.txt" 2>&1 || true\n'
    'cat "$D/kvtag_census.txt" | tee -a "$D/markers.txt"\n'
    'TGG=$(grep -m1 "^kvtag_gate " "$D/kvtag_census.txt" 2>/dev/null || true)\n'
    'TGK=$(vfield "$TGG" keys)\n'
    'TGTG=$(vfield "$TGG" tagged)\n'
    'TGU=$(vfield "$TGG" untagged)\n'
    'TGL=$(vfield "$TGG" lost)\n'
    'TGKC=$(vfield "$TGG" keycap)\n'
    'TGF=$(vfield "$TGG" keyfail)\n'
    'TGO=$(vfield "$TGG" ops)\n'
    'TGS=$(vfield "$TGG" store)\n'
    'TGLO=$(vfield "$TGG" lookup)\n'
    'TGRV=$(vfield "$TGG" retrieve)\n'
    'TGOF=$(vfield "$TGG" opfail)\n'
    'TGTO=$(vfield "$TGG" op_tagged)\n'
    'TGBAD=$(vfield "$TGG" op_bad)\n'
    'TGKN=$(vfield "$TGG" op_kn)\n'
    'TGRET=$(vfield "$TGG" op_ret)\n'
    'TGH=$(vfield "$TGG" hits)\n'
    'TGHF=$(vfield "$TGG" hit_sum)\n'
    'TGZF=$(vfield "$TGG" hit_zero)\n'
    'TGHF2=$(vfield "$TGG" hitfail)\n'
    'TGC1=$(vfield "$TGG" cap1)\n'
    'TGC2=$(vfield "$TGG" cap2)\n'
    'TGC3=$(vfield "$TGG" cap3)\n'
    'TGC4=$(vfield "$TGG" cap4)\n'
    'TGCF=$(vfield "$TGG" capfail)\n'
    'TGJ=$(vfield "$TGG" judged)\n'
    'TGRT=$(vfield "$TGG" rt)\n'
    'TGBAD3=$(vfield "$TGG" bad3)\n'
    'TGRANKS=$(vfield "$TGG" ranks)\n'
    'TGBW=$(vfield "$TGG" wrap)\n'
    'TGBWF=$(vfield "$TGG" wrap_full)\n'
    'TGBWFL=$(vfield "$TGG" wrap_fail)\n'
    'TGBSD=$(vfield "$TGG" seed)\n'
    'TGBSDS=$(vfield "$TGG" seed_seats)\n'
    'TGBSDF=$(vfield "$TGG" seed_fail)\n'
    'TGAD=$(vfield "$TGG" adapter)\n'
    'TGRW=$(vfield "$TGG" role_worker)\n'
    'TGRS=$(vfield "$TGG" role_sched)\n'
    'TGSN=$(vfield "$TGG" sig_none)\n'
    'TGCE=$(vfield "$TGG" compose_err)\n'
    'TGNS=$(vfield "$TGG" nsigs)\n'
    'TGTR=$(vfield "$TGG" true)\n'
    'TGTSN=$(vfield "$TGG" true_sig_none)\n'
    'TGTRB=$(vfield "$TGG" true_rows_bad)\n'
    'TGTDB=$(vfield "$TGG" true_dt_bad)\n'
    'TGTE=$(vfield "$TGG" true_engines)\n'
    'TGPFX=$(vfield "$TGG" pfx)\n'
    'TGPNF=$(vfield "$TGG" nopfx)\n'
    'TGSTRAY=$(vfield "$TGG" stray)\n'
    'if [ "${TGPFX:-0}" -ge 1 ] && [ "${TGSTRAY:-1}" = "0" ]; then\n'
    '  echo "R429_TAG_FORM_OK (pfx=${TGPFX:-NA} nopfx=${TGPNF:-NA} stray=0 -- every tagged kvtag registry line READ: '
    'the prefix law the mx census carries, over the r429 block\'s own forms [kvkey / kvop / kvhit / cap1-4 / kvwrap / '
    'kvseedwrap] + the patched adapter\'s [kvtag] / [kvtag-true] lines)"\n'
    'else\n'
    '  echo "R429_TAG_FORM: FAIL (pfx=${TGPFX:-NA} nopfx=${TGPNF:-NA} stray=${TGSTRAY:-NA} -- a tagged registry line '
    'no known form parsed: the census is PARTIALLY BLIND [the r427 class was 2392 of 2392]; read the kvtag_stray lines '
    'in $D/kvtag_census.txt)"\n'
    '  GATE_FAIL=$((GATE_FAIL+1))\n'
    'fi\n'
    'if [ "${TGBW:-0}" -ge 1 ] && [ "${TGBWF:-0}" -ge 1 ] && [ "${TGBWFL:-1}" = "0" ] && [ "${TGBSD:-0}" -ge 1 ] && [ '
    '"${TGBSDF:-1}" = "0" ]; then\n'
    '  echo "R429_TAG_WRAP_OK (wrap=${TGBW:-NA} conn4/4=${TGBWF:-NA} wrap_fail=0 seed=${TGBSD:-NA} seats=${TGBSDS:-NA} '
    'seed_fail=0 -- the r429 block booted ARMED in the live serve: the key seat + the engine ops + the storage-manager '
    'seats + the 4/4 connector seats; the seed wrap over the real module seats)"\n'
    'else\n'
    '  echo "R429_TAG_WRAP: FAIL (wrap=${TGBW:-NA} wrap_full=${TGBWF:-NA} wrap_fail=${TGBWFL:-NA} seed=${TGBSD:-NA} '
    'seed_fail=${TGBSDF:-NA} -- the overlay\'s boot seats absent or degraded: the arm env [VLLM_ARC_R429_LADDER=1] or '
    'the ARC_PD_LMCDIAG_DET bind; read $D/kvtag_boot_lines.txt + the [kvwrap] / [kvseedwrap] lines in '
    '$D/serveC_afterbat.log + the kvtag_boot line in $D/kvtag_census.txt)"\n'
    '  GATE_FAIL=$((GATE_FAIL+1))\n'
    'fi\n'
    'if [ "${TGAD:-0}" -ge 1 ] && [ "${TGRW:-0}" -ge 1 ] && [ "${TGRS:-0}" -ge 1 ] && [ "${TGSN:-1}" = "0" ] && [ '
    '"${TGCE:-1}" = "0" ] && [ "${TGNS:-0}" = "1" ]; then\n'
    '  echo "R429_TAG_ADAPTER_OK (adapter=${TGAD:-NA} worker=${TGRW:-NA} sched=${TGRS:-NA} sig_none=0 compose_err=0 '
    'nsigs=1 -- the patched adapter\'s funnel live in BOTH roles: every boot line composed a REAL signature and the '
    'role lines + the [kvtag-true] inventory lines carry ONE sig [the scheduler\'s lookup keys and the worker\'s store '
    'keys are one string by construction]; no compose error, no sig=none)"\n'
    'else\n'
    '  echo "R429_TAG_ADAPTER: FAIL (adapter=${TGAD:-NA} worker=${TGRW:-NA} sched=${TGRS:-NA} sig_none=${TGSN:-NA} '
    'compose_err=${TGCE:-NA} nsigs=${TGNS:-NA} -- the funnel\'s own boot lines absent or degraded: the '
    'ARC_PD_LMCDIAG_AD bind, a role\'s line missing, a compose_error or the VLLM_ARC_LMC_KVTAG=0 switch; nsigs>1 = the '
    'role / inventory sigs DISAGREE [the lookup keys and the store keys would be TWO strings -- the cross-load class '
    'LIVE; the kvtag_gate line\'s sigs= term names them]; read the [kvtag] role lines in $D/serveC_afterbat.log + the '
    'kvtag_boot + kvtag_gate lines in $D/kvtag_census.txt)"\n'
    '  GATE_FAIL=$((GATE_FAIL+1))\n'
    'fi\n'
    'if [ "${TGTR:-0}" -ge 1 ] && [ "${TGTE:-0}" -ge 1 ] && [ "${TGTSN:-1}" = "0" ] && [ "${TGTRB:-1}" = "0" ] && [ '
    '"${TGTDB:-1}" = "0" ]; then\n'
    '  echo "R429_TAG_TRUE_OK (true=${TGTR:-NA} engines=${TGTE:-NA} sig_none=0 rows_bad=0 dt_bad=0 -- the [kvtag-true] '
    'registry inventory: every worker process reported the builder registry with the composed signature, the metadata '
    'row == the pool row on every engine [the r248 triage law], the lane\'s dtype claim held [attention at the '
    'resolved storage dtype, the byte-opaque idx / mamba engines at uint8])"\n'
    'else\n'
    '  echo "R429_TAG_TRUE: FAIL (true=${TGTR:-NA} engines=${TGTE:-NA} sig_none=${TGTSN:-NA} rows_bad=${TGTRB:-NA} '
    'dt_bad=${TGTDB:-NA} -- the registry inventory absent or a row off: rows_bad>0 = a metadata row != its pool row '
    '[every transfer misaddresses the pool]; dt_bad>0 = an engine\'s kv_dtype is not the lane\'s claim; read the '
    '[kvtag-true] lines in $D/serveC_afterbat.log)"\n'
    '  GATE_FAIL=$((GATE_FAIL+1))\n'
    'fi\n'
    'if [ "${TGK:-0}" -ge 1 ] && [ "${TGTG:-0}" -ge 1 ] && [ "${TGU:-1}" = "0" ] && [ "${TGL:-1}" = "0" ] && [ '
    '"${TGF:-1}" = "0" ]; then\n'
    '  echo "R429_TAG_KEYS_OK (keys=${TGK:-NA} tagged=${TGTG:-NA} untagged=0 lost=0 keyfail=0 keycap=${TGKC:-NA} -- '
    'THE WHOLE-LOG FUNNEL CONVICTION: every key the live leg made through every seat carried the tag [the '
    'lookup-server thread + the mamba tier included]; lost=0 = the F1-class seat-drop CLOSED; keycap = the KEYMAX '
    'ceiling\'s CAP line count [fires once per process at 60000 keys])"\n'
    'else\n'
    '  echo "R429_TAG_KEYS: FAIL (keys=${TGK:-NA} tagged=${TGTG:-NA} untagged=${TGU:-NA} lost=${TGL:-NA} '
    'keyfail=${TGF:-NA} -- untagged>0 = a key-making path OUTSIDE the funnel [the pre-r429 counterfactual class, LIVE '
    '-- read the [kvkey] tag=0 lines in $D/serveC_afterbat.log]; lost>0 = a tag the configs carried that the made key '
    'DROPPED [the F1-class regression]; keyfail>0 = the key seat itself raised)"\n'
    '  GATE_FAIL=$((GATE_FAIL+1))\n'
    'fi\n'
    'if [ "${TGO:-0}" -ge 1 ] && [ "${TGS:-0}" -ge 1 ] && [ "${TGLO:-0}" -ge 1 ] && [ "${TGRV:-0}" -ge 1 ] && '
    '[ "${TGTO:-0}" -ge 1 ] && [ "${TGBAD:-1}" = "0" ] && [ "${TGOF:-1}" = "0" ] && [ "${TGRET:-0}" -ge 1 ]; then\n'
    '  echo "R429_TAG_OPS_OK (ops=${TGO:-NA} store=${TGS:-NA} lookup=${TGLO:-NA} retrieve=${TGRV:-NA} '
    'tagged_ops=${TGTO:-NA} op_bad=0 opfail=0 kn=${TGKN:-NA} ret=${TGRET:-NA} -- the engine ops through their seats: '
    'the tag rode the keys, the kn==kt+ku conservation held on every line, a lookup AND a retrieve answered [the '
    'lane is the load: a retrieve seat that never printed is a BLIND seat, never a green])"\n'
    'else\n'
    '  echo "R429_TAG_OPS: FAIL (ops=${TGO:-NA} store=${TGS:-NA} lookup=${TGLO:-NA} retrieve=${TGRV:-NA} '
    'op_tagged=${TGTO:-NA} op_bad=${TGBAD:-NA} opfail=${TGOF:-NA} ret=${TGRET:-NA} -- op_bad>0 = a kn==kt+ku '
    'conservation break on an op line; opfail>0 = an op seat raised; lookup=0 / ret=0 = no lookup answered; '
    'retrieve=0 = no retrieve seat printed while loads happened [a BLIND seat -- read the cell-C chunk_load lines]; '
    'read the [kvop] lines in $D/kvtag_census.txt)"\n'
    '  GATE_FAIL=$((GATE_FAIL+1))\n'
    'fi\n'
    'if [ "${TGH:-0}" -ge 1 ] && [ "${TGHF:-0}" -ge 1 ] && [ "${TGHF2:-1}" = "0" ]; then\n'
    '  echo "R429_TAG_HITS_OK (hits=${TGH:-NA} hit_sum=${TGHF:-NA} hit_zero=${TGZF:-NA} hitfail=0 -- the prefix-hit '
    'authority live: the scheduler\'s promised depth answered, the tag rode the hit path)"\n'
    'else\n'
    '  echo "R429_TAG_HITS: FAIL (hits=${TGH:-NA} hit_sum=${TGHF:-NA} hitfail=${TGHF2:-NA} -- the [kvhit] seat absent '
    'or raised; read $D/kvtag_census.txt)"\n'
    '  GATE_FAIL=$((GATE_FAIL+1))\n'
    'fi\n'
    'if [ "${TGC1:-0}" -ge 1 ] && [ "${TGC2:-0}" -ge 1 ] && [ "${TGC3:-0}" -ge 1 ] && [ "${TGC4:-0}" -ge 1 ] && [ '
    '"${TGCF:-1}" = "0" ] && [ "${TGJ:-0}" -ge 1 ] && [ "${TGRT:-1}" = "1" ] && [ "${TGBAD3:-1}" = "0" ] && [ '
    '"${TGRANKS:-0}" -ge 2 ]; then\n'
    '  echo "R429_TAG_CAPS_OK (cap1=${TGC1:-NA} cap2=${TGC2:-NA} cap3=${TGC3:-NA} cap4=${TGC4:-NA} capfail=0 '
    'judged=${TGJ:-NA} rt=${TGRT:-NA} bad3=0 ranks=${TGRANKS:-NA} -- THE CAP LADDER LIVE: every capture seat '
    'fired [the armed pass-1 stores\' gather + digest, the gets\' readback judged against the armed registry, '
    'the loads\' pool readback + the mamba seed writes], the byte round trip EXACT PER OBJECT [rt=1 on every '
    'judged get: bad3=0 -- the D18 mask CLOSED, one good rank can no longer hide a broken one], BOTH TP ranks '
    'read back [ranks>=2, capranks names who])"\n'
    'else\n'
    '  echo "R429_TAG_CAPS: FAIL (cap1=${TGC1:-NA} cap2=${TGC2:-NA} cap3=${TGC3:-NA} cap4=${TGC4:-NA} '
    'capfail=${TGCF:-NA} judged=${TGJ:-NA} rt=${TGRT:-NA} bad3=${TGBAD3:-NA} ranks=${TGRANKS:-NA} -- a cap term '
    '0 = that capture seat never fired [cap1/cap2 need the armed pass-1 window: the /root/rt_p1.on flag; cap3 '
    'the gets; cap4 the loads -- read the [cap*] lines in $D/serveC_afterbat.log]; judged=0 = no get of an '
    'armed-stored object; rt!=1 = THE BYTE ROUND TRIP BROKEN [the corruption the whole ladder exists to catch]; '
    'bad3>0 = a judged get whose OWN readback failed [the D18 mask class: the max() roll-up let one good TP0 '
    'object hide a broken TP1 -- every judged object now counts its own verdict]; ranks<2 = a TP rank absent '
    'from the judged readback [capranks names who did]; capfail>0 = a capture raised)"\n'
    '  GATE_FAIL=$((GATE_FAIL+1))\n'
    'fi\n'
    'KTV="keys_${TGK:-NA}_tagged_${TGTG:-NA}_untagged_${TGU:-NA}_lost_${TGL:-NA}_ops_${TGO:-NA}_store_${TGS:-NA}_lookup'
    '_${TGLO:-NA}_retrieve_${TGRV:-NA}_hits_${TGH:-NA}_hitsum_${TGHF:-NA}_cap_${TGC1:-NA}_${TGC2:-NA}_${TGC3:-NA}_${TGC'
    '4:-NA}_judged_${TGJ:-NA}_rt_${TGRT:-NA}_wrap_${TGBW:-NA}_${TGBWF:-NA}_seed_${TGBSD:-NA}_adapter_${TGAD:-NA}_true_$'
    '{TGTR:-NA}_nsigs_${TGNS:-NA}_pfx_${TGPFX:-NA}_stray_${TGSTRAY:-NA}"\n'
    'echo "R429_TAG_END $(date -u +%Y-%m-%dT%H:%M:%SZ) $KTV"\n'
)

# the gate markers (the census pins each exactly once)
KV_GATES = ("FORM", "WRAP", "ADAPTER", "TRUE", "KEYS", "OPS", "HITS", "CAPS")

# ---- the boot gate (inserted after the r421 boot census echo -- the ENGINE's own log, never
# bootC.txt [the r428 bank: the serve script's stdout carries ONLY its own 6 echo lines]) ----
KV_BOOT_BLOCK = (
    '# ---- THE r429 KVTAG BOOT GATE (a capture point over the ENGINE\'s own\n'
    '# log, /root/serve_full.log inside the container -- the serve script\'s\n'
    '# stdout [bootC.txt] carries ONLY the script\'s own echoes [the r428 bank:\n'
    '# 6 lines, zero engine lines], so the tag evidence is read from the\n'
    '# engine\'s log the moment the boot is healthy, beside the r421 boot\n'
    '# census. The overlay imports early in EVERY process [the r428 bank:\n'
    '# the wrap lines at the workers\' L329-333 and the EngineCore\'s L621,\n'
    '# all final ~100 lines later, long before "init engine took 650 s"]:\n'
    '# its [kvwrap] seat installs at once or DEFERRED to the daemon poll\n'
    '# [deadline 600 s < the engine\'s own init]; by health every seat is\n'
    '# final. The adapter\'s [kvtag] role line prints in the connector\'s own\n'
    '# __init__ in both roles. THE ROLE-SYMMETRY TERM: the sigs over the\n'
    '# role lines are ONE value -- the scheduler\'s lookup keys and the\n'
    '# worker\'s store keys are one string by construction) ----\n'
    'docker exec $CNAME grep -E "\\[kvwrap\\] |\\[kvseedwrap\\] |\\[kvtag\\] role=|\\[kvtag\\] compose_error" '
    '/root/serve_full.log > "$D/kvtag_boot_lines.txt" 2>/dev/null || true\n'
    'KBT_WI=$(grep -c "\\[kvwrap\\] installed" "$D/kvtag_boot_lines.txt" || true)\n'
    'KBT_WF=$(grep -c "\\[kvwrap\\] installed.*conn=4/4" "$D/kvtag_boot_lines.txt" || true)\n'
    'KBT_WD=$(grep -cE "\\[kvwrap\\] (deferred|NOT-INSTALLED)" "$D/kvtag_boot_lines.txt" || true)\n'
    'KBT_FP=$(grep -c "\\[kvwrap\\] PROBE-FAIL" "$D/kvtag_boot_lines.txt" || true)\n'
    'KBT_SI=$(grep -c "\\[kvseedwrap\\] installed" "$D/kvtag_boot_lines.txt" || true)\n'
    'KBT_RS=$(grep -c "\\[kvtag\\] role=scheduler sig=" "$D/kvtag_boot_lines.txt" || true)\n'
    'KBT_RW=$(grep -c "\\[kvtag\\] role=worker sig=" "$D/kvtag_boot_lines.txt" || true)\n'
    'KBT_RN=$(grep -c "\\[kvtag\\] role=.* sig=none" "$D/kvtag_boot_lines.txt" || true)\n'
    'KBT_CE=$(grep -c "\\[kvtag\\] compose_error" "$D/kvtag_boot_lines.txt" || true)\n'
    'KBT_SIG=$(grep -oE "\\[kvtag\\] role=(worker|scheduler) sig=[^ ]+" "$D/kvtag_boot_lines.txt" 2>/dev/null | sed '
    '\'s/.* sig=//\' | sort -u | wc -l | awk \'{print $1}\')\n'
    'echo "kvtag_boot_live wrap_installed=${KBT_WI:-NA} wrap_full=${KBT_WF:-NA} wrap_deferred_or_absent=${KBT_WD:-NA} '
    'wrap_probe_fail=${KBT_FP:-NA} seedwrap_installed=${KBT_SI:-NA} role_sched=${KBT_RS:-NA} role_worker=${KBT_RW:-NA} '
    'sig_none=${KBT_RN:-NA} compose_err=${KBT_CE:-NA} distinct_sigs=${KBT_SIG:-NA} lines=$(wc -l < '
    '"$D/kvtag_boot_lines.txt" 2>/dev/null || echo 0)" | tee -a "$D/markers.txt"\n'
    'if [ "${KBT_WI:-0}" -ge 1 ] && [ "${KBT_RS:-0}" -ge 1 ] && [ "${KBT_RW:-0}" -ge 1 ] && [ "${KBT_FP:-1}" = "0" ] '
    '&& [ "${KBT_RN:-1}" = "0" ] && [ "${KBT_CE:-1}" = "0" ] && [ "${KBT_SIG:-0}" = "1" ]; then\n'
    '  echo "R429_TAG_BOOT_OK (the overlay\'s [kvwrap] installed seat + the adapter\'s [kvtag] role line in BOTH roles '
    'in the ENGINE\'s log at the healthy boot, ONE sig over the role lines, zero PROBE-FAIL / sig=none / compose_error '
    '-- the arm env VLLM_ARC_R429_LADDER=1 + BOTH binds live: ARC_PD_LMCDIAG_DET the overlay, ARC_PD_LMCDIAG_AD the '
    'adapter patch; the boot lines banked at $D/kvtag_boot_lines.txt)"\n'
    'else\n'
    '  echo "R429_TAG_BOOT: FAIL (wrap_installed=${KBT_WI:-NA} role_sched=${KBT_RS:-NA} role_worker=${KBT_RW:-NA} '
    'wrap_probe_fail=${KBT_FP:-NA} sig_none=${KBT_RN:-NA} compose_err=${KBT_CE:-NA} distinct_sigs=${KBT_SIG:-NA} -- '
    'the overlay\'s [kvwrap] installed line or the adapter\'s [kvtag] role line absent from the engine log at the '
    'healthy boot, a PROBE-FAIL / compose_error, or the role sigs DISAGREE [the lookup keys and the store keys would '
    'be two strings]; the arm env [VLLM_ARC_R429_LADDER=1 through the serve passthrough], the ARC_PD_LMCDIAG_DET bind, '
    'the ARC_PD_LMCDIAG_AD bind; read $D/kvtag_boot_lines.txt)"\n'
    '  GATE_FAIL=$((GATE_FAIL+1))\n'
    'fi\n'
)
