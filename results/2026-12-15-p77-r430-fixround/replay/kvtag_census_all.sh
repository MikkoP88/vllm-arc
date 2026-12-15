kvtag_census_all() {  # THE KVTAG CENSUS: the engine KV-dtype identity tag
  # over the banked windows (the r429 block's registry + the patched
  # adapter's own lines). Runs AFTER mx_census_all over the same window
  # set + the whole serve log; the seat's third argv selects the kvtag
  # mode -- the tag proof's arm T contract. A FAIL here is a census /
  # registry read, never an engine state.
  python3 - "$D/bat/win" "$D/serveC_afterbat.log" kvtag <<'PYEOF'
import os
import re
import sys

windir, servelog = sys.argv[1], sys.argv[2]
# THE MODE ARGV (r429): the seat's third argv selects THIS census -- the
# tag proof's arm T extracts the seat + body and calls them back with
# "kvtag"; any other argv REFUSES (a census is mode-named by contract,
# never a fallback read)
if len(sys.argv) < 4 or sys.argv[3] != "kvtag":
    print("kvtag_refuse mode="
          + (sys.argv[3] if len(sys.argv) > 3 else "absent"), file=sys.stderr)
    sys.exit(2)
LOADED = {"P2"} | {"L%d" % n for n in range(1, 11)} | {"LS%d" % n for n in range(1, 7)} \
         | {"R%dL" % n for n in range(1, 5)}
NATIVE = {"P1"} | {"N%d" % n for n in range(1, 11)} | {"NS%d" % n for n in range(1, 7)} \
         | {"R%dN" % n for n in range(1, 5)}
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
ANSI = re.compile(r"\x1b\[[0-9;]*m")
PFX = re.compile(r"\((?P<name>[^()\s]+) pid=(?P<pid>\d+)\) ")


def kv(ln):
    d = {}
    for w in ln.split():
        if "=" in w:
            k, v = w.split("=", 1)
            d[k] = v
    return d




def _int(v, default=0):
    # a tolerant int: a malformed field never kills the census (the gate
    # line is the census's own contract -- a dead census is every gate NA,
    # the vacuous class this leg exists to close)
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def census(path):
    # the bare-CR law: the bytes split on \n as wc -l does; a missing
    # window is the count 0 it represents, named in its own line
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
    try:
        data = open(path, "rb").read()
    except OSError:
        return st, "missing"
    for raw in data.split(b"\n"):
        s = ANSI.sub("", raw.decode("utf-8", "replace")).strip()
        m = PFX.match(s)
        if m:
            s = s[m.end():]
        if not any(t in s for t in ("[kvkey]", "[kvop]", "[kvhit]", "[cap1]",
                                    "[cap2]", "[cap3]", "[cap4]", "[kvwrap]",
                                    "[kvseedwrap]", "[kvtag")):
            continue
        parsed = False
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


tot = dict(keys=0, keys_tagged=0, keys_untagged=0, keys_lost=0, keycap=0,
           keyfail=0, ops=0, op_store=0, op_lookup=0, op_retrieve=0,
           opfail=0, op_tagged=0, op_bad=0, op_kn=0, op_ret=0, hits=0,
           hit_sum=0, hit_zero=0, hitfail=0, cap1=0, cap2=0, cap3=0,
           cap3_miss=0, cap4=0, capfail=0, cap3_judged=0, cap3_rt=0,
           cap3_bad=0,
           wrap=0, wrap_full=0, wrap_fail=0, wrap_deferred=0, seed=0,
           seed_seats=0, seed_fail=0, seed_deferred=0, adapter=0,
           role_worker=0, role_sched=0, sig_none=0, compose_err=0,
           true=0, true_sig_none=0, true_rows_bad=0, true_dt_bad=0,
           true_engines=0, missing=0, pfx=0, nopfx=0, stray=0)
names = {}
for tag in sorted(LOADED | NATIVE, key=lambda t: (t not in LOADED, t)):
    st, state = census(os.path.join(windir, tag + ".log"))
    if state == "missing":
        tot["missing"] += 1
    for k in ("keys", "keys_tagged", "keys_untagged", "keys_lost",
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
    for k in ("pfx", "nopfx", "stray"):
        tot[k] += st[k]
    for nm, c in st["names"].items():
        names[nm] = names.get(nm, 0) + c
    print("kvtag_census {} {} keys={} tagged={} untagged={} lost={} keycap={} "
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
    for smp in st["stray_lines"]:
        print("kvtag_stray {} {}".format(tag, smp))
boot, boot_state = census(servelog)
for k in ("pfx", "nopfx", "stray"):
    tot[k] += boot[k]
for nm, c in boot["names"].items():
    names[nm] = names.get(nm, 0) + c
boot_names = ",".join("{}:{}".format(k, v) for k, v in sorted(boot["names"].items())) or "-"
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
all_names = ",".join("{}:{}".format(k, v) for k, v in sorted(names.items())) or "-"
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

PYEOF
}
