import json, sys
from pathlib import Path
bank = Path(sys.argv[1])
r281 = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/root/build/p647/r281_ramble")
CLASSES = ("essay", "code", "multi", "simple")
def load_full(leg):
    d = bank / leg
    cands = sorted(d.glob("longprobe_*_full.json")) if d.is_dir() else []
    if not cands:
        return None
    with open(cands[0]) as f:
        return json.load(f)
def flags_of(doc):
    out = {}
    for cls in CLASSES:
        v = doc.get(cls, {}) if doc else {}
        fl = set()
        for g in list(v.get("garble", {}).values()) + [v.get("t1_garble", [])]:
            fl |= set(g or [])
        out[cls] = fl
    return out
def topwin_n(doc):
    out = {}
    for cls in CLASSES:
        v = doc.get(cls, {}) if doc else {}
        n = 0
        ws = v.get("win_stats") or {}
        for ph in (ws.values() if isinstance(ws, dict) else []):
            for w in (ph.get("top_windows") or [])[:1]:
                n = max(n, int(w.get("n", 0)))
        out[cls] = n
    return out
def objective_green(leg, cls, doc):
    # (a) the lane's corruption-objective faces in THIS battery bank.
    try:
        disc = json.load(open(bank / leg / "disc.json"))
        if disc.get("n_red") != 0:
            return False
        for c in disc.get("cells", []):
            if not c.get("ok") or c.get("lp_nan"):
                return False
    except Exception:
        return False
    v = doc.get(cls, {}) if doc else {}
    return bool(v.get("t0_identical")) and bool(v.get("t1_seed_identical"))
def r281_ride(tag, sha):
    # (b) the census-bank capture for a given lane+class hash; None when
    # the bank carries no pinned deterministic capture for that hash.
    try:
        j = json.load(open(r281 / tag / f"{tag}.json"))
    except Exception:
        return None
    if j.get("sha") != sha or not j.get("deterministic"):
        return None
    if j.get("census_reason", {}).get("max_count", 0) != 0:
        return None  # think-spam shape -- NOT attractor-class evidence
    try:
        raw = (r281 / tag / f"{tag}.raw").read_text(encoding="utf-8")
    except Exception:
        return None
    if raw.count("<start_of_turn>user") < 10:
        return None  # no conversational-echo attractor on this ride
    return j
def attractor_class(leg, cls, doc, g0doc, g0fl):
    # the r283 rule: every condition (a)(b)(c) or the flag stands.
    if not objective_green(leg, cls, doc):
        return False
    v = doc.get(cls, {}) if doc else {}
    if not all(f == "length" for f in (v.get("finish") or [])):
        return False  # not a degenerate finish=length ride
    hs = v.get("hashes") or []
    g0hs = (g0doc.get(cls, {}) or {}).get("hashes") or []
    if not hs or not g0hs:
        return False
    if r281_ride(leg, hs[0]) is None or r281_ride("g0", g0hs[0]) is None:
        return False  # (b) both captures pinned + deterministic + content-channel
    if not any("REP-LOOP" in g0fl.get(c, set()) for c in CLASSES if c != cls):
        return False  # (c) the attractor is native to the baseline
    return True
g0 = load_full("g0")
if g0 is None:
    print("GEMMA_COMPARE: FAIL (no g0 baseline longprobe banked)")
    sys.exit(0)
g0f, g0n = flags_of(g0), topwin_n(g0)
print(f"[g0] baseline flags={ {c: sorted(g0f[c]) for c in CLASSES} } "
      f"topwin={g0n} (native LONGRETURN fails these same classes)")
fails = []
attractors = []
churn_notes = []
for leg in ("m8g", "m4g", "mkg"):
    doc = load_full(leg)
    if doc is None:
        print(f"[{leg}] no longprobe banked (skipped)")
        continue
    lf, ln = flags_of(doc), topwin_n(doc)
    for cls in CLASSES:
        new = lf[cls] - g0f[cls]
        if new and new == {"REP-LOOP"} and attractor_class(leg, cls, doc, g0, g0f):
            attractors.append(f"{leg}/{cls}: NEW flag modes {sorted(new)} -> "
                              f"ATTRACTOR-CLASS (r281 census evidence, "
                              f"objective faces green; informational)")
        elif new:
            fails.append(f"{leg}/{cls}: NEW flag modes {sorted(new)} (g0 {sorted(g0f[cls])})")
        if ln[cls] > max(2 * max(g0n[cls], 1), 8):
            fails.append(f"{leg}/{cls}: window amplification leg={ln[cls]} vs g0={g0n[cls]}")
        hashes = sorted(set(doc.get(cls, {}).get("hashes", [])))
        if len(hashes) > 1:
            churn_notes.append(f"{leg}/{cls}: KNOWN-CLASS churn {hashes}")
    print(f"[{leg}] flags={ {c: sorted(lf[c]) for c in CLASSES} } "
          f"topwin={ln} (g0 topwin={g0n})")
for note in churn_notes:
    print(f"[churn] {note}")
for note in attractors:
    print(f"[attractor] {note}")
print("GEMMA_COMPARE:", "PASS (no new modes / no amplification; "
      "known-class churn banked for review; attractor-class "
      "dispositions informational)"
      if not fails else "FAIL " + "; ".join(fails))
