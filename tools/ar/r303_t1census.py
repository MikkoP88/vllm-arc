#!/usr/bin/env python3
"""r303 T1 census -- the r281-pattern evidence-capture probe for the
r301 fpc leg's single RED check.

The RED: `LONGRETURN: FAIL code: garble flags [['REP-LOOP']]` -- the
qwen absolute-suite gate. The flag is on the temperature-1 seed-1234
SAMPLED pair (t1_garble), NOT on the greedy path: the T0 code text is
clean (garble cold/rehit/rehit2 all empty, hash-stable a7d34c8b1646
across cycles + churn rehits, finish=stop). The T1 pair is
seed-deterministic (both draws dcd30e997792) -- a deterministic
sample tripping the 25-char-window x4 heuristic. The probe banks
hashes + flags but NOT the raw text, so the pinned-bytes
classification needs this capture.

The probe EXECS THE SHIPPED p647 LONGPROBE BYTES (md5-pinned; the
exact module the battery ran: same request path, same
sha1(combined) hash, same detect_garble rule) and adds only the
census faces around it -- no re-implementation (the preflight law:
a drifted re-implementation can pass where the shipped bytes fail):

  1. T0 face       -- one greedy draw per class; pinned assert vs the
                      r301-banked hash (the cross-boot reproduction
                      proof: the census reads the EXACT bytes the
                      battery drew). Raw text banked per class.
  2. pinned T1     -- the battery's own t1a/t1b pair (seed 1234) per
                      class: pinned assert vs the banked t1 hash +
                      the seed-determinism check. Raw text banked.
  3. window census -- on the FLAGGED code T1 text: every 25-char
                      window with count >= 4 (the classifier's own
                      rule), the top windows + context excerpts --
                      the classification reads WHAT repeated.
  4. base rate     -- code class, the pinned seed + 11 fresh seeds:
                      per-seed sha + garble; every draw's raw text
                      banked. The fpc-vs-ctrl posture differential is
                      the r283-form condition (c): if the override
                      lane's hit rate is NOT elevated vs the default
                      fp8 lane, the flag is a sampling lottery.

NO VERDICT is issued here -- evidence only (the r281 law); the
classification call is the next rung, on these bytes.

Usage (host-side, from the leg dir; the endpoint is 127.0.0.1:8000):
  ARC_PROBE_MODEL=qwen3.8-27b-fp8 python3 r303_t1census.py \\
      <posture> <pin_t0> <pin_t1>
    posture = fpc | ctrl  (labels the outputs; the POSTURE is the
    serve env, not this probe)
    pin_t0 / pin_t1 = the r301-banked CODE-class hashes
    (a7d34c8b1646 / dcd30e997792) or '-' to skip (the ctrl posture
    has no pinned expectation -- the ctrl leg never ran the suite)
Writes census_<posture>.json + .raw files next to cwd.
"""
import hashlib
import json
import sys
import time

P647 = "/root/build/p647/p647_longprobe.py"
P647_MD5 = "e452d0cee4016d1d8fef5fbb59a9ce4c"
PINNED_SEED = 1234           # the battery's own temp1 seed (p618 default)
BASE_SEEDS = list(range(7001, 7012))   # 11 fresh seeds -> 12-draw base rate
WANT_T0_ALL = {              # the r301-banked fpc leg hashes (all four)
    "essay": "e302eafd17e8", "code": "a7d34c8b1646",
    "multi": "57278a5db648", "simple": "84efc84cc142",
}
WANT_T1_ALL = {
    "essay": "7dd0dc1c446f", "code": "dcd30e997792",
    "multi": "bd5ab831ec77", "simple": "b74924c4a80b",
}

with open(P647, "rb") as f:
    md5 = hashlib.md5(f.read()).hexdigest()
if md5 != P647_MD5:
    print(f"P303_SRC_MD5_DRIFTED got={md5} want={P647_MD5} -- the shipped "
          "longprobe changed; re-derive the pins before trusting the census")
    sys.exit(1)
print(f"P303_SRC_MD5_OK {md5}")

ns = {"__name__": "p647_shipped_longprobe"}   # main() stays guarded
with open(P647, encoding="utf-8") as f:
    src = compile(f.read(), P647, "exec")
exec(src, ns)
gen = ns["gen"]
detect_garble = ns["detect_garble"]
PROMPTS = ns["PROMPTS"]
MAXTOK_T0 = ns["MAXTOK_T0"]
MAXTOK_T1 = ns["MAXTOK_T1"]
CLASSES = ["essay", "code", "multi", "simple"]


def wraw(name, text):
    with open(name, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def main():
    posture = sys.argv[1] if len(sys.argv) > 1 else "x"
    pin_t0 = sys.argv[2] if len(sys.argv) > 2 else "-"
    pin_t1 = sys.argv[3] if len(sys.argv) > 3 else "-"
    out = {"posture": posture, "ts": time.strftime("%F %T"),
           "probe": "r303_t1census", "p647_md5": P647_MD5,
           "pinned_seed": PINNED_SEED, "base_seeds": BASE_SEEDS}
    fails = 0
    code_ta = code_ga = None   # the FLAGGED class's pinned pair (face 4)

    # faces 1+2: per-class T0 + the pinned T1 pair (the battery's own
    # t1a/t1b form), pinned vs the banked hashes on the fpc posture
    for cls in CLASSES:
        r0 = gen(PROMPTS[cls], 0.0, MAXTOK_T0)
        r0["garble"] = detect_garble(cls, r0["combined"])
        wraw(f"t0_{cls}.raw", r0["combined"])
        w0 = WANT_T0_ALL[cls] if pin_t0 != "-" else "-"
        ok0 = "SKIP" if w0 == "-" else ("OK" if r0["sha"] == w0 else "MISMATCH")
        if ok0 == "MISMATCH":
            fails += 1
        print(f"P303_T0 {cls} sha={r0['sha']} want={w0} pin={ok0} "
              f"garble={r0['garble']} finish={r0['finish']} chars={r0['chars']}")
        ta = gen(PROMPTS[cls], 1.0, MAXTOK_T1, seed=PINNED_SEED)
        tb = gen(PROMPTS[cls], 1.0, MAXTOK_T1, seed=PINNED_SEED)
        ga = detect_garble(cls, ta["combined"])
        if cls == "code":
            code_ta, code_ga = ta, ga
        wraw(f"t1p_{cls}_a.raw", ta["combined"])
        w1 = WANT_T1_ALL[cls] if pin_t1 != "-" else "-"
        ok1 = "SKIP" if w1 == "-" else ("OK" if ta["sha"] == w1 else "MISMATCH")
        if ok1 == "MISMATCH":
            fails += 1
        same = ta["sha"] == tb["sha"]
        if not same:
            fails += 1
        print(f"P303_T1P {cls} sha_a={ta['sha']} sha_b={tb['sha']} want={w1} "
              f"pin={ok1} seed_identical={same} garble_a={ga} "
              f"finish={ta['finish']} chars={ta['chars']}")
        out[f"{cls}_t0"] = {"sha": r0["sha"], "pin": ok0,
                            "garble": r0["garble"], "finish": r0["finish"],
                            "chars": r0["chars"], "prompt_tok": r0["prompt_tok"]}
        out[f"{cls}_t1p"] = {"sha_a": ta["sha"], "sha_b": tb["sha"],
                             "pin": ok1, "seed_identical": same,
                             "garble": ga, "finish": ta["finish"],
                             "chars": ta["chars"]}

    # face 3: the window census on the FLAGGED code T1 text (the
    # classifier's own rule -- windows of 25 chars at stride 5, >= 4
    # occurrences -- WHAT repeated, with context)
    with open("t1p_code_a.raw", encoding="utf-8") as f:
        flagged = f.read()
    wins = {}
    for off in range(0, max(0, len(flagged) - 25), 5):
        w = flagged[off:off + 25]
        wins[w] = wins.get(w, 0) + 1
    hot = sorted(((c, w) for w, c in wins.items() if c >= 4), reverse=True)
    census = []
    for c, w in hot[:8]:
        pos = flagged.find(w)
        ctx = flagged[max(0, pos - 100):pos + len(w) + 100]
        census.append({"count": c, "window": w, "context": ctx})
        print(f"P303_WIN count={c} window={w!r}")
        print(f"P303_CTX {ctx!r}")
    out["code_t1p_windows"] = census
    print(f"P303_WIN_CENSUS posture={posture} hot_windows={len(hot)} "
          f"max_count={hot[0][0] if hot else 0}")

    # face 4: the code-class base rate (the pinned seed + fresh seeds;
    # the fpc-vs-ctrl differential is the r283-form condition (c))
    draws = []
    for seed in [PINNED_SEED] + BASE_SEEDS:
        if seed == PINNED_SEED:
            d = None           # the pinned draw above IS the seed-1234 sample
            sha, g, fin, ch = (code_ta["sha"], code_ga,
                               code_ta["finish"], code_ta["chars"])
        else:
            d = gen(PROMPTS["code"], 1.0, MAXTOK_T1, seed=seed)
            g = detect_garble("code", d["combined"])
            wraw(f"t1s{seed}.raw", d["combined"])
            sha, fin, ch = d["sha"], d["finish"], d["chars"]
        draws.append({"seed": seed, "sha": sha, "garble": g,
                      "finish": fin, "chars": ch})
        print(f"P303_BASE seed={seed} sha={sha} garble={g}")
    hits = [d["seed"] for d in draws if "REP-LOOP" in d["garble"]]
    out["base_rate"] = {"posture": posture, "n": len(draws),
                        "reploop_hits": len(hits), "reploop_seeds": hits,
                        "draws": draws}
    print(f"P303_BASE_RATE posture={posture} n={len(draws)} "
          f"reploop_hits={len(hits)} reploop_seeds={hits}")

    out["fails"] = fails
    fn = f"census_{posture}.json"
    with open(fn, "w", encoding="utf-8", newline="") as f:
        json.dump(out, f, indent=1, default=str)
    print(f"P303_DONE posture={posture} fails={fails} banked={fn}")


if __name__ == "__main__":
    main()
