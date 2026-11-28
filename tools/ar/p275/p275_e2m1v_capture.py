#!/usr/bin/env python3
# SPDX-License-License: Apache-2.0
"""p275_e2m1v_capture.py — the r275 e2m1-V loop-face RAW capture.

The r271 cert30 compare leg banked RED failed_checks=1:
  GEMMA_COMPARE: FAIL m4g/simple: NEW flag modes ['REP-LOOP'] (g0 []);
                 mkg/simple: NEW flag modes ['REP-LOOP'] (g0 [])
-- the ONLY class where the fp8 baseline g0 is stable (t0_identical,
   garble-clean) tripped REP-LOOP on both e2m1-V lanes (m4g = mxfp4 =
   e2m1 K+V, mkg = mxk8v4 = e4m3 K + e2m1 V) while all-e4m3 m8g is
   BYTE-IDENTICAL to g0 there (0c1750eb4ee9 x3 both) -- a pure
   e2m1-V quality face riding on top of (and independent of) the mkg
   corruption class the r274 chain hunts.

The disposition problem: the r271 gate DERIVED its longprobe from
p618 (r271_cert30_gate.sh:684) -- a probe revision that banks NO
window stats and NO raw text -- so the banked evidence CANNOT
disposition the flag: p647_longprobe.py v4 exists precisely because
"a 25-char window >=4 times" is tripped both by pathological loops
(one window hundreds of times) and by sane quoting of a repetitive
document (its own docstring).  The close-out decision -- engineer
the e2m1-V loop away vs lawfully re-classify the flag with evidence
-- requires the loop TOPOLOGY, and that requires the raw text.

THIS leg boots the byte-mirrored m4g/mkg postures and re-generates
the exact `simple` face under byte-exact generating conditions
(p618 gen(): stream=False, temperature 0.0, max_tokens 1536,
chat_template_kwargs enable_thinking False, no logprobs, no seed;
hash = sha1(reasoning + "\\x00<<<SPLIT>>>\\x00" + content)[:12]) so
the capture re-derives the BANKED hashes -- m4g should reproduce
c01e5824b6f7 x3 (deterministic per the bank); mkg cold 12c0e71e5be4
vs rehits cf75d9ad1812 is the divergence to re-observe on a fresh
boot -- and banks per run:

  - the RAW combined text (the evidence the p618 probe never wrote)
  - v4-semantics window stats: 25-char windows, stride 5, top-3 with
    repeat count n and span_pct, plus distinct_windows
  - the top window's first/last offset (tail-spam vs throughout) --
    the disposition inputs
  - REP-LOOP flag re-computed with the probe's exact >=4 rule

No script-level PATHOLOGICAL/BENIGN verdict: the disposition is a
close-out analysis call over the banked raw text; this tool banks
the inputs.  Exit 0 = banked.

Usage: python3 p275_e2m1v_capture.py <out.json> --leg m4g
       [--host 127.0.0.1:8000] [--model gemma4-31b] [--runs 3]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request

# byte-exact p618 build_simple() (p618_longprobe.py:103) -- the face
# the r271 compare leg flagged; any drift here regenerates a different
# continuation and the disposition banks the wrong face (the r274e
# byte-verify lesson).
SIMPLE_PROMPT = ("Write a Python function `merge_intervals(intervals)` "
                 "that merges overlapping ranges and returns them sorted. "
                 "Explain the algorithm in three sentences.")
# p618 MAXTOK_T0 (p618_longprobe.py:27)
MAXTOK = 1536

HOST = "127.0.0.1:8000"
MODEL = "gemma4-31b"


def post(body: dict, timeout: int = 1800):
    req = urllib.request.Request(
        f"http://{HOST}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST")
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read().decode())


def gen(content: str) -> dict:
    """Byte-mirror p618 gen() at temperature 0 / MAXTOK_T0 -- including
    its 400 fallback (template rejects the kwarg -> pop it, budget up to
    >=6144) so a skin regression surfaces as nothink=False, not a crash."""
    body = {"model": MODEL, "stream": False, "temperature": 0.0,
            "max_tokens": MAXTOK,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": content}]}
    t0 = time.time()
    nothink = True
    try:
        r = post(body)
    except urllib.error.HTTPError as e:
        if e.code != 400:
            raise
        body.pop("chat_template_kwargs", None)
        body["max_tokens"] = max(MAXTOK, 6144)
        r = post(body)
        nothink = False
    ch = r["choices"][0]
    msg = ch["message"]
    txt = msg.get("content") or ""
    rsn = msg.get("reasoning_content") or msg.get("reasoning") or ""
    comb = (rsn + "\x00<<<SPLIT>>>\x00" + txt) if (rsn or txt) else ""
    return {
        # the banked hash FORM (p618): sha1(combined)[:12] -- direct
        # comparability with the r271 bank (c01e5824b6f7 / 12c0e71e5be4 /
        # cf75d9ad1812 / 0c1750eb4ee9)
        "sha": hashlib.sha1(comb.encode()).hexdigest()[:12],
        "chars": len(comb), "content_chars": len(txt),
        "finish": ch.get("finish_reason"), "nothink": nothink,
        "prompt_tok": r.get("usage", {}).get("prompt_tokens"),
        "dt": round(time.time() - t0, 1), "combined": comb,
    }


def window_topology(comb: str, top: int = 3) -> dict:
    """v4 window_stats semantics (25-char windows, stride 5) PLUS the
    disposition inputs the v4 docstring implies but never banked: the
    top window's first/last offset (tail-spam vs throughout) and its
    own span -- the pathological-vs-benign call is made over these."""
    wins: dict[str, int] = {}
    first: dict[str, int] = {}
    last: dict[str, int] = {}
    for off in range(0, max(0, len(comb) - 25), 5):
        w = comb[off:off + 25]
        wins[w] = wins.get(w, 0) + 1
        if w not in first:
            first[w] = off
        last[w] = off
    topw = sorted(wins.items(), key=lambda kv: -kv[1])[:top]
    return {
        "distinct_windows": len(wins),
        "rep_loop": bool(wins) and max(wins.values()) >= 4,  # the probe's rule
        "top_windows": [
            {"w": w.replace("\n", "\\n"), "n": n,
             "span_pct": round(100.0 * n * 25 / max(1, len(comb)), 1),
             "first_off": first[w], "last_off": last[w]}
            for w, n in topw
        ],
    }


def main() -> int:
    global HOST, MODEL
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out")
    ap.add_argument("--leg", required=True,
                    help="posture tag (m4g / mkg) -- labels the bank")
    ap.add_argument("--host", default="127.0.0.1:8000")
    ap.add_argument("--model", default="gemma4-31b")
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()
    HOST, MODEL = args.host, args.model

    runs = []
    for i in range(args.runs):
        try:
            r = gen(SIMPLE_PROMPT)
            r["phase"] = f"r{i + 1}"
            r["topology"] = window_topology(r["combined"])
            r["err"] = ""
        except Exception as e:  # noqa: BLE001 — bank the failure, continue
            r = {"phase": f"r{i + 1}", "err": f"{type(e).__name__}: {e}"[:300],
                 "sha": "", "chars": 0, "combined": "", "topology": {}}
        runs.append(r)
        t = r["topology"]
        tw = (t.get("top_windows") or [{}])[0]
        print(f"[{args.leg} r{i + 1}] sha={r['sha']} chars={r['chars']} "
              f"finish={r.get('finish')} nothink={r.get('nothink')} "
              f"rep_loop={t.get('rep_loop')} topwin_n={tw.get('n')} "
              f"span={tw.get('span_pct')}% first_off={tw.get('first_off')} "
              f"last_off={tw.get('last_off')} err={r['err'][:80]}", flush=True)

    shas = [r["sha"] for r in runs]
    identical = len(set(shas)) == 1 and "" not in shas
    n_rep = sum(1 for r in runs if r["topology"].get("rep_loop"))
    print(f"P275_CAPTURE leg={args.leg} runs={len(runs)} "
          f"identical={identical} shas={shas} rep_loop_runs={n_rep}", flush=True)

    out = {"leg": args.leg, "prompt": SIMPLE_PROMPT, "max_tokens": MAXTOK,
           "model": MODEL, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "runs": runs, "identical": identical, "shas": shas,
           "rep_loop_runs": n_rep,
           # the r271 banked longprobe hashes for THIS leg -- the capture
           # reproduces them or that divergence is itself a finding
           "banked_r271_hashes": {"m4g": ["c01e5824b6f7"] * 3,
                                  "mkg": ["12c0e71e5be4", "cf75d9ad1812",
                                          "cf75d9ad1812"],
                                  "m8g": ["0c1750eb4ee9"] * 3,
                                  "g0": ["0c1750eb4ee9"] * 3}.get(args.leg, [])}
    with open(args.out, "w", newline="\n") as fh:  # p139 newline law
        json.dump(out, fh, indent=1)
    # the RAW text is the evidence -- one file per run next to the JSON
    rawdir = os.path.dirname(os.path.abspath(args.out))
    for r in runs:
        with open(os.path.join(rawdir, f"raw_{args.leg}_{r['phase']}.txt"),
                  "w", newline="\n") as fh:
            fh.write(r["combined"])
    print(f"wrote {args.out} + {len(runs)} raw files", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
