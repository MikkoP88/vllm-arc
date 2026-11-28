#!/usr/bin/env python3
# SPDX-License-License: Apache-2.0
"""p274_mkg_disc.py — the r274 mkg trace discriminator set.

The r271 cert30 gate banked mkg RED (failed_checks=4: the three
TEXT_BATTERY faces -- prompts 2/3 died 400-nan -- plus GARBAGE
state_stability's 'HEALTH our our our' first-hit with a clean re-hit)
while its uniform siblings m8g/m4g went GREEN on the same posture, and
the wheel's WINDOWED TWIN ran at k8v4 in that very leg
(fmt=mxk8v4 stride=3200 window=1024 -- the slide pool at D=256 page
64).  Static scoping eliminated the shared page walk, the intra-slot
offsets (byte-identical v_off keyed on K4), pool allocation, the
stride bridge (materialized_lines_post=20), and the skin (g3 engaged).
The r273 voracle decides the STATIC question offline; THIS leg is the
ENGINE-ROUTING discriminator that runs regardless of the voracle's
verdict (a clean voracle makes it the primary; a dirty one makes it the
confirming e2e face) -- the r268c pattern applied to the k8v4 lane:

  T0  control chat 'capital of France' (mt=64, logprobs) -- the mkg
      battery's PROMPT-1-clean face; on a fresh boot this is CLEAN by
      the r271 evidence (first request's walk only touches rows it
      just wrote), and it anchors every later cell's bt/seq_lens.
  T1  chat battery prompt-2 (Fibonacci) IMMEDIATELY after T0 -- the
      mkg RED face (400-nan at request 2).
  T2  chat battery prompt-3 (gases) -- the second RED face.
  T3  T0 REPLAY on the now-dirty pool -- the state-stability face: if
      T0-clean goes RED here the wrong-address read is
      state-conditional (pool reuse), nailing runtime-state dependence
      on the k8v4 lane specifically.
  T4  2-way burst T0+T1 concurrent -- the concurrency face.
  T5  the garbage-suite state_stability prompt (sanity_sha, byte-
      exact: 'Reply with exactly: HEALTH CHECK OK', mt=24, the
      probe's SAMPLING fields + enable_thinking False) twice -- the
      exact 'HEALTH our our our' reproducer, first-hit vs re-hit.

Every request rides logprobs (the r268c law: shape-only checks are
vacuous against the nan class).  The r274 overlay (built from the
cert30 image's OWN engine.py + _TRACE=True) prints per-decode-call
MXKVTRACE lines (pool id, cache shape/strides, bt rows, seq_lens) so
T0's values are the correct reference and a divergence on a RED cell
names the wrong metadata value directly.  Prompts are byte-exact the
gate battery's own.

Usage: python3 p274_mkg_disc.py <out.json> [--host 127.0.0.1:8000]
       [--model gemma4-31b]
Exit 0 = banked (cells carry their own ok/red flags; the verdict is
computed by the runner over the banked JSON + the trace join).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
import threading
import time
import urllib.request

PROMPTS = {
    # byte-exact the r271 gate text_battery (chat face)
    "france": "What is the capital of France? Answer with just the city name.",
    "fib": "Write a Python function that returns the n-th Fibonacci number using iteration.",
    "gases": "Name three chemical elements that are gases at room temperature.",
    # byte-exact the garbage suite's sanity_sha prompt (the 'our'
    # reproducer) -- tools/arc_garbage_probe.py: "Reply with exactly:
    # HEALTH CHECK OK", mt=24, the SAMPLING fields + enable_thinking
    # False (the T5 calls carry the full body)
    "health": "Reply with exactly: HEALTH CHECK OK",
}


def post(path: str, body: dict, timeout: int = 180):
    req = urllib.request.Request(
        f"http://{HOST}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def chat(tag: str, content: str, mt: int = 64, **extra) -> dict:
    body = {"model": MODEL, "messages": [{"role": "user", "content": content}],
            "max_tokens": mt, "temperature": 0,
            "logprobs": True, "top_logprobs": 1}
    body.update(extra)
    t0 = time.time()
    # ts/ts_end (UTC, second-resolution): serve.log's MXKVTRACE lines
    # carry their own UTC stamps -- the joiner windows trace lines into
    # request cells by these brackets (the rig clock is UTC).
    ts = time.strftime("%H:%M:%S", time.gmtime(t0))

    def _ret(d):
        d["ts"] = ts
        d["ts_end"] = time.strftime("%H:%M:%S", time.gmtime())
        d["wall"] = round(time.time() - t0, 2)
        return d

    try:
        r = post("/v1/chat/completions", body)
        c = r.get("choices", [{}])[0]
        m = c.get("message", {})
        text = m.get("content") or m.get("reasoning_content") or m.get("reasoning") or ""
        lp = c.get("logprobs") or {}
        vals = [d.get("logprob") for d in (lp.get("content") or [])]
        nans = sum(1 for v in vals if isinstance(v, float) and math.isnan(v))
        return _ret({"tag": tag, "ok": True, "status": 200,
                     "len": len(text), "text160": text[:160],
                     "lp_n": len(vals), "lp_nan": nans})
    except urllib.error.HTTPError as e:
        body_txt = ""
        with contextlib.suppress(Exception):
            body_txt = e.read().decode()[:300]
        return _ret({"tag": tag, "ok": False, "status": e.code, "err": body_txt})
    except Exception as e:  # noqa: BLE001
        return _ret({"tag": tag, "ok": False, "status": -1,
                     "err": f"{type(e).__name__}: {e}"})


def main() -> int:
    global HOST, MODEL
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out")
    ap.add_argument("--host", default="127.0.0.1:8000")
    ap.add_argument("--model", default="gemma4-31b")
    args = ap.parse_args()
    HOST, MODEL = args.host, args.model

    cells = []

    def run(tag, fn):
        c = fn()
        flag = ("RED" if (not c["ok"] or c.get("lp_nan", 0) > 0
                          or c.get("len", 0) == 0) else "CLEAN")
        cells.append(c)
        print(f"[{tag}] ts={c.get('ts')} {flag} status={c.get('status')} len={c.get('len')} "
              f"lp_n={c.get('lp_n')} lp_nan={c.get('lp_nan')} "
              f"err={c.get('err', '')[:120]}")
        return c

    # T0: control, fresh pool -- the PROMPT-1-clean face (must be CLEAN;
    # RED here = the corruption fires on the FIRST request too and the
    # r271 request-2 shape was luck, not law)
    run("T0_france_control", lambda: chat("T0", PROMPTS["france"]))
    # T1: battery prompt-2 immediately after -- the mkg RED face
    run("T1_fib_red_face", lambda: chat("T1", PROMPTS["fib"]))
    # T2: battery prompt-3 -- the second RED face
    run("T2_gases_red_face", lambda: chat("T2", PROMPTS["gases"]))
    # T3: T0 REPLAY on the dirty pool -- state-conditional discrimination
    run("T3_france_replay", lambda: chat("T3", PROMPTS["france"]))
    # T4: 2-way burst (T0's prompt + T1's prompt concurrent)
    res = {}

    def _b(k, content):
        res[k] = chat(k, content)

    th = [threading.Thread(target=_b, args=(f"T4a_{k}", PROMPTS[k]))
          for k in ("france", "fib")]
    for t in th:
        t.start()
    for t in th:
        t.join()
    for k in sorted(res):
        c = res[k]
        flag = ("RED" if (not c["ok"] or c.get("lp_nan", 0) > 0
                          or c.get("len", 0) == 0) else "CLEAN")
        cells.append(c)
        print(f"[{k}] {flag} status={c.get('status')} len={c.get('len')} "
              f"lp_n={c.get('lp_n')} lp_nan={c.get('lp_nan')}")
    # T5: the state_stability reproducer, first-hit vs re-hit (the
    # exact garbage-suite sanity_sha face: 'HEALTH our our our' spam
    # then a clean re-hit) -- byte-exact body: mt=24 + the probe's
    # SAMPLING fields + enable_thinking False (arc_garbage_probe.py)
    gk = {"top_p": 0.95, "top_k": 20, "min_p": 0.0,
          "presence_penalty": 0.0, "repetition_penalty": 1.0,
          "chat_template_kwargs": {"enable_thinking": False}}
    h1 = run("T5_health_hit1", lambda: chat("T5a", PROMPTS["health"], mt=24, **gk))
    h2 = run("T5_health_hit2", lambda: chat("T5b", PROMPTS["health"], mt=24, **gk))
    if h1["ok"] and h2["ok"]:
        print(f"T5_STABILITY identical={h1['text160'] == h2['text160']} "
              f"t1={h1['text160']!r} t2={h2['text160']!r}")

    n_red = sum(1 for c in cells
                if (not c["ok"] or c.get("lp_nan", 0) > 0 or c.get("len", 0) == 0))
    print(f"P274_MKG_DISC cells={len(cells)} red={n_red} "
          f"t0_clean={cells[0]['ok'] and cells[0].get('lp_nan', 0) == 0}")
    with open(args.out, "w", newline="\n") as fh:  # p139 newline law
        json.dump({"cells": cells, "n_red": n_red}, fh, indent=1)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
