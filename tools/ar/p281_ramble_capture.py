#!/usr/bin/env python3
# p281_ramble_capture.py -- the r281 evidence-capture probe for the
# r280 GEMMA_COMPARE simple-class REP-LOOP flags (m4g/mkg flagged,
# g0/m8g clean, hash-stable across every phase and both cert30/cert31
# batteries). Reproduces the EXACT longprobe simple ride (p647_
# longprobe.py gen(): model from env, temperature 0.0, max_tokens
# MAXTOK_T0=1536, chat_template_kwargs {enable_thinking: False}, the
# build_simple() prompt VERBATIM, the g3-skin chat endpoint; the 400
# fallback pops the kwarg and raises the budget to 6144 -- the g3
# template ACCEPTS the kwarg, so the rides stay 1536) and dumps what
# the battery never banked: the RAW combined text, the reasoning and
# content channels separately, and the classifier's own window census
# (every 25-char window at 5-char offsets with count >= 4, with
# context), so the flag can be CLASSIFIED from evidence (think-spam
# phrase repetition in the reasoning channel vs anything else).
#
# usage: python3 p281_ramble_capture.py <out_dir> <tag>
#   ARC_PROBE_MODEL selects the served model (default gemma4-31b)
# The probe rides 127.0.0.1:8000 (the arc leg's own engine, W14 down).
# Output per ride: <tag>.json (request echo + shas + channels +
# window census) + <tag>.raw (the raw comb bytes) + a stdout block
# with the P281_RIDE verdict line (sha + window count + channels).
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request

MODEL = os.environ.get("ARC_PROBE_MODEL", "gemma4-31b")
URL = "http://127.0.0.1:8000/v1/chat/completions"
MAXTOK_T0 = 1536  # the longprobe's own t0 budget (v3)

PROMPT = ("Write a Python function `merge_intervals(intervals)` that "
          "merges overlapping ranges and returns them sorted. Explain "
          "the algorithm in three sentences.")


def _post(body):
    req = urllib.request.Request(
        URL, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=1800))


def gen(content, max_tokens=MAXTOK_T0):
    body = {"model": MODEL, "stream": False, "temperature": 0.0,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": content}]}
    nothink = True
    try:
        r = _post(body)
    except urllib.error.HTTPError as e:
        if e.code != 400:
            raise
        body.pop("chat_template_kwargs", None)
        body["max_tokens"] = max(max_tokens, 6144)
        r = _post(body)
        nothink = False
    ch = r["choices"][0]
    msg = ch["message"]
    txt = msg.get("content") or ""
    rsn = msg.get("reasoning_content") or msg.get("reasoning") or ""
    comb = (rsn + "\x00<<<SPLIT>>>\x00" + txt) if (rsn or txt) else ""
    return {
        "finish": ch.get("finish_reason"),
        "prompt_tok": r.get("usage", {}).get("prompt_tokens"),
        "completion_tok": r.get("usage", {}).get("completion_tokens"),
        "sha": hashlib.sha1(comb.encode()).hexdigest()[:12],
        "sha_reason": hashlib.sha1(rsn.encode()).hexdigest()[:12],
        "sha_content": hashlib.sha1(txt.encode()).hexdigest()[:12],
        "chars": len(comb), "reason_chars": len(rsn),
        "content_chars": len(txt), "nothink": nothink,
        "reasoning": rsn, "content": txt, "combined": comb,
    }


def window_census(text, size=25, step=5, min_count=4):
    """The longprobe classifier's own rule: 25-char windows at 5-char
    offsets; a window with count >= 4 flags REP-LOOP. Return the full
    census (count, window) sorted desc -- the fact-level read."""
    wins = {}
    for off in range(0, max(0, len(text) - 25), step):
        w = text[off:off + 25]
        wins[w] = wins.get(w, 0) + 1
    hot = sorted(((c, w) for w, c in wins.items() if c >= min_count),
                 reverse=True)
    out = []
    for c, w in hot[:12]:
        i = text.find(w)
        out.append({"count": c, "window": w,
                    "ctx": text[max(0, i - 80):i + 105]})
    return {"hot_windows": out, "n_hot": len(hot),
            "max_count": hot[0][0] if hot else 0}


def main():
    outdir, tag = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    ride = gen(PROMPT)
    time.sleep(2)
    ride2 = gen(PROMPT)
    same = ride["sha"] == ride2["sha"]
    doc = {
        "tag": tag, "model": MODEL, "prompt": PROMPT,
        "max_tokens": MAXTOK_T0, "deterministic": same,
        "sha": ride["sha"], "sha2": ride2["sha"],
        "sha_reason": ride["sha_reason"],
        "sha_content": ride["sha_content"],
        "finish": ride["finish"], "chars": ride["chars"],
        "reason_chars": ride["reason_chars"],
        "content_chars": ride["content_chars"],
        "nothink_kwarg_ok": ride["nothink"],
        "completion_tok": ride["completion_tok"],
        "census_comb": window_census(ride["combined"]),
        "census_reason": window_census(ride["reasoning"]),
        "census_content": window_census(ride["content"]),
        # raw channels for any future analysis (model generation bytes)
        "reasoning": ride["reasoning"], "content": ride["content"],
    }
    with open(os.path.join(outdir, f"{tag}.json"), "w",
              encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
    with open(os.path.join(outdir, f"{tag}.raw"), "wb") as f:
        f.write(ride["combined"].encode())
    cc, cr, rc = (doc["census_comb"], doc["census_reason"],
                  doc["census_content"])
    print(f"P281_RIDE tag={tag} sha={ride['sha']} deterministic={same} "
          f"finish={ride['finish']} chars={ride['chars']} "
          f"reason_chars={ride['reason_chars']} "
          f"content_chars={ride['content_chars']} "
          f"reploop={'YES' if cc['max_count'] >= 4 else 'no'} "
          f"comb_max_count={cc['max_count']} comb_hot={cc['n_hot']} "
          f"reason_max_count={cr['max_count']} "
          f"content_max_count={rc['max_count']}")
    for e in cc["hot_windows"][:5]:
        print(f"  WIN x{e['count']}: {e['window']!r}")
        print(f"  CTX: {e['ctx']!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
