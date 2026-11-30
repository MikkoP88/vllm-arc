#!/usr/bin/env python3
"""r291_probe.py -- the phase-4 DECISIVE acceptance probe (P6.50, r291).

The r289 analysis leg (results/2026-11-30-p650-r289-accept-analysis/)
proved single-face acceptance at temp 0 is CONTENT-DETERMINED (the
warm-twin stability proof: q43@1K repeats a -28% outlier byte-stable;
kvm4@32K's dip does not survive its own repeat) -- the r287 e2e
faces carry no causal handle on KV-precision. This probe is the
instrument that verdict names: the r238 counter method (spec /metrics
counter deltas; acc/step = accepted_tokens / drafts) applied at the
hinted rung with the SAME PROMPT across all three MX KV lanes --
content fixed, only the KV bytes vary. The 8K faces ride as the
steady-rung control (anchor vs the r238 16K/n8 base numbers).

THE SAME-PROMPT LAW (deliberate, scoped): one fixed prompt --
Random(20261129), no tag, no slot -- byte-identical across lanes and
across the n1/n8 faces of the same rung. This intentionally departs
from the face-tag per-slot seed law (which exists so CONCURRENCY
faces never share a prefix): here the shared prefix is the point --
every request decodes the same tokens on identical KV content, so an
acceptance difference between lanes is KV-precision, not content.
Consequences: TTFT at n8 is NOT a meaningful face value (slots 2-8
ride the prefix cache) and this probe's JSONs are analysis evidence,
never report faces (the r290 conc battery owns that surface).

Counters scraped (vllm /metrics spec-decode family, one scrape summed
over label sets, the p139_conc.py sample_metrics law):
  spec_decode_num_drafts_total          (draft STEPS; k=3 -> acc max 3)
  spec_decode_num_draft_tokens_total    (draft tokens)
  spec_decode_num_accepted_tokens_total (accepted tokens)
  request_success_total                 (the flush check)

Usage (INSIDE the arc container, one face):
  /opt/venv/bin/python /root/r291_probe.py <ctx> <max_tokens> <n> <tag> [model]
"""
import json
import os
import random
import sys
import threading
import time
import urllib.request

from transformers import AutoTokenizer

BASE = os.environ.get("P139_BASE", "http://127.0.0.1:8000")
URL = BASE + "/v1/completions"
METRICS = BASE + "/metrics"
MODEL = sys.argv[5] if len(sys.argv) > 5 else "qwen3.8-27b-fp8"
TOKDIR = os.environ.get("P139_TOKDIR", "/models/target")
OUTDIR = os.environ.get("P291_OUT", "/root")
STATS_WAIT_S = 15.0
PROMPT_SEED = 20261129  # the SAME-PROMPT law: fixed across lanes/slots

COUNTERS = {
    "spec_decode_num_drafts_total": "drafts",
    "spec_decode_num_draft_tokens_total": "draft_tokens",
    "spec_decode_num_accepted_tokens_total": "accepted_tokens",
    "request_success_total": "request_success",
}


def build_fixed_prompt(tok, n):
    """One deterministic prompt: same bytes on every lane, every run.

    n = the SERVER-side prompt-token budget (ctx - max_tokens - 64,
    the api-length rule; qwen BPE round-trips shrink slightly and
    always fit). Trim the id prefix -- same rng stream -- until the
    re-encoded length fits the budget (the p139_conc trim law)."""
    rng = random.Random(PROMPT_SEED)
    ids = [rng.randrange(1000, 50000) for _ in range(n - 8)]
    text = tok.decode(ids)
    m = len(tok(text).input_ids)
    while m > n and len(ids) > 16:
        ids = ids[: max(16, len(ids) - (m - n) - 8)]
        text = tok.decode(ids)
        m = len(tok(text).input_ids)
    return text


def sample_metrics():
    """One /metrics scrape -> {counter: value summed over label sets}.
    None when the endpoint does not answer: a dead engine banks None,
    never a silent 0."""
    try:
        raw = urllib.request.urlopen(METRICS, timeout=10).read().decode(
            "utf-8", "replace")
    except Exception:  # noqa: BLE001 -- the proof degrades, never the face
        return None
    out = {}
    for line in raw.splitlines():
        if not line.startswith("vllm:"):
            continue
        name = line[5:].split("{", 1)[0].split(" ", 1)[0].strip()
        if name not in COUNTERS:
            continue
        try:
            out[name] = out.get(name, 0.0) + float(line.rsplit(" ", 1)[1])
        except (IndexError, ValueError):
            continue
    return out


def spec_proof(before, n_done):
    """Counter deltas around the group plus the flush wait: scrapes
    until request_success_total rose by the group's completed-request
    count (n_done), capped at STATS_WAIT_S (the p139_conc law)."""
    t0 = time.perf_counter()
    after = sample_metrics()
    flushed = False
    while True:
        flushed = (before is not None and after is not None and n_done > 0
                   and after.get("request_success_total", 0.0)
                   - before.get("request_success_total", 0.0) >= n_done)
        if (flushed or n_done <= 0 or before is None
                or time.perf_counter() - t0 > STATS_WAIT_S):
            break
        time.sleep(0.25)
        after = sample_metrics()
    proof = {key: None for key in COUNTERS.values()}
    if before is not None and after is not None:
        for src, key in COUNTERS.items():
            delta = after.get(src, 0.0) - before.get(src, 0.0)
            proof[key] = int(delta) if float(delta).is_integer() else delta
    proof["stats_wait_s"] = round(time.perf_counter() - t0, 3)
    proof["stats_flushed"] = flushed
    return proof


def main():
    if len(sys.argv) < 5:
        print("R291_USAGE: r291_probe.py <ctx> <max_tokens> <n> <tag> [model]")
        return 2
    ctx, mt, conc, tag = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    tok = AutoTokenizer.from_pretrained(TOKDIR, trust_remote_code=True)
    prompt = build_fixed_prompt(tok, ctx - mt - 64)
    results = [None] * conc
    barrier = threading.Barrier(conc + 1)

    def worker(slot):
        body = json.dumps({
            "model": MODEL,
            "prompt": prompt,  # the SAME-PROMPT law: byte-identical bytes
            "max_tokens": mt,
            "temperature": 0.0,
            "ignore_eos": True,
            "stream": True,
        }).encode()
        req = urllib.request.Request(URL, data=body,
                                     headers={"Content-Type": "application/json"})
        barrier.wait()
        t0 = time.perf_counter()
        ttft = None
        stamps = []
        err = None
        try:
            with urllib.request.urlopen(req, timeout=3600) as r:
                for line in r:
                    if not line.startswith(b"data: "):
                        continue
                    payload = line[6:].strip()
                    if payload == b"[DONE]":
                        break
                    try:
                        chunk = json.loads(payload)
                    except Exception:
                        continue
                    if chunk.get("choices") and chunk["choices"][0].get(
                            "text") is not None:
                        now = time.perf_counter()
                        if ttft is None:
                            ttft = now - t0
                        stamps.append(now - t0)
        except Exception as e:  # noqa: BLE001 -- bank the refusal verbatim
            err = "{}: {}".format(type(e).__name__, str(e)[:200])
        results[slot] = {
            "slot": slot, "error": err,
            "ttft_s": ttft if ttft is not None else -1,
            "total_s": stamps[-1] if stamps else -1,
            "n_stream_chunks": len(stamps),
        }

    threads = [threading.Thread(target=worker, args=(s,)) for s in range(conc)]
    for t in threads:
        t.start()
    before = sample_metrics()  # baseline, taken before the barrier opens
    barrier.wait()  # one common submit barrier for all slots
    for t in threads:
        t.join()

    ok = [r for r in results if r and r["error"] is None and r["total_s"] > 0]
    proof = spec_proof(before, len(ok))
    acc_step = -1.0
    if proof.get("drafts") and proof["drafts"] > 0 \
            and proof.get("accepted_tokens") is not None:
        acc_step = proof["accepted_tokens"] / proof["drafts"]
    # the r289 chunk derivation, banked alongside the counters so the
    # face carries its own cross-check (chunk acc ~= counter acc on a
    # healthy engine; the counter is the causal instrument)
    chunks = sum(r["n_stream_chunks"] for r in ok)
    chunk_acc = round(len(ok) * mt / chunks, 4) if chunks else -1.0
    out = {
        "tag": tag, "ctx": ctx, "conc": conc, "max_tokens": mt,
        "model": MODEL, "temperature": 0.0, "pass": "fixed-prompt",
        "prompt_seed": PROMPT_SEED,
        "n_ok": len(ok), "n_fail": conc - len(ok),
        "requests": results,
        "spec": proof,
        "acc_per_step": round(acc_step, 4),
        "chunk_acc_per_step": chunk_acc,
    }
    path = os.path.join(OUTDIR, "r291_probe_{}.json".format(tag))
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("R291_PROBE_DONE {} ok={}/{} drafts={} accepted={} acc/step={:.3f} "
          "flushed={}".format(
              tag, len(ok), conc, proof.get("drafts"),
              proof.get("accepted_tokens"), acc_step,
              proof.get("stats_flushed")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
