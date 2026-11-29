#!/usr/bin/env python3
"""r291_probe_selftest.py -- offline selftest of tools/ar/r291_probe.py
(local: no GPU, no vLLM, no real transformers). The probe is the
phase-4 DECISIVE instrument -- a broken probe burns the 45-min rig
window -- so it ships only selftest-green.

A mock engine on the loopback implements just what the probe reads:
  POST /v1/completions   streaming SSE chunks; each chunk = one engine
                         step emitting ~3 tokens (chunk acc 3.0); the
                         spec counters advance per step with the
                         deterministic accept pattern 3,2,3,2,... ->
                         counter acc/step exactly 2.5
  GET  /metrics          the vLLM 0.30 spec-decode counter names
                         (drafts / draft_tokens / accepted_tokens) +
                         request_success, flushed 1.5 s after the
                         request completes (the stats lag)
A fake `transformers` module stands in for the tokenizer (1:1 ids <->
words). Proves:
  * the face JSON lands under the r291_probe_<tag>.json name with the
    counter-derived acc/step EXACTLY 2.5 (accepted 1000 / drafts 400
    at n2 x 200 steps), the chunk cross-check 3.0, and stats_flushed
    True (the wait honored the stats lag);
  * THE SAME-PROMPT LAW: every slot of every run posts byte-identical
    prompt bytes, and run B's prompts equal run A's (content fixed
    across tags -- the law that makes the probe causal);
  * the prompt is the fixed-seed stream trimmed to the server budget
    (352 words at ctx 1024/mt 600);
  * a bad argv exits 2 with no file.
"""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
PROBE = os.path.join(HERE, "r291_probe.py")
FLUSH_DELAY = 1.5

FAKE_TRANSFORMERS = '''
import types


class _Tok:
    def decode(self, ids):
        return " ".join("tok%d" % i for i in ids)

    def __call__(self, text):
        return types.SimpleNamespace(input_ids=[int(w[3:]) for w in text.split()])


class AutoTokenizer:
    @staticmethod
    def from_pretrained(path, trust_remote_code=False):
        return _Tok()
'''

SPEC_COUNTERS = ["spec_decode_num_drafts_total",
                 "spec_decode_num_draft_tokens_total",
                 "spec_decode_num_accepted_tokens_total",
                 "request_success_total"]


class Engine:
    def __init__(self):
        self.lock = threading.Lock()
        self.m = {name: 0 for name in SPEC_COUNTERS}
        self.prompts = []   # every posted prompt, in arrival order

    def admit(self, prompt):
        with self.lock:
            self.prompts.append(prompt)
        return len(prompt.split())

    def stream(self, max_tokens):
        """One request's chunk stream; each chunk = one spec step.
        Called OUTSIDE the lock (the response writer drives it)."""
        n_steps = max_tokens // 3
        for i in range(n_steps):
            with self.lock:
                self.m["spec_decode_num_drafts_total"] += 1
                self.m["spec_decode_num_draft_tokens_total"] += 3
                # deterministic accept pattern: 3,2,3,2,... -> acc/step 2.5
                self.m["spec_decode_num_accepted_tokens_total"] += 3 if i % 2 == 0 else 2
            yield b'data: {"choices":[{"text":"x"}]}\n\n'
            time.sleep(0.002)

    def complete(self):
        def _flush():
            with self.lock:
                self.m["request_success_total"] += 1
        threading.Timer(FLUSH_DELAY, _flush).start()

    def metrics_text(self):
        with self.lock:
            vals = dict(self.m)
        out = []
        for name in SPEC_COUNTERS:
            # two label series on request_success: the scraper must sum
            out.append('vllm:{}{{engine="0",model_name="mock"}} {}'.format(
                name, vals[name]))
        out.append('vllm:request_success_total{engine="0",finished_reason="stop",'
                   'model_name="mock"} 0')
        out.append('vllm:some_gauge{engine="0"} 3.0')  # non-counter: ignored
        return "\n".join(out) + "\n"


class Handler(BaseHTTPRequestHandler):
    engine = None

    def log_message(self, *a):
        pass

    def _reply(self, code, body=b"", ctype="text/plain"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body:
            self.wfile.write(body)

    def do_GET(self):
        if self.path == "/metrics":
            self._reply(200, self.engine.metrics_text().encode())
        else:
            self._reply(404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n))
        self.engine.admit(body["prompt"])
        time.sleep(0.05)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for chunk in self.engine.stream(int(body["max_tokens"])):
            self.wfile.write(chunk)
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()
        self.engine.complete()


def run_probe(base, tokdir, outdir, args):
    env = dict(os.environ)
    env["P139_BASE"] = base
    env["P139_TOKDIR"] = tokdir
    env["P291_OUT"] = outdir
    p = subprocess.run([sys.executable, PROBE] + [str(a) for a in args],
                       capture_output=True, text=True, env=env, timeout=120)
    return p


def main():
    engine = Engine()
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    Handler.engine = engine
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = "http://127.0.0.1:{}".format(server.server_address[1])
    fails = []
    with tempfile.TemporaryDirectory() as tmp:
        fake_path = os.path.join(tmp, "faketransformers")
        os.makedirs(fake_path)
        with open(os.path.join(fake_path, "transformers.py"), "w") as fh:
            fh.write(FAKE_TRANSFORMERS)
        tokdir = os.path.join(tmp, "tok")
        os.makedirs(tokdir)
        outdir = os.path.join(tmp, "out")
        os.makedirs(outdir)
        # PYTHONPATH injects the fake transformers ahead of any real one
        sep = ";" if os.name == "nt" else ":"
        old_pp = os.environ.get("PYTHONPATH", "")
        os.environ["PYTHONPATH"] = fake_path + sep + old_pp
        try:
            # case 1+2: two runs, different tags -- same-prompt law
            for tag in ("kvm4_c8192_n2A", "kvm4_c8192_n2B"):
                p = run_probe(base, tokdir, outdir, [1024, 600, 2, tag])
                if p.returncode != 0:
                    fails.append("{}: rc={} stderr={}".format(
                        tag, p.returncode, p.stderr[-300:]))
                    continue
                f = os.path.join(outdir, "r291_probe_{}.json".format(tag))
                if not os.path.isfile(f):
                    fails.append("{}: no face JSON".format(tag))
                    continue
                with open(f, encoding="utf-8") as fh:
                    d = json.load(fh)
                if d["n_ok"] != 2 or d["n_fail"] != 0:
                    fails.append("{}: n_ok={}".format(tag, d["n_ok"]))
                if d["spec"]["drafts"] != 400:
                    fails.append("{}: drafts={}".format(tag, d["spec"]["drafts"]))
                if d["spec"]["accepted_tokens"] != 1000:
                    fails.append("{}: accepted={}".format(
                        tag, d["spec"]["accepted_tokens"]))
                if d["acc_per_step"] != 2.5:
                    fails.append("{}: acc/step={}".format(tag, d["acc_per_step"]))
                if d["chunk_acc_per_step"] != 3.0:
                    fails.append("{}: chunk_acc={}".format(
                        tag, d["chunk_acc_per_step"]))
                if not d["spec"]["stats_flushed"]:
                    fails.append("{}: not flushed (wait={})".format(
                        tag, d["spec"]["stats_wait_s"]))
                if d["spec"]["stats_wait_s"] < 1.0:
                    fails.append("{}: no stats-lag wait".format(tag))
            # the same-prompt law: every posted prompt byte-identical
            prompts = engine.prompts
            if any(p != prompts[0] for p in prompts):
                fails.append("SAME_PROMPT_LAW: {} distinct prompts across "
                             "{} posts".format(len(set(prompts)), len(prompts)))
            if len(prompts) != 4:
                fails.append("prompt post count {} != 4".format(len(prompts)))
            if len(prompts[0].split()) != 352:
                fails.append("budget trim: {} words != 352".format(
                    len(prompts[0].split())))
            # case 3: bad argv exits 2 with no file
            p = run_probe(base, tokdir, outdir, [])
            if p.returncode != 2:
                fails.append("usage rc={} != 2".format(p.returncode))
            extra = [f for f in os.listdir(outdir) if f.startswith("r291_probe_")
                     and "n2A" not in f and "n2B" not in f]
            if extra:
                fails.append("stray files: {}".format(extra))
        finally:
            os.environ["PYTHONPATH"] = old_pp
            server.shutdown()
            server.server_close()
    if fails:
        print("R291_SELFTEST_FAIL:")
        for f in fails:
            print("  -", f)
        return 1
    print("R291_SELFTEST_OK: acc/step 2.5 exact (1000/400), chunk cross-check "
          "3.0, flush wait honored, same-prompt law holds (4/4 posts "
          "byte-identical), 352-word fixed-seed prompt, usage rc=2")
    return 0


if __name__ == "__main__":
    sys.exit(main())
