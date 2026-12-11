"""r417_probe.py -- the r417 content probes (engine-agnostic, stdlib only).

Runs INSIDE the serving container against 127.0.0.1:8000. The SAME bytes
ride both cells (upstream vLLM and the fork control):
  CHAT -- the upstream cell's stage-3 probe verbatim (chat/completions,
          "Describe the northern lights in two sentences.", 64 tokens,
          temperature 0) + the reasoning_content field (a reasoning-parser
          posture splits the thinking out of content; absence = None).
  RAW  -- three /v1/completions continuations (no chat template), 64
          tokens, temperature 0: the cross-engine greedy-content record.
"""

import json
import urllib.request

BASE = "http://127.0.0.1:8000"
MODEL = "qwen3.8-27b-fp8"


def post(path: str, body: dict, timeout: int = 600) -> dict:
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def main() -> int:
    r = post(
        "/v1/chat/completions",
        {
            "model": MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": "Describe the northern lights in two sentences.",
                }
            ],
            "max_tokens": 64,
            "temperature": 0.0,
        },
    )
    msg = r["choices"][0]["message"]
    txt = msg.get("content") or ""
    reason = msg.get("reasoning_content")
    print("PROBE_HTTP_OK")
    print("PROBE_TEXT_LEN", len(txt))
    print(
        "PROBE_TOKENS",
        r["usage"]["completion_tokens"],
        "finish",
        r["choices"][0].get("finish_reason"),
    )
    print("PROBE_TEXT", repr(txt[:300]))
    print("PROBE_REASONING_LEN", len(reason) if reason else 0)
    print("PROBE_REASONING", repr(reason[:300]) if reason else None)

    raw_prompts = [
        ("p1", "The capital of Finland is"),
        (
            "p2",
            'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n    ',
        ),
        ("p3", "Q: What is 17 * 23?\nA:"),
    ]
    for name, prompt in raw_prompts:
        try:
            r = post(
                "/v1/completions",
                {
                    "model": MODEL,
                    "prompt": prompt,
                    "max_tokens": 64,
                    "temperature": 0.0,
                },
            )
            ch = r["choices"][0]
            print(
                f"RAW_{name}_TOKENS",
                r["usage"]["completion_tokens"],
                "finish",
                ch.get("finish_reason"),
            )
            print(f"RAW_{name}_TEXT", repr(ch["text"][:400]))
        except Exception as e:  # noqa: BLE001
            print(f"RAW_{name}_FAIL {type(e).__name__}: {e}")
    print("R417_PROBE_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
