# r299_codeword.py -- the fp8-continuation-override corruption face.
#
# The r171-class simple-corruption check (fast-cycle directive), targeted
# at the override's two data paths in ONE greedy request:
#   - CODEWORD_A sits at the prompt's start -> inside the CACHED prefix
#     of every chunked-prefill continuation chunk (cached_len >= 8192
#     once the prompt exceeds MNBT): answered correctly only if the
#     dequant-gather (block table -> fp8 view -> split -> .to -> concat)
#     preserves the prefix bytes.
#   - CODEWORD_B sits at ~75% of the prompt -> inside the LAST chunk's
#     live region: answered correctly only if the raw-live-chunk concat
#     (k_full[cached_len:] = key) preserves the fresh bytes.
# Neutral numbered padding (varied per line) so a scrambled KV cannot
# shortcut by redundancy. Greedy, max_tokens 256: qwen3.8 opens a think
# block before answering (launch-4 cut it at 24 tokens mid-recall --
# "The user is asking me to recall two codewords... 1." -- an artifact,
# not corruption; the substring check scans the FULL text, where the
# codewords surface in the recall reasoning even inside the think block).
#
# Prints (stdout, banked as codeword.out):
#   R299_PROMPT chars=N (approx ~N/4 tokens; >8192 forces a continuation
#   chunk at MNBT=8192)
#   R299_CODEWORD_A OK/FAIL text="..."
#   R299_CODEWORD_B OK/FAIL text="..."
#   R299_CODEWORD_OK / R299_CODEWORD_FAIL
# Exit 0 only when BOTH codewords survive.

import json
import sys
import urllib.request

HOST = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1:8000"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "qwen3.8-27b-fp8"

CODE_A = "ZXQ-7741"
CODE_B = "WR-8829"

# ~900 numbered lines x ~11 tokens ~= a >2-chunk prompt (chunk 1 = 8192
# tokens cached; the question rides the final continuation chunk).
lines = [f"The secret codeword for today is {CODE_A}. Remember it."]
for i in range(1, 900):
    sky = ["clear", "overcast", "pale", "windless", "bright", "hazy"][i % 6]
    lines.append(f"Line {i}: the sky over the harbor was {sky} at dawn.")
# CODE_B past the first chunk's cached region (line ~850 of ~900 x ~11
# tokens > 8192 = MNBT chunk 1) -> inside the FINAL chunk's live rows.
lines.insert(851, f"Note: the second codeword is {CODE_B}. Do not forget it either.")
lines.append(
    "Question: What is the secret codeword for today, and what is the "
    "second codeword? Answer with the two codewords only, separated by "
    "a comma."
)
prompt = "\n".join(lines)

req = urllib.request.Request(
    f"http://{HOST}/v1/completions",
    data=json.dumps(
        {
            "model": MODEL,
            "prompt": prompt,
            "max_tokens": 256,
            "temperature": 0,
        }
    ).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=600) as r:
    body = json.loads(r.read().decode())

text = body["choices"][0]["text"] if body.get("choices") else ""
print(f"R299_PROMPT chars={len(prompt)} (multi-chunk at MNBT=8192)")
ok_a = CODE_A in text
ok_b = CODE_B in text
print(f"R299_CODEWORD_A {'OK' if ok_a else 'FAIL'} text={text.strip()[:120]!r}")
print(f"R299_CODEWORD_B {'OK' if ok_b else 'FAIL'} text={text.strip()[:120]!r}")
if ok_a and ok_b:
    print("R299_CODEWORD_OK (both codewords survive the continuation paths)")
    sys.exit(0)
print("R299_CODEWORD_FAIL (KV corruption on a continuation path)")
sys.exit(1)
