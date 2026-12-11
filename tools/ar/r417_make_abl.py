"""r417_make_abl.py -- derive the FORK ABLATION LADDER of the r417
diagnostic from the k0 runner (r417_fork_k0.sh) + the rig's standing
harness bytes.

WHY (OWNER DIRECTIVE 2026-12-11, the fork-vs-upstream strategic
diagnostic): the k0 cell showed the fork WITHOUT speculation still beats
upstream v0.35.0's own XPU path (decode step 29.5 vs 48.9 ms). Which fork
deltas carry that advantage is exactly the port-priority question, so
each ladder leg switches ONE fork delta off on the k0 base:

  w8a16off  VLLM_ARC_FP8_W8A16_DISABLE=1    the fp8 block-linear W8A16 reroute
                                            (stock W8A8, per-call activation quant)
  eager     no XPU graphs + compilation mode none   (pure eager; ARC_GRAPH=0
                                            alone would drop into the engine's
                                            torch.compile lane -- serve_arc_b70.sh)
  fa2off    ARC_ATTN_FA2=0                   the FA2 dispatch routes
  hygoff    the hygiene patches off: GDN metadata fastpath, graph-exec
            double-buffer, first-request warmup interlock

Transcription-free derivation (the r409b/r413 law): every replacement is a
count-asserted exact-substring edit; a needle found the wrong number of
times REFUSES. The standing harness is NEVER edited: the leg rides a
derived copy (serve_arc_b70_abl.sh) that differs from the rig's bytes by
exactly two passthrough blocks (an ARC_ABL_ENV export line in the exec
block, the documented-safe shape; an ARC_ABL_COMPILATION_FLAG override
placed before the FP8_ENV definition).

Usage:
  python tools/ar/r417_make_abl.py --harness <pulled rig serve_arc_b70.sh> \\
      --name w8a16off [--out tools/ar]

Writes <out>/serve_arc_b70_abl.sh (identical for every leg; a differing
existing file REFUSES) and <out>/r417_fork_abl_<name>.sh.
"""

import argparse
import hashlib
import sys
from pathlib import Path

HARNESS_MD5 = "c02fa7a2ea0b999eb6c74b3316e53ecc"  # the rig's r386 harness build
H_ANCHOR = "${ARC_ATTN_FA2:+export ARC_ATTN_FA2=${ARC_ATTN_FA2};}\n"
H_PASSTHRU = (
    H_ANCHOR + "# r417 ablation passthrough (a LEG-DERIVED copy of the r386 harness; the\n"
    "# standing harness is never edited); the value is export-ready inner text.\n"
    "${ARC_ABL_ENV:+export ${ARC_ABL_ENV};}\n"
)
# THE EXEC-STRING TRAP: these lines land INSIDE the harness's double-quoted
# `bash -c "..."` string, so an embedded double quote would close the string
# mid-block (bash -n still passes -- the quotes balance overall). The derived
# harness must carry exactly the rig's own double-quote count.
assert '"' not in H_PASSTHRU
H_FP8_ANCHOR = 'FP8_ENV=""\n'
H_COMP = (
    "# r417 ablation passthrough: overrides the RESOLVED compilation flag (the\n"
    "# pure-eager leg keeps mode:none with no XPU-graph env line).\n"
    'if [ -n "${ARC_ABL_COMPILATION_FLAG:-}" ]; then\n'
    '  COMPILATION_FLAG="$ARC_ABL_COMPILATION_FLAG"\n'
    "fi\n"
)

OLD_HEAD = (
    "# r417_fork_k0.sh -- the FORK MTP-OFF ablation of the r417 same-day A/B:\n"
    "# the certified champion image (vllm-arc:v0.30.0-b70-cert32) booted at the\n"
    "# champion posture with ONE knob changed (ARC_SPEC=0 -- MTP off; XPU\n"
    "# graphs, LMCache on, fp8_e4m3 KV, GMU 0.8, maxlen 262144, MNBT 8192, maxseqs 64)\n"
)
ENV_ANCHOR = "ARC_GRAPH=1 ARC_SPEC=0 ARC_LMC=1 ARC_KVDTYPE=fp8_e4m3 \\\n"
EAGER_LINE = 'ARC_ABL_COMPILATION_FLAG="--compilation-config \'{\\"mode\\":\\"none\\"}\'" \\\n'

# name -> (env-prefix line, description)
MODES = {
    "w8a16off": (
        "ARC_GRAPH=1 ARC_SPEC=0 ARC_ABL_ENV=VLLM_ARC_FP8_W8A16_DISABLE=1 ARC_LMC=1 ARC_KVDTYPE=fp8_e4m3 \\\n",
        "the fp8 block-linear W8A16 reroute OFF (stock W8A8)",
    ),
    "eager": (
        "ARC_GRAPH=0 ARC_SPEC=0 ARC_LMC=1 ARC_KVDTYPE=fp8_e4m3 \\\n" + EAGER_LINE,
        "pure eager (no XPU graphs, compilation mode none)",
    ),
    "fa2off": (
        "ARC_GRAPH=1 ARC_SPEC=0 ARC_ATTN_FA2=0 ARC_LMC=1 ARC_KVDTYPE=fp8_e4m3 \\\n",
        "the FA2 dispatch routes OFF (stock triton path for the routed calls)",
    ),
    "hygoff": (
        "ARC_GRAPH=1 ARC_SPEC=0 "
        'ARC_ABL_ENV="VLLM_ARC_GDN_FASTPATH_DISABLE=1; export '
        'VLLM_ARC_GRAPH_EXEC_DB=0; export VLLM_ARC_WARMUP_DISABLE=1" '
        "ARC_LMC=1 ARC_KVDTYPE=fp8_e4m3 \\\n",
        "the hygiene patches OFF (GDN fastpath, graph-exec double-buffer, first-request warmup)",
    ),
}


def edit(text: str, old: str, new: str, want: int) -> str:
    n = text.count(old)
    if n != want:
        print(f"REFUSE: needle {old.splitlines()[0][:70]!r} found {n}x (expected {want})")
        sys.exit(1)
    return text.replace(old, new)


EXEC_OPEN = 'docker exec -d "$ARC_NAME" bash -c "'
EXEC_CLOSE = '> /root/serve_full.log 2>&1"'


def exec_block(text: str) -> str:
    """The harness's serve exec string (the double-quoted `bash -c "..."` body)."""
    lines = text.split("\n")
    starts = [i for i, ln in enumerate(lines) if ln.startswith(EXEC_OPEN)]
    if len(starts) != 1:
        print(f"REFUSE: exec block open line found {len(starts)}x")
        sys.exit(1)
    ends = [i for i in range(starts[0], len(lines)) if lines[i].endswith(EXEC_CLOSE)]
    if not ends:
        print("REFUSE: exec block close line not found")
        sys.exit(1)
    return "\n".join(lines[starts[0] : ends[0] + 1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--harness", required=True, help="the pulled rig serve_arc_b70.sh")
    ap.add_argument("--k0", default=str(Path(__file__).with_name("r417_fork_k0.sh")))
    ap.add_argument("--name", required=True, choices=sorted(MODES))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent))
    args = ap.parse_args()

    hb = Path(args.harness).read_bytes()
    got = hashlib.md5(hb).hexdigest()
    if got != HARNESS_MD5:
        print(f"REFUSE: harness md5 {got} != the rig build {HARNESS_MD5}")
        return 1
    hs = hb.decode("utf-8")
    if "\r" in hs:
        print("REFUSE: CR byte in the harness")
        return 1
    hs = edit(hs, H_ANCHOR, H_PASSTHRU, 1)
    hs = edit(hs, H_FP8_ANCHOR, H_COMP + H_FP8_ANCHOR, 1)
    b0, b1 = exec_block(hb.decode("utf-8")), exec_block(hs)
    n_q0, n_q1 = b0.count('"'), b1.count('"')
    if n_q0 != n_q1:
        print(f"REFUSE: exec-block double-quote count {n_q1} != the rig's {n_q0}")
        return 1
    print(f"  exec-block double-quote count {n_q1} == the rig bytes (trap closed)")
    out = Path(args.out)
    h_out = out / "serve_arc_b70_abl.sh"
    if h_out.exists() and h_out.read_bytes() != hs.encode("utf-8"):
        print(f"REFUSE: {h_out} exists with different bytes")
        return 1
    h_out.write_bytes(hs.encode("utf-8"))

    env_line, desc = MODES[args.name]
    src = Path(args.k0).read_bytes().decode("utf-8")
    if "\r" in src:
        print("REFUSE: CR byte in the k0 runner")
        return 1
    tag = args.name.upper()
    new_head = (
        f'# r417_fork_abl_{args.name}.sh -- the FORK ABLATION "{args.name}" of the\n'
        f"# r417 diagnostic: the k0 runner (MTP off) with ONE fork delta switched\n"
        f"# off: {desc}.\n"
        "# Certified champion image; every other knob byte-identical to the k0 cell\n"
    )
    edits = [
        (OLD_HEAD, new_head, 1),
        ("D=/root/build/r417_fork_k0\n", f"D=/root/build/r417_fork_abl_{args.name}\n", 1),
        ("r417k_restore_in_flight", f"r417a_{args.name}_restore_in_flight", 3),
        ("R417K0_", f"R417A_{tag}_", 32),
        ("[r417k] ", f"[r417a-{args.name}] ", 1),
        ('"$R/serve_arc_b70.sh"', '"$D/serve_arc_b70_abl.sh"', 3),
        (ENV_ANCHOR, env_line, 1),
        ("arc_pybench.py fk0 ", f"arc_pybench.py fa{args.name} ", 1),
    ]
    for old, new, want in edits:
        src = edit(src, old, new, want)
    r_out = out / f"r417_fork_abl_{args.name}.sh"
    r_out.write_bytes(src.encode("utf-8"))

    print(f"R417_ABL_DERIVED name={args.name} desc={desc}")
    print(f"  harness md5 {HARNESS_MD5} -> serve_arc_b70_abl.sh (+{hs.count(chr(10)) - hb.count(bytes([10]))} lines)")
    print(f"  runner lines {len(src.splitlines())} edits={len(edits)}")
    print(f"  env line: {env_line.strip()!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
