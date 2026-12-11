"""r417_abl_dryrun.py -- prove the r417 ablation harness + runners BEFORE any
rig contact (the r413 local dry-run law; OWNER DIRECTIVE 2026-12-11, the
fork-vs-upstream strategic diagnostic).

WHAT IS PROVEN (four proofs, each on the DERIVED bytes, each refusing on any
mismatch; nothing is asserted from the generator's intent):

  A  the compilation-flag OVERRIDE resolves as designed on the harness's own
     GRAPH_ENV/COMPILATION_FLAG logic (the region from `GRAPH_ENV=""` to the
     override's `fi`, executed verbatim under the four ARC_GRAPH x override
     combinations). ARC_GRAPH=0 alone resolves to the engine-default
     torch.compile lane -- the pure-eager leg needs the override.
  B  the serve EXEC STRING (the harness's double-quoted `bash -c "..."` body)
     expanded by a real outer shell: with ARC_ABL_ENV unset the derived copy
     yields the rig's own inner text plus exactly the three inserted lines;
     set, the third inserted line is the expected inner-shell export text.
     Everything else in the inner text is byte-identical to the rig's.
  C  each runner's own env-prefix lines (read from the runner bytes, never
     retyped) parse to the expected ablation env: the exact values the rig
     host will hand the harness.
  D  the derived harness differs from the rig's bytes by exactly 8 added
     lines in 2 hunks, 0 removed (the standing harness is never edited; the
     leg rides the copy).

Usage:
  python tools/ar/r417_abl_dryrun.py --rig <pulled rig serve_arc_b70.sh> \\
      [--harness tools/ar/serve_arc_b70_abl.sh] [--bash <msys bash.exe>]

Prints one PROOF line per check and R417_ABL_DRYRUN_OK at the end.
"""

import argparse
import difflib
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HARNESS_MD5 = "c02fa7a2ea0b999eb6c74b3316e53ecc"  # the rig's r386 harness build
EXEC_OPEN = 'docker exec -d "$ARC_NAME" bash -c "'
EXEC_CLOSE = '> /root/serve_full.log 2>&1"'
GRAPH_LINE = 'GRAPH_ENV=""'
FP8_LINE = 'FP8_ENV=""'
PASSTHRU_COMMENT = "# r417 ablation passthrough (a LEG-DERIVED copy of the r386 harness; the\n"
LAUNCH_LINE = 'bash "$D/serve_arc_b70_abl.sh" > "$D/boot.txt" 2>&1'
EAGER_FLAG = '--compilation-config \'{"mode":"none"}\''
HYGOFF_VALUE = "VLLM_ARC_GDN_FASTPATH_DISABLE=1; export VLLM_ARC_GRAPH_EXEC_DB=0; export VLLM_ARC_WARMUP_DISABLE=1"
# runner name -> (ARC_ABL_ENV or None, ARC_ATTN_FA2 or None, ARC_GRAPH)
MODES = {
    "w8a16off": ("VLLM_ARC_FP8_W8A16_DISABLE=1", None, "1"),
    "eager": (None, None, "0"),
    "fa2off": (None, "0", "1"),
    "hygoff": (HYGOFF_VALUE, None, "1"),
}
STUBS = (
    "set +e +u +o pipefail\n"
    'GRAPH_ENV="export VLLM_XPU_ENABLE_XPU_GRAPH=1;"\n'
    "COMPILATION_FLAG=\"--compilation-config '<stub>'\"\n"
    'FP8_ENV=""\nSPEC_FLAG=""\nLMC_ENV=""\nXG_FLAG=""\n'
    'DTYPE_FLAG="--dtype float16"\nQUANT_FLAG="--quantization fp8"\n'
    'QUANTCFG_FLAG=""\nRP_FLAG="--reasoning-parser qwen3"\n'
    'TP_FLAG="--tool-call-parser qwen3_coder --enable-auto-tool-choice"\n'
    'CT_FLAG=""\nTEXTONLY_FLAG=""\nLMC_FLAG="--kv-transfer-config <stub>"\n'
    'PLE_CACHE_EXPORT=""\nIDX_DTYPE_EXPORT=""\nQSA_TOPK_EXPORT=""\n'
    "ARC_SERVED=served\nARC_GMU=0.8\nARC_MAXLEN=262144\nARC_MNBT=8192\n"
    "ARC_MAXSEQS=64\nARC_KVDTYPE=fp8_e4m3\nARC_PORT=8000\n"
)


def run_bash(bash: str, script: str, env_extra: dict, child: str | None = None) -> str:
    """Run the script under the MSYS bash with a clean ARC_*/VLLM_* slate.

    `child` (when given) is written to a second temp script and its path
    replaces the @@CHILD@@ token -- the PROOF C shape: the runner's prefix
    assignments are handed to a CHILD shell (as the real flow hands them to
    the harness process), never read by the same command's expansions.
    """
    tmp = tempfile.gettempdir()
    cpath = None
    if child is not None:
        fd, cpath = tempfile.mkstemp(suffix=".sh", dir=tmp)
        with os.fdopen(fd, "w", newline="\n") as f:
            f.write(child)
        script = script.replace("@@CHILD@@", cpath.replace("\\", "/"))
    fd, path = tempfile.mkstemp(suffix=".sh", dir=tmp)
    with os.fdopen(fd, "w", newline="\n") as f:
        f.write(script)
    try:
        env = {k: v for k, v in os.environ.items() if not k.startswith(("ARC_", "VLLM_", "LMCACHE_", "IEXP_"))}
        env.update(env_extra)
        p = subprocess.run(
            [bash, path.replace("\\", "/")],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
    finally:
        os.unlink(path)
        if cpath:
            os.unlink(cpath)
    if p.returncode != 0:
        err = p.stderr
        for tok in (path, cpath or path):
            err = err.replace(tok, "<script>").replace(tok.replace("\\", "/"), "<script>")
            err = err.replace(os.path.basename(tok), "<script>")
        print(f"REFUSE: bash rc={p.returncode} stderr={err[:200]!r}")
        sys.exit(1)
    return p.stdout


def exec_block(text: str) -> list[str]:
    lines = text.split("\n")
    starts = [i for i, ln in enumerate(lines) if ln.startswith(EXEC_OPEN)]
    ends = [i for i in range(starts[0], len(lines)) if lines[i].endswith(EXEC_CLOSE)]
    if len(starts) != 1 or not ends:
        print(f"REFUSE: exec block not found (open x{len(starts)}, close x{len(ends)})")
        sys.exit(1)
    return lines[starts[0] : ends[0] + 1]


def inner_text(bash: str, block: list[str], env_extra: dict) -> str:
    """Expand the exec string with a real outer shell (docker exec -> printf)."""
    body = ["printf '%s\\n' \""] + block[1:-1] + ['"']
    return run_bash(bash, STUBS + "\n".join(body) + "\n", env_extra)


def env_prefix(runner: str) -> list[str]:
    """The runner's `VAR=... bash harness` assignment lines, read verbatim."""
    lines = runner.split("\n")
    idx = [i for i, ln in enumerate(lines) if ln == LAUNCH_LINE]
    if len(idx) != 1:
        print(f"REFUSE: launch line found {len(idx)}x")
        sys.exit(1)
    i = idx[0] - 1
    out = []
    while lines[i].endswith(" \\"):
        out.insert(0, lines[i])
        i -= 1
    if not out[0].startswith("ARC_IMAGE="):
        print(f"REFUSE: env prefix does not start at ARC_IMAGE= ({out[0][:40]!r})")
        sys.exit(1)
    return out


def check(name: str, ok: bool, detail: str) -> bool:
    print(f"PROOF {name} {'OK' if ok else 'FAIL'} {detail}")
    return ok


def main() -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--rig", required=True, help="the pulled rig serve_arc_b70.sh")
    ap.add_argument("--harness", default=str(here / "serve_arc_b70_abl.sh"))
    ap.add_argument("--bash", default=shutil.which("bash") or "")
    args = ap.parse_args()
    bash = args.bash.replace("\\", "/")
    if "system32" in bash.lower() or not Path(bash).is_file():
        alt = "C:/Program Files/Git/bin/bash.exe"
        if not Path(alt).is_file():
            print(f"REFUSE: no MSYS bash (resolved {bash!r} is the WSL shim or absent)")
            return 1
        bash = alt

    rb = Path(args.rig).read_bytes()
    if hashlib.md5(rb).hexdigest() != HARNESS_MD5:
        print("REFUSE: the rig harness bytes are not the r386 build")
        return 1
    rig = rb.decode("utf-8")
    new = Path(args.harness).read_bytes().decode("utf-8")
    if "\r" in new:
        print("REFUSE: CR byte in the derived harness")
        return 1

    ok = True

    # ---- D: the delta is exactly the two passthrough hunks -----------------
    diff = list(difflib.unified_diff(rig.split("\n"), new.split("\n"), lineterm="", n=0))
    added = [ln for ln in diff if ln.startswith("+") and not ln.startswith("+++")]
    removed = [ln for ln in diff if ln.startswith("-") and not ln.startswith("---")]
    hunks = [ln for ln in diff if ln.startswith("@@")]
    ok &= check(
        "D_delta",
        len(added) == 8 and not removed and len(hunks) == 2,
        f"added={len(added)} removed={len(removed)} hunks={len(hunks)}",
    )

    # ---- A: the compilation-flag override on the harness's own logic ------
    lines = new.split("\n")
    g0 = lines.index(GRAPH_LINE)
    g1 = lines.index(FP8_LINE)
    region = "\n".join(lines[g0:g1])
    resolve = region + "\n" + 'printf \'%s\\n%s\\n\' "$GRAPH_ENV" "$COMPILATION_FLAG"\n'
    graph_on = "export VLLM_XPU_ENABLE_XPU_GRAPH=1;"
    for tag, env, want_graph, want_flag in (
        ("A1_graph1", {"ARC_GRAPH": "1"}, graph_on, "FULL_DECODE_ONLY"),
        ("A2_graph0", {"ARC_GRAPH": "0"}, "", ""),
        ("A3_eager", {"ARC_GRAPH": "0", "ARC_ABL_COMPILATION_FLAG": EAGER_FLAG}, "", EAGER_FLAG),
        (
            "A4_override_wins",
            {"ARC_GRAPH": "1", "ARC_ABL_COMPILATION_FLAG": EAGER_FLAG},
            graph_on,
            EAGER_FLAG,
        ),
    ):
        out = run_bash(bash, "set +e +u +o pipefail\nARC_FAMILY=qwen38\n" + resolve, env)
        got = out.split("\n")
        good = len(got) >= 2 and got[0] == want_graph and want_flag in got[1]
        if want_flag == "":
            good = good and got[1] == ""
        ok &= check(tag, good, f"graph={got[0][:44]!r} flag={got[1][:70]!r}")

    # ---- B: the exec string, expanded by a real outer shell ----------------
    orig = inner_text(bash, exec_block(rig), {})
    for tag, env, want in (
        ("B1_unset", {}, ""),
        ("B2_w8a16off", {"ARC_ABL_ENV": MODES["w8a16off"][0]}, "export VLLM_ARC_FP8_W8A16_DISABLE=1;"),
        ("B3_hygoff", {"ARC_ABL_ENV": HYGOFF_VALUE}, f"export {HYGOFF_VALUE};"),
    ):
        got = inner_text(bash, exec_block(new), env)
        glines = got.split("\n")
        at = [i for i, ln in enumerate(glines) if ln == PASSTHRU_COMMENT[:-1]]
        if len(at) == 1:
            i = at[0]
            third = glines[i + 2]
            rest_eq = "\n".join(glines[:i] + glines[i + 3 :]) == orig
            good = third == want and rest_eq
        else:
            third, rest_eq, good = "<passthrough comment not found>", False, False
        ok &= check(tag, good, f"inserted_line={third[:60]!r} rest==rig:{rest_eq}")

    # ---- C: every runner's own env-prefix lines -> the ablation env --------
    child = (
        "printf '%s|%s|%s|%s|%s\\n' \"${ARC_ABL_ENV-<unset>}\" "
        '"${ARC_ABL_COMPILATION_FLAG-<unset>}" "$ARC_GRAPH" "$ARC_SPEC" '
        '"${ARC_ATTN_FA2-<unset>}"\n'
    )
    for name, (abl_env, fa2, graph) in MODES.items():
        rpath = here / f"r417_fork_abl_{name}.sh"
        runner = rpath.read_bytes().decode("utf-8")
        pre = "\n".join(env_prefix(runner))
        script = pre + '\n"$BASH" @@CHILD@@\n'
        out = run_bash(bash, script, {}, child=child).strip()
        want_flag = EAGER_FLAG if name == "eager" else "<unset>"
        want = "|".join((abl_env or "<unset>", want_flag, graph, "0", fa2 or "<unset>"))
        ok &= check(f"C_{name}", out == want, f"env={out[:110]!r}")

    print(f"R417_ABL_DRYRUN_{'OK' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
