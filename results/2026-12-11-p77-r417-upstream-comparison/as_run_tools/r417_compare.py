"""r417_compare.py -- derive the r417 same-day comparison tables from the
banked instrument logs (OWNER DIRECTIVE 2026-12-11: the fork-vs-upstream
values comparison + strategic diagnostic). Stdlib only; every number is
re-derived from the logs at run time, none hand-copied into prose.

THE CHUNK-RATE LAW (why this tool exists): arc_pybench.py counts streamed
SSE chunks (`ntok += 1` per chunk carrying text). Under speculative decoding
one chunk carries MORE THAN ONE TOKEN, so its tpot_ms / agg_tps /
per_req_tps fields are per-STEP rates on a speculated engine and per-token
rates on a plain one -- the two are not comparable across cells. What IS
comparable, byte-for-byte, is the wall clock: every request asks for
MAXTOK=100 tokens with ignore_eos, so

    tokens      = 100 * ok_requests
    e2e tok/s   = tokens / wall            (end to end, prefill included)
    solo decode = 100 / (wall - ttft_s)    (c1 rows only; TTFT removed)

and bench_run7n.py reports true completion-token counts from the API usage
block (solo200 n=200 / agg4x256), which is the token-true anchor. The
instrument's own printed fields are emitted in a separate table, labelled.

Usage:
  python tools/ar/r417_compare.py --base U0 U0=<dir> F3=<dir> [F0=<dir> ...]

Each <dir> holds pybench.log and run7n.log as pulled from the leg dir.
"""

import argparse
import re
import sys
from pathlib import Path

MAXTOK = 100  # tools/arc_pybench.py: max_tokens per request, ignore_eos
CELL_ORDER = (
    "k1k-c1",
    "k1k-c4",
    "k1k-c8",
    "k1k-c16",
    "k8k-c1",
    "k8k-c4",
    "k8k-c16",
    "k32k-c1",
    "k32k-c4",
)
CELL_RE = re.compile(
    r"^CELL (\S+) ttft_ms=([\d.]+) prefill_tps=([\d.]+) tpot_ms=([\d.]+) "
    r"agg_tps=([\d.]+) per_req_tps=([\d.]+) ok=(\d+)/(\d+) wall=([\d.]+)"
)
AGG_RE = re.compile(
    r"^agg4x256#(\d+) wall=([\d.]+)s aggregate=([\d.]+) tok/s ok_streams=(\d+)/(\d+)"
)
SOLO_RE = re.compile(r"^solo200 n=(\d+) dt=([\d.]+)s tps=([\d.]+)")


def read_lines(path: Path) -> list[str]:
    if not path.is_file():
        return []
    return path.read_bytes().decode("utf-8", "replace").splitlines()


def parse_pybench(path: Path) -> dict[str, dict]:
    cells: dict[str, dict] = {}
    for ln in read_lines(path):
        m = CELL_RE.match(ln)
        if not m:
            continue
        name = m.group(1)
        ok_n, ok_d = int(m.group(7)), int(m.group(8))
        ttft_ms, wall = float(m.group(2)), float(m.group(9))
        conc = int(name.split("-c")[1])
        toks = MAXTOK * ok_n
        row = {
            "ttft_ms": ttft_ms,
            "prefill_tps": float(m.group(3)),
            "tpot_ms": float(m.group(4)),
            "agg_tps": float(m.group(5)),
            "per_req_tps": float(m.group(6)),
            "ok": f"{ok_n}/{ok_d}",
            "wall": wall,
            "e2e": toks / wall if wall else 0.0,
            "conc": conc,
        }
        if conc == 1 and wall > ttft_ms / 1000.0:
            row["solo_decode"] = MAXTOK / (wall - ttft_ms / 1000.0)
        cells[name] = row
    return cells


def parse_run7n(path: Path) -> dict:
    agg, solo = [], []
    for ln in read_lines(path):
        m = AGG_RE.match(ln)
        if m:
            agg.append(float(m.group(3)))
            continue
        m = SOLO_RE.match(ln)
        if m:
            solo.append(float(m.group(3)))
    out = {"agg": sorted(agg), "solo": sorted(solo)}
    out["agg_mean"] = sum(agg) / len(agg) if agg else 0.0
    out["solo_mean"] = sum(solo) / len(solo) if solo else 0.0
    return out


def ratio(a: float, b: float) -> str:
    if not a or not b:
        return "-"
    return f"{a / b:.2f}x"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="the label ratios are against")
    ap.add_argument("cells", nargs="+", help="LABEL=<dir with pybench.log + run7n.log>")
    args = ap.parse_args()

    labels: list[str] = []
    pyb: dict[str, dict] = {}
    r7n: dict[str, dict] = {}
    for spec in args.cells:
        label, _, d = spec.partition("=")
        if not label or not d:
            print(f"REFUSE: cell spec {spec!r} (want LABEL=<dir>)")
            return 1
        p = Path(d)
        labels.append(label)
        pyb[label] = parse_pybench(p / "pybench.log")
        r7n[label] = parse_run7n(p / "run7n.log")
    if args.base not in labels:
        print(f"REFUSE: --base {args.base} is not among the cells")
        return 1
    missing = [
        f"{label}:{name}"
        for label in labels
        for name in CELL_ORDER
        if name not in pyb[label]
    ]
    if missing:
        print("REFUSE: cells absent from the logs: " + " ".join(missing))
        return 1

    print("## Token-true rates (bench_run7n.py, completion_tokens from usage)")
    print()
    print("| cell | solo tok/s (mean of 2) | vs base | agg4x256 tok/s (mean of 2) | vs base |")
    print("|---|---|---|---|---|")
    for label in labels:
        s, a = r7n[label]["solo_mean"], r7n[label]["agg_mean"]
        print(
            f"| {label} | {s:.2f} | {ratio(s, r7n[args.base]['solo_mean'])} | "
            f"{a:.2f} | {ratio(a, r7n[args.base]['agg_mean'])} |"
        )

    print()
    print("## Wall-derived pybench cells (tokens = 100 x ok; e2e = tokens / wall)")
    print()
    print("| cell | " + " | ".join(f"{lb} TTFT ms" for lb in labels) + " | "
          + " | ".join(f"{lb} e2e tok/s" for lb in labels) + " |")
    print("|---|" + "---|" * (2 * len(labels)))
    for name in CELL_ORDER:
        ttft = " | ".join(f"{pyb[lb][name]['ttft_ms']:.1f}" for lb in labels)
        e2e = " | ".join(f"{pyb[lb][name]['e2e']:.1f}" for lb in labels)
        print(f"| {name} | {ttft} | {e2e} |")

    print()
    print("## Solo decode, TTFT removed (100 / (wall - ttft); c1 rows)")
    print()
    print("| cell | " + " | ".join(labels) + " |")
    print("|---|" + "---|" * len(labels))
    for name in ("k1k-c1", "k8k-c1", "k32k-c1"):
        vals = " | ".join(
            f"{pyb[lb][name].get('solo_decode', 0.0):.1f}" for lb in labels
        )
        print(f"| {name} | {vals} |")

    print()
    print("## Instrument fields as printed (chunk-rate law: under speculation")
    print("   tpot/agg/per_req are per STEP, not per token)")
    print()
    for label in labels:
        print(f"### {label}")
        print()
        print("| cell | prefill_tps | tpot_ms | agg_tps | per_req_tps | ok | wall s |")
        print("|---|---|---|---|---|---|---|")
        for name in CELL_ORDER:
            r = pyb[label][name]
            print(
                f"| {name} | {r['prefill_tps']:.1f} | {r['tpot_ms']:.2f} | "
                f"{r['agg_tps']:.2f} | {r['per_req_tps']:.2f} | {r['ok']} | "
                f"{r['wall']:.2f} |"
            )
        print()
    print("R417_COMPARE_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
