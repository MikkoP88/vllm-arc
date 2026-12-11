"""lineage_census.py -- (1) textual lineage of the fork's qwen4 package against
the radiance donor's models/qwen4_exp/xpu and upstream main's
vllm/models/qwen4_exp/xpu; (2) per-fork-file anchor census of the whole XPU
plugin against upstream vLLM at v0.30.0 / v0.35.0 / main.  Scratch research
tool for the r417 strategic analysis (read-only).  Line-similarity is difflib
ratio on text with blank/comment-only lines dropped -- a kinship indicator,
not a semantic diff.

Usage: python lineage_census.py <fork_xpu_dir> <radiance_xpu_dir> <upstream_clone>
"""

import difflib
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

REFS = ["v0.30.0", "v0.35.0", "main"]
UP = ""
KIND = (
    ("lmcache", ("lmcache",)),
    ("engine", ("vllm.v1.worker", "vllm.v1.core", "vllm.v1.engine", "vllm.v1.attention", "vllm.v1.sample", "vllm.v1.spec_decode", "vllm.v1.kv_cache_interface")),
    ("model", ("vllm.model_executor.models", "vllm.models", "vllm.transformers_utils")),
    ("layers", ("vllm.model_executor.layers", "vllm.model_executor.kernels", "vllm.model_executor.utils")),
    ("platform", ("vllm.platforms", "vllm.config", "vllm.envs")),
    ("ops", ("vllm._xpu_ops", "vllm_xpu_kernels", "vllm.triton_utils")),
)


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", UP, *args], capture_output=True, text=True, encoding="utf-8", errors="replace").stdout


def tree(ref: str) -> set[str]:
    return set(git("ls-tree", "-r", "--name-only", ref, "--", "vllm").split("\n")) - {""}


def path_of(files: set[str], mod: str) -> str | None:
    p = mod.replace(".", "/")
    if p + ".py" in files:
        return p + ".py"
    if p + "/__init__.py" in files:
        return p + "/__init__.py"
    return None


def body(text: str) -> list[str]:
    return [ln.strip() for ln in text.split("\n") if ln.strip() and not ln.strip().startswith("#")]


def ratio(a: str, b: str) -> float:
    x, y = body(a), body(b)
    if not x or not y:
        return 0.0
    return difflib.SequenceMatcher(None, x, y, autojunk=False).ratio()


def main() -> int:
    global UP
    fork, rad, UP = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    files = {r: tree(r) for r in REFS}
    blobs: dict[tuple[str, str], str] = {}

    def text(ref: str, path: str) -> str:
        k = (ref, path)
        if k not in blobs:
            blobs[k] = git("show", f"{ref}:{path}")
        return blobs[k]

    # ---------------- (1) lineage of the qwen4 package -----------------------
    print("## Lineage: fork qwen4 file  ~  radiance donor  ~  upstream main xpu port")
    print("(difflib ratio on code lines; blank/comment lines dropped; '-' = no counterpart file)")
    up_files = sorted(p for p in files["main"] if p.startswith("vllm/models/qwen4_exp/xpu/") and p.endswith(".py"))
    print(f"upstream main vllm/models/qwen4_exp/xpu: {len(up_files)} files")
    fork_files = sorted(p for p in fork.glob("qwen4/**/*.py"))
    print()
    print("| fork file | fork lines | radiance lines | ratio | upstream-main counterpart | upstream lines | ratio |")
    print("|---|---|---|---|---|---|---|")
    for f in fork_files:
        rel = f.relative_to(fork / "qwen4").as_posix()
        ft = f.read_text(encoding="utf-8", errors="replace")
        rp = rad / rel
        rt = rp.read_text(encoding="utf-8", errors="replace") if rp.is_file() else None
        cands = [p for p in up_files if p.endswith("/" + rel.replace("ops/", "ops/"))]
        best, br, bl = "-", 0.0, 0
        for p in cands or up_files:
            t = text("main", p)
            r = ratio(ft, t)
            if r > br:
                best, br, bl = p.replace("vllm/models/qwen4_exp/xpu/", "xpu/"), r, t.count("\n")
        print(f"| {rel} | {ft.count(chr(10))} | {rt.count(chr(10)) if rt is not None else '-'} | "
              f"{ratio(ft, rt) if rt else 0.0:.2f} | {best} | {bl or '-'} | {br:.2f} |")
    print()

    # ---------------- (2) per-file anchor census ----------------------------
    FROM_RE = re.compile(r"^\s*from\s+(vllm[\w\.]*)\s+import\s+(\(([^)]*)\)|[^\n\\(]+)", re.M)
    IMP_RE = re.compile(r"^\s*(?:import|from)\s+(vllm[\w\.]*)", re.M)
    STR_RE = re.compile(r"[\"'](vllm(?:\.\w+)+)[\"']")

    def resolve(fl: set[str], mod: str) -> str | None:
        parts = mod.split(".")
        for i in range(len(parts), 0, -1):
            if path_of(fl, ".".join(parts[:i])):
                return ".".join(parts[:i])
        return None

    # module-level drift facts
    mod_facts: dict[str, dict] = {}

    def facts(mod: str) -> dict:
        if mod not in mod_facts:
            p0 = path_of(files["v0.30.0"], mod)
            t0 = text("v0.30.0", p0)
            num = git("diff", "--numstat", "v0.30.0", "v0.35.0", "--", p0).split("\t")
            chg = (int(num[0]) + int(num[1])) if len(num) >= 2 and num[0].isdigit() else None
            mod_facts[mod] = {
                "p0": p0, "t0": t0, "len0": t0.count("\n"), "chg": chg,
                "present": {r: path_of(files[r], mod) for r in REFS},
            }
        return mod_facts[mod]

    rows = []
    for f in sorted(fork.rglob("*.py")):
        rel = f.relative_to(fork).as_posix()
        src = f.read_text(encoding="utf-8", errors="replace")
        mods: dict[str, set] = defaultdict(set)
        for m in FROM_RE.finditer(src):
            for n in (m.group(3) or m.group(2)).replace("\\\n", "\n").split(","):
                n = n.strip().split(" as ")[0].strip()
                if n and n != "(":
                    mods[m.group(1)].add(n)
        for m in IMP_RE.finditer(src):
            mods.setdefault(m.group(1), set())
        for m in STR_RE.finditer(src):
            mods.setdefault(m.group(1), set())
        anchors = {}
        for mod, names in mods.items():
            r = resolve(files["v0.30.0"], mod)
            if r:
                anchors.setdefault(r, set()).update(names)
        kinds, hard35, hardmain, lost_names, base_names = set(), [], [], 0, 0
        exp_len = exp_chg = 0
        for mod, names in anchors.items():
            fa = facts(mod)
            for k, pfx in KIND:
                if mod.startswith(pfx):
                    kinds.add(k)
            if not any(mod.startswith(p) for _, ps in KIND for p in ps):
                kinds.add("core-other" if mod.startswith("vllm.") else "ext")
            exp_len += fa["len0"]
            if fa["chg"] is not None and fa["present"]["v0.35.0"]:
                exp_chg += fa["chg"]
            if not fa["present"]["v0.35.0"]:
                hard35.append(mod)
            if not fa["present"]["main"]:
                hardmain.append(mod)
            bn = {n for n in names if re.search(r"(^|\W)" + re.escape(n) + r"\W", fa["t0"])}
            base_names += len(bn)
            if fa["present"]["v0.35.0"]:
                t = text("v0.35.0", fa["present"]["v0.35.0"])
                lost_names += sum(1 for n in bn if not re.search(r"(^|\W)" + re.escape(n) + r"\W", t))
            else:
                lost_names += len(bn)
        rows.append({
            "file": rel, "lines": src.count("\n"), "anchors": len(anchors), "kinds": sorted(kinds),
            "hard35": hard35, "hardmain": hardmain, "names": base_names, "names_lost35": lost_names,
            "exp_len": exp_len, "exp_chg": exp_chg,
            "anchor_lines0": sum(facts(m)["len0"] for m in anchors),
            "anchor_chg": sum((facts(m)["chg"] or 0) for m in anchors if facts(m)["present"]["v0.35.0"]),
        })

    tot = sum(r["lines"] for r in rows)
    print(f"## Per-file anchor census -- {len(rows)} fork plugin files, {tot} python lines")
    print()
    print("| fork file | lines | binds to | anchor mods | hard-lost @v0.35.0 | names lost @v0.35.0 | anchor churn 0.30->0.35 |")
    print("|---|---|---|---|---|---|---|")
    for r in sorted(rows, key=lambda x: -x["lines"]):
        chg = f"{100.0 * r['anchor_chg'] / max(r['anchor_lines0'], 1):.0f}% of {r['anchor_lines0']}" if r["anchor_lines0"] else "-"
        nm = f"{r['names_lost35']}/{r['names']}" if r["names"] else "-"
        print(f"| {r['file']} | {r['lines']} | {', '.join(r['kinds'])} | {r['anchors']} | "
              f"{'; '.join(x.replace('vllm.', '') for x in r['hard35']) or '-'} | {nm} | {chg} |")
    print()
    # area roll-up
    areas = defaultdict(lambda: defaultdict(int))
    for r in rows:
        top = r["file"].split("/")
        area = "/".join(top[:2]) if top[0] == "patches" and len(top) > 2 else top[0]
        a = areas[area]
        a["files"] += 1
        a["lines"] += r["lines"]
        a["anchors"] += r["anchors"]
        a["hard35"] += len(r["hard35"])
        a["names"] += r["names"]
        a["names_lost"] += r["names_lost35"]
        a["alen"] += r["anchor_lines0"]
        a["achg"] += r["anchor_chg"]
    print("## Area roll-up")
    print()
    print("| area | files | fork lines | anchor refs | hard-lost refs @v0.35.0 | names lost | anchor churn 0.30->0.35 |")
    print("|---|---|---|---|---|---|---|")
    for area in ("patches", "patches/mx_kv", "patches/lmcint", "qwen4", "esimd_fa"):
        a = areas.get(area)
        if not a:
            continue
        chg = f"{100.0 * a['achg'] / max(a['alen'], 1):.0f}% of {a['alen']}" if a["alen"] else "-"
        print(f"| {area} | {a['files']} | {a['lines']} | {a['anchors']} | {a['hard35']} | "
              f"{a['names_lost']}/{a['names']} | {chg} |")
    a = areas["platform.py"] if "platform.py" in areas else None
    print()
    print("## Files with NO vllm anchor at all (engine-agnostic by import graph)")
    for r in rows:
        if r["anchors"] == 0:
            print(f"  {r['file']} ({r['lines']} lines)")
    print("LINEAGE_CENSUS_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
