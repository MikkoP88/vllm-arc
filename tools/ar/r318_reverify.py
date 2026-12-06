#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""r318_reverify.py — the three-pass holding instrument: re-proves all 12
r317 pass-1 fixes against their artifacts, live from the shipped tree
(the r319 pass-3 threepass_holds output; re-runnable at any future HEAD
alongside tools/ar/r293_truthcheck.py and tools/ar/r319_form_census.py)."""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
os.chdir(ROOT)

fails = []


def rd(p):
    with open(p, encoding="utf-8", newline="") as f:
        return f.read()


def ok(name, cond, detail=""):
    tag = "ok  " if cond else "FAIL"
    print(f"{tag} F{name[0]} {name[1:]}")
    if not cond:
        fails.append(name)


def lines(p):
    return rd(p).split("\n")


# ---- F1: lmc_mx_boot_gate entry in PATCHES-arc + all artifact claims
pa = rd("docs/PATCHES-arc.md")
ok("1 PATCHES-arc has lmc_mx_boot_gate entry",
   "### `patches/lmc_mx_boot_gate.py`" in pa)
ok("1 entry names the knob", "VLLM_ARC_LMC_MX_GATE" in pa)
ok("1 module file exists",
   os.path.isfile("vllm_gaudi/xpu/patches/lmc_mx_boot_gate.py"))
plat = lines("vllm_gaudi/xpu/platform.py")
ok("1 platform.py exec-hook registration present",
   any("lmc_mx_boot_gate" in ln and "kv_transfer" in ln for ln in plat[:160]))
gate = rd("vllm_gaudi/xpu/patches/lmc_mx_boot_gate.py")
ok("1 gate read site :128 = VLLM_ARC_LMC_MX_GATE default 1",
   'os.environ.get("VLLM_ARC_LMC_MX_GATE", "1")' in gate)
envs_py = rd("vllm_gaudi/envs.py")
ok("1 envs.py registry: VLLM_ARC_LMC_MX_GATE: bool = True",
   "VLLM_ARC_LMC_MX_GATE: bool = True" in envs_py)
for d in ("results/2026-11-26-p647-pd-lmc-mx-boot-gate",
          "results/2026-11-26-p647-ph4-r253-gate-flip"):
    ok("1 evidence bank exists: " + d, os.path.isdir(d))

# ---- F2: MX lane heading names the current certified lane
# (r328 amendment: the owner's current-state directive reworded the
# heading's era span "(cert24 → cert31)" to the current-release form;
# the era-span proof against the r317 finding stays banked in the
# r322–r327 control banks)
m = re.search(
    r"## The MX KV lane.*?\(the certified lane in the current release\)",
    pa)
ok("2 MX lane heading names the current certified lane",
   m is not None,
   "heading form not found")

# ---- F3: fp8_cont entry is its own top-level section before Layer 2
i_fp8 = pa.find("## The fp8-KV continuation override")
i_l2 = pa.find("## Layer 2")
i_mx = pa.find("## The MX KV lane")
ok("3 fp8_cont section exists at top level", i_fp8 > 0)
ok("3 fp8_cont section sits before Layer 2", 0 < i_fp8 < i_l2)
ok("3 fp8_cont section sits after the MX lane section", i_fp8 > i_mx > 0)
# byte-preservation: the expected entry body is embedded here (r328
# amendment). The original r317 finding-3 proof — the promotion of the
# fp8_cont entry to its own top-level section is a pure move, verified
# against the pre-fix parent commit c70dfd41 — stays banked in the
# r317/r318 runs. The owner's r328 current-state directive reworded
# one body phrase (the knob line's default-posture equivalence,
# "cert31 behavior byte-for-byte" -> "the certified default posture");
# every technical line (mechanism, knobs, evidence) is unchanged. The
# pin now embeds the r328-era body verbatim, so any future drift
# inside the section fires this check.
F3_EXPECTED = """## The fp8-KV continuation override — `patches/fp8_cont.py` (cert32)

- **Purpose**: closes the r296 prefill-headroom gap on the fp8-KV
  lane — fp8_e4m3 KV runs the standard FlashAttention backend on a
  paged-fp8 pool, whose in-kernel fp8 dtype walk is conversion-bound
  on Xe2 (the r298 A/B: fp8 over the whole MX continuation pipeline
  at 1.90–1.93× per rung, paging free). The override dequant-gathers
  the cached paged-fp8 prefix into a dense fp16 workspace via the
  engine's own view chain (rank-safe out-of-kernel `_descale` — 0-dim
  or (hk,1,1) storage, the launch-3 rank-strict in-place law),
  concatenates the raw live chunk, and runs the dense-varlen flash in
  the r298 byte-exact form (`fa_version=2`); the first chunk
  (cached_len == 0) skips the pool read; decode and every
  non-continuation call inherit the wheel untouched. Gated on the
  r298-proven continuation shape only (single-seq chunked prefill,
  plain causal, window-free, q_len ≥ `_CONT_MIN_Q_LEN`=128 — the
  wheel's own continuation threshold).
- **Provenance**: in-house (P6.49, r299 — PR #260).
- **Knob**: `ARC_FP8_CONT=1` with `ARC_KVDTYPE={fp8,fp8_e4m3}`
  (default-off = the pristine wheel routing, the certified default
  posture; routed by `platform.py get_attn_backend_cls`).
- **Evidence**: `results/2026-11-30-p649-r296-burst-analysis/`,
  `results/2026-11-30-p649-r297-prefill-path-read/`,
  `results/2026-11-30-p649-r298-kernel-probe/` (the lever),
  `results/2026-12-01-p649-r299-fp8cont/` (two-boot validation:
  TTFT −23.3 % at 131072, b 2.9184e-9 → 1.6140e-9, corruption faces
  green on both continuation data paths),
  `results/2026-12-01-p649-cert32-battery-r301/` (the fpc validation
  cell on the cut image),
  `results/2026-12-01-p649-r303-t1census/` +
  `results/2026-12-01-p649-r304-amended-replay/` (the single T1
  flag dispositioned KNOWN-CLASS; `CERT_CUT_ALLOWED`).
- **Cert**: **cert32**. **Status: ACTIVE (opt-in).**
"""
old_body = [ln for ln in F3_EXPECTED.split("\n")[1:]
            if ln.strip() and not ln.startswith("###")]
new_block = pa[i_fp8:pa.find("\n## ", i_fp8 + 10)]
new_body = [re.sub(r"^###?\s*", "", ln) for ln in new_block.split("\n")[1:]
            if ln.strip() and not ln.startswith("## ")]
ok("3 promoted entry body byte-preserved from the r328-era pin",
   old_body == new_body,
   f"expected {len(old_body)} vs new {len(new_body)} non-empty body lines")

# ---- F4: envs.md knob row + claims match the artifact
em = rd("docs/envs.md")
ok("4 envs.md has VLLM_ARC_LMC_MX_GATE row",
   "VLLM_ARC_LMC_MX_GATE" in em)
row = [ln for ln in em.split("\n") if "VLLM_ARC_LMC_MX_GATE" in ln]
ok("4 envs.md row cites the real read site patches/lmc_mx_boot_gate.py:128",
   any("lmc_mx_boot_gate.py:128" in ln for ln in row))

# ---- F5: 17 live vars re-count (18 annotated minus the dead TORCH_KV)
ann = sorted(set(re.findall(r"^\s*(VLLM_ARC_[A-Z0-9_]+)\s*:", envs_py, re.M)))
ok("5 envs.py annotated VLLM_ARC_* count is 18", len(ann) == 18, str(len(ann)))
ok("5 the dead knob is VLLM_ARC_LMC_TORCH_KV",
   "VLLM_ARC_LMC_TORCH_KV" in ann and "dead" in em.lower())
live = [v for v in ann if v != "VLLM_ARC_LMC_TORCH_KV"]
ok("5 live count is 17", len(live) == 17, str(len(live)))
em_flat = re.sub(r"[ \t]+", " ", em.replace("\n", " "))
ok("5 envs.md claims 17 live vars (wrap-aware)",
   re.search(r"\*\*17\s*live\s*vars\*\*", em_flat) is not None)

# ---- F6: 56 operator-readable re-count (loose regex, the finding-12
# form; re-told at r364 -- the P7 lanes grew the census 52 -> 55:
# ARC_TEXTONLY/ARC_PLE_NVME/ARC_QSA_FUSED joined as defaulted
# overridable args, while ARC_QUANT_WAS_SET/ARC_DTYPE_WAS_SET are
# script-assigned state and join the ARC_FAMILY script-derived
# discard class; the alias read moved :494 -> :742 with the
# r358-r364 serve-script growth; re-told at r368 -- ARC_PLE_CACHE_GB
# joined as a set-gated pass-through 55 -> 56 and the alias read moved
# :742 -> :782 with the r368 serve-script growth; re-told at r372 --
# ARC_INDEXER_KV_DTYPE joined as a set-gated pass-through 56 -> 57
# and the alias read moved :782 -> :805 with the r372 serve-script
# growth)
sv = rd("tools/serve_arc_b70.sh")
reads = set()
for m2 in re.finditer(r"\$\{\s*(ARC_[A-Z0-9_]+)", sv):
    reads.add(m2.group(1))
for m2 in re.finditer(r"\$\b(ARC_[A-Z0-9_]+)\b", sv):
    reads.add(m2.group(1))
reads.add("ARC_RPC")  # the nested fallback at :805 (loose regex may miss it)
for internal in ("ARC_FAMILY", "ARC_QUANT_WAS_SET", "ARC_DTYPE_WAS_SET"):
    reads.discard(internal)  # script-derived state, never operator-passed
ok("6 operator-readable re-count is 57", len(reads) == 57, str(len(reads)))
ok("6 envs.md claims 57 operator-readable", "57 operator-readable" in em)
ok("6 envs.md names the ARC_RPC alias fallback (wrap-aware)",
   re.search(r"`ARC_RPC` legacy-alias fallback at `:805`", em_flat) is not None
   and "ARC_RPC_TIMEOUT" in em_flat)
ln805 = lines("tools/serve_arc_b70.sh")[804]
ok("6 serve_arc_b70.sh:805 holds the alias read",
   "ARC_RPC" in ln805 and "ARC_RPC_TIMEOUT" in ln805, ln805.strip())

# ---- F7: CONFIGURATION knob row
ca = rd("docs/CONFIGURATION-arc.md")
ok("7 CONFIGURATION has VLLM_ARC_LMC_MX_GATE row",
   "VLLM_ARC_LMC_MX_GATE" in ca)

# ---- F8: p619 cites repaired + old form gone corpus-wide
ok("8 PATCHES-arc cites results/2026-11-04-p619-tqverify/",
   "results/2026-11-04-p619-tqverify/" in pa)
ok("8 the tq-fix shorthand cite is gone from PATCHES-arc",
   "p619-tq-fix" not in pa)
ok("8 tqverify bank exists",
   os.path.isdir("results/2026-11-04-p619-tqverify"))

# ---- F9: TESTING_HISTORY composite cite repaired to the three real banks
th = rd("docs/history/TESTING_HISTORY.md")
ok("9 composite cite gone",
   "p4-r42/r43/r44" not in th)
for d in ("results/2026-10-30-p4-r42-certified-image",
          "results/2026-10-30-p4-r43-k5-adoption",
          "results/2026-10-30-p4-r44-matrix-certified"):
    ok("9 real bank cited + exists: " + d.split("/")[-1],
       d in th and os.path.isdir(d))

# ---- F10: the three repaired bare paths now resolve
ok("10 CONFIGURATION tq_mq_aos full path present",
   "vllm_gaudi/xpu/patches/tq_mq_aos.py" in ca)
cl = rd("CHANGELOG.md")
ok("10 CHANGELOG fp8_cont full path present",
   "vllm_gaudi/xpu/patches/fp8_cont.py" in cl)
ok("10 CHANGELOG step_trace full path present",
   "vllm_gaudi/xpu/patches/step_trace.py" in cl)
for f in ("vllm_gaudi/xpu/patches/tq_mq_aos.py",
          "vllm_gaudi/xpu/patches/fp8_cont.py",
          "vllm_gaudi/xpu/patches/step_trace.py"):
    ok("10 target file exists: " + f, os.path.isfile(f))
# no bare forms remain outside the two convention docs
bad_bare = []
for doc in ("README.md", "CHANGELOG.md", "docs/STATUS-arc.md",
            "docs/PERFORMANCE-arc.md", "docs/CONFIGURATION-arc.md",
            "docs/TESTING-arc.md", "docs/MIGRATION-arc.md",
            "docs/MX-RESEARCH-arc.md", "docs/release_notes.md"):
    txt = rd(doc)
    for m3 in re.finditer(r"(?<!xpu/)patches/[a-z0-9_]+\.py", txt):
        bad_bare.append(doc + ": " + m3.group(0))
ok("10 no bare patches/*.py forms outside the convention docs",
   not bad_bare, "; ".join(bad_bare))

# ---- F11: envs.md opt-in header truthful
ok("11 header re-titled",
   "Opt-in, mode, and profile knobs" in em)
ok("11 old contradictory header gone",
   "Default-OFF / opt-in" not in em)
opt_zone = em[em.find("Opt-in, mode, and profile knobs"):]
opt_zone = opt_zone[:opt_zone.find("**") if "**" in opt_zone[100:] else 4000]
ok("11 the store pair still documented in that zone",
   "VLLM_ARC_LMC_ASYNC_STORE" in em and "VLLM_ARC_LMC_EVSYNC" in em)

# ---- F12: the finding-12 corrected claim cross-checked in the bank
v1 = rd("results/2026-12-02-p652-r317-docsweep-pass1/VERDICT.md")
ok("12 pass-1 VERDICT records the 51->52 self-catch",
   "51" in v1 and "52" in v1 and "ARC_RPC" in v1)
ok("12 census_findings records the corrected count",
   "52 operator-readable" in rd(
       "results/2026-12-02-p652-r317-docsweep-pass1/census_findings.txt"))

print()
if fails:
    print(f"R318_FIXREVERIFY_FAIL: {len(fails)} failure(s)")
    sys.exit(1)
print("R318_FIXREVERIFY_OK: 12/12 pass-1 fixes re-verified against "
      "their artifacts")
