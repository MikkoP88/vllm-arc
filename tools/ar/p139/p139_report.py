#!/usr/bin/env python3
"""p139_report.py -- P6.37B/P6.39/P6.47 report generator v3 (local, post-pull).

Reads the r240 bank (solo ctx sweeps + temperature sweeps + KV-dtype cells)
AND the r240b bank (concurrency sweeps {1,2,3,4,8} per context, TurboQuant
conc cells, gemma KV-dtype cells, MX KV conc cells) plus the r240c
gemma-128K annex bank and
regenerates the full docs/reports/ tree in the world-class format (per the
millstoneai inference-benchmark layout):

  per-config reports: identity card, executive summary + key findings,
    use-case guidance (thresholds + capacity verdicts), system throughput
    (peak points + tokens/hour), per-user speed with UX bands, TTFT with
    UX bands, capacity analysis (per use case + KV pool), technical
    analysis (queue decomposition, prefill, ITL extremes, scaling
    efficiency), temperature analysis, copyable configuration, charts
  KV-cache dtype report: qwen + gemma + TurboQuant, pools, capacity
    cliffs, conc sweeps, refusal boundaries, gemma 128K annex
  methodology report: harness definitions, metric formulas, UX bands,
    use-case thresholds, honest-limits statement
  index README: cross-config tables incl. concurrency, tokens/hour and
    use-case capacity matrix + overlay charts

Derived metrics (client-side, concurrency aware):
  per-user tok/s = max_tokens / (total_s - ttft_s)   per request
                   (numerator law: rate-accounting-spec-sse-chunks)
  aggregate tok/s = conc * max_tokens / wall_s       (wall includes
                    the staggered start + slowest user tail)
  solo decode tok/s = max_tokens / (total_s - ttft_s) (r138 faces)
  prefill tok/s = ctx / ttft_s                       (queue ~0 at c=1)
  added wait(n) = ttft_mean(n) - ttft_mean(1)        (derived queue+
                  prefill-share under the barrier burst)
  scaling eff(n) = agg(n) / (n * agg(1))

Usage: p139_report.py <bank_solo(r240)> <bank_conc(r240b)> <docs_out>
       [bank_annex(r240c)] [more banks...] [date]
       (docs_out is ALWAYS argv[3] -- the parser: out, rest =
       sys.argv[3], sys.argv[4:]; every later argv entry that is an
       existing dir joins the bank list in order, a non-dir entry is
       the date. Placing a bank at argv[3] writes the reports INTO
       that bank -- the p139-report-argv-order memory law; the r308b
       fix: this usage line previously said <banks...> <docs_out>
       [date], which disagrees with the parser and misleads every
       flag-off invocation that trusts it.)
       (bank_annex optional: the gemma-128K annex bank; the r240 banks
       re-ran the P6.37/P6.39 battery on cert28 -- same cell names, same
       protocols, plus the three MX KV cells kvm4/kvm8/kvmk)
      P139_R287=1 form (the cert31 era): argv[1] = the r287 completion
       bank (solo gold + warm), argv[2] = the r240 solo bank, then the
       conc banks in precedence order -- the r288 (gemma) + r290 (qwen)
       conc-completion banks BEFORE r241/r240b/r240c so cell_owner hands
       them their cells (see the r288/r290 conc-era block below).
      P139_CERT32=1 (with P139_R287=1): the cert32 addendum on the qwen
       kv report -- the fp8-KV continuation-override section + the
       Engine-row provenance clause (the r305 content, generator-owned
       since r308). Flag-off: byte-identical to the cert31-era regen;
       flag-on: byte-identical to the shipped docs/reports tree.
"""
import glob
import json
import math
import os
import re
import sys
import contextlib

# ---------------------------------------------------------------- r287 era
# The completion-bank era (owner directive 2026-11-29): P139_R287=1
# declares argv[1] to be the r287 completion bank -- the cert31
# re-measurement: solo GOLD (cold) + WARM twins at every rung, per-boot
# env census, and the gkv/x-cell ladders that first serve on cert31
# (post-r278). Under the flag: the bank's solo faces are current-era
# (they own the solo/temp tables and the kv rows), the x-cell annexes
# merge from it, and the MX_KV_QWEN solo block (an r240-era posture law
# about the r138 bank's LMC-forced faces) does not apply to it. Without
# the flag the generator keeps its historical behavior exactly (the
# law-10 oracle stays reproducible).
R287 = os.environ.get("P139_R287", "") == "1"
# The certified image the banks ran on (header tables + the copyable
# invocation). Era law: the DEFAULT tracks the flag -- flag-on means
# the completion bank (cert31) is argv[1], so the docs speak cert31
# (the main-currency law: latest certified release); flag-off keeps
# the historical cert28 literal byte-exact so the law-10 flag-off
# oracle regen matches the pre-change output. P139_IMAGE overrides
# either (a bank from a different cert).
IMAGE = os.environ.get(
    "P139_IMAGE",
    "vllm-arc:v0.30.0-b70-cert31" if R287
    else "vllm-arc:v0.30.0-b70-cert28")
IMG_SHORT = IMAGE.replace("vllm-arc:", "")
IMG_TAG = IMAGE.rsplit("-", 1)[-1]   # cert31 flag-on / cert28 flag-off

# ------------------------------------------------------------- cert32 era
# The cert32 addendum (the fp8-KV continuation override,
# ARC_FP8_CONT=1): the r305 docs sweep hand-edited the qwen kv report
# (the Engine-row provenance clause + the override section); r308
# ports those bytes into the generator so regen owns them (the
# generated-report drift law: hand edits are regen-clobber bytes).
# P139_CERT32=1 (with P139_R287=1 -- the addendum cites cert31 capture
# provenance and rides the completion-era report) emits them; without
# the flag the output stays byte-identical to the cert31-era regen
# (the law-10 oracle); with it, byte-identical to the shipped tree.
CERT32 = os.environ.get("P139_CERT32", "") == "1"

# ----------------------------------------------------- current-state era
# P139_CURRENT=1 (with P139_R287=1): the eleven data pages speak the
# CURRENT certified release (the owner's current-state directive --
# the r328/r331/r332 corpus law extended to the reports corpus, the
# last main-doc surface that still led with cert31 as the image of
# record): identity rows + the copyable invocation name the current
# certified image with capture provenance explicit (the r318 index
# form -- every default-posture ladder unchanged on the current
# release), the era-suffix constructions reword, and the
# fix-attribution/heading era tokens drop (the r331 forms). Flag-off:
# byte-identical to the CERT32-era regen (the law-10 oracle).
CURRENT = os.environ.get("P139_CURRENT", "") == "1"
CUR_IMAGE = os.environ.get(
    "P139_CUR_IMAGE", "vllm-arc:v0.30.0-b70-cert32")
CUR_SHORT = CUR_IMAGE.replace("vllm-arc:", "")
# identity-row image (current-first when CURRENT; capture literal else)
IDENT_IMG = CUR_SHORT if CURRENT else IMG_SHORT
# copyable-invocation image (reproduction target)
INV_IMG = CUR_IMAGE if CURRENT else IMAGE
IDENT_PROV = (" — the certified release; every default-posture face "
              "unchanged on it (capture provenance below)"
              if CURRENT else "")

# ------------------------------------------------------- r288/r290 conc era
# The conc-completion era (the reports-completion law's second half):
# the conc grids re-measured on cert31 by the r288 battery (gemma
# half) + the r290 battery (qwen half). Detection is DATA-DRIVEN from
# the banks in argv, never a flag: a `-r288-`/`-r290-` bank placed
# BEFORE the legacy conc banks in argv OWNS its cells (cell_owner
# scans argv order), so every era note resolves per cell from the
# owning bank. With the historical bank set (r241/r240b/r240c owners)
# every note below renders the pre-change text byte-exact -- both
# law-10 oracles hold (flag-off AND the r287-era regen vs the shipped
# docs tree). The conc-completion law's split: r288 = the 9 gemma
# cells, r290 = the 13 qwen cells; the gm8x 8-bit 128K control is
# deliberately NOT re-measured (its r240c refusal is the capacity
# boundary fact itself), so its rows stay cert28-era by design.
CONC31_RE = re.compile(r"-r(288|290)-")


def conc31_banks(banks):
    """The r288/r290 conc-completion banks present in argv (era
    detection + provenance text). argv[1:] only -- banks[0] is the
    solo completion bank under P139_R287."""
    return [b for b in banks[1:]
            if b.ok and CONC31_RE.search(os.path.basename(b.path or ""))]


def bank_ref(b):
    """The `results/.../` reference string for a bank dir as passed."""
    return "{}/".format((b.path or "").replace(os.sep, "/").rstrip("/"))


def era31(banks, cell):
    """True when the cell's conc faces are owned by an r288/r290 bank
    (the cert31 conc re-measurement)."""
    b0 = cell_owner(banks, cell)
    return bool(b0 and CONC31_RE.search(os.path.basename(b0.path or "")))


def lanes31(banks, lanes):
    """True when EVERY lane cell of a section is era31."""
    return all(era31(banks, cell) for _lab, cell in lanes)


def era_tag(banks, cell):
    """The owning bank's r-tag (r288/r290) for an era31 cell, else
    None (the battery name for era prose, always from the owning
    bank itself)."""
    b0 = cell_owner(banks, cell)
    m = (CONC31_RE.search(os.path.basename(b0.path or ""))
         if b0 else None)
    return "r" + m.group(1) if m else None

QCTX = [1024, 8192, 32768, 65536, 131072]
GCTX = [1024, 8192, 32768]
GCTX128 = [1024, 8192, 32768, 131072]
# canonical axis rungs: every context-x chart labels every rung up to its
# highest measured x -- a rung nothing measured (64K on the gemma boots)
# renders as a labelled empty slot, never an axis that jumps 32K -> 128K
CTX_LADDER = [1024, 8192, 32768, 65536, 131072]
TEMPS = ["0.0", "0.2", "0.4", "0.6", "0.8", "1.0"]
CONCS = [1, 2, 3, 4, 8]
QCFG = '{"ignore":["*visual*","*linear_attn*","mtp.fc"]}'

QF8 = "ARC_MODEL=/models/qwen3.8-27b-fp8 ARC_SERVED=qwen3.8-27b-fp8 ARC_GRAPH=1 ARC_LMC=1 ARC_FP8=1"
QMX = ("ARC_MODEL=/models/qwen3.8-27b ARC_SERVED=qwen3.8-27b "
       "ARC_QUANTCFG=" + QCFG + " ARC_GMU=0.85 ARC_GRAPH=1 ARC_LMC=1 ARC_FP8=0")
GM = ("ARC_MODEL=/models/gemma4-31b ARC_SERVED=gemma4-31b ARC_GMU=0.8 "
      "ARC_GRAPH=1 ARC_SPEC=0 ARC_LMC=0 ARC_RPC_TIMEOUT=1200 ARC_MAXLEN=40960 "
      "ARC_FP8=0 ARC_TEMPLATE=<repo>/assets/chat_template_gemma4.jinja "
      "ARC_RPARSER= ARC_TPARSER=")
GM128 = ("ARC_MODEL=/models/gemma4-31b ARC_SERVED=gemma4-31b ARC_GMU=0.8 "
         "ARC_GRAPH=1 ARC_SPEC=0 ARC_LMC=0 ARC_RPC_TIMEOUT=1200 ARC_MAXLEN=131072 "
         "ARC_FP8=0 ARC_TEMPLATE=<repo>/assets/chat_template_gemma4.jinja "
         "ARC_RPARSER= ARC_TPARSER=")
GM64 = ("ARC_MODEL=/models/gemma4-31b ARC_SERVED=gemma4-31b ARC_GMU=0.8 "
        "ARC_GRAPH=1 ARC_SPEC=0 ARC_LMC=0 ARC_RPC_TIMEOUT=1200 ARC_MAXLEN=65536 "
        "ARC_FP8=0 ARC_TEMPLATE=<repo>/assets/chat_template_gemma4.jinja "
        "ARC_RPARSER= ARC_TPARSER=")

# cell -> report identity. env = the exact words the gate passed (parity
# with tools/ar/r240_reports_cert28.sh / r240b_conc_cert28.sh /
# r240c_gemma128k_cert28.sh; the banked posture.txt
# echo is the runtime evidence for each). kvdt = --kv-cache-dtype.
CONFIGS = [
    dict(cell="qf3", slug="qwen3.8-27b-fp8-k3", model="Qwen3.8-27B", org="Qwen (Alibaba)",
         quant="FP8 (fp8 checkpoint, compressed-tensors)", plan="qwen3", mtp="MTP k3",
         env=QF8 + " ARC_SPEC=3", kvdt="fp8_e4m3", ctxs=QCTX, temps=True,
         blurb="the certified incumbent posture"),
    dict(cell="qf0", slug="qwen3.8-27b-fp8-k0", model="Qwen3.8-27B", org="Qwen (Alibaba)",
         quant="FP8 (fp8 checkpoint, compressed-tensors)", plan="qwen0", mtp="no MTP",
         env=QF8 + " ARC_SPEC=0", kvdt="fp8_e4m3", ctxs=QCTX, temps=False,
         blurb="the MTP-off ablation of the incumbent"),
    dict(cell="q83", slug="qwen3.8-27b-mxfp8-k3", model="Qwen3.8-27B", org="Qwen (Alibaba)",
         quant="MXFP8 (online, bf16 base checkpoint)", plan="qwen3", mtp="MTP k3",
         env=QMX + " ARC_QUANT=mxfp8 ARC_SPEC=3", kvdt="fp8_e4m3", ctxs=QCTX, temps=True,
         blurb="the online-MXFP8 lane"),
    dict(cell="q80", slug="qwen3.8-27b-mxfp8-k0", model="Qwen3.8-27B", org="Qwen (Alibaba)",
         quant="MXFP8 (online, bf16 base checkpoint)", plan="qwen0", mtp="no MTP",
         env=QMX + " ARC_QUANT=mxfp8 ARC_SPEC=0", kvdt="fp8_e4m3", ctxs=QCTX, temps=False,
         blurb="the MTP-off ablation of the MXFP8 lane"),
    dict(cell="q43", slug="qwen3.8-27b-mxfp4-k3", model="Qwen3.8-27B", org="Qwen (Alibaba)",
         quant="MXFP4 W4A16 (online, bf16 base checkpoint)", plan="qwen3", mtp="MTP k3",
         env=QMX + " ARC_QUANT=mxfp4 ARC_MXFP4_MODE=w4a16 ARC_SPEC=3", kvdt="fp8_e4m3",
         ctxs=QCTX, temps=True,
         blurb="the decode champion posture (P6.35-V winner)"),
    dict(cell="q40", slug="qwen3.8-27b-mxfp4-k0", model="Qwen3.8-27B", org="Qwen (Alibaba)",
         quant="MXFP4 W4A16 (online, bf16 base checkpoint)", plan="qwen0", mtp="no MTP",
         env=QMX + " ARC_QUANT=mxfp4 ARC_MXFP4_MODE=w4a16 ARC_SPEC=0", kvdt="fp8_e4m3",
         ctxs=QCTX, temps=False,
         blurb="the MTP-off ablation of the MXFP4 lane"),
    dict(cell="gf8", slug="gemma-4-31b-fp8", model="Gemma-4-31B", org="Google",
         quant="FP8 (online, bf16 base checkpoint)", plan="gemma", mtp="no MTP",
         env=GM + " ARC_QUANT=fp8", kvdt="fp8_e4m3", ctxs=GCTX, temps=False,
         blurb="the gemma online-FP8 capability lane",
         annex=dict(cell="gf8x64", ctxs=[65536],
                    env=GM64 + " ARC_QUANT=fp8",
                    blurb="the 64K closure boot — one 64K session fits "
                          "the fp8-class pool, so the ladder's 64K rung "
                          "is a measurement; 128K is the 8-bit refusal "
                          "class only 4-bit weight budgets clear")),
    dict(cell="gm8", slug="gemma-4-31b-mxfp8", model="Gemma-4-31B", org="Google",
         quant="MXFP8 (online, bf16 base checkpoint)", plan="gemma", mtp="no MTP",
         env=GM + " ARC_QUANT=mxfp8", kvdt="fp8_e4m3", ctxs=GCTX, temps=False,
         blurb="the gemma MXFP8 lane",
         control=dict(cell="gm8x", ctxs=GCTX128,
                      env=GM128 + " ARC_QUANT=mxfp8",
                      blurb="the 128K-maxlen control (8-bit weights: the KV "
                            "headroom question)"),
         annex=dict(cell="gm8x64", ctxs=[65536],
                    env=GM64 + " ARC_QUANT=mxfp8",
                    blurb="the 64K closure boot — 8-bit weights serve "
                          "the 64K rung; the 128K posture is the refusal "
                          "the control below banks")),
    dict(cell="gm4", slug="gemma-4-31b-mxfp4", model="Gemma-4-31B", org="Google",
         quant="MXFP4 W4A16 (online, bf16 base checkpoint)", plan="gemma", mtp="no MTP",
         env=GM + " ARC_QUANT=mxfp4 ARC_MXFP4_MODE=w4a16", kvdt="fp8_e4m3", ctxs=GCTX,
         temps=False, blurb="the gemma MXFP4 lane",
         annex=dict(cell="gm4x", ctxs=GCTX128,
                    env=GM128 + " ARC_QUANT=mxfp4 ARC_MXFP4_MODE=w4a16",
                    control="gm8x",
                    blurb="MXFP4 weight savings buy the KV headroom for "
                          "max_model_len 131072")),
]

# r139 TurboQuant cells: QF8 posture + spec k3 + the TQ kv dtype.
TQ_PRESETS = [
    dict(cell="tq_k8v4", dtype="turboquant_k8v4", poolx="1.98x",
         note="4-bit K/V, 8-level scales - the balanced preset"),
    dict(cell="tq_4bit", dtype="turboquant_4bit_nc", poolx="2.86x",
         note="cleanest identity record of the family"),
    dict(cell="tq_k3v4", dtype="turboquant_k3v4_nc", poolx="3.22x",
         note="k3 scales + 4-bit V"),
    dict(cell="tq_3bit", dtype="turboquant_3bit_nc", poolx="3.68x",
         note="max capacity, 3-bit precision floor"),
]

# r138 KV-dtype cells (qwen); kve5m2/kvauto are refusal banks.
# The three MX rows (r240): the P6.47 lane, certified native since cert27
# (ARC_KVDTYPE=mxfp4/mxfp8/mxk8v4 + ARC_MXKV_NATIVE=1; LMC auto-off).
KVDTS_Q = [("fp8_e4m3", "qf3", "the certified incumbent"),
           ("auto", "kvauto131",
            "fp16 KV (2 bytes/elem); refuses at max_model_len 262144 "
            "(8.73 > 6.78 GiB), measured at 131072"),
           ("fp8", "kvfp8", ""),
           ("fp8_e5m2", "kve5m2",
            "refuses to boot - FA2 has no e5m2 KV path on Xe2"),
           ("mxfp4", "kvm4",
            "MX KV: e2m1 data + E8M0 group scales; native decode, LMC off; "
            "r240b death at c32768_n4 was posture-confounded (the gate "
            "script forced ARC_LMC=1 over the lane -- LMCache storing in "
            "the death window, the r168 e2m1-V class); re-classified "
            "2026-11-25, re-measured LMC-free in r241"),
           ("mxfp8", "kvm8",
            "MX KV: e4m3 data + E8M0 group scales; native decode, LMC off; "
            "the only packed lane to survive the r240b grid (e4m3-V: the "
            "r176 store-tax class, immune to the e2m1-V x LMC kill class)"),
           ("mxk8v4", "kvmk",
            "mixed MX KV: e4m3 K + e2m1 V; native decode, LMC off; "
            "r240b death at c32768_n4 (DEVICE_LOST) was posture-confounded "
            "(ARC_LMC=1 forced -- the r168 e2m1-V class); re-classified "
            "2026-11-25, re-measured LMC-free in r241")]
# cells whose kv rows + chart bars read the r139-style conc bank (n1/n8
# faces + posture pool) instead of the r138 solo-face bank.
KV139_CELLS = {"qf3", "kvm4", "kvm8", "kvmk"}
# r139/r240b gemma KV-dtype cells. STANDING DIRECTIVE 2026-11-24: the MX KV
# lanes cover BOTH models -- the gemma rows ride the r240b gkv_m* cells
# (online-fp8 weights, matching the gkv_auto family, so the gemma KV
# table is weights-constant; ctrl = gf8, the online-fp8 + fp8_e4m3 cell
# that also runs the full gemma conc ladder).
KVDTS_G = [("fp8_e4m3", "gf8",
            "the gemma incumbent: online-fp8 weights + fp8_e4m3 KV "
            "(r240b gf8 cell, full conc ladder)"),
           ("auto", "gkv_auto16",
            "fp16 KV; refuses at max_model_len 40960 (the certified gemma "
            "posture), servable at 16384"),
           ("mxfp4", "gkv_m4",
            "MX KV on gemma: e2m1 data + E8M0 scales; boots + banks the "
            "pool, but every decode face fatals on the hd512 layers "
            "(D=128/256 instantiations only) -- zero served faces (r240b)"),
           ("mxfp8", "gkv_m8",
            "MX KV on gemma: e4m3 data + E8M0 scales; boots + banks the "
            "pool, but every decode face fatals on the hd512 layers "
            "(D=128/256 instantiations only) -- zero served faces (r240b)"),
           ("mxk8v4", "gkv_mk",
            "mixed MX KV on gemma: e4m3 K + e2m1 V; boots + banks the "
            "pool, but every decode face fatals on the hd512 layers "
            "(D=128/256 instantiations only) -- zero served faces (r240b)"),
           ("fp8_e5m2", "gkv_e5m2",
            "refusal probe: the e5m2 law is engine-level (no e5m2 KV "
            "dequant path in esimd FA2 on Xe2, banked on qwen kve5m2)"),
           ]
# gemma cells whose kv rows + charts read the conc bank (n-ladder faces
# + posture pool) -- gf8 runs the full gemma ladder, gkv_* the kvface
# grid. A gkv_m* face that never served renders '-' (the cell dir banks
# the face artifacts + outcome; the D=512 decode refusal killed every
# MX face -- see the gkv note strings).
KV139_G_CELLS = {"gf8", "gkv_auto16", "gkv_m4", "gkv_m8", "gkv_mk"}

# r287 era text (flag-gated: without P139_R287 the historical tuples
# above stay byte-exact, so the flag-off regen matches the pre-change
# output -- the law-10 oracle). With the flag the completion bank is
# argv[1]: its solo ladders are the current-era measurement, the kvm
# notes gain the re-measurement suffix, and the gkv notes replace
# their hd512-refusal history with the cert31 fix (the r278
# windowed-Triton reroute, PR #217).
# r333: under P139_CURRENT the gkv/kvm notes drop the era tokens (the
# r331 forms -- leg ids stay as provenance, the "-era" suffix and the
# "on cert31" fix-attribution go); flag-off keeps the R287-era bytes.
R287_KVM_SUFFIX = ("; the r287 completion ladder re-measures all five "
                   "rungs gold + warm on cert31"
                   if not CURRENT else
                   "; the r287 completion ladder re-measures all five "
                   "rungs gold + warm")
R287_GKV_NOTES = {
    # r315: the gkv_auto16 row's historical note claimed "servable at
    # 16384" — FALSE against the banks (both postures are banked
    # BOOT_FAIL: p637b README + r240b VERDICT, the engine's own
    # capacity check). The note swap renders the banked truth.
    "gkv_auto16":
        "fp16 KV (2 bytes/elem): a banked BOOT refusal at BOTH "
        "postures -- maxlen 40960 (8.23 GiB needed vs 5.63 available) "
        "and the 16384 probe (6.9 GiB vs 5.63; the engine's own check "
        "caps it at 13312 ctx) -- the fp16 2-byte law on the 31B "
        "geometry (cells gkv_auto/gkv_auto16, both BOOT_FAIL)",
    "gkv_m4":
        ("MX KV on gemma: e2m1 data + E8M0 scales; the r240b-era hd512 "
         "decode fatal is FIXED on cert31 (the r278 windowed-Triton "
         "reroute, PR #217) -- the r287 completion ladder re-measures "
         "the full rung set on the certified image"
         if not CURRENT else
         "MX KV on gemma: e2m1 data + E8M0 scales; the hd512 decode "
         "fatal (r240b) is FIXED (the r278 windowed-Triton reroute, "
         "PR #217) -- the r287 completion ladder re-measures "
         "the full rung set on the certified image"),
    "gkv_m8":
        ("MX KV on gemma: e4m3 data + E8M0 scales; the r240b-era hd512 "
         "decode fatal is FIXED on cert31 (the r278 windowed-Triton "
         "reroute) -- the r287 completion ladder measures it at maxlen "
         "65536 (1K-64K); 128K is the maxlen refusal class for this pool"
         if not CURRENT else
         "MX KV on gemma: e4m3 data + E8M0 scales; the hd512 decode "
         "fatal (r240b) is FIXED (the r278 windowed-Triton reroute) "
         "-- the r287 completion ladder measures it at maxlen "
         "65536 (1K-64K); 128K is the maxlen refusal class for this pool"),
    "gkv_mk":
        ("mixed MX KV on gemma: e4m3 K + e2m1 V; the r240b-era hd512 "
         "decode fatal is FIXED on cert31 (the r278 windowed-Triton "
         "reroute) -- the r287 completion ladder re-measures the full "
         "rung set on the certified image"
         if not CURRENT else
         "mixed MX KV on gemma: e4m3 K + e2m1 V; the hd512 decode "
         "fatal (r240b) is FIXED (the r278 windowed-Triton reroute) "
         "-- the r287 completion ladder re-measures the full "
         "rung set on the certified image"),
}


def kvdt_entries(entries):
    """Flag-gated note resolution for the KV tables (see the r287 era
    comment above). Historical tuples pass through untouched under
    flag-off; under the flag the kvm MX notes gain the completion-
    ladder suffix and the gkv MX notes swap to the cert31-fix text."""
    if not R287:
        return entries
    out = []
    for dt, cell, note in entries:
        if cell in R287_GKV_NOTES:
            note = R287_GKV_NOTES[cell]
        elif cell in ("kvm4", "kvm8", "kvmk"):
            note += R287_KVM_SUFFIX
        out.append((dt, cell, note))
    return out

# banked pool facts where the cell has no parsed posture pool (P6.37 G
# close-out analysis, results/2026-11-10-p637-reports/kvauto131 etc.)
POOL_FACTS = {
    "kvauto131": (198735, "P6.37 G: exactly half the fp8 pool (fp16 law)"),
    "kvfp8": (397470, "P6.37 G: ~= fp8_e4m3 (boot-day free-memory variance)"),
    "kvauto": (None, "refusal: needs 8.73 GiB vs 6.78 GiB available"),
    "kve5m2": (None, "refusal: no e5m2 KV dequant path in esimd FA2 on Xe2"),
    "gkv_auto": (None, "refusal expected at maxlen 40960 (needs ~28K-token pool)"),
}

OVERHEAD = 600 + 64   # max_tokens + scheduler slack; matches the r139 gate

# Use-case guidance (the millstone-style deployment mapping). Thresholds
# are the band edges of the UX classification already documented in the
# reports: TTFT <= 10 s is the top of the "slow" band (still acceptable),
# 15 tok/s is the "acceptable" streaming floor; batch document work holds
# the speed bar only (TTFT tolerated).
USE_CASES = [
    dict(key="chat8", name="Interactive chat", ctx=8192,
         ttft_bar=10.0, speed_bar=15.0,
         desc="Conversational assistant sessions: system prompt plus a few "
              "turns fit 8K. Both first-token wait and streaming speed "
              "matter."),
    dict(key="assist32", name="Long-context assistant (RAG)", ctx=32768,
         ttft_bar=10.0, speed_bar=15.0,
         desc="Retrieval-augmented / large-prompt assistants at 32K "
              "context."),
    dict(key="docmax", name="Document processing (batch)", ctx=None,
         ttft_bar=None, speed_bar=15.0,
         desc="Offline summarization / extraction at the largest measured "
              "context. Turnaround matters, not first-token wait: the bar "
              "is streaming speed (and total throughput)."),
]

# ---------------------------------------------------------------- loading


class Bank:
    """One bank dir (r138 / r139 / r140) with existence-aware lookups."""

    def __init__(self, path):
        self.path = path
        self.ok = bool(path) and os.path.isdir(path)

    def file(self, *parts):
        p = os.path.join(self.path, *parts) if self.ok else None
        return p if p and os.path.isfile(p) else None


def load_face(b138, cell, tag):
    p = b138.file(cell, "p138_face_{}.json".format(tag))
    if not p:
        return None
    with open(p, encoding="utf-8") as fh:
        d = json.load(fh)
    if d.get("ttft_s", -1) <= 0 or d.get("total_s", -1) <= 0:
        return None
    dw = d["total_s"] - d["ttft_s"]
    d["decode_tps"] = d["max_tokens"] / dw if dw > 0 else 0.0
    d["prefill_tps"] = d["ctx"] / d["ttft_s"]
    d["tok_per_step"] = (d["max_tokens"] / d["n_stream_chunks"]
                         if d.get("n_stream_chunks") else 0.0)
    d["decode_window_s"] = dw
    return d


def ctx_face(b138, cell, c):
    return load_face(b138, cell, f"{cell}_c{c}_t0.0")


def warm_face(b138, cell, c):
    """The WARM twin of the ctx face (r287 completion law): the
    byte-identical prompt re-sent on the same boot, so TTFT measures
    the prefix-cached path instead of a full prefill. None when the
    bank has no warm twin. The face JSON's own /metrics counter deltas
    (the `cache` block) prove the hit -- `cache_hit` False means the
    twin ran but the counters show no served-from-cache tokens (an
    honest miss, never silently dropped)."""
    d = load_face(b138, cell, f"{cell}_c{c}_t0.0_warm")
    if d is None:
        return None
    cache = d.get("cache") or {}
    hits = 0
    for k in ("prefix_cache_hits", "external_hits"):
        v = cache.get(k)
        if isinstance(v, (int, float)):
            hits += int(v)
    d["cache_hits"] = hits
    d["cache_hit"] = hits > 0
    return d


def temp_face(b138, cell, t):
    return load_face(b138, cell, "{}_s8192_t{}".format(cell, t))


def cell_owner(banks, cell):
    """The bank that owns the cell — exclusive per-cell ownership
    (override-bank semantics: a re-run bank like the r241 LMC-free
    re-measurement owns its cells outright, so its grid never unions
    with the older bank's dead artifacts and the face censuses never
    double-count). Preference: the first bank holding the cell's CONC
    faces (a solo-face-only bank — the r240 leg — never outranks a
    conc bank even though it holds the cell dir); fallback: the first
    bank holding the dir at all (posture/outcome-only cells). None
    when the cell is absent everywhere."""
    fallback = None
    for b in banks:
        if not (b.ok and os.path.isdir(os.path.join(b.path or "", cell))):
            continue
        if glob.glob(os.path.join(b.path, cell, "p139_conc_*.json")):
            return b
        if fallback is None:
            fallback = b
    return fallback


def owner_banks(banks, cell):
    """[owner] when a bank owns the cell, else the legacy bank list."""
    b0 = cell_owner(banks, cell)
    return [b0] if b0 else list(banks)


def kv_bank_prefix(banks, cells):
    """Provenance prefix for the KV-dtype reports' Banks line: names
    every bank the tables' values actually ride and the static footer
    does not already name — under P139_R287 the completion bank
    (banks[0]: the solo gold + warm columns) plus each distinct owner
    of the report's cells (argv-order precedence, the same cell_owner
    the tables read — an r288/r290 era bank when present, else the
    legacy conc bank the @c8 columns ride). The config-parity law: a
    footer that omits a value-owning bank breaks the doc's own
    traceability (the r293 truthcheck is footer-driven by design).
    Flag-off: empty string (the historical footer stands byte-exact,
    the law-10 oracle)."""
    if not R287:
        return ""
    parts, seen, named = [], [], {
        "results/2026-11-24-p647-r240b-conc",
        "results/2026-11-24-p647-r240-reports",
    }

    def add(b, desc):
        ref = bank_ref(b).rstrip("/")
        if ref in named or ref in seen or not ref:
            return
        seen.append(ref)
        parts.append("`{}/` ({})".format(ref, desc))

    if banks and banks[0].ok and banks[0].path:
        add(banks[0], "r287, the completion bank: solo gold + warm "
                      "twins — the solo/warm columns")
    for c in cells:
        b = cell_owner(banks, c)
        if not b:
            continue
        m = CONC31_RE.search(os.path.basename(b.path or ""))
        add(b, "r{}, the conc-completion re-measurement of this "
               "table's @c8 columns".format(m.group(1))
            if m else "the conc cells it owns")
    return "".join(p + ", " for p in parts)


def load_conc(banks, cell, ctx, conc, temp="0.0"):
    """Load one concurrency face JSON from whichever bank has it."""
    suf = "" if temp in ("0.0", 0.0) else "_t{}".format(temp)
    for b in owner_banks(banks, cell):
        p = b.file(cell, f"p139_conc_{cell}_c{ctx}_n{conc}{suf}.json")
        if p:
            return json.load(open(p, encoding="utf-8"))
    return None


def conc_ctxs(banks, cell):
    """Contexts that have at least one concurrency face for the cell —
    the OWNER bank's rungs only (the cell_owner contract: a
    re-measurement bank owns the cell outright, so a legacy bank's
    rungs never union in as slots the owner boot never scheduled)."""
    ob = owner_banks(banks, cell)
    pre = "p139_conc_{}_c".format(cell)
    xs = set()
    for b in ob:
        for p in glob.glob(os.path.join(b.path or "\\\\", cell, pre + "*_n*.json")) \
                if b.ok else []:
            base = os.path.basename(p)
            if not base.startswith(pre):
                continue
            with contextlib.suppress(ValueError):
                xs.add(int(base[len(pre):].split("_")[0]))
    return sorted(xs)


def conc_concs(banks, cell, ctx, temp="0.0"):
    """Concurrency levels measured for (cell, ctx) - t0.0 only —
    the OWNER bank's n-ladder (same cell_owner contract as conc_ctxs;
    a union enumeration would leave unreadable None slots where a
    legacy bank holds an n the owner never scheduled)."""
    ob = owner_banks(banks, cell)
    pre = f"p139_conc_{cell}_c{ctx}_n"
    out = set()
    for b in ob:
        for p in glob.glob(os.path.join(b.path or "\\\\", cell, pre + "*.json")) \
                if b.ok else []:
            base = os.path.basename(p)
            if not base.startswith(pre):
                continue
            rest = base[len(pre):]           # "8.json" | "1_t1.0.json"
            if "_" in rest:               # t-suffixed face: wrong temperature
                continue
            with contextlib.suppress(ValueError):
                out.add(int(rest.split(".")[0]))
    return sorted(out)


def conc_face_count(banks, cell, ctx):
    """All banked conc face JSONs for (cell, ctx) — every temperature
    (the t0.0 grid plus the t1.0 solos). The refusal censuses report
    this count, not the t0.0-only rung count."""
    n = 0
    for b in banks:
        if b.ok:
            n += len(glob.glob(os.path.join(
                b.path or "\\\\", cell,
                "p139_conc_{}_c{}_n*.json".format(cell, ctx))))
    return n


def itl_agg(d):
    """Aggregate per-request ITL percentiles: p50 = median of the
    per-request p50s, p90/p99 = max (worst user) - conservative."""
    rs = [r for r in d.get("requests", [])
          if r.get("itl_ms_p50") is not None and not r.get("error")]
    if not rs:
        return None
    p50s = sorted(r["itl_ms_p50"] for r in rs)
    med = p50s[len(p50s) // 2]
    return dict(p50=med, p90=max(r["itl_ms_p90"] for r in rs),
                p99=max(r["itl_ms_p99"] for r in rs))


def solo_face(banks, cell, c):
    """Normalized solo face at context c: r138 face if banked, else the
    r139/r140 conc-1 face (same cold-prefill measurement). Returns None
    when neither exists. Fields: ttft_s, decode_tps, prefill_tps,
    tok_per_step, itl_ms_{p50,p90,p99}, src ('r138'|'r139').
    MX_KV_QWEN cells are r138-face-BLOCKED (owner-bank law): their
    r240 solo faces ran the LMC-forced posture (the r241 correction
    bank supersedes) — only conc-bank faces may source those lanes.
    Under P139_R287 the block lifts for banks[0]: the completion bank
    IS the lawful LMC-free posture (the r287 kvm cells carry no
    ARC_LMC), so its solo faces are the current-era measurement."""
    f = None if (cell in MX_KV_QWEN and not R287) else ctx_face(banks[0], cell, c)
    if f:
        f["src"] = "r138"
        return f
    for b in banks[1:]:
        d = load_conc(banks[1:], cell, c, 1) if b.ok else None
        if d is not None and _conc_face_ok(d):
            ia = itl_agg(d) or {}
            tps = d["per_user_mean_tps"]
            chunks = [r["n_stream_chunks"] for r in d["requests"]
                      if not r.get("error") and r.get("n_stream_chunks")]
            return dict(
                ctx=c, ttft_s=d["ttft_mean_s"], total_s=d["wall_s"],
                decode_tps=tps, prefill_tps=(c / d["ttft_mean_s"]
                                             if d["ttft_mean_s"] > 0 else 0.0),
                tok_per_step=(d["max_tokens"] * d["n_ok"] / sum(chunks)
                              if chunks else 0.0),
                itl_ms_p50=ia.get("p50", float("nan")),
                itl_ms_p90=ia.get("p90", float("nan")),
                itl_ms_p99=ia.get("p99", float("nan")),
                src="r139")
    return None


def pool_of(banks, cell):
    """KV pool tokens from the cell's banked posture echo, else POOL_FACTS.
    Owner-aware: the owning bank's posture labels the value (the r241
    override bank outranks the confounded r240b/r240 solo banks). Under
    P139_R287 the completion bank (argv[1]) gets ABSOLUTE precedence:
    its fresh cert31 boot postures are the current-era pools, and it
    never wins cell_owner (a solo-face bank loses to any conc bank),
    so it is checked first, explicitly."""
    chain = ([banks[0]] if (R287 and banks and banks[0].ok)
             else []) + owner_banks(banks, cell)
    for b in chain:
        # source label from the supplying bank's dir name
        # (2026-11-24-p647-r240b-conc -> r240b; the
        # legacy p637* banks keep their r138/r139 labels;
        # 2026-11-29-p649-r287-complete -> r287)
        src = os.path.basename(b.path or "")
        for pat in ("-reports", "-conc", "-gemma128k",
                    "-mxkv-lmcfree", "-complete"):
            src = src.replace(pat, "")
        seg = src.split("-")
        seg = seg[3:] if len(seg) > 3 else seg
        if seg and seg[0] in ("p647", "p649"):
            seg = seg[1:]
        src = "-".join(seg) or "banked"
        src = {"p637b": "r139", "p637": "r138"}.get(src, src)
        p = b.file(cell, "posture.txt")
        if p:
            with open(p, encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("kv_pool_tokens="):
                        v = int(line.split("=", 1)[1].strip())
                        if v > 0:
                            return v, "{} posture".format(src)
                    if "POOL_PARSE_FAIL" in line or "BOOT_FAIL" in line:
                        break
        # r287 supplement (completion bank): the battery's posture.txt
        # carries no parsed kv_pool_tokens line -- its serve.log holds
        # the engine's own echo instead ("XPU KV cache size: N tokens",
        # exactly one line per boot); parse it from the banked log so
        # the pool column reads the era's own boot, never a stale one.
        # Flag-gated; flag-off falls through to the historical chain.
        if R287:
            lp = b.file(cell, "serve.log")
            if lp:
                with open(lp, encoding="utf-8") as fh:
                    m = re.search(r"XPU KV cache size: ([\d,]+) tokens",
                                  fh.read())
                if m:
                    return int(m.group(1).replace(",", "")), \
                        "{} serve.log".format(src)
    if cell in POOL_FACTS:
        return POOL_FACTS[cell]
    return None, ""


def outcome(banks, cell):
    for b in banks:
        p = b.file(cell, "outcome.txt")
        if p:
            return open(p, encoding="utf-8").read().strip()
    return "MISSING"


# ------------------------------------------------------------------ UX

def speed_class(v):
    if v is None:
        return "-"
    if v < 15:
        return "slow"
    if v < 25:
        return "acceptable"
    if v < 50:
        return "fast"
    return "**very fast**"


def ttft_class(v):
    if v is None:
        return "-"
    if v < 0.5:
        return "**instant**"
    if v < 2:
        return "responsive"
    if v < 5:
        return "noticeable"
    if v < 10:
        return "slow"
    return "frustrating"


def ttft_fmt(v):
    return "-" if v is None else ("{:.2f}".format(v) if v < 10 else "{:.1f}".format(v))


SPEED_BANDS = [("< 15 tok/s", "Slow - may be slower than reading speed"),
               ("15-25 tok/s", "Acceptable - keeps pace with reading"),
               ("25-50 tok/s", "Fast - exceeds reading speed"),
               (">= 50 tok/s", "Very fast - text appears nearly instantly")]
TTFT_BANDS = [("< 0.5 s", "Feels instant"),
              ("0.5-2 s", "Feels responsive"),
              ("2-5 s", "Noticeable but still acceptable"),
              ("5-10 s", "Feels slow; acceptable at higher context"),
              ("> 10 s", "Can be frustrating; users may retry or abandon")]


# ------------------------------------------------------------------ SVG

PALETTE = ["#2563eb", "#dc2626", "#059669", "#9333ea", "#ea580c",
           "#0891b2", "#65a30d", "#be185d"]
MARKERS = ["circle", "square", "triangle", "diamond"]


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _fmt_tick(v):
    if v >= 1048576 and v % 1048576 == 0:
        return f"{v // 1048576}M"
    if v >= 1024 and v % 1024 == 0:
        return f"{v // 1024}K"
    return str(int(v))


def _fmt_comma(v):
    return "{:,.0f}".format(v)


def _fmt_hourly(tps):
    """Tokens/hour at human precision (3 significant digits)."""
    v = tps * 3600
    for unit, div in (("M", 1e6), ("K", 1e3)):
        if v >= div:
            return "{:.2f} {} tokens/hour".format(v / div, unit)
    return f"{v} tokens/hour"


def _niceTicks(lo, hi, n=5):
    if hi <= lo:
        hi = lo + 1.0
    raw = (hi - lo) / n
    mag = 10 ** int(math.floor(math.log10(raw)))
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            step = m * mag
            break
    t0 = int(lo // step) * step
    ts = []
    t = t0
    while t <= hi + step * 0.01:
        if t >= lo * 0.999:
            ts.append(t)
        t += step
    return ts


def _place_labels(out, cand, MT, PH, PL, PR):
    """Value labels on every point, staggered so close neighbours never
    overlap (greedy left-to-right over an alternating above/below offset
    ladder; zero-overlap offset preferred, least-overlap fallback for
    pathological clusters). cand = (xx, yy, text, colour). PL/PR = the
    plot box's left/right edge: an edge point's label shifts inward so
    its ink stays inside the plot (the right margin belongs to the
    hline tags, the left to the y ticks)."""
    DYES = (-9, 16, -21, 27, -33, 38, -45, 49, -57, 60, -69, 71,
            -81, 82, -93, 94, -105, 105, -117, 117)
    boxes = []
    for xx, yy, text, col in sorted(cand, key=lambda c: (c[0], c[1])):
        w = 6.1 * len(text) + 2
        xx = min(max(xx, PL + w / 2.0 + 2), PR - w / 2.0 - 2)
        scored = []
        for rank, dy in enumerate(DYES):
            x1, y1 = xx - w / 2.0, yy + dy - 10
            x2, y2 = xx + w / 2.0, yy + dy
            if y1 < 32 or y2 > MT + PH + 6:
                continue          # title band, x-tick band, or off-canvas
            ov = 0.0
            for b in boxes:
                ox = min(x2, b[2]) - max(x1, b[0])
                oy = min(y2, b[3]) - max(y1, b[1])
                if ox > 0 and oy > 0:
                    ov += ox * oy
                elif ox > 0 and oy > -4:
                    # near-touch (x-aligned, <4px vertical air): small
                    # penalty so the ladder prefers a slot with real
                    # air when one exists (dense clusters still pack)
                    ov += ox * (4 + oy) * 0.05
            scored.append((ov, rank, dy))
        if not scored:            # extreme edge point: clamp above
            scored = [(0.0, 0, -9)]
        _ov, _rank, dy = min(scored)
        boxes.append((xx - w / 2.0, yy + dy - 10, xx + w / 2.0, yy + dy))
        out.append('<text x="{:.1f}" y="{:.1f}" font-size="10" fill="{}" '
                   'text-anchor="middle" font-weight="600">'
                   '{}</text>'.format(xx, yy + dy, col, text))


def _hline_tags(hlines, ylo, yhi, Y, MT, PH):
    """Right-margin tag baselines for the class-threshold hlines, shared
    by all three plotters. An uncompressed set keeps the line-hugging
    yy + 3 (and its given order, so the chart bytes do not churn); when
    the axis squeezes several band edges into a few pixels (the TTFT
    bands at 0.5-10 s under a 0-300 s axis) the stack spreads order-
    preservingly inside the plot height -- no tag sits on another, and
    the bottom tag stays clear of the x-tick band."""
    vis = [(Y(hv), t) for hv, t in hlines if ylo < hv < yhi]
    gap = 11.5                      # a 9.5pt italic line's worth of air
    by_y = sorted(vis)
    base = [yy + 3 for yy, _ in by_y]
    if all(b2 - b1 >= gap for b1, b2 in zip(base, base[1:])):
        return [(yy, yy + 3, t) for yy, t in vis]
    span = (len(base) - 1) * gap
    centre = (base[0] + base[-1]) / 2
    top = min(max(centre - span / 2, MT + 8), MT + PH - 2 - span)
    return [(by_y[i][0], top + i * gap, by_y[i][1])
            for i in range(len(by_y))]


def band_chart(path, title, top_pts, bot_pts, top_lab, bot_lab,
               xlabel, ylabel, yfmt="{:.1f}", hlines=()):
    """Range-band chart (millstone format): x = context length, the
    band spans the measured envelope -- top edge = the best case
    (single request), bottom edge = the worst measured case (maximum
    tested concurrency). Both edges are solid lines with a value label
    on every point; the band between them is shaded. Any concurrency a
    deployment picks lands inside the band. top_pts/bot_pts =
    [(x, y)|None, ...] sharing the same x domain."""
    series = [(top_lab, top_pts), (bot_lab, bot_pts)]
    _PW = 880 - 84 - 64
    _legw = [16 + 7.2 * min(len(lab), 30) + 20 for lab, _ in series]
    _lrows, _lx = 1, 0
    for w in _legw:
        if _lx + w > _PW:
            _lrows += 1
            _lx = 0
        _lx += w
    W, H, ML, MR, MT, MB = 880, 478 + 22 * _lrows, 84, 64, 52, 64
    PW, PH = W - ML - MR, H - MT - MB
    pts = [p for ps in (top_pts, bot_pts) for p in ps if p[1] is not None]
    if len(pts) < 2:
        return
    xs = sorted({p[0] for p in pts})
    if len(xs) > 1 and all(x in CTX_LADDER for x in xs):
        xs = [c for c in CTX_LADDER if c <= max(xs)]   # canonical rungs
    ys = [p[1] for p in pts]
    n_x = len(xs)
    xi = {v: i for i, v in enumerate(xs)}

    def X(v):
        # linear equal-slot axis: one even slot per measured x, no log
        # compression, no value-proportional bunching; the domain stops
        # at the highest measured context length
        i = xi[v]
        return ML + (PW / 2 if n_x == 1 else i / (n_x - 1) * PW)
    ylo = 0.0
    yhi = max(max(ys), max([h for h, _ in hlines] or [0])) * 1.14
    if yhi <= 0:
        yhi = 1.0

    def Y(v):
        return MT + PH - (v - ylo) / (yhi - ylo) * PH

    band = PALETTE[0]
    edge_t, edge_b = PALETTE[0], PALETTE[3]
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="{}" height="{}" '
           'viewBox="0 0 {} {}" font-family="Segoe UI, Helvetica, Arial, '
           'sans-serif">'.format(W, H, W, H)]
    out.append('<rect width="{}" height="{}" fill="#ffffff"/>'.format(W, H))
    out.append('<text x="{}" y="26" font-size="17" font-weight="600" '
               'fill="#101828">{}</text>'.format(ML, esc(title)))
    for t in _niceTicks(ylo, yhi, 5):
        yy = Y(t)
        if yy < MT - 2 or yy > MT + PH + 2:
            continue
        out.append('<line x1="{}" y1="{:.1f}" x2="{}" y2="{:.1f}" '
                   'stroke="#f0f0f0" stroke-width="1"/>'.format(ML, yy,
                                                                ML + PW, yy))
        out.append('<text x="{}" y="{:.1f}" font-size="11" fill="#667085" '
                   'text-anchor="end">{}</text>'.format(ML - 8, yy + 4,
                                                        yfmt.format(t)))
    for xv in xs:
        xx = X(xv)
        out.append('<line x1="{:.1f}" y1="{}" x2="{:.1f}" y2="{}" '
                   'stroke="#f0f0f0" stroke-width="1"/>'.format(xx, MT, xx,
                                                                MT + PH))
        out.append('<text x="{:.1f}" y="{}" font-size="11" fill="#667085" '
                   'text-anchor="middle">{}</text>'.format(xx, MT + PH + 18,
                                                               _fmt_tick(xv)))
    out.append('<line x1="{}" y1="{}" x2="{}" y2="{}" stroke="#d0d5dd" '
               'stroke-width="1"/>'.format(ML, MT + PH, ML + PW, MT + PH))
    out.append('<line x1="{}" y1="{}" x2="{}" y2="{}" stroke="#d0d5dd" '
               'stroke-width="1"/>'.format(ML, MT, ML, MT + PH))
    for yy, ty, htag in _hline_tags(hlines, ylo, yhi, Y, MT, PH):
        out.append('<line x1="{}" y1="{:.1f}" x2="{}" y2="{:.1f}" '
                   'stroke="#98a2b3" stroke-width="1" stroke-dasharray="5 4"/>'
                   .format(ML, yy, ML + PW, yy))
        out.append('<text x="{}" y="{:.1f}" font-size="9.5" fill="#667085" '
                   'font-style="italic">{}</text>'
                   .format(ML + PW + 4, ty, esc(htag)))
    # the band: polygon top edge l->r then bottom edge r->l over the
    # domain both edges measured. Each edge follows its own measured
    # points (straight across a rung only that edge skipped -- same
    # rule as the lines), so the shading spans the measured envelope
    tg = [(xv, yv) for xv, yv in top_pts if yv is not None]
    bg = [(xv, yv) for xv, yv in bot_pts if yv is not None]
    tmap, bmap = dict(tg), dict(bg)
    both = sorted(set(tmap) & set(bmap))
    if len(both) >= 2:
        lo, hi = both[0], both[-1]
        poly = (["{:.1f},{:.1f}".format(X(x), Y(y)) for x, y in tg
                 if lo <= x <= hi]
                + ["{:.1f},{:.1f}".format(X(x), Y(y)) for x, y in
                   reversed(bg) if lo <= x <= hi])
        out.append('<polygon points="{}" fill="{}" fill-opacity="0.14" '
                   'stroke="none"/>'.format(" ".join(poly), band))
    for pts_, col in ((top_pts, edge_t), (bot_pts, edge_b)):
        runs, cur = [], []        # a None mid-edge (failed face) breaks
        for x, y in pts_:         # it; unmeasured rungs simply connect
            if y is not None:
                cur.append((x, y))
            elif cur:
                runs.append(cur)
                cur = []
        if cur:
            runs.append(cur)
        for run in runs:
            if len(run) < 2:
                continue
            pl = " ".join("{:.1f},{:.1f}".format(X(x), Y(y)) for x, y in run)
            out.append('<polyline points="{}" fill="none" stroke="{}" '
                       'stroke-width="2.4"/>'.format(pl, col))
        for x, y in [p for r in runs for p in r]:
            out.append('<circle cx="{:.1f}" cy="{:.1f}" r="4.2" '
                       'fill="{}"/>'.format(X(x), Y(y), col))
    cand = [(X(x), Y(y), yfmt.format(y), col)
            for pts_, col in ((tg, edge_t), (bg, edge_b)) for x, y in pts_]
    _place_labels(out, cand, MT, PH, ML, ML + PW)
    lx, ly = ML, MT + PH + 58
    for lab, col, kind in ((top_lab, edge_t, "line"),
                           (bot_lab, edge_b, "line")):
        w = 16 + 7.2 * min(len(lab), 30) + 20
        if lx + w > ML + PW:
            lx, ly = ML, ly + 22
        out.append('<line x1="{}" y1="{}" x2="{}" y2="{}" stroke="{}" '
                   'stroke-width="3"/>'.format(int(lx), int(ly),
                                               int(lx + 16), int(ly), col))
        out.append('<text x="{}" y="{}" font-size="11.5" fill="#1d2939">'
                   '{}</text>'.format(int(lx + 20), int(ly + 4),
                                      esc(lab[:30])))
        lx += w
    out.append('<text x="{}" y="{}" font-size="12.5" fill="#475467" '
               'text-anchor="middle">{}</text>'.format(ML + PW // 2,
                                                       MT + PH + 34,
                                                       esc(xlabel)))
    out.append('<text x="16" y="{}" font-size="12.5" fill="#475467" '
               'text-anchor="middle" transform="rotate(-90 16 {})">{}</text>'
               .format(MT + PH // 2, MT + PH // 2, esc(ylabel)))
    out.append("</svg>")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")


def chart(path, title, series, xlabel, ylabel, xcat=None, yfmt="{:.1f}",
          y_from_zero=True, hlines=(), ideal=False, label_all=True,
          ylog=False, xdomain=None):
    """SVG line chart. series = [(label, [(x, y)|None, ...])].
    xcat = category labels -> x = index. xdomain = the full x ladder to
    label even where nothing measured (the honest empty slot -- pass it
    truncated to the chart's own highest measured x). hlines = [(y,
    tag)] dashed class thresholds (right-margin tags). ideal = dashed
    linear reference per series anchored at its first point (throughput
    scaling charts). label_all = value label on every point (default);
    labels are auto-staggered so close neighbours never overlap.
    A line always connects its measured points, straight across any
    labelled empty rung slot (no marker at the unmeasured rung); a
    None inside a series (a banked failed face) breaks the line."""
    # legend rows (bottom, greedy wrap): extend canvas as needed
    _PW = 880 - 84 - 64
    _legw = [16 + 7.2 * min(len(lab), 30) + 20 for lab, _ in series]
    _lrows, _lx = 1, 0
    for w in _legw:
        if _lx + w > _PW:
            _lrows += 1
            _lx = 0
        _lx += w
    W, H, ML, MR, MT, MB = 880, 478 + 22 * _lrows, 84, 64, 52, 64
    PW, PH = W - ML - MR, H - MT - MB
    pts = [p for _, ps in series for p in ps if p[1] is not None]
    if not pts:
        return
    xs = list(xdomain) if xdomain is not None else sorted({p[0] for p in pts})
    # canonical context rungs (see CTX_LADDER): when every x is a rung,
    # label every rung up to the chart's highest measured x. A rung
    # nothing measured keeps its labelled empty slot on the axis, and
    # every line CONNECTS its measured points straight across it (no
    # marker at the unmeasured rung) -- standard uneven-x line plotting
    if xcat is None and len(xs) > 1 and all(x in CTX_LADDER for x in xs):
        xs = [c for c in CTX_LADDER if c <= max(xs)]
    ys = [p[1] for p in pts]
    if xcat is not None:
        xi = None                 # category mode: x values are indices

        def X(v):
            return ML + (v + 0.5) / len(xcat) * PW
    else:
        # linear equal-slot axis: one even slot per measured x, no log
        # compression, no value-proportional bunching; the domain stops
        # at the highest measured context length
        n_x = len(xs)
        xi = {v: i for i, v in enumerate(xs)}

        def X(v):
            i = xi[v]
            return ML + (PW / 2 if n_x == 1 else i / (n_x - 1) * PW)

    # signed floor: min*0.92 RISES above a negative min and cuts those
    # markers below the axis (the below-axis defect); positive minima
    # keep the historic 8% headroom byte-exact
    _ymin = min(ys)
    ylo = (0.0 if y_from_zero else
           (_ymin * 1.08 if _ymin < 0 else _ymin * 0.92))
    yhi = max(max(ys), max([h for h, _ in hlines] or [0])) * 1.14
    if yhi <= 0:
        yhi = 1.0

    def Y(v):
        return MT + PH - (v - ylo) / (yhi - ylo) * PH

    def ylin(v):   # tick positions (linear even on log-y)
        return v

    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="{}" height="{}" '
           'viewBox="0 0 {} {}" font-family="Segoe UI, Helvetica, Arial, '
           'sans-serif">'.format(W, H, W, H)]
    out.append('<rect width="{}" height="{}" fill="#ffffff"/>'.format(W, H))
    out.append('<text x="{}" y="26" font-size="17" font-weight="600" '
               'fill="#101828">{}</text>'.format(ML, esc(title)))
    # y grid + ticks
    for t in _niceTicks(ylo, yhi, 5):
        yy = Y(ylin(t))
        if yy < MT - 2 or yy > MT + PH + 2:
            continue
        out.append('<line x1="{}" y1="{:.1f}" x2="{}" y2="{:.1f}" '
                   'stroke="#f0f0f0" stroke-width="1"/>'.format(ML, yy,
                                                                ML + PW, yy))
        out.append('<text x="{}" y="{:.1f}" font-size="11" fill="#667085" '
                   'text-anchor="end">{}</text>'.format(ML - 8, yy + 4,
                                                        yfmt.format(t)))
    # x ticks
    if xcat is not None:
        for i, lab in enumerate(xcat):
            xx = X(i)
            out.append('<line x1="{:.1f}" y1="{}" x2="{:.1f}" y2="{}" '
                       'stroke="#f0f0f0" stroke-width="1"/>'.format(xx, MT, xx,
                                                                    MT + PH))
            out.append('<text x="{:.1f}" y="{}" font-size="11" fill="#667085" '
                       'text-anchor="middle">{}</text>'.format(xx, MT + PH + 18,
                                                               esc(lab)))
    else:
        for xv in xs:
            xx = X(xv)
            out.append('<line x1="{:.1f}" y1="{}" x2="{:.1f}" y2="{}" '
                       'stroke="#f0f0f0" stroke-width="1"/>'.format(xx, MT, xx,
                                                                    MT + PH))
            out.append('<text x="{:.1f}" y="{}" font-size="11" fill="#667085" '
                       'text-anchor="middle">{}</text>'.format(xx, MT + PH + 18,
                                                               _fmt_tick(xv)))
    out.append('<line x1="{}" y1="{}" x2="{}" y2="{}" stroke="#d0d5dd" '
               'stroke-width="1"/>'.format(ML, MT + PH, ML + PW, MT + PH))
    out.append('<line x1="{}" y1="{}" x2="{}" y2="{}" stroke="#d0d5dd" '
               'stroke-width="1"/>'.format(ML, MT, ML, MT + PH))
    # class threshold hlines (dashed, tagged at the right margin)
    for yy, ty, htag in _hline_tags(hlines, ylo, yhi, Y, MT, PH):
        out.append('<line x1="{}" y1="{:.1f}" x2="{}" y2="{:.1f}" '
                   'stroke="#98a2b3" stroke-width="1" stroke-dasharray="5 4"/>'
                   .format(ML, yy, ML + PW, yy))
        out.append('<text x="{}" y="{:.1f}" font-size="9.5" fill="#667085" '
                   'font-style="italic">{}</text>'
                   .format(ML + PW + 4, ty, esc(htag)))
    # ideal-linear dashed references (anchored per series first point)
    if ideal:
        for si, (_lab, ps) in enumerate(series):
            good = [(xv, yv) for xv, yv in ps if yv is not None]
            if len(good) < 2:
                continue
            (x0v, y0v), (x1v, _) = good[0], good[-1]
            col = PALETTE[si % len(PALETTE)]
            out.append('<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" '
                       'stroke="{}" stroke-width="1.4" stroke-dasharray="3 5" '
                       'opacity="0.5"/>'.format(X(x0v), Y(y0v), X(x1v), Y(y0v * x1v / max(x0v, 1e-9)), col))
    # series
    cand = []                     # (xx, yy, value_text, colour) — placed after
    for si, (lab, ps) in enumerate(series):
        col = PALETTE[si % len(PALETTE)]
        mk = MARKERS[si % len(MARKERS)]
        runs, cur = [], []        # contiguous measured stretches: a None
        for xv, yv in ps:         # mid-series (failed face) breaks the line
            if yv is not None and (xi is None or xv in xi):
                cur.append((xv, yv))
            elif cur:
                runs.append(cur)
                cur = []
        if cur:
            runs.append(cur)
        for run in runs:
            if len(run) < 2:
                continue
            pl = " ".join("{:.1f},{:.1f}".format(X(xv), Y(yv)) for xv, yv in run)
            out.append('<polyline points="{}" fill="none" stroke="{}" '
                       'stroke-width="2.4"/>'.format(pl, col))
        good = [p for run in runs for p in run]
        for pi, (xv, yv) in enumerate(good):
            xx, yy = X(xv), Y(yv)
            if mk == "circle":
                out.append('<circle cx="{:.1f}" cy="{:.1f}" r="4.4" fill="{}"/>'.format(xx, yy, col))
            elif mk == "square":
                out.append('<rect x="{:.1f}" y="{:.1f}" width="9" height="9" '
                           'fill="{}"/>'.format(xx - 4.5, yy - 4.5, col))
            elif mk == "triangle":
                out.append('<polygon points="{:.1f},{:.1f} {:.1f},{:.1f} '
                           '{:.1f},{:.1f}" fill="{}"/>'.format(
                               xx, yy - 5.5, xx - 5.5, yy + 4.5,
                               xx + 5.5, yy + 4.5, col))
            else:
                out.append('<polygon points="{:.1f},{:.1f} {:.1f},{:.1f} '
                           '{:.1f},{:.1f} {:.1f},{:.1f}" fill="{}"/>'.format(
                               xx, yy - 5.5, xx + 5.5, yy, xx, yy + 5.5,
                               xx - 5.5, yy, col))
            if label_all or pi == len(good) - 1:
                cand.append((xx, yy, yfmt.format(yv), col))
    _place_labels(out, cand, MT, PH, ML, ML + PW)
    # legend (bottom, greedy wrap - same packing as the height calc)
    lx, ly = ML, MT + PH + 58
    for si, (lab, _ps) in enumerate(series):
        col = PALETTE[si % len(PALETTE)]
        w = 16 + 7.2 * min(len(lab), 30) + 20
        if lx + w > ML + PW:
            lx, ly = ML, ly + 22
        out.append('<line x1="{}" y1="{}" x2="{}" y2="{}" stroke="{}" '
                   'stroke-width="3"/>'.format(int(lx), int(ly),
                                               int(lx + 16), int(ly), col))
        out.append('<text x="{}" y="{}" font-size="11.5" fill="#1d2939">'
                   '{}</text>'.format(int(lx + 20), int(ly + 4),
                                      esc(lab[:30])))
        lx += w
    out.append('<text x="{}" y="{}" font-size="12.5" fill="#475467" '
               'text-anchor="middle">{}</text>'.format(ML + PW // 2,
                                                       MT + PH + 34,
                                                       esc(xlabel)))
    out.append('<text x="16" y="{}" font-size="12.5" fill="#475467" '
               'text-anchor="middle" transform="rotate(-90 16 {})">{}</text>'
               .format(MT + PH // 2, MT + PH // 2, esc(ylabel)))
    out.append("</svg>")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")


def bars(path, title, groups, slabels, values, ylabel, yfmt="{:.0f}",
         hlines=()):
    """Grouped-bar SVG chart. groups = [group label]; slabels = series
    labels; values[g][s] = value or None. X labels auto-stagger into
    rows when wider than their slot (the pool-chart overlap fix:
    adjacent labels never share a row), the canvas grows to fit, and
    a single-series chart drops the legend (the y-axis caption already
    names the series)."""
    ML, MR, MT, PH = 84, 64, 52, 342
    W = 880
    PW = W - ML - MR
    # x-label ink-width estimate (Segoe UI ~0.55em avg advance at 11.5)
    lab_w = [6.3 * len(g) for g in groups]
    slot = PW / max(len(groups), 1)
    xrows = min(3, max([1] + [int(w // (slot * 0.92)) + 1 for w in lab_w]))
    has_legend = len(slabels) > 1
    MB = 18 + 14 * xrows + (30 if has_legend else 0) + 14
    H = MT + PH + MB
    vals = [v for row in values for v in row if v is not None]
    if not vals:
        return
    yhi = max(max(vals), max([h for h, _ in hlines] or [0])) * 1.16
    ylo = 0.0

    def Y(v):
        return MT + PH - (v - ylo) / (yhi - ylo) * PH

    gw = PW / max(len(groups), 1)
    bw = min(34.0, (gw * 0.72) / max(len(slabels), 1))
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="{}" height="{}" '
           'viewBox="0 0 {} {}" font-family="Segoe UI, Helvetica, Arial, '
           'sans-serif">'.format(W, H, W, H)]
    out.append('<rect width="{}" height="{}" fill="#ffffff"/>'.format(W, H))
    out.append('<text x="{}" y="26" font-size="17" font-weight="600" '
               'fill="#101828">{}</text>'.format(ML, esc(title)))
    for t in _niceTicks(ylo, yhi, 5):
        yy = Y(t)
        out.append('<line x1="{}" y1="{:.1f}" x2="{}" y2="{:.1f}" '
                   'stroke="#f0f0f0" stroke-width="1"/>'.format(ML, yy,
                                                                ML + PW, yy))
        out.append('<text x="{}" y="{:.1f}" font-size="11" fill="#667085" '
                   'text-anchor="end">{}</text>'.format(ML - 8, yy + 4,
                                                        yfmt.format(t)))
    for yy, ty, htag in _hline_tags(hlines, ylo, yhi, Y, MT, PH):
        out.append('<line x1="{}" y1="{:.1f}" x2="{}" y2="{:.1f}" '
                   'stroke="#98a2b3" stroke-width="1" stroke-dasharray="5 4"/>'
                   .format(ML, yy, ML + PW, yy))
        out.append('<text x="{}" y="{:.1f}" font-size="9.5" fill="#667085" '
                   'font-style="italic">{}</text>'
                   .format(ML + PW + 4, ty, esc(htag)))
    for gi, glab in enumerate(groups):
        gx = ML + gi * gw
        for si, v in enumerate(values[gi]):
            if v is None:
                continue
            col = PALETTE[si % len(PALETTE)]
            bx = gx + gw / 2 - bw * len(slabels) / 2 + si * bw
            by = Y(v)
            out.append('<rect x="{:.1f}" y="{:.1f}" width="{:.1f}" height="{:.1f}" '
                       'fill="{}" rx="2"/>'.format(bx + 2, by, bw - 4, MT + PH - by, col))
            out.append('<text x="{:.1f}" y="{:.1f}" font-size="10" fill="{}" '
                       'text-anchor="middle" font-weight="600">'
                       '{}</text>'.format(bx + bw / 2, by - 6, col,
                                          yfmt.format(v)))
        # x labels stagger: adjacent labels never share a row
        row = gi % xrows
        out.append('<text x="{:.1f}" y="{}" font-size="11.5" fill="#475467" '
                   'text-anchor="middle">{}</text>'.format(
                       gx + gw / 2, MT + PH + 18 + 14 * row, esc(glab)))
    if has_legend:
        lx = ML
        leg_y = MT + PH + 14 * xrows + 12
        for si, slab in enumerate(slabels):
            col = PALETTE[si % len(PALETTE)]
            out.append('<rect x="{}" y="{}" width="12" height="12" fill="{}" '
                       'rx="2"/>'.format(int(lx), leg_y, col))
            out.append('<text x="{}" y="{}" font-size="11.5" fill="#1d2939">'
                       '{}</text>'.format(int(lx + 17), leg_y + 10, esc(slab)))
            lx += 30 + 7.2 * len(slab) + 14
    out.append('<text x="{}" y="{}" font-size="12.5" fill="#475467" '
               'text-anchor="middle">{}</text>'.format(ML + PW // 2, H - 12,
                                                       esc(ylabel)))
    out.append("</svg>")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")


# ------------------------------------------------------------ md helpers

def ctxrow(c):
    return f"{c} ({c // 1024}K)"


def _ctx_axis(ctxs):
    # Canonical-ladder expansion for context tables: when every measured
    # context is a rung, the rows cover the whole ladder up to the highest
    # measured one -- an unmeasured rung renders as a "-" row, never a
    # table that jumps 32K to 128K (same law as the chart x-axis).
    xs = sorted(set(ctxs))
    if len(xs) > 1 and all(c in CTX_LADDER for c in xs):
        xs = [c for c in CTX_LADDER if c <= max(xs)]
    return xs


def md_table(header, rows):
    out = ["| " + " | ".join(str(x) for x in header) + " |",
           "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def img(name, caption):
    return ('![{}](charts/{}.svg)\n\n<i>{}</i>'.format(caption, name, caption))


SPEED_HL = [(15, "slow"), (25, "acceptable"), (50, "fast")]
TTFT_HL = [(0.5, "instant"), (2, "responsive"), (5, "noticeable"), (10, "slow")]


def drop_missing_imgs(lines, out):
    """Filter image blocks whose SVG was never produced (missing cells)."""
    keep = []
    for i, ln in enumerate(lines):
        if ln.startswith("![") and "](charts/" in ln:
            fn = ln.split("(charts/", 1)[1].split(")", 1)[0]
            if not os.path.isfile(os.path.join(out, "charts", fn)):
                if i + 1 < len(lines) and lines[i + 1] == "":
                    continue   # drop the image line; its blank line follows
                continue
        keep.append(ln)
    return keep


# ------------------------------------------------------ capacity logic

def _conc_face_ok(d):
    return d is not None and d.get("n_fail", 1) == 0 and d.get("n_ok", 0) > 0


def uc_metrics(cd, uc):
    """Per-concurrency checks for one use case at its context.
    cd = {n: json} (green faces only). Returns (ns, ok_rows) where
    ok_rows[n] = (ttft_ok, speed_ok)."""
    ns = sorted(n for n, d in cd.items() if _conc_face_ok(d))
    ok = {}
    for n in ns:
        d = cd[n]
        t_ok = (uc["ttft_bar"] is None or d["ttft_max_s"] < uc["ttft_bar"])
        s_ok = d["per_user_mean_tps"] >= uc["speed_bar"]
        ok[n] = (t_ok, s_ok)
    return ns, ok


def uc_verdict(cd, uc):
    """Capacity verdict string for one use case."""
    ns, ok = uc_metrics(cd, uc)
    if not ns:
        return None, "not measured at this context"
    hold = [n for n in ns if all(ok[n])]
    if not hold:
        return 0, "thresholds exceeded at concurrency 1 - not recommended"
    cap = max(hold)
    nxt = min((n for n in ns if n > cap), default=None)
    if nxt is None:
        return cap, None            # every measured point holds
    t_ok, s_ok = ok[nxt]
    if s_ok or t_ok:
        # exactly one bar breaks at nxt: linear estimate between cap, nxt
        d0, d1 = cd[cap], cd[nxt]
        if not s_ok:
            v0, v1 = d0["per_user_mean_tps"], d1["per_user_mean_tps"]
            bar = uc["speed_bar"]
        else:
            v0, v1 = d0["ttft_max_s"], d1["ttft_max_s"]
            bar = uc["ttft_bar"]
        if v0 != v1:
            est = cap + (v0 - bar) / (v0 - v1) * (nxt - cap)
            est = max(cap, min(nxt, est))
            whole = int(est)
            return cap, ("~{} concurrent requests (estimated between the "
                         "measured {} and {} points)".format(whole, cap, nxt))
    return cap, ("{} concurrent requests (measured; the next point, "
                 "concurrency {}, exceeds the bars)".format(cap, nxt))


def uc_annotated_row(cd, uc, n, field, bar, below_bad=True):
    """One metric row for the capacity table with threshold annotations."""
    cells = []
    ns, _ok = uc_metrics(cd, uc)
    for nn in ns:
        if nn != n:
            continue
        d = cd[nn]
        v = d["ttft_max_s"] if field == "ttft" else d["per_user_mean_tps"]
        if bar is None:
            cells.append(ttft_fmt(v) if field == "ttft" else "{:.1f}".format(v))
        else:
            bad = (v >= bar) if below_bad else (v < bar)
            mark = " *(threshold exceeded)*" if field == "ttft" and bad else \
                   (" *(below threshold)*" if field != "ttft" and bad else "")
            val = ttft_fmt(v) if field == "ttft" else "{:.1f}".format(v)
            cells.append(val + mark)
    return cells


def requests_stats(faces, tfaces, conc, t1ok):
    """(ok, total) across every banked face of this config. Solo faces
    count only where banked (a green face = one successful request);
    concurrency faces count every launched request."""
    ok = tot = 0
    for f in list(faces.values()) + list(tfaces.values()):
        if f:
            ok += 1
            tot += 1
    for cd in conc.values():
        for d in cd.values():
            if d is not None:
                ok += d.get("n_ok", 0)
                tot += d.get("n_ok", 0) + d.get("n_fail", 0)
    for d in t1ok.values():
        ok += d.get("n_ok", 0)
        tot += d.get("n_ok", 0) + d.get("n_fail", 0)
    return ok, tot


# ------------------------------------------------------- config rendering

def config_block(cfg, date):
    env = cfg["env"]
    # dedupe repeated words (ARC_MXFP4_MODE rides both the lane knob and
    # the env chain) preserving first-occurrence order
    seen, words_l = set(), []
    for w in env.split():
        if w not in seen:
            seen.add(w)
            words_l.append(w)
    env = " ".join(words_l)
    words = dict(w.split("=", 1) for w in env.split())
    spec = words.get("ARC_SPEC", "0")
    gmu = words.get("ARC_GMU", "0.8")
    maxlen = words.get("ARC_MAXLEN", "262144")
    quant = words.get("ARC_QUANT", "")
    is_gemma = "Gemma" in cfg["model"]
    kvdt = cfg.get("kvdt", "fp8_e4m3")
    lmc = words.get("ARC_LMC", "1") == "1"
    spec_flag = ("--speculative-config "
                 "'{{\"method\":\"mtp\",\"num_speculative_tokens\":{},"
                 "\"draft_sample_method\":\"probabilistic\"}}'".format(spec)
                 if spec != "0" else "")
    quant_flag = ("--quantization {}".format(quant)) if quant else ""
    qcfg_flag = ("--quantization-config '{}'".format(QCFG)) if "ARC_QUANTCFG" in words else ""
    kv_flag = ("ARC_KVDTYPE={} ".format(kvdt)) if kvdt != "fp8_e4m3" else ""
    if kvdt != "fp8_e4m3":
        maxlen = words.get("ARC_MAXLEN", maxlen)
    lines = []
    lines.append("### Validated invocation (skin-law corrected)\n")
    lines.append("```bash")
    lines.append(("# image {} ; {} ; TP2 on 2x Arc Pro B70 ; "
                  "reproduce on {} (byte-identical default posture)"
                  .format(IMAGE, date, CUR_IMAGE)) if CURRENT
                 else "# image {} ; {} ; TP2 on 2x Arc Pro B70".format(IMAGE, date))
    lines.append("ARC_IMAGE={} ARC_NAME=arc-b70 \\".format(INV_IMG))
    lines.append(("  {}{} \\".format(kv_flag, env)).replace("  \\ ", " \\")
                 if kv_flag else "  {} \\".format(env))
    lines.append("  bash serve_arc_b70.sh     # tools/serve_arc_b70.sh in this repo")
    lines.append("```")
    lines.append("\nThe wrapper is the audited source of truth (banked posture echo: "
                 "`{}/posture.txt`). What it expands to:\n".format(cfg["cell"]))
    lines.append("```bash")
    lines.append("# 1) container boot layer  [serve_arc_b70.sh:310-328]")
    lines.append("docker run -d --name arc-b70 \\")
    lines.append("  --label arc_skin={} \\".format(
        "<repo>/assets/chat_template_gemma4.jinja" if is_gemma
        else "__qwen_default__"))
    lines.append("  --privileged --network host --ipc host \\")
    lines.append("  --shm-size 16g \\              # close-out F: 64 GB-RAM hosts")
    lines.append("  -v {}:/models/target:ro \\".format(words.get("ARC_MODEL", "/models/<model>")))
    if is_gemma:
        lines.append("  -v <repo>/assets/chat_template_gemma4.jinja:/root/chat_template_gemma4.jinja:ro \\")
    else:
        lines.append("  -v <repo>/assets/chat_template_qwen38_high.jinja:/root/chat_template_qwen38_high.jinja:ro \\")
    lines.append("  -v /root/build/neo_cache:/root/.neo_cache -v /root/build/triton_cache:/root/.triton_cache \\")
    lines.append("  -v /root/build/inductor_cache:/root/.inductor_cache \\")
    lines.append("  -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 -e VLLM_WORKER_MULTIPROC_METHOD=spawn \\")
    lines.append("  --entrypoint /bin/bash {} -c 'sleep infinity'".format(INV_IMG))
    lines.append("")
    lines.append("# 2) engine layer (docker exec)  [serve_arc_b70.sh:472-547]")
    if is_gemma:
        lines.append("# gemma skin law (2026-11-28): the gemma boot carries ONLY the g3")
        lines.append("# template + empty parsers -- never a qwen template or parser (the")
        if CURRENT:
            lines.append("# r264 run rode the qwen skin; superseded -- content verdicts from")
            lines.append("# that posture are void, re-validated under this skin, r280).")
        else:
            lines.append("# r264-era run rode the qwen skin; superseded -- content verdicts from")
            lines.append("# that posture are void, re-validated under this skin on cert31, r280).")
    lines.append("export PYTHONHASHSEED=0 "
                 "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS={} "
                 "ZE_AFFINITY_MASK=0,1".format(words.get("ARC_RPC_TIMEOUT", "300")))
    lines.append("export CCL_ENABLE_SYCL_KERNELS=1 CCL_ZE_IPC_EXCHANGE=pidfd CCL_TOPO_P2P_ACCESS=1")
    lines.append("export CCL_TOPO_FABRIC_VERTEX_CONNECTION_CHECK=0 CCL_SYCL_ALLGATHERV_SMALL_THRESHOLD=131072")
    lines.append("export CCL_SYCL_ALLGATHERV_SCALEOUT_THRESHOLD=1048576 "
                 "CCL_SYCL_ALLGATHERV_TMP_BUF=0 "
                 "CCL_SYCL_ALLREDUCE_TMP_BUF=0")
    lines.append("export ARC_TRACE_FLIP=1 VLLM_XPU_ENABLE_XPU_GRAPH=1   # decode-only XPU graphs")
    if "ARC_FP8" in words and words["ARC_FP8"] == "1":
        lines.append("export CCL_SYCL_ALLREDUCE_FP8=1                    # cert10 AR overlay"
                     if not CURRENT else
                     "export CCL_SYCL_ALLREDUCE_FP8=1"
                     "                    # the quantized-AR layer")
    if "ARC_MXFP4_MODE" in words:
        lines.append("export ARC_MXFP4_MODE=w4a16                        # weights-only MXFP4 lane")
    if lmc:
        lines.append("export LMCACHE_USE_EXPERIMENTAL_API=True LMCACHE_MAX_LOCAL_CPU_SIZE=16 LMCACHE_LOCAL_CPU=True")
        lines.append("export LMCACHE_EVICT_POLICY=lr_u LMCACHE_CHUNK_SIZE=1024 LMCACHE_SAVE_DECODE_CACHE=True")
        lines.append("export LMCACHE_MIN_RETRIEVE_TOKENS=1024 LMCACHE_LOG_LEVEL=INFO LMCACHE_DISABLE_PINNED_MEMORY=1")
        lines.append("export LMCACHE_TRACK_USAGE=false                   # close-out F: 16 GB CPU tier")
    lines.append("exec vllm serve --model /models/target \\")
    lines.append("  --served-model-name {} --tensor-parallel-size 2 \\".format(words.get("ARC_SERVED", "<model>")))
    lines.append("  --gpu-memory-utilization {} --max-model-len {} \\".format(gmu, maxlen))
    lines.append("  --max-num-batched-tokens 8192 --max-num-seqs 64 --block-size 64 \\")
    lines.append("  --dtype float16 {} {} \\".format(quant_flag, qcfg_flag))
    lines.append("  --kv-cache-dtype {} \\".format(kvdt))
    lines.append("  --mamba-ssm-cache-dtype float16 --mamba-cache-mode=align \\")
    lines.append("  --enable-prefix-caching --trust-remote-code \\")
    if is_gemma:
        lines.append("  --chat-template /root/chat_template_gemma4.jinja \\")
    else:
        lines.append("  --reasoning-parser qwen3 --tool-call-parser qwen3_coder --enable-auto-tool-choice \\")
        lines.append("  --chat-template /root/chat_template_qwen38_high.jinja \\   # OpenAI reasoning_effort compat")
    lines.append("  --no-disable-hybrid-kv-cache-manager \\")
    if lmc:
        lines.append("  --kv-transfer-config '{\"kv_connector\":\"LMCacheConnectorV1\","
                     "\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":"
                     "{\"use_native\":true,\"lmcache.extra_config\":{\"mamba_pool_ratio\":2}},"
                     "\"engine_id\":\"arc-p40\"}' \\")
    lines.append("  --compilation-config '{\"mode\":\"none\",\"cudagraph_mode\":\"FULL_DECODE_ONLY\","
                 "\"cudagraph_capture_sizes\":[1..320]}' \\   # 64-size discipline, see wrapper")
    if spec_flag:
        lines.append("  {} \\".format(spec_flag))
    lines.append("  --port 8000")
    lines.append("```")
    return "\n".join(lines)


# --------------------------------------------------------- per-config v3

def _reqlab(n):
    return "1 request" if n == 1 else "{} requests".format(n)


def _conc_ctx_series(conc, ctxs, ns, field):
    """One line per concurrency level, x = context length (the report
    chart convention: every line chart measures context length on x;
    concurrency is the series). A rung the sweep never scheduled has
    no point -- the line connects straight across its empty axis slot.
    A face that ran and failed stays None and breaks the line honestly;
    a per-n skip at a scheduled rung (KV_CAP wall) is always trailing."""
    out = []
    for n in ns:
        pts = []
        for c in ctxs:
            d = conc.get(c, {}).get(n)
            if _conc_face_ok(d):
                pts.append((c, d[field]))
            elif d is not None or c in conc:
                pts.append((c, None))
            # else: rung never scheduled -> no point, connect across
        if any(p[1] is not None for p in pts):
            out.append((_reqlab(n), pts))
    return out


def _ctx_edge(conc, ctxs, field, chooser):
    """One band edge over ctxs. chooser(cd) -> (n, face) picks the face
    for the edge (the single-request face for the best edge, the max
    measured concurrency for the loaded edge). Returns (edge_pts,
    {ctx: n})."""
    pts, ns = [], {}
    for c in ctxs:
        cell_c = conc.get(c)
        if cell_c is None:
            continue          # rung never scheduled: no point, the edge
        cd = {n: d for n, d in cell_c.items() if _conc_face_ok(d)}
        if not cd:
            pts.append((c, None))   # faces ran but all failed: break
            continue
        n, d = chooser(cd)
        pts.append((c, d[field]))
        ns[c] = n
    return pts, ns


def _pick_n1(cd):
    n = 1 if 1 in cd else min(cd)
    return n, cd[n]


def _pick_nmax(cd):
    n = max(cd)
    return n, cd[n]


def _solo_fill_n1(series, faces, sfield):
    """Complete the '1 request' line with the solo face at contexts the
    concurrency sweep skipped (64K on qwen): a single request at
    temperature 0 is the same measurement on either boot -- the
    same-contexts delta tables bound the cross-boot drift near zero.
    Loaded lines connect straight across a rung the sweep skipped."""
    out = []
    for lab, ps in series:
        if lab != _reqlab(1):
            out.append((lab, ps))
            continue
        filled = [((c, faces[c][sfield]) if v is None and faces.get(c)
                   and faces[c].get(sfield) else (c, v)) for c, v in ps]
        have = {c for c, _ in filled}
        # faces.get(c) truthy: missing cells load as None (load_face
        # contract) -- a boot-failed cell must skip, not crash the regen.
        filled += [(c, faces[c][sfield]) for c in sorted(faces)
                   if c not in have and faces.get(c)
                   and faces[c].get(sfield)]
        out.append((lab, sorted(filled)))
    return out


def _solo_fill_edge(pts, faces, sfield):
    """Same completion for a band's single-request edge: fill failed
    slots and add the solo-measured rungs the sweep never scheduled."""
    out = [((c, faces[c][sfield]) if v is None and faces.get(c)
            and faces[c].get(sfield) else (c, v)) for c, v in pts]
    have = {c for c, _ in out}
    # faces.get(c) truthy: missing cells load as None (load_face
    # contract) -- a boot-failed cell must skip, not crash the regen.
    out += [(c, faces[c][sfield]) for c in sorted(faces)
            if c not in have and faces.get(c)
            and faces[c].get(sfield)]
    return sorted(out)


def _annex_solo_face(b139, acell, c):
    """Synthesize a r138-style solo face from the annex boot's
    single-request concurrency face, so the main report's solo charts
    and tables can carry the annex-measured contexts (same image and
    quantization; cross-boot equivalence is delta-table-proven in the
    annex section)."""
    d1 = load_conc(b139, acell, c, 1)
    if not _conc_face_ok(d1):
        return None
    ia = itl_agg(d1) or {}
    return {
        "ctx": c,
        "decode_tps": d1.get("per_user_mean_tps"),
        "ttft_s": d1.get("ttft_mean_s"),
        "prefill_tps": (c / d1["ttft_mean_s"]
                        if d1.get("ttft_mean_s") else None),
        "tok_per_step": d1.get("tok_per_step"),
        "itl_ms_p50": ia.get("p50"),
        "itl_ms_p90": ia.get("p90"),
        "itl_ms_p99": ia.get("p99"),
        "src": "r139",
    }


def per_config_report(banks, out, cfg, date):
    b138 = banks[0]
    b139 = banks[1:]
    cell = cfg["cell"]
    ch = os.path.join(out, "charts")
    slug = cfg["slug"]
    oc = outcome(banks, cell)
    # solo faces: r138 bank first, r139 n1 faces fill gaps (annex cells)
    faces = {c: solo_face(banks, cell, c) for c in cfg["ctxs"]}
    # warm twins (r287 completion law): same boot, byte-identical
    # prompt re-send -- the cached-path TTFT with its hit proof
    wfaces = {c: warm_face(b138, cell, c) for c in cfg["ctxs"]}
    tfaces = {t: temp_face(b138, cell, t) for t in TEMPS} if cfg["temps"] else {}
    cctxs = conc_ctxs(b139, cell)
    # full chart domain: sweep ctxs plus every solo-measured ctx (the
    # qwen sweep skipped 64K; the solo faces measured it -- a single
    # request is the same measurement on either boot, delta-proven)
    fctxs = sorted(set(cctxs) | {c for c, f in faces.items() if f})
    conc = {c: {n: load_conc(b139, cell, c, n) for n in conc_concs(b139, cell, c)}
            for c in cctxs}
    # 128K annex merge: the annex boot re-measured the shared ladder
    # (delta-table-proven equivalent at 1K-32K) and adds the contexts
    # the main boot could not serve -- its faces complete this report's
    # tables and charts; the annex section holds the boot record
    annex_ctxs = set()
    apoolm = 0
    ann = cfg.get("annex")
    if ann:
        apoolm, _aps = pool_of(banks, ann["cell"])
        # r287 solo-annex merge (completion law): the completion bank
        # re-runs the x-cell boots as SOLO ladders (gold + warm, no
        # conc grid) -- its cert31 faces own the annex rungs, so this
        # runs BEFORE the conc-annex loop and that loop's solo-face
        # fill becomes a no-op where the completion bank measured the
        # rung; the rung set comes from the BANKED faces (glob), so a
        # rung the static CONFIGS list predates (gm4x 64K) still
        # merges. Era note: the annex disclosure paragraph below
        # states the same-image-same-quant posture for these points.
        if R287 and b138.ok:
            for p in glob.glob(os.path.join(
                    b138.path or "", ann["cell"],
                    "p138_face_{}_c*_t0.0.json".format(ann["cell"]))):
                m = re.search(r"_c(\d+)_t0\.0\.json$", p)
                if not m:
                    continue
                c = int(m.group(1))
                if c in conc or c in faces:
                    continue
                af = ctx_face(b138, ann["cell"], c)
                if af:
                    af["src"] = "r138"
                    faces[c] = af
                    wf = warm_face(b138, ann["cell"], c)
                    if wf:
                        wfaces[c] = wf
                    annex_ctxs.add(c)
        for c in conc_ctxs(b139, ann["cell"]):
            if c in conc:
                continue
            fc = {n: load_conc(b139, ann["cell"], c, n)
                  for n in conc_concs(b139, ann["cell"], c)}
            if not any(_conc_face_ok(d) for d in fc.values()):
                continue
            conc[c] = fc
            annex_ctxs.add(c)
            af = _annex_solo_face(b139, ann["cell"], c)
            # r287 precedence: a rung the completion bank measured
            # keeps its cert31 solo face (the loop above); the conc
            # annex only fills rungs r287 never measured
            if af and c not in faces:
                faces[c] = af
        if annex_ctxs:
            cctxs = sorted(set(cctxs) | annex_ctxs)
            fctxs = sorted(set(fctxs) | annex_ctxs)
    t1 = {c: load_conc(b139, cell, c, 1, "1.0") for c in cctxs}
    for c in annex_ctxs:   # the annex boot's t1.0 faces join the merge
        if _conc_face_ok(t1.get(c)):
            continue
        d1 = load_conc(b139, ann["cell"], c, 1, "1.0")
        if _conc_face_ok(d1):
            t1[c] = d1
    t1ok = {c: d for c, d in t1.items() if _conc_face_ok(d)}
    pool, pool_src = pool_of(banks, cell)
    good = {c: f for c, f in faces.items() if f}
    qshort = cfg["quant"].split(" (")[0]
    has_annex = bool(cfg.get("annex"))   # annex rendered inside this report
    annex_k = "128K"
    if has_annex and "ARC_MAXLEN=" in cfg["annex"].get("env", ""):
        annex_k = "{}K".format(
            int(cfg["annex"]["env"].split("ARC_MAXLEN=")[1].split()[0]) // 1024)

    has_data = bool(good or any(_conc_face_ok(d) for cd in conc.values()
                                for d in cd.values()))

    L = []
    L.append("# {} on 2x Intel Arc Pro B70 — {}, {}".format(cfg["model"], qshort, cfg["mtp"]))
    L.append("")
    L.append(md_table(["Field", "Value"], [
        ["Organization", cfg["org"]],
        ["Parameters", "27B dense hybrid-GDN (+MTP head)" if "Qwen" in cfg["model"]
         else "31B dense hybrid (two-head-size GDN, no MTP head)"],
        ["Precision", cfg["quant"]],
        ["Accelerators", "2x Intel Arc Pro B70 (BMG-G31, 32 GB each, 64 GB total), TP2"],
        ["Host RAM", "64 GB (close-out F posture: --shm-size 16g, 16 GB LMCache CPU tier)"],
        ["Engine", "vLLM v0.30.0 — vllm-arc fork, image {}{}, XPU graphs".format(IDENT_IMG, IDENT_PROV)],
        ["KV cache dtype", cfg.get("kvdt", "fp8_e4m3")],
        ["Speculative decoding", cfg["mtp"] + ", probabilistic drafting" if "k3" in cfg["mtp"] else "disabled"],
        ["Max model len", (cfg["env"].split("ARC_MAXLEN=")[1].split()[0]
                           if "ARC_MAXLEN=" in cfg["env"] else "262144")],
        ["KV pool (this boot)", "{:,} tokens ({})".format(pool, pool_src) if pool else "not parsed"],
        ["Date", date],
        ["Cell outcome", oc],
    ]))
    L.append("")

    if not has_data and oc != "FACES_OK":
        L.append("> **Cell did not complete** (`{}`). See the cell directory "
                 "in the bank — a refusal or boot failure is a valid matrix "
                 "outcome and is banked with its serve log.".format(oc))
        L.append("")
    elif not has_data:
        L.append("> **No faces banked for this cell yet** (annex pending or "
                 "skipped). The invocation below is the certified posture "
                 "with the documented deltas.")
        L.append("")

    # ------------------------------------------------ executive summary
    if has_data:
        allctx = _ctx_axis(set(list(good.keys()) + list(conc.keys())))
        lastc = max(allctx)
        firstc = min(allctx)
        nok, ntot = requests_stats(faces, tfaces, conc, t1ok)
        L.append("## Executive summary")
        L.append("")
        if annex_ctxs:
            axml = 131072
            if ann and "ARC_MAXLEN=" in ann.get("env", ""):
                axml = int(ann["env"].split("ARC_MAXLEN=")[1].split()[0])
            L.append(("The {} points in the tables and charts below come from "
                      "the **{}K annex boot** — same image and quantization "
                      "posture; the annex section quantifies both boots' "
                      "agreement at the shared contexts."
                      + (" — r287: the annex points are the completion "
                         "bank's"
                         + (" cert31 " if not CURRENT else " ")
                         + "solo gold + warm faces; the annex "
                         "section's conc grids "
                         + (("are the r288 conc battery's cert31 "
                             "re-measurement"
                             if era31(banks, ann["cell"])
                             else "ride the r240c bank "
                                  "(cert28-era, pending the r288 conc "
                                  "battery)")
                            if not CURRENT else
                            ("are the r288 conc battery's "
                             "re-measurement"
                             if era31(banks, ann["cell"])
                             else "ride the r240c bank "
                                  "(the pre-completion record, pending "
                                  "the r288 conc battery)"))
                         if R287 else "")).format(
                             ", ".join("{}K".format(c // 1024)
                                       for c in sorted(annex_ctxs)),
                             axml // 1024))
            L.append("")
        L.append("Infrastructure decisions require real performance data. This "
                 "report measures user-facing performance — how many "
                 "concurrent requests the configuration supports at a given "
                 "context length before streaming speed or first-token wait "
                 "degrade below the user-experience bands.")
        L.append("")
        L.append("This benchmark evaluates **{}** ({}; {}) running **{}** on "
                 "**2x Intel Arc Pro B70** (32 GB each, TP2) — {}.".format(cfg["model"], cfg["org"],
                  "27B parameters, dense hybrid-GDN" if "Qwen" in cfg["model"]
                  else "31B parameters, dense hybrid",
                  cfg["quant"], cfg["blurb"]))
        L.append("")
        L.append("Test parameters: context lengths {}–{} tokens; concurrency "
                 "1–{}; {} output tokens per request; unique seeded-random "
                 "prompts (cold prefill, no prefix-cache hits); {}; KV cache "
                 "`{}`{}.".format(
                     f"{firstc // 1024}K", f"{lastc // 1024}K",
                     max([n for cd in conc.values() for n in cd] or [1]),
                     600,
                     cfg["mtp"] + " (probabilistic drafting)" if "k3" in cfg["mtp"]
                     else "no speculative decoding",
                     cfg.get("kvdt", "fp8_e4m3"),
                     "; temperature 0.0 with paired 1.0 faces"
                     if t1ok or tfaces else "; temperature 0.0"))
        L.append("")

        # key findings
        kf = []
        if good:
            peakf = max(good.values(), key=lambda f: f["decode_tps"])
            kf.append(["Generation speed, single request",
                       "{:.1f} tok/s ({}K) → {:.1f} tok/s ({}K)".format(good[firstc]["decode_tps"], firstc // 1024,
                        good[lastc]["decode_tps"], lastc // 1024)])
            kf.append(["TTFT, single request",
                       "{} ({}K) → {} ({}K)".format(ttft_fmt(good[firstc]["ttft_s"]), firstc // 1024,
                        ttft_fmt(good[lastc]["ttft_s"]), lastc // 1024)])
            # warm twins (r287 completion law): the cached-path TTFT at
            # the ladder's rungs, hit-proved -- the first finding row
            # with the warm evidence inline
            wgd = {c: w for c, w in wfaces.items() if w and w["cache_hit"]}
            if wgd:
                kf.append(["TTFT warm (prefix-cached twin)",
                           "{} ({}K) → {} ({}K) — re-sent byte-identical "
                           "prompts, cache-hit-proved".format(
                               ttft_fmt(wgd[min(wgd)]["ttft_s"]),
                               min(wgd) // 1024,
                               ttft_fmt(wgd[max(wgd)]["ttft_s"]),
                               max(wgd) // 1024)])
            kf.append(["Peak per-user speed (solo)",
                       "**{:.1f} tok/s** @ {}K ctx ({})".format(peakf["decode_tps"], peakf["ctx"] // 1024,
                        speed_class(peakf["decode_tps"]))])
        # peak system throughput across all conc faces
        peaks = [(d["agg_tps_wall"], c, n) for c, cd in conc.items()
                 for n, d in cd.items() if _conc_face_ok(d)]
        if peaks:
            pagg, pc, pn = max(peaks)
            kf.append(["Peak system throughput",
                       "**{:.0f} tok/s** @ {} concurrent, {}K ctx — ≈ {}".format(
                           pagg, pn, pc // 1024, _fmt_hourly(pagg))])
            base = conc.get(pc, {}).get(1)
            if _conc_face_ok(base) and pn > 1:
                kf.append([f"Throughput scaling (1 → {pn}, {pc // 1024}K ctx)",
                           "{:.1f}x ({:.0f}% of ideal linear)".format(pagg / base["agg_tps_wall"],
                            100 * pagg / (pn * base["agg_tps_wall"]))])
        # use-case capacities
        for uc in USE_CASES:
            uctx = uc["ctx"] if uc["ctx"] is not None else lastc
            cd = {n: d for n, d in conc.get(uctx, {}).items()}
            if any(_conc_face_ok(d) for d in cd.values()):
                cap, note = uc_verdict(cd, uc)
                kf.append(["{} capacity ({}K)".format(uc["name"], uctx // 1024),
                           note if note else f"{cap} concurrent requests"])
        kf.append(["Success rate",
                   "**{:.1f}%** across {} requests ({} faces green)".format(
                       100.0 * nok / max(ntot, 1), ntot,
                      sum(1 for f in faces.values() if f)
                      + sum(1 for f in tfaces.values() if f)
                      + sum(1 for cd in conc.values() for d in cd.values()
                            if _conc_face_ok(d)))])
        L.append(md_table(["Metric", "Result"], kf))
        L.append("")
        L.append("> Every concurrent request models one user session holding "
                 "a full generation (prompt prefill + 600 streamed tokens), "
                 "barrier-started together — the worst-case burst. Interactive "
                 "sessions idle between turns, so sustained user counts run "
                 "well below request concurrency. Full definitions: "
                 "[METHODOLOGY.md](METHODOLOGY.md).")
        L.append("")

        # ------------------------------------------------ use case guidance
        L.append("## Use case guidance")
        L.append("")
        L.append("The table maps this configuration to common deployment "
                 "scenarios. Capacity limits are where TTFT or streaming "
                 "speed fall below the accepted thresholds for a comfortable "
                 "user experience (the band edges of the UX classification "
                 "below).")
        L.append("")
        uc_rows = []
        for uc in USE_CASES:
            uctx = uc["ctx"] if uc["ctx"] is not None else lastc
            thresh = []
            if uc["ttft_bar"] is not None:
                thresh.append("TTFT < {:g}s".format(uc["ttft_bar"]))
            thresh.append("speed >= {:g} tok/s".format(uc["speed_bar"]))
            cd = {n: d for n, d in conc.get(uctx, {}).items()}
            if any(_conc_face_ok(d) for d in cd.values()):
                cap, note = uc_verdict(cd, uc)
                verdict = note if note else f"{cap} concurrent requests"
            elif uctx in good:
                f = good[uctx]
                t_ok = uc["ttft_bar"] is None or f["ttft_s"] < uc["ttft_bar"]
                s_ok = f["decode_tps"] >= uc["speed_bar"]
                verdict = ("1 request (solo meets the bars; concurrency not "
                           "measured here)" if t_ok and s_ok else
                           "solo already below the bars - not recommended")
            else:
                verdict = "not measured at %sK" % (uctx // 1024)
            uc_rows.append([uc["name"], "%sK" % (uctx // 1024),
                            " · ".join(thresh), verdict])
        L.append(md_table(["Use case", "Context", "Thresholds", "Capacity"],
                          uc_rows))
        L.append("")
        L.append("The limits are conservative: past them the system keeps "
                 "serving with slower response times that may still be "
                 "acceptable for your workload.")
        L.append("")

        # ------------------------------------------------ system throughput
        if peaks:
            L.append("## System throughput")
            L.append("")
            L.append("Aggregate token generation across all concurrent "
                     "requests (output tokens only; prefill excluded). "
                     "Measured as n × 600 / wall — the wall includes the "
                     "barrier start and the slowest-user tail, so it is the "
                     "honest saturated-burst number.")
            L.append("")
            tp_rows = []
            for label, csel, nsel in [("Peak", None, None)] + [
                    (f"{c // 1024}K ctx, {n} req", c, n)
                    for c in (8192, 32768, 131072) for n in (4, 8)
                    if _conc_face_ok(conc.get(c, {}).get(n))]:
                if label == "Peak":
                    tp_rows.append([f"Peak ({pc // 1024}K, {pn} req)",
                                    "{:.0f} tok/s".format(pagg)])
                else:
                    d = conc[csel][nsel]
                    tp_rows.append([label, "{:.0f} tok/s".format(d["agg_tps_wall"])])
            L.append(md_table(["Condition", "Aggregate throughput"], tp_rows))
            L.append("")
            L.append("At the peak point this configuration produces "
                     "approximately **{}** — the number that "
                     "matters for batch workloads (document processing, "
                     "synthetic-data generation, offline analysis).".format(_fmt_hourly(pagg)))
            L.append("")
            ns_all = sorted({n for cd in conc.values() for n in cd})
            agg_series = _solo_fill_n1(
                _conc_ctx_series(conc, fctxs, ns_all, "agg_tps_wall"),
                faces, "decode_tps")
            if agg_series:
                chart(os.path.join(ch, "{}_agg_ctx.svg".format(slug)),
                      "Aggregate throughput vs context length (1-{} concurrent requests)".format(
                          max(ns_all)),
                      agg_series, "Context length (tokens)",
                      "Aggregate throughput (tok/s)", yfmt="{:.0f}",
                      label_all=True)
                L.append(img("{}_agg_ctx".format(slug),
                             "Aggregate throughput vs context length, one line "
                             "per concurrency — {}, {}".format(qshort, cfg["mtp"])))
                L.append("")
                dlast, dnlast = None, None
                for _n in sorted(conc.get(lastc, {}), reverse=True):
                    if _conc_face_ok(conc[lastc].get(_n)):
                        dlast, dnlast = conc[lastc][_n], _n
                        break
                tail = ""
                if dlast is not None and lastc != pc:
                    tail = ("; at {}K the heaviest measured load ({}) "
                            "yields {:.0f} tok/s ({:.0f}% of peak) — "
                            "long-context KV residency shrinks the resident "
                            "batch".format(
                                lastc // 1024, _reqlab(dnlast),
                                dlast["agg_tps_wall"],
                                100 * dlast["agg_tps_wall"] / pagg))
                L.append("*Interpretation:* throughput peaks at {:.0f} tok/s "
                         "({} requests, {}K){}. Batch workloads should batch "
                         "short and parallel; long-context work is bound by "
                         "KV residency, not compute.".format(
                             pagg, pn, pc // 1024, tail))
                L.append("")

        # ------------------------------------------------ per-user speed
        L.append("## Per-user generation speed")
        L.append("")
        L.append("The streaming rate each user experiences. As concurrency "
                 "rises, per-user speed falls because the accelerators are "
                 "shared; with MTP, multiple accepted tokens ride one stream "
                 "chunk (spec-aware accounting).")
        L.append("")
        rows = []
        for c in allctx:
            f = faces.get(c)
            c8 = conc.get(c, {}).get(8)
            best = max(((_conc_face_ok(d) and d["per_user_mean_tps"]) or 0
                        for d in conc.get(c, {}).values()), default=0)
            rows.append([
                ctxrow(c),
                ("{:.1f}".format(f["decode_tps"])) if f else "-",
                speed_class(f["decode_tps"]) if f else "-",
                ("{:.1f}".format(best)) if best else "-",
                (("{:.1f}".format(c8["per_user_mean_tps"]))
                 if _conc_face_ok(c8) else "-"),
                speed_class(c8["per_user_mean_tps"]) if _conc_face_ok(c8) else "-",
            ])
        L.append(md_table(["Context", "Solo (tok/s)", "class",
                           "Best @ conc (tok/s)", "@ conc 8 (tok/s)", "class"],
                          rows))
        L.append("")
        L.append("### How fast is this?")
        L.append("")
        L.append(md_table(["Speed", "User experience"], SPEED_BANDS))
        L.append("")
        if good:
            lo = min(good.values(), key=lambda f: f["decode_tps"])
            hi = max(good.values(), key=lambda f: f["decode_tps"])
            worst8 = [(c, d) for c, cd in conc.items()
                      for n, d in cd.items() if n == 8 and _conc_face_ok(d)]
            extra = ""
            if worst8:
                wc, wd = min(worst8, key=lambda x: x[1]["per_user_mean_tps"])
                extra = ("; at concurrency 8 the floor is {:.1f} tok/s "
                         "({}K ctx)".format(wd["per_user_mean_tps"],
                                            wc // 1024))
            L.append("Solo speed spans **{:.1f}–{:.1f} tok/s** ({}K to {}K "
                     "context){}.".format(lo["decode_tps"], hi["decode_tps"],
                                      lo["ctx"] // 1024, hi["ctx"] // 1024,
                                      extra))
            L.append("")
        chart(os.path.join(ch, "{}_decode.svg".format(slug)),
              "Per-user decode speed vs context length (temperature 0.0, solo)",
              [(cfg["mtp"], [(c, faces[c]["decode_tps"]) if faces.get(c) else (c, None)
                             for c in sorted(set(cfg["ctxs"]) | annex_ctxs)])],
              "Context length (tokens)", "Decode speed (tok/s)", yfmt="{:.0f}",
              hlines=SPEED_HL, label_all=True)
        L.append(img("{}_decode".format(slug),
                     "Per-user decode speed vs context length (solo) — {}, {}".format(qshort, cfg["mtp"])))
        L.append("")
        ns_all = sorted({n for cd in conc.values() for n in cd})
        spd_series = _solo_fill_n1(
            _conc_ctx_series(conc, fctxs, ns_all, "per_user_mean_tps"),
            faces, "decode_tps")
        if spd_series:
            chart(os.path.join(ch, "{}_speed_ctx.svg".format(slug)),
                  "Per-user speed vs context length (1-{} concurrent requests)".format(
                      max(ns_all)),
                  spd_series, "Context length (tokens)",
                  "Per-user mean speed (tok/s)", yfmt="{:.0f}",
                  hlines=SPEED_HL, label_all=True)
            L.append(img("{}_speed_ctx".format(slug),
                         "Per-user speed vs context length, one line per "
                         "concurrency — {}, {}".format(qshort, cfg["mtp"])))
            L.append("")
            top_e, _tn = _ctx_edge(conc, fctxs, "per_user_mean_tps", _pick_n1)
            top_e = _solo_fill_edge(top_e, faces, "decode_tps")
            bot_e, bn = _ctx_edge(conc, fctxs, "per_user_mean_tps", _pick_nmax)
            maxn = max(bn.values()) if bn else 0
            band_chart(os.path.join(ch, "{}_range_speed.svg".format(slug)),
                       "Per-user speed range across context length (band = measured envelope)",
                       top_e, bot_e,
                       "single request (top edge)",
                       "{} requests (bottom edge)".format(maxn) if maxn > 1
                       else "loaded floor (bottom edge)",
                       "Context length (tokens)", "Per-user speed (tok/s)",
                       yfmt="{:.0f}", hlines=SPEED_HL)
            L.append(img("{}_range_speed".format(slug),
                         "Per-user speed range: the band every deployment "
                         "concurrency lands in — {}, {}".format(qshort, cfg["mtp"])))
            L.append("")
            # interpretation: the sharing cost at the extremes
            s_top = next((v for c, v in top_e if c == lastc), None)
            s_bot = next((v for c, v in bot_e if c == lastc), None)
            n_at_last = bn.get(lastc)
            n8k = 8192 if 8192 in cctxs else cctxs[0]
            s8t = next((v for c, v in top_e if c == n8k), None)
            s8b = next((v for c, v in bot_e if c == n8k), None)
            bits = []
            if (s_top is not None and s_bot is not None and s_top > 0
                    and n_at_last):
                if R287 and n_at_last == 1:
                    # r318: a rung whose grid measured n1 faces only --
                    # the top and bottom edges are the SAME face, so the
                    # historical "1 request share down to" clause read as
                    # a self-comparison; name the grid shape instead.
                    bits.append("at {}K a single request streams {:.1f} "
                                "tok/s — the conc grid at this rung "
                                "measured single-request faces "
                                "only".format(lastc // 1024, s_top))
                elif R287:
                    # r318: the band top is the n1 conc-grid face, not
                    # the gold Solo-table face -- name the edge, never
                    # "solo" (that term is the Solo column's own).
                    bits.append("at {}K the band tops at {:.1f} tok/s for "
                                "a single request while {} share down "
                                "to {:.1f} tok/s ({:.0f}% of the band "
                                "top)".format(
                                    lastc // 1024, s_top,
                                    _reqlab(n_at_last), s_bot,
                                    100 * s_bot / s_top))
                else:
                    bits.append("at {}K a single user streams {:.1f} tok/s "
                                "while {} share down to {:.1f} tok/s "
                                "({:.0f}% of solo)".format(
                                    lastc // 1024, s_top,
                                    _reqlab(n_at_last), s_bot,
                                    100 * s_bot / s_top))
            if s8t is not None and s8b is not None and s8t > 0 and n8k != lastc:
                bits.append("at {}K the spread is {:.1f}-{:.1f} tok/s".format(
                    n8k // 1024, s8b, s8t))
            if bits:
                L.append("*Interpretation:* {} — every concurrency you "
                         "deploy lands between the band edges; the bands "
                         "below classify the streaming feel.".format(
                             "; ".join(bits)))
                L.append("")

        # ------------------------------------------------ TTFT
        L.append("## Time to first token")
        L.append("")
        L.append("Time from request submission to the first streamed token — "
                 "the primary responsiveness metric. Client-side on the rig "
                 "loopback, it decomposes into queue wait (rising with "
                 "concurrency) and prefill (rising with context); the "
                 "technical analysis below separates the two.")
        L.append("")
        rows = []
        has_warm = any(wfaces.values())
        for c in allctx:
            f = faces.get(c)
            w = wfaces.get(c)
            c8 = conc.get(c, {}).get(8)
            r = [
                ctxrow(c),
                ttft_fmt(f["ttft_s"]) if f else "-",
                ttft_class(f["ttft_s"]) if f else "-",
            ]
            if has_warm:
                r.append(ttft_fmt(w["ttft_s"]) if w else "-")
                r.append("hit" if (w and w["cache_hit"]) else
                         ("miss" if w else "-"))
            r += [
                ttft_fmt(c8["ttft_mean_s"]) if _conc_face_ok(c8) else "-",
                ttft_fmt(c8["ttft_max_s"]) if _conc_face_ok(c8) else "-",
                ttft_class(c8["ttft_max_s"]) if _conc_face_ok(c8) else "-",
            ]
            rows.append(r)
        hdr = ["Context", "Solo (s)", "class"]
        if has_warm:
            hdr += ["Warm (s)", "proof"]
        hdr += ["@ conc 8 mean (s)", "@ conc 8 worst (s)", "class"]
        L.append(md_table(hdr, rows))
        L.append("")
        L.append("### How responsive is this?")
        L.append("")
        L.append(md_table(["TTFT", "User experience"], TTFT_BANDS))
        L.append("")
        if has_warm:
            L.append("> **Caching note — measured.** Every cold face uses a "
                     "unique seeded-random prompt (a deliberate full "
                     "prefill, the worst case); the **Warm** column is its "
                     "byte-identical re-send on the same boot — TTFT with "
                     "the prompt KV served from the prefix cache, the "
                     "production incremental-conversation path. The "
                     "`proof` column is the face's own /metrics counter "
                     "delta (`hit` = cached tokens served, banked in every "
                     "face JSON).")
        else:
            L.append("> **Caching note.** Every face uses a unique seeded-random "
                     "prompt — a deliberate cold prefill, the worst case. The "
                     "certified posture runs prefix caching (LMCache): in "
                     "production, incremental conversations pay TTFT only for "
                     "new tokens, which is dramatically faster than these "
                     "numbers.")
        L.append("")
        tt_series_solo = [
            (cfg["mtp"], [(c, faces[c]["ttft_s"]) if faces.get(c) else (c, None)
                          for c in sorted(set(cfg["ctxs"]) | annex_ctxs)])]
        if has_warm:
            tt_series_solo.append(
                ("warm (prefix-cached)",
                 [(c, wfaces[c]["ttft_s"]) if wfaces.get(c) else (c, None)
                  for c in sorted(set(cfg["ctxs"]) | annex_ctxs)]))
        chart(os.path.join(ch, "{}_ttft.svg".format(slug)),
              "Time to first token vs context length (temperature 0.0, solo)",
              tt_series_solo,
              "Context length (tokens)", "TTFT (s)", yfmt="{:.1f}",
              hlines=TTFT_HL, label_all=True)
        L.append(img("{}_ttft".format(slug),
                     "TTFT vs context length (solo) — {}, {}{}".format(
                         qshort, cfg["mtp"],
                         " — gold cold; warm = the byte-identical "
                         "prefix-cached re-send" if has_warm else "")))
        L.append("")
        tt_series = _solo_fill_n1(
            _conc_ctx_series(conc, fctxs, ns_all, "ttft_mean_s"),
            faces, "ttft_s")
        if tt_series:
            chart(os.path.join(ch, "{}_ttft_ctx.svg".format(slug)),
                  "Time to first token vs context length (1-{} concurrent requests)".format(
                      max(ns_all)),
                  tt_series, "Context length (tokens)",
                  "TTFT mean per user (s)", yfmt="{:.1f}",
                  hlines=TTFT_HL, label_all=True)
            L.append(img("{}_ttft_ctx".format(slug),
                         "TTFT vs context length, one line per concurrency — "
                         "{}, {}".format(qshort, cfg["mtp"])))
            L.append("")
            tb_e, _btn = _ctx_edge(conc, fctxs, "ttft_mean_s", _pick_n1)
            tb_e = _solo_fill_edge(tb_e, faces, "ttft_s")
            tt_e, ttn = _ctx_edge(conc, fctxs, "ttft_max_s", _pick_nmax)
            tmaxn = max(ttn.values()) if ttn else 0
            band_chart(os.path.join(ch, "{}_range_ttft.svg".format(slug)),
                       "Time-to-first-token range across context length (band = measured envelope)",
                       tt_e, tb_e,
                       "{} requests, worst user (top edge)".format(tmaxn)
                       if tmaxn > 1 else "loaded ceiling (top edge)",
                       "single request (bottom edge)",
                       "Context length (tokens)", "TTFT (s)",
                       yfmt="{:.1f}", hlines=TTFT_HL)
            L.append(img("{}_range_ttft".format(slug),
                         "TTFT range: single request (bottom) to worst user at "
                         "max concurrency (top) — {}, {}".format(qshort, cfg["mtp"])))
            L.append("")
            w1 = next((v for c, v in tb_e if c == lastc), None)
            wx = next((v for c, v in tt_e if c == lastc), None)
            wn_at_last = ttn.get(lastc)
            if (w1 is not None and wx is not None and wx > 0
                    and wn_at_last):
                if R287 and wn_at_last == 1:
                    # r318: same degenerate rung class as the speed
                    # interpretation above -- no loaded face exists to
                    # compare against, so no "solo" label and no
                    # self-comparison.
                    L.append("*Interpretation:* at {}K the first token "
                             "takes {} for a single request — the conc "
                             "grid at this rung measured single-request "
                             "faces only; the sharing cost the capacity "
                             "tables price below is priced at the lower "
                             "rungs.".format(
                                 lastc // 1024, ttft_fmt(w1)))
                elif R287:
                    # r318: w1 is the n1 conc-grid TTFT mean, not the
                    # gold Solo-table face -- name the face truthfully.
                    L.append("*Interpretation:* at {}K the first token "
                             "takes {} for a single request but up to {} "
                             "for the worst user under {} — {:.0f}% of "
                             "the loaded wait is queue+prefill stagger, "
                             "the sharing cost the capacity tables price "
                             "below.".format(
                                 lastc // 1024, ttft_fmt(w1), ttft_fmt(wx),
                                 _reqlab(wn_at_last),
                                 100 * (wx - w1) / wx))
                else:
                    L.append("*Interpretation:* at {}K the first token "
                             "takes {} "
                             "solo but up to {} for the worst user "
                             "under {} "
                             "— {:.0f}% of the loaded wait is "
                             "queue+prefill stagger, the sharing cost the "
                             "capacity tables price below.".format(
                                 lastc // 1024, ttft_fmt(w1), ttft_fmt(wx),
                                 _reqlab(wn_at_last), 100 * (wx - w1) / wx))
                L.append("")

        # ------------------------------------------------ capacity analysis
        if pool:
            L.append("## Capacity analysis")
            L.append("")
            for uc in USE_CASES:
                uctx = uc["ctx"] if uc["ctx"] is not None else lastc
                cd = {n: d for n, d in conc.get(uctx, {}).items()
                      if _conc_face_ok(d)}
                if not cd:
                    continue
                cap, note = uc_verdict(cd, uc)
                L.append("### {} ({}K context)".format(uc["name"], uctx // 1024))
                L.append("")
                L.append("{} Thresholds: {}.".format(uc["desc"],
                          " · ".join((["TTFT < {:g}s".format(uc["ttft_bar"])]
                                      if uc["ttft_bar"] is not None else [])
                                     + ["speed >= {:g} tok/s".format(uc["speed_bar"])])))
                L.append("")
                ns = sorted(cd)
                trow = ["TTFT worst user (s)"]
                srow = ["Per-user mean speed (tok/s)"]
                for n in ns:
                    d = cd[n]
                    bad_t = uc["ttft_bar"] is not None and \
                        d["ttft_max_s"] >= uc["ttft_bar"]
                    bad_s = d["per_user_mean_tps"] < uc["speed_bar"]
                    trow.append(ttft_fmt(d["ttft_max_s"]) +
                                (" *(exceeded)*" if bad_t else ""))
                    srow.append("{:.1f}".format(d["per_user_mean_tps"]) +
                                (" *(below)*" if bad_s else ""))
                L.append(md_table(["Metric"] + [f"@ {n}" for n in ns],
                                  [trow, srow]))
                L.append("")
                groups = ["@ {}".format(n) for n in ns]
                if uc["speed_bar"] is not None:
                    vals = [[cd[n]["per_user_mean_tps"]] for n in ns]
                    bars(os.path.join(ch, "{}_uc_{}_speed.svg".format(slug, uc["key"])),
                         "{} ({}K): per-user speed vs concurrency".format(
                             uc["name"], uctx // 1024),
                         groups, ["speed"], vals, "Per-user mean speed (tok/s)",
                         yfmt="{:.0f}", hlines=[(uc["speed_bar"], "floor")])
                    L.append(img("{}_uc_{}_speed".format(slug, uc["key"]),
                                 "{} ({}K): per-user speed by concurrency; the "
                                 "dashed line marks the {} tok/s use-case "
                                 "floor".format(uc["name"], uctx // 1024,
                                                uc["speed_bar"])))
                    L.append("")
                if uc["ttft_bar"] is not None:
                    vals = [[cd[n]["ttft_max_s"]] for n in ns]
                    bars(os.path.join(ch, "{}_uc_{}_ttft.svg".format(slug, uc["key"])),
                         "{} ({}K): worst-user TTFT vs concurrency".format(
                             uc["name"], uctx // 1024),
                         groups, ["TTFT worst"], vals, "TTFT worst user (s)",
                         yfmt="{:.1f}", hlines=[(uc["ttft_bar"], "bar")])
                    L.append(img("{}_uc_{}_ttft".format(slug, uc["key"]),
                                 "{} ({}K): worst-user TTFT by concurrency; the "
                                 "dashed line marks the {} s use-case "
                                 "bar".format(uc["name"], uctx // 1024,
                                              uc["ttft_bar"])))
                    L.append("")
                L.append("**Capacity limit: {}**".format(
                    note if note else f"{cap} concurrent requests"))
                L.append("")
            L.append("### KV pool (the whole-pool bound)")
            L.append("")
            L.append("This boot exposed a KV pool of **{} tokens** ({}). A "
                     "session occupies ctx + {} (output + scheduler slack), "
                     "so the pool holds:".format(_fmt_comma(pool), pool_src,
                                                 OVERHEAD))
            L.append("")
            rows = []
            for c in allctx:
                p = apoolm if (c in annex_ctxs and apoolm) else pool
                fit = p // (c + OVERHEAD)
                measured = max([n for n, d in conc.get(c, {}).items()
                                if _conc_face_ok(d)] or [0])
                rows.append([ctxrow(c), _fmt_comma(fit),
                             (f"{measured} (green)") if measured else "-",
                             "yes" if fit >= 8 else
                             ("marginal" if fit >= 4 else "no")])
            L.append(md_table(["Context", "Pool capacity (sessions)",
                               "Measured green @ conc", "c8 fully resident?"],
                              rows))
            L.append("")
            if annex_ctxs:
                L.append("*The {} row's pool is the annex boot's "
                         "({} tokens) — the main boot's pool cannot hold "
                         "that context.*".format(
                             ", ".join("{}K".format(c // 1024)
                                       for c in sorted(annex_ctxs)),
                             _fmt_comma(apoolm)))
                L.append("")
            L.append("*Sessions are the whole-pool bound; `--max-num-seqs 64` "
                     "bounds the running batch above it. TurboQuant dtypes "
                     "multiply the pool up to 3.68x: see the "
                     "[KV-cache dtype report](qwen3.8-27b-fp8-kv-cache-dtype.md).*")
            L.append("")

        # ------------------------------------------------ technical analysis
        tech_any = bool(conc)
        if tech_any:
            L.append("## Technical analysis")
            L.append("")
            # queue decomposition
            L.append("### Queue + prefill decomposition (derived)")
            L.append("")
            L.append("At concurrency 1 the queue is empty, so solo TTFT is "
                     "pure prefill. Under the barrier burst the added "
                     "first-token wait — `ttft_mean(n) − ttft_mean(1)` — is "
                     "the queue+prefill-share stagger the Nth user pays. "
                     "Derived client-side; engine-internal queueing is not "
                     "exported by this engine version. The x-axis keeps the "
                     "canonical rung ladder up to the highest measured "
                     "context — an empty slot marks a rung the concurrency "
                     "measurements skip; no stagger exists there.")
            L.append("")
            qmeas = {c for c in cctxs
                     if _conc_face_ok(conc.get(c, {}).get(1)) and any(
                         _conc_face_ok(conc.get(c, {}).get(n))
                         for n in (2, 3, 4, 8))}
            qxd = _ctx_axis([c for c in fctxs if qmeas and c <= max(qmeas)])
            rows = []
            for c in (qxd or cctxs):
                base = conc.get(c, {}).get(1)
                r = [ctxrow(c)]
                for n in (2, 3, 4, 8):
                    d = conc.get(c, {}).get(n)
                    # sign rides INSIDE the format spec: a literal '+'
                    # prefixes the minus on negative deltas ("+-0.3 s")
                    r.append((f'{d["ttft_mean_s"] - base["ttft_mean_s"]:+.1f} s')
                             if (_conc_face_ok(d) and _conc_face_ok(base))
                             else "-")
                rows.append(r)
            if rows:
                L.append(md_table(["Context", "added wait @ n2", "@ n3",
                                   "@ n4", "@ n8"], rows))
                L.append("")
                qns = [n for n in (2, 3, 4, 8) if any(
                    _conc_face_ok(conc[c].get(n)) and
                    _conc_face_ok(conc[c].get(1)) for c in cctxs)]
                qseries = []
                for n in qns:
                    pts = []
                    for c in (qxd or cctxs):
                        cd = conc.get(c, {})
                        d, base = cd.get(n), cd.get(1)
                        if _conc_face_ok(d) and _conc_face_ok(base):
                            pts.append((c, d["ttft_mean_s"] -
                                        base["ttft_mean_s"]))
                        elif d is not None and base is not None:
                            pts.append((c, None))   # ran but failed: break
                            # a rung never scheduled has no point at all --
                            # the line connects straight across its slot
                    qseries.append((_reqlab(n), pts))
                if qseries:
                    # the derived wait goes NEGATIVE at the 1K rung (the
                    # family burst beats the solo barrier wait) -- a
                    # zero-anchored axis renders those markers below the
                    # plot floor; the axis spans the data instead
                    chart(os.path.join(ch, "{}_queue_ctx.svg".format(slug)),
                          "Added first-token wait vs context length "
                          "(derived: ttft_mean(n) - ttft_mean(1))",
                          qseries, "Context length (tokens)",
                          "Added wait (s)", yfmt="{:.1f}", y_from_zero=False,
                          label_all=True, xdomain=(qxd or None))
                    L.append(img("{}_queue_ctx".format(slug),
                                 "Added first-token wait vs context length, one "
                                 "line per concurrency (derived queue+prefill "
                                 "stagger) — {}, {}".format(qshort, cfg["mtp"])))
                    L.append("")
                    qn = qns[-1]
                    qpts = [(c, v) for c, v in qseries[-1][1] if v is not None]
                    if len(qpts) >= 2:
                        (qc1, q1), (qc2, q2) = qpts[0], qpts[-1]
                        L.append("*Interpretation:* the loaded-request stagger "
                                 "grows from +{:.1f} s at {}K to +{:.1f} s at "
                                 "{}K ({} requests) — the context-carrying "
                                 "requests serialize behind each other's "
                                 "prefill.".format(q1, qc1 // 1024, q2,
                                                   qc2 // 1024, qn))
                        L.append("")
            # prefill
            L.append("### Per-user prefill speed")
            L.append("")
            L.append("Rate at which input context is processed before the "
                     "first token. Client-observed (ctx / TTFT at queue ~0); "
                     "the engine-side device rate is higher — the client view "
                     "includes chunk drain and the decode-transition tail. "
                     "The single-request line spans **every measured "
                     "context** (sweep plus solo faces); loaded lines cover "
                     "the contexts the concurrency sweep measured.")
            L.append("")
            rows = []
            pxd = _ctx_axis(fctxs)
            for c in pxd:
                cells = [ctxrow(c)]
                for n in (1, 4, 8):
                    d = conc.get(c, {}).get(n)
                    if _conc_face_ok(d) and d["ttft_mean_s"] > 0:
                        cells.append(f'{c / d["ttft_mean_s"]:.0f}')
                    elif (n == 1 and faces.get(c)
                          and faces[c].get("prefill_tps")):
                        cells.append(f'{faces[c]["prefill_tps"]:.0f}')
                    else:
                        cells.append("-")
                rows.append(cells)
            if rows:
                L.append(md_table(["Context", "prefill @ n1 (tok/s)",
                                   "@ n4", "@ n8"], rows))
                L.append("")
                pseries = []
                for n in (1, 4, 8):
                    pts = []
                    for c in pxd:
                        d = conc.get(c, {}).get(n)
                        if _conc_face_ok(d) and d["ttft_mean_s"] > 0:
                            pts.append((c, c / d["ttft_mean_s"]))
                        elif d is not None or c in conc:
                            pts.append((c, None))   # ran/scheduled, no value
                        # else: rung never scheduled -> connect across
                    if any(p[1] is not None for p in pts):
                        pseries.append((_reqlab(n), pts))
                pseries = _solo_fill_n1(pseries, faces, "prefill_tps")
                if not pseries and good:
                    pseries = [(cfg["mtp"], [(c, faces[c]["prefill_tps"])
                                             if faces.get(c) else (c, None)
                                             for c in cfg["ctxs"]])]
                if pseries:
                    chart(os.path.join(ch, "{}_prefill.svg".format(slug)),
                          "Client-observed prefill rate vs context length (per concurrency level)",
                          pseries, "Context length (tokens)",
                          "Prefill rate (tok/s)", yfmt="{:,.0f}", label_all=True)
                    L.append(img("{}_prefill".format(slug),
                                 "Client-observed prefill rate vs context "
                                 "length, one line per concurrency — {}, "
                                 "{}".format(qshort, cfg["mtp"])))
                    L.append("")
                    pk = max((p for _l, ps in pseries for p in ps
                              if p[1] is not None), key=lambda p: p[1],
                             default=None)
                    if pk is not None:
                        L.append("*Interpretation:* prefill peaks at "
                                 "{:,.0f} tok/s ({}K) and eases as context "
                                 "grows — chunked prefill batches more work "
                                 "per pass at length, trading first-token "
                                 "wait for decode-window protection.".format(
                                     pk[1], pk[0] // 1024))
                        L.append("")
            # ITL
            L.append("### Inter-token latency")
            L.append("")
            itl_pts = []
            for c in cctxs:
                d = conc.get(c, {}).get(1)
                ia = itl_agg(d) if _conc_face_ok(d) else None
                if ia:
                    itl_pts.append((c, ia))
            if itl_pts:
                lo = min(x["p50"] for _, x in itl_pts)
                hi = max(x["p99"] for _, x in itl_pts)
                loc = [c for c, x in itl_pts if x["p50"] == lo][0]
                hic = [c for c, x in itl_pts if x["p99"] == hi][0]
                L.append("Time between consecutive streamed tokens — the "
                         "smoothness of streaming. Solo p50 spans **{:.1f} ms** "
                         "({}K) to {:.1f} ms; the worst observed p99 is "
                         "**{:.0f} ms** ({}K). With MTP one chunk can carry "
                         "multiple accepted tokens, so the perceived stream "
                         "is smoother than the raw chunk gap.".format(lo, loc // 1024,
                            max(x["p50"] for _, x in itl_pts), hi, hic // 1024))
                L.append("")
                chart(os.path.join(ch, "{}_itl.svg".format(slug)),
                      "Inter-token latency vs context length (temperature 0.0, solo)",
                      [("ITL p50", [(c, faces[c]["itl_ms_p50"]) if faces.get(c) else (c, None)
                                    for c in sorted(set(cfg["ctxs"]) | annex_ctxs)]),
                       ("ITL p90", [(c, faces[c]["itl_ms_p90"]) if faces.get(c) else (c, None)
                                    for c in sorted(set(cfg["ctxs"]) | annex_ctxs)]),
                       ("ITL p99", [(c, faces[c]["itl_ms_p99"]) if faces.get(c) else (c, None)
                                    for c in sorted(set(cfg["ctxs"]) | annex_ctxs)])],
                      "Context length (tokens)", "ITL (ms)", yfmt="{:.0f}",
                      label_all=True)
                L.append(img("{}_itl".format(slug),
                             "Inter-token latency vs context length (solo) — "
                             "{}, {}".format(qshort, cfg["mtp"])))
                L.append("")
            # scaling efficiency
            L.append("### Scaling efficiency")
            L.append("")
            L.append("Percentage of ideal linear scaling achieved as "
                     "concurrency rises (100% = n× the concurrency-1 "
                     "throughput with no per-user cost). Real efficiency is "
                     "always lower — the accelerators are shared; high "
                     "efficiency at your target concurrency signals "
                     "headroom. The x-axis keeps the canonical rung ladder "
                     "up to the highest measured context — an empty slot "
                     "marks a rung the concurrency measurements skip.")
            L.append("")
            emeas = {c for c in cctxs
                     if _conc_face_ok(conc.get(c, {}).get(1)) and
                     conc.get(c, {}).get(1, {}).get("agg_tps_wall") and
                     conc[c][1]["agg_tps_wall"] > 0 and any(
                         _conc_face_ok(conc.get(c, {}).get(n))
                         for n in (2, 3, 4, 8))}
            exd = _ctx_axis([c for c in fctxs if emeas and c <= max(emeas)])
            ens = [n for n in (2, 3, 4, 8) if any(
                _conc_face_ok(conc[c].get(n)) and
                _conc_face_ok(conc[c].get(1)) and
                conc[c][1]["agg_tps_wall"] > 0 for c in cctxs)]
            eseries = []
            for n in ens:
                pts = []
                for c in (exd or cctxs):
                    cd = conc.get(c, {})
                    d, base = cd.get(n), cd.get(1)
                    if (_conc_face_ok(d) and _conc_face_ok(base) and
                            base["agg_tps_wall"] > 0):
                        pts.append((c, 100.0 * d["agg_tps_wall"] /
                                    (n * base["agg_tps_wall"])))
                    elif d is not None and base is not None:
                        pts.append((c, None))   # ran but failed: break
                        # a rung never scheduled has no point at all --
                        # the line connects straight across its slot
                eseries.append((_reqlab(n), pts))
            if eseries:
                chart(os.path.join(ch, "{}_eff_ctx.svg".format(slug)),
                      "Scaling efficiency vs context length (aggregate / (n x aggregate-at-1))",
                      eseries, "Context length (tokens)",
                      "Scaling efficiency (%)", yfmt="{:.0f}",
                      y_from_zero=False, label_all=True,
                      xdomain=(exd or None))
                L.append(img("{}_eff_ctx".format(slug),
                             "Scaling efficiency vs context length, one line per "
                             "concurrency — {}, {}".format(qshort, cfg["mtp"])))
                L.append("")
                epts = [(c, v) for c, v in eseries[-1][1] if v is not None]
                if len(epts) >= 2:
                    (ec1, e1), (ec2, e2) = epts[0], epts[-1]
                    L.append("*Interpretation:* efficiency holds at {:.0f}% at "
                             "{}K but falls to {:.0f}% at {}K under {} requests — "
                             "high efficiency signals headroom; a sharp drop "
                             "signals the accelerators are already "
                             "saturated.".format(e1, ec1 // 1024, e2, ec2 // 1024,
                                                 ens[-1]))
                    L.append("")

        # ------------------------------------------------ temperature
        if cfg["temps"] and tfaces and any(tfaces.values()):
            L.append("## Temperature analysis ({})".format(cfg["mtp"]))
            L.append("")
            L.append("Higher sampling temperature lowers draft acceptance "
                     "(tok/step falls), so decode speed drops as sampling "
                     "sharpens — the certified probabilistic drafting keeps "
                     "the target distribution correct at every temperature.")
            L.append("")
            L.append(md_table(
                ["Temp", "TTFT (s)", "Decode (tok/s)", "Tok/step",
                 "ITL p50 (ms)", "ITL p90 (ms)"],
                [[t,
                  "{:.2f}".format(f["ttft_s"]) if f else "-",
                  "{:.1f}".format(f["decode_tps"]) if f else "-",
                  "{:.2f}".format(f["tok_per_step"]) if f else "-",
                  "{:.1f}".format(f["itl_ms_p50"]) if f else "-",
                  "{:.1f}".format(f["itl_ms_p90"]) if f else "-"]
                 for t, f in ((t, tfaces.get(t)) for t in TEMPS)]))
            L.append("")
            bars(os.path.join(ch, "{}_temp_decode.svg".format(slug)),
                 "Decode speed vs sampling temperature (8K context, solo)",
                 ["t{}".format(t) for t in TEMPS], ["decode"],
                 [[tfaces[t]["decode_tps"]] if tfaces.get(t) else [None]
                  for t in TEMPS],
                 "Decode speed (tok/s)", yfmt="{:.0f}", hlines=SPEED_HL)
            L.append(img("{}_temp_decode".format(slug),
                         "Decode speed by sampling temperature — {}".format(cfg["mtp"])))
            L.append("")
            t0f, t1f = tfaces.get("0.0"), tfaces.get("1.0")
            if t0f and t1f and t0f["decode_tps"] > 0:
                L.append("*Interpretation:* decode falls {:.0f}% from t0.0 "
                         "({:.1f} tok/s, {:.2f} tok/step) to t1.0 ({:.1f} "
                         "tok/s, {:.2f} tok/step) — hotter sampling lowers "
                         "draft acceptance, so fewer speculative tokens ride "
                         "each step; the target distribution stays exact at "
                         "every temperature.".format(
                             100 * (1 - t1f["decode_tps"] / t0f["decode_tps"]),
                             t0f["decode_tps"], t0f["tok_per_step"],
                             t1f["decode_tps"], t1f["tok_per_step"]))
                L.append("")
        if t1ok:
            gctx = sorted(set(list(t1ok.keys()) +
                              [c for c in conc if _conc_face_ok(conc[c].get(1))]))
            groups = [f"{c // 1024}K" for c in gctx]
            vals = []
            for c in gctx:
                d0 = conc.get(c, {}).get(1)
                vals.append([d0["per_user_mean_tps"] if _conc_face_ok(d0) else None,
                             t1ok[c]["per_user_mean_tps"] if c in t1ok else None])
            bars(os.path.join(ch, "{}_temp_cmp.svg".format(slug)),
                 "Solo decode speed: temperature 0.0 vs 1.0 (per context)",
                 groups, ["t0.0", "t1.0"], vals, "Decode speed (tok/s)",
                 yfmt="{:.0f}", hlines=SPEED_HL)
            L.append("### Temperature 0.0 vs 1.0 (per context)")
            L.append("")
            L.append(img("{}_temp_cmp".format(slug),
                         "Solo decode speed t0.0 vs t1.0 — {}, {}".format(qshort, cfg["mtp"])))
            L.append("")

        # ------------------------------------------------ results detail
        L.append("## Results — detail tables")
        L.append("")
        # context sweep
        if good:
            mixed_src = len({f["src"] for f in good.values()}) > 1
            t1col = any(c in t1ok for c in good)
            dtl_warm = any(wfaces.values())
            hdr = ["Context", "TTFT (s)"]
            if dtl_warm:
                hdr.append("TTFT warm (s)")
            hdr += ["Prefill (tok/s)", "Decode (tok/s)",
                    "Tok/step", "ITL p50 (ms)", "ITL p90 (ms)", "ITL p99 (ms)"]
            if t1col:
                hdr.append("Decode @ t1.0 (tok/s)")
            rows = []

            def _ff(v, fmt):
                # r139-sourced rows can carry None fields (tok_per_step)
                return fmt.format(v) if v is not None else "-"
            for c in _ctx_axis(fctxs):
                f = faces.get(c)
                w = wfaces.get(c)
                r = [ctxrow(c),
                     _ff(f["ttft_s"], "{:.2f}") if f else "-"]
                if dtl_warm:
                    r.append(_ff(w["ttft_s"], "{:.2f}") if w else "-")
                r += [
                     (_fmt_comma(f["prefill_tps"])
                      if f and f["prefill_tps"] is not None else "-"),
                     _ff(f["decode_tps"], "{:.1f}") if f else "-",
                     _ff(f["tok_per_step"], "{:.2f}") if f else "-",
                     _ff(f["itl_ms_p50"], "{:.1f}") if f else "-",
                     _ff(f["itl_ms_p90"], "{:.1f}") if f else "-",
                     _ff(f["itl_ms_p99"], "{:.1f}") if f else "-"]
                if t1col:
                    d1 = t1.get(c)
                    r.append("{:.1f}".format(d1["per_user_mean_tps"])
                             if _conc_face_ok(d1) else "-")
                rows.append(r)
            L.append("### Context sweep (solo, temperature 0.0)")
            L.append("")
            L.append(md_table(hdr, rows))
            L.append("")
            if mixed_src:
                L.append("*Rows sourced from the r240b/r240c concurrency-1 "
                         "faces where no r240 solo face exists (same "
                         "cold-prefill measurement).*")
                L.append("")
        # concurrency tables
        for c in _ctx_axis(cctxs):
            cds = conc.get(c, {})
            ns = sorted(cds)
            if not ns:
                L.append("### Concurrency sweep — {} context (temperature 0.0)".format(ctxrow(c)))
                L.append("")
                L.append("> Not measured at this rung — no concurrency "
                         "faces were scheduled here on this boot; the slot "
                         "stays visible between its measured neighbors.")
                L.append("")
                continue
            base = cds.get(1)
            base_agg = base["agg_tps_wall"] if _conc_face_ok(base) else None
            rows = []
            for n in ns:
                d = cds[n]
                if not d or d.get("n_fail", 0):
                    rows.append([n, "-",
                                 f'FACE_FAIL ({d.get("n_fail", "?")})'] +
                                ["-"] * 6)
                    continue
                ia = itl_agg(d) or {}
                eff = ("%.0f%%" % (100 * d["agg_tps_wall"] / (n * base_agg))
                       if base_agg else "-")
                rows.append([n,
                             ttft_fmt(d["ttft_mean_s"]), ttft_fmt(d["ttft_max_s"]),
                             "{:.1f}".format(d["per_user_mean_tps"]),
                             "{:.1f}".format(d["per_user_min_tps"]),
                             "{:.0f}".format(d["agg_tps_wall"]), eff,
                             "{:.1f}".format(ia.get("p50", float("nan"))),
                             "{:.1f}".format(ia.get("p90", float("nan")))])
            L.append("### Concurrency sweep — {} context (temperature 0.0)".format(ctxrow(c)))
            L.append("")
            L.append(md_table(["Concurrency", "TTFT mean (s)", "TTFT max (s)",
                               "Per-user mean (tok/s)", "Per-user worst (tok/s)",
                               "Aggregate (tok/s)", "Scaling eff.",
                               "ITL p50 med (ms)", "ITL p90 max (ms)"], rows))
            L.append("")
        if cctxs:
            L.append("*Scaling eff. = aggregate / (n x aggregate-at-1): 100% = "
                     "perfect linear scaling. ITL p50 med = median of "
                     "per-request p50s; ITL p90 max = worst user. Aggregate "
                     "is wall-clock (n x 600 tokens / wall) and includes the "
                     "slowest-user tail.*")
            L.append("")

    # ------------------------------------------------ 128K annex (in-report)
    # data-gated: an annex cell not banked in these banks (the old-bank
    # oracle) renders nothing here -- its story then lives in the
    # top-level control section below.
    ax = cfg.get("annex")
    ax_rendered = False
    if ax and outcome(banks, ax["cell"]) != "MISSING":
        acell = ax["cell"]
        axml = 131072
        if "ARC_MAXLEN=" in ax.get("env", ""):
            axml = int(ax["env"].split("ARC_MAXLEN=")[1].split()[0])
        actxs = conc_ctxs(b139, acell)
        aconc = {c: {n: load_conc(b139, acell, c, n)
                     for n in conc_concs(b139, acell, c)} for c in actxs}
        apool, apool_src = pool_of(banks, acell)
        aoc = outcome(banks, acell)
        aany = any(_conc_face_ok(d) for cd in aconc.values()
                   for d in cd.values())
        ax_rendered = True
        L.append("## {}K annex — max_model_len {}".format(axml // 1024, axml))
        L.append("")
        L.append("Raising the certified gemma maxlen (40960) to {} is a "
                 "KV-headroom question. {} — the boot below is its own cell "
                 "(`{}`, outcome `{}`). Its measurements are merged into the "
                 "tables and charts above (the executive summary notes the "
                 "provenance); the same-contexts table below quantifies both "
                 "boots' agreement, and the pools differ — this section "
                 "holds the boot record.".format(axml, ax["blurb"].capitalize()
                                                 if ax["blurb"][0].islower()
                                                 else ax["blurb"], acell, aoc))
        if R287:
            L.append(("*Provenance note (r287): the solo gold + warm points "
                      "merged into the tables above are the completion "
                      "bank's faces for this annex cell; the concurrency "
                      "grids in this section "
                      + ("are the r288 conc battery's re-measurement"
                         if era31(banks, acell)
                         else "ride the r240c bank "
                              "(the pre-completion record, pending "
                              "the r288 conc battery)")
                      + ".*")
                     if CURRENT else
                     "*Era note (r287): the solo gold + warm points merged "
                     "into the tables above are the completion bank's "
                     "cert31 faces for this annex cell; the concurrency "
                     "grids in this section "
                     + ("are the r288 conc battery's cert31 re-measurement "
                        "on the certified image"
                        if era31(banks, acell)
                        else "ride the r240c bank "
                             "(cert28-era) until the r288 conc battery "
                             "re-measures them on the certified image")
                     + ".*")
        L.append("")
        ctrl = ax.get("control")
        if ctrl:
            coc = outcome(banks, ctrl)
            cpool, _cs = pool_of(banks, ctrl)
            L.append("The 8-bit control (`{}`) ran the 128K posture at "
                     "8-bit weights and refused{} — the refusal is banked "
                     "with its serve log and is the capacity boundary "
                     "itself; only the 4-bit weight budget buys the "
                     "128K pool.".format(
                         ctrl, (" (outcome `{}`, pool not parseable)".format(coc)
                                if not cpool else
                                " (outcome `{}`)".format(coc))))
            L.append("")
        L.append(md_table(["Field", "Value"], [
            ["Posture", "this lane + `ARC_MAXLEN=131072`"],
            ["KV pool (annex boot)",
             "{:,} tokens ({})".format(apool, apool_src) if apool
             else "not parsed"],
            ["Contexts measured", ", ".join(f"{c // 1024}K" for c in actxs)
             or "-"],
            ["Cell outcome", aoc]]))
        L.append("")
        if aany:
            ans_all = sorted({n for cd in aconc.values() for n in cd})
            aspd = _conc_ctx_series(aconc, actxs, ans_all, "per_user_mean_tps")
            chart(os.path.join(ch, "{}_annex_speed.svg".format(slug)),
                  "Annex: per-user speed vs context length (1-{} concurrent requests)".format(
                      max(ans_all)),
                  aspd, "Context length (tokens)",
                  "Per-user mean speed (tok/s)", yfmt="{:.0f}",
                  hlines=SPEED_HL, label_all=True)
            L.append(img("{}_annex_speed".format(slug),
                         "Annex per-user speed vs context length, one line per "
                         "concurrency — {}".format(qshort)))
            L.append("")
            atts = _conc_ctx_series(aconc, actxs, ans_all, "ttft_mean_s")
            chart(os.path.join(ch, "{}_annex_ttft.svg".format(slug)),
                  "Annex: time to first token vs context length (1-{} concurrent requests)".format(
                      max(ans_all)),
                  atts, "Context length (tokens)", "TTFT mean per user (s)",
                  yfmt="{:.1f}", hlines=TTFT_HL, label_all=True)
            L.append(img("{}_annex_ttft".format(slug),
                         "Annex TTFT vs context length, one line per "
                         "concurrency — {}".format(qshort)))
            L.append("")
            atop, _at = _ctx_edge(aconc, actxs, "per_user_mean_tps", _pick_n1)
            abot, abn = _ctx_edge(aconc, actxs, "per_user_mean_tps", _pick_nmax)
            amaxn = max(abn.values()) if abn else 0
            band_chart(os.path.join(ch, "{}_annex_range_speed.svg".format(slug)),
                       "Annex: per-user speed range across context length (band = measured envelope)",
                       atop, abot, "single request (top edge)",
                       "{} requests (bottom edge)".format(amaxn)
                       if amaxn > 1 else "loaded floor (bottom edge)",
                       "Context length (tokens)", "Per-user speed (tok/s)",
                       yfmt="{:.0f}", hlines=SPEED_HL)
            L.append(img("{}_annex_range_speed".format(slug),
                         "Annex per-user speed range — the band every "
                         "deployment concurrency lands in ({})".format(qshort)))
            L.append("")
            attb, _atb = _ctx_edge(aconc, actxs, "ttft_mean_s", _pick_n1)
            attt, attn = _ctx_edge(aconc, actxs, "ttft_max_s", _pick_nmax)
            atmaxn = max(attn.values()) if attn else 0
            band_chart(os.path.join(ch, "{}_annex_range_ttft.svg".format(slug)),
                       "Annex: time-to-first-token range across context length (band = measured envelope)",
                       attt, attb,
                       "{} requests, worst user (top edge)".format(atmaxn)
                       if atmaxn > 1 else "loaded ceiling (top edge)",
                       "single request (bottom edge)",
                       "Context length (tokens)", "TTFT (s)",
                       yfmt="{:.1f}", hlines=TTFT_HL)
            L.append(img("{}_annex_range_ttft".format(slug),
                         "Annex TTFT range: single request (bottom) to worst "
                         "user at max concurrency (top) — {}".format(qshort)))
            L.append("")
        # the 131072 point: faces + capacity + interpretation
        if 131072 in aconc:
            cd = {n: d for n, d in aconc[131072].items() if _conc_face_ok(d)}
            cap128 = apool // (131072 + OVERHEAD) if apool else None
            rows = []
            for n in sorted(aconc[131072]):
                d = aconc[131072][n]
                rows.append([_reqlab(n),
                             ttft_fmt(d["ttft_mean_s"]) if _conc_face_ok(d) else "-",
                             "{:.1f}".format(d["per_user_mean_tps"])
                             if _conc_face_ok(d) else "-",
                             "{:.0f}".format(d["agg_tps_wall"])
                             if _conc_face_ok(d) else "-"])
            t1f = load_conc(b139, acell, 131072, 1, "1.0")
            if _conc_face_ok(t1f):
                rows.append(["1 request (t1.0)",
                             ttft_fmt(t1f["ttft_mean_s"]),
                             "{:.1f}".format(t1f["per_user_mean_tps"]),
                             "{:.0f}".format(t1f["agg_tps_wall"])])
            L.append("### The 131072-token point")
            L.append("")
            L.append(md_table(["Face (131K)", "TTFT mean (s)",
                               "Per-user (tok/s)", "Aggregate (tok/s)"], rows))
            L.append("")
            captxt = ("{} full-length sessions (pool {:,} // 131072 + 664)"
                      .format(cap128, apool) if cap128 is not None
                      else "pool not parsed")
            L.append("A full-length session occupies ctx + 664 tokens, so "
                     "this boot holds **{}**; the sweep measured {} at "
                     "131072 — higher concurrencies exceed the pool by "
                     "design and are banked as `KV_CAP` rows, not "
                     "failures.".format(
                         captxt, " and ".join(_reqlab(n) for n in sorted(cd))
                         or "no green faces"))
            L.append("")
            d1 = cd.get(1)
            if d1:
                ref = aconc.get(32768, {}).get(1)
                reftxt = ""
                if _conc_face_ok(ref) and ref["per_user_mean_tps"] > 0:
                    reftxt = (" — {:.0f}% of the 32K figure; the cost of "
                              "128K is KV residency and prefill, not "
                              "decode".format(
                                  100 * d1["per_user_mean_tps"]
                                  / ref["per_user_mean_tps"]))
                L.append("*Interpretation:* a single 128K request streams "
                         "{:.1f} tok/s with a {} first-token wait{} — cold "
                         "prefill of the whole prompt dominates; interactive "
                         "turns on cached prefixes pay only the new "
                         "tokens.".format(
                             d1["per_user_mean_tps"],
                             ttft_fmt(d1["ttft_mean_s"]), reftxt))
                L.append("")
        # same-context delta vs the main boot
        shared = [c for c in actxs if c in conc
                  and any(_conc_face_ok(d) for d in conc[c].values())]
        if shared:
            drows = []
            for c in shared:
                m1, a1 = conc[c].get(1), aconc[c].get(1)
                m8, a8 = conc[c].get(8), aconc[c].get(8)
                drows.append([
                    ctxrow(c),
                    "{:.1f}".format(m1["per_user_mean_tps"])
                    if _conc_face_ok(m1) else "-",
                    "{:.1f}".format(a1["per_user_mean_tps"])
                    if _conc_face_ok(a1) else "-",
                    ttft_fmt(m1["ttft_mean_s"]) if _conc_face_ok(m1) else "-",
                    ttft_fmt(a1["ttft_mean_s"]) if _conc_face_ok(a1) else "-",
                    "{:.1f}".format(m8["per_user_mean_tps"])
                    if _conc_face_ok(m8) else "-",
                    "{:.1f}".format(a8["per_user_mean_tps"])
                    if _conc_face_ok(a8) else "-"])
            L.append("### Same contexts, both boots")
            L.append("")
            L.append(md_table(["Context", "solo speed, maxlen 40960",
                               "solo speed, 131072", "TTFT, 40960",
                               "TTFT, 131072", "@8 speed, 40960",
                               "@8 speed, 131072"], drows))
            L.append("")
            pairs = [(m["per_user_mean_tps"], a["per_user_mean_tps"])
                     for c in shared
                     for m, a in ((conc[c].get(1), aconc[c].get(1)),)
                     if _conc_face_ok(m) and _conc_face_ok(a)]
            if pairs:
                worst = max(abs(m - a) / max(m, 1e-9) for m, a in pairs)
                L.append("Two boots, one lane: the shared contexts agree "
                         "within {:.0f}% on solo speed (worst relative "
                         "delta) — the maxlen change costs nothing at short "
                         "context; what it buys is the 128K point "
                         "above.".format(100 * worst))
                L.append("")
        L.append("> **Prompt-budget rule (banked).** The API server enforces "
                 "prompt + max_tokens <= max_model_len — the completion "
                 "budget counts — and gemma's tokenizer round-trip inflates "
                 "decoded text ~1.026x. The annex faces size the server-side "
                 "prompt budget as ctx - max_tokens - 64 (`p139_conc.py` v2, "
                 "verify-and-trim); the boundary probes are banked in the "
                 "r240c bank (`p140_probe_gm4x_probe_b131000.json` = the "
                 "server stating the rule verbatim).")
        L.append("")
        L.append("### Annex invocation (byte-exact)")
        L.append("")
        L.append(config_block(dict(cfg, cell=acell, ctxs=ax["ctxs"],
                                   env=ax["env"]), date))
        L.append("")

    # ------------------------------------------------ 128K control (refused)
    ctl = cfg.get("control")
    if ctl and not ax_rendered:            # the annex renders its own control
        coc = outcome(banks, ctl["cell"])
        cpool, _cs = pool_of(banks, ctl["cell"])
        if "OK" in coc:
            body = ("banked outcome `{}` — the control booted and is "
                    "reported in its own right".format(coc))
        else:
            body = ("outcome `{}` — 8-bit weights leave no KV headroom for "
                    "a full 128K session; the refusal is the capacity "
                    "boundary itself, banked with its serve log in the r240c "
                    "bank".format(coc))
        L.append("## 128K control — {}".format(
            "measured" if "OK" in coc else "refused"))
        L.append("")
        L.append("The same `ARC_MAXLEN=131072` posture on this lane's "
                 "weights (cell `{}`, pool {}): {}. The 4-bit lane carries "
                 "the 128K annex instead: "
                 "[gemma-4-31b-mxfp4](gemma-4-31b-mxfp4.md).".format(
                     ctl["cell"],
                     "{:,} tokens".format(cpool) if cpool else "not parsed",
                     body))
        L.append("")
        L.append("### Control invocation")
        L.append("")
        L.append(config_block(dict(cfg, cell=ctl["cell"], ctxs=ctl["ctxs"],
                                   env=ctl["env"]), date))
        L.append("")

    # ------------------------------------------------ configuration
    L.append("## Configuration (copy & run on your own hardware)")
    L.append("")
    L.append(config_block(cfg, date))
    L.append("")

    # ------------------------------------------------ test parameters
    L.append("## Test parameters")
    L.append("")
    L.append("- Context lengths: {} tokens (prompt + template) — the "
             "full ladder this report covers, annex rungs included. Solo "
             "faces: concurrency 1, 600 output tokens, `ignore_eos`.".format(", ".join(f"{c // 1024}K" for c in fctxs)))
    if conc:
        L.append("- Concurrency sweeps: {} at contexts {} — barrier-started "
                 "simultaneous requests, 600 output tokens each, temperature "
                 "0.0, plus one temperature-1.0 solo face per context.".format("/".join(str(n) for n in CONCS),
                  ", ".join(f"{c // 1024}K" for c in cctxs)))
    if cfg["temps"]:
        L.append("- Temperature sweep (MTP acceptance): {} at 8K context.".format(", ".join(TEMPS)))
    if R287:
        L.append("- Prompts: seeded random-token contexts, unique per face and "
                 "per request slot (`p138_face.py` / `p139_conc.py`, tag-seeded) "
                 "— every GOLD face is a cold prefill (no prefix-cache hits); "
                 "the WARM twins are the byte-identical re-sends that "
                 "measure the prefix-cached path (hit-proved by the "
                 "/metrics counter deltas banked in each face JSON).")
    else:
        L.append("- Prompts: seeded random-token contexts, unique per face and "
                 "per request slot (`p138_face.py` / `p139_conc.py`, tag-seeded) "
                 "— every face is a cold prefill (no prompt-cache hits).")
    L.append("- Client-side timing on the rig loopback; TTFT includes the "
             "full engine prefill window (at c=1 queue wait ~0; at c=N the "
             "TTFT spread IS the queue+prefill stagger).")
    L.append("")

    # ------------------------------------------------ notes
    L.append("## Notes")
    L.append("")
    L.append("- Per-user speed = output tokens / decode window (spec-decode "
             "aware; with MTP one stream chunk carries multiple accepted "
             "tokens). Aggregate = n x 600 tokens / wall clock.")
    L.append("- The r240b 1K t0.0 face runs first after the boot warmup at a "
             "cold spec-verify batch shape — its acceptance (2.8 tok/step) "
             "sits below the family norm (3.8 at 8K); the 8K/32K faces are "
             "the steady reference. Temperature comparisons are within-harness "
             "(r240 sweep vs r240b faces, both reported).")
    L.append("- Prefill rate is the client-observed ctx/TTFT; the engine-side "
             "device rate (P6.36 decomposition) is ~2.1–2.9k tok/s at fp8 — "
             "the client view includes chunk drain and the decode-transition "
             "tail.")
    L.append("- Metric definitions, UX bands, use-case thresholds and the "
             "honest-limits statement: [METHODOLOGY.md](METHODOLOGY.md).")
    if R287:
        c31 = conc31_banks(banks)
        conc_txt = ("`results/2026-11-24-p647-r240b-conc/`, "
                    "`results/2026-11-25-p647-r241-mxkv-lmcfree/` "
                    "(concurrency faces, cert28-era pending the r288 conc "
                    "battery)")
        if c31:
            conc_txt = (", ".join("`{}`".format(bank_ref(b)) for b in c31)
                        + (" (the conc-completion battery: cert31 conc "
                           "grids — gemma half r288, qwen half r290) plus "
                           if not CURRENT else
                           " (the conc-completion battery: the conc "
                           "grids — gemma half r288, qwen half r290) plus ")
                        + "the superseded cert28 conc banks "
                          "`results/2026-11-24-p647-r240b-conc/`, "
                          "`results/2026-11-25-p647-r241-mxkv-lmcfree/` "
                          "(historical record)")
        annex_txt = ""
        if has_annex:
            annex_txt = (" and `results/2026-11-24-p647-r240c-gemma128k/` "
                         "({} annex conc grids{})".format(
                             annex_k,
                             (", " + ("cert31" if era31(banks, cfg["annex"]["cell"])
                                      else "cert28-era"))
                             if not CURRENT else ""))
        L.append("- Banks: `results/2026-11-29-p649-r287-complete/` "
                 "(r287, the completion bank: solo gold + warm twins, "
                 "per-boot master env census), "
                 "`results/2026-11-24-p647-r240-reports/` (r240 solo + "
                 "temperature faces), " + conc_txt + annex_txt
                 + "; tools `tools/ar/p138/p138_face.py`, "
                   "`tools/ar/p139/p139_conc.py`.")
    else:
        L.append("- Banks: `results/2026-11-24-p647-r240-reports/` (solo + temperature "
                 "faces, r240) and `results/2026-11-24-p647-r240b-conc/` (concurrency "
                 "faces, r240b){}; tools `tools/ar/p138/p138_face.py`, "
                 "`tools/ar/p139/p139_conc.py`.".format(
                     " and `results/2026-11-24-p647-r240c-gemma128k/` ({} annex)"
                     .format(annex_k) if has_annex else ""))
    L = drop_missing_imgs(L, out)
    with open(os.path.join(out, slug + ".md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")


# ------------------------------------------------------------- KV report

def r287_solo_ladder(b138, cell):
    """The completion bank's full solo ladder for a lane (completion
    law): sorted [(ctx, gold_face|None, warm_face|None)] over every
    banked rung (glob-discovered, so the rung set is what the battery
    measured, not what a static list predates). Empty when the
    completion bank holds the lane at all (flag-off or absent)."""
    if not (R287 and b138 and b138.ok):
        return []
    out = []
    for p in sorted(glob.glob(os.path.join(
            b138.path or "", cell,
            "p138_face_{}_c*_t0.0.json".format(cell)))):
        m = re.search(r"_c(\d+)_t0\.0\.json$", p)
        if not m:
            continue
        c = int(m.group(1))
        out.append((c, ctx_face(b138, cell, c), warm_face(b138, cell, c)))
    return out


def _r287_ladder_section(banks, lanes, L):
    """Render the completion-ladder section (flag-on + data-gated):
    per MX lane, the full banked rung set as solo gold + warm rows.
    Appends the section when any lane carries a completion-bank
    ladder; returns the (possibly extended) line list."""
    b138 = banks[0] if banks else None
    rows = []
    for lab, cell in lanes:
        for c, f, w in r287_solo_ladder(b138, cell):
            rows.append([lab, "{}K".format(c // 1024),
                         ttft_fmt(f["ttft_s"]) if f else "-",
                         "{:.1f}".format(f["decode_tps"]) if f else "-",
                         ttft_fmt(w["ttft_s"]) if w else "-",
                         ("hit" if w["cache_hit"] else "miss")
                         if w else "-"])
    if not rows:
        return L
    if lanes31(banks, lanes):
        era_txt = (("This is the current-era ladder; the concurrency "
                    "grids in the sections above are the {} conc "
                    "battery's cert31 re-measurement."
                    .format(era_tag(banks, lanes[0][1])))
                   if not CURRENT else
                   ("This is the current ladder; the concurrency "
                    "grids in the sections above are the {} conc "
                    "battery's re-measurement."
                    .format(era_tag(banks, lanes[0][1]))))
    else:
        era_txt = ("This is the current-era ladder; the concurrency "
                   "grids in the sections above ride the r241/r240b-era "
                   "banks until the r288 conc battery re-measures them "
                   "on cert31.")
    L += [("## The r287 completion ladder — solo gold + warm (cert31)"
           if not CURRENT else
           "## The r287 completion ladder — solo gold + warm"),
          "",
          "The completion law re-measured the MX lanes as full SOLO "
          "ladders on the certified image: every banked rung as a gold "
          "cold face plus its byte-identical prefix-cached warm twin "
          "(the /metrics counter deltas banked in each face JSON prove "
          "the hit). " + era_txt,
          "",
          md_table(["Lane", "Context", "TTFT gold (s)", "Decode gold (tok/s)",
                    "TTFT warm (s)", "Cache proof"], rows),
          ""]
    return L


def in_completion_bank(banks, cell):
    """True when the completion bank (argv[1] under P139_R287) holds the
    cell -- i.e. the cell was re-measured by the r287 battery on the
    certified image."""
    return bool(R287 and banks and banks[0].ok
                and os.path.isdir(os.path.join(banks[0].path or "", cell)))


def _kv_lane_ctxs(banks, cell, dflt):
    """Per-lane rung set for the KV tables and charts (r315): under
    P139_R287 a lane the completion bank re-measured renders EVERY
    banked rung (glob-discovered -- the rung set is what the battery
    measured, the per-lane ladder law of METHODOLOGY.md), not the
    historical two-rung snapshot; every other lane (legacy refusal
    lanes, unbanked cells) keeps the snapshot ctxs. Flag-off returns
    dflt unchanged (the law-10 byte oracle)."""
    if R287 and in_completion_bank(banks, cell):
        xs = sorted({c for c, _f, _w in r287_solo_ladder(banks[0], cell)})
        if xs:
            return xs
    return list(dflt)


def _chart_ctxs(banks, entries, dflt=(8192, 32768)):
    """Rung axis for the KV-dtype snapshot charts (r315): under
    P139_R287 the sorted union of every lane's _kv_lane_ctxs set, so
    the charts carry every banked rung the table renders; flag-off
    keeps the historical 8K/32K pair (law 10)."""
    if not R287:
        return list(dflt)
    xs = set()
    for _dt, cell, _n in entries:
        xs.update(_kv_lane_ctxs(banks, cell, dflt))
    return sorted(xs)


def kv_solo_face(banks, cell, cv):
    """Solo face for a KV-table/chart cell. banks[0] first (the r287
    completion bank under the flag); a miss falls through the later
    banks in argv order so the refusal cells (kvfp8/kvauto131/kve5m2)
    keep their measured values when the completion bank displaces the
    legacy solo bank at banks[0]. MX_KV_QWEN cells never fall through:
    their legacy solo faces are the LMC-forced r240 postures (the
    owner-bank law) -- under the flag a rung the completion bank missed
    is an honest gap, not a fallback to confounded bytes. Flag-off is
    byte-identical to the historical banks[0]-only read."""
    f = ctx_face(banks[0], cell, cv)
    if f is not None or not R287 or cell in MX_KV_QWEN:
        return f
    for b in banks[1:]:
        f = ctx_face(b, cell, cv)
        if f is not None:
            return f
    return None


def _kv_solo_rows(banks, entries, ctxs, src139):
    """Shared row builder for the KV-dtype tables: solo + (r139 conc
    where the cell is an r139 cell). Returns (rows, warm_col).

    Under P139_R287 the completion bank (banks[0]) owns the SOLO columns
    of every cell it re-measured: the gold cold face for TTFT/decode/
    ITL, its warm twin in the table-wide warm column. A re-measured
    cell with no face at a rung renders an honest dash there (the rung
    genuinely cannot serve on the era's posture -- gkv_m8 at 128K is
    the maxlen refusal class), never a fallback to older-era bytes; a
    src139 cell the completion bank does not hold (gkv_auto16) keeps
    its historical conc reads. The @ c8 columns keep their historical
    owner banks under the flag as well: the conc grids stay r241/r240b-
    era until the r288 conc battery re-measures them (the era prose in
    the surrounding section labels this)."""
    b138, b139 = banks[0], banks[1:]
    warm_col = any(in_completion_bank(banks, cell) and src139(cell)
                   for _dt, cell, _n in entries)
    rows = []
    for dt, cell, note in entries:
        pool, pool_src = pool_of(banks, cell) if src139(cell) else \
            POOL_FACTS.get(cell, (None, ""))
        for cv in _kv_lane_ctxs(banks, cell, ctxs):
            core = None
            wv = "-"
            if src139(cell):
                d1 = load_conc(b139, cell, cv, 1)
                d8 = load_conc(b139, cell, cv, 8)
                ia = itl_agg(d1) if _conc_face_ok(d1) else {}
                if in_completion_bank(banks, cell):
                    sf = ctx_face(b138, cell, cv)
                    wf = warm_face(b138, cell, cv)
                    if sf is None:
                        core = [dt, f"{cv // 1024}K", "-", "-", "-", "-", "-",
                                _fmt_comma(pool) if pool else "-", note]
                        wv = "-"
                    else:
                        core = [dt, f"{cv // 1024}K",
                                ttft_fmt(sf["ttft_s"]),
                                "{:.1f}".format(sf["decode_tps"]),
                                ("{:.0f}".format(d8["agg_tps_wall"]))
                                if _conc_face_ok(d8) else "-",
                                ("{:.1f}".format(d8["per_user_mean_tps"]))
                                if _conc_face_ok(d8) else "-",
                                "{:.1f}".format(sf["itl_ms_p50"]),
                                _fmt_comma(pool) if pool else "-", note]
                        wv = ttft_fmt(wf["ttft_s"]) if wf else "-"
                elif d1 is None and d8 is None:
                    core = [dt, f"{cv // 1024}K", "-", "-", "-", "-", "-",
                            _fmt_comma(pool) if pool else "-", note]
                else:
                    core = [dt, f"{cv // 1024}K",
                            ttft_fmt(d1["ttft_mean_s"]) if _conc_face_ok(d1) else "-",
                            "{:.1f}".format(d1["per_user_mean_tps"]) if _conc_face_ok(d1) else "-",
                            ("{:.0f}".format(d8["agg_tps_wall"])) if _conc_face_ok(d8) else "-",
                            ("{:.1f}".format(d8["per_user_mean_tps"])) if _conc_face_ok(d8) else "-",
                            "{:.1f}".format(ia.get("p50", float("nan"))) if ia else "-",
                            _fmt_comma(pool) if pool else "-", note]
            else:
                f = kv_solo_face(banks, cell, cv)
                if f is None:
                    core = [dt, f"{cv // 1024}K", "-", "-", "-", "-", "-",
                            _fmt_comma(pool) if pool else "-", note]
                else:
                    core = [dt, f"{cv // 1024}K",
                            ttft_fmt(f["ttft_s"]), "{:.1f}".format(f["decode_tps"]),
                            "-", "-", "{:.1f}".format(f["itl_ms_p50"]),
                            _fmt_comma(pool) if pool else "-", note]
            if warm_col:
                rows.append(core[:3] + [wv] + core[3:])
            else:
                rows.append(core)
    return rows, warm_col


# The MX KV lanes on each model (standing directive 2026-11-24: MX KV
# coverage on BOTH models, concurrency {1,2,4,8}).
MX_Q_CELLS = [("mxfp4", "kvm4"), ("mxfp8", "kvm8"), ("mxk8v4", "kvmk")]
MX_G_CELLS = [("mxfp4", "gkv_m4"), ("mxfp8", "gkv_m8"), ("mxk8v4", "gkv_mk")]
# qwen MX-KV cells whose r138 solo faces ran the r240b LMC-forced
# posture (same $QF8 defect; WARN in all three banked boots) — solo
# backfill is forbidden for these lanes; conc faces only.
MX_KV_QWEN = {"kvm4", "kvm8", "kvmk"}


def _mx_conc_lines(b139, lanes, ctxs, model, refusal_note=""):
    """Per-lane concurrency tables for the MX KV lanes: every banked n
    (the r240b grid = {1,2,4,8} + t1.0 solos) per lane per ctx. A
    (lane, ctx) pair whose banked faces ALL carry zero served requests
    (connection-refused artifacts from a decode-refusal or an earlier
    engine death) renders into one refusal-summary table instead of an
    all-dash concurrency table; the per-n tables below carry only pairs
    with at least one real face. Returns the line list."""
    lines, refused = [], []
    for lab, cell in lanes:
        for cv in ctxs:
            ns = conc_concs(b139, cell, cv)
            if not ns:
                continue
            faces = [load_conc(b139, cell, cv, n) for n in ns]
            if not any(_conc_face_ok(d) for d in faces):
                refused.append((lab, cv, conc_face_count(b139, cell, cv)))
                continue
            base = load_conc(b139, cell, cv, 1)
            base_agg = base["agg_tps_wall"] if _conc_face_ok(base) else None
            rows = []
            for n, d in zip(ns, faces):
                if not _conc_face_ok(d):
                    rows.append([n, "-", "-"] + ["-"] * 5)
                    continue
                ia = itl_agg(d) or {}
                rows.append([n, ttft_fmt(d["ttft_mean_s"]), ttft_fmt(d["ttft_max_s"]),
                             "{:.1f}".format(d["per_user_mean_tps"]),
                             "{:.1f}".format(d["per_user_min_tps"]),
                             "{:.0f}".format(d["agg_tps_wall"]),
                             ("%.0f%%" % (100 * d["agg_tps_wall"] / (n * base_agg))
                              if base_agg else "-"),
                             "{:.1f}".format(ia.get("p90", float("nan")))])
            lines.append("### `{}` — {} — {}K context".format(lab, model, cv // 1024))
            lines.append("")
            lines.append(md_table(["Conc", "TTFT mean (s)", "TTFT max (s)",
                                   "Per-user mean", "Per-user worst", "Aggregate (tok/s)",
                                   "Scaling eff.", "ITL p90 max (ms)"], rows))
            lines.append("")
    if refused:
        lines.append("### Lane/ctx pairs with banked faces but zero served "
                     "requests")
        lines.append("")
        short = (refusal_note.split(":")[0] if refusal_note
                 else "banked, zero served")
        lines.append(md_table(["Lane", "Context (K)", "Banked faces",
                               "Outcome"],
                               [[lab, cv // 1024, n, short]
                                for lab, cv, n in refused]))
        lines.append("")
        if refusal_note:
            lines.append("Outcome detail: {}.".format(
                refusal_note[0].lower() + refusal_note[1:]
                if refusal_note[0].isupper() else refusal_note))
            lines.append("")
    return lines


def _mx_conc_charts(b139, lanes, ctxs, ch, model, fname, L):
    """Aggregate-vs-concurrency bars per ctx: groups = the conc rungs,
    one series per MX lane (the {1,2,4,8} ladder as a picture)."""
    for cv in ctxs:
        groups, values = [], []
        for n in (1, 2, 4, 8):
            row = []
            for _lab, cell in lanes:
                d = load_conc(b139, cell, cv, n)
                row.append(d["agg_tps_wall"] if _conc_face_ok(d) else None)
            groups.append("c{}".format(n))
            values.append(row)
        nm = "{}_{:d}k".format(fname, cv // 1024)
        bars(os.path.join(ch, nm + ".svg"),
             "MX KV aggregate vs concurrency — {} {}K (t0)".format(model, cv // 1024),
             groups, [lab for lab, _c in lanes], values,
             "Aggregate (tok/s)", yfmt="{:.0f}")
        if os.path.isfile(os.path.join(ch, nm + ".svg")):
            L.append(img(nm, "MX KV aggregate vs concurrency — {} — {}K ctx "
                             "(a missing bar is a banked refusal, KV_CAP "
                             "point, or banked engine-death face — never "
                             "unmeasured coverage)".format(model, cv // 1024)))
            L.append("")


def kv_report(banks, out, date):
    b138, b139 = banks[0], banks[1:]
    ch = os.path.join(out, "charts")
    engine_row = "vLLM v0.30.0 — vllm-arc {}, TP2".format(IDENT_IMG)
    if R287 and CERT32:
        # the cert32 provenance clause: capture bank = cert31, the
        # re-validation = the cert32 battery's inherited-legs GREEN
        engine_row += (" (capture provenance — re-validated GREEN on the"
                       " current release's battery, inherited legs; the"
                       " release's only engine delta is default-silent)"
                       if CURRENT else
                       " (capture provenance; re-validated GREEN on cert32"
                       " — default-silent delta, the battery's inherited"
                       " legs GREEN)")
    L = ["# Qwen3.8-27B FP8 — KV-cache dtype comparison "
         "(FP8 versus MX KV and TurboQuant)",
         "",
         md_table(["Field", "Value"], [
             ["Model", "Qwen3.8-27B FP8 + MTP k3 (the certified posture)"],
             ["Knob", "`ARC_KVDTYPE` in `tools/serve_arc_b70.sh` (default "
                      "`fp8_e4m3`) → `--kv-cache-dtype`"],
             ["Menu", "fp8_e4m3 · fp8 · auto (fp16 KV) · mxfp4 · mxfp8 · "
                      "mxk8v4 (MX KV, native) · turboquant_k8v4 · "
                      "turboquant_4bit_nc · turboquant_k3v4_nc · "
                      "turboquant_3bit_nc"],
             ["Faces", ("r287: full solo gold + warm ladders"
                        + (" on cert31" if not CURRENT else "")
                        + " (qf3 + every MX lane, every banked rung "
                        "1K-128K as the battery measured; the legacy "
                        "probe lanes keep their r240"
                        + ("-era " if not CURRENT else "")
                        + "reads); r290: "
                        "the conc grids re-measured"
                        + (" on cert31" if not CURRENT else "")
                        + " (MX + "
                        "TurboQuant lanes + qf3, the n-ladder per rung "
                        "to each pool's KV_CAP)"
                        if R287 else
                        "r240b: conc {1,2,3,4,8} at 1K/8K/32K per dtype "
                        "(MX lanes: the {1,2,4,8} grid at every rung "
                        "1K/8K/32K/64K/128K + t1.0 solos; the r241 leg "
                        "re-measures the MX lanes LMC-free and supersedes "
                        "r240b on those cells); r240: solo faces for "
                        "fp8/auto/fp8/e5m2 + the MX lanes (qwen)")],
             ["Engine", engine_row],
             ["Companion report",
              "Gemma-4-31B: [gemma-4-31b-kv-cache-dtype]"
              "(gemma-4-31b-kv-cache-dtype.md) — "
              + (("the native MX-KV lanes SERVE gemma on cert31 (the "
                  "r278 windowed-Triton reroute fixed the r240b-era "
                  "hd512 decode fatal); the W4A16 weights lane carries "
                  "the 128K capacity story")
                 if not CURRENT else
                 ("the native MX-KV lanes SERVE gemma (the "
                  "r278 windowed-Triton reroute fixed the hd512 "
                  "decode fatal, r240b); the W4A16 weights lane "
                  "carries the 128K capacity story")
                 if R287 else
                 "the native MX-KV menu does not serve gemma on this "
                 "image (the hd512 decode gap); gemma capacity rides "
                 "the W4A16 weights lane")],
             ["Date", date]]),
         "",
         "## The dtype menu by category",
         "",
         md_table(["Category", "dtypes", "What it is", "Serves on qwen (this image)"], [
             ["Byte-exact FP8 family",
              "fp8_e4m3 (incumbent), fp8, auto (fp16 KV)",
              "1- or 2-byte/elem KV with no lossy step; `auto` is fp16 KV "
              "and pays the 2-byte law — exactly half the pool",
              "fp8_e4m3, fp8; `auto` refuses at maxlen 262144 "
              "(8.73 > 6.78 GiB), serves at 131072"],
             ["MX microscaling KV",
              "mxfp4, mxfp8, mxk8v4",
              "OCP-MX format KV — e2m1/e4m3 data + E8M0 group scales, "
              "decoded by the native `mx_paged_decode` path "
              "(`ARC_MXKV_NATIVE=1`); trades a slice of decode speed for "
              "KV-token capacity per byte",
              "all three, native-certified"
              + (" since cert27" if not CURRENT else "")
              + " (LMC-off posture)"],
             ["TurboQuant presets",
              "turboquant_k8v4, turboquant_4bit_nc, turboquant_k3v4_nc, "
              "turboquant_3bit_nc",
              "Wheel-side lossy KV presets on the same knob "
              "(`VLLM_ARC_TQ_SPEC_FIX=1` posture)",
              "all four"],
             ["Hard refusal",
              "fp8_e5m2",
              "No e5m2 KV dequant path in esimd FA2 on Xe2 — an "
              "engine-level kernel boundary, not a capacity one",
              "refuses at boot"]]),
         "",
         "A dtype that refuses to boot is a valid outcome and is banked as "
         "such — two of the boundaries below are refusals. Every "
         "FP8-versus comparison in this report holds the weights lane "
         "constant (checkpoint-fp8 + MTP k3) and varies only the KV "
         "dtype.",
         ""]

    # ------------------------------------------------------------ qwen
    L += ["## Qwen3.8-27B FP8 + MTP k3",
          "",
          "`auto` (fp16 KV — 2 bytes/elem) refuses at the certified "
          "`max_model_len 262144`: one max-len request needs 8.73 GiB of KV "
          "against 6.78 GiB available at GMU 0.8 / TP2, so the engine raises "
          "at boot (cell `kvauto` holds the refusal log). Its rows below are "
          "measured at `max_model_len=131072` (cell `kvauto131`) — still "
          "covering the full 1K–128K report sweep; its pool (198,735) is "
          + (("**exactly half** its own era's fp8 pool (the P6.37 pair: "
              "397,470/2 — the fp16 byte-doubling law made measurable; "
              "the fp8 pool column shows the current boot's pool, which "
              "moves with boot-day free memory — the halving is "
              "structural, the absolutes are per-boot)"
              if not CURRENT else
              "**exactly half** the P6.37 fp8 pool ("
              "397,470/2 — the fp16 byte-doubling law made measurable; "
              "the fp8 pool column shows the current boot's pool, which "
              "moves with boot-day free memory — the halving is "
              "structural, the absolutes are per-boot)")
             if R287 else
             "**exactly half** the fp8 pool — the fp16 byte-doubling law "
             "made measurable")
          + ". `fp8_e5m2` is the second refusal and a hard engine "
          "boundary, not a capacity one: `NotImplementedError: "
          "FlashAttention does not support fp8_e5m2 kv-cache on this device` "
          "(cell `kve5m2`) — the esimd FA2 backend ships no e5m2 KV dequant "
          "path on Xe2.",
          "",
          "The three `mxfp4`/`mxfp8`/`mxk8v4` rows are the P6.47 MX KV "
          "lane, native-certified on this image (`ARC_MXKV_NATIVE=1`; the "
          "MX postures auto-off LMC by the e2m1-V law): microscaling KV "
          "with E8M0 group scales, decoded by the native `mx_paged_decode` "
          "path. They trade a slice of decode speed for KV-token capacity "
          "per byte — the capacity table below carries the measured pools. "
          "Full lane documentation: "
          "`docs/PATCHES-arc.md` (the mx_kv family), the P6.47 record in "
          "`docs/PERFORMANCE-arc.md`.",
          ""]
    if R287:
        q31 = era31(banks, "qf3")
        L += ["The solo and warm columns of this table are the **r287 "
              "completion ladder** — the"
              + (" cert31 " if not CURRENT else " ")
              + "re-measurement (gold "
              "cold + the byte-identical prefix-cached warm twin, per "
              "the completion law); every banked rung of each "
              "re-measured lane renders below — the per-lane ladder "
              "law (the rung set is what the battery measured, and a "
              "`-` rung is the maxlen refusal class or the pool's "
              "KV_CAP point, never unmeasured coverage); the legacy "
              "probe rows keep their two-rung reads. The `@ c8` "
              "columns "
              + ("ride the r290 conc battery's "
                 + ("cert31 " if not CURRENT else "")
                 + "grids for every "
                 "re-measured lane (the legacy probe rows "
                 "kvfp8/kvauto131/kve5m2 keep their historical banks)"
                 if q31 else
                 "still ride the r241/r240b conc banks (cert28-era) "
                 "until the r288 conc battery re-measures the grids on "
                 "the certified image")
              + ".",
              ""]
    rows, kv_warm = _kv_solo_rows(banks, kvdt_entries(KVDTS_Q), (8192, 32768),
                                  lambda c: c in KV139_CELLS)
    hdr = ["--kv-cache-dtype", "Context", "TTFT solo (s)"]
    if kv_warm:
        hdr.append("TTFT warm (s)")
    hdr += ["Decode solo (tok/s)", "Agg @ c8 (tok/s)",
            "Per-user @ c8 (tok/s)", "ITL p50 (ms)", "KV pool (tok)", "Note"]
    L.append(md_table(hdr, rows))
    L.append("")
    if R287 and CERT32:
        # the cert32 addendum (r305 content, ported r308): verbatim
        # shipped lines -- the section's bytes are the flag-on oracle's
        # target, edits belong to the banks first, then here
        L += ["### The fp8-KV continuation override (cert32, opt-in `ARC_FP8_CONT=1`)",
              "",
              "The `fp8_e4m3` rows above are the DEFAULT lane — capture provenance",
              "cert31, the numbers stand. cert32 adds an opt-in continuation override",
              "on this same dtype: the serve-line env `ARC_FP8_CONT=1` routes prefill",
              "continuations to `Fp8ContAttentionBackend` — on the r298-proven",
              "continuation shape only (single-seq chunked prefill, plain causal,",
              "window-free, q_len ≥ 128) it dequant-gathers the cached paged-fp8",
              "prefix into an fp16 workspace, concatenates the raw live chunk, and",
              "runs the dense-varlen flash; the first chunk skips the pool read;",
              "decode and every non-continuation call inherit the wheel untouched.",
              "The long-context prefill headroom, closed (r299 two independent",
              "boots; the cert32 cut image's fpc cell re-reads the 131072 rung at",
              "75.36 s):",
              "",
              "| Rung | TTFT default (s) | TTFT override (s) | Δ |",
              "|---|---|---|---|",
              "| 8192 | 3.00 | 2.92 | −2.9 % |",
              "| 32768 | 15.22 | 13.89 | −8.7 % |",
              "| 65536 | 36.43 | 30.56 | −16.1 % |",
              "| 131072 | 98.29 | 75.42 | −23.3 % |",
              "",
              "Prefill-quadratic fits: b 2.9184e-9 → 1.6140e-9 s/token² (ratio 0.55",
              "vs the MX class 1.47–1.53e-9; the linear term preserved — the r296",
              "burst fits). Corruption face green on BOTH override data paths (the",
              "dequant-gathered cached prefix via codeword ZXQ-7741, the final",
              "chunk's live rows via WR-8829). Default-silent: the knob unset = the",
              "pristine wheel routing = the rows above. Knob contract:",
              "[`../envs.md`](../envs.md) `ARC_FP8_CONT`; evidence:",
              "`results/2026-12-01-p649-r299-fp8cont/` +",
              "`results/2026-12-01-p649-cert32-battery-r301/` (the fpc cell).",
              ""]

    # ------------------------------------------------------------ turboquant
    L += ["## FP8 versus TurboQuant — the wheel's capacity presets "
          + ("(r290)" if (R287 and CURRENT) else
             "(r290, cert31)" if R287 else "(r240b sweeps)"),
          "",
          "The wheel's four TurboQuant KV dtypes serve via the same knob; "
          + (("the r290 conc battery (the conc-completion qwen "
              "half) re-measured every preset's grid — the rung set "
              "below is each preset's banked set "
              "and the n-ladder in the per-preset tables likewise; a "
              "`-` cell is the pool's KV_CAP point or a banked face, "
              "never unmeasured coverage (fresh boot per cell, "
              "`VLLM_ARC_TQ_SPEC_FIX=1` default posture)"
              if CURRENT else
              "the r290 conc battery (cert31, the conc-completion qwen "
              "half) re-measured every preset's grid on the certified "
              "image — the rung set below is each preset's banked set "
              "and the n-ladder in the per-preset tables likewise; a "
              "`-` cell is the pool's KV_CAP point or a banked face, "
              "never unmeasured coverage (fresh boot per cell, "
              "`VLLM_ARC_TQ_SPEC_FIX=1` default posture)")
             if R287 else
             "the r240b gate ran the full conc {1,2,3,4,8} sweep per "
             "preset (fresh boot per cell, `VLLM_ARC_TQ_SPEC_FIX=1` "
             "default posture)")
          + ". Every table below is the preset measured against the "
          "fp8_e4m3 incumbent (`qf3`) on the same protocol:",
          ""]
    tq_rows = []
    for tp in TQ_PRESETS:
        cell = tp["cell"]
        pool, pool_src = pool_of(banks, cell)
        tq_ctxs = conc_ctxs(b139, cell) if R287 else [8192, 32768]
        for cv in tq_ctxs:
            d1 = load_conc(b139, cell, cv, 1)
            d8 = load_conc(b139, cell, cv, 8)
            tq_rows.append([
                "`{}`".format(tp["dtype"]), f"{cv // 1024}K",
                ttft_fmt(d1["ttft_mean_s"]) if _conc_face_ok(d1) else "-",
                "{:.1f}".format(d1["per_user_mean_tps"]) if _conc_face_ok(d1) else "-",
                ("{:.0f}".format(d8["agg_tps_wall"])) if _conc_face_ok(d8) else "-",
                ("{:.1f}".format(d8["per_user_mean_tps"])) if _conc_face_ok(d8) else "-",
                ("{} ({})".format(_fmt_comma(pool), tp["poolx"])) if pool else tp["poolx"],
                tp["note"]])
    L.append(md_table(["dtype", "Context", "TTFT solo (s)", "Decode solo (tok/s)",
                       "Agg @ c8 (tok/s)", "Per-user @ c8 (tok/s)",
                       "KV pool (tok, x vs fp8)", "Note"], tq_rows))
    L.append("")
    # per-preset conc tables
    for tp in TQ_PRESETS:
        cell = tp["cell"]
        tq_ctxs = conc_ctxs(b139, cell) if R287 else [8192, 32768]
        for cv in tq_ctxs:
            ns = conc_concs(b139, cell, cv)
            if not ns:
                continue
            base = load_conc(b139, cell, cv, 1)
            base_agg = base["agg_tps_wall"] if _conc_face_ok(base) else None
            rows = []
            for n in ns:
                d = load_conc(b139, cell, cv, n)
                if not _conc_face_ok(d):
                    rows.append([n, "-", "-"] + ["-"] * 5)
                    continue
                ia = itl_agg(d) or {}
                rows.append([n, ttft_fmt(d["ttft_mean_s"]), ttft_fmt(d["ttft_max_s"]),
                             "{:.1f}".format(d["per_user_mean_tps"]),
                             "{:.1f}".format(d["per_user_min_tps"]), "{:.0f}".format(d["agg_tps_wall"]),
                             ("%.0f%%" % (100 * d["agg_tps_wall"] / (n * base_agg))
                              if base_agg else "-"),
                             "{:.1f}".format(ia.get("p90", float("nan")))])
            L.append(f'### `{tp["dtype"]}` — {cv // 1024}K context')
            L.append("")
            L.append(md_table(["Conc", "TTFT mean (s)", "TTFT max (s)",
                               "Per-user mean", "Per-user worst", "Aggregate (tok/s)",
                               "Scaling eff.", "ITL p90 max (ms)"], rows))
            L.append("")

    # ------------------------------------------------- MX KV conc sweep (qwen)
    # standing directive 2026-11-24: the MX lanes carry concurrency
    # {1,2,4,8} at EVERY context step (1K/8K/32K/64K/128K) — per-lane
    # tables, not just the c8 summary columns. KV_CAP points bank as
    # rows (a "-" is a capacity cliff or a banked engine-death face,
    # never a gap).
    mx_lines = _mx_conc_lines(
        b139, MX_Q_CELLS, (1024, 8192, 32768, 65536, 131072), "qwen fp8 k3",
        "all-dead pair (renders only from the r240b"
        + ("-era " if not CURRENT else " ")
        + "bank, never the "
        "r241 LMC-free re-measurement which served 68/68 faces clean): "
        "the r240b class was posture-confounded -- ARC_LMC=1 forced over "
        "the MX cells, LMCache storing in the death windows (the r168 "
        "e2m1-V class; mxfp4 at the 300 s watchdog, mxk8v4 DEVICE_LOST), "
        "re-classified 2026-11-25 and retracted by r241; a dead pair "
        "banked AFTER r241 would be a new class -- bank and re-classify")
    if mx_lines:
        q31 = R287 and lanes31(banks, MX_Q_CELLS)
        if q31:
            L += ["## FP8 versus MX KV lanes — the concurrency sweep "
                  + ("(r290)" if CURRENT else "(r290, cert31)"),
                  "",
                  "Every MX lane swept at concurrency {1,2,4,8} at every "
                  "context step of the canonical ladder — 1K/8K/32K/64K/128K "
                  "(fresh boot per lane; one boot serves its whole grid). "
                  "History (r240b → r241): the r240b deaths of mxfp4 and "
                  "mxk8v4 at the sustained 32K × n4 face were "
                  "posture-confounded (r240b forced ARC_LMC=1 over the MX "
                  "cells against the certified posture; LMCache stored in "
                  "both death windows — the r168 e2m1-V class), "
                  "re-classified 2026-11-25 and re-measured clean in r241: "
                  "68/68 faces, zero LMCache lines, zero tracebacks. "
                  + ("Outcome (r290): the grids below are the "
                     if CURRENT else
                     "Outcome (r290, cert31): the grids below are the ")
                  + "conc-completion battery's qwen half — the r290 "
                  "re-measurement at the certified LMC-free posture "
                  "(ARC_LMC=0 explicit), superseding the r241 grids on "
                  "the same posture. A `-` rung below is the pool's "
                  "KV_CAP point (the grid ends where capacity ends), "
                  "never unmeasured coverage:",
                  ""]
            L += (["> **Provenance note (r290).** The grids below are the "
                   "r290 conc bank (the conc-completion qwen half); "
                   "the solo gold + warm ladders are the r287 completion "
                   "bank's (the dtype table above carries them).",
                   ""]
                  if CURRENT else
                  ["> **Era note (r290).** The grids below are the r290 "
                   "conc bank (cert31, the conc-completion qwen half); "
                   "the solo gold + warm ladders are the r287 completion "
                   "bank's (the dtype table above carries them).",
                   ""])
        else:
            L += ["## FP8 versus MX KV lanes — the concurrency sweep (r240b, re-measured LMC-free in r241)",
                  "",
                  "Every MX lane swept at concurrency {1,2,4,8} at every "
                  "context step of the canonical ladder — 1K/8K/32K/64K/128K "
                  "(fresh boot per lane; one boot serves its whole grid). "
                  "Outcome (r241, LMC-free): all three lanes serve their "
                  "full grids — the r240b deaths of mxfp4 and mxk8v4 at "
                  "the sustained 32K × n4 face were posture-confounded "
                  "(r240b forced ARC_LMC=1 over the MX cells against the "
                  "certified posture; LMCache stored in both death windows "
                  "— the r168 e2m1-V class), re-classified 2026-11-25 and "
                  "re-measured clean in r241: 68/68 faces, zero LMCache "
                  "lines, zero tracebacks, every death face alive with "
                  "full n_ok. A `-` rung below is the pool's KV_CAP point "
                  "(the grid ends where capacity ends — mxfp4 serves 128K "
                  "at n1–n4; mxfp8/mxk8v4 at n1–n2), never unmeasured "
                  "coverage:",
                  ""]
            if R287:
                L += ["> **Era note (r287).** The grids below ride the r241 "
                      "conc bank (cert28-era). The r287 completion ladder "
                      "re-measured the SOLO gold + warm ladders on cert31 — "
                      "the dtype table above carries them; the conc grids on "
                      "the certified image are the r288 battery's rung.",
                      ""]
        L += mx_lines
    _mx_conc_charts(b139, MX_Q_CELLS,
                    (1024, 8192, 32768, 65536, 131072), ch, "qwen fp8 k3",
                    "mxq_agg", L)
    L = _r287_ladder_section(banks, MX_Q_CELLS, L)

    # ------------------------------------------------------------ fp8-vs charts
    L += ["## FP8 versus the alternatives — the comparison in one place",
          "",
          "Every chart in this section holds the weights lane constant "
          "(checkpoint-fp8 + MTP k3) and varies only the KV dtype; "
          "the fp8_e4m3 incumbent (`qf3`) is the control series in "
          "each. A missing point or a line that stops is a banked "
          "refusal, KV_CAP point, or engine-death face — never "
          "unmeasured coverage.",
          ""]
    # ------------------------------------------------------------ snapshot charts
    snap_ctxs = _chart_ctxs(banks, KVDTS_Q)
    snap_lab = "the banked rung ladder" if R287 else "8K/32K"
    L += ["### The "
          + ("context ladder" if R287 else "8K/32K snapshot")
          + " — every servable dtype versus fp8"
          + (", every banked rung" if R287 else ""),
          ""]
    for met, agg, ylab, yfmt, fname, cap in [
            ("ttft_mean_s", False, "TTFT (s)", "{:.1f}", "kvdt_ttft",
             "TTFT by KV-cache dtype (solo, {})".format(snap_lab)),
            ("per_user_mean_tps", False, "Decode speed (tok/s)", "{:.0f}", "kvdt_decode",
             "Solo decode speed by KV-cache dtype ({})".format(snap_lab)),
            ("agg_tps_wall", True, "Aggregate @ c8 (tok/s)", "{:.0f}", "kvdt_agg8",
             "Aggregate throughput @ c8 by KV-cache dtype ({})".format(snap_lab))]:
        groups = [dt for dt, _c, _n in KVDTS_Q]
        values = []
        for dt, cell, _n in KVDTS_Q:
            row = []
            for cv in snap_ctxs:
                v = None
                if cell in KV139_CELLS:
                    # r287: the solo series reads the completion bank's
                    # gold faces; the c8 aggregate keeps its conc owner
                    # (r241/r240b-era until the r288 conc battery)
                    if in_completion_bank(banks, cell) and not agg:
                        f = ctx_face(b138, cell, cv)
                        if f:
                            v = (f["ttft_s"] if met == "ttft_mean_s"
                                 else f["decode_tps"])
                    else:
                        d = load_conc(b139, cell, cv, 8 if agg else 1)
                        if _conc_face_ok(d):
                            v = d[met]
                else:
                    f = kv_solo_face(banks, cell, cv)
                    if f:
                        v = (f["ttft_s"] if met == "ttft_mean_s"
                             else f["decode_tps"] if not agg else None)
                row.append(v)
            values.append(row)
        bars(os.path.join(ch, fname + ".svg"), cap + " — qwen fp8 k3",
             groups, ["{}K ctx".format(cv // 1024) for cv in snap_ctxs],
             values, ylab, yfmt=yfmt,
             hlines=TTFT_HL if "TTFT" in cap else ())
        L.append(img(fname, cap + " — qwen fp8 k3"))
        L.append("*Interpretation:* "
                 + ("at the short-ctx rungs speed is flat across the "
                    "servable dtypes; across the full ladder the MX "
                    "lanes decay with context (the exact band derives "
                    "in the MX overlay section below) — the menu's "
                    "trade is pool size plus a context-growing speed "
                    "slice, not a flat one; the capacity table above "
                    "is the real axis"
                    if R287 else
                    "speed is flat across the servable "
                    "dtypes — the KV dtype menu trades pool size, not "
                    "per-token speed; the capacity table above is the "
                    "real axis")
                 + ". A missing bar is a banked refusal (boot or "
                 "engine-death), never unmeasured coverage.")
        L.append("")
    # pool bars
    L += ["### KV pool by dtype — the capacity axis",
          ""]
    entries = ([("fp8_e4m3", "qf3")] + [(tp["dtype"], tp["cell"]) for tp in TQ_PRESETS]
               + [("fp8", "kvfp8"), ("auto@131072", "kvauto131"),
                  ("mxfp4 (MX KV)", "kvm4"), ("mxfp8 (MX KV)", "kvm8"),
                  ("mxk8v4 (MX KV)", "kvmk")])
    groups, vals = [], []
    for dt, cell in entries:
        pool, _src = pool_of(banks, cell)
        groups.append(dt.replace("turboquant_", "tq_"))
        vals.append([pool])
    bars(os.path.join(ch, "kvdt_pool.svg"),
         "KV pool by dtype (tokens, per-boot parsed)",
         groups, ["KV pool"], vals, "KV pool (tokens)", yfmt="{:,.0f}")
    L.append(img("kvdt_pool", "KV pool by dtype — capacity is the dtype menu's axis"))
    L.append("")
    # turboquant overlay vs fp8 — x = context length, one line per dtype
    L += ["### FP8 versus TurboQuant — speed, TTFT, aggregate vs context",
          ""]
    # the qf3 control's own per-rung values: the control series in every
    # overlay chart in this section and the MX section below was carried
    # only on the incumbent's own page -- tabulate it here so every
    # control label traces to a table on the same page
    qc_rows = []
    for c in conc_ctxs(b139, "qf3"):
        d1 = load_conc(b139, "qf3", c, 1)
        if not _conc_face_ok(d1):
            continue
        d8 = load_conc(b139, "qf3", c, 8)
        qc_rows.append([c // 1024,
                        "{:.0f}".format(d1["per_user_mean_tps"]),
                        "{:.1f}".format(d1["ttft_mean_s"]),
                        "{:.0f}".format(d8["agg_tps_wall"])
                        if _conc_face_ok(d8) else "-",
                        "{:.1f}".format(d8["ttft_max_s"])
                        if _conc_face_ok(d8) else "-"])
    if qc_rows:
        L.append("The `fp8_e4m3` incumbent control (`qf3`) on the same "
                 "protocol — the control series in every overlay chart "
                 "below and in the MX overlay section; a `-` cell is the "
                 "pool's KV_CAP point (the n8 grid cannot fit the rung), "
                 "never unmeasured coverage:")
        L.append("")
        L.append(md_table(["Context (K)", "Solo speed n1 (tok/s)",
                           "TTFT solo n1 (s)", "Agg @ c8 (tok/s)",
                           "Worst-user TTFT @ c8 (s)"], qc_rows))
        L.append("")
    overlay = [("fp8_e4m3 (qf3)", "qf3")] + [(tp["dtype"], tp["cell"]) for tp in TQ_PRESETS]
    for met, nsel, ylab, yfmt, fname, cap in [
            ("per_user_mean_tps", 1, "Per-user speed, solo (tok/s)", "{:.0f}",
             "tq_speed_ctx",
             "Per-user speed vs context length — fp8 vs TurboQuant (solo)"),
            ("agg_tps_wall", 8, "Aggregate @ c8 (tok/s)", "{:.0f}",
             "tq_agg8_ctx",
             "Aggregate throughput @ c8 vs context length — fp8 vs TurboQuant"),
            ("ttft_max_s", 8, "Worst-user TTFT @ c8 (s)", "{:.1f}",
             "tq_ttft8_ctx",
             "Worst-user TTFT @ c8 vs context length — fp8 vs TurboQuant")]:
        series = []
        for lab, cell in overlay:
            cctx_cell = conc_ctxs(b139, cell)
            if nsel == 1 and met == "per_user_mean_tps":
                # solo line: complete the ladder from the r138 solo
                # faces at ctxs the sweep skipped (64K)
                ladder = sorted(set(cctx_cell) | {
                    c for c in QCTX if solo_face(banks, cell, c)})
                pts = []
                for c in ladder:
                    d = load_conc(b139, cell, c, 1)
                    if _conc_face_ok(d):
                        pts.append((c, d[met]))
                        continue
                    f = solo_face(banks, cell, c)
                    if f and f.get("decode_tps"):
                        pts.append((c, f["decode_tps"]))
                    elif d is not None:
                        pts.append((c, None))   # ran but failed: break
                    # never scheduled anywhere: no point, connect across
            else:
                pts = [(c, load_conc(b139, cell, c, nsel)[met])
                       if _conc_face_ok(load_conc(b139, cell, c, nsel))
                       else (c, None)
                       for c in cctx_cell]
            if any(p[1] is not None for p in pts):
                series.append((lab, pts))
        chart(os.path.join(ch, fname + ".svg"), cap, series,
              "Context length (tokens)", ylab, yfmt=yfmt, hlines=(
                  TTFT_HL if "TTFT" in cap else
                  (SPEED_HL if "speed" in cap.lower() else ())),
              label_all=True)
        L.append(img(fname, cap))
        L.append("")
    # turboquant cost-of-capacity sentence (solo speed delta vs fp8)
    tq_pairs = []
    for tp in TQ_PRESETS:
        for c in set(conc_ctxs(b139, "qf3")) & set(conc_ctxs(b139, tp["cell"])):
            a = load_conc(b139, "qf3", c, 1)
            b_ = load_conc(b139, tp["cell"], c, 1)
            if _conc_face_ok(a) and _conc_face_ok(b_) and a["per_user_mean_tps"] > 0:
                tq_pairs.append(abs(b_["per_user_mean_tps"] - a["per_user_mean_tps"])
                                / a["per_user_mean_tps"])
    if tq_pairs:
        L.append("*Interpretation:* TurboQuant holds solo speed within "
                 "{:.0f}% of fp8 at every measured context (worst relative "
                 "delta) while multiplying the KV pool up to 3.68x — the "
                 "capacity table is the payoff; a line that stops before "
                 "128K is the pool cliff reached later, not sooner.".format(
                     100 * max(tq_pairs)))
        L.append("")
    # MX-vs-fp8 overlay — x = context length, fp8 control + one line
    # per MX lane (conc faces only: MX_KV_QWEN solo faces ran the
    # confounded LMC-forced posture and are blocked in solo_face)
    L += ["### FP8 versus MX KV — speed, TTFT, and aggregate vs context",
          "",
          "The fp8_e4m3 control (`qf3`) against each native MX lane, "
          "same protocol, same weights lane. The MX lines ride the "
          + (("r290 conc battery's grids (the conc-completion "
              "qwen half) — every banked rung per lane; a broken line "
              "is a banked refusal or the pool's KV_CAP point, never "
              "unmeasured coverage"
              if CURRENT else
              "r290 conc battery's cert31 grids (the conc-completion "
              "qwen half) — every banked rung per lane; a broken line "
              "is a banked refusal or the pool's KV_CAP point, never "
              "unmeasured coverage")
             if R287 else
             "r240b conc grid (the r241 LMC-free re-measurement "
             "supersedes those cells at close-out)")
          + ":",
          ""]
    mx_overlay = [("fp8_e4m3 (qf3)", "qf3")] + \
                 [(lab, cell) for lab, cell in MX_Q_CELLS]
    for met, nsel, ylab, yfmt, fname, cap in [
            ("per_user_mean_tps", 1, "Per-user speed, solo (tok/s)", "{:.0f}",
             "mx_speed_ctx",
             "FP8 versus MX KV — per-user speed vs context length (solo)"),
            ("agg_tps_wall", 8, "Aggregate @ c8 (tok/s)", "{:.0f}",
             "mx_agg8_ctx",
             "FP8 versus MX KV — aggregate throughput @ c8 vs context length"),
            ("ttft_mean_s", 1, "TTFT solo (s)", "{:.1f}",
             "mx_ttft_ctx",
             "FP8 versus MX KV — TTFT vs context length (solo)")]:
        series = []
        for lab, cell in mx_overlay:
            pts = []
            for c in conc_ctxs(b139, cell):
                d = load_conc(b139, cell, c, nsel)
                if _conc_face_ok(d):
                    pts.append((c, d[met]))
                else:
                    pts.append((c, None))
            if any(p[1] is not None for p in pts):
                series.append((lab, pts))
        if len(series) > 1:
            chart(os.path.join(ch, fname + ".svg"), cap, series,
                  "Context length (tokens)", ylab, yfmt=yfmt,
                  hlines=(TTFT_HL if "TTFT" in cap else
                          (SPEED_HL if "speed" in cap.lower() else ())),
                  label_all=True)
            L.append(img(fname, cap))
            L.append("")
    if any(os.path.isfile(os.path.join(
            ch, f + ".svg")) for f, _c in
            [("mx_speed_ctx", 0), ("mx_agg8_ctx", 0), ("mx_ttft_ctx", 0)]):
        # r315: the flat 0.79-0.81x sentence was an r240b-era snapshot
        # fact the full r290 ladder FALSIFIES -- the solo ratio decays
        # with context (dequant cost grows with the cached prefix:
        # 0.81-0.89x at 1K down to 0.42-0.66x at 64K) and mxfp8's
        # pool sits at ~parity with fp8 on this boot. Under the flag
        # the sentence DERIVES from the rendered banks (the generated-
        # report drift law: range claims derive, never carry);
        # flag-off keeps the historical bytes (law 10).
        sent = ("*Interpretation:* the MX lanes hold a flat 0.79–0.81× "
                "of the fp8 control across the ladder — the menu trades "
                "a slice of speed for 1.26–1.81× the KV pool; a broken "
                "line is a banked engine-death face (the r240b "
                "posture-confound class, superseded by the r241 "
                "LMC-free grid), never unmeasured coverage.")
        if R287:
            ratios, pools = [], []
            fp8_pool, _ps = pool_of(banks, "qf3")
            for _lab, cell in MX_Q_CELLS:
                p, _ps2 = pool_of(banks, cell)
                if p and fp8_pool:
                    pools.append(p / fp8_pool)
                for c in conc_ctxs(b139, cell):
                    d = load_conc(b139, cell, c, 1)
                    q = load_conc(b139, "qf3", c, 1)
                    if (_conc_face_ok(d) and _conc_face_ok(q)
                            and q["per_user_mean_tps"] > 0):
                        ratios.append(
                            d["per_user_mean_tps"] / q["per_user_mean_tps"])
            if ratios and pools:
                sent = ("*Interpretation:* the MX lanes hold "
                        "{:.2f}–{:.2f}× the fp8 control's solo speed "
                        "across the measured ladder — the ratio decays "
                        "with context (the dequant cost grows with the "
                        "cached prefix), so the menu trades a "
                        "context-growing slice of speed for {:.2f}–"
                        "{:.2f}× the KV pool; a broken line is a banked "
                        "engine-death face or the pool's KV_CAP point, "
                        "never unmeasured coverage."
                        .format(min(ratios), max(ratios),
                                min(pools), max(pools)))
        L.append(sent)
        L.append("")
    # ------------------------------------------------------------ capacity
    L += ["## Capacity cliffs (the whole point of the dtype menu)",
          "",
          "Session footprint = ctx + 600 + 64 tokens; pool = per-boot parsed "
          "(`posture.txt`). Max concurrent **full-length** sessions per dtype:",
          ""]
    cap_cols = [("@1K", 1024), ("@8K", 8192), ("@32K", 32768)]
    if R287:
        # r315: the ladder's upper rungs join the capacity table (the
        # gemma companion's column form) -- the 64K/128K KV_CAP story
        # is whole-pool arithmetic on the same banked pools; law 10
        # keeps flag-off at the historical three columns
        cap_cols += [("@64K", 65536), ("@128K", 131072)]
    cap_rows = []
    for dt, cell in entries:
        pool, pool_src = pool_of(banks, cell)
        if not pool:
            cap_rows.append([dt] + ["-"] * (len(cap_cols) + 1)
                            + [POOL_FACTS.get(cell, ("", ""))[1]])
            continue
        cap_rows.append([dt, _fmt_comma(pool)]
                        + [f"{pool // (cv + OVERHEAD)}"
                           for _lab, cv in cap_cols]
                        + [pool_src])
    L.append(md_table(["dtype (cell)", "Pool (tok)"]
                      + [lab for lab, _cv in cap_cols] + ["pool source"],
                      cap_rows))
    L.append("")
    L.append("Refusal boundaries: `auto` at max_model_len 262144 (qwen, "
             "fp16 capacity); `fp8_e5m2` at boot (kernel, not memory). "
             "Every refusal is banked with its serve log. The gemma "
             "capacity ladders live in the companion report: "
             "[gemma-4-31b-kv-cache-dtype]"
             "(gemma-4-31b-kv-cache-dtype.md).")
    L.append("")

    # ------------------------------------------------------------ config deltas
    L += ["## Configuration (copyable deltas on the certified posture)",
          "",
          md_table(["dtype", "cell", "delta", "max_model_len"], [
              ["fp8_e4m3", "qf3", "(none — incumbent)", "262144"],
              ["fp8", "kvfp8", "ARC_KVDTYPE=fp8", "262144"],
              ["auto", "kvauto131", "ARC_KVDTYPE=auto", "131072"],
              ["auto", "kvauto", "ARC_KVDTYPE=auto — refuses", "262144"],
              ["mxfp4", "kvm4", "ARC_KVDTYPE=mxfp4 ARC_MXKV_NATIVE=1", "262144"],
              ["mxfp8", "kvm8", "ARC_KVDTYPE=mxfp8 ARC_MXKV_NATIVE=1", "262144"],
              ["mxk8v4", "kvmk", "ARC_KVDTYPE=mxk8v4 ARC_MXKV_NATIVE=1", "262144"],
              ["turboquant_*", "tq_*", "ARC_KVDTYPE=turboquant_<preset>", "262144"],
              ["fp8_e5m2", "kve5m2", "ARC_KVDTYPE=fp8_e5m2 — refuses (no kernel)", "-"]]),
          "",
          "MX-KV posture law: `ARC_LMC=0` (or unset — the serve script "
          "auto-offs) on every MX lane; the r240b deaths that ran "
          "`ARC_LMC=1` are banked as the posture-confound class "
          "(re-measured LMC-free in r241). `ARC_MAXLEN` is what makes "
          "fp16-KV `auto` servable — the refusal is the capacity cliff "
          "itself. The full qwen3.8-27b-fp8-k3 invocation: "
          "[qwen3.8-27b-fp8-k3.md](qwen3.8-27b-fp8-k3.md). The gemma "
          "deltas: [gemma-4-31b-kv-cache-dtype]"
          "(gemma-4-31b-kv-cache-dtype.md).",
          ""]
    L.append("Banks: " + kv_bank_prefix(banks, [
        "qf3", "kvm4", "kvm8", "kvmk", "kvfp8", "kvauto131", "kve5m2",
        "kvauto", "tq_k8v4", "tq_4bit", "tq_k3v4", "tq_3bit"])
             + "r240b `results/2026-11-24-p647-r240b-conc/` (conc cells + "
             "posture pools), r240 `results/2026-11-24-p647-r240-reports/` (solo "
             "dtype cells + refusals); knob: `ARC_KVDTYPE` in "
             "`tools/serve_arc_b70.sh`. Identity records per TQ preset: "
             "CONFIGURATION-arc \"KV-cache dtype\".")
    L = drop_missing_imgs(L, out)
    with open(os.path.join(out, "qwen3.8-27b-fp8-kv-cache-dtype.md"), "w",
              encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")


# --------------------------------------------------------- gemma kv dtype

def gemma_kv_report(banks, out, date):
    """The dedicated gemma-4-31B KV-cache dtype report (standing directive
    2026-11-24: the MX KV lanes cover BOTH models, conc {1,2,4,8})."""
    b138, b139 = banks[0], banks[1:]
    ch = os.path.join(out, "charts")
    g31 = R287 and era31(banks, "gkv_m4")
    faces_txt = "r240b: the `gf8` ctrl full ladder {1,2,3,4,5,6,7,8} " \
                "at 1K/8K/32K + t1.0 (14/14 served); the `gkv_m*` " \
                "MX lanes banked the {1,2,4,8} grid + t1.0 solos " \
                "but ZERO faces served (hd512 decode refusal " \
                "below); r240c annex: `gm4x` (W4A16 weights + " \
                "fp8 KV at maxlen 131072, 26/26 served) carries " \
                "the 128K story, `gf8x64`/`gm8x64` close the " \
                "64K rung (2/2 each), `gkv_m4x`/`gkv_mkx`/" \
                "`gkv_m8x64` banked the native MX grids but " \
                "zero faces served, and `gm8x`/`gkv_m8x131` " \
                "bank the 8-bit 128K refusals"
    if g31:
        faces_txt = (("r288 (the conc-completion gemma half): "
                      if CURRENT else
                      "r288 (cert31, the conc-completion gemma half): ")
                     + "the `gf8`/`gm8`/`gm4` weights lanes re-measured "
                     "at 1K/8K/32K (the {1,2,3,4,8}+pool-max family "
                     "sweep + t1.0 solos), `gf8x64`/`gm8x64` at 64K, "
                     "`gm4x` at 64K/128K, and the `gkv_m*` native MX "
                     "lanes SERVE their grids — `gkv_m4`/`gkv_mk` the "
                     "full 1K–128K ladder at maxlen 131072, `gkv_m8` "
                     "1K–64K at maxlen 65536 (the r278 windowed-Triton "
                     "reroute, PR #217, fixed the r240b"
                     + ("-era " if not CURRENT else " ")
                     + "hd512 "
                     "first-decode fatal); history (r240b/r240c, "
                     "cert28): the gkv refusal record (`gkv_m4x`/"
                     "`gkv_mkx`/`gkv_m8x64` zero faces served) and "
                     "the `gm8x`/`gkv_m8x131` 8-bit 128K refusals "
                     "(not re-measured — the capacity boundary facts "
                     "they bank are the answer, not a gap)")
    L = ["# Gemma-4-31B — KV-cache dtype comparison",
         "",
         md_table(["Field", "Value"], [
             ["Model", "Gemma-4-31B (60-layer two-head-size hybrid, "
                       "no MTP head)"],
             ["Posture", "online-fp8 weights — constant across every row "
                         "of this report — TP2, maxlen 40960, LMC off, "
                         "graphs on"],
             ["Knob", "`ARC_KVDTYPE` in `tools/serve_arc_b70.sh` (default "
                      "`fp8_e4m3`) → `--kv-cache-dtype`"],
             ["Menu", ("fp8_e4m3 · auto (fp16 KV — refuses at maxlen "
                       "40960, banked BOOT_FAIL at 16384 too: 6.9 GiB "
                       "needed vs 5.63 GiB) · mxfp4 · mxfp8 · mxk8v4 "
                       "(MX KV, native — serving on this image) · "
                       "fp8_e5m2 (refusal probe)"
                       if R287 else
                       "fp8_e4m3 · auto (fp16 KV, maxlen-capped) · mxfp4 · "
                       "mxfp8 · mxk8v4 (MX KV, native) · fp8_e5m2 "
                       "(refusal probe)")],
             ["Faces", faces_txt],
             ["Engine", "vLLM v0.30.0 — vllm-arc {}{}, TP2".format(
                 IDENT_IMG, IDENT_PROV)],
             ["Date", date]]),
         "",
         "The gemma-side answer to the question the qwen report asks "
         "([qwen3.8-27b-fp8-kv-cache-dtype.md](qwen3.8-27b-fp8-"
         "kv-cache-dtype.md)): what the KV-cache dtype menu buys on the "
         "second model. Gemma's geometry sets the terms — no MTP head "
         "(every row is spec-free k0 decode), maxlen 40960, and pools "
         "roughly an order below qwen's, so high-ctx concurrency points "
         "can bank as KV_CAP rows rather than measurements. "
         + (("**The headline: " if CURRENT else "**The cert31 headline: ")
            + "the native MX-KV menu SERVES gemma "
            "on this image** — the r278 windowed-Triton reroute (PR "
            "#217) routes gemma's 10 hd512 full-attention layers "
            "through the windowed Triton path instead of the arc7 "
            "compiled instantiations (`mx_paged_decode` covers "
            "head_size 128/256 only), closing the r240b/r240c "
            "first-decode fatal (all 85 `gkv_m*` faces across those "
            "two banks are connection-refused artifacts with zero "
            "served requests — the historical record the fix closed). "
            "`fp8_e4m3` remains the incumbent; the packed-capacity "
            "story also rides the weights lane (`gm4x`: W4A16 + fp8 KV "
            "serves the full 128K posture). A `-` cell is a banked "
            "boot refusal, capacity cliff, or maxlen refusal — never "
            "unmeasured coverage."
            if R287 else
            "**The r240b/r240c outcome sets the headline: the native "
            "MX-KV menu does not serve gemma on this image.** Every "
            "`gkv_m*` lane boots and banks its pool, but the FIRST "
            "decode request fatals — gemma's 10 hd512 full-attention "
            "layers sit outside the arc7 compiled instantiations "
            "(`mx_paged_decode` covers head_size 128/256 only), so all "
            "85 banked `gkv_m*` faces across r240b + r240c are "
            "connection-refused artifacts with zero served requests. "
            "On gemma, `fp8_e4m3` is the only servable KV dtype; the "
            "packed-capacity story rides the weights lane instead "
            "(`gm4x`: W4A16 + fp8 KV serves the full 128K posture). A "
            "`-` cell is a banked boot refusal, capacity cliff, or this "
            "banked decode refusal — never unmeasured coverage."),
         "",
         "## The KV menu by category (gemma)",
         "",
         md_table(["Category", "dtypes", "What it is", "Serves on gemma (this image)"], [
             ["Byte-exact FP8 family",
              "fp8_e4m3 (incumbent), auto (fp16 KV)",
              "1- or 2-byte/elem KV; `auto` pays the fp16 2-byte law "
              "on the 31B geometry — the pool cannot cover one 40K "
              "session",
              ("fp8_e4m3 only; `auto` is a banked BOOT refusal at "
               "maxlen 40960 and at 16384 too (needs 6.9 GiB vs 5.63 "
               "GiB available — cells `gkv_auto`/`gkv_auto16`)"
               if R287 else
               "fp8_e4m3 only; `auto` refuses at maxlen 40960, serves "
               "at 16384")],
             ["MX microscaling KV",
              "mxfp4, mxfp8, mxk8v4",
              "OCP-MX KV (e2m1/e4m3 + E8M0 scales) via the native "
              "`mx_paged_decode` path; the pools prove the capacity "
              "thesis (mxfp4@131072 banks 238,497 tokens)",
              (("**yes — serving on this image**: the r278 "
                "windowed-Triton reroute (PR #217) closed the r240b "
                "hd512 first-decode refusal; every lane measured at "
                "every banked rung below"
                if CURRENT else
                "**yes — serving on this image (cert31)**: the r278 "
                "windowed-Triton reroute (PR #217) closed the r240b-era "
                "hd512 first-decode refusal; every lane measured at "
                "every banked rung below")
               if R287 else
               "**no — the hd512 decode refusal**: gemma's 10 "
               "full-attention layers are head_size 512, outside the "
               "compiled D=128/256 instantiations; every face is a "
               "banked first-decode refusal")],
             ["Weights-quant capacity lane",
              "mxfp4 W4A16 + fp8_e4m3 KV (`gm4x`)",
              "4-bit weights free the memory the KV pool needs — "
              "5.15x the certified fp8 pool and the maxlen raise to "
              "131072 in one posture",
              "**yes — the only lane that serves 128K** (26/26 faces, "
              "28.3 tok/s n1 @128K)"],
             ["Hard refusal",
              "fp8_e5m2",
              "No e5m2 KV dequant path in esimd FA2 on Xe2 — "
              "engine-level, same law as qwen",
              "refuses at boot"]]),
         ""]
    if R287:
        L += ["The solo and warm columns of this table are the **r287 "
              "completion ladder** — the"
              + (" cert31 " if not CURRENT else " ")
              + "re-measurement (gold "
              "cold + the prefix-cached warm twin)."
              + (" On cert31 the native " if not CURRENT else
                 " The native ")
              + "MX lanes SERVE: the r278 windowed-Triton reroute (PR #217) "
              "fixed the r240b"
              + ("-era " if not CURRENT else " ")
              + "hd512 first-decode fatal, so the gkv "
              "rows below carry measured values where the r240b bank "
              "carried refusals; every banked rung of each re-measured "
              "lane renders below — the per-lane ladder law (the rung "
              "set is what the battery measured, and a `-` rung is the "
              "maxlen refusal class or the pool's KV_CAP point, never "
              "unmeasured coverage); the legacy probe rows keep their "
              "two-rung reads. The `@ c8` columns "
              + (("are the r288 conc battery's re-measurement "
                  "(the conc-completion gemma half)"
                  if CURRENT else
                  "are the r288 conc battery's cert31 re-measurement "
                  "(the conc-completion gemma half)")
                 if g31 else
                 "ride the r240b conc bank (its gemma MX grids banked "
                 "refusals) until the r288 conc battery re-measures them")
              + ".",
              ""]
    g_rows, g_warm = _kv_solo_rows(banks, kvdt_entries(KVDTS_G), (8192, 32768),
                                   lambda c: c in KV139_G_CELLS)
    ghdr = ["--kv-cache-dtype", "Context", "TTFT solo (s)"]
    if g_warm:
        ghdr.append("TTFT warm (s)")
    ghdr += ["Decode solo (tok/s)", "Agg @ c8 (tok/s)",
             "Per-user @ c8 (tok/s)", "ITL p50 (ms)", "KV pool (tok)", "Note"]
    L.append(md_table(ghdr, g_rows))
    L.append("")

    # ------------------------------------------------- MX conc sweep (gemma)
    # the three native MX lanes were ATTEMPTED at maxlen 40960
    # (1K/8K/32K, conc {1,2,4,8}) -- zero faces served (the hd512
    # decode refusal); _mx_conc_lines collapses them into the refusal
    # summary. The 64K/128K steps live in the annex section below.
    mx_lines = _mx_conc_lines(
        b139, MX_G_CELLS, (1024, 8192, 32768), "gemma online-fp8",
        (("zero-served pair: a NEW class — the r240b hd512 "
          "refusal is fixed (the r278 windowed-Triton reroute), so a "
          "dead face here is a fresh engine-death class: bank it and "
          "re-classify"
          if CURRENT else
          "zero-served pair (cert31): a NEW class — the r240b hd512 "
          "refusal is fixed (the r278 windowed-Triton reroute), so a "
          "dead face here is a fresh engine-death class: bank it and "
          "re-classify")
         if g31 else
         "first-decode engine refusal (r240b): the engine fatals on "
         "gemma's hd512 full-attention layers the instant the first "
         "decode request reaches the native MX path (head_size 512 "
         "outside the compiled D=128/256 instantiations) -- every face "
         "of this lane banks as a connection-refused artifact"))
    if mx_lines:
        if g31:
            L += ["## FP8 versus native MX KV — the r288 conc sweep"
                  + (" (cert31)" if not CURRENT else ""),
                  "",
                  ("On the r240b image (cert28) all three native MX lanes "
                   "were attempted at maxlen 40960 (grid {1,2,4,8} at "
                   "1K/8K/32K + t1.0 solos) and zero faces served — every "
                   "banked face the same first-decode engine refusal "
                   "(head_size 512 outside the compiled D=128/256 "
                   "instantiations). **Fixed in the current release**: the "
                   "r278 windowed-Triton reroute (PR #217) serves gemma's "
                   "hd512 full-attention layers — the r287 completion "
                   "ladder measured the lanes SOLO (the dtype table "
                   "above), and the r288 conc battery measured the full "
                   "grids (the conc-completion gemma half; fresh boot "
                   "per lane). The tables below are the r288 grids: a "
                   "`-` rung is the pool's KV_CAP point (the grid ends "
                   "where capacity ends), never unmeasured coverage."
                   if CURRENT else
                   "On the r240b image (cert28) all three native MX lanes "
                   "were attempted at maxlen 40960 (grid {1,2,4,8} at "
                   "1K/8K/32K + t1.0 solos) and zero faces served — every "
                   "banked face the same first-decode engine refusal "
                   "(head_size 512 outside the compiled D=128/256 "
                   "instantiations). **Cert31 fixes it**: the r278 "
                   "windowed-Triton reroute (PR #217) serves gemma's "
                   "hd512 full-attention layers — the r287 completion "
                   "ladder measured the lanes SOLO on the certified image "
                   "(the dtype table above), and the r288 conc battery "
                   "measured the full grids on the same image (the "
                   "conc-completion gemma half; fresh boot per lane). The "
                   "tables below are the r288 grids: a `-` rung is the "
                   "pool's KV_CAP point (the grid ends where capacity "
                   "ends), never unmeasured coverage."),
                  ""] + mx_lines
        elif R287:
            L += ["## FP8 versus native MX KV — the r240b refusal record and the cert31 fix",
                  "",
                  "On the r240b image all three native MX lanes were "
                  "attempted at maxlen 40960 (grid {1,2,4,8} at "
                  "1K/8K/32K + t1.0 solos) and zero faces served — every "
                  "banked face the same first-decode engine refusal "
                  "(head_size 512 outside the compiled D=128/256 "
                  "instantiations). **Cert31 fixes it**: the r278 "
                  "windowed-Triton reroute (PR #217) serves gemma's "
                  "hd512 full-attention layers, and the r287 completion "
                  "ladder re-measures the lanes SOLO on the certified "
                  "image — the measured rows in the dtype table above. "
                  "The conc grids remain the r288 battery's rung; the "
                  "refusal-summary table below is the r240b-era record, "
                  "kept as the historical census (the pools it banked "
                  "at boot remain real capacity facts).",
                  ""] + mx_lines
        else:
            L += ["## FP8 versus native MX KV — the hd512 refusal (the attempted r240b sweep)",
                  "",
                  "All three native MX lanes were attempted at maxlen 40960 "
                  "(grid {1,2,4,8} at 1K/8K/32K + t1.0 solos). Zero faces "
                  "served — every banked face is the same first-decode "
                  "engine refusal, so the sweep collapses into the "
                  "refusal-summary table below rather than all-dash "
                  "concurrency tables. The pools these lanes banked at "
                  "boot remain real capacity facts (the capacity table "
                  "below) — the lane is refused at decode, not at boot.",
                  ""] + mx_lines

    # ------------------------------------------------------------ auto cliff
    L += ["## The `auto` (fp16 KV) boundary",
          "",
          "At the certified gemma posture (maxlen 40960) fp16 KV cannot "
          "cover one full 40K session — cell `gkv_auto` banks the boot "
          "refusal; `ARC_MAXLEN=16384` buys a servable pool (cell "
          "`gkv_auto16`). The MX rows above run at the full certified "
          "maxlen 40960 — their packed KV buys per-byte capacity instead "
          "(the pools in the capacity table below).",
          ""]

    # ------------------------------------------------------------ 128K annex
    # the 64K/128K steps of the packed-capacity ladder run in the r240c
    # annex (maxlen 131072). INTENDED: native MX KV buys the boot fp8 KV
    # cannot make. OUTCOME (r240c): the native gkv_m4x/gkv_mkx lanes
    # boot at 131072 with fp8-beating pools but fatal at the first
    # decode request (the same hd512 refusal) -- zero served faces; the
    # 128K gemma capacity record is carried by the WEIGHTS lane
    # (gm4x: W4A16 + fp8 KV, 26/26 faces served, the mxfp4 report).
    L += ["## The 128K annex — what actually buys the capacity fp8 cannot",
          "",
          "The r240b gemma cells above run at the certified maxlen 40960. "
          "The 64K/128K steps of the ladder need maxlen 131072, where "
          "fp8 KV no longer boots on this engine (r239: one 40K session "
          "needs 5.83 GiB against a 5.64 GiB pool — est. max 120704 "
          "tokens). The native packed-KV lanes boot at the full 131072 "
          "(mxfp4-KV pool 238,497 tokens, mxk8v4-KV 162,180) — but both "
          "then fatal on the same hd512 first-decode refusal as their "
          "r240b counterparts, so every `gkv_m4x`/`gkv_mkx` face banked "
          + (("as zero-served refusal artifacts (superseded history — "
              "the update below carries the fix and the measured "
              "rows). " if CURRENT else
              "as zero-served refusal artifacts (superseded history — "
              "the cert31 update below carries the fix and the measured "
              "rows). ") if g31 else
             "with zero served requests (the all-dash rows below). ")
          + "The "
          "128K capacity story that SERVES rides the weights lane: "
          "**`gm4x` — MXFP4 W4A16 weights + fp8_e4m3 KV at maxlen "
          "131072, pool 288,972 tokens — boots and serves the full "
          "128K posture (26/26 faces: 28.3 tok/s single-stream decode "
          "@ c131072, TTFT 175.6 s; 40.1 tok/s @ 1K)**: "
          "[gemma-4-31b-mxfp4.md](gemma-4-31b-mxfp4.md)."
          + ((" **Cert31 update (r287)**: the hd512 refusal the r240c "
              "annex banked is FIXED by the r278 windowed-Triton reroute "
              "(PR #217) — the r287 completion ladder re-measures "
              "`gkv_m4` and `gkv_mk` as SOLO ladders at maxlen 131072 "
              "on the certified image, so the native packed-KV lanes now "
              "serve the 64K/128K rungs too (the KV-dtype table above); "
              "the all-dash rows below remain the r240c-era refusal "
              "record." if not g31 else
              (" **Update (r287 + r288)**: the hd512 refusal the "
               "r240c annex banked is FIXED by the r278 windowed-Triton "
               "reroute (PR #217) — the r287 completion ladder measured "
               "`gkv_m4` and `gkv_mk` as SOLO ladders at maxlen 131072 "
               "(the KV-dtype table above), and the r288 conc battery "
               "measured their 64K/128K conc grids (the measured rows "
               "below; a `-` rung is the pool's KV_CAP point — the "
               "grid ends where capacity ends). The r240c `gkv_m4x`/"
               "`gkv_mkx` all-dash refusal rows are superseded history "
               "(the pools they banked at boot remain real capacity "
               "facts)."
               if CURRENT else
               " **Cert31 update (r287 + r288)**: the hd512 refusal the "
               "r240c annex banked is FIXED by the r278 windowed-Triton "
               "reroute (PR #217) — the r287 completion ladder measured "
               "`gkv_m4` and `gkv_mk` as SOLO ladders at maxlen 131072 "
               "on the certified image (the KV-dtype table above), and "
               "the r288 conc battery measured their 64K/128K conc grids "
               "on the same image (the measured rows below; a `-` rung "
               "is the pool's KV_CAP point — the grid ends where "
               "capacity ends). The r240c `gkv_m4x`/`gkv_mkx` all-dash "
               "refusal rows are superseded history (the pools they "
               "banked at boot remain real capacity facts)."))
             if R287 else ""),
          ""]
    ax_rows = []
    if g31:
        ax_lanes = [("mxfp4 (gkv_m4, r288)", "gkv_m4", (65536, 131072)),
                    ("mxfp8 (gkv_m8, r288)", "gkv_m8", (65536,)),
                    ("mxk8v4 (gkv_mk, r288)", "gkv_mk", (65536, 131072))]
    else:
        ax_lanes = [("mxfp4 (gkv_m4x)", "gkv_m4x",
                     (1024, 8192, 32768, 65536, 131072)),
                    ("mxk8v4 (gkv_mkx)", "gkv_mkx",
                     (1024, 8192, 32768, 65536, 131072))]
    for lab, cell, ctxs_ax in ax_lanes:
        for cv in ctxs_ax:
            d = load_conc(b139, cell, cv, 1)
            if not _conc_face_ok(d):
                ax_rows.append([lab, cv // 1024] + ["-"] * 5)
                continue
            ia = itl_agg(d) or {}
            ns = conc_concs(b139, cell, cv)
            agg_max = "-"
            if ns:
                dm = load_conc(b139, cell, cv, max(ns))
                if _conc_face_ok(dm):
                    agg_max = "{:.0f}".format(dm["agg_tps_wall"])
            ax_rows.append([lab, cv // 1024,
                            ttft_fmt(d["ttft_mean_s"]),
                            "{:.1f}".format(d["per_user_mean_tps"]),
                            "{:.1f}".format(ia.get("p50", float("nan"))),
                            "n{}".format(max(ns)) if ns else "-",
                            agg_max])
    L.append(md_table(["Lane", "Context (K)", "TTFT n1 (s)",
                       "Decode n1 (tok/s)", "ITL p50 (ms)",
                       "max banked n", "Agg @ max n (tok/s)"], ax_rows))
    L.append("")
    if g31:
        L.append("A `-` rung above is the pool's KV_CAP point (the r288 "
                 "grid ends where capacity ends), never unmeasured "
                 "coverage; the r240c"
                 + ("-era " if not CURRENT else " ")
                 + "`gkv_m4x`/`gkv_mkx` refusal "
                 "rows are superseded history (the prose above carries "
                 "the record). The weights-side rows that DID serve at "
                 "131072, and the mxfp8 control's refusal that banks "
                 "the same capacity law from the weights side "
                 "(`gm8x`, not re-measured — its refusal IS the "
                 "answer): "
                 "[gemma-4-31b-mxfp4.md](gemma-4-31b-mxfp4.md).")
    else:
        L.append("Every `-` row above is the same banked first-decode "
                 "refusal (hd512 outside the compiled D=128/256 "
                 "instantiations) — attempted, never served. The "
                 "weights-side rows that DID serve at 131072, and the "
                 "mxfp8 controls' refusal that banks the same capacity law "
                 "from the weights side: "
                 "[gemma-4-31b-mxfp4.md](gemma-4-31b-mxfp4.md).")
    L.append("")

    # ------------------ FP8 versus the weights lane (the serving 128K story)
    L += ["### FP8 versus the W4A16 weights lane — the comparison that serves",
          "",
          "The incumbent (`gf8`: online-fp8 weights + fp8_e4m3 KV at "
          "maxlen 40960) against the capacity lane (`gm4x`: MXFP4 "
          "W4A16 weights + fp8_e4m3 KV at maxlen 131072). Same KV "
          "dtype — the weights quant is the difference; the lines "
          "show the cost of the 128K posture in speed and TTFT "
          "against the fp8 lane's 32K ceiling:",
          ""]
    wl_overlay = [("fp8 weights (gf8, maxlen 40960)", "gf8"),
                  ("W4A16 weights (gm4x, maxlen 131072)", "gm4x")]
    for met, nsel, ylab, yfmt, fname, cap in [
            ("per_user_mean_tps", 1, "Per-user speed, solo (tok/s)", "{:.1f}",
             "gw_speed_ctx",
             "FP8 versus W4A16 weights — per-user speed vs context length (solo)"),
            ("ttft_mean_s", 1, "TTFT solo (s)", "{:.1f}",
             "gw_ttft_ctx",
             "FP8 versus W4A16 weights — TTFT vs context length (solo)"),
            ("agg_tps_wall", 8, "Aggregate @ c8 (tok/s)", "{:.0f}",
             "gw_agg8_ctx",
             "FP8 versus W4A16 weights — aggregate @ c8 vs context length")]:
        series = []
        for lab, cell in wl_overlay:
            pts = []
            for c in conc_ctxs(b139, cell):
                d = load_conc(b139, cell, c, nsel)
                if _conc_face_ok(d):
                    pts.append((c, d[met]))
                else:
                    pts.append((c, None))
            if any(p[1] is not None for p in pts):
                series.append((lab, pts))
        if len(series) > 1:
            chart(os.path.join(ch, fname + ".svg"), cap, series,
                  "Context length (tokens)", ylab, yfmt=yfmt,
                  hlines=(TTFT_HL if "TTFT" in cap else
                          (SPEED_HL if "speed" in cap.lower() else ())),
                  label_all=True)
            L.append(img(fname, cap))
            L.append("")
    # the comparison's own table: every labeled point on both lines in
    # one place -- the values were carried only on the two lane pages
    wl_rows = []
    for lab, cell in wl_overlay:
        for c in conc_ctxs(b139, cell):
            d = load_conc(b139, cell, c, 1)
            if not _conc_face_ok(d):
                continue
            wl_rows.append([lab.split(" (")[0] + " ({})".format(cell),
                            c // 1024,
                            "{:.1f}".format(d["ttft_mean_s"]),
                            "{:.1f}".format(d["per_user_mean_tps"])])
    if wl_rows:
        L.append("The comparison's own per-rung values (every point on "
                 "both lines, the same conc-battery faces the charts "
                 "draw):")
        L.append("")
        L.append(md_table(["Lane", "Context (K)", "TTFT solo (s)",
                           "Speed solo (tok/s)"], wl_rows))
        L.append("")
    if any(os.path.isfile(os.path.join(ch, f + ".svg"))
           for f in ("gw_speed_ctx", "gw_ttft_ctx", "gw_agg8_ctx")):
        L.append("*Interpretation:* the fp8 lane is faster per-token "
                 "but tops out at 32K (its 40960 maxlen and 56,128-token "
                 "pool); the W4A16 lane pays ~15–30 % solo speed for "
                 "the 288,972-token pool and serves rungs the 8-bit "
                 "lanes cannot boot. The lines never cross a refusal — "
                 "the fp8 line simply ends where the pool ends.")
        L.append("")

    # 8-bit 64K closure (standing directive #4: every ctx step on every
    # analyzed lane). One 64K session (ctx + 600 + 64 = 65,700 tokens)
    # fits the fp8-class pool; two do not -- the n2/4/8 points of the
    # closure grids bank as KV_CAP rows, so the closure is the n1/t1.0
    # pair per lane. gkv_m8x131 banks the mxfp8-KV lane's OWN 128K
    # refusal (fp8-class bytes: the same boundary gm8x banks from the
    # weights side). Data-gated: absent cells (old-bank oracle) skip.
    clo = [c for c in ("gf8x64", "gm8x64", "gkv_m8x64", "gkv_m8x131")
           if outcome(banks, c) != "MISSING"]
    if clo:
        L += ["### The 64K closure — the 8-bit lanes at maxlen 65536",
              "",
              "The 128K annex above is the 4-bit story. The 8-bit lanes "
              "close their ladders one rung down: at `ARC_MAXLEN=65536` "
              "a single 64K session fits every fp8-class pool, so 64K "
              "is a measurement on the serving lanes (`gf8x64` 24.1, "
              "`gm8x64` 23.7 tok/s n1) — while 128K on these lanes is "
              "the refusal `gkv_m8x131` banks from the KV side (mxfp8 "
              "KV = fp8 bytes, the 5.83-vs-5.64 GiB class) and `gm8x` "
              "from the weights side. The native mxfp8-KV cell "
              "`gkv_m8x64` is in neither class: it boots, banks the "
              "78,175-token pool, and then fatals at the first decode "
              "request on the same hd512 layers (both its faces banked "
              "with zero served requests — the `-` row below). Only "
              "4-bit budgets buy the 128K pool:",
              ""]
        clo_rows = []
        for lab, cell, cv in [("fp8_e4m3 (gf8x64)", "gf8x64", 65536),
                              ("mxfp8 weights (gm8x64)", "gm8x64", 65536),
                              ("mxfp8 KV (gkv_m8x64)", "gkv_m8x64", 65536),
                              ("mxfp8 KV @128K (gkv_m8x131)", "gkv_m8x131",
                               131072)]:
            d = load_conc(b139, cell, cv, 1)
            oc = outcome(banks, cell)
            if not _conc_face_ok(d):
                nbc = conc_face_count(b139, cell, cv)
                if cv == 131072:
                    clo_rows.append([lab, "refused", "-", "-", "-", oc])
                elif nbc:
                    # booted + banked faces, but zero served (the
                    # hd512 decode refusal): show the banked gate
                    # line re-audited, not the vacuous CONC_OK alone
                    clo_rows.append([lab, "decode-refused", "-", "-", "-",
                                     "{} (vacuous — 0/{} faces served)"
                                     .format(oc, nbc)])
                else:
                    clo_rows.append([lab, "-", "-", "-", "-", oc])
                continue
            d1 = load_conc(b139, cell, cv, 1, "1.0")
            ia = itl_agg(d) or {}
            clo_rows.append([lab, ttft_fmt(d["ttft_mean_s"]),
                             "{:.1f}".format(d["per_user_mean_tps"]),
                             "{:.1f}".format(ia.get("p50", float("nan"))),
                             ("{:.1f}".format(d1["per_user_mean_tps"])
                              if _conc_face_ok(d1) else "-"), oc])
        L.append(md_table(["Lane (cell)", "TTFT n1 (s)", "Decode n1 (tok/s)",
                           "ITL p50 (ms)", "Decode n1 t1.0 (tok/s)",
                           "outcome"], clo_rows))
        L.append("")
        L.append("`CONC_OK (vacuous — 0/N faces served)` is the r240c "
                 "gate line re-audited at report time: the gate printed "
                 "CONC_OK on face-file existence, the audit re-counts "
                 "served requests from the banked JSONs (VERDICT "
                 "r240b/r240c). A `decode-refused` row carries no "
                 "measurements.")
        L.append("")

    # ------------------------------------------------------------ capacity
    L += ["## Capacity (gemma pools)",
          "",
          "Session footprint = ctx + 600 + 64 tokens; pool = per-boot "
          "parsed (`posture.txt`):",
          ""]
    cap_entries = [("fp8_e4m3", "gf8"), ("auto@16384", "gkv_auto16"),
                   ("mxfp4 (MX KV)", "gkv_m4"), ("mxfp8 (MX KV)", "gkv_m8"),
                   ("mxk8v4 (MX KV)", "gkv_mk"),
                   ("mxfp4@128K (annex)", "gkv_m4x"),
                   ("mxk8v4@128K (annex)", "gkv_mkx"),
                   ("mxfp8@64K (annex)", "gkv_m8x64")]
    cap_rows = []
    for dt, cell in cap_entries:
        pool, pool_src = pool_of(banks, cell)
        if not pool:
            # r315: the auto@16384 row's source cell was EMPTY under
            # the flag (POOL_FACTS has no entry and the probe banked
            # no posture) -- an unlabeled all-dash row reads as a
            # missing-data gap. Under R287 the banked refusal itself
            # is the source; flag-off keeps the historical empty cell
            # (law 10).
            src = POOL_FACTS.get(cell, ("", ""))[1]
            if R287 and cell == "gkv_auto16" and not src:
                src = ("banked BOOT_FAIL at both postures (r240b "
                       "gkv_auto/gkv_auto16: 8.23/6.9 GiB needed vs "
                       "5.63 available)")
            cap_rows.append([dt] + ["-"] * 6 + [src])
            continue
        cap_rows.append([dt, _fmt_comma(pool)] +
                        [f"{pool // (cv + OVERHEAD)}"
                         for cv in (1024, 8192, 32768, 65536, 131072)] +
                        [pool_src])
    L.append(md_table(["dtype (cell)", "Pool (tok)", "@1K", "@8K", "@32K",
                       "@64K", "@128K", "pool source"], cap_rows))
    L.append("")
    L.append("The @64K/@128K cells are whole-pool arithmetic; for the "
             "maxlen-40960 rows the rung is also beyond `max_model_len` — "
             "there the boundary, not the number, is the story.")
    L.append("")

    # ------------------------------------------------------------ config deltas
    L += ["## Configuration (copyable deltas on the certified gemma posture)",
          "",
          md_table(["dtype", "cell", "delta"], [
              ["fp8_e4m3", "gf8", "(none — incumbent)"],
              ["auto", "gkv_auto16",
               ("ARC_KVDTYPE=auto ARC_MAXLEN=16384 — banked BOOT_FAIL "
                "(refuses at 40960 too: 8.23 GiB needed)"
                if R287 else
                "ARC_KVDTYPE=auto ARC_MAXLEN=16384")],
              ["auto", "gkv_auto", "ARC_KVDTYPE=auto — refuses at 40960"],
              ["mxfp4", "gkv_m4",
               "ARC_QUANT=fp8 ARC_KVDTYPE=mxfp4 ARC_MXKV_NATIVE=1"],
              ["mxfp8", "gkv_m8",
               "ARC_QUANT=fp8 ARC_KVDTYPE=mxfp8 ARC_MXKV_NATIVE=1"],
              ["mxk8v4", "gkv_mk",
               "ARC_QUANT=fp8 ARC_KVDTYPE=mxk8v4 ARC_MXKV_NATIVE=1"],
              ["mxfp4@128K", "gkv_m4x",
               "ARC_QUANT=fp8 ARC_KVDTYPE=mxfp4 ARC_MXKV_NATIVE=1 "
               "ARC_MAXLEN=131072"],
              ["mxk8v4@128K", "gkv_mkx",
               "ARC_QUANT=fp8 ARC_KVDTYPE=mxk8v4 ARC_MXKV_NATIVE=1 "
               "ARC_MAXLEN=131072"],
              ["mxfp8@64K", "gkv_m8x64",
               "ARC_QUANT=fp8 ARC_KVDTYPE=mxfp8 ARC_MXKV_NATIVE=1 "
               "ARC_MAXLEN=65536 — the 64K closure"],
              ["mxfp8@128K", "gkv_m8x131",
               "ARC_QUANT=fp8 ARC_KVDTYPE=mxfp8 ARC_MXKV_NATIVE=1 "
               "ARC_MAXLEN=131072 — refusal probe"],
              ["fp8_e5m2", "gkv_e5m2", "ARC_KVDTYPE=fp8_e5m2 — refusal probe"]]),
          "",
          "The full gemma fp8 lane invocation: "
          "[gemma-4-31b-fp8.md](gemma-4-31b-fp8.md).",
          ""]

    # ------------------------------------------------------------ charts
    gsnap_ctxs = _chart_ctxs(banks, KVDTS_G)
    gsnap_lab = "the banked rung ladder" if R287 else "8K/32K"
    L += ["## FP8 versus the alternatives — the charts in one place",
          "",
          "Every chart holds the weights lane constant unless the "
          "comparison IS the weights lane, and varies the KV dtype; "
          "the fp8_e4m3 incumbent (`gf8`) is the control series. A "
          "missing bar or point is a banked refusal (boot, capacity "
          "cliff"
          + (", or maxlen refusal) — never unmeasured coverage."
             if R287 else
             ", or the hd512 first-decode refusal) — never "
             "unmeasured coverage."),
          "",
          "### The "
          + ("context ladder — every servable dtype versus fp8, "
             "every banked rung" if R287 else
             "8K/32K snapshot — every servable dtype versus fp8"),
          ""]
    for met, agg, ylab, yfmt, fname, cap in [
            ("ttft_mean_s", False, "TTFT (s)", "{:.1f}", "kvdtg_ttft",
             "TTFT by KV-cache dtype (gemma, solo {})".format(gsnap_lab)),
            ("per_user_mean_tps", False, "Decode speed (tok/s)", "{:.0f}",
             "kvdtg_decode",
             "Solo decode speed by KV-cache dtype (gemma, {})".format(gsnap_lab)),
            ("agg_tps_wall", True, "Aggregate @ c8 (tok/s)", "{:.0f}",
             "kvdtg_agg8",
             "Aggregate throughput @ c8 by KV-cache dtype (gemma, {})".format(gsnap_lab))]:
        groups = [dt for dt, _c, _n in KVDTS_G]
        values = []
        for dt, cell, _n in KVDTS_G:
            row = []
            for cv in gsnap_ctxs:
                v = None
                if cell in KV139_G_CELLS:
                    # r287: the solo series reads the completion bank's
                    # gold faces (the cert31 fix serves the gkv lanes);
                    # the c8 aggregate keeps its r240b conc owner
                    if in_completion_bank(banks, cell) and not agg:
                        f = ctx_face(b138, cell, cv)
                        if f:
                            v = (f["ttft_s"] if met == "ttft_mean_s"
                                 else f["decode_tps"])
                    else:
                        d = load_conc(b139, cell, cv, 8 if agg else 1)
                        if _conc_face_ok(d):
                            v = d[met]
                else:
                    f = kv_solo_face(banks, cell, cv)
                    if f:
                        v = (f["ttft_s"] if met == "ttft_mean_s"
                             else f["decode_tps"] if not agg else None)
                row.append(v)
            values.append(row)
        bars(os.path.join(ch, fname + ".svg"), cap,
             groups, ["{}K ctx".format(cv // 1024) for cv in gsnap_ctxs],
             values, ylab, yfmt=yfmt,
             hlines=TTFT_HL if "TTFT" in cap else ())
        if os.path.isfile(os.path.join(ch, fname + ".svg")):
            L.append(img(fname, cap))
            L.append("*Interpretation:* a missing bar is a banked boot "
                     "refusal, KV_CAP point"
                     + (", or maxlen refusal — never unmeasured "
                        "coverage."
                        if R287 else
                        ", or the hd512 first-decode refusal — never "
                        "unmeasured coverage."))
            L.append("")
    # MX aggregate-vs-conc charts (the {1,2,4,8} ladder as a picture)
    _mx_conc_charts(b139, MX_G_CELLS, (1024, 8192, 32768), ch,
                    "gemma online-fp8", "mxg_agg", L)
    # the r287 completion ladder (gkv lanes serving on cert31)
    L = _r287_ladder_section(banks, MX_G_CELLS, L)
    # pool bars
    L += ["### Gemma KV pool by dtype — the capacity axis",
          ""]
    groups, vals = [], []
    for dt, cell in cap_entries:
        pool, _src = pool_of(banks, cell)
        groups.append(dt)
        vals.append([pool])
    bars(os.path.join(ch, "kvdtg_pool.svg"),
         "Gemma KV pool by dtype (tokens, per-boot parsed)",
         groups, ["KV pool"], vals, "KV pool (tokens)", yfmt="{:,.0f}")
    L.append(img("kvdtg_pool", "Gemma KV pool by dtype — the dtype "
                              "menu's real axis"))
    L.append("")
    L.append("Banks: " + kv_bank_prefix(banks, [
        "gf8", "gkv_m4", "gkv_m8", "gkv_mk", "gkv_auto16", "gkv_auto",
        "gkv_e5m2", "gkv_m4x", "gkv_mkx", "gkv_m8x64", "gkv_m8x131"])
             + "r240b `results/2026-11-24-p647-r240b-conc/` (the gemma "
             "kv cells + the gf8 ladder), r240 "
             "`results/2026-11-24-p647-r240-reports/`; knob: `ARC_KVDTYPE` "
             "in `tools/serve_arc_b70.sh`. The qwen-side comparison: "
             "[qwen3.8-27b-fp8-kv-cache-dtype.md](qwen3.8-27b-fp8-"
             "kv-cache-dtype.md).")
    L = drop_missing_imgs(L, out)
    with open(os.path.join(out, "gemma-4-31b-kv-cache-dtype.md"), "w",
              encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")


# --------------------------------------------------------- methodology

def methodology_report(banks, out, date):
    c31 = conc31_banks(banks)
    if R287 and c31:
        banks_txt = ("`results/2026-11-29-p649-r287-complete/` (r287, "
                     "the completion bank), "
                     "`results/2026-11-24-p647-r240-reports/` (r240), "
                     + ", ".join("`{}`".format(bank_ref(b)) for b in c31)
                     + (" (the conc-completion battery: the conc grids, "
                        "gemma half r288 + qwen half r290), "
                        if CURRENT else
                        " (the conc-completion battery: cert31 conc grids, "
                        "gemma half r288 + qwen half r290), ")
                       + "`results/2026-11-25-p647-r241-mxkv-lmcfree/` "
                       "(r241, superseded by the conc-completion "
                       "re-measurement), "
                       "`results/2026-11-24-p647-r240b-conc/` (r240b, "
                       "superseded), "
                       "`results/2026-11-24-p647-r240c-gemma128k/` (gemma "
                       "128K annex + 64K closure; the gm8x control rows "
                       "stay this bank's)")
    elif R287:
        banks_txt = ("`results/2026-11-29-p649-r287-complete/` (r287, "
                     "the completion bank), "
                     "`results/2026-11-24-p647-r240-reports/` (r240), "
                     "`results/2026-11-25-p647-r241-mxkv-lmcfree/` "
                     "(r241), "
                     "`results/2026-11-24-p647-r240b-conc/` (r240b), "
                     "`results/2026-11-24-p647-r240c-gemma128k/` (gemma "
                     "128K annex + 64K closure)")
    else:
        banks_txt = ("`results/2026-11-24-p647-r240-reports/` (r240), "
                     "`results/2026-11-24-p647-r240b-conc/` (r240b), "
                     "`results/2026-11-24-p647-r240c-gemma128k/` (gemma "
                     "128K annex + 64K closure)")
    L = ["# Benchmark methodology — the performance reports",
         "",
         md_table(["Field", "Value"], [
             ["Harnesses", "`tools/ar/p138/p138_face.py` (solo), "
              "`tools/ar/p139/p139_conc.py` (concurrency)"],
             ["Banks", banks_txt],
             ["Engine", ("vLLM v0.30.0 — vllm-arc fork, current certified "
                         "image `{}` (the reports' measurement legs ran "
                         "on its byte-identical default posture; "
                         "per-report banks cited below), XPU graphs, TP2"
                         .format(CUR_IMAGE)
                         if CURRENT else
                         "vLLM v0.30.0 — vllm-arc fork, image "
                         "`{}`, XPU graphs, TP2".format(IMAGE))],
             ["Hardware", "2x Intel Arc Pro B70 (BMG-G31, 32 GB each), "
              "host 64 GB RAM, close-out F defaults"],
             ["Date", date]]),
         "",
         "## What each report measures",
         "",
         "User-facing performance: how many concurrent requests a "
         "configuration supports at a given context length before streaming "
         "speed or first-token wait degrade below the user-experience bands. "
         "Every number comes from a banked face JSON; nothing is estimated "
         "except where explicitly marked (`~` capacity estimates, derived "
         "queue decomposition).",
         "",
         "## Metrics",
         "",
         md_table(["Metric", "Definition"], [
             ["TTFT", "Request submission (common barrier) to the first "
              "streamed token, client-side on the rig loopback. At "
              "concurrency 1 this is pure prefill (queue ~0)."],
             ["Per-user speed", "600 output tokens / decode window "
              "(`total - ttft`) per request — spec-aware: with MTP one "
              "stream chunk carries multiple accepted tokens, and the "
              "numerator is the true token count, not the chunk count."],
             ["Aggregate throughput", "n x 600 tokens / wall clock, where "
              "wall is the slowest request's total. Includes the "
              "staggered-start and slowest-user tail: the honest "
              "saturated-burst number."],
             ["Prefill rate", "Context length / TTFT at concurrency 1 "
              "(client-observed; includes chunk drain and the "
              "decode-transition tail — the engine-side device rate is "
              "higher)."],
             ["ITL p50/p90/p99", "Gaps between consecutive streamed chunks, "
              "per request; aggregated as median-of-p50s and max-of-p90/p99 "
              "(worst user)."],
             ["Added wait (n)", "ttft_mean(n) - ttft_mean(1): derived "
              "queue+prefill-share stagger under the barrier burst."],
             ["Scaling efficiency", "aggregate(n) / (n x aggregate(1)); "
              "100% = ideal linear scaling."],
             ["KV pool", "Parsed from the booted engine log "
              "(`KV cache size: N tokens`) and banked per cell in "
              "`posture.txt`."]]),
         "",
         "## Presentation conventions",
         "",
         "Every line chart in these reports measures **context length on "
         "the x-axis** — the deployment variable you choose; concurrency "
         "is the series (one line per request count, 1-8). The x-axis is "
         "**linear**: every measured context length gets one equally "
         "spaced slot (1K, 8K, 32K, 64K, 128K … in even steps, no "
         "logarithmic compression, no skipped middle labels), and the "
         "axis stops at the highest context actually measured — an "
         "unmeasured trailing context never occupies a slot. Where the "
         "concurrency sweep skipped a context the single-request line "
         "and its band edge are completed from "
         "that configuration's solo faces — the same single-request "
         "measurement on the same certified image; the loaded lines keep "
         "their measured points, and every line connects its measured "
         "points straight across an empty slot — no marker ever sits at "
         "a rung nothing measured. Derived-metric charts (queue stagger, "
         "scaling efficiency) keep the full ladder on the axis with an "
         "empty slot where the metric was not measured. Every context "
         "axis keeps the canonical rung ladder (1K, 8K, 32K, 64K, 128K) "
         "up to its highest measured context — a rung nothing measured "
         "(64K on the gemma boots) or a derived metric could not be "
         "computed for renders as a labelled empty slot, never an axis "
         "that jumps 32K to 128K. Context tables obey the same law: "
         "every canonical rung up to the highest measured context gets "
         "a row — an unmeasured rung shows `-` in its measured columns "
         "(the KV-pool capacity column still computes from the banked "
         "pool arithmetic), and a concurrency-sweep rung nothing was "
         "scheduled for keeps its heading with an explicit not-measured "
         "note. A line break only appears where a measurement failed "
         "mid-series (a banked failed face), and band shading spans the "
         "measured envelope the same way — its edges follow their "
         "measured points. The gemma MXFP4 tables and charts "
         "carry the 128K annex-boot measurements, same image and "
         "quantization posture (the annex section quantifies both "
         "boots' agreement at the shared contexts). Range-band "
         "charts show the measured envelope across concurrency (top edge "
         "= single request, bottom edge = maximum tested concurrency; for "
         "TTFT the envelope inverts — the loaded worst user is the top "
         "edge). Every chart point carries its value label, and dashed "
         "horizontal lines mark the user-experience thresholds from the "
         "bands below. Categorical comparisons (KV dtype, sampling "
         "temperature, per-config leaderboards) use bar charts. Each "
         "section places its table and its chart under the same heading, "
         "with an *Interpretation:* paragraph that reads the banked "
         "numbers — the analysis ships with the data. Presentation format "
         "follows the public millstoneai.com inference-benchmark pages, "
         "extended with copyable byte-exact configurations, banked "
         "refusal records, and spec-aware MTP accounting.",
         "",
         "## User-experience bands",
         "",
         "### Streaming speed",
         "",
         md_table(["Speed", "Experience"], SPEED_BANDS),
         "",
         "### Time to first token",
         "",
         md_table(["TTFT", "Experience"], TTFT_BANDS),
         "",
         "## Use-case thresholds",
         "",
         "The use-case guidance in each report applies the band edges: "
         "interactive work holds TTFT < 10 s (top of the *slow* band) and "
         "speed >= 15 tok/s (the *acceptable* floor); batch document "
         "processing holds the speed bar only. Capacity is the largest "
         "measured concurrency where both bars hold; `~` marks a linear "
         "estimate between two measured points.",
         "",
         "## Prompt law (cold prefill, always)",
         "",
         "Every face and every concurrency slot uses a unique seeded-random "
         "prompt (seed derives from the face tag and slot). Two reasons: "
         "shared prefixes would retrieve from the prefix cache and stop "
         "measuring prefill; and identical prompts across slots would "
         "corrupt the concurrency measurement. The flip side: all TTFT "
         "numbers here are worst-case cold prefill — production traffic "
         "with prefix caching (LMCache — enabled in the certified posture "
         "on the weights lanes; the MX KV lanes certify LMC-free) "
         "pays TTFT only for new tokens.",
         "",
         "## Honest limits",
         "",
         "- Client-side timing only: queue wait is derived "
         "(ttft_mean(n) - ttft_mean(1)), not exported by the engine.",
         "- No GPU telemetry (utilization, power, temperature) is captured "
         "in these banks.",
         "- A concurrency face requires all n requests to succeed "
         "(`n_fail = 0`); failed faces are banked and shown, never averaged "
         "away. Zero-request faces (the JSON a dead engine answers with "
         "`Connection refused`) still fail this definition — the cell "
         "outcome line `CONC_OK` printed by the r240b/r240c gate scripts "
         "checked face-file existence, not served requests, so those "
         "gate lines are re-audited here: every number in these reports "
         "comes from faces with `n_ok > 0`, and every all-vacuous lane "
         "renders into its banked refusal class instead (the gemma "
         "native MX-KV lanes' hd512 first-decode refusal; the qwen "
         "packed lanes' mid-sweep engine deaths — re-classified "
         "2026-11-25 as posture-confounded: r240b forced ARC_LMC=1 "
         "over the MX cells, re-measured LMC-free in r241). VERDICTs: "
         "`results/2026-11-24-p647-r240b-conc/`, "
         "`results/2026-11-24-p647-r240c-gemma128k/`"
         + (", " + ", ".join("`{}`".format(bank_ref(b)) for b in c31)
            + (" (the conc-completion battery; the r278 fix re-measured "
               "the gemma MX lanes clean)."
               if CURRENT else
               " (the conc-completion battery; the r278 fix re-measured "
               "the gemma MX lanes clean on cert31).")
            if c31 and R287
            else "."),
         "- By-design capacity skips (pool < n x (ctx + 664)) are recorded "
         "as `KV_CAP` rows in the gate log — the measured capacity wall, "
         "not a failure.",
         "- A dtype or posture that refuses to boot is a valid, banked "
         "outcome with its serve log. A lane that boots but cannot serve "
         "(the gemma hd512 decode refusal) is the same class of banked "
         "outcome — its pools are real, its faces carry no measurements.",
         "",
         "## Reproducing",
         "",
         "Each report's **Configuration** block is the byte-exact validated "
         "invocation (`tools/serve_arc_b70.sh` + the banked posture echo). "
         "The gate scripts are `tools/ar/r240_reports_cert28.sh` (solo "
         "faces), `tools/ar/r240b_conc_cert28.sh` (concurrency matrix) "
         "and `tools/ar/r240c_gemma128k_cert28.sh` (gemma 128K annex)"
         + ("; the conc-completion battery's halves are "
            "`tools/ar/r288_conc_battery.sh` (gemma) and "
            "`tools/ar/r290_conc_battery.sh` (qwen)" if c31 and R287
            else "")
         + "; "
         "reports regenerate with `tools/ar/p139/p139_report.py`."]
    with open(os.path.join(out, "METHODOLOGY.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")


# ---------------------------------------------------------------- index

def _peak(banks, cfg):
    f = None
    for ctxv in cfg["ctxs"]:
        g = solo_face(banks, cfg["cell"], ctxv)
        if g and (f is None or g["decode_tps"] > f["decode_tps"]):
            f = g
    return f'{f["decode_tps"]:.1f} tok/s @ {f["ctx"] // 1024}K' if f else "-"


def _uc_short(banks, cfg, uc, lastc):
    b139 = banks[1:]
    uctx = uc["ctx"] if uc["ctx"] is not None else lastc
    # main cell first; the annex cell serves the merged 128K contexts
    for cell in [cfg["cell"]] + ([cfg["annex"]["cell"]]
                                 if cfg.get("annex") else []):
        cd = {n: d for n, d in
              ((n, load_conc(b139, cell, uctx, n))
               for n in conc_concs(b139, cell, uctx))}
        if any(_conc_face_ok(d) for d in cd.values()):
            cap, note = uc_verdict(cd, uc)
            if note:
                return note.split(" (")[0]
            return f"{cap} req"
    return "-"


def index_report(banks, out, date):
    ch = os.path.join(out, "charts")
    qcfgs = [c for c in CONFIGS if c["plan"].startswith("qwen")]
    gcfgs = [c for c in CONFIGS if c["plan"] == "gemma"]
    ladders = {}   # fname -> (sorted ctxs, [(legend label, {ctx: cell str})])
    for fam, cfgs, tag in [(qcfgs, qcfgs, "qwen3.8-27b"), (gcfgs, gcfgs, "gemma-4-31b")]:
        for met, ylab, yfmt, fname, cap, zeroy in [
                ("decode_tps", "Decode speed (tok/s)", "{:.0f}", tag + "_all_decode",
                 "{}: solo decode speed vs context (all configs, t0.0)".format(tag.capitalize()), True),
                ("ttft_s", "TTFT (s)", "{:.1f}", tag + "_all_ttft",
                 "{}: TTFT vs context (all configs, t0.0)".format(tag.capitalize()), False)]:
            series = []
            # r337: capture the same faces the chart draws, in the
            # chart's own label formats -- the README emits them as the
            # chart's companion table so every label has a same-page
            # carrier (the r336 carrier law extended to the index page)
            lrows, lctxs = [], set()
            for c in cfgs:
                pts = []
                cells = {}
                for ctxv in c["ctxs"]:
                    f = solo_face(banks, c["cell"], ctxv)
                    pts.append((ctxv, f[met] if f else None))
                    if f:
                        cells[ctxv] = yfmt.format(f[met])
                    lctxs.add(ctxv)
                ann = c.get("annex")
                if ann:   # the annex boot's solo face extends the ladder
                    af = _annex_solo_face(banks[1:], ann["cell"], 131072)
                    if af:
                        pts.append((131072, af[met]))
                        cells[131072] = yfmt.format(af[met])
                        lctxs.add(131072)
                pts.sort()
                lab = "{} {}".format(c["quant"].split(" (")[0], c["mtp"])
                series.append((lab, pts))
                lrows.append((lab, cells))
            ladders[fname] = (sorted(lctxs), lrows)
            chart(os.path.join(ch, fname + ".svg"), cap, series,
                  "Context length (tokens)", ylab, yfmt=yfmt, y_from_zero=zeroy,
                  hlines=SPEED_HL if "speed" in cap.lower() else TTFT_HL)
        # conc-8 comparison bars (per-user mean + aggregate) at 8K
        groups, pv, av = [], [], []
        for c in cfgs:
            d8 = load_conc(banks[1:], c["cell"], 8192, 8)
            groups.append("{} {}".format(c["quant"].split(" (")[0].replace(" W4A16", ""),
                                     c["mtp"].replace("no MTP", "k0")))
            pv.append([d8["per_user_mean_tps"] if _conc_face_ok(d8) else None])
            av.append([d8["agg_tps_wall"] if _conc_face_ok(d8) else None])
        if any(v[0] is not None for v in pv):
            bars(os.path.join(ch, "{}_all_c8user.svg".format(tag)),
                 "{}: per-user speed @ concurrency 8 (8K ctx, t0.0)".format(tag.capitalize()),
                 groups, ["per-user mean"], pv, "Per-user mean speed (tok/s)",
                 yfmt="{:.0f}", hlines=SPEED_HL)
        if any(v[0] is not None for v in av):
            bars(os.path.join(ch, "{}_all_c8agg.svg".format(tag)),
                 "{}: aggregate throughput @ concurrency 8 (8K ctx, t0.0)".format(tag.capitalize()),
                 groups, ["aggregate"], av, "Aggregate throughput (tok/s)", yfmt="{:.0f}")

    c31 = conc31_banks(banks)
    if R287:
        gen_txt = ("Generated {} from the r287 completion bank "
                   "(`results/2026-11-29-p649-r287-complete/`) — the"
                   + (" cert31 re-measurement of the reports-completion "
                      "law: "
                      if not CURRENT else
                      " reports-completion-law re-measurement: ")
                   + "solo GOLD "
                   "(cold) + WARM prefix-cached twins at every rung "
                   "(1K/8K/32K/64K/128K), per-boot master env census, and the "
                   "gemma MX-KV lanes serving"
                   + (" on cert31" if not CURRENT else "")
                   + " (the r278 "
                   "windowed-Triton reroute) — plus the r240 solo bank "
                   "(`results/2026-11-24-p647-r240-reports/`), "
                   + (", ".join("`{}`".format(bank_ref(b)) for b in c31)
                      + (" (the conc-completion battery: the conc grids — "
                         "gemma half r288, qwen half r290), the superseded "
                         "cert28 conc banks (r241/r240b/r240c — the "
                         if CURRENT else
                         " (the conc-completion battery: cert31 conc grids — "
                         "gemma half r288, qwen half r290), the superseded "
                         "cert28 conc banks (r241/r240b/r240c — the ")
                        + "historical record; the gm8x 8-bit 128K control "
                        "keeps its r240c refusal rows, deliberately not "
                        "re-measured: the refusal IS the capacity fact)."
                      if c31 else
                      "the r241 LMC-free "
                      "MX conc grids "
                      "(`results/2026-11-25-p647-r241-mxkv-lmcfree/`), the r240b "
                      "conc bank (`results/2026-11-24-p647-r240b-conc/`) and the "
                      "gemma 128K annex / 64K closure "
                      "(`results/2026-11-24-p647-r240c-gemma128k/`) — the conc "
                      "grids stay cert28-era until the r288 conc battery "
                      "re-measures them on the certified image.")
                   ).format(date)
    else:
        gen_txt = ("Generated {} from the r240 bank "
                   "(`results/2026-11-24-p647-r240-reports/`) + r240b bank "
                   "(`results/2026-11-24-p647-r240b-conc/`) + gemma 128K annex / 64K "
                   "closure (`results/2026-11-24-p647-r240c-gemma128k/`) + the r241 "
                   "LMC-free re-measurement of the MX KV lanes "
                   "(`results/2026-11-25-p647-r241-mxkv-lmcfree/`) — the full "
                   "battery re-run on the certified image by the 2026-11-24 currency "
                   "campaign, MX KV lanes corrected by the 2026-11-25 r241 "
                   "posture-confound re-measurement.".format(date))
    L = ["# Performance reports — 2x Intel Arc Pro B70 (vllm-arc {})".format(
             "cert32" if CERT32 else IMG_TAG),
         "",
         "World-class close-out reports per model x quantization x MTP "
         "posture: executive summary and key findings, use-case guidance "
         "with capacity verdicts, system throughput, UX-banded speed and "
         "TTFT, capacity analysis, technical analysis (queue decomposition, "
         "prefill, ITL, scaling efficiency), concurrency sweeps {1,2,3,4,8}, "
         "temperature analysis, the full copyable configuration, and charts. "
         "Every line chart measures context length on the x-axis "
         "(concurrency is the series), range bands span the measured "
         "envelope, and each section carries its table, its chart, and an "
         "interpretation together. " + gen_txt,
         ""]
    if CERT32:
        # r318: the index ships at the cert32 release -- the title and a
        # provenance paragraph (the main-currency law: the index points
        # at the latest certified release). The ladders themselves are
        # cert31-capture and unchanged on cert32 -- the release's only
        # engine delta is the default-off fp8-KV continuation override,
        # whose lane is the kv-report annex section.
        L += ["Shipped at the cert32 release "
              "(`rel/v0.30.0-b70-cert32`): every default-posture ladder "
              "above is unchanged on cert32 (the release's only engine "
              "delta is the default-off fp8-KV continuation override), "
              "and the cert32-defining lane is the annex section of "
              "[`qwen3.8-27b-fp8-kv-cache-dtype.md`]"
              "(qwen3.8-27b-fp8-kv-cache-dtype.md) — opt-in "
              "`ARC_FP8_CONT=1`, TTFT −23.3 % at the 131072 rung "
              "(`results/2026-12-01-p649-r299-fp8cont/` + "
              "`results/2026-12-01-p649-cert32-battery-r301/`, the fpc "
              "cell).",
              ""]
    L += ["Metric definitions, UX bands and thresholds: "
          "[METHODOLOGY.md](METHODOLOGY.md).",
          ""]

    def _annex_col(c):
        ax = c.get("annex")
        if not ax:
            return "-"
        d1 = load_conc(banks[1:], ax["cell"], 131072, 1)
        apool, _s = pool_of(banks, ax["cell"])
        if _conc_face_ok(d1):
            cap = apool // (131072 + OVERHEAD) if apool else None
            return "{:.1f} tok/s solo · cap {}".format(
                d1["per_user_mean_tps"], cap if cap else "?")
        return outcome(banks, ax["cell"])

    def cfg_rows(cfgs, annex_col=False):
        rows = []
        for c in cfgs:
            d8 = load_conc(banks[1:], c["cell"], 8192, 8)
            lastc = max(c["ctxs"])
            r = [
                "[{}]({}.md)".format(c["slug"], c["slug"]), c["quant"], c["mtp"],
                _peak(banks, c),
                ("{:.1f}".format(d8["per_user_mean_tps"])) if _conc_face_ok(d8) else "-",
                ("{:.0f}".format(d8["agg_tps_wall"])) if _conc_face_ok(d8) else "-",
                _hr_col(d8["agg_tps_wall"]) if _conc_face_ok(d8) else "-",
                ttft_fmt(d8["ttft_max_s"]) if _conc_face_ok(d8) else "-",
                _uc_short(banks, c, USE_CASES[0], lastc),
                outcome(banks, c["cell"])]
            if annex_col:
                r.append(_annex_col(c))
            rows.append(r)
        return rows

    hdr = ["Report", "Precision", "MTP", "Peak decode (solo)",
           "Per-user @ c8, 8K", "Agg @ c8, 8K", "Tokens/hr @ c8",
           "TTFT max @ c8 (s)", "Chat capacity (8K)", "Outcome"]

    def _hr_col(tps):
        v = tps * 3600
        return f"{v / 1e6:.2f}M" if v >= 1e6 else f"{int(v / 1e3)}K"
    L += ["## Qwen3.8-27B (dense hybrid-GDN, MTP k3 and no-MTP)", ""]
    L.append(md_table(hdr, cfg_rows(qcfgs)))
    L += ["", "## Gemma-4-31B (dense hybrid, no MTP head; 128K annex on MXFP4)", ""]
    L.append(md_table(hdr + ["128K annex"], cfg_rows(gcfgs, annex_col=True)))
    L += ["", "## Cross-cutting", "",
          "- [KV-cache dtype comparison — both models + TurboQuant + capacity "
          "cliffs](qwen3.8-27b-fp8-kv-cache-dtype.md)",
          "- [KV-cache dtype comparison — gemma-4-31B: the attempted MX "
          "KV lanes (refused at decode: hd512) + the auto/e5m2 "
          "refusals](gemma-4-31b-kv-cache-dtype.md)",
          "- [Benchmark methodology](METHODOLOGY.md)",
          ""]
    # r337: every line chart ships with its own ladder table -- the
    # chart's own per-rung values in the chart's own label formats, so
    # every chart label on the index page traces to a same-page table
    # cell (the r336 carrier law; the @ c8 bars below need no new
    # table -- their values ARE the summary tables' own c8 columns)
    for nm, cap in [("qwen3.8-27b_all_decode", "Qwen: solo decode speed vs context (all configs)"),
                    ("qwen3.8-27b_all_ttft", "Qwen: TTFT vs context (all configs)"),
                    ("gemma-4-31b_all_decode", "Gemma: solo decode speed vs context (all configs)"),
                    ("gemma-4-31b_all_ttft", "Gemma: TTFT vs context (all configs)")]:
        if not os.path.isfile(os.path.join(ch, nm + ".svg")):
            continue
        L.append(img(nm, cap))
        L.append("")
        if nm in ladders:
            ctxs, rows = ladders[nm]
            L.append("The chart's own per-rung values (every labeled "
                     "point on every line — the same solo faces):")
            L.append("")
            L.append(md_table(
                ["Config"] + ["{:d}K".format(x // 1024) for x in ctxs],
                [[lab] + [cells.get(x, "-") for x in ctxs]
                 for lab, cells in rows]))
            L.append("")
    L.append("The @ c8 bars below draw the summary tables' own "
             "**Per-user @ c8, 8K** and **Agg @ c8, 8K** columns — the "
             "same concurrency-8 faces, one bar per config.")
    L.append("")
    for nm, cap in [("qwen3.8-27b_all_c8user", "Qwen: per-user speed @ c8 (8K ctx)"),
                    ("qwen3.8-27b_all_c8agg", "Qwen: aggregate throughput @ c8 (8K ctx)"),
                    ("gemma-4-31b_all_c8user", "Gemma: per-user speed @ c8 (8K ctx)"),
                    ("gemma-4-31b_all_c8agg", "Gemma: aggregate throughput @ c8 (8K ctx)")]:
        if not os.path.isfile(os.path.join(ch, nm + ".svg")):
            continue
        L.append(img(nm, cap))
        L.append("")
    L += ["## Reading the numbers", "",
          "- **Per-user speed (streaming UX)**: < 15 tok/s slow · 15–25 "
          "acceptable · 25–50 fast · ≥ 50 very fast.",
          "- **TTFT**: < 0.5 s instant · 0.5–2 s responsive · 2–5 s "
          "noticeable · 5–10 s slow · > 10 s frustrating.",
          "- **Concurrency**: the conc-completion battery (r290 qwen / "
          + ("r288 gemma, cert31)" if not CURRENT else "r288 gemma)")
          + " barrier-starts N simultaneous requests, "
          "each a full cold prefill + 600 streamed tokens — the worst-case "
          "burst; sustained interactive user counts run well below request "
          "concurrency.",
          "- Solo faces: the r287 completion bank (gold cold + warm twins"
          + (", cert31) — concurrency 1, 600 output tokens, temperature 0.0 "
             if not CURRENT else
             ") — concurrency 1, 600 output tokens, temperature 0.0 ")
          + "unless stated; unique per-face prompts (cold prefill). MTP "
          "lanes add the 6-point temperature sweep (r240 bank); the "
          "batteries add a t1.0 solo face per context on every config.",
          "- Hardware: 2x Arc Pro B70 (32 GB each, one card per socket, TP2), "
          "host 64 GB RAM; close-out F defaults (--shm-size 16g, 16 GB "
          "LMCache CPU tier)."]
    L = drop_missing_imgs(L, out)
    with open(os.path.join(out, "README.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")


def main():
    b138 = Bank(sys.argv[1])
    b139 = Bank(sys.argv[2])
    out, rest = sys.argv[3], sys.argv[4:]
    conc = []
    date = "2026-11-24"
    for a in rest:
        if os.path.isdir(a):
            conc.append(Bank(a))
        else:
            date = a
    banks = [b138] + [b for b in [b139] + conc if b and b.ok]
    os.makedirs(os.path.join(out, "charts"), exist_ok=True)
    for cfg in CONFIGS:
        per_config_report(banks, out, cfg, date)
        print("report: {}.md".format(cfg["slug"]))
    kv_report(banks, out, date)
    print("report: qwen3.8-27b-fp8-kv-cache-dtype.md")
    gemma_kv_report(banks, out, date)
    print("report: gemma-4-31b-kv-cache-dtype.md")
    methodology_report(banks, out, date)
    print("report: METHODOLOGY.md")
    index_report(banks, out, date)
    print("report: README.md (index)")


if __name__ == "__main__":
    main()
