#!/usr/bin/env python3
"""r292_arith.py -- the phase-5 (W4A8) closure arithmetic, rate-free.

The phase-5 question: can a CUSTOM Xe2 W4A8 GEMM kernel (the vxk
methodology) beat the incumbent W4A16 weight-decomposition route?
The banked evidence (r123 kbench, the xe2-xmx-fp8-nativeity verdict,
the W8A16 ~1.03x-bf16 rate-parity fact, the r252 e2e A/B) measures
the STOCK op lane; this script pins the ceiling for ANY kernel
formulation with traffic arithmetic that needs no absolute rates:

  * decode shapes (M <= 8): the GEMM is weight-bandwidth-bound; the
    maximum benefit of halving A traffic (bf16 -> e4m3) is
    M*K bytes saved against N*K/2 bytes of W traffic -- a fraction
    of the GEMM's time bounded by 2*M/N. Rate-free.
  * prefill shapes (M large): the GEMM is DPAS-compute-bound
    (arithmetic intensity ~ K FLOP/byte vs machine balance ~10);
    halving A bytes saves zero DPAS instructions. Rate-free.

Shapes are the target's real config (qwen3.8-27b-fp8, read from the
banked rig evidence: hidden 5120, heads 24 x 256, kv heads 4,
intermediate 17408, 64 layers; MTP draft head hidden 1152 /
intermediate 4304). Emits the surface table this leg's VERDICT quotes.

Usage: python r292_arith.py [out.txt]
"""
import sys

# qwen3.8-27b-fp8 config (banked: results/2026-11-30-p650-r291-accept-probe
# models.json + the rig's /models/target/config.json echo, 2026-11-30)
HIDDEN = 5120
HEADS = 24
HEAD_DIM = 256
KV_HEADS = 4
INTER = 17408
LAYERS = 64
# MTP draft head
MTP_HIDDEN = 1152
MTP_INTER = 4304

# machine balance: BMG-G31-class bf16 DPAS rate / HBM bandwidth ~ 10
# FLOP/byte. Only used as the reference constant for the compute-bound
# claim; the decode ceiling fraction 2*M/N needs no constant at all.
MACHINE_BALANCE = 10.0

LINEARS = [
    ("q_proj", HIDDEN, HEADS * HEAD_DIM),
    ("k_proj", HIDDEN, KV_HEADS * HEAD_DIM),
    ("v_proj", HIDDEN, KV_HEADS * HEAD_DIM),
    ("o_proj", HEADS * HEAD_DIM, HIDDEN),
    ("gate_proj", HIDDEN, INTER),
    ("up_proj", HIDDEN, INTER),
    ("down_proj", INTER, HIDDEN),
]


def row(name, k, n, m):
    w_bytes = n * k // 2            # e2m1 weights
    a_bf16 = m * k * 2
    a_e4m3 = m * k
    a_frac = a_bf16 / float(w_bytes + a_bf16)
    ceiling = 2.0 * m / n           # W-bound time fraction an A-halving can save
    flops = 2 * m * n * k
    bytes_bf16 = w_bytes + a_bf16 + 2 * m * n
    ai = flops / float(bytes_bf16)
    return (name, k, n, w_bytes, a_bf16, a_e4m3, a_frac, ceiling, ai)


def main():
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w", encoding="utf-8",
                  newline="\n") as out:
            return emit(out)
    return emit(sys.stdout)


def emit(out):
    for label, m, note in (
            ("DECODE verify class M=4 (k3 spec: 3 draft + 1 target)", 4,
             "weight-bandwidth-bound regime"),
            ("DECODE conc class M=8", 8, "weight-bandwidth-bound regime"),
            ("PREFILL M=32768 (32K context)", 32768,
             "DPAS-compute-bound regime")):
        out.write("== {} -- {}\n".format(label, note))
        out.write("{:10s} {:>6s} {:>6s} {:>10s} {:>9s} {:>8s} {:>8s} "
                  "{:>9s} {:>8s}\n".format(
                      "linear", "K", "N", "W_bytes", "A_bf16", "A_e4m3",
                      "A_frac", "ceil_2M/N", "AI_f/b"))
        tot_w = tot_a = 0
        worst_ceil = 0.0
        for name, k, n in LINEARS:
            r = row(name, k, n, m)
            tot_w += r[3]
            tot_a += r[4]
            worst_ceil = max(worst_ceil, r[7])
            out.write("{:10s} {:>6d} {:>6d} {:>10d} {:>9d} {:>8d} "
                      "{:>7.2%} {:>8.3%} {:>8.0f}\n".format(*r[:7], r[7], r[8]))
        out.write("per-layer totals: W {:.1f} MB, A(bf16) {:.1f} KB, "
                  "A/W {:.3%}; worst per-GEMM A-halving ceiling {:.3%}"
                  " of that GEMM's W-bound time\n".format(
                      tot_w / 1e6, tot_a / 1e3, tot_a / float(tot_w),
                      worst_ceil))
        if m >= 32768:
            r = row("q_proj", HIDDEN, HEADS * HEAD_DIM, m)
            out.write("prefill AI at q_proj: {:.0f} FLOP/byte vs machine "
                      "balance ~{:.0f} -> compute-bound by ~{:.0f}x; "
                      "A-halving saves 0 DPAS instructions\n".format(
                          r[8], MACHINE_BALANCE, r[8] / MACHINE_BALANCE))
        out.write("\n")
    # MTP draft head footnote
    out.write("== MTP draft head (hidden {} / inter {}) -- same law at "
              "smaller N\n".format(MTP_HIDDEN, MTP_INTER))
    for name, k, n in (("mtp_in", MTP_HIDDEN, MTP_HIDDEN),
                       ("mtp_up", MTP_HIDDEN, MTP_INTER),
                       ("mtp_down", MTP_INTER, MTP_HIDDEN)):
        r = row(name, k, n, 4)
        out.write("{:10s} K={:>5d} N={:>5d} ceiling(2M/N) {:.3%}\n".format(
            name, k, n, r[7]))
    out.write("\nThe bound holds in EITHER regime, for any kernel\n"
              "formulation: an A-halving saves bytes, never FLOPs. If\n"
              "the GEMM is bandwidth-bound (the decode regime -- the\n"
              "empirical premise the whole weights-quant lane rests on,\n"
              "banked since cert20: W4A16 gains scale with the W byte\n"
              "ratio), the benefit is bounded by A_saved/W = 2M/N\n"
              "(<= 0.78% worst GEMM, 0.23% per-layer aggregate at M=4).\n"
              "If it is compute-bound (prefill: AI ~2734-3840 FLOP/byte\n"
              "vs machine balance ~10 -> ~273x), the benefit is exactly\n"
              "0 -- the same DPAS instruction count either way. And no\n"
              "native fp8/mx dot on Xe2 (xe2-xmx-fp8-nativeity verdict)\n"
              "means the inner product is a bf16 DPAS after conversion\n"
              "in every A8 design: W traffic and DPAS count are\n"
              "identical to the incumbent W4A16 route, so the only\n"
              "deltas are that bounded A-byte saving and the strictly\n"
              "positive per-token quant + convert tax (r252: +76-80%\n"
              "ITL e2e on the shipping lane).\n")
    if out is not sys.stdout:
        print("R292_ARITH_OK -> {}".format(sys.argv[1]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
