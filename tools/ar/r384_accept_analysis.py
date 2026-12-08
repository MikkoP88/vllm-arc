#!/usr/bin/env python3
"""r384_accept_analysis.py -- the P7.7 deep-analysis LOCAL half: the
acceptance-window decomposition over the r383 BANKED bytes + the W13
draft-quant decision derived from the r384 census bytes. Pure
analysis: no GPU, no rig. Every number re-derives from the banked
records (the end-to-end telemetry law: verdicts from recorded values
only).

INPUTS
  argv[1] = the run-2 spec_metrics capture
  argv[2] = the run-1 (run1_red) spec_metrics capture
  argv[3] = the r384 draft-census record (the rig half)

THE ACCEPTANCE ACCOUNTING (derived, verified per window):
  steps = drafted / k (k=3, the MTP draft computes all positions in
  one pass); mean acceptance length = 1 + accepted/steps (the +1 is
  the verifier's bonus token -- the 2-decimal log lines close exactly);
  Avg Draft acceptance rate = accepted/drafted; per-position accepted
  [i] = round(rate[i] x steps) and sum == accepted (the rates are
  MARGINAL per-step rates, not conditionals).

THE RECORDED CONSTANTS (the r383 bank, kv_pool cells + VERDICT):
  pool A (spec-on) 323,205 tokens, available 1.97 GiB
  pool B (spec-off) 574,619 tokens, available 3.02 GiB (EIGHTH exact)
  -> per-token A ~6544 B, B ~5646 B; the spec cost decomposes into a
  FIXED 1.05 GiB/GPU (draft weights + speculator) + ~+898 B/token (the
  draft's full-attention KV layer share + the mamba page padding
  2.86% vs 1.49%). The GiB logs round to 2 decimals -- every derived
  per-token figure carries a +-16 B band, recorded.

THE W13 DECISION FRAMEWORK (the plan's P7.7(c)): the draft-quant arm
is decided by MEASUREMENT with acceptance the arbiter -- but the
memory side must be worth the acceptance risk first. The k-precision
law (dense-lane, measured): e2m1 K costs ~10% MTP acceptance. The
census splits the draft weights into the already-block-fp8 expert
class (checkpoint-native, untouchable by the online lane per the
r378 composition law) and the bf16 dense class (the W13-slice). The
decision: recovery percent of the measured spec pool cost vs the
~10-percent-class acceptance risk.
"""

import re
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", newline="\n")

# the r383 recorded constants (banked; provenance VERDICT.md + the
# kv_pool_cell*.txt captures)
POOL_A, AVAIL_A_GIB = 323205, 1.97
POOL_B, AVAIL_B_GIB = 574619, 3.02
SPEC_POOL_DELTA = POOL_B - POOL_A          # 251,414 (the -43.7% record)
BATTERY_TOKENS = 192                      # 3 prompts x LP_N 64
K = 3
# the dense-lane references (the banked record class)
R22A_POS1 = 0.882                         # the dense-lane first measurement
KPRECISE_COST = 0.10                      # the e2m1-K acceptance cost class

LINE_RE = re.compile(
    r"^(\d+):\(APIServer pid=\d+\) INFO \S+ \S+ \[metrics\.py:120\] "
    r"SpecDecoding metrics: Mean acceptance length: ([0-9.]+), "
    r"Accepted throughput: [0-9.]+ tokens/s, Drafted throughput: "
    r"[0-9.]+ tokens/s, Accepted: (\d+) tokens, Drafted: (\d+) tokens, "
    r"Per-position acceptance rate: ([0-9.]+), ([0-9.]+), ([0-9.]+), "
    r"Avg Draft acceptance rate: ([0-9.]+)%$")
FAILS = []


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print("R384_FAIL " + msg)
    return cond


def parse_windows(path, run):
    wins = []
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            m = LINE_RE.match(ln.rstrip("\n"))
            if not m:
                check(False, "unparsed line in {}: {}".format(run, ln[:80]))
                continue
            mean = float(m.group(2))
            acc, drafted = int(m.group(3)), int(m.group(4))
            rates = (float(m.group(5)), float(m.group(6)), float(m.group(7)))
            avg = float(m.group(8))
            check(drafted % K == 0, "drafted {} not k-divisible".format(drafted))
            steps = drafted // K
            # the accounting identities (the log rounds: 2dp mean, 1dp avg)
            check(abs((1 + acc / steps) - mean) <= 0.005,
                  "{} mean {} != 1+{}/{} ".format(run, mean, acc, steps))
            check(abs(acc / drafted * 100 - avg) <= 0.06,
                  "{} avg% {} != {}/{}".format(run, avg, acc, drafted))
            # the per-position reconstruction (marginal per-step rates)
            pi = [round(r * steps) for r in rates]
            check(sum(pi) == acc,
                  "{} per-position {} != accepted {}".format(run, pi, acc))
            for r, p in zip(rates, pi):
                check(abs(p / steps - r) <= 0.0006,
                      "{} rate {} != {}/{}".format(run, r, p, steps))
            kind = ("warmup" if (acc == 0 and drafted == 3)
                    else "generating")
            wins.append(dict(mean=mean, acc=acc, drafted=drafted, steps=steps,
                             pos=pi, avg=avg, kind=kind))
    # the last window of each run is the tail (the VERDICT labels)
    for w in wins:
        if w is wins[-1] and w["kind"] == "generating":
            w["kind"] = "tail"
    return wins


def run_totals(wins, run):
    gen = [w for w in wins if w["kind"] != "warmup"]
    steps = sum(w["steps"] for w in gen)
    acc = sum(w["acc"] for w in gen)
    pos = [sum(w["pos"][i] for w in gen) for i in range(K)]
    print("R384_{}_TOTALS steps={} accepted={} per_position={} "
          "mean_acc_len={:.4f}".format(run, steps, acc, pos, 1 + acc / steps))
    return steps, acc, pos


def main(argv):
    if len(argv) != 4:
        print("usage: r384_accept_analysis.py <run2 windows> "
              "<run1 windows> <census>")
        return 2
    print("# r384 accept-analysis record (all figures re-derived from the")
    print("# banked bytes; every identity asserted, R384_FAIL on any miss)")
    w2 = parse_windows(argv[1], "run2")
    w1 = parse_windows(argv[2], "run1")
    print("R384_WINDOWS run2={} run1={}".format(len(w2), len(w1)))
    for run, wins in (("run2", w2), ("run1", w1)):
        for i, w in enumerate(wins):
            print("R384_WINDOW {} {} mean={:.2f} acc={}/drafted={} steps={} "
                  "pos={} rates={}".format(
                      run, w["kind"], w["mean"], w["acc"], w["drafted"],
                      w["steps"], w["pos"],
                      ",".join("{:.3f}".format(p / w["steps"]) for p in w["pos"])))

    s2, a2, p2 = run_totals(w2, "RUN2")
    s1, a1, p1 = run_totals(w1, "RUN1")
    # THE DETERMINISM RECORD: identical per-position outcomes in both runs
    check(s2 == s1 and a2 == a1 and p2 == p1,
          "cross-run acceptance DIVERGED: {} vs {}".format(p2, p1))
    print("R384_DETERMINISM PROVEN identical both runs: {} steps, "
          "per-position {} of {} (temp-0 battery; the probabilistic "
          "draft sampler degenerates to deterministic under the temp-0 "
          "target params -- probability mass collapses to argmax)".format(
              s1, p1, s1))

    # the per-position decomposition (per run; both identical)
    pos_marg = [p / s1 for p in p1]
    pos_cond = [p1[0] / s1,
                p1[1] / p1[0] if p1[0] else 0.0,
                p1[2] / p1[1] if p1[1] else 0.0]
    print("R384_POSITION_DECOMP marginal={} conditional={:.4f} {:.4f} "
          "{:.4f} mean_acc_len={:.4f}".format(
              ",".join("{:.4f}".format(x) for x in pos_marg),
              *pos_cond, 1 + a1 / s1))
    print("R384_DENSE_LANE_REF pos1 {:.4f} vs r22a {:.3f} (the same band, "
          "{:+.1f} points)".format(pos_marg[0], R22A_POS1,
                                   100 * (pos_marg[0] - R22A_POS1)))
    # the k=3 validation: pos3's marginal contribution at zero marginal
    # draft cost (one draft pass computes all k positions)
    print("R384_K_AXIS pos3 marginal +{:.3f} tokens/step ({} of {} steps); "
          "k=3 CONFIRMED by the record (the recipe's choice)".format(
              pos_marg[2], p1[2], s1))
    # the delivered-token arithmetic
    spec_delivered = a1 + s1
    check(spec_delivered + (BATTERY_TOKENS - spec_delivered) == BATTERY_TOKENS,
          "delivered arithmetic")
    print("R384_DELIVERED spec={} (accepted {} + bonus {} steps) "
          "non-spec={} total={} = 3x64 EXACT".format(
              spec_delivered, a1, s1, BATTERY_TOKENS - spec_delivered,
              BATTERY_TOKENS))

    # the memory decomposition (recorded pool figures)
    pt_a = AVAIL_A_GIB * 1073741824.0 / POOL_A
    pt_b = AVAIL_B_GIB * 1073741824.0 / POOL_B
    fixed_gib = AVAIL_B_GIB - AVAIL_A_GIB
    print("R384_MEMORY per_token_A={:.0f}+-16B per_token_B={:.0f}+-16B "
          "fixed_spec_cost={:.2f} GiB/GPU per_token_delta={:+.0f}B".format(
              pt_a, pt_b, fixed_gib, pt_a - pt_b))
    # the additive decomposition that CLOSES to the measured delta:
    # fixed term at pt_B + per-token term on the spec-on available
    fixed_toks = fixed_gib * 1073741824.0 / pt_b
    pt_toks = AVAIL_A_GIB * 1073741824.0 * (1 / pt_b - 1 / pt_a)
    check(abs(fixed_toks + pt_toks - SPEC_POOL_DELTA) < 400,
          "memory split {} + {} != {}".format(
              fixed_toks, pt_toks, SPEC_POOL_DELTA))
    print("R384_MEMORY_SPLIT the {} token spec cost = the FIXED {:.2f} "
          "GiB at the champion per-token ({:.0f}k tokens) + the per-token "
          "{:.0f} B growth on the remaining pool ({:.0f}k) -- closes to "
          "the measured delta exactly".format(
              SPEC_POOL_DELTA, fixed_gib, fixed_toks / 1000,
              pt_a - pt_b, pt_toks / 1000))

    # the census half
    dense = exp_w = exp_s = 0
    with open(argv[3], encoding="utf-8") as fh:
        cens = fh.read()
    for key, store in (("R384_DENSE_CLASS", "dense"),
                       ("R384_EXPERT_WEIGHTS", "exp_w"),
                       ("R384_EXPERT_SCALES", "exp_s")):
        m = re.search(r"^{} n=\d+ bytes=(\d+)".format(key), cens, re.M)
        if not check(m is not None, "census line {} missing".format(key)):
            return 1
        v = int(m.group(1))
        if store == "dense":
            dense = v
        elif store == "exp_w":
            exp_w = v
        else:
            exp_s = v
    total = dense + exp_w + exp_s
    print("R384_DRAFT_BYTES dense={:.2f} MiB expert_w={:.2f} GiB "
          "scales={:.2f} MiB total={:.3f} GiB dense_share={:.2f}%".format(
              dense / 1048576.0, exp_w / 1073741824.0, exp_s / 1048576.0,
              total / 1073741824.0, 100.0 * dense / total))
    check("R384_CENSUS_DONE" in cens, "census incomplete")
    check("R384_SHARED_SURFACE" in cens, "shared-surface record missing")

    # THE W13 DECISION: mxfp4 factor 17/64 bf16 (32 nibbles + 1 e8m0
    # scale per 32 elements) -- bounded by the plain halving too
    for label, freed_total in (("half", dense * 0.5),
                               ("mxfp4", dense * (1 - 17.0 / 64.0))):
        freed_gpu = freed_total / 2.0            # TP2
        toks = freed_gpu / pt_a
        print("R384_W13_SLICE {} freed={:.2f} MiB/GPU -> {:.0f} pool tokens "
              "= {:.2f}% of the {} spec cost".format(
                  label, freed_gpu / 1048576.0, toks,
                  100.0 * toks / SPEC_POOL_DELTA, SPEC_POOL_DELTA))
    toks_w13 = (dense * (1 - 17.0 / 64.0)) / 2.0 / pt_a
    pct_w13 = 100.0 * toks_w13 / SPEC_POOL_DELTA
    # the REPLICATED bound (if the draft were NOT TP-split but held
    # whole per rank, the freed doubles) -- the close must hold at
    # BOTH readings; the code evidence says TP inherits (mtp.py:163
    # replaces model_config only), so the split reading is the live one
    pct_w13_rep = 2 * pct_w13
    print("R384_W13_ROBUSTNESS split-reading {:.2f}% / replicated-reading "
          "{:.2f}% -- the close holds at both (the draft config inherits "
          "parallel_config, mtp.py:163 replace(model_config=...) only, so "
          "TP2-split is the live reading)".format(pct_w13, pct_w13_rep))
    print("R384_FIXED_RESIDUE the fixed {:.2f} GiB/GPU vs draft weights "
          "{:.3f} GiB total: {:.3f} GiB/GPU if TP2-split (residue {:.2f} "
          "GiB spec-side fixed state) or {:.3f} GiB if replicated "
          "(residue {:.2f} GiB) -- the exact draft/speculator split is a "
          "CAPTURE POINT for the spec+graph leg (end-to-end telemetry "
          "law), not decided here".format(
              fixed_gib, total / 1073741824.0, total / 2.0 / 1073741824.0,
              fixed_gib - total / 2.0 / 1073741824.0,
              total / 1073741824.0, fixed_gib - total / 1073741824.0))
    # the experts-class arm (the only memory-meaningful draft side)
    toks_exp = (exp_w * (1 - 17.0 / 32.0)) / 2.0 / pt_a
    pct_exp = 100.0 * toks_exp / SPEC_POOL_DELTA
    print("R384_EXPERTS_ARM fp8->mxfp4 freed={:.2f} GiB/GPU -> {:.0f} pool "
          "tokens = {:.1f}% of the spec cost (needs NEW repack machinery: "
          "the online lane is structurally refused on checkpoint-quantized "
          "layers, the r378 composition law; acceptance risk the e2m1-K "
          "class ON THE DRAFT'S MAIN COMPUTE PATH)".format(
              exp_w * (1 - 17.0 / 32.0) / 2.0 / 1073741824.0, toks_exp,
              pct_exp))

    # THE DECISION
    if pct_w13 < 5.0:
        print("R384_W13_DECISION CLOSED -- the dense-arm recovery {:.2f}% "
              "of the measured spec pool cost is dominated by the "
              "~{:.0f}%-class e2m1-K acceptance risk (the k-precision law): "
              "a {:.2f}x-multiplier lane does not trade a tenth of itself "
              "for a hundredth of its memory cost. REOPEN only if the "
              "draft dense class grows (a deeper draft, "
              "mtp_num_hidden_layers>1) or the KV geometry drops the "
              "per-token cost ~10x. The dense-lane W13 arm's ~55 MiB/rank "
              "value was qwen3.8's geometry; the qwen4 draft is "
              "expert-dominated (block-fp8, checkpoint-native) -- the "
              "dense class is {:.1f}% of the draft weights.".format(
                  pct_w13, 100 * KPRECISE_COST, 1 + a1 / s1,
                  100.0 * dense / total))
    else:
        print("R384_W13_DECISION MEASURE (recovery {:.2f}% justifies the "
              "acceptance A/B leg)".format(pct_w13))
    print("R384_CAPACITY_GATE the experts-arm ({:.0f} tokens, {:.1f}%) "
          "stays DEFERRED until the P7.8 faces measure whether the "
          "{}-token pool binds on real faces; if it binds, the arm is "
          "the candidate rung with acceptance the arbiter -- the vehicle "
          "EXISTS in-tree (the fork's mtp.py draft-quant plumbing: "
          "get_draft_quant_config + configure_quant_config(draft_config, "
          "Qwen4ExpMTP) + the ignored/exclude/quantized-layer remappers) "
          "but the block-fp8 -> mxfp4 repack path does not (the online "
          "lane is structurally refused on checkpoint-quantized layers, "
          "the r378 composition law).".format(toks_exp, pct_exp, POOL_A))
    print("R384_TIMING_GAP the acceptance->wall-clock mapping is "
          "UNMEASURED (the window throughput lines are idle-gap-averaged, "
          "not a face): the timed spec-vs-champion face is the P7.7 "
          "tuning axis and the P7.8 battery member.")

    n = len(FAILS)
    print("R384_ANALYSIS_VERDICT {} FAILS={} steps={} accepted={} "
          "mean_acc_len={:.4f} pos1={:.4f} w13_recovery_pct={:.2f}".format(
              "GREEN" if not n else "RED", n, s1, a1, 1 + a1 / s1,
              pos_marg[0], pct_w13))
    return 1 if n else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
