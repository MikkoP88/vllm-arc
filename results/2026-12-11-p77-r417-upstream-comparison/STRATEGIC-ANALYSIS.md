# r417 — Which vLLM base for Intel Arc Pro B70: keep the fork, or move to upstream vLLM?

Status: analysis deliverable (owner directive 2026-12-11). DRAFT — uncommitted, not
banked, no image cut, no engine change. The certified product line (cert32) is
untouched; every r416/r417 leg and the standing chain are stopped pending the
owner's decision.

Evidence levels: **(E)** measured on the rig 2026-12-11 (dual Arc Pro B70, TP2);
**(S)** read from source bytes (local clones and public repos at named refs);
**(W)** web-reported, not independently verified; **(I)** inference.

---

## 1. The answer

**Today the fork is the better B70 stack, and it is not close.** On the dense
target (qwen3.8-27b-fp8, same day, same rig, same flags) the fork decodes
**1.68x faster than upstream v0.35.0 with speculation switched OFF on both
sides**, 4.14x with its MTP lane on, prefills 1.37–1.41x faster, and serves MTP
k3 with a LARGER KV pool than upstream serves without any draft. Upstream's own
MTP cannot boot at the fork's flags. Three whole feature families exist only in
the fork: the MX KV-cache formats, LMCache on XPU, and the
mxfp4/mxfp8/mxk8v4 quant menu (E, S).

**Long term the fork's foundation is depreciating, and the depreciation is
structural, not fixable by working harder inside the fork:**

1. The core is frozen at upstream v0.30.0 (2026-09-21). Upstream has since
   shipped five minors (5,234 commits) and moves ~170 commits/day (S).
2. Every new model is a private port on a frozen core. The fork just paid
   11,770 lines for Qwen4-35B-A3B; upstream now maintains the same code
   lineage in-tree, by Intel engineers, with Battlemage CI, and ships it
   officially in v0.36.0 tested on exactly this configuration (2x B70, TP2)
   (S).
3. The fork's git parent (vllm-gaudi) is the **Gaudi HPU** plugin. It
   contains zero XPU code and its release train is HPU-driven (S). The XPU
   work lives in `vllm-project/vllm` plus
   `vllm-project/vllm-xpu-kernels`; the fork rides a 2026-09-21 snapshot of
   the first and a rebuilt 0.1.14.1 of the second, with no mechanism to move
   forward.
4. The toolchain is pinned two generations back on every axis (torch 2.13 vs
   2.15, triton 3.7.2 vs 3.9.0, kernels 0.1.14.1 vs 0.1.18, Python 3.12 vs
   3.14) and the plugin binds to the core through rebase-fragile mechanisms
   (exact-string source transforms, enum-internals injection, module-path
   import hooks) against anchors of which ~40% of the text already changed
   by v0.35.0 (S).
5. Intel's own Arc B60/B70 product line (`intel/llm-scaler`) is architected
   as **upstream vLLM tag + patch layer**, and its HPU line (vllm-gaudi) is
   built the same way: an out-of-tree plugin over a pinned upstream core (S).
   The fork's architecture is already the right one; only its base is stale.

**Recommendation: a staged move to the upstream vLLM base (Option C), starting
now, without a big-bang rebase and without stopping the certified line.** Keep
cert32 serving as the frozen product line; open an "upstream-track" line =
official upstream XPU image + a slimmed fork plugin; port levers in order of
measured contribution; switch certification only when the upstream track
matches or beats the fork on the full all-models battery.

---

## 2. The question and the criterion

> "…best solution for future development: move to use vllm-project/vllm as the
> base and implement the current fork improvements as patches to that project?
> … better choice in the long term, also best for current infrastructure
> development … most future-proof solution continuing to develop the Intel Arc
> Pro B70 XPU vLLM stack."

Criterion used: **the option that maximizes sustainable B70 capability over
3+ years** — model availability, performance, feature set, maintenance cost,
and survival across toolchain and hardware changes — while protecting what is
certified today.

---

## 3. What the fork actually is (S)

The fork is not a source fork of vLLM. It is an **out-of-tree platform plugin
riding a stock upstream core wheel**, packaged inside the vllm-gaudi shell:

| Layer | Content | Size |
|---|---|---|
| Core | stock wheel `vllm-0.30.0+xpu` = upstream tag v0.30.0 | unmodified source, patched in place |
| Git parent | vllm-gaudi v0.30.0 (Gaudi HPU distribution) | shell only; fork adds the `arc` platform entry point |
| Plugin | `vllm_gaudi/xpu/` — platform, patches, MX KV, LMCache glue, Qwen4 port | 58 files / 28,882 lines |
| Wheel patches | `external_patches/vllm` (attention launcher table, warmup gate, FA2 routes) | 8 files / 1,645 lines |
| Kernels | `vllm-xpu-kernels 0.1.14.1+arc7mx` (int64 fix, MXFP4 W4A16, skinny-M, JM GEMM, MX attention) | 458 files / 4,785 lines |
| LMCache | `lmcache 0.5.6+arc1` (XPU platform patches e01–e04) | 7 files / 4,334 lines |
| oneCCL | rebuild (TP2-ring; not in the champion posture) | 5 files / 1,068 lines |

How the plugin binds to the core (`vllm_gaudi/xpu/platform.py`):

| Mechanism | Count | Rebase fragility |
|---|---|---|
| Platform subclass (`ArcXpuPlatform(XPUPlatform)`) | 1 | low — public extension point |
| In-place class patches installed from config hooks | 11 modules | medium — depends on class/method names |
| Import-exec hooks keyed on exact module paths | 10 hooks | medium — a moved module silently stops being hooked |
| Source-text transforms with `count == 1` string anchors | 2 | high — fail-loud on any edit of the anchor text |
| Enum-internals injection (`_member_map_` / `_value2member_map_`) | 1 | high — private CPython internals |
| Monkey-patch of `torch.accelerator.get_memory_info` | 1 | n/a on a newer base (see §6) |

Fork-private feature families (no counterpart in any upstream ref read):

- MX KV-cache formats `mxfp4` / `mxfp8` / `mxk8v4`: Triton decode + store
  kernels and an out-of-tree attention backend riding upstream's TURBOQUANT
  carrier (8 files / 4,379 lines).
- LMCache on XPU: in-process adapter extension (5,431 lines), hybrid-GDN
  state glue, format detector, TWO_HS transfer, boot gate (≈5,900 lines).
- Qwen4-35B-A3B extras: expert offload (2,656 lines), PLE NVMe offload, INT6
  table, draft quantization, telemetry.
- Dense-lane levers: native-head MTP drafter with cheap residency, FA2
  dispatch routes, fp8 W8A16 route, skinny-M, GDN metadata fastpath, graph
  execution hygiene, boot warmup gate, attention launch-config table.

---

## 4. What upstream is now (S unless noted)

**Cadence and distance.** v0.30.0 (09-21) → v0.31.0 (10-02) → v0.32.0 (10-17)
→ v0.33.0 (10-27) → v0.34.0 (11-14) → v0.35.0 (12-06): 5,234 commits; main
added 834 more in the following five days. The fork's core is 77 days and five
minors behind on the day of this analysis.

**Where XPU lives upstream.** In-tree in `vllm-project/vllm`
(`vllm/platforms/xpu.py`: 546 lines at v0.30.0 → 748 at v0.35.0 → 942 at main)
plus the kernels package `vllm-project/vllm-xpu-kernels` (public, tag stream
to v0.1.18 of 2026-11-27, wheel-per-commit and a nightly channel);
Intel-operated CI runs on Battlemage hardware (`.buildkite/intel_jobs/`, ~105
"(BMG)" labels).

Activity measured on the clone at main 6f7845a963, two definitions. Narrow —
commits touching `vllm/platforms/xpu.py` or `vllm/models/**/xpu/**`: 58 since
v0.30.0, 25 by intel.com authors, split 14 (v0.30.0→v0.33.0) / 24
(v0.33.0→v0.35.0) / 20 (v0.35.0→main, five days). Broad — any path containing
`xpu`: 178, split 17 / 25 / 18 / 24 / 56 / 42 per minor. The work is
accelerating, so an old snapshot falls further behind each minor.

The XPU toolchain each upstream tag pins (`requirements/xpu.txt`):

| Tag | torch | triton | vllm_xpu_kernels | auto_round_lib |
|---|---|---|---|---|
| v0.30.0 (the fork's core) | 2.13.0 | 3.7.2+xpu | 0.1.14.1 | 0.15.0 |
| v0.33.0 | 2.14.0 | 3.8.0+xpu | 0.1.15.4 | 0.16.0 |
| v0.35.0 | 2.15.0 | 3.9.0+xpu | 0.1.18 | 0.16.0 |

**What landed since the fork's base, upstream-side:**

| Date | Change | Relevance to the fork |
|---|---|---|
| 09-24 | #51600 XPU graph enabled by default | fork's graph posture lever is now default |
| 11-19 | #64687 eager Qwen3.5 XPU port + fused MoE decode | a second dense path the fork's patches do not bind to |
| 12-03 | #67891 "Prefer W8A8 FP8 linear on Xe3p, W8A16 elsewhere" | upstream adopts the fork's core Xe2 insight (p44) |
| 12-05 | #71866 Qwen4 MoE on XPU (6,951 lines) | the fork's Qwen4 lane, maintained upstream |
| 12-07 | #69845 pyzes platform + auto NUMA binding | fork has no equivalent |
| 12-08 | #69588 `XPU_ATTN` native attention backend (858 lines) | new upstream backend; head size <= 256 only |
| 12-08 | #71939 Qwen4/XPU NVFP4 KV, QSA fixes | see re-open candidate, §10 |
| 12-11 | #65280 extensible KV cache (VMM) on XPU | fork has no equivalent |
| 12-11 | #72624 / #72846 XPU MTP fixes (Qwen3.5, Qwen4Exp) | upstream MTP was defective in the v0.35.0 release |

**Model roadmap.** `Qwen4MoeForConditionalGeneration` is registered on main
and ships in **v0.36.0** (recipe `min_vllm_version: 0.36.0`, updated
2026-12-08): "tested with the FP8 checkpoint on 4x Arc Pro B60 and 2x Arc Pro
B70 (`--tensor-parallel-size 2`), with a BF16, FP8 or NVFP4 KV cache". At the
observed cadence v0.36.0 lands ≈ 2026-12-20. Upstream's port and the fork's
Qwen4 package share one code lineage (difflib ratio 0.68–0.80 on the shared
files; both descend from the same radiance-era port), and upstream has added
143 commits to that model since the fork's base — none of which the fork has.

**The vllm-gaudi line.** Public remote has v0.33.0 (2026-12-04), pinning
upstream v0.33.0 exactly — two minors behind upstream, having released on
two of the last six upstream minors. The repository is itself an
out-of-tree plugin with the same architecture as this fork: 551 tracked
files, no vLLM source tree, no `csrc/`; its Dockerfiles build the core from a
pinned upstream commit (`VLLM_STABLE_COMMIT`). Its content is HPU-only (128
python files / 42,417 lines in `vllm_gaudi/`, two incidental "xpu" mentions,
plugin entry point `hpu` only). It gives an XPU project a repository shell and
a version-sync procedure — bump the core pin to the commit HPU validated — but
no XPU content and no XPU cadence.

**Intel's own Arc line.** `intel/llm-scaler` (the fork's line-C donor) builds
as `git clone --branch ${VLLM_VERSION} vllm-project/vllm` + "multi-arc patch"
(`ARG VLLM_VERSION=v0.26.0`) — upstream base plus patch layer.

**Hardware trajectory (W).** The B70 is Xe2 "Battlemage" (BMG-G31), launched
2026-03-26. Intel cancelled the consumer Xe3 discrete parts and folded Xe3P
into the data-center line (Crescent Island / Intel GPU D-Series D270), with
"Xe Next" named after it. B70 driver support is listed as active; there is no
published long-term B70 roadmap, and the community reads Intel's driver policy
as roughly a 4–5 year window. The kernels package still maintains Xe2 kernel
families at v0.1.18 (attention 25 files, GDN 10, grouped GEMM 9, MHC 5, MQA
logits 3; the "Xe3p-only companion" is a quant-asm library set), but new
grouped-GEMM work is Xe3-heavy (18 files vs 9). Reading: the B70 fleet is a
finite, terminal generation; software longevity comes from riding the
maintained train, and any successor Intel hardware is served by upstream's
Xe3 trees, not by a private kit.

**LMCache, re-framed.** The r415 verdict stands for an upgrade *inside the
0.30 core*. It does not describe an upstream-base move: vLLM itself ships the
in-process adapter in-tree at every ref (`vllm_v1_adapter.py`: 1,436 lines at
v0.30.0, 1,437 at v0.35.0, 1,435 at main — nearly unchanged) and pins
`lmcache == 0.5.7.post1` (v0.35.0) / `0.5.8` (main). No LMCache release
contains XPU kernels, so the fork's XPU glue is needed on ANY base — but on an
upstream base the port is a delta re-apply (31% of the adapter's anchor text
changed, 0 hard-lost module refs), not a re-architecture.

---

## 5. Measured head-to-head (E)

Same day (2026-12-11), same rig, dual Arc Pro B70 TP2, qwen3.8-27b-fp8,
max-model-len 262,144, GPU memory utilization 0.8, max batched tokens 8192,
max sequences 64, fp8_e4m3 KV. Token-true (`bench_run7n`, completion tokens
from `usage`, mean of 2):

| Cell | Stack | Speculation | Solo decode tok/s | Aggregate 4x256 tok/s |
|---|---|---|---|---|
| U0 | upstream v0.35.0, bf16 | none | 20.44 | 78.15 |
| UF | upstream v0.35.0, float16 | none | 20.62 (1.01x) | 78.75 (1.01x) |
| F0 | fork cert32, float16 | **off** | **34.36 (1.68x)** | **125.30 (1.60x)** |
| F3 | fork cert32, float16 | MTP k3 | **84.56 (4.14x)** | **280.23 (3.59x)** |

The UF row excludes the dtype as a confound: the gap is the engine.

Decode step 29.5 ms (fork) vs 48.9 ms (upstream). Prefill 8K: 1,939.7 vs
1,410.3 tok/s (1.37x); 32K: 1,867.0 vs 1,325.3 (1.41x).

End-to-end tok/s, wall-derived (every request fixed at 100 output tokens),
**U0 / F3 / F0**:

| Prompt x concurrency | U0 upstream | F3 fork + MTP | F0 fork, no spec |
|---|---|---|---|
| 1K x 1 | 17.8 | 49.5 | 20.8 |
| 1K x 4 | 50.1 | 114.6 | 84.4 |
| 1K x 8 | 72.4 | 136.5 | 124.4 |
| 1K x 16 | 97.0 | 154.0 | **176.4** |
| 8K x 1 | 9.3 | 18.5 | 13.9 |
| 8K x 4 | 57.2 | 85.5 | 80.8 |
| 8K x 16 | **130.7** | 104.6 | 167.0 |
| 32K x 1 | 3.3 | 5.2 | 4.8 |
| 32K x 4 | 51.0 | 71.9 | 70.9 |

Where upstream wins, honestly: boot time (≈195 s vs 630 s for the fork
champion — 336 s of it is the fork's attention-tune warmup, re-paid every
boot), and TTFT under concurrent long prefill when the fork's MTP is on
(8K x 4: 1,595 ms upstream vs 2,744 ms fork + MTP; the fork without
speculation is faster than both at 1,570 ms). With speculation off, the fork
wins or ties every cell.

Memory, from the serve logs:

| Cell | KV pool | KV tokens | Notes |
|---|---|---|---|
| upstream, no draft | 6.02 GiB | 372,759 | model 14.34 GiB |
| upstream + MTP draft | 3.17–3.2 GiB | — | **boot refused**: needs 4.72 GiB for 262,144 |
| fork, no draft (k0) | 7.73 GiB | 495,794 | model 14.43 GiB |
| fork + MTP k3 (champion) | 6.8 GiB | 398,363 | model 14.74 GiB |

Speculation costs the fork 0.93 GiB and upstream ≈2.85 GiB (I: upstream's
draft path duplicates embedding / head weights or profiles differently — not
root-caused). Upstream also warns at boot that `num_speculative_tokens > 1`
re-runs the same MTP layer and "may result in lower acceptance rate" — a
structurally weaker speculation path for this model family as of v0.35.0.

Correctness: the raw greedy probe is byte-identical across U0 / UF / F3 / F0.

Not measured (limits, §11): upstream **main** and v0.36.0; Qwen4-35B-A3B and
gemma-4 on both stacks; per-lever attribution of the fork's advantage (the
ablation legs were built and dry-run-proven but never launched).

---

## 6. The port map: every fork improvement vs its upstream status (S)

| Class | Fork item | Upstream status | On an upstream base |
|---|---|---|---|
| **A. Already upstream** | XPU graph on by default | #51600 (v0.31+) | delete |
| | int64 GDN conv-state stride fix | present in kernels v0.1.18 (3 headers carry int64 casts) | delete after verify |
| | free-memory==0 monkey-patch | not needed: upstream v0.35.0 boots on dual B70 (E) | delete after verify |
| | Qwen4-35B-A3B XPU port (11,770 lines) | upstream main `vllm/models/qwen4_exp/xpu/`, in v0.36.0 | adopt upstream's; re-apply extras |
| | native MTP head support | present, but 2.85 GiB cost and refused boot (E) | keep fork's drafter |
| | fp8 / mxfp8 / mxfp4 online quant on XPU | present in another form (W8A8 / W4A4) | keep fork's faster routes |
| **B. Upstream converging** | fp8 W8A16 linear on Xe2 (p44) | #67891 on main (expected v0.36.0) | likely delete; re-measure |
| | XPU MTP step routing fix | #72624 / #72846 on main | n/a — fork has its own drafter |
| | NUMA binding, extensible KV cache | #69845, #65280 on main | **upstream ahead — fork gains for free** |
| **C. Generic, upstreamable** | XPU prefill launch-config table (4.67x / 2.08x) | none (upstream has only RDNA tables, same pattern) | port; PR candidate |
| | engine-exact rank-serialized warmup gate | none | port |
| | head-512 FA2 route + sliding variant (34x gemma prefill) | none; `XPU_ATTN` capped at head 256 | port; PR candidate |
| | GDN fastpath, GDN spec-state fix, graph-safe output, graph-exec double buffer, scheduler tail split, lookup elide | unknown; per-lever value **unmeasured** | port only what the ablation proves |
| **D. Xe2 kernels (fork kit)** | MXFP4 W4A16 GEMM route, skinny-M, JM GEMM, MX attention | not upstream at v0.1.18 | re-kit onto 0.1.18+; PR the generic ones |
| **E. Private product lanes** | MX KV-cache formats (mxfp4/mxfp8/mxk8v4) | none on XPU (KV: auto/f16/bf16/fp8; NVFP4 for Qwen4 QSA on main) | must re-port (Triton kernels carry as-is) |
| | LMCache on XPU | none in any LMCache release | must re-port (delta re-apply) |
| | Qwen4 expert / PLE offload, draft quant, telemetry | none (upstream has only `host_staged_embedding`) | must re-port |
| | cheap MTP draft residency | upstream 3x more expensive (E) | keep; PR candidate once root-caused |

**Static port-cost census** (`tools`-free research scripts over the plugin's
import graph vs upstream refs): 97 distinct upstream anchor modules; 92
present at v0.35.0, 91 at main; 164/178 imported names still textually
present; surviving anchors 62,779 lines with 25,311 changed (40%). Hard
losses at v0.35.0 touch 8 fork files — 7 are the Qwen4 port (which upstream
itself rewrote and now maintains) and 1 is a telemetry patch. 21 files
(≈3,800 lines) import nothing from vLLM at all.

Reading: the port cost is **behavioural re-validation, not symbol loss**.
Outside the Qwen4 port, the engine-coupled hard-loss surface at v0.35.0 is one
telemetry file.

---

## 7. The options, with pros and cons

### Option A — Stay on the fork as-is (core v0.30.0, advance inside it)

**Pros**
- Zero migration cost and zero migration risk; the measured lead (1.68x / 4.14x) is kept today.
- Full control of the stack: every lever is ours, the certified battery is green, the tooling and banks are built around it.
- No dependency on upstream release quality or on Intel's priorities.

**Cons**
- Every new model is a private port: the last one cost 11,770 lines and is still mid-debug (an open content-corruption class on the LMCache lane). On upstream it is free and maintained.
- Core rot compounds: 5 minors behind today, 40% anchor churn already; each deferred minor makes the eventual move dearer. A forced move later (a model the product needs, a CVE, a toolchain end-of-life) happens at a worse time with a larger gap.
- Toolchain frozen at torch 2.13 / triton 3.7.2 / oneAPI 2026.0 / Python 3.12: no upstream kernel, attention, or platform fix arrives without a manual back-port (the int64 fix, the W8A16 choice, the MTP fixes all had to be — or still have to be — re-derived privately).
- The git parent contributes nothing to XPU and its release train is HPU-driven; "syncing from parent tags" (v0.33.0) buys no XPU capability.
- Bus factor one: 28,882 plugin lines + three rebuilt wheels maintained by one owner against a project doing ~170 commits/day.
- No upstream leverage: generic fixes (the launch-config table, the warmup gate, the head-512 route) are exactly what upstream accepts, and they sit unused by anyone else.

### Option B — Big-bang migration now (rebase everything onto upstream v0.35.0/v0.36.0, retire the 0.30 line)

**Pros**
- Fastest convergence: one line, one base, no dual-line overhead.
- Gets the upstream gains immediately: Qwen4 maintained upstream, W8A16, NUMA binding, extensible KV cache, torch 2.15 / Python 3.14.

**Cons**
- The fork's advantage is real and **unattributed**: nobody yet knows which levers carry the 1.68x. Migrating everything at once risks landing on a slower product with no way to tell which port broke what.
- The Qwen4 lane is mid-investigation; re-basing it while it is open destroys the captured evidence chain.
- The all-models certificate precondition (law 11) would block any cert cut until every lane is re-proven on the new base — a long gap with nothing certifiable.
- Highest engineering risk of the four options; the largest irreversible step.

### Option C — Staged dual-line migration to the upstream base (recommended)

Keep cert32 as the frozen product line. Open an upstream-track line: official
upstream XPU image + a slimmed plugin. Port by measured priority. Switch
certification at parity.

**Pros**
- Protects what is certified today while buying the future: no gap in a shippable product.
- Port cost is paid once, in order of value, with the fork as a same-rig oracle for every lever (an ablation-then-port loop, the project's existing method).
- Deletes private code: the Qwen4 port (11,770 lines), the int64 kit, the mem-info patch, probably the W8A16 route — the plugin gets smaller, not bigger.
- Rides Intel's XPU engineering: 57 commits/quarter on the platform, BMG CI, kernels package, and every future model.
- Generic levers can go upstream (with owner approval — law 4), turning maintenance cost into upstream maintenance.
- Matches the architecture of Intel's own Arc line (upstream tag + patch layer).
- Does not require changing the git parent: the plugin, tools, banks and history can stay in this repository; the parent question is orthogonal and can be decided separately.

**Cons**
- Two lines for a transition period (est. 2–3 months): some engineering time goes to porting instead of fork features.
- Requires new engine-coupled feature work on the 0.30 core to stop now (each such feature adds port cost) — a discipline cost.
- Upstream release quality is a new dependency: v0.35.0 shipped the XPU MTP defect fixed on 2026-12-11; kernels 0.1.18 carries known regressions (W). Mitigation: pin per certificate, as today.
- First-cycle cost is real: an estimated 8–14 engineer-weeks to port and re-validate everything (I), dominated by the LMCache adapter, MX KV engine glue, and the Qwen4 extras.
- The upstream dense path (eager + breakable graphs) is a different code path from the one the fork's patches bind to: levers must be re-expressed, not just re-anchored.
- Requires owner amendments to laws 1 and 2 (upstream vLLM becomes the base rather than a non-donor; see §10).

### Option D — Advance inside the vllm-gaudi family (rebase onto vllm-gaudi v0.33.0)

**Pros**
- Law-2 compliant as written: same single parent, same package home, same conventions.
- One move to the upstream core HPU has validated: three minors of distance recovered (five behind → two behind) with the familiar pin-bump procedure.
- A one-time snapshot of upstream XPU work: the 14 narrow-filter commits of v0.30.0→v0.33.0 (graph on by default, the KV RoPE write-after-write fix, the online fp8 per-channel quant fix, batch-invariant mode).

**Cons**
- Pays a re-validation cost close to Option B's — core, toolchain (torch 2.14.0, triton 3.8.0+xpu, kernels 0.1.15.4) and all 28,882 plugin lines re-anchored — for a snapshot, not a train.
- After that jump, no further XPU inflow until the HPU train moves: vllm-gaudi has released on two of the last six upstream minors.
- Lands two minors behind v0.35.0 and three behind v0.36.0 (due ≈ 2026-12-20), missing the post-v0.33.0 XPU work: W8A16 on Xe2, the `XPU_ATTN` backend, NUMA binding, extensible KV cache, the XPU MTP fix.
- Defers the real problem rather than solving it; every con of Option A applies after the jump, plus the rebase cost.
- Dominated by Option C unless law 2 is treated as immutable — and the parent question is separable from the base question.

### Scorecard

| Criterion | A stay | B big-bang | C staged | D gaudi v0.33 |
|---|---|---|---|---|
| Performance today | best | risk | best, kept | best, kept |
| Performance in 1–2 years | falling | good | good | falling |
| New-model cost | highest (private ports) | lowest | lowest | highest |
| XPU maintenance leverage | none (core frozen) | full | full | one jump to v0.33.0, then HPU cadence |
| Migration risk | none | highest | controlled | medium |
| Engineering cost now | none | highest | medium | medium |
| Certified product protected | yes | no | yes | yes |
| Private code trend | growing | shrinking | shrinking | growing |

---

## 8. Perspectives beyond performance

**Features.** Fork-only: MX KV formats, LMCache on XPU, W4A16 / W8A16 MX
GEMM routes, head-512 FA2 route, expert / PLE offload. Upstream-only: Qwen4
multimodal entry point, NVFP4 QSA KV, NUMA binding, extensible KV cache,
every model released after 2026-09-21. The feature gap in the fork's favour
is ~4 families and shrinking; the gap in upstream's favour grows every two
weeks.

**Hardware.** B70 is the terminal discrete Arc Pro generation (W). Its
software future is upstream's Xe2 kernel trees and Intel's CI — which the
fork does not track. If successor hardware ever matters, upstream's Xe3 trees
are the only path; a private torch-2.13-era kit is not.

**Maintenance.** Binding mechanisms rank by fragility: the two source-text
transforms and the enum-internals injection will break first; the ten
module-path hooks break silently; the in-place class patches break loudly.
40% of anchor text changed in five minors. Each minor deferred raises the
price of the next.

**Community and upstreamability.** The fork's best generic levers are
textbook upstream contributions: the launch-config table follows upstream's
own PR #60418 pattern; the warmup gate uses the hook upstream's jit-monitor
documents; the head-512 route exposes a gap upstream's new backend does not
cover. Upstreaming them (owner approval needed) converts private carry into
shared maintenance and gives the project a voice in the platform's direction.

**Infrastructure.** The rig harness, battery tools, banks, and doc gates are
image-agnostic (they talk to the OpenAI-compatible API and key on
`ARC_IMAGE`). Under Option C they carry over; only the image build chain
changes (upstream image + plugin overlay instead of wheel stack-swap).

**Quality and risk.** The fork's certified process is stricter than upstream
releases (see the post-release XPU MTP fix). Keep it: pin per certificate,
run the all-models battery, and treat upstream minors as candidates, never as
automatic upgrades.

**Strategic.** The project's defensible value is its levers and its
validation discipline, not its core fork. On a frozen core that value
decays; on the upstream base it compounds.

---

## 9. Recommended plan

**Phase 0 — decide and freeze (now, no rig time).**
Adopt Option C. Cert32 becomes the maintenance-only product line: correctness
fixes only; no new engine-coupled features on the 0.30 core.

**Phase 1 — spike on facts, ~2 rig-days.**
1. Upstream nightly / v0.36.0 official XPU image on the rig: dense battery
   (the same cells as U0), plus MTP at relaxed flags — measures how much of
   the 1.68x gap main/v0.36 already closed.
2. Qwen4-35B-A3B on upstream (dense + MX lanes): boots? quality? memory?
3. The fork ablation ladder already built and dry-run-proven
   (w8a16off / eager / fa2off / hygoff): per-lever attribution of the 1.68x.
   Output: a ranked port list by measured contribution.
4. Offline: does the slim plugin import at all on the upstream image
   (engine-agnostic lanes first)?

**Phase 2 — slim plugin on the upstream image, 3–5 weeks.**
Order: (1) MX KV Triton kernels + backend, (2) LMCache XPU glue, (3) the top
two or three levers from the ablation, (4) Qwen4 extras on upstream's port,
(5) the kernels kit re-based onto 0.1.18+. Delete every item classed A in §6.

**Phase 3 — convergence and switch, 2–3 weeks per battery pass.**
Full all-models battery on the upstream track (law 11, unchanged). Switch
certification when it matches or beats the fork on every lane. Freeze the
0.30 line.

**Phase 4 — upstream the generic levers (optional, owner approval).**

**Decision gates**

| Gate | Go condition | Otherwise |
|---|---|---|
| After Phase 1 | ranked port list shows >= 80% of the decode gap carried by <= 4 levers | re-weigh: stay (A) and re-evaluate each minor |
| After Phase 2 | upstream-track >= 0.95x fork F0 solo decode, >= 1.0x prefill, MTP boots at 262,144 | extend Phase 2 or hold on A |
| Before any switch | every certified lane green on the upstream-track image | never switch on a subset |

**Forcing triggers (migrate regardless of plan):** a model the product
requires that lands only on newer cores; end-of-support for torch 2.13 XPU or
oneAPI 2026.0; a security fix available only on a newer core.

**Stay trigger:** if the B70 fleet's remaining service life is under roughly
12–18 months, the port investment does not repay — stay on A.

---

## 10. What the owner has to rule on

1. **The base decision itself** (Option C).
2. **Law 1 / law 2 amendments:** upstream `vllm-project/vllm` release tags +
   the official XPU image become the core base for both model lanes; donors
   stay read-only; the git parent may stay (separable decision).
3. **Law 4 (no internet publishing) vs upstreaming:** contributing the
   generic levers upstream is optional but is the main lever for long-term
   maintenance cost.
4. **Re-open-condition candidate, reported not acted on:** upstream main
   implements an NVFP4 KV store for Qwen4's sparse attention on Xe2
   (`xpu/ops/qsa_nvfp4.py`, #71939), with BF16 / FP8 / NVFP4 KV advertised for
   2x B70. The "nvfp4 is CLOSED" directive predates this. It is the owner's
   ruling whether this is a genuine re-open condition.
5. **Feature freeze discipline on the 0.30 core** — in particular whether the
   open Qwen4 LMCache content-corruption hunt continues on the old base or
   moves to the upstream track (the same code would need re-porting anyway).

---

## 11. Not measured — the honest limits

- Upstream **main** and **v0.36.0** on the dense lane (U0/UF are v0.35.0; main
  carries W8A16-on-Xe2, the MTP fix, and `XPU_ATTN`).
- Qwen4-35B-A3B and gemma-4 on either stack in this comparison.
- **Per-lever attribution** of the fork's 1.68x (ablation legs unrun) — the
  single most important missing measurement for port priority.
- The cause of upstream's 2.85 GiB draft cost (inference only).
- Upstream XPU with LMCache enabled; upstream's MX quant routes' actual speed.
- Toolchain compatibilities of the fork's Triton kernels on triton 3.9 (the
  MX decode kernels are the largest carried asset).
- Effort and duration figures are inferences (I), not estimates from a ported
  line.

---

## 12. Corrections to earlier statements

- "Qwen4 files exist only in the special `qwen4` image" — wrong: upstream
  v0.30.0 already ships `vllm/models/qwen4_exp/`; only the public
  `Qwen4MoeForConditionalGeneration` name was special until 2026-12-05.
- The r415 LMCache verdict ("any upgrade past 0.5.7 is a re-architecture to
  multiprocess") applies only inside the 0.30 core; vLLM keeps the in-process
  adapter in-tree at v0.35.0 and main.
- "The fork's advantage is all MTP" — refuted by the k0 cell (1.68x with
  speculation off).
- Release dates aligned to git: v0.33.0 is 2026-10-27, v0.35.0 is 2026-12-06.
- A previously reported hard anchor loss at main
  (`vllm.model_executor.kernels.linear.scaled_mm.xpu`) is **withdrawn**: the
  per-file census contains no such row and that module exists on main.
- The scorecard first rated Option D's XPU leverage "none". Precisely: one
  jump to the v0.33.0 snapshot, then HPU cadence. The cell is corrected.
- Option D was first described as recovering "one minor" of distance; it
  recovers three (five behind → two behind). Corrected.
- vllm-gaudi is not a distribution of the vLLM source: it is an out-of-tree
  plugin repository (551 files, no vLLM source tree) that builds its core
  from a pinned upstream commit — the same architecture as this fork.
- The XPU activity figures are restated with exact filters (58 narrow / 178
  broad; the earlier 57 / 24 came from a slightly different path set).

---

## 13. Evidence index

- Measured cells and derivations: scratch pulls (Temp) — `compare_U0_F3_F0_UF.md`
  produced by `tools/ar/r417_compare.py`; serve logs for U0, UF, F3, F0, and
  the refused upstream MTP boots (k3 and k1).
- Static census: scratch research scripts over the plugin import graph vs
  upstream refs v0.30.0 / v0.35.0 / main (`lineage_census.txt`,
  121 lines).
- Upstream bytes: local clone at the named tags and main (6f7845a963,
  2026-12-11).
- Kernels package: public repo at tag v0.1.18 (2026-11-27).
- vllm-gaudi: public tag v0.33.0 (2026-12-04).
- Web (W): vllm-xpu-kernels releases; Intel Arc Pro B70 product and driver
  pages; TweakTown / VideoCardz / TechPowerUp / QuasarZone on Xe3
  cancellation, D-Series and Xe Next; r/IntelArc on driver policy; vLLM blog
  2025-11-11 on Arc Pro B-Series; vLLM issues #41663, #61300, #66368, #72551,
  #26963, #69263.
