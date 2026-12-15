# vllm-arc — status

Current-state holder: the certified release and the improvement-lane
disposition. History lives in dedicated archives:
[`history/STATUS_HISTORY.md`](history/STATUS_HISTORY.md) (prior certs +
phase ledger), the changelog [`../CHANGELOG.md`](../CHANGELOG.md)
(per-cert/per-phase entries), and per-release summaries
[`release_notes.md`](release_notes.md). Every claim traces
to banked `results/` legs.

**Currency: `rel/v0.30.0-b70-cert32`** (`vllm-arc:v0.30.0-b70-cert32`).
At every certification close-out the anchors repoint (checklist in
`tools/check_currency.sh`) and this page is rewritten in the same
change.

## Certified release — `rel/v0.30.0-b70-cert32`

Every gate GREEN with banked evidence. The image carries the certified
engine plus the **opt-in fp8-KV continuation override** (P6.49,
`vllm_gaudi/xpu/patches/fp8_cont.py` + the `vllm_gaudi/xpu/platform.py` routing hunk — fork_sha
39302ee1) layered over the **MX KV decode lane for both models**
(P6.47): the `vllm_gaudi/xpu/patches/mx_kv/` family at the r278
windowed-Triton fix (`triton_mx_decode.py` d02d703e, `engine.py`
59ceed49), the build34 arc7mx wheel with in-image `.so` md5 asserts,
the page-64/pool-page resolution, the P-D LMCache×MX boot
gate, and the P-H2 packed-row interop fix. The default
posture is the pristine wheel routing, byte-for-byte the pre-override
engine — the override engages only under
`ARC_FP8_CONT=1`. Full inventory:
[`PATCHES-arc.md`](PATCHES-arc.md).

What the certified stack delivers:

- **fp8-KV continuation override (the P6.49 headroom close, opt-in)** —
  `ARC_KVDTYPE=fp8_e4m3` + `ARC_FP8_CONT=1` routes the fp8-KV lane to
  `Fp8ContAttentionBackend`: on the r298-proven continuation shape only
  (single-seq chunked prefill, plain causal, window-free, q_len ≥ 128),
  it dequant-gathers the cached paged-fp8 prefix into a fp16 workspace
  via the engine's own view chain (rank-safe out-of-kernel `_descale`),
  concatenates the raw live chunk, and runs the dense-varlen flash in
  the r298 byte-exact form; the first chunk skips the pool read, decode
  and every non-continuation call inherit the wheel untouched. TTFT
  **−23.3 % at 131072** (98.29 → 75.42 s, r299 two independent boots;
  the cut-image fpc leg re-reads 75.36 s), −16.1 % at 65536,
  −8.7 % at 32768, −2.9 % at 8192; prefill quadratic b 2.9184e-9 →
  1.6140e-9 (ratio 0.55 vs the MX class 1.47–1.53e-9; the linear term
  preserved). Default-silent: `ARC_FP8_CONT` unset = the pristine wheel
  routing, byte-for-byte the pre-override posture (the battery's inherited legs
  re-validated GREEN on the cut image). Knob contract:
  [`envs.md`](envs.md) `ARC_FP8_CONT`.
- **Both gemma MX-KV decode defects are FIXED and certified** —
  the two-pool page-64 walk (root cause r268c: gemma's slide/glob pools
  page differently — 64 vs 128 — and the default-64 walk read past the
  glob table's valid prefix; fix r269) and the native windowed
  decode nan birth (r277 seed: the native windowed kernel births nan
  from ALL-FINITE inputs; fix r278: the Triton base carries the flash
  window law and both windowed engine sites reroute to it).
  The battery ran the byte-exact r274 disc face on every gemma MX leg:
  **red=0 on 24/24 cells, t0_clean=True on all three lanes**;
  logprobs finite (LP_NAN=0) everywhere. Gemma now serves all three
  MX dtypes natively (m8g/m4g/mkg GREEN at the r280 battery) under its
  lawful skin (g3 template + empty parsers, `ARC_LMC=0`,
  `ARC_RPC_TIMEOUT=1200`).
- **The REP-LOOP comparative verdict is dispositioned** — the
  simple-class flags on m4g/mkg are ATTRACTOR-CLASS, not corruption:
  the census leg (r281) pinned the raw rambles to the battery bytes
  and showed all four lanes — the native g0 control included — run
  the same conversational-echo attractor on the same ride (the flagged
  lanes in a tighter, grid-stable cycle form; content-channel, not
  think-spam; hash-deterministic across rides and images). The
  gate-side rule (r283): a NEW REP-LOOP mode on a degenerate
  finish=length ride is informational when the lane's
  corruption-objective faces are green, the census bank carries the
  pinned deterministic captures, and the baseline itself flags
  REP-LOOP on its own classes — any missing condition leaves it a
  failed check.
- **The battery's single T1 flag is dispositioned KNOWN-CLASS (r303
  census + r304 amended replay)** — the r301 battery's one RED was a
  temperature-1 sampled-text REP-LOOP on the fpc leg's code class (the
  greedy T0 face clean, hash-stable across cycles + churn rehits,
  `t1_seed_identical=True`). The census leg (r303) pinned the
  boot-stable classes byte-identical across boots — including the
  sampled pairs — measured the base rate NOT elevated on the override
  lane (fpc 0/12 vs default-lane ctrl 2/12 — the DEFAULT lane trips on
  fresh seeds), and showed every flagged draw is a coherent enumeration
  of the deliberately repetitive code prompt (25-char windows ≥ 4×,
  max_count=4, natural length band, no junk/bleed) — with the long-standing
  precedent on the DEFAULT lane and the r280/r301 gates gating
  `t1_garble` byte-identically (a gate-consistency first-hit, not a new
  r301 tightening). The amended gate rule (r304, the r283 form) is
  fail-loud: clean T0 face + exactly REP-LOOP on exactly the code
  class + the leg's corruption-objective faces green + the census bank
  carrying the evidence; any missing condition prints its reasons and
  leaves the RED. The replay on the banked battery (positive + negative
  control + legality, on copies) printed
  `R264_CERT_PRECONDITION … -> CERT_CUT_ALLOWED`.
- **MX KV decode line (the P6.47 record)** — all three MX dtypes
  native-certified on qwen (postures `ARC_MXKV_NATIVE=1`): the n1 ITL
  five-face record (mxfp4 43.4→58.1 ms at 2→32K vs the fp8 ctrl's
  flat 40.1–42.5), battery agg8 ctrl 307.8 / m4q 0.84× / m8q 0.82× /
  mkq 0.81×, n8 steady-state long-ctx 32K ss MX 1.10–1.18× ctrl
  (r237), and the acceptance K-precision law (e2m1 K −10 % acc/step,
  e2m1 V free; r238). Net: MX KV decode at 0.81–0.84× fp8 with
  1.28–1.88× KV-token capacity.
- **LMCache lane** — certified GREEN on the battery's lmc leg under
  the P-H2 interop posture; on MX-KV lanes the combination is
  structurally refused (`ARC_LMC_MX_REFUSED` at connector construction
  — the engine-level law; `VLLM_ARC_LMC_MX_GATE=0` bypasses for A/B
  evidence only).
- **Decode postures** — **MTP k3 is the certified, overall-best depth**
  (acceptance 83.7 % strict-gate at t0; deeper drafts measured and
  dropped — decision record in the CHANGELOG). Certified lanes: qwen
  fp8 + k3 = 93.8 tok/s @ 1K (the default posture, `ARC_SPEC=3
  ARC_FP8=1`); **qwen mxfp4-W4A16 + k3 = 103.4 tok/s @ 8K, the best
  online-quant lane** (BASE checkpoint); W4A16's edge widens
  monotonically with context. Gemma boots spec-off (`ARC_SPEC=0`).
- **Per-config performance reports** —
  [`docs/reports/`](reports/README.md): model × quant × MTP,
  decode/TTFT/prefill/ITL at 1K–128K context, the MTP-k3 temperature
  sweep, the kv-cache-dtype comparison, line charts, and the copyable
  configuration for every cell.
- **Host compatibility** — 64 GB-RAM hosts run the recommended configs
  (`--shm-size 16g`, 16 GB LMCache CPU tier).
- **KV-cache dtype knob** — `ARC_KVDTYPE`: `fp8` ≈ the incumbent;
  the three MX lanes above (both models); `auto` (fp16 KV) refuses at
  `max_model_len=262144` but serves at 131072; `fp8_e5m2` hard-refused
  (no e5m2 KV path in esimd FA2 on Xe2); the four `turboquant_*`
  presets servable on qwen (comparison:
  [`reports/qwen3.8-27b-fp8-kv-cache-dtype.md`](reports/qwen3.8-27b-fp8-kv-cache-dtype.md)).
- **Patch inventory** — [`PATCHES-arc.md`](PATCHES-arc.md): every
  module with purpose, mechanism, knob, and evidence.

## Project status

P6.49 (the fp8-KV prefill headroom) is delivered and certified
through cert32, layering over P6.47 (the MX KV decode goal, certified
on both models): the r301 twelve-leg battery (the
eleven inherited legs + the fpc validation cell) passed with every
corruption-objective face green — the certificate precondition
`R264_CERT_PRECONDITION gemma_mx+lmcache=[ m8g:GREEN m4g:GREEN
mkg:GREEN lmc:GREEN ] ... gate_fail=0 -> CERT_CUT_ALLOWED` under the
r304 amended verdict (the battery's single sampled-text T1 flag
dispositioned KNOWN-CLASS on the r303 census evidence; evidence
`results/2026-12-01-p649-cert32-battery-r301/` +
`results/2026-12-01-p649-r303-t1census/` +
`results/2026-12-01-p649-r304-amended-replay/`; the P6.47 gemma/MX
record legs remain the r280 battery). The per-phase ledger:
[`history/STATUS_HISTORY.md`](history/STATUS_HISTORY.md); per-phase
changelog entries: [`../CHANGELOG.md`](../CHANGELOG.md).

The improvement plan's remaining phases then closed WITHOUT engine
bytes — P6.50/P6.51: phase 4 (the MTP-acceptance × KV-K precision
hybrid lane) CLOSED EMPTY (r289 analysis + the r291 decisive probe:
V byte-identical at every n1 face, K byte-identical at the cleanest
face — the hybrid lever measures empty, mxfp4 KV dominant at every
measured operating point) and phase 5 (the W4A8 activation lane)
ARITHMETICALLY CLOSED on Xe2 (r292: the custom-kernel ceiling pinned
rate-free at ≤ 0.78 % decode / exactly 0 prefill against a
strictly-positive conversion tax; no kernel built) — and P6.52 closed
the post-cert32 docs/truth arc (the ungated-drift class closed to
zero, the owner's three-pass total-document re-sweep COMPLETE with
per-pass defect totals 12 → 5 → 1, the corpus held by the standing
gates and the re-runnable instruments). The qwen3.8-27b arc rests:
every phase dispositioned; cert32 remains the certified release and
the current state of the tree. P7.0 opens the second target lane
(owner directive 2026-12-04): qwen4 support per the
Qwen4-35B-A3B recipe — the P7.0 deep-analysis bank holds the
verified ground truth (the recipe page, the model's own config, the
donor inventory), the same-vllm-commit vehicle decision (no base
move needed for the lane), and the B70 feasibility budget; the full
P7 phase set (the reference extraction → the radiance
shared-machinery port → the qwen4_moe wiring → build + first serve
→ the PLE host-offload leg → the KV/indexer dtype leg → MTP k=3 →
the validation battery → certification) is in the plan, and
implementation proceeds start-to-end under the standing laws
(fork-model law, the skin-law symmetry, the W14 restore discipline,
the cert-cut precondition). P7.1 is COMPLETE (r354): the reference
extraction bank holds the decisive mechanism — there is no
qwen4_moe implementation anywhere, the recipe's image serves the
released model through the qwen4_exp family via a registry alias
plus a config-loader adapter (both extracted byte-exact with
provenance), our core already carries the full qwen4_exp package
missing only those two wiring deltas, the released FP8 checkpoint
is staged and sha256-verified on the rig (57G, 35/35 LFS + 20/20
non-LFS), and the core's own Qwen4ExpConfig parses the released
config completely — no transformers bump. P7.2 is COMPLETE (r355):
the radiance shared-machinery tree is ported into
`vllm_gaudi/xpu/qwen4/` as files with byte-exact provenance (18
donor files + the new package init, every file carrying its donor
path + source sha256, the manifest recording raw/LF/ported
sha256s, the 5 named rewrites count==1-asserted, the two inert
arms disclosed and proven lazy + locally absent), and the import
census proved the same-core vehicle fact live on the W14 install —
every one of the 51 strict `vllm.*` modules / 116 symbols the port
needs imports on the pinned core (ced6857), zero misses, zero
module-level `vllm_gaudi` imports anywhere in the port. P7.3 is
COMPLETE (r356): both r354-named wiring deltas are in the tree and
proven live on the shared core — the lazy XPU registration block
(the three Qwen4Exp names + the `Qwen4MoeForConditionalGeneration`
registry alias resolving to the fork's XPU port classes, reached
through the plugin chain in every process) and the config adapter
(the image's elif form as `Qwen4MoeConfig(Qwen4ExpConfig)` under
`"qwen4_moe"` in the core's own `_CONFIG_REGISTRY`, `from_dict`
applying the byte-exact rewrite and delegating to the core's own
`Qwen4ExpConfig`); the rig leg ran our real `register_model()` +
adapter bytes under the XPU-host condition and parsed the released
config.json end-to-end to `Qwen4ExpConfig` with the dispatch key
preserved (`R356_P73_WIRING_VERIFIED`, 32 checks green), with the
one class-form delta disclosed (the parser-level dict stays
disk-typed — dead state, nothing consumes it). P7.4 is COMPLETE
(r364): the build + first serve is GREEN — the first real
generations of Qwen4-35B-A3B on dual Arc Pro B70, TP2 (image
`vllm-arc:v0.30.0-b70-p74b`, health-200 in an 11-minute TRUE-eager
boot, three coherent PROMPT_OK generations through the torch.topk
selection chain, zero kernel faults, the W14 incumbent restored
healthy by the trap), and the lane's serve posture now carries ALL
FIVE skin-law applications resolved qwen4-native on a family boot —
template/parsers (r358), quant (r358c: the fp8 CLI override that
nullified the parsed scheme removed), compile (r360:
`--compilation-config` mode:none TRUE eager), dtype (r362: UNSET
`ARC_DTYPE` = checkpoint-native bf16), and selection (r364: UNSET
resolves the torch-chain `IEXP_QSA_FUSED_TOPK=0`, explicit
`ARC_QSA_FUSED` always wins, the posture rendered on the
`ARC_SERVE_P7` `topk=` field) — each fixed by its own re-leg after
the defect it closed was root-caused from banked evidence, and every
RED bank kept immutable at its rig home. The r363 GPU oracle proved
the runtime-rank fused-kernel compile fix live (minutes → 14 s) while
characterizing its scale defect bit-exactly (rows 1088 × block_topk
512 fails on three independent capture points — the knockout census
short, late-rank fill junk, run-to-run nondeterminism — the probe17
signature; every rows≤9 cell bit-exact), so first-serve correctness
rode the known-correct chain while the fused kernel ran as its own
measured rung — NOW COMPLETE (r365 → r366 → r366b → r367, banked
`results/2026-12-06-p74-r367-fusedtopk-green/`): the r365
differential named both defects (variant E: the knockout store lost
to the next rank's pipelined strip load; variant B: the
knockout-in-scratch design itself unsafe at scale, both defects
OLDER than the r363 dynamic-rank conversion), the r366 fix
restructured the rank axis into three DISJOINT out regions (every
out lane written exactly once, no store-order left to lose) + the
`tl.debug_barrier()` after the knockout store inside the block≥0
scalar guard, the r366b oracle proved it GREEN at prefill grid
scale (fail_count=0 tie_benign_rows=8 — census exact at every cell,
zero unwritten, all five exhaustion cells bit-exact, determinism and
fresh-input green, compile ≤ 13.9 s; the residual mismatches proven
the benign tie-order class: adjacent-rank swaps of bit-equal scores,
set-equal selection, the qwen4 production geometry fully bit-exact),
and the r367 re-leg took the fixed kernel LIVE IN THE ENGINE — image
`vllm-arc:v0.30.0-b70-p74c` (the 1-file re-cut), the explicit
`ARC_QSA_FUSED=1` override, `R367_FUSEDTOPK_VERDICT GREEN
GATE_FAIL=0`: the fused path positively TAKEN (the engine's own
jit_monitor `_qsa_topk_expand_kernel` line, one request-time
compile absorbed by the first generation — the r362 minutes-long
class stays closed) with THREE coherent PROMPT_OK generations
through it, zero logprob NaNs, zero kernel faults, the W14 incumbent
restored healthy by the trap. The perf backbone the torch chain
replaced is restored; the qwen38 lane's certified posture is
byte-identical (the fused kernel remains the engine default there).
**P7.6 (the KV/indexer dtype leg) is GREEN — the fp8 KV champion
posture gated by its OWN recorded values (r370), the bf16 comparison
MEASURED (FIT at 292,022 tokens, the capacity ratio 1.86x), and the
lane's dtype decisions recorded under the owner's three directives of
the day: nvfp4 CLOSED unconditionally (the fork + the Intel GPUs
cannot support it — the Xe3 re-open clause recorded), the
quant-PARITY menu as the lane's mandate (fp8/mxfp8/mxfp4/mxk8v4 on
BOTH online quant and KV-cache quant, the qwen3.8-class menu), and the
AMD MI350X expert-scoped pattern planned as the P7.6b vehicle** —
cell A proves the live-since-r367 fp8 posture on the engine's own
lines: the `kvdtype=fp8_e4m3` KNOBS echo, the EngineCore
`kv_cache_dtype=fp8_e4m3` config echo, the cache.py quantize-at-write
store line, the GDN-side state axis (mamba fp16 ssm cache + the 1088
align lines), and the pool 543,162 tokens / 2.07x — the r369 baseline
byte-stable. Cell B (`ARC_KVDTYPE=auto`, the ONE dtype axis changed)
FIT at 292,022 tokens / 1.11x with the discriminator clean
(`kv_cache_dtype=auto` echo + ZERO fp8 store lines) and the battery
GREEN — both temp-0 streams banked (diverge on all 3 prompts, same
semantic answers; identity cross-dtype is not a claim, the r369 law).
The parity vehicle is IN-TRUNK from the qwen3.8 lane (`mx_kv/`, the
mxfp4_w4a16/mxfp8_w8a16 patches, the platform CacheDType extension)
— the qwen4 work is the QSA backend menu + the sparse-kernel MX
decode-at-read; the wheel recon proves the AMD pattern's config
surface EXISTS in the pinned wheel (the `linear`/`moe` keys, the
mxfp4/mxfp8 online shorthands, the `fused_moe.oracle.mxfp4` entry).
**P7.5 (the PLE whole-table cache) is GREEN end-to-end — the
whole-table posture resolved at the serve layer (r368) and PROVEN at
the engine by the layer's own recorded voice (r369)** — the 20.5 GB
qwen4 n-gram table serves PAGED through
`PleNvmePager` with a bounded host LRU tier, and the staged int6
store is 15,360,344,064 B = exactly 3,750,084 whole 4 KiB pages (the
scales file 1,280,028,672 B reads direct, outside the tier), so
`ARC_PLE_CACHE_GB=15` covers the ENTIRE table with 182,076 pages of
headroom. The knob joined the serve script as a set-gated
pass-through over the UNCHANGED p74c image (runtime env —
`PleCacheConfig.from_env` reads `VLLM_PLE_CACHE_GB` at layer
construction; no image ships, no build runs; unset = the 8 GB donor
default byte-identical) with the `plecache=` posture field on the
`ARC_SERVE_P7` line, and the F6 census re-tells landed pre-emptively
in the same increment (the operator-readable census 55 → 56, the
`ARC_RPC` alias pin moved :742 → :782 with the serve-script growth —
`r318_reverify` 12/12 at the 56 census). The r368 leg
(`R368_PLEFULLCACHE_VERDICT GREEN GATE_FAIL=0`, banked
`results/2026-12-06-p75-r368-plefullcache-green/`) proved the
posture RESOLVED (the pre-launch line `textonly=1 compile=none
topk=fused plecache=15g`), the front-end serve process carrying
`VLLM_PLE_CACHE_GB=15` + `IEXP_QSA_FUSED_TOPK=1` +
`VLLM_PLE_NVME_DIR=/pleoffload` in its /proc environ, the PLE
machinery constructed live in BOTH workers (the W8j staging-hook
lines + the `ple_nvme.py:225` scales-read warnings in Worker_TP0/739
and Worker_TP1/740), three coherent PROMPT_OK generations through
the r367 champion posture (Paris byte-identical to the r367
generation — temp-0 cross-boot reproducibility with the fused kernel
live both times), and the RAM budget banked: 377 GB total / 280 GB
available before the leg, 358 GB available after boot — the
demand-grown tier's 15 GiB ceiling ~5 % of available, zero oom/kill
dmesg lines. The leg's honest instrument finding: the
`/proc/<pid>/environ` channel is NOT a faithful record for
py-setproctitle'd engine processes on this stack (the EngineCore's
listing contradicts both the fork semantics of this boot — no
forced-spawn warning — and the banked r364 behavior where the same
exec-block export form GOVERNED the worker's selection; the W14
incumbent shows the same channel violating faithful-copy semantics
in both directions), and `ple_nvme.py` has no construction-time log —
so the engine-side tier size is UNRECORDED: the bank proves the
posture resolved + the front-end environ + the PLE construction +
a green boot/battery/restore, never a cache-growth number (the
steady-state NVMe-read retirement is a P7.8 battery-scale
measurement). r369 closed the gap — NOW COMPLETE: the consumer's own
voice. One construction-time `logger.info` in
`PleNvmePager.__init__` naming the resolved tier landed as the
`0bb0040a` content commit (PR #339, the mechanism root-caused: the
record imports vllm's own configured logger object —
vllm-namespace INFO lands FORMATTED from worker processes, while a
`__name__`-scoped logger drops to the WARNING-only lastResort path
in workers) and reached the engine through the p74d 1-file overlay
re-cut (the r367 pattern, `de7216e1`/PR #340; docker-build-only, W14
undisturbed; the in-image assert proves the five byte-form keys +
the tier arithmetic against the image's OWN installed bytes). The
re-leg (`R369_PLELAYERLOG_VERDICT GREEN GATE_FAIL=0`, banked
`results/2026-12-06-p75b-r369-plelayerlog-green/`) gates on the
RECORDED value: serve.log:181/:182 carry `PLE paged tier:
ple_ngram.int6 cache_pages=3932160 cache_gb=15.0 page_size=4096`
from BOTH worker processes (one PLE construction per rank) with
ZERO `cache_pages=2097152` lines — the whole-table 15 GiB tier
PROVEN at the engine, and every future PLE boot proves its own tier
with a boot line the same way the skin/quant/compile/dtype/topk
posture lines already do. The full r368 posture rode along green
(the champion eager + fused posture, health-200 after an 11-minute
boot, 3x PROMPT_OK LP_NAN 0, the fused kernel re-proven live, zero
oom/kill, zero kernel faults, the RAM budget re-banked 377/280 →
358 GB, the W14 incumbent restored by the trap rc=0); the front-end
environ capture keeps its gate, demoted to corroborating. The
cross-image generation record, honest and ungated: Fibonacci
byte-identical across the p74c→p74d change (the log-only overlay
changed no math), Paris and noble-gases diverge at temp-0 in the
argmax tie-sensitivity class (the r366b tie-order law — cross-IMAGE
identity is not a gate and not claimed; the r367↔r368 byte-identity
proof stays same-image-scoped). The P7.6 lane record (r370, bank
`results/2026-12-06-p76-r370-kvdtype-green/`): the fp8 gates on
recorded values, the bf16 FIT measurement (1.86x), the nvfp4
owner-close with its Xe3 clause, the parity-menu vehicle recon, and
the AMD-pattern P7.6b plan (the `{"moe":"mxfp4"}` expert-scoped lane
over the staged FP8 checkpoint). The P7.6(a) FORM probe (r371, bank
`results/2026-12-06-p76a-r371-fp8qsa-form-green/`): the fp8 QSA
indexer lane needs ZERO kernel edits — the shipped store kernel's
Triton implicit conversion is bit-exact bf16→fp8 (P2), the shipped MQA
scorer is bit-identical over fp8 storage with the full select chain
64/64 (P5/P6), the wheel's own QSAStateBackend menu carries the fp8
permission on our pin (P7), and the installed indexer's two dtype
hardcodes are the proven r372 edit sites (P0) — the edit leg is
construction-site + plumbing (the compressed cache env-derived, the
raw ring BF16 always, the layer-voice dtype record), with the
cert-cut precondition WIDENED by owner directive the same increment
(validate ALL certified models — qwen3.8 battery + gemma lanes + lmc
+ every prior-cert lane, each explicitly enumerated in the gate log).
The P7.6(b) fp8-indexer rung is GREEN END-TO-END (r372, bank
`results/2026-12-06-p76-r372-idxdtype-green/`): the edit landed at
31925253 (the env-derived compressed-cache dtype
`VLLM_QSA_INDEXER_KV_DTYPE` — the upstream recipe's
`--attention-config.indexer_kv_dtype fp8` semantic on our
family-neutral knob, the pinned wheel having no `--attention-config`
surface; the raw ring BF16 always; the layer-voice construction
record one logger.info per worker process), the p74e 1-file re-cut
carries it with the in-image asserts (PR #345 at f27f6c39), and the
A/B leg proves the posture AT THE ENGINE — the record
`raw_key=bfloat16 compressed=float8_e4m3fn source=fp8` from BOTH
worker ranks (indexer_qsa.py:222) with zero default fallbacks, the
process environ carrying the env, the default-identity cell
byte-stable (the auto record x2, the 4-process environ census
carrying NO idx line, the pool 543,162 tokens = the r370 baseline
EXACTLY), and the knob's contribution MEASURED:
idx_pool_delta=+31,457 tokens (+5.79% main-KV capacity). The honest
two-run record: the first leg verdict RED on the leg's own
gate-pattern defect (the pattern expected the menu string
`fp8_e4m3`; the record renders the resolved torch dtype
`float8_e4m3fn` — the engine green all along in the banked logs),
the r372a pattern fix landed, the corrected re-proof over the SAME
banked boot logs (the r371 two-run law, both runs kept).
The P7.6(c) MX-QSA research rung is CLOSED (r373, bank
`results/2026-12-06-p76c-r373-mxqsa-research/`): the main-KV MX
lane (the quant-parity menu's remaining KV half) scoped from
RECORDED sources — a read-only wheel survey on the r372 image (14
files: the spec classes, every state_content_bytes consumer, the
C++ store op home, the flash_attn store site, the qwen3_next +
qsa_cache surfaces, the TQ customize_spec precedent, the
KVCacheLayout enum, the manager census), the fork line map, and
the banked config. The answers: the packed-slot spec mechanism is
wheel-native (five backends publish state_content_bytes via
customize_spec; the group-merge carries it), the store must be
fork Triton (the C++ op is dtype-strided; the dense triton_mx_
store is the pattern), the slot math at the recorded geometry
(D=256, 1 kv head/GPU) is mxfp8 528 B / mxk8v4 400 B / mxfp4 272 B
vs the fp8 champion's 512 B — mxfp8 NOT a byte win, mxk8v4 the
expected champion (0.78x), mxfp4 max capacity (0.53x, the 4-bit-K
quality question measured per-lane), the MX mode lives in the QSA
backend family (the hybrid pins its own backend — the r372 env
precedent, default byte-identical when unset), and the
IEXP_QSA_DENSE prefill fast path must be MX-gated OFF (it reads
the raw cache with no dtype gate — the rung's first correctness
gate). The lane is FEASIBLE with the bounded delta set D1-D7
(findings_mxqsa.txt). The survey's three first-pass module-path
misses are banked verbatim with their corrections.
The P7.6(d) MX-QSA mxfp8 mechanism proof is GREEN (r374, bank
`results/2026-12-06-p76d-r374-mxqsa-form-green/`): every r373
mechanism exercised on the p74e image's INSTALLED bytes at the
REAL geometry — D=256, 1 kv head/GPU, GQA 8:1, PAGE=1088 (the
engine's attention block size): the certified triton_mx_store
bit-identical to the mx_quant reference over 2200 rows with the
stale-buffer canary + the negative-slot guard holding (D2), BOTH
certified decoders within 1e-3 of the exact fp32 reference (D3),
the wheel's own FullAttentionSpec consuming state_content_bytes
=528 verbatim into the page math, 574,464 vs 557,056 B/page (D4),
the installed gates exactly as surveyed — the menu without MX, the
IEXP_QSA_DENSE dense path with NO dtype term (the landmine, the
r375 first correctness gate), the sparse call passing layer scales
(D5) — and the scale-free structure recorded: mx_store/mx_decode
take NO k_scale/v_scale, the E8M0 scales travel in-slot (D6). BOTH
next-rung formats already cycle bit-exact at the geometry: mxk8v4
slot 400 (the champion candidate) and mxfp4 slot 272 (max capacity,
the K-quality question stays for the P7.8 faces). The honest
two-run record: run 1 RED on two probe-harness defects over green
mechanism cells — the standalone qsa import reversing the
qsa->model->qsa cycle (production enters via model first), and P1's
expected mxfp4 offsets carrying the r373 bank's own display slip
(vs=256; the parametric truth vs=264, the 272 B total always
right, the correction banked in r374 — the r373 bank immutable).
The r375 edit is decided as WIRING, not kernel work: the
QSA-family env-gated MX mode (menu entry + the dense-path gate +
the spec field + the store/decode routing WITHOUT layer scales),
a set-gated ARC_* serve vehicle, gates on the construction-time
MX record x2 ranks + the pool delta (mxfp8 1.03125x — the
fidelity format) + the 3-prompt battery.
The P7.6(e) MX-QSA mxfp8 wiring is GREEN e2e (r375, bank
`results/2026-12-07-p76e-r375-mxqsa-wiring-green/`): the r373/r374
verdicts landed as the 2-file qsa overlay (ad6ce2f1/PR #349, the
tools trio at PR #350) and the p74f candidate booted, served, and
generated on real weights over the packed pool — cell A
(ARC_KVDTYPE=mxfp8) carries the construction record "QSA main-KV
cache: format=mxfp8 slot_bytes=528 page_bytes=33792
source=cache_dtype" from BOTH TP2 ranks with ZERO foreign-format
records, the empty mxfp8 store census banked as the RECORDED fact
(the wheel prints no MX store line; the standard fp8 resolve path is
skipped by the branch), the pool 558,891 tokens (the FIDELITY
format: measured ratio 0.97264 over the pure 512/528, the byte win
NOT the claim at this geometry), and the 3-prompt battery coherent
with clean logprobs — the MX_M8 inline-E8M0 decode + the
triton_mx_store + the ONE uint8 pool view K/V addressing proven
end-to-end, the r373 5b landmine class (packed bytes read as
values) would have surfaced as garbage or nan logprobs and did not.
Cell B (ARC_KVDTYPE=fp8_e4m3) reproduces the r372 champion EXACTLY:
pool 574,619 tokens, the fp8 store line, ZERO main-KV records (the
mode-off identity), 3x PROMPT_OK — the 2-file overlay disturbs
nothing when the mode is off. The pool delta MEASURED -15,728
tokens; the temp-0 streams diverged on all 3 prompts (the record,
never a gate — per-32-group E8M0 scales vs per-layer fp8 scales;
the per-lane quality measurement belongs to the P7.8 faces). The
rung's own law — THE PHASE-TRUTH LAW: the run-1 gate transcribed
the r374 bank's post-alignment page_bytes=574464 while the engine
truthfully renders the CONSTRUCTION-TIME 33792 = 64 x 1 x 528
(cache_config.block_size still the config default at backend
__init__, BEFORE the 1088 alignment prints later in boot) — gate
the record's phase, never a number derived at a different boot
phase (the r372a class; corollary: mxk8v4 renders 25600, mxfp4
17408). Run 1 RED preserved verbatim in leg.log, the r375a fix
re-proven GREEN over the same banked boot logs; the W14 CLEAN
restore rc=0 (HEALTH_OK 00:11:26Z + GEN_OK); the bank born-clean
except the two mq_connect_ip literals (REDACTION-2026-12-07-p76e.md).
NEXT: mxk8v4 the champion candidate (the 4-bit V decode leg + the
QSA_MX_KV_DTYPES extension; the construction record will render
page_bytes=25600), then mxfp4 (max capacity, page_bytes=17408; the
4-bit-K quality question measured per-lane on the P7.8 faces), then
P7.6b online-quant parity, then P7.7 MTP k=3.

The P7.6(f) MX-QSA mxk8v4 wiring is GREEN e2e, THE BYTE WIN MEASURED
(r376, bank `results/2026-12-07-p76f-r376-mxk8v4-green/`): the r374
P8A cycle landed as the SECOND format on the packed mode — the 2-file
qsa overlay at 7c6bdf08 (PR #352 the nine-site wiring + PR
#353/#354 the r376a join-width fix, the tools trio at PR #355) — and
the p74g candidate booted, served, and generated on real weights over
the packed pool. Cell A (ARC_KVDTYPE=mxk8v4) carries the construction
record "QSA main-KV cache: format=mxk8v4 slot_bytes=400
page_bytes=25600 source=cache_dtype" from BOTH TP2 ranks with ZERO
foreign-format records — the r375a phase-truth corollary held EXACTLY
on run 1, no re-proof owed (the two-run class did not repeat: the
expectation was keyed to the record's own phase at analysis). The
store census EMPTY again (the wheel prints no MX store line — the
same recorded fact as mxfp8). **THE POOL: 718,815 tokens vs the
champion's 574,619 — the MEASURED delta +144,196 = +25.1% capacity
gain** (the pure slot arithmetic +28%; the -16,697-token residual is
boot exact-bytes variance, both cells rendering the same rounded
3.02 GiB available, a -6.7 MB exact difference inside the +-10 MB
rounding window; RECORDED, never gated) — the first QSA main-KV
format that BEATS the fp8 champion rather than trading against it:
the 400 B slot (K e4m3 held, V e2m1 nibbles) buys a MEASURED 1.25x
pool. The 3-prompt battery coherent with LP_N=64 per prompt and
LP_NAN=0 — the MX_V4 e2m1 unpack + the lo/hi join interleave + the
triton_mx_store V4 pack + the uint8 pool addressing proven
end-to-end on real weights. Cell B (ARC_KVDTYPE=fp8_e4m3) reproduces
the r372 champion EXACTLY: pool 574,619 tokens (the THIRD
consecutive reproduction r372/r375/r376), the fp8 store line, ZERO
main-KV records (the mode-off identity — the mx_v4 flag derives
False, every fp8 byte unchanged), 3x PROMPT_OK. The temp-0 streams
diverged on all 3 prompts with both cells coherent (the record,
never a gate — 4-bit V + per-32-group E8M0 V scales vs per-layer fp8
scales; the per-lane quality measurement — the 4-bit-V effect ALONE,
K 8-bit held — belongs to the P7.8 faces). THE RUNG'S OWN LESSON —
the r376a join-width defect: the first cut's full-width nibble load
(each byte loaded twice) would have died at Triton compile on the
FIRST mxk8v4 decode, caught at ANALYSIS while deriving the trio's
FORM pins against the dense lane's certified load-width form
(triton_mx_decode.py:1022), BEFORE any GPU spend; LAW: the FORM-pin
derivation pass is itself a correctness audit of the landed bytes —
derive every pinned form against its certified precedent (the
derive-never-transcribe law). The W14 CLEAN restore rc=0 (HEALTH_OK
05:17:51Z + GEN_OK); the bank born-redacted (the two mq_connect_ip
literals, results/REDACTION-2026-12-07-p76f.md).
NEXT: mxfp4 the max-capacity rung (the 272 B slot = 0.53125x, the
4-bit K leg — the K-side e2m1 unpack, the record rendering
page_bytes=17408 per the phase-truth law; the 4-bit-K quality
question measured per-lane on the P7.8 faces — the r374 dense-lane
e2m1-K verdict does not transfer), then P7.6b online-quant parity,
then P7.7 MTP k=3.

The P7.6(g) MX-QSA mxfp4 wiring is GREEN e2e on the re-leg, THE
MAX-CAPACITY BYTE WIN MEASURED, and the parity menu's KV half is
COMPLETE — the honest TWO-RUN record (r377/r377a, bank
`results/2026-12-07-p76g-r377-mxfp4-green/`): BOTH sides e2m1
nibbles at the 272 B slot (0.53125x the champion — K 4-bit + V 4-bit
+ per-32-group E8M0 scales), the content at 1a6b9123 (PR #358/#359,
the r377 trio at PR #360), the K leg joining in the (BLOCK_N,
HEAD_DIM // 2) orientation then transposing for the dot (tl.join's
new axis is LAST — the join axis must sit ADJACENT to the K axis or
the reshape scrambles; caught at the FORM derivation pass, the
r376a element-exactness law), the store + spec riding free. RUN 1
RED: cell A crashed boot-loud at the engine's own warmup on both TP
ranks on the impossible-pair ValueError (ops/qsa.py:1454) — the
refusal WORKING AS DESIGNED, catching a CALLER flag-contract defect
(the caller derived mx_v4 False for mxfp4 while the dispatcher's
contract demands (True, True); the 55-form pass was blind to
cross-file flag SEMANTICS), run 1's construction-time facts riding
the record (records x2 exact page_bytes=17408, pool 1,004,544,
census EMPTY, cell B the champion identity the FOURTH consecutive —
the overlay disturbs nothing mode-off). THE FIX: one line at
62e9c60c (PR #361) — mx_v4 in ("mxk8v4", "mxfp4") — and THE
FLAG-CONTRACT LAW born: caller tuple vs dispatcher acceptance map vs
kernel geometry vs store want-map, proven per format BEFORE any GPU
spend. RUN 2 GREEN on p74i (the r377a trio at 6ab53de1, PR #362,
the installed-bytes preflight pinning the fix form + REFUSING the
p74h bytes — a stale image refuses BEFORE any boot, R377A_FLAGCONTRACT_OK):
cell A health-200, records x2 ranks exact, the census EMPTY, the
pool 1,004,544 tokens EXACTLY run 1's value, the champion axes
undisturbed, the 3-prompt battery coherent (LP_N=64, LP_NAN=0 — the
MX_K4 K-nibble decode + the MX_V4 V branch at the mxfp4 offsets +
the K4+V4 store pack end-to-end on real weights); cell B the
champion identity the FIFTH consecutive (574,619: r372, r375, r376,
r377 run 1, r377a). **THE MEASURED POOL DELTA: +429,925 tokens =
+74.8% KV capacity** (the nominal slot arithmetic 1.88x; the
-77,092-token boot free-memory residual, identical on both runs).
The temp-0 streams diverged on all 3 prompts with both cells
coherent — the 4-bit-K quality question is THIS lane's own
measurement at the P7.8 faces (the dense lane's recorded e2m1-K
caveat does not transfer). The W14 CLEAN restore rc=0 (HEALTH_OK
14:18:04Z + GEN_OK, identity qwen3.8-flashnext); the bank
born-redacted (the four mq_connect_ip literals,
REDACTION-2026-12-07-p76g.md) with the RED run-1 bundle preserved
verbatim under run1_red_p74h/.
NEXT: P7.6b online-quant parity — the full fp8/mxfp8/mxfp4/mxk8v4
menu on online quantization (nvfp4 CLOSED unconditionally), then
P7.7 MTP k=3.

The P7.6b (the online-quant parity leg) RESEARCH is GREEN — the
lane RESHAPED by the wheel's own composition law, the plan amended,
the rung scoped as staging + wiring + leg design, never kernel
work (r378, bank
`results/2026-12-07-p76b-r378-onlineq-research/`): three read-only
import+inspect surveys on the p74i image (no serve boot, no GPU
touch, home `/root/build/p76b_r378/`) answered the leg's every
surface from recorded bytes. THE COMPOSITION LAW (base_config.py:
285-325, verbatim in the bank): `resolve_quant_method` is the
single composition site (every LinearBase + RoutedExperts resolve
through it) — online quant applies ONLY to layers the checkpoint
scheme leaves UNQUANTIZED, a checkpoint-quantized layer with an
online target RAISES ValueError, and embeddings + ParallelLMHead
are online-unreachable outright. LANE (a) — the r370-era planned
FP8-checkpoint expert-scoped lane (`{"moe":"mxfp4"}` on the
block-FP8 routed experts) — is STRUCTURALLY REFUTED: the experts
are checkpoint-serialized, the ValueError fires at the first
prefix, the refusal the wheel WORKING AS DESIGNED (the
caller-contract class, the r377 flag-contract law's cousin); the
deferred-shorthand corollary agrees (`_DEFERRED_ONLINE_SHORTHANDS
= {mxfp4, mxfp8}` — the online config resolves ONLY when
checkpoint quant metadata is ABSENT). LANE (b) — the BF16 base —
is the ONLY parity vehicle, and the quant-parity directive (the
owner's own mandate for the online half) is its owner go: the
staging (~72.7 GB + the 41 GB host-table variant) is the next
rung's first step, the source (an HF BF16 artifact vs a dequant
conversion — the [128,128] block scales are in the checkpoint)
determined and recorded AT staging. The machinery is COMPLETE and
XPU-native: the online linear methods call the SAME
init_mxfp4/mxfp8/fp8_linear_kernel factory whose kernel classes
the fork's W4A16/W8A16 reroute patches intercept (the proven fork
routes COMPOSE unchanged), the MoE vehicles are wheel-native
(XPUExpertsMxFp4 W4A16 + the Xe2-gated XpuFusedMoe with the
native mxfp4/mxfp8/fp8block recipes + the oracles is_xpu() ->
[XPU] + the meta-device QeRL layerwise load), and
Mxfp4OnlineMoEMethod._setup_kernel uses the SAME oracle+kernel
machinery the fork's expert_offload.py has ALREADY proven on the
B70 — the leg gates on the wheel's own boot line "Quantized %d
layers of types: %s" (base_loader.py:122). The menu
dispositioned: fp8 online = the live checkpoint-fp8 posture (the
qwen plain-fp8 online dead-end stands); mxfp4/mxfp8 online = lane
(b), the fork reroutes composing; **mxk8v4 online = NONEXISTENT
wheel-wide** (the empty census — KV-only across the whole
recorded corpus, EXACTLY matching qwen3.8: the online half of
the parity menu for mxk8v4 is satisfied BY THE KV-ONLY ROLE, the
finding IS the deliverable); nvfp4 CLOSED unconditionally. The
qwen4 ignore-list surface derived (the qwen3.8 precedent maps
exactly): `*linear_attn*` (GDN stays bf16) + `*ple*` + the P7.7
draft names, lm_head/embed law-unreachable, the
attention-projections question the leg's recorded A/B — and the
serve vehicle needs ZERO edits (ARC_QUANT/ARC_QUANTCFG lawful
pass-through since r358c).
NEXT: D1 the BF16-base staging leg (r379 — the source
determination + the rig staging + the recorded census,
quantization_config ABSENT the deferred-shorthand trigger), then
D2 the online mxfp4 leg (r380: ARC_QUANT=mxfp4 + the ignore list,
the boot-line gate + the battery + the A/B vs the FP8-checkpoint
champion — the r369 cross-image law), then D3 the online mxfp8
leg (r381) — the convergence law holds, the full battery only at
convergence, then P7.7 MTP k=3.

D1 (r379) the BF16-base staging leg is GREEN — the base STAGED and
byte-verified on the rig, the source determination CLOSED (bank
`results/2026-12-07-p76b-r379-bf16-staging/`): the HF BF16
artifact EXISTS as `Qwen/Qwen4-35B-A3B` main (commit e45bb952, 33
shards, `metadata.total_size` 113,646,523,896 — the research's
~72.7 GB weights + 41 GB host-table arithmetic), NO dequant
conversion needed (the FP8 twin `Qwen/Qwen4-35B-A3B-FP8` — the
staged 57 GB checkpoint's source — is the structural twin, same
56-entry layout, shard sizes the exact ~2.000x half). The
lane-(b) deferred-shorthand trigger CONFIRMED at the artifact
level from the STAGED bytes: config.json carries
`quantization_config` ABSENT (json-level walk: zero quant-named
keys; grep: zero hits) — with checkpoint quant metadata absent
the wheel's `_DEFERRED_ONLINE_SHORTHANDS` resolve ONLINE over the
whole model, exactly the r378 corollary; the routed experts are
BF16 `[256, 1024, 2048]` with ZERO scale tensors (shard-11 header
census) — the layer class the composition law keeps
checkpoint-quantized on the FP8 artifact is natively unquantized
here. The staging: `/models/qwen4-35b-a3b-bf16`, 54 files
(manifest cut from the HF API tree, 35 LFS sha256 pins),
`R379_DOWNLOAD_DONE nfail=0` (54/54 `R379_DL_OK`, resumable wget
with explicit `-O`, ~50 MB/s, ~32 min), `R379_SIZE_OK_COUNT
54/54` + `R379_SHA_OK_COUNT 35/35` + `R379_DU_BYTES
113675731801` (the manifest total EXACTLY), 162 GB disk residual;
W14 untouched (a pure /models + /root/build leg, no GPU). The
honest miss: the in-image census probe died on the arc image's
site-packages `.pth` auto-import of torch (the sycl-loader
`urDeviceWaitExp` ImportError, the known entrypoint-env class — a
stdlib-only probe never needs the image's torch); the census
re-ran clean under the HOST python3 3.12.3 via
`r379_census_run.sh`, both logs banked, the download+verify half
already complete and untouched by the re-run.
D2 (r380) the online mxfp4 leg is GREEN (run 2, the honest two-run
record; bank `results/2026-12-07-p76b-r380-onlineq-green/`, the
run-1 RED bundle preserved verbatim under `run1_red/`) — the
online-quant parity menu's mxfp4 entry LANDED on real weights. Run 1
RED GATE_FAIL=8 (2026-12-07T20:32:26Z) refuted the config-only
posture (`ARC_QUANT` unset + `ARC_QUANTCFG='{"moe":"mxfp4"}'`): the
base loaded FULLY UNQUANTIZED (`-5.41 GiB` at KV init, ZERO
`Quantized` lines — the silent no-op, while every champion axis held
pre-death, isolating the failure to exactly the quant-config
construction; cell B the champion identity PERFECT on the same leg).
THE MECHANISM (from the wheel bytes — the online-quant caller
contract BORN): `config/vllm.py:828` `if model_config.quantization is
not None:` GATES the whole `get_quant_config` call — the resolved
args RIDE a `--quantization` METHOD NAME, they cannot CREATE one; a
config-only form on a quant-metadata-absent base is silently inert
(no raise, no boot line, the KV OOM the only symptom), and the
mxfp4-NAME forms cannot deliver moe-only either (the merge law's
`or` pulls linear back; bare `mxfp4` resolves the FULL shorthand —
attention-inclusive). The corrected posture, every link proven
BEFORE the GPU spend (the flag-contract law): `ARC_QUANT=online` +
`ARC_QUANTCFG='{"moe":"mxfp4"}'` — "online" a NAME but not a
`_ONLINE_SHORTHANDS` key (the scoped args survive with
`linear=None`), the raw-online branch constructs the moe-only config
directly, "online" a lawful method on XPU. Run 2 GREEN GATE_FAIL=0
(2026-12-07T21:05:23Z): the boot lines x2 TP ranks `Quantized 40
layers of types: mlp.experts: 40 (from moe: QuantKey(u8,scale(
u8,static,GroupShape(row=1, col=32)),symmetric))` — the engine's
own census, `%d` = the preflight-derived `num_hidden_layers`,
source=moe, ZERO linear-sourced records (attention, GDN, PLE,
shared experts, hyper-connections ALL structurally unquantized —
the MI350X default shape, NO ignore list needed); the battery 3x
PROMPT_OK with LP_NAN=0 through the ONLINE-QUANTIZED experts
end-to-end; the EXIT-trap W14 restore rc=0. THE A/B RECORD (the
r369 law, never the gate): cell A pool 1,939,865 vs cell B 574,619
EXACTLY — the SIXTH consecutive champion reproduction
(r372/r375/r376/r377-run1/r377a/r380a) — the MEASURED delta
+1,365,246 = **+237.6% KV capacity** at the same champion KV
posture (the experts fp8->mxfp4 shrink dominating the non-expert
tree's fp8->bf16 growth); the temp-0 generations diverged on all 3
prompts with BOTH cells coherent (the weights-format record; the
P7.8 faces measure quality). The PLE-store pairing sub-leg GREEN
(rides `run1_red/`): `/pleoffload_q4a3b-bf16` staged from the base's
OWN native table (worst cos `+0.99996` vs the fp8-source original's
`+0.99973`, sizes byte-exact, sha256s recorded) — the per-model
store pairing is the law.
D3 (r381) the online mxfp8 leg is GREEN (a SINGLE run under the
r380-proven posture law — the honest two-run record's product; bank
`results/2026-12-08-p76b-r381-onlineq-green/`) — the online-quant
parity menu's mxfp8 entry LANDED and **THE ONLINE-QUANT PARITY MENU
COMPLETE** (the quant-parity directive satisfied on the online side:
fp8 = the live checkpoint-fp8 posture, mxfp4 = r380, mxfp8 = this leg,
mxk8v4 = CLOSED-BY-FINDING the KV-only role, nvfp4 = CLOSED
unconditionally; the KV-cache quant half completed r370–r377a). The
posture `ARC_QUANT=online` + `ARC_QUANTCFG='{"moe":"mxfp8"}'` on the
UNCHANGED p74i image + the UNCHANGED r372 serve build, the BF16 PLE
store REUSED from the r380 staging (preflight byte-exact sizes, no
staging step). **The tail-NAME mechanism CONFIRMED from the recorded
boot line**: `Quantized 40 layers of types: mlp.experts: 40 (from
moe: mxfp8)` x2 TP ranks — derived BEFORE the leg from the banked
r378 survey (`QuantSpec.__str__` s4:86-100 the first-match
`QUANT_KEY_NAMES` reverse lookup; `kMxfp8Dynamic` HAS the name
"mxfp8" s4:40 — the NAME render where r380's name-less
`kMxfp4Static` rendered the `str()` constructor form),
`exact=2 moe_form=2 total=2`, zero linear-sourced records (the 40
RoutedExperts ONLINE-QUANTIZED; attention/GDN/PLE/shared/
hyper-connections structurally unquantized). The machinery census
banked: `Using 'XPU' MxFp8 MoE backend.` (the native recipe path,
the r378 prediction) + the fork's mxfp8 w8a16 reroute banner x4 (the
MODULE-INSTALL record — the hook registers; INERT on the lane: zero
linear layers quantize, no weight reaches the reroute,
`ARC_MXFP8_MODE` UNSET). **Cell A pool 541,065 tokens — the
finding-7c NOT-a-byte-win record MEASURED: -33,554 = -5.8% vs the
champion's 574,619** (the experts keep ~8-bit values but gain
per-32-group E8M0 scales vs the checkpoint's [128,128] block scales,
the non-expert tree grows fp8->bf16 2x — the lane's value format
fidelity + the parity claim); the battery 3x PROMPT_OK (348/225/291,
LP_N 64/64/64, LP_NAN 0) through the online-quantized experts. Cell
B **574,619 EXACTLY — the SEVENTH consecutive exact reproduction**
(r372/r375/r376/r377-run1/r377a/r380/r381) at the SAME champion KV
posture (the r370-established fp8 main-KV + the r372-established
fp8 idx); `qcfg=` EMPTY + ZERO Quantized lines (the overlay inert
mode-off). THE A/B RECORD (the r369 law, never the gate): the
parity-menu byte summary checkpoint-fp8 574,619 / online mxfp4
1,939,865 (+237.6%) / online mxfp8 541,065 (-5.8%); the temp-0
generations DIVERGED on 2 of 3 prompts and were BYTE-IDENTICAL on
the third (noble gases — the mxfp8 experts reproduced the champion's
generation exactly once; the P7.8 faces measure quality). Hygiene:
zero oom/kernel-fault/traceback lines both cells; the EXIT-trap r262
W14 CLEAN restore rc=0 (HEALTH_OK 00:58:29Z + GEN_OK); born-redacted
(the two serve-log `mq_connect_ip` literals,
`results/REDACTION-2026-12-08-p76b-r381.md`).
NEXT: P7.7 MTP k=3 (the qwen4 speculative lane — the P7.7 legs per
the plan; lm_head/embed law-unreachable online; the draft names join
the ignore-list surface only if the lane needs it).

**P7.7 r382 — the MTP k=3 pre-leg survey GREEN at run 4**
(`results/2026-12-08-p77-r382-mtpsurvey/`, 2026-12-08): the honest
four-run instrument convergence, every run preserved verbatim —
run 1 LEG_RC=1 (the composite-config placement: the mtp block lives
under `text_config` (`R382_CFG_TOP_MTP {}` vs the recorded TC block)
+ the `mtp.layers.<idx>` naming), run 2 the config-adapter HALF
(the architecture check refusal), run 3 `register_model()` + the
ParallelConfig `tp_size`→`tensor_parallel_size` field-rename miss,
run 4 GREEN zero FAILs (`R382_SURVEY_DONE 2026-12-08T05:08:34Z`).
ALL FOUR design questions answered from recorded values, a pure
read-only leg (NO GPU, NO serve, W14 untouched) on the UNCHANGED
p74i image + the staged FP8 checkpoint: **the recipe's field
PRESENT** (`index_share_for_mtp_iteration` at speculative.py:430,
live census True, the exact recipe command shape CONSTRUCTS at tp=2
— `R382_SPEC_BUILT_OK` + `R382_SPEC_INDEX_SHARE True`, the plain
fallback also builds); **the draft architecture = `['Qwen4ExpMTP']`
— EXACTLY this fork's own registered class** (`R382_DRAFT_MODEL_TYPE
qwen4_exp_mtp`, `R382_DRAFT_QUANT fp8`; the chain proven live:
checkpoint `qwen4_moe` → the fork's config adapter → `qwen4_exp` →
the wheel's mtp branch :832-850 → `qwen4_exp_mtp` +
`architectures ["Qwen4ExpMTP"]`, n_predict from
`mtp_num_hidden_layers`=1, share_mtp_indices, hc_mult from
`hc_count`); **the draft weights ALL PRESENT** (1565 mtp tensors =
the 1-layer draft, the family arithmetic closing exactly 1541 mlp
+ 9 self_attn + 4+4 HC + 7 mtp-level; the experts checkpoint
BLOCK-FP8 — 768 = 256 experts x 3 projections of F32 [4,16]/[16,4]
[128,128] scales — the non-expert draft modules BF16 via exactly
the 20 mtp `modules_to_not_convert` entries of the 809; no
shared_head tensors, lm_head BF16 [248320, 2048] + tie False); the
wheel's own mtp-resolution source banked (1966 lines, the
:635-639 draft-cache-hash factor — the graph/compile cache keys on
index_share). THE P7.7 SERVE-LEG DESIGN DERIVED: the recipe command
lawful as-is (zero fork edits), the draft loads through the in-tree
`Qwen4ExpMTP` with NO staging leg, the champion env posture
composes unchanged (the r370-established fp8 main-KV + the
r372-established fp8 idx + the PLE tier + `mamba_cache_mode:
'align'` — the donor mtp.py constraint), the W13 draft-quant axis
a MEASURED decision (acceptance the arbiter). Hygiene: the bank
born-CLEAN (zero host addresses — no serve logs, no redaction
owed), W14 health-200 with the qwen3.8-flashnext identity before
the leg and at close-out.
NEXT: the P7.7 MTP k=3 SERVE leg — the recipe command on the
champion env posture (boot + face + acceptance measured e2e), then
P7.7b LMCache.

**P7.7 r383 — THE FIRST INTEL-GPU qwen4 MTP BOOT GREEN at run 2**
(`results/2026-12-08-p77-r383-mtpk3-green/`, 2026-12-08): the honest
two-run record (run 1 RED preserved verbatim in `run1_red/`).
**The draft booted end-to-end through the fork's own
`Qwen4ExpMTP`** on the champion env posture — the recipe command
lawful as-is (`ARC_SPEC=3 ARC_SPEC_INDEX_SHARE=1` via the ONE
default-identical serve-script delta, md5 3039353f, the `${:-}`
set -u-safe form, the r372 bytes restorable at `.r372bak`), zero
fork edits, zero staging (the draft is IN the FP8 checkpoint): the
target resolved `Qwen4MoeForConditionalGeneration` + the draft
`Resolved architecture: Qwen4ExpMTP` (model.py:692) + the draft
max-len clamp (speculative.py:1651); the knob's boot proof the
api_utils non-default-args echo carrying the composed CLI JSON 4/4
fields (`index_share_for_mtp_iteration: True` — the repr is
hardcoded 3-field at :1952-1966); the EngineCore echo
`SpeculativeConfig(method='mtp', ..., num_spec_tokens=3)`.
**THE FIRST INTEL DRAFT ACCEPTANCE** (every window banked, both
runs): the generating windows mean acceptance length 2.45–2.67 at
k=3, first-position rate 0.818–0.884, second ~0.44–0.63, Avg Draft
acceptance 48.5–55.8% — a small-sample first measurement, the A/B
axis every later spec rung tunes (the W13 draft-quant arbiter; the
dense-lane reference class r22a pos1 0.882 + the r24 compile law).
**The pool A/B**: cell A (champion + MTP k=3 + index_share) 323,205
tokens — MEASURED IDENTICALLY in both runs (Available KV cache
memory 1.97 GiB) — vs cell B (the champion identity) **574,619
EXACTLY, the EIGHTH consecutive** (r372/r375/r376/r377-run1/r377a/
r380/r381/r383): the measured spec memory cost −251,414 tokens
(−43.7%; the draft weights + the speculator state + the draft's
full-attention KV layer share) — the capacity-vs-acceptance trade
the P7.7 tuning axis. The spec geometry: attention block 1152 + the
2.86% padding (vs 1088/1.49% at spec-off). The champion axes held
BOTH cells (fp8 main-KV + fp8 idx + the tier + quantoff + bf16 +
the qwen4 skin); cell B `speculative_config=None`, zero drafter
lines, zero SpecDecoding lines — THE DELTA'S DEFAULT-IDENTITY
PROVEN at the champion arithmetic. The temp-0 A/B diverged on 2 of
3 prompts (expected from the probabilistic draft sampling; P7.8
measures quality). **Run 1 RED's two defect classes, both fixed and
law'd**: the delta's `set -u` bug (a bare `$VAR` reference killed
every knob-unset boot — THE LAW: a proof harness must replicate the
target script's own shell posture; the v2 SETU proof + the FORM
preflight) and the instrument's wheel-form gates (the fork-draft
surface is the resolution line, not `Loading drafter model...`;
all four wheel-form lines banked expected-absent; the geometry and
the pool floor re-derived from the recorded bytes; the `grep -F`
preflight fix). Hygiene: zero oom/kernel-fault/traceback lines both
cells both runs; the EXIT-trap r262 W14 CLEAN restore rc=0 after
BOTH runs; born-redacted (the three serve-log `mq_connect_ip`
literals, `results/REDACTION-2026-12-08-p77-r383.md`).
NEXT: the deep analysis (the acceptance windows vs the dense-lane
record — the W13 draft-quant decision, acceptance the arbiter; the
spec+graph lane per the :635-639 draft-cache-hash factor), then
P7.7b LMCache interop.

**P7.7 r384 — the P7.7 deep analysis GREEN: THE W13 DRAFT-QUANT
DECISION CLOSED** (`results/2026-12-08-p77-r384-accept-analysis/`,
2026-12-08): a pure analysis leg — NO GPU, NO serve, NO containers,
W14 untouched (the r379/r382 survey class) — the acceptance-window
decomposition over the r383 BANKED bytes + the exact draft-weights
census from the staged checkpoint's own safetensors headers (the
HOST python3 per the r379 law; header-authoritative `data_offsets`;
the tool md5 c58ec986 + the output md5 7ae27d0a verified both sides
in SEPARATE ssh calls; the honest three-attempt record — v1/v2 RC=1
on the shared-surface name check, the wrapper path
`model.language_model.embed_tokens.weight` found by the direct header
probe, v3 GREEN, the refusal path proven twice, no partial banks).
**THE DETERMINISM FINDING**: both r383 runs (separate boots,
different serve-build bytes) produced IDENTICAL acceptance at every
position — 72 spec steps, [61, 34, 17] accepted at pos 1/2/3, 112 of
216 drafted — the window SPLITS differ (10-second metric boundaries),
the per-position totals do not; the probabilistic draft sampler
degenerates to deterministic under the temp-0 battery. THE CONSEQUENCE
(the standing instrument law): single-run A/Bs suffice for the spec
lane — no noise bands needed. **The decomposition**: marginal rates
0.8472/0.4722/0.2361 (conditionals 0.847/0.557/0.500), mean
acceptance length 2.5556, pos1 0.847 vs the dense-lane r22a 0.882 (the
same band, −3.5 points); the delivered arithmetic closes 112 accepted
+ 72 bonus + 8 non-spec = 192 = 3×64 EXACT; **k=3 CONFIRMED** (pos3's
marginal +0.236 tokens/step at zero marginal draft cost — one MTP
pass computes all k positions). **The memory decomposition closes
exactly**: per-token 6545 B spec-on vs 5643 B champion (the ±16 B
GiB-rounding band; the champion posture both sides — the
r370-established fp8 main-KV + the r372-established fp8 idx) — the
−251,414 spec cost = the FIXED 1.05 GiB/GPU (200k tokens at the
champion per-token) + the per-token +901 B growth (52k on the
remaining pool). The census: 1565 mtp tensors = dense-bf16 101.70 MiB
+ routed-expert block-fp8 0.75 GiB (inter 512: gate/up [512, 2048] +
down [2048, 512], the [128,128] scales [4,16]/[16,4]) + scales
0.19 MiB = 0.849 GiB total, the dense class 11.7% (the r379 fused
[256, 1024, 2048] view reconciled — the same inter-512 weights,
2×512-stacked); ZERO mtp.embed_tokens/lm_head tensors — the main
[248320, 2048] BF16 pair the draft's shared surface at load (the r382
census corroborated by the memory arithmetic). **THE W13 DECISION
CLOSED without a GPU leg**: the dense-class arm recovers at most 2.38%
of the measured spec pool cost (the TP2-split reading — the draft
config inherits parallel_config, mtp.py:163 replaces model_config
only; 4.76% at the replicated bound, the close holds at BOTH) against
the ~10%-class e2m1-K acceptance risk (the k-precision law) — the
qwen4 draft is EXPERT-DOMINATED; the dense-lane arm's ~55 MiB/rank
was qwen3.8's all-dense GDN geometry, which does not transfer. REOPEN
only on a deeper draft (mtp_num_hidden_layers > 1) or a ~10×
per-token KV-cost drop. The experts-arm (block-fp8→mxfp4: 0.18
GiB/GPU → 28,839 tokens = 11.5% of the spec cost) DEFERRED to the
P7.8 capacity evidence (the vehicle EXISTS in-tree — the fork's
mtp.py draft-quant plumbing; the repack path does NOT, the r378
composition law). TWO capture points named BEFORE the next legs (the
telemetry law): the fixed-residue split (1.05 GiB fixed vs draft
weights 0.425 GiB/GPU TP2-split, the 0.63 GiB residue unattributed —
the spec+graph leg) + the timed face (acceptance→wall-clock
UNMEASURED — the P7.7 tuning axis, the P7.8 battery member). Hygiene:
the bank born-CLEAN (a pure analysis bank — the host-address classes
cannot arise); W14 health-200 (the qwen3.8-flashnext identity)
re-verified at close-out.
NEXT: the spec+graph lane (the :635-639 draft-cache-hash factor + the
r24 compile law: compile kills acceptance — the fixed-residue capture
point), then P7.7b LMCache interop.

**P7.7 r385 — the spec+graph lane pre-leg survey GREEN: THE
P7.7 SPEC+GRAPH SERVE-LEG DESIGN DERIVED from recorded values**
(`results/2026-12-08-p77-r385-graphsurvey/`, 2026-12-08): a pure
read-only research leg — NO GPU, NO serve, W14 untouched (the
r382 survey class; docker-run cat/grep over the pinned p74i wheel,
zero python execution, the r379 law) — the honest four-run
instrument record (run A the main survey GREEN 11:18:04Z with
R385_FALLBACK_SITE_OK + R385_SUPPORTFLAG_READ_OK +
R385_W13B_SYMBOLS_OK; follow-up run 1 RED 11:27:56Z on its OWN
instrument — the `[ -gt 100 ]` threshold tripped on a SUCCESSFUL
71-line capture: the wheel's autoregressive/cudagraph_utils.py is a
THIN SUBCLASS whose parent `CudaGraphManager`
(v1/worker/gpu/cudagraph_utils.py, 1026 lines) holds the machinery;
every capture banked verbatim, the honest cascade preserved in
followup_run1_red.txt; run 2 GREEN 14:47:10Z with the parent captured
+ the run-1 gates re-run honest; the cg-support probe GREEN
14:48:45Z). **THE FUSED-PATH LAW** (speculator.py :101-126, the
1006-line capture): standard MTP (advance_draft_positions=True)
requires EVERY attn group's builder
`supports_draft_decode_metadata_update` — any missing → the
:120 fallback (the r383-banked warning) + per-step host metadata
rebuild (the W13a v2 finding's ~81% draft share); the fused loop
(:605-645) builds metadata ONCE then per-step
`attn_group.update_draft_decode_metadata(attn_metadata)` INSIDE one
captured FULL graph — the wheel's own reference pattern banked at
triton_attn.py:102 ("step-dependent fields reference persistent
input buffers directly"). **THE CELL-C LAW** (model_runner.py :1001/
:1009/:1045, the 2345-line capture): `capture_decoder =
self.cudagraph_manager.needs_capture()` — the target's mode NONE →
the capture block returns 0 early → `speculator.capture()` NEVER
RUNS: target graphs off = speculator graphs nonexistent; the
posture is all-or-nothing through `VLLM_XPU_ENABLE_XPU_GRAPH`.
**THE LOAD-BEARING cg-support ANSWER** (the b3 probe): the qwen4
composite min = `AttentionCGSupport.UNIFORM_BATCH` (the enum's own
spec-decode class — "decodes are 1 + num_speculative_tokens") —
QSAMetadataBuilder :602 declares it, TritonAttentionMetadataBuilder
declares ALWAYS + the update flag (:101-102), gdn_attn :84 +
mamba_attn :93 UNIFORM_BATCH; the r383 warning named exactly ONE
unsupported backend (QWEN4_EXP_EXP_QSA_STATE, the QSAMetadataBuilder
group) → **IEXP_W13B=1 empties the unsupported set → the fused path
engages**; `resolve_cudagraph_mode_and_sizes` (compilation.py
:1382-) does NOT downgrade FULL_DECODE_ONLY at UNIFORM_BATCH (the
r383 leg never exercised the resolution — the env flag off → mode
None → the :1397 early-return; the spec+graph cell resolves it
first, the recorded expectation: FULL_DECODE_ONLY SURVIVES). The XPU
"experimental ... single-GPU execution" line (:309) is a WARNING
ONLY, never a gate — the TP2 proof is the dense lane's banked r26
record (mode_in=FULL_DECODE_ONLY at TP2, 27 decode sizes captured,
pos1 0.9122 GREEN; the fused decode replay 9.99 ms for steps 1-3 in
ONE graph). The enum semantics:
`CUDAGraphMode.FULL_DECODE_ONLY = (FULL, NONE)` — decode FULL,
prefill NONE (the target prefill stays eager, the r364-lawful
posture); `use_breakable_cg` False on this posture. **The derived
design**: ZERO fork edits (the in-tree IEXP_W13B vehicle —
draft_quant.py `_install_fused_draft()` patches QSAMetadataBuilder:
the flag + the per-metadata relaunch closure + the armed banner; the
arm INDEPENDENT of the r384-closed W13 draft-quant, its own
`if _W13B:` branch); the r383-class serve-script delta (an env-gated
`--compilation-config '{"mode":"none","cudagraph_mode":
"FULL_DECODE_ONLY","cudagraph_capture_sizes":[...the r26 107-size
ladder...]}'` + `VLLM_XPU_ENABLE_XPU_GRAPH=1` — the r372 champion
build has NO --compilation-config; `mode` stays `none`, the r24/p32
compile law NOT reopened: capture-replay changes no kernels); the
cell posture = the champion env (the r370-established fp8 main-KV +
the r372-established fp8 idx) + the r383 spec flags (ARC_SPEC=3 +
ARC_SPEC_INDEX_SHARE=1) + IEXP_W13B=1 + the graph flag; cell B = the
r383 spec posture VERBATIM (the A/B axis isolates the graph cost +
the fused-vs-fallback draft cost). SEVEN capture points named
BEFORE the leg (the telemetry law): (1) the ArcXpuPlatform posture
line FULL_DECODE_ONLY + flag True (the resolution-survived proof);
(2) the W13b armed banner x2 TP ranks; (3) "Capturing model for
speculator..." + the two capture progress bars + the captured-sizes
census (the p33 probe class); (4) the :120 fallback warning ABSENT —
its absence IS the gate (its presence = the W13B arm failed = RED);
(5) the acceptance windows in the r383 band (mean 2.45-2.67, pos1
0.818-0.884; the r384 determinism law: single-run A/Bs suffice; a
drop = the wrong-logits family = RED); (6) THE r384-named
FIXED-RESIDUE SPLIT re-attributed against the NEW graph-pool
consumer (the 0.63 GiB unattributed residue vs the pools + 107 sizes
× target/speculator captures); (7) THE r384-named TIMED FACE
(acceptance→wall-clock, the P7.8 battery member — the fused graph's
step-wall A/B vs the r383 fallback posture). Hygiene: the bank
born-CLEAN (52 wheel-source captures + the four as-run tools, all
.err sides EMPTY, no serve logs — the host-address classes cannot
arise; leak_sweep clean at bank time tracked+untracked+staged); the
tarball md5s verified both sides in SEPARATE ssh calls (the final
3b831a72f008e1ba42b50074f55f4139, 52 files); W14 untouched
throughout, health-200 at close-out.
NEXT: the r386 spec+graph SERVE leg — the derived posture on the
UNCHANGED p74i image (the r383-class serve-script delta: backup +
md5 + bash -n + the default-identical proof), the boot + the seven
capture points, then P7.7b LMCache interop.

**P7.7 r386 — THE FIRST INTEL-GPU SPECULATOR CAPTURE GREEN: the
spec+graph SERVE leg landed the r385-derived posture end-to-end**
(`results/2026-12-08-p77-r386-specgraph/`, 2026-12-08): the W13b
fused draft loop replaying inside ONE captured FULL graph on the
UNCHANGED p74i image, the champion env posture + ARC_SPEC=3 +
ARC_SPEC_INDEX_SHARE=1 + IEXP_W13B=1 + ARC_GRAPH=1 — ZERO fork
edits (the serve delta = the r383 build + ONE default-identical
passthrough line, md5 c02fa7a2, the r383 bytes restorable at
`.r383bak`). The honest two-run record: run 1 refused at PREFLIGHT
with zero GPU spend (the qsa_cache UNIFORM_BATCH pin grepped a
literal `[` under BRE — a character class; the pin re-derived from
the r385 bank's recorded bytes, count 1 verified locally), run 2
the full two-cell leg, as-run verdict line RED GATE_FAIL=1 on
exactly ONE instrument gate — the cell-B args counter tested
`ARGSB` but incremented a third name (cell A's identical gate
passed 4/4 live); the substance re-derived GREEN on the banked
bytes (the serveB.log args line carries all four spec-field forms,
4/4), the repaired instrument (`BARGS_N`) proven executably both
directions, both forms banked. THE SEVEN CAPTURE POINTS, every
value from recorded bytes: (1) the posture line
`cudagraph_mode=FULL_DECODE_ONLY` with the full r26 107-size
ladder x4 — THE RESOLUTION-SURVIVED PROOF (the composite min
UNIFORM_BATCH did not downgrade it; cell B reproduces the r383
NONE forms); (2) the `W13b fused draft decode armed` banner x2 TP
ranks, install-failures 0, relaunch-refusals 0 (cell B: zero
banners + zero IEXP_W13B environ lines — the default-identity at
the process level); (3) the capture census from THIS run's bytes:
`Capturing model for speculator...` x2 ranks (THE CELL-C LAW
SATISFIED — the first-ever speculator graphs on an Intel GPU), the
speculator PREFILL manager 54 sizes + DECODE manager 27 sizes,
both x2 under `graph_exec_doublebuffer` (the P6.35 D1 shared-pool
machinery composing with the speculator), the gdn fastpath
exercised under capture (n=768 p50=0.51ms x2 ranks); (4) the
:120 fallback ABSENT on cell A (the fused-path gate — the
unsupported set EMPTIED) while cell B reproduces the r383
fallback x1: the A/B isolation perfect (A banner=2/fallback=0,
B banner=0/fallback=1); (5) the acceptance windows IN the r383
band both cells (A mean 2.70/2.32 pos1 0.864/0.821; B 2.69/2.42
0.861/0.833 — the r384 determinism law makes the fused path's
in-band acceptance the W13b closure's correctness proof); (6)
THE FIXED-RESIDUE SPLIT: cell A pool = cell B pool = 323,205
tokens EXACTLY (the r383 spec record identical under the full
graph posture) — **ab_pool_delta = 0**: the graph pools + the
107-size captures + the speculator graphs cost ZERO KV-cache
tokens, the r384 0.63 GiB unattributed residue now attributed to
the graph-pool headroom; (7) the timed face BANKED never gated
(battery-window throughputs A 11.8/6.4 vs B 9.8/8.4 tok/s,
probe-scale — the acceptance→wall-clock axis stays P7.8's
deliverable). THE STRONGEST CORRECTNESS SIGNAL: BYTE-IDENTICAL
generations on all 3 prompts across the fused captured path and
the eager fallback (Paris 262 / Fibonacci 225 / noble-gases 287
tokens, LP_NAN 0, 3x PROMPT_OK both cells). The champion axes all
held under graphs: the r370-established fp8 main-KV + the
r372-established fp8 idx + the PLE 15 GiB tier + the spec geometry
1152/2.86% + ZERO Quantized lines + `CompilationMode.NONE` (the
r24/p32 compile law intact) + the process-environ census
(IEXP_W13B=1 + VLLM_XPU_ENABLE_XPU_GRAPH=1 across the serve
processes). Hygiene: zero oom/kernel-faults/tracebacks; the
EXIT-trap W14 CLEAN restore rc=0 (HEALTH_OK 16:01:22Z + GEN_OK,
the qwen3.8-flashnext identity); the bank born-redacted (the two
`mq_connect_ip` rig literals + the seven uvicorn access-log
client lines → `<rig-addr>`/`<client-addr>` tokens, byte-exact
binary-mode, counts 2/7 verified, residue zero —
`results/REDACTION-2026-12-08-p77-r386.md`); the tarball md5
verified both sides in SEPARATE ssh calls; 41 bank members +
SHA256SUMS over the redacted bytes + VERDICT + instruments; the
four as-run tools banked byte-exact (the as-run runner 967c0069 +
the repaired instrument 1756823f + the serve delta 21eed98d + the
redaction pass 36bf2b6f).
NEXT: P7.7b — the LMCache interop lane on the spec+graph posture,
then the multimodal + compile-lane rungs, then P7.8 (the faces
battery — the first cert-class wall-clock numbers on THIS graph
posture, the timed face the r384/r386 capture points banked), then
P7.9 cert (the WIDENED all-models precondition), then P7.10 the
docs-currency final phase (the LAST phase).

**P7.7 r387 — the P7.7b LMCache interop pre-leg survey GREEN — THE
SERVE-LEG DESIGN DERIVED from recorded values**
(`results/2026-12-08-p77-r387-lmcsurvey/`, 2026-12-08): the r382/r385
read-only research class (NO GPU, NO serve, W14 untouched; docker-run
cat/grep over the pinned p74i wheel + the staged checkpoint, zero
python execution, the r379 law) — the honest three-leg record (run 1
RED GATE_FAIL=2 on the hardcoded kv_cache_utils path — the 0.30 wheel
holds the module at `vllm/v1/core/`, the repair locate-by-content the
r385 T0 pattern, `run1_red/` preserved verbatim; run 2 GREEN
R387_LMCSURVEY_DONE 16:33:26Z; the r387b follow-up GREEN
R387B_FOLLOWUP_DONE 16:35:00Z with its own two instrument defects
recorded — the run-2 `.pyc` capture, the Q9 wrong-module read — plus
the three closing captures that finished the chain). THE FINDINGS,
every value from banked bytes: the installed surface (lmcache
`0.5.6+arc1`, ALL SEVEN kit md5s byte-identical to the fork tree — the
kit unchanged since r253 PROVEN on the image the serve leg boots);
the spec classes (the qwen4 QSA attention publishes FullAttentionSpec,
`amd/qsa.py:319` — covered by the kit's attn-name walk; the idx cache
publishes MLAAttentionSpec, `qsa_cache.py:867` — INVISIBLE to the
kit's Mamba/Full/Sliding classification, never in the uniform-row
census; ONE attn row width, the r383-banked warmup head=256
page=1152 — the gemma4 two-head-SIZE refusal does not apply); the
factory HMA gate (`factory.py:55-56`, the fork connector's
dense-lane-certified support); the register input
(`gpu_model_runner.py:7474`, the dense record "17 attn tensors
(engine expects 17 layers)"); the layer census (10 full_attention +
30 linear_attention on the 40-layer target, head_dim 256); and THE
LOAD-BEARING ANSWER — the max->pad->inject chain: `interface.py`
:868-875 takes ONE max `mamba_page_size` over BOTH spec classes
("Qwen4Exp has multiple Mamba state layouts with different sizes"),
align mode sets `mamba_block_size = block_size`, the padding sets
`mamba_page_size_padded = attn_page_size` (the r383-banked 2.86% line
fires ONCE for the whole mamba side), and `abstract.py` :69-70 —
EVERY mamba layer's own `get_kv_cache_spec` injects the padded
scalar into its MambaSpec, so GDN and PLE both publish page_size_bytes
= the padded 1152 and the same block_size: IDENTICAL geometry at the
kit's walk — the kit's "Mamba groups with differing page geometry"
merge raise CANNOT fire on qwen4; the two-layout problem is solved
natively by the wheel, and the kit's merge was built for exactly this
shape ("split the recurrent layers across several groups with
identical specs — merge them into one logical mamba engine"). THE
DERIVED DESIGN (zero fork edits): cell A the champion env posture
(the r370-established fp8 main-KV + the r372-established fp8 idx) +
the r383 spec flags + IEXP_W13B=1 + the r386 graph posture + ARC_LMC=1
(the serve script's model-agnostic LMC block, the certified 10-var
LMCACHE_* chain + the kv-transfer-config JSON with mamba_pool_ratio
2), cell B the r386 cell-A posture VERBATIM (LMC-off) — the A/B
isolation; the expected register census: 10 attn tensors + 30 mamba
tensors -> ONE merged mamba engine + 0 idx-cache tensors visible + 0
draft tensors (the `:2206` warning, r383-banked); EIGHT capture
points named BEFORE the leg (the kit register lines, the mamba merge
construction + chunk-size forcing, the P628 uniform-row gate absent,
the pool delta vs the r386 323,205, the acceptance windows in the
r383 band both cells, the W13b banner + capture census holding under
LMC, the LMC warm re-hit byte-identity — the N2/N4-class law, the
hygiene + process-environ census ARC_LMC=1). Hygiene: the bank
born-CLEAN (a pure read-only bank — no serve logs, no engine lines,
the host-address classes cannot arise, no redaction pass owed; 87
SUMS members all OK), the tarball md5 `ee1b49e3...` verified both
sides in SEPARATE ssh calls, the two as-run tools banked byte-exact
(`0a3aec10` the repaired survey + `b60a6919` the follow-up), W14
untouched throughout (health-200, the qwen3.8-flashnext identity,
re-verified at close-out).
NEXT: the P7.7b LMCache serve leg — cell A the derived posture with
ARC_LMC=1 on the UNCHANGED p74i image (the FIRST-EVER qwen4 LMCache
boot), cell B the r386 posture verbatim, the eight capture points;
then the multimodal + compile-lane rungs, then P7.8 (the faces
battery), P7.9 cert (the WIDENED all-models precondition), P7.10 the
docs-currency final phase (the LAST phase).

**P7.7 r388 — the P7.7b LMCache serve leg run 1 HONEST RED (GATE_FAIL
16 true + 1 false) — THE FIRST-EVER qwen4 LMCache boot attempted, and
THE DISCOVERY: the kit's group-classification walk is wrapper-blind**
(`results/2026-12-08-p77-r388-lmc-red/`, 2026-12-08): the honest
record held (no gate fudged) — cell A (the champion env (the
r370-established fp8 main-KV + the r372-established fp8 idx) + the
r383 spec flags + IEXP_W13B=1 + the r386 graph posture + ARC_LMC=1,
ZERO serve delta — the knob is the base script's own) composed every
posture line, the connector BUILT and INITIALIZED (the `LMCache
initialized for role` banner x2, `engine_id='arc-p40'`,
`kv_buffer_size=1e9` on xpu, the `mamba_pool_ratio 2` consumed), the
pool line **316,888 tokens printed BEFORE the walk death** — **THE LMC
MEMORY COST MEASURED: −6,317 tokens vs the LMC-off control** — then
BOTH TP workers died ~3 min in at the fork kit's own fail-loud p628
gate: `ValueError: arc p628: ... uniform per-layer KV row width ...
got [128, 140, 512, 196608, 573440]` (`lmcint/vllm_v1_adapter.py:1869`).
Cell B GREEN end-to-end (the LMC-off control): pool 323,205 EXACTLY
the r386 record; acceptance [mean 2.56, accepted 112/216, pos1 0.8470]
— the r384 determinism record on a THIRD separate boot; banner x2,
fallback 0, speculator capture x2; the 4-pid environ census with ZERO
LMCACHE_* lines (the knob-off proof at the process level). THE
DISCOVERY, every link a banked byte or a wheel-source read (`wheel_*.txt`):
the 0.30 group assembly wraps each group's spec in
`UniformTypeKVCacheSpecs` (a frozen dataclass holding the per-layer
`kv_cache_specs` dict, `kv_cache_utils.py:1233/:1243`); the wheel's own
iteration goes through `iter_layer_specs()`
(`kv_cache_interface.py:1278`, "so callers do not have to special-case
the wrapper" — `has_mamba_layers` :1513 uses it, True on qwen4); the
kit's hybrid walk (`vllm_v1_adapter.py:1343-1364`) does RAW
`isinstance(group.kv_cache_spec, ...)` on the WRAPPER — matched
NOTHING (`attn_names=[]`, `_mamba_group_idx=None`) → NO hybrid-mode
line, NO chunk forcing, NO merged mamba engine, the metadata fell
back to the DENSE form (`kv_shape=(41, 2, 1024, 1, 256)`, 41 = 40
target + 1 MTP; `kv_layer_groups_manager=None`), and the p628
census's own fallback (`:1855-1859`) walked EVERY raw tensor → the
five-width set [128, 140, 512, 196608, 573440] (the mamba-state
axes) → the raise. The dense lane never hit this — its groups carry
PLAIN spec objects; the wrapper is the 0.30 hybrid-manager form the
qwen4 lane exercises first. The r387-survey corrections recorded
honestly: HELD the max->pad->inject chain (zero geometry raises,
GEOMETRY_OK — the load-bearing answer was right); BROKE the derived
register census — not a wrong census, an UNREACHABLE one (the survey
verified the spec classes, never the group-spec wrapper); the p628
gate behaved exactly as designed (fail-loud at boot, never at request
time — its message text describes the gemma4 case it was written
for; the qwen4 firing is the fallback census over unclassified
tensors, the 10 main attn rows ARE uniform). The instrument defects,
all honest-record + re-leg repairs: the KVTC gate grepped the dict
form while the args echo carries the OBJECT form
(`KVTransferConfig(kv_connector='LMCacheConnectorV1', ...)` — the
flag DID reach the CLI); the cell-A environ census ran after the
engine died (an artifact — cell B's 4-pid census the reference); and
R388_B_LMC_ABSENT was a FALSE FAIL (the KVTIB test line missing its
closing `]` before the continuation — `[` errored exit 2, the `||`
branch fired; substance GREEN on the banked bytes: 0
LMCacheConnectorV1 lines = the knob-off proof held; true count 16,
verdict class unchanged). THE DERIVED FIX (r389, fork-owned kit
code): walk the per-layer `(name, spec)` pairs —
`iter_layer_specs()`-equivalent (a `UniformTypeKVCacheSpecs` group
iterates `kv_cache_specs.items()`; plain-spec groups keep the current
behavior, the dense lane's certified path byte-preserved), classify
per layer, the group bookkeeping per group as today. THE OPEN
QUESTION named before the re-leg (r388b, the telemetry law): the QSA
idx cache is a COMPRESSED STATE cache (`compress_ratio =
tokens_per_state`, states written only during the attention forward)
— externally-hit tokens are never re-processed, so idx states cannot
be re-derived: if the store covers only main attn + mamba, a warm
re-hit may retrieve main-KV+mamba while the idx blocks hold garbage →
corrupted outputs; the r388b survey (read-only, the r382/r385/r387
class) settles whether idx must join the store/retrieve set BEFORE
the re-leg (the warm-rehit byte-identity gate the empirical catch).
Hygiene: zero oom/kernel-fault lines; the EXIT-trap r262 W14 CLEAN
restore rc=0 (HEALTH_OK + GEN_OK, the qwen3.8-flashnext identity);
the bank born-redacted (the two `mq_connect_ip` rig literals →
`<rig-addr>`, byte-exact binary-mode, 2/2, residue zero —
`results/REDACTION-2026-12-08-p77-r388.md`); the tarball md5
verified both sides in SEPARATE ssh calls; the as-run runner banked
byte-exact (md5 40a94f9f...).
NEXT: the r388b idx-cache survey (read-only — the wheel's QSA
attention forward + the scheduler's external-hit block allocation
across cache groups), then the r389 classification repair + the idx
decision, then the re-leg on the repaired kit (a new image build
carries the kit fix — the improvement-convergence law; the
UNCHANGED-p74i pin is r388's record); then the multimodal +
compile-lane rungs, then P7.8 (the faces battery), P7.9 cert (the
WIDENED all-models precondition), P7.10 the docs-currency final
phase (the LAST phase).

**P7.7 r388b — the P7.7b idx-cache root-issue survey GREEN — THE
ANSWER: the compressed idx cache MUST join the store/retrieve set**
(`results/2026-12-08-p77-r388b-idxsurvey/`, 2026-12-08): the read-only
research leg answering the r388 VERDICT's open question (NO GPU, NO
serve, W14 untouched; docker-run cat/grep over the pinned p74i wheel,
zero python execution, the r379 law; the honest two-run record —
run 1 RED GATE_FAIL=2, both INSTRUMENT-location defects, preserved
verbatim in `run1_red/` 55 files; run 2 GREEN GATE_FAIL=0). THE
MECHANISM CHAIN, every link a banked byte: the two idx caches (the
ring → `CircularBufferSpec`, capacity 8 tokens/block on qwen4, width
140; the compressed search index → `MLAAttentionSpec`
`tokens_per_state=4`, width 128 — the r388 five-width set decodes
fully); `KVCacheSpec.prefix_cacheable` defaults True — the compressed
rows ARE native prefix-hash participants (only the ring/KpoolTail/
HiSparse override False; `UniformTypeKVCacheSpecs` delegates
per-layer) — a native hit hands the SAME block ids back: attn +
compressed + mamba restored intact; UPSTREAM-INHERITANCE PROVEN —
the upstream lmcache adapter carries the IDENTICAL wrapper-blind
walk and the identical attn+mamba-only store set (the fork kit is
upstream-faithful on both defects; the wheel itself documents the
class and ships the fix pattern: `is_full_attention_spec()` "a bare
isinstance check misses groups that carry the wrapper",
`iter_layer_specs()`); **THE DENSE-LANE VACUITY DISCOVERED** — ZERO
actual LMC retrievals have EVER fired on ANY lane: every recorded
"retrieval" line is a config-dump substring collision (cert32 lmc
`retrieve_before=4 retrieve_after=4`, all 4 config dumps; r30
identical), and the wheel's preemption law (scheduler :931-972 —
local hit computed first; remote ≤ local → `num_external_computed_
tokens = 0`, "loads nothing external") makes same-process re-hits
structurally unable to fire a load; the store path is real
(store_lines=168) and the recorded byte-identities prove the NATIVE
path — the LMC LOAD path is untested on EVERY lane; WHEN A LOAD
FIRES (external > local): the external region's GPU blocks are
freshly allocated for EVERY group, the kit fills attn+mamba only,
and the scheduler EXEMPTS the async-load range from the pool zeroing
(:1229-1238, positional across all groups) — the region's idx rows
hold ARBITRARY FREED-BLOCK RESIDUE, UNZEROED: residue scores real
positive values, can WIN topk slots, the QSA attention gathers VALID
main-KV rows at WRONGLY-SELECTED positions → silent quality
corruption — never NaN, never a crash, the exact class the NaN
gates cannot catch; the ring is safe by construction (prefix_cacheable
False + the alignment law forces hit boundaries onto compress_ratio
boundaries — the boundary group starts fresh). THE DERIVED FIX: r389
the per-layer `(name, spec)` walk (the wheel-shipped pattern,
plain-spec groups byte-preserved; the compressed MLAAttentionSpec
classified as a THIRD class — it must NOT join `_attn_layer_names` or
the p628 gate fires again on the 128-width rows) + r390 the
store/retrieve-set extension (the compressed caches as the third
cache class, chunk→row = tokens/4, 1600-token chunk = 400 rows) +
the kit's fail-loud INFO load-event line (lmcache 0.5.6 has NO
INFO-level retrieval event) + the four located defects recorded (the
r249 `gcount 'etriev'` pattern-collision gate — the re-leg gates
replace it with the load-event form; the r388 KVTC/KVTIB gate
forms). THE RE-LEG CHURN-CELL GATE (the non-vacuous LMC-only gate —
the end-to-end telemetry law): pass 1 store, CHURN until the
probe's blocks evict from the native GPU prefix cache (the LMC CPU
store survives), pass 2 — local hit 0, external full, the load
FIRES: the store events, the load-event line, the eviction proof,
the LMC-served byte-identity vs the native-path record, the
acceptance windows in the r383 band, hygiene + environ census — the
champion env posture unchanged. Hygiene: the bank born-CLEAN (a
pure read-only bank, no host-address classes arise, no redaction
pass owed; 81 SUMS members all OK), both as-run tools banked
byte-exact (md5 `dcfe7385`/`944e772a`), the two tarballs md5-verified
both sides in SEPARATE ssh calls, W14 untouched throughout.
NEXT: the r389 classification repair + the r390 store-set extension
(the fork kit, both against the banked wheel bytes), then the re-leg
on a NEW image build (the improvement-convergence law) with the
churn-cell gate, then the multimodal + compile-lane rungs, then
P7.8 (the faces battery), P7.9 cert (the WIDENED all-models
precondition), P7.10 the docs-currency final phase (the LAST
phase).

**P7.7 r389+r390 — the P7.7b KIT REPAIR WRITTEN — both r388b-located
defects FIXED in the fork kit**
(`results/2026-12-08-p77-r389-r390-kitrepair/`, 2026-12-08): the
code-repair increment — the fork kit
`vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py` **+619/−2** (the
full 729-line diff banked), NO
GPU, NO serve, W14 untouched (no rig contact), every design input a
banked byte (the r388b/r387 survey banks), both defects discharged
per the owner's locate-and-fix directive. **THE R389 REPAIR (the
wrapper-blind walk healed)**: the `UniformTypeKVCacheSpecs` branch
comes FIRST and iterates `kv_cache_specs.items()` — the wheel's own
`iter_layer_specs()` convention — with per-layer classification:
`MambaSpec` → the existing geometry-merge bookkeeping (GDN+PLE
identical padded geometry), **`MLAAttentionSpec` with
`tokens_per_state>1` → the idx THIRD class, classified BEFORE the
Full/Sliding branch** (`MLAAttentionSpec` SUBCLASSES
`FullAttentionSpec` — the wrong order refires the p628 uniform-row
gate on the 128-width rows, the exact r388 failure via the corrected
walk), Full/Sliding → attn + turboquant capture, anything else (the
`CircularBufferSpec` ring — prefix_cacheable False) → skip;
cross-layer idx-geometry uniformity enforced at classification; the
plain-spec chains kept VERBATIM below the wrapper branch (the dense
lane's certified ARC_LMC=0 path byte-preserved). **THE R390 REPAIR
(the third cache class joins the store/retrieve set)**:
`QSAIdxPageConnector` — block-granular (one engine chunk == one
attention block, the align law asserted), block ids derived from the
attn slot mapping `slots//block_size` (the index-share law: ONE
block-id space, the QSA pages packed beside the main KV pages), a
`unique_consecutive` straddle check fail-loud, the registered-tensor
shape law `[blocks, 1, states, width]` enforced at boot;
`_init_qsa_idx_engine` — the mamba-pattern dedicated engine
(`{ENGINE_NAME}-qsa_idx`, CPU-only, sync flavor, the pool sized down
by the FLOORED attn/idx chunk-byte ratio so the idx horizon ≥ the
attn horizon — the attn engine the lookup authority; the
`qsa_idx_pool_ratio` override knob); the register three laws (the
structural states/width match, the dtype-true row-bytes override —
the v136b law, under the fp8-idx posture the spec's bf16 row bytes
lie, re-pointed before `post_init`; the index-share block-count law)
+ the register-tail VACUITY guard (engine built but tensors unwired =
boot raise — the exact silent-no-op class r388b located); the store
set on BOTH paths — the lag path (the certified chain: kv_both +
LMC_STORE_LAG default 1) captures the `"i"` tuple in lockstep with
`"a"` and the flush replays **mamba → idx → attn** with the
failure-propagation consistency laws (an idx failure drops the
request's attn store — no attn row ever banked without its idx row);
the immediate path stores idx FIRST (a failure stays at store time —
a clean miss, never a request-time load death); the retrieve set
rides the same tokens/mask/slots under the lock guard with the
equality check (idx ≠ attn retrieved → RuntimeError — the
lockstep-store invariant); **THE LOAD-EVENT INSTRUMENT**
`LMCache load event: req=%s attn=%d idx=%d tokens` — fires only when
rows actually landed, the non-vacuity proof (lmcache 0.5.6 logs
STORE events but has NO INFO-level retrieval event; the r388b
dense-lane vacuity showed the 'etriev' pattern-collision gate cannot
see a never-fired load). **THE LAG-PATH LAW — the self-caught design
error honestly recorded**: the first draft raised a guard on the
`_lag` path as "out of scope", but `_lag` gates on
`kv_role == "kv_both"` — the DEFAULT role — so the lag path IS the
certified chain and the guard would have killed every qwen4 boot;
caught in the pre-ship diff review, rewired to the lockstep design.
**THE PRESERVATION PROOF**: plain groups take the old chains
verbatim; `_idx_layer_names == []` on dense → no idx engine, every
new site gates on the engine existing; the only dense-visible delta =
two import names inside the never-entered `has_mamba_layers` block +
the additive load-event line (the instrument the dense lane itself
lacked). GATES: py_compile OK; ruff = the HEAD baseline finding set
+ exactly 2 new F821s (the `"MemoryObj"` quoted-annotation forward
refs in the new connector, pattern-identical to the mamba
connector's own idiom :1012/:1027); the structure probe GREEN (the
connector's 8 methods, the walk isinstance line-order
Uniform→Mamba→MLA→Full/Sliding→plain chains, all nine r390
instruments+guards on disk count=1). NEXT: the NEW image build
carrying the repaired kit, then the re-leg with the churn-cell gate
(pass 1 store → CHURN until native-GPU-prefix eviction → pass 2
local hit 0, external full, THE LOAD FIRES — the load-event line =
the FIRST actual LMC retrieval on any lane) + the repaired
KVTC/KVTIB gate forms + the acceptance windows in the r383 band
(the r384 determinism law) — the champion env posture unchanged
(the r370-established fp8 main-KV + the r372-established fp8 idx +
the PLE 15 GiB tier + mamba align + the r386 graph posture); then
the multimodal + compile-lane rungs, then P7.8 (the faces battery),
P7.9 cert (the WIDENED all-models precondition), P7.10 the
docs-currency final phase (the LAST phase).

**P7.7 r391+r392+r393 — the P7.7b re-leg: the repaired kit's FIRST
RUNTIME EXECUTION — the r389 walk repair LIVE-PROVEN, the r390
pool-sizing defect LOCATED at the boot death (the honest RED), the
r393 itemsize fix written + probe-proven**
(`results/2026-12-08-p77-r392-lmc-releg/` +
`results/2026-12-08-p77-r393-itemsize-fix/`, 2026-12-08): the p74j
image built r391 (p74i 62e9c60c + the 1-file kit overlay of 12c3fd7c,
kit md5 f080d912, build GREEN on attempt 4 after three honest
build-assert failures each located + fixed + proven before the next
attempt), then the r392 A/B re-leg on it. **Cell A honest RED** —
but the leg's real deliverables stand: the r389 walk repair
LIVE-PROVEN (the idx census `compressed idx layers: 11 (third cache
class; ... dtype=torch.float8_e4m3fn)`, the chunk clamp `1024 -> 1152`,
the hybrid mode `attn layers=11 mamba layers=31`, the merged mamba
engine `CPU pool scaled 16 GB -> 8 GB` — all x2 TP ranks, the lines
that NEVER fired in r388; the r388 dense-fallback form GONE, p628
never fired); the census correction (11/31/11, not 10/30/10 — the
MTP draft's own QSA indexer is the 11th compressed cache; the draft
attn + the PLE short_conv ride the classes; the r387 expectations
were wrong, honestly recorded); the located defect at the r390
sizing site's FIRST execution: `torch.uint8 carries no
element_size` — **torch.dtype objects carry NO `element_size` on
torch 2.13.0+xpu**; the guard tripped on the fp8-KV storage dtype
under the r370-established champion fp8 main-KV posture. **Cell B the
LMC-off control GREEN end-to-end** — the image + posture + spec+graph
lane proven (pool 323,205 EXACTLY the r386 record, the battery
byte-count-identical 262/225/287 — the r384 determinism law, W13b
banner x2, zero fallback, all LMC-absence proofs zero; cell A's death
is LMC-specific). **The runner tail death honest-recorded**
(`STORES1: unbound variable` at line 1348 — the A/B block under
`set -u` when cell A dies before the churn cell; the verdict
re-derived from banked markers, RED GATE_FAIL=18 all the cell A
cascade, the r386 BARGS precedent; the EXIT trap W14 restore GREEN
rc=0). **The r393 fix (+12/−4)**: the dtype `itemsize` int attribute
probe-proven on the image BEFORE shipping (uint8=1, bf16=2,
fp8_e4m3fn=1 — NOT callable), the fail-loud guard kept re-pointed,
the :1941 latent twin fixed in the same edit (:1186/:2437 are TENSOR
calls, untouched); the defect survived the whole r389/r390 gate set
because that increment was NO-GPU — py_compile/ruff/AST/form checks
pass code assuming a modern-torch API; the first EXECUTION on the
real wheel is what kills it (the law in memory: dtype-byte math uses
`.itemsize`; probe new torch-API assumptions on the image BEFORE a
build+boot cycle). NEXT: the p74k image build carrying the fixed kit
(kit md5 886a2f89), then the r394 re-leg — the r392 runner with the
pins updated + the four re-derived census forms (11/31/11) + the
STORES1 guard — the churn-cell gate (pass 1 store → CHURN until
native-GPU-prefix eviction → pass 2 local hit 0, external full,
THE LOAD FIRES — the first actual LMC retrieval on any lane) + the
acceptance windows in the r383 band (the r384 determinism law) on
the champion env posture unchanged (the r370-established fp8
main-KV + the r372-established fp8 idx + the PLE 15 GiB tier + mamba
align + the r386 graph posture); then the multimodal + compile-lane
rungs, P7.8 (the faces battery), P7.9 cert (the WIDENED all-models
precondition), P7.10 the docs-currency final phase (the LAST phase).

**P7.7 r395 — the P7.7c all-models LMC master survey GREEN: the
consolidated issue ledger + the gemma fix design derived (the owner
major directive 2026-12-08 answered)** (`results/2026-12-08-p77-r395-
lmc-master-survey/`, 2026-12-08): the read-only research class (the
r379 law — NO GPU, NO serve, W14 untouched, docker-run cat/grep only,
ZERO python execution; the upstream LMCache repo CLONED for end-to-end
inspection at `C:\Projects\lmcache-upstream` — READ-ONLY per the
fork-model law, never a donor remote, extraction with provenance
only). **THE CONSOLIDATED LEDGER**: four root issues FIXED + proven
(r388→r389 the wrapper-blind walk — externally validated by
upstream's own wrapper-unwrap-first convention; r388b→r390 the
compressed idx store-set — externally validated by upstream serving
the same `compress_ratio`/`tq_slot_size` compressed class AND by
upstream HEAD cf5f3930 now REGISTERING QSA indexer buffers (#7227);
r392→r393 the dtype itemsize — externally validated by upstream
8452df01 carrying the engine KV dtype in request tags; r43 the
interleaved-pool transfer order); four OWED with derived paths (the
load-path vacuity — the churn-cell gate, external template upstream's
`hma-lm-eval.sh` with upstream's own recorded false-pass trap "a run
without external hits proves nothing"; the MIXED local+external
prefix corruption class — NEW r394 capture point from upstream #4247's
ext>0 saga: GDN hybrids corrupt when a nonzero local APC prefix is
extended by a deeper external tail, the deterministic matrix
0/46k-ext stable vs 36,864-local+9,216-ext corrupted, MTP multi-step
the sharpest probe (upstream #4984: 0/10 identical) and the qwen4
lane IS MTP-enabled; the mixed-geometry chunk-shrink bug — upstream's
own gemma halving "stored 440 KiB/token where the geometry says 880,
retrieved KV decoded to garbage", the fix the LCM chunk law +
divisibility asserts; the gemma two-head-size refusal — THE
HEADLINE, see below); two context items (upstream #4247's MP chain
is NOT our architecture but its lessons transfer; the fork kit is
now SOLELY fork-owned — upstream v0.5.6 is the LAST in-process tag,
isolated 032e23da 2026-10-21, deleted 5b9db86f 2026-11-06, so the
upstream templates live in the MP path and are ported fork-native).
**THE GEMMA ROOT ISSUE located three layers deep** (the wheel census
run 2 GREEN, run 1 honest RED — the image ENTRYPOINT trap, the
transient-probe law: `--entrypoint /bin/bash` required): (1) the
kit's single-geometry assumption is upstream-inherited (the 0.5.6
V1 adapter's own `model_config.get_num_kv_heads()/get_head_size()`
design) while gemma-4-31b publishes per-layer specs — 50 sliding at
head_dim 256 + 10 full at global_head_dim 512 (config.json +
gemma4.py :591) — and the 0.30 wheel ALREADY solves the pool side
natively (`_align_heterogeneous_kv_block_size`, interface.py :654:
bump per-group block sizes until page sizes equalize + record
`page_size_padded`; the runner carries per-group `block_sizes`
lists); (2) the p628 gate's uniform-row scope is one group too wide
(within a group the width IS uniform by construction); (3) the
r108w wedge beneath (a wrong-geometry store misaddresses the pool →
the stock-lmcache python fallback's blocking cross-device copy under
`_lmc_store_lock` → watchdog — a WEDGE, not an error, which is why
the gate exists and stays, scoped per group). **THE FIX DESIGN
(r396, fork kit, NO-GPU)**: per-identity attention groups — the
upstream object-group blueprint (`LayerGroupIdentity` = kv_size,
num_heads, head_size, block_size, dtype; `group_layers_by_identity`;
object buckets by (recurrent, sw_size_chunks); the chunk
divisibility laws) ported fork-native into the in-process kit: the
r389 walk buckets attention layers by (num_kv_heads, head_size,
block_size, dtype) per layer spec → ONE LMCache engine per identity
(`{ENGINE_NAME}-attn{g}`, the mamba-merge + qsa_idx precedents) with
its own kv_shape/register/store/retrieve → the failure-propagation
laws generalized per group → the chunk LCM law fail-loud at boot →
the p628 gate repurposed INTRA-group (dense = exactly one identity =
the certified path byte-preserved) → the sliding-window rows stored
as-is with the wheel's own window eviction (upstream's XPU CI
precedent `hma_swa_correctness`). Upstream EXTERNAL VALIDATION that
the target is solved there: gemma-4-31B-it is upstream's validated
HMA correctness model ("full layers have a larger head_dim, so vLLM
gives the KV cache groups different block sizes"), validated with
MTP via separate assistant checkpoints; the validated-models table
includes Qwen3.8-Flash-Next (the rig incumbent's own class). NEXT:
r396 the gemma fix (NO-GPU kit increment), then the p74k CONVERGED
build (r393 + r396 — the improvement-convergence law), then the r394
re-leg (churn-cell + the NEW mixed-source arm + the LCM assertion +
the census forms 11/31/11 + the STORES1 guard) on the champion env
posture unchanged (the r370-established fp8 main-KV + the
r372-established fp8 idx + the PLE 15 GiB tier + mamba align + the
r386 graph posture), then the dense qwen3.8 churn-cell load proof,
then the NEW gemma LMC leg (first-ever ARC_LMC=1 boot + the
churn-cell gate under the gemma skin law), then the multimodal +
compile-lane rungs, P7.8/P7.9 (the WIDENED cert precondition now +
the gemma LMC lane once green)/P7.10 (the LAST phase).

**P7.7 r396 — the P7.7c gemma two-head-size fix WRITTEN: the
arc p628 whole-pool two-head-size boot refusal RETIRED per the
owner all-models LMC directive — ONE LMCache engine per ATTENTION
GROUP in the fork kit** (`results/2026-12-09-p77-r396-gemma-
twohead-fix/`, 2026-12-09): the NO-GPU code-repair increment (the
r389/r390/r393 class — NO rig contact, W14 untouched, runtime
proof owed at the legs), ONE file (`vllm_gaudi/xpu/patches/lmcint/
vllm_v1_adapter.py`, +724/-64 vs main `a93d6567`), the full
1099-line diff read end-to-end before banking. **THE DESIGN
CORRECTION honest-recorded** (per-IDENTITY became per-GROUP): the
r395-derived design said one engine per identity; the banked wheel
evidence proves gemma-4 assembles as SIX plain-spec attention groups
(equal page sizes after the heterogeneous align — the packed path
returns None when `len(page_sizes) <= 1` — so
`_get_kv_cache_groups_uniform_page_size` splits 5× sliding hd256 +
1× full hd512 into 10-layer groups), EACH WITH ITS OWN BLOCK TABLE,
and identity REPEATS across groups (the five sliding groups share
one geometry yet never share block ids) — a per-identity engine
could not address its groups' independent tables with one slot
mapping. The FIRST attention group is the PRIMARY (the zmq lookup
authority, the bare `ENGINE_NAME`); every later group gets
`{ENGINE_NAME}-attn{g}` with no lookup pair (the lockstep store +
the load-time mask-equality checks enforce attn-hit-implies-extra-
hit per group). **THE LATENT QWEN4 MAPPING DEFECT found + fixed
structurally**: pre-r396 the factory computed the primary attn
slot mapping with `block_size` = cache_config.block_size (64) while
the attn group's blocks are 1152-token pages post-`_align_hybrid_
block_size` — misaligned by construction, never runtime-exercised
(both qwen4 LMC boots died at register-time defects BEFORE the
first store); the new `attn_block_size` param governs the mapping
with the primary group's OWN spec block (None = the walk-less
dense lane byte-identical). **THE INVENTORY**: the walk entry
widened to `has_mamba_layers OR len(kv_cache_groups) > 1` (gemma
has NO mamba layers — the old gate never fired, the connector fell
back to the dense chains, the r108w wedge); per-group census in
both arms + the r389 subclass-trap guard extended to the plain
arm; the chunk LCM law fail-loud at boot (chunk % every group's
block == 0 — the upstream 440-vs-880 KiB/token halving class
cannot fire; the mamba forcing runs first so the check sees the
final chunk; multi-group lanes get layerwise/blending disabled);
scheduler metadata mirroring the PRIMARY engine's kv_shape; the
extras engine loop (deepcopy config, async loading off, no disk —
the qsa_idx/mamba sync flavor; pool scaling only when the ratio is
explicit, gemma's equal page sizes mean unscaled pools keep
horizons synchronized); the p628 gate repurposed PER GROUP (the
walk-less lane keeps the historical whole-pool text verbatim);
the pure-attention multi-group register branch (gemma never
produces a wrapper group); extras registration with a
missing-tensor boot raise + the generalized VACUITY guard; **the
r43 VIEW GUARD** (the p614 layout-drift law extended: reshape of a
non-contiguous permute silently COPIES — a padded
`page_size_padded` pool or any layout drift refuses loudly at
register, never corrupts silently; every proven lane permutes
contiguous); the store paths (lag "ax" tuples in lockstep, element
7 = the extra index, the "a"/"i" rows carry None there; the flush
replays mamba → idx → EXTRAS → primary LAST, any extra failure
drops the primary store; the immediate path stores extras before
the primary); the load path (per-extra retrieve with each group's
OWN slot mapping + a mask-equality raise per extra + the instrument
extended to `extras=`); all four call sites wired. **THE DENSE LANE
BYTE-PRESERVED** (the walk never runs: `_attn_groups` [],
`_attn_block_size` None, every new consumer gated on the new
bookkeeping being truthy — the certified ARC_LMC=0 path unchanged).
Gates all green: py_compile OK; ruff the HEAD baseline set
identical (12/12, ZERO new — one UP031 percent-format found at the
first run fixed in-file); the structure probe 71/71 (66
presence/multiplicity + 5 ordering laws, banked as-run). Hygiene
born-CLEAN (a pure local-code bank — no serve logs, no
host-address classes arise, no redaction pass owed). NEXT: the
p74k CONVERGED image build (r393 + r396, the improvement-
convergence law; the r391 ship tool refuses a dirty kit — this
landing IS the fix's landing), then the r394 qwen4 re-leg (the
churn-cell gate: pass 1 store → CHURN until native-GPU-prefix
eviction → pass 2 local hit 0, external full, THE LOAD FIRES — the
first actual LMC retrieval on any lane) + the NEW mixed-source arm
(local prefix + deeper external tail, MTP-enabled retrieve the
sharpest probe, completion_tokens == max_tokens the salad
discriminator) + the four re-derived census forms (11/31/11) + the
STORES1 guard + the acceptance windows in the r383 band (the r384
determinism law) on the champion env posture unchanged (the
r370-established fp8 main-KV + the r372-established fp8 idx + the
PLE 15 GiB tier + mamba align + the r386 graph posture), then the
dense qwen3.8 churn-cell load proof, then the NEW gemma LMC leg
(first-ever ARC_LMC=1 boot + the churn-cell gate under the gemma
skin law), then the multimodal + compile-lane rungs, P7.8 (the
faces battery), P7.9 cert (the WIDENED all-models precondition —
the gemma LMC lane joins the set once green), P7.10 the
docs-currency final phase (the LAST phase).

**P7.7 r397 — the p74k CONVERGED image build GREEN: the validation
image carrying ALL the landed LMC fixes** (`results/2026-12-09-
p77-r397-p74k-build/`, 2026-12-09): `vllm-arc:v0.30.0-b70-p74k` =
p74j + the 1-file lmcint kit overlay of the 3d367f82 content commit
(PR #379 — the r393 itemsize fix + the r396 per-attention-group
fix, the ONLY vllm_gaudi bytes that differ from the p74j content
commit 12c3fd7c), installed kit md5 `df6127f9fc6c9fea6673ed98b0c
dbf9c` (4995 lines, +724/-64 vs the p74j kit), manifest
`p74k_fork_sha=3d367f82` / `p74k_built_by=r397` / parent p74j
`12c3fd7c` / grandparent p74i `62e9c60c` / great-grandparent p74g
`7c6bdf08` — a re-leg on p74j would die at the same register
defect the r392 leg already located (p74j carries r389+r390 only),
the improvement-convergence law satisfied. **THE SHIP**: the 1-file
delta law proven on the committed bytes (the vllm_gaudi delta
p74j→3d367f82 names EXACTLY the kit adapter; the 8 inherited kit
files gated byte-unchanged); the 58-form needle set (the r363b law
— the r389 walk + the r390 third-cache-class + the r393 itemsize +
the 38 r396 per-attention-group anchors, each at its expected
count) with the stale-kit discrimination (the 3 p74j-era forms
GONE — the one-line load-event instrument now split+extended to
`extras=`, the dtype `element_size()` calls; the 2 TENSOR calls
stay BY DESIGN); the needle derivation PROVEN against BOTH kit
generations pre-ship (58/58 — the set discriminates the
generations by construction); the serve vehicle VERIFIED IN PLACE
(the r386 build `c02fa7a2`, never re-shipped); tarball + sidecar +
build runner md5-verified in SEPARATE ssh calls. **THE HONEST
TWO-RUN BUILD**: attempt 1 RED at the in-image assert's OWN
namespace defect — `assert "_arc_attn_pool_view" in funcs` checked
the MODULE namespace, the symbol is a METHOD of
`LMCacheConnectorV1Impl` (kit :2540) — with the first THREE
sections already GREEN (BYTES/INHERITED/KIT_FORM on the INSTALLED
bytes; the kit was never in question, the defect was in the
generated gate); located→fixed→proven BEFORE the relaunch (the AST
census re-pointed at the impl class body, the import-smoke hasattr
re-pointed at the class, the extracted assert's sections 1-5
DRY-RUN locally against the real kit bytes — GREEN; an AST-parse of
an embedded assert proves SYNTAX, never NAMESPACE), the excerpt
banked at `attempt1_red/` (the relaunch's `>` clobbered the full
attempt-1 log — the r391 launch form, the multi-attempt story told
in the VERDICT, the FINAL log banked); attempt 2 GREEN
end-to-end (the corrected runner md5 `72c8021a` re-shipped
md5-verified). **THE GREEN BUILD**: all TEN in-image markers on the
image's OWN installed bytes — BYTES / INHERITED / KIT_FORM (the 58
forms + the 3 stale forms GONE — the stale-image refusal) / AST
(the connector's 8 methods, the module-level engine builders, the
`_arc_attn_pool_view` METHOD on the impl class, the walk isinstance
LINE order in BOTH arms — wrapper FIRST, MLA before Full/Sliding,
the subclass trap) / PYCOMPILE / ITEMSIZE (the r393 law re-proven
on THIS image: `torch.uint8.itemsize == 1` not callable, fp8_e4m3fn
=1, bfloat16=2) / REGISTRATION (the 4 qwen4 lazy paths) / ADAPTER
(qwen4_moe in _CONFIG_REGISTRY) / IMPORT (the ENGINE path,
src-override finder first) / IDXDTYPE (the r372 resolver) — then
`R397_DONE 2026-12-08T22:37:22Z`; WORKING CANDIDATE, not a
certificate (law 11). Hygiene: the build log born-CLEAN (zero
rig-address/credential hits, no redaction pass owed; no container
stopped or started, W14 health 200 before and after), the as-run
tool pair banked byte-exact, the tool-pair consistency gate GREEN
(the needle set IDENTICAL in all three places — ship bash, build
preflight, in-image FORMS, 55 positive + 3 GONE). NEXT: the r394
qwen4 re-leg on THIS image — the runner (the r392 form + the p74k
pins) + the four re-derived census forms (11/31/11) + the
`${STORES1:-NA}` guard + THE CHURN-CELL GATE (pass 1 store → CHURN
until native-GPU-prefix eviction → pass 2 local hit 0, external
full, THE LOAD FIRES — the first actual LMC retrieval on any lane)
+ the NEW mixed-source arm (local hit at depth X + a deeper
external tail, MTP-enabled retrieve the sharpest probe,
completion_tokens == max_tokens the salad discriminator) + the LCM
assertion + the acceptance windows in the r383 band (the r384
determinism law) on the champion env posture unchanged (the
r370-established fp8 main-KV + the r372-established fp8 idx + the
PLE 15 GiB tier + mamba align + the r386 graph posture), then the
dense qwen3.8 churn-cell load proof, then the NEW gemma LMC leg
(first-ever ARC_LMC=1 boot under the fixed kit + the gemma skin
law), then the multimodal + compile-lane rungs, P7.8 (the faces
battery), P7.9 cert (the WIDENED all-models precondition — the
gemma LMC lane joins the set once green), P7.10 the docs-currency
final phase (the LAST phase).

**P7.7 r394+r398 — the qwen4 churn-cell re-leg HONEST RED at the
THIRD first-execution register defect (the mamba whole-pool view on
the HMA shared buffer) + the r398 fix written (the per-group
page-region pool views)** (`results/2026-12-09-p77-r394-lmc-releg/`
150 SUMS members + `results/2026-12-09-p77-r398-mamba-pool-view/`
5 SUMS members, 2026-12-09): the r394 leg ran the churn-cell
re-leg on the p74k CONVERGED kit — both TP workers died at
23:23:09Z ~3 min into cell A's boot with `RuntimeError: shape
'[3517, 589981]' is invalid for input of size 2074963968` at the
kit's mamba pool view, and the live numbers name the defect
completely: the shared hybrid buffer 2,074,963,968 B ≈ the whole
1.94 GiB KV budget (on qwen4's HMA wheel ALL pool classes share
ONE raw buffer; a mamba layer's `untyped_storage()` spans the
ENTIRE buffer), `num_blocks=3517` PRIME, `page_bytes=589,981` the
floor artifact NOT the padded page 589,824, off by 791 — the
legacy whole-storage `[num_blocks, page_bytes]` view cannot exist
on this pool by construction. The register chain: r388 (the
wrapper-blind walk, fixed r389) → r392 (the dtype `element_size`
death, fixed r393) → r394 (the whole-storage pool view, fixed
r398) — each defect died exactly ONE register site further; this
boot reached DEEPER than any prior qwen4 LMC boot. **Cell A's
GREEN deliverables (live ×2 TP ranks)**: the census set
REPRODUCED LIVE — hybrid mode `attn layers=11 mamba layers=31
(fa_gidx=5 fa_gidxs=[5] mamba_gidxs=[0, 1, 2, 3] page_bytes=589824
tpp=1152)`, `Hybrid register_kv_caches: 11 attn tensors`,
`LMCache compressed idx layers: 11`, the chunk clamp 1024 → 1152,
the mamba CPU pool 16 → 8 GB, the QSA idx pool 16 → 1 GB, the
v136b override line (`spec 589824 -> true 573440`), the whole
r396 fail-loud set QUIET (zero raises), the r388 dense-fallback
banner GONE, `eagle_detect` ×2, the engine banner
`kv_shape=(11, 2, 1152, 1, 256)`; the IDXREG census absence is
DEATH-ORDER (the idx register site sits after the mamba pool
view); the LMCINSTALL gate FAIL re-located as a STALE FORM (the
llm-scaler-era r30/r31 install print; the kit binds via the
src-override finder before that print — the r392 leg recorded the
IDENTICAL FAIL; the r394b runner re-points the gate to the LMCINIT
binding form). **Cell B the LMC-off control GREEN end-to-end**:
pool 323,205 tokens EXACTLY the r386/r388/r392 record, the
knob-off identity (all LMC-absence proofs zero), the 3-prompt
battery BYTE-COUNT-IDENTICAL (Paris 262 / Fibonacci 225 /
noble-gases 287, LP_NAN 0 — the r384 determinism law across BOTH
the image AND run deltas), acceptance IN the r383 band (mean
2.50 pos1 0.8000 avg 50.0%), zero kernel faults — the A/B axis
isolates the defect to LMC. Verdict `R394_LMC_VERDICT RED
GATE_FAIL=12 CELL_A=lmc_tokens_316888 CELL_B=lmcoff_tokens_323205
00:10:51Z` (every FAIL the cell-A death cascade; the LMC-on pool
316,888 the exact r388/r392 record). **THE R398 FIX (+200/-15,
the kit adapter)**: the legacy view survives GATED (exact AND
`page_bytes == _psb_padded` — the dense lanes byte-preserved,
proven on banked dense live numbers: 6035 × 917504 = 5537136640
exact, the dense page_bytes IS the padded spec page); otherwise
per-GROUP page-REGION views derived from the tensors THEMSELVES
(storage_offset × element_size → region start; the second
layer's offset delta → `_g_psb` cross-checked vs the walk capture
— a layout drift REFUSES at boot; `stride(0) ∈ {L×psb, psb}`;
bounds-checked; `[pages×layers, psb_padded]` uint8, one view per
group); the seed-path law (both live mamba store/load paths ride
the v136 boundary SEEDS and never touch pool pages — the views
serve ptr/device role only; the seedless single-view
`to_gpu`/`from_gpu` now REFUSE LOUDLY on multi-view pools); the
connector dedup trap fixed (bare `data_ptr()` would collapse the
4 distinct per-group views of the one shared buffer — the key is
now the tuple `(data_ptr, storage_offset, shape)`); new walk
captures `_mamba_group_layers` + `_mamba_page_size_padded`.
Gates all GREEN locally: py_compile OK; ruff 12/12 ZERO-NEW
byte-identical signatures; the structure probe 44/44; the full
305-line diff read end-to-end (the r389/r390 law). Hygiene: the
EXIT-trap W14 restore GREEN rc=0 00:15:24Z (health + a real
generation; the rig left on the incumbent), the tarball +
as-run runner md5-verified in SEPARATE ssh calls, born-redacted
(3 `<rig-addr>`, residue zero, `results/REDACTION-2026-12-09-
p77-r394.md`), the banked `*.log` members force-added. NEXT: the
p74l CONVERGED image build carrying the r398 kit (the improvement-
convergence law — a re-leg on p74k dies at this same view), then
the r394b re-leg — the runner with the p74l pins + the LMCINSTALL
gate re-pointed to the LMCINIT form + the four re-derived census
forms (11/31/11) + the `${STORES1:-NA}` guard + THE CHURN-CELL
GATE (pass 1 store → CHURN until native-GPU-prefix eviction →
pass 2 local hit 0, external full, THE LOAD FIRES — the first
actual LMC retrieval on any lane) + the mixed-source arm (local
hit at depth X + a deeper external tail, MTP-enabled retrieve the
sharpest probe, completion_tokens == max_tokens the salad
discriminator) + the LCM assertion + the acceptance windows in
the r383 band (the r384 determinism law) on the champion env
posture unchanged (the r370-established fp8 main-KV + the
r372-established fp8 idx + the PLE 15 GiB tier + mamba align +
the r386 graph posture), then the dense qwen3.8 churn-cell load
proof, then the NEW gemma LMC leg (first-ever ARC_LMC=1 boot
under the fixed kit + the gemma skin law), then the multimodal +
compile-lane rungs, P7.8 (the faces battery), P7.9 cert (the
WIDENED all-models precondition), P7.10 the docs-currency final
phase (the LAST phase).

**P7.7 r399 — the p74l CONVERGED image build GREEN ON THE FIRST
ATTEMPT — the validation image carrying the r398 mamba pool-view
fix** (`results/2026-12-09-p77-r399-p74l-build/` 5 SUMS members,
2026-12-09): `vllm-arc:v0.30.0-b70-p74l` = p74k + the 1-file
lmcint kit overlay of the `50c4f075` content commit (PR #381 —
the ONLY `vllm_gaudi` bytes that differ from the p74k content
commit `3d367f82`; the delta gate hard-proved it: exactly 1
vllm_gaudi file, the 8 inherited kit files byte-unchanged),
installed kit md5 `c3d6c9973fbee61ae74b9e89e611ba81` (5180
lines, +200/-15 vs the p74k kit `df6127f9`, 4995 lines), manifest
`p74l_fork_sha=50c4f075` / `p74l_built_by=r399` / parent p74k
`3d367f82` / grandparent p74j `12c3fd7c` / great-grandparent p74i
`62e9c60c`, `R399_DONE 2026-12-09T00:48:45Z`. The
improvement-convergence law: the r394 re-leg on p74k died at the
kit's mamba whole-pool view — a re-leg on p74k dies at this same
view; p74l carries the r398 fix so the r394b re-leg can run past
the third register site. **The needle set derived, not asserted**
(the r397 law): 103 positive forms + 6 stale forms GONE (the 55
r397 forms carried forward at identical counts — r398 is additive
on the r396 base; + 48 r398 anchors: the exact-branch gate
`num_blocks * page_bytes == storage.nbytes()` AND
`page_bytes == _psb_padded`, the padded-capture fields, the
region-view block anchors, the tuple dedup key, the seedless
guards; + 3 NEW p74k-era stale forms: the UNCONDITIONAL legacy
view `pool_view = raw.view(torch.uint8).view(num_blocks,
page_bytes)` [r398 keeps the same view byte-form but GATED inside
the exact branch], the bare `seen.setdefault(t.untyped_storage().
data_ptr(), t)` dedup, the `[pool_view]` single-view wiring); the
derivation PROVEN against BOTH generations pre-ship (the census
as-run in the bank: every r398 form absent from the p74k-era
bytes, every stale form PRESENT there — the unconditional view
OLD=1, the bare dedup OLD=1, `[pool_view]` OLD=3 — a p74j OR
p74k tarball fails the ship gate at `R399_PIN_KIT_OK` and the
build at the staged preflight / the in-image `P74L_KIT_FORM_OK`;
the stale-image refusal). **The tool-pair consistency gate
GREEN** (the needle set byte-identical in all THREE places — the
ship preflight, the build preflight, the in-image
FORMS/GONE_FORMS; shlex + ast parsed, 103 + 6 in each, same
order, same counts). **The embedded-assert LOCAL DRY-RUN GREEN
before shipping** (the r397 lesson applied — an AST-parse proves
syntax, never semantics): the extracted assert's sections 1–4b
ran locally against the REAL p74l kit bytes via a materialized
`git archive 50c4f075 -- vllm_gaudi/xpu/patches/` tree — BYTES +
INHERITED + KIT_FORM + AST + the new R398_ORDER all green, which
also proves the occurrence-semantics agreement of every expected
count AND the 8 inherited kit md5s at the p74l commit — THE
REASON this build passed on the FIRST attempt where the r397
build needed two. **The ship all green** (`tools/ar/
r399_ship_p74l.sh`): `R399_DELTA_OK` + `R399_PIN_KIT_OK` +
`R399_SERVE_FORM_OK` (the rig's serve vehicle VERIFIED IN PLACE,
the r386 build `c02fa7a2`, never re-shipped), tarball
`p74l_delta_r399.tar` md5 `65e66f1a73d3523011bc36f0dbf1ec63` cut
from the COMMITTED bytes via git archive (content pin, never
HEAD — the r300 law), the build runner `45f3d29c` md5-verified
rig-side in SEPARATE ssh calls (the ssh-ship-race law). **The
GREEN build — all TWELVE in-image assert markers on the image's
OWN installed bytes**: `P74L_BYTES_OK` (the 1-file overlay
installed byte-identical) + `P74L_INHERITED_OK` (the 8 inherited
kit md5s, the r387-proven set) + `P74L_KIT_FORM_OK` (109 forms at
expected counts, 6 stale GONE) + `P74L_AST_OK` (the connector's 8
methods, the module-level engine builders, the `_arc_attn_pool_view`
METHOD on the impl class, the walk isinstance LINE order in BOTH
arms — wrapper FIRST, MLA-compressed before every Full/Sliding,
the subclass trap) + `P74L_R398_ORDER_OK` (NEW — the r398
ordering chains at text-offset level on the installed bytes: the
padded capture before the exact gate before the region loop
before the census log before the wiring; the store guard before
the load guard; the tuple key before the dedup collapse; the
field decls before the walk capture before the register read — a
reorder that keeps every form but breaks the chain refuses the
build) + `P74L_PYCOMPILE_OK` + `P74L_ITEMSIZE_OK` (the r393 law
re-proven ON THIS IMAGE: `torch.uint8.itemsize == 1`, not
callable; fp8_e4m3fn 1; bfloat16 2) + `P74L_REGISTRATION_OK` (the
4 qwen4 lazy paths) + `P74L_ADAPTER_OK` (qwen4_moe in
_CONFIG_REGISTRY) + `P74L_IMPORT_OK` (the r398 kit imports through
the ENGINE path — src-override finder first, the
resolution-order law) + `P74L_IDXDTYPE_OK` (the r372 resolver:
unset → bfloat16/auto; fp8 → float8_e4m3fn) +
`P74L_IMAGE_ASSERTS_OK`. Hygiene: NO container stopped or started
(docker build only; W14 health 200 before and after the leg), the
build log born-CLEAN (zero rig-address/credential/username hits,
no redaction pass owed), the banked derivation_records.txt
carried one local scratch-path username occurrence from the
dry-run output (the leak_sweep identity class) replaced with
`<local-tmp>` at file-write time with the in-file redaction note
(the r398 bank precedent), the build-log tarball md5 `b17d8ffc`
verified BOTH sides in SEPARATE ssh calls, the banked `*.log`
member force-added, both r399 tools first-ever tracked this PR.
WORKING CANDIDATE, not a certificate (law 11 — the WIDENED
all-models precondition stands). NEXT: the r394b qwen4 re-leg on
THIS image (a separate leg) — the runner with the p74l pins + the
LMCINSTALL gate re-pointed to the LMCINIT binding form
(`LMCache initialized for role` — the r394 leg re-located the
stale llm-scaler-era install print) + the four re-derived census
forms (11/31/11) + the `${STORES1:-NA}` guard + THE CHURN-CELL
GATE (pass 1 store → CHURN until native-GPU-prefix eviction →
pass 2 local hit 0, external full, THE LOAD FIRES +
byte-identity — the first actual LMC retrieval on any lane) + the
NEW mixed-source arm (local hit at depth X + a deeper external
tail, MTP-enabled retrieve the sharpest probe, completion_tokens
== max_tokens the salad discriminator) + the LCM assertion + the
acceptance windows in the r383 band (the r384 determinism law) on
the champion env posture unchanged (the r370-established fp8
main-KV + the r372-established fp8 idx + the PLE 15 GiB tier +
mamba align + the r386 graph posture), then the dense qwen3.8
churn-cell load proof, then the NEW gemma LMC leg (first-ever
ARC_LMC=1 boot under the fixed kit + the gemma skin law), then
the multimodal + compile-lane rungs, P7.8 (the faces battery),
P7.9 cert (the WIDENED all-models precondition), P7.10 the
docs-currency final phase (the LAST phase).

**P7.7 r394b+r400 — the qwen4 churn-cell re-leg on p74l HONEST RED at
the FOURTH first-execution register defect (the page-row stride on the
BLOCK-OUTERMOST shared pool) + the r400 fix written (the
block-outermost stride law)** (banks
`results/2026-12-09-p77-r394b-lmc-releg/` 150 SUMS members +
`results/2026-12-09-p77-r400-block-outermost-stride/` 10 SUMS
members, 2026-12-09): the verdict
`R394B_LMC_VERDICT RED GATE_FAIL=11
CELL_A=lmc_tokens_316888_loads_NA_MIX_m1_NA_m2_NA
CELL_B=lmcoff_tokens_323205 2026-12-09T02:13:00Z` — the
improvement-convergence law proven LIVE a second time (a re-leg on
p74k dies at the whole-pool view, a re-leg on p74l dies ONE register
site deeper at the r398 page-stride guard), both TP workers dying at
01:25:19Z with `arc r398: mamba layer page stride 6893568 B is
neither L*psb (10*589824) nor psb` on group head
`language_model.model.layers.0.linear_attn` — the fail-loud design
doing its work (refusing at boot, never corrupting at first store);
the register chain reads r388 (wrapper-blind walk, fixed r389) → r392
(dtype element_size death, fixed r393) → r394 (whole-storage pool
view, fixed r398) → r394b (the page-row stride, fixed r400). Cell A's
green deliverables, past the r394 site: the 11/31/11 census set
REPRODUCED ×2 TP ranks, `kv_tokens_cellA=316888` EXACTLY the
r388/r392/r394 record, `R394B_A_LMCINSTALL_OK` — the gate RE-POINTED
to the LMCINIT binding form GREEN ×2 (the stale llm-scaler-era
install-print FAIL class of r392/r394 CLOSED), LMCINIT ×2,
eagle_detect ×2, the r396 fail-loud set QUIET; `idx_register_census=0`
is DEATH-ORDER not a defect (the idx register site sits AFTER the
mamba pool view; the boot died one site before it). Cell B the
LMC-off control GREEN end-to-end: pool 323,205 tokens EXACTLY the
four-generation invariant, the knob-off identity at BOTH the log and
the process-env level, the r386 spec+graph posture reproduced
verbatim, acceptance IN the r383 band (`R394B_B_PARSE mean_len=2.56
pos1=0.8470 avg_pct=51.9`, `R394B_B_ACCEPT_OK`),
`ab_pool_delta=-6317` EXACTLY the r388 record, RAM oom 0, kernel
faults 0 — the death is LMC-register-specific. **The root cause
proven EMPIRICALLY** — the r400 layout probe (CPU-only in the p74l
image, as-run output banked) reconstructs the qwen4 TP2 spec topology
and runs the WHEEL'S OWN grouping+assembly: 5 groups,
`bytes_per_block=6893568 num_blocks=301 buffer=2074963968` (the live
allocation TO THE BYTE), EVERY group's tensor at offset 0 with
bstride 6,893,568, `TOTAL_PAIRWISE_OVERLAPS=64` — THE
BLOCK-OUTERMOST STRIDE LAW: the live layout is BLNHC, on which
`interleaved_block_stride = bytes_per_block` (the widest group's
per-block sum) and the groups alias from byte 0 of each block pitch,
runtime safety being EXCLUSIVE BLOCK-ID OWNERSHIP across groups
(`KVCacheConfig.num_blocks_of` shared 301; `needs_kv_cache_zeroing`'s
docstring names the cross-group reuse hazard — the aliasing is
by-design); the r398 guard encoded only the layer-outer/dense forms
and its `_g_psb` cross-check PASSED live (layers psb-pitch inner
within each block). **The r400 fix** (+50 net lines, the kit adapter
5,180 → 5,230 lines, the ONLY modified tracked file, the 143-line
diff read end-to-end): THREE accepted stride forms — the POOL PITCH
(`_pool_bpb = storage.nbytes() // _npages` on exact division → the
byte-true per-group view a STRIDED window
`torch.as_strided(_raw_u8, (_npages, L, _g_psb), (_stride0_b,
_g_psb, 1), _off0_b)` with a span bounds assert), L×psb (dense
B-major, byte-unchanged), psb (layer-outer, byte-unchanged) — anything
else refuses loudly, every new assert text named r400; the exact/
legacy branch gates FIRST untouched; the seed-path law re-proven
(both live mamba store/load paths ride the v136 boundary SEEDS, the
views serve only the ptr/device role, the seedless refuse stays
armed); the DEDUP CONSEQUENCE correct by construction (the three GDN
groups' byte-identical strided views collapse under the r398 tuple
key — they address the same bytes, true aliases — while the PLE
(301,1,589824) stays distinct → 2 pool_views → the seedless refuse
armed). **The semantic dry-run GREEN** (the r397 lesson applied —
prove SEMANTICS, not syntax): the REAL 2,074,963,968-byte pool
allocated on CPU in the image, the fix's exact code path —
`ALIAS_OK` (6 (b,l) probes incl. (300,9) both directions),
`IDX_ISOLATION_OK` (the fa idx pages invisible to every view page),
`NONCONTIG_OK`, `DEDUP_OK` (4 → 2 views), `PLE_OK`, `DENSE_FORM_OK`,
`R400_DRYRUN_ALL_GREEN`. Gates: py_compile OK; CR-byte 0; ruff the
HEAD baseline byte-identical 12/12 ZERO-NEW (pure +50 offsets); the
structure probe 38/38 (30 pins + 8 ordering chains — the p74m
needle-set derivation input, the r397 derived-not-asserted law).
Hygiene: the EXIT-trap W14 restore GREEN rc=0 (`W14_HEALTH_OK` +
`W14_GEN_OK`, W14 restored 02:17:34Z, the rig left on the incumbent,
no arc container running), the bank born-redacted (3 `<rig-addr>`
occurrences in the oneCCL DP-group banner lines, byte-exact
binary-mode, residue zero, `results/REDACTION-2026-12-09-p77-r394b.md`),
the banked `*.log` members force-added, the r394b runner first-ever
tracked this PR. NEXT: the p74m CONVERGED image build carrying the
r400 kit (the improvement-convergence law: a re-leg on p74l dies at
this same stride defect) with the needle set RE-DERIVED against the
new bytes, then the r394c re-leg on p74m — the churn-cell gate (pass
1 store → CHURN until native-GPU-prefix eviction → pass 2 local hit
0, external full, THE LOAD FIRES + byte-identity — the first actual
LMC retrieval on any lane) + the mixed-source arm (local hit at
depth X + a deeper external tail, MTP-enabled retrieve the sharpest
probe, completion_tokens == max_tokens the salad discriminator) +
the LCM assertion + the four re-derived census forms (11/31/11) + the
acceptance windows in the r383 band (the r384 determinism law) on the
champion env posture unchanged (the r370-established fp8 main-KV +
the r372-established fp8 idx + the PLE 15 GiB tier + mamba align +
the r386 graph posture), then the dense qwen3.8 churn-cell load
proof, then the NEW gemma LMC leg (first-ever ARC_LMC=1 boot under
the fixed kit + the gemma skin law), then the multimodal +
compile-lane rungs, P7.8 (the faces battery), P7.9 cert (the WIDENED
all-models precondition), P7.10 the docs-currency final phase (the
LAST phase).

**P7.7 r401 — the p74m CONVERGED image build GREEN ON THE FIRST ATTEMPT (the
validation image carrying the r400 block-outermost stride-law kit — the
improvement-convergence law: the r394b leg PROVED a re-leg on p74l dies at
the r398 page-stride guard)** (bank
`results/2026-12-09-p77-r401-p74m-build/` 5 SUMS members, 2026-12-09):
`vllm-arc:v0.30.0-b70-p74m` = p74l + the 1-file lmcint kit overlay of the
`9f644424` content commit (PR #383, the ONLY `vllm_gaudi` bytes that differ
from the p74l content commit `50c4f075`; installed kit md5 `ee107df6`,
5230 lines; manifest `p74m_fork_sha=9f644424` / `p74m_built_by=r401` /
parent p74l `50c4f075` / grandparent p74k `3d367f82` / great-grandparent
p74j `12c3fd7c`, `R401_DONE 2026-12-09T03:02:58Z`) — WORKING CANDIDATE,
not a certificate (law 11). The needle set DERIVED NOT ASSERTED against
the actual `9f644424` bytes (118 positive forms — 102 carried from the
r399 set at identical counts + 1 r398 backbone anchor from the r400
structure probe + 15 new r400 forms; 10 stale forms GONE — 3 p74j-era +
3 p74k-era + 4 p74l-era), the stale-kit discrimination PROVEN against
BOTH prior generations pre-ship (p74l fails 15 missing + 4 stale; p74k
fails 62 missing + 3 stale — the stale-image refusal), the needle
corrections recorded (the structure probe's wrong-prefix GONE form
matched NOTHING in any generation — the byte-true vanished r399
positive is `dense (B,L) page-grid law broke on group `; and a python
real-newline needle cannot transfer to a bash double-quoted need line —
the no-newline form discriminates), the tool-pair consistency gate
GREEN (the needle block byte-identical across the ship preflight + the
build preflight + the in-image FORMS/GONE_FORMS + the generated blocks,
118 + 10 in each), and the embedded-assert LOCAL DRY-RUN sections 1-5
against the REAL committed bytes BEFORE shipping (BYTES + INHERITED
the 8 kit md5s + KIT_FORM 128 forms + AST + R398_ORDER + the NEW
R400_ORDER + PYCOMPILE — the r397 lesson applied, an AST-parse proves
syntax never semantics; the MSYS md5sum binary-mode catch recorded,
the local overlay.md5 regenerated in the rig's two-space text-mode
form) — THE REASON the rig build passed on the FIRST attempt (the r399
one-attempt record repeated). The build itself: all THIRTEEN in-image
assert markers on the image's OWN installed bytes
(P74M_BYTES/INHERITED/KIT_FORM/AST/R398_ORDER/R400_ORDER/PYCOMPILE/
ITEMSIZE the r393 law re-proven on this image/REGISTRATION/ADAPTER/
IMPORT the ENGINE path src-override first/IDXDTYPE/IMAGE_ASSERTS);
hygiene: NO container stopped or started (docker build only; W14
health 200 before and after the leg), the build log born-CLEAN, the
banked derivation records identity-scrubbed + born-LF, the as-run tool
pair first-ever tracked this PR. NEXT: the r394c qwen4 re-leg on THIS
image — the churn-cell gate (pass 1 store → CHURN until
native-GPU-prefix eviction → pass 2 local hit 0, external full, THE
LOAD FIRES + byte-identity — the first actual LMC retrieval on any
lane) + the NEW mixed-source arm (local hit at depth X + a deeper
external tail, MTP-enabled retrieve the sharpest probe,
completion_tokens == max_tokens the salad discriminator) + the LCM
assertion + the four re-derived census forms (11/31/11) + the LMCINIT
gate + the STORES1 guard + the acceptance windows in the r383 band
(the r384 determinism law) on the champion env posture unchanged (the
r370-established fp8 main-KV + the r372-established fp8 idx + the PLE
15 GiB tier + mamba align + the r386 graph posture), then the dense
qwen3.8 churn-cell load proof, then the NEW gemma LMC leg (first-ever
ARC_LMC=1 boot under the fixed kit + the gemma skin law), then the
multimodal + compile-lane rungs, P7.8 (the faces battery), P7.9 cert
(the WIDENED all-models precondition), P7.10 the docs-currency final
phase (the LAST phase).

**P7.7 r394c+r402 — the qwen4 churn-cell re-leg on p74m ran to an HONEST
RED at the FIFTH first-execution register defect (the mamba MemoryObj row
sizing) and the r402 per-layer seed-sizing fix WRITTEN — THE FIRST
FULLY-BOOTED qwen4 LMC CELL EVER** (banks
`results/2026-12-09-p77-r394c-lmc-releg/` 273 SUMS members +
`results/2026-12-09-p77-r402-seed-sizing/` 5 SUMS members, 2026-12-09):
verdict `R394C_LMC_VERDICT RED GATE_FAIL=6` 07:02:53Z — the
improvement-convergence law proven live a third time (the p74m r400 kit
PASSED the register chain the r394b leg died at: the strided pool-view
LIVE-PROVEN ×2 TP ranks at the exact r394b death site ~3 min into boot),
cell A BOOTED to health-200 06:29Z ~14 min in (the first qwen4 LMC-on
cell ever to reach health, any image any leg; identity + the 4-process
environ census GREEN, the full LMCACHE_* chain present), the full census
set live ×2 (11/31/11 — and the idx register site ran for the FIRST
time), `kv_tokens_cellA=316888` the five-generation record, LMCINSTALL_OK
on the LMCINIT binding form ×3 (the stale install-print class CLOSED),
TEXTBATTERY + WARMREHIT byte-identical, ACCEPT GREEN IN the r383 band
(mean 2.52 pos1 0.8390 — the MTP draft acceptance UNDISTURBED under
LMC), CHURNSTORE ×8 on the attn+idx tiers + zero load events (the
vacuity instrument not vacuous); THE FIFTH DEFECT: 232 guarded refusals,
`Mamba store seed size mismatch: 17399808 vs obj 17777664` — get_shape
sized the obj row `ceil(573,440 × 31/1152) = 15,432` B/token while the
boundary seed is the per-LAYER page sum 30 × 573,440 (GDN) + 196,608
(PLE) = 17,399,808 B/chunk (15,104 B/token); delta 377,856 = the PLE
undercount 376,832 + 1,024 ceil slack; the spec walk cannot see it (GDN +
PLE publish the IDENTICAL padded page 589,824 via max→pad→inject; the
v136b override re-points psb to the GDN true page then multiplies by ALL
31 layers); the kit's own consistency guard refused every store and the
lockstep handler skipped the matching attn store — ZERO corruption,
serving continued at full correctness (the A/B battery byte-identical);
consequence chain: the mamba CPU tier EMPTY → the scheduler's joint
prefix lookup never authorized a retrieval → the load never fired (the
eviction margin WAS MET: cum 402,566 > pool 316,888) → the mixed arm
vacuous; the CHURNIDENT NEW CLASS: pass 2 diverged from pass 1 WITH
loads=0 → a NATIVE temp-0 recompute → native-under-churn nondeterminism
on the 8K probe class (the r384 determinism law held for the SHORT
battery only; the corruption parenthetical DISCHARGED; the identity gate
needs a native-vs-native control pair); the six FAILs all root-caused
(STOREWORKER a gate-timing artifact — the worker starts lazily, the
banner fired 06:29:06 ×2 ranks after the gate's post-boot_wait read, the
r394d runner re-points the read post-battery; B_ACCEPT a marginal
below-band CONTROL reading — mean 2.27 vs floor 2.30, drafted=45 vs A's
261, byte-identical outputs, the battery widens on a recurrence); cell B
the LMC-off control GREEN end-to-end (323,205 the five-generation
invariant; delta −6,317 EXACTLY the r388 record); THE R402 FIX
(+115/−24, four sites, the kit adapter 5,230 → 5,321 lines /
255,284 B — figures re-derived at r403 against the committed
9e0cbbe1 bytes; the original record's +116/5,322 were
header-inclusive — the ONLY modified tracked file): the
register-time per-layer measurement (the
register-time twin of `_lmc_snap_boundary`'s own page collection —
object and seed share sizing terms BY CONSTRUCTION), get_shape
`ceil(sum/tpp)` with the byte-identical legacy fallback, the kv_shape
re-point (fires on the row drift 15,432 → 15,104 OR the v136b dtype
drift alone; the scheduler mirror UNCHANGED, the honest-risks note), and
the full-chunk drift canary (a future layout drift can never ride the
r31 tolerance into silent truncation); dense preservation PROVEN on
banked numbers (the r383 fp8 row 24,906 both forms; the r31 ceil law
897); gates: py_compile, CR-byte 0, ruff the HEAD baseline 12/12
ZERO-NEW, the structure probe R402_STRUCTURE_ALL_GREEN (23 new + 12
preserved + 4 GONE + 10 ordering chains — the p74n needle derivation
input, the r397 derived-not-asserted law), the 202-line diff read
end-to-end; hygiene: the EXIT-trap W14 restore GREEN rc=0 07:07:27Z
(the leg owned host port 8000; W14 restored, the rig left on the
incumbent, no arc container running), born-redacted 31 occurrences in
three classes (mq_connect_ip ×3 + the APIServer HTTP access-log client
class ×28 — the rig host recorded at BOTH its source addresses: the main
LAN form ×14 → `<rig-addr>` + the docker-network host form ×14 →
`<rig-addr2>`, the second form caught by the staged leak_sweep re-run
and redacted in the same byte-exact pass; residue 0 for BOTH address
forms, `results/REDACTION-2026-12-09-p77-r394c.md`), the
`*.log` members `git add -f`'d, the as-run runner first-ever tracked
(md5 `16d9f02e`); the bankchain fixed point r342 +2 pins at 294 SUMS
files (10581 lines, 294 manifests / 206 complete) / 584 residue files
(the +1 the new REDACTION note) + the r346/r347/r348 re-freezes after
this docs pass. NEXT: the p74n CONVERGED image build carrying the r402
kit (a re-leg on p74m dies at the mamba store guard — 232 refusals
banked; the needle set derived from the structure probe + the stale-kit
discrimination against BOTH prior generations + the local embedded-
assert dry-run against the real committed bytes — the r397/r399/r401
law), then the r394d re-leg on p74n — the churn-cell gate with THE LOAD
FIRES (the first actual LMC retrieval on any lane, the mamba tier now
stores) + the native-vs-native identity control (the CHURNIDENT lesson) +
the STOREWORKER gate re-pointed post-battery (the timing lesson) + the
acceptance battery widened on a recurrence (the B_ACCEPT lesson) + the
mixed-source arm + the LCM assertion + the acceptance windows in the
r383 band on the champion env posture unchanged (the r370-established
fp8 main-KV + the r372-established fp8 idx + the PLE 15 GiB tier + mamba
align + the r386 graph posture), then the dense qwen3.8 churn-cell load
proof, then the NEW gemma LMC leg (first-ever ARC_LMC=1 boot under the
fixed kit + the gemma skin law), then the multimodal + compile-lane
rungs, P7.8 (the faces battery), P7.9 cert (the WIDENED all-models
precondition), P7.10 the docs-currency final phase (the LAST phase).

**P7.7 r403 — the p74n CONVERGED image build GREEN ON THE FIRST ATTEMPT
(the validation image carrying the r402 per-layer seed-sizing kit — the
improvement-convergence law: the r394c leg PROVED a re-leg on p74m dies
at the mamba store guard, 232 refusals banked) + the byte-truth figure
corrections banked** (bank
`results/2026-12-09-p77-r403-p74n-build/` 5 SUMS members, 2026-12-09):
`vllm-arc:v0.30.0-b70-p74n` = p74m + the 1-file lmcint kit overlay of
the `9e0cbbe1` content commit (PR #385, the ONLY `vllm_gaudi` bytes
that differ from the p74m content commit `9f644424`; installed kit md5
`0365d6e4`, 5,321 lines / 255,284 B; manifest `p74n_fork_sha=9e0cbbe1`
/ `p74n_built_by=r403` / parent p74m `9f644424` / grandparent p74l
`50c4f075` / great-grandparent p74k `3d367f82`, `R403_DONE
2026-12-09T12:04:28Z`) — WORKING CANDIDATE, not a certificate (law 11).
The needle set DERIVED NOT ASSERTED against the actual `9e0cbbe1` bytes
(143 positive forms — 118 carried from the r401 set at identical
counts + 25 new r402 bash forms: 23 single-line probe forms + 2
bash-literal tails standing in for the probe's python-newline
exception-wipe pair, the bash-literal newline law; 13 stale forms GONE
— 3 p74j-era + 3 p74k-era + 4 p74l-era + 3 p74m-era, the 4th p74m-era
GONE needle [the old multi-line row head] SUBSUMED by the
`-layer_page_bytes` operand form), the stale-image refusal arithmetic
derived (p74m bytes fail 25 missing + 3 stale-present; p74l bytes fail
40 missing + 7 stale-present), the tool-pair consistency gate GREEN
(the 143+13 needle lines byte-identical across the ship + build tools;
the GONE() function bodies differ BY DESIGN — the needle DATA never
diverges), and the embedded-assert LOCAL DRY-RUN sections 1-5 against
the REAL committed bytes BEFORE shipping (BYTES + INHERITED the 8 kit
md5s + KIT_FORM 156 forms + AST + R398_ORDER + R400_ORDER + the NEW
R402_ORDER + PYCOMPILE; the local overlay.md5 regenerated in the rig's
two-space text-mode form) — the dry-run CAUGHT a lone-comma SyntaxError
in the FORMS/GONE insert joins, a defect `bash -n` cannot see, the
exact class the law exists for, fixed and re-proven BEFORE any rig
contact — THE REASON the rig build passed on the FIRST attempt (the
third consecutive one-attempt build: r399, r401, r403). The build
itself: all FOURTEEN in-image assert markers on the image's OWN
installed bytes (P74N_BYTES/INHERITED/KIT_FORM 156/AST/R398_ORDER/
R400_ORDER/the NEW R402_ORDER/PYCOMPILE/ITEMSIZE the r393 law re-proven
on this image/REGISTRATION/ADAPTER/IMPORT the ENGINE path src-override
first/IDXDTYPE/IMAGE_ASSERTS). THE BYTE-TRUTH FIGURE CORRECTIONS: the
landed r394c/r402 records claimed +116/−24 and 5,230→5,322 lines —
header-inclusive diff counts recorded before a final logger-rewrap
edit, never re-derived; re-derived at r403 against the committed
`9e0cbbe1` bytes (numstat + wc + md5): **+115/−24, 5,230 → 5,321
lines / 255,284 B**; the prior banks are immutable, the corrections
land forward in the five tracked docs (the two canonical narrative
sites — CHANGELOG + this file — carry the full correction clause; the
three history tables carry the corrected figures), the post-edit sweeps
green (zero residual `+116/−24`/`5,322` sites outside `results/`,
validate_docs 0/0 across 29 fork docs, the awk per-row cell census
uniform). Hygiene: NO container stopped or started (docker build only;
W14 health 200 before and after the leg), the build log born-CLEAN
(zero rig-address/credential/username hits, NO redaction pass owed —
residue stable 584, no new REDACTION note), the build log md5
`452e7184` verified BOTH sides in separate ssh calls, the tarball
`p74n_delta_r403.tar` cut from the COMMITTED bytes via `git archive`
(the r300 content-pin law), the build runner md5-verified rig-side in
separate ssh calls (the ssh-ship-race law), the as-run tool pair
first-ever tracked this PR. The bankchain fixed point: r342 +1 the
bank manifest pin at 295 SUMS files (10586 lines, 295 manifests / 207
complete) / residue stable 584 / 24 working dirs + the r346/r347/r348
re-freezes after this docs pass. NEXT: the r394d qwen4 re-leg on THIS
image — the churn-cell gate with **THE LOAD FIRES** (pass 1 store →
CHURN until native-GPU-prefix eviction → pass 2 local hit 0, external
full — the first actual LMC retrieval on any lane, the mamba tier now
stores under the r402 fix) + the native-vs-native identity control
pair (the CHURNIDENT lesson) + the STOREWORKER gate read re-pointed
post-battery (the lazy-worker timing lesson) + the acceptance battery
widened on a B_ACCEPT recurrence (the small-sample lesson) + the NEW
mixed-source arm (local hit at depth X + a deeper external tail,
MTP-enabled retrieve the sharpest probe, completion_tokens ==
max_tokens the salad discriminator) + the LCM assertion + the four
re-derived census forms 11/31/11 + the LMCINIT gate + the acceptance
windows in the r383 band on the champion env posture unchanged (the
r370-established fp8 main-KV + the r372-established fp8 idx + the PLE
15 GiB tier + mamba align + the r386 graph posture), then the dense
qwen3.8 churn-cell load proof, then the NEW gemma LMC leg (first-ever
ARC_LMC=1 boot under the fixed kit + the gemma skin law), then the
multimodal + compile-lane rungs, P7.8 (the faces battery), P7.9 cert
(the WIDENED all-models precondition), P7.10 the docs-currency final
phase (the LAST phase). (r403) (2026-12-09)

**P7.7 r404 — the comprehensive LMCache best-practices audit GREEN (the
owner research directive: the local READ-ONLY `lmcache-upstream` mirror,
every doc + the latest commits)** (bank
`results/2026-12-09-p77-r404-lmc-audit/` — VERDICT + EVIDENCE with 13
citation sections, every quoted fragment path+tag-pinned, 2026-12-09):
**GREEN — the kit is best-practice ALIGNED at the era-matched release**
with SIX convergence confirmations, the CHURNIDENT law confirmed TWICE
upstream, 0 canon violations, both era divergences dispositioned (v1
in-process vs the MP path — stay v1 through P7.9, reopen conditions
recorded; the flat metadata with kit-internal group machinery — conscious,
drift-covered). **The era pin**: the banked boot logs prove lmcache
0.5.6-NA on the v1 in-process path; the v0.5.6 tag carries the kit's
entire import surface, HEAD restructured past it. **The architecture
map**: the era-matched v1 sibling (1,945 lines) has ZERO mamba/hybrid
support — the fork's 5,321-line kit is a fork-side EXTENSION of the path
upstream had not yet extended. **The five-defect convergence table**:
every register defect maps to a canon law (the per-layer wrapper walk,
per-group block addressing, tensor-derived slots, and the design doc's
core principle "Derived from real tensors — never the API contract") —
the chain was the migration cost of converging spec-derived to
tensor-derived, now law-for-law aligned; the r402 seed sum is
STORAGE-EQUIVALENT to upstream's object-group layout. **The strongest
convergence — upstream #7215 (Dec 7)**: upstream independently re-derived
the fork's p41c exact-boundary law (`boundary % chunk == 0`, the
mid-chunk stale-page refusal) — their fix PINS the checkpoint blocks; the
fork's D2H-FREEZE registry has no window at all (same law, the stronger
mechanism). **CHURNIDENT confirmed twice**: the canon Caveat (not
bit-exact under GDN; score-level comparison) + **upstream's own XPU CI
lane #7186 (Dec 8): "On XPU, full and cached prefill can choose different
greedy tokens. RR_COMPARE_COMPLETIONS: 0"** — the same call the r394d
runner consequence makes, on the same hardware class. The env-knob canon
all-green (every knob resolves; the 1024→1152 clamp IS the upstream
chunk-negotiation law). The mamba engine-side alignment green (the live
V2-path anchor with banked 0-calls probe evidence on the dead site). The
latest-upstream census: 13 validated hybrid recipes at HEAD, NO
Qwen4-35B-A3B recipe anywhere (the fork's lane the first), upstream's
Flash-Next recipe marks MTP+LMCache "not yet validated" (the fork's
banked ACCEPT-green record ahead of upstream), #7227 the QSA-idx register
class, the Rust raw-block substrate the watch item. The update-to-latest
evaluation (the owner option): v0.5.7 already removes `xpu_connectors` +
the v1 adapter; v0.5.9+ removes the whole v1 path — the update = a full
MP port, and NOTHING currently broken would be fixed by it; disposition:
STAY at 0.5.6 through P7.9, revisit as its OWN post-cert rung. **FIVE
binding consequences wired into the next legs**: (1) the r394d identity
gate on the native-vs-native pair + score-level equality (the
`hma_lm_eval` pattern); (2) the mamba retrieve consumes the
LAST-MATCHED-BLOCK page per boundary; (3) the align-mode args assert;
(4) the gemma register census — sharing layers EXCLUDED, no pool_view
above the cache-owning groups (the block-id corruption class);
heterogeneous block sizes first-class; the gemma4 recipe validates 31B
@TP2 incl. MTP assistants (draft-layer KV stored/retrieved together);
(5) the dense qwen3.8 ring: ZERO traffic expected ("a 0 entry in
group_tokens_per_block, which is expected"). Hygiene: the bank born-LF +
identity-scrubbed, the donor repo untouched (READ-ONLY, the fork-model
law); the r342 fixed point +1 pin at 296 SUMS files / residue stable
584. NEXT: the r394d qwen4 re-leg on p74n — the churn-cell gate with
**THE LOAD FIRES** (the first actual LMC retrieval on any lane, the
mamba tier now stores under the r402 fix) with the audit's consequences
wired (the native-vs-native identity control pair, the STOREWORKER gate
re-pointed post-battery, the widened acceptance battery on a recurrence,
the mixed-source arm, the LCM assertion, the census forms 11/31/11, the
LMCINIT gate, the align-mode assert) + the acceptance windows in the
r383 band on the champion env posture unchanged (the r370-established
fp8 main-KV + the r372-established fp8 idx + the PLE 15 GiB tier + mamba
align + the r386 graph posture), then the dense qwen3.8 churn-cell load
proof (the scratch-ring no-traffic expectation), then the NEW gemma LMC
leg (the excluded-layer register census + the gemma skin law), then the
multimodal + compile-lane rungs, P7.8 the faces battery, P7.9 cert (the
WIDENED all-models precondition), P7.10 the docs-currency final phase
(the LAST phase). (r404) (2026-12-09)

**P7.7 r394d+r405 — the qwen4 churn-cell re-leg on p74n ran to an HONEST
RED at the SIXTH first-execution defect (the load-path fp8 pool write —
the LOAD path's first runtime execution on any lane) and the r405
byte-view fix WRITTEN + probe-proven XPU-live** (banks
`results/2026-12-09-p77-r394d-lmc-releg/` 299 SUMS members +
`results/2026-12-09-p77-r405-byte-view/` 4 SUMS members, 2026-12-09):
verdict `R394D_LMC_VERDICT RED GATE_FAIL=4` 22:47:28Z — **the fifth
fix PASSED LIVE** (the r402 seed-sizing census ×2 TP ranks, ZERO
seed-size mismatches, **the mamba tier stored for the first time: 32
store events, the 232-refusal era closed**) and the first AUTHORIZED
external lookup of any lane ran the load path's first runtime
execution, where both TP workers died at the kit's `to_gpu` pool write
with `NotImplementedError: "index_copy_xpu" not implemented for
'Float8_e4m3fn'` — the fp8-typed idx pool under the r372 champion idx
posture (the main-attn tier uint8-typed, the mamba tier on the seed
path: only the idx tier died; the store side reads work on any dtype,
only the load-side write hit the missing torch-XPU kernel — a defect
that could not surface before the register chain and the empty-tier
era stood down). THE WIDENED PROBE + THE SCORE-LEVEL CONTRACT both
worked exactly as designed (the pass-1 native record COMPLETED: 172
tokens, the KNOWN ANSWER 1400 present — the r394c record was cut
mid-reasoning at 64; the 512 cap fixed the instrument). CELL A the
deepest-ever green set: health-200 22:19:55Z, pool 316,888 the
six-generation record, the battery + warm-rehit byte-identical,
acceptance IN the r383 band (mean 2.61 pos1 0.778 — the 24-prompt
widener held), the vacuity control through the whole 402,566-token
churn, the STOREWORKER read green first-try (the post-churn re-point),
the ALIGNMODE assert (the audit law) both cells. THE FOUR FAILs every
one the death cascade (CHURNLOAD loads=0 — the engine died AT the first
authorized load; CHURNSCORE the empty 500 body; MIX1 the dead engine,
m1/m2 NA; TRACEBACK 6 — every one the NotImplementedError class). CELL B
the LMC-off control GREEN end-to-end (pool 323,205 the r386 record,
acceptance identical to cell A, the A/B axis LMC ONLY). **THE R405 FIX**
(one site, +19/−5, kit md5 `ecddffc9`, 5,335 lines): the idx-tier
`to_gpu` write routes through the **uint8 byte view** for every dtype —
`row_bytes == width_elems × itemsize`, the byte view shape-identical,
the same bytes moved; fp8 + bf16 (the unset lane) + every MX lane
inherit the route — **dtype-general by construction (the all-MX-and-fp8
directive)**. **THE PROBE R405_PROBE_ALL_GREEN as-run on the p74n image
XPU-live** (the probe law): the banked death reproduced on-command +
the uint8 kernel proven + the fp8/bf16 view routes + the exact kit
shape path + the itemsize law. Gates all green locally (py_compile,
CR 0, ruff the r402 baseline 12/12 ZERO-NEW, the full diff read
end-to-end). Hygiene: the EXIT-trap W14 restore GREEN, the bank
born-redacted (17 occurrences, three classes — the banner ×3 + the
access-log client class at BOTH source addresses: the main-LAN form ×7
+ the docker-network host form ×7, the second CAUGHT BY THE STAGED
leak_sweep re-run after `git add -f`, the exact r394c lesson repeated;
residue 0 for BOTH forms, `results/REDACTION-2026-12-09-p77-r394d.md`),
the as-run runner first-ever tracked (md5 `09fdb8df`). **THE
REGISTER→LOAD CHAIN, now six, the terminal class located** — each
defect one site deeper; the load path now end-to-end exercised. NEXT:
the p74o CONVERGED image build carrying the r405 kit (a re-leg on p74n
dies at this same write — the banked traceback the proof), then the
r394e re-leg with THE LOAD FIRES the target (every r394d gate stays),
then the per-lane LMC matrix (the MX menu — the fix dtype-general so
every lane inherits it), then the dense qwen3.8 load proof (the
zero-ring expectation), then the NEW gemma LMC leg (the excluded-layer
census + the gemma skin law), then the multimodal + compile-lane rungs,
P7.8 the faces battery, P7.9 cert (the WIDENED all-models
precondition), P7.10 the docs-currency final phase (the LAST phase).
(r394d/r405) (2026-12-09)

**P7.7 r406 — the p74o CONVERGED image build GREEN ON THE FIRST
ATTEMPT — the validation image carrying the r405 load-path byte-view
kit (the improvement-convergence law: the r394d leg PROVED a re-leg on
p74n dies at the idx-tier pool write — the banked `index_copy_xpu`
traceback is the proof)** (bank
`results/2026-12-10-p77-r406-p74o-build/` 5 SUMS members,
2026-12-10): `vllm-arc:v0.30.0-b70-p74o` = p74n + the 1-file lmcint
kit overlay of the `6281109a` content commit (PR #388 — the r405 fix,
the ONLY `vllm_gaudi` bytes that differ from the p74n content commit
`9e0cbbe1`; installed kit md5 `ecddffc9`, 5,335 lines, +19/−5);
manifest `p74o_fork_sha=6281109a` / `p74o_built_by=r406` / parent
p74n `9e0cbbe1` / grandparent p74m `9f644424` / great-grandparent
p74l `50c4f075`; R406_DONE 2026-12-10T08:04:14Z — WORKING CANDIDATE,
not a certificate (law 11, the WIDENED all-models precondition
stands). The needle set DERIVED NOT ASSERTED against the actual
`6281109a` bytes (the r397 law): 152 positive forms — 143 carried from
the r403 set at IDENTICAL counts (carried=143 changed=0 vanished=0)
+ 9 new r405 forms — + 15 stale forms GONE (3 p74j-era + 3 p74k-era +
4 p74l-era + 3 p74m-era + 2 p74n-era, the exact r394d death lines: the
dtype-viewed rows chain tail + the dtype-typed pool write); the
stale-image refusal arithmetic derived (p74n bytes fail 9 missing +
2 stale-present; p74m bytes fail 34 missing + 5 stale-present); the
tool-pair consistency gate GREEN (the 152+15 needle lines
byte-identical across the ship + build tools); the local
embedded-assert dry-run — the build tool's in-image assert extracted
VERBATIM from the heredoc, only the two path constants re-pointed at
a materialized `git archive 6281109a` tree, sections 1-5 run against
the REAL committed bytes BEFORE any rig contact: BYTES + INHERITED +
KIT_FORM 167 forms + AST + R398_ORDER + R400_ORDER + R402_ORDER + the
NEW R405_ORDER + PYCOMPILE — THE REASON the rig build passed on the
FIRST attempt (the fourth consecutive: r399, r401, r403, r406). The
rig-side sequence, all gates green, as-run log banked: ship
`R406_DELTA_OK` (exactly 1 `vllm_gaudi` file; the 8 inherited kit
files byte-unchanged, hard-gated) + `R406_PIN_KIT_OK` (152 forms at
expected counts, the 15 stale forms GONE) + `R406_SERVE_FORM_OK` (the
rig's serve vehicle VERIFIED IN PLACE, the r386 build `c02fa7a2`,
never re-shipped) + the tarball `p74o_delta_r406.tar` md5
`72526196dd82277fa89f8b6947cbc2a0` cut from the COMMITTED bytes via
`git archive` (the r300 content-pin law), md5-verified rig-side in
SEPARATE ssh calls; build `R406_STAGE_OK` → base refuses green (p74n
on `9e0cbbe1`, built by r403) → `R406_CONTEXT_OK` (1 file extracted =
the r405 kit md5; the 152+15 preflight on the EXTRACTED bytes) →
docker build with all FIFTEEN in-image assert markers on the image's
OWN installed bytes (P74O_BYTES/INHERITED/KIT_FORM/AST/R398_ORDER/
R400_ORDER/R402_ORDER/R405_ORDER [the sixth-defect comment before the
byte rows deriv before the byte-view write]/PYCOMPILE/ITEMSIZE the
r393 law re-proven on this image/REGISTRATION/ADAPTER/IMPORT the
ENGINE path src-override finder first/IDXDTYPE the r372 resolver/
IMAGE_ASSERTS) → `R406_P74O_BUILT` 2026-12-10T08:04:11Z → manifest
tail + fork_sha + installed-kit md5 verified → `R406_IMAGE_OK` →
`R406_DONE`. Hygiene: NO container stopped or started (docker build
only; W14 health 200 before AND after the leg); the build log
born-CLEAN (zero rig-address/credential/username hits — no redaction
pass owed, residue stable 585) and LF-pure (md5 `01e2b48f` verified
BOTH sides in SEPARATE ssh calls); the banked derivation records
identity-scrubbed to `<local-tmp>` at file-write time (zero identity
literals in the bytes, verified); the banked `*.log` member
`git add -f`'d; the as-run tool pair banked byte-exact (md5-identical
to the working-tree copies; first-ever tracked this PR); the bankchain
fixed point r342 +1 pin at 299 SUMS files (10896 lines verified, 299
manifests / 211 complete, 585 residue files / 24 working dirs) + the
r346/r347/r348 re-freezes after this docs pass. NEXT: the r394e qwen4
re-leg on THIS image — the churn-cell gate with THE LOAD FIRES (the
first actual LMC retrieval on any lane; the load path's write now
byte-view-routed for every dtype) + the score-level identity contract
(the native record carries the KNOWN ANSWER 1400; the byte comparison
banked per the twice-confirmed not-bit-exact law) + the STOREWORKER
gate read post-churn + the mixed-source arm + the LCM assertion + the
four re-derived census forms 11/31/11 + the LMCINIT gate + the
align-mode assert on the champion env posture unchanged (the
r370-established fp8 main-KV + the r372-established fp8 idx + the PLE
15 GiB tier + mamba align + the r386 graph posture), then the
per-lane LMC matrix (the MX menu — the fix dtype-general so every
lane inherits it), then the dense qwen3.8 churn-cell load proof (the
zero-ring expectation), then the NEW gemma LMC leg (the
excluded-layer census + the gemma skin law), then the multimodal +
compile-lane rungs, P7.8 (the faces battery), P7.9 cert (the WIDENED
all-models precondition), P7.10 the docs-currency final phase (the
LAST phase).
(r406) (2026-12-10)

**P7.7 r394e+r407 — THE LOAD FIRED (the first actual LMC retrieval on any lane) and the SEVENTH first-execution defect located live one site past the r405 fix — the qwen4 churn-cell re-leg on the p74o CONVERGED image HONEST RED (GATE_FAIL=3, every one the death cascade) + the r407 fix WRITTEN + PROBE-PROVEN GREEN ×19.** The decisive gate is GREEN: `R394E_A_CHURNLOAD_OK` — THE LOAD FIRED ×2 TP ranks at 13:49:47Z ("LMCache load event: req=cmpl-... attn=12672 idx=12672 extras=0 tokens") — the full path end-to-end for the FIRST time on any lane (register → store ×32, the 232-refusal era closed → the joint prefix lookup authorizing a retrieval for the first time → the retrieve → the r405 byte-view idx-pool write: the banked r394d `index_copy_xpu` NotImplementedError did NOT fire, the write landed → the load events with idx == attn on every fired load + the vacuity control proving the instrument fires only when the external path serves). One second later the SEVENTH defect: both TP workers died at the kit's `vllm_v1_adapter.py:3614` with `RuntimeError: Mamba seed size 17399808 != expected 17776640` — the r394c sizing class one site deeper on the RETRIEVE path (the store side seeds by the r402 register-measured per-layer TRUE sum 17,399,808 B/chunk, proven live this leg a second consecutive time; the load-side expected-seed derivation still used the LEGACY uniform product psb × L = 17,776,640 — the PLE page delta 376,832 B made every loaded seed look undersized and the r31 fail-loud guard killed both workers). The three FAILs every one the death cascade (CHURNSCORE the empty 500 body — the KNOWN ANSWER 1400 IS in the pass-1 native record, the loaded side never got to run; MIX1 the dead engine, m1/m2 honestly NA; TRACEBACK 6, zero unexpected). Cell A's green deliverables: BOOT_OK 13:38:01Z on the champion posture verbatim (the r370-established fp8 main-KV + the r372-established fp8 idx + the PLE 15 GiB tier + mamba align asserted + MTP k=3 index-share + the r386 graph posture), the full census set ×2 (11/31/11), the r398/r400 fail-loud sets QUIET, the battery + warm-rehit BYTE-IDENTICAL, ACCEPT_OK in the r383 band (2.56/0.7670), CHURNSTORE ×32, STOREWORKER ×2 post-churn green first-try, the churn arithmetic cum=402,566 vs pool 316,888 (the eviction margin MET). Cell B the LMC-off control GREEN end-to-end: pool 323,205 the r386 record EXACTLY (SEVEN generations), acceptance 2.48/0.7590 in band, the full LMC-absence proof set, zero kernel faults. The A/B record: the battery BYTE-IDENTICAL across LMC-on/off + ab_pool_delta −6,317 EXACTLY the r388 record (the LMC memory-cost invariant, FOUR image generations stable). THE R407 FIX (+25/−1, ONE site: the load side reads the SAME register-time sum the store side parked on the connector [seed_page_bytes_sum, the r402 attribute] with the legacy product the exact fallback — the r402 exception-path law + byte-identity on every uniform pool; the r31 guard pair untouched; kit 5,359 lines, md5 `7454b6392fc3825c4317a7a6e44d6d2b`) — probe-proven GREEN ×19: the banked raise reproduced on-command, the fixed expectation, every fallback shape, the uniform-lane no-op, and the CONSUMER-end no-eighth-site proof (`_lmc_seed_write`'s per-layer slicing consumes exactly 17,399,808 on the qwen4 page vector). Hygiene: the EXIT-trap W14 restore GREEN rc=0 (health-200 + identity verified post-leg, the rig on the incumbent, no arc container running, no foreign container touched), the bank born-redacted 45 occurrences in TWO classes (main-LAN ×24 + docker-network ×21, both enumerated before the pull, full-bank residue 0, the describe-only REDACTION note), the banked `*.log` members `git add -f`'d. The register→load chain now SEVEN: r388/r389 → r392/r393 → r394/r398 → r394b/r400 → r394c/r402 (passed live twice) → r394d/r405 (passed live this leg) → r394e/r407. Banks `results/2026-12-10-p77-r394e-lmc-releg/` (298 members) + `results/2026-12-10-p77-r407-seed-expect/` (4 members). NEXT: the p74p CONVERGED image build carrying the r407 kit (a re-leg on p74o dies at this guard — the banked traceback the proof), then the r394f re-leg where THE LOAD FIRES and the pass-2 record CARRIES 1400 (the score-level identity contract) + the mixed-source arm + every r394e gate, then the per-lane LMC matrix (the MX menu — the r405+r407 fixes dtype-general so every lane inherits them), then the dense qwen3.8 churn-cell load proof (the zero-ring expectation), then the NEW gemma LMC leg (the excluded-layer census + the gemma skin law), then the multimodal + compile-lane rungs, P7.8 (the faces battery), P7.9 cert (the WIDENED all-models precondition), P7.10 the docs-currency final phase (the LAST phase).
(r394e/r407) (2026-12-10)

**P7.7 r408 — the p74p CONVERGED image build GREEN ON THE FIRST ATTEMPT (the fifth consecutive: r399, r401, r403, r406, r408) — the validation image carrying the r407 load-side seed-expectation kit.** The improvement-convergence law stands: the r394e leg PROVED a re-leg on p74o dies at the load-side seed guard one second after the first load event any lane ever fired (the banked traceback the proof), so the fix converges into the image before the re-leg: `vllm-arc:v0.30.0-b70-p74p` = p74o + the 1-file lmcint kit overlay of the c95a9744 content commit (PR #390, the r407 fix, the ONLY vllm_gaudi bytes that differ from p74o's 6281109a; installed kit md5 `7454b6392fc3825c4317a7a6e44d6d2b`, 5,359 lines); manifest `p74p_fork_sha=c95a9744` + `p74p_built_by=r408` + parent p74o + grandparent p74n + great-grandparent p74m (`R408_DONE 2026-12-10T15:14:11Z`) — WORKING CANDIDATE, not a certificate (law 11). The needle set DERIVED NOT ASSERTED against the actual c95a9744 bytes (the r397 law): 169 positive forms (152 carried from the r406 set at IDENTICAL counts + 17 new r407 forms, each proven new=1/old=0 vs the p74o bytes) + 16 stale forms GONE (3 p74j-era + 3 p74k-era + 4 p74l-era + 3 p74m-era + 2 p74n-era + 1 p74o-era: the one-line legacy load-side product, the exact r394e seed-guard death form); the stale-image refusal arithmetic derived (p74o bytes fail 17 missing + 1 stale-present; p74n bytes fail 26 missing + 3 stale-present); the tool-pair consistency gate GREEN (the 169+16 needle lines byte-identical across ship + build tools); the local embedded-assert dry-run ran the in-image assert VERBATIM (sections 1-5, only the two path constants re-pointed at a materialized git archive c95a9744 tree) all green BEFORE any rig contact — BYTES + INHERITED + KIT_FORM 185 forms + AST + the R398/R400/R402/R405 + the NEW R407_ORDER chains + PYCOMPILE — THE REASON the rig build passed on the first attempt; the generator honesty pass repaired every era pointer to this rung's actual eras (the p74o content commit, the six-era GONE census, the manifest `p74p_built_by=r408`), all caught in the end-to-end diff read (the r389/r390 law). Rig sequence all green: ship (R408_DELTA_OK 1 vllm_gaudi file + the 8 inherited kit files hard-gated + R408_PIN_KIT_OK 169 forms/16 GONE + R408_SERVE_FORM_OK the r386 serve vehicle verified in place, never re-shipped + the tarball md5 e9803729 cut from the COMMITTED bytes via git archive, md5-verified rig-side in SEPARATE ssh calls) → build (R408_STAGE_OK → base refuses green [p74o on 6281109a, built by r406] → R408_CONTEXT_OK the r407 kit md5 extracted + the 169+16 preflight on the EXTRACTED bytes → docker build with all SIXTEEN in-image assert markers on the image's OWN installed bytes — P74P_BYTES/INHERITED/KIT_FORM/AST/R398_ORDER/R400_ORDER/R402_ORDER/R405_ORDER/R407_ORDER (NEW: the fixed expectation lands BEFORE the guard pair that consumes it)/PYCOMPILE/ITEMSIZE/REGISTRATION/ADAPTER/IMPORT the ENGINE path src-override first/IDXDTYPE/IMAGE_ASSERTS → R408_P74P_BUILT → manifest + installed-kit md5 verified → R408_IMAGE_OK → R408_DONE). Hygiene: NO container stopped or started (docker build only; W14 health 200 before AND after), the build log born-CLEAN (zero rig-address hits both forms, zero CR bytes — NO redaction pass owed) md5-verified BOTH sides (110a2938, 141 lines; the six grep fail-hits all benign: 4 manifest-echo prose + 2 the known import-smoke warnings), the derivation records identity-scrubbed to `<local-tmp>` + LF-normalized, the banked `*.log` `git add -f`'d, the as-run tool pair banked byte-exact (ship 4304b66e, build 31bfcaf7). Bank `results/2026-12-10-p77-r408-p74p-build/` (5 SUMS members). NEXT: the r394f qwen4 re-leg on THIS image — the churn-cell gate with THE LOAD FIRES + the score-level identity contract (the pass-2 record CARRIES the KNOWN ANSWER 1400) + the STOREWORKER gate read post-churn + the mixed-source arm + the LCM assertion + the census forms 11/31/11 + the LMCINIT gate + the align-mode assert, on the champion env posture unchanged (the r370-established fp8 main-KV + the r372-established fp8 idx + the PLE 15 GiB tier + mamba align + the r386 graph posture), then the per-lane LMC matrix (the MX menu — the r405+r407 fixes dtype-general so every lane inherits them), then the dense qwen3.8 churn-cell load proof (the zero-ring expectation), then the NEW gemma LMC leg (the excluded-layer register census + the gemma skin law), then the multimodal + compile-lane rungs, P7.8 (the faces battery), P7.9 cert (the WIDENED all-models precondition), P7.10 the docs-currency final phase (the LAST phase).
(r408) (2026-12-10)

**P7.7 r394f — THE SEVENTH DEFECT CLOSED LIVE (the register→load chain's mechanical era OVER: the load fired ×2 and the workers SURVIVED it) and THE EIGHTH DEFECT LOCATED LIVE one step further (the retrieved-CONTENT class) — the qwen4 churn-cell re-leg on the p74p CONVERGED image HONEST RED (GATE_FAIL=3).** The r394e death site PASSED: `R394F_A_CHURNLOAD_OK` — THE LOAD FIRED ×2 TP ranks at 16:08:23Z (attn=12672 idx=12672 extras=0 = 11 chunks × 1152 tokens, a FULL-CHUNK-BOUNDARY span) **and the pass-2 request ran to its full 512-token completion cap** — the workers SURVIVED the load, not the r394e empty-500-body death — + `R394F_A_SEEDGUARD_QUIET` (ZERO `Mamba seed size` raises post-churn: the load-side expected-seed derivation reads the connector-parked r402 register sum — **the r407 fix live-proven**) + `R394F_A_LOADEQ_OK` (idx == attn on every fired load) + STOREWORKER ×2 + CHURNSTORE ×32 + R402CENSUS ×2 (17,399,808 B/chunk, the fifth-fix arithmetic passed live a THIRD consecutive leg) + SEEDMIS quiet + LOADVACUITY green. Every earlier fix re-proven live on the champion posture verbatim (the r370-established fp8 main-KV + the r372-established fp8 idx + the PLE 15 GiB tier + mamba align asserted + the r386 FULL_DECODE_ONLY graphs ×4 + W13B armed ×2): the 11/31/11 censuses, the idx register + pool, the per-group STRIDED regions, the legacy branch GONE, the battery + warm-rehit BYTE-IDENTICAL, pool 316,888 (the LMC-on record), boot 15:56:48Z. **The register→load chain: SEVEN defects, ALL SEVEN fixed and live-proven end-to-end — register → store → lookup → retrieve → pool write → seed expectation → SURVIVED SERVING — the mechanical era CLOSED.** THE EIGHTH DEFECT — the retrieved-content class: `R394F_A_CHURNSCORE: FAIL` — the pass-2 LMC-loaded record ran the full 512 tokens as TOTAL MULTILINGUAL SALAD from token 1 (2,457 bytes of mixed-language garbage) while the pass-1 native record is clean reasoning carrying the KNOWN ANSWER 1400 in 225 completion tokens. The load instrumentation is ALL GREEN (counts, sizes, equalities, span) but the retrieved-row CONTENT is corrupt — NOT the upstream-canon greedy-divergence phenomenon (which stays COHERENT; upstream's own XPU CI disabled completion comparison for that benign class); garbage from the first generated token = wrong attention/state bytes. The decisive corroboration — MIX1: after the 396,110-token mix-churn, MIX1 fired ZERO loads (the CPU-LRU class) → fully native recompute → COHERENT (the manifest continuation echoed cleanly) — the engine post-churn is healthy, **the salad is load-path-specific, not churn damage**. The candidate set (the store bytes have NEVER been verified against the pool bytes — the native phases never load, which is why a content defect was invisible until the first load-served generation): (1) the store-side gather scramble (the attention-tier `from_gpu` gathering fp8 main-KV rows in the wrong layout order — the KV-store separate-strides law), (2) the load-side scatter misplacement (the era-matched lmcache v0.5.6 connector's write on the `_arc_attn_pool_view` view), (3) the seed content wrong (wrong chunk/layer order between the store-side collection and the load-side slice). THE OTHER TWO FAILs honest: A_ACCEPT pos1 0.7470 vs the 0.75 band (0.003 below, pre-churn native path, cell B 0.8750 green — within the noise envelope but FAIL by the letter) + MIX1LOAD 0 loads (the mix-churn evicted the probe's CPU chunks — the CPU-LRU instrument-design class; the arm short-circuited to m1/m2 NA per design). CELL B the LMC-off control GREEN end-to-end: pool 323,205 the r386 record EXACTLY (EIGHT generations), acceptance in band (3.00/0.8750), `ab_pool_delta -6,317` EXACTLY the r388 record (four image generations stable). Hygiene: the EXIT-trap W14 restore GREEN (health-200 + one real generation 16:38:18Z, the rig on the incumbent, no arc container running, no foreign container touched), the bank born-redacted in TWO classes (main-LAN ×24 → `<rig-addr>` + the container-bridge source form ×28 → `<rig-addr2>` — the second CAUGHT BY THE STAGED leak_sweep re-run after `git add -f`, the r394c/r394d lesson repeating: the assembler's pre-pull enumeration missed this image's 10.100.8.x bridge subnet — **the sweep is the arbiter, the enumeration is not**; byte-exact binary-mode, full-bank residue 0, the describe-only REDACTION note), the banked `*.log` members `git add -f`'d. Bank `results/2026-12-10-p77-r394f-lmc-releg/` (298 SUMS members; the as-run runner `tools/ar/r394f_lmc_releg_p74p.sh` md5 `1fd9162a7176d5ed30c6a3472287971f`, the count-asserted derivation from the r394e as-run runner + the NEW seed-guard gate). NEXT: the r409 store-verify/load-verify probe pair on the p74p image (host-side reads + torch, no new image needed) — (1) read back the stored CPU object bytes and diff against the GPU pool rows the store gathered (the from_gpu equivalence oracle — a store-side scramble fires here), (2) after a load, read back the loaded GPU pool rows and diff against the stored object (a load-side misplacement fires here), (3) the seed diff (the store-side collection vs the load-side slice order) — whichever diff fires NAMES the defect site + THE BASE-CORRUPTION-FREE CONTROL ARM (the 2026-12-10 standing compare-test law: every compare test runs ALSO without LMCache — the native base proven corruption-free, so any corruption isolates to the load path — and every leg carries end-to-end comprehensive telemetry capture points, one per failure mode, recorded before the run), then the fix + the r394g re-leg, then the per-lane LMC matrix (the MX menu: fp8/mxfp8/mxfp4/mxk8v4 — the r405+r407 fixes dtype-general so every lane inherits them), then the dense qwen3.8 churn-cell load proof (the zero-ring expectation), then the NEW gemma LMC leg (the excluded-layer register census + the gemma skin law), then the multimodal + compile-lane rungs, P7.8 (the faces battery), P7.8b (the professionalization sweep), P7.9 cert (the WIDENED all-models precondition), P7.10 the docs-currency final phase (the LAST phase).
(r394f) (2026-12-10)

**P7.7 r409 — THE EIGHTH DEFECT'S PRIME SITE LOCATED FROM BANKED EVIDENCE (the analysis leg: the byte-true attn-tier KV transfer path — the r43 machinery — NEVER ENGAGED on any qwen4 LMC leg, proven by a census across every qwen4 bank).** Both unconditional announce prints of the byte-true path are ABSENT from all NINE qwen4 leg banks (`[r43kvfmt]` the detector-override announce + `[r43xfer]` the transfer-shadow announce — r388 through r394f) while the raw-print channel is PROVEN LIVE in the same logs (the `src-override OK` lines captured in every one), versus 295 banks elsewhere carrying the markers (the dense qwen3.8-27b lane, latest 2026-12-04, announces `NB=493 BS=1600 TWO=2 HS=272` / `L=17 H=272 nslots=1600 dir=D2H` — the machinery functional on this image class and kit). **The dispatch chain** (every site byte-verified against the committed p74p bytes): the adapter builds the attn connector as `VLLMPagedMemXPUConnectorV2` (`vllm_v1_adapter.py:999`) whose `_initialize_pointers` runs `normalize_kv_and_discover_format` → the kit-overridden `VLLM_Detector.discover` — but the override's guard requires a CONTIGUOUS dim-5 tensor with `shape[3] == 2` and `shape[4] >= 128` (the 5-D view `_arc_attn_pool_view` produces only for the INTERLEAVED pool class: raw pool dim-4 `(NB, 2, BS, kvdim)`, proven byte-true on the dense lane), and `_arc_attn_pool_view` has exactly two producing branches — the TQ branch (flag-gated OFF on this lane) and the r43 branch (`dim() == 4 and shape[1] == 2`, `vllm_v1_adapter.py:2722`) — **both falling through SILENTLY for any other pool class: the raw pool returned unviewed at `:2743` and handed to STOCK discovery**, whose format rides the stock transfer (`_ORIG`): a layout-mismatched transfer that is SELF-CONSISTENT (store and load make the same wrong addressing moves — the bytes round-trip, every mechanical instrument green) but kernel-incompatible (the attention kernel reads the pool in the engine's true layout — the loaded rows carry wrong bytes) — the exact r394f signature (512 tokens of multilingual salad from token 1 with counts/sizes/equalities all green), and the exact failure class the r43 header documents ("folds every page P onto page P//2 — storing/loading garbage while remaining self-consistent"). **The r394f candidate set CONVERGES here**: the store-side gather scramble and the load-side scatter misplacement are the SAME defect when the route is layout-wrong (both directions through the same mismatched addressing); the seed-content-order candidate stays second-order. **Why the qwen4 lane differs**: FlashAttention version 2 (`flash_attn.py:1116`) + the QSA metadata builder + the W13b MTP fused draft — a different attention stack from the hybrid FA-XPU class the r43 view was written against; `kv_shape=(11, 2, 1152, 1, 256)` derives from the config, the raw POOL's dim/strides are the live-only fact (the dim-5 fall-through form favored: the r396 non-contiguous refusal never raised on any leg). **Why invisible until r394f**: the native phases never read the stored bytes (LOADVACUITY green through every pre-load phase), the seven register→load mechanical defects stood in front, and no leg ever verified store bytes against pool bytes. **The r409b probe design** (capture points recorded BEFORE the run, one per failure mode, per the 2026-12-10 owner directive): FM1 the wrong-transfer-route class (expected) — `R409_VIEWCLASS` (register-time raw-pool dump: dim/shape/strides/dtype/data_ptr/contiguity + which branch produced the handed view) + `R409_HOOK` (the hooks installed — disposing the "hooks never installed" alternative; strongly disfavored already: the same wheel-hook mechanism carries the MX dtype map on this image) + `R409_DISCOVER` (the stock discovery's actual return — the exact wrong-format mapping) + `R409_XFERROUTE` (per-transfer route logging with byte counts, both directions); FM2 `R409_STOREEQ` (the stored-object byte census + the pool-row re-read at the same slots); FM3 `R409_LOADEQ` (the written pool rows re-read and diffed against the object bytes after each load); FM4 `R409_SEEDEQ` (per-layer slice hashes at store vs the load-side write); FM5 the base-corruption-free control arm (the 2026-12-10 standing compare-test law: every compare test runs ALSO without LMCache — the native base proven corruption-free, so any corruption isolates to the LMC path); the vehicle the probe kit overlay (container-layer `docker cp`, the p74p image NEVER modified). **The fix shape** (if FM1 fires, the expected outcome): teach `_arc_attn_pool_view` the FA2 pool class's byte-true 5-D view (and/or extend the override's guard) with a fail-loud refusal for unknown classes — the pattern that made the dense lane byte-true at r43 — then the r394g re-leg with the score-level identity contract (the pass-2 record must CARRY the KNOWN ANSWER 1400). The champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx — the r394f-landed posture this analysis decomposes). Bank `results/2026-12-10-p77-r409-xferpath-analysis/` (4 SUMS members: VERDICT + the qwen4 marker census [all nine banks, print channel proven live] + the 295-dir control census + the byte-exact code-path excerpts at the committed p74p bytes; NO rig contact — an analysis increment). NEXT: the r409b probe leg (the overlay + the runner, derived from the r394f as-run runner) on the p74p image — the raw-pool shape + the stock-discovery mapping + the three diffs (STOREEQ/LOADEQ/SEEDEQ) + the base-corruption-free control arm, every capture point recorded before the run — then the fix + the r394g re-leg, then the per-lane LMC matrix (the MX menu: fp8/mxfp8/mxfp4/mxk8v4 — the r405+r407 fixes dtype-general), then the dense qwen3.8 churn-cell load proof (the zero-ring expectation), then the NEW gemma LMC leg (the excluded-layer register census + the gemma skin law), then the multimodal + compile-lane rungs, P7.8 the faces battery, P7.8b the professionalization sweep, P7.9 cert (the WIDENED all-models precondition), P7.10 the docs-currency final phase (the LAST phase).
(r409) (2026-12-10)

**P7.7 r409b — THE EIGHTH DEFECT'S TRANSFER ROUTE CONFIRMED LIVE (the probe leg on the p74p CONVERGED image: FM1's every fact captured — 22/22 fall-through, the stock CS format, the pool geometry — and the salad reproduced + isolated against a fully-green LMC-off control).** The vehicle the container-layer overlay: two kit files derived from the committed p74p bytes, bind-mounted over the installed paths through the serve script's `ARC_PD_LMCDIAG_AD`/`ARC_PD_LMCDIAG_DET` file knobs — the p74p image bytes NEVER touched (`docker inspect` verified the mounts live at the derivation md5s), every probe block try/except-wrapped, the wrapped transfer a pure pass-through. The verdict HONEST RED `R409B_PROBE_VERDICT RED GATE_FAIL=6 CELL_A=lmc_tokens_316888_loads_2 MIX_m1_NA_m2_NA CELL_B=lmcoff_tokens_323205 PROBE=captures_view_22-r43_0-fall_22_xfer_d2h_0/h2d_0_seed_226/2` (18:42:47Z) — the pre-declared expected shape: the capture gates green where the seam was right, the probe's own placement/seem FAILs honestly recorded, the carried score gates red on the live defect. **THE PRIME FINDING**: `[r409view]` 22 ENTRY / 0 R43 / 22 FALLTHROUGH (11 attn tensors × 2 TP workers, every hand-off) — the raw pool at the register hand-off is `dim=4 shape=(301, 1, 1152, 512) strides=(6893568, 512, 512, 1) dtype=torch.uint8 contig=False`, a class BOTH producing branches of `_arc_attn_pool_view` reject (the r43 guard wants `shape[1]==2`; here **shape[1] is 1**), so the raw pool was returned unviewed at the convicted fall-through `return t` on EVERY hand-off — 100% fall-through, both workers, zero exceptions; `[r409hook] shadow=False` both workers (the op under the wrap was the stock `multi_layer_kv_transfer` — the r43 shadow never installed, exactly the convicted route); `[r409disc]` (4 lines) — the kit guard rejected the raw pool immediately (`GUARD-IN dim=4`) and the **STOCK discovery returned `EngineKVFormat.NL_X_NB_BS_NH_CS`** with per-layer views reshaped `(301, 1152, 1, 512)`, still non-contiguous: the exact wrong-format mapping the r409 analysis predicted. **THE GEOMETRY READ (the fix's input)**: page stride 6,893,568 = 11 × 1152 × 544 — every per-layer pool tensor a strided view into ONE shared 11-layer backing allocation (page P of layer L at `base_L + P × 6,893,568`; slot row 544 bytes with 512 visible, the 32-byte tail the allocator's padding); the visible 512-byte row is the candidate K/V pair row (2 × 256): the byte-true 5-D form the fix must teach `_arc_attn_pool_view` is the `(NB, BS, 1, TWO=2, HS=256)` reshape of the row dim — the exact class the detector guard already accepts once the view is built, the K/V byte order to be confirmed against the kernel-side read at fix time. **THE EIGHTH DEFECT REPRODUCED AND ISOLATED**: pass-2 (LMC-loaded) record = total multilingual salad from token 1 (512 tokens, the r394f class verbatim; loads ×2 at 18:17:12Z, attn=12672 idx=12672, every load instrument green, ZERO seed-guard raises — the r407 fix green a FOURTH consecutive leg); pass-1 (native) record COHERENT but answering **1001** this leg (383 tokens) where the r394f pass-1 on the same 14,931-token probe carried the known answer 1400 — the greedy-divergence class on the native path, coherent not salad, the class upstream's own XPU CI tolerates: the r394g identity contract must compare pass-2 against pass-1's own content class with the known-answer check as secondary evidence; CELL B (the FM5 base-corruption control, LMC-off, no overlay) GREEN end-to-end — pool 323,205 = the r386 record EXACTLY (NINE consecutive generations), acceptance in band (2.61 / pos1 0.7780), the full LMC-absence proof set, zero kernel faults — the base engine corruption-free, **the salad isolates to the LMC load path**; the battery BYTE-IDENTICAL across cells, the warm-rehit BYTE-IDENTICAL, `ab_pool_delta -6,317` EXACTLY the r388 record (five image generations stable). **The honest FAIL decomposition (all six)**: DISCOVER a probe placement defect (the gate read at identity time; the connector's discovery fires at the first store — the live discovery-to-store ordering itself a banked fact; the CAPTURE SUCCEEDED, 4 lines banked); XFERSTORE/XFERLOAD a probe seam defect (0 `[r409xfer]` lines: `multi_layer_kv_transfer` NEVER called on this lane — the stock CS-format store/load routes through a DIFFERENT op; the FM2/FM3 fidelity oracle needs the real seam, the v0.5.6 `mem_meta_to_uint64`/`extract_kv` class the candidate, named at fix time); the three carried classes (ACCEPT pos1 0.7330 vs the 0.75 band — the r394f repeat, cell B green in band; CHURNSCORE the live defect + the native greedy class; MIX1LOAD the CPU-LRU instrument class). FM4: 226 `[r409seed] STORE` marks (B=1152, n=17,399,808 — the r402 sum, a fourth leg) + 2 LOAD marks (B=12672, rank-local md5s — TP0/TP1 differ, correct), banked in `r409_seed_lines.txt`. Hygiene: the EXIT-trap W14 restore GREEN (`W14_FINAL rc=0` 18:47:20Z, health-200 + one real generation, the rig left on the incumbent radiance-test, no arc container running, no foreign container touched), zero oom/kill lines, the bank born-redacted in TWO classes (main-LAN ×17 → `<rig-addr>` + the container-bridge form ×14 → `<rig-addr2>`, residue 0 both, the describe-only REDACTION note), the as-run tool set banked byte-exact (`as_run_tools/`: the runner md5 `36ae76b4bfa6c69ca926094b8050ec6f` + the generator + the overlay generators + both overlays + the three derivation diffs), the banked `*.log` members `git add -f`'d. The champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx). Bank `results/2026-12-10-p77-r409b-lmc-probe/` (311 SUMS members). NEXT: the fix per the pre-declared shape — teach `_arc_attn_pool_view` the FA2 pool class's byte-true 5-D view (the `(NB, BS, 1, TWO=2, HS=256)` row reshape + the K/V byte order confirmed against the kernel-side read) + extend the detector guard + a fail-loud refusal for unknown classes (the r43 dense-lane pattern) with the FM2/FM3 seam landed with it, then the r394g re-leg (the unmodified kit, the score gates restored, the identity contract re-derived to survive the native greedy-divergence class), then the per-lane LMC matrix (the MX menu: fp8/mxfp8/mxfp4/mxk8v4 — the r405+r407 fixes dtype-general so every lane inherits them), then the dense qwen3.8 churn-cell load proof (the zero-ring expectation), then the NEW gemma LMC leg (the excluded-layer register census + the gemma skin law), then the multimodal + compile-lane rungs, P7.8 the faces battery, P7.8b the professionalization sweep, P7.9 cert (the WIDENED all-models precondition), P7.10 the docs-currency final phase (the LAST phase).
(r409b) (2026-12-10)

**P7.7 r410 — THE EIGHTH DEFECT FIX WRITTEN + CONSTRUCTION-PROVEN GREEN (the r409b pre-declared fix shape landed: the FA2 pool-class byte-true 5-D view + the fail-loud refusal + the detector pair-row guard; the K/V byte order confirmed from the wheel's own source; the FM2/FM3 seam named).** Three parts, the ONLY modified tracked bytes the two kit files + the new tracked proof tool (the adapter 5,359 → 5,431 lines / md5 `1c4ae5e9`, the detector 85 → 113 / md5 `bc109e47`): (1) the r410 producing branch in `_arc_attn_pool_view` for the FlashAttention wrapper class — raw `(NB, 1, BS, 2*HS)`, row ≥ 256 and even; the byte-true view `t.unflatten(3, (2, HS)).permute(0, 2, 1, 3, 4)` -> `(NB, BS, 1, TWO=2, HS)`, element `(P, N, 0, two, hs)` addressing byte `P*stride0 + N*row + two*HS + hs` — exactly the kernel's own `[K(HS) | V(HS)]` slot row — with two register-time proofs per the r396 law: data_ptr identity (a silent copy can never pass) + the stride triple (`s4==1`, `s3==HS`, `s1==2*HS`); (2) the fail-loud refusal replacing the convicted silent `return t` — every caller passes an ATTN pool (the connector's `kv_caches` holds attn layers only, `:2641`), so an unrecognized class refuses at REGISTER with the full geometry in the message, never corrupts at request time (the pattern that made the dense lane byte-true at r43); the gemma lane boots ARC_LMC=0 so its future LMC leg will refuse loudly on an unknown class instead of silently mis-storing; (3) the detector guard extension: the old `t.is_contiguous()` gate replaced by the pair-row stride triple — contiguous tensors of the shape satisfy all three (dense r43/TQ lanes pass UNCHANGED, regression-proven), the BLNHC strided class admitted with the page pitch free (the shadow's advanced indexing is stride-true for any pitch); the canonicalizing reshape never runs on a strided tensor (the r396 silent-copy law cannot fire); the `[r43kvfmt]` announce now carries `strided=`. **THE K/V BYTE ORDER from source (no live leg needed)**: the wheel's `flash_attn.py:1184` the pool contract `[num_blocks, num_kv_heads, block_size, 2 * head_size]` (the exact r409b banked class), `:1233` the read side `transpose(1, 2).split(head_size, dim=-1)` -> **K FIRST, V SECOND**, `:1454` the write side `reshape_and_cache_flash` — definitive both directions, verified live on the installed p74p bytes. **The proof 17/17 PASS** (`tools/ar/r410_strideproof.py`, tracked, md5 `5d183637`; as-run on the p74p image, CPU torch 2.13.0+xpu in a transient container, output banked md5 `cef98fff`) on the EXACT banked geometry (NB=301, BS=1152, row=512, HS=256, pitch 6,893,568, layer span 589,824): BLNHC tiling, view-ness, the semantic strides, the detector triple + the OLD-gate rejection replay + the dense regression, the shadow's squeeze/gather/scatter/round-trip exactness full-range, the K/V order demo, the seam census, the wheel's split law. The honest torch-2.13 quirk: unflatten+permute reports the SIZE-1 dim-2 stride as the natural `bs*row`, not the raw axis-1 stride — semantically irrelevant for a size-1 axis; THE KIT CODE pins only s1/s3/s4 + ptr identity, never s2 (the quirk documented in the proof + VERDICT). **The FM2/FM3 seam census (the r409b open item closed)**: `mem_meta_to_uint64` DOES NOT EXIST in v0.5.6 (the r409 candidate corrected) — the real CS-path machinery is the `nl_x_nb_bs_nh_cs.py` spec class + `extract_kv` (`detection.py:25`); the CS lane never goes through `multi_layer_kv_transfer` (why the r409b wrap saw ZERO calls); post-fix the CS path never runs on this lane (discovery returns TWO_HS, the r43 shadow owns the transfer). **The shadow-install disposition**: the standing `_WHEEL_HOOKS` table fires at target first-import (the dense lane's 295 marker banks prove the chain); the r409b `shadow=False` was the overlay's own early-import artifact; the r394g re-leg asserts `[r43kvfmt] strided=True` + `[r43xfer]` presence. R410_VERDICT GREEN — NO new image this increment (the fix ships in the p74q build; the r409b probe proved the p74p bytes fall through 22/22, a re-leg there would reproduce the convicted route), NO engine boot, NO GPU touch. Honest scope: the engine-side live confirmation (discovery returning TWO_HS, the shadow announce, the store/load byte fidelity, the identity contract surviving the native greedy-divergence class) is ALL the r394g re-leg on p74q. Gates at file-write time: py_compile OK, ruff ZERO-NEW vs the kit HEAD baseline (12/12, same codes same order), CR-byte 0, the proof tool lint-clean. Hygiene: NO container stopped or started (`docker run --rm` transients only), radiance-test/vxk-arc3-builder/litellm-proxy untouched, the rig never on an arc image, NO redaction owed (the banked output carries only in-container paths + the torch version). The champion posture unchanged (the r370-established fp8 main-KV + the r372-established fp8 idx — no env change). Bank `results/2026-12-10-p77-r410-fa2-view-fix/` (4 SUMS members: VERDICT + the 202-line kit diff + the proof tool + the as-run output). NEXT: the p74q CONVERGED image build carrying the r410 kit (needles per the r397 law + the local embedded-assert dry-run), then the r394g re-leg (the unmodified kit, the score gates restored, the identity contract re-derived: pass-2 vs pass-1's own content class, known-answer secondary — the r409b greedy-divergence finding; the `[r43kvfmt] strided=True` + `[r43xfer]` presence gates; the FM2/FM3 byte-fidelity probe at the shadow seam; the LMC-off control cell per the 2026-12-10 compare-test law), then the per-lane LMC matrix (fp8/mxfp8/mxfp4/mxk8v4 — the r405+r407 fixes dtype-general so every lane inherits them), then the dense qwen3.8 churn-cell load proof (the zero-ring expectation), then the NEW gemma LMC leg (the excluded-layer register census + the gemma skin law), then the multimodal + compile-lane rungs, P7.8 the faces battery, P7.8b the professionalization sweep, P7.9 cert (the WIDENED all-models precondition), P7.10 the docs-currency final phase (the LAST phase).
(r410) (2026-12-10)

**P7.7 r411 — THE p74q CONVERGED IMAGE BUILD GREEN ON THE FIRST ATTEMPT (the sixth consecutive: r399, r401, r403, r406, r408, r411) — the validation image carrying the r410 eighth-defect-fix kit.** `vllm-arc:v0.30.0-b70-p74q` = p74p + the **2-FILE** lmcint kit overlay of the `5b724a4f` content commit (PR #395 — the ONLY vllm_gaudi bytes that differ from the p74p content commit c95a9744; the FIRST 2-file overlay of the p74-era chain: the adapter 5,359 → 5,431 lines md5 `1c4ae5e9` + the detector 85 → 113 md5 `bc109e47`). Manifest: `p74q_fork_sha=5b724a4fdef693300955621df4530ac93311d148` + `p74q_built=2026-12-10T19:52:47Z` + `p74q_built_by=r411` + parent p74p c95a9744 + grandparent p74o 6281109a + great-grandparent p74n 9e0cbbe1; **R411_DONE 2026-12-10T19:53:09Z**; WORKING CANDIDATE, not a certificate (law 11 — the WIDENED all-models precondition stands). The needle set DERIVED NOT ASSERTED (the r397 law), every figure mechanically computed by the derivation script (its full output banked): **216 positive forms at expected counts** [169 carried adapter forms at IDENTICAL counts proven against the ACTUAL 5b724a4f bytes — carried=169 changed=0 vanished=0 — + 31 new r410 adapter forms + **1 fall-through count law** (`        return t` old=4 new=3, a COUNT form not a GONE form — the 4th site was the convicted fall-through) + 15 new r410 detector forms, each proven new=1/old=0 vs the p74p bytes] + **20 stale forms GONE** [16 carried adapter (3 p74j-era + 3 p74k-era + 4 p74l-era + 3 p74m-era + 2 p74n-era + 1 p74o-era) + 4 NEW p74p-era detector, every stale form PROVEN PRESENT in the era it discriminates]; the stale-image refusal arithmetic computed not asserted: **the p74p bytes fail 46 missing + 1 count-drift + 4 stale-present**. **THE DERIVE DEFECT CAUGHT AT GENERATION TIME**: the 4th p74p-era GONED form was authored without the f-string's closing double-quote — a VACUOUS needle (old=0 new=0, discriminating nothing) — caught by the derive script's mechanical stale-present census (expected 4, computed 3) and fixed to the byte-true tail `TWO=2 HS={int(t.shape[4])})",` BEFORE any ship (the needle law working as designed: hand-authored needles are proven, never trusted). The tool-pair consistency (the rendered build tool's bash blocks are the RAW ship lines — 216 need + 20 GONE byte-identical across both tools, the python FORMS tuples mirroring the same parsed set) + the local embedded-assert dry-run (the in-image assert extracted VERBATIM from the heredoc, only the two path constants re-pointed at a materialized git archive 5b724a4f tree, cut before the torch import — sections 1-5 green locally BEFORE any rig contact: THE reason the rig build passed on the FIRST attempt). The in-image assert **EIGHTEEN markers all fired exactly once** (the as-run census): the carried set (BYTES 2 files / INHERITED **7 files** — the detector left the inherited set into the overlay / KIT_FORM 236 / AST + the five carried ORDER chains / PYCOMPILE / ITEMSIZE the r393 law re-proven on this image's own torch 2.13.0+xpu (the assert ran inside the docker build) / REGISTRATION / ADAPTER / IMPORT the ENGINE path / IDXDTYPE the r372 resolver) + the TWO NEW: **R410_ORDER** (the per-file ordering chains: the adapter's r43 branch before the FA2 branch, comment → row-even guard → view → data_ptr proof, in-branch refusal before the fail-loud tail; the detector's comment → stride read → triple gate → bs resolve → announce, the strided= tail LAST) + **P74Q_DETECTOR_OK** the DETECTOR ROUTE PROOF (the eighth-defect fix's detector half installs through the ENGINE-path wheel hook: `_install_wheel_hooks()` + the detectors.vllm import → `VLLM_Detector.discover` IS `_arc_discover`, the `strided={not t.is_contiguous()}` announce live in its source, the p74p-era `t.is_contiguous()` gate GONE — the exact registration route the fix rides, probe-proven CPU-only pre-build; a kit detector that compiles but never installs — the r409b `shadow=False` class — refuses THERE). The rig-side sequence all green: ship (R411_DELTA_OK exactly 2 files, the 7 inherited kit files byte-unchanged hard-gated + R411_PIN_KIT_OK the 216+20 set on the pinned bytes + R411_SERVE_FORM_OK the r386 serve c02fa7a2 verified in place never re-shipped + the tarball a28f6d44 cut from the COMMITTED bytes via git archive, the r300 content-pin law, md5-verified in SEPARATE ssh calls; one ship-time refusal honestly recorded + fixed in place before the ship ran — the delta-file order gate expected the alphabetical order backwards, the sorted diff lists the detector first) → build (R411_STAGE_OK → the base refusal green [p74p on c95a9744 built by r408] → R411_CONTEXT_OK the full needle preflight on the EXTRACTED bytes → docker build → R411_P74Q_BUILT 19:53:06Z → manifest verify + installed-kit md5 verify ×2 → R411_IMAGE_OK → R411_DONE). Hygiene: NO container stopped or started (docker build only; W14 health-200 before AND after the leg; radiance-test/vxk-arc3-builder/litellm-proxy untouched; the rig never on an arc image — no boot this increment), the as-run build log born-CLEAN (zero rig-address hits, zero CR bytes, LF-pure, 153 lines — NO redaction owed), the build log md5-verified BOTH sides in SEPARATE ssh calls (f52227e3), the derivation records born-clean (0 identity hits — no scrub pass owed), the as-run tool pair banked byte-exact (ship 05c21239, build 4514ea1e — identical to the working-tree AND rig-side copies). The champion posture unchanged (the r370-established fp8 main-KV + the r372-established fp8 idx — no env change; the fix touches only the transfer view machinery). Honest scope: the engine-side live confirmation (the `[r43kvfmt] strided=True` + `[r43xfer]` presence, the store/load byte fidelity at the shadow seam, the score-level identity contract surviving the native greedy-divergence class) is ALL the r394g re-leg on THIS image. Bank `results/2026-12-10-p77-r411-p74q-build/` (5 SUMS members: VERDICT + the as-run build log + the derivation records + the as-run tool pair). NEXT: the r394g qwen4 re-leg on THIS image (the churn cell [pass 1 store → CHURN until native-GPU-prefix eviction → pass 2 local hit 0, external full, THE LOAD FIRES] + the score-level identity contract [pass-2 compared against pass-1's OWN content class with the known-answer check as secondary evidence, per the r409b greedy-divergence finding] + the `[r43kvfmt] strided=True` + `[r43xfer]` presence gates + the FM2/FM3 store/load byte-fidelity probe at the shadow seam [the wrap installed AFTER the wheel hook] + the LMC-off control cell per the 2026-12-10 compare-test law), then the per-lane LMC matrix (the MX menu: fp8/mxfp8/mxfp4/mxk8v4 — the r405+r407 fixes dtype-general so every lane inherits them), then the dense qwen3.8 churn-cell load proof (the zero-ring expectation), then the NEW gemma LMC leg (the excluded-layer register census + the gemma skin law), then the multimodal + compile-lane rungs, P7.8 the faces battery, P7.8b the professionalization sweep, P7.9 cert (the WIDENED all-models precondition), P7.10 the docs-currency final phase (the LAST phase).
(r411) (2026-12-10)

**P7.7 r394g — THE NINTH DEFECT LOCATED LIVE (the honest-RED ninth-defect-location leg: the qwen4 churn-cell re-leg + the FM2/FM3 seam probe on the p74q CONVERGED image, the r411 build; R394G_LMC_VERDICT RED GATE_FAIL=11 2026-12-11T00:33:50Z).** THE ROOT CAUSE: the register-time stock recovery re-sorts the kit's strided views PAST the detector's stride guard — gpu_connectors.py:137-145 initialize_kvcaches_ptr runs attempt_permute_to_contiguous_view on the kv_caches list BEFORE discover() ever sees them; the size-1 head axis of the r410 unflatten+permute view carries the torch-2.13 natural stride bs*row = 589,824 (the quirk the r410 proof documented), which EXCEEDS the token stride 512, so the descending stride sort moves the singleton NH dim-2 -> dim-1: discover receives (301, 1, 1152, 2, 256) strides (6893568, 589824, 512, 256, 1) — the dim-0-padded accept, data_ptr preserved — and the r410 guard's token-stride pin int(_s[1]) == 2*_hs reads 589,824 != 512: the recovered form falls PAST the kit guard to stock discovery, which returns None -> ValueError: unsupported kv_caches structure for EngineType.VLLM (detection.py:68). The first attn store dies INSIDE the kit's lagged-store wrapper (vllm_v1_adapter.py:4906 — the workers SURVIVED, the mamba + idx engines kept storing) and every LATER store dies on AttributeError: 'VLLMPagedMemXPUConnectorV2' object has no attribute 'engine_kv_format' (the device pointer cached BEFORE the failed discovery) — the two-traceback pattern, 348 tracebacks cell A / 182 cell C. Net: ZERO attn-tier external stores -> zero loads -> zero [r43kvfmt]/[r43xfer] — ALL SIX LMC-path FAILs (CHURNLOAD x2 cells, KVFMT, XFER, MIX1LOAD, FM2, FM3) are ONE root cause; the site was the census member the r410 seam survey missed (the guard calibrated on the UNRECOVERED form — the r409b probe captured the register hand-off, not the connector's own transform; the adapter's flush also passes self._attn_kvcaches into every store, so the store-time recovery re-runs). THE DEFINITIVE UPSTREAM NARROWING (cell C): [fmwrap] installed shadow=True fired x3 (TP0/TP1/EngineCore) with ZERO [fm2]/[fm3] transfers — the crash is UPSTREAM of the transfer, at discovery; the r410 shadow-install disposition presence-wise closed. WHY THE DENSE LANE NEVER HIT THIS: its CONTIGUOUS views carry the d1/d2 stride TIE (both 2*HS) so the recovery's sort is the identity — the 295 historical dense banks carrying [r43kvfmt] prove the chain fires when the form survives. THE HONEST FAIL DECOMPOSITION (all 11, leg.log): the six LMC-path FAILs the one root cause + the two TRACEBACK FAILs the crash chain itself (banked evidence: serveA_final.log:741-762 + :817) + R394G_B_ACCEPT pos1=0.7470 vs the 0.75 band (0.003 below — the native noise class, the r394f precedent; cell A in band 0.7590) + cell C CHURNSCORE contract=BROKEN on the 512-CAP term (p2 a coherent repetition loop, both answers 1400 — the NATIVE degenerate run-to-cap class, NOT salad; the contract's third leg caught exactly what it was built to catch; cell A's identical churn ran 502 = in band; cell A's contract=HELD is VACUOUS green — no load ever served pass 2, the score-level identity contract remains UNTESTED against a real load until the fix lands). THE GREEN SET (99 OK): cell B the LMC-off control FULLY GREEN end-to-end (the 2026-12-10 compare-test law: the base proven corruption-free — boot + the full LMC-absence proof set + pool 323,205 the r386 record EXACTLY, the NINTH consecutive generation + ab_pool_delta -6,317 EXACTLY the r388 record + BYTE-IDENTICAL generations across LMC-on/LMC-off + warm-rehit BYTE-IDENTICAL) + cell A's mechanical set (BOOT_OK 23:31:05Z on the champion posture verbatim — the r370-established fp8 main-KV + the r372-established fp8 idx + the PLE 15 GiB tier + mamba align + the r386 FULL_DECODE_ONLY graphs x4 + W13B armed x2; the census set 11/31/11 x2; the r398/r400 fail-loud sets QUIET; CHURNSTORE x20; R402CENSUS x2; STOREWORKER x2; SEEDGUARD_QUIET x2 — the r407 fix green a FIFTH consecutive leg; LOADEQ/LOADVACUITY; A_ACCEPT 0.7590 in band) + cell C green (BOOT_OK with the overlay mounted, the image bytes untouched + IDENTITY + FMWRAP_OK x3) + the preflight set (MANIFEST_OK the p74q quintet + the third kit gate + OVERLAY_OK + SERVESCRIPT_OK + PLESTORE_OK + NLAYERS/MTPCFG/FACOUNT). THE FIX AUTHORED (the r412 increment, banked next): extend the detector guard to accept BOTH singleton-NH positions — _nh2 keeps the r410 triple EXACTLY, _nh1 adds the stock-recovered form — canonicalizing the dim-1 form back with a METADATA-ONLY permute (data_ptr preserved; the r396 silent-copy law forbids reshape on the strided class) so get_num_blocks/get_block_size read 301/1152 through the format spec on the RETURNED canonical structure; the downstream transfer pointer-form-blind (the shadow + the FM probe impose the layer shape over RAW POINTERS), the fix CONTAINED TO THE DETECTOR FILE; the announce gains a form=dim2 / form=dim1rec tail; the construction-proof tool tools/ar/r412_strideproof.py replays the exact banked geometry through the REAL stock recovery + the REAL detect_format on the p74q image's own environment (the r410 installed bytes raising the ValueError crash replay, the r412 bytes returning TWO_HS + the canonical set, byte-equivalence, the store-time periodicity, the dense/TQ regressions). Hygiene: the EXIT-trap W14 restore GREEN (W14_FINAL rc=0 00:38:23Z, the rig left on the incumbent radiance-test, no arc container running, no foreign container touched), zero oom/kill lines, zero kernel faults, the bank born-redacted in TWO classes (main-LAN x46 in 4 serve logs -> <rig-addr>; the container-bridge form x35 in 3 serve logs -> <rig-addr2>; full-bank residue 0 both, the describe-only REDACTION note at the results/ root), the tarball md5-verified BOTH sides in SEPARATE ssh calls (832dd9b7834ace9a7f3159f75fcd9d8c). Bank results/2026-12-11-p77-r394g-lmc-releg/ (429 SUMS members). NEXT: the r412 fix increment (the proof banked + the kit commit) -> the p74r CONVERGED image build (needles per the r397 law + the local embedded-assert dry-run) -> the r394h re-leg on it (the churn cell + THE LOAD with the score-level identity contract + the [strided= form=] + [r43xfer] presence gates + the FM2/FM3 seam fidelity) -> the per-lane LMC matrix per the all-MX-and-FP8 directive (fp8/mxfp8/mxfp4/mxk8v4) -> the dense qwen3.8 churn-cell load proof -> the NEW gemma LMC leg (the excluded-layer register census + the gemma skin law) -> the multimodal + compile-lane rungs -> P7.8 the faces battery -> P7.8b the professionalization sweep -> P7.9 cert (the WIDENED all-models precondition) -> P7.10 the docs-currency final phase (the LAST phase).
(r394g) (2026-12-11)

**P7.7 r412 — THE NINTH-DEFECT FIX CONSTRUCTION-PROVEN GREEN (25/25 PASS on the p74q CONVERGED image's own environment, the proof banked + the fix committed).** THE FIX: the detector guard accepts BOTH singleton-NH positions — _nh2 the r410 triple EXACTLY, _nh1 the stock-recovered form (the token stride at dim 2 with the NH singleton at dim 1) — canonicalizing the dim-1 form back with a METADATA-ONLY permute (data_ptr preserved; the r396 silent-copy law respected), the stock get_num_blocks/get_block_size reading 301/1152 on the RETURNED canonical structure (the un-canonicalized counterfactual reads block_size 1), the announce gaining the form=dim2 / form=dim1rec tail, the fix CONTAINED TO THE DETECTOR FILE (113 -> 155 lines, md5 ed68d379; the 89-line diff banked). THE PROOF (tools/ar/r412_strideproof.py, the r410 precedent upgraded — the REAL attempt_permute_to_contiguous_view + the REAL detect_format, both imported from the installed lmcache, never reimplemented, run in a transient docker run --rm CPU container, torch 2.13.0+xpu, no engine boot): the ninth-defect geometry reproduced from the live bytes (the kit views re-sorted NH dim-2 -> dim-1, metadata-only), the image's own r410 bytes raising the live ValueError (detection.py:68), the r412 bytes returning NL_X_NB_BS_NH_TWO_HS + the canonical (301, 1152, 1, 2, 256) set with the announce strided=True form=dim1rec, the sizes 301/1152, full byte equivalence (176M-element vectorized + 64-slot exact rows), the store-time periodicity (the recovery idempotent ON the recovered form — the already-descending stride order makes the sort the identity), the dense dim-2 regression byte-unchanged + the contiguous dim-1 class canonicalized, the census of the sites the r410 seam survey missed (gpu_connectors.py:137/:145 + detection.py:47/:68 + contiguity.py:43/:110) — 0 FAIL / 25 PASS, RUN_RC=0. THE HONEST FIRST-RUN FAILURE (the proof's own gates, the module-resolution census): EngineType lives in lmcache/utils.py:685 (not lmcache_native) + the kit's _install target is detectors/vllm.py:49 (not detection.py) — both resolved from the installed bytes, the re-run green. A stock lmcache v0.5.6 deprecation notice on the TWO_HS spec recorded honestly (no action this increment). The champion posture unchanged (the r370-established fp8 main-KV + the r372-established fp8 idx — no env change). Hygiene: NO container stopped or started (docker run --rm transients only, all exited; W14 health-200 pre-flight; radiance-test / vxk-arc3-builder / litellm-proxy untouched), the rig never on an arc image (no boot, no GPU), NO redaction owed (the banked output carries only in-container paths + the torch version), the tool pair md5-verified in SEPARATE ssh calls. Bank results/2026-12-11-p77-r412-strideproof/ (4 SUMS members: VERDICT + the 89-line kit diff + the proof tool + the as-run output md5 8a05319b verified BOTH sides). NEXT: the p74r CONVERGED image build carrying the fix (needles per the r397 law + the local embedded-assert dry-run) -> the r394h re-leg on it (the churn cell + THE LOAD with the score-level identity contract + the [strided=True form=...] + [r43xfer] presence gates + the FM2/FM3 seam fidelity + the LMC-off control cell) -> the per-lane LMC matrix (fp8/mxfp8/mxfp4/mxk8v4) -> the dense qwen3.8 churn-cell load proof -> the NEW gemma LMC leg -> the multimodal + compile-lane rungs -> P7.8 the faces battery -> P7.8b the professionalization sweep -> P7.9 cert (the WIDENED all-models precondition) -> P7.10 the docs-currency final phase (the LAST phase).
(r412) (2026-12-11)

**P7.7 r413 — THE p74r CONVERGED IMAGE BUILD GREEN ON THE FIRST ATTEMPT (the SEVENTH consecutive: r399, r401, r403, r406, r408, r411, r413 — the validation image carrying the r412 ninth-defect-fix kit; R413_DONE 2026-12-11T04:51:11Z; WORKING CANDIDATE, not a certificate — law 11, the WIDENED all-models precondition stands).** `vllm-arc:v0.30.0-b70-p74r` = p74q + the **1-FILE** lmcint kit overlay (the detector 113 -> 155 lines, md5 `ed68d379`) of the **166e69b8** content commit (PR #398 — the ONLY vllm_gaudi bytes that differ from the p74q content commit 5b724a4f), the adapter (md5 `1c4ae5e9`, 5,431 lines) BYTE-IDENTICAL to the p74q bytes — proven by the derivation — and now an INHERITED file (the set widens 7 -> **8**; the build pins the base's installed adapter at the r410-kit md5 BEFORE any needle reads it, and the in-image 8-md5 assert re-proves the whole set after the build); manifest `p74r_fork_sha=166e69b8` + `p74r_built=2026-12-11T04:50:47Z` + `p74r_built_by=r413` + parent p74q 5b724a4f + grandparent p74p c95a9744 + great-grandparent p74o 6281109a. The needle set DERIVED NOT ASSERTED (the r397 law): **232 positive forms** [201 adapter carried at IDENTICAL counts incl. the r411 fall-through count law + 31 detector: 12 carried r410 + 19 NEW r412, each proven new==expected / old==0 vs BOTH prior generations] + **23 stale forms GONE** [16 carried adapter + 4 p74p-era detector + 3 NEW p74q-era detector — the r410 pair-row triple `int(_s[4]) == 1 and int(_s[3]) == _hs and int(_s[1]) == 2 * _hs` now replaced by the _nh2/_nh1 disjunction, the convicted no-canonicalize header line, the silent-copy-law tail], the stale-image refusal arithmetic mechanical (a p74q-bytes tarball fails 19 missing + 3 stale-present; the p74p bytes fail worse: 31+4 detector, 32 adapter). The tracked generator `tools/ar/r413_make_tool_pair.py` (the r409b precedent, transcription-free: EXTRACTS the r411 needle region + the in-image assert heredoc verbatim, the census gate {needA: 201, needD: 31, GONEA: 16, GONED: 7}, the tool-pair consistency 255 needle lines byte-identical across the pair) with the honest first-run failures narrated (two generator SyntaxErrors + the FORMS_DE substring-marker ambiguity — all caught at generation time by the generator's own count==1 refusals; the ruff --fix pass proven behavior-preserving by the byte-identical regeneration oracle diff). The local embedded-assert dry-run green BEFORE any rig contact (sections 1-5 on the materialized git archive 166e69b8 tree, DRYRUN_RC=0, 12 P74R_*_OK markers — the first-attempt discipline). The in-image assert NINETEEN markers all fired exactly once on the image's OWN installed bytes: BYTES (1 file byte-identical) / INHERITED (8 md5s) / KIT_FORM (255) / AST + the seven ORDER chains incl. the NEW **R412_ORDER** (the r410 comment -> the stride read -> the r412 ninth-defect comment -> the _nh2 flag -> the _nh1 flag -> the disjunction gate -> the metadata-only canonicalization -> the bs resolve -> the announce, the strided= tail before the form= tail, the form= LAST) / PYCOMPILE / ITEMSIZE (the r393 law on this image's torch 2.13.0+xpu) / REGISTRATION / ADAPTER / IMPORT (the ENGINE path) / the EXTENDED **DETECTOR_OK** (the wheel-hook install route: VLLM_Detector.discover IS _arc_discover; the _nh1 flag + the metadata-only permute + the form= tail LIVE in the installed override source; BOTH GONE forms asserted — the p74p-era t.is_contiguous() gate AND the r410-era dim-1-only pair-row triple, the ninth-defect crash class) / IDXDTYPE (the r372 resolver). The rig sequence all green: ship (R413_DELTA_OK 1 file, the 8 inherited gated byte-unchanged + R413_PIN_KIT_OK the 232+23 set + R413_SERVE_FORM_OK the r386 serve c02fa7a2 verified in place never re-shipped + the tarball 5f39edff cut from COMMITTED bytes via git archive, md5-verified in SEPARATE ssh calls) -> build (R413_STAGE_OK -> the base refuses green [p74q on 5b724a4f, built by r411] -> R413_CONTEXT_OK the base adapter pinned 1c4ae5e9 before any needle -> the full preflight on the extracted bytes -> docker build -> R413_P74R_BUILT 04:51:08Z -> R413_IMAGE_OK -> R413_DONE 04:51:11Z). The champion posture unchanged (the r370-established fp8 main-KV + the r372-established fp8 idx — no env change). Hygiene: NO container stopped or started (docker build only; W14 health-200 before AND after; radiance-test / vxk-arc3-builder / litellm-proxy untouched), the rig never on an arc image (no boot, no GPU), the as-run log born-CLEAN (153 lines, zero rig-address hits both forms, zero CR bytes — no redaction owed) md5-verified BOTH sides in SEPARATE ssh calls (29ab5738). **THE LAW-8 CATCH AT BANK TIME (fixed in place before the commit — the r394c/r394d/r394f lesson class repeating)**: the leak_sweep STAGED re-run caught the username literal in the two tracked tools' hard-coded temp-path constants (`r413_derive_needles.py` / `r413_make_tool_pair.py`, the `D =` line) + the banked dry-run output's two driver-path lines (the tarfile DeprecationWarning prefix + the dry-run-script print) — born-fixes: the constants re-derived env-based via `tempfile.gettempdir()` (resolving to the SAME materialization dir; the emitted blocks + the regenerated pair proven BYTE-IDENTICAL, the oracle: ship `4fca5e9b` / build `77089ae0` unchanged), the driver's `extractall` gaining the exact-behavior `filter="tar"` (kills the warning path line) + basename-only prints, the dry-run output REGENERATED (the same 12 `P74R_*_OK` markers, DRYRUN_RC=0, zero identity strings, CR-clean), the `as_run_tools/` copies re-synced to the fixed working tree, the sweep re-run clean rc=0. Bank `results/2026-12-11-p77-r413-p74r-build/` (10 SUMS members: VERDICT + the as-run build log + the derivation records [the derive report + both emitted blocks + the local dry-run output] + the as-run tool set [the derive script + the tracked generator + the ship/build pair]). NEXT: per the 2026-12-10 owner directive the re-leg is PRECEDED by the offline work — (1) the r414 round-trip transfer proof on the p74r image's own environment (the REAL kit transfer ops: store bytes out -> load bytes back -> compare against ground truth on the exact r394g geometry — the class where a tenth defect would hide, killed offline) + (2) the FM2/FM3 seam census naming the exact op the byte-fidelity probe wraps (the r43 shadow post-fix, NOT multi_layer_kv_transfer — the r409b lesson) + the failure-mode -> capture-point map (the standing telemetry law) + external research on upstream lmcache strided-pool handling and the TWO_HS -> CS deprecation direction — then the r394h re-leg on THIS image (the churn cell [pass 1 store -> CHURN until native-GPU-prefix eviction -> pass 2 local hit 0, external full, THE LOAD FIRES] + the score-level identity contract [pass-2 vs pass-1's OWN content class, the known-answer secondary] + the [r43kvfmt] strided=True form=dim1rec + [r43xfer] presence gates + the FM2/FM3 store/load byte-fidelity probe + the LMC-off control cell per the 2026-12-10 compare-test law) -> the per-lane LMC matrix per the all-MX-and-FP8 directive (fp8/mxfp8/mxfp4/mxk8v4 — the r405+r407 fixes dtype-general so every lane inherits them) -> the dense qwen3.8 churn-cell load proof (the zero-ring expectation) -> the NEW gemma LMC leg (the excluded-layer register census + the gemma skin law) -> the multimodal + compile-lane rungs -> P7.8 the faces battery -> P7.8b the professionalization sweep -> P7.9 cert (the WIDENED all-models precondition) -> P7.10 the docs-currency final phase (the LAST phase).
(r413) (2026-12-11)

**P7.7 r414 — THE ROUND-TRIP TRANSFER PROOF GREEN (17/17 PASS): THE TENTH-DEFECT HUNT CLOSED AT THE SEAM — the REAL kit transfer op proven byte-true end-to-end store -> storage -> load on the exact banked r394g geometry, the offline prerequisite the owner's deep-research directive (2026-12-10/11) requires BEFORE the r394h re-leg, with a VALUE capture point at every phase boundary so any corruption is LOCALIZED to the phase between two capture points.** The proof (`tools/ar/r414_xferproof.py`, run as a CPU-torch proof in a transient `docker run --rm --network none` container on the p74r CONVERGED image's own environment — `vllm-arc:v0.30.0-b70-p74r`, fork sha 166e69b8, built by r413; torch 2.13.0+xpu, no GPU, no engine boot): the r43 shadow (the ONLY TWO_HS-capable transfer route on this stack, installed through the standing wheel hook — the live qualname `_arc_multi_layer_kv_transfer` proven by check (1) on the engine's own route) carries the full chain — the write-side ground truth (a 2,074,558,464-byte deterministic pattern backing, md5 `d5081a9d`, the CP0 algebra gate; the 11 per-layer views aliasing ONE backing at bases L*589,824 with the singleton axis at the torch-2.13 NATURAL stride bs*row, the construction reproducing the banked strides) -> the D2H store-out gather (bundle md5 `5eefa90c`, per-slot/per-layer exact, K = the row's first half / V = the second — the wheel's own flash_attn key-first law) -> the storage clone (md5-identical) -> the H2D scatter into a FRESH residue backing (true rows exact) -> the ghost regions untouched (no cross-request bleed) -> the full ROUND TRIP on BOTH register forms (the canonical r412 view AND the stock-recovered dim1rec form — the store-time recovery periodicity), 17/17 PASS, RUN_RC=0. **The live census (recorded values, the telemetry law)**: the shadow's own namespace `_TWO_HS=11 _H2D=0 _ORIG=multi_layer_kv_transfer` + `_TENSOR_FROM_PTR=_tensor_from_ptr` (signature `(ptr, shape, dtype, device=None)` — exactly the 4-positional call the ptr branch makes); the `[r43xfer]` announce fired LIVE `NB=301 BS=1152 L=11 H=256 nslots=64 dir=D2H` — the caller's `page_buffer_size` TOKEN-UNIT law confirmed ON the seam (num_blocks = page_buffer_size // block_size = 301, matching the 295 dense-lane banks' NB=493 BS=1600); the EngineKVFormat member census (all 15 NL_* forms incl. the CS deprecation target). The seam-local laws all proven mechanically: the :113 `paged.reshape((NB, BS, 2, HS))` is a VIEW (data_ptr identity) on BOTH register forms — a silent reshape copy would move a THIRD buffer, the r409b conviction shape; `skip_prefix_n_tokens` masks the head slot entries and ONLY them; slot -1 rows never move (the padding-slot law); a non-TWO_HS format passes through to the stock baseline unchanged (the dense lanes' immunity — the module-global `_ORIG` swapped and restored through the live namespace); the ptr branch byte-true on a CONTIGUOUS per-layer pool (the dense-lane class) while this lane's interleaved pool rides the list branch (both branches dispositioned); the FM value-capturing wrapper lands OVER the installed shadow and its captures agree with CP1 — the r394h FM2/FM3 probe's seat proven, so a zero-capture on the leg means NO TRANSFER RAN, never a broken probe. **The research synthesis (the directive's fourth leg — the tool docstring + the VERDICT, upstream issues #4247/#4984/#4160/#2206 fetched in full)**: the upstream silent-corruption classes in the same hybrid + fp8-KV + MTP family each mapped to this fork's divergence — the fail-loud load chain (every shortfall RAISES) closing the #4600 silent-ACK class, the CPU-seed store making the #4984 align-mode-boundary class unreachable BY CONSTRUCTION (a never-materialized boundary never banks -> clean recompute), the packed TWO_HS layout aligned with upstream's forward direction (#4160, the CS deprecation a spec-class refactor — no action), and **the ONE soft path the whole census found lives in the GLUE (phase F, CONSUME)**: `_lmc_seed_write`'s drop branch (`mamba_lmcache_glue.py:190`) warns-and-returns on a `want_idx != prev_state_idx` mismatch — the request already booked B computed would resume from an unwritten carry page; the r394h leg gates that warning line ABSENT in every load-served cell + the map's other new discriminators (external hit rate non-zero — the false-pass law; greedy temperature=0; the completion==max_tokens discriminator — the #4247 lesson that the degenerate-repetition corruption form emits no alien characters). **The honest first-run failure** (RUN_RC=1, the r412 precedent): ONE module-resolution defect in the proof tool — the kit file is NOT package-importable in the installed tree (the p41b exec_module pattern; `import vllm_gaudi.xpu.patches.lmcint.lmc_twohs_transfer` raises ImportError even as the wheel-hook install announces OK; the route check itself PASSED on that run); the fix is the cleaner law — the installed function's `__globals__` IS the live namespace the hook exec'd (reading the constants + swapping `_ORIG` through it operates on the LIVE seam; a fresh file-loaded copy would carry a dead `_ORIG=None`); one edit, re-ship md5-gated, re-run green. The champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx — no env change; the proof touches no env, no engine bytes). Hygiene: NO container stopped or started (docker run --rm transients only, all exited), W14 health-200 before AND after (gated on /v1/models), radiance-test / vxk-arc3-builder / litellm-proxy untouched, the rig never on an arc image (no boot, no GPU), the banked output born-CLEAN (in-container paths only, zero rig addresses, LF-pure) — no redaction owed; the tool + output md5-verified at every ship in SEPARATE ssh calls. Bank `results/2026-12-11-p77-r414-xferproof/` (3 SUMS members: VERDICT + the as-run proof output md5 `04a41bba` + the as-run tool md5 `5da303c7`). NEXT: the r394h re-leg on THIS image (the champion posture unchanged) — the churn cell (pass 1 store -> CHURN until native-GPU-prefix eviction -> pass 2 local hit 0, external full, THE LOAD FIRES) + the score-level identity contract (pass-2 vs pass-1's OWN content class, the known-answer secondary) + the `[r43kvfmt] strided=True form=dim1rec` + `[r43xfer]` presence gates + the FM2/FM3 store/load byte-fidelity probe at the (7)-proven wrap seat + the LMC-off control cell (the 2026-12-10 compare-test law) + the new capture points (the glue drop-branch warning gated ABSENT; the external-hit-rate gate; the completion-cap discriminator) -> the per-lane LMC matrix per the all-MX-and-FP8 directive (fp8/mxfp8/mxfp4/mxk8v4 — the r405+r407 fixes dtype-general so every lane inherits them) -> the dense qwen3.8 churn-cell load proof (the zero-ring expectation) -> the NEW gemma LMC leg (the excluded-layer register census + the gemma skin law) -> the multimodal + compile-lane rungs -> P7.8 the faces battery -> P7.8b the professionalization sweep -> P7.9 cert (the WIDENED all-models precondition) -> P7.10 the docs-currency final phase (the LAST phase).
(r414) (2026-12-11)

**P7.7 r394h — THE NINTH DEFECT FIXED LIVE; THE LOAD FIRED x2; THE CONTENT CLASS ISOLATED TO THE LIVE POST-TRANSFER CONSUMER (honest RED, GATE_FAIL=6, 104 OK)** — the qwen4 churn-cell re-leg on the p74r CONVERGED image (the r413 build = p74q + the 1-FILE lmcint kit overlay of 166e69b8, the r412 fix aboard: the BOTH-positions `_nh1`/`_nh2` detector guard + the metadata-only dim1rec canonicalization), bank `results/2026-12-11-p77-r394h-lmc-releg/` (427 SUMS members + as_run_tools 4 md5-identical; born-redacted ONE class — the main-LAN form 32 hits -> `<rig-addr>`, residue 0, `results/REDACTION-2026-12-11-p77-r394h.md`; champion posture unchanged — the r370-established fp8 main-KV + the r372-established fp8 idx). **THE GREEN SET**: the register window CLEAN — ZERO Tracebacks (r394g banked 348 cell A / 182 cell C), `[r43kvfmt] ... strided=True form=dim1rec` x2 (TP0+TP1 — the recovery's re-sorted dim-1 form admitted through `_nh1`, canonicalized back metadata-only), every presence discriminator green (KVFMT=2 STRIDED=2 FORM=2 XFER=2), CHURNSTORE x32, **THE LOAD FIRED x2 — the first live retrieval on the qwen4 lane — with the WORKERS SURVIVING** (the r394e death class closed live; the r394g two-traceback chain never fired); SEEDDROP=0 (the glue soft path the r414 map found QUIET); cell B the LMC-off control FULLY GREEN (BYTE-IDENTICAL generations x3 prompts; kv_tokens A=316888 vs B=323205, ab_pool_delta -6,317 = the r388 record EXACTLY, tenth consecutive generation; acceptance 0.7890/0.7880 in band — the base proven corruption-free per the 2026-12-10 compare-test law); cell C boot green with the FM-probe overlay (image bytes untouched), `[fmwrap] shadow=True` x3, loads x2, and `External prefix cache hit rate: 2.9%` x7 lines — the external-hit accounting DOES tick under the r43 route (the route-wide logger-divergence hypothesis REFUTED by banked evidence); W14 EXIT-trap restore GREEN (health-200 on /v1/models identity, restore rc=0 10:58:14Z). **THE HONEST SIX**: A_CHURNSCORE + the same gate on cell C — `p1 coherent | p2 class=SALAD p2_ct=512 contract=BROKEN` BOTH cells — the ninth defect's CONTENT residue now ISOLATED: the route works (presence x2 + loads x2 + survival), the base is clean (cell B byte-identical), the seam is byte-true offline (r414 17/17) -> the pass-2 multilingual salad is the **live post-transfer consumer class** (the load-side assembly/blend/seed application — the r409b candidate set); A_EXTHR (cell A all-0.0% window, 123 lines — refined honest: a 10s-window accounting artifact given cell C's 2.9% on the same route; the FAIL stands as gated; a capture point for the next leg); A_MIX1LOAD (MIX1 loads NA — the CPU-LRU eviction/refresh class, open, distinct from the salad class); C_FM2/C_FM3 — **ROOT-CAUSED AS A PROBE-SEAT DEFECT, NOT A SEAM VERDICT**: the stock caller invokes `device_ops.multi_layer_kv_transfer` — the DeviceOps INSTANCE attribute bound by our own e01 wheel patch at ensure_native (`setattr(self, _op, getattr(torch_ops, _op))`, e01-xpu-platform-ops.patch:56) — while the FM probe wraps the torch_ops MODULE attribute the live call never passes through; [r43xfer] x2 + loads_c=2 PROVE the shadow transfers ran; the r414 offline "zero-capture = no transfer" law does NOT transfer live (the offline proof called through the module attr); the carried convention defect recorded honestly: `churn_cell()`'s gate echoes carry hard-coded `A_*` labels while serving both cells (the r394g convention, carried verbatim by the derivation) — attribution = call position + corpus dirs (`churn/` vs `cellC_churn/`), FAIL count exact. **NEXT**: the FM-probe seat fix (wrap the DeviceOps instance attribute post-ensure_native/bind_native) -> cell C re-run for the LIVE store/load byte-fidelity verdict -> the p2-SALAD hunt on real live captures (the r409b consumer candidate set) + the EXTHR window-accounting capture point + the MIX1 CPU-LRU class -> the per-lane LMC matrix (fp8/mxfp8/mxfp4/mxk8v4) -> the dense qwen3.8 churn-cell load proof (the zero-ring expectation) -> the NEW gemma LMC leg (the excluded-layer register census + the gemma skin law) -> the multimodal + compile-lane rungs -> P7.8 the faces battery -> P7.8b the professionalization sweep -> P7.9 cert (the WIDENED all-models precondition) -> P7.10 the docs-currency final phase (the LAST phase).
(r394h) (2026-12-11)

**P7.7 r415 — THE LMCACHE UPSTREAM DEEP-RESEARCH VERDICT: NO RELEASE SUPPORTS THIS FORK'S LANE — STAY ON 0.5.6+arc1** (the owner directive 2026-12-10: check whether any LMCache release supports XPU with the stock gpu_connector so the fork could switch releases; the conditional resolves FALSE on every axis; the full upstream repository cloned locally to `C:\Projects\lmcache-upstream` with full worktrees at v0.5.6 / v0.5.9 / v0.6.0rc1, every claim read from the tagged release bytes; bank `results/2026-12-11-p77-r415-lmc-upstream-research/`; NO rig contact, NO engine boot, NO env change — the champion posture unchanged throughout, the r370-established fp8 main-KV + the r372-established fp8 idx). THE THREE LOAD-BEARING REASONS: (1) THE KERNEL AXIS — the fork's per-token interleave geometry `(NB, BS, 1, 2, HS)` has NO execution path in ANY release: the SYCL XPU kernels implement exactly four formats (the TWO_HS per-token family CUDA-only, zero SYCL hits at v0.5.6/v0.5.9/v0.6.0rc1); the torch fallback branches on exactly three classes (MLA / BLOCK-interleave `(NB, 2, BS, HS)` / the generic half-plane `(2, page_bs, hidden)`) — no per-token branch anywhere; the stock VLLM detector admits 5-D lists only via `shape[0] == 2` or `shape[1] == 2` — the fork's recovered form matches NEITHER gate → the detection.py:68 ValueError (the exact r394g banked crash class — the lmcint kit detector remains REQUIRED at every release). (2) THE ARCHITECTURE AXIS — the fork rides the IN-PROCESS v1 integration; upstream ISOLATED it at v0.5.7 (commit 032e23da) and DELETED it at v0.5.8 — v0.5.9/v0.6.0rc1 are MULTIPROCESS-ONLY: the fork's lane is upstream's REMOVED lane. (3) THE VERSION AXIS — upstream wheels pin vLLM v0.32.0 from v0.5.7 (commit e58ea5cb), two minors past the fork's hard vllm_gaudi v0.30.0 pin; the only adapter-compatible candidate (v0.5.7) buys nothing on the kernel axis and costs a version-boundary port. WHAT UPSTREAM XPU SUPPORT ACTUALLY IS: the official `-xpu` wheel line (v0.5.5rc1-xpu → v0.6.0rc1-xpu) is the multiprocess architecture over UPSTREAM vLLM's own XPU platform (CI `.buildkite/k3_tests/xpu/`, `VLLM_TARGET_DEVICE=xpu`, Qwen/Qwen3-8B on B50/B60 clusters; the build recipe = the same oneAPI/BUILD_WITH_SYCL/auditwheel recipe this fork uses) — Lane 2, not this fork's Lane 3; Lane 1 (vLLM-Gaudi HPU) has ZERO LMCache support at every tag. THE LANE MAP: LMCache supports upstream-vLLM-on-XPU (MP-only, v0.32-aligned) and CUDA; it supports NEITHER Intel's HPU distribution NOR the in-process lane this fork rides — the fork's e01–e04 patch line + the lmcint kit + the r43 shadow are the bridge across that gap, EQUALLY REQUIRED at every newer release (the fork-position map tables all six components as STILL REQUIRED). THE OPEN ISSUES ARE NOT UPSTREAM-FIXABLE: the r394h decomposition isolates the remaining p2-SALAD content class to THIS FORK'S live post-transfer consumer (the load-side assembly/blend/seed application, the r409b candidate set) — no LMCache release contains code that runs inside the fork's consumer; upgrading solves nothing and re-ports everything. THE CS-SPEC DISPOSITION: the v0.5.9+ `NL_X_NB_BS_NH_CS` is upstream aligning ITS two stock layouts, not adopting the fork's per-token form (the r414 #4160 finding stands — no action). RE-OPEN CONDITIONS RECORDED (all three simultaneously): a SYCL/TWO_HS per-token kernel class AND a restored in-process lane compatible with a v0.30-class engine AND the wheel alignment returning to ≤0.30 or a fork rebase past the 0.32 boundary — the census commands in the VERDICT re-run in minutes at each cert cycle. **NEXT** (unchanged by this verdict): the FM-probe seat fix (wrap the DeviceOps instance attribute post-ensure_native/bind_native — the e01 bind site) -> cell C re-run for the LIVE store/load byte-fidelity verdict -> the p2-SALAD hunt on real live captures (the r409b consumer candidate set — confirmed in-scope by this research: OUR engine's consumer) + the EXTHR window-accounting capture point + the MIX1 CPU-LRU class -> the per-lane LMC matrix (fp8/mxfp8/mxfp4/mxk8v4) -> the dense qwen3.8 churn-cell load proof -> the NEW gemma LMC leg -> the multimodal + compile-lane rungs -> P7.8 the faces battery -> P7.8b the professionalization sweep -> P7.9 cert (the WIDENED all-models precondition) -> P7.10 the docs-currency final phase (the LAST phase).
(r415) (2026-12-11)

**P7.7 r417 — THE FORK-VS-UPSTREAM-VLLM MEASURED COMPARISON + THE STRATEGIC ANALYSIS + THE RULING: THE P8 v0.33.0 BASE-UPGRADE PHASE SET** (the owner stop-all directive 2026-12-11 — value whether this fork is the real way to continue vs moving to upstream vLLM as the base — ANSWERED by same-rig measurement, four cells, same day, dual Arc Pro B70 TP2, the dense target qwen3.8-27b-fp8, `bench_run7n` token-true, mean of 2; bank `results/2026-12-11-p77-r417-upstream-comparison/`): U0 upstream v0.35.0 bf16 20.44 solo / 78.15 aggregate 4x256 tok/s; UF upstream float16 20.62 / 78.75 (the dtype confound EXCLUDED); F0 the fork cert32 spec-off **34.36 / 125.30 (1.68x / 1.60x)**; F3 the fork champion MTP k3 **84.56 / 280.23 (4.14x / 3.59x)** — decode step 29.5 vs 48.9 ms, prefill 8K 1.37x / 32K 1.41x, the raw greedy probe BYTE-IDENTICAL across all four cells; upstream's own MTP BOOT REFUSED at k3 AND k1 on the fork's certified configuration (the draft leaves 3.2 GiB vs the 4.72 GiB needed — upstream MTP cannot serve this model+hardware at all); upstream wins recorded honestly (boot ≈195 s vs ≈630 s, 336 s of it the attention-tune warmup re-paid every boot; TTFT under concurrent long prefill with MTP on — but F0 at 1,570 ms beats upstream's 1,595 ms). THE STRATEGIC ANALYSIS banked (`STRATEGIC-ANALYSIS.md`, 557 lines, E/S/W/I evidence levels): the fork = a plugin over a stock v0.30.0 core (six binding mechanisms); upstream XPU trajectory accelerating (58 narrow-filter XPU commits since v0.30.0, 25 intel.com; vllm-gaudi itself the SAME out-of-tree plugin architecture, HPU-only, two releases on the last six upstream minors); the port map classes A–E; four options (A stay / B big-bang / C staged / D the parent-tag advance) with the scorecard and the honest limits + corrections sections. THE RULING (owner, 2026-12-11): P7 continues start-to-end on the CURRENT 0.30 base; the **P8 PHASE SET — the vllm-gaudi v0.33.0 base upgrade** (the parent-tag mechanism, law 2's own TAGS clause; the target stack from the tagged bytes: upstream vLLM v0.33.0, torch 2.14.0, triton 3.8.0+xpu, vllm_xpu_kernels 0.1.15.4; three minors recovered: five behind → two) is inserted BEFORE the next certified image, P7.8b/P7.9/P7.10 running on the UPGRADED base — the replan written at the end of `VLLM-ARC-MASTER-PLAN.md` (P8.0 the delta census → P8.1 the plugin re-anchor → P8.2 the rebuilt wheels → P8.3 image + dense battery at ≥ cert32 bars −5% → P8.4 the qwen4 lane → P8.5 gemma + LMCache lanes → P8.6 the all-models battery, the A/B vs the P7.8 baseline); the 15-minute status cron re-wired. The built-not-run instruments stay (the ablation ladder, the second upstream MTP ladder, the image survey — P8.0/P8.3 inputs; the r416 FM-probe overlay regenerated ruff-clean for the r394i re-leg). NO engine bytes changed, no image cut; the champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx — the comparison measured the certified posture as-is). **NEXT** (the amended chain): the r416 overlay ship + the r394i cell-C re-leg (the LIVE store/load byte-fidelity verdict) -> the p2-SALAD hunt (the r409b consumer candidate set) + the EXTHR window-accounting capture point + the MIX1 CPU-LRU class -> the per-lane LMC matrix (fp8/mxfp8/mxfp4/mxk8v4) -> the dense qwen3.8 churn-cell load proof -> the NEW gemma LMC leg -> the multimodal + compile-lane rungs -> P7.8 the faces battery (the pre-upgrade baseline) -> P8 the v0.33.0 base upgrade (P8.0–P8.6) -> P7.8b the professionalization sweep -> P7.9 cert (the WIDENED all-models precondition, ON THE UPGRADED BASE) -> P7.10 the docs-currency final phase (the LAST phase).
(r417) (2026-12-11)

**P7.7 r394i — THE CELL-C FM2/FM3 LIVE SEAM PROOF: THE r394h PROBE-SEAT CONVICTION CLOSED LIVE — THE CAPTURES FIRE AT THE INSTANCE SEAT AND THE LOAD-SIDE SEAM IS PROVEN BYTE-TRUE 22/22** (honest RED, GATE_FAIL=3, all three FAILs root-caused; the seat-fixed re-leg on the SAME p74r image bytes as r394h, zero image change; bank `results/2026-12-11-p77-r394i-lmc-cellc/`): THE SEAT GATE GREEN — `[fmwrap] installed seat=instance shadow=True` x3 (TP0+TP1+EngineCore), module=0 pending=0 probe_fail=0 (the wrap at the DeviceOps INSTANCE attribute, the e01 re-pin's own bind point, the route the stock connector walks — the r394h probe wrapped the torch_ops MODULE attribute the live call never reads); the captures FIRED: fm_captures=739 (fm2=714 + fm3=22 + 3 seat announces) vs the r394h leg's ZERO. THE LEG'S DELIVERABLE: FM3 22/22 ALL BYTE-TRUE LIVE — `[fm3] H2D layers=11/11 views=11/11 n=1152 form=ptrs fails=[]` on every line, the load-side misplacement class ABSENT at the seam, the live twin of the r414 offline proof (17/17), the loads x2 events with idx==attn (12672) on every event, the workers surviving. THE HONEST FM2 FINDING: 708/714 — six store-side compare lines with sporadic contiguous-run EQ failures (3x `L6 L7 L8 L9`, 2x `L1 L2 L3 L4`, 1x `L6`; views=11/11 clean every line, both ranks, sporadic not deterministic): the leading class = the concurrent-writer race on the probe's ground-truth read (the churn engine writes KV into the live pool while the probe re-reads the source rows for the compare — a write sweep touching consecutive attn tensors shows as a contiguous EQ run; the r414 offline proof had NO concurrent writer), with the honest caveat: the frozen-snapshot compare (the next overlay iteration: freeze the source rows BEFORE the copy, compare against the frozen bytes) is required to fully exonerate the stored bytes — the NEW store-side candidate input to the p2-SALAD hunt alongside the r409b consumer set. THE EXTHR METER CONVICTED: the gate FAIL is the r394h-carried pattern's SUBSTRING COLLISION (the vLLM logger carries BOTH hit-rate fields on one line — `Prefix cache hit rate: 0.0%, External prefix cache hit rate: 2.9%` — the `grep -v "rate: 0.0%"` kills every line via the NATIVE field; latent at r394h [cell A's window genuinely all-zero external], exposed here by cell C's real non-zero lines); the FAIL stands as gated (honest record), the intent PROVEN by the banked bytes (7 non-zero 2.9% lines in serveC_final.log), the correct pattern (`grep -v "External prefix cache hit rate: 0.0%"`) recorded for every future derived runner, NO re-leg — the answer is in the bank. The score gate = the KNOWN-OPEN p2-SALAD consumer class re-firing (p1 coherent answer=1001 vs p2 class=SALAD nonascii=192 distinct=5 trans=32 p2_ct=479 vs r394h's 512 — the same class, the expected honest shape). The presence gates ALL GREEN re-homed to the probe cell's own log ([r43kvfmt] x2 + strided=True x2 + form=dim1rec x2 + [r43xfer] x2), seed-drop quiet, seed-guard quiet, zero tracebacks, RAM + kernel health green, the churn arithmetic green (pool 316,888 -> target 396,110 -> cum 402,566, 30 store events, vacuity control 0). The first-attempt record honest: attempt 1 booted green and died at the cell-A global preserve (`CHURN_CUM: unbound variable` — the derivation's excision census was right for the [ -f ]-guarded artifact copies, wrong for the bare global preserves under set -u); the fix in the DERIVATION TOOL per the r409b law (the PRESERVE needle, the four bare reads become :-guarded), the runner re-derived (md5 `463821d8...`), attempt-1 evidence banked; the W14 EXIT-trap restore clean on BOTH attempts (rc=0). The runner is a DERIVED artifact (the tracked generator `r394i_make_runner.py` from the banked r394h as-run, the derivation diff banked); bank 140 SUMS members with the born-redacted serve log (8 main-LAN + 7 container-bridge byte occurrences, binary bytes.replace, zero residue, `results/REDACTION-2026-12-11-p77-r394i.md`) + as_run_tools 4 files md5-identical to the tracked set. The champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx — the leg touched no engine bytes, no env change, the probe rides the container-layer bind). **NEXT** per the standing chain: the p2-SALAD hunt on THESE captures (the r409b consumer candidate set + the NEW store-side candidate + the frozen-snapshot compare + the EXTHR pattern fix) -> the EXTHR window-accounting capture point + the MIX1 CPU-LRU class -> the per-lane LMC matrix (fp8/mxfp8/mxfp4/mxk8v4) -> the dense qwen3.8 churn-cell load proof -> the NEW gemma LMC leg -> the multimodal + compile-lane rungs -> P7.8 the faces battery (the pre-upgrade baseline) -> P8 the v0.33.0 base upgrade (P8.0–P8.6) -> P7.8b the professionalization sweep -> P7.9 cert (the WIDENED all-models precondition, ON THE UPGRADED BASE) -> P7.10 the docs-currency final phase (the LAST phase).
(r394i) (2026-12-11)

**P7.7 r418 — THE TENTH DEFECT CONVICTED IN BYTES — THE PTRS-FORM STRIDE LOSS: THE FIX WRITTEN AND PROVEN ON THE REAL SEAM (43/43, R418_PTRSPROOF_OK)** (the p2-SALAD hunt's root cause: an offline CPU proof on the p74r image's own environment — a transient container, NO engine boot, NO GPU; bank `results/2026-12-12-p77-r418-ptrs-stride-loss/`): THE CHAIN — the stock XPU connector keeps only the ADDRESSES of the certified kit views (`xpu_connectors.py:130`) and hands a uint64 POINTER TENSOR to the transfer (never a stride; the live form is ALWAYS ptrs — the r394i bank `form=ptrs` 22/22), so the shadow's ptrs branch rebuilt every layer through the C-contiguous `_tensor_from_ptr` (page pitch 589,824) over a BLNHC pool of pitch 6,893,568 — `address'(l, p, t) = (l + p) * 589,824 + t * 512`, the engine's own address ONLY at block 0; THE CONVICTION — the store reads foreign rows for every block >= 1 (704 rows, 55 the engine's own — all block-0; the bundle equal to the law's prediction byte for byte), the load restores block 0 alone and clobbers 549 foreign rows (the WHOLE 2,074,558,464-byte backing equal to the law's prediction; the pitch ratio 11.6875 folds the whole pool into super-pages 0–26); THE BLIND SPOT — the FM probe re-reads through the same from-ptr view: the live-shape twin restores 0 of 12,672 rows while FM3 reads 11/11 GREEN (the r394i 22/22 shape over a load that restored NOTHING); the dense lanes immune (the e01 pitch IS the true pitch there); THE FIX — the detector publishes the certified page views keyed by data pointer into a per-process registry on `lmcache_native`, the shadow's ptrs branch consumes them shape-guarded with a LOUD C-contiguous fallback — proven: fixed ptrs D2H byte-true and md5-identical to the list form with ZERO from-ptr reconstructions (both register forms), fixed H2D restoring EVERY row with no cross-request bleed, the dense class byte-identical to the installed shadow, fail-loud on a geometry mismatch, the r416 FM3 twin reading RED over the fixed pool (the probe must move to the registered view); THE RECORD CORRECTED (r414's false list-form premise, r410's comment premise, r394i's 22/22 as the blind spot, r394h's consumer isolation superseded — the r409b consumer candidates stay OPEN until the fixed-kit live leg); the honest four-run attempt record (attempt 1 RED: two tool defects + a typo crash; runs 2/3 green on intermediate bytes after comment/docstring corrections; the final green on the final bytes); three analysis-level inferences recorded UNPROVEN; hygiene — no engine boot, no GPU, W14 health-200 before and after, the foreign containers untouched, the eight captured files born-clean (no redaction owed); the champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx — no engine boot, no env change; the kit fix is UNSHIPPED until the r419 image). NEXT: r419 — the image carrying the fixed kit + the regenerated FM overlay (the new detector pin, the readback through the REGISTERED view) + the live cell-C re-leg (the churn cell, the score-level identity contract, the MTP acceptance discriminator, the EXTHR pattern fix, the UNREGISTERED-fallback ABSENCE gate) -> the frozen-snapshot compare -> the EXTHR window-accounting capture point + the MIX1 CPU-LRU class -> the per-lane LMC matrix (fp8/mxfp8/mxfp4/mxk8v4) -> the dense qwen3.8 churn-cell load proof -> the NEW gemma LMC leg -> the multimodal + compile-lane rungs -> P7.8 the faces battery (the pre-upgrade baseline) -> P8 the v0.33.0 base upgrade (P8.0-P8.6) -> P7.8b the professionalization sweep -> P7.9 cert (the WIDENED all-models precondition, ON THE UPGRADED BASE) -> P7.10 the docs-currency final phase (the LAST phase).
(r418) (2026-12-12)

**P7.7 r419 — THE p74s R418-KIT IMAGE BUILT GREEN ON THE THIRD ATTEMPT: TWO TOOL DEFECTS CAUGHT BY THE LEG'S OWN GATES, NO IMAGE LAYER CUT BY EITHER** (the validation image carrying the r418 tenth-defect-fix kit; bank `results/2026-12-12-p77-r419-p74s-build/`, 37 SUMS members): THE IMAGE — `vllm-arc:v0.30.0-b70-p74s` = p74r + the 2-FILE lmcint kit overlay (the detector md5 `ed68d379` -> `56383217`, 155 -> 220 lines; the r43 transfer shadow md5 `51c89c63` -> `6c4dd9f4`, 130 -> 191 lines) of the **0646e706** content commit, the adapter byte-identical to the p74r bytes (md5 `1c4ae5e9`, proven by the derivation) and back in the INHERITED set (7 files); manifest p74s_fork_sha=0646e706 + built_by=r419 + parent p74r 166e69b8 + grandparent p74q 5b724a4f + great-grandparent p74p c95a9744; **R419_DONE 2026-12-12T03:31:57Z**; WORKING CANDIDATE, not a certificate (law 11, the WIDENED all-models precondition stands). THE NEEDLE SET — DERIVED NOT ASSERTED (the r397 law): 312 pins = 286 positive (201 adapter carried at identical counts + the detector 47: 31 carried + 16 NEW r418 + the shadow 38: 19 carried r43 + 19 NEW r418) + 26 GONE (16 adapter + 9 detector incl. 2 NEW p74r-era + 1 shadow — the convicted stride-blind from-ptr reconstruction itself), the derivation overruling the hand twice, the stale-image refusal arithmetic mechanical (the p74r bytes fail 35 missing + 3 stale-present; the p74q bytes 53 + 4). THE THREE-ATTEMPT RECORD — the first-attempt streak of seven (r399, r401, r403, r406, r408, r411, r413) ENDS at r419: attempt 1 (commit `fe5b23f2`) ship GREEN, the probe dead rc=127 — its transient named an entrypoint path the image never has (the probe did its job: the same token in the build tool would have failed inside docker build, after layers); attempt 2 (commit `fdae65d7`) the probe GREEN 24/24, the build dead at its banner — `BUILT: unbound variable`, a helper convention drift that dropped each slice's first line (two cosmetic sites, two functional: the build's stamp and the ship's strict mode); attempt 3 (commit `f24901cc`) green under the strict mode, the re-probe's log byte-identical to attempt 2's, the ok-marker re-bound to the new runner; NEITHER failure cut an image layer, both now carry a generation-time gate (5d the transient-mirror gate — the entrypoint law per transient; 5e the shell-name gate — the strict mode, no unassigned read, no uncensused arithmetic, never a vacuous census), and every attempt's as-run bytes are banked as exact git blobs. A RECORD CORRECTION carried: commit `f24901cc`'s body overcounts the non-strict ship runs by one — the transcript shows three ship invocations in the whole leg, two of them before that commit; the third was the first under the strict mode. The assert text never changed across the attempts (attempt 1's own extracted assert carries the final extraction pin's md5). The in-image assert's 24 markers each fired exactly once, TWICE — inside the docker build's RUN step and again in the post-build re-run on the image's own installed bytes — including the three NEW r418 route proofs (PUBLISH: the registry created on demand and shared by both kit namespaces; SHADOW: the from-ptr reconstruction gone from the installed bytes; HANDSHAKE: the real stock register path through the installed detector into the installed shadow's ptrs branch, byte-true with zero from-ptr reconstructions, the geometry mismatch refusing loudly, the unregistered fallback loud once); the kit read directly from the image at close-out (detector `56383217`, shadow `6c4dd9f4`, adapter `1c4ae5e9`). THE GATE SELF-TEST (the branch's fourth commit, `2ed392c2`): `tools/ar/r419_gate_selftest.py` — R419_GATES_OK (A 6 + B 7 + C 13 + the 56-snippet real-bash oracle; D 62 shipped runners silent / 3 arithmetic; E wired), its refusal arms reading the AS-RUN bytes so the rc=127 probe, the BUILT-death build and the strict-less ship are each refused in the words of their own rig failure; its first run found and fixed two real weaknesses in the mirror gate (a message that blamed the build; a set-level law that let ONE entrypoint-less transient through), the fix proven behavior-preserving by the byte-identical regeneration of the trio that built the image. Hygiene: NO engine boot, NO GPU, no arc image ever served — every transient CPU-only (`--network none`) and exited; W14 health-200 on identity `qwen3.8-flashnext` before the leg, between attempts, after it and at close-out; the foreign containers untouched; no restore owed; the rig holds the p74s image ungated (law 11 allows a candidate; the certificate is the cut); NO redaction owed (every bank member scanned by byte for both address classes, identity strings and CR bytes — zero). The champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx — no env change; this leg booted no engine). Honest scope: the engine-side proof that the fix holds live — strided advanced indexing on the XPU device, the score-level identity contract, the verdict on the three r418 hypotheses — is ALL the r420 re-leg on THIS image. NEXT: r420 — the live cell-C re-leg on p74s: the regenerated FM overlay (the new detector pin; the FM readback through the REGISTERED view — the r416 FM3 twin reads RED over a fixed pool because its own readback view is the stride-blind one) + the derived runner (from the banked r394i as-run, the r409b derivation law): the churn cell, the score-level identity contract, the MTP acceptance discriminator, the EXTHR pattern fix, the UNREGISTERED-fallback ABSENCE gate -> the frozen-snapshot compare -> the EXTHR window-accounting capture point + the MIX1 CPU-LRU class -> the per-lane LMC matrix (fp8/mxfp8/mxfp4/mxk8v4) -> the dense qwen3.8 churn-cell load proof -> the NEW gemma LMC leg -> the multimodal + compile-lane rungs -> P7.8 the faces battery (the pre-upgrade baseline) -> P8 the v0.33.0 base upgrade (P8.0-P8.6) -> P7.8b the professionalization sweep -> P7.9 cert (the WIDENED all-models precondition, ON THE UPGRADED BASE) -> P7.10 the docs-currency final phase (the LAST phase).
(r419) (2026-12-12)

**P7.7 r420 — THE LIVE CELL-C REGISTERED-READBACK RE-LEG ON p74s: THE SEAM PROVEN BYTE-TRUE LIVE — THE r394i BLIND SPOT CLOSED — AND THE COLLAPSE PERSISTING ON THE CLEAN SEAM (an honest RED, GATE_FAIL=4: two census false reds + two true reds)** (the qwen4-lane leg the r419 NEXT defined, run to its live verdict on `vllm-arc:v0.30.0-b70-p74s`; bank `results/2026-12-12-p77-r420-lmc-cellc/`, 144 SUMS members, tools commit `6f990c05`): THE SEAM VERDICT — the r418 fix proven LIVE on three readbacks that cannot agree with a misaddressed transfer: the STORE seam 714/714 bundles byte-true against the FROZEN pre-transfer snapshot (the r394i sporadic-EQ mystery CLOSED as the probe's own raced re-reads), the LOAD seam 22/22 fully clean (`reg=11/11 slice=11/11 fails=[]` — 20 block-0 + 2 block-196 loads, no from-ptr reconstruction on any line), the registry announce x2 at the TRUE strides (6893568, 512, 256, 1 vs the from-ptr pitch 589,824), zero unregistered fallbacks (H2 CONFIRMED), the seat at the INSTANCE attribute x3, the 2 non-clean lines = the offline N3b concurrent-writer class CAUGHT LIVE (one per rank, block 28, frozen=11/11 with both post-reads broken mid-sweep — the bundle byte-faithful at gather time, the probe's re-reads raced the churn engine; benign). THE TRUE REDS — (1) the MTP acceptance collapse PERSISTED on the fixed kit (p1 native 110/195 rate 0.5641 vs p2 loaded 0/1536: DEGENERATE) → with the seam byte-true this is a NEW NON-CORRUPTION class (the load path breaks the draft by a mechanism beyond the attn-pool bytes; H3 REFUTED; the idx tier rides the same loads at `attn=12672 idx=12672` x2 UNCOVERED, the mamba seed tier, the window accounting — all next-hunt candidates); (2) the score-level identity contract BROKEN over the byte-true seam (p1 coherent answer=1400 vs p2 SALAD nonascii=171 distinct=5 trans=24 answer=3, the 512-cap fired lmc=512 vs native=172) → the r409b consumer set RE-OPENS on real evidence. THE CENSUS DEFECT recorded honestly: the two FM gate FAILs are FALSE REDS — the derived runner's clean-count greps embed `nz=1` per-line but nz is a POPULATION non-vacuity term (the true counts: FM2 712/714, FM3 22/22; the census counted only the nz=1 subsets 344 and 2); the corrected census law recorded for every future FM-gated runner, landing in the next tracked generator per the r394i EXTHR precedent (NO re-leg). THE HONEST TWO-ATTEMPT RECORD: attempt 1 REFUSED at the runner's own offline-proof preflight (the vehicle gate held: no boot, no GPU, W14 already healthy; both FAILs proof-CHECK defects — T6c's reshape-copy control was contiguous, rebuilt as a transposed view; N4b's blind-load zero ignored the plan fill's own (74, 542) slot, re-measured against the pre-load count; proof 793a9efb -> c79136a8, runner re-derived 853123ab -> 78ed6fb4 via the tracked generator, the ship header corrected 43/43 -> 42 checks, the self-test green, the tools commit amended); attempt 2 the preflight GREEN 42/42 and the live leg to `R420_LMC_VERDICT RED GATE_FAIL=4 ... 2026-12-12T07:17:41Z` — the churn cell green end-to-end (316,888 -> 396,110 -> 402,566 tokens, 32 store events, the vacuity control 0, the retrieval x2 with the workers surviving). Hygiene: W14 health-200 + a real generation before, between, and after; the foreign containers untouched; zero oom/kernel faults; serveC_final.log redacted at BOTH classes pre-commit (8 main-LAN + 7 request-source — the class firing in a THIRD byte form this leg, a docker address-pool 10.x form, caught by the STAGED leak_sweep re-run; the born-pass lesson: scan with the sweep's full rfc1918 pattern, never the prior leg's pinned literals — `results/REDACTION-2026-12-12-p77-r420.md`); the champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx). NEXT: the p2-SALAD + DEGENERATE non-corruption hunt on THIS bank's evidence (the r409b consumer set re-opened; the idx/mamba-seed tier fidelity; the EXTHR window-accounting capture point + the MIX1 CPU-LRU class) -> the per-lane LMC matrix (fp8 / mxfp8 / mxfp4 / mxk8v4) -> the dense qwen3.8 churn-cell load proof -> the NEW gemma LMC leg -> the multimodal + compile-lane rungs -> P7.8 the faces battery (the pre-upgrade baseline) -> P8.0-P8.6 the v0.33.0 base upgrade -> P7.8b the professionalization sweep -> P7.9 cert (the WIDENED all-models precondition, ON THE UPGRADED BASE) -> P7.10 the docs-currency final phase (the LAST phase).
(r420) (2026-12-12)

**P7.7 r421 — THE WRONG-SLOT-PLAN DEFECT CONVICTED ON THE REAL SCHEDULER: THE REPLAY REPRODUCES THE LIVE LEG'S SLOT PLAN BLOCK FOR BLOCK, AND THE HANDOFF FIX MOVES EVERY EVENT TO THE REAL FA-GROUP ROWS** (`R421_SCHEDWALK_OK`, checks=64 fails=0, `DOCKER_RC=0`; the qwen4-lane p2-SALAD hunt the r420 NEXT defined, taken to the scheduler side and closed at the strongest level short of a live engine; bank `results/2026-12-12-p77-r421-sched-slotplan/`, 45 SUMS members, tools commit `d3c625c5`): THE CONVICTION — upstream v0.30.0's `generate_scheduler_kv_cache_config` flattens every `UniformTypeKVCacheSpecs` wrapper group to its FIRST per-layer spec, so the EngineCore-side config carries qwen4's group 5 as a bare idx spec and the installed adapter's scheduler-role walk leaves `_fa_group_idx` at 0 (a MAMBA GDN group-0 tracker table) with `_attn_block_size` None — the slot formula `tracker.allocated_block_ids[attn_group_idx][w] * bs + off` reads the WRONG TABLE: of 368 attention events per rank 174 landed on the request's mamba group-0 rows and 194 on the null block 0, NOT ONE on a real fa-group block (two-sided against the tracker copy and the manager's live table), and the stores and loads were mutually inconsistent (pass-1 chunk 6 stored FROM block 29, pass-2 chunk 6 loaded INTO block 0). THE ABSOLUTE IDENTITY — the REAL wheel `AsyncScheduler` replayed offline over the banked r420 request stream (a CPU transient on `vllm-arc:v0.30.0-b70-p74s`; two faked seats, the worker output and the lookup client) reproduces the live bank's ABSOLUTE block labels: 368 events per rank, every family, TP0 == TP1, block for block, deterministic; the oracle DERIVED from the r420 bank's own capture lines (D1-D8; the 27 churn requests share ONE signature and carry 27 DISTINCT absolute plans — control B, one drifted label, passes every signature gate and fails only the absolute one). THE FIX — the NEW wheel hook `sched_kv_config_handoff.py` attaches the ORIGINAL unflattened worker config to the scheduler config as `arc_worker_kv_cache_config` (the upstream flatten left standing; NOT a backport of `43c1db8c`), the adapter's scheduler-role walk reads it (fail-loud at boot on the unhooked flatten): all 368 events on the request's REAL fa-group blocks, ZERO null events, the mamba plans and the lookup-client call sequences byte-identical pre/post fix, and across the two replays the manager allocated the SAME blocks — the fix changes only WHICH TABLE the slot formula reads. EIGHT LAWS convicted by their own banked failed runs (the lookup-miss class law: a fake lookup miss is `0`, never `None`; the tracker-vs-manager table law; the nested-quote rc vacuity — `RUN_RC=0` vacuous on the 4 logs carrying it, `DOCKER_RC` captured by the SHIPPED launcher and proven by a `DOCKER_RC=1` control). THE HONEST RECORD — 24 logs banked, a14 at 17:48Z the run of record on the committed proof bytes; five corrections of the record (r420's "new non-corruption class" now LOCATED in the scheduler-side slot plan — the r409b consumer set re-opens or closes on the live leg over a correct plan); the hook attaches on EVERY model, so the dense and gemma walk lines are gated at r422. Hygiene: NO engine boot, NO GPU, no image built; W14 health-200 + a real generation before, between and after; the foreign containers untouched; the 28 rig-sourced captured files born-clean; the champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx). NEXT: r422 — the image carrying the fix (the r419 pattern) + the live cell-C re-leg with the fix's gates (the hook PRESENCE lines, the walk `source=handoff` line, the fail-loud and unregistered-fallback ABSENCE gates, the FM overlay under the corrected census law, no null-block attention label, the identity contract pass-2 vs pass-1, the MTP acceptance discriminator, the EXTHR pattern) + the dense-lane walk-line gate -> the per-lane LMC matrix (fp8 / mxfp8 / mxfp4 / mxk8v4) -> the dense qwen3.8 churn-cell load proof -> the NEW gemma LMC leg -> the multimodal + compile-lane rungs -> P7.8 the faces battery (the pre-upgrade baseline) -> P8.0-P8.6 the v0.33.0 base upgrade -> P7.8b the professionalization sweep -> P7.9 cert (the WIDENED all-models precondition, ON THE UPGRADED BASE) -> P7.10 the docs-currency final phase (the LAST phase).
(r421) (2026-12-12)

**P7.7 r422 — THE p74t R421-FIX CANDIDATE IMAGE BUILT GREEN ON THE SECOND SHIP: EVERY TEXT GATE WAS GREEN AND TWO OF THREE TOOLS DID NOT PARSE — CAUGHT BEFORE THE FIRST ssh** (the validation image carrying the r421 wrong-slot-plan fix on the p74s base — the improvement-convergence law: the live cell-C re-leg must run on the kit that fixes the slot-plan defect the r421 leg convicted; bank `results/2026-12-12-p77-r422-p74t-build/`, 58 SUMS members): THE IMAGE — `vllm-arc:v0.30.0-b70-p74t` = p74s + the **3-FILE** overlay of the **fad813da** content commit (the r421 adapter `49f4d10b`, the NEW wheel hook `sched_kv_config_handoff.py` `83b4baa1`, the platform `6dc9ad4b` with its 11-entry `_WHEEL_HOOKS` census); the detector + the shadow BYTE-IDENTICAL to the p74s bytes (INHERITED 8); image id `sha256:654c3551...`, 185 layers; manifest parent p74s 0646e706 + grandparent p74r 166e69b8 + great-grandparent p74q 5b724a4f + great-great-grandparent p74p c95a9744; **`R422_DONE 2026-12-12T22:40:34Z`**, `p74t_fork_sha=fad813dae7e9aa82b0123c46dc614f4a6b6a99f3`, `p74t_built_by=r422`; **WORKING CANDIDATE, not a certificate** — law 11, the WIDENED all-models precondition stands; THE TWO-SHIP RECORD — ship attempt 1 (the `d32e3b39` trio, 22:04:23Z) printed its two local gates GREEN and died at `line 730: syntax error near unexpected token 'poll'` BEFORE its first ssh, the rig verified untouched; `bash -n` over the trio: ship rc=2 at 730, build rc=2 at 85, probe rc=0 — four dropped slice heads (two fatal by remainder: a dropped COMMENT header leaves its ` (...` continuation unquoted), the build's masked third defect, the one-backslash-short tail, and NO parse gate (the name census is blind to quote parity); the fix `5ab272a8` (+328/-52; probe `30b20239`, assert `a354e09c` and slice `74cf3e5b` UNCHANGED; EXACTLY five changed lines, the diffs banked); an operator invocation error between the ships (the bare host as `ARC_RIG` where the tool documents the user-at-host form — ssh refused the local username at the tool's first ssh, rc=255, nothing changed on the rig; NOT a tool defect, the log banked redacted); ship attempt 2 GREEN -> the pre-build probe GREEN -> the build GREEN; THE STRUCTURAL CLOSURE (the generator's `main()` steps 5f / 5g, each refusing BEFORE the first tool is written): `slice_with_head` (a carry re-emits its own first line BY CONSTRUCTION), `_head_gate` (THE READER LAW + THE CENSUS OF THE CENSUS read off the file's own AST + THE COUNT), `_parse_gate` (`bash -n` over the exact bytes about to be written, through an ABSOLUTE bash path); THE GATE SELF-TEST — `R422_GATES_OK` (A 6 + B 7 + C 13 + F 7 + G 3 + H 12 + the 56-snippet oracle; D 69 parse-swept; E over the 9 gates): H7-H11 on the REAL attempt-1 bytes incl. the two INDEPENDENCE arms, and THE LOADER DEFECT the re-run itself caught (the mutated-generator arm got its sibling mutation's BYTECODE through a path loader's (mtime, size)-keyed cache and passed VACUOUS — fixed by `compile()` + `exec()` over the mutated text); THE LAW-9 SLIP, RECORDED — the first form of the fix commit (`0b18b711`) tracked three bank files ahead of any manifest and its feature-branch push was CHAINED after `check_currency` in one command (STALE printed, the push went out ungated — the private origin feature branch only; nothing reached main or github); corrected before anything else moved (the bank held outside the tree under an md5 manifest, `check_currency` exit 0 proven ON ITS OWN, the lease push replacing the stale-form commit); two structural causes: the bank bytes entered the index before their manifest, and the evidence-count claims count directories ON DISK; **THE LAW-9 GUARD, DELIVERED — `tools/ar/r422_land_gated.py`, THE GATED LANDING** (the plan's r422 commitment): the landing recipe as a tracked tool — every stage (`push-branch`, `pr`, `merge`, `verify`, `sync-main`, `delete-branch`) runs the standing gate trio THROUGH THE TOOL and refuses on any non-zero rc OR a success marker absent from the gate's own output BEFORE a remote is contacted, the trio re-run between the two remotes (never remembered); NO SHELL anywhere — git and gh reached through argv lists, the two shell gates through an ABSOLUTE bash path (the bare-bash law) — so no quoting layer sits between the message file and the merge; the squash form with the explicit `--body ""` and `--match-head-commit`, behind the three-way subject sha256 proof (the message file == the branch commit's subject == what a native program receives as argv) and in front of THE LANDED GATE (ONE non-empty line, ZERO trailers, the subject sha256, the tree, the attribution markers, the commit identity continuity with the parent landing); a tree with uncommitted bytes is REFUSED, never auto-stashed; `--selftest` = `R422_LAND_SELFTEST_OK` 41 arms in throwaway sandboxes (two bare remotes + a fake gh: the happy path including the 504 class, and every refusal arm — a failing gate stops the stage before any remote is contacted, a lane moved past the PR head, the seventh trap, a changed committer identity, the message law; the record identity-free and LF-only by construction, banked at `gates/gates_land_selftest.txt` with the tool byte-identical at `closeout_tools/`); the REAL wiring proven on this mid-flight tree before any remote (`R422_LAND_GATES_REFUSED GATE_FAIL check_currency rc=1` — exactly the state in which this leg's hand-built push went out); its first real use is this lane's own landing (a commit cannot carry the record of its own merge — the r423 write-up carries the stage log); **A RECORD CORRECTION — the r421 landing (the plan's second r422 commitment, carried here)**: `fad813da` (PR #408) is NOT the subject-only form — 5 non-empty lines: the subject (byte-identical), GitHub's server-default squash body (the two-commit list and a rule) and the auto-appended `Co-authored-by` trailer for the unlinked author email (ZERO harness markers; the tree exact); the cause: the merge command rebuilt from a compacted summary that had dropped the explicit `--body ""` (the six `--body ""` landings `02c2bddf` / `ab33ff3d` / `5a5026b3` / `0646e706` / `fdc42cab` / `52e7f74a` are subject-only; never an identity effect); dispositioned accept-and-record (main is PR-protected; the auto-appended-trailer class already sits on main: `166e69b8` r412 PR #398 and `c95a9744` r394e+r407 PR #390, 2 non-empty lines each); the tool's landed gate refuses this class mechanically (the selftest's seventh-trap arm); THE NEEDLE SET — DERIVED NOT ASSERTED (the r397 law): `tools/ar/r422_derive_needles.py` against FOUR generations, **410 pins = 383 positive + 27 stale GONE** (adapter 237, hook 37, platform 24, detector 47, shadow 38; GONE adapter 17 incl. the retired FLATTENED-config walk loop + detector 9 + shadow 1), THE TWO-READER LAW (lines vs occurrences, both numbers per pin, 0 divergences), the diff-accounting identity against `git numstat`, 8 cross-file wiring laws, the stale-image refusal two-sided (p74q 120 + 7 + 5, p74r 102 + 7 + 4, p74s 67 + 7 + 1, p74t 0 / 0 / 0); THE RIG PHASE — the **32-marker** in-image assert each once, THREE times (the pre-build probe on the base + the read-only overlay, the docker RUN step 62.1 s, the post-build re-run on the image's own installed bytes; `CENSUS_OK` x3): BYTES / INHERITED / KIT_FORM / AST / the ten ordering chains incl. the NEW `P74T_R421_ORDER_OK` / PYCOMPILE / ITEMSIZE / REGISTRATION / ADAPTER / IMPORT / DETECTOR / the three r418 route proofs / IDXDTYPE / **the seven handoff slice gates** (`R422_HANDOFFPROOF_OK markers=7 checks=47 fails=0`) / IMAGE_ASSERTS; the front gates `R422_STAGE_OK` -> `R422_BASE_ERA_OK` (the base holds the CONVICTED bytes) -> `R422_PROBE_GATE_OK` -> the staged-context 410-check preflight (die-only) -> `R422_INSTALLED_KIT_OK` -> `R422_INSTALLED_ASSERT_OK` -> `R422_IMAGE_OK`; Hygiene — NO container stopped or started (CPU-only `--network none` transients), NO engine boot, NO GPU; W14 health-200 on identity + a real generation before (22:34:12Z) and after (22:43:38Z), the foreign containers untouched — honest scope: NO between-step census was taken (queued); one redaction owed (`results/REDACTION-2026-12-12-p77-r422.md`), every other member scanned by byte; the deriver / generator re-run oracle 12 / 12 + 4 / 4 byte-identical; no restore owed (the rig never served an arc image; it holds p74t ungated — law 11 allows a candidate). The champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx — no env change; this leg booted no engine). Honest scope: this leg proved the KIT'S BYTES on the image, never the engine-side effect; two prose imprecisions ride the image's manifest FILE ("99 lines" vs `wc -l` 98; "the 410 pins ... + the 27 stale"), recorded and NOT patched to keep the tracked tools the tools that cut the image. NEXT: the LIVE cell-C re-leg on THIS image (r423) — the PRESENCE gates (`arc r421: generate_scheduler_kv_cache_config wrapped` + `LMCache scheduler walk source=handoff (fa_gidx=5 fa_gidxs=[5] idx_layers=11)` in the EngineCore process only) + the ABSENCE gates (the r421 fail-loud ValueError, the r418 unregistered-fallback line, any `wheel hook ... FAILED` line) + the FM overlay through the REGISTERED view + no null-block attention label + the score-level identity contract + the MTP acceptance discriminator + the EXTHR pattern -> the frozen-snapshot compare -> the per-lane LMC matrix -> the dense qwen3.8 churn-cell load proof -> the NEW gemma LMC leg -> the multimodal + compile-lane rungs -> P7.8 the faces battery (the pre-upgrade baseline) -> P8 the v0.33.0 base upgrade -> P7.8b the professionalization sweep -> P7.9 cert (the WIDENED all-models precondition, ON THE UPGRADED BASE) -> P7.10 the docs-currency final phase (the LAST phase); plus the generator-law backlog (derived prose numbers, the staged-context pass marker, a safe launch-line hint) and the between-step W14 census.
(r422) (2026-12-13)

## Improvement-lane status

Prefill: the in-scope ledger was CLOSED at P6.4x — every device slice
dispositioned by measurement (GEMM 39.7 %, the fastest on-image route
deployed, ~99 % of the per-card dense ceiling; allreduce ~30 %
(quantized e4m3 wire available opt-in at 1.65× the dominant AR, 82 %
of the measured wire floor); FA ~20 % (ESIMD v2 ceiling-bound at
0.33× stock); GDN ~5 %, norms/act ~5 %, host path clean;
cross-stream AR∥GEMM co-tenancy closed measured — the device
time-slices the two kernel families, overlap slower than serial at
every k on both wires); transport proven clean (direct P2P,
10.23 GB/s D2D). P6.49 then found and closed the one subsequent
≥ 10 % lever: the fp8-KV lane's prefill quadratic ran b ~ 2× the MX
class (r296 burst fits), root-caused to the in-kernel fp8 dtype path
of the paged-fp8 flash walk (r297/r298 — conversion-bound, the Xe2
no-native-FP8-dot law; the A/B measured fp8 over the whole MX
continuation pipeline at 1.90–1.93× with paging free), and closed by
the certified opt-in override (r299: TTFT −23.3 % at 131072, b ratio
0.55, the linear term preserved). The override's residual —
b 1.6140e-9 vs the MX class 1.47–1.53e-9, the torch-op pre-stage
(`.to()` materialize + `_descale` muls + concat) vs the MX lanes'
fused Triton dequant — is **CLOSED-DEFERRED (arithmetic)**: the
recoverable gap is a 2.60 % ceiling at 131072 (1.96 s of 75.42 s),
1.60 % at 65536, 0.88 % at 32768, 0.26 % at 8192 — zero on decode,
zero on every non-continuation shape, zero on all default lanes —
against the cost of a new Triton kernel under the oracle laws + a
fast-cycle convergence leg + another full certification cycle; the
r298 A/B bounds the fused floor at the MX class (the fused pre-stages
measured 1.1% of lane cost — fusing reaches the class, cannot pass
it). Reopen trigger: the override lane becomes a DEFAULT posture,
or a bundle of pre-stage + other fp8-lane items reaching ≥ 5 %
together. **No remaining lawful lever ≥ 10 %**; residual headroom
bounded ≤1–2 % class. The W4A8 activation lane (phase 5, the last
open quant lane) then closed ARITHMETICALLY on Xe2 — r292 pinned the
custom-kernel ceiling rate-free at ≤ 0.78 % decode / exactly 0
prefill against the strictly-positive conversion tax, so no kernel
was ever built (the r252 e2e domination verdict holds; reopen only
on a native Xe2 W4A8 kernel class change). Decode: the MX KV hunt
idles on closed channels — engine-shape (no new lineage),
workload-shape (all face classes measured), counters (the acceptance
channel closed by r238); reopening requires a NEW channel. The one
such channel tried since — the MTP-acceptance × KV-K precision
hybrid (phase 4, P6.50/P6.51) — measured EMPTY by the r291 decisive
probe: V byte-identical at every n1 face, K byte-identical at the
cleanest face, the K-at-fp8 + V-at-e2m1 lever gains nothing, mxfp4
KV dominant at every measured operating point (r289 framed the
pool-vs-acceptance tradeoff the probe decided). Measurements:
[`PERFORMANCE-arc.md`](PERFORMANCE-arc.md); route-by-route closure
history: [`../CHANGELOG.md`](../CHANGELOG.md) (per-phase entries).

**P7.7 r423 — THE LIVE CELL-C RE-LEG ON p74t WITH THE r421 FIX'S GATES: THE WRONG-SLOT-PLAN DEFECT FIXED LIVE — THE SEAM ALL-CLEAN, ZERO NULL-BLOCK LABELS — AND THE IDENTITY CONTRACT STILL BROKEN IN A NEW CLASS — AN HONEST RED, GATE_FAIL=1** (`R423_LMC_VERDICT RED` 2026-12-13T02:31:46Z; the leg the r422 close-out's own NEXT defined, FIRST-ATTEMPT END-TO-END — the first first-attempt leg since r413; bank `results/2026-12-13-p77-r423-lmc-cellc/`, 150 SUMS members + the bank-time two-reader recount RECOUNT_OK terms=42 fails=0; tools commit `6c117052`): the qwen4 lane `qwen4-35b-a3b-fp8` at the cell-A posture ARC_SPEC=3 kv=fp8_e4m3 idx=fp8 on `vllm-arc:v0.30.0-b70-p74t` (the r422 build @ fad813da; the installed kit re-proven in-image at preflight — the fixed adapter 49f4d10b + the r421 wheel hook 83b4baa1 + the platform 6dc9ad4b + the r418 detector 56383217 + the r418 shadow 6c4dd9f4 + the HMA connector 8348b5bb), the r420 probe overlay on the container-layer bind (ZERO serve delta), the champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx; no env, no engine bytes). **THE FIX PROVEN AT THE LIVE SEAM** — the boot census `walk_handoff=1 wrap=4 hook_ok=4 hook_failed=0 hybrid_prefix=0` the moment the boot went healthy, and the gated census `hook_ok=4 wrap=4 walk=1 walk_total=1 walk_enginecore=1 source_fallback=0 hybrid_ok=3 hybrid_prefix=0 idx11=3 idx22=0 raise=0 hook_failed=0 attach_failed=0`: `R423_C_R421HOOK_OK` + `R423_C_R421WALK_OK` (the scheduler-role walk read the worker-config handoff — `walk source=handoff (fa_gidx=5 fa_gidxs=[5] idx_layers=11)`, the REAL full-attention group, the selector the slot formula reads — exactly once, on the `(EngineCore pid=719)` line) + `R423_C_R421QUIET_OK` (all six pre-fix absences); the LABEL half of the defect GONE under the corrected census law's first live application — `fm_census fm2=714 seam=714 clean=714 concurrent_writer=0 nz=714 nullblk=0 fm3=22 clean3=22 nz3=22 nullblk3=0`: ZERO null-block labels across 714 store + 22 load transfers where the r420 bank carried 368/714 + 20/22, EVERY transfer non-vacuous (nz=1 x714/x22) where the r420 corrected-census read nz=346/2, the r420 N3B concurrent-writer class did NOT fire — `R423_C_FM2_OK` + `R423_C_FM3_OK` (the live XPU proof of strided advanced indexing, all 22 loads clean AND non-vacuous) + `R423_C_FMREG_OK` (the registry announce x2 at the TRUE strides (6893568, 512, 256, 1)) + `R423_C_UNREGISTERED_QUIET`; the churn cell green end-to-end (pool 316,888 + cumulative 402,566 tokens both byte-equal the r420 bank; 30 store events through the repaired walk, ZERO native-phase loads, the retrieval fired x2 with the workers surviving — the r394e death site passed again, every load idx==attn, the seat at the INSTANCE attribute x3). **THE MTP COLLAPSE GONE** — `R423_C_MTPACC_OK class=RECOVERED`: p1 native 276-of-504 rate 0.5476, p2 loaded 386-of-393 rate 0.9822 (the r420 0-of-1536 collapse did not reproduce — consistent with the wrong-slot-plan cause, ONE leg); the honest cross-read recorded UNPROVEN: a 0.98 loaded rate ABOVE native is exactly what a repetition collapse produces, and this leg's p2 output IS one — the r424 discriminator adds the coherent-output guard. **THE FAIL — the score-level identity contract** (`R423_A_CHURNSCORE: FAIL`, `contract=BROKEN`, the single gate fail): p1 native COHERENT (`answer=1401`, the known answer, completion 443) vs p2 loaded `"2" + "0" x 511` — a degenerate uniform repetition, the 512-cap fired (`p2_ct=512`), classified coherent by the byte-classifier (all-ASCII — the classifier's repetition blind spot recorded). **THE RED'S TIGHTENED BOUND** — with the slot plan FIXED, the addressing EXACT, the seam byte-true on three readbacks and the seat at the live route, the corruption sits PAST the entire transfer-and-addressing stack the probe instruments: either the ONE unproven link (the object-identity round trip — retrieved content == stored content per request lineage; the probe proves each seam against its own sides, never stored==retrieved across the external store) or a consumer-side KV-consumption mechanism beyond the slot plan (the r409b set re-opened on real evidence; the all-zeros answer is consistent with attention reading UNIFORM content — a wrong-object load the leading hypothesis). **THE TOOLING** — the tracked self-test `R423_GATES_OK: A 139 + B 12 + C 18 + D 6 + E 55 + F 11` gated the set BEFORE the rig (its real-bank arm runs the extracted gate slices over the REAL r420 bank corpus and asserts the corrected census convicts it numerically — nullblk=368/20, nz=346/2), and its own oracle corrected THREE author want-cells before any rig byte moved (the derived-never-asserted law applied to the author too); the bank-time two-reader recount re-derived every census term from the bank bytes through BOTH readers — real `grep -c` over the pattern bytes through a PATTERN FILE (the recount's own first two drafts caught by its own oracle: a python `re.compile` of a grep BRE is a different language — it drifted the literal-paren patterns and crashed on the unbalanced one; and a subprocess argv element loses the backslashes of short patterns to the MSYS argv mangling — `\[fm2\]` arrived as the char class `[fm2]` counting 2108 lines while every space-bearing pattern survived) and the python occurrence reader with re.M — RECOUNT_OK terms=42 fails=0, both corpora agreeing, zero post-census drift. **THE r422 LANDING STAGE LOG (carried here — a commit cannot carry the record of its own merge)**: the r422 branch landed through `tools/ar/r422_land_gated.py` — the stages push-branch -> pr -> merge -> verify -> sync-main -> delete-branch each through the standing gate trio (R422_LAND_GATES_OK 3/3), PR **#409** MERGED 2026-12-13T00:08:23Z -> the squash commit `1afca72a` (subject-only, ZERO trailers, empty body — the landed gate's refusal class held, the seventh clean subject-only landing), both remotes pushed, the branch deleted. Hygiene: NO oom lines, NO kernel faults; W14 stopped 02:07:13Z for the leg's own port and restored CLEAN at close-out (the EXIT trap: W14_HEALTH_OK 02:36:13Z on identity qwen3.8-flashnext, one real generation, W14_FINAL rc=0); the foreign containers untouched; the rig never left on an arc image; p74t remains a WORKING CANDIDATE, UNGATED (law 11 — the WIDENED all-models precondition stands); ONE born-dirty file (serveC_final.log: the main-LAN rig form x8 -> `<rig-addr>` + the request-source docker-pool form x7 -> `<rig-addr2>`) byte-exact perl redaction BEFORE the first commit under the sweep's full rfc1918 pattern (results/REDACTION-2026-12-13-p77-r423.md). NEXT: r424 — the content round-trip identity gate (stored-object == retrieved-object hash per request lineage, the one unproven link) + the coherent-guard MTP discriminator + the dense qwen3.8 + gemma walk-line gate on p74t (the hook attaches on EVERY model — never assumed) -> the frozen-snapshot compare -> the EXTHR window-accounting capture point + the MIX1 CPU-LRU class (this leg banked `cellC_churn/mix1_probe.json` — armed) -> the per-lane LMC matrix (fp8 / mxfp8 / mxfp4 / mxk8v4) -> the dense qwen3.8 churn-cell load proof -> the NEW gemma LMC leg -> the multimodal + compile-lane rungs -> P7.8 the faces battery -> P8.0-P8.6 the v0.33.0 base upgrade -> P7.8b the professionalization sweep -> P7.9 cert (the WIDENED all-models precondition, ON THE UPGRADED BASE) -> P7.10 the docs-currency final phase (the LAST phase).
(r423) (2026-12-13)

**P7.7 r424 — THE CONTENT ROUND-TRIP IDENTITY GATE LIVE ON p74t: THE STORE PROVEN IDENTITY — AND TWO HONEST FAILS, A READER CLASS AND A CAP — AN HONEST RED, GATE_FAIL=2** (`R424_LMC_VERDICT RED` 2026-12-13T07:35:04Z; the leg the r423 NEXT defined, FIRST-ATTEMPT END-TO-END, the second consecutive; bank `results/2026-12-13-p77-r424-lmc-cellc/`, 160 SUMS members + the bank-time two-reader recount RECOUNT_OK terms=87 fails=0; tools commit `fdba0ef0`): the qwen4 lane `qwen4-35b-a3b-fp8` at the cell-A posture ARC_SPEC=3 kv=fp8_e4m3 idx=fp8 on `vllm-arc:v0.30.0-b70-p74t` (the r422 build @ fad813da; the installed kit re-proven in-image at preflight — the fixed adapter 49f4d10b + the r421 wheel hook 83b4baa1 + the platform 6dc9ad4b + the r418 detector 56383217 + the shadow 6c4dd9f4 + the HMA connector 8348b5bb), the r424 round-trip registry overlay at the INSTANCE seat (ZERO serve delta), the champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx; no env, no engine bytes). **THE ONE UNPROVEN LINK CLOSED AT THE STORE** — `R424_C_RTCOUNT_OK` (store=714_of_714_fm2, load=22_of_22_fm3, zero uncounted — the identity verdict non-vacuous by construction) + `R424_C_RTMISS_OK` — THE CONTENT ROUND TRIP IS IDENTITY: hit=25344 of rows=25344 over 22 load events, miss=0, off_miss=0, zero_hit=0 of zero_stored=0 — every loaded row a row this worker stored, non-vacuous at every level; THE EXTERNAL STORE HANDED BACK WHAT IT WAS GIVEN, per process. **FAIL 1 — the lineage reader's zero-count-bound class** (`R424_C_RTLINE: FAIL`, lineage=UNREADABLE — a READER defect, never an engine defect): the armed window's lo bound is taken BEFORE pass 1 — a LEGITIMATE zero (`rt_drain_lo stores=0 polls=4 drain=idle`) — but the bound file is built with `sort | uniq -c`, and uniq -c prints NOTHING for a count of zero: the empty bound file left `win[0]=None`, firing unread x22 + wnobound x2. NOT ONE substantive term failed (p1=25344 nonp1=0, smin=7 smax=17, early=0 late=0, seq_bad=0, sig=1 — the identity evidence complete in the as-run line); THE CORRECTED LAW (the r420 corrected-census precedent — fixed forward in the NEXT tracked generator, NO re-leg): an absent bound ROW is the count 0 it represents, the armed-set equality the cross-check; the banked recount's reader B reads the same bytes **lineage=IDENTITY, wbad=0, unread=0**, every content term identical across both readers. **FAIL 2 — the contract cap** (`R424_A_CHURNSCORE: FAIL`, contract=BROKEN): BOTH passes at the 512 cap (native=512 lmc=512), the classifier's answer term the LAST digit-run of each CAPPED tail (p1 ...1399, p2 mid-JSON at item 18) while BOTH records STATE the known answer (`churn_known_answer_1400: native=1 lmc=1` — the r409b greedy-divergence level) and p2 is coherent NON-repetitive — the class CHANGED from r423's uniform-repetition corruption to correct-but-capped; the answer-term recorded as a classifier blind spot over capped tails (the stated-answer form lands in the next generator), the cap term fired honestly (a capped completion is not a clean identity proof), and the probe's cap headroom joins the next generator round. **THE MTP RECOVERED ON A CLEAN OUTPUT** — `R424_C_MTPACC_OK class=RECOVERED` behind `rep_guard class=CLEAN` (p1_dom=0.0145 p1_zr=0.5054, p2_dom=0.0306 p2_zr=0.3642): p1 native 317-of-597 rate 0.5310, p2 loaded 338-of-525 rate 0.6438, ratio 1.2125 — NOT inflated; the coherent-output guard's FIRST LIVE APPLICATION (the r423 0.98-on-repetition class did not reproduce; the r420 0-of-1536 collapse did not reproduce — ONE leg). **EVERY OTHER GATE CLASS GREEN** — the r421 fix carried (hook_ok=4 wrap=4; the walk source=handoff fa_gidx=5 idx_layers=11 exactly once in the EngineCore; the six absences quiet), the seam under the corrected census (fm2 714/714 clean non-vacuous ZERO null-blocks, concurrent_writer=0; fm3 22/22 clean AND non-vacuous; FMREG x2 at the TRUE strides; UNREGISTERED quiet; the INSTANCE seat x3), the churn cell green end-to-end (pool 316,888 + cumulative 402,566 byte-equal the r420/r423 banks again; 30 stores, ZERO native-phase loads, the retrieval x2 with the workers surviving — the r394e death site a third time — every load idx==attn; EXTHR 2.9%), the presence gates (kvfmt/strided x2, form x2, xfer x2, seeddrop/seedguard quiet). **THE RECORD CORRECTIONS** — the hypotheses-ledger RTV arm routed FOREIGN-LINEAGE (its text asserts nonp1 > 0 — wrong for the UNREADABLE class; a routing defect, the rt_lineage line the record of authority), the classifier answer term (above), the probe cap headroom (above). **THE r423 LANDING STAGE LOG (carried here)** — the r423 branch landed through `tools/ar/r422_land_gated.py`: the stages push-branch -> pr -> merge -> verify -> sync-main -> delete-branch each through the standing gate trio (R422_LAND_GATES_OK 3/3), PR **#411** MERGED 2026-12-13T03:16:39Z -> the squash commit `69549343` (ONE non-empty line, ZERO trailers — the landed gate's refusal class held), both remotes pushed (origin + github main both at `69549343`), the branch deleted on both remotes and locally. **THE RECOUNT** — every census term re-derived through BOTH readers, the four embedded readers extracted and executed VERBATIM each byte-identical to its banked markers line, THE LINEAGE PAIR (reader A the as-run UNREADABLE record, reader B the corrected-law IDENTITY), the recount's own six reader defects caught by its own oracle pre-green. Hygiene: NO oom lines, NO kernel faults; W14 stopped 07:09:48Z for the leg's own port and restored CLEAN at close-out (W14_STALE_BATON_DIRS_REMOVED=0, W14_HEALTH_OK 07:39:31Z, one real generation, W14_FINAL rc=0, W14_RESTORE rc=0 07:39:38Z); the foreign containers untouched; the rig never left on an arc image; p74t remains a WORKING CANDIDATE, UNGATED (law 11 — the WIDENED all-models precondition stands); ONE born-dirty file (serveC_final.log: the rig form x15 -> `<rig-addr>` + the request-source docker-pool form x7 -> `<rig-addr2>`) byte-exact perl redaction BEFORE the first commit under the sweep's full rfc1918 pattern (results/REDACTION-2026-12-13-p77-r424.md), every other member born clean. NEXT: r425 — the tracked-generator fix round carrying the four record corrections (the zero-count-bound reader law, the ledger UNREADABLE arm, the stated-answer classifier term, the probe cap headroom) + the dense qwen3.8 and gemma walk-line gates on p74t (the unconditional-hook forward gate, the r421 KNOWN LIMIT closed properly) -> the frozen-snapshot compare -> the EXTHR window-accounting capture point + the MIX1 CPU-LRU class (armed: the r423-banked mix1_probe.json) -> the per-lane LMC matrix (fp8 / mxfp8 / mxfp4 / mxk8v4) -> the dense qwen3.8 churn-cell load proof -> the NEW gemma LMC leg -> the multimodal + compile-lane rungs -> P7.8 the faces battery -> P8.0-P8.6 the v0.33.0 base upgrade -> P7.8b the professionalization sweep -> P7.9 cert (the WIDENED all-models precondition, ON THE UPGRADED BASE) -> P7.10 the docs-currency final phase (the LAST phase).
(r424) (2026-12-13)


**P7.7 r425 — THE THREE-CELL VEHICLE ON p74t: THE TRACKED-GENERATOR FIX ROUND PROVEN LIVE + THE LAUNCH-CHAIN FIX PROVEN LIVE + ONE HONEST FAIL THAT CONVICTS THE ORACLE, GATE_FAIL=1** (R425_LMC_VERDICT RED 2026-12-13T14:58:27Z; bank `results/2026-12-13-p77-r425-lmc-cells/`, 598 SUMS members + the bank-time two-reader recount RECOUNT_OK terms=189 fails=0; tools commits `dda52052` + `970d96f3`): THE r424 LANDING STAGE LOG (a commit cannot carry the record of its own merge): PR #412 -> squash 941a0791 MERGED 2026-12-13T08:33:24Z, subject-only ZERO trailers (verified), pushed to BOTH remotes, branch deleted everywhere, the gated landing's own gates GREEN 3/3. The leg the r424 NEXT defined: the fix round (the zero-count-bound reader law shipped IN the lineage reader, the ledger UNREADABLE arm, the stated-answer classifier term, PROBE_CAP 512 -> 1024) + the TWO NEW WALK-LINE CELLS (cell D the dense `qwen3.8-27b-fp8` at the r417 control posture, cell E `gemma4-31b` at the certified LMC-off r301 GEMMA_NAT posture) alongside the cell-C re-run — THE LEG RAN LIVE TWICE: attempt 1 RED GATE_FAIL=21 = ONE launch-chain defect (a blank line inside the env-prefix backslash continuation made env-with-no-command PRINT the environment — the serve script ran BARE at script defaults: the BASE image, the arc-test name, the wrong model on BOTH cells, cell E never saw gemma, graph=0, the runner polling containers that never existed; the orphaned-env dump printed SSH_CONNECTION/SSH_CLIENT — a third redaction class), THE LAUNCH-CHAIN FIX committed `dda52052` (no trailing newline on the @@D_POST@@/@@E_POST@@ substitutions — the chain reaches bash as ONE logical command; the re-derived needles pinned runner 1890fdaab535ebe58355d03bc313b044 + ship 0ba04dca9813e57efd374672b010d419; THE LAUNCH-CHAIN LAW in selftest arm G 18: the blank-line continuation scan + the extracted D + E chains EXECUTED in real bash against a stub serve script, the arm catching its own harness leak before green), the re-leg proving it LIVE (both cells on `vllm-arc:v0.30.0-b70-p74t` under `arc-p74t` with their true models, graph=1, spec=3 D / spec=0 E) — the qwen4 lane `qwen4-35b-a3b-fp8` at the cell-A posture ARC_SPEC=3 kv=fp8_e4m3 idx=fp8 (the installed kit re-proven in-image: the fixed adapter 49f4d10b + the r421 wheel hook 83b4baa1 + the platform 6dc9ad4b + the r418 detector 56383217 + the r418 transfer shadow 6c4dd9f4 + the HMA connector 8348b5bb). **THE FIX-ROUND READERS, PROVEN LIVE:** `R425_C_RTLINE_OK` — IDENTITY at the armed tier BYTE-IDENTICAL: `window=1068:0-20,962:0-20 sig=1 loads=22 hits=25344 p1=25344 nonp1=0 smin=7 smax=17 early=0 late=0 wbad=0 seq_bad=0 unread=0 zdef=2 lineage=IDENTITY` — the zero-count law shipped IN the reader (the armed window's EMPTY lo bound reads as the count 0 it represents, `zdef=2` the two legitimate-0 lo bounds) — THE r424 FAIL 1 CLOSED AT THE SOURCE; the r424 CROSS-READ: the fixed reader over the r424 bank's own five rt files reads IDENTITY (window=1074:0-20,962:0-20) with every content term equal to the r424 banked line's own while the banked line itself keeps its as-run UNREADABLE record (wbad=2 unread=22) — BOTH readings banked side by side; `R425_C_MTPACC_OK` class=RECOVERED ON CLEAN OUTPUTS: p1 native 347-of-642 rate 0.5405 vs p2 loaded 226-of-492 rate 0.4593, ratio 0.8499, with the coherent-guard discriminator LIVE (rep_guard class=CLEAN p1_dom=0.0133 p1_zr=0.4883 p2_dom=0.0170 p2_zr=0.5457 — the r424 UNPROVEN flag settled: a RECOVERED ratio over coherent non-repetitive outputs); the PROBE-CAP HEADROOM: both passes at their own finish stop (native 558 / lmc 390), NEITHER at the 1024 cap — the r424 FAIL 2 class closed at the source, the answer terms read COMPLETED tails; the STORES1 temporal->content law recorded (the pass-1 SpecDecoding timestamp span 14:22:07 -> 14:23:27 holds exactly 30 Stored lines: 18x1152 + 4x4608 + 4x6912 + 4x8064; whole-log 472). **CELL C GREEN EVERYWHERE EXCEPT THE ONE CONTRACT:** fm2=714 clean non-vacuous ZERO null-blocks concurrent_writer=0, fm3=22/22, FMREG x2 at the TRUE strides (6893568, 512, 256, 1), UNREGISTERED quiet, the r421 slot-plan fix holding (hook_4 wrap_4 walk_1 exactly once on the EngineCore), the INSTANCE seat x3, KVF/FORM/XFER 2/2/2, SEEDDROP 0, the churn clock byte-equal the r420/r423/r424 banks (pool 316,888, target 396,110, cumulative 402,566), 30 store events, ZERO native-phase loads, the retrieval fired x2 with the workers surviving (the r394e death site a THIRD time), 2 load events both attn=12672 idx=12672, coverage 0.8487, EXTHR recorded as the engine cumulative rate only (4 nonzero lifetime lines, all 2.9%, never cost evidence). **THE SINGLE FAIL — `R425_A_CHURNSCORE: FAIL` cause=answer-split — THE ORACLE, NOT THE LANE:** p1 (native, ct 558, finish stop) answer=1001 stated=1001 vs p2 (loaded, ct 390, finish stop) answer=1400 stated=1400, both coherent (rep 0.013/0.488, 0.017/0.546, class CLEAN), neither capped — the contract honestly stays RED (answer identity is the term), but the recount needles CONVICT THE NATIVE PASS: the p1 text carries hotel-1000-1565 x3 and mike-1399-3347 x0 (it stopped reading at manifest entry 1000, stated 1001) while the p2 text carries mike-1399-3347 x2 and states 1400 — CORRECT, the known answer — THE LOADED PATH READ MORE OF THE MANIFEST THAN NATIVE ON IDENTICAL PROMPT+SEED; the dense CHURND witness (cell D, ct 163, finish stop) makes the SAME initial 0..1000 read, VERIFIES via mike-1399-3347 and SELF-CORRECTS to 1400 (ends `= 1400.`) — the misread an ORACLE-MODE artifact, not a lane defect; **THE ORACLE-TERM INSTABILITY RECORD** (the recount cross-leg table): native answered 1401 (r423) / 1399-at-the-512-cap (r424) / 1001 (both r425 attempts), loaded answered the 2200..0 uniform repetition (r423) / 18-at-cap (r424) / 9583-on-repetition (attempt 1) / 1400 CORRECT (re-leg) — across four legs the two passes never agreed and every disagreement has a different class: THE ORACLE ITSELF IS THE UNSTABLE TERM; the table also RECORDED the r423 class delta the r425 rep arm catches (banked coherent vs REPETITION re-derived, rep 0.988, on the prior bank's own bytes). **CELLS D + E GREEN (the r422 unconditional-hook forward gate):** cell D hook_ok=4 wrap=4 walk=1 walk_enginecore=1 hybrid_ok=3 idx_any=0 (the dense lane's own idx term honestly 0), 20 store lines, ZERO load events, live, the battery 3 PROMPT_OK + 3 PROMPT_FULL LP_NAN 0; cell E hook_ok=4 wrap=4 walk_total=0 (the hook ATTACHES, the walk line HONESTLY ABSENT — the gemma architecture produces no handoff walk), lmc_0 mx_0 skin_1, live, 3 PROMPT_OK — the hook attaches on EVERY model; the probe-manifest pair: the banked churn_probe.json sha256 a3f4c317... == the builder EXTRACTED VERBATIM and executed == the pin, 112 corpus members, the four sentinels (juliet-0-429 / quebec-999-9666 / hotel-1000-1565 / mike-1399-3347). **THE BANK-TIME TWO-READER RECOUNT (RECOUNT_OK terms=189 fails=0):** every census term re-derived through BOTH readers (grep -c over PATTERN FILE bytes + the python occurrence reader), the field sums through the extracted awk + an independent regex reader, the embedded readers (rt_lineage, mtp_class, rep_guard, the churn classifier with its rc=1 exit protocol) executed VERBATIM byte-identical each with an independent twin — the LINEAGE PAIR the centerpiece; the recount's own reader defects caught by its own oracle PRE-GREEN (the awk -v form, THE CENSUS-NOTE LAW: a trailing prose note restating a key would clobber the real term, THE TAG-IS-THE-PREFIX law: the reader embeds its tag argv as its own line prefix, the five-segment class line, the cap word-boundary, the dmesg bracket-timestamp form, the r423 answer equality — the apparent length drift was terminal wrapping); the as-run gate-selftest md5 divergence RECORDED never failed (as-run 038af5fc... == pin; tracked ba0bf035... == the post-leg B-pin re-derivation, tools commit `970d96f3` carries it; the selftest GREEN post-pin: R425_GATES_OK A 49 + B 16 + C 28 + D 19 + E 71 + F 13 + G 18). Hygiene: **THE W14 OUTAGE banked honestly** — the longest of the P7 lane, 4724 s = 78 min 44 s (stopped 14:08:12Z for the leg port; the trap restore launched the W14 serve 7 s after the arc kill, memory free 43 MiB both cards, 86 s later the xe driver reset the BLITTER engine on BOTH cards — dmesg banked: b1:00.0 guc_id=17 at 698617.669512 + da:00.0 guc_id=22 at 698618.638523, both engine_class=bcs with coredumps — both workers then waited forever in the MTP draft-model weight load, py-spy banked: weight_loader x2 + load_eagle_model x2 + vocab_parallel_embedding.py:507 x2, the 840 s budget expiring W14_RESTORE_FAIL 15:12:35Z; the manual retry CLEAN 15:22:36Z -> HEALTH_OK 15:26:56Z on identity qwen3.8-flashnext + one real generation + W14_FINAL rc=0; the recipe re-run W14_ALREADY_HEALTHY 15:49:10Z SMOKE_RC=0); **THE r262 HARDENING from the post-mortem (`970d96f3`)**: three guards each validated by the bank — the ENGINE-SETTLE wait 240 s (memory-free is not quiescence, a SIGKILL frees VRAM at once while the driver cleanup lands later — observed 86 s after the kill), the BOOT-STALL fast-fail 420 s (the new `r425_w14_bootgap_census.py` over 89 banked healthy boots puts the largest legitimate intra-boot silence at 116 s median 61 s, STALL is 3.6x that, ALL five stall bands 120/240/300/420/600 land 0 of 89 — the failed restore did NOT die of a slow boot), ONE RETRY (a stall restarts the container and boots once more); every restore records its kernel window (dmesg_new + W14_KERNEL_EVENTS); the seams' only setter `r425_w14_restore_selftest.sh` (R425_W14RESTORE_SELFTEST_OK arms=57); born redaction the heaviest bank of the lane: EIGHT files three classes (the main-LAN rig form 268 -> `<rig-addr>`, the docker-pool form 280 -> `<rig-addr2>`, the SSH-client form 4 -> `<client-addr>` — attempt 1's orphaned-env dump) byte-exact perl BEFORE the first commit (results/REDACTION-2026-12-13-p77-r425.md), the re-sweep zero matches, loopback 175 retained; NO oom, NO kernel faults (both scan files banked EMPTY); the foreign containers untouched; the arc container killed at close-out (kill 14:58:26 -> die 14:58:27 -> destroy 14:58:27, the events banked); the rig left on the W14 incumbent; the champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx); p74t remains a WORKING CANDIDATE, UNGATED (law 11, the WIDENED all-models precondition stands). NEXT: r426 — THE ORACLE-STABILITY ROUND (the native-oracle control legs + the robust-answer battery: multi-seed, the answer term from a majority over coherent completions, never a single native read) + the adapter chunk-accounting question (11 slabs per tier for a 14,931-token prompt) + the trap-grep additions (ENGINE_SETTLE | BOOT_STALL | KERNEL_EVENTS | ATTEMPT) -> the frozen-snapshot compare -> the EXTHR window-accounting capture point + the MIX1 CPU-LRU class -> the per-lane LMC matrix (fp8 / mxfp8 / mxfp4 / mxk8v4) -> the dense qwen3.8 churn-cell load proof -> the NEW gemma LMC leg -> the multimodal + compile-lane rungs -> P7.8 the faces battery (the pre-upgrade baseline) -> P8.0-P8.6 the v0.33.0 base upgrade -> P7.8b the professionalization sweep -> P7.9 cert (the WIDENED all-models precondition, ON THE UPGRADED BASE) -> P7.10 the docs-currency final phase (the LAST phase)
(r425) (2026-12-13)


**P7.7 r426 — THE ORACLE-STABILITY ROUND: THE ORACLE CONVICTED NONDETERMINISTIC AT THE SOURCE (CELL F, THE LMC-OFF CONTROL) + THE ROBUST MAJORITY 1400 ON EVERY POPULATION + THE CHUNK-PLAN ANSWER — AND ONE HONEST FAIL: THE LOADED SIDE CARRIED TWO DEGENERATE COMPLETIONS WHERE THE NATIVE SIDE CARRIED NONE, GATE_FAIL=1** (R426_ORACLE_VERDICT RED 2026-12-14T01:08:27Z; bank `results/2026-12-14-p77-r426-oracle-stab/`, 299 SUMS members + the bank-time two-reader recount RECOUNT_OK terms=347 fails=0; tools commit `490fa733`): THE r425 LANDING STAGE LOG (carried here — a commit cannot carry the record of its own merge): PR #413 -> squash 2160702a MERGED 2026-12-13T18:26:40Z, subject-only ZERO trailers (verified), pushed to BOTH remotes, branch deleted everywhere, the gated landing's own gates GREEN 3/3. The leg the r425 NEXT defined — the native-oracle control legs + the robust-answer battery + the adapter chunk-accounting question + the trap-grep additions (ENGINE_SETTLE | BOOT_STALL | KERNEL_EVENTS | ATTEMPT) — on the qwen4 lane `qwen4-35b-a3b-fp8` at the cell-A posture ARC_SPEC=3 kv=fp8_e4m3 idx=fp8 on `vllm-arc:v0.30.0-b70-p74t` (the installed kit re-proven in-image: R426_MANIFEST_OK — the fixed adapter 49f4d10b + the r421 wheel hook 83b4baa1 + the platform 6dc9ad4b + the r418 detector 56383217 + the r418 transfer shadow 6c4dd9f4 + the HMA connector 8348b5bb), the champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx; no env, no engine bytes). **THE FIRST-CALL SHIP/LAUNCH RECORD:** the ship GREEN on its first call (R426_SHIP_MD5_OK — five files, every pin verified on both sides: the overlay 7efb846e + the r416 control eb7a5415 + the r420 proof c79136a8 + the rt proof 069a8539 + the runner 431d86cc), the launch its own separate ssh call (the ssh-ship-race law), R426_LMC_BEGIN 00:02:24Z on the first poll — THE FIRST SINGLE-PASS LEG OF THE P7 LANE SINCE r423 (no attempt-1/attempt-2 record, both boots first-attempt; both offline proofs green on the leg's first preflight run R420_PROBEPROOF_OK 42/0 + R424_RTPROOF_OK 33/0). **THE ORACLE INSTABILITY, PROVEN AT THE SOURCE — CELL F, THE LMC-OFF CONTROL** (`ARC_LMC=0`, NO probe overlay): warm=NONDET/22 — the same greedy request, the same boot, LMCache OFF: F0 answered **1001** (ct 383, finish stop), F0b (the request re-sent) answered **1400** (ct 387, finish stop), the completions diverging at token 22 — the instability survives the removal of every LMCache byte: it is the engine's own nondeterminism; **F0's completion is BYTE-IDENTICAL to cell C's P1** (ids_md5 136a65fbc913 AND text_md5 2fa1e600775a36a4f1050d2926bb516a, both banks equal — the r425/r426 P1 1001 read is not an LMCache artifact and not noise: the engine's 1001 sample path is BIT-REPRODUCIBLE across boots and lanes); salt=NONDET/1 (F0 vs the cold recompute F1=1400), xboot=NONDET/1, cellc_greedy=NONDET/1 (cell C's own greedy natives P1 N1 N2 N3 diverge among themselves at the first token); **THE ROBUST ANSWER STABLE AT 1400 ON EVERY POPULATION**: the natives maj=1400 voters=10 (known 9; P1's 1001 the single minority, L2 the loaded-greedy twin of the same minority read), the loaded maj=1400 voters=8, cell F majority=1400 voters=8, cellc_maj=1400 — the r425 fix PROVEN, the single-read answer term (the r423/r424/r425 A_CHURNSCORE instability) retired; `cellF_lmcoff: connector_lines=0 stored_lines=0 load_events=0 mx_lines=0` — every term ZERO under ARC_LMC=0, the control honest (R426_F_LMCOFF_OK + the F posture/skin/hook/quiet/native gates green). **THE CHUNK-PLAN ANSWER — N STORED = THE CHUNK SIZE:** THE T==N LAW proven through a GNU grep BRE BACK-REFERENCE (`Stored \([0-9][0-9]*\) out of total \1 tokens`): the back-reference count == the plain Stored count == the python pairwise count over all three serve logs — 472 (serveC_final) / 708 (serveC_afterbat) / 0 (serveF, the LMC-off control carries no store lines at all); THE PASS-1 WINDOW EXACT (`chunk_gate pre=EXACT win=EXACT pre_stored=10 win_stored=20 stores1=30 s1eq=1`, R426_A_P1WINDOW_OK): the reader's own chunk plan, P=1152 B=8192 k-set [11] — twelve whole prompt pages (13,824) + a partial page (1,107 tokens, 45 free), the first prefill batch B//P = 7 pages = 8064, the prefix cut stands the last whole page alone = 4608 + 1152, one decode-driven chunk (free=45 <= ct=383) = 1152, the size sum 14976 = (14931//1152 + 1) x 1152 per worker x2 = the 20 lines, the 10 pre-churn warm stores + the 20 window stores == the banked churn_pass1_store_lines=30; the loaded windows read idx{13824:1,1152:1} — the whole pages + ONE page (the prefix served from the store), the natives the cold shape {8064, 4608, 1152, 1152}; THE LOAD BOUNDARY — `chunk_load loads=2 ks=11 loadbad=0 cls=EXACT allowed=[11]`: every fired load event attn == idx == 12672 = 11 pages x 1152 (R426_A_CHUNKLOAD_OK — the deepest boundary at which the probe's chunk plan banks a mamba object, the joint lookup's answer), R426_A_LOADEQ_OK, R426_A_CHURNLOAD_OK (the retrieval fired x2, the workers surviving the r394e death site), R426_A_LOADVACUITY_OK; THE WARM-TRIGGER ACCOUNTING CLOSED: the afterbat file's 708 Stored lines = 472 before the first battery mark + 236 == the sum of the 19 battery windows' stored counts (the P1/P2 windows sit before the first mark, inside the warm count), per-worker parity 354/354, ZERO lagged spans escaped the flush. **THE ONE HONEST FAIL — `R426_BAT_CONTRACT: FAIL` (BROKEN-DEGENERATE, deg_n=0 / deg_l=2):** the robust contract (the KNOWN answer 1400 must hold on BOTH sides as the MAJORITY over coherent completions, and the DEGENERATE count must not be a loaded-side monopoly) honestly stayed RED — L4 (greedy-loaded, finish length, cls=repetition dom=0.01 zr=0.0647) and LS2 (sampled-loaded, finish length, cls=repetition dom=0.2008 zr=0.0205, a digit-salad tail), every other loaded record coherent, the natives ZERO degenerates in their whole 10-record greedy population; the honest cross-read recorded not gated (the covariates R426_BAT_NATIVE_DET / R426_BAT_LOADED_DET RECORDED: nat_det / ld_det / x_det all NONDET fd=1 — the greedy natives diverge at the first token among themselves): degenerates are NOT a loaded-side monopoly across the whole leg — cell F's FS3 (a SAMPLED NATIVE) went degenerate (999...9, dom=0.238), and FS1's capped coherent tail read 140 stated 140 — the loaded-vs-native degenerate RATES (2-of-11 vs 0-of-10 greedy) are a small-population comparison, the resolution battery (larger populations, the r427 round) the fix, the gate honestly RED until the loaded-greedy L4 class is isolated or shown to fire natively at the same rate. **THE CELL-C CENSUS CARRIED GREEN (the r425 record re-held):** fm2 714/714 clean non-vacuous ZERO null-blocks concurrent_writer=0, fm3 22/22, FMREG x2 at the TRUE strides, UNREGISTERED quiet, the r421 slot-plan fix holding (hook_4 wrap_4 walk_1 walk_enginecore_1), the INSTANCE seat x3, MTP class=RECOVERED p1 240-of-426 rate 0.5634 vs p2 239-of-456 rate 0.5241 ratio 0.9303 on CLEAN outputs (rep_guard class=CLEAN 0.0152/0.5050 0.0158/0.5239 — the coherent-guard discriminator live, the acceptance honestly NOT inflated), rt_census store=714_of_714_fm2 load=22_of_22_fm3 rows=25344 hit=25344 miss=0 zero_hit=0 lineage=IDENTITY, the churn clock byte-equal the prior banks (pool 316,888 / target 396,110 / cumulative 402,566, 30 stores, ZERO native-phase loads, the retrieval fired x2 with the workers surviving), KVF/FORM/XFER 2/2/2, SEEDDROP 0, EXTHR the engine cumulative only; the r426_hypotheses ledger: slot_plan=FIXED, round_trip=IDENTITY (SCOPE the armed TWO_HS attention tier only — the hunt moves to the idx/mamba tiers + the consumer side, the r409b set), identity_contract=OPEN. **THE BANK-TIME TWO-READER RECOUNT (RECOUNT_OK terms=347 fails=0), four modules** (the driver + cells 154 + battery 114 + chunk 79): Reader A real grep -c through PATTERN FILES, Reader B independent re-derivation (incl. the page-arithmetic twin for the chunk plan), the embedded readers (chunk_read, the oracle reader, rep_guard, mtp_class, the churn classifier) extracted from the AS-RUN runner bytes and EXECUTED VERBATIM each reproducing its banked line byte-identically, the as-run identity SIX files pinned THREE ways (the rig close-out record == the bank as_run copy == the tracked tree; the ship tool's own RUNNER_MD5 pin == the as-run runner); **THE NEW READER LAWS** this leg's own drafting defects forced, each caught by the recount's own oracle PRE-GREEN: THE DRIVE-COLON LAW (chunk_read parses argv by splitting on "=" then ":" — an absolute Windows path's `C:` splits it: verbatim re-execution runs over BANK-RELATIVE paths with cwd at the bank root), THE BARE-CR LINE LAW (the serve logs carry 221 bare-CR progress bytes — a universal-newline reader counts +216 phantom lines; every line-number twin reads the BYTES as wc -l does), THE CLASS-PREFIX CAPTURE LAW (the runner's `grep -o "class=[A-Z]*$"` captures WITH the class= prefix — the verdict reads `_mtp=class=RECOVERED` — while `RTLG_CLS=${RTLG#lineage=}` is STRIPPED: a verdict-term re-composer reads which form the runner used, never assumes one), THE LINE-HEAD WORD-BOUNDARY LAW (`rt_lineage` is also the head of `rt_lineage_lo` / `_hi` — the line fetch takes the head followed by a NON-WORD char); the verdict-line composition over all 41 census terms == the banked line byte-identical; the two text forms asserted both ways (the raw repr body vs the decoded text: len 988/1076, metrics 0.0152/0.5050 vs 0.0095/0.5172, both CLEAN); the lint round (UP031 x3 + E501 x3) fixed with OUTPUT BYTES IDENTICAL, the re-run cmp proof. Hygiene: **THE W14 CLOSE-OUT — the r425-hardened restore CLEAN ON ITS FIRST ATTEMPT** (stopped 00:03:16Z for the leg's own port; the trap fired at close-out — W14_ATTEMPT 1 01:08:28Z, GPU_MEM_BEFORE_BOOT 43 MiB both cards, W14_ENGINE_SETTLE 01:12:29Z since_restart=241s [the r425 bcs-reset guard: no boot inside 240 s of the restart — memory-free is not quiescence — held with a second to spare], W14_KERNEL_EVENTS n=0, W14_SERVE_LAUNCHED 01:12:29Z, W14_HEALTH_OK 01:17:12Z on identity qwen3.8-flashnext + one real generation, W14_FINAL rc=0, W14_RESTORE rc=0 01:17:18Z; THE OUTAGE 4436 s = 73 min 56 s, the shortest of the lane since r423; the evidence dir closeout/w14_restore_20261214_010827 byte-identical to the rig's own); NO oom, NO kernel faults; the foreign containers untouched; the arc container killed at close-out; the rig left on the W14 incumbent; born redaction NINE banked files two address classes (the main-LAN rig form 432 byte occurrences across 8 files + the request-source docker-pool form 434 across 8 — the heaviest member the trap restore's own posture capture serve_posture_before.log 365/364) byte-exact perl BEFORE the bank's first commit under the sweep's full rfc1918 pattern (results/REDACTION-2026-12-14-p77-r426.md), the re-sweep zero matches; the SSH-client class did not occur. p74t remains a WORKING CANDIDATE, UNGATED (law 11, the WIDENED all-models precondition stands). NEXT: r427 — the degenerate-rate resolution battery (larger populations on both sides: the loaded-greedy L4 repetition class isolated or shown to fire natively at the same rate; the FS3 sampled-native class in the population) + the r409b consumer-side hunt (the idx / mamba tiers' content mapping, the lookup key lineage, the attention-side row selection — the round-trip IDENTITY holds at the armed TWO_HS attention tier only) -> the frozen-snapshot compare -> the EXTHR window-accounting capture point + the MIX1 CPU-LRU class -> the per-lane LMC matrix (fp8 / mxfp8 / mxfp4 / mxk8v4) -> the dense qwen3.8 churn-cell load proof -> the NEW gemma LMC leg -> the multimodal + compile-lane rungs -> P7.8 the faces battery (the pre-upgrade baseline) -> P8.0-P8.6 the v0.33.0 base upgrade -> P7.8b the professionalization sweep -> P7.9 cert (the WIDENED all-models precondition, ON THE UPGRADED BASE) -> P7.10 the docs-currency final phase (the LAST phase)
(r426) (2026-12-14)

**P7.7 r427 — THE DEGENERATE-RATE RESOLUTION BATTERY v2 + THE MX CENSUS ON p74t: THE BATTERY CONTRACT GREEN (HELD-KNOWN — deg 2/17 vs 2/17, fisher_p 1.0; THE ISOLATION ARM REVERSED — 0/4 loaded vs 2/4 native; BOTH MAJORITIES 1400) + THE P1WINDOW DRIFT DECOMPOSED (THE DECODE-BOUNDARY MAMBA PAGE, A READER-MODEL GAP) + THE SIX MX FAILs = THE CENSUS LINE-FORM DEFECT (THE TRUE CENSUS RE-DERIVED: 1888 STORES / 504 LOADS, MISS 0, P1N 504/504 — AND THE MAM SEAT'S START GEOMETRY) — AN HONEST RED, GATE_FAIL=7** (R427_DEGRATE_VERDICT RED 2026-12-14T07:42:00Z; bank `results/2026-12-14-p77-r427-degrate-mxrt/`, 622 SUMS members + the bank-time two-reader recount RECOUNT_OK terms=386 fails=0 in five modules; tools commits `7b5724ca` + `cbe18e32`): THE r426 LANDING STAGE LOG (carried here — a commit cannot carry the record of its own merge): PR #414 -> squash 65ad3912 MERGED 2026-12-14T03:35:03Z, subject-only ZERO trailers (verified from the live record), pushed to BOTH remotes, branch deleted everywhere, the gated landing's own gates GREEN 3/3. The leg the r426 NEXT defined — the resolution battery on the qwen4 lane `qwen4-35b-a3b-fp8` at the cell-A posture ARC_SPEC=3 kv=fp8_e4m3 idx=fp8 on `vllm-arc:v0.30.0-b70-p74t` (the r426 cell-C leg carried verbatim), the champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx; no env change, no engine bytes changed). THE TWO-ATTEMPT RECORD: attempt 1 (R427_LMC_BEGIN 05:55:19Z) THE LAUNCH-CHAIN QUOTE RED — the preflights green, R427_C_BOOT_OK 05:57:09Z, then R427_C_IDENTITY: FAIL (the port's responder not this leg's own live EngineCore): the serve script on a mangled chain, the 'SP= seat an ODD 7-quote form (the current runner 6 — the selftest's quote law convicts the attempt-1 bytes alone, 1 vs 0, re-executed at bank time), twenty arms FAILed vacuously, the runner Terminated mid-battery, NO verdict line, NO W14 outage (W14_ALREADY_HEALTHY 06:15:03Z, W14_RESTORE rc=0 the last line); the fix `cbe18e32` (the quote fix, the verified W14 stop, the identity hard stop, the selftest arm G); the re-leg (R427_LMC_BEGIN 06:39:51Z) the ship GREEN on its first call (R427_SHIP_MD5_OK, 7 files), R427_W14_STOPPED 06:40:48Z verified, the three offline proofs green (PROBEPROOF + R424_RTPROOF 33/0 + MXPROOF 45/0), R427_C_BOOT_OK 06:54:33Z, R427_C_IDENTITY_OK — one boot, the verdict. THE BATTERY v2 GREEN — R427_BAT_CONTRACT: HELD-KNOWN (`parsed_n=21 parsed_l=21 fisher_n=17 fisher_l=17 iso_n=4 iso_l=4 deg_n=2 deg_l=2 iso_n_deg=2 iso_l_deg=0 fisher_p=1.0 iso_p=1.0 r426_l4=differ r426_ls2=differ nat_det=NONDET nat_fd=0 ld_det=NONDET ld_fd=1 x_det=NONDET x_fd=0 known_n=11 known_l=17 maj_n=1400 maj_l=1400 cap_n=13 cap_l=7 sigbad=0`): the rate term deg_n=2 (N4, N8) vs deg_l=2 (L2, L6) over the 17+17 Fisher population, fisher_p=1.0 — the r426 asymmetry did NOT survive a population built to see it, degenerates are not a loaded-side monopoly; THE ISOLATION ARM REVERSED THE SUSPICION — the four r426 degenerate-text repeats read iso_l_deg=0/4 LOADED against iso_n_deg=2/4 NATIVE (R2N, R3N), the two r426 degenerate texts NOT reproducing across boots (r426_l4=differ, r426_ls2=differ; this leg's L4 / LS2 602 / 801 tokens) — the degenerate class a per-sample greedy phenomenon, never a property of the loaded bytes; the answer term a majority (maj_n=1400 maj_l=1400; known_l=17 > known_n=11); the covariates recorded never gated (nat_det / ld_det / x_det all NONDET — the greedy natives diverge at the first token among themselves). THE P1WINDOW DRIFT — the seventh FAIL, a READER-MODEL GAP (`chunk_gate pre=EXACT win=DRIFT pre_stored=10 win_stored=22 stores1=32 s1eq=1`): the pass-1 window holds 22 Stored lines — eleven per worker (idx {8064, 4608, 1152, 1152} + attn the same + mam {1152 x 3}) where the plan model emits ten; the eleventh line is THE DECODE PAGE CROSSING (14931 + 469 = 15400 crosses the boundary at 14976 = 13 x 1152 — the mamba tier banks one more page during decode, mam_dec = 1 per worker, stored == 2 x (exp + mam_dec) == 22); pre=EXACT (the warm trigger DID flush), s1eq=1 (10 + 22 == 32 == churn_pass1_store_lines), THE BATTERY CONSERVATION LAW (serveC_final.log the pre-battery snapshot at 474 Stored lines == the warm trigger's stores_now=474; afterbat 970; 970 − 474 == 496 == the sum of the 40 battery windows' stores — ZERO battery stores outside the windows), T==N on every Stored line of both logs (474 + 970, zero mismatches), the 42-window twin (21 native plan-shape + 21 loaded retrieval-shape, loads==2), the mam tier the OFF-THREAD LAG PATH (the full plan + mam_dec law on the P1 flush container; ten tight windows hold timing stragglers) — the engine's store plan is exactly the plan plus the decode-boundary page, the READER the term lacking the mam_dec model (the r428 generator adds the decode term). THE SIX MX FAILs — THE CENSUS LINE-FORM DEFECT, AND THE TRUE CENSUS: R427_C_MXWRAP / MXARM / MXLOAD / MXP1 / MXVAC / MXPOS all routed on a shipped mx_gate line of zeros because `mx_census_all` tests `ln.startswith("[r427mx] store")` while the live registry lines carry the vLLM logger prefix (`(Worker_TP0 pid=963) [r427mx] store ...`) — the shipped census read ZERO from logs holding 2392 registry lines; THE ESCAPE ANALYSIS: the mx proof's own line-form arm passed because the offline harness prints BARE lines — the live logger-prefixed form was never exercised; THE BANK-TIME PROOF: the verbatim reader reproduces the zero-read byte-identically, THE ONE-LINE PREFIX FIX derived from the shipped body executes on the same inputs and reads the TRUE census — stores=1116 in the windows, loads=504, whole-log 1888 stores / 504 loads, wrap_installed=3 deferred=3 wfail=0 rtfail=0 — the prefix-tolerant twin re-derives it field by field over all 42 windows, the WHOLE-LOG LAWS holding on every line (the si/li counters per tier per worker monotone across the whole log: idx si 0–876 and mam si 0–66 per worker, 1754 + 134 == 1888; 504 loads = 462 idx + 42 mam); THE TRUE CENSUS `loaded_win_21_empty_0_loads_504_miss_0_posk_462_posm_42_posunk_0_p1n_504_nat_0_armed_idx_26_armed_mam_6_p2_24_24` — every one of the 504 loads a HIT (miss=0: the wrong-object class EMPTY at both connector seats), every one carried by an ARMED pass-1 store (p1n=504), the native windows load-free, P2 24/24; on the TRUE census seven of the eight gates hold — MXPOS alone FAILs on posm=42; THE MAM SEAT'S START GEOMETRY (a new finding): the posm population is exactly the mam tier — all 134 mam stores in the whole log carry start=0 (the MambaPageConnector store seat passes no chunk start) while every mam load carries the true chunk start 11520, each citing its digest's first store — pos=0 by construction, STRUCTURALLY unreadable at that seat, never a wrong-object defect; the idx tier fully green — 462 idx loads, every one pos=1 under its own chunk start: the key-lineage law HOLDS at the idx tier; the r428 restatement (the mam store seat passes or derives the true starts, or the gate scopes posm to the idx tier). THE CELL-C CENSUS CARRIED GREEN (the r426 record re-held): fm2 714/714 clean zero null-blocks concurrent_writer=0, fm3 22/22, FMREG x2 at the TRUE strides, the r421 slot-plan fix holding (hook_4 wrap_4 walk_1 walk_enginecore_1), the INSTANCE seat x3, MTP class=RECOVERED p1 278-of-570 rate 0.4877 vs p2 666-of-1080 rate 0.6167 ratio 1.2644 on CLEAN outputs (rep_guard class=CLEAN), `rt_census store=714_of_714_fm2 load=22_of_22_fm3 rows=25344 hit=25344 miss=0` lineage=IDENTITY (window 7-20 both workers, p1=25344 nonp1=0), chunk_load loads=2 ks=11 cls=EXACT (the retrieval fired x2, the workers surviving the r394e death site), the churn clock byte-equal the r420–r426 banks (pool 316,888 / target 396,110 / cumulative 402,566, 32 pass-1 store lines), KVF/FORM/XFER 2/2/2, SEEDDROP 0, EXTHR the engine cumulative only; the r427_hypotheses ledger: slot_plan=FIXED, round_trip=IDENTITY at the armed attention tier, the mx tier census the recorded line-form record. THE BANK-TIME TWO-READER RECOUNT (RECOUNT_OK terms=386 fails=0), five modules: Reader A real grep -c through PATTERN FILES, Reader B independent re-derivation, the embedded readers extracted from the AS-RUN runner bytes and EXECUTED VERBATIM (the v2 oracle reader, the chunk reader, the mx census, the quote law), the verdict line composed from the runner's RED template over the census terms BYTE-EQUAL to the banked line, the as-run identity EIGHT files pinned THREE ways; the recount's own drafting defects caught by its own oracle PRE-GREEN (the per-window si/li law — the counters are whole-log; the P2 all-pos law — the mam geometry; the compound threshold forms; the echo spellings; the MXV variable-map prefix; the caret-anchor-without-re.M trap twice; the chained-comparison trap; the set-iteration term order caught by a two-run byte compare); the lint round (UP030 x6) with the re-run proof. THE W14 CLOSE-OUT — THE r425 HARDENING VALIDATED LIVE: the incumbent stopped 06:40:48Z for the leg's port; the trap restore's W14_ATTEMPT 1 at 07:42:00Z (ENGINE_SETTLE 241 s >= 240), SERVE_LAUNCHED 07:46:01Z, W14_BOOT_STALL 07:54:47Z (the posture log silent 422 s > 420 s — hung, not slow: THE FIRST LIVE FIRING of the boot-stall fast-fail), KERNEL_EVENTS n=0, W14_ATTEMPT 2 (the ONE RETRY), ENGINE_SETTLE 241 s, HEALTH_OK 08:03:43Z on identity qwen3.8-flashnext + one real generation, W14_FINAL rc=0 + W14_RESTORE rc=0 08:03:49Z; THE OUTAGE 4975 s = 82 min 55 s (the restore's own span 1303 s, attempt 1 consuming 767 s) — the longest of the P7 lane, recorded honestly; NO oom, NO kernel faults; the foreign containers untouched; the arc container killed at close-out; the rig left on the W14 incumbent; born redaction TEN banked files two address classes (the main-LAN rig form 305 byte occurrences across 8 files + the request-source docker-pool form 297 across 7 — the heaviest member the trap restore's own posture capture serve_posture_before.log 232/227) byte-exact perl BEFORE the bank's first commit under the sweep's full rfc1918 pattern (results/REDACTION-2026-12-14-p77-r427.md), the re-sweep zero matches; THE COMPRESSED-TRANSPORT CLASS (new): the two transport archives of the pull carried the same raw bytes inside compressed members, invisible to both the sweep and a plain grep — removed after the extracted trees were proven complete against them. p74t remains a WORKING CANDIDATE, UNGATED (law 11, the WIDENED all-models precondition stands). NEXT: r428 — the generator fix round + re-leg (the mx census prefix fix paired with a proof arm that prints through the logger-prefixed form; the MXPOS restatement — the mam store seat's starts, or the idx-scoped posm; the chunk decode-boundary term; the retired stale texts) -> r429 the dtype-identity tag + the ladder -> r430 the qwen4 per-lane LMC matrix (fp8 / mxfp8 / mxfp4 / mxk8v4) -> r431 the NEW gemma LMC leg -> r432 the qwen3.8 MX-lane ladder re-proof -> the frozen-snapshot compare -> the EXTHR window-accounting capture point + the MIX1 CPU-LRU class -> the dense qwen3.8 churn-cell load proof -> the multimodal + compile-lane rungs -> P7.8 the faces battery (the pre-upgrade baseline) -> P8.0-P8.6 the v0.33.0 base upgrade -> P7.8b the professionalization sweep -> P7.9 cert (the WIDENED all-models precondition, ON THE UPGRADED BASE) -> P7.10 the docs-currency final phase (the LAST phase)
(r427) (2026-12-14)


**P7.7 r428 — THE GENERATOR FIX ROUND + THE MX CENSUS v2 RE-LEG ON p74t: ALL GREEN ON THE FIRST ATTEMPT, GATE_FAIL=0 — THE PREFIX LAW READS EVERY TAGGED LINE (pfx=4022 nopfx=0 stray=0 — THE NINTH GATE MXFORM; the r427 escape was 2392-of-2392 column-0 blind) + THE IDX-TIER KEY-LINEAGE LAW HELD WHOLE-LOG (posk_idx=462 posm_idx=0; the mam seat's start geometry RECORDED never gated) + THE CROSSING-STEP CLASS NAMED (cross=LAND — THE P1WINDOW EXACT, the r427 drift the reader-model gap it was) + THE BATTERY HELD-NONINF (BOTH SIDES COHERENT 1400, atcap 0, deg 2/17 vs 2/17)** (R428_GENFIX_VERDICT GREEN 2026-12-14T14:15:03Z; bank `results/2026-12-14-p77-r428-genfix-mxrt/`, 366 SUMS members + the bank-time two-reader recount RECOUNT_OK terms=377 fails=0 in FOUR modules; tools commit `b3e5925d`): THE r427 LANDING STAGE LOG (carried here — a commit cannot carry the record of its own merge): PR #415 -> squash `dafc9cfe` MERGED 2026-12-14T09:21:54Z, subject-only ZERO trailers (verified from the live record), pushed to BOTH remotes, branch deleted everywhere, the gated landing's own gates GREEN 3/3. The leg the r427 NEXT defined — the generator fix round + re-leg on the qwen4 lane `qwen4-35b-a3b-fp8` at the cell-A posture ARC_SPEC=3 kv=fp8_e4m3 idx=fp8 on `vllm-arc:v0.30.0-b70-p74t`, the champion posture unchanged throughout (the r370-established fp8 main-KV + the r372-established fp8 idx; no env change, no engine bytes changed). THE FIRST-ATTEMPT SINGLE-PASS RECORD — THE SECOND CONSECUTIVE: the ship GREEN on its first call (7 files, md5-verified both sides), the launch its own separate ssh call, R428_LMC_BEGIN 13:14:27Z on the first poll, one boot, the three offline proofs green on the leg's first preflight run (R420_PROBEPROOF_OK 42/0 + R424_RTPROOF_OK 33/0 + R428_MXPROOF_OK 52/0 — ARM T THE PREFIX COUPLING the new arm: the proof prints its own registry lines through the IMAGE'S OWN `_add_prefix` on a real file [plain / colored / bare] and reads them back through the extracted census, the r427 column-0 rule running beside as the blind control [0 of N]), 44 R428_ gate lines routed OK, ZERO FAIL arms, 70 GATE_FAIL increment sites — every one of the r427's seven FAILs resolved LIVE on this bank. THE MX CENSUS v2 — THE PREFIX LAW: the shipped census strips the `(<process> pid=<pid>) ` prefix ONCE per line (ANSI first) and accounts EVERY tagged line as pfx / nopfx / stray — THE ACCOUNTING LAW pfx + nopfx + stray == 4022 tagged lines over every file read (each window + the whole serve log: a window's lines read twice by construction), nopfx=0 (the bare offline-proof form), stray=0 — the silent-shortfall class CLOSED, gated by the ninth gate R428_C_MXFORM; the per-process prefix census EngineCore:2, Worker_TP0:2010, Worker_TP1:2010 over every file read, bnames the serve log's own (:1199); THE BLIND CONTROL reproduced beside it — the r427 column-0 rule reads 0 of the same 2394 registry lines; THE REAL-BANK PROOF — the same v2 census body over the r427 bank's OWN windows + serve log reads its whole registry (1888 stores / 504 loads, stray=0, lposki=462 lposmm=42, mam_s0=134, p2 24/24, the nine-gate conditions all holding over the control census) where that bank's own as-run reader banked lloads=0 lwin0=21; the whole-log laws clean — the tier split idx 1752 + mam 138 == 1890 stores, 462 + 42 == 504 loads, si/li monotone per tier and worker, the miss −1/0 forms, a hit naming its FIRST store, pos=1 under the first start. THE IDX-TIER KEY-LINEAGE LAW HELD WHOLE-LOG: all 462 idx loads stored under their OWN chunk start (posk_idx=462, posm_idx=0, posunk_idx=0 — MXPOS re-scoped to the idx tier, the r427 unreadable term answered); the mam seat's start geometry RECORDED never gated (R428_C_MXPOSMAM): mam stores start=0 138 start>0 0 whole-log while every mam load carries the true chunk start — pos=0 STRUCTURAL at that seat (the adapter's hashes-branch CUMULATIVE DUMMY span: `store(None, hashes=, offsets=, slot_mapping=dummy_slots)` and lmcache 0.5.6 `ChunkedTokenDatabase.process_tokens` yields start_idx=0 per (hash, offset) pair), never a wrong-object defect — the mamba key-lineage term r429's registry. THE CROSSING-STEP CLASS — the P1WINDOW GREEN: the reader's reference is plan + the decode-page crossing when the walk LANDS it exactly (cross=LAND this bank, SKIP the r426 bank — both EXACT, both legitimate; SPLIT / OTHER = DRIFT): `pre=EXACT win=EXACT cross=LAND pre_stored=10 win_stored=22 stores1=32 s1eq=1` — stored == 2 x (plan 10 + mam_dec 1) == 22, mam3=2 == 2 x mam_dec(14931, 432), extra/missing all 0; the chunk-load boundary EXACT (loads=2 ks=11, every load event attn == idx == 12672 = 11 x 1152) — the r427 seventh FAIL resolved as the reader-model gap it was. THE BATTERY v2 — R428_BAT_CONTRACT: HELD-NONINF (`battery_verdict contract=HELD-NONINF why=the_loaded_side_is_not_inferior_to_native_(majority_1400_vs_1400) parsed_n=21 parsed_l=21 fisher_n=17 fisher_l=17 iso_n=4 iso_l=4 deg_n=2 deg_l=2 iso_n_deg=1 iso_l_deg=1 fisher_p=1.0 iso_p=1.0 r426_l4=differ r426_ls2=differ nat_det=NONDET nat_fd=1 ld_det=NONDET ld_fd=1 x_det=NONDET x_fd=1 known_n=18 known_l=15 maj_n=1400 maj_l=1400 cap_n=9 cap_l=8 sigbad=0`): the r427 HELD-KNOWN verdict ascends its own ladder — no isolation conviction (iso 1/4 vs 1/4, p=1.0), no rate enrichment (2/17 vs 2/17, p=1.0), the loaded side NOT inferior (both coherent majorities the known answer 1400, both atcap=0 — the probe-cap class retired live, PROBE_CAP 1024 both passes finish stop), 21+21 parsed non-vacuous, zero signature violations, the two r426 degenerate texts (L4, LS2) not reproduced across boots (differ/differ), the greedy divergence recorded on every side (nat/ld/x all NONDET fd=1 — the r426 finding, held); the three battery texts the live record retired banked beside the old forms (ISOLATION-CONVICTED and its REVERSE — the r427 bank's iso_l_deg=0/4 vs iso_n_deg=2/4, degeneracy not a loaded-side monopoly; HELD-KNOWN — the known_n=18 >= known_l=15 term broke it). THE CELL-C CENSUS CARRIED GREEN (the r427 record re-held): fm2 714/714 clean non-vacuous ZERO null-blocks concurrent_writer=0, fm3 22/22, FMREG x2 at the TRUE strides (6893568, 512, 256, 1), UNREGISTERED quiet, the r421 slot-plan fix holding (hook_4 wrap_4, the walk exactly once on the EngineCore, hybrid_ok=3, idx11=3), the INSTANCE seat x3 (module=0 pending=0), MTP class=RECOVERED with rep_guard class=CLEAN (the coherent-guard discriminator live on clean outputs), `rt_census store=714_of_714_fm2 load=22_of_22_fm3 rows=25344 hit=25344 miss=0 zero_hit=0` — rt_lineage IDENTITY (the r425 zero-count law holding in the shipped reader), chunk_load loads=2 ks=11 cls=EXACT (the retrieval fired x2 with the workers surviving — the r394e death site), the churn clock byte-equal the r420–r427 banks (pool 316,888 / target 396,110 / cumulative 402,566), the conservation law 970 − 474 == 496 == the 40 marks windows, T==N over 474 + 970 Stored lines, KVF/FORM/XFER 2/2/2, SEEDDROP 0, SEEDGUARD 0, EXTHR the engine cumulative only, the hypotheses-ledger echo FIXED (the single lineage=IDENTITY term — the r427 cosmetic doubled form asserted both ways at bank time). THE BANK-TIME TWO-READER RECOUNT (RECOUNT_OK terms=377 fails=0), FOUR modules (the driver + cells + battery + chunk + mx — a first-attempt single-pass leg, no attempt-1 module): every census term re-derived from the bank's own bytes with the AS-RUN runner's own patterns, the provenance 3-way pins (the rig close-out record == the bank as_run_tools copy == the tracked tree, EIGHT files, plus the ship tool's own RUNNER_MD5=0ec9f8d8 pin), every embedded reader re-executed VERBATIM byte-identically (mtp_class, rep_guard, contract_class, rt_lineage, the oracle v2, chunk_read — pre / P1WIN / load / the 42 free windows, the 84-line bat/census.txt reproduced whole — and mx_census_all), the verdict line re-composed from the runner's own GREEN template over the census terms BYTE-EQUAL; the recount's own oracle caught its TWO twin-law drafting defects PRE-GREEN (the loaded-window shape law — the r427 module pinned the 13824+1152 pair as a constant, this bank honestly varies, LS6 holds the whole pages only: the law restated to its true form [idx == attn per worker, both workers symmetric, sizes in {13824, 1152}, loads == 2], verified over all 21; the mx_boot key-map inversion, fixed in place); recount.txt banked (406 lines), two consecutive runs byte-identical, ruff 0.17.5 All-checks-passed over the five recount modules. THE W14 CLOSE-OUT — CLEAN ON THE FIRST ATTEMPT: R428_W14_STOPPED 13:15:27Z (verified: no radiance-test process, host port 8000 unbound) for the leg's port; the trap restore at the verdict: W14_ATTEMPT 1 14:15:03Z, W14_ENGINE_SETTLE 241 s (the r425 bcs-reset guard held with a second to spare), KERNEL_EVENTS n=0, W14_HEALTH_OK 14:23:16Z on identity qwen3.8-flashnext + one real generation, W14_FINAL rc=0, W14_RESTORE rc=0 14:23:23Z; THE OUTAGE 4076 s = 67 min 56 s, all one clean attempt; NO oom, NO kernel faults; the foreign containers untouched; the arc container killed at close-out; the rig left on the W14 incumbent; born redaction NINE banked files two address classes (the main-LAN rig form 291 byte occurrences across 8 files + the request-source docker-pool form 287 across 9) byte-exact perl BEFORE the bank's first commit under the sweep's full rfc1918 pattern (results/REDACTION-2026-12-14-p77-r428.md), the re-sweep zero matches; THE COMPRESSED-TRANSPORT CLASS (held): the pull's two tgz transport archives carried the raw bytes inside compressed members, invisible to both the sweep and a plain grep — removed BOTH SIDES after the extracted trees were proven complete (326/326 + 11/11). p74t remains a WORKING CANDIDATE, UNGATED (law 11, the WIDENED all-models precondition stands). NEXT: r429 — the dtype-identity tag + the ladder (the mamba key-lineage registry, the MXPOSMAM record's own named successor term; the ARC_SNAP_PROBE mkl diagnostic) -> r430 the qwen4 per-lane LMC matrix (fp8 / mxfp8 / mxfp4 / mxk8v4) -> r431 the NEW gemma LMC leg -> r432 the qwen3.8 MX-lane ladder re-proof -> the frozen-snapshot compare -> the EXTHR window-accounting capture point + the MIX1 CPU-LRU class -> the dense qwen3.8 churn-cell load proof -> the multimodal + compile-lane rungs -> P7.8 the faces battery (the pre-upgrade baseline) -> P8.0-P8.6 the v0.33.0 base upgrade -> P7.8b the professionalization sweep -> P7.9 cert (the WIDENED all-models precondition, ON THE UPGRADED BASE) -> P7.10 the docs-currency final phase (the LAST phase)
(r428) (2026-12-14)


**P7.7 r429 — THE ENGINE KV-DTYPE IDENTITY TAG LADDER ON p74t: GREEN ON THE RE-LEG, GATE_FAIL=0 — EVERY KEY THROUGH EVERY SEAT CARRIED THE TAG (keys=6782 tagged=6782 untagged=0 lost=0, the whole-log funnel conviction; the cap ladder live 32/58/966/546 judged=1 rt=1, the byte round trip exact) + RUN1's ONE RED — THE ENGINE-CORE's STRUCTURALLY-DOOMED SEED WAITER (R429_TAG_WRAP seed_fail=1: the NOT-INSTALLED timeout 600 s after the EngineCore's deferred boot line while both workers installed seats=2) IDENTIFIED BY ROLE AT BOOT ON THE IMAGE'S OWN BYTES (docker run --network none: the worker graph never imports vllm.v1.engine.core), FIXED (arm the waiter only where the seed can appear; the EngineCore's deferred line its healthy terminal form; a broken worker still times out LOUD) + PROVEN LIVE (WRAP seed_fail=0, the EngineCore printed its terminal line, no waiter fired); the eight gates FORM pfx=16967 stray=0 / WRAP / ADAPTER nsigs=1 / TRUE engines=3 / KEYS / OPS 1278 kn=3391 / HITS 140 / CAPS all OK, 55 R429_ gate lines routed OK over 79 GATE_FAIL sites, ZERO FAIL arms; the cell-C census carried green (fm2 714/714, fm3 22/22, rt 25344-of-25344 IDENTITY, mx pfx_4018 stray_0, the battery HELD-NONINF, idv_HELD); the preflight bank all four proofs green in-image (TAGPROOF 53/0 at its full form, T6 + T7 the blind control); the launch-window truncation record (the re-leg's `> leg.log` redirect destroyed run1's log BEFORE the STALE_LEGDIR gate fired — the RED verdict + FAIL preserved from the transcript; the law: mv the prior dir aside BEFORE the redirect opens); two close-out defects fixed pre-commit (the found-set census missed L2.log's 7 pool lines — the post-add staged re-sweep caught them, redacted, a fresh full-dir census zero; the law: a close-out census is a full-dir grep); born redaction NINE files (109 across 8 + 112 across 8); the W14 close-outs clean (run1 HEALTH_OK 04:48:16Z the outage 4196 s; the re-leg HEALTH_OK 06:13:20Z the outage 4075 s, KERNEL_EVENTS n=0, W14_FINAL rc=0); the champion posture unchanged throughout — the r370-established fp8 main-KV + the r372-established fp8 idx; p74t remains a WORKING CANDIDATE, UNGATED — law 11; the qwen4 lane's FIRST full LMC leg GREEN; NEXT r430 the qwen4 per-lane LMC matrix**
(r429) (2026-12-15)
