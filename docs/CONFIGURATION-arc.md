# Configuration — vllm-arc certified posture (dual Intel Arc Pro B70, TP2)

How to run the certified configuration, and the recommended knob/param
settings. Semantics of every env/knob are in [`envs.md`](envs.md) (the
complete control surface + naming map); test definitions in
[`TESTING-arc.md`](TESTING-arc.md). The uniform boot interface is
`tools/serve_arc_b70.sh` — this document is the readable form of it.

## Image

| Item | Value |
|---|---|
| Image | `vllm-arc:v0.30.0-b70-cert32` — **the certified release**, tag `rel/v0.30.0-b70-cert32` (fork_sha 39302ee1: the r299 **fp8-KV continuation override** — `vllm_gaudi/xpu/patches/fp8_cont.py` (NEW: `Fp8ContAttentionBackend`/`Fp8ContAttentionImpl` subclassing the wheel FlashAttention backend; on the r298-proven continuation shape only — single-seq chunked prefill, plain causal, window-free, q_len ≥ 128 — it dequant-gathers the cached paged-fp8 prefix into fp16 via the engine's own view chain, rank-safe out-of-kernel `_descale`, concatenates the raw live chunk, dense-varlen flash `fa_version=2`; first chunk skips the pool read; decode + non-continuation calls inherit the wheel) + `vllm_gaudi/xpu/platform.py` routing fp8 to it ONLY under `ARC_FP8_CONT=1` (default = the pristine wheel routing, byte-for-byte the pre-override posture); TTFT −23.3 % at 131072, prefill quadratic b 2.9184e-9 → 1.6140e-9 (ratio 0.55 vs the MX class); the full patch lineage below is ACTIVE in this image — the r278 windowed-Triton MX-KV fix (`mx_kv/triton_mx_decode.py` d02d703e + `mx_kv/engine.py` 59ceed49), the r269 both-pool page-64 walk fix, the build34 arc7mx wheel with page-128 gemma geometry + the P-D LMCache×MX boot gate + the P-H2 packed-row interop fix; installed `.so` md5s asserted in-image — `libattn_kernels_xe_2` c20ca755…, `_vllm_fa2_C` 046e915e…, `libmqa_logits` 190e261e…; **certified KV-dtype decode posture on BOTH models**: `ARC_KVDTYPE={mxfp8,mxfp4,mxk8v4}` + `ARC_MXKV_NATIVE=1` — qwen (record, r234: mxfp4 five-face ITL 43.4/45.2/48.5/52.2/58.1 ms at 2/4/8/16/32K, fp8 ctrl 40.4/41.1/42.5) AND gemma (both MX-KV decode defects fixed; r280 battery: disc red=0 24/24 cells, LP_NAN=0, all three lanes GREEN under the g3 skin); all MX lanes LMCache-free — the combination is structurally refused by the engine (`ARC_LMC_MX_REFUSED`), ctrl keeps LMC-on; evidence `results/2026-12-01-p649-cert32-battery-r301/` (the cut-image twelve-leg battery) + `results/2026-12-01-p649-r303-t1census/` + `results/2026-12-01-p649-r304-amended-replay/` + the record legs; **recommended weights-quant decode posture (serve-line choice)**: `ARC_QUANT=mxfp4 ARC_MXFP4_MODE=w4a16 ARC_QUANTCFG='{"ignore":["*visual*","*linear_attn*","mtp.fc"]}' ARC_GMU=0.85 ARC_SPEC=3 ARC_FP8=0` = **103.4 tok/s @ 8K**, the best online-quant lane — MTP k3, the certified overall-best depth; deeper drafts measured and dropped, decision record in the CHANGELOG). Prior certified images (wheel shas, Dockerfile asserts, gate evidence): [`../CHANGELOG.md`](../CHANGELOG.md) |
| Manifest | `/etc/vllm-arc/IMAGE_MANIFEST` inside the image — fork SHA of record, wheel pins, dependency closure (`lmcache_closure=`), build host, and one description + `cert<N>_fork_sha` (+ wheel-sha/built) row set per release layered on it (current stamp: `cert32_fork_sha=39302ee15879b9b2a3c9ab860a22277f82cb751f`). The per-cert row inventory: [`../CHANGELOG.md`](../CHANGELOG.md) |
| Base | upstream vllm-gaudi v0.30.0 + pinned wheels (vllm 0.30.0+xpu, triton 3.7.2+xpu, lmcache 0.5.6+arc1; `vllm_xpu_kernels` 0.1.14.1 base, overlaid by the certified arc wheels — current `+arc7mx` build34, lineage + md5s in `external_patches/wheels.pins.md5`) |

Superseded images: every prior certified image is
superseded by cert32 and must never be presented as current; two early
images carry do-not-serve warnings (no `turboquant_*` dtypes on
cert6/cert7). The full lineage
table with per-image carried-content and evidence:
[`../CHANGELOG.md`](../CHANGELOG.md).

Verify before any leg: `docker run --rm --entrypoint bash <img> -c "cat
/etc/vllm-arc/IMAGE_MANIFEST"` and check `fork_sha` matches the tree you
built from (container-freshness law: a stale container silently runs old
code).

## Deploy — in execution order

The certified deployment is **three steps in this order**: boot the
container (Step 1), then serve with the environment chain and the CLI as
**one unit** (Step 2), then health-check (in Step 2). The serve CLI is
only certified with its 25-var environment exported first — Step 2
therefore ships env + CLI in a single script block, so the two can never
be separated by following the guide top to bottom.

### Step 1 — Boot the container (validated posture)

```bash
docker run -d --name arc-test \
  --privileged --network host --ipc host \
  --shm-size 16g \
  -v /models/qwen3.8-27b-fp8:/models/target:ro \
  -v /root/build/neo_cache:/root/.neo_cache \
  -v /root/build/triton_cache:/root/.triton_cache \
  -v /root/build/inductor_cache:/root/.inductor_cache \
  -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  --entrypoint /bin/bash vllm-arc:v0.30.0-b70-cert32 -c 'sleep infinity'
```

These are the validated boot bytes (rig `r46t_campaign.sh:54-63`,
`r42/r46_soak.sh:33-42`): `--shm-size 16g`, four mounts, and the two
boot-layer vars of the 25-var chain below (`:ro` on the model is the
read-only posture law — the leg scripts omit it, the law is stricter).
The optional chat-template mount (below) is added to this block only if
you use the template.

`--shm-size` is a tmpfs *ceiling*, not a reservation, and is
moot under `--ipc host` (host `/dev/shm` is used); the 16g ceiling
guards the private-IPC fallback, where small values ENOSPC-crash TP2
IPC buffers.

**Hardware floor**: the hard floor is the **GPUs** — dual B70
(31.9 GiB each, measured): ~27 G of fp8
weights split TP2 (≈ 13.5 GiB/card) plus KV/mamba/graph pools inside the
GMU-0.8 budget (0.8 × 31.9 ≈ 25.5 GiB/card) — the measured XPU KV pool
at MNBT 8192 is **400,739 tokens** (KV capacity tracks boot-day free
memory — the 405,491 figure in older tables was a campaign-day
state). At MNBT 16384: 332,629 tokens. Host RAM is not
gated by the cache:
`LMCACHE_MAX_LOCAL_CPU_SIZE=16` is a single *virtual* reservation —
one malloc wrapped by `torch.frombuffer`, first-touch physical pages,
evicted (lr_u) at the cap (wheel-verified:
`lmcache/v1/memory_management.py:593`; eager allocation is disabled
by the pinned-path law). Smaller hosts fit by scaling that one
env down — a ~100 G single mmap will not survive a small-RAM kernel's
overcommit heuristic at boot. Such postures are mechanically sound but
unvalidated; the certified legs ran on the rig class (dual B70, 377 G
RAM).

`--privileged` is required with `CCL_ZE_IPC_EXCHANGE=pidfd` (keeps
oneCCL's ze_fd_manager off the opendir device walk that kills
non-privileged TP2 init — validated posture, env-inspected 2026-10-27).

### Step 2 — Serve (environment chain + CLI as ONE unit)

The CLI below is the **certified line** — the canonical serve script
(`tools/serve_arc_b70.sh`, MTP depth 3) plus the
`draft_sample_method` key (probabilistic drafting — the certified
default posture and the serve script's default); drop that one key
(or set `ARC_SPEC_METHOD=greedy` on the script interface) for the
greedy opt-out lane — byte-identical at t0, lower on every sampled
face — every flag byte-verified. It is certified **only**
together with these 24 exported vars (13 runtime/system + the
graph-posture var + 10 LMCache — 23 chain vars; the RPC-watchdog line
sets the vLLM stock default, and the other 2 of the 25-var chain are
the `-e` pair in Step 1). Ship it as
one script inside the container — never a bare interactive
`vllm serve`, which silently drops the graph law, the oneCCL block, and
the whole LMCache set:

```bash
# serve_k3.sh — run INSIDE the container (docker cp + exec below)
#!/bin/bash
# --- serve environment: the certified chain as the serve script resolves
#     it for the default lane (13 runtime/system + the graph-posture var +
#     the 10-var LMCACHE_* set; 2 more vars are set at boot in Step 1) ---
export PYTHONHASHSEED=0                 # init determinism
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=300  # RPC watchdog, = vLLM stock default; the ARC_RPC_TIMEOUT passthrough (gemma-4 lanes override: 1200 s, r108y)
export ZE_AFFINITY_MASK=0,1             # expose both B70s (device indices 0,1)
export LD_LIBRARY_PATH=/opt/venv/lib:/opt/venv/lib/python3.12/site-packages/torch/lib
export CCL_ENABLE_SYCL_KERNELS=1
export CCL_ZE_IPC_EXCHANGE=pidfd        # pairs with --privileged (Step 1)
export CCL_TOPO_P2P_ACCESS=1
export CCL_TOPO_FABRIC_VERTEX_CONNECTION_CHECK=0
export CCL_SYCL_ALLGATHERV_SMALL_THRESHOLD=131072
export CCL_SYCL_ALLGATHERV_SCALEOUT_THRESHOLD=1048576
export CCL_SYCL_ALLGATHERV_TMP_BUF=0
export CCL_SYCL_ALLREDUCE_TMP_BUF=0
export VLLM_XPU_ENABLE_XPU_GRAPH=1      # graph posture law
export ARC_TRACE_FLIP=1                 # flip-payload interlock
# --- LMCache certified set (10 — keep as a set) ---
export LMCACHE_USE_EXPERIMENTAL_API=True
export LMCACHE_MAX_LOCAL_CPU_SIZE=16
export LMCACHE_LOCAL_CPU=True
export LMCACHE_EVICT_POLICY=lr_u
export LMCACHE_CHUNK_SIZE=1024
export LMCACHE_SAVE_DECODE_CACHE=True
export LMCACHE_MIN_RETRIEVE_TOKENS=1024
export LMCACHE_LOG_LEVEL=INFO
export LMCACHE_DISABLE_PINNED_MEMORY=1  # law: pinned USM >16-32 GiB/proc segfaults
export LMCACHE_TRACK_USAGE=false        # usage telemetry is default-ON;
                                        # this rig serves offline (pairs with
                                        # the e04 wheel patch gating the
                                        # per-request usage-context creation)
# --- the certified CLI: MTP k3 + probabilistic drafting (the CLI
#     form of the serve-script default posture; ARC_SPEC_METHOD=probabilistic
#     on the boot interface produces identical runtime bytes), LMCache ON,
#     mode:none (no torch.compile) + decode-only graphs, explicit capture
#     list. ---
exec /opt/venv/bin/vllm serve --model /models/target \
  --served-model-name qwen3.8-27b-fp8 \
  --tensor-parallel-size 2 \
  --gpu-memory-utilization 0.8 \
  --max-model-len 262144 \
  --max-num-batched-tokens 8192 \
  --max-num-seqs 64 \
  --block-size 64 \
  --dtype float16 \
  --quantization fp8 \
  --kv-cache-dtype fp8_e4m3 \
  --mamba-ssm-cache-dtype float16 \
  --mamba-cache-mode=align \
  --enable-prefix-caching \
  --kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both","kv_connector_extra_config":{"use_native":true,"lmcache.extra_config":{"mamba_pool_ratio":2}},"engine_id":"arc-p40"}' \
  --trust-remote-code \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_coder \
  --enable-auto-tool-choice \
  --no-disable-hybrid-kv-cache-manager \
  --compilation-config '{"mode":"none","cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,20,25,30,35,40,45,48,50,55,60,64,65,70,75,80,85,90,95,96,100,105,110,112,115,120,125,128,130,135,140,145,150,155,160,165,170,175,180,185,190,192,195,200,205,210,215,220,224,225,230,235,240,245,250,255,256,260,265,270,275,280,285,290,295,300,305,310,315,320]}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"draft_sample_method":"probabilistic"}' \
  --port 8000 \
  > /root/serve_full.log 2>&1
```

Two compile-posture laws (do not re-try blind — evidence
`results/2026-10-31-p67-r67a-compile-ab/`):

1. **`mode` stays `none`** — the 0.30 re-validation of the compile-off
   acceptance rule FIRED: `mode=vllm_compile` ×
   `cudagraph_mode=FULL_AND_PIECEWISE` collapses MTP mean acceptance
   3.40/3.57 → 2.21/2.32 (−35 %) and decode tok/s −39 %, with
   prefill flat — nothing compensates (KV pool +5.3 % aside).
2. **If a FULL_AND_PIECEWISE experiment is ever repeated**, the capture
   ladder must top at `max_num_seqs × (num_spec+1)` = 64 × 4 = **256**
   tokens: `gdn_attn.py:120` hard-caps captured tokens there for GDN
   models, and the stock ladder's 320 headroom (kept above for k4) makes
   the first piecewise capture boot-die with "GDN only supports
   decode-only full CUDAGraph capture". The ladder above is correct for
   the certified `mode:none` posture (FULL_DECODE_ONLY never builds the
   offending piecewise captures; the real k3 verify shape is 256).

Launch and health-check (the rig pattern; first boot ~5–6 min to 200:
model load + graph capture — the ×2 graph captures add ~29 s on the
current image):

```bash
docker cp serve_k3.sh arc-test:/root/
docker exec -d arc-test bash /root/serve_k3.sh
curl -s -o /dev/null -w "%{http_code}\n" -m 5 http://127.0.0.1:8000/health
```

`[1..320]` shorthand is **invalid JSON** and is never shipped anywhere;
copy-paste the block as-is. `--kv-transfer-config` loads the LMCache
connector — the certified posture runs LMCache **ON** (semantics of
every var: [`envs.md`](envs.md)).

**Reading the `External prefix cache hit rate: 0.0%` log line:** a
steady 0.0 % does **not** mean the external cache is dead. Root cause
(`results/2026-10-30-p6-r47a-ext-hitrate/`):
the local prefix cache absorbs all repeats in steady state, so the
scheduler books every hit locally and never consults the external
store (`scheduler.py:936`), and the logged rate is a cumulative
average over requests that mostly had nothing external to find
(`loggers.py:219`). External retrieval itself is proven end-to-end —
the eviction probe (local cache forced small, real evictions driven)
retrieved 13/15 chunks from the external store (+6656/8021 tokens).
Verification tool for any future doubt: the evict-probe leg in the same results tree.

**Chat template — optional, ships in-repo**
(`assets/chat_template_qwen38_high.jinja`, md5 `eb69f1c4…` =
checkpoint's own template + two edits: `reasoning_effort`
`"high"`/`"max"` → `xhigh`, `"none"` → `enable_thinking=false`).
The engine serves fine without it — it falls back to the checkpoint's
own template (identical in `tokenizer_config.json` and
`chat_template.jinja`, md5 `519239a4…`), and the default path (no
`reasoning_effort` sent) is byte-identical: xhigh thinking either way.
Mount it only if you want OpenAI-standard `reasoning_effort`
compatibility — without it, `"high"` and `"none"` requests fail with
400 (`raise_exception` in the checkpoint template). The certified line
includes it (that is the validated posture). To use it, add to the boot
block:
`-v /path/to/repo/assets/chat_template_qwen38_high.jinja:/root/chat_template_qwen38_high.jinja:ro`
and to the serve line:
`--chat-template /root/chat_template_qwen38_high.jinja`.

**Gemma skin — the r272 law (mandatory on every gemma boot)**
Gemma is never served under the qwen skin: `tools/serve_arc_b70.sh`
resolves the skin per model family (standing directive 2026-11-28 — mixing
the qwen chat template or parser into gemma is violence; where no matching
gemma skin can be found it is **fully removed**, never substituted).
On a gemma boot (`ARC_MODEL`/`ARC_SERVED` matching gemma):
- an **unset** `ARC_TEMPLATE` = the skin **fully removed** — no
  `--chat-template`, no parser flags, checkpoint-native rendering;
- any `*qwen*` template value (including the `__qwen_default__` token)
  or `*qwen*` reasoning/tool-parser value fails the boot **boot-loud**
  (`FATAL:` in the serve log — a stale env string can never silently
  re-default);
- qwen boots are untouched — the certified qwen skin byte-identical.

The validated gemma skin ships in-repo as
`assets/chat_template_gemma4.jinja` (md5 `5cbeda9b…` = the banked g3
skin every lawful gemma leg mounts — the r266/r269 analysis-and-fix
posture): set `ARC_TEMPLATE=<path-to-it>` with empty parsers
(`ARC_RPARSER=` / `ARC_TPARSER=`). The official-structure variant
(`chat_template_gemma4_official.jinja` with `gemma4` parsers) is the
`_g4` leg class — the checkpoint ships no chat template of its own, and
the official g4 structure degenerates confidently without it
([`docs/reports/gemma-4-31b-mxfp8.md`](reports/gemma-4-31b-mxfp8.md)).
The serve log's `ARC_SERVE_SKIN family=… tmpl=… rp=… tp=…` line banks
the **resolved** posture (`<native>`/`<none>` = the removed classes) —
the raw `ARC_SERVE_LAUNCHED` line still shows the pre-resolution env
literals. Audit tool over a banked leg tree:
`tools/ar/p266/p266_skin_audit.py`; executable proof of every refusal
face: `tools/ar/r272_skin_selftest.sh` (8/8 postures, sed-extracts the
shipped fragments so serve-script drift fails it).

### Best-performance postures (opt-in — what to enable when)

The Step 2 block above is the certified default posture — best steady
sampled throughput, zero opt-ins. One measured lever improves a specific
objective on top of it; each recipe is a single delta, each links to its
full section, and **no two opt-ins were measured combined** (the
mechanisms are orthogonal — wire format / chunk size — but un-measured
combinations are unvalidated; one lever at a time, the matrix law):

| Objective | Recipe (delta on Step 2) | Measured effect |
|---|---|---|
| **Best TTFT / prefill — the recommended perf opt-in** | add `export CCL_SYCL_ALLREDUCE_FP8=1` to the serve env block (the overlay ships in every current image) | e4m3-wire allreduce on the dominant prefill ARs: **U8k 3.76→3.27 s (−13 %), U64k 38.93→35.73 (−8.2 %), U32k 16.93→16.29 (−3.8 %), C32k 1.09→1.04 (−4.6 %)** — every face beats its OFF-phase control (A/B/A/B interleave); 1.65× at the dominant AR; decode/spec neutral (tps 0.998–1.005, spec +0.008 ≪ 0.03 bar); task-level quality parity |
| Best steady sampled throughput | **none — Step 2 as-is** (MTP k3 + probabilistic drafting is the measured optimum; the FP8 line changes nothing decode-side) | t0 agg 291.4–303.1 / solo 83.7–84.9 tok/s family |
| Lowest bystander stalls (balanced) | `ARC_MNBT=4096` | stalls −49/−51 % at TTFT +8–13 %, KV +6.8 %, decode-neutral — "fp8 stall levers" below |
| Deeper stall floor (≥48k prompts) | long-context profile: `--long-prefill-token-threshold 2048` + `LMC_DEFER_CHUNK_STORE=1` + `LMC_DEFER_MIN_TOKENS=40960` | U64k bystander p95/max 1580/1599 ms — below |
| Max KV capacity (trades speed) | `--kv-cache-dtype turboquant_*` (all four presets servable) | up to 3.68× KV capacity, slower aggregate — "KV-cache dtype" below |

FP8 line placement — anywhere in the serve env block (it is read by the
**overlaid oneCCL** at the first large allreduce, not by engine code —
so it also works as a `docker run -e`, but the env block next to the
other `CCL_*` exports is the canonical spot):

```bash
# in serve_k3.sh, alongside the other CCL_* exports:
export CCL_SYCL_ALLREDUCE_FP8=1
```

On the uniform boot interface: `ARC_FP8=1` (default unset = the
certified posture, exec-block bytes unchanged). The
companion knobs (`_MIN_COUNT` crossover, `_STATS` diagnostics) are
diagnostics-class — leave them unset; rows in the knob table below.
Evidence: `results/2026-11-05-p624-fp8-ar/`.

### MTP depth (num_speculative_tokens) — recommended 3

Data-driven recommendation (campaign
`results/2026-10-30-p5-r46t-temps/`, real-world sampling sets + xhigh
thinking; the full depth-selection history:
[`history/PERFORMANCE_HISTORY.md`](history/PERFORMANCE_HISTORY.md)):

| Depth | Status | Where it wins |
|---|---|---|
| **3** | **recommended (canonical)** | real-world sampled serving: +5.8 % steady agg / +3.8 % solo over k4 across temps 0.2–1.0 xhigh thinking; ties k4 on the certified greedy face (±0.7 %) |
| 4 | documented alternative | near-deterministic non-thinking workloads (acceptance ≥ ~82 %): steady solo 104.3 vs k3's 92.2 at t0.7/tp0.80/pp1.5 |
| 5 | **dropped** | deeper drafts lose under real-world sampling: acceptance collapses to 33–42 % and the depth wastes (decision record: CHANGELOG) |
| none (omit `--speculative-config`) | non-MTP baseline | 1.5–2.1× slower than MTP on every measured face — never recommended for this model |

Mechanism (measured): speculative acceptance falls as temperature
rises and falls faster with deeper drafts — at t1.0 xhigh thinking:
k3 49.5 % / k4 43.2 % / k5 33.5 %; at greedy t0: k3 85.6 %. Depth only
pays when acceptance is high; real-world sampled thinking sits well
below the crossover. Spec depth is serve-time CLI only — changing it
rebuilds no image.

### fp8 stall levers — `ARC_MNBT=4096` (preferred) and the long-context profile

A bystander stall is the inter-token gap a decoding stream suffers
while another stream's long prefill runs. Two opt-in levers cut it —
both shrink the prefill chunk and trade stall depth against TTFT;
neither changes the certified default posture, and both are
decode-neutral. **Preferred: `ARC_MNBT=4096`** — one knob, the milder
TTFT cost, a larger KV pool. The long-context profile buys the deeper stall
floor for fleets serving ≥48k prompts into concurrent decoders, at a
higher TTFT cost.

| fp8 dtype | certified default | `ARC_MNBT=4096` (preferred) | long-context profile |
|---|---|---|---|
| Configure | — (MNBT 8192) | `ARC_MNBT=4096` | thr2048 + defer pair (below) |
| Prefill chunk | 7488 tok | 3328 tok | 1664 tok |
| TTFT U32k / U64k | 17.25 / 39.77 s | 19.49 / 42.83 s | 22.88–23.15 / 51.16 s |
| Bystander gap p95 U32k / U64k | 3986 / 5295 ms | 2030 / 2587 ms | — / 1580 ms |
| Bystander gap max U64k | — | — | 1599 ms |
| KV capacity | 400,739 tok | 427,666 tok | 405,491 tok (campaign-day state) |
| Decode (t0) | certified family | unchanged (knob decode-neutral) | zero cost (run7n) |

Both levers verified natively at a release gate (same harness:
default TTFT 18.27/39.91 s + gaps p95 4001/5273 ms; MNBT 4096 TTFT
19.51/42.34 s + gaps p95 2052/2523 ms —
`results/2026-11-03-p618-cert7/PERF.md`). Column provenance:
[`history/CONFIGURATION_HISTORY.md`](history/CONFIGURATION_HISTORY.md).

**Enable MNBT 4096** — one knob; the serve script maps the host var to
the CLI flag:

```bash
ARC_MNBT=4096 bash tools/serve_arc_b70.sh    # -> --max-num-batched-tokens 4096
```

Raw CLI form: add `--max-num-batched-tokens 4096` to the `vllm serve`
line. Verify: the launch echo prints `mnbt=4096`, and prefill steps
run 3328-token chunks (fp8 KV page 832 × 4).

**Enable the long-context profile** — three settings, always together (the rig
copy: `/root/build/serve_arc_b70_defer2.sh`):

```bash
# 1) engine CLI (with the serve line's other flags):
--long-prefill-token-threshold 2048
# 2) env, inside the LMC_ENV set (keeps the 25-var chain + 2):
export LMC_DEFER_CHUNK_STORE=1
export LMC_DEFER_MIN_TOKENS=40960
```

**Default posture is unchanged** — the certified serve block above sets
none of this; the deferral hunk is inert without the envs (the inertness
gate proved it: default-posture boot + run7n + WARN/ERROR audit,
byte-for-byte the pre-hunk posture, `DEFER_ENV_ABSENT=0`; evidence
`results/2026-10-31-p65-cert4/`). Enable the long-context profile only
when long prompts (≥ ~48k tokens) arrive into a fleet with concurrent
decoders.

**The problem it fixes** (`results/2026-10-31-p65-r48a-stall-capture/`):
when a ~64k-token prompt is prefilled alongside ~12 decoding bystanders
under `--long-prefill-token-threshold 2048`, every prefill chunk emits
its own LMCache store event; the ~38 events × ~79 ms fixed overhead
amplify into **+24.6 s** TTFT for the long stream (76.89 s vs 52.27 s
with no connector) and bystander inter-token gap p95 **4829 ms** vs
~2000 ms baseline. Attribution: ~70 % connector store path ([vii-a]),
~25 % engine-side chunk cost ([viii]). At 32k the
per-chunk events are ≈ free (LMC ≡ no-LMC, 22.78 vs 22.39 s) — the fix
is a 64k-class phenomenon only.

Semantics: intermediate prefill-chunk rows keep their row (loads and
mamba addressing still ride it) but carry `can_save=False` and leave
`num_saved_tokens` un-advanced, so the final chunk stores the whole
span in **one** event. `LMC_DEFER_MIN_TOKENS` gates by prompt length —
below it, per-chunk stores are kept (they are free at 32k, and the
one-shot store would *regress* that face by +4.2 s: the ~0.5 GB
contended store runs at ~0.24 GB/s). 40960 splits the two regimes.

**Validated faces** (fresh boot, W2MT 4000):

| Face | no-thr baseline | thr2048 no-defer | thr2048 + defer (this profile) |
|---|---|---|---|
| U64k TTFT | 41.61 s (12 bys disrupted, p95 4829 ms) | 56.10 s | **51.90–51.95 s** |
| U64k bystander gap p95 / max | 2027 / 2347 ms (no-LMC) | 1969 / 2242 ms | **1585 / 1612–1997 ms** |
| U32k TTFT | — | 22.88–23.15 s | **22.88–23.15 s** (gate: unchanged) |
| run7n t0 agg / solo | 294.7–300.5 / 83.7–84.9 (family, 5 boots) | same family under thr2048 | **zero cost** |

Store signature of the fix working: `1664`-class chunk stores = 0 for a
64k prompt, replaced by one `63232` final; at 32k the ~20 `1664`-class
stores are present as normal (the gate held). Do **not** lower
`LMC_DEFER_MIN_TOKENS` below 40960 for mixed fleets — the measured
32k regression; raising it (e.g. 49152) only narrows coverage.

**Experimental, NOT certified: `LMC_STORE_SLICE_TOKENS=4096`** —
spreads the deferred one-shot final-span store across ~19 bounded
windows (default unset = byte-identical certified behavior). Gate:
all safety faces green and the mechanism landed exactly, but the
pre-registered ≤600 ms bystander max-gap bar was mechanically
missed (1598 ms) and is recorded as mis-set (the no-store floor is
2347 ms — chunk compute is the floor). Enabling it is a caller
decision on the corrected bar; it ships default-OFF and re-runs
in-family at release gates. Full gate record + the per-cert
re-run faces:
[`history/CONFIGURATION_HISTORY.md`](history/CONFIGURATION_HISTORY.md);
evidence `results/2026-11-01-p65-rung3-slice/`.

## MXFP4 / MXFP8 weight lanes — pre-quantized checkpoints

The non-default weight-format lanes — OCP-MX FP4 and MXFP8 W8A8
checkpoints — boot and serve under the full
certified posture (XPU graph FULL_DECODE_ONLY,
MTP k3 probabilistic, LMCache on) on the native kernels
(`XPUMxFp4LinearKernel` / `XPUMxFp8LinearKernel`). mxfp4 is the
**certified weight-constrained lane**; fp8 stays the certified
performance default — no posture change, and the incumbent fp8
regression battery passed at its gate on the same image.

Three pre-quantized checkpoints validated (phase-A boot + phase-B full
posture; evidence `results/2026-11-06-p626-mxfp4/`,
`results/2026-11-06-p627-mxfp8/`):

| checkpoint | quant surface | weights/rank | KV pool | U32k TTFT | bystander p50 |
|---|---|---|---|---|---|
| `qwen3.8-27b-mxfp4xfp8` (RedHatAI) | CT W8A8-fp8 attn + W4A4-mxfp4 MLP | — | 10.38 GiB | 29.01 s | 64.7 ms |
| `qwen3.8-27b-quark-awq-mxfp4` (amd) | quark OCP-MX W4A4, all quantized linears | **9.03 GiB** | 12.16 GiB | 32.28 s | 68.8 ms |
| `qwen3.8-27b-mxfp8` (intel-ai AutoRound) | CT W8A8 MXFP8-dynamic group-32 E8M0 + quantized MTP drafter | 14.74 GiB | 6.25 GiB | **26.67 s** | 81.8 ms |
| (fp8 incumbent, ref) | W8A8-fp8 block-scaled | ~13.6 GiB | — | 16.13–16.45 s | 53.5 ms |

Prefill/TTFT pays 1.6–2.4× (per-call dynamic activation quant; qurk's
all-layer W4A4 pays more than the CT-mixed split); decode-side penalty
is 1.21–1.29× — under the pre-registered 2× decode-collapse trigger.
In exchange, weights drop to 9.03 GiB/rank and KV headroom rises ~2
GiB/rank. Spec gate PASS on both (pos1 0.9853 / 0.9951 — above the fp8
incumbent's 0.9258).

The **mxfp8** lane (same knobs) inverts that split: every TTFT
face sits BELOW both mxfp4 lanes (26.67 s U32k — prefill amortizes the
per-call quant pass), while decode p50 81.8 ms (1.53×) sits above both
(W8 weights read 2× the W4 bytes per decode step + group-32 E8M0 scale
handling vs the incumbent's fused block-scaled lane). Weights 14.74
GiB/rank ≈ fp8 — no capacity win; the lane's value is running the
AutoRound import as-is: spec pos1 0.9626 / acceptance 0.9174 on the
QUANTIZED MTP drafter, health 285 s incumbent-identical, 0/0 erraudit,
zero engine change (rides the certified image unmodified).

### Online MXFP4/MXFP8 quantization of base checkpoints

The lanes above quantize checkpoints that ship pre-quantized
weights; the online lanes quantize the BASE bf16 models:
`ARC_QUANT=mxfp4` or `mxfp8`
on `/models/qwen3.8-27b` or `/models/gemma4-31b` quantizes every
standard linear at load (240 layers on gemma — the hybrid GDN
linear-attn/mamba layers are auto-skipped by the wheel's own dispatch;
no ignore list needed; qwen runs with
`ARC_QUANTCFG='{"ignore":["*visual*","*linear_attn*","mtp.fc"]}'`).

**mxfp4 runs the W4A16 route** (the root-cause fix; the op is
carried unchanged on the current wheels):
stock W4A4 quantized activations per call (≈ the GEMM cost at decode)
AND its (f4, f4) joint dtype can never pass oneDNN gemmstone's JIT
gate (the counter-operand list has no f4) — `matmul:ref`. The
wheel's `_xpu_C.fp4_gemm_w4a16` keeps activations bf16: `jit:gemm`
DPAS via weight decomposition, group-32 e8m0 scales on the weights.
Gate knob `ARC_MXFP4_MODE`: unset/`w4a16` = the route (default),
`w4a4` = stock control (A/B), anything else WARNs and keeps stock.
Same-image scorecard (qwen3.8-27b, GMU 0.85, MTP k3):
**U8k 3.66 s / U32k 17.12 s / solo 62.5–65.2 / agg8 ~305 tps** vs
stock online-mxfp8 (W8A8) 5.59 / 25.20 / 36 / ~197 — **superior on
every axis (1.47–1.75×)**; vs stock W4A4 control 6.84 / 29.74 / 43.4 / ~210 —
1.74–1.87× TTFT, 1.43–1.45× decode. Gemma (same image, gemma
posture): **U8k 3.94 s (2,070 tok/s) / U32k 21.16 s / 40.5 solo /
262 agg8** — 1.90–2.21× faster than the W4A4 control and faster than
gemma's plain-fp8 online record on 3 of 4 axes (U32k the honest
exception — the bf16-DPAS-par physics ceiling). The qwen plain-fp8
online lane is an upstream interface dead-end (`fp8` is not an online
shorthand on this vLLM; `--quantization-config` is consumed by the
online framework and requires linear/moe/targets — no ignore channel
for qwen's hybrid layers; the traceback + `fp8_per_channel` probe are
banked in the results README). Full evidence:
`results/2026-11-08-p630-mxfp4-perf/`.

**mxfp8 runs the W8A16 route** (the same act-quant-elimination as
the mxfp4 lane): stock online mxfp8 is W8A8 — per-call activation
quant ≈ the GEMM at decode Ms AND the (f8,f8) joint rate measured
2.05–2.64× slower than bf16 at prefill on every scale flavor. The
wheel's `_xpu_C.fp8_gemm_w8a16_mxfp8`
keeps activations bf16 against f8 weights with group-32 e8m0 weight
scales. Gate knob `ARC_MXFP8_MODE`: unset/`w8a16` = the route
(default), `w8a8` = stock control (A/B), anything else WARNs and keeps
stock. Same-image scorecard: **qwen U8k 3.61 s / U32k 17.17→
17.07 s / solo 53.8–55.6 / agg8 265.9 tps vs stock W8A8 5.59 / 25.05 /
35.6–36.3 / 194.2 — 1.37–1.55× on every face**, spec pos1 0.9804
(control 0.9758); **gemma 3.87 / 20.94 s / 27.7 / 192.4 vs
6.88 / 32.86 / 15.0 / 111.0 — 1.57–1.85×**. Adjudication
(pre-registered from the kernel matrix): the op sits between
stock and the checkpoint class (m816 GEMM 1.74×/2.68× faster than
stock at decode/prefill medians, 1.50×/1.06× behind w16pc) — e2e
**checkpoint-fp8 stays the perf default, `ARC_MXFP8_MODE=w8a16` is
the online-mxfp8 lane route, and mxfp4-w4a16 stays the superior
online lane** (qwen solo 62.5–65.2 vs 55.6). The **W4A8** (e4m3×f4)
probe — `ARC_MXFP4_MODE=w4a8`, the arc5 op `_xpu_C.fp4_gemm_w4a8` —
is a banked closed-negative: oneDNN primitive-create refuses the
joint dtype ("Only support int4 and fp8 gemm"). Full evidence:
`results/2026-11-08-p631-mxfp8-w8a16/`.

**Gemma online-mxfp8 capacity law**: 8-bit weights double mxfp4's
footprint on the 31B model (~29 GiB under TP2) — at gmu 0.8 only
5.31 GiB KV remains, short of one 262144-token seq (8.33 GiB needed;
estimated max len 103296) → boot refusal. NOT a lane defect: set
`ARC_MAXLEN=40960` (the serve-script `--max-model-len` knob) — the
battery's longest probe is the U32k face at 32 800 tokens, and the
cap gates admission only, so faces/decode stay comparable with the
banked 262144 refs.

### Skinny-M decode kernels — opt-in, default OFF

The wheel ships three GEMV-regime M≤8 weight-only GEMM
kernels (`skinny_fp8_gemm_w8a16` / `skinny_fp8_gemm_w8a16_mxfp8` /
`skinny_fp4_gemm_w4a16`) — correct (gate-proven) and faster than stock
**in the eager/host-bound regime**, but e2e-falsified for the serve
path: the certified decode replays XPU graphs, under which stock
oneDNN runs its tensor-core kernels at 420–680 GB/s device-side — the
skinny scalar-FMA streaming design loses 1.6–2.6× recorded into the
replayed graph (gemma solo −38/−42% in the battery), and the
size-1 decode graph pads the token dim to 2, so even M=1-capped
routing executes as M=2 in-graph.

Gate knob `ARC_SKINNY_M` (a serve-env pass-through in the rig
`serve_arc_b70.sh`, mirroring `ARC_MXFP8_MODE`): **unset/`off` =
stock routes — the certified default**; `on` = opt-in (per-lane M
caps: w16 M=1, m816/g16 M≤2; anything else WARNs and keeps stock).
Leave unset for all certified lanes. Full evidence:
`results/2026-11-08-p633-skinny-m/`.

Boot = the same uniform interface; three knobs route a non-default
model (host dir, served name, quant flag):

```bash
ARC_IMAGE=vllm-arc:v0.30.0-b70-cert32 \
  ARC_MODEL=/models/qwen3.8-27b-quark-awq-mxfp4 \
  ARC_SERVED=qwen3.8-27b-quark-awq-mxfp4 \
  ARC_QUANT= \
  ARC_GRAPH=1 ARC_SPEC=3 ARC_LMC=1 bash /root/build/serve_arc_b70.sh
```

- `ARC_MODEL` — host model dir mounted at `/models/target`
  (default `/models/qwen3.8-27b-fp8`).
- `ARC_SERVED` — `--served-model-name` (default `qwen3.8-27b-fp8`).
- `ARC_QUANT` — `--quantization` value (unset-default `fp8`); an
  **explicitly empty** `ARC_QUANT=` omits the flag so the checkpoint's
  own `quant_config` drives scheme selection — required for quark /
  CT-MX checkpoints (passing `--quantization fp8` would fight the
  config).

**Image floor: quark checkpoints require a current certified image** —
images reject them at config validation (`quark quantization is
currently not supported in xpu`); the current image satisfies this.
The `ArcXpuPlatform` override (commit 7ea0f27b) admits the format and
states truthful Xe2 MX capability; it is runtime-inert for the fp8
lane (kernel selection is table-keyed and never consults the changed
paths — the fp8 battery PASS at the prior refs proves zero dispatch
change).

## KV-cache dtype — `fp8_e4m3` default + the four TurboQuant presets (all five servable)

> **Fixed and servable: every `turboquant_*` preset serves clean.**
> The historical corruption was **three stacked spec-verify defects**
> (none the quantizer's precision), fixed wheel-side by the
> `tq_spec_fix` hook, active by default on TQ dtypes (fp8 never
> imports the hooked module — posture unchanged, control-proven).
> **Zero REP-LOOP/JUNK/BLEED/EMPTY on all four presets**, all-dtype
> gate with the fp8 certified control —
> `results/2026-11-04-p619-tqverify/`; root-cause narrative:
> CHANGELOG cert7/cert8 entries + the history archive.


The certified default remains `--kv-cache-dtype fp8_e4m3` — do not set
the flag at all unless you want a TQ preset. **All five dtypes are
servable**; three knobs govern the TQ verify path (section below).

### The dtype menu (all five; capacity = same-day gate values)

| dtype (`--kv-cache-dtype`) | KV pool | pool × | t0 solo ×2 | t1.0 agg (prob lane) | U32k/U64k TTFT¹ | identity record |
|---|---|---|---|---|---|---|
| `fp8_e4m3` — **certified default** | 400,739 | — (baseline dtype) | 84.5 / 84.4 | **241.10** | 23.16 / 50.77 s | t0 lanes 100 % clean |
| `turboquant_k8v4` | 519,972 | 1.98× | 88.5 / 88.6 | 172.95 (−28 %) | 15.29 / 33.03 s | long-return bar PASS full + 3 churn cycles (multi = the Class-A variant trio) |
| `turboquant_4bit_nc` | 748,549 | 2.86× | 86.2 / 86.0 | 134.42 (−44 %) | 15.91 / 34.02 s | **cleanest record — zero flags of any kind, incl. the t1 lane** |
| `turboquant_k3v4_nc` | 843,202 | 3.22× | 80.8 / 80.5 | 137.11 (−43 %) | 15.48 / 33.78 s | rehit1 takes the Class-A variant; cold + rehit2 byte-match the primaries on all 4 classes |
| `turboquant_3bit_nc` | **963,764** | **3.68×** | 85.8 / 85.6 | 171.32 (−29 %) | 16.02 / 35.74 s | 3-bit precision floor: essay/code coherent adjacent variants per round; multi/simple stable |

¹ The TTFT column is the same-harness dtype A/B (the fp8
comparator row there is the thr2048-profile face, hence its
23.16/50.77); true-default fp8 TTFT is 17.25/39.77 s — the honest
TQ TTFT edge vs true-default fp8 is **−7…−17 %** (per-preset,
per-face: k8v4 −11.4/−17.0, 4bit −7.8/−14.5, k3v4 −10.3/−15.1,
3bit −7.1/−10.1). Full matrices
with per-face provenance: PERFORMANCE-arc ("TurboQuant KV-cache
dtype faces" + "Master matrix"); KV pool tracks boot-day free
memory (the campaign-day values there: 526k/757k/853k/975k).


### fp8_e4m3 — the certified default

The quality/speed reference: fastest aggregate on every measured face,
the tightest identity record, and the TQ spec-verify fix never engages
(the hooked module is not imported — control-proven,
`fix-engaged-on-fp8=0`). Choose it unless KV capacity is the binding
constraint. Records: PERFORMANCE-arc "Current certified image".

**Opt-in continuation override (cert32, `ARC_FP8_CONT=1`)**: on this
default `fp8_e4m3` lane, the serve-line env `ARC_FP8_CONT=1` routes
prefill continuations to the r299 override — on the r298-proven
continuation shape only (single-seq chunked prefill, plain causal,
window-free, q_len ≥ 128) it dequant-gathers the cached paged-fp8
prefix into an fp16 workspace and runs the dense-varlen flash; decode
and every non-continuation call inherit the wheel untouched. TTFT
**−23.3 % at 131072** (98.29 → 75.42 s; the cut image's fpc leg
re-reads 75.36 s), prefill quadratic b 2.9184e-9 → 1.6140e-9 (ratio
0.55 vs the MX class); corruption face green on both override data
paths. **Default-silent**: unset = the pristine wheel routing,
byte-for-byte the pre-override posture — the certified default
posture above is unchanged. Knob contract: [`envs.md`](envs.md) `ARC_FP8_CONT`;
record: PERFORMANCE-arc "Current certified image".

### What each TurboQuant preset buys and costs

- **`turboquant_k8v4`** — the balanced TQ choice: 4-bit K/V with 8-level
  scales, the decode+prefill sweet spot of the family (fastest t0
  decode 88.5+ AND fastest default prefill 2097/1945 tok/s),
  mildest sampled-aggregate cost (−28 %), the quality-safest preset,
  spec-verify tps solo 54.42/54.59 / agg8 235.97 (split dispatch).
- **`turboquant_4bit_nc`** — the capacity lane with the cleanest
  identity record (2.86× pool; zero flags anywhere in the gate); pays
  the largest sampled-aggregate cost (−44 %). Note: one gate boot
  sampled the essay variant set (re-char: 7/8 essay pairs identical,
  code 4/4, all coherent, zero garble, dominant hashes byte-identical
  across the gate boots) — the per-boot draft lottery chooses which
  identity face shows; the variant families are cross-cert stable.
- **`turboquant_k3v4_nc`** — 3-level K scales: 3.22× pool at −43 %
  sampled aggregate, the slowest t0 decode of the family (80.5–83.3).
- **`turboquant_3bit_nc`** — the max-capacity lane: 3.68× pool and only
  −29 % sampled aggregate (its t1.0 agg beats the sub-4-bit presets'),
  but the coarsest precision — 8 affine V levels, upstream's own table
  +20.59 % PPL on gpt-oss — and the widest t0 variant drift (each round
  takes a different coherent adjacent variant on essay/code; outputs
  stay coherent English/code, garble-clean — the documented
  value-precision floor, NOT corruption).

Identity faces on TQ dtypes are the same engine-class
probabilistic-drafting faces the certified fp8 posture fires (fp8
control in the gate): warm-resume variant flips (Class-A)
and, on `3bit_nc`, the precision-floor drift. The deterministic serving
guarantee — t0 within-path byte-identity — holds wherever t0 is
identical; the corruption bar (REP-LOOP/JUNK/BLEED/EMPTY,
garble) is **zero across all five dtypes**, cold and warm, churn
included — dominant identity hashes byte-identical across the
release gates (the off-thread store and the oneCCL overlay both
proven absent from the TQ decision path; per-gate evidence:
CHANGELOG).


### Serving a TurboQuant preset

Exactly one flag changes on the certified line — everything else (the
25-var chain, graphs, MTP k3 + probabilistic drafting, LMCache) is
identical:

```bash
# in the serve script, replace the fp8 default:
#   --kv-cache-dtype fp8_e4m3
# with the preset, e.g.:
    --kv-cache-dtype turboquant_k8v4
# (the uniform boot interface passes this flag via ARC_KVDTYPE)
```

Verify the fix is engaged in `/root/serve_full.log` — the posture line
`v6 installed (active=True mode=split mq_kernel=True)` must appear on
every TQ boot (posture check), and
`tq_spec_fix` in the hook-install table. On fp8 neither appears
(the control proof).

### Verify dispatch — split (certified) / MQ (experimental) / synth (diagnosis-only)

TurboQuant spec-decode **verify** (scoring the q_len+1 draft rows
against the quantized cache) has three dispatch modes:

- **`split` — the certified default** (`VLLM_ARC_TQ_VERIFY_MODE=split`
  or unset): q_len separate single-row stock decode calls with per-row
  causal limits as recorded device ops on the live `seq_lens` buffer —
  graph-replay-safe, all-dtype gate-proven. This is the posture behind
  every certified TQ number above.
- **`mq` — experimental, opt-in** (`VLLM_ARC_TQ_VERIFY_MODE=mq`): a
  single-pass multi-query kernel (`vllm_gaudi/xpu/patches/tq_mq_aos.py`) re-ported
  onto the engine's slot-interleaved **AoS** layout (the wheel's own MQ
  kernel targets the SoA tree, which is never used on XPU — that
  mismatch was root cause RC3). Offline-exact vs the engine's own
  store/decode pair on all four presets (MQVAL5). Measured on the
  gate annex: **agg8 284.81 tok/s = 1.21× split** (235.97),
  solo unchanged (53.83/54.31) — the win is concurrency, not latency;
  in-family with the dev leg (289.23). **Experimental because its
  identity faces are wider than split's** (multi/simple variant drift
  across rounds) — serve it when +20 % aggregate matters more than
  variant stability. Knob `VLLM_ARC_TQ_MQ_SPLITS=32` (KV split count).
- **`synth` — never serve** (`VLLM_ARC_TQ_VERIFY_MODE=synth`): the
  pre-fix multi-row synthetic-decode dispatch, kept for differential
  diagnosis only — it is replay-broken under XPU graphs by construction
  (root cause RC2).

Kill-switch: `VLLM_ARC_TQ_SPEC_FIX=0` disables the whole fix (returns
the pre-fix corrupt spec-verify path — diagnosis only). Full knob
semantics: [`envs.md`](envs.md).

### Stall levers per dtype

The generalization holds on every preset: **`ARC_MNBT=4096`
halves bystander stalls** at TTFT ≤ the fp8-default family, with the
chunk ladder quantized to the dtype's KV page (fp8 page 832 →
1664/3328/7488-token chunks; TQ page 1664 → e.g. 4bit 1664/3328/6656,
k8v4 3456@4096 / 8064 default, k3v4 3712/7424, 3bit 2176/6528). The
full per-face Pareto matrix (TTFT / gaps / capacity for every
dtype × knob cell): PERFORMANCE-arc "Bystander-stall tuning" +
"Master matrix" — the fp8 rows are the live first-choice menu (the TQ
rows are the banked record, servable).

The historical corruption record (reproduction battery, roundtest, guard
gate) stays banked at
`results/2026-11-03-p618{b-repro,c-roundtest,-cert7}/`; its
precision-ceiling ROOT-CAUSE conclusion was corrected by the
spec-verify fix (the roundtest exonerated the kernels; the true
defects sat above them).


## Draft-sampling posture (the certified default — `ARC_SPEC_METHOD`)

The certified posture is **probabilistic MTP drafting** — MTP drafts
sampled from the draft distribution + the rejection-ratio verify (the
mathematically-correct target sampler; greedy drafts + sampled verify
is biased at temperature), and the superior lane on every measured
sampled face (the certification matrix). This is the **serve script's
default posture** (unset = probabilistic); at t0 the two postures are
provably identical (plain-argmax drafts + accept-iff-argmax verify) —
measured in-band on every dtype at every gate window.

The certified line on the uniform boot interface (no image change, no
CLI edit — the env states the default explicitly):

```bash
ARC_SPEC_METHOD=probabilistic ARC_IMAGE=vllm-arc:v0.30.0-b70-cert32 \
  ARC_GRAPH=1 ARC_SPEC=3 bash /root/build/serve_arc_b70.sh
# appends "draft_sample_method":"probabilistic" to --speculative-config
# (this is also the DEFAULT when ARC_SPEC_METHOD is unset;
#  ARC_SPEC_METHOD=greedy opts out to the pre-flip lane bytes)
```

Measured effect (t1.0-xhigh, vs the greedy lane; full matrix in
PERFORMANCE-arc "Draft-sampling posture"):

| dtype | agg | solo pair |
|---|---|---|
| fp8 (default dtype) | **+29 %** (186.48 → 241.10) | 61.73/61.79 → **67.46/64.10** |
| k8v4 | EV-neutral | ragged → uniform |
| tq4 / k3v4 / 3bit | **+44 / +54 / +91 %** | ~77+~26 ragged → uniform mid-50s–60s |

Menu: **probabilistic is the default — nothing to enable**. Opt out
with `ARC_SPEC_METHOD=greedy` only for the pre-flip lane (byte-
identical at t0; −15…−23 % t1.0 agg on fp8). The greedy-lane TQ
ragged-solo faces and the ~26 tok/s divergent-trajectory collapse
residual are archived in history; that collapse face is TQ-only —
fp8 is immune. Flip validation: flag probe 5/5 (unset/probabilistic/
junk → prob bytes; `greedy` → the exact pre-flip bytes; `ARC_SPEC=0`
→ no spec flag) + live-boot audits — default-path engine bytes ==
env-form record-leg bytes; greedy opt-out boot carries the pre-flip
bytes (`results/2026-11-03-p617a-probcert/` + the
`results/2026-11-03-p616{a,b,c}-*/` lineage).

## Bystander-stall tuning (opt-in — certified defaults unchanged)

A bystander inter-token gap during another stream's long prefill =
one chunked-prefill engine step (no decode piggyback on this stack).
Stall duration ≈ tokens-per-chunk / prefill-rate, so the lever is
chunk granularity, tuned by `ARC_MNBT` (`--max-num-batched-tokens`)
or `--long-prefill-token-threshold`, floored to the dtype's KV-page
multiple (fp8 page 832 → 1664/3328/7488-token chunks). Smaller
chunks = shorter stalls but more prefix re-reads = longer TTFT — a
measured Pareto frontier, no free knob (all legs integrity 5/5 +
det 3/3, 0 errors; `results/2026-11-02-p615-stall-analysis/`).
Serve a `turboquant_*` dtype to re-enter the TQ lane (the banked legs
remain the record of those faces). **On the certified fp8 default the
levers below are the whole menu**:

| Fleet priority | Recommended face | Cost |
|---|---|---|
| **Balanced — first choice** | `fp8_e4m3` + `ARC_MNBT=4096` | stalls −49/−51 % (bystander p95 2030/2587 ms vs 3986/5295 default), KV +6.8 %, TTFT +8–13 %, decode-neutral |
| Long-context stall floor (long-context profile) | fp8 + `--long-prefill-token-threshold 2048` + `LMC_DEFER_CHUNK_STORE=1` + `LMC_DEFER_MIN_TOKENS=40960` | U64k TTFT 51.16 s, bystander p95/max 1580/1599 ms; all three together — never lower the min-tokens gate below 40960 (32k-class prompts regress +4.2 s) |
| Max sampled throughput | certified defaults as-is | fp8 true-default bystander p95 3.99/5.30 s (worst stall face, best sampled throughput); **best TTFT overall = the FP8-wire opt-in** (one env line, prefill-only, decode-neutral — "Best-performance postures" above) |

The all-presets completion set (`results/2026-11-02-p615-b{6,7,8}-*/`)
generalizes the balanced row across every preset (**MNBT 4096 halves
stalls at TTFT ≤ fp8-default family**; chunk = KV page × n); the fp8
instance is the live first-choice row above. Solo decode/prefill/TTFT
for every face:
`results/2026-11-02-p615-probes/VERDICT.md`.

Laws: never combine with the experimental slice profile unless
re-validated; one knob at a time (the matrix is one-variable);
`ARC_MNBT=2048` under fp8 floors to 1664-token chunks — the
thr2048 profile is the equivalent face.

**First choice for stall-sensitive fp8 fleets: `ARC_MNBT=4096`** —
one knob, stalls −49/−51 % (p95 2030/2587 ms), TTFT +8–13 % (U64k
42.83 s), KV +6.8 %, decode-neutral. The head-to-head with the long-context
profile — usage blocks and the performance table — is the
"fp8 stall levers" section above.

## The 25-var chain (reference)

The step blocks above already carry all 25. This section is the
reference view: what each layer is and where it is delivered. Delivery
split (validated bytes): **24 serve-time exports** in Step 2's block
(13 runtime/system + the graph-posture var `VLLM_XPU_ENABLE_XPU_GRAPH=1`
resolved from `ARC_GRAPH=1` + the LMCache 10) and **2 boot-time**
(`VLLM_ALLOW_LONG_MAX_MODEL_LEN`, `VLLM_WORKER_MULTIPROC_METHOD` — the
`-e` pair in Step 1's `docker run`).

Serve-time runtime/system (13, + the graph-posture var — in Step 2's block):

```bash
export PYTHONHASHSEED=0                # init determinism
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=300  # RPC watchdog, = vLLM stock default; the ARC_RPC_TIMEOUT passthrough (gemma-4 lanes override: 1200 s, r108y)
export ZE_AFFINITY_MASK=0,1            # expose both B70s (device indices 0,1)
export LD_LIBRARY_PATH=/opt/venv/lib:/opt/venv/lib/python3.12/site-packages/torch/lib
export CCL_ENABLE_SYCL_KERNELS=1
export CCL_ZE_IPC_EXCHANGE=pidfd
export CCL_TOPO_P2P_ACCESS=1
export CCL_TOPO_FABRIC_VERTEX_CONNECTION_CHECK=0
export CCL_SYCL_ALLGATHERV_SMALL_THRESHOLD=131072
export CCL_SYCL_ALLGATHERV_SCALEOUT_THRESHOLD=1048576
export CCL_SYCL_ALLGATHERV_TMP_BUF=0
export CCL_SYCL_ALLREDUCE_TMP_BUF=0
export VLLM_XPU_ENABLE_XPU_GRAPH=1     # graph posture law
export ARC_TRACE_FLIP=1                # flip-payload interlock
```

Serve-time LMCache certified set (10 — keep as a set; in Step 2's block):

```bash
export LMCACHE_USE_EXPERIMENTAL_API=True
export LMCACHE_MAX_LOCAL_CPU_SIZE=16
export LMCACHE_LOCAL_CPU=True
export LMCACHE_EVICT_POLICY=lr_u
export LMCACHE_CHUNK_SIZE=1024
export LMCACHE_SAVE_DECODE_CACHE=True
export LMCACHE_MIN_RETRIEVE_TOKENS=1024
export LMCACHE_LOG_LEVEL=INFO
export LMCACHE_DISABLE_PINNED_MEMORY=1 # law: pinned USM >16-32 GiB/proc segfaults
export LMCACHE_TRACK_USAGE=false       # telemetry default-ON; offline rig
```

Boot-time (2 — in Step 1's `docker run`):

```bash
-e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1   # 262144 > derived max
-e VLLM_WORKER_MULTIPROC_METHOD=spawn
```

## vllm-arc knobs — recommended settings

**Recommended = the certified posture: export NONE of the engine knobs.**
All patches are active at their code defaults; the certified serve line
sets zero of them (rig-verified). The complete truth table with every
default and consumer site is [`envs.md`](envs.md). Summary of what you
may change and when:

| Knob | Recommended | Change only if |
|---|---|---|
| `VLLM_ARC_WARMUP_DISABLE` | unset (interlock ACTIVE) | `=1` for A/B first-traffic reproduction |
| `VLLM_ARC_GDN_FASTPATH_DISABLE` | unset (fastpath ACTIVE, saves ~6.5 ms/req) | any non-`0` value isolates the stock metadata path |
| `VLLM_ARC_LOOKUP_MEMO` | unset (=1, memo ON) | `=0` to debug lookup replay |
| `VLLM_ARC_LMC_HMA` | unset (=1, connector ON) | `=0` A/B only (boot then dies at the HMA gate) |
| `VLLM_ARC_LMC_MX_GATE` | unset (=1, the LMC × MX boot gate ACTIVE — the structural `ARC_LMC_MX_REFUSED` refusal at connector construction, interop-aware per the MX posture law above) | `=0` A/B only — bypasses the refusal (A/B evidence only) |
| `VLLM_ARC_LMC_MAMBA_SNAP` | unset (=1) | **never `=0`** — breaks output integrity |
| `VLLM_MAMBA_FP16_SEED_REPAIR` | unset (=1) | `=0` only to reproduce the fp16 seed defect |
| `VLLM_ARC_R35_TAIL_SPLIT` | unset (=1, v4 tail-split) | `=0` restores upstream backoff exactly (A/B control) |
| `VLLM_ARC_FP8_W8A16_DISABLE` | unset (=0, W8A16 reroute ACTIVE) | `=1` falls back to stock per-token W8A8 quant |
| `VLLM_ARC_TQ_SPEC_FIX` | unset (=1, spec-verify fix ACTIVE on every `turboquant_*` dtype; fp8 never imports the hooked module) | `=0` only to reproduce the pre-fix corrupt TQ spec-verify (diagnosis) |
| `VLLM_ARC_LMC_ASYNC_STORE` | unset (=1, off-thread store ON — certified default) | `=0` restores the inline store posture (A/B control) |
| `CCL_SYCL_ALLREDUCE_FP8` | unset (`0` = **OFF — the certified default**; oneCCL overlay env, not a vllm var) | `=1` opts into the **e4m3-wire allreduce** for the TP2 fp16 large ring: dominant prefill ARs move 1 B/elem on the wire (1.65× at 76,677,120 B; every TTFT face beats its OFF-phase control — U8k −13 %/U64k −8.2 %/U32k −3.8 %). Numerics: one e4m3 round trip per output element = rel-rms ~0.023 on the bench metric (the measured converter floor; task-level parity green). Sub-`_MIN_COUNT` allreduces take the stock path (the `simple`-class byte-identity proof) |
| `CCL_SYCL_ALLREDUCE_FP8_MIN_COUNT` | unset (`2097152` elements) | only messages ≥ this count use the fp8 wire (measured crossover: fp8 is slower below ~2M elements — 0.353 vs 0.327 ms at 2.6 MB); leave at default |
| `CCL_SYCL_ALLREDUCE_FP8_STATS` | unset (`0` = silent-off) | `=1` per-stage telemetry to stderr (k1 amax / k2 quant / barriers / k3 res-scale / k4 reduce / k5 dequant) — diagnostic; declared perturbation (drains the pipeline between stages), numbers attribute cost, they do not race |
| `VLLM_ARC_TQ_VERIFY_MODE` / `VLLM_ARC_TQ_MQ_SPLITS` | unset (`split` = the certified dispatch) | `=mq` opt-in experimental (+21 % agg8, wider identity faces — TQ section above); `=synth` never (replay-broken); `VLLM_ARC_TQ_MQ_SPLITS` = KV split count (`32`) |
| `VLLM_ARC_LMC_EVSYNC` | unset (=1, flush-scoped event sync in the store body) | `=0` reverts to full `torch.xpu.synchronize()` (neutral alone — the in-order stream law) |
| `VLLM_ARC_LOOKUP_ELIDE` | unset (**0 = OFF — int tokens, opt-in**) | diagnostic-only; forfeits real joint loads |
| `VLLM_ARC_XG_COMPACT` | unset (`false`) | `=1` when you want compact-JSON xgrammar structured output (appends `--structured-outputs-config`) |
| `VLLM_ARC_GMU_RELAX` | unset (`0`) | set `0.8` if boot aborts on headroom at higher utilization (relaxes only the engine default 0.92) |
| `LMC_DEFER_CHUNK_STORE` | unset (`0` = OFF — certified default) | `=1` only in the long-context profile (above), together with `--long-prefill-token-threshold 2048` and the min-tokens gate |
| `LMC_DEFER_MIN_TOKENS` | unset (`0` = defer every chunked prefill) | certified profile value **40960**; lowering it below ~40960 regresses 32k-class prompts (+4.2 s) |
| `LMC_STORE_SLICE_TOKENS` | unset (`0` = OFF — certified default) | **experimental** `=4096` — slices the deferred one-shot final-span store into ~19 bounded windows; long-context profile section above |
| `LMC_BOUNDARY_KEEP` / `LMC_BOUNDARY_CAP` | unset (8 / 48) | raise only with boundary-registry pressure evidence |
| `LMC_BOUND_STATS` / `LMC_BOUND_MD5` | unset (logging ON) | `=0` to quiet boundary telemetry |
| `ARC_SNAP_PROBE` | unset (silent) | diagnostics only (leg telemetry) |
| `VLLM_COMPACT_GDN` | unset | auto-detected (runner → platform); not operator-set |

Host-script layer (`tools/serve_arc_b70.sh`): `ARC_IMAGE`, `ARC_NAME`,
`ARC_GRAPH` (0 eager / 1 graph — certified = 1), `ARC_SPEC` (MTP depth
= `num_speculative_tokens`: 0 = off, default 3 = the recommendation,
4 = the D-champion alternative; only 0/3/4/5 accepted — the legged
depths), `ARC_SPEC_METHOD` (draft-sampling posture: unset =
`probabilistic` = the certified default —
section above; `greedy` = the opt-out lane), `ARC_LMC` (1 = the certified
LMCache connector + the 10-var `LMCACHE_*` chain — default; 0 = no
LMCache), `ARC_GMU` (0.8), `ARC_MNBT` (8192 — the certified default;
the 16384 A/B: long-face solo TTFT −4…−10 % but −18 % KV pool
(405,491→332,629 tokens, concurrency 1.55×→1.27×) and U8k +10 % —
a conditional long-prompt-only
lever, **never** combined with `--long-prefill-token-threshold` (the
threshold pins chunk size; only the KV loss would remain); see
PERFORMANCE-arc "Prefill anatomy"), `ARC_MAXSEQS` (64), `ARC_PORT`
(8000), `ARC_FP8` (0 = the certified stock allreduce; `1` = the
e4m3-wire overlay opt-in — appends `export CCL_SYCL_ALLREDUCE_FP8=1`
to the exec env, "Best-performance postures" above; no-op on images
without the overlay; default emits no env line), `ARC_KVDTYPE`
(serve-line pass-through to `--kv-cache-dtype`; unset = `fp8_e4m3`
the certified incumbent. The stock alternates were measured at
8K/32K context — per-dtype
report:
[`docs/reports/qwen3.8-27b-fp8-kv-cache-dtype.md`](reports/qwen3.8-27b-fp8-kv-cache-dtype.md).
Two measured boundaries: `auto` (fp16 KV) refuses at the certified
`max_model_len=262144` (one max-len request needs 8.73 GiB KV vs
6.78 GiB available at GMU 0.8/TP2) and is servable only with
`ARC_MAXLEN≤131072`-class reductions; `fp8_e5m2` refuses outright —
the esimd FA2 backend has no e5m2 KV path on Xe2. `fp8` boots and
measures close to the incumbent; the four `turboquant_*` presets
remain servable via the same flag — their full matrix is the banked
gate data in the "KV-cache dtype" section below. The native MX lanes
(`ARC_KVDTYPE=mxfp4|mxfp8|mxk8v4` + `ARC_MXKV_NATIVE=1`) are
**certified on both models**: the build34 wheel's page-128 admission
closed gemma's hd512 instantiation gap, and the both-pool page-64 walk
fix + the windowed-Triton reroute closed both gemma MX-KV
decode defects (r280 battery: disc red=0 on 24/24 cells, all three
lanes GREEN under the g3 skin). On qwen the packed-KV lanes are
capacity-limited only: the r240b ≥ 16K-context restriction was
posture-confounded (the gate script forced `ARC_LMC=1` over the MX
cells) and is retracted in full by the r241 LMC-free re-run —
mxfp4-KV serves 128K at n1–n4, pool 721,994 tokens; e4m3-V
386,484; mxk8v4 504,832 (evidence
[`results/2026-11-25-p647-r241-mxkv-lmcfree/`](../results/2026-11-25-p647-r241-mxkv-lmcfree/)).
The certified law regardless: LMC off on every MX-KV lane — the
engine enforces it structurally on this image (the combination is
refused at connector construction, `ARC_LMC_MX_REFUSED`).

## Posture laws (never change in production)

1. **align law** — never remove `--mamba-cache-mode=align`; never ship
   `--no-enable-prefix-caching` (flips cache mode to "none", kills the
   boundary registry and long-context cells).
2. **graph law** — always `VLLM_XPU_ENABLE_XPU_GRAPH=1` on the certified
   posture.
3. **pinned-KV law** — `LMCACHE_DISABLE_PINNED_MEMORY=1` (in the
   certified 25-var chain) is a segfault guard, not a tuning knob:
   pinned USM >16–32 GiB/process segfaults, and the 5-op
   torch-baseline transfer re-pin is unconditional wheel-side
   (`e01-xpu-platform-ops.patch`). The old `VLLM_ARC_LMC_TORCH_KV`
   knob is **dead** — setting it is a no-op on every
   certified image (see [`envs.md`](envs.md)).
4. **container freshness** — recreate the serve container whenever the
   image changes (a stale container silently runs old code).
5. **model mounts read-only** (`:ro`) — the checkpoint and chat template
   are inputs, never outputs.
