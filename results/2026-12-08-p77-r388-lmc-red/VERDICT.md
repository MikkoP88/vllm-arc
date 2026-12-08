# R388 VERDICT — RED GATE_FAIL=17 (the P7.7b LMCache serve leg, run 1)

**Class**: the P7.7b serve leg — the FIRST-EVER qwen4 LMCache boot attempt,
on the UNCHANGED p74i image + the UNCHANGED r386 serve build (md5
`c02fa7a2ea0b999eb6c74b3316e53ecc`, ZERO serve delta: ARC_LMC=1 is the base
script's own model-agnostic knob). The honest record: **cell A RED** (the
LMC-on boot died at the register walk, ~3 min in — the p628 gate raised),
**cell B GREEN** (the LMC-off control reproduced the r386 records EXACTLY).
The root cause is fully derived from banked bytes + wheel-source reads; the
discovery is a REAL KIT DEFECT on the fork side, not a qwen4 refusal.

## The honest run record

1. **Cell A (champion + spec + W13b + graphs + ARC_LMC=1)**: the launch
   composed every posture line (P7 compile=graph, launch echo graph=1
   spec=3, skin family=qwen4, the champion FP8 checkpoint); the engine
   allocated the KV pool (**316,888 tokens** — the pool line printed
   BEFORE the register walk), the connector BUILT and INITIALIZED (the
   `LMCache initialized for role` banner x2, `kv_dtype=torch.uint8,
   kv_shape=(41, 2, 1024, 1, 256), kv_layer_groups_manager=None`,
   `engine_id='arc-p40'`, `mamba_pool_ratio 2` consumed from the
   extra_config), `Registering KV caches` fired x2 — then BOTH TP workers
   died at 17:05:33Z on the fork kit's own fail-loud gate:
   `ValueError: arc p628: LMCache store requires a uniform per-layer KV
   row width across attention layers; got [128, 140, 512, 196608, 573440]`
   (`lmcint/vllm_v1_adapter.py:1869`). GATE_FAIL=17 on the cell-A gate
   set (every death-cascade gate: boot, identity, the LMC census gates,
   speculator capture, environ census, battery, warm probe, acceptance).
2. **Cell B (the r386 cell-A posture VERBATIM, ARC_LMC=0)**: GREEN —
   pool **323,205 tokens EXACTLY** the r386 record; the acceptance
   **mean=2.56 pos1=0.8470 accepted=112** (the r384 determinism record
   exactly); banner x2, fallback 0, speculator capture x2, FULL posture,
   4/4 spec args; the process-environ census 4 pids + ZERO `LMCACHE_*`
   lines (the knob-off proof at the process level) + the idx env present;
   ZERO register/hybrid-mode/connector lines (the kit inert under
   ARC_LMC=0). The control proves the leg's environment; the A/B axis
   (LMC only) held.

## THE DISCOVERY — the kit's group-classification walk is wrapper-blind

The full chain, every link a banked byte or a wheel-source read banked in
this leg (`wheel_*.txt`):

1. The wheel's 0.30 group assembly wraps each group's spec in
   **`UniformTypeKVCacheSpecs`** — a frozen dataclass holding a per-layer
   dict `kv_cache_specs: dict[str, KVCacheSpec]` (layer name -> spec),
   built at `kv_cache_utils.py:1233` (attn group, `from_specs`) and
   `:1243` (the padded tail group). "A group carries an aggregated
   UniformTypeKVCacheSpecs (worker config)" — the wheel's own comment.
2. The wheel's own iteration goes through **`iter_layer_specs()`**
   (`kv_cache_interface.py:1278`): "Returns the layer specs either way so
   callers do not have to special-case the wrapper." The
   `has_mamba_layers` property (`:1513`) uses it — so on qwen4 the
   property is **True** (the unwrapped per-layer specs include the 30
   MambaSpecs).
3. The fork kit's hybrid walk (`vllm_v1_adapter.py:1343-1364`) does
   **raw `isinstance(group.kv_cache_spec, MambaSpec)`** on the WRAPPER —
   matched NOTHING on qwen4: `attn_names=[]`, `mamba_names=[]`,
   `_attn_layer_names=[]`, `_mamba_group_idx=None`.
4. The consequences, all measured: the guard (`has_mamba_layers`) ENTERED
   but classified nothing -> NO "LMCache hybrid mode" line, NO chunk-size
   forcing, NO page override, NO merged mamba engine (markers:
   `mamba_census_lines=0`); the metadata fell back to the DENSE form
   (init banner `kv_shape=(41, 2, 1024, 1, 256)` — 41 = 40 target + 1
   MTP draft, all treated as uniform hd256 attn rows;
   `kv_layer_groups_manager=None`); and the p628 census's own fallback
   (`_gate_names = self._attn_layer_names if ... else list(kv_caches)`)
   walked EVERY raw tensor in the register dict (main attn rows + idx
   cache rows + GDN/PLE mamba state rows) -> the five-width set
   **[128, 140, 512, 196608, 573440]** (196608=96x2048 and
   573440=280x2048 the mamba-state axes) -> the uniform-row gate raised.
5. **The dense lane (qwen3.8-27b) never hit this** because its groups
   carry PLAIN spec objects (the raw isinstance matched) — the wrapper is
   the 0.30 hybrid-manager form the qwen4 lane exercises first.

## The r387-survey corrections (recorded honestly)

- **HELD**: the max->pad->inject chain — ZERO
  "Mamba groups with differing page geometry" raises (`GEOMETRY_OK`).
  The r387 load-bearing answer was correct.
- **BROKE**: the derived register census ("10 attn tensors" + the merged
  mamba engine) never fired — NOT because the census is wrong, but
  because the classification walk that feeds it is wrapper-blind. The
  survey verified the SPEC CLASSES (Q3) but not the GROUP-SPEC WRAPPER
  the 0.30 assembly puts them in — the blind spot, now measured.
- **The P628 gate behaved exactly as designed** (fail-loud at boot, never
  at request time) — its message text ("two-head-size... boot with
  ARC_LMC=0") describes the GEMMA4 case it was written for; the qwen4
  firing is the FALLBACK census over unclassified tensors, not a real
  two-head-size condition (the 10 main attn rows ARE uniform).

## The measured values (both cells, this leg's own bytes)

- **THE LMC MEMORY COST: -6,317 tokens** (cell A 316,888 vs cell B
  323,205, the SAME spec+graph posture both cells) — the composition cost
  measured at the pool line, BEFORE the walk death. The kv-transfer
  buffer config: `kv_buffer_device='xpu', kv_buffer_size=1e9` (a cap, not
  the pool delta).
- Cell B's control record: pool 323,205; acceptance [mean 2.56,
  rates_n=3, accepted=112/216, avg_pct=51.9, pos1=0.8470] — the r384
  determinism numbers reproduced on a THIRD separate boot; banner x2,
  fallback 0, speculator capture x2.
- `EAGLE detected 1 extra layer(s)` x2 (the kit's draft-layer detection
  under LMC — the +1 in kv_shape=41) — banked, never gated.

## The instrument defects (honest record, re-leg repairs)

1. **R388_A_KVTC was a wrong-form gate**: the args echo carries the
   OBJECT form `kv_transfer_config': KVTransferConfig(kv_connector=
   'LMCacheConnectorV1', engine_id='arc-p40', ...)` — not the dict form
   I grepped. The flag DID reach the CLI (the connector built, the
   mamba_pool_ratio consumed). The re-leg gate greps
   `KVTransferConfig(kv_connector='LMCacheConnectorV1'`.
2. **The cell-A environ census ran after the engine died** (pids=2 dying
   processes, zero env lines) — a death-cascade artifact, not a posture
   finding; cell B's census (4 pids, the full env set) is the reference.
3. **R388_B_LMC_ABSENT was a FALSE FAIL — a one-character instrument
   defect**: the KVTIB gate's test line (`tools/r388_lmc_ab.sh:894`) ends
   `[ "${KVTIB:-1}" = "0" \` — the closing `]` MISSING before the
   continuation (compare HYBIB's correct `[ ... ] \` at :890), so the
   command parsed as `[ "0" = "0" || {...}`: the `[` errored (missing
   `]`) exit 2, the `||` branch fired the FAIL + the GATE_FAIL increment.
   The SUBSTANCE is GREEN on the banked bytes: KVTIB=0 (`grep -c
   "LMCacheConnectorV1" serveB.log` = 0 — the knob-off proof held). The
   true gate count is 16, not 17; the verdict class (RED) is unchanged —
   cell A's death-cascade FAILs are overwhelming. The re-leg adds the
   `]`.

## THE DERIVED FIX (the r389 increment) + the open question

- **The classification repair** (fork-owned kit code, small, provably
  correct): walk the per-layer `(name, spec)` pairs —
  `iter_layer_specs()`-equivalent: for a `UniformTypeKVCacheSpecs` group,
  iterate `kv_cache_specs.items()`; for a plain-spec group, keep the
  current behavior (`(name, raw_spec)` per `group.layer_names` — the
  dense lane's certified path byte-preserved). Classify per layer:
  MambaSpec -> mamba names; FullAttentionSpec/SlidingWindowSpec -> attn
  names; the group bookkeeping (`mamba_group_ids`/`fa_group_ids`) per
  group as today. The wheel ships the convention to follow.
- **The r388b open question (the load-bearing correctness risk, named
  before the re-leg — the telemetry law)**: the QSA idx cache. The
  banked `qsa_cache_full.txt` (the r387 survey) shows the idx cache is a
  COMPRESSED STATE cache (`compress_ratio = tokens_per_state`,
  `num_states` per block) whose states are written only during the
  attention forward (`_QSAStateCache.forward() -> None: ...` is a stub;
  the layer writes states via slot mapping). Externally-hit tokens are
  never re-processed, so their idx states CANNOT be re-derived — if the
  store covers only the 10 main attn rows + mamba, a warm re-hit
  retrieves main-KV + mamba for the hit region while the idx blocks for
  that region hold NOTHING/garbage -> the QSA search reads garbage ->
  corrupted outputs. The re-leg's warm-rehit byte-identity gate (the
  N2/N4-class law) is the empirical catch, but the r388b survey (read-only,
  the r382/r385/r387 class) must settle FIRST whether the idx cache must
  join the store/retrieve set (a third cache class in the kit) or whether
  the wheel's metadata path tolerates its absence.

## Hygiene

Zero oom/kernel-fault lines; the EXIT-trap r262 W14 CLEAN restore rc=0
(W14_HEALTH_OK + W14_GEN_OK + W14_FINAL; radiance-test up at close-out).
The bank born-redacted: the two `mq_connect_ip` rig literals (one per
serve log) replaced byte-exact binary-mode -> `<rig-addr>` tokens, counts
2/2, residue zero (`results/REDACTION-2026-12-08-p77-r388.md`). The
tarball md5 `cca432be8cb139a0380cf39dce396058` verified both sides in
SEPARATE ssh calls. The as-run runner banked byte-exact (`tools/
r388_lmc_ab.sh`, md5 `40a94f9f898ad2e560cf07ddc5dcfce0` — the runner
shipped, md5-verified, and launched from these exact bytes).

NEXT: the r388b idx-cache survey (read-only — the wheel's QSA attention
forward + the scheduler's external-hit block allocation across cache
groups), then the r389 classification repair + the idx decision, then
the re-leg on the repaired kit (a new image build carries the kit fix —
the improvement-convergence law; the UNCHANGED-p74i pin is r388's record).
