# VERDICT — r356 (P7.3): the qwen4_moe wiring landed and proven live on the shared core

Date: 2026-12-05 · Phase: P7.3 (the qwen4_moe wiring) · PR: law-9 flow

## What landed (the two r354-named wiring deltas, exact)

1. **Delta 1+3 — the registry alias + the lazy registration**
   (`vllm_gaudi/models/__init__.py`, the XPU block of `register_model()`,
   ungated like radiance's donor pattern — lazy `"module:class"` strings
   cost nothing on HPU hosts):
   - `Qwen4ExpForCausalLM` → `vllm_gaudi.xpu.qwen4.model:Qwen4ExpForCausalLM`
   - `Qwen4ExpForConditionalGeneration` → `vllm_gaudi.xpu.qwen4.model:Qwen4ExpForConditionalGeneration`
   - `Qwen4ExpMTP` → `vllm_gaudi.xpu.qwen4.mtp:Qwen4ExpMTP`
   - **`Qwen4MoeForConditionalGeneration`** (the released checkpoint's own
     architecture name — the image's registry alias, `registry.py:646-648`)
     → `vllm_gaudi.xpu.qwen4.model:Qwen4ExpForConditionalGeneration`
   Reached through the plugin chain (`vllm.general_plugins`
   `03.hpu_custom_models = vllm_gaudi:register_models` →
   `models.register_model()`), so it applies in every process that can
   construct a ModelConfig, including vLLM's model-inspection subprocess
   (the pixtral precedent documented in the same file).

2. **Delta 2 — the config adapter as a config class**
   (`vllm_gaudi/xpu/patches/qwen4_moe_config.py`): the image's
   `config.py:444-455` elif adapter ("Temporary adapter until
   Transformers supports qwen4_moe configs") lands as
   `Qwen4MoeConfig(Qwen4ExpConfig)` registered under `"qwen4_moe"` in the
   core's own `_CONFIG_REGISTRY` — the core's registry-hit flow
   (`_CONFIG_REGISTRY[model_type] → _register_config_class →
   AutoConfig.from_pretrained`) then constructs it; its `from_dict`
   applies the byte-exact rewrite (nested `text`/`vision` model_types →
   `qwen4_exp_{section}`, top-level `model_type` → `qwen4_exp`) and
   delegates to the core's own `Qwen4ExpConfig.from_dict` — the exact
   composition P71_CONFIG_PARSE_VERIFIED proved. Idempotent
   (early return when already registered). The image's
   `kwargs.setdefault("name_or_path", str(model))` line has no
   class-form counterpart: `AutoConfig.from_pretrained` supplies
   `name_or_path` itself on this path.

## What the rig proved (live, on the W14 install, the pinned core ced6857)

`R356_P73_WIRING_VERIFIED` — all 32 checks green
(`wiring_rig.txt`, the full transcript). The harness ran our REAL
`register_model()` bytes and our REAL adapter bytes (both embedded
byte-exact, md5-asserted: adapter `9d9757a00a2f25f3911c862cb155cb50`,
models_init `94a4675fd31e73cfedbf944dd6f6a4b8`) plus the RELEASED
checkpoint's `config.json` (md5 `e60c338b…`, byte-identical to the
rig-staged `/models/qwen4-35b-a3b-fp8/config.json`; the container has
no `/models` mount, so the harness wrote the embedded bytes to
container `/tmp/p73/ckpt/` — and re-proved the disk copy untouched
after the parse).

- **Pre-state re-proofs (live)**: the three Qwen4Exp names present
  (radiance's plugin registrations), `Qwen4MoeForConditionalGeneration`
  ABSENT from the live registry (the r354 census finding, re-proven),
  `qwen4_moe` ABSENT from `_CONFIG_REGISTRY`, and radiance's install
  has NO `vllm_gaudi.xpu` (the injection boundary is real — the harness
  `sys.modules`-injects synthetic `vllm_gaudi.xpu` /
  `vllm_gaudi.xpu.patches` parents standing in for the one thing the
  container cannot have: OUR package, which exists only in our tree
  and installs at P7.4).
- **Our real register_model() bytes, run under the XPU-host condition**
  (`_HPU_AVAILABLE = False`, our lane's deployment condition): all four
  registrations land in the live `ModelRegistry.models` with our EXACT
  lazy path strings (asserted from the `_LazyRegisteredModel` string
  fields), `qwen4_moe` enters `_CONFIG_REGISTRY` (via our adapter's
  `apply()` called from our own function).
- **End-to-end config parse** (the core's own parser + public entry,
  both exercised): the released `config.json` parses to
  **`Qwen4ExpConfig`** with `model_type qwen4_exp`;
  `architectures == ["Qwen4MoeForConditionalGeneration"]` **preserved**
  (the dispatch key the adapter never touches — the QAT-NVFP4 gate's
  key survives); text_config → `Qwen4ExpTextConfig` with 40 layers,
  256 experts / 8 active, `ple_layer_ids [2]`, `indexer_budget 2048`,
  `full_attention_interval 4`, `vocab_size 248320`; vision_config →
  `Qwen4ExpVisionConfig`; the mtp block at text level (keys `hybrid`,
  `layer_types`, `mtp_use_hidden_state_from_layer`, `num_hidden_layers`,
  `rope_theta`); the disk config file byte-untouched by the parse.
- **Resolve machinery, both arms**: the negative arm proves importlib
  receives OUR path (`ModuleNotFoundError: No module named
  'vllm_gaudi.xpu.qwen4'` — the deepest missing parent; the designed
  P7.4 boundary: the paths resolve on OUR install, which the first
  serve exercises); the positive arm proves the machinery completes for
  an importable `module:class` path (importlib + getattr, an
  `nn.Module` subclass). `resolve_model_cls` needs a full ModelConfig —
  that runs at real serve time (P7.4).
- **Idempotence**: `register_model()` re-invocation re-registers the
  same four lazy paths; `apply()` re-invocation early-returns.

## The disclosed class-form delta (measured, not assumed)

The image's elif form rewrote the PARSER-LEVEL `config_dict` in place;
our class form applies the rewrite inside the AutoConfig construction
path (AutoConfig does its own `get_config_dict` read). The parser's
returned dict therefore still names the disk model_types
(`qwen4_moe` / `qwen4_moe_text` / `qwen4_moe_vision`) — **dead state**:
`get_config` returns only the config object and discards that dict;
nothing downstream consumes it. Where the rewrite is observable — the
constructed config — the class form matches the image exactly:
`cfg.model_type qwen4_exp`, nested `qwen4_exp_text` /
`qwen4_exp_vision`, `cfg.to_dict()` rewritten. No parser monkeypatch
was added for a dead value (law 6 — no unevidenced customization).

## Honest harness-defect records (all caught by their own LOUD fails)

1. **The static check's architectures probe sliced docstring bytes** —
   `asrc.split('from_dict', 1)[0]` lands inside the module docstring,
   where the docstring's own `architectures` mention precedes the first
   `from_dict` — the check tested prose, not code. Fixed to the
   function-span form: no `architectures` occurrence inside any
   FunctionDef's line span (the ref-harness bug-audit law: audit the
   check's own math).
2. **`get_config` unpack** — assumed a `(config_dict, config)` return;
   the core's `get_config` returns the config alone (the parser's
   `parse()` returns the pair). Fixed to `parser.parse(CKPT, False)`
   for the tuple + one `get_config(CKPT, trust_remote_code=False)` call
   proving the public entry.
3. **`get_config_parser("auto")`** — `auto` is resolved by `get_config`
   itself; the direct construction takes `"hf"`.
4. **The mtp probe at the wrong level** — `hasattr(cfg, "mtp")`;
   the block lives at `cfg.text_config.mtp` (the P7.1 record's own
   `text.mtp keys` line said so).
5. **The negative-arm needle over-specified** — demanded the full
   `vllm_gaudi.xpu.qwen4.model` string; python's `ModuleNotFoundError`
   names the deepest missing PARENT (`vllm_gaudi.xpu.qwen4`). Fixed to
   the package-prefix needle (the r351 C5 needle-over-specification
   class).

The rig leg is read-only for the incumbent: all state changes are
process-local (a throwaway `docker exec` python); W14 health-200
re-verified after the leg; no foreign container touched.

## Disposition

P7.3 is COMPLETE: both r354-named wiring deltas are in the tree and
proven live on the shared core. **Next rung: P7.4 — the build + first
serve** (our fork's image with the ported tree + wiring, qwen4
text-only per the recipe's own mode, under the W14 restore discipline;
the first serve is also where the lazy paths resolve against our real
install and `resolve_model_cls` runs against a real ModelConfig — the
designed boundary of this leg). Then P7.5 the PLE host-offload leg,
P7.6 the KV/indexer dtype leg (fp8 first), P7.7 MTP k=3, P7.8 the
validation battery (qwen4's own env/templates/parsers per the
skin-law symmetry), P7.9 certification under the unchanged cert-cut
precondition.

Evidence in this bank: `wiring_rig.txt` (the live transcript,
`R356_P73_WIRING_VERIFIED`), `static_wiring_check.txt` (the local ast
proof, 23/23), this VERDICT. The rig harness itself is staged at
`/root/build/p73/p73_validate_wiring.py` (md5
`a6b235cadd5e2bfcdaaace563896cdec`).
