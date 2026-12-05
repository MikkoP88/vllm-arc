# P7.1 — the qwen4 reference extraction (r354) — VERDICT

**Phase:** P7.1 | **Date:** 2026-12-05 | **Leg:** r354 | **Lane:** qwen4-35b-a3b
(owner directive 2026-12-04, plan P7, law 1a)

## The question

P7.0 (r353) proved the vehicle (our fork and radiance pin the same vllm
core commit ced6857) and named the surface. P7.1 asks the concrete
questions only the primary artifacts can answer: what does the only
qwen4 implementation anywhere (the public `vllm/vllm-openai:qwen4`
image) actually contain, how does it serve a model whose config
declares `model_type: qwen4_moe` when nothing named qwen4_moe exists
in vllm or transformers, what exactly does OUR core already carry,
can the released FP8 checkpoint be staged and verified on the rig,
and does the core's own config class parse the released config
without a transformers bump?

## The legs (all on the rig, read-only; the image's server NEVER ran)

1. **The image pull + extraction** — `docker pull` + `docker create`
   (stopped container, trap-rm'd) + export to a single 24G archive +
   extraction of the qwen4-relevant members + the dist-info version
   pins. 121 files, 2.9M, 0 of 116 expected qwen4 members missing.
2. **The checkpoint staging** — 55 files from `Qwen/Qwen4-35B-A3B-FP8`
   (public, ungated), 57G staged at `/models/qwen4-35b-a3b-fp8`
   (the rig home; the >100MB artifacts are never tracked — the
   authoritative sha256 list IS banked, `ckpt_staging_evidence.txt`).
3. **The verification** — 35/35 LFS sha256 matches against the
   authoritative HF `paths-info` manifest + 20/20 non-LFS size
   matches: `P71_CKPT_VERIFIED`, zero mismatches.
4. **The core-vs-image delta census** — the W14 install (our pinned
   core 0.30.0 = ced6857) grepped live for every qwen4 name.
5. **The config-parse close (delta 4, pulled forward from P7.4)** —
   the released config.json piped through the image adapter's exact
   rewrite into OUR core's own `Qwen4ExpConfig`:
   `P71_CONFIG_PARSE_VERIFIED` — parse OK, all fields present
   (40 layers, 256/8 experts, ple_layer_ids [2], indexer_budget
   2048, the mtp block, nested text+vision configs; two advisory
   WARNs on mrope keys, non-fatal, parse RC 0).

## The decisive findings (`findings_p71.txt`, byte-exact excerpts)

**There is NO qwen4_moe implementation anywhere — including the
image.** The recipe's image serves Qwen4-35B-A3B through the
**qwen4_exp family** by two upstream mechanisms:

- **The registry alias** (image `registry.py:646-648`):
  `"Qwen4MoeForConditionalGeneration"` →
  `("vllm.models.qwen4_exp", "Qwen4ExpForConditionalGeneration")`.
- **The config adapter** (image `config.py:444-455`): an explicit
  `elif model_type == "qwen4_moe"` branch — self-described
  "Temporary adapter until Transformers supports qwen4_moe configs"
  — rewrites model_type → `qwen4_exp` (plus the nested text/vision
  sub-config model_types) and constructs `Qwen4ExpConfig.from_dict`.

The vendor dispatch (`qwen4_exp/__init__.py`) raises
NotImplementedError on XPU/TPU — exactly the surface radiance's lazy
registration override replaces, and exactly the P7.2/P7.3 shape.

**OUR core already carries the full `vllm/models/qwen4_exp` package**
(amd/, common/, nvidia/, the three Qwen4Exp registry names, and its
own configs module `vllm.transformers_utils.configs.qwen4_exp` with
the `_CONFIG_REGISTRY` class map) — but LACKS the alias and the
adapter (zero `qwen4_moe` hits in core). The image additionally
revealed a vendor-neutral `common/` subtree (ple, qsa,
ngram_embedding, hyperconnection) and the QAT-NVFP4 architecture
gate (`nvidia/qsa.py:750`) keyed on the
`Qwen4MoeForConditionalGeneration` NAME — preserved by the adapter
(it rewrites model_type, not architectures).

## The P7.3 port delta list (the design outcome)

1. **Registry alias** — register `"Qwen4MoeForConditionalGeneration"`
   to the fork's XPU class (image registry.py:646-648 provenance).
2. **Config adapter** — the `model_type=="qwen4_moe"` branch (image
   config.py:444-455 form) with the class import from the core's own
   `vllm.transformers_utils.configs.qwen4_exp` (our transformers
   5.16.1 predates qwen4_exp; the image's 5.24.1 is NOT needed —
   proven by the parse close).
3. **The XPU implementation** — the radiance qwen4_exp/xpu port
   (P7.2), registered over the three Qwen4Exp names per radiance's
   `register_model` pattern + the alias.
4. **The config-fields question** — CLOSED EARLY, empirically: the
   core's own Qwen4ExpConfig parses the released checkpoint's config
   completely (`config_parse_check.txt`); no transformers bump.

## The honest harness-defect records (all caught by their own LOUD
fails, no tree bytes harmed)

- The rev-1 extraction harness: the two-pass form (list pass, then
  extract pass with a prebuilt `tar -T` name list) reported 123 of
  139 names "Not found in archive" although a fresh export listed
  every one — a second export stream is not byte-stable against a
  prebuilt name list. Fixed by the single-archive form (one export
  to a file, both reads against the same bytes, directory-subtree
  args instead of a name list).
- The staging rev-1 `wget -P` trap: `-P` saves only the basename, so
  the five `tokenizer-compat/*` files landed flat, and the compat
  `tokenizer_config.json` hung silently (`-c` continuing against the
  same-named root file). Fixed by explicit `-O "$DEST/$f"` +
  timeouts; the complete-but-misplaced files were `mv`'d into place
  (byte-identical, no re-download).
- The staging rev-2 rate: a single wget stream measured a stable
  ~380 KB/s (≈55h for 33 shards); fixed by 8 parallel workers
  (~15 MB/s aggregate, ~50 min).
- The completeness-check first cut concatenated the dist-packages
  prefix twice (`$EX/$p` where `$p` already carried it) — 116 false
  MISSING; the corrected check: 0 missing.
- The manifest-fetch first read looked for `lfs.sha256`; the field
  is `lfs.oid` (the standard LFS sha256).
- The W14 core-grep first cut captured the plugin banner into `$VP`
  (multiline) — every check after it ran against a garbage path;
  re-run with the hard path.
- The md5 pull-diff first read compared Windows (`*` binary-marker)
  vs Linux md5sum formats — all 8 hashes identical on inspection.

## The bank

- `VERDICT.md` — this file.
- `findings_p71.txt` — the decisive mechanism excerpts (registry
  alias, config adapter, vendor dispatch, QAT gate, version pins,
  core delta, the delta list), byte-exact from the rig.
- `config_parse_check.txt` — the delta-4 empirical close (PARSE OK,
  full field census).
- `extraction_census.txt` — the 121-file extraction census + the
  run log + the image digest (sha256:63a160daa7b2…).
- `ckpt_staging_evidence.txt` — the staging completion tail + the
  authoritative HF sha256 manifest (35 LFS files).
- `ckpt_verify.txt` — `P71_CKPT_VERIFIED` (35/35 + 20/20).
- `preflight.txt` — RAM/disk/W14/image/checkpoint snapshot at bank
  time (279G RAM available, 401G disk free).
- `instruments_rig.txt` — the nine leg scripts with md5s.
- `qwen4_reference_extract.tar.gz` — the extraction-cited donor
  artifact (816K, law 1a: the image's qwen4_exp trees + the
  parser/reasoning/renderer/tool-parser files + the registry + the
  config loader, for the P7.2/P7.3 port provenance).

## VERDICT

**GREEN — P7.1 complete.** Every P7.0 open question closed by
measurement: the naming mechanism resolved (qwen4_exp + alias +
adapter, no qwen4_moe anywhere), the core's existing surface
censused (the full package + the configs module, missing only the
two small deltas), the released checkpoint staged and verified
byte-complete on the rig, and the config parse proven on OUR
vehicle with no transformers bump. The port surface for P7.2/P7.3
is now exactly: radiance's qwen4_exp/xpu tree + two small wiring
deltas with byte-exact provenance. The next rung is P7.2 (the
shared-machinery port).
