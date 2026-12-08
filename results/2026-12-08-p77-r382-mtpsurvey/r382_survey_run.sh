#!/bin/bash
# r382_survey_run.sh -- the P7.7 MTP k=3 pre-leg survey runner (the
# r378/r379 read-only research class: NO GPU allocation, NO serve, NO
# engine boot, W14 untouched -- a pure /models + image-file read leg).
#
# The survey answers the P7.7 design questions BEFORE any serve spend
# (the end-to-end telemetry law: every question gets its capture point
# FIRST; verdicts from recorded values only):
#   Q1  does the staged FP8 checkpoint carry the MTP draft weights
#       (model.mtp.* + the shared_head lm_head) the donor mtp.py's
#       _remap_mtp_weight_name expects -- and in WHAT quant posture
#       (block-fp8 scales vs modules_to_not_convert)?
#   Q2  does the pinned wheel's SpeculativeConfig carry the recipe's
#       index_share_for_mtp_iteration field (upstream 0.1.dev-era;
#       our ced6857 pin may predate it)?
#   Q3  what draft architecture does the wheel's method=mtp resolution
#       derive for the qwen4_moe text config (the P0 record's qwen3_5
#       analogue: arch + n_predict from mtp_num_hidden_layers)?
#   Q4  the wheel's own mtp-resolution source lines (the qwen4 branch).
#
# Three tiers, every one read-only:
#   T1  source capture -- docker-run cat/grep over the installed wheel's
#       vllm/config/speculative.py (NO python execution: immune to the
#       arc image's .pth torch auto-import class, the r379 law; the
#       grep answers Q2/Q4 from source-text truth)
#   T2  the live-parse probe -- docker-run the r382_mtp_survey.py wheel
#       mode under the image's own /opt/venv python3 (Q2/Q3 live). Best
#       effort by design: the sycl-loader entrypoint-env class may kill
#       the torch import; the failure is RECORDED (R382_FAIL ...), never
#       fatal -- T1 already answers the design questions from source
#   T3  the weights census -- HOST python3 (stdlib only, the r379 class)
#       over every safetensors header: Q1
#
# Gates: completion + the locally-verified known truths (the mtp config
# block fields, verified from the banked r353 config_json.txt); every
# discovered value is RECORDED, never pre-judged (the discovery-census
# law: a research rung gates its instruments, not its findings).
set -uo pipefail

IMG=vllm-arc:v0.30.0-b70-p74i
MODEL=/models/qwen4-35b-a3b-fp8
BANK=/root/build/p77_r382_mtpsurvey
SP=/opt/venv/lib/python3.12/site-packages

mkdir -p "$BANK"
echo "R382_SURVEY_START $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "R382_IMAGE $(docker inspect --format '{{.Id}}' "$IMG" 2>/dev/null | head -c 71)"

# --- T1: the source capture (guaranteed, zero execution) -------------------
SPEC="$SP/vllm/config/speculative.py"
docker run --rm --entrypoint /bin/bash "$IMG" -c "cat '$SPEC'" \
  > "$BANK/wheel_speculative_src.txt" 2>"$BANK/t1.err"
SRCN=$(grep -c "" "$BANK/wheel_speculative_src.txt" || true)
echo "R382_T1_SRC_LINES $SRCN"
[ "$SRCN" -gt 100 ] || { echo "R382_T1_SRC_MISSING (speculative.py capture empty -- the image layout changed)"; exit 1; }

# the recipe's field: present in the pinned wheel or not (Q2)
SHAREN=$(grep -c "index_share_for_mtp_iteration" "$BANK/wheel_speculative_src.txt" || true)
echo "R382_T1_INDEX_SHARE_HITS $SHAREN"
# the mtp-resolution branch (Q4): every mtp line
MTPHITS=$(grep -c -i "mtp" "$BANK/wheel_speculative_src.txt" || true)
echo "R382_T1_MTP_HITS $MTPHITS"
grep -n -i "mtp" "$BANK/wheel_speculative_src.txt" \
  | sed 's/^/R382_T1_MTP_SRC /' | head -80
grep -n "index_share_for_mtp_iteration" "$BANK/wheel_speculative_src.txt" \
  | sed 's/^/R382_T1_SHARE_SRC /' | head -10
# the qwen4-family mention in the resolution (Q4's family branch)
grep -n -i "qwen4" "$BANK/wheel_speculative_src.txt" \
  | sed 's/^/R382_T1_QWEN4_SRC /' | head -20
echo "R382_T1_DONE"

# --- T2: the live-parse probe (best effort, failure recorded) ---------------
cat > "$BANK/r382_mtp_survey.py" <<'PYEOF'
# r382_mtp_survey.py -- the P7.7 MTP k=3 pre-leg survey (read-only, no GPU,
# no serve; W14 untouched). Two modes:
#
#   weights <model_dir>   -- HOST python3 (stdlib only; the arc image's
#                            site-packages .pth torch auto-import kills
#                            stdlib probes in-image -- the r379 law):
#                            safetensors-header census of every mtp /
#                            shared_head tensor in the staged FP8
#                            checkpoint + the config.json mtp fields +
#                            the modules_to_not_convert coverage.
#   wheel <model_dir>     -- IN-IMAGE python (the r378 docker-run survey
#                            class): the pinned wheel's SpeculativeConfig
#                            resolution probe for method=mtp k=3 with
#                            index_share_for_mtp_iteration=true, the
#                            draft-arch derivation, n_predict, the
#                            pydantic-field census, and the
#                            config/speculative.py mtp-branch source
#                            capture.
#
# The survey RECORDS, never gates the boot: every probe is wrapped, a
# failure records its class + message and the survey continues (the
# r378/r379 convention -- the honest-miss class). The leg design reads
# the recorded values; the gates live in r382_survey_run.sh over the
# recorded lines.
import json
import struct
import sys
import traceback


def _hdr(path):
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return json.loads(fh.read(n))


def mode_weights(d):
    print("R382_WEIGHTS_START")
    with open(d + "/config.json") as fh:
        cfg = json.load(fh)

    # the mtp config fields (the draft arch spec). The staged FP8
    # checkpoint is the COMPOSITE config (model_type qwen4_moe +
    # text_config + vision_config): the mtp block lives under
    # text_config -- the r353-captured text-only sub-config shows the
    # same fields at its top level (run 1's miss, both placements
    # probed + the used one named)
    tc = cfg.get("text_config", {})
    print("R382_CFG_TOP_MTP", json.dumps(cfg.get("mtp", {}), sort_keys=True))
    print("R382_CFG_TC_MTP", json.dumps(tc.get("mtp", {}), sort_keys=True))
    num_layers = tc.get("mtp_num_hidden_layers", cfg.get("mtp_num_hidden_layers"))
    ded_embed = tc.get(
        "mtp_use_dedicated_embeddings",
        cfg.get("mtp_use_dedicated_embeddings"))
    print("R382_CFG_MTP_NUM_LAYERS", num_layers)
    print("R382_CFG_MTP_DEDICATED_EMBED", ded_embed)
    print("R382_CFG_TIE_WORD_EMBEDDINGS",
          cfg.get("tie_word_embeddings", tc.get("tie_word_embeddings")))

    # modules_to_not_convert: the mtp coverage question
    ntc = cfg.get("quantization_config", {}).get("modules_to_not_convert", [])
    mtp_ntc = [e for e in ntc if "mtp" in e]
    print("R382_NTC_TOTAL", len(ntc))
    print("R382_NTC_MTP_COUNT", len(mtp_ntc))
    for e in sorted(mtp_ntc)[:40]:
        print("R382_NTC_MTP", e)

    # the tensor census over every shard
    import glob
    import os
    shards = sorted(glob.glob(d + "/*.safetensors"))
    print("R382_SHARD_COUNT", len(shards))
    mtp_t, shared_t = [], []
    per_shard = {}
    for s in shards:
        h = _hdr(s)
        base = os.path.basename(s)
        c = 0
        for k, v in h.items():
            if k == "__metadata__":
                continue
            if "mtp" in k:
                mtp_t.append((base, k, v["dtype"], v["shape"]))
                c += 1
            elif "shared_head" in k:
                shared_t.append((base, k, v["dtype"], v["shape"]))
                c += 1
        if c:
            per_shard[base] = c
    print("R382_MTP_TENSOR_COUNT", len(mtp_t))
    print("R382_MTP_SHARDS", json.dumps(per_shard, sort_keys=True))
    for base, k, dt, sh in mtp_t:
        print("R382_MTP_TENSOR", base, k, dt, sh)
    print("R382_SHARED_HEAD_COUNT", len(shared_t))
    for base, k, dt, sh in shared_t:
        print("R382_SHARED_HEAD_TENSOR", base, k, dt, sh)

    # the draft's layer structure: mtp.layers.<idx>.* (run 1's miss:
    # the pattern must match the mtp.LAYERS.<n> naming, the banked
    # census names mtp.layers.0.* -- num_hidden_layers: 1)
    layer_idx = set()
    for _, k, _, _ in mtp_t:
        rest = k
        for pre in ("model.language_model.", "language_model.", "model.", ""):
            if rest.startswith(pre):
                rest = rest[len(pre):]
                break
        if rest.startswith("mtp.layers."):
            seg = rest[len("mtp.layers."):].split(".")
            if seg and seg[0].isdigit():
                layer_idx.add(int(seg[0]))
    print("R382_MTP_LAYER_IDX", sorted(layer_idx))

    # the draft's per-layer module census: the class families the
    # draft backbone reuses (attn + HC + the FULL MoE, the donor's
    # Qwen4ExpMultiTokenPredictor shape)
    fams = {}
    for _, k, _, _ in mtp_t:
        rest = k
        for pre in ("model.language_model.", "language_model.", "model.", ""):
            if rest.startswith(pre):
                rest = rest[len(pre):]
                break
        m = rest.split(".")
        if len(m) >= 4 and m[0] == "mtp" and m[1] == "layers":
            fam = "mtp.layers.{}.{}".format(m[2], m[3])
            fams[fam] = fams.get(fam, 0) + 1
    for f in sorted(fams):
        print("R382_MTP_FAMILY", f, fams[f])

    # quant posture: any mtp scale tensors? (block-fp8 mtp vs unquantized)
    mtp_scale_names = [k for _, k, _, _ in mtp_t if "scale" in k.lower()]
    print("R382_MTP_SCALE_COUNT", len(mtp_scale_names))
    for k in sorted(mtp_scale_names)[:20]:
        print("R382_MTP_SCALE", k)

    # the embedding-sharing question: a dedicated draft embed would be
    # mtp.embed_tokens.* -- mtp_use_dedicated_embeddings false says ABSENT
    ded = [k for _, k, _, _ in mtp_t if "embed" in k]
    print("R382_MTP_EMBED_TENSORS", len(ded))

    # the main-model lm_head presence (the tie_word_embeddings question)
    lmh = []
    for s in shards:
        h = _hdr(s)
        for k in h:
            if k.endswith("lm_head.weight") or ".shared_head." in k:
                lmh.append((os.path.basename(s), k, h[k]["dtype"], h[k]["shape"]))
    for base, k, dt, sh in sorted(lmh):
        print("R382_LM_HEAD_SURFACE", base, k, dt, sh)
    print("R382_WEIGHTS_DONE")


def _try(label, fn):
    try:
        fn()
    except Exception as e:  # noqa: BLE001 - record, never die
        print("R382_FAIL", label, type(e).__name__, str(e)[:300])
        traceback.print_exc()


def mode_wheel(d):
    print("R382_WHEEL_START")
    import vllm
    print("R382_VLLM_FILE", vllm.__file__)
    print("R382_VLLM_VERSION", vllm.__version__)

    # (1) the pydantic-field census BEFORE any construction: does the
    # pinned wheel's SpeculativeConfig carry index_share_for_mtp_iteration?
    from vllm.config.speculative import SpeculativeConfig
    fields = set(getattr(SpeculativeConfig, "model_fields", {}).keys()) \
        if hasattr(SpeculativeConfig, "model_fields") else set(dir(SpeculativeConfig))
    has_share = "index_share_for_mtp_iteration" in fields
    print("R382_SPEC_HAS_INDEX_SHARE", has_share)
    if not has_share:
        near = sorted(f for f in fields if "index" in f or "share" in f)
        print("R382_SPEC_NEAR_FIELDS", near)

    # (2) the construction probe: exactly the recipe command shape
    # (--speculative-config mtp k=3 + index_share true) on the staged
    # FP8 checkpoint, tp=2 mirroring the leg. THE FULL PLUGIN CHAIN
    # FIRST (run 2's lesson, run 1's miss): in a SERVE process the
    # fork's general-plugin entry register_model() applies BOTH halves
    # the bare docker-run lacks -- the qwen4_moe_config adapter
    # (model_type -> qwen4_exp, the r356 P73 law; run 1 died at the
    # config parse without it) AND the architecture registrations
    # (Qwen4MoeForConditionalGeneration -> this fork's XPU class, the
    # draft Qwen4ExpMTP already registered; run 2 applied only the
    # adapter half and ModelConfig died at the architecture check:
    # "architectures ['Qwen4MoeForConditionalGeneration'] are not
    # supported"). register_model() is exactly what every serve
    # process runs; the probe mirrors the serve process's own order.
    from vllm_gaudi.models import register_model
    register_model()
    print("R382_REGISTER_MODEL_APPLIED")

    from vllm.config import ModelConfig, ParallelConfig

    def build():
        mc = ModelConfig(model=d, trust_remote_code=True)
        print("R382_TARGET_ARCH", mc.hf_config.architectures)
        print("R382_TARGET_MODEL_TYPE", getattr(mc.hf_config, "model_type", None))
        sc = SpeculativeConfig(
            method="mtp",
            num_speculative_tokens=3,
            index_share_for_mtp_iteration=True,
            model=d,
            target_model_config=mc,
            target_parallel_config=ParallelConfig(tensor_parallel_size=2),
        )
        print("R382_SPEC_BUILT_OK")
        print("R382_SPEC_METHOD", sc.method)
        print("R382_SPEC_NUM_SPEC_TOKENS", sc.num_speculative_tokens)
        print("R382_SPEC_NPREDICT", getattr(sc, "n_predict", None))
        if getattr(sc, "index_share_for_mtp_iteration", None) is not None:
            print("R382_SPEC_INDEX_SHARE", sc.index_share_for_mtp_iteration)
        dmc = sc.draft_model_config
        print("R382_DRAFT_ARCH", dmc.hf_config.architectures)
        print("R382_DRAFT_MODEL_TYPE", dmc.hf_config.model_type)
        print("R382_DRAFT_N_LAYERS",
              getattr(dmc.hf_config, "num_hidden_layers", None))
        print("R382_DRAFT_QUANT", dmc.quantization)
    _try("build", build)

    # (3) the same probe WITHOUT the index_share field (the pinned-wheel
    # fallback shape -- what the leg can lawfully pass if (1) says absent)
    def build_plain():
        mc = ModelConfig(model=d, trust_remote_code=True)
        sc = SpeculativeConfig(
            method="mtp",
            num_speculative_tokens=3,
            model=d,
            target_model_config=mc,
            target_parallel_config=ParallelConfig(tensor_parallel_size=2),
        )
        print("R382_SPEC_PLAIN_BUILT_OK")
        print("R382_SPEC_PLAIN_DRAFT_ARCH",
              sc.draft_model_config.hf_config.architectures)
    _try("build_plain", build_plain)

    # (4) the mtp-resolution source: the wheel's own qwen4 branch
    import inspect
    src = inspect.getsource(sys.modules["vllm.config.speculative"])
    lines = src.split("\n")
    hits = [i for i, ln in enumerate(lines)
            if "mtp" in ln.lower() or "index_share" in ln.lower()]
    print("R382_SPEC_SRC_LINES", len(lines))
    print("R382_SPEC_SRC_MTP_HITS", len(hits))
    for i in hits:
        print("R382_SPEC_SRC", i + 1, lines[i][:200])
    print("R382_WHEEL_DONE")


if __name__ == "__main__":
    mode, model_dir = sys.argv[1], sys.argv[2]
    if mode == "weights":
        mode_weights(model_dir)
    elif mode == "wheel":
        mode_wheel(model_dir)
    else:
        raise SystemExit("modes: weights | wheel")

PYEOF

docker run --rm --entrypoint /opt/venv/bin/python3 \
  -v "$BANK":/bank:ro -v /models:/models:ro \
  "$IMG" /bank/r382_mtp_survey.py wheel "$MODEL" \
  > "$BANK/wheel_survey.txt" 2>"$BANK/wheel_survey.err"
T2RC=$?
echo "R382_T2_RC $T2RC"
WHEELN=$(grep -c "" "$BANK/wheel_survey.txt" || true)
ERRN=$(grep -c "" "$BANK/wheel_survey.err" || true)
echo "R382_T2_LINES $WHEELN (err $ERRN)"
# the known sycl-loader class is an EXPECTED miss (the r379 law): record,
# never gate. Everything T2 captures rides wheel_survey.txt.
grep -E "^R382_(FAIL|ADAPTER|TARGET|SPEC_HAS|SPEC_BUILT|SPEC_NPREDICT|SPEC_INDEX|DRAFT|SPEC_SRC)" \
  "$BANK/wheel_survey.txt" 2>/dev/null | head -60 || true
echo "R382_T2_DONE"

# --- T3: the weights census (host python3, stdlib only) ---------------------
python3 "$BANK/r382_mtp_survey.py" weights "$MODEL" \
  > "$BANK/weights_survey.txt" 2>"$BANK/weights_survey.err"
T3RC=$?
echo "R382_T3_RC $T3RC"
[ "$T3RC" -eq 0 ] || { echo "R382_T3_FAILED (host census rc=$T3RC)"; cat "$BANK/weights_survey.err"; exit 1; }

# --- the gates: completion + the locally-verified known truths ----------------
W="$BANK/weights_survey.txt"
grep -q "^R382_WEIGHTS_DONE" "$W" \
  || { echo "R382_WEIGHTS_INCOMPLETE"; exit 1; }
echo "R382_WEIGHTS_DONE_OK"
grep -q '"num_hidden_layers": 1' "$W" \
  || { echo "R382_CFG_MTP_FIELDS_MISSING (the mtp block shape differs from the banked r353 config)"; exit 1; }
grep -q '^R382_CFG_MTP_NUM_LAYERS 1$' "$W" \
  || { echo "R382_CFG_MTP_NUM_LAYERS_BAD"; exit 1; }
echo "R382_CFG_MTP_FIELDS_OK (num_hidden_layers=1, the 1-layer draft spec)"
grep -q '^R382_CFG_MTP_DEDICATED_EMBED False$' "$W" \
  || { echo "R382_CFG_DEDICATED_EMBED_UNEXPECTED"; exit 1; }
SHN=$(grep -c "^R382_SHARED_HEAD_TENSOR " "$W" || true)
echo "R382_SHARED_HEAD_TENSORS $SHN"
MTN=$(grep -c "^R382_MTP_TENSOR " "$W" || true)
echo "R382_MTP_TENSORS $MTN"
[ "$MTN" -gt 0 ] \
  || { echo "R382_MTP_WEIGHTS_ABSENT (no mtp tensors in the FP8 checkpoint -- a FINDING, but the leg design must know: banked as the survey's answer, rerun after inspection)"; }
grep -n "^R382_MTP_TENSOR \|^R382_MTP_SCALE\|^R382_MTP_LAYER_IDX\|^R382_NTC_MTP\|^R382_LM_HEAD_SURFACE" "$W" | head -100
echo "R382_SURVEY_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
