#!/usr/bin/env python3
"""r384_draft_census.py -- the P7.7 deep-analysis RIG half: the exact
per-tensor byte census of the qwen4 MTP draft weights, read from the
staged FP8 checkpoint's own safetensors headers (pure stdlib, HOST
python3 -- the arc image's .pth torch auto-import kills in-image
probes, the r379 law). READ-ONLY: no GPU, no containers, W14
untouched -- the r379/r382 survey class.

Why this census: the r383 A/B measured the spec memory cost at
-251,414 pool tokens (-43.7%); the W13 draft-quant decision (pack the
draft's DENSE projections to mxfp4, the dense-lane arm) needs the
EXACT byte size of the dense-bf16 class vs the already-block-fp8
expert class -- the recovery slice decides the arm, acceptance is the
arbiter (the k-precision law). The r382 survey recorded NAMES + the
family arithmetic (1565 tensors); this census records the BYTES.

The byte source: the safetensors header carries per-tensor
data_offsets -- the byte span is header-authoritative, no numel/dtype
arithmetic. The shared-surface check (no mtp.embed_tokens /
mtp.lm_head tensors; the draft shares the main model's embed + head at
load) is re-proven from the same headers: the vocab-wide tensors exist
ONCE at top level, never under mtp.*.
"""

import json
import os
import struct
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", newline="\n")

# the r382 survey record (weights_survey.txt): the mtp tensors live in
# exactly these three shards of the 33-shard FP8 checkpoint
EXPECTED_SHARDS = {"model-00031-of-00033.safetensors": 1542,
                   "model-00032-of-00033.safetensors": 9,
                   "model-00033-of-00033.safetensors": 14}
EXPECTED_TOTAL = 1565
EXPECTED_SCALES = 768

DTYPE_SIZE = {"F32": 4, "BF16": 2, "F16": 2, "F64": 8, "I64": 8, "I32": 4,
              "I16": 2, "I8": 1, "U8": 1, "BOOL": 1, "F8_E4M3": 1,
              "F8_E5M2": 1, "F8_E4M3FN": 1, "U64": 8, "U32": 4}


def shard_map(path):
    """{name: (dtype, shape, nbytes, shard)} for one safetensors file."""
    out = {}
    with open(path, "rb") as fh:
        (hlen,) = struct.unpack("<Q", fh.read(8))
        hdr = json.loads(fh.read(hlen).decode("utf-8"))
    base = os.path.basename(path)
    for k, v in hdr.items():
        if k.startswith("__"):
            continue
        nbytes = v["data_offsets"][1] - v["data_offsets"][0]
        want = DTYPE_SIZE[v["dtype"]]
        for d in v["shape"]:
            want *= d
        if want != nbytes:
            print("R384_BYTE_MISMATCH {} {} span={} numel={} BAD".format(
                k, v["dtype"], nbytes, want))
            return None
        out[k] = (v["dtype"], v["shape"], nbytes, base)
    return out


def main(argv):
    if len(argv) != 2:
        print("usage: r384_draft_census.py <model_dir>")
        return 2
    mdir = argv[1]
    files = sorted(f for f in os.listdir(mdir) if f.endswith(".safetensors"))
    print("R384_CENSUS_START {} shards={}".format(mdir, len(files)))

    mtp = {}
    shared_surface = []
    per_shard = {}
    for f in files:
        m = shard_map(os.path.join(mdir, f))
        if m is None:
            return 1
        n = 0
        for k, v in m.items():
            if k.startswith("mtp."):
                mtp[k] = v
                n += 1
            elif k.endswith("embed_tokens.weight") or k.endswith("lm_head.weight"):
                shared_surface.append((f, k, v[0], v[1], v[2]))
        if n:
            per_shard[f] = n
    print("R384_SHARD_MAP " + json.dumps(per_shard, sort_keys=True))
    if per_shard != EXPECTED_SHARDS:
        print("R384_SHARD_MAP_MISMATCH (want {} total {})".format(
            EXPECTED_SHARDS, EXPECTED_TOTAL))
        return 1
    if len(mtp) != EXPECTED_TOTAL:
        print("R384_COUNT_MISMATCH {} != {}".format(len(mtp), EXPECTED_TOTAL))
        return 1

    # classify: expert weights / expert scales / the dense class
    exp_w = exp_s = dense = 0
    exp_w_n = exp_s_n = dense_n = 0
    dense_list = []
    for k in sorted(mtp):
        dt, sh, nb, _b = mtp[k]
        if ".mlp.experts." in k:
            if "scale" in k.lower():
                exp_s += nb
                exp_s_n += 1
            else:
                exp_w += nb
                exp_w_n += 1
        else:
            dense += nb
            dense_n += 1
            dense_list.append((k, dt, sh, nb))
    if exp_w_n != 768 or exp_s_n != EXPECTED_SCALES:
        print("R384_EXPERT_COUNT_MISMATCH weights={} scales={}".format(
            exp_w_n, exp_s_n))
        return 1
    print("R384_EXPERT_WEIGHTS n={} bytes={} ({:.3f} GiB)".format(
        exp_w_n, exp_w, exp_w / 1073741824.0))
    print("R384_EXPERT_SCALES n={} bytes={}".format(exp_s_n, exp_s))
    print("R384_DENSE_CLASS n={} bytes={} ({:.3f} MiB)".format(
        dense_n, dense, dense / 1048576.0))
    for k, dt, sh, nb in dense_list:
        print("R384_DENSE_TENSOR {} {} {} {}".format(k, dt, sh, nb))

    total = exp_w + exp_s + dense
    print("R384_DRAFT_TOTAL bytes={} ({:.3f} GiB) dense_share={:.4f}".format(
        total, total / 1073741824.0, dense / float(total)))

    for f, k, dt, sh, nb in sorted(shared_surface):
        print("R384_SHARED_SURFACE {} {} {} {} bytes={}".format(
            f, k, dt, sh, nb))
    n_sh = len(shared_surface)
    if n_sh != 2:
        print("R384_SHARED_SURFACE_UNEXPECTED n={}".format(n_sh))
        return 1
    print("R384_CENSUS_DONE mtp_tensors={} dense_bytes={} expert_w_bytes={}"
          " shared_surface=2".format(EXPECTED_TOTAL, dense, exp_w))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
