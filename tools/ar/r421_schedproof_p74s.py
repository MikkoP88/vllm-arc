# SPDX-License-Identifier: Apache-2.0
"""r421_schedproof_p74s.py — the r421 offline CPU proof on the p74s image.

THE CONVICTION (the r420 bank's evidence, closed to root cause by analysis):
upstream v0.30.0's generate_scheduler_kv_cache_config deep-copies the worker
KVCacheConfig and FLATTENS every UniformTypeKVCacheSpecs wrapper group to its
FIRST per-layer spec (next(iter(...))). On the qwen4 hybrid lane the wrapper
over the 22 per-layer attention specs has the 11 compressed idx
MLAAttentionSpec members FIRST in its dict, so the scheduler-side walk of
the installed lmcint adapter classified all 22 layer names as idx, found NO
full-attention group, left _fa_group_idx at 0 (the MAMBA group-0 tracker
table) and _attn_block_size at None -- every attention store/load used the
MAMBA group-0 slot plan while the request's REAL fa-group rows were never
addressed: the p2-SALAD output + 0-of-1536 MTP acceptance over byte-true
transfers (the r420 verdict: the seam faithful, the plan wrong). The upstream
flatten itself is removed by 43c1db8c (#61452, first released v0.35.0).

THE REPLAY LAW: CP3/CP4 drive the REAL wheel scheduler (AsyncScheduler +
its own KVCacheManager + real Request objects) over the banked r420 cell-C
request stream, NOT a hand modelled call sequence. The engine's own step
order (core.py step_with_batch_queue) is mirrored exactly: schedule ->
execute -> appendleft -> pop-oldest -> update_from_output, the batch queue
depth 2 (vllm_config.max_concurrent_batches), the async load through the
REAL handshake (the 0-token no-forward step stages the load, the fake
worker's inline load reports finished_recving in that same step's output,
the promotion lands through the scheduler's own
_update_from_kv_xfer_finished at the pop, and the promoted request re-enters
scheduled_new_reqs at num_computed_tokens 12672 with NO connector lookup --
the banked 12-event re-store from skip 0). The only fake seat is the
worker: a scripted ModelRunnerOutput (the verified-token chain; DEGENERATE
acceptance 0-of-k with the banked p2 shape, plus a seeded p=0.5641
re-run proving the census invariant to the acceptance model) and the
ScriptedLookup at the LookupClientFactory seam. Every request runs to its
own completion through the real check_stop (pass1 stops at EOS after 172
output tokens; pass2 at LENGTH_CAPPED 512; warmup/churn at max_tokens 2) --
NO hand decode-step counts.

THE STREAM (the banked leg's own): warmup-small ~128 tokens (0 events) then
warmup-max-batch 8195 (the fork's first-request warmup interlock; the split
law last_cache_position = floor-to-block minus one block under the eagle
drop -> 6912 + 1283 = 7 events), pass1 14931 (12 full prefill chunks + the
decode-boundary completion at chunk 12: 14931 + 45 = 14976; 13 events), 27
churn at the banked prompt counts (12 each), pass2 the SAME prompt (the
scripted 12672-token hit: 11 load + 12 re-store + 1 decode event).

THE DERIVED ORACLE (the r397 law: never a hand-copied reading): the gates
compare the replay's per-family event labels against BANKED_SIG -- the six
canonical signatures DERIVED from the r420 bank's own fm_capture_lines.txt
by the tracked sibling tool r421_derive_oracle.py (BANKED_NULLS null-block
events, 368 total) -- AND against BANKED_ABS: the SAME bank's ABSOLUTE
labels, every block id on the 301-block pool, 368 events per rank in serve
order (CP3k3). The churn family's classes are scoped PER REQUEST (its 27
requests share one signature and carry 27 distinct absolute lists -- the
ids ride the pool's free order). BANKED_ABS is a python literal the derive
tool emits and this file embeds verbatim -- never a hand copy -- pinned by
ABS_MD5 over its canonical text form (CP3k2 recomputes it over this
file's own constant at every run; the derive tool's --check mode is the
offline twin).
The canonical() body here is byte-identical to the derive tool's (md5
CANONICAL_MD5 over the line-start signature .. the next top-level def +
two blank lines), gated at run time over this file's own text.

THE DECISIVE GATES: defect side -- every attention-class event span is a
MAMBA group-0 tracker-table row or the null block 0 and NEVER one of the
request's real fa-group blocks (two-sided), and each event's block EQUALS
the tracker's group-0 row at the event's chunk index. Fixed side -- every
span is one of the SAME request's real fa-group rows, never 0, never a
mamba row, and each equals the tracker's group-5 row. The mamba-side plans
and the lookup-client call sequences must be byte-identical pre/post fix.

THE CONFIG STUB LAW: the stub VllmConfig carries exactly the fields the
wheel's Scheduler.__init__ + the manager + the split + the connector walk
read, at the banked posture (the serveC_final.log args dump). The _Node is
FAIL-LOUD: any field the wheel reads that the stub lacks raises
AttributeError with the field name (a run-time census of the read surface).
The real classes are used where semantics live in code: KVTransferConfig
(kv_role kv_both -> is_kv_consumer), and the SpeculativeConfig PREDICATE
PROPERTIES are the wheel's own property objects borrowed onto the carrier
(use_eagle/use_eagle_block_drop/use_multi_module_mtp/
max_num_new_slots_for_drafting -- method 'mtp', k=3, single nextn layer ->
True/True/False/0); SchedulerConfig.get_scheduler_cls is the wheel's own
function bound on the stub (async_scheduling -> AsyncScheduler). The four
derived VllmConfig properties ride as pinned attrs (max_concurrent_batches
2, max_in_flight_tokens 16384, num_speculative_tokens 3,
num_lookahead_tokens 3). use_v2_model_runner is PINNED False: the banked
log's model_runner line numbers match the shared V1/V2 worker file, and
the replay's census-invariance argument is recorded -- no PREEMPTED-resumed
rows, zero preemptions on this stream, the same batch-queue depth, and
identical NewRequestData rows for fresh WAITING admissions.

NUMBERED CAPTURE POINTS (staged by --upto N):

  CP0  the installed bytes: the image's lmcint kit pair + adapter + HMA
       connector + sched_tail_split + the image platform.py (which must NOT
       carry the r421 hook yet -- the proof installs it in-process), and the
       bind-mounted FIXED bytes (adapter + hook) against their passed md5s.

  CP1  the worker-form walk: a hand-built qwen4 worker KVCacheConfig (6
       groups, NB=301: 3x GDN MambaSpec x10 layers, 1x PLE MambaSpec
       tp_replicated, 1x CircularBufferSpec ring x11, 1x
       UniformTypeKVCacheSpecs over 22 per-layer specs -- 11 idx
       MLAAttentionSpec FIRST, 11 attn FullAttentionSpec) walked by the
       INSTALLED adapter at the SCHEDULER role reproduces the banked WORKER
       walk lines byte-exact (idx=11, attn=11, fa_gidx=5, fa_gidxs=[5],
       page_bytes=589824 tpp=1152, chunk forcing 1024 -> 1152).

  CP2  the defect: the REAL generate_scheduler_kv_cache_config([worker_cfg])
       flattens group 5 to a bare MLAAttentionSpec (type conviction), and the
       walk of the flattened config reproduces the banked EngineCore DEFECT
       lines byte-exact (idx=22, attn=0, fa_gidx=0, fa_gidxs=[]), with
       _fa_group_idx==0 and _attn_block_size None on the live object.

  CP3  the REAL-scheduler replay on the defect walk: the real AsyncScheduler
       (its own manager built from the flattened scheduler config) runs the
       stream; every attention slot plan is sliced per 1152-chunk from the
       scheduler's own kv_connector_metadata. Gates: the census per family,
       the derived BANKED_SIG signatures per family, the derived BANKED_ABS
       absolute labels per family (block for block), BANKED_NULLS, zero
       local hits at every admission (the banked 0.0%), zero allocate
       refusals, zero preemptions, the acceptance-model invariance (a fresh
       seeded engine reproduces the same census), and THE DECISIVE GATE --
       every attention span on the mamba group-0 tracker table or the null
       block, never the request's fa-group blocks, and the tracker-row
       identity per event.

  CP4  the fix: the bind-mounted sched_kv_config_handoff hook installed
       in-process on vllm.v1.engine.core (idempotent, fail-loud on wheel
       drift); the wrapped generate_scheduler_kv_cache_config attaches
       arc_worker_kv_cache_config; the FIXED adapter (loaded by path under a
       distinct module name; the kit is all-absolute imports) walks
       source=handoff and reproduces the worker-form lines (fa_gidx=5,
       attn=11, idx=11); the fixed adapter on an UNHOOKED flatten raises
       the r421 fail-loud ValueError; the fixed wrapper is registered at
       the factory under a PRIVATE name (the registry dup-raises; the
       loader resolves an injected sys.modules object) and the REAL
       scheduler built on it re-runs the SAME stream: every count, every
       mamba-side plan, and every lookup-client call sequence
       byte-identical, and every attention span on the request's REAL
       fa-group rows (the fix gate) with the tracker group-5 row identity;
       no fixed-side family reproduces the banked DEFECT labels (the
       absolute oracle's discriminator).

Offline discipline (the r418/r420 recipe): a CPU transient, --network none,
NO engine boot, NO GPU. W14 stays up untouched. The fake seats sit at the
worker output and the LookupClientFactory seam only -- every
scheduler-side mechanism above them (the manager, the split, the
connector, the handshake, the metadata law, check_stop) is the image's
own code.

Final verdict line: R421_SCHEDWALK_OK (all checks green) or
R421_SCHEDWALK_FAIL (the FAILS list follows).
"""

from __future__ import annotations

import os

# The banked serve env chain (serve_arc_b70.sh LMC_ENV): read BEFORE the
# third-party imports so lmcache_get_or_create_config sees the lane's
# posture (chunk 1024 -> the walk forces 1152; save_decode_cache on).
_LMC_ENV = {
    "LMCACHE_USE_EXPERIMENTAL_API": "True",
    "LMCACHE_MAX_LOCAL_CPU_SIZE": "16",
    "LMCACHE_LOCAL_CPU": "True",
    "LMCACHE_EVICT_POLICY": "lr_u",
    "LMCACHE_CHUNK_SIZE": "1024",
    "LMCACHE_SAVE_DECODE_CACHE": "True",
    "LMCACHE_MIN_RETRIEVE_TOKENS": "1024",
    "LMCACHE_LOG_LEVEL": "INFO",
    "LMCACHE_DISABLE_PINNED_MEMORY": "1",
    "LMCACHE_TRACK_USAGE": "false",
}
for _k, _v in _LMC_ENV.items():
    os.environ.setdefault(_k, _v)

import argparse  # noqa: E402
from collections import deque  # noqa: E402
import contextlib  # noqa: E402
import hashlib  # noqa: E402
import importlib  # noqa: E402
import importlib.util  # noqa: E402
import logging  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

# Third Party
import torch  # noqa: E402

sys.dont_write_bytecode = True

FAILS: list[str] = []
CHECKS = 0
PREFIX = "[r421proof]"

# ---- the image's installed bytes (the r420 manifest re-proof) ----------
# Paths relative to the vllm_gaudi package dir in the image.
IMAGE_MD5 = {
    "xpu/patches/lmcint/vllm_v1_adapter.py":
        "1c4ae5e92f6179db074c93952d89a869",
    "xpu/patches/lmcint/lmc_kvfmt_detector.py":
        "563832177444610436af5d15639ed46c",
    "xpu/patches/lmcint/lmc_twohs_transfer.py":
        "6c4dd9f4372b895a8bfa7811b3ab9619",
    "xpu/patches/lmcache_hma_connector.py":
        "8348b5bbf3d1ea1d318594d2e7740ccf",
    "xpu/patches/sched_tail_split.py":
        "05161b4d1368ab972fb19ef97ffd8528",
    # the image's platform must NOT carry the r421 hook entry yet -- the
    # proof installs the hook itself in CP4.
    "xpu/platform.py": "c92d5dc2d8212f29342364b9b6120604",
}

# ---- the banked walk lines (r420 serveC_final.log, byte-exact) ----------
WALK_IDX_11 = (
    "LMCache compressed idx layers: 11 (third cache class; block=1152 "
    "head=128 tokens_per_state=4 dtype=torch.float8_e4m3fn)"
)
WALK_CHUNK_FORCE = (
    "Hybrid model: forcing lmcache chunk_size 1024 -> 1152 "
    "(mamba tokens_per_page)"
)
WALK_WORKER = (
    "LMCache hybrid mode: attn layers=11 mamba layers=31 (fa_gidx=5 "
    "fa_gidxs=[5] mamba_gidxs=[0, 1, 2, 3] page_bytes=589824 tpp=1152)"
)
WALK_IDX_22 = (
    "LMCache compressed idx layers: 22 (third cache class; block=1152 "
    "head=128 tokens_per_state=4 dtype=torch.float8_e4m3fn)"
)
WALK_DEFECT = (
    "LMCache hybrid mode: attn layers=0 mamba layers=31 (fa_gidx=0 "
    "fa_gidxs=[] mamba_gidxs=[0, 1, 2, 3] page_bytes=589824 tpp=1152)"
)
WALK_SOURCE_HANDOFF = (
    "LMCache scheduler walk source=handoff (fa_gidx=5 fa_gidxs=[5] "
    "idx_layers=11)"
)

# ---- the DERIVED oracle (r421_derive_oracle.py over the r420 bank) -------
# BANKED_SIG is DERIVED from the r420 bank's own fm_capture_lines.txt (the
# derive tool's D1-D6 gates over results/2026-12-12-p77-r420-lmc-cellc/):
# the canonical signature per family, the churn family scoped PER REQUEST
# (its 27 requests share ONE signature and carry 27 DISTINCT absolute
# label lists). BANKED_ABS is the SAME bank's ABSOLUTE labels -- every
# block id on the 301-block pool, 368 events per rank in serve order -- a
# python literal the derive tool emits (its banked_abs_block.txt) and
# this file embeds VERBATIM -- never a hand copy -- pinned by ABS_MD5
# over its canonical text form (CP3k2 recomputes it over this file's own
# constant at run time; the derive tool's --check mode, D8, is the
# offline twin). Never hand-edited.
BANKED_SIG = {
    "warmup": "00000ab",
    "pass1": "000000abcdbcd",
    "churn": "000000abcdbc",
    "load": "0000000000a",
    "restore": "0000000000a0",
    "decode2": "a",
}
BANKED_NULLS = 194   # the (0, 0) null-block events per rank
BANKED_TOTAL = 368
CANONICAL_MD5 = "2eb045b0c8091ecc711d83c853115ab3"
BANKED_ABS = {
    "warmup": (
        "0-0 0-0 0-0 0-0 0-0 18-18 17-17"),
    "pass1": (
        "0-0 0-0 0-0 0-0 0-0 0-0 29-29 2-2 28-28 5-5 2-2 28-28 5-5"),
    "churn": (
        "0-0 0-0 0-0 0-0 0-0 0-0 11-11 15-15 50-50 48-48 15-15 50-50 0-0 0-0 0-0 0-0 0-0 0-0 66-66 28-28 "
        "65-65 7-7 28-28 65-65 0-0 0-0 0-0 0-0 0-0 0-0 82-82 54-54 81-81 62-62 54-54 81-81 0-0 0-0 0-0 "
        "0-0 0-0 0-0 98-98 70-70 97-97 78-78 70-70 97-97 0-0 0-0 0-0 0-0 0-0 0-0 114-114 86-86 113-113 "
        "94-94 86-86 113-113 0-0 0-0 0-0 0-0 0-0 0-0 130-130 102-102 129-129 110-110 102-102 129-129 0-0 "
        "0-0 0-0 0-0 0-0 0-0 146-146 118-118 145-145 126-126 118-118 145-145 0-0 0-0 0-0 0-0 0-0 0-0 "
        "162-162 134-134 161-161 142-142 134-134 161-161 0-0 0-0 0-0 0-0 0-0 0-0 178-178 150-150 177-177 "
        "158-158 150-150 177-177 0-0 0-0 0-0 0-0 0-0 0-0 194-194 166-166 193-193 174-174 166-166 193-193 "
        "0-0 0-0 0-0 0-0 0-0 0-0 210-210 182-182 209-209 190-190 182-182 209-209 0-0 0-0 0-0 0-0 0-0 0-0 "
        "226-226 198-198 225-225 206-206 198-198 225-225 0-0 0-0 0-0 0-0 0-0 0-0 242-242 214-214 241-241 "
        "222-222 214-214 241-241 0-0 0-0 0-0 0-0 0-0 0-0 258-258 230-230 257-257 238-238 230-230 257-257 "
        "0-0 0-0 0-0 0-0 0-0 0-0 274-274 246-246 273-273 254-254 246-246 273-273 0-0 0-0 0-0 0-0 0-0 0-0 "
        "290-290 262-262 289-289 270-270 262-262 289-289 0-0 0-0 0-0 0-0 0-0 0-0 23-23 278-278 24-24 "
        "286-286 278-278 24-24 0-0 0-0 0-0 0-0 0-0 0-0 35-35 294-294 36-36 14-14 294-294 36-36 0-0 0-0 "
        "0-0 0-0 0-0 0-0 52-52 19-19 53-53 43-43 19-19 53-53 0-0 0-0 0-0 0-0 0-0 0-0 68-68 31-31 69-69 "
        "60-60 31-31 69-69 0-0 0-0 0-0 0-0 0-0 0-0 84-84 13-13 85-85 76-76 13-13 85-85 0-0 0-0 0-0 0-0 "
        "0-0 0-0 100-100 26-26 101-101 92-92 26-26 101-101 0-0 0-0 0-0 0-0 0-0 0-0 116-116 56-56 117-117 "
        "108-108 56-56 117-117 0-0 0-0 0-0 0-0 0-0 0-0 132-132 72-72 133-133 124-124 72-72 133-133 0-0 "
        "0-0 0-0 0-0 0-0 0-0 148-148 88-88 149-149 140-140 88-88 149-149 0-0 0-0 0-0 0-0 0-0 0-0 164-164 "
        "104-104 165-165 156-156 104-104 165-165 0-0 0-0 0-0 0-0 0-0 0-0 180-180 120-120 181-181 172-172 "
        "120-120 181-181"),
    "load": (
        "0-0 0-0 0-0 0-0 0-0 0-0 0-0 0-0 0-0 0-0 196-196"),
    "restore": (
        "0-0 0-0 0-0 0-0 0-0 0-0 0-0 0-0 0-0 0-0 196-196 0-0"),
    "decode2": (
        "172-172"),
}
ABS_MD5 = "826a3337e44b31256618e1509f50b15b"
LETTERS = "abcdefghijklmnopqrstuvwxyz"

CHURN_REQS = 27
CHURN_EVENTS_PER_REQ = 12

# the leg's own event census, in serve order: (family, events per rank)
CENSUS = (
    ("warmup", 7),
    ("pass1", 13),
    ("churn", CHURN_REQS * CHURN_EVENTS_PER_REQ),
    ("load", 11),
    ("restore", 12),
    ("decode2", 1),
)


def canonical(labels):
    """Spans -> the canonical signature: (0, 0) reads '0' (the null
    block), every other distinct span an equality-class letter in
    first-appearance order."""
    order = []
    out = []
    for lo, hi in labels:
        if (lo, hi) == (0, 0):
            out.append("0")
            continue
        if (lo, hi) not in order:
            order.append((lo, hi))
        k = order.index((lo, hi))
        if k >= len(LETTERS):
            raise ValueError(f"more than {len(LETTERS)} equality classes")
        out.append(LETTERS[k])
    return "".join(out)


def canonical_body_md5(text):
    """The md5 over this file's canonical() body -- the same span law the
    derive tool gates (def canonical( .. the next top-level def/class,
    exactly two blank lines between), proving the two bodies agree. The
    start anchors at a LINE start: a bare text.index() anchors inside any
    prose that quotes the law (the a7/a8 CP3l defect -- this file's own
    module docstring quotes the literal, a 9541-byte slice from the
    docstring to the CENSUS tuple instead of the 587-byte body)."""
    m0 = re.search(r"^def canonical\(", text, re.M)
    if m0 is None:
        raise ValueError("this file defines no line-start canonical()")
    start = m0.start()
    m = re.search(r"\n\n\n(?=(?:def|class) )", text[start:])
    if m is None:
        raise ValueError("no top-level statement follows canonical()")
    return hashlib.md5(text[start:start + m.end()].encode()).hexdigest()


def spans_of(labels):
    """Event labels -> the (lo, hi) span pairs (the derive tool's form)."""
    return [span_range(lbl) for lbl in labels]


def parse_abs(s):
    """A BANKED_ABS family string ('<lo>-<hi> <lo>-hi> ...') -> the
    (lo, hi) span pairs (spans_of's form)."""
    return [tuple(int(x) for x in lab.split("-")) for lab in s.split()]


CHURN_PROMPT_TOKENS = [
    14929, 14899, 14932, 14942, 14940, 14923, 14926, 14895, 14911,
    14899, 14853, 14854, 14897, 14916, 14924, 14897, 14902, 14903,
    14907, 14901, 14905, 14932, 14921, 14930, 14912, 14883, 14933,
]
# the fork's first-request warmup interlock (the live warmup family): a
# small stage (~128 tokens, 0 events) shaping the pool's free order, then
# the max-batch stage -- "lorem ipsum dolor sit amet " x 1639 = 8195
# tokens. The split law (last_cache_position = floor-to-block minus one
# block under the eagle drop): S1 6912 (6 chunks) + the 1283-token final
# chunk = the banked 7 events.
WARMUP_SMALL_TOKENS = 128
WARMUP_MAXBATCH_TOKENS = 8195
# pass1: 14931 prompt tokens; the live completion is 172 = 171 script
# tokens + the model EOS (the worker emits EOS_ID at output index 171;
# the real check_stop stops FINISHED_STOPPED). pass2 runs the SAME
# prompt to LENGTH_CAPPED at max_tokens 512 (never EOS).
PASS1_TOKENS = 14931
PASS1_OUTPUT_TOKENS = 172
PASS2_MAX_TOKENS = 512
SHORT_MAX_TOKENS = 2          # warmup/churn: max_tokens with ignore_eos
EOS_ID = 151645
# the live p1 MTP acceptance (110 of 195) for the SEEDED worker re-run
# (the census-invariance gate); the DEGENERATE model matches the banked
# p2 shape (0 of k drafts accepted).
P1_ACCEPT_P = 0.5641
ACCEPT_SEED = 0
PASS2_HIT = 12672         # 11 chunks scripted through the async handshake
NB = 301
BS = 1152
FA_GROUP = 5              # the wrapper group's index (both configs)
SPAN_SUFFIX = f"of{NB}"
MAX_SCHEDULED_TOKENS = 8192  # the banked max_num_batched_tokens
# The banked MTP posture (serveC_final.log args dump): method 'mtp',
# num_speculative_tokens 3 -- MTP k4 (ARC_SPEC=3).
NUM_SPEC = 3
# The single MTP layer (the banked boot line "num_mtp_layers: 1" and the
# "multiple times of forward on same MTP layer" warning).
MTP_LAYERS = 1
# One live eagle/mtp decode step schedules the verified token plus the k
# draft positions; the worker output chain is [accepted drafts..., bonus]
# (length 1 + accepted, capped at 1 + k).
DECODE_STEP_TOKENS = 1 + NUM_SPEC
# CacheConfig.prefix_caching_hash_algo default (vllm/config/cache.py:132);
# the banked args dump carries no override.
HASH_ALGO = "sha256"


def check(name: str, ok: bool, detail: str = "") -> None:
    global CHECKS
    CHECKS += 1
    tag = "PASS" if ok else "FAIL"
    line = f"{PREFIX} {tag} {name}"
    if detail:
        line += f" | {detail}"
    print(line, flush=True)
    if not ok:
        FAILS.append(name)


def md5_file(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def span_range(label: str) -> tuple[int, int]:
    """lo-hi of one event label (hi == lo unless a plan spans blocks)."""
    lo_hi = label.split(SPAN_SUFFIX)[0].split("-")
    return int(lo_hi[0]), int(lo_hi[-1])


class _Cap(logging.Handler):
    """Collect formatted vllm-tree log lines (the walk logs under vllm.*)."""

    def __init__(self) -> None:
        super().__init__(level=1)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        # capture must never kill the leg
        with contextlib.suppress(Exception):
            self.lines.append(record.getMessage())


class _ScriptedLookup:
    """The fake at the LookupClientFactory seam.

    Models the banked store-then-retrieve semantics: the FIRST lookup of a
    token stream misses; every later lookup of the SAME stream returns the
    scripted hit (pass1 stores, pass2 -- the same prompt -- retrieves). The
    joint mamba pair ("m-<rid>") answers the full bound, matching the banked
    joint-hit behavior (the live mamba engine had the boundary banked). All
    calls are recorded with the lookup id NORMALIZED (uuid4 ids are not
    reproducible; "m-<rid>" kept verbatim) so the pre/post-fix sequences
    compare equal.
    """

    def __init__(self, name: str, hits_by_len: dict[int, int]):
        self.name = name
        self.hits_by_len = dict(hits_by_len)
        self.seen: dict[tuple, int] = {}
        self.calls: list[tuple] = []

    def _norm(self, lookup_id):
        if lookup_id is None:
            return "None"
        if str(lookup_id).startswith("m-"):
            return str(lookup_id)
        return "uuid"

    def lookup(self, token_ids, lookup_id=None, request_configs=None):
        n = len(token_ids) if token_ids is not None else 0
        self.calls.append((self.name, self._norm(lookup_id), n))
        if str(lookup_id).startswith("m-"):
            return n
        key = tuple(token_ids) if token_ids is not None else ()
        self.seen[key] = self.seen.get(key, 0) + 1
        if self.seen[key] >= 2:
            # the seeded hit (pass2) or a plain miss -- NEVER None:
            # None is the connector's async-pending class (the
            # scheduler parks the request in skipped_waiting forever,
            # scheduler.py:942-948), and the offline proof has no
            # async lookups. The REAL client's empty-store miss is 0
            # (the dbg3/dbg4-p0 live-client evidence).
            return self.hits_by_len.get(n, 0)
        # the FIRST lookup of a stream is the store-then-retrieve
        # miss: 0, sync -- the banked 0.0% external posture. Never
        # None (the async-pending class must not fire offline).
        return 0

    def clear_lookup_status(self, request_id=None):
        self.calls.append((self.name, "clear", str(request_id)))


class _FakeFactory:
    """Replaces LookupClientFactory.create_lookup_client in the adapter."""

    def __init__(self, hits_by_len: dict[int, int]):
        self.hits_by_len = hits_by_len
        self.clients: list[_ScriptedLookup] = []
        self.n = 0

    def create_lookup_client(self, config, metadata, mode=None, *a, **k):
        self.n += 1
        cli = _ScriptedLookup(f"client{self.n}", self.hits_by_len)
        self.clients.append(cli)
        return cli


class _Node:
    """Minimal attribute carrier for a hand-built config node. FAIL-LOUD:
    a field the wheel reads but the stub lacks raises AttributeError
    naming the field (the run-time census of the read surface)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def __getattr__(self, name):
        raise AttributeError(f"the stub config node carries no {name!r}")


_SPEC_PREDICATES = (
    "use_eagle", "use_eagle_block_drop", "use_multi_module_mtp",
    "max_num_new_slots_for_drafting", "uses_draft_model", "use_dflash",
    "uses_dynamic_speculative_decoding", "uses_draft_kv_cache",
    "uses_extract_hidden_states", "use_ngram_gpu", "use_gemma4_mtp",
    "use_step3p5_mtp",
)


def _make_spec_config(**fields):
    """The speculative-config carrier: the WHEEL's own predicate bodies
    (the SpeculativeConfig.__dict__ entries -- plain functions and
    properties alike) bound on a plain field carrier. The real class's
    __post_init__ is target-ModelConfig machinery a model-file-less
    transient cannot run; the predicates themselves are the image's live
    code, so use_eagle / use_eagle_block_drop / use_multi_module_mtp /
    max_num_new_slots_for_drafting derive from the wheel, never from a
    hand reading."""
    from vllm.config.speculative import SpeculativeConfig
    cls = type(
        "_SpecCarrier",
        (),
        {
            "__init__": lambda self, **kw: self.__dict__.update(kw),
            "__getattr__": _Node.__getattr__,
        },
    )
    for name in _SPEC_PREDICATES:
        setattr(cls, name, SpeculativeConfig.__dict__[name])
    return cls(**fields)


def build_stub_vllm_config(connector_name="LMCacheConnectorV1"):
    """The stub VllmConfig the wheel Scheduler (+ its own KVCacheManager +
    the split + the connector walk) drives, at the banked serve posture
    (the serveC_final.log args dump): MTP k3, async scheduling, prefix
    caching sha256@1152, the mamba align mode, kv_role kv_both, cache
    block 1152. Real classes wherever semantics live in code:
    KVTransferConfig (kv_role kv_both -> is_kv_consumer), the wheel's own
    SchedulerConfig.get_scheduler_cls, the borrowed speculative
    predicates, EncoderCacheManagerConfig. Everything else is a fail-loud
    _Node carrying exactly the fields the wheel reads."""
    import types as _types

    from vllm.config.ec_manager_config import EncoderCacheManagerConfig
    from vllm.config.kv_transfer import KVTransferConfig
    from vllm.config.scheduler import SchedulerConfig

    cache_config = _Node(
        block_size=BS,
        cache_dtype="fp8_e4m3",
        kv_cache_dtype="fp8_e4m3",
        mamba_ssm_cache_dtype="float16",
        mamba_cache_mode="align",
        enable_prefix_caching=True,
        enable_kv_cache_events=False,
        use_eagle_block_drop=True,
        hash_block_size=BS,
        num_gpu_blocks=NB,
        prefix_match_unit=None,
        prefix_caching_hash_algo=HASH_ALGO,
        enable_mamba_fine_grained_prefix_cache=False,
        prefix_cache_retention_interval=0,
    )

    def _num_layers(parallel_config):
        return 32

    def _num_kv_heads(parallel_config):
        return 2

    def _head_size():
        return 256

    model_config = _Node(
        model="Qwen/Qwen4-35B-A3B",
        served_model_name="Qwen/Qwen4-35B-A3B",
        dtype="bfloat16",
        max_model_len=262144,
        use_mla=False,  # mla_enabled() strict form (lmcache_integration.utils)
        is_multimodal_model=False,
        hf_config=_Node(model_type="qwen4_moe"),
        is_encoder_decoder=False,
        is_diffusion=False,
        uses_mrope=False,
        enable_return_routed_experts=False,
        return_sampling_mask=False,
        multimodal_config=None,
        runner_type="generate",
        architectures=["Qwen4MoeForCausalLM"],
    )
    model_config.get_num_layers = _num_layers
    model_config.get_num_kv_heads = _num_kv_heads
    model_config.get_head_size = _head_size

    scheduler_config = _Node(
        max_num_seqs=64,
        max_num_batched_tokens=MAX_SCHEDULED_TOKENS,
        max_num_scheduled_tokens=MAX_SCHEDULED_TOKENS,
        max_model_len=262144,
        policy="fcfs",
        scheduler_cls=None,
        async_scheduling=True,
        long_prefill_token_threshold=0,
        scheduler_reserve_full_isl=True,
        watermark=0.0,
        enable_chunked_prefill=True,
        disable_chunked_mm_input=False,
        disable_hybrid_kv_cache_manager=False,
    )
    # the wheel's own class selection (async_scheduling -> AsyncScheduler)
    scheduler_config.get_scheduler_cls = _types.MethodType(
        SchedulerConfig.get_scheduler_cls, scheduler_config)

    parallel_config = _Node(
        world_size=2,
        rank=0,
        tensor_parallel_size=2,
        data_parallel_size=1,
        data_parallel_rank_local=0,
        data_parallel_size_local=1,
        data_parallel_index=0,
        pipeline_parallel_size=1,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
        enable_elastic_ep=False,
        use_ubatching=False,
    )

    kv_extra = {
        "use_native": True,
        "lmcache.extra_config": {"mamba_pool_ratio": 2},
    }
    kv_transfer_config = KVTransferConfig(
        kv_connector=connector_name,
        kv_connector_module_path=None,  # the factory's registry path
        kv_role="kv_both",
        kv_connector_extra_config=kv_extra,
        engine_id="arc-p40",
    )

    speculative_config = _make_spec_config(
        method="mtp",
        num_speculative_tokens=NUM_SPEC,
        disable_eagle_block_drop=False,
        parallel_drafting=False,
        num_speculative_tokens_per_batch_size=None,
        draft_model_config=_Node(
            hf_config=_Node(model_type="qwen4_moe",
                            num_nextn_predict_layers=MTP_LAYERS),
        ),
    )

    observability_config = _Node(
        per_request_spec_decode_metrics="none",
        kv_cache_metrics=False,
        kv_cache_metrics_sample=4000.0,
        enable_mfu_metrics=False,
        enable_logging_iteration_details=False,
    )

    return _Node(
        cache_config=cache_config,
        model_config=model_config,
        scheduler_config=scheduler_config,
        parallel_config=parallel_config,
        kv_transfer_config=kv_transfer_config,
        speculative_config=speculative_config,
        observability_config=observability_config,
        kv_events_config=None,
        lora_config=None,
        ec_transfer_config=None,
        ec_manager_config=EncoderCacheManagerConfig(),
        # the VllmConfig derived properties (config/vllm.py:585-690) at the
        # banked posture: async+V1 -> 2 overlapping batches, the banked
        # max_in_flight_tokens 16384, spec k3 -> num_speculative_tokens
        # and num_lookahead_tokens 3.
        max_concurrent_batches=2,
        max_in_flight_tokens=16384,
        num_speculative_tokens=NUM_SPEC,
        num_lookahead_tokens=NUM_SPEC,
        # PINNED (the watch item, recorded in the module docstring): the
        # banked log's model_runner line numbers match the shared V1/V2
        # worker file; this stream has no PREEMPTED rows, zero
        # preemptions, the same queue depth, and identical
        # fresh-admission NewRequestData rows either way.
        use_v2_model_runner=False,
        is_mm_encoder_only=False,
        is_pooling_model=False,
    )


def build_worker_config(kv_iface):
    """The hand-built qwen4 worker-form KVCacheConfig (the 6-group NB=301
    geometry of the banked boot lines).

    Groups 0-2: GDN MambaSpec x10 (573440 real padded 589824, spec k3).
    Group 3: PLE MambaSpec tp_replicated (196608 real padded 589824).
    Group 4: CircularBufferSpec ring (capacity 8, 11 layers).
    Group 5: UniformTypeKVCacheSpecs over 22 per-layer specs -- the 11 idx
    MLAAttentionSpec (page 36864, states_per_block 288) FIRST in the dict,
    then the 11 attn FullAttentionSpec (page 589824). The wrapper's
    page_size_bytes is the SUM of its members (11*36864 + 11*589824 =
    6893568 -- the TRUE stride the r420 registry announced).
    """
    MambaSpec = kv_iface.MambaSpec
    CircularBufferSpec = kv_iface.CircularBufferSpec
    FullAttentionSpec = kv_iface.FullAttentionSpec
    MLAAttentionSpec = kv_iface.MLAAttentionSpec
    UniformTypeKVCacheSpecs = kv_iface.UniformTypeKVCacheSpecs
    KVCacheGroupSpec = kv_iface.KVCacheGroupSpec
    KVCacheConfig = kv_iface.KVCacheConfig

    gdn_shapes = ((16, 128, 128), (3072, 4))
    gdn_dtypes = (torch.bfloat16, torch.float32)
    groups = []
    for g in range(3):
        spec = MambaSpec(
            block_size=BS,
            shapes=gdn_shapes,
            dtypes=gdn_dtypes,
            page_size_padded=589824,
            mamba_cache_mode="align",
            num_speculative_blocks=3,
            num_prefill_checkpoint_blocks=0,
            tp_replicated=False,
        )
        names = [f"model.layers.{g * 10 + i}.self_attn.gdn"
                 for i in range(10)]
        groups.append(KVCacheGroupSpec(layer_names=names, kv_cache_spec=spec))
    ple_spec = MambaSpec(
        block_size=BS,
        shapes=((98304,),),
        dtypes=(torch.bfloat16,),
        page_size_padded=589824,
        mamba_cache_mode="align",
        num_speculative_blocks=3,
        num_prefill_checkpoint_blocks=0,
        tp_replicated=True,
    )
    groups.append(KVCacheGroupSpec(
        layer_names=["model.layers.0.ple.conv"], kv_cache_spec=ple_spec))
    cb_spec = CircularBufferSpec(
        block_size=8,
        num_kv_heads=1,
        head_size=256,
        dtype=torch.bfloat16,
    )
    groups.append(KVCacheGroupSpec(
        layer_names=[f"model.layers.{i}.self_attn.ring" for i in range(11)],
        kv_cache_spec=cb_spec))
    per_layer = {}
    for i in range(11):
        per_layer[f"model.layers.{i}.self_attn.idx"] = MLAAttentionSpec(
            block_size=BS,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.float8_e4m3fn,
            tokens_per_state=4,
            head_size_v=0,
        )
    for i in range(11):
        per_layer[f"model.layers.{i}.self_attn.kv"] = FullAttentionSpec(
            block_size=BS,
            num_kv_heads=1,
            head_size=256,
            dtype=torch.float8_e4m3fn,
        )
    wrapper = UniformTypeKVCacheSpecs(block_size=BS, kv_cache_specs=per_layer)
    groups.append(KVCacheGroupSpec(
        layer_names=list(per_layer.keys()), kv_cache_spec=wrapper))
    return KVCacheConfig(
        num_blocks=NB,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
        prefix_cache_retention_interval=0,
        kv_cache_layout=None,
        hisparse_host_num_blocks=None,
    )


def load_module_by_path(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class _NoGrammar:
    """structured_output_manager stand-in at the banked no-grammar posture:
    the replay's requests carry use_structured_output False so the bitmask
    path never fires; accept_tokens must return True (the accept re-check
    at scheduler:2054 runs for every sampled token); validate_tokens is a
    passthrough (the wheel's own no-grammar behavior)."""

    enabled = False

    def grammar_bitmask(self, requests, structured_request_ids,
                        scheduled_spec_decode_tokens=None):
        return None

    def accept_tokens(self, request, tokens):
        return True

    def validate_tokens(self, request, tokens):
        return list(tokens)

    def clear_backend(self):
        return None


class _ScriptedWorker:
    """The fake seat at the ModelRunnerOutput boundary -- the ONLY fake
    component above the scheduler. Per step it emits the verified-token
    chain the live engine produced: DEGENERATE (0 of k drafts accepted,
    the banked p2 shape) or SEEDED (p=P1_ACCEPT_P prefix-run draws from a
    fresh Random(ACCEPT_SEED) -- the census-invariance re-run). The async
    load is INLINE, exactly as the worker-side connector stage behaves:
    the step's staged load ReqMeta rows complete within the same step and
    are reported as KVConnectorOutput(finished_recving=...).

    Row model (all derived from the SchedulerOutput itself, the real
    worker's own view): a decode row (scheduled_spec_decode_tokens
    non-empty) yields [a accepted drafts..., bonus]; a final prefill row
    (num_computed + num_scheduled >= num_tokens) yields the first sampled
    token; a non-final prefill row yields NO sample (empty row)."""

    def __init__(self, accept_p=0.0, seed=ACCEPT_SEED):
        self.accept_p = accept_p
        self.rng = random.Random(seed) if accept_p > 0.0 else None
        self.emitted: dict[str, int] = {}
        self.max_at: dict[str, int] = {}
        self.eos_at: dict[str, int | None] = {}

    def script(self, rid, max_tokens, eos_at):
        """Program one request's scripted completion law: the token budget
        (max_tokens) and the EOS output index (None = ignore EOS: the
        request runs to FINISHED_LENGTH_CAPPED, the banked p2 shape)."""
        self.max_at[rid] = max_tokens
        self.eos_at[rid] = eos_at

    def _script_token(self, rid, i):
        # deterministic per (rid, output index); the VALUES never enter a
        # gate -- only the token COUNTS shape the chunk completions
        return 1000 + (int(hashlib.md5(f"{rid}#{i}".encode()).hexdigest()[:4],
                           16) % 9000)

    def _tok(self, rid, i):
        """The scripted token at output index i: the model EOS at (and
        past) the scripted stop index, else a script token."""
        stop = self.eos_at.get(rid)
        if stop is not None and i >= stop:
            return EOS_ID
        return self._script_token(rid, i)

    def _draw(self):
        """The accepted-draft prefix run under the seeded model."""
        if self.rng is None:
            return 0
        a = 0
        for _ in range(NUM_SPEC):
            if self.rng.random() < self.accept_p:
                a += 1
            else:
                break
        return a

    @staticmethod
    def _prompt_state(so, rid):
        """(num_tokens, num_computed before this step) for one scheduled
        row -- the worker's own view of the SchedulerOutput rows."""
        for row in so.scheduled_new_reqs:
            if row.req_id == rid:
                n_tok = len(row.prompt_token_ids) if row.prompt_token_ids else 0
                return n_tok, row.num_computed_tokens
        cr = so.scheduled_cached_reqs
        for j, r2 in enumerate(cr.req_ids):
            if r2 == rid:
                # MRV1-only propagation: the wheel fills all_token_ids
                # ONLY for requests not scheduled in the prior step -- a
                # decode row never carries the key (the KeyError proved it
                # live). n_tok is read only on the prefill branch, so 0 is
                # the truthful decode-row view.
                n = (len(cr.all_token_ids[rid])
                     if rid in cr.all_token_ids else 0)
                return n, cr.num_computed_tokens[j]
        return 0, 0

    def execute(self, so):
        from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
        req_ids = list(so.num_scheduled_tokens.keys())
        sampled: list[list[int]] = []
        idx: dict[str, int] = {}
        for rid in req_ids:
            self.emitted.setdefault(rid, 0)
            idx[rid] = len(sampled)
            spec = so.scheduled_spec_decode_tokens.get(rid)
            n_tok, pre = self._prompt_state(so, rid)
            if spec:
                # a decode row: the verified chain [a drafts..., bonus],
                # capped at the request's remaining max_tokens (the real
                # sampler's own law -- the chain never overshoots the
                # budget, so the wheel's stop check never sees excess)
                a = self._draw()
                chain = [self._tok(rid, self.emitted[rid] + j)
                         for j in range(a + 1)]
                remaining = (self.max_at.get(rid, SHORT_MAX_TOKENS)
                             - self.emitted[rid])
                if remaining <= 0:
                    remaining = 1
                chain = chain[:remaining]
                self.emitted[rid] += len(chain)
                sampled.append(chain)
            elif pre + so.num_scheduled_tokens[rid] >= n_tok:
                # the final prefill chunk samples the first token
                tok = self._tok(rid, self.emitted[rid])
                self.emitted[rid] += 1
                sampled.append([tok])
            else:
                sampled.append([])
        kv_out = None
        meta = so.kv_connector_metadata
        if meta is not None:
            done = {rm.req_id for rm in meta.requests
                    if rm.load_spec is not None and rm.load_spec.can_load}
            if done:
                kv_out = KVConnectorOutput(finished_recving=done)
        return ModelRunnerOutput(req_ids=req_ids, req_id_to_index=idx,
                                 sampled_token_ids=sampled,
                                 kv_connector_output=kv_out)


def _build_engine(tag, stub_cfg, kv_config):
    """EngineCore's own construction tail (vllm/v1/engine/core.py:143-176,
    332-352), on the caller-registered spec registry: the block-size law
    (the min over PREFIX-CACHEABLE group block sizes -- the ring buffer
    opts out), num_gpu_blocks from the config's num_blocks, then the
    block-size pair from the wheel's own resolve_kv_cache_block_sizes,
    then the REAL scheduler class from the wheel's own get_scheduler_cls
    -- which builds its own KVCacheManager and its own connector through
    the factory. The caller registers the spec managers exactly once
    (EngineCore's own order: the registry before any manager)."""
    import vllm.v1.core.kv_cache_utils as kv_utils

    # core.py:340-349 verbatim: participating = the PREFIX-CACHEABLE
    # groups' block sizes (groups that opt out -- the ring buffer --
    # excluded); cache_config.block_size = min(participating or all).
    participating = [g.kv_cache_spec.block_size
                     for g in kv_config.kv_cache_groups
                     if g.kv_cache_spec.prefix_cacheable]
    resolved_bs = min(participating or [g.kv_cache_spec.block_size
                                        for g in kv_config.kv_cache_groups])
    stub_cfg.cache_config.block_size = resolved_bs
    check(f"CPX-{tag} the EngineCore block-size law (core.py:340-349): the "
          f"min over prefix-cacheable groups == 1152",
          resolved_bs == BS, f"participating={sorted(set(participating))}")
    # the follow-on validate_block_size law (core.py:352), recorded: the
    # EngineArgs block 64 divides 1152 (the banked boot's own numbers).
    print(f"{PREFIX} CPX-{tag} validate law: 1152 % 64 == "
          f"{resolved_bs % 64} (0 expected)")
    stub_cfg.cache_config.num_gpu_blocks = kv_config.num_blocks
    check(f"CPX-{tag} num_gpu_blocks == the config's num_blocks (301)",
          stub_cfg.cache_config.num_gpu_blocks == NB
          and kv_config.num_blocks == NB,
          f"num_blocks={kv_config.num_blocks}")

    # core.py:158-160 + 168-169 verbatim: the scheduler block sizes from
    # the wheel's own resolver (dcp 1 -> LCM of the group block sizes;
    # hashing at the gcd of the prefix-cacheable sizes = 1152 here).
    sbs, hbs = kv_utils.resolve_kv_cache_block_sizes(kv_config, stub_cfg)
    check(f"CPX-{tag} resolve_kv_cache_block_sizes -> (1152, 1152) (the "
          f"banked hash/block posture)",
          (sbs, hbs) == (BS, BS), f"sbs={sbs} hbs={hbs}")

    sched_cls = stub_cfg.scheduler_config.get_scheduler_cls()
    check(f"CPX-{tag} the wheel's own scheduler class selection "
          f"(async_scheduling) -> AsyncScheduler",
          sched_cls.__name__ == "AsyncScheduler",
          f"cls={sched_cls.__name__}")
    sched = sched_cls(
        vllm_config=stub_cfg,
        kv_cache_config=kv_config,
        structured_output_manager=_NoGrammar(),
        include_finished_set=False,
        log_stats=False,
        block_size=sbs,
        hash_block_size=hbs,
    )
    check(f"CPX-{tag} the constructed scheduler: block sizes 1152/1152, "
          f"the mamba split ON, eagle+block-drop ON, lookahead 1",
          sched.block_size == BS and sched.hash_block_size == BS
          and sched.need_mamba_block_aligned_split
          and sched.use_eagle and sched.use_eagle_block_drop
          and sched.num_prefill_lookahead == 1
          and sched.num_spec_tokens == NUM_SPEC
          and sched.max_num_scheduled_tokens == MAX_SCHEDULED_TOKENS
          and sched.defer_block_free,
          f"block={sched.block_size} hash={sched.hash_block_size} "
          f"split={sched.need_mamba_block_aligned_split} "
          f"eagle={sched.use_eagle} drop={sched.use_eagle_block_drop} "
          f"lookahead={sched.num_prefill_lookahead} "
          f"spec={sched.num_spec_tokens} "
          f"defer_block_free={sched.defer_block_free}")
    return sched


def new_request(rid, n_tokens, block_hasher, sampling, same_prompt_as=None):
    """A real vllm Request built as EngineCore.add_request builds it
    (vllm/v1/engine/core.py: Request.from_engine_core_request(request,
    self.request_block_hasher)) -- the hasher is live whenever prefix
    caching or a KV connector is enabled (engine.core), so the manager's
    block caching has hashes to cache by.

    The token stream is salted by the request id (overridable through
    same_prompt_as): every face's prompt is DISTINCT, as in the live bench
    (two identical prompts would let the LOCAL prefix cache or the
    scripted lookup hit where the live leg missed); pass2 replays pass1's
    prompt. The sampling params are PER REQUEST (the live bench's own):
    warmup/churn stop at max_tokens 2 with ignore_eos; pass1/pass2 carry
    the real EOS plumbing through update_from_generation_config."""
    from vllm.v1.request import Request
    salt = int(hashlib.md5((same_prompt_as or rid).encode()).hexdigest()[:8],
               16)
    toks = [(i * 2654435761 + n_tokens * 97 + salt) % 100003 + 7
            for i in range(n_tokens)]
    return Request(
        request_id=rid,
        prompt_token_ids=toks,
        sampling_params=sampling,
        pooling_params=None,
        arrival_time=time.time(),
        block_hasher=block_hasher,
    )


def family_of(rid, kind, chunk_index):
    """The banked family tag for one event. The rid families map directly;
    the pass2 STORE rows split at the promoted-junction law: the re-store
    covers chunks [0, PASS1_TOKENS // BS) from skip 0 (the banked 12-event
    restore), the decode-boundary completion is the chunk AFTER the
    prompt's full-chunk count (the banked 1-event decode2)."""
    if rid.startswith("warmup"):
        return "warmup"
    if rid == "pass1":
        return "pass1"
    if rid.startswith("churn"):
        return "churn"
    if rid == "pass2":
        if kind == "load":
            return "load"
        return "restore" if chunk_index < PASS1_TOKENS // BS else "decode2"
    return f"other:{rid}"


def collect_events(meta, rep):
    """One event per FULL 1152-token lmcache chunk of every ReqMeta row in
    the scheduler's own kv_connector_metadata -- the r414/r420 event model,
    reworked onto the real connector metadata.

    A store row saves chunks [skip_leading // BS, num_tokens_to_save // BS)
    -- the worker's own chunk truncation law (a partial tail chunk is
    never a transfer event; this is the banked decode-boundary completion:
    14931 + 45 = 14976 completes chunk 12 on ONE event). A load row covers
    [0, len(slots) // BS). The label is the r420 probe's span formula:
    min-max of the chunk's slot slice // BS. The label rides the tracker
    table the plan addressed -- the defect's whole content.

    Per row TWO views of the request's group tables are captured AT EVENT
    TIME. The WALK view is the connector's own RequestTracker
    (impl._request_trackers[rid].allocated_block_ids[g]) -- the exact
    list the slot formula indexes (adapter: slot = tracker.allocated_
    block_ids[attn_group_idx][w] * bs + off). It is APPEND-ONLY
    (NewRequestData.block_ids at the new-request step + each step's
    new_block_ids), so it never sees the mamba manager's later
    block-drops. The LIVE view is the manager's own table
    (kv_cache_manager.get_block_ids) -- the engine's truth for which
    blocks the request holds. The positional identity gates (CP3j/CP4r)
    read the walk view; the membership gates (CP3h/i, CP4p/q) read both;
    the drift between the two views is RECORDED (CP3j2), never gated --
    no banked oracle counts it (the a8 lesson: the live view is the
    wrong reference for a positional identity on the mamba group)."""
    for rm in meta.requests:
        sm = rm.slot_mapping
        if sm is None:
            continue
        slots = sm.tolist()
        rid = rm.req_id
        if rm.save_spec is not None and rm.save_spec.can_save:
            start = rm.save_spec.skip_leading_tokens
            windows = range((start // BS) * BS, (len(slots) // BS) * BS, BS)
            kind = "store"
        elif rm.load_spec is not None:
            start = 0
            windows = range(0, (len(slots) // BS) * BS, BS)
            kind = "load"
        else:
            continue
        live = rep.kv_mgr.get_block_ids(rid)
        tr = rep.eng._request_trackers.get(rid)
        if tr is None or not tr.allocated_block_ids:
            raise RuntimeError(
                f"the walk tracker for {rid} is gone at event time")
        walk = tr.allocated_block_ids
        row_idx = len(rep.rows)
        rep.rows.append((rid, tuple(walk[0]), tuple(walk[FA_GROUP]),
                         tuple(live[0]), tuple(live[FA_GROUP])))
        for w in windows:
            win = slots[w:w + BS]
            if len(win) < BS:
                break
            lo = min(win) // BS
            hi = max(win) // BS
            rep.events.append((family_of(rid, kind, w // BS), kind,
                               f"{lo}-{hi}{SPAN_SUFFIX}", rid,
                               w // BS, row_idx))
        row_fam = family_of(rid, kind, start // BS)
        if rm.mamba_slot_mapping is not None:
            rep.mamba_events.append(
                (row_fam, tuple(rm.mamba_slot_mapping.tolist())))
        if rm.mamba_chunk_pages is not None:
            rep.mamba_events.append(
                (row_fam + ":pages",
                 tuple(tuple(p) for p in rm.mamba_chunk_pages)))


class Replay:
    """The engine-step-law replay: the REAL AsyncScheduler (its own
    KVCacheManager, its own connector through the factory, real Request
    objects) + the scripted worker at the ModelRunnerOutput boundary,
    mirroring step_with_batch_queue (vllm/v1/engine/core.py:630-744) at
    queue depth max_concurrent_batches=2: schedule -> execute ->
    appendleft -> return while len(queue) < 2 AND (model_executed OR
    has_requests()) -> else pop the OLDEST and update_from_output. On
    this posture is_ec_consumer IS True (ec_transfer_config None), so
    model_executed = total_num_scheduled_tokens > 0 is set; the replay's
    simplified `len < 2 and has_requests()` is equivalent on this stream
    because every model_executed step's request is still in the
    scheduler (it finishes only at the QUEUED update_from_output) and
    the one model_executed==False step (the 0-token async-load stage)
    has the gated request still waiting. The 0-token async-load step
    appends its entry exactly as the live engine does (core.py:684-686);
    its pop delivers KVConnectorOutput(finished_recving) through the
    scheduler's own _update_from_kv_xfer_finished, and the promoted
    request re-enters scheduled_new_reqs at num_computed 12672 with NO
    connector lookup.

    The recorders are instance-attr wraps installed after the ctor (the
    only observation, never interference): the admissions
    (get_num_new_matched_tokens tuples), the local prefix hits
    (get_computed_blocks / get_computed_blocks_for_connector), and the
    allocate refusals. A step cap fails loud -- a connector that never
    drained cannot spin the replay forever."""

    STEP_CAP = 5000

    def __init__(self, sched, worker):
        self.sched = sched
        self.worker = worker
        self.kv_mgr = sched.kv_cache_manager
        # the connector's scheduler-role impl (the adapter instance): the
        # walk's own RequestTracker tables live here
        self.eng = sched.connector._lmcache_engine
        self.events: list[tuple] = []
        self.mamba_events: list[tuple] = []
        self.rows: list[tuple] = []
        self.queue: deque = deque()
        self.admissions: list[tuple] = []
        self.local_hits: dict[str, int] = {}
        self.alloc_refusals: list[tuple] = []
        self.steps = 0
        self._install_recorders()

    def _install_recorders(self):
        conn = self.sched.connector
        _gnmt = conn.get_num_new_matched_tokens

        def gnmt(request, computed):
            num, flag = _gnmt(request, computed)
            self.admissions.append((request.request_id, num, bool(flag)))
            return num, flag

        conn.get_num_new_matched_tokens = gnmt

        mgr = self.kv_mgr
        _gcb = mgr.get_computed_blocks

        def gcb(request):
            blocks, n, boundary = _gcb(request)
            self.local_hits[request.request_id] = n
            return blocks, n, boundary

        mgr.get_computed_blocks = gcb
        _gcbc = mgr.get_computed_blocks_for_connector

        def gcbc(request):
            blocks, n, boundary, diverged = _gcbc(request)
            self.local_hits[request.request_id] = n
            return blocks, n, boundary, diverged

        mgr.get_computed_blocks_for_connector = gcbc
        _alloc = mgr.allocate_slots

        def alloc(*a, **k):
            out = _alloc(*a, **k)
            if out is None:
                self.alloc_refusals.append((a, k))
            return out

        mgr.allocate_slots = alloc

    def add(self, request):
        self.sched.add_request(request)

    def step(self):
        sched = self.sched
        if sched.has_requests():
            so = sched.schedule(False)
            meta = so.kv_connector_metadata
            if meta is not None:
                collect_events(meta, self)
            out = self.worker.execute(so)
            self.queue.appendleft((out, so))
            if len(self.queue) < 2 and sched.has_requests():
                return
        elif not self.queue:
            return
        out_p, so_p = self.queue.pop()
        sched.update_from_output(so_p, out_p)

    def run_to_end(self):
        while self.queue or self.sched.has_requests():
            if self.steps > self.STEP_CAP:
                check("CPX the replay step cap (a connector that never "
                      "drained must fail loud, not spin)", False,
                      f"steps={self.steps}")
                return
            self.step()
            self.steps += 1


def make_hasher(stub_cfg, hash_block_size):
    """core.py:224-233 verbatim: the request hasher is live whenever
    prefix caching or a KV connector is enabled; init_none_hash seeds the
    None-hash once per process; the hasher takes the RESOLVED hash block
    size (the CPX gate pins it at 1152 here)."""
    from vllm.utils.hashing import get_hash_fn_by_name
    from vllm.v1.core.kv_cache_utils import (
        get_request_block_hasher,
        init_none_hash,
    )
    caching_hash_fn = get_hash_fn_by_name(
        stub_cfg.cache_config.prefix_caching_hash_algo)
    init_none_hash(caching_hash_fn)
    return get_request_block_hasher(hash_block_size, caching_hash_fn)


def run_stream(rep, worker, hasher):
    """The banked r420 cell-C serve order, one request family at a time,
    each driven to its own completion through the real check_stop: the
    warmup interlock (small ~128 shaping the pool free order, then the
    8195-token max-batch stage), pass1 (the real EOS plumbing, the 172nd
    output token is the model EOS), 27 churn at the banked prompt counts
    (max_tokens 2, ignore_eos), then pass2 over the SAME prompt (the
    scripted 12672-token external hit through the REAL async handshake ->
    promotion -> the re-store from skip 0 -> LENGTH_CAPPED at 512 -- no
    EOS plumbing, the banked p2 shape).

    Returns the request objects (the preemption/completion gates read
    them)."""
    from vllm.sampling_params import SamplingParams
    reqs: dict[str, object] = {}
    sp_short = SamplingParams(max_tokens=SHORT_MAX_TOKENS, temperature=0.0,
                              ignore_eos=True, detokenize=False)
    for rid, n in (("warmup-small", WARMUP_SMALL_TOKENS),
                   ("warmup-max", WARMUP_MAXBATCH_TOKENS)):
        worker.script(rid, SHORT_MAX_TOKENS, None)
        reqs[rid] = new_request(rid, n, hasher, sp_short)
        rep.add(reqs[rid])
        rep.run_to_end()
    sp_long = SamplingParams(max_tokens=PASS2_MAX_TOKENS, temperature=0.0,
                             detokenize=False)
    # the real EOS plumbing: the 172nd output token is the model EOS
    sp_long.update_from_generation_config({}, EOS_ID)
    worker.script("pass1", PASS2_MAX_TOKENS, PASS1_OUTPUT_TOKENS - 1)
    reqs["pass1"] = new_request("pass1", PASS1_TOKENS, hasher, sp_long)
    rep.add(reqs["pass1"])
    rep.run_to_end()
    for k, n in enumerate(CHURN_PROMPT_TOKENS):
        rid = f"churn-{k}"
        worker.script(rid, SHORT_MAX_TOKENS, None)
        reqs[rid] = new_request(rid, n, hasher, sp_short)
        rep.add(reqs[rid])
        rep.run_to_end()
    sp2 = SamplingParams(max_tokens=PASS2_MAX_TOKENS, temperature=0.0,
                         detokenize=False)
    worker.script("pass2", PASS2_MAX_TOKENS, None)
    reqs["pass2"] = new_request("pass2", PASS1_TOKENS, hasher, sp2,
                                same_prompt_as="pass1")
    rep.add(reqs["pass2"])
    rep.run_to_end()
    return reqs


def family(events, fam, kind=None):
    """The labels of one family, in serve order (kind-filtered)."""
    return [e[2] for e in events
            if e[0] == fam and (kind is None or e[1] == kind)]


def lookup_seq(factory):
    """The normalized lookup-client call sequence: (id, token_count)
    tuples in call order, the client NAME component dropped -- each
    scheduler-role impl ctor creates its lookup clients EAGERLY
    (adapter: self.lookup_client = LookupClientFactory... at the ctor),
    so the name is creation-order-dependent and never comparable across
    engines built at different times."""
    return [(c[1], c[2]) for cli in factory.clients for c in cli.calls]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixed-adapter", required=True)
    ap.add_argument("--fixed-adapter-md5", required=True)
    ap.add_argument("--fixed-hook", required=True)
    ap.add_argument("--fixed-hook-md5", required=True)
    ap.add_argument("--upto", type=int, default=4,
                    help="run stages CP0..CPn only (default 4)")
    args = ap.parse_args()

    # ============================ CP0 =================================
    import vllm_gaudi
    pkg = os.path.dirname(vllm_gaudi.__file__)
    got = {p: md5_file(os.path.join(pkg, p)) for p in IMAGE_MD5}
    bad = {p: (got[p], w) for p, w in IMAGE_MD5.items() if got[p] != w}
    check("CP0a the image's installed bytes are the r420 pins",
          not bad, f"diff={bad}" if bad else f"{len(IMAGE_MD5)} files pinned")
    fa = md5_file(args.fixed_adapter)
    fh = md5_file(args.fixed_hook)
    check("CP0b the bind-mounted FIXED adapter bytes match the passed md5",
          fa == args.fixed_adapter_md5, f"md5={fa}")
    check("CP0c the bind-mounted FIXED hook bytes match the passed md5",
          fh == args.fixed_hook_md5, f"md5={fh}")
    if args.upto < 1:
        return verdict()

    # the walk-log capture. LOGGER-TREE LAW: lmcache's init_logger(name)
    # creates a logger NAMED for the module path (vllm.distributed...) and
    # sets propagate=False -- records never reach the "vllm" parent. Attach
    # the capture to the EXACT logger name after each module exec (which
    # clears handlers); the platform/hook logs stay on the plain "vllm"
    # tree (vllm's own init_logger propagates).
    cap = _Cap()
    logging.getLogger("vllm").addHandler(cap)
    logging.getLogger("vllm").setLevel(logging.INFO)

    def cap_module(mod_name: str) -> None:
        _lg = logging.getLogger(mod_name)
        _lg.addHandler(cap)
        _lg.setLevel(logging.INFO)

    # wheel hooks + the engine import route. ORDER LAW (the live boot's
    # own): the p41b wheel hook fires on the exec of the lmcache_connector
    # module and installs the _SrcOverrideFinder for the vendored
    # lmcache_integration package (the kit's __init__ drops
    # multi_process_adapter, which hard-imports the lmcache-main-only
    # CudaIPCWrapper -> ImportError on the stock __init__). Import the
    # hook target FIRST, then the integration package execs the KIT bytes.
    from vllm_gaudi.xpu.platform import _install_wheel_hooks
    _install_wheel_hooks()
    import vllm.distributed.kv_transfer.kv_connector.v1. \
        lmcache_connector as _lmc_connector_mod  # noqa: F401
    import vllm.distributed.kv_transfer.kv_connector.v1. \
        lmcache_integration.vllm_v1_adapter as inst_adapter
    cap_module(inst_adapter.__name__)
    check("CP0d the installed adapter module is the kit bytes (via the "
          "src-override route)",
          hasattr(inst_adapter, "ARC_LMC_MX_INTEROP"),
          f"module={inst_adapter.__name__} file={inst_adapter.__file__}")

    import vllm.v1.kv_cache_interface as kv_iface
    import vllm.v1.core.kv_cache_utils as kv_utils
    from vllm.distributed.kv_transfer.kv_connector.factory import (
        KVConnectorFactory,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorRole,
    )

    worker_cfg = build_worker_config(kv_iface)
    wrapper = worker_cfg.kv_cache_groups[FA_GROUP].kv_cache_spec
    check("CP0e the hand-built worker config: 6 groups, NB=301, the "
          "wrapper over 22 per-layer specs, idx first",
          len(worker_cfg.kv_cache_groups) == 6
          and worker_cfg.num_blocks == NB
          and len(wrapper.kv_cache_specs) == 22
          and isinstance(
              next(iter(wrapper.kv_cache_specs.values())),
              kv_iface.MLAAttentionSpec),
          f"page(wrapper)={wrapper.page_size_bytes}"
          f" (banked true stride 6893568)")

    # the fake lookup seam (patched BEFORE any connector ctor)
    HITS = {PASS1_TOKENS: PASS2_HIT}
    fake_factory = _FakeFactory(HITS)
    inst_adapter.LookupClientFactory = fake_factory

    stub_cfg = build_stub_vllm_config()

    def make_connector(cfg_for_walk):
        return KVConnectorFactory.create_connector(
            config=stub_cfg, role=KVConnectorRole.SCHEDULER,
            kv_cache_config=cfg_for_walk)

    # ============================ CP1 =================================
    cap.lines.clear()
    conn_w = make_connector(worker_cfg)
    w_lines = list(cap.lines)
    check("CP1a the worker-form walk reproduces the banked idx=11 line",
          any(WALK_IDX_11 in ln for ln in w_lines))
    check("CP1b the worker-form walk reproduces the banked chunk-forcing "
          "line", any(WALK_CHUNK_FORCE in ln for ln in w_lines))
    check("CP1c the worker-form walk reproduces the banked hybrid line "
          "(fa_gidx=5 fa_gidxs=[5])",
          any(WALK_WORKER in ln for ln in w_lines))
    eng_w = conn_w._lmcache_engine
    check("CP1d the live worker-form walk object: fa_gidx=5, attn "
          "bs=1152, 11 attn names",
          eng_w._fa_group_idx == FA_GROUP
          and eng_w._attn_block_size == BS
          and len(eng_w._attn_layer_names) == 11,
          f"fa_gidx={eng_w._fa_group_idx} "
          f"attn_bs={eng_w._attn_block_size}")
    if args.upto < 2:
        return verdict()

    # ============================ CP2 =================================
    cap.lines.clear()
    sched_cfg = kv_utils.generate_scheduler_kv_cache_config([worker_cfg])
    flat = sched_cfg.kv_cache_groups[FA_GROUP].kv_cache_spec
    check("CP2a the real flatten: group 5 becomes a bare "
          "MLAAttentionSpec (the wrapper's FIRST dict member)",
          type(flat) is kv_iface.MLAAttentionSpec,
          f"type={type(flat).__name__}")
    check("CP2b the flatten asserts pass on the hand-built config "
          "(num_blocks + hisparse consistent)",
          sched_cfg.num_blocks == worker_cfg.num_blocks
          and sched_cfg.hisparse_host_num_blocks
          == worker_cfg.hisparse_host_num_blocks)
    conn_d = make_connector(sched_cfg)
    d_lines = list(cap.lines)
    check("CP2c the defect walk reproduces the banked idx=22 line",
          any(WALK_IDX_22 in ln for ln in d_lines))
    check("CP2d the defect walk reproduces the banked hybrid line "
          "(attn=0 fa_gidx=0 fa_gidxs=[])",
          any(WALK_DEFECT in ln for ln in d_lines))
    eng_d = conn_d._lmcache_engine
    check("CP2e the live defect object: _fa_group_idx==0 (the MAMBA "
          "group-0 tracker table) and _attn_block_size None",
          eng_d._fa_group_idx == 0 and eng_d._attn_block_size is None,
          f"fa_gidx={eng_d._fa_group_idx} "
          f"attn_bs={eng_d._attn_block_size}")
    if args.upto < 3:
        return verdict()

    # ============================ CP3 =================================
    # EngineCore's own order (vllm.v1.engine.core:258): the spec registry
    # must be populated before any manager construction (the wrapper's
    # FullAttentionManager resolution rides on uniform_type_base_spec).
    from vllm.v1.core.single_type_kv_cache_manager import (
        register_all_kvcache_specs,
    )
    register_all_kvcache_specs(stub_cfg)
    # ---- the defect engine: the REAL AsyncScheduler on the FLATTENED config
    # (exactly what the live EngineCore handed its Scheduler), with the
    # scripted DEGENERATE worker (0-of-k acceptance -- the banked r420 p2
    # shape). The hash block size comes from the wheel's own resolver.
    sbs, hbs = kv_utils.resolve_kv_cache_block_sizes(sched_cfg, stub_cfg)
    hasher = make_hasher(stub_cfg, hbs)
    cap.lines.clear()
    sched_d = _build_engine("d", stub_cfg, sched_cfg)
    check("CP3a the defect engine's own connector re-walks the flattened "
          "config (the live EngineCore defect lines, from the scheduler "
          "ctor's own factory call)",
          any(WALK_DEFECT in ln for ln in cap.lines))

    worker_d = _ScriptedWorker()
    rep_d = Replay(sched_d, worker_d)
    cap.lines.clear()
    reqs_d = run_stream(rep_d, worker_d, hasher)

    ev = rep_d.events
    # the pre-fix lookup sequence + mamba plans, snapshotted BEFORE the
    # seeded engine appends its own clients (CP4o/CP4n compare these).
    # lookup_seq drops the creation-order-dependent client NAME (the
    # EAGER-client law: each scheduler-role impl ctor creates its lookup
    # clients at the ctor, so the walk-only connectors hold empty ones).
    seq_d = lookup_seq(fake_factory)
    mam_d = list(rep_d.mamba_events)

    # -- the stream hygiene gates ---------------------------------------
    not_done = [rid for rid, r in reqs_d.items() if not r.is_finished()]
    check("CP3b every request reaches its own completion through the real "
          "check_stop (warmup LENGTH, pass1 STOPPED at EOS 172, churn "
          "LENGTH, pass2 LENGTH_CAPPED 512)",
          not not_done, f"unfinished={not_done}")
    adm_bad = [(rid, n, f) for (rid, n, f) in rep_d.admissions
               if rid != "pass2" and (n not in (None, 0) or f)]
    p2_adm = [(rid, n, f) for (rid, n, f) in rep_d.admissions
              if rid == "pass2"]
    check("CP3c the admissions law: every non-pass2 admission MISSES "
          "(hit None/0, sync -- the banked 0.0% external posture); pass2 "
          "admits exactly once at (12672, async=True) through the real "
          "handshake",
          not adm_bad
          and len(p2_adm) == 1
          and p2_adm[0][1] == PASS2_HIT and p2_adm[0][2],
          f"bad={adm_bad} pass2={p2_adm}")
    hits_bad = {rid: n for rid, n in rep_d.local_hits.items() if n}
    check("CP3d the local prefix hits are ZERO at every admission (the "
          "banked 0.0% local rate) and no allocate_slots call ever refused "
          "on the 301-block pool",
          not hits_bad and not rep_d.alloc_refusals,
          f"local_hits={hits_bad} refusals={rep_d.alloc_refusals}")
    preempt_bad = [rid for rid, r in reqs_d.items()
                   if getattr(r, "num_preemptions", 0)]
    err_lines = [ln for ln in cap.lines
                 if "more than the number of blocks" in ln]
    check("CP3e zero preemptions, zero adapter error lines (the "
          "misaddressing symptom never fires on this pool)",
          not preempt_bad and not err_lines,
          f"preempted={preempt_bad} err_lines={err_lines[:4]}")

    # -- the census gates (the banked per-rank event oracle) ------------
    census_bad = [f"{fam}={len(family(ev, fam))}!={n}"
                  for fam, n in CENSUS if len(family(ev, fam)) != n]
    check("CP3f the full event census per family == the banked r420 "
          "per-rank census (warmup 7, pass1 13, churn 27x12, load 11, "
          "restore 12, decode2 1 -- 368 total)",
          not census_bad, f"bad={census_bad}")
    n_null = sum(1 for e in ev if span_range(e[2]) == (0, 0))
    check("CP3g the null-block event census == BANKED_NULLS (194)",
          n_null == BANKED_NULLS, f"nulls={n_null} events={len(ev)}")

    # THE DECISIVE GATE (two-sided, per event): every attention-class span
    # lands on the MAMBA group-0 tracker table or the null block 0 and
    # NEVER on the request's real fa-group blocks -- the wrong-table
    # conviction -- AND each event's block IS the tracker's group-0 row at
    # the event's own chunk index (the slot plan is the TRACKER table read
    # row-wise: slots = tracker_g0[chunk] * 1152 + offset).
    # Row shape: (rid, walk_g0, walk_g5, live_g0, live_g5). The fa-touch
    # and mamba-membership reads consult BOTH views; the positional
    # identity reads the WALK view alone (the tracker's append-only copy
    # -- the table the adapter indexes).
    wrong_table = []
    not_mamba = []
    identity_bad = []
    for e in ev:
        lo, hi = span_range(e[2])
        _rid, walk_g0, walk_g5, live_g0, live_g5 = rep_d.rows[e[5]]
        for b in range(lo, hi + 1):
            if b != 0 and (b in walk_g5 or b in live_g5):
                wrong_table.append((e[3], e[2], b))
            if b != 0 and b not in live_g0:
                not_mamba.append((e[3], e[2], b))
        if (e[4] >= len(walk_g0) or int(lo) != walk_g0[e[4]]
                or int(hi) != walk_g0[e[4]]):
            identity_bad.append((e[3], e[2], e[4], walk_g0))
    check("CP3h THE CONVICTION (two-sided): zero attention events touch "
          "any request's real fa-group blocks -- in the walk's own group-5 "
          "copy OR the manager's live fa table -- every span lands on the "
          "mamba group-0 table or the null block",
          not wrong_table, f"events={len(ev)} fa_touches={wrong_table[:8]}")
    check("CP3i every span block IS a mamba group-0-table row of the "
          "manager's LIVE table (the request still holds it) or the null "
          "block (the two-sided form)",
          not not_mamba, f"off_table={not_mamba[:8]}")
    check("CP3j the tracker-row identity: every event's span equals the "
          "connector's OWN RequestTracker group-0 row at the event's chunk "
          "index (label(w) == tracker_g0[w] -- the walk's table read "
          "row-wise)",
          not identity_bad, f"bad={identity_bad[:8]}")

    # the walk-view vs live-view drift RECORD (printed, never gated -- no
    # banked oracle counts it): the tracker copy is append-only, the live
    # table drops blocks, so the two drift positionally on the mamba group
    # under block-drop -- the drift the a8 CP3j compared against and
    # failed on (the wrong reference for a positional identity).
    drift_rows = []
    for rid_r, w0, w5, l0, l5 in rep_d.rows:
        n0 = min(len(w0), len(l0))
        n5 = min(len(w5), len(l5))
        d0 = sum(1 for w in range(n0) if w0[w] != l0[w])
        d5 = sum(1 for w in range(n5) if w5[w] != l5[w])
        if d0 or d5 or len(w0) != len(l0) or len(w5) != len(l5):
            drift_rows.append((rid_r, f"g0:{d0}/{len(w0)}v{len(l0)}",
                               f"g5:{d5}/{len(w5)}v{len(l5)}"))
    print(f"{PREFIX} CP3j2 walk-vs-live drift (RECORD, ungated): "
          f"rows={len(rep_d.rows)} drifting={len(drift_rows)} "
          f"sample={drift_rows[:6]}")

    # -- the derived signature gates (BANKED_SIG, churn scoped per request)
    sig_bad = {}
    for fam, _n in CENSUS:
        if fam == "churn":
            for k in range(len(CHURN_PROMPT_TOKENS)):
                sig = canonical(spans_of(
                    [x[2] for x in ev if x[3] == f"churn-{k}"]))
                if sig != BANKED_SIG["churn"]:
                    sig_bad[f"churn-{k}"] = sig
                    break
        else:
            sig = canonical(spans_of(family(ev, fam)))
            if sig != BANKED_SIG[fam]:
                sig_bad[fam] = sig
    check("CP3k the per-family canonical signatures == the DERIVED "
          "BANKED_SIG (churn scoped PER REQUEST -- the equality classes "
          "within each request)",
          not sig_bad, f"bad={sig_bad}")
    with open(__file__, encoding="utf-8") as _fh:
        _own_md5 = canonical_body_md5(_fh.read())
    check("CP3l the canonical() body in THIS file is byte-identical to the "
          "derive tool's (md5 over the body == CANONICAL_MD5)",
          _own_md5 == CANONICAL_MD5, f"md5={_own_md5}")

    # -- THE ABSOLUTE GATES (promoted from the a8-a10 record: the replay
    # reproduced the bank's ABSOLUTE labels on three consecutive runs,
    # its CP3-abs lines byte-identical across them) ----------------------
    _abs_md5 = hashlib.md5("".join(
        f"{fam}:" + BANKED_ABS[fam] + "\n" for fam, _n in CENSUS).encode()).hexdigest()
    check("CP3k2 the BANKED_ABS constant in THIS file is the derive "
          "tool's (md5 over the canonical text form == ABS_MD5 -- the "
          "constant is the derive tool's emitted literal; a hand-edit on "
          "either side fails loud)",
          _abs_md5 == ABS_MD5, f"md5={_abs_md5}")
    abs_bad = {}
    for fam, _n in CENSUS:
        got = spans_of(family(ev, fam))
        want = parse_abs(BANKED_ABS[fam])
        if got != want:
            first = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), None)
            abs_bad[fam] = f"n={len(got)}/{len(want)} first_diff={first}"
    check("CP3k3 THE ABSOLUTE IDENTITY: the replay's per-family labels "
          "equal the DERIVED banked ABSOLUTE labels -- every block id on "
          "the 301-block pool, 368 events per rank in serve order, NOT "
          "only the equality classes: the offline replay IS the live "
          "leg's slot plan, block for block",
          not abs_bad, f"bad={abs_bad}")

    # the absolute labels per family (the CP3k3 gate's own evidence lines)
    for fam, _n in CENSUS:
        print(f"{PREFIX} CP3-abs {fam}: {spans_of(family(ev, fam))}")

    # ---- the acceptance-model invariance: a FRESH engine, the SEEDED
    # worker at the live p1 acceptance rate (110 of 195), the SAME stream.
    # The census must be invariant -- the 368-event shape is the walk's,
    # not the acceptance model's.
    stub_s = build_stub_vllm_config()
    sbs_s, hbs_s = kv_utils.resolve_kv_cache_block_sizes(sched_cfg, stub_s)
    hasher_s = make_hasher(stub_s, hbs_s)
    worker_s = _ScriptedWorker(accept_p=P1_ACCEPT_P, seed=ACCEPT_SEED)
    sched_s = _build_engine("s", stub_s, sched_cfg)
    rep_s = Replay(sched_s, worker_s)
    reqs_s = run_stream(rep_s, worker_s, hasher_s)
    ev_s = rep_s.events
    not_done_s = [rid for rid, r in reqs_s.items() if not r.is_finished()]
    cens_s = [f"{fam}={len(family(ev_s, fam))}!={n}"
              for fam, n in CENSUS if len(family(ev_s, fam)) != n]
    sig_s = {}
    for fam, _n in CENSUS:
        if fam == "churn":
            k0 = [x[2] for x in ev_s if x[3] == "churn-0"]
            s = canonical(spans_of(k0))
            if s != BANKED_SIG["churn"]:
                sig_s["churn-0"] = s
        else:
            s = canonical(spans_of(family(ev_s, fam)))
            if s != BANKED_SIG[fam]:
                sig_s[fam] = s
    check("CP3m the SEEDED re-run (p=0.5641 -- the live p1 acceptance): "
          "the SAME full census per family and every request finished "
          "(the acceptance-model invariance) and the SAME per-family "
          "banked signatures",
          not cens_s and not sig_s and not not_done_s,
          f"census={cens_s} sigs={sig_s} unfinished={not_done_s} "
          f"steps_d={rep_d.steps} steps_s={rep_s.steps}")
    if args.upto < 4:
        return verdict()

    # ============================ CP4 =================================
    hook = load_module_by_path(
        "vllm_gaudi.xpu.patches.sched_kv_config_handoff_r421",
        args.fixed_hook)
    engine_core = importlib.import_module("vllm.v1.engine.core")

    class _DriftMod:
        """A module WITHOUT the target -- the fail-loud path."""

    try:
        hook._install(_DriftMod())
        drift_ok = False
    except AttributeError:
        drift_ok = True
    check("CP4a the hook is fail-loud on wheel drift (AttributeError on "
          "a target-less module)", drift_ok)

    hook._install(engine_core)
    hooked = engine_core.generate_scheduler_kv_cache_config
    check("CP4b the hook wraps generate_scheduler_kv_cache_config "
          "(marker present)",
          getattr(hooked, hook._HOOK_MARKER, False) is True)
    hook._install(engine_core)
    check("CP4c the hook install is idempotent (re-install a no-op)",
          engine_core.generate_scheduler_kv_cache_config is hooked)

    cap.lines.clear()
    sched_cfg2 = engine_core.generate_scheduler_kv_cache_config(
        [worker_cfg])
    hand = getattr(sched_cfg2, hook.WORKER_CONFIG_ATTR, None)
    check("CP4d the wrapped call attaches the worker config handoff",
          hand is worker_cfg,
          f"attr={hook.WORKER_CONFIG_ATTR} is_worker_cfg={hand is worker_cfg}")

    # the FIXED adapter by path under a distinct module name (the kit is
    # all-absolute imports; no sys.modules collision with the installed one)
    fixed_mod = load_module_by_path(
        "vllm_gaudi.xpu.patches.lmcint.vllm_v1_adapter_r421fixed",
        args.fixed_adapter)
    cap_module("vllm_gaudi.xpu.patches.lmcint.vllm_v1_adapter_r421fixed")
    check("CP4e the fixed adapter module loads by path and names the "
          "handoff attr",
          fixed_mod._ARC_WORKER_CONFIG_ATTR == hook.WORKER_CONFIG_ATTR)
    fixed_factory = _FakeFactory(HITS)
    fixed_mod.LookupClientFactory = fixed_factory

    class _Parent:
        def __init__(self, cfg):
            self._kv_cache_config = cfg

    cap.lines.clear()
    eng_f = fixed_mod.LMCacheConnectorV1Impl(
        stub_cfg, KVConnectorRole.SCHEDULER, _Parent(sched_cfg2))
    f_lines = list(cap.lines)
    check("CP4f the fixed walk reads source=handoff (fa_gidx=5, "
          "idx_layers=11)",
          any(WALK_SOURCE_HANDOFF in ln for ln in f_lines),
          " | ".join(ln for ln in f_lines if "walk source" in ln))
    check("CP4g the fixed walk reproduces the worker-form hybrid line",
          any(WALK_WORKER in ln for ln in f_lines))
    check("CP4h the fixed live object: fa_gidx=5, attn bs=1152, 11 attn "
          "names", eng_f._fa_group_idx == FA_GROUP
          and eng_f._attn_block_size == BS
          and len(eng_f._attn_layer_names) == 11)

    # the fail-loud: the fixed adapter on an UNHOOKED flatten (the
    # original function, reachable through functools.wraps.__wrapped__)
    orig = getattr(hooked, "__wrapped__", None)
    check("CP4i the original flatten is reachable through "
          "__wrapped__", orig is not None)
    if orig is not None:
        clean_cfg = orig([worker_cfg])
        check("CP4j the unhooked flatten carries NO handoff attr",
              getattr(clean_cfg, hook.WORKER_CONFIG_ATTR, None) is None)
        loud_ok = False
        try:
            fail_mod = load_module_by_path(
                "vllm_gaudi.xpu.patches.lmcint."
                "vllm_v1_adapter_r421failloud",
                args.fixed_adapter)
            fail_factory = _FakeFactory(HITS)
            fail_mod.LookupClientFactory = fail_factory
            fail_mod.LMCacheConnectorV1Impl(
                stub_cfg, KVConnectorRole.SCHEDULER, _Parent(clean_cfg))
        except ValueError as e:
            loud_ok = "arc r421: LMCache scheduler-role walk" in str(e)
        check("CP4k the fixed adapter FAILS LOUD on the unhooked "
              "flatten (the r421 ValueError)", loud_ok)

    # ======================== CP4l (the fixed replay) ====================
    # The private registration: the wheel's own factory resolves the name
    # "ArcR421FixedLMCache" through the registry (register_connector ->
    # loader imports the module path and getattr's the class name). The
    # wrapper subclasses the LIVE patched class -- the HMA surface (the
    # tuple law, the alloc transpose, the HMA finish) is INHERITED
    # byte-identical -- and swaps ONLY the engine: every inherited method
    # reads self._lmcache_engine, so the connector's whole behavior is the
    # fixed impl's. The scheduler's own factory call constructs it with
    # the HOOKED config, so the fixed walk reads the worker-config
    # handoff -- exactly the live post-fix shape.
    _lmc_mod = importlib.import_module(
        "vllm.distributed.kv_transfer.kv_connector.v1.lmcache_connector")

    class ArcR421FixedLMCache(_lmc_mod.LMCacheConnectorV1):
        """The r421 fixed seat: the patched HMA wrapper with the engine
        swapped to the fixed impl (walk source=handoff). The ONLY delta vs
        the live defect-side connector is the impl object -- the whole
        proof."""

        def __init__(self, config, role, kv_cache_config):
            # the stock wrapper's own construction (the exact call form
            # the factory used at CP1/CP2): builds the INSTALLED impl
            # briefly; the swap below replaces it before any method can
            # run, so the installed object is never driven (its eager
            # lookup client stays idle in the defect-side factory).
            super().__init__(config, role, kv_cache_config)
            self._lmcache_engine = fixed_mod.LMCacheConnectorV1Impl(
                config, role, self)

    import types as _types2

    _fixed_reg = _types2.ModuleType("vllm_arc_r421_fixed")
    _fixed_reg.ArcR421FixedLMCache = ArcR421FixedLMCache
    sys.modules["vllm_arc_r421_fixed"] = _fixed_reg
    KVConnectorFactory.register_connector(
        "ArcR421FixedLMCache", "vllm_arc_r421_fixed", "ArcR421FixedLMCache")

    stub_cfg2 = build_stub_vllm_config(
        connector_name="ArcR421FixedLMCache")
    hasher_f = make_hasher(stub_cfg2, hbs)
    cap.lines.clear()
    sched_f = _build_engine("f", stub_cfg2, sched_cfg2)
    f2_lines = list(cap.lines)
    conn_f = sched_f.connector
    eng_fx = conn_f._lmcache_engine
    check("CP4l the fixed engine's own connector: the wheel's factory "
          "resolves the registered wrapper, the engine is the FIXED impl "
          "module, and the live object carries the handoff walk (fa_gidx=5 "
          "attn_bs=1152 11 names; the ctor window also carries the "
          "wrapper's briefly-built installed impl's defect walk -- the "
          "inherited super().__init__ -- expected, presence-gated only)",
          type(conn_f).__name__ == "ArcR421FixedLMCache"
          and eng_fx.__class__.__module__ == fixed_mod.__name__
          and any(WALK_SOURCE_HANDOFF in ln for ln in f2_lines)
          and eng_fx._fa_group_idx == FA_GROUP
          and eng_fx._attn_block_size == BS
          and len(eng_fx._attn_layer_names) == 11,
          f"cls={type(conn_f).__name__} "
          f"mod={eng_fx.__class__.__module__} "
          f"fa_gidx={eng_fx._fa_group_idx} "
          f"attn_bs={eng_fx._attn_block_size} "
          f"names={len(eng_fx._attn_layer_names)}")

    worker_f = _ScriptedWorker()
    rep_f = Replay(sched_f, worker_f)
    cap.lines.clear()
    reqs_f = run_stream(rep_f, worker_f, hasher_f)
    ev_f = rep_f.events

    # -- the fixed-replay hygiene (the CP3b-e law, re-gated) --------------
    not_done_f = [rid for rid, r in reqs_f.items() if not r.is_finished()]
    preempt_bad_f = [rid for rid, r in reqs_f.items()
                     if getattr(r, "num_preemptions", 0)]
    err_lines_f = [ln for ln in cap.lines
                   if "more than the number of blocks" in ln]
    adm_bad_f = [(rid, n, f) for (rid, n, f) in rep_f.admissions
                 if rid != "pass2" and (n not in (None, 0) or f)]
    p2_adm_f = [(rid, n, f) for (rid, n, f) in rep_f.admissions
                if rid == "pass2"]
    hits_bad_f = {rid: n for rid, n in rep_f.local_hits.items() if n}
    check("CP4m the fixed replay hygiene: every request finished, zero "
          "preemptions, zero adapter error lines, the admissions law "
          "intact (non-pass2 misses; pass2 exactly once at (12672, "
          "async=True) through the same handshake), zero local hits, "
          "zero allocate refusals",
          not not_done_f and not preempt_bad_f and not err_lines_f
          and not adm_bad_f
          and len(p2_adm_f) == 1
          and p2_adm_f[0][1] == PASS2_HIT and p2_adm_f[0][2]
          and not hits_bad_f and not rep_f.alloc_refusals,
          f"unfinished={not_done_f} preempted={preempt_bad_f} "
          f"err={err_lines_f[:4]} bad_adm={adm_bad_f} "
          f"pass2={p2_adm_f} local={hits_bad_f} "
          f"refusals={rep_f.alloc_refusals}")

    # -- the fixed census (the addressing-independent shape) --------------
    census_bad_f = [f"{fam}={len(family(ev_f, fam))}!={n}"
                    for fam, n in CENSUS if len(family(ev_f, fam)) != n]
    check("CP4n the fixed replay: the SAME full event census per family "
          "and the SAME total 368 (the fix changes ONLY the addressing)",
          not census_bad_f and len(ev_f) == BANKED_TOTAL,
          f"bad={census_bad_f} total={len(ev_f)}")
    check("CP4o the fix-invariance byte-identities: the mamba-side plans "
          "and the normalized lookup-client call sequences are "
          "byte-identical pre/post fix (the fix never touches them)",
          rep_f.mamba_events == mam_d
          and lookup_seq(fixed_factory) == seq_d,
          f"mam_d={len(mam_d)} mam_f={len(rep_f.mamba_events)} "
          f"seq_d={len(seq_d)} seq_f={len(lookup_seq(fixed_factory))}")

    # THE FIX GATE (per event, strict): every attention span IS one of the
    # SAME request's real fa-group rows -- never the null block, never a
    # mamba group-0 row -- AND each event's block IS the fa TRACKER's own
    # row at the event's chunk index (the slot plan is the tracker's fa
    # table read row-wise). Membership consults both views; the identity
    # reads the WALK view (the fixed walk's own tracker group-5 copy).
    off_fa = []
    on_mam = []
    ident_bad_f = []
    for e in ev_f:
        lo, hi = span_range(e[2])
        _rid, walk_g0, walk_g5, live_g0, live_g5 = rep_f.rows[e[5]]
        for b in range(lo, hi + 1):
            if b == 0 or (b not in walk_g5 and b not in live_g5):
                off_fa.append((e[3], e[2], b))
            if b != 0 and (b in walk_g0 or b in live_g0):
                on_mam.append((e[3], e[2], b))
        if (e[4] >= len(walk_g5) or int(lo) != walk_g5[e[4]]
                or int(hi) != walk_g5[e[4]]):
            ident_bad_f.append((e[3], e[2], e[4], walk_g5))
    check("CP4p THE FIX: every fixed-side attention span is one of the "
          "request's REAL fa-group blocks (the walk's own group-5 copy OR "
          "the manager's live fa table; never the null block 0 -- the 194 "
          "defect-side null events address real blocks here)",
          not off_fa, f"fixed_events={len(ev_f)} off_fa={off_fa[:8]}")
    check("CP4q ... and never a mamba group-0-table row (either view; the "
          "two-sided form: the defect's wrong-table read is fully "
          "inverted)",
          not on_mam, f"on_mamba={on_mam[:8]}")
    check("CP4r the fa tracker-row identity: every fixed event's span "
          "equals the connector's OWN RequestTracker group-5 row at the "
          "event's chunk index (label(w) == tracker_g5[w], the fixed slot "
          "plan's own law)",
          not ident_bad_f, f"bad={ident_bad_f[:8]}")

    # the cross-replay identity: at the ALIGNED events (the census is the
    # alignment; the structural keys must match one-to-one), every fixed
    # label's block equals the DEFECT replay's own captured fa tracker row
    # at the same (rid, chunk) -- the manager allocated the identical
    # attention blocks on both sides; only the walk's table read moved.
    keys_d = [(e[0], e[1], e[3], e[4]) for e in ev]
    keys_f = [(e[0], e[1], e[3], e[4]) for e in ev_f]
    cross_bad = []
    if keys_d == keys_f:
        for e_d, e_f in zip(ev, ev_f):
            _rid, _w0_d, fa_d, _l0_d, _l5_d = rep_d.rows[e_d[5]]
            if e_d[4] < len(fa_d):
                lo, _hi = span_range(e_f[2])
                if int(lo) != fa_d[e_d[4]]:
                    cross_bad.append((e_f[3], e_f[4], e_f[2],
                                      fa_d[e_d[4]]))
            else:
                cross_bad.append((e_f[3], e_f[4], e_f[2],
                                  f"defect-fa-len={len(fa_d)}"))
    else:
        first_div = next((i for i, (kd, kf) in
                         enumerate(zip(keys_d, keys_f)) if kd != kf), None)
        cross_bad.append(("key-mismatch", first_div,
                          keys_d[:3], keys_f[:3]))
    check("CP4s the cross-replay identity: at every aligned event the "
          "fixed label equals the DEFECT replay's own fa-table row at "
          "the same (rid, chunk) -- the manager's allocations were "
          "identical; only the walk's table read moved",
          not cross_bad, f"bad={cross_bad[:8]}")

    # the fix's OWN absolute labels per family (no live oracle exists for
    # the fixed plan -- the r422 live leg writes it): gated only as the
    # absolute oracle's DISCRIMINATOR (CP4t)
    for fam, _n in CENSUS:
        print(f"{PREFIX} CP4-abs {fam}: {spans_of(family(ev_f, fam))}")
    same_fam = [fam for fam, _n in CENSUS
                if spans_of(family(ev_f, fam)) == parse_abs(BANKED_ABS[fam])]
    check("CP4t the absolute-oracle discriminator: NO fixed-side family "
          "reproduces the banked DEFECT labels (the banked absolute plan "
          "identifies the defect walk and nothing else -- the fix moved "
          "every family's plan)",
          not same_fam, f"same_families={same_fam}")
    return verdict()


def verdict():
    print(f"{PREFIX} checks={CHECKS} fails={len(FAILS)}", flush=True)
    for name in FAILS:
        print(f"{PREFIX} FAILED: {name}", flush=True)
    if FAILS:
        print("R421_SCHEDWALK_FAIL", flush=True)
        return 1
    print("R421_SCHEDWALK_OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
