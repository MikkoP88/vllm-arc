# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Standard
import os
import queue
import threading
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
from lmcache import utils
from lmcache.logging import init_logger
from lmcache.observability import LMCStatsMonitor
from lmcache.utils import _lmcache_nvtx_annotate
from lmcache.v1.cache_engine import LMCacheEngine, LMCacheEngineBuilder
from lmcache.v1.compute.blend import LMCBlenderBuilder
from lmcache.v1.config import LMCacheEngineConfig
from lmcache.v1.config_base import (
    validate_and_set_config_value as _validate_and_set_config_value,
)
from lmcache.v1.metadata import LMCacheMetadata as LMCacheEngineMetadata
# lmcache 0.5.5 does not re-export the concrete vLLM connectors at package
# level (unreleased main does); import them from their defining submodule.
from lmcache.v1.gpu_connector import GPUConnectorInterface
from lmcache.v1.gpu_connector.gpu_connectors import (
    VLLMBufferLayerwiseGPUConnector,
    VLLMPagedMemGPUConnectorV2,
    VLLMPagedMemLayerwiseGPUConnector,
)
from lmcache.v1.internal_api_server.api_server import InternalAPIServer
from lmcache.v1.lookup_client import LookupClientFactory
from lmcache.v1.lookup_client.lmcache_async_lookup_client import (
    LMCacheAsyncLookupServer,
)
from lmcache.v1.offload_server.zmq_server import ZMQOffloadServer

try:
    from lmcache.v1.plugin.runtime_plugin_launcher import RuntimePluginLauncher
except ImportError:
    # Backwards compatibility for lmcache <= 0.3.10-post1
    from lmcache.v1.plugin.plugin_launcher import (
        PluginLauncher as RuntimePluginLauncher,
    )

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
)
from vllm.platforms import current_platform
from vllm.distributed.kv_transfer.kv_connector.v1.lmcache_integration.utils import (
    ENGINE_NAME,
    apply_mm_hashes_to_token_ids,
    extract_mm_features,
    lmcache_get_or_create_config,
    mla_enabled,
)
from vllm.distributed.parallel_state import get_tensor_model_parallel_rank, get_tp_group
from vllm.sampling_params import SamplingParams
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import get_kv_cache_torch_dtype
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.version import __version__ as VLLM_VERSION

if TYPE_CHECKING:
    from vllm.forward_context import ForwardContext
    from vllm.multimodal.inputs import PlaceholderRange
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.sched.output import NewRequestData
    from vllm.v1.request import Request

logger = init_logger(__name__)

# P-H4 (r253): the packed-row MX interop capability marker. The P-D
# boot gate (patches/lmc_mx_boot_gate.py) keys its posture on THIS
# attribute: present -> LMCache x MX constructs with telemetry (the
# r249 INTEROP_PASS evidence: re-hit A/A byte-equal at 6.18->1.89 s
# wall, the exact r240b kill sequence clean, zero transfer errors);
# absent -> the posture stays refused (the pre-r249 adapter classed
# MX lanes as standard geometry -- the 32 B/token cumulative
# misaddress behind the r168 garble and the r240b wedge).
ARC_LMC_MX_INTEROP = "packed-row/r249"

# arc r421: the attribute the wheel hook sched_kv_config_handoff attaches
# to the scheduler-side KVCacheConfig (upstream v0.30.0's
# generate_scheduler_kv_cache_config deep-copies the worker config and
# FLATTENS every UniformTypeKVCacheSpecs wrapper to its first per-layer
# spec -- on qwen4 that first member is an idx MLAAttentionSpec, so the
# EngineCore-side walk classified all 22 attention layers as idx with NO
# full-attention group and every store/load addressed the MAMBA group-0
# tracker table: the r420 wrong-slot-plan defect). The scheduler-role walk
# below reads the unflattened worker config through this attribute.
# Same literal in patches/sched_kv_config_handoff.py (WORKER_CONFIG_ATTR)
# and tools/ar/r421_schedproof_p74s.py.
_ARC_WORKER_CONFIG_ATTR = "arc_worker_kv_cache_config"

# arc r429 (P7.7, 2026-12-14): the engine KV-dtype identity tag.
#
# THE GAP (the F1 finding): a CacheEngineKey is (model_name, world_size,
# worker_id, chunk_hash, kv_dtype, tags) and the fork's KV lanes COLLAPSE
# on the dtype axis -- fp8_e4m3 / fp8_e5m2 resolve to torch.uint8 on this
# wheel (vllm/utils/torch_utils.py STR_DTYPE_TO_TORCH_DTYPE), the MX
# (mxfp4 / mxfp8 / mxk8v4) and turboquant_* lanes register torch.uint8 by
# construction (_init_lmcache_engine's packed-row branch), and the
# compressed idx + mamba engines are byte-opaque uint8. Two lanes of ONE
# model therefore share ONE key space: wherever stored bytes outlive a
# boot (a persistent or shared storage backend) a lane reads another
# lane's objects as its own -- mxfp4 slots read as fp8 rows, a bf16 idx
# row read as fp8 -- SILENTLY, because every transfer is byte-true and
# every hash matches. Nothing in a request's `lmcache.*` tags describes
# the engine (those tags are caller-scoped).
#
# THE FIX follows upstream LMCache 8452df01 "[Bugfix][MP] Carry the engine
# KV dtype in the request tags (#6701)" (lmcache/v1/common/engine_dtype.py:
# "The server cannot derive it from a registration, so each integration
# reports the dtype it actually writes through the request tags"): every
# key this engine builds carries lmcache.tag.kv_dtype=<signature>. The
# signature names the lane's STORED-BYTE IDENTITY, composed in BOTH roles
# from the SAME sources -- the launch config + the walk of the same worker
# KVCacheConfig (the r421 handoff) -- so the scheduler's lookup keys and
# the worker's store/retrieve keys are one string by construction:
#   v1,kv-<cache_dtype>,dt-<model dtype>,attn-L<layers>G<groups>T<spec dtype>
#     ,idx-L<layers>T<spec dtype>
#     ,mam-D<state dtypes>M<cache mode>P<page bytes>x<tokens per page>
# (an absent class prints its bare name: attn- / idx- / mam-). The engine
# value WINS over a caller-supplied lmcache.tag.kv_dtype (a request can
# never store under a dtype the engine does not write; warned once per
# process); every other lmcache.* key passes untouched.
#
# THE SEATS: extract_request_configs() is the single funnel behind all
# three scheduler-side composition sites (RequestTracker.from_new_request,
# the sync lookup, the async-load tracker) -> the attn / idx / extra
# engines' store, retrieve and lookup. The mamba tier names its configs
# explicitly at FIVE seats that must stay ONE key space: the lagged store
# carried the request's configs while the two boundary-registry stores,
# the seed retrieve and the scheduler's joint lookup passed None -- equal
# keys only while no request carried a tag. All five now take the
# engine-identity dict ALONE (the donor's prefix-property law: boundary
# states are shared across requests; caller tags scope the attention tier).
#
# DEGRADE LAW: a compose failure never kills a certified boot -- the tag
# drops (signature None: every lane keeps the pre-r429 key space
# byte-exactly) and one WARNING "[kvtag] compose_error=" names it; the
# leg's R429_TAG_BOOT gate reads the missing tag as RED.
# VLLM_ARC_LMC_KVTAG=0 is the falsification switch (the r30 A/B pattern):
# the pre-r429 key space, recorded as sig=none.
_ARC_KV_DTYPE_TAG = "lmcache.tag.kv_dtype"
_ARC_KV_TAG_STATE: dict[str, Any] = {
    # the composed signature; None = no tag this boot (degrade / switch off)
    "sig": None,
    # why there is no signature ("" when the tag is live)
    "error": "",
    # the caller-override warning fires once per process
    "warned": False,
    # the compose inputs, echoed by the [kvtag] boot lines
    "facts": {},
}


def _arc_kv_tag_code(dtype: Any) -> str:
    """Short stable code for a torch dtype / dtype name / engine string
    (upstream's kv_dtype_tag_code form: unknown strings kept verbatim so
    two modes can never collide; None -> "-").
    """
    if dtype is None:
        return "-"
    return str(dtype).removeprefix("torch.")


def _arc_kv_storage_dtype(cache_dtype: Any, model_dtype: Any) -> torch.dtype:
    """The dtype the engines REGISTER for a lane: the packed-row storage
    dtype uint8 for the turboquant_* / MX (mxfp4 / mxfp8 / mxk8v4) names,
    vLLM's own resolver otherwise -- the same branch order as
    _init_lmcache_engine.

    arc r429 F7: get_kv_cache_torch_dtype RAISES on the MX names ("Invalid
    kv cache dtype: mxfp4"), and the scheduler-role metadata below called
    it unguarded while lmc_mx_boot_gate admits MX + LMCache -- every MX
    lane with LMCache on died at boot in the scheduler role, though the
    worker-side engine builder takes the packed branch.
    """
    if isinstance(cache_dtype, str) and (
        cache_dtype.startswith("turboquant_")
        or cache_dtype in ("mxfp4", "mxfp8", "mxk8v4")
    ):
        return torch.uint8
    return get_kv_cache_torch_dtype(cache_dtype, model_dtype)


def _arc_kv_signature(
    cache_dtype: Any,
    model_dtype: Any,
    attn_groups: list,
    idx_layers: int,
    idx_geom: tuple | None,
    mamba_page_bytes: int | None,
    mamba_tpp: int | None,
    mamba_dtypes: list | None = None,
    mamba_cache_mode: Any = None,
) -> str:
    """Compose the lane's stored-byte identity (see the r429 block)."""
    parts = [
        "v1",
        "kv-" + _arc_kv_tag_code(cache_dtype),
        "dt-" + _arc_kv_tag_code(model_dtype),
    ]
    if attn_groups:
        # The primary group's layer count rides the tag: MTP on/off changes
        # the per-object layer count (the draft attention layers join the
        # group) while model_name, chunk hashes and kv_dtype all agree.
        dts: list[str] = []
        for _g in attn_groups:
            _c = _arc_kv_tag_code(_g.get("dtype"))
            if _c not in dts:
                dts.append(_c)
        parts.append(
            f"attn-L{len(attn_groups[0].get('layer_names') or ())}"
            f"G{len(attn_groups)}T{'+'.join(dts)}"
        )
    else:
        parts.append("attn-")
    # The idx tier's lane: ARC_INDEXER_KV_DTYPE (fp8 vs the bf16 default)
    # IS the spec dtype the walk captured (indexer_qsa.py builds the
    # compressed cache spec with it) -- half the row bytes under fp8.
    if idx_geom is not None and idx_layers > 0:
        parts.append(f"idx-L{int(idx_layers)}T{_arc_kv_tag_code(idx_geom[3])}")
    else:
        parts.append("idx-")
    if mamba_page_bytes and mamba_tpp:
        # The state tensors' OWN dtypes + the cache mode ride the tag:
        # MambaSpec.page_size_bytes is the padded fp16 CONSTANT regardless
        # of mamba_ssm_cache_dtype (the v136b / r402 register-time finding),
        # so the page geometry alone cannot tell two state dtypes apart.
        parts.append(
            f"mam-D{'+'.join(mamba_dtypes or ()) or '-'}"
            f"M{mamba_cache_mode or '-'}"
            f"P{int(mamba_page_bytes)}x{int(mamba_tpp)}"
        )
    else:
        parts.append("mam-")
    sig = ",".join(str(p) for p in parts)
    # CacheEngineKey reserves "@" (its to_string field separator) and "%"
    # (the tag key/value separator in to_string / to_dict / from_string).
    return sig.replace("@", "_at_").replace("%", "_pc_")


def _arc_kv_tag_compose(
    vllm_config: "VllmConfig",
    attn_groups: list,
    idx_layers: int,
    idx_geom: tuple | None,
    mamba_page_bytes: int | None,
    mamba_tpp: int | None,
    mamba_dtypes: list | None = None,
    mamba_cache_mode: Any = None,
) -> str | None:
    """Compose the signature from the launch config + this role's walk and
    publish it to the module state (extract_request_configs is a module
    function). Returns None whenever the tag is off; never raises.
    """
    cache_dtype = getattr(getattr(vllm_config, "cache_config", None), "cache_dtype", None)
    model_dtype = getattr(getattr(vllm_config, "model_config", None), "dtype", None)
    _ARC_KV_TAG_STATE["facts"] = {
        "cache_dtype": _arc_kv_tag_code(cache_dtype),
        "model_dtype": _arc_kv_tag_code(model_dtype),
        "attn_groups": len(attn_groups or ()),
        "idx_layers": int(idx_layers or 0),
        "mamba": 1 if (mamba_page_bytes and mamba_tpp) else 0,
    }
    if os.environ.get("VLLM_ARC_LMC_KVTAG", "1") == "0":
        _ARC_KV_TAG_STATE["sig"] = None
        _ARC_KV_TAG_STATE["error"] = "disabled"
        return None
    try:
        sig = _arc_kv_signature(
            cache_dtype,
            model_dtype,
            attn_groups or [],
            int(idx_layers or 0),
            idx_geom,
            mamba_page_bytes,
            mamba_tpp,
            list(mamba_dtypes or []),
            mamba_cache_mode,
        )
        if (
            not isinstance(sig, str)
            or not sig.startswith("v1,kv-")
            or "@" in sig
            or "%" in sig
        ):
            raise ValueError(f"malformed signature {sig!r}")
    except Exception as e:  # the degrade law
        _ARC_KV_TAG_STATE["sig"] = None
        _ARC_KV_TAG_STATE["error"] = f"{type(e).__name__}: {e}"
        logger.warning(
            "[kvtag] compose_error=%s (the engine KV-dtype tag is OFF "
            "this boot; lanes keep the pre-r429 key space)",
            _ARC_KV_TAG_STATE["error"],
        )
        return None
    _ARC_KV_TAG_STATE["sig"] = sig
    _ARC_KV_TAG_STATE["error"] = ""
    return sig


def _arc_kv_tag_apply(request_configs: dict | None) -> dict | None:
    """Return request_configs carrying the engine tag (engine wins)."""
    sig = _ARC_KV_TAG_STATE["sig"]
    if sig is None:
        return request_configs  # degrade: the pre-r429 funnel, untouched
    if request_configs is None:
        return {_ARC_KV_DTYPE_TAG: sig}
    configured = request_configs.get(_ARC_KV_DTYPE_TAG)
    if configured is not None and configured != sig and not _ARC_KV_TAG_STATE["warned"]:
        _ARC_KV_TAG_STATE["warned"] = True
        logger.warning(
            "arc r429: a request sets %s=%r; overriding it with the engine "
            "KV dtype signature %r (the engine value always wins -- "
            "upstream LMCache #6701)",
            _ARC_KV_DTYPE_TAG,
            configured,
            sig,
        )
    request_configs[_ARC_KV_DTYPE_TAG] = sig
    return request_configs


def _arc_kv_tag_only(request_configs: dict | None = None) -> dict | None:
    """The mamba tier's configs: the engine identity ALONE (caller tags
    excluded -- the donor's prefix-property law). Degrade: the given
    configs come back untouched (the seat's pre-r429 value).
    """
    sig = _ARC_KV_TAG_STATE["sig"]
    if sig is None:
        return request_configs
    return {_ARC_KV_DTYPE_TAG: sig}


def _arc_mamba_note(conn: Any, spec: Any) -> None:
    """arc r429: record a walked MambaSpec's state-tensor dtypes + its cache
    mode for the identity tag (called from BOTH walk arms; the order of
    first appearance is the walk's own, identical in both roles).
    """
    for _d in getattr(spec, "dtypes", ()) or ():
        _c = _arc_kv_tag_code(_d)
        if _c not in conn._mamba_dtypes:
            conn._mamba_dtypes.append(_c)
    if conn._mamba_cache_mode is None:
        conn._mamba_cache_mode = getattr(spec, "mamba_cache_mode", None)


@dataclass
class LoadSpec:
    # Number of tokens cached in vLLM
    vllm_cached_tokens: int
    # Number of tokens that are cached in LMCache
    lmcache_cached_tokens: int
    # Whether the scheduler allow us to load the tokens
    can_load: bool


@dataclass
class SaveSpec:
    # Skip already saved tokens
    skip_leading_tokens: int
    # Whether the scheduler allow us to save the tokens
    can_save: bool


@dataclass
class DisaggSpec:
    req_id: str
    receiver_id: str
    receiver_host: str
    receiver_init_port: int
    receiver_alloc_port: int
    is_last_prefill: bool = False
    num_transferred_tokens: int = 0


tmp_disagg_tracker: dict[str, DisaggSpec] = {}


def extract_request_configs(sampling_params: SamplingParams) -> dict | None:
    request_configs = None
    if (
        sampling_params.extra_args is not None
        and "kv_transfer_params" in sampling_params.extra_args
    ):
        kv_transfer_params = sampling_params.extra_args.get("kv_transfer_params")
        if kv_transfer_params is None:
            # arc r429: the early return is a composition seat too.
            return _arc_kv_tag_apply(None)
        assert isinstance(kv_transfer_params, dict)
        for k, v in kv_transfer_params.items():
            if k.startswith("lmcache."):
                if request_configs is None:
                    request_configs = {}
                request_configs[k] = v
    # arc r429: the engine KV-dtype identity tag rides EVERY request's keys
    # -- applied here, at the single funnel all three scheduler-side
    # composition seats call (the r429 block above).
    return _arc_kv_tag_apply(request_configs)


@dataclass
class RequestTracker:
    # Request id
    req_id: str

    # Total prompt token length
    prompt_len: int

    # The token ids that has been scheduled so far
    token_ids: list[int]

    # The block ids that has been allocated so far, per kv-cache group.
    # NOTE: allocated blocks could be more than the number of tokens.
    # Index 0 is the full-attention group (single-group models only have it).
    allocated_block_ids: list[list[int]]

    # The number of tokens that has been saved
    num_saved_tokens: int = 0

    # Disagg spec for the request
    disagg_spec: DisaggSpec | None = None

    # Multimodal hashes and positions
    mm_hashes: list[str] | None = None
    mm_positions: list["PlaceholderRange"] | None = None

    # The configs of the request, includes tags and other configs
    request_configs: dict | None = None

    # Whether the request is in decode phase
    is_decode_phase = False

    # Whether the request cache should be saved
    skip_save: bool = False

    @_lmcache_nvtx_annotate
    @staticmethod
    def from_new_request(
        lmcache_config: LMCacheEngineConfig,
        new_request: "NewRequestData",
        num_tokens_to_compute: int,
        lmcache_cached_tokens: int,
        skip_save: bool,
    ) -> "RequestTracker":
        """Create the request tracker from a new request.

        Args:
            lmcache_config (LMCacheEngineConfig): the LMCache engine config.
            new_request (NewRequestData): the new request data.
            num_tokens_to_compute (int): the number of tokens that will
                be 'computed', including the `num_computed_tokens` (vLLM's
                local cache hit) and new tokens that will be scheduled.
            lmcache_cached_tokens (int): the number of tokens that are
                cached in LMCache.
            skip_save (bool): whether the request cache should be saved
        """
        # vLLM 0.9.0 update: request.block_ids changed from list[int] to
        # tuple[list[int], ...] (one list per kv-cache group, hybrid HMA).
        # Keep every group so hybrid connectors can address the mamba pool.
        if not isinstance(new_request.block_ids[0], list):
            block_ids_per_group = [new_request.block_ids.copy()]
        else:
            block_ids_per_group = [list(g) for g in new_request.block_ids]

        # NOTE: Initialized in `update_state_after_alloc`
        disagg_spec = tmp_disagg_tracker.pop(new_request.req_id, None)

        if new_request.sampling_params:
            request_configs = extract_request_configs(new_request.sampling_params)
        else:
            # arc r429: a seat without sampling params composes the same
            # key space as every other seat (the engine tag alone).
            request_configs = _arc_kv_tag_apply(None)

        mm_hashes, mm_positions = extract_mm_features(new_request, modify=True)

        assert new_request.prompt_token_ids is not None
        return RequestTracker(
            req_id=new_request.req_id,
            prompt_len=len(new_request.prompt_token_ids),
            token_ids=new_request.prompt_token_ids[:num_tokens_to_compute].copy(),
            allocated_block_ids=block_ids_per_group,
            num_saved_tokens=lmcache_cached_tokens,
            disagg_spec=disagg_spec,
            mm_hashes=mm_hashes,
            mm_positions=mm_positions,
            skip_save=skip_save,
            request_configs=request_configs,
        )

    def update(
        self,
        new_token_ids: list[int],
        new_block_ids: tuple[list[int], ...] | None | list[int],
    ) -> None:
        """Update the request tracker when a running request is
        scheduled again
        """

        self.token_ids.extend(new_token_ids)

        if new_block_ids is None:
            # https://github.com/vllm-project/vllm/commit/
            # b029de9902aa3ac58806c8c17776c7074175b6db
            per_group_new: list[list[int]] = [[] for _ in self.allocated_block_ids]
        elif isinstance(new_block_ids, tuple):
            # Per-kv-cache-group new blocks (hybrid HMA path).
            per_group_new = [list(g) if g is not None else [] for g in new_block_ids]
            if len(per_group_new) < len(self.allocated_block_ids):
                per_group_new += [
                    [] for _ in range(len(self.allocated_block_ids) - len(per_group_new))
                ]
        elif isinstance(new_block_ids, list) and new_block_ids and isinstance(
            new_block_ids[0], list
        ):
            per_group_new = [list(g) for g in new_block_ids]
        elif isinstance(new_block_ids, list):
            per_group_new = [new_block_ids]
        elif len(new_block_ids) == 0:
            per_group_new = [[] for _ in self.allocated_block_ids]
        else:
            raise ValueError(
                f"Unsupported new_block_ids type {type(new_block_ids)}: "
                f"should be None[list[int], ...], tuple or list[int]."
            )
        for g_idx, group_new in enumerate(per_group_new):
            if g_idx < len(self.allocated_block_ids):
                self.allocated_block_ids[g_idx].extend(group_new)
            else:
                self.allocated_block_ids.append(list(group_new))

        # When a request is scheduled again, and the number of new tokens
        # is 1 (excluding chunked prefill), the request is in decode phase.
        if len(new_token_ids) == 1:
            self.is_decode_phase = True


@dataclass
class ReqMeta:
    # Request id
    req_id: str
    # Request tokens
    token_ids: list[int]  # torch.Tensor
    # Slot mapping
    slot_mapping: torch.Tensor
    # Slot mapping for the recurrent-state (mamba) group on hybrid models.
    # Synthesized as page_id * tokens_per_page + offset so that
    # slot // tokens_per_page == page_id into the mamba pool.
    mamba_slot_mapping: torch.Tensor | None = None

    # llm-scaler LMC fix (2026-10-09): mamba page addressing is per-GROUP.
    # The recurrent pool is one storage with globally-interleaved page ids;
    # each mamba group's block table holds DIFFERENT page ids for the same
    # token chunk, and a single token-indexed slot mapping can only address
    # one group's pages. The per-chunk page ids for every mamba group travel
    # here and MambaPageConnector fans each chunk out to all groups.
    mamba_chunk_pages: list[list[int]] | None = None

    # Running-state (tail) page id per group for load-bearing requests: the
    # GDN kernel reads its initial state from the tail block, which
    # preprocess_mamba's PRE-COPY fills from the boundary page BEFORE
    # start_load_kv writes that boundary page. The post-retrieve
    # boundary->tail page mirror needs these ids.
    mamba_tail_pages: list[int] | None = None

    # Whether is last prefill or not
    is_last_prefill: bool = False

    # Skip save or not
    save_spec: SaveSpec | None = None
    # load_spec
    load_spec: LoadSpec | None = None
    # disagg spec
    disagg_spec: DisaggSpec | None = None
    # the configs of the request
    request_configs: dict | None = None
    # arc r396 (P7.7c, the all-models LMC directive): per-extra-GROUP
    # slot mappings for mixed-geometry attention (gemma-4's two-head-size
    # hybrid: 50 sliding hd256 + 10 global hd512 layers assemble as SIX
    # plain-spec kv groups on the 0.30 wheel -- equal page sizes after
    # the heterogeneous align, so each attention type splits into
    # equal-layer-count groups, every group with its OWN block table).
    # One mapping per attention group beyond the primary, in group
    # order; each addresses ITS group's pages with ITS block size.
    # None on every uniform-geometry lane (dense; qwen4's single attn
    # group) -- the primary slot_mapping above is the only attn mapping
    # there, byte-preserved.
    attn_extra_slot_mappings: list[torch.Tensor] | None = None

    @staticmethod
    def from_request_tracker(
        tracker: RequestTracker,
        block_size: int,
        lmcache_chunk_size: int = 256,
        load_spec: LoadSpec | None = None,
        discard_partial_chunks: bool = True,
        save_decode_cache: bool = False,
        mamba_group_idx: int | None = None,
        mamba_block_size: int | None = None,
        attn_group_idx: int = 0,
        mamba_group_idxs: list[int] | None = None,
        mamba_tail_idx: int | None = None,
        # arc r396: multi-group attention lanes only (None elsewhere).
        # The primary attention group's OWN block size (its kv group's
        # spec block, which differs from cache_config.block_size when
        # the 0.30 HMA heterogeneous align bumped per-group blocks --
        # qwen4's attn group runs 1152-token blocks under a
        # cache_config.block_size of 64), and the (group_idx, block_size)
        # pair per extra attention group.
        attn_block_size: int | None = None,
        attn_extra_groups: list[tuple[int, int]] | None = None,
    ) -> "ReqMeta | None":
        """Create the request metadata from a request tracker.

        Args:
            tracker (RequestTracker): the request tracker.
            block_size (int): the block size in vLLM.
            lmcache_chunk_size (int): the chunk size for LMCache.
            load_spec (Optional[LoadSpec]): the load spec for KV cache loading.
            discard_partial_chunks (bool): whether to discard partial chunks.
            save_decode_cache (bool): whether to save the cache in decode phase.

        Returns:
            the request metadata if we need to perform load/save
            operations, None otherwise.
        """
        input_token_ids = tracker.token_ids
        input_token_len = len(input_token_ids)

        is_last_prefill = False
        if input_token_len == tracker.prompt_len:
            is_last_prefill = True

        # For save operation: do not save if the following condition is met
        # 1. has already been saved before (num_saved_tokens > 0)
        # 2. number of unsaved tokens is not reached the chunk boundary
        # 3. if save_decode_cache is False and it is in decode phase

        skip_leading_tokens = tracker.num_saved_tokens
        chunk_boundary = (
            cdiv(tracker.num_saved_tokens + 1, lmcache_chunk_size) * lmcache_chunk_size
        )

        # NOTE(vladnosiv): for disagg, you cannot skip saving, as saving is a
        # trqansfer. Check if request_configs has lmcache.skip_save set to True
        request_skip = (tracker.request_configs or {}).get("lmcache.skip_save", False)

        skip_save = tracker.disagg_spec is None and (
            tracker.skip_save
            or (tracker.num_saved_tokens > 0 and input_token_len < chunk_boundary)
            or (tracker.is_decode_phase and not save_decode_cache)
            or request_skip
        )

        if skip_save and load_spec is None:
            return None

        # Calculate number of tokens to save based on discard_partial_chunks
        # setting

        # NOTE(vladnosiv): for the input_token_len chunk prefill,
        # we are required to discard partial chunks,
        # as new tokens will be added in the next iteration.
        num_tokens_to_save = (
            (input_token_len // lmcache_chunk_size * lmcache_chunk_size)
            if not is_last_prefill or discard_partial_chunks
            else input_token_len
        )

        # arc p65 fork delta (2026-10-31): chunk-set store deferral. Under
        # --long-prefill-token-threshold chunking, every intermediate
        # prefill-chunk row carries its own save span, so the worker's
        # wait_for_save snapshots + stores EVERY ~1-s scheduler step — the
        # [vii-a] amplification measured in results/2026-10-31-p65-r48a-
        # stall-capture (r48b/r48e/r48f: +24.6 s 64k-fresh TTFT, bystander
        # gaps growing to ~5 s, ~5.5x per-token store-event density at
        # thr2048). Deferral keeps the row (load specs and mamba addressing
        # must ride it) but marks it non-saveable and leaves
        # num_saved_tokens un-advanced, so the final-chunk row stores the
        # whole span in ONE shot and the mamba boundary registry banks all
        # materialized boundaries in a single sweep (the worker-side loops
        # skip can_save=False rows; the ordering law — attn store only
        # after its mamba store — is preserved on the final row).
        # Prefill-chunk rows only (input_token_len < prompt_len): decode
        # rows keep save_decode_cache semantics. Off by default.
        # LMC_DEFER_MIN_TOKENS (default 0 = defer every chunked prefill):
        # r48h proved the per-chunk events are ~free at 32k (LMC == nolmc,
        # 22.78 vs 22.39 s) while r48k showed the whole-span one-shot store
        # (~0.5 GB at ~0.24 GB/s contended) REGRESSES that face (+4.2 s);
        # the win only exists where the event backlog compounds (64k:
        # +24.6 s at 12 bys / +6.2 s at 6) — so gate deferral to prompts
        # at least this long (certified chain sets 40960).
        defer_chunk_store = (
            os.environ.get("LMC_DEFER_CHUNK_STORE", "0") == "1"
            and not skip_save
            and tracker.disagg_spec is None
            and input_token_len < tracker.prompt_len
            and tracker.prompt_len
            >= int(os.environ.get("LMC_DEFER_MIN_TOKENS", "0"))
        )

        # If we need to save, update the number of saved tokens
        if not skip_save and not defer_chunk_store:
            tracker.num_saved_tokens = num_tokens_to_save
        save_spec = SaveSpec(
            skip_leading_tokens, not skip_save and not defer_chunk_store
        )

        # Calculate the token ids and slot mappings for load and save
        token_ids = input_token_ids[:num_tokens_to_save]

        # If the request has multimodal hashes, apply them to the token ids
        if tracker.mm_hashes:
            token_ids_tensor = torch.tensor(token_ids)
            assert tracker.mm_positions is not None, (
                "tracker got mm_hashes but no mm_positions"
            )
            apply_mm_hashes_to_token_ids(
                token_ids_tensor, tracker.mm_hashes, tracker.mm_positions
            )
            token_ids = token_ids_tensor.tolist()

        # llm-scaler LMC fix (2026-10-09): index the attn group's table —
        # allocated_block_ids[0] is a MAMBA table on this fork's hybrid
        # layout (mamba groups 0-2, attn group 3), which addressed the
        # store/load slots at mamba-page ids inside the attn pool.
        # arc r396: on multi-identity lanes the primary identity's OWN
        # block size governs its mapping (attn_block_size) -- the 0.30 HMA
        # heterogeneous align bumps per-GROUP block sizes until page sizes
        # equalize, so cache_config.block_size no longer matches every
        # group. None (uniform-geometry lanes) keeps the caller's
        # block_size exactly as before.
        attn_block_ids = (
            tracker.allocated_block_ids[attn_group_idx]
            if tracker.allocated_block_ids
            else []
        )
        num_blocks = len(attn_block_ids)
        _attn_bs = attn_block_size if attn_block_size is not None else block_size

        if len(token_ids) > num_blocks * _attn_bs:
            logger.error(
                "The number of tokens is more than the number of blocks."
                "Something might be wrong in scheduling logic!"
            )
            logger.error(
                "Num tokens: %d, num blocks: %d, block size: %d",
                len(token_ids),
                num_blocks,
                _attn_bs,
            )

        block_ids = torch.tensor(attn_block_ids, dtype=torch.long)
        block_offsets = torch.arange(0, _attn_bs, dtype=torch.long)
        slot_mapping = (
            block_offsets.reshape((1, _attn_bs))
            + block_ids.reshape((num_blocks, 1)) * _attn_bs
        )

        slot_mapping = slot_mapping.flatten()[: len(token_ids)]
        assert slot_mapping.dtype == torch.long

        # arc r396: the per-extra-GROUP slot mappings. Group g's blocks
        # live in its OWN table (allocated_block_ids[g]) with its OWN
        # block size, so the primary mapping above cannot address them
        # (a group-g slot is block_g * bs_g + off, never block_0 * bs_0
        # + off). Built only when the caller passes the extra groups
        # (multi-group attention lanes; None keeps the field None).
        attn_extra_slot_mappings = None
        if attn_extra_groups:
            attn_extra_slot_mappings = []
            for _xg, _xbs in attn_extra_groups:
                _xids = (
                    tracker.allocated_block_ids[_xg]
                    if tracker.allocated_block_ids
                    else []
                )
                if len(token_ids) > len(_xids) * _xbs:
                    logger.error(
                        "Attention group %d: the number of tokens is "
                        "more than the number of blocks. Something "
                        "might be wrong in scheduling logic!",
                        _xg,
                    )
                _xblk = torch.tensor(_xids, dtype=torch.long)
                _xoff = torch.arange(0, _xbs, dtype=torch.long)
                _xsm = (
                    _xoff.reshape((1, _xbs))
                    + _xblk.reshape((len(_xids), 1)) * _xbs
                ).flatten()[: len(token_ids)]
                attn_extra_slot_mappings.append(_xsm)

        # Recurrent-state (mamba) group slot mapping for hybrid models:
        # page-granular addressing synthesized as page_id * page_tokens + off.
        mamba_slot_mapping = None
        if (
            mamba_group_idx is not None
            and mamba_block_size is not None
            and mamba_group_idx < len(tracker.allocated_block_ids)
        ):
            mamba_ids = tracker.allocated_block_ids[mamba_group_idx]
            m_blocks = len(mamba_ids)
            m_block_ids = torch.tensor(mamba_ids, dtype=torch.long)
            m_offsets = torch.arange(0, mamba_block_size, dtype=torch.long)
            mamba_slot_mapping = (
                m_offsets.reshape((1, mamba_block_size))
                + m_block_ids.reshape((m_blocks, 1)) * mamba_block_size
            ).flatten()[: len(token_ids)]

        # llm-scaler LMC fix (2026-10-09): per-group mamba page ids per chunk
        # (see ReqMeta.mamba_chunk_pages) and, for load-bearing requests, the
        # running-state tail pages. mamba_tail_idx mirrors preprocess_mamba's
        # curr_state_idx formula — cdiv(computed + scheduled, block) - 1; the
        # num_speculative_blocks term cancels, so the caller passes the
        # end-of-step token count directly.
        mamba_chunk_pages = None
        mamba_tail_pages = None
        if mamba_group_idxs and mamba_block_size is not None:
            tables = tracker.allocated_block_ids
            if tables:
                n_chunks = len(token_ids) // mamba_block_size
                mamba_chunk_pages = [
                    [int(tables[g][c]) for g in mamba_group_idxs]
                    for c in range(n_chunks)
                ]
                if mamba_tail_idx is not None:
                    min_len = min(len(tables[g]) for g in mamba_group_idxs)
                    if mamba_tail_idx < min_len:
                        mamba_tail_pages = [
                            int(tables[g][mamba_tail_idx])
                            for g in mamba_group_idxs
                        ]
                    else:
                        logger.error(
                            "mamba_tail_idx=%d beyond table len=%d for %s; "
                            "skipping tail mirror",
                            mamba_tail_idx,
                            min_len,
                            tracker.req_id,
                        )

        # For load operation: check whether the request is scheduled to load
        if load_spec is not None and load_spec.can_load:
            logger.debug(
                "Scheduled to load %d tokens for request %s",
                load_spec.lmcache_cached_tokens,
                tracker.req_id,
            )
        else:
            # Do not load if not in `can_load` state
            load_spec = None

        return ReqMeta(
            req_id=tracker.req_id,
            token_ids=token_ids,
            slot_mapping=slot_mapping,
            mamba_slot_mapping=mamba_slot_mapping,
            mamba_chunk_pages=mamba_chunk_pages,
            mamba_tail_pages=mamba_tail_pages,
            is_last_prefill=is_last_prefill,
            save_spec=save_spec,
            load_spec=load_spec,
            disagg_spec=tracker.disagg_spec,
            request_configs=tracker.request_configs,
            attn_extra_slot_mappings=attn_extra_slot_mappings,
        )


def need_gpu_interim_buffer(lmcache_config: LMCacheEngineConfig):
    return not lmcache_config.enable_pd


def _lmc_slice_store_window(
    token_ids, mask, slot_mapping, offset, budget, chunk_size
):
    """arc p73 fork delta (2026-11-01, plan P6.13): next store window of a
    sliced pending attn span. The mask's True run is a contiguous tail
    [f, n); `offset` is the window cursor (first call passes the row's
    skip_leading == f). Returns ((tok, mask, slot, off), next_cursor,
    done) with the SAME call shape a per-chunk row produces — cumulative
    prefix, window-only mask, window-first offset — so lmcache store
    semantics are unchanged. Non-final window edges are aligned DOWN to
    lmcache chunk boundaries (the adapter's own truncation law); a final
    window keeps the capture's own end (aligned or request end).
    (None, None, True) when nothing is storeable. Evidence/predictions:
    results/2026-11-01-p65-rung3-slice/DESIGN.md.
    """
    n = len(token_ids)
    if torch.is_tensor(mask):
        if n == 0 or not bool(mask.any()):
            return None, None, True
        f = int(mask.to(torch.uint8).argmax().item())
        is_t = True
    else:
        if n == 0 or True not in mask:
            return None, None, True
        f = mask.index(True)
        is_t = False
    start = offset if offset is not None and offset > f else f
    if start >= n:
        return None, None, True
    end = min(start + max(budget, chunk_size), n)
    if end < n:
        # Never split inside an lmcache chunk mid-span (the 2550-2556
        # truncation law); progress is guaranteed (budget >= chunk).
        end = max(
            end // chunk_size * chunk_size,
            min(start + chunk_size, n),
        )
    if is_t:
        p_mask = torch.zeros(end, dtype=torch.bool)
        p_mask[start:end] = True
    else:
        p_mask = [False] * start + [True] * (end - start)
    return (
        token_ids[:end],
        p_mask,
        slot_mapping[:end],
        start,
    ), end, end >= n


def _calculate_mtp_layers(vllm_config, model_config):
    num_mtp_layers = 0
    if vllm_config is not None and vllm_config.speculative_config is not None:
        logger.info(
            "vllm_config.speculative_config: %s", vllm_config.speculative_config
        )
        # TODO(baoloongmao): Support other MTP methods
        if vllm_config.speculative_config.method == "deepseek_mtp":
            num_mtp_layers = getattr(
                model_config.hf_config, "num_nextn_predict_layers", 0
            )

        elif vllm_config.speculative_config.use_eagle():
            try:
                draft_model_config = vllm_config.speculative_config.draft_model_config
                num_mtp_layers = draft_model_config.get_num_layers(
                    vllm_config.parallel_config
                )
                logger.info("EAGLE detected %d extra layer(s)", num_mtp_layers)
            except Exception:
                logger.info(
                    "EAGLE detected, but failed to get the number of extra layers"
                    "falling back to 1"
                )
                num_mtp_layers = 1
    return num_mtp_layers


def _get_rpc_identity(vllm_config: "VllmConfig") -> tuple[str | None, dict | None]:
    """Extract the (engine_id, kv_connector_extra_config) pair used to build
    matching zmq lookup socket paths on the scheduler and every TP worker.
    ``engine_id`` set in ``--kv-transfer-config`` keeps all roles on the same
    socket; when unset, both sides deterministically use None.
    """
    ktc = getattr(vllm_config, "kv_transfer_config", None)
    if ktc is None:
        return None, None
    engine_id = getattr(ktc, "engine_id", None)
    extra = getattr(ktc, "kv_connector_extra_config", None)
    return engine_id, extra


def _init_lmcache_engine(
    lmcache_config: LMCacheEngineConfig,
    vllm_config: "VllmConfig",
    num_layers_override: int | None = None,
    # arc r396 (P7.7c): per-identity engine construction for
    # mixed-geometry attention. Extras build {ENGINE_NAME}-attn{group_idx}
    # (the mamba/qsa_idx multi-engine precedents); the primary (engine_name
    # None) keeps the bare ENGINE_NAME byte-exactly. Geometry overrides
    # carry the identity's own spec values -- model_config reports ONE
    # global num_kv_heads/head_size, wrong on two-head-size models
    # (gemma-4: 50 sliding hd256 + 10 global hd512); identical values on
    # uniform-geometry models, so every existing lane is unchanged.
    engine_name: str | None = None,
    num_kv_heads_override: int | None = None,
    head_size_override: int | None = None,
    # CPU pool split for extra identities: scale max_local_cpu_size down
    # by this ratio (the mamba/qsa horizon law -- the floored ratio keeps
    # every extra horizon >= the primary's, so the primary stays the
    # lookup authority). None = unscaled (the primary).
    pool_scale_ratio: int | None = None,
) -> LMCacheEngine:
    """Initialize the LMCache engine by the given model config and parallel
    config. This function will check the environment variable
    `LMCACHE_CONFIG_FILE` to load the configuration file. If that environment
    variable is not set, this function will return None.

    :param lmcache_config: The LMCache configuration.
    :type lmcache_config: LMCacheEngineConfig
    :param vllm_config: The vLLM configuration.
    :type vllm_config: VllmConfig
    :param num_layers_override: On hybrid models, the number of layers in
        the full-attention kv-cache groups (the engine only addresses the
        attention tensors, not the recurrent-state pool).
    :param engine_name: Builder-registry name; None -> ENGINE_NAME (the
        primary engine, byte-identical to the pre-r396 path).
    :param num_kv_heads_override: The identity's spec num_kv_heads.
    :param head_size_override: The identity's spec head_size.
    :param pool_scale_ratio: CPU pool scale-down divisor for extras.

    :return: The initialized LMCache engine
    :rtype: LMCacheEngine
    """
    _lm_name = engine_name or ENGINE_NAME
    if curr_engine := LMCacheEngineBuilder.get(_lm_name):
        return curr_engine

    model_config = vllm_config.model_config
    parallel_config = vllm_config.parallel_config
    cache_config = vllm_config.cache_config

    assert isinstance(lmcache_config, LMCacheEngineConfig), (
        "LMCache v1 configuration is should be passed."
    )

    # arc p614 (2026-11-02): TurboQuant engine geometry. The attn pool is
    # the packed uint8 LBNHC view (NB, H_kv, N, slot_bytes) and the
    # adapter's pool view hands lmcache (NB, N, 1, TWO=2, HS=H_kv*slot//2)
    # uint8 rows, so the memory objs must be KV_2LTD (2, L, T, hidden)
    # uint8 with hidden = H_kv*slot//2 -- the 2-axis carries row halves,
    # not K/V. Store/load stay symmetric => byte-true roundtrip of the
    # packed representation under naive serde (the bytes stay opaque;
    # lmcache's own turboquant L2 serde is NOT used). Slot math comes from
    # the wheel's TurboQuantConfig (slot_size_aligned, even by
    # construction). fp8/fp16 postures take the unchanged path below.
    _tq_cache_dtype = cache_config.cache_dtype
    _tq = isinstance(_tq_cache_dtype, str) and _tq_cache_dtype.startswith(
        "turboquant_"
    )
    _tq_hidden = 0
    # P-H2 (r249): the MX attn lanes are packed-row pools too. The
    # pool-view side already classifies them as packed -- the leg-B
    # elem-class alias (mx_dtype_map) makes every attention spec
    # report kv_quant_mode.is_turboquant over mxfp4/mxfp8/mxk8v4, so
    # _arc_attn_pool_view hands lmcache the TRUE packed view (NB, N,
    # 1, TWO=2, HS=H_kv*slot//2; diag-proven r248: HS=272 @ D=256).
    # This metadata side tested the raw dtype STRING, so MX lanes
    # fell to the standard-shape branch (kv_heads*head_size rows =
    # 512 B/token) while the pool view carried 544 B/token rows --
    # every store/restore misaddressed with a 32 B/token cumulative
    # drift. The drift-scrambled chunks restore as pool clobber on
    # re-hit: the r168 quality garble and the r240b sustained-sweep
    # wedge/device-lost, both one geometry disagreement. Fix: take
    # the packed-row branch for the MX names, slot width from the
    # fork's single source of truth (mx_layout.slot_bytes).
    _mx_fmt = ""
    if isinstance(_tq_cache_dtype, str) and _tq_cache_dtype in (
        "mxfp4", "mxfp8", "mxk8v4"
    ):
        _mx_fmt = _tq_cache_dtype
    # P-H2 (r249b): _packed covers the MX names too -- the connector's
    # hidden_dim_size must be the packed row half for every packed lane,
    # or the KV_2LTD tmp_gpu_buffer (built from hidden_dim_size) stops
    # matching the kv_shape-derived MemoryObjs: the r249 first leg hit
    # 96 "Lagged attn store failed" RuntimeErrors (tensor a 272 vs
    # b 512 at dim 3) on the lagged from_gpu path while the sync path
    # stored byte-true (the re-hit A/A passed).
    _packed = _tq or bool(_mx_fmt)
    # arc r396: resolve the geometry BEFORE the packed branches -- the
    # identity's spec head_size drives the turboquant preset + the MX slot
    # width on mixed-geometry models (they are head-size-dependent). On
    # override-less calls (the primary / every uniform-geometry lane) this
    # is exactly model_config.get_head_size() as before.
    head_size = (
        head_size_override
        if head_size_override is not None
        else model_config.get_head_size()
    )
    if _tq:
        from vllm.model_executor.layers.quantization.turboquant.config import (
            TurboQuantConfig,
        )

        _tq_cfg = TurboQuantConfig.from_cache_dtype(_tq_cache_dtype, head_size)
        kv_dtype = torch.uint8
    elif _mx_fmt:
        from vllm_gaudi.xpu.patches.mx_kv.mx_layout import slot_bytes as _mx_slot_bytes

        _mx_slot = _mx_slot_bytes(int(head_size), _mx_fmt)
        kv_dtype = torch.uint8
    else:
        kv_dtype = get_kv_cache_torch_dtype(
            cache_config.cache_dtype, model_config.dtype
        )

    use_mla = mla_enabled(model_config)
    if use_mla and (
        lmcache_config.remote_serde != "naive"
        and lmcache_config.remote_serde is not None
    ):
        raise ValueError("MLA only works with naive serde mode..")

    # construct kv shape (for mem pool)
    num_mtp_layers = _calculate_mtp_layers(vllm_config, model_config)
    if num_layers_override is not None:
        # Hybrid: only the full-attention group's layers flow through this
        # engine; any draft/eagle attention layers are already included in
        # the group's layer_names by the kv cache config.
        num_layer = num_layers_override
    else:
        num_layer = model_config.get_num_layers(parallel_config) + num_mtp_layers
    chunk_size = lmcache_config.chunk_size
    # arc r396: identity spec geometry when overridden (identical values
    # on uniform-geometry models -- the spec IS what model_config reports
    # there).
    num_kv_head = (
        num_kv_heads_override
        if num_kv_heads_override is not None
        else model_config.get_num_kv_heads(parallel_config)
    )
    if _tq:
        # arc p614: per-token packed row = H_kv * slot bytes, split across
        # the KV_2LTD 2-axis (row halves, not K/V); slot_size_aligned is
        # even by construction so the split is exact for every preset.
        _tq_row = num_kv_head * _tq_cfg.slot_size_aligned
        if _tq_row % 2 != 0:
            raise ValueError(
                f"arc p614: TurboQuant per-token row {_tq_row} bytes does "
                "not split across the KV_2LTD 2-axis"
            )
        _tq_hidden = _tq_row // 2
        kv_shape = (num_layer, 2, chunk_size, 1, _tq_hidden)
    elif _mx_fmt:
        # P-H2 (r249): the MX per-token packed row = H_kv * slot bytes
        # (one slot = K + K-scales + V + V-scales per (token, head));
        # even by construction at D=256 (mxfp4 272 / mxk8v4 400 /
        # mxfp8 528 B slots), so the KV_2LTD 2-axis split is exact.
        # This MUST equal the pool view _arc_attn_pool_view hands the
        # connector (the r248 triage law: metadata row == view row or
        # every transfer misaddresses the pool).
        _mx_row = num_kv_head * _mx_slot
        if _mx_row % 2 != 0:
            raise ValueError(
                f"arc P-H2: MX per-token row {_mx_row} bytes does not "
                "split across the KV_2LTD 2-axis"
            )
        _tq_hidden = _mx_row // 2
        kv_shape = (num_layer, 2, chunk_size, 1, _tq_hidden)
    else:
        kv_shape = (
            num_layer,
            1 if use_mla else 2,
            chunk_size,
            num_kv_head,
            head_size,
        )
    logger.info(
        "use mla: %s, kv shape: %s, num_mtp_layers: %s",
        use_mla,
        kv_shape,
        num_mtp_layers,
    )

    # Change current device.
    num_gpus = torch.accelerator.device_count()
    local_rank = parallel_config.rank % num_gpus
    torch.accelerator.set_device_index(local_rank)
    device = torch.device(f"{current_platform.device_type}:{local_rank}")
    # arc r396: extra-engine config prep. Every extra attention group
    # engine gets the qsa_idx/mamba sync flavor: a deepcopy of the shared
    # config with async loading off (the kit's start_load_kv drives the
    # extras synchronously inline, like the idx retrieve) and no disk
    # backend (the fork's certified LMC posture is CPU-pool-only; the
    # primary keeps the user's config untouched). pool_scale_ratio,
    # when > 1, additionally divides max_local_cpu_size by the floored
    # primary/extra chunk-byte ratio -- NOT passed on equal-cost lanes
    # (gemma's groups share one page size, so equal per-chunk cost means
    # an unscaled pool is what keeps every extra horizon synchronized
    # with the primary's; a diverged extra horizon surfaces as the
    # load-time mask equality check, fail-loud). The primary
    # (engine_name None) passes the shared config object through
    # untouched -- byte-identical to before.
    _build_cfg = lmcache_config
    if engine_name is not None:
        import copy as _copy

        _build_cfg = _copy.deepcopy(lmcache_config)
        _build_cfg.enable_async_loading = False
        _build_cfg.local_disk = None
        if (
            pool_scale_ratio is not None
            and int(pool_scale_ratio) > 1
            and _build_cfg.max_local_cpu_size > 0
        ):
            _scaled_mb = max(
                1, int(_build_cfg.max_local_cpu_size / int(pool_scale_ratio))
            )
            logger.info(
                "Attn extra engine CPU pool scaled %d GB -> %d GB "
                "(ratio=%s)",
                _build_cfg.max_local_cpu_size,
                _scaled_mb,
                pool_scale_ratio,
            )
            _build_cfg.max_local_cpu_size = _scaled_mb
    rpc_engine_id, kv_connector_extra = _get_rpc_identity(vllm_config)
    if engine_name is not None and rpc_engine_id is not None:
        # arc r396: the extra engines' lookup identity mirrors the mamba
        # pair's suffix law: engine_name "{ENGINE_NAME}-attn{g}" maps to
        # rpc engine_id "{rpc}-attn{g}".
        rpc_engine_id = engine_name.replace(ENGINE_NAME, rpc_engine_id, 1)
    metadata = LMCacheEngineMetadata(
        model_name=model_config.model,
        world_size=parallel_config.world_size,
        local_world_size=parallel_config.world_size,
        worker_id=parallel_config.rank,
        local_worker_id=parallel_config.rank,
        kv_dtype=kv_dtype,
        kv_shape=kv_shape,
        use_mla=use_mla,
        role="vllm",
        served_model_name=model_config.served_model_name,
        chunk_size=chunk_size,
        engine_id=rpc_engine_id,
        kv_connector_extra_config=kv_connector_extra,
    )

    use_gpu = need_gpu_interim_buffer(lmcache_config)
    vllm_gpu_connector: (
        VLLMBufferLayerwiseGPUConnector
        | VLLMPagedMemGPUConnectorV2
        | VLLMPagedMemLayerwiseGPUConnector
    )

    if use_mla and lmcache_config.use_layerwise:
        raise ValueError("layerwise MLA connector is not supported yet")

    # When use_mla is True, num_kv_head is 1
    # arc p614: under TurboQuant the connector's hidden is the packed row
    # half (matches the KV_2LTD objs and the pool view's HS axis).
    hidden_dim_size = _tq_hidden if _packed else num_kv_head * head_size
    if lmcache_config.use_layerwise:
        if lmcache_config.enable_blending:
            # Use layerwise connector for blending
            vllm_gpu_connector = VLLMBufferLayerwiseGPUConnector(
                hidden_dim_size,
                num_layer,
                use_gpu=use_gpu,
                chunk_size=chunk_size,
                dtype=kv_dtype,
                device=device,
            )
        else:
            vllm_gpu_connector = VLLMPagedMemLayerwiseGPUConnector(
                hidden_dim_size,
                num_layer,
                use_gpu=use_gpu,
                chunk_size=chunk_size,
                dtype=kv_dtype,
                device=device,
            )
    else:
        if current_platform.is_xpu():
            # XPU-native paged connector (torch.xpu streams, no cuda asserts)
            from lmcache.v1.gpu_connector.xpu_connectors import (
                VLLMPagedMemXPUConnectorV2,
            )

            vllm_gpu_connector = VLLMPagedMemXPUConnectorV2(
                hidden_dim_size,
                num_layer,
                use_gpu=use_gpu,
                chunk_size=chunk_size,
                dtype=kv_dtype,
                device=device,
                use_mla=use_mla,
            )
        else:
            vllm_gpu_connector = VLLMPagedMemGPUConnectorV2(
                hidden_dim_size,
                num_layer,
                use_gpu=use_gpu,
                chunk_size=chunk_size,
                dtype=kv_dtype,
                device=device,
                use_mla=use_mla,
            )
    tpg = get_tp_group()
    engine = LMCacheEngineBuilder.get_or_create(
        # arc r396: identity-keyed (extras use "{ENGINE_NAME}-attn{g}") --
        # the registry key, NOT the primary name, or every extra engine
        # would collide with the primary builder entry.
        _lm_name,
        _build_cfg,
        metadata,
        vllm_gpu_connector,
        tpg.broadcast,
        tpg.broadcast_object,
    )

    return engine


class MambaPageConnector(GPUConnectorInterface):
    """Byte-opaque, page-granular GPU connector for recurrent (mamba/GDN)
    kv-cache groups on hybrid models.

    In mamba "align" cache mode the recurrent-state pool allocates exactly
    one page per full-attention block, so a chunk of `tokens_per_page`
    prompt tokens maps 1:1 onto one pool page. Recurrent state is only
    valid on page boundaries, hence `chunk_size == tokens_per_page` is
    enforced by the adapter. The connector receives a single
    ``[num_pages, page_size_bytes]`` uint8 view of the mamba pool and copies
    whole pages as raw bytes; the synthesized slot mapping is
    ``page_id * tokens_per_page + offset`` so that
    ``slot // tokens_per_page == page_id``.

    Pure-torch implementation (index_copy_/index_select) so it runs on any
    accelerator device, including XPU.
    """

    def __init__(
        self,
        page_size_bytes: int,
        tokens_per_page: int,
        chunk_size: int,
        num_layers: int = 1,
        num_groups: int = 1,
        seed_page_bytes_sum: int | None = None,
    ):
        assert chunk_size == tokens_per_page, (
            "MambaPageConnector requires chunk_size == tokens_per_page "
            f"({chunk_size} != {tokens_per_page}); recurrent state is only "
            "valid on page boundaries."
        )
        self.page_size_bytes = page_size_bytes
        self.tokens_per_page = tokens_per_page
        self.chunk_size = chunk_size
        self.num_layers = num_layers
        # arc r402 (P7.7b): the per-chunk TRUE page-byte SUM across all
        # mamba layers (measured at register time, one first-block read
        # per layer, exactly the way _lmc_snap_boundary gathers). None
        # until the register walk measures it; get_shape falls back to
        # the legacy page_size_bytes * num_layers form until then.
        self.seed_page_bytes_sum = seed_page_bytes_sum
        if os.environ.get("ARC_SNAP_PROBE"):  # r31 diagnostic (silent off)
            print(
                f"[r31probe MambaPageConnector init id={id(self)} "
                f"psb={page_size_bytes} tpp={tokens_per_page} "
                f"cs={chunk_size} L={num_layers} G={num_groups}]",
                flush=True,
            )
        # llm-scaler LMC fix (2026-10-09): number of mamba kv-cache groups
        # sharing the pool storage. Each group owns a DIFFERENT page id for
        # the same token chunk, so one MemoryObj carries num_groups pages
        # and _page_ids must return num_groups ids per chunk.
        self.num_groups = num_groups
        self.kvcaches: list[torch.Tensor] | None = None
        self.device: torch.device | None = None
        # Per-chunk page table installed by the adapter around each
        # store/retrieve: {chunk_start_token: [page_id per group]}. Keyed by
        # the engine's token-space chunk start, which is the same (start,
        # end) handed to to_gpu/from_gpu. Wins over the slot-mapping
        # derivation, which can only address one group's pages.
        self._lmc_chunk_pages: dict[int, list[int]] | None = None

    def get_shape(self, num_tokens: int) -> torch.Size:
        # MemoryObj layout: [1, 1, num_tokens, bytes_per_token] uint8 so a
        # full chunk flattens to exactly num_layers pool pages (one per
        # mamba layer across all groups). v136: boundary objects are
        # registry/seed BYTES, not pool reads, but the sizing law is the
        # same: one page per layer.
        # arc r31 fork delta (2026-10-29): CEIL, not floor — the C v136
        # floor silently truncated the seed when page_size_bytes *
        # num_layers is not a tokens_per_page multiple (our 0.30 spec:
        # 858112 * 48 = 896*45970 + 256; floor dropped the deepest
        # layer's last 256 state bytes on every store/load round trip).
        # arc r402 (P7.7b): size the row from the per-LAYER true page
        # SUM, not page_size_bytes * num_layers. The two agree byte-for-
        # byte on uniform recurrent pools (every certified dense-GDN
        # lane), but on qwen4's hybrid pool the PLE singleton's short-
        # conv page is 376,832 B smaller than a GDN page, so the legacy
        # form over-allocated every chunk's object by 377,856 B and the
        # store guard refused all mamba stores ("Mamba store seed size
        # mismatch: 17399808 vs obj 17777664", the r394c leg). The sum
        # is measured at register time exactly the way _lmc_snap_boundary
        # gathers, so the object and the seed share sizing terms by
        # construction.
        _bpt = self.seed_page_bytes_sum
        if _bpt is None:
            _bpt = self.page_size_bytes * self.num_layers
        return torch.Size(
            (
                1,
                1,
                num_tokens,
                -(-_bpt // self.tokens_per_page),
            )
        )

    def initialize_kvcaches_ptr(self, **kwargs) -> None:
        if "kvcaches" in kwargs:
            kvs = kwargs["kvcaches"]
            # kvcaches may arrive per-layer (shared storage); dedup to the
            # single pool view. arc r398: the dedup key is (storage ptr,
            # byte offset, shape) -- a bare storage-ptr key would collapse
            # the DISTINCT per-group region views of a shared HMA buffer
            # (qwen4: four mamba group regions in one storage) down to the
            # first, silently losing three pools.
            if len(kvs) > 1:
                seen: dict[tuple, torch.Tensor] = {}
                for t in kvs:
                    if isinstance(t, list):
                        t = t[0]
                    seen.setdefault(
                        (
                            t.untyped_storage().data_ptr(),
                            int(t.storage_offset()),
                            tuple(t.shape),
                        ),
                        t,
                    )
                kvs = list(seen.values())
            self.kvcaches = kvs
            self.device = kvs[0].device

    def _page_ids(
        self, slot_mapping: torch.Tensor, start: int, end: int
    ) -> torch.Tensor:
        # llm-scaler LMC fix (2026-10-09): the token-indexed slot mapping can
        # only carry one page per chunk, but every mamba group owns a
        # different page for the same chunk. When the adapter installed the
        # per-chunk page table (keyed by the engine's token-space chunk
        # start), it wins; the slot-mapping derivation stays as fallback.
        pages = (
            self._lmc_chunk_pages.get(int(start))
            if self._lmc_chunk_pages
            else None
        )
        if pages is not None:
            return torch.tensor(
                pages, dtype=torch.long, device=self.kvcaches[0].device
            )
        tpp = self.tokens_per_page
        # start/end are chunk-aligned by the engine (chunk == tpp), so every
        # tpp-th slot identifies one page.
        return (slot_mapping[start:end:1][::tpp] // tpp).to(torch.long).to(
            self.kvcaches[0].device
        )

    def to_gpu(self, memory_obj: "MemoryObj", start: int, end: int, **kwargs):
        """CPU MemoryObj -> mamba pool pages."""
        slot_mapping = kwargs["slot_mapping"]
        ids = self._page_ids(slot_mapping, start, end)
        # arc r398: a padded multi-group pool (one region view per group;
        # rows are psb_PADDED while self.page_size_bytes is the TRUE
        # content page post-v136b) cannot be addressed by this legacy
        # single-view row op -- the seedless pool path is unsupported on
        # that class. Both live paths (store/load) ride the v136 boundary
        # seeds and never touch the pool; refuse loudly here so a future
        # seedless boot names this class instead of corrupting pages.
        if len(self.kvcaches or []) != 1:
            raise RuntimeError(
                "arc r398: seedless mamba store on a padded multi-group "
                f"pool is unsupported ({len(self.kvcaches or [])} region "
                f"views, psb={self.page_size_bytes}); the v136 boundary-"
                "seed path is the supported store on this pool class"
            )
        pool = self.kvcaches[0]  # [num_pages, page_size_bytes] uint8
        src = (
            memory_obj.tensor.view(torch.uint8)
            .reshape(-1, self.page_size_bytes)
            .to(pool.device, non_blocking=False)
        )
        assert src.shape[0] == ids.shape[0], (
            f"Mamba page count mismatch: {src.shape[0]} objs vs {ids.shape[0]} pages"
        )
        pool.index_copy_(0, ids, src)

    def from_gpu(self, memory_obj: "MemoryObj", start: int, end: int, **kwargs):
        """Mamba pool pages -> CPU MemoryObj."""
        slot_mapping = kwargs["slot_mapping"]
        ids = self._page_ids(slot_mapping, start, end)
        if len(self.kvcaches or []) != 1:
            raise RuntimeError(
                "arc r398: seedless mamba load on a padded multi-group "
                f"pool is unsupported ({len(self.kvcaches or [])} region "
                f"views, psb={self.page_size_bytes}); the v136 boundary-"
                "seed path is the supported load on this pool class"
            )
        pool = self.kvcaches[0]
        gathered = pool.index_select(0, ids)
        memory_obj.tensor.view(torch.uint8).reshape(
            -1, self.page_size_bytes
        ).copy_(gathered.to(memory_obj.tensor.device, non_blocking=False))

    def batched_from_gpu(self, memory_objs, starts, ends, **kwargs):
        # llm-scaler v136: store path. `lmc_seed_bytes` carries the frozen
        # CPU boundary snapshots (one flat uint8 tensor per chunk, layout
        # group-major / layer / conv-ssm) taken by mamba_utils at the copy
        # that materialized each boundary. Align-mode nulls pool boundary
        # pages, so the object is filled from these bytes instead of from
        # the pool -- immune to page-freeing races by construction.
        seeds = kwargs.pop("lmc_seed_bytes", None)
        for i, (memory_obj, start, end) in enumerate(
            zip(memory_objs, starts, ends, strict=False)
        ):
            if seeds is not None:
                dst = memory_obj.tensor.view(torch.uint8).reshape(-1)
                src = seeds[i].to(dst.device, non_blocking=False)
                if os.environ.get("ARC_SNAP_PROBE"):  # r31 diagnostic
                    print(
                        f"[r31probe bfg id={id(self)} psb={self.page_size_bytes}"
                        f" obj={tuple(memory_obj.tensor.shape)} "
                        f"src={src.numel()} dst={dst.numel()} span=({start},{end})]",
                        flush=True,
                    )
                # arc r402 (P7.7b): the drift canary. A FULL-chunk seed is
                # the per-layer page sum measured at registration — one
                # page per mamba layer, by construction (the snapshot and
                # the register walk gather the same terms). A mismatch
                # means the pool layout drifted after registration; refuse
                # here rather than let the tolerance guard below absorb a
                # systematic corruption into its <chunk pad allowance.
                if (
                    self.seed_page_bytes_sum is not None
                    and (end - start) == self.tokens_per_page
                    and src.numel() != self.seed_page_bytes_sum
                ):
                    raise RuntimeError(
                        "arc r402: full-chunk seed "
                        f"{src.numel()} B != the register-time per-layer "
                        f"page sum {self.seed_page_bytes_sum} B -- the pool "
                        "layout drifted since registration; refusing the "
                        "store (re-register before caching this pool)"
                    )
                # arc r31 fork delta (2026-10-29): the C v136 object sizing
                # FLOORS page_size_bytes*num_layers into chunk_size units,
                # which truncates the seed whenever the product is not a
                # chunk multiple (our 0.30 spec: 858112 B/page * 48 layers
                # = 41189376 = 896*45970 + 256 — floor dropped the last 256
                # bytes of the deepest layer's state and this guard raised
                # "seed size mismatch" on every store, skipping the attn
                # store too per the ordering law). kv_shape now CEILS (see
                # _init_mamba_engine), so obj >= seed with a <chunk_size
                # zero pad tail: copy the prefix, zero the pad. The pad is
                # never interpreted — every consumer (_lmc_seed_write on
                # load, the store pack on save) slices by layout offsets.
                if src.numel() > dst.numel() or (
                    src.numel() < dst.numel()
                    and dst.numel() - src.numel() > (end - start)
                ):
                    raise RuntimeError(
                        "Mamba store seed size mismatch: "
                        f"{src.numel()} vs obj {dst.numel()} "
                        f"shape={tuple(memory_obj.tensor.shape)} "
                        f"dtype={memory_obj.tensor.dtype} "
                        f"meta={getattr(memory_obj, 'metadata', None)} "
                        f"span=({start},{end}) tpp={self.tokens_per_page} "
                        f"psb={self.page_size_bytes} L={self.num_layers}"
                    )
                if src.numel() == dst.numel():
                    dst.copy_(src)
                else:
                    dst[: src.numel()].copy_(src)
                    dst[src.numel() :].zero_()
            else:
                self.from_gpu(memory_obj, start, end, **kwargs)

    def batched_to_gpu(self, memory_objs, starts=None, ends=None, **kwargs):
        # llm-scaler v136: load path. `lmc_seed` is a holder dict the
        # adapter reads after retrieve(); the deepest hit chunk's object
        # (the last one, chunk order is prefix order) is parked as CPU
        # bytes for preprocess_mamba's seed write. No pool pages are
        # touched.
        holder = kwargs.pop("lmc_seed", None)
        for memory_obj, start, end in zip(memory_objs, starts, ends, strict=False):
            if holder is not None:
                holder["bytes"] = (
                    memory_obj.tensor.view(torch.uint8).reshape(-1).clone()
                )
                holder["tokens"] = int(end)
            else:
                self.to_gpu(memory_obj, start, end, **kwargs)


class QSAIdxPageConnector(GPUConnectorInterface):
    """Block-granular GPU connector for the compressed QSA search-index
    (idx) cache class of hybrid models -- the third cache class (arc r390).

    One engine chunk covers exactly one attention block (the align law:
    chunk_size == mamba tokens_per_page == the attention block size), and
    the idx rows are index-shared with the attention pool's block ids -- the
    QSA slot law (physical_block * storage_block_size + row) rides the SAME
    block table, and the QSA pages are packed beside the main KV pages
    within each block. So one chunk's payload is the whole-block row slice
    of every idx layer: [num_layers, 1, states_per_block, width] gathered/
    scattered at the chunk's block id, derived from the attention slot
    mapping the adapter already hands the store/retrieve paths
    (slots // block_size; a single block-id space, so no per-chunk page
    table is needed -- unlike the mamba groups).

    r388b's answer: externally hit tokens are never re-processed, so idx
    states cannot be re-derived -- the external region's idx rows MUST be
    loaded with the hit (no tolerance mechanism exists), or the unzeroed
    freed-block residue the scheduler leaves in the async-load range can
    win topk slots over valid rows (silent quality corruption, never a
    NaN, invisible to every fp8/mx NaN gate).
    """

    def __init__(
        self,
        num_layers: int,
        block_size: int,
        chunk_size: int,
        compress_ratio: int,
        width_elems: int,
        row_bytes: int,
    ):
        assert chunk_size == block_size, (
            "QSAIdxPageConnector requires chunk_size == block_size "
            f"({chunk_size} != {block_size}); one engine chunk must cover "
            "exactly one attention block (the align law)."
        )
        assert block_size % compress_ratio == 0, (
            f"QSA idx block size {block_size} must divide by the "
            f"compression ratio {compress_ratio}"
        )
        self.num_layers = num_layers
        self.block_size = block_size
        self.chunk_size = chunk_size
        self.compress_ratio = compress_ratio
        self.states_per_block = block_size // compress_ratio
        self.width_elems = width_elems
        self.row_bytes = row_bytes
        _payload = num_layers * self.states_per_block * row_bytes
        assert chunk_size > 0 and _payload % chunk_size == 0, (
            f"QSA idx chunk payload {_payload} bytes is not a multiple of "
            f"the chunk size {chunk_size}"
        )
        self.bytes_per_token = _payload // chunk_size
        self.kvcaches: list[torch.Tensor] | None = None
        self.device: torch.device | None = None

    def get_shape(self, num_tokens: int) -> torch.Size:
        # MemoryObj layout: [1, 1, num_tokens, bytes_per_token] uint8 (the
        # mamba-connector form) -- one full chunk flattens to every idx
        # layer's whole-block rows, layer-major then block-major.
        return torch.Size((1, 1, num_tokens, self.bytes_per_token))

    def initialize_kvcaches_ptr(self, **kwargs) -> None:
        if "kvcaches" in kwargs:
            kvs = kwargs["kvcaches"]
            self.kvcaches = kvs
            self.device = kvs[0].device
            # Shape law (the QSA bind form): [blocks, 1, states, width] --
            # fail loud at boot, never at store time.
            for _t in kvs:
                _tt = _t[0] if isinstance(_t, (list, tuple)) else _t
                if (
                    _tt.ndim != 4
                    or _tt.shape[1] != 1
                    or int(_tt.shape[2]) != self.states_per_block
                    or int(_tt.shape[3]) != self.width_elems
                    or _tt.element_size() * self.width_elems != self.row_bytes
                ):
                    raise ValueError(
                        f"arc r390: QSA idx tensor shape {tuple(_tt.shape)} "
                        f"does not match the idx class geometry (states="
                        f"{self.states_per_block} width={self.width_elems} "
                        f"row_bytes={self.row_bytes})"
                    )

    def _block_ids(
        self, slot_mapping: torch.Tensor, start: int, end: int
    ) -> torch.Tensor:
        # One chunk == one attention block (normally exactly one id); chunk
        # boundaries sit at block multiples from the request start, so every
        # block_size-th slot names one block and no token may straddle: a
        # mismatch means the alignment law broke and every gather/scatter
        # after it would address the wrong rows -- fail loud.
        all_ids = slot_mapping[start:end].to(torch.long) // self.block_size
        ids = all_ids[:: self.block_size]
        if not torch.equal(ids, torch.unique_consecutive(all_ids)):
            raise ValueError(
                "arc r390: QSA idx chunk/block alignment broke: ids "
                f"{ids.tolist()} vs the slot walk "
                f"{torch.unique_consecutive(all_ids).tolist()} "
                f"(chunk span {start}:{end}, block_size {self.block_size})"
            )
        return ids.to(self.kvcaches[0].device)

    def from_gpu(self, memory_obj: "MemoryObj", start: int, end: int, **kwargs):
        """Idx pool blocks -> CPU MemoryObj (store)."""
        slot_mapping = kwargs["slot_mapping"]
        ids = self._block_ids(slot_mapping, start, end)
        n = len(ids)
        dst = memory_obj.tensor.view(torch.uint8).reshape(
            self.num_layers, n, self.states_per_block, self.row_bytes
        )
        for li, t in enumerate(self.kvcaches):
            _tt = t[0] if isinstance(t, (list, tuple)) else t
            src = (
                _tt.index_select(0, ids)
                .view(torch.uint8)
                .reshape(n, self.states_per_block, self.row_bytes)
            )
            dst[li].copy_(src.to(dst.device, non_blocking=False))

    def to_gpu(self, memory_obj: "MemoryObj", start: int, end: int, **kwargs):
        """CPU MemoryObj -> idx pool blocks (load)."""
        slot_mapping = kwargs["slot_mapping"]
        ids = self._block_ids(slot_mapping, start, end)
        n = len(ids)
        src = memory_obj.tensor.view(torch.uint8).reshape(
            self.num_layers, n, self.states_per_block, self.row_bytes
        )
        for li, t in enumerate(self.kvcaches):
            _tt = t[0] if isinstance(t, (list, tuple)) else t
            # arc r405 (P7.7b): torch-XPU ships no index_copy_xpu kernel
            # for float8_e4m3fn -- the r394d SIXTH defect (both TP workers
            # died at this exact write on the FIRST authorized external
            # load of any lane; the fp8-typed idx pool under the r372
            # champion idx posture; the main-attn + mamba tiers ride
            # uint8 bytes, which is why only this tier died). Route the
            # pool write through the uint8 BYTE VIEW for every dtype:
            # row_bytes == width_elems x itemsize, so the pool's byte
            # view is shape-identical to the byte rows and the copy
            # moves the same bytes -- fp8 (itemsize 1, the r393 law),
            # bfloat16 (itemsize 2, the unset lane), and every MX lane
            # inherit the same route (the all-MX-and-fp8 directive).
            # Probe-proven on the p74n image XPU-live (R405_PROBE_ALL_
            # GREEN): the dtype-typed form raises exactly as banked,
            # the byte-view form writes correct bytes through the exact
            # kit shape path.
            rows_u8 = (
                src[li]
                .to(_tt.device, non_blocking=False)
                .reshape(n, 1, self.states_per_block, self.row_bytes)
            )
            _tt.view(torch.uint8).index_copy_(0, ids, rows_u8)

    def batched_from_gpu(self, memory_objs, starts, ends, **kwargs):
        for memory_obj, start, end in zip(memory_objs, starts, ends, strict=False):
            self.from_gpu(memory_obj, start, end, **kwargs)

    def batched_to_gpu(self, memory_objs, starts=None, ends=None, **kwargs):
        for memory_obj, start, end in zip(memory_objs, starts, ends, strict=False):
            self.to_gpu(memory_obj, start, end, **kwargs)


def _init_mamba_engine(
    lmcache_config: LMCacheEngineConfig,
    vllm_config: "VllmConfig",
    page_size_bytes: int,
    tokens_per_page: int,
    num_groups: int = 1,
    num_layers: int = 1,
) -> LMCacheEngine:
    """Initialize the LMCache engine backing the recurrent-state (mamba) kv
    cache group of a hybrid model.

    Uses a dedicated engine name so the storage pool is separate from the
    attention engine. The CPU pool is sized down from the attention engine's
    pool by the page/chunk byte ratio (with a floor), because the recurrent
    state is far smaller per token than the attention KV: this keeps the
    mamba horizon >= the attention horizon so joint prefix hits are always
    bounded by the attention engine (the lookup authority).

    llm-scaler v136: one stored chunk = the boundary state at that chunk's
    END -- one page per mamba LAYER across ALL groups (num_layers total),
    snapshotted by mamba_utils._lmc_snap_boundary. Object sizing therefore
    follows the total layer count, not the group count.
    """
    engine_name = f"{ENGINE_NAME}-mamba"
    if os.environ.get("ARC_SNAP_PROBE"):  # r31 diagnostic (silent off)
        _cached = LMCacheEngineBuilder.get(engine_name)
        print(
            f"[r31probe _init_mamba_engine name={engine_name} "
            f"cached={'yes id=' + str(id(_cached)) if _cached else 'no'} "
            f"psb={page_size_bytes} tpp={tokens_per_page} "
            f"L={num_layers} G={num_groups}]",
            flush=True,
        )
    if curr_engine := LMCacheEngineBuilder.get(engine_name):
        return curr_engine

    import copy as _copy

    model_config = vllm_config.model_config
    parallel_config = vllm_config.parallel_config

    mamba_config = _copy.deepcopy(lmcache_config)
    # No disk tier for the recurrent-state engine in v1; CPU only.
    mamba_config.local_disk = None
    mamba_config.max_local_disk_size = 0
    # v136: the mamba lookup pair (this engine's server + the scheduler's
    # client) runs the SYNC zmq flavor; async loading never applies to the
    # seed-bytes path and the two flavors must match on both ends.
    mamba_config.enable_async_loading = False

    attn_chunk_bytes = None  # reserved for explicit ratio overrides
    ratio = mamba_config.get_extra_config_value("mamba_pool_ratio", None)
    if ratio is None:
        # default: page is ~1MB vs ~16MB attn chunk -> mamba pool 1/8 of the
        # attention pool keeps a >=2x longer horizon.
        ratio = 8
    if mamba_config.max_local_cpu_size > 0:
        mamba_mb = max(
            1, int(mamba_config.max_local_cpu_size / max(1, int(ratio)))
        )
        logger.info(
            "Mamba engine CPU pool scaled %d GB -> %d GB (ratio=%s, "
            "page_bytes=%d, tokens_per_page=%d layers=%d)",
            mamba_config.max_local_cpu_size,
            mamba_mb,
            ratio,
            page_size_bytes,
            tokens_per_page,
            num_layers,
        )
        mamba_config.max_local_cpu_size = mamba_mb

    num_gpus = torch.accelerator.device_count()
    local_rank = parallel_config.rank % num_gpus
    torch.accelerator.set_device_index(local_rank)

    chunk_size = tokens_per_page
    # llm-scaler v136: one stored chunk = one page per mamba LAYER (all
    # groups), so the MemoryObj must hold num_layers pages of bytes.
    # arc r31 fork delta (2026-10-29): CEIL matches get_shape — floor
    # truncates non-chunk-multiple page totals (858112*48 = 896*45970+256
    # on our 0.30 spec); see MambaPageConnector.get_shape.
    kv_shape = (
        1,
        1,
        chunk_size,
        max(1, -(-page_size_bytes * num_layers // chunk_size)),
        1,
    )
    rpc_engine_id, kv_connector_extra = _get_rpc_identity(vllm_config)
    metadata = LMCacheEngineMetadata(
        model_name=model_config.model,
        world_size=parallel_config.world_size,
        local_world_size=parallel_config.world_size,
        worker_id=parallel_config.rank,
        local_worker_id=parallel_config.rank,
        kv_dtype=torch.uint8,
        kv_shape=kv_shape,
        use_mla=False,
        role="vllm",
        served_model_name=model_config.served_model_name,
        chunk_size=chunk_size,
        engine_id=(
            f"{rpc_engine_id}-mamba" if rpc_engine_id is not None else None
        ),
        kv_connector_extra_config=kv_connector_extra,
    )
    connector = MambaPageConnector(
        page_size_bytes,
        tokens_per_page,
        chunk_size,
        num_layers=num_layers,
        num_groups=num_groups,
    )
    tpg = get_tp_group()
    engine = LMCacheEngineBuilder.get_or_create(
        engine_name,
        mamba_config,
        metadata,
        connector,
        tpg.broadcast,
        tpg.broadcast_object,
    )
    return engine


def _init_qsa_idx_engine(
    lmcache_config: LMCacheEngineConfig,
    vllm_config: "VllmConfig",
    num_layers: int,
    block_size: int,
    chunk_size: int,
    compress_ratio: int,
    width_elems: int,
    row_bytes: int,
    attn_chunk_bytes: int,
) -> LMCacheEngine:
    """Initialize the LMCache engine backing the compressed QSA search-index
    (idx) cache class of a hybrid model -- the third cache class (arc r390).

    Mirrors the mamba engine: a dedicated engine name so the storage pool is
    separate from the attention engine, CPU-only (no disk tier), and the
    SYNC flavor (the load path is the fork's no-forward handshake). The CPU
    pool is sized down from the attention engine's pool by the idx/attn
    chunk byte ratio (floored -- an underestimated ratio keeps the idx
    horizon >= the attention horizon so joint hits stay bounded by the
    attention engine, the lookup authority). No lookup pair is needed:
    the idx store runs in lockstep with the attention store over the same
    chunk ranges, so an attention hit implies an idx hit, and the load-time
    attn/idx mask equality check fails loud if that invariant ever breaks.
    """
    engine_name = f"{ENGINE_NAME}-qsa_idx"
    if curr_engine := LMCacheEngineBuilder.get(engine_name):
        return curr_engine

    import copy as _copy

    model_config = vllm_config.model_config
    parallel_config = vllm_config.parallel_config

    idx_config = _copy.deepcopy(lmcache_config)
    idx_config.local_disk = None
    idx_config.max_local_disk_size = 0
    idx_config.enable_async_loading = False

    ratio = idx_config.get_extra_config_value("qsa_idx_pool_ratio", None)
    idx_chunk_bytes = num_layers * (block_size // compress_ratio) * row_bytes
    if ratio is None:
        # Floor keeps the divisor <= the true byte ratio, so the idx pool
        # holds >= as many chunks as the attention pool (horizon >= attn).
        ratio = max(1, attn_chunk_bytes // max(1, idx_chunk_bytes))
    if idx_config.max_local_cpu_size > 0:
        idx_mb = max(1, int(idx_config.max_local_cpu_size / max(1, int(ratio))))
        logger.info(
            "QSA idx engine CPU pool scaled %d GB -> %d GB (ratio=%s, "
            "idx_chunk_bytes=%d, attn_chunk_bytes=%d, layers=%d, "
            "block=%d, tokens_per_state=%d)",
            idx_config.max_local_cpu_size,
            idx_mb,
            ratio,
            idx_chunk_bytes,
            attn_chunk_bytes,
            num_layers,
            block_size,
            compress_ratio,
        )
        idx_config.max_local_cpu_size = idx_mb

    num_gpus = torch.accelerator.device_count()
    local_rank = parallel_config.rank % num_gpus
    torch.accelerator.set_device_index(local_rank)

    _payload = num_layers * (block_size // compress_ratio) * row_bytes
    assert _payload % chunk_size == 0, (
        f"QSA idx chunk payload {_payload} is not a multiple of the "
        f"chunk size {chunk_size}"
    )
    kv_shape = (1, 1, chunk_size, _payload // chunk_size, 1)
    rpc_engine_id, kv_connector_extra = _get_rpc_identity(vllm_config)
    metadata = LMCacheEngineMetadata(
        model_name=model_config.model,
        world_size=parallel_config.world_size,
        local_world_size=parallel_config.world_size,
        worker_id=parallel_config.rank,
        local_worker_id=parallel_config.rank,
        kv_dtype=torch.uint8,
        kv_shape=kv_shape,
        use_mla=False,
        role="vllm",
        served_model_name=model_config.served_model_name,
        chunk_size=chunk_size,
        engine_id=f"{rpc_engine_id}-qsa_idx" if rpc_engine_id is not None else None,
        kv_connector_extra_config=kv_connector_extra,
    )
    connector = QSAIdxPageConnector(
        num_layers,
        block_size,
        chunk_size,
        compress_ratio,
        width_elems,
        row_bytes,
    )
    tpg = get_tp_group()
    engine = LMCacheEngineBuilder.get_or_create(
        engine_name,
        idx_config,
        metadata,
        connector,
        tpg.broadcast,
        tpg.broadcast_object,
    )
    return engine

@dataclass
class LMCacheConnectorMetadata(KVConnectorMetadata):
    requests: list[ReqMeta] = field(default_factory=list)
    lookup_requests_in_step: list[str] = field(default_factory=list)
    # llm-scaler v136: mamba boundary-lookup ids ("m-<req_id>") taken this
    # scheduling round. The worker unpins them in wait_for_save after the
    # seed retrieve — the exact mirror of the attn uuid4 flow above, so
    # lookups that never lead to a load cannot leak pins.
    mamba_lookup_ids: list[str] = field(default_factory=list)

    @_lmcache_nvtx_annotate
    def add_request(self, req_meta: ReqMeta) -> None:
        """Add a request to the metadata.

        Args:
            req_meta (ReqMeta): the request metadata.
        """
        self.requests.append(req_meta)


class LMCacheConnectorV1Impl:
    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        parent: KVConnectorBase_V1,
    ):
        assert vllm_config.kv_transfer_config is not None
        self._parent = parent
        self._vllm_config = vllm_config
        self.kv_role = vllm_config.kv_transfer_config.kv_role
        self.worker_count = vllm_config.parallel_config.tensor_parallel_size
        config = lmcache_get_or_create_config()
        assert isinstance(config, LMCacheEngineConfig), (
            "LMCache v1 configuration is should be passed for vLLM v1."
        )
        # Put the leading with "lmcache." and matched configs from
        # vllm extra_config to the config
        kv_connector_extra_config = (
            vllm_config.kv_transfer_config.kv_connector_extra_config
        )
        if kv_connector_extra_config:
            for key, value in kv_connector_extra_config.items():
                if key.startswith("lmcache."):
                    config_key = key[8:]  # Remove "lmcache." prefix
                    if _validate_and_set_config_value(config, config_key, value):
                        logger.info(
                            "Updated config %s from vLLM extra config: %s",
                            config_key,
                            value,
                        )

        self.config = config

        # arc p614 (2026-11-02): TurboQuant attention pools. Under any
        # turboquant_* kv-cache dtype the attn pool per layer is a packed
        # uint8 LBNHC view (NB, H_kv, N, slot_bytes) with NO leading K/V
        # axis -- the r43 fp8 view below (shape[1] == 2) must not touch it,
        # and lmcache's detector cannot map the untransformed pool (the
        # 112-error storm of results/2026-11-02-p65-tq4-ab: every lagged
        # attn store died with ValueError "unsupported kv_caches
        # structure" in detect_format). The view branch keyed on this
        # flag hands lmcache the SAME NL_X_NB_BS_NH_TWO_HS geometry the
        # fp8 path uses; the spec-derived slot size cross-checks the
        # pool that actually lands. fp8/fp16 postures never set it.
        self._arc_tq_attn = False
        self._arc_tq_slot_bytes = 0
        self._arc_tq_page_tokens = 0
        _cd = getattr(vllm_config.cache_config, "cache_dtype", None)
        if isinstance(_cd, str) and _cd.startswith("turboquant_"):
            self._arc_tq_attn = True

        # ---- Hybrid (full-attention + recurrent/mamba) detection ----
        # HMA gives this connector per-kv-cache-group block ids. The mamba
        # group needs its own byte-opaque LMCache engine; the attention
        # engine stays the lookup authority (joint hits are bounded by it
        # because the mamba pool is sized to a strictly longer horizon).
        # KVConnectorBase_V1 stores the config as _kv_cache_config on this
        # fork; fall back to the public name for upstream parity.
        kv_cache_config = getattr(self._parent, "_kv_cache_config", None) or getattr(
            self._parent, "kv_cache_config", None
        )
        # arc r421: the SCHEDULER-side config is upstream v0.30.0's
        # FLATTENED copy (generate_scheduler_kv_cache_config deep-copies
        # the worker config and collapses every UniformTypeKVCacheSpecs
        # wrapper to its first per-layer spec -- qwen4 group 5's first
        # dict member is an idx MLAAttentionSpec, so the walk below saw
        # 22 idx layers, no full-attention group, fa_gidx stuck at 0 and
        # _attn_block_size stuck None: every attention/idx store and load
        # was addressed through the MAMBA group-0 tracker table, the r420
        # wrong-slot-plan defect behind p2-SALAD + 0-of-1536 MTP
        # acceptance over byte-true transfers). The wheel hook
        # patches/sched_kv_config_handoff.py attaches the ORIGINAL
        # unflattened worker config as _ARC_WORKER_CONFIG_ATTR -- walk
        # THAT on the scheduler role. The WORKER role's config is never
        # flattened, so the handoff is scheduler-only by construction.
        _arc_walk_source = "scheduler-config"
        _walk_kv_cache_config = kv_cache_config
        if role == KVConnectorRole.SCHEDULER and kv_cache_config is not None:
            _arc_handoff = getattr(
                kv_cache_config, _ARC_WORKER_CONFIG_ATTR, None
            )
            if _arc_handoff is not None:
                _walk_kv_cache_config = _arc_handoff
                _arc_walk_source = "handoff"
        self._fa_group_idx = 0
        self._mamba_group_idx: int | None = None
        self._attn_layer_names: list[str] = []
        # arc r396 (P7.7c, the all-models LMC directive): per-GROUP
        # attention bookkeeping for mixed-geometry attention. gemma-4's
        # two head sizes assemble on the 0.30 wheel as SIX plain-spec
        # attention groups (equal page sizes after
        # _align_heterogeneous_kv_block_size, so the packed path returns
        # None -- it needs MIXED page sizes -- and
        # _get_kv_cache_groups_uniform_page_size splits each attention
        # type into equal-layer-count groups), each with its OWN block
        # table. One engine per attention GROUP beyond the primary:
        # identity (block_size, num_kv_heads, head_size, dtype) is
        # uniform WITHIN a group (assembly law) and may repeat ACROSS
        # groups (gemma's five sliding groups share geometry but never
        # block ids), so a per-identity engine could not address its
        # groups' independent tables with one slot mapping. The FIRST
        # attention group is the primary (the zmq lookup authority);
        # every later group gets its own "{ENGINE_NAME}-attn{g}" engine
        # with no lookup pair (the lockstep store + the load-time mask
        # equality checks enforce attn-hit-implies-extra-hit per group).
        self._attn_groups: list[dict] = []
        self._attn_primary_geom: tuple | None = None
        self._attn_block_size: int | None = None
        self._attn_extra_groups: list[tuple[int, int]] = []
        self._attn_extra_engines: list = []
        self._attn_extra_kvcaches: list = []
        self._mamba_layer_names: list[str] = []
        self._idx_layer_names: list[str] = []
        # arc r390: (block_size, head_size, tokens_per_state, dtype) of the
        # compressed idx class -- captured from the first idx layer spec at
        # walk time (the wheel's MLA merge asserts uniform geometry within
        # a group; the cross-group check below fails loud if that ever
        # loosens). Consumed by _init_qsa_idx_engine.
        self._idx_geom: tuple | None = None
        self._mamba_page_size_bytes: int | None = None
        self._mamba_tokens_per_page: int | None = None
        # arc r429: the walked MambaSpecs' state dtypes + cache mode (the
        # identity tag's mamba axis -- see _arc_mamba_note).
        self._mamba_dtypes: list[str] = []
        self._mamba_cache_mode: str | None = None
        self._mamba_group_ids: list[int] = []
        # arc r398: the per-GROUP mamba layer lists (walk order) and the
        # SPEC's padded page bytes captured at classification time -- the
        # register-time pool-view derivation needs the padded value even
        # after the v136b override re-points _mamba_page_size_bytes to the
        # TRUE (content) page. On a padded shared-storage pool (qwen4's
        # HMA wheel: attn+mamba+idx in ONE raw buffer, mamba pages padded
        # 573440 -> 589824) the historical whole-storage
        # [num_blocks, page_bytes] view cannot exist -- see register_kv_caches.
        self._mamba_group_layers: list[list[str]] = []
        self._mamba_page_size_padded: int | None = None
        self._attn_kvcaches: list[torch.Tensor] = []
        self._mamba_kvcaches: list[torch.Tensor] = []
        self.mamba_engine: LMCacheEngine | None = None
        # arc r390: the compressed idx class's engine + registered tensors.
        self._idx_kvcaches: list[torch.Tensor] = []
        self.qsa_idx_engine: LMCacheEngine | None = None
        # llm-scaler v136: scheduler-side mamba lookup client (joint clamp)
        # and worker-side mamba lookup server — a second zmq lookup pair
        # under engine_id f"{rpc_engine_id}-mamba".
        self._mamba_lookup_client = None
        self.mamba_lookup_server = None
        # arc r396: the walk also runs for pure-attention multi-group
        # models (gemma-4 has NO mamba layers, so the has_mamba-only gate
        # below never fired there -- the connector fell back to the dense
        # single-geometry chains and the first real store misaddressed
        # the pool, the r108w wedge). Dense/single-group models keep the
        # legacy skip: the walk sets no bookkeeping there, byte-preserving
        # the certified dense chains.
        _walk_needed = kv_cache_config is not None and (
            getattr(kv_cache_config, "has_mamba_layers", False)
            or len(getattr(kv_cache_config, "kv_cache_groups", [])) > 1
        )
        if _walk_needed:
            from vllm.v1.kv_cache_interface import (
                FullAttentionSpec,
                MLAAttentionSpec,
                MambaSpec,
                SlidingWindowSpec,
                UniformTypeKVCacheSpecs,
            )

            attn_names: list[str] = []
            mamba_names: list[str] = []
            idx_names: list[str] = []
            idx_geom: tuple | None = None
            mamba_group_ids: list[int] = []
            # arc r398: per-group mamba layer lists, parallel to
            # mamba_group_ids (the register-time pool-view derivation walks
            # one region per group).
            mamba_group_layers: list[list[str]] = []
            fa_group_ids: list[int] = []
            # arc r396: the per-GROUP attention census (see the
            # _attn_groups field comment). group_attn_names/geom are
            # per-group accumulators reset for every group iteration.
            attn_groups: list[dict] = []
            group_attn_names: list[str] = []
            group_attn_geom: tuple | None = None
            for g_idx, group in enumerate(_walk_kv_cache_config.kv_cache_groups):
                spec = group.kv_cache_spec
                if isinstance(spec, UniformTypeKVCacheSpecs):
                    # arc r389 (P7.7b): the 0.30 hybrid-manager assembly wraps
                    # each group's spec in UniformTypeKVCacheSpecs, so the raw
                    # isinstance chain below matched NOTHING on qwen4 (the r388
                    # wrapper-blind death: attn_names=[], _mamba_group_idx=None,
                    # the metadata fell back to the dense form and the p628
                    # uniform-row gate walked every raw tensor -> the five-width
                    # raise). Walk the per-layer specs -- the wheel's own
                    # iter_layer_specs() convention -- and classify each layer
                    # on its own spec.
                    group_fa = False
                    group_mamba = False
                    group_mamba_names: list[str] = []
                    group_attn_names = []
                    group_attn_geom = None
                    for layer_name, layer_spec in spec.kv_cache_specs.items():
                        if isinstance(layer_spec, MambaSpec):
                            # Uniform-page-size grouping may split the
                            # recurrent layers across several groups with
                            # identical specs. Merge them into one logical
                            # mamba engine; all groups must share the same
                            # page geometry (GDN + PLE publish the identical
                            # padded geometry via the platform's
                            # max->pad->inject).
                            if self._mamba_page_size_bytes is not None and (
                                self._mamba_page_size_bytes
                                != layer_spec.page_size_bytes
                                or self._mamba_tokens_per_page
                                != layer_spec.block_size
                            ):
                                raise ValueError(
                                    "Mamba groups with differing page geometry "
                                    "are not supported"
                                )
                            self._mamba_page_size_bytes = layer_spec.page_size_bytes
                            self._mamba_page_size_padded = (
                                layer_spec.page_size_bytes
                            )
                            self._mamba_tokens_per_page = layer_spec.block_size
                            _arc_mamba_note(self, layer_spec)
                            mamba_names.append(layer_name)
                            group_mamba_names.append(layer_name)
                            group_mamba = True
                        elif (
                            isinstance(layer_spec, MLAAttentionSpec)
                            and getattr(layer_spec, "tokens_per_state", 1) > 1
                        ):
                            # The compressed QSA search index. MLAAttentionSpec
                            # SUBCLASSES FullAttentionSpec, so this branch MUST
                            # run before the attn classification -- the
                            # 128-wide idx rows must never join
                            # _attn_layer_names or the p628 uniform-row gate
                            # refires on the width mismatch (the exact r388
                            # failure via the corrected walk). The idx
                            # store/retrieve set joins as the third cache
                            # class (r390, the r388b survey answer: no
                            # tolerance mechanism exists and idx states are
                            # not re-derivable on a warm re-hit).
                            idx_names.append(layer_name)
                            _g = (
                                int(layer_spec.block_size),
                                int(layer_spec.head_size),
                                int(layer_spec.tokens_per_state),
                                layer_spec.dtype,
                            )
                            if idx_geom is None:
                                idx_geom = _g
                            elif idx_geom != _g:
                                raise ValueError(
                                    "Compressed idx layers with differing "
                                    f"geometry are not supported: {idx_geom} "
                                    f"vs {_g}"
                                )
                        elif isinstance(
                            layer_spec, (FullAttentionSpec, SlidingWindowSpec)
                        ):
                            attn_names.append(layer_name)
                            group_fa = True
                            # arc r396: per-group census. The packed-path
                            # wrapper mixes spec TYPES (mamba + idx + attn)
                            # but its attention members all come from one
                            # uniform-type bucket, so the first attn
                            # layer's spec geometry describes the group's
                            # attn class exactly.
                            group_attn_names.append(layer_name)
                            if group_attn_geom is None:
                                group_attn_geom = (
                                    int(layer_spec.block_size),
                                    int(layer_spec.num_kv_heads),
                                    int(layer_spec.head_size),
                                    layer_spec.dtype,
                                )
                            if getattr(
                                getattr(layer_spec, "kv_quant_mode", None),
                                "is_turboquant",
                                False,
                            ):
                                self._arc_tq_attn = True
                                if layer_spec.state_content_bytes is not None:
                                    self._arc_tq_slot_bytes = int(
                                        layer_spec.state_content_bytes
                                    )
                                self._arc_tq_page_tokens = int(layer_spec.block_size)
                        # Anything else -- CircularBufferSpec (the raw-key
                        # ring, never a native hash participant) or other
                        # state buckets -- is not a store participant: skip.
                    if group_mamba:
                        mamba_group_ids.append(g_idx)
                        mamba_group_layers.append(list(group_mamba_names))
                    if group_fa:
                        fa_group_ids.append(g_idx)
                        assert group_attn_geom is not None
                        attn_groups.append(
                            {
                                "group_idx": g_idx,
                                "block_size": group_attn_geom[0],
                                "num_kv_heads": group_attn_geom[1],
                                "head_size": group_attn_geom[2],
                                "dtype": group_attn_geom[3],
                                "layer_names": group_attn_names,
                            }
                        )
                elif isinstance(spec, MambaSpec):
                    # Uniform-page-size grouping may split the recurrent
                    # layers across several groups with identical specs.
                    # Merge them into one logical mamba engine; all groups
                    # must share the same page geometry.
                    if self._mamba_page_size_bytes is not None and (
                        self._mamba_page_size_bytes != spec.page_size_bytes
                        or self._mamba_tokens_per_page != spec.block_size
                    ):
                        raise ValueError(
                            "Mamba groups with differing page geometry are "
                            "not supported"
                        )
                    mamba_group_ids.append(g_idx)
                    mamba_names.extend(group.layer_names)
                    mamba_group_layers.append(list(group.layer_names))
                    self._mamba_page_size_bytes = spec.page_size_bytes
                    self._mamba_page_size_padded = spec.page_size_bytes
                    self._mamba_tokens_per_page = spec.block_size
                    _arc_mamba_note(self, spec)
                elif (
                    isinstance(spec, MLAAttentionSpec)
                    and getattr(spec, "tokens_per_state", 1) > 1
                ):
                    # arc r396: the r389 subclass-trap law extended to the
                    # plain-spec branch. MLAAttentionSpec SUBCLASSES
                    # FullAttentionSpec, so the compressed idx class must
                    # be classified BEFORE the attn arm here too or the
                    # 128-width idx rows join _attn_layer_names and the
                    # p628 uniform-row gate refires (the exact r388
                    # failure mode). arc r421 RECORD CORRECTION: the old
                    # "Not exercised by our lanes" claim was wrong --
                    # qwen4's scheduler-side config (upstream v0.30.0's
                    # FLATTENED copy) collapses group 5's wrapper to its
                    # first dict member, an idx MLAAttentionSpec, so the
                    # pre-r421 EngineCore walk took EXACTLY this arm for
                    # all 22 layer names ("compressed idx layers: 22",
                    # fa_group_ids=[]): the whole wrong-slot-plan defect
                    # entered here. With the r421 handoff the scheduler
                    # walk sees the wrapper (the per-layer arm above);
                    # a plain idx group taking this arm stays correct by
                    # the same r390 machinery.
                    idx_names.extend(group.layer_names)
                    _g = (
                        int(spec.block_size),
                        int(spec.head_size),
                        int(spec.tokens_per_state),
                        spec.dtype,
                    )
                    if idx_geom is None:
                        idx_geom = _g
                    elif idx_geom != _g:
                        raise ValueError(
                            "Compressed idx layers with differing geometry "
                            f"are not supported: {idx_geom} vs {_g}"
                        )
                elif isinstance(spec, (FullAttentionSpec, SlidingWindowSpec)):
                    attn_names.extend(group.layer_names)
                    fa_group_ids.append(g_idx)
                    # arc r396: the per-group census for plain-spec groups
                    # (gemma-4's six attention groups land here -- the
                    # group spec IS the per-layer spec).
                    attn_groups.append(
                        {
                            "group_idx": g_idx,
                            "block_size": int(spec.block_size),
                            "num_kv_heads": int(spec.num_kv_heads),
                            "head_size": int(spec.head_size),
                            "dtype": spec.dtype,
                            "layer_names": list(group.layer_names),
                        }
                    )
                    # arc p614: the spec's own geometry is the allocator's
                    # source of truth (state_content_bytes = the preset's
                    # slot_size_aligned; block_size = the manager PAGE in
                    # tokens); cross-check the view against it and remember
                    # the page size -- the per-layer pool view arrives in
                    # 128-token KERNEL blocks (create_kv_cache_views
                    # subdivision; dense pages per the block-stride assert)
                    # and the view branch below merges them back to page
                    # granularity for lmcache.
                    if getattr(
                        getattr(spec, "kv_quant_mode", None), "is_turboquant", False
                    ):
                        self._arc_tq_attn = True
                        if spec.state_content_bytes is not None:
                            self._arc_tq_slot_bytes = int(spec.state_content_bytes)
                        self._arc_tq_page_tokens = int(spec.block_size)
            self._mamba_group_ids = mamba_group_ids
            self._mamba_group_layers = mamba_group_layers
            self._mamba_layer_names = mamba_names
            if mamba_group_ids:
                self._mamba_group_idx = mamba_group_ids[0]
            # arc r396: the primary engine covers the FIRST attention
            # group ONLY -- every existing _attn_layer_names consumer
            # (the scheduler metadata's layer count, the register's
            # primary views, the p628 gate) must describe the PRIMARY
            # engine's object, and the extras carry their own groups.
            # Single-attn-group lanes (qwen4) are unchanged: the primary
            # IS the whole attention class.
            self._attn_groups = attn_groups
            self._attn_layer_names = (
                attn_groups[0]["layer_names"]
                if attn_groups
                else attn_names
            )
            if attn_groups:
                _pg = attn_groups[0]
                self._attn_primary_geom = (
                    _pg["num_kv_heads"],
                    _pg["head_size"],
                )
                self._attn_block_size = _pg["block_size"]
                self._attn_extra_groups = [
                    (g["group_idx"], g["block_size"])
                    for g in attn_groups[1:]
                ]
            self._idx_layer_names = idx_names
            self._idx_geom = idx_geom
            if idx_names:
                _bs, _hs, _tps, _dt = idx_geom  # type: ignore[misc]
                logger.info(
                    "LMCache compressed idx layers: %d (third cache class; "
                    "block=%d head=%d tokens_per_state=%d dtype=%s)",
                    len(idx_names),
                    _bs,
                    _hs,
                    _tps,
                    _dt,
                )
            # llm-scaler LMC fix (2026-10-09): the full-attention group is
            # NOT necessarily group 0 — this fork's hybrid layout orders the
            # mamba groups first (fa_gidxs=[3], mamba_gidxs=[0,1,2]). The
            # attn slot mapping must index the ATTN group's table; group 0
            # is a mamba table, and slots derived from it point the store
            # and load at mamba-page locations in the attn pool.
            if fa_group_ids:
                self._fa_group_idx = fa_group_ids[0]
            if self._mamba_group_idx is not None:
                # Recurrent state is only valid on page boundaries: the
                # chunk size MUST equal the (aligned) tokens per page.
                if config.chunk_size != self._mamba_tokens_per_page:
                    logger.info(
                        "Hybrid model: forcing lmcache chunk_size %d -> %d "
                        "(mamba tokens_per_page)",
                        config.chunk_size,
                        self._mamba_tokens_per_page,
                    )
                    config.chunk_size = self._mamba_tokens_per_page
                if config.use_layerwise or config.enable_blending:
                    logger.warning(
                        "Hybrid models do not support layerwise/blending "
                        "LMCache paths yet; disabling for correctness."
                    )
                    config.use_layerwise = False
                    config.enable_blending = False
                logger.info(
                    "LMCache hybrid mode: attn layers=%d mamba layers=%d "
                    "(fa_gidx=%d fa_gidxs=%s mamba_gidxs=%s page_bytes=%d "
                    "tpp=%d)",
                    len(self._attn_layer_names),
                    len(self._mamba_layer_names),
                    self._fa_group_idx,
                    fa_group_ids,
                    self._mamba_group_ids,
                    self._mamba_page_size_bytes,
                    self._mamba_tokens_per_page,
                )
            # arc r396: the chunk LCM law, fail-loud at boot. Every
            # attention group's table is addressed as
            # block_id * group_block_size + off, and lmcache stores/
            # retrieves chunk-aligned token spans -- a chunk that is not
            # a multiple of EVERY group's block size would silently
            # shrink the misaligned groups' stored pages (upstream's
            # gemma halving class: "stored 440 KiB/token where the
            # model's own geometry says 880, the retrieved KV decoded
            # to garbage", SILENT because every chunk divides cleanly).
            # The mamba forcing above runs first (qwen4: chunk
            # 1024 -> 1152 == the attn group's aligned block), so this
            # check sees the final chunk.
            for _ag in attn_groups:
                if config.chunk_size % int(_ag["block_size"]) != 0:
                    raise ValueError(
                        "arc r396: lmcache chunk_size "
                        f"{config.chunk_size} is not a multiple of "
                        f"attention group {_ag['group_idx']}'s block "
                        f"size {_ag['block_size']} -- the chunk LCM law "
                        "blocks the mixed-geometry chunk-shrink class; "
                        "set the chunk to a common multiple of every "
                        "attention group's block size"
                    )
            if len(attn_groups) > 1:
                # The layerwise/blending paths know one attn engine; the
                # extras ride the paged lag/immediate chains only.
                if config.use_layerwise or config.enable_blending:
                    logger.warning(
                        "Multi-group attention models do not support "
                        "layerwise/blending LMCache paths yet; disabling "
                        "for correctness."
                    )
                    config.use_layerwise = False
                    config.enable_blending = False
                logger.info(
                    "LMCache multi-group attention: %d groups, primary "
                    "g=%d bs=%d kvh=%d hs=%d dtype=%s (%d layers), "
                    "extras=%s",
                    len(attn_groups),
                    attn_groups[0]["group_idx"],
                    attn_groups[0]["block_size"],
                    attn_groups[0]["num_kv_heads"],
                    attn_groups[0]["head_size"],
                    attn_groups[0]["dtype"],
                    len(attn_groups[0]["layer_names"]),
                    self._attn_extra_groups,
                )
            # arc r421: the wrong-slot-plan regression gate. idx layers
            # classified with NO full-attention group and NO wrapper left
            # in the walked config can only mean the scheduler-side walk
            # consumed upstream v0.30.0's FLATTENED copy and the worker
            # handoff never arrived (the exact pre-r421 EngineCore state:
            # "compressed idx layers: 22", fa_group_ids=[] -> every
            # attention store/load addressed the MAMBA group-0 tracker
            # table). Fail loud at boot, never at the first store.
            if (
                role == KVConnectorRole.SCHEDULER
                and idx_names
                and not fa_group_ids
                and not any(
                    isinstance(g.kv_cache_spec, UniformTypeKVCacheSpecs)
                    for g in _walk_kv_cache_config.kv_cache_groups
                )
            ):
                raise ValueError(
                    "arc r421: LMCache scheduler-role walk classified "
                    f"{len(idx_names)} idx layers but NO full-attention "
                    "group, and the walked config holds no "
                    "UniformTypeKVCacheSpecs wrapper -- the walk consumed "
                    "the FLATTENED scheduler kv_cache_config and the "
                    f"worker-config handoff ({_ARC_WORKER_CONFIG_ATTR} "
                    "from patches/sched_kv_config_handoff.py) never "
                    "arrived. Every attention store/load would use the "
                    "MAMBA group-0 slot plan (the r420 wrong-slot-plan "
                    "defect). Fix the wheel hook; do not run this lane."
                )
            if role == KVConnectorRole.SCHEDULER:
                logger.info(
                    "LMCache scheduler walk source=%s (fa_gidx=%d "
                    "fa_gidxs=%s idx_layers=%d)",
                    _arc_walk_source,
                    self._fa_group_idx,
                    fa_group_ids,
                    len(idx_names),
                )

        # arc r429: compose the engine identity tag in BOTH roles from the
        # launch config + this role's walk of the SAME worker KVCacheConfig
        # (the r421 handoff) -- the scheduler's lookup keys and the
        # worker's store/retrieve keys are one string by construction.
        self._arc_kv_tag = _arc_kv_tag_compose(
            vllm_config,
            attn_groups=self._attn_groups,
            idx_layers=len(self._idx_layer_names),
            idx_geom=self._idx_geom,
            mamba_page_bytes=self._mamba_page_size_bytes,
            mamba_tpp=self._mamba_tokens_per_page,
            mamba_dtypes=self._mamba_dtypes,
            mamba_cache_mode=self._mamba_cache_mode,
        )
        _kvtag_facts = _ARC_KV_TAG_STATE["facts"]
        logger.info(
            "[kvtag] role=%s sig=%s walk=%s cache_dtype=%s model_dtype=%s "
            "attn_groups=%d idx_layers=%d mamba=%d",
            "scheduler" if role == KVConnectorRole.SCHEDULER else "worker",
            _ARC_KV_TAG_STATE["sig"] or "none",
            (_arc_walk_source if _walk_needed else "none"),
            _kvtag_facts.get("cache_dtype"),
            _kvtag_facts.get("model_dtype"),
            _kvtag_facts.get("attn_groups", 0),
            _kvtag_facts.get("idx_layers", 0),
            _kvtag_facts.get("mamba", 0),
        )

        self.async_loading = config.enable_async_loading
        self.layerwise_retrievers: list[Generator[torch.Tensor | None, None, None]] = []
        self._stats_monitor = LMCStatsMonitor.GetOrCreate()
        if role == KVConnectorRole.SCHEDULER:
            # 0.5.5 factory convention: (config, metadata, engine=None). The
            # scheduler metadata only needs the rpc identity (engine_id) and
            # world topology for the zmq lookup transport; kv_shape is not
            # consumed on this side but is filled in for consistency.
            model_config = vllm_config.model_config
            parallel_config = vllm_config.parallel_config
            # arc r429 (F7): the shared lane resolver -- the packed-row
            # uint8 for the MX / turboquant_* names (vLLM's own resolver
            # raises on them), vLLM's resolver otherwise. The worker-side
            # engine builder already took the packed branch, so the
            # scheduler metadata now names the dtype the engines register.
            kv_dtype = _arc_kv_storage_dtype(
                vllm_config.cache_config.cache_dtype, model_config.dtype
            )
            if self._attn_layer_names or self._mamba_group_idx is not None:
                # The walk ran: the lookup pair's metadata must mirror the
                # PRIMARY engine's kv_shape (chain hashes match it), so the
                # layer count is the primary group's and the geometry is
                # the primary group's spec (on single-group hybrids this
                # equals the model_config values the old code read).
                sched_num_layer = len(self._attn_layer_names)
            else:
                sched_num_layer = model_config.get_num_layers(parallel_config) + _calculate_mtp_layers(vllm_config, model_config)
            # arc r396: primary-group geometry when the walk recorded it;
            # model_config otherwise (the dense fallback, unchanged).
            if self._attn_primary_geom is not None:
                _sched_kvh, _sched_hs = self._attn_primary_geom
            else:
                _sched_kvh = model_config.get_num_kv_heads(parallel_config)
                _sched_hs = model_config.get_head_size()
            rpc_engine_id, kv_connector_extra = _get_rpc_identity(vllm_config)
            scheduler_metadata = LMCacheEngineMetadata(
                model_name=model_config.model,
                world_size=parallel_config.world_size,
                local_world_size=parallel_config.world_size,
                worker_id=parallel_config.rank,
                local_worker_id=parallel_config.rank,
                kv_dtype=kv_dtype,
                kv_shape=(
                    sched_num_layer,
                    2,
                    config.chunk_size,
                    _sched_kvh,
                    _sched_hs,
                ),
                use_mla=mla_enabled(model_config),
                role="vllm",
                served_model_name=model_config.served_model_name,
                chunk_size=config.chunk_size,
                engine_id=rpc_engine_id,
                kv_connector_extra_config=kv_connector_extra,
            )
            self.lookup_client = LookupClientFactory.create_lookup_client(
                config, scheduler_metadata, None
            )
            # llm-scaler v136: scheduler-side half of the mamba lookup
            # pair. Same zmq topology as the attn pair, addressed by the
            # mamba engine_id; sync flavor + tpp chunking to mirror the
            # worker's mamba engine exactly (chain hashes must match).
            if self._mamba_group_idx is not None:
                import copy as _copy

                mamba_sched_cfg = _copy.deepcopy(config)
                mamba_sched_cfg.enable_async_loading = False
                mamba_sched_cfg.chunk_size = self._mamba_tokens_per_page
                mamba_sched_metadata = LMCacheEngineMetadata(
                    model_name=model_config.model,
                    world_size=parallel_config.world_size,
                    local_world_size=parallel_config.world_size,
                    worker_id=parallel_config.rank,
                    local_worker_id=parallel_config.rank,
                    kv_dtype=torch.uint8,
                    kv_shape=(
                        1,
                        1,
                        self._mamba_tokens_per_page,
                        max(
                            1,
                            -(
                                -self._mamba_page_size_bytes
                                * len(self._mamba_layer_names)
                                // self._mamba_tokens_per_page
                            ),
                        ),
                        1,
                    ),
                    use_mla=False,
                    role="vllm",
                    served_model_name=model_config.served_model_name,
                    chunk_size=self._mamba_tokens_per_page,
                    engine_id=f"{rpc_engine_id}-mamba",
                    kv_connector_extra_config=kv_connector_extra,
                )
                self._mamba_lookup_client = (
                    LookupClientFactory.create_lookup_client(
                        mamba_sched_cfg, mamba_sched_metadata, None
                    )
                )
            self._unfinished_requests: dict[str, Request] = {}
            self._lookup_requests_in_step: list[str] = []
            # llm-scaler v136: ids of mamba boundary lookups fired this
            # round; drained into LMCacheConnectorMetadata for the worker's
            # unpin mirror.
            self._mamba_lookup_ids: list[str] = []
            self.lmcache_engine = None
        else:
            self.lmcache_engine = _init_lmcache_engine(
                config,
                vllm_config,
                num_layers_override=(
                    # `is not None`: the mamba group index can be 0, which is
                    # falsy but must still select the hybrid path. arc
                    # r396: widened to the walk-ran condition -- a
                    # pure-attention multi-group model (gemma-4) has no
                    # mamba group, but its primary engine still covers
                    # only the primary group's layers.
                    len(self._attn_layer_names)
                    if (self._attn_layer_names or self._mamba_group_idx is not None)
                    else None
                ),
                # arc r396: the primary group's spec geometry when the
                # walk recorded it (gemma-4: the sliding group's kvh/256;
                # model_config's global get_head_size() publishes one
                # head size for a two-head-size model). Single-group
                # lanes: the overrides equal the model_config values the
                # engine would have read anyway.
                num_kv_heads_override=(
                    self._attn_primary_geom[0]
                    if self._attn_primary_geom is not None
                    else None
                ),
                head_size_override=(
                    self._attn_primary_geom[1]
                    if self._attn_primary_geom is not None
                    else None
                ),
            )
            if self._mamba_group_idx is not None:
                assert self._mamba_page_size_bytes is not None
                self.mamba_engine = _init_mamba_engine(
                    config,
                    vllm_config,
                    self._mamba_page_size_bytes,
                    self._mamba_tokens_per_page,
                    num_groups=len(self._mamba_group_ids),
                    num_layers=len(self._mamba_layer_names),
                )
            if self._idx_layer_names and self._idx_geom is not None:
                # arc r390: build the third-class engine. Needs the main
                # engine's metadata (already built above) for the pool
                # ratio. Geometry from the walk's spec capture; the
                # register-time dtype-true override below re-points every
                # consumer if the registered tensors disagree (the v136b
                # lesson: spec constants can lie about dtype-true bytes).
                assert self.lmcache_engine is not None
                _ibs, _ihs, _itps, _idt = self._idx_geom
                _kv_shape = tuple(self.lmcache_engine.metadata.kv_shape)
                _kv_dtype = self.lmcache_engine.metadata.kv_dtype
                # r393: torch.dtype carries NO element_size() on this wheel
                # (the r392 cell-A boot death: metadata.kv_dtype is
                # torch.uint8 -- the fp8-KV storage dtype under the r370
                # posture -- and the old hasattr(element_size) guard tripped
                # as designed). itemsize is the probe-proven dtype int
                # attribute on torch 2.13.0+xpu (uint8=1, bfloat16=2,
                # float8_e4m3fn=1, probed on the p74j image before this
                # fix shipped).
                if not hasattr(_kv_dtype, "itemsize"):
                    raise ValueError(
                        "arc r390: cannot size the idx pool: the main "
                        f"engine kv_dtype {_kv_dtype!r} carries no "
                        "itemsize"
                    )
                _attn_chunk_bytes = int(_kv_dtype.itemsize)
                for _d in _kv_shape:
                    _attn_chunk_bytes *= int(_d)
                self.qsa_idx_engine = _init_qsa_idx_engine(
                    config,
                    vllm_config,
                    num_layers=len(self._idx_layer_names),
                    block_size=_ibs,
                    chunk_size=config.chunk_size,
                    compress_ratio=_itps,
                    width_elems=_ihs,
                    row_bytes=int(_ihs * _idt.itemsize),
                    attn_chunk_bytes=_attn_chunk_bytes,
                )

            # arc r396: one engine per EXTRA attention group (gemma-4's
            # six-group assembly -> five extras). Each is a full
            # attention engine over its OWN group's layers and geometry,
            # named "{ENGINE_NAME}-attn{g}" (the mamba/qsa_idx multi-
            # engine precedent); no lookup server/pair is created for
            # extras -- the primary engine is the lookup authority and
            # the lockstep store + the load-time mask equality checks
            # enforce attn-hit-implies-extra-hit per group.
            self._attn_extra_engines = []
            for _xg in self._attn_groups[1:]:
                _xeng = _init_lmcache_engine(
                    config,
                    vllm_config,
                    num_layers_override=len(_xg["layer_names"]),
                    engine_name=f"{ENGINE_NAME}-attn{_xg['group_idx']}",
                    num_kv_heads_override=_xg["num_kv_heads"],
                    head_size_override=_xg["head_size"],
                )
                self._attn_extra_engines.append((_xg, _xeng))
                logger.info(
                    "LMCache attn extra engine built: g=%d bs=%d kvh=%d "
                    "hs=%d dtype=%s (%d layers)",
                    _xg["group_idx"],
                    _xg["block_size"],
                    _xg["num_kv_heads"],
                    _xg["head_size"],
                    _xg["dtype"],
                    len(_xg["layer_names"]),
                )

            self.use_layerwise = config.use_layerwise
            self.enable_blending = config.enable_blending

            if self.enable_blending:
                self.blender = LMCBlenderBuilder.get_or_create(
                    ENGINE_NAME,
                    self.lmcache_engine,
                    self.lmcache_engine.gpu_connector,
                    config,
                )

            # Create lookup server using factory (0.5.5 convention:
            # engine, engine.metadata)
            assert self.lmcache_engine is not None
            self.lookup_server = LookupClientFactory.create_lookup_server(
                self.lmcache_engine, self.lmcache_engine.metadata
            )
            # llm-scaler v136: dedicated sync lookup server for the mamba
            # engine; the scheduler-side joint clamp queries this pair
            # under engine_id f"{rpc_engine_id}-mamba".
            if self.mamba_engine is not None:
                self.mamba_lookup_server = (
                    LookupClientFactory.create_lookup_server(
                        self.mamba_engine, self.mamba_engine.metadata
                    )
                )

            # 0.5.5 convention: (engine, worker_id)
            self.offload_server = ZMQOffloadServer(
                self.lmcache_engine,
                get_tensor_model_parallel_rank(),
            )

            # In case of MLA, the lookup server is only created on worker 0
            if self.async_loading and self.lookup_server is not None:
                assert isinstance(self.lookup_server, LMCacheAsyncLookupServer)
                self.lmcache_engine.post_init(async_lookup_server=self.lookup_server)

        self.kv_caches: dict[str, torch.Tensor] = {}

        self._block_size = vllm_config.cache_config.block_size

        # request_id -> (vllm cached tokens, lmcache cached tokens)
        self.load_specs: dict[str, LoadSpec] = {}

        self.kv_cache_manager: KVCacheManager | None = None

        # request_id -> full_token_ids
        self._request_trackers: dict[str, RequestTracker] = {}

        # llm-scaler v133 (async-gate fix, 2026-10-09): route external
        # loads through the fork scheduler's WAITING_FOR_REMOTE_KS
        # handshake — the load runs in a dedicated no-forward engine step
        # (kv_connector_no_forward -> start_load_kv), get_finished reports
        # completion, and only then does the scheduler schedule the
        # forward. This kills the load/forward race where the forward
        # consumed zero pages before the (byte-perfect) load landed one
        # step later. Scheduler-side: pending gate set + staged load metas.
        # Worker-side: completed-load req ids + load-error blocks.
        self._lmc_async_pending: set[str] = set()
        self._lmc_async_load_metas: dict[str, ReqMeta] = {}
        self._lmc_async_loaded: set[str] = set()
        self._lmc_load_error_blocks: set[int] = set()

        # Whether to discard partial chunks
        self._discard_partial_chunks = (
            vllm_config.kv_transfer_config.get_from_extra_config(
                "discard_partial_chunks", False
            )
            or not config.save_unfull_chunk
        )

        self._lmcache_chunk_size = config.chunk_size
        self._save_decode_cache = config.save_decode_cache

        self.skip_last_n_tokens = vllm_config.kv_transfer_config.get_from_extra_config(
            "skip_last_n_tokens", 0
        )

        self.num_layers = vllm_config.model_config.get_num_layers(
            vllm_config.parallel_config
        )
        self.current_layer = 0

        self.force_skip_save = bool(os.environ.get("LMCACHE_FORCE_SKIP_SAVE", False))

        self._requests_priority: dict[str, int] = {}

        # TODO(baoloongmao): Internal api server & plugin framework support
        # dp > 1
        if (
            vllm_config.parallel_config.data_parallel_size_local == 1
            or vllm_config.parallel_config.data_parallel_rank_local == 0
        ):
            # Start internal API server if enabled
            # The enabled check is in the InternalAPIServer constructor.
            # 0.5.5's InternalAPIServer expects an LMCacheManager rather than
            # the connector; these are auxiliary services, so any mismatch
            # degrades to disabled instead of failing the engine.
            self.api_server = None
            self.plugin_launcher = None
            try:
                self.api_server = InternalAPIServer(self)
                self.api_server.start()
            except Exception:
                logger.warning(
                    "InternalAPIServer unavailable on this lmcache version; "
                    "continuing without it",
                    exc_info=True,
                )
                self.api_server = None
            try:
                # Launch plugins
                self.plugin_launcher = RuntimePluginLauncher(
                    self.config,
                    role,
                    self.worker_count,
                    -1
                    if self.lmcache_engine is None  # scheduler side
                    else self.lmcache_engine.metadata.worker_id,
                )
                self.plugin_launcher.launch_plugins()
            except Exception:
                logger.warning(
                    "RuntimePluginLauncher unavailable; continuing without it",
                    exc_info=True,
                )
                self.plugin_launcher = None
        else:
            self.api_server = None  # type: ignore[assignment]
            self.plugin_launcher = None  # type: ignore[assignment]
        logger.info(
            "LMCache initialized for role %s with version %s, "
            "vllm version %s, lmcache cache_engine metadata: %s",
            role,
            utils.get_version(),
            VLLM_VERSION,
            getattr(self.lmcache_engine, "metadata", None),
        )

    def get_inference_info(self) -> dict:
        """Get inference information including vLLM config and related details.

        Returns:
            dict: Dictionary containing inference information
        """
        # Get vLLM config information
        vllm_config = self._vllm_config

        # Use vLLM config's string representation and add specific configs
        inference_info = {
            "vllm_version": VLLM_VERSION,
            "lmcache_version": utils.get_version(),
            "vllm_config": str(vllm_config),
            "model_config": {
                "model": getattr(vllm_config.model_config, "model", None),
                "dtype": str(getattr(vllm_config.model_config, "dtype", None)),
                "max_model_len": getattr(
                    vllm_config.model_config, "max_model_len", None
                ),
                "vocab_size": vllm_config.model_config.get_vocab_size(),
                "num_layers": getattr(
                    vllm_config.model_config, "get_num_layers", lambda _: None
                )(vllm_config.parallel_config),
                "num_attention_heads": getattr(
                    vllm_config.model_config, "get_num_attention_heads", lambda _: None
                )(vllm_config.parallel_config),
                "num_kv_heads": getattr(
                    vllm_config.model_config, "get_num_kv_heads", lambda _: None
                )(vllm_config.parallel_config),
                "head_size": getattr(
                    vllm_config.model_config, "get_head_size", lambda: None
                )(),
            },
            "cache_config": {
                "block_size": getattr(vllm_config.cache_config, "block_size", None),
                "cache_dtype": str(
                    getattr(vllm_config.cache_config, "cache_dtype", None)
                ),
                "gpu_memory_utilization": getattr(
                    vllm_config.cache_config, "gpu_memory_utilization", None
                ),
            },
        }

        return inference_info

    def get_inference_version(self) -> str:
        """Get vLLM version information.

        Returns:
            str: vLLM version string
        """
        return VLLM_VERSION

    @_lmcache_nvtx_annotate
    def _init_kv_caches_from_forward_context(self, forward_context: "ForwardContext"):
        for layer_name in forward_context.no_compile_layers:
            attn_layer = forward_context.no_compile_layers[layer_name]
            if not hasattr(attn_layer, "kv_cache"):
                logger.debug("The layer %s does not have kv_cache, skip it", layer_name)
                continue

            if layer_name not in self.kv_caches:
                self.kv_caches[layer_name] = attn_layer.kv_cache

    ####################
    # Worker side APIs
    ####################
    def _arc_attn_pool_view(self, t: torch.Tensor) -> torch.Tensor:
        # arc p614 (2026-11-02): TurboQuant packed pool -- checked FIRST
        # because @TP2 H_kv == 2, so the TQ pool (NB, H_kv=2, N, slot)
        # also satisfies the r43 fp8 guard (shape[1] == 2) below and the
        # fp8 branch would swallow it (the L1 debug-boot finding: the
        # accidental view was byte-correct but 128-token-granular, and
        # the kit detector's BS >= 256 bound rejected it -- the
        # "unsupported kv_caches structure" storm of
        # results/2026-11-02-p65-tq4-ab and the first p614c1 leg). Under
        # any turboquant_* dtype the attn pool per layer is a uint8
        # LBNHC view (NB, H_kv, N, slot_bytes): the packed [key|value]
        # slot lives INSIDE the last axis and there is no K/V axis.
        # LBNHC physical order is (B, N, H, C): permute(0,2,1,3) of the
        # logical (B, H, N, C) pool IS the physical order, so the
        # per-(block, token) row of H_kv*slot bytes is contiguous and
        # the 5-D reshape is a zero-copy view (NB_pages, N, 1, TWO=2,
        # HS=row//2) that reuses the SAME NL_X_NB_BS_NH_TWO_HS detector
        # + torch-baseline transfer branch as the fp8 path (per-token
        # contiguous row of TWO*HS elements; slot_size_aligned is even
        # by construction, so the row always splits exactly; HS = row//2
        # derived at runtime -- live head 256 / H_kv 2 per rank @TP2 ->
        # slot 262 -> HS 262 for 4bit_nc; every preset clears the
        # detector's HS >= 128 guard). The per-layer pool arrives as
        # 128-token KERNEL blocks (create_kv_cache_views subdivides
        # dense pages for the TQ kernel; live shape (6500, 2, 128, 262),
        # strides (67072, 262, 524, 1) -- L1 debug boot 2026-11-02), and
        # the kit detector's BS >= 256 bound rejects a 128-token block
        # face, so merge the kernel blocks back to manager-PAGE
        # granularity (13 x 128 = 1664 here) before handing lmcache the
        # view -- a zero-copy reshape of the contiguous permuted tensor,
        # and exactly the page geometry the engine's chunked KV_2LTD
        # objs use. A non-contiguous permute (layout drift) refuses
        # loudly rather than reshaping a silent copy. fp8/fp16 postures
        # never enter (flag gate) and keep the untouched r43 branch.
        if (
            self._arc_tq_attn
            and t.dim() == 4
            and t.dtype == torch.uint8
            and (
                self._arc_tq_slot_bytes == 0
                or int(t.shape[3]) == self._arc_tq_slot_bytes
            )
        ):
            nb, h_kv, n, c = (int(x) for x in t.shape)
            row = h_kv * c
            if row % 2 == 0:
                permuted = t.permute(0, 2, 1, 3)
                if not permuted.is_contiguous():
                    raise ValueError(
                        "arc p614: TurboQuant pool is not LBNHC-contiguous "
                        f"(shape {tuple(t.shape)}, strides {tuple(t.stride())})"
                        " -- refusing to reshape a copy"
                    )
                page_n = self._arc_tq_page_tokens
                if (
                    page_n > n
                    and page_n % n == 0
                    and (nb * n) % page_n == 0
                ):
                    return permuted.reshape(
                        nb * n // page_n, page_n, 1, 2, row // 2
                    )
                return permuted.reshape(nb, n, 1, 2, row // 2)
        # arc r43 (2026-10-29): this engine's hybrid FA-XPU pool is a single
        # stacked (num_blocks, 2=K/V, block_size, kv_heads*head_size) tensor
        # whose PHYSICAL order is (num_blocks, block_size tokens, K/V,
        # kvdim) -- per-token K/V interleaving, strides (2*bs*kvd, kvd,
        # 2*kvd, 1). The raw rank-4 pool lands on lmcache's fused-CS
        # branch, whose slot model counts K/V as separate slot units and
        # folds every page P onto page P//2 (the N4-class warm re-hit
        # integrity break, root-caused this leg). permute(0,2,1,3) of this
        # non-contiguous pool IS contiguous in (NB, BS, K/V, kvdim) order,
        # so the 5-D reshape below is a zero-copy view (same storage, same
        # data_ptr) that the arc detector override (kit file
        # lmcint/lmc_kvfmt_detector.py) maps to NL_X_NB_BS_NH_TWO_HS:
        # slot s -> block s//BS, within token two*HS + hs. Byte-true.
        if t.dim() == 4 and int(t.shape[1]) == 2:
            # arc r396: the p614 TQ branch's layout-drift law, extended to
            # the r43 branch. The permute of the interleaved pool IS
            # contiguous on every proven lane (strides (2*bs*kvd, 2*kvd,
            # kvd, 1)), but reshape of a NON-contiguous permute silently
            # COPIES -- the store would write the copy and never reach the
            # pool (the silent no-op class). A padded page_size_padded
            # pool (the heterogeneous-align class the gemma lane rides)
            # or any layout drift must refuse loudly at register, not
            # corrupt silently at request time.
            _perm = t.permute(0, 2, 1, 3)
            if not _perm.is_contiguous():
                raise ValueError(
                    "arc r396: attn pool view permute is not contiguous "
                    f"(shape {tuple(t.shape)}, strides {tuple(t.stride())})"
                    " -- refusing to reshape a silent copy (a store would "
                    "never reach the pool)"
                )
            return _perm.reshape(
                int(t.shape[0]), int(t.shape[2]), 1, 2, int(t.shape[3])
            )
        # arc r431 (2026-12-17): the multi-head MX-packed LBNHC pool class
        # (the gemma lane's launch-2 boot conviction, 2026-12-17T02:22:23Z).
        # The m8g face's attn pools are uint8 (NB, H_kv, BS, slot) with
        # H_kv >= 3 per rank (the live announce: the primary + g1-g4
        # bs=64 kvh=8 hs=256 -> slot 528, 2239 blocks, strides (270336,
        # 528, 4224, 1) -- head-MINOR token-major inside each block, the
        # p614 LBNHC physical order, so permute(0,2,1,3) IS contiguous).
        # No prior branch recognizes the class: the TQ branch is flag-gated
        # off, the r43 guard wants H_kv == 2 (the g5 pool keeps its proven
        # r43 path), and the r410 FA2 guard wants H_kv == 1 -- so the
        # launch-2 primary register hit the r410 fail-loud refusal. The
        # byte-true view is the p614 law at multi-head: the per-(block,
        # token) row of H_kv*slot bytes is contiguous, and the row split
        # carries HALVES, not K/V (_init_lmcache_engine's MX branch builds
        # exactly kv_shape (L, TWO=2, chunk, 1, H_kv*slot//2) from the same
        # num_kv_heads_override -- the r248 triad law: metadata row ==
        # view row, both H_kv*slot B/token; store/load stay symmetric =>
        # byte-true roundtrip, the r396 gemma-twohead precedent generalized
        # from H_kv=2). Proofs at register (the r396 law, view form): the
        # permute-contiguity refusal (reshape of a NON-contiguous permute
        # silently copies -- a store would write the copy and never reach
        # the pool) plus the data_ptr identity + the stride triple. uint8 +
        # even slot >= 256 bounds mirror the r410 guard; every certified
        # lane's pool class is disjoint (fp8/fp16 dense pools are not
        # uint8; H_kv == 2 keeps r43; H_kv == 1 keeps r410), so this adds
        # a class without moving any proven lane.
        if (
            t.dim() == 4
            and t.dtype == torch.uint8
            and int(t.shape[1]) >= 3
            and int(t.shape[3]) >= 256
            and int(t.shape[3]) % 2 == 0
        ):
            _nb, _nh, _bs, _slot = (int(x) for x in t.shape)
            _row = _nh * _slot
            _perm = t.permute(0, 2, 1, 3)
            if not _perm.is_contiguous():
                raise ValueError(
                    "arc r431: multi-head MX attn pool permute is not "
                    "LBNHC-contiguous "
                    f"(shape {tuple(t.shape)}, strides {tuple(t.stride())})"
                    " -- refusing to reshape a silent copy (a store would "
                    "never reach the pool)"
                )
            _view = _perm.reshape(_nb, _bs, 1, 2, _row // 2)
            _vs = _view.stride()
            if (
                _view.data_ptr() != t.data_ptr()
                or int(_vs[4]) != 1
                or int(_vs[3]) != _row // 2
                or int(_vs[1]) != _row
            ):
                raise ValueError(
                    "arc r431: multi-head MX attn pool view is not "
                    "byte-true "
                    f"(shape {tuple(t.shape)}, strides {tuple(t.stride())}"
                    f" -> view strides {tuple(_vs)}, data_ptr "
                    f"{_view.data_ptr()} != {t.data_ptr()}) -- refusing to "
                    "register LMCache over a layout-wrong pool (the "
                    "r394f/r409b salad class)"
                )
            return _view
        # arc r410 (2026-12-10): the FlashAttention wrapper pool class (the
        # qwen4 lane's eighth-defect fix). The wheel's FlashAttentionImpl
        # hands its kernel a pool of shape [num_blocks, num_kv_heads,
        # block_size, 2 * head_size] (flash_attn.py:1184 -- the docstring
        # the r409b banked geometry matches exactly: (301, 1, 1152, 512)
        # uint8, strides (6893568, 512, 512, 1)) and splits the row as
        # kv_cache.transpose(1, 2).split(head_size, dim=-1) -> key FIRST,
        # value SECOND (flash_attn.py:1233 the attention read side, :1454
        # the reshape_and_cache_flash write side -- the definitive K/V byte
        # order, both directions). At TP2 num_kv_heads == 1, so the raw
        # pool is (NB, 1, BS, 2*HS) and BOTH prior branches reject it (the
        # r43 guard wants shape[1] == 2; the TQ branch is flag-gated off on
        # this lane) -- the old silent fall-through handed the RAW pool to
        # stock discovery -> NL_X_NB_BS_NH_CS, a transfer self-consistent
        # over an addressing the engine never reads: every mechanical load
        # instrument green, the served record multilingual salad (the
        # r409b live conviction, results/2026-12-10-p77-r409b-lmc-probe).
        # The byte-true view: unflatten the pair row (a pure view op on a
        # stride-1 axis) then park the singleton head axis third --
        # (NB, 1, BS, 2, HS) -> permute(0, 2, 1, 3, 4) -> (NB, BS, 1,
        # TWO=2, HS): element (P, N, 0, two, hs) addresses byte P*stride0 +
        # N*row + two*HS + hs, exactly the kernel's own [K(HS) | V(HS)]
        # slot row. Two register-time proofs (the r396 law, view form):
        # data_ptr identity -- a silent unflatten/permute copy can never
        # pass it -- and the stride triple (the pair-row addressing).
        # Non-contiguity is EXPECTED here: the FA2 wrapper aliases ONE
        # BLNHC backing across all 11 attn layers (per-layer bases 589,824
        # B apart, page stride the wrapper group's full pitch 6,893,568),
        # so the r410 guard in the kit detector (lmc_kvfmt_detector.py)
        # admits exactly this strided class and the r43 shadow transfer
        # (lmc_twohs_transfer.py) moves rows through advanced indexing --
        # stride-true for any page pitch, contiguous or not.
        if (
            t.dim() == 4
            and int(t.shape[1]) == 1
            and int(t.shape[3]) >= 256
            and int(t.shape[3]) % 2 == 0
        ):
            _hs = int(t.shape[3]) // 2
            _view = t.unflatten(3, (2, _hs)).permute(0, 2, 1, 3, 4)
            _vs = _view.stride()
            if (
                _view.data_ptr() != t.data_ptr()
                or int(_vs[4]) != 1
                or int(_vs[3]) != _hs
                or int(_vs[1]) != 2 * _hs
            ):
                raise ValueError(
                    "arc r410: FA2 attn pool view is not byte-true "
                    f"(shape {tuple(t.shape)}, strides {tuple(t.stride())}"
                    f" -> view strides {tuple(_vs)}, data_ptr "
                    f"{_view.data_ptr()} != {t.data_ptr()}) -- refusing to "
                    "register LMCache over a layout-wrong pool (the "
                    "r394f/r409b salad class)"
                )
            return _view
        # arc r410: the fail-loud refusal for unknown pool classes (the
        # r409b conviction: the OLD silent `return t` here fed unviewed
        # pools to stock discovery, and the store/load stayed
        # self-consistent over bytes the engine never reads -- every
        # mechanical instrument green, the load-served generation salad).
        # Every caller passes an attn pool (the connector's kv_caches hold
        # attn layers only; idx and mamba pools register through their own
        # engines), so a class no branch recognizes must refuse at
        # REGISTER (the r396 posture), never corrupt at request time --
        # the same fail-loud pattern that made the dense lane byte-true
        # at r43.
        raise ValueError(
            "arc r410: unrecognized attn pool class -- refusing to "
            "register LMCache over an unviewed pool (the r394f/r409b "
            f"corruption class): dim={t.dim()} dtype={t.dtype} "
            f"shape={tuple(t.shape)} strides={tuple(t.stride())}"
        )

    @_lmcache_nvtx_annotate
    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        logger.info("Registering KV caches")
        # TODO(chunxiaozheng): `_init_kv_caches_from_forward_context` is
        #  not called, we should consider removing it.
        assert len(self.kv_caches) == 0 and len(kv_caches) > 0
        self.kv_caches = kv_caches
        if self.lmcache_engine is not None:
            # [ARC-P628-LMC-KVGATE] fail-loud uniform-KV-row gate, arc
            # r396 repurposed PER GROUP. The KV_2LTD memory object is
            # single-hidden-size by design, so a store into ONE engine
            # can only be byte-true when every layer THAT ENGINE covers
            # has the same per-token row width (kv_heads * head_size --
            # the last axis of the pool view the kit hands the
            # connector). Within one attention group the width is
            # uniform by construction (the 0.30 assembly law), so the
            # gate's real purpose is catching a CROSS-GROUP mixup
            # corrupting one engine's register set before a store
            # misaddresses the pool and wedges inside the store lock
            # until the execute-model watchdog kills EngineCore (r108w
            # wedge-time py-spy: results/2026-11-06-p628-gemma4/phaseC/
            # cert16_boot/). The WHOLE-POOL two-head-size refusal is
            # RETIRED per the owner all-models LMC directive
            # (2026-12-08): mixed-geometry attention now gets ONE
            # ENGINE PER GROUP (r396), each internally uniform. The
            # walk-less lane (dense) keeps the historical whole-pool
            # form verbatim -- uniform by construction there.
            if self._attn_groups:
                for _gd in self._attn_groups:
                    _rows = set()
                    for _n in _gd["layer_names"]:
                        if _n not in kv_caches:
                            continue
                        _t = kv_caches[_n]
                        for _x in (
                            _t if isinstance(_t, (list, tuple)) else (_t,)
                        ):
                            if isinstance(_x, torch.Tensor) and _x.dim() > 0:
                                _rows.add(int(_x.shape[-1]))
                    if len(_rows) > 1:
                        raise ValueError(
                            "arc p628: attention group "
                            f"{_gd['group_idx']} carries mixed per-layer "
                            f"KV row widths {sorted(_rows)} -- the 0.30 "
                            "assembly guarantees a uniform row width "
                            "within a group, so this is a kit/assembly "
                            "bug, not a model limitation; refusing to "
                            "boot"
                        )
            else:
                _gate_names = (
                    self._attn_layer_names
                    if self._attn_layer_names
                    else list(kv_caches)
                )
                _rows = set()
                for _n in _gate_names:
                    if _n not in kv_caches:
                        continue
                    _t = kv_caches[_n]
                    for _x in _t if isinstance(_t, (list, tuple)) else (_t,):
                        if isinstance(_x, torch.Tensor) and _x.dim() > 0:
                            _rows.add(int(_x.shape[-1]))
                if len(_rows) > 1:
                    raise ValueError(
                        "arc p628: LMCache store requires a uniform "
                        "per-layer KV row width across attention layers; "
                        f"got {sorted(_rows)}. "
                        "A two-head-size attention hybrid cannot be "
                        "addressed by single-hidden-size KV_2LTD memory "
                        "objects -- boot with ARC_LMC=0 for this model."
                    )
            if self._attn_layer_names and self._mamba_group_idx is None:
                # arc r396: the pure-attention multi-group lane (gemma-4:
                # six attention groups, no mamba layers, no idx class --
                # the packed path needs MIXED page sizes, so an
                # equal-page-size two-head-size model never produces a
                # wrapper group). The walk ran, so the primary engine
                # covers the FIRST attention group's layers only; the
                # extras register below the branch chain. The primary's
                # register mirrors the mamba-hybrid branch's attn part.
                attn_kvs = [
                    self._arc_attn_pool_view(kv_caches[n])
                    for n in self._attn_layer_names
                    if n in kv_caches
                ]
                missing = [
                    n for n in self._attn_layer_names if n not in kv_caches
                ]
                if missing:
                    logger.warning(
                        "Attn layer tensors missing from kv_caches: %s", missing
                    )
                logger.info(
                    "Multi-group register_kv_caches: %d primary attn "
                    "tensors (engine expects %d layers)",
                    len(attn_kvs),
                    self.lmcache_engine.metadata.kv_shape[0],
                )
                self._attn_kvcaches = attn_kvs
                self.lmcache_engine.post_init(kvcaches=attn_kvs)
                self.lmcache_engine.gpu_connector.initialize_kvcaches_ptr(
                    kvcaches=attn_kvs
                )
            elif self._mamba_group_idx is not None:
                # Hybrid: attention tensors in group order (layer count must
                # match the engine's kv_shape[0]).
                attn_kvs = [
                    self._arc_attn_pool_view(kv_caches[n])
                    for n in self._attn_layer_names
                    if n in kv_caches
                ]
                missing = [
                    n for n in self._attn_layer_names if n not in kv_caches
                ]
                if missing:
                    logger.warning(
                        "Attn layer tensors missing from kv_caches: %s", missing
                    )
                logger.info(
                    "Hybrid register_kv_caches: %d attn tensors "
                    "(engine expects %d layers)",
                    len(attn_kvs),
                    self.lmcache_engine.metadata.kv_shape[0],
                )
                self._attn_kvcaches = attn_kvs
                self.lmcache_engine.post_init(kvcaches=attn_kvs)
                # post_init only builds the StorageManager; the gpu
                # connector's pool pointers must be wired explicitly or
                # every store/load dies on kvcaches=None.
                self.lmcache_engine.gpu_connector.initialize_kvcaches_ptr(
                    kvcaches=attn_kvs
                )

                # Mamba pool: all recurrent layers share one storage; build a
                # [num_pages, page_size_bytes] uint8 view over the raw pool.
                assert self.mamba_engine is not None
                mamba_tensor = None
                for n in self._mamba_layer_names:
                    if n in kv_caches:
                        mamba_tensor = kv_caches[n]
                        break
                if isinstance(mamba_tensor, list):
                    mamba_tensor = mamba_tensor[0]
                assert mamba_tensor is not None, (
                    "No mamba layer tensor found in kv_caches"
                )
                num_blocks = getattr(
                    getattr(self._parent, "kv_cache_config", None),
                    "num_blocks",
                    None,
                )
                storage = mamba_tensor.untyped_storage()
                raw = torch.empty(
                    0, dtype=torch.int8, device=mamba_tensor.device
                ).set_(storage, 0, (storage.nbytes(),))
                if num_blocks is None or num_blocks <= 0:
                    num_blocks = storage.nbytes() // self._mamba_page_size_bytes
                page_bytes = storage.nbytes() // num_blocks
                # llm-scaler v136b: the dtype-true per-layer boundary bytes
                # come from the layer tensors THEMSELVES. MambaSpec's
                # page_size_bytes (and the padded pool storage) stay at the
                # fp16 value regardless of --mamba-ssm-cache-dtype — under
                # fp8_e4m3 the real state page is 464896 B vs 524288 — so
                # every MemoryObj sized from the spec constant mismatches
                # the boundary snapshots. Measure one block of one layer
                # exactly the way _lmc_snap_boundary gathers (sum over the
                # layer's state tensors of the first block's raw bytes) and
                # re-point every consumer BEFORE any store/retrieve
                # allocates.
                # arc r402 (P7.7b): measure EVERY mamba layer, not just
                # layer[0] — the register-time twin of _lmc_snap_boundary's
                # own page collection (each layer's first block, raw
                # bytes), summed across layers. On uniform recurrent pools
                # the sum equals page_size_bytes * L (every certified
                # dense-GDN lane, byte-identical sizing); on qwen4's hybrid
                # pool the PLE singleton's short-conv page (196,608 B) is
                # 376,832 B smaller than a GDN page (573,440 B), so the
                # layer[0]-times-L form over-allocated every chunk's
                # MemoryObj by 377,856 B (row 15,432 vs 15,104 B/token) and
                # the r394c leg's store guard refused all 64 mamba stores
                # ("Mamba store seed size mismatch: 17399808 vs obj
                # 17777664"). The seed and the object now share sizing
                # terms by construction; a future layout drift still dies
                # loudly at the first store (the full-chunk canary in
                # batched_from_gpu).
                _seed_sum = 0
                _layer_pages: list[int] = []
                layer_page_bytes = self._mamba_page_size_bytes
                try:
                    for _ln in self._mamba_layer_names:
                        _mt = kv_caches.get(_ln)
                        _mtl = _mt if isinstance(_mt, list) else [_mt]
                        _lbytes = 0
                        for _t in _mtl:
                            _pg0 = _t[0] if _t.dim() > 1 else _t
                            _lbytes += (
                                _pg0.reshape(-1).view(torch.uint8).numel()
                            )
                        _layer_pages.append(_lbytes)
                        _seed_sum += _lbytes
                    if _layer_pages:
                        layer_page_bytes = _layer_pages[0]
                except Exception:
                    _seed_sum = 0
                    _layer_pages = []
                    layer_page_bytes = self._mamba_page_size_bytes
                _legacy_bpt = max(
                    1,
                    -(
                        -self._mamba_page_size_bytes
                        * len(self._mamba_layer_names)
                        // self._mamba_tokens_per_page
                    ),
                )
                _sum_bpt = (
                    max(1, -(-_seed_sum // self._mamba_tokens_per_page))
                    if _seed_sum > 0
                    else _legacy_bpt
                )
                if _seed_sum > 0:
                    self.mamba_engine.gpu_connector.seed_page_bytes_sum = (
                        _seed_sum
                    )
                if (
                    layer_page_bytes > 0
                    and layer_page_bytes != self._mamba_page_size_bytes
                ):
                    logger.info(
                        "Mamba dtype page override: spec page_size_bytes %d "
                        "-> true %d (pool padded %d, storage %d / %d blocks)",
                        self._mamba_page_size_bytes,
                        layer_page_bytes,
                        page_bytes,
                        storage.nbytes(),
                        num_blocks,
                    )
                    self._mamba_page_size_bytes = layer_page_bytes
                if _sum_bpt != _legacy_bpt or (
                    layer_page_bytes > 0
                    and layer_page_bytes != self._mamba_page_size_bytes
                ):
                    # arc r31 fork delta (2026-10-29) applied to the r402
                    # terms: CEIL, not floor — 858112 * 48 = 896*45970 +
                    # 256; the floor form dropped the deepest layer's last
                    # 256 state bytes from every stored/loaded object
                    # (matches get_shape/_init above). Re-point every
                    # consumer BEFORE any store/retrieve allocates. On
                    # uniform pools _sum_bpt == the legacy row and this
                    # block only fires on the dtype drift alone.
                    self.mamba_engine.metadata.kv_shape = (
                        1,
                        1,
                        self._mamba_tokens_per_page,
                        _sum_bpt,
                        1,
                    )
                    self.mamba_engine.gpu_connector.page_size_bytes = (
                        layer_page_bytes
                    )
                    logger.info(
                        "arc r402 seed sizing: %d mamba layers, per-chunk "
                        "true page sum %d B (layer0 page %d, distinct "
                        "pages %s), obj row %d -> %d B/token",
                        len(self._mamba_layer_names),
                        _seed_sum,
                        layer_page_bytes,
                        sorted(set(_layer_pages)),
                        _legacy_bpt, _sum_bpt,
                    )
                # arc r398 (P7.7b): the legacy whole-storage
                # [num_blocks, page_bytes] view assumed a DEDICATED,
                # UNPADDED, single-geometry mamba storage -- true on the
                # dense-GDN lane (the r383/r386 green legs: storage =
                # rows x 858112 exactly, the fallback derivation was
                # exact), FALSE on qwen4's HMA wheel by construction: every
                # pool shares ONE raw buffer (attn+mamba+idx; the r394 boot:
                # storage 2074963968 B ~ the whole 1.94 GiB KV budget), the
                # mamba pages are PADDED (573440 true + 16384 pad = 589824,
                # interface.py "Padding mamba page size by 2.86%"), and the
                # 31 recurrent layers ride FOUR interleave groups at
                # different buffer offsets -- so kv_cache_config.num_blocks
                # (3517, prime) can never divide the storage and the
                # floored page_bytes (589981 != 589824) made the view raise
                # "shape '[3517, 589981]' is invalid" (the r394 register
                # death, the third first-execution defect in the chain).
                # Take the legacy view ONLY when it is exact AND matches the
                # spec page (the proven lanes keep byte-identical behavior);
                # otherwise build per-GROUP page-REGION views, one per
                # mamba group, from the tensors THEMSELVES (never from
                # config counts). Two pool classes (arc r400, the r394b
                # honest RED): on layer-outer/dense grids each group's
                # (B, L) region is one contiguous [pages x layers x
                # psb_padded] slice -- viewable as [pages*layers,
                # psb_padded] uint8; on BLOCK-OUTERMOST HMA pools
                # (qwen4's shared BLNHC buffer) every group's per-layer
                # views stride(0) at the pool's bytes-per-block and the
                # groups alias from byte 0 of each block pitch, so the
                # byte-true view is a STRIDED [pages, layers, psb_padded]
                # window. Both live store/load paths ride the v136
                # boundary SEEDS (never the pool), so the views serve the
                # ptr/device role; the seedless pool ops refuse loudly on
                # the padded multi-group class
                # (MambaPageConnector.to_gpu/from_gpu).
                _psb_padded = self._mamba_page_size_padded
                assert _psb_padded is not None, (
                    "arc r398: mamba pool view reached without the walk's "
                    "padded-page capture"
                )
                if (
                    num_blocks * page_bytes == storage.nbytes()
                    and page_bytes == _psb_padded
                ):
                    logger.info(
                        "Mamba pool: storage %d bytes, num_blocks %d, "
                        "page_bytes %d (spec page_size_bytes %d, tpp %d)",
                        storage.nbytes(),
                        num_blocks,
                        page_bytes,
                        _psb_padded,
                        self._mamba_tokens_per_page,
                    )
                    pool_views = [
                        raw.view(torch.uint8).view(num_blocks, page_bytes)
                    ]
                else:
                    pool_views = []
                    _g_pages: list[int] = []
                    _raw_u8 = raw.view(torch.uint8)
                    for g_layers in self._mamba_group_layers:
                        assert g_layers, (
                            "arc r398: empty mamba group layer list"
                        )
                        _t0 = kv_caches.get(g_layers[0])
                        if isinstance(_t0, list):
                            _t0 = _t0[0]
                        assert _t0 is not None, (
                            "arc r398: mamba group head tensor missing "
                            f"from kv_caches: {g_layers[0]}"
                        )
                        _eb = _t0.element_size()
                        _npages = int(_t0.shape[0])
                        _g_pages.append(_npages)
                        _stride0_b = int(_t0.stride(0)) * _eb
                        _off0_b = int(_t0.storage_offset()) * _eb
                        _g_psb = _psb_padded
                        if len(g_layers) > 1:
                            _t1 = kv_caches.get(g_layers[1])
                            if isinstance(_t1, list):
                                _t1 = _t1[0]
                            assert _t1 is not None, (
                                "arc r398: mamba group second tensor "
                                f"missing from kv_caches: {g_layers[1]}"
                            )
                            # BLNHC puts the layer dim inner in the dense
                            # (B, L) page grid, so adjacent layers of one
                            # group sit one PADDED page apart; derive the
                            # page from the tensors themselves (never from
                            # the config) and cross-check against the
                            # walk's spec capture.
                            _g_psb = (
                                int(_t1.storage_offset()) * _eb - _off0_b
                            )
                        assert (
                            _g_psb == _psb_padded
                        ), (
                            "arc r398: derived mamba padded page "
                            f"{_g_psb} != spec {_psb_padded} (group head "
                            f"{g_layers[0]}) -- the page-grid layout law "
                            "(dense (B,L) at the padded page) broke; read "
                            "the boot census"
                        )
                        assert _npages > 0, (
                            f"arc r398: non-positive page count ({_npages}) "
                            f"on mamba group head {g_layers[0]}"
                        )
                        # arc r400 (the r394b honest RED): the page-row
                        # stride law extended to the BLOCK-OUTERMOST HMA
                        # layout. On qwen4's shared BLNHC pool every
                        # group's per-layer views stride(0) at the POOL's
                        # bytes-per-block -- the widest group's per-block
                        # sum (the fa wrapper: 11 attn pages + 11 idx
                        # pages = 6893568 B) -- NOT at L*psb: groups
                        # alias from byte 0 of each block pitch (the
                        # wheel's own assembly comment) and runtime safety
                        # is exclusive block-id ownership across groups
                        # (the shared free list; see KVCacheConfig.
                        # needs_kv_cache_zeroing), so the byte-true
                        # per-group view is a STRIDED [pages, layers,
                        # psb_padded] window, never a contiguous slice.
                        # Accept three forms: the pool pitch
                        # (block-outermost), L*psb (dense B-major grid:
                        # layers inner), psb (layer-outer pools /
                        # single-layer groups); anything else means the
                        # assumed grid does not hold for this pool and
                        # the boot must refuse here, not corrupt at first
                        # store.
                        _pool_bpb = (
                            storage.nbytes() // _npages
                            if storage.nbytes() % _npages == 0
                            else -1
                        )
                        if _pool_bpb > 0 and _stride0_b == _pool_bpb:
                            _span = (
                                _off0_b
                                + (_npages - 1) * _stride0_b
                                + len(g_layers) * _g_psb
                            )
                            assert _span <= storage.nbytes(), (
                                "arc r400: mamba strided region spans "
                                f"{_span} B > the shared storage "
                                f"{storage.nbytes()} (group head "
                                f"{g_layers[0]}) -- the derived geometry "
                                "does not describe this pool"
                            )
                            pool_views.append(
                                torch.as_strided(
                                    _raw_u8,
                                    (_npages, len(g_layers), _g_psb),
                                    (_stride0_b, _g_psb, 1),
                                    _off0_b,
                                )
                            )
                        else:
                            assert _stride0_b in (
                                len(g_layers) * _g_psb,
                                _g_psb,
                            ), (
                                "arc r400: mamba layer page stride "
                                f"{_stride0_b} B is neither the pool "
                                f"pitch ({_pool_bpb}) nor L*psb "
                                f"({len(g_layers)}*{_g_psb}) nor psb -- "
                                "the page-grid law broke on group head "
                                f"{g_layers[0]}"
                            )
                            _region = _npages * len(g_layers) * _g_psb
                            assert _off0_b + _region <= storage.nbytes(), (
                                "arc r400: mamba group region "
                                f"[{_off0_b}, {_off0_b + _region}) exceeds "
                                f"the shared storage {storage.nbytes()} "
                                f"(group head {g_layers[0]}) -- the "
                                "derived geometry does not describe this "
                                "pool"
                            )
                            pool_views.append(
                                _raw_u8[
                                    _off0_b : _off0_b + _region
                                ].view(_npages * len(g_layers), _g_psb)
                            )
                    logger.info(
                        "Mamba pool (arc r398 per-group regions): storage "
                        "%d bytes, %d groups, psb_padded %d (v136b page "
                        "%d), pages/group %s, regions %s",
                        storage.nbytes(),
                        len(pool_views),
                        _psb_padded,
                        self._mamba_page_size_bytes,
                        _g_pages,
                        [tuple(v.shape) for v in pool_views],
                    )
                self._mamba_kvcaches = pool_views
                self.mamba_engine.post_init(kvcaches=pool_views)
                self.mamba_engine.gpu_connector.initialize_kvcaches_ptr(
                    kvcaches=pool_views
                )

                # arc r390 (P7.7b): register the compressed QSA idx tensors
                # -- the third cache class joins the store/retrieve set
                # (the r388b survey answer: no tolerance mechanism exists,
                # externally hit tokens are never re-processed so idx
                # states cannot be re-derived, and the unloaded external
                # region holds unzeroed freed-block residue in its idx
                # rows -- residue can win topk slots, silent corruption).
                if self._idx_layer_names:
                    assert self.qsa_idx_engine is not None
                    missing_idx = [
                        n for n in self._idx_layer_names if n not in kv_caches
                    ]
                    if missing_idx:
                        raise ValueError(
                            "arc r390: QSA idx layer tensors missing from "
                            f"kv_caches: {missing_idx}"
                        )
                    idx_tensors = [kv_caches[n] for n in self._idx_layer_names]
                    if not attn_kvs:
                        raise ValueError(
                            "arc r390: QSA idx registration requires the "
                            "attn pool view (no attn tensors registered)"
                        )
                    _i0 = idx_tensors[0]
                    _i0 = _i0[0] if isinstance(_i0, (list, tuple)) else _i0
                    _c = self.qsa_idx_engine.gpu_connector
                    _meas_states = int(_i0.shape[2])
                    _meas_width = int(_i0.shape[3])
                    _meas_row = _meas_width * _i0.element_size()
                    # Structural law: the states axis is the index-share
                    # geometry (block_size // tokens_per_state) and the
                    # width is the spec's head_size -- a mismatch means
                    # the registered view is NOT the pool-block form the
                    # QSA slot law addresses (e.g. a kernel-block
                    # subdivision); fail at boot, never at store time.
                    if (
                        _meas_states != _c.states_per_block
                        or _meas_width != _c.width_elems
                    ):
                        raise ValueError(
                            "arc r390: QSA idx tensor geometry mismatch: "
                            f"states {_meas_states} (want "
                            f"{_c.states_per_block}), width {_meas_width} "
                            f"(want {_c.width_elems}) -- the registered "
                            "view must be the pool-block form"
                        )
                    # Dtype-true override (the v136b mamba law): under the
                    # fp8-idx posture the spec's bf16 row bytes lie --
                    # measure the real element size and re-point every
                    # consumer BEFORE any store/retrieve allocates.
                    if _meas_row != _c.row_bytes:
                        _pl = len(idx_tensors) * _meas_states * _meas_row
                        assert _pl % _c.chunk_size == 0, (
                            f"QSA idx measured payload {_pl} bytes is not a "
                            f"multiple of the chunk size {_c.chunk_size}"
                        )
                        logger.info(
                            "QSA idx dtype override: row_bytes %d -> %d "
                            "(states=%d width=%d)",
                            _c.row_bytes,
                            _meas_row,
                            _meas_states,
                            _meas_width,
                        )
                        _c.row_bytes = _meas_row
                        _c.bytes_per_token = _pl // _c.chunk_size
                        self.qsa_idx_engine.metadata.kv_shape = (
                            1,
                            1,
                            _c.chunk_size,
                            _pl // _c.chunk_size,
                            1,
                        )
                    # Index-share law: the QSA pages are packed beside the
                    # main KV pages within each block -- one block-id space.
                    _a0 = attn_kvs[0]
                    _a0 = _a0[0] if isinstance(_a0, (list, tuple)) else _a0
                    if int(_i0.shape[0]) != int(_a0.shape[0]):
                        raise ValueError(
                            "arc r390: QSA idx pool blocks "
                            f"{int(_i0.shape[0])} != attn pool blocks "
                            f"{int(_a0.shape[0])} -- the index-share law "
                            "requires one block-id space"
                        )
                    logger.info(
                        "QSA idx register: %d tensors (blocks=%d, "
                        "states_per_block=%d, width=%d, row_bytes=%d)",
                        len(idx_tensors),
                        int(_i0.shape[0]),
                        _c.states_per_block,
                        _c.width_elems,
                        _c.row_bytes,
                    )
                    self._idx_kvcaches = idx_tensors
                    self.qsa_idx_engine.post_init(kvcaches=idx_tensors)
                    self.qsa_idx_engine.gpu_connector.initialize_kvcaches_ptr(
                        kvcaches=idx_tensors
                    )
            else:
                kvcaches = [
                self._arc_attn_pool_view(t)
                for t in self.kv_caches.values()
            ]
                self.lmcache_engine.post_init(kvcaches=kvcaches)
                self.lmcache_engine.gpu_connector.initialize_kvcaches_ptr(
                    kvcaches=kvcaches
                )
        # arc r396: the extras registration (any walk-ran lane, hoisted
        # out of the branch chain above -- it depends only on the extra
        # engines + the raw pool). Every extra attention group's layers
        # are viewed + post_init'd + pointer-wired into ITS engine, and
        # every one of its layers MUST be present (a missing tensor is a
        # boot-time structural error, not a warning: the engine's
        # kv_shape counts them).
        if self._attn_extra_engines:
            for _xg, _xeng in self._attn_extra_engines:
                _xmiss = [n for n in _xg["layer_names"] if n not in kv_caches]
                if _xmiss:
                    raise ValueError(
                        "arc r396: extra attention group "
                        f"{_xg['group_idx']}'s tensors missing from "
                        f"kv_caches: {_xmiss}"
                    )
                _xkvs = [
                    self._arc_attn_pool_view(kv_caches[n])
                    for n in _xg["layer_names"]
                ]
                _xeng.post_init(kvcaches=_xkvs)
                _xeng.gpu_connector.initialize_kvcaches_ptr(kvcaches=_xkvs)
                self._attn_extra_kvcaches.append(_xkvs)
                logger.info(
                    "LMCache extra attn register: g=%d %d tensors",
                    _xg["group_idx"],
                    len(_xkvs),
                )
        if len(self._attn_kvcaches) == 0 and self.lmcache_engine is not None:
            self._attn_kvcaches = [
                self._arc_attn_pool_view(t)
                for t in self.kv_caches.values()
            ]
        # arc r390: the idx engine exists but its tensors were never wired
        # (a classified idx class on a register path that skipped the hybrid
        # block) -- every store/load site would silently no-op, the exact
        # vacuity defect class r388b located. Fail at boot.
        if self.qsa_idx_engine is not None and not self._idx_kvcaches:
            raise ValueError(
                "arc r390: QSA idx engine built but no idx tensors "
                f"registered (idx layers: {self._idx_layer_names})"
            )
        # arc r396: every extra engine must have its tensors wired (the
        # r390 idx vacuity law generalized per group -- an engine built
        # but never registered means every store/load site silently
        # no-ops, the exact class r388b located).
        if self._attn_extra_engines and len(self._attn_extra_kvcaches) != len(
            self._attn_extra_engines
        ):
            raise ValueError(
                "arc r396: extra attention engines built but not all "
                f"registered ({len(self._attn_extra_kvcaches)}/"
                f"{len(self._attn_extra_engines)})"
            )
        # arc r429: the dtype-TRUE engine inventory -- a record line, never
        # a boot killer (the leg's R429_TAG_TRUE gate reads it).
        try:
            self._arc_kvtag_true_line()
        except Exception:
            logger.exception("[kvtag-true] inventory failed (record only)")

    def _arc_kvtag_true_line(self) -> None:
        """arc r429: what the builder registry ACTUALLY registered, one line
        per worker process -- per engine the metadata's kv_dtype, kv_shape
        and chunk size, the metadata's per-token row bytes against the
        registered pool view's, and the registered tensors' own dtype --
        beside the signature this process composed. The row pair is the
        r248 triage law (metadata row == view row or every transfer
        misaddresses the pool) measured at the seat; dt_ok is the lane
        resolver's claim (attention engines at _arc_kv_storage_dtype, the
        byte-opaque idx / mamba engines at uint8).
        """
        instances = dict(getattr(LMCacheEngineBuilder, "_instances", None) or {})
        if not instances:
            return
        metadatas = getattr(LMCacheEngineBuilder, "_metadatas", None) or {}
        views: dict[str, list] = {"primary": list(self._attn_kvcaches)}
        for _xi, (_xg, _xeng) in enumerate(self._attn_extra_engines):
            if _xi < len(self._attn_extra_kvcaches):
                views[f"attn{_xg['group_idx']}"] = list(self._attn_extra_kvcaches[_xi])
        views["qsa_idx"] = list(self._idx_kvcaches)
        views["mamba"] = list(self._mamba_kvcaches)
        cache_dtype = getattr(
            getattr(self._vllm_config, "cache_config", None), "cache_dtype", None
        )
        model_dtype = getattr(
            getattr(self._vllm_config, "model_config", None), "dtype", None
        )
        want_attn = _arc_kv_storage_dtype(cache_dtype, model_dtype)
        rows: list[str] = []
        rows_eq = 1
        dt_ok = 1
        for name, eng in instances.items():
            met = metadatas.get(name) or getattr(eng, "metadata", None)
            if met is None:
                continue
            label = name[len(ENGINE_NAME) :] if name.startswith(ENGINE_NAME) else name
            label = label.lstrip("-") or "primary"
            dt = getattr(met, "kv_dtype", None)
            shape = tuple(int(d) for d in getattr(met, "kv_shape", ()))
            itemsize = int(getattr(dt, "itemsize", 0) or 0)
            # The metadata's per-token row: every axis past the layer and
            # block/chunk axes, the K/V "2" of axis 1 included.
            meta_row = (shape[1] if len(shape) > 1 else 1) * itemsize
            for d in shape[3:]:
                meta_row *= d
            view_row = -1
            tdt = "-"
            trow = -1
            vs = views.get(label)
            if vs:
                t = vs[0]
                t = t[0] if isinstance(t, (list, tuple)) else t
                if isinstance(t, torch.Tensor):
                    tdt = _arc_kv_tag_code(t.dtype)
                    if t.dim() >= 3:
                        # the (NB, N, 1, TWO, HS) pool view's per-token row
                        view_row = int(t.element_size())
                        for d in t.shape[2:]:
                            view_row *= int(d)
                    trow = int(t.shape[-1]) * int(t.element_size())
            # The byte-opaque classes by NAME SUFFIX (the RPC engine ids
            # carry a prefix before the suffix).
            if label.endswith("mamba") or label.endswith("qsa_idx"):
                if dt != torch.uint8:
                    dt_ok = 0
            else:
                if dt != want_attn:
                    dt_ok = 0
                if view_row >= 0 and view_row != meta_row:
                    rows_eq = 0
            rows.append(
                f"{label}:dt={_arc_kv_tag_code(dt)}"
                f":shape={'x'.join(str(d) for d in shape)}"
                f":chunk={getattr(met, 'chunk_size', None)}"
                f":meta_row={meta_row}:view_row={view_row}:tdt={tdt}:trow={trow}"
            )
        logger.info(
            "[kvtag-true] sig=%s engines=%d %s rows_eq=%d dt_ok=%d",
            _ARC_KV_TAG_STATE["sig"] or "none",
            len(rows),
            " ".join(rows),
            rows_eq,
            dt_ok,
        )

    @_lmcache_nvtx_annotate
    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        """Start loading the KV cache from the connector buffer to vLLM's
        paged KV buffer.

        Non-layerwise synchronous loads release each request's lookup pins
        before loading the next request, allowing CPU cache space to be reused.

        Args:
            forward_context (ForwardContext): the forward context.

        Note:
            The number of elements in kv_caches and layer_names should be
            the same.
        """
        self.current_layer = 0

        if len(self.kv_caches) == 0:
            self._init_kv_caches_from_forward_context(forward_context)

        metadata = self._parent._get_connector_metadata()
        assert isinstance(metadata, LMCacheConnectorMetadata)

        assert len(self.kv_caches) > 0
        if len(self._attn_kvcaches) > 0:
            kvcaches = self._attn_kvcaches
        else:
            kvcaches = [
                self._arc_attn_pool_view(t)
                for t in self.kv_caches.values()
            ]
        device = kvcaches[0].device

        attn_metadata = forward_context.attn_metadata
        if attn_metadata is None:
            # llm-scaler v133 (async-gate fix, 2026-10-09): the fork's
            # WAITING_FOR_REMOTE_KS handshake drives loads through
            # kv_connector_no_forward, whose pre_forward wraps this call in
            # set_forward_context(None, ...) — attn_metadata is ALWAYS None
            # on that step, yet the load path never reads it (kvcaches are
            # the pre-registered pools, slot mappings come from the ReqMeta).
            # Only bail when no request actually carries a load spec.
            if not any(r.load_spec is not None for r in metadata.requests):
                logger.debug(
                    "In connector.start_load_kv, but the attn_metadata is None"
                )
                return

        assert self.lmcache_engine is not None

        self.lmcache_engine.post_init(kvcaches=kvcaches)
        self.layerwise_retrievers = []

        for idx, request in enumerate(metadata.requests):
            if request.load_spec is None:
                continue
            last_idx = idx

        for idx, request in enumerate(metadata.requests):
            if request.load_spec is None:
                continue

            tokens = request.token_ids
            # TODO: have a pre-allocated buffer to hold the slot_mappings
            slot_mapping = request.slot_mapping.to(device)
            assert len(tokens) == len(slot_mapping)

            self._stats_monitor.update_interval_vllm_hit_tokens(
                request.load_spec.vllm_cached_tokens
            )
            token_mask = torch.ones(len(tokens), dtype=torch.bool)
            masked_token_count = (
                request.load_spec.vllm_cached_tokens
                // self._lmcache_chunk_size
                * self._lmcache_chunk_size
            )
            token_mask[:masked_token_count] = False

            lmcache_cached_tokens = request.load_spec.lmcache_cached_tokens
            if self.use_layerwise:
                sync = idx == last_idx
                # NOTE(Jiayi): Perform blending before layerwise prefix caching
                if self.enable_blending:
                    # TODO(Jiayi): Need to make prefix caching and blending
                    # compatible
                    self.blender.blend(
                        tokens[:lmcache_cached_tokens],
                        token_mask[:lmcache_cached_tokens],
                        kvcaches=kvcaches,
                        slot_mapping=slot_mapping[:lmcache_cached_tokens],
                    )
                else:
                    layerwise_retriever = self.lmcache_engine.retrieve_layer(
                        tokens[:lmcache_cached_tokens],
                        token_mask[:lmcache_cached_tokens],
                        kvcaches=kvcaches,
                        slot_mapping=slot_mapping[:lmcache_cached_tokens],
                        sync=sync,
                    )
                    # NOTE: retrieve for two layers at the first layer
                    next(layerwise_retriever)
                    next(layerwise_retriever)
                    self.layerwise_retrievers.append(layerwise_retriever)
            else:
                # arc p620 L3: under the store lock — the retrieve's
                # allocator/storage paths are shared with the store worker.
                with self._lmc_lock_guard():
                    ret_token_mask = self.lmcache_engine.retrieve(
                        tokens[:lmcache_cached_tokens],
                        token_mask[:lmcache_cached_tokens],
                        kvcaches=kvcaches,
                        slot_mapping=slot_mapping[:lmcache_cached_tokens],
                        request_configs=request.request_configs,
                        req_id=request.req_id,
                    )
                    if not self.async_loading:
                        # Blocking retrieve releases get references, not lookup pins.
                        # Release this request's pins before the next load may need
                        # CPU staging space; wait_for_save cleanup is idempotent.
                        # (upstream 0.5.6; pairs with the epoch-ledger unpin below)
                        self.lmcache_engine.lookup_unpin(request.req_id)

                # Check the result
                num_retrieved_tokens = ret_token_mask.sum().item()
                num_expected_tokens = (
                    lmcache_cached_tokens - request.load_spec.vllm_cached_tokens
                )
                if num_retrieved_tokens < num_expected_tokens:
                    logger.error(
                        "The number of retrieved tokens is less than the "
                        "expected number of tokens! This should not happen!"
                    )
                    logger.error(
                        "Num retrieved tokens: %d, num expected tokens: %d",
                        num_retrieved_tokens,
                        num_expected_tokens,
                    )
                    # llm-scaler v133 (async-gate fix): with the load now
                    # decoupled from the forward, a shortfall MUST fail
                    # loudly — promoting the request would schedule a
                    # forward over missing pages (silent poison). Matches
                    # the mamba-side shortfall hard-error.
                    raise RuntimeError(
                        f"Attention engine retrieve shortfall for req "
                        f"{request.req_id}: {num_retrieved_tokens} < "
                        f"{num_expected_tokens}"
                    )

                # arc r390 (P7.7b): the idx rows join the retrieve set --
                # same tokens, same mask, same attn slot mapping (the
                # connector derives the shared block ids). No idx lookup
                # pair exists (the attn engine is the lookup authority and
                # the lockstep store makes an attn hit imply an idx hit),
                # so there are no lookup pins to release on this engine.
                idx_num_retrieved = -1
                if self.qsa_idx_engine is not None and self._idx_kvcaches:
                    with self._lmc_lock_guard():
                        idx_ret_mask = self.qsa_idx_engine.retrieve(
                            tokens[:lmcache_cached_tokens],
                            token_mask[:lmcache_cached_tokens],
                            kvcaches=self._idx_kvcaches,
                            slot_mapping=slot_mapping[:lmcache_cached_tokens],
                            request_configs=request.request_configs,
                            req_id=request.req_id,
                        )
                    idx_num_retrieved = int(idx_ret_mask.sum().item())
                    if idx_num_retrieved != num_retrieved_tokens:
                        raise RuntimeError(
                            f"QSA idx retrieve mismatch for req "
                            f"{request.req_id}: idx={idx_num_retrieved} vs "
                            f"attn={num_retrieved_tokens} tokens -- the "
                            "lockstep-store invariant broke (an attn hit "
                            "must imply an idx hit)"
                        )
                # arc r396: the extra attention groups join the retrieve
                # set -- same tokens, same mask, each group's OWN slot
                # mapping. No lookup pair exists per extra (the primary
                # engine is the lookup authority and the lockstep store
                # makes an attn hit imply an extra hit), so the equality
                # check fails loud when that invariant breaks (the r390
                # idx law generalized per group).
                extras_served = 0
                if self._attn_extra_engines and self._attn_extra_kvcaches:
                    _xms = request.attn_extra_slot_mappings
                    for _xi, (_xg, _xeng) in enumerate(self._attn_extra_engines):
                        if not _xms or _xi >= len(_xms):
                            raise RuntimeError(
                                f"Req {request.req_id} has load_spec but "
                                f"no slot mapping for extra attention "
                                f"group {_xg['group_idx']}"
                            )
                        with self._lmc_lock_guard():
                            x_ret = _xeng.retrieve(
                                tokens[:lmcache_cached_tokens],
                                token_mask[:lmcache_cached_tokens],
                                kvcaches=self._attn_extra_kvcaches[_xi],
                                slot_mapping=_xms[_xi].to(device)[
                                    :lmcache_cached_tokens
                                ],
                                request_configs=request.request_configs,
                                req_id=request.req_id,
                            )
                        _x_n = int(x_ret.sum().item())
                        if _x_n != num_retrieved_tokens:
                            raise RuntimeError(
                                f"Extra attn retrieve mismatch for req "
                                f"{request.req_id} (group "
                                f"{_xg['group_idx']}): {_x_n} vs attn="
                                f"{num_retrieved_tokens} tokens -- the "
                                "lockstep-store invariant broke (an attn "
                                "hit must imply an extra-group hit)"
                            )
                        extras_served += 1
                if num_retrieved_tokens > 0:
                    # arc r390: the non-vacuity instrument -- lmcache
                    # 0.5.6 logs STORE events but has no INFO-level
                    # retrieval event, and the 'etriev' pattern collides
                    # with the Creating-LMCacheEngine config dumps (the
                    # r388b dense-lane vacuity proof). This line fires
                    # only when a load actually landed rows. arc r396:
                    # extras= counts the extra attention groups that
                    # served the same token range this load.
                    logger.info(
                        "LMCache load event: req=%s attn=%d idx=%d "
                        "extras=%d tokens",
                        request.req_id,
                        num_retrieved_tokens,
                        max(idx_num_retrieved, 0),
                        extras_served,
                    )

        # Recurrent-state (mamba) engine retrieve. llm-scaler v136: the
        # retrieve parks the deepest hit chunk's boundary-state BYTES as a
        # CPU seed (no pool pages are written — align mode would null
        # them and the GDN kernel reads its initial state from the
        # running-state block anyway). preprocess_mamba writes the seed
        # into the carry-from page at the request's first scheduled step;
        # the normal PRE-COPY + v135 repair carry it from there.
        if self.mamba_engine is not None and self._mamba_kvcaches:
            from vllm.v1.worker.mamba_utils import _LMC_SEED_OVERRIDE

            _seed_bytes_expected = (
                # arc r407 (P7.7b): the load-side expected seed size shares
                # the r402 register-time sizing terms BY CONSTRUCTION -- the
                # per-layer TRUE page sum the register walk measured and
                # parked on the connector (seed_page_bytes_sum), with the
                # legacy uniform product kept as the exact fallback when
                # that measurement never ran (the r402 exception path) and
                # byte-identical on uniform pools where the sum EQUALS the
                # product (every dense-GDN lane). The r394e leg located the
                # asymmetry live on qwen4: the PLE singleton's 196,608 B page
                # vs a GDN's 573,440 B left the legacy product over-counting
                # by 376,832 B (17,776,640 vs the stored 17,399,808), so the
                # first load event any lane ever fired -- one site past the
                # r405 byte-view write -- died at the guard below ("Mamba
                # seed size 17399808 != expected 17776640" x2 TP ranks). The
                # store side seeds by the measured sum; the load side now
                # expects the same bytes.
                getattr(
                    getattr(self.mamba_engine, "gpu_connector", None),
                    "seed_page_bytes_sum",
                    0,
                )
                or (
                    self._mamba_page_size_bytes
                    * len(self._mamba_layer_names)
                )
            )
            for request in metadata.requests:
                if request.load_spec is None or not request.load_spec.can_load:
                    continue
                if request.mamba_slot_mapping is None:
                    # llm-scaler v133 (async-gate fix): hard error — a
                    # silent skip would leave the request in
                    # WAITING_FOR_REMOTE_KS forever (unreported load).
                    raise RuntimeError(
                        f"Req {request.req_id} has load_spec but no "
                        f"mamba_slot_mapping"
                    )
                tokens = request.token_ids
                m_slot_mapping = request.mamba_slot_mapping.to(device)
                lmcache_cached_tokens = request.load_spec.lmcache_cached_tokens
                # llm-scaler v136: the only mamba object a resume needs is
                # the boundary state AT the joint depth B (deepest banked
                # boundary <= the attn hit). Retrieve the FINAL chunk only:
                # a prefix-shaped mask would fetch nothing, because early
                # chunk keys are legitimately absent (intra-chunk
                # boundaries never materialize). The connector parks the
                # object's bytes as the seed; no pool pages are written.
                b_tokens = lmcache_cached_tokens
                m_token_mask = torch.zeros(b_tokens, dtype=torch.bool)
                m_token_mask[
                    b_tokens - self._lmcache_chunk_size : b_tokens
                ] = True
                seed_holder: dict = {}
                # arc p620 L3: under the store lock (same engine-shared
                # paths as the attn retrieve above).
                with self._lmc_lock_guard():
                    m_ret = self.mamba_engine.retrieve(
                        tokens[:b_tokens],
                        m_token_mask,
                        kvcaches=self._mamba_kvcaches,
                        slot_mapping=m_slot_mapping[:b_tokens],
                        # arc r429: the engine identity tag (the mamba
                        # tier's one key space -- see the r429 block).
                        request_configs=_arc_kv_tag_only(),
                        req_id=request.req_id,
                        lmc_seed=seed_holder,
                    )
                m_num_retrieved = int(m_ret.sum().item())
                seed = seed_holder.get("bytes")
                seed_end = int(seed_holder.get("tokens", 0) or 0)
                if (
                    m_num_retrieved != self._lmcache_chunk_size
                    or seed is None
                    or seed_end != b_tokens
                ):
                    logger.error(
                        "MAMBA SEED RETRIEVE FAILED: req %s got %d tokens "
                        "(want %d), seed=%s, seed_end=%d, B=%d",
                        request.req_id,
                        m_num_retrieved,
                        self._lmcache_chunk_size,
                        seed is not None,
                        seed_end,
                        b_tokens,
                    )
                    raise RuntimeError(
                        f"Mamba seed retrieve failed for req "
                        f"{request.req_id}: {m_num_retrieved}/"
                        f"{self._lmcache_chunk_size} tokens, "
                        f"seed_end={seed_end}, B={b_tokens}"
                    )
                # arc r31 fork delta (2026-10-29): with ceil-sized objects
                # (see get_shape / dtype-page-override kv_shape) the
                # retrieved seed carries a trailing zero pad of up to
                # chunk_size-1 bytes; slice it off so the parked seed is
                # exactly page_size_bytes * num_layers. Undersized seeds
                # stay a hard error (real truncation/corruption).
                if seed.numel() < _seed_bytes_expected:
                    raise RuntimeError(
                        f"Mamba seed size {seed.numel()} != expected "
                        f"{_seed_bytes_expected} for req {request.req_id}"
                    )
                if seed.numel() > _seed_bytes_expected:
                    seed = seed[:_seed_bytes_expected].clone()
                _LMC_SEED_OVERRIDE[request.req_id] = (b_tokens, seed)
                logger.debug(
                    "LMC mamba seed parked req=%s B=%d bytes=%d",
                    request.req_id,
                    b_tokens,
                    seed.numel(),
                )

                # llm-scaler v133 (async-gate fix): commit point — attn
                # retrieve + mamba seed have both landed for this request.
                # get_finished reports it so the scheduler promotes the
                # WAITING_FOR_REMOTE_KS request and only then schedules
                # the forward.
                if request.load_spec is not None and request.load_spec.can_load:
                    self._lmc_async_loaded.add(request.req_id)
                    logger.debug(
                        "LMC async load complete req=%s", request.req_id
                    )
        else:
            # llm-scaler v133 (async-gate fix): non-hybrid deployments —
            # the attn retrieve alone completes the load.
            for request in metadata.requests:
                if request.load_spec is not None and request.load_spec.can_load:
                    self._lmc_async_loaded.add(request.req_id)
                    logger.debug(
                        "LMC async load complete req=%s (attn-only)",
                        request.req_id,
                    )

    @_lmcache_nvtx_annotate
    def wait_for_layer_load(self, layer_name: str) -> None:
        """Blocking until the KV for a specific layer is loaded into vLLM's
        paged buffer.

        This interface will be useful for layer-by-layer pipelining.

        Args:
            layer_name: the name of that layer
        """
        if self.layerwise_retrievers:
            logger.debug("Waiting for layer %s to be loaded", self.current_layer)

        # Wait for the layer to be loaded
        for layerwise_retriever in self.layerwise_retrievers:
            ret_token_mask = next(layerwise_retriever)

            if self.current_layer == self.num_layers - 1:
                assert ret_token_mask is not None
                num_retrieved_tokens = ret_token_mask.sum().item()
                logger.info("Retrieved %s tokens", num_retrieved_tokens)

        return

    @_lmcache_nvtx_annotate
    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs,
    ) -> None:
        """Start saving the a layer of KV cache from vLLM's paged buffer
        to the connector.

        Args:
            layer_name (str): the name of the layer.
            kv_layer (torch.Tensor): the paged KV buffer of the current
                layer in vLLM.
            attn_metadata (AttentionMetadata): the attention metadata.
        """
        assert self.lmcache_engine is not None

        if not self.use_layerwise:
            return

        if self.kv_role == "kv_consumer":
            # Don't do save if the role is kv_consumer
            return
        if self._parent._connector_metadata is None:
            logger.warning(
                "In connector.save_kv_layer, but the connector metadata is None"
            )
            return
        connector_metadata = self._parent._get_connector_metadata()
        assert isinstance(connector_metadata, LMCacheConnectorMetadata)

        assert len(self.kv_caches) > 0

        if len(self._attn_kvcaches) > 0:
            kvcaches = self._attn_kvcaches
        else:
            kvcaches = [
                self._arc_attn_pool_view(t)
                for t in self.kv_caches.values()
            ]
        device = kvcaches[0].device
        if self.current_layer == 0:
            self.layerwise_storers = []

            is_first = True

            for idx, request in enumerate(connector_metadata.requests):
                save_spec = request.save_spec
                if save_spec is None or not save_spec.can_save:
                    continue

                token_ids = request.token_ids
                assert isinstance(token_ids, list)

                slot_mapping = request.slot_mapping
                assert isinstance(slot_mapping, torch.Tensor)
                assert len(slot_mapping) == len(token_ids)

                # TODO: have a pre-allocated buffer to hold the slot_mappings
                slot_mapping = slot_mapping.to(device)

                if self.kv_role == "kv_producer":
                    skip_leading_tokens = 0
                else:
                    skip_leading_tokens = save_spec.skip_leading_tokens

                    if skip_leading_tokens == len(token_ids):
                        continue  # skip this request
                    # Align to lmcache chunk size
                    skip_leading_tokens = (
                        skip_leading_tokens
                        // self._lmcache_chunk_size
                        * self._lmcache_chunk_size
                    )

                store_mask = torch.ones(len(token_ids), dtype=torch.bool)
                store_mask[:skip_leading_tokens] = False

                logger.debug(
                    "Storing KV cache for %d out of %d tokens "
                    "(skip_leading_tokens=%d) for request %s",
                    len(token_ids) - skip_leading_tokens,
                    len(token_ids),
                    skip_leading_tokens,
                    request.req_id,
                )

                # TODO (Jiayi): need to make layerwise storing
                # compatible with disagg spec
                layerwise_storer = self.lmcache_engine.store_layer(
                    token_ids,
                    mask=store_mask,
                    kvcaches=kvcaches,
                    slot_mapping=slot_mapping,
                    offset=skip_leading_tokens,
                    sync=is_first,
                )
                self.layerwise_storers.append(layerwise_storer)
                if is_first:
                    is_first = False

        for layerwise_storer in self.layerwise_storers:
            next(layerwise_storer)

        self.current_layer += 1

    @_lmcache_nvtx_annotate
    def wait_for_save(self):
        """Blocking until the KV cache is saved to the connector buffer."""

        connector_metadata = self._parent._get_connector_metadata()
        assert isinstance(connector_metadata, LMCacheConnectorMetadata)

        # arc p620 L3: first-wfs creation of the store machinery (lock
        # always; worker thread when async store is on) so every lmcache
        # call below and in the flush path serializes against the worker.
        self._lmc_store_machinery()

        # 0.5.5 lookup_unpin takes one lookup_id at a time.
        # llm-scaler v140 (double-unpin fix, 2026-10-10): a request can be
        # re-entered by the scheduler within one round (async/chunked
        # prefill), emitting the same lookup_id twice into the step's
        # metadata. The first unpin pops the pin mapping and batch-unpins;
        # the second finds the id absent and falls into lmcache's async
        # elif branch (event status != NOT_FOUND -> cleanup_memory_objs),
        # releasing the same objects again -> pin_count -1 warnings at
        # memory_management.py:818. Dedupe per step so each id unpins
        # exactly once (dict.fromkeys keeps first-seen order).
        # arc p620 L3: under the store lock (lookup_unpin touches the
        # storage manager's unpin paths, which the worker's stores share).
        with self._lmc_lock_guard():
            for lookup_id in dict.fromkeys(connector_metadata.lookup_requests_in_step):
                self.lmcache_engine.lookup_unpin(lookup_id)
            # llm-scaler v136: mirror for the mamba boundary pins ("m-<req_id>"
            # is deterministic). start_load's seed retrieve ran earlier in this
            # same step, so the pinned boundary object survived lookup -> load;
            # ids whose request never loaded are released here too, so pins
            # cannot accumulate across warm requests. v140: same per-step
            # dedupe as the attn loop above.
            if self.mamba_engine is not None:
                for lookup_id in dict.fromkeys(
                    getattr(connector_metadata, "mamba_lookup_ids", None) or []
                ):
                    self.mamba_engine.lookup_unpin(lookup_id)

        if self.kv_role == "kv_consumer":
            # Don't do save if the role is kv_consumer
            return

        if self.use_layerwise:
            for layerwise_storer in self.layerwise_storers:
                next(layerwise_storer)
            return

        assert len(self.kv_caches) > 0
        if len(self._attn_kvcaches) > 0:
            kvcaches = self._attn_kvcaches
        else:
            kvcaches = [
                self._arc_attn_pool_view(t)
                for t in self.kv_caches.values()
            ]
        device = kvcaches[0].device

        assert self.lmcache_engine is not None

        # llm-scaler LMC fix (2026-10-09): one-step store lag. The store-side
        # from_gpu gathers raced the KV writes: under async scheduling the
        # span for prefill chunk k is handed to wait_for_save before the
        # unified_kv_cache_update / mamba-state kernels for that chunk are
        # submitted, so the pool pages still read all-zero (chunk-1 zeros at
        # every gather, deterministic across boots 8/9/10; a device-wide
        # sync at the gather did NOT help; chunk 0 real because the first
        # step runs pre-overlap). Cached zeros -> zero KV reloaded -> vllm
        # skips computing those tokens -> diverged output. Fix: snapshot each
        # store here, execute it on the NEXT wait_for_save call (which fires
        # every scheduler step, decode included) after a device sync, so the
        # writing step's kernels are enqueued AND complete. Lookups racing
        # the lag miss cleanly (recompute), never read partial bytes.
        _lag = os.environ.get("LMC_STORE_LAG", "1") != "0" and (
            self.kv_role == "kv_both"
        )
        if _lag:
            # arc p620 L6 (dispatch-late): SNAPSHOT the previous call's
            # spans here (one-step lag law unchanged — this list holds
            # exactly what the top-of-call dispatch used to hand over) but
            # hold the handoff until the END of this call. Dispatching here
            # put the mamba section below in lock contention with the
            # just-started worker body — r82 traces: chunk-step wfs_total
            # p90 2.3 s with wfs_flush at 0.0 ms (the engine waited one
            # full body inside the same wfs). Late handoff: mamba rows and
            # the re-serve sweep run against an idle worker, and the body
            # overlaps the NEXT step's forward instead.
            _late_pending = getattr(self, "_lmc_pending_stores", None)
            self._lmc_pending_stores = []

        # Recurrent-state (mamba) store. llm-scaler v136: bank the frozen
        # boundary snapshots from mamba_utils._LMC_BOUNDARY_REGISTRY — one
        # object per materialized 512-token boundary, keyed by the stock
        # chain hash of tokens[0:B] (so a later resume at ANY banked depth
        # strict-prefix-hits). Objects are filled from the CPU seed bytes
        # (batched_from_gpu lmc_seed_bytes branch), never from pool pages:
        # align mode nulls boundary pages, and the bytes were frozen at
        # materialization time so no lag is needed. Ordering law kept: a
        # failed mamba store skips the request's attn store (both absent
        # = clean miss, never an attn hit without its mamba state).
        mamba_store_failed: set[str] = set()
        if self.mamba_engine is not None and self._mamba_kvcaches:
            from vllm.v1.worker.mamba_utils import _LMC_BOUNDARY_REGISTRY

            # llm-scaler v139: token-id stash for the finish/lag flush
            # below. A request's final wfs row can be dropped by the
            # async-overlap empty-row class (P84/v60c) or its deepest
            # boundary can materialize one step AFTER its last wfs, so at
            # flush time the registry entry is the only witness and the
            # token_ids must come from here. Keeps the LAST cumulative span
            # seen per request; FIFO-bounded.
            _stash = getattr(self, "_lmc_token_stash", None)
            if _stash is None:
                _stash = self._lmc_token_stash = {}
            for _r in connector_metadata.requests:
                _tok = getattr(_r, "token_ids", None)
                # arc p43a fork delta (2026-10-29): monotonic — keep the
                # LONGEST cumulative span. A later short row (decode rows
                # can carry only their new tokens) would clobber the only
                # token witness for the re-serve sweep below.
                if _tok and len(_tok) > len(_stash.get(_r.req_id, ())):
                    _stash[_r.req_id] = list(_tok)
            while len(_stash) > 64:
                _stash.pop(next(iter(_stash)))
            # arc p43a fork delta (2026-10-29): per-request deepest-served
            # ledger for the re-serve sweep below.
            _served = getattr(self, "_lmc_mamba_served", None)
            if _served is None:
                _served = self._lmc_mamba_served = {}
            # arc p43b fork delta (2026-10-29): boot-scoped content-key memo.
            # Measured law (r43c clean boot, first-traffic WARM5): every warm
            # re-hit carries a FRESH req_id -> served=0 -> the row loop/sweep
            # re-store the SAME content m-keys the cold already banked (83-94
            # ms blocked inside each warm's wfs; store#3-8 in the leg log —
            # the difference between warm[0] 788 and warm[1-4] 873 flat).
            # m-keys are content-addressed (hash of tokens[0:B]), so a key
            # already banked this boot needs no re-store. Staleness: if the
            # pool evicts the page the memo still claims banked, later
            # re-hits of that content recompute (graceful) until the FIFO
            # ages the entry out — no pressure at the 100 GiB pool vs the
            # battery's 24x8k working set (r30/r32 churn cells: no eviction).
            _banked = getattr(self, "_lmc_mkey_banked", None)
            if _banked is None:
                _banked = self._lmc_mkey_banked = {}

            for request in connector_metadata.requests:
                save_spec = request.save_spec
                if (
                    save_spec is None or not save_spec.can_save
                ) and self.kv_role != "kv_producer":
                    continue
                assert save_spec is not None

                token_ids = request.token_ids
                m_skip = save_spec.skip_leading_tokens
                if self.kv_role == "kv_producer":
                    assert request.disagg_spec is not None
                    m_skip = min(
                        m_skip, request.disagg_spec.num_transferred_tokens
                    )
                # chunk_size == mamba tokens_per_page, so chunk alignment IS
                # page alignment here
                m_skip = (
                    m_skip // self._lmcache_chunk_size * self._lmcache_chunk_size
                )

                if not request.is_last_prefill:
                    token_ids = token_ids[
                        : len(token_ids)
                        // self._lmcache_chunk_size
                        * self._lmcache_chunk_size
                    ]

                boundaries = _LMC_BOUNDARY_REGISTRY.pop(request.req_id, None)
                if os.environ.get("ARC_SNAP_PROBE"):
                    print(
                        "[r31probe mrow req=%s tok=%d last_pf=%s bnd=%s]" % (
                            request.req_id,
                            len(token_ids),
                            getattr(request, "is_last_prefill", "?"),
                            [b for b, _ in (boundaries or [])],
                        ),
                        flush=True,
                    )
                if not boundaries:
                    continue
                try:
                    deepest = boundaries[-1][0]
                    if deepest > len(token_ids):
                        _kept = [
                            (b, s) for (b, s) in boundaries if b <= len(token_ids)
                        ]
                        # arc p43a fork delta (2026-10-29): do NOT lose
                        # deeper-than-span entries — the async-overlap
                        # interleave can hand this row a registry holding
                        # boundaries beyond the row's token span; re-insert
                        # them so the re-serve sweep (with the stash span)
                        # can still bank them.
                        _reinsert = [
                            (b, s) for (b, s) in boundaries if b > len(token_ids)
                        ]
                        if _reinsert:
                            _cur = _LMC_BOUNDARY_REGISTRY.setdefault(
                                request.req_id, []
                            )
                            _cur.extend(
                                (b, s)
                                for (b, s) in _reinsert
                                if b > (_cur[-1][0] if _cur else 0)
                            )
                        boundaries = _kept
                        if not boundaries:
                            continue
                        deepest = boundaries[-1][0]
                    hash_map: dict[int, object] = {}
                    # arc p620 L3: token_database + store under the store
                    # lock — both are shared with the worker's mamba
                    # pending stores.
                    with self._lmc_lock_guard():
                        for s, e, h in self.mamba_engine.token_database.process_tokens(
                            tokens=list(token_ids[:deepest]), make_key=False
                        ):
                            hash_map[int(e)] = h
                    hashes = []
                    offsets = []
                    seeds = []
                    for b, cpu_bytes in boundaries:
                        # NO m_skip filter: attn's skip_leading semantics
                        # ("already stored by an earlier chunk") do NOT
                        # transfer to mamba — skip_leading == num_computed
                        # == the boundary itself at the wfs that carries
                        # it, so b <= m_skip would discard EVERY boundary.
                        # Each registry entry was materialized fresh by
                        # this request and banked exactly once; duplicate
                        # stores after preemption re-materialization are
                        # idempotent overwrites.
                        if b not in hash_map:
                            continue
                        # arc p43b: skip m-keys already banked this boot
                        # (content-addressed; see the memo block above).
                        if str(hash_map[b]) in _banked:
                            continue
                        hashes.append(hash_map[b])
                        offsets.append(self._lmcache_chunk_size)
                        seeds.append(cpu_bytes)
                    if not hashes:
                        # All boundaries already banked — retire the request
                        # at the FULL deepest so the sweep below does not
                        # re-derive (and re-store) the same keys.
                        _served[request.req_id] = deepest
                        continue
                    # store() tensorizes slot_mapping itself when hashes
                    # are given; a plain list avoids torch.tensor(tensor).
                    dummy_slots = [0] * sum(offsets)
                    # tokens=None is REQUIRED: with tokens given,
                    # process_tokens takes the tokens branch and chunks the
                    # whole range (every 512 chunk), while hashes+offsets
                    # here cover ONLY the materialized boundaries — the
                    # mismatch indexes seeds out of range. tokens=None
                    # activates the hashes branch: one (start,end) per
                    # (hash,offset) pair, aligned with seeds.
                    # arc p620 L3: under the store lock (worker shares the
                    # mamba engine).
                    with self._lmc_lock_guard():
                        self.mamba_engine.store(
                            None,
                            hashes=hashes,
                            offsets=offsets,
                            kvcaches=self._mamba_kvcaches,
                            slot_mapping=dummy_slots,
                            lmc_seed_bytes=seeds,
                            # request_configs carries the engine identity
                            # tag ALONE: boundary states are prefix
                            # property, shared across requests (the same
                            # dict on both sides of the pair and at the
                            # lagged store -- arc r429).
                            request_configs=_arc_kv_tag_only(),
                        )
                    # arc p43b: register the banked m-keys.
                    for _h in hashes:
                        _banked[str(_h)] = True
                    while len(_banked) > 512:
                        _banked.pop(next(iter(_banked)))
                    logger.debug(
                        "LMC mamba store req=%s boundaries=%d deepest=%d",
                        request.req_id,
                        len(hashes),
                        boundaries[-1][0],
                    )
                    _served[request.req_id] = deepest
                except Exception:
                    logger.exception(
                        "Mamba engine store failed for req %s; skipping "
                        "its attn store to keep the two engines "
                        "consistent",
                        request.req_id,
                    )
                    mamba_store_failed.add(request.req_id)

            # arc p43a fork delta (2026-10-29): late-boundary re-serve
            # sweep (replaces the v139 finish/lag flush). Measured law
            # (probe boot p43b, 2026-10-29): in vllm-0.30 wait_for_save
            # fires in the kv-connector CM's finally INSIDE the step —
            # BEFORE sample/postprocess — so the final prefill chunk's row
            # pops the registry before the B=L boundary materializes at
            # postprocess, the late append then orphans in the registry,
            # and the v139 flush could never pick it up (a live request
            # has rows on every decode step, and the engine idles with no
            # wfs at all between requests). Net: every mamba store banked
            # deepest=7168 for 8k prompts and each warm resume recomputed
            # the final chunk (warm 1047 ms vs 750 bar; both donor
            # champions share this posture — their bars include the tail
            # recompute). Sweep ALL registry entries at EVERY wfs instead:
            # store any boundary deeper than the last served depth for
            # that request, tokens from the v139 stash (the cumulative-
            # span witness). The first wfs after the append — the end of
            # the request's own first decode step — banks it. Idempotence:
            # the served ledger skips already-stored depths; re-stores
            # after preemption rematerialization are overwrites of the
            # same chained-hash keys. Entries stay in the registry for
            # deeper late arrivals (decode-crossed boundaries) and are
            # retired by the glue's global FIFO.
            try:
                for _rid in list(_LMC_BOUNDARY_REGISTRY.keys()):
                    if _rid in mamba_store_failed:
                        continue
                    _bnd = _LMC_BOUNDARY_REGISTRY.get(_rid)
                    if not _bnd:
                        _LMC_BOUNDARY_REGISTRY.pop(_rid, None)
                        continue
                    _served_b = _served.get(_rid, 0)
                    _new = [(b, s) for (b, s) in _bnd if b > _served_b]
                    if os.environ.get("ARC_SNAP_PROBE"):
                        print(
                            "[r31probe msweep req=%s entries=%s served=%d "
                            "stash=%d]" % (
                                _rid,
                                [b for b, _ in _bnd],
                                _served_b,
                                len(_stash.get(_rid, ())),
                            ),
                            flush=True,
                        )
                    if not _new:
                        continue
                    _tok = _stash.get(_rid)
                    if not _tok:
                        # No token witness yet (row never seen); retry at a
                        # later wfs — do NOT pop, the entry is not lost.
                        continue
                    _deepest = _new[-1][0]
                    if _deepest > len(_tok):
                        _new = [(b, s) for (b, s) in _new if b <= len(_tok)]
                        if not _new:
                            continue
                        _deepest = _new[-1][0]
                    _hash_map: dict[int, object] = {}
                    # arc p620 L3: under the store lock (same sharing as
                    # the row-loop mamba section above).
                    with self._lmc_lock_guard():
                        for _s, _e, _h in (
                            self.mamba_engine.token_database.process_tokens(
                                tokens=list(_tok[:_deepest]), make_key=False
                            )
                        ):
                            _hash_map[int(_e)] = _h
                    _hashes, _offsets, _seeds = [], [], []
                    for _b, _cpu_bytes in _new:
                        if _b not in _hash_map:
                            continue
                        # arc p43b: skip m-keys already banked this boot
                        # (warm re-hits of the same content — see the memo
                        # block at the stash init for the measured law).
                        if str(_hash_map[_b]) in _banked:
                            continue
                        _hashes.append(_hash_map[_b])
                        _offsets.append(self._lmcache_chunk_size)
                        _seeds.append(_cpu_bytes)
                    if not _hashes:
                        # Everything already banked — retire the entry at
                        # the full deepest so later wfs passes skip it.
                        _served[_rid] = _deepest
                        continue
                    # arc p620 L3: under the store lock (worker shares the
                    # mamba engine).
                    with self._lmc_lock_guard():
                        self.mamba_engine.store(
                            None,
                            hashes=_hashes,
                            offsets=_offsets,
                            kvcaches=self._mamba_kvcaches,
                            slot_mapping=[0] * sum(_offsets),
                            lmc_seed_bytes=_seeds,
                            # arc r429: the mamba tier's one key space.
                            request_configs=_arc_kv_tag_only(),
                        )
                    # arc p43b: register the banked m-keys.
                    for _h in _hashes:
                        _banked[str(_h)] = True
                    while len(_banked) > 512:
                        _banked.pop(next(iter(_banked)))
                    _served[_rid] = _deepest
                    while len(_served) > 64:
                        _served.pop(next(iter(_served)))
                    logger.debug(
                        "LMC mamba store(sweep) req=%s boundaries=%d deepest=%d",
                        _rid,
                        len(_hashes),
                        _deepest,
                    )
            except Exception:
                logger.exception(
                    "LMC mamba re-serve sweep failed (non-fatal)"
                )

        for request in connector_metadata.requests:
            save_spec = request.save_spec
            if (
                save_spec is None or not save_spec.can_save
            ) and self.kv_role != "kv_producer":
                continue
            if request.req_id in mamba_store_failed:
                continue

            token_ids = request.token_ids

            slot_mapping = request.slot_mapping
            assert isinstance(slot_mapping, torch.Tensor)
            assert len(slot_mapping) == len(token_ids)
            assert save_spec is not None

            # TODO: have a pre-allocated buffer to hold the slot_mappings
            slot_mapping = slot_mapping.to(device)

            skip_leading_tokens = save_spec.skip_leading_tokens
            if self.kv_role == "kv_producer":
                assert request.disagg_spec is not None
                skip_leading_tokens = min(
                    skip_leading_tokens, request.disagg_spec.num_transferred_tokens
                )

            if skip_leading_tokens == len(token_ids):
                continue  # skip this request
            # Align to lmcache chunk size
            skip_leading_tokens = (
                skip_leading_tokens
                // self._lmcache_chunk_size
                * self._lmcache_chunk_size
            )

            store_mask = torch.ones(len(token_ids), dtype=torch.bool)
            store_mask[:skip_leading_tokens] = False

            logger.debug(
                "Storing KV cache for %d out of %d tokens "
                "(skip_leading_tokens=%d) for request %s",
                len(token_ids) - skip_leading_tokens,
                len(token_ids),
                skip_leading_tokens,
                request.req_id,
            )

            is_last_prefill = request.is_last_prefill
            if is_last_prefill:
                if request.disagg_spec:
                    request.disagg_spec.is_last_prefill = True
            else:
                token_len = len(token_ids)
                aligned_token_len = (
                    token_len // self._lmcache_chunk_size * self._lmcache_chunk_size
                )
                token_ids = token_ids[:aligned_token_len]
                store_mask = store_mask[:aligned_token_len]
                slot_mapping = slot_mapping[:aligned_token_len]

            if _lag:
                # kv_both-only path: disagg_spec is None here (lag is gated
                # on kv_role == "kv_both"), so the immediate branch keeps the
                # transfer_spec semantics for producer roles unchanged.
                if not hasattr(self, "_lmc_pending_stores"):
                    self._lmc_pending_stores = []
                _tok = (
                    token_ids.detach().clone()
                    if torch.is_tensor(token_ids)
                    else list(token_ids)
                )
                self._lmc_pending_stores.append(
                    (
                        "a",
                        request.req_id,
                        _tok,
                        store_mask,
                        slot_mapping,
                        skip_leading_tokens,
                        request.request_configs,
                        None,
                    )
                )
                if self.qsa_idx_engine is not None and self._idx_kvcaches:
                    # arc r390: the idx rows join the lag path in lockstep
                    # with the attn rows -- same chunk range, same mask,
                    # same slot mapping (the connector derives the shared
                    # block ids). The flush replays mamba -> idx -> attn;
                    # an idx failure drops this request's attn store so no
                    # attn row is ever banked without its idx row (the
                    # attn-hit-implies-idx-hit invariant).
                    self._lmc_pending_stores.append(
                        (
                            "i",
                            request.req_id,
                            _tok,
                            store_mask,
                            slot_mapping,
                            skip_leading_tokens,
                            request.request_configs,
                            None,
                        )
                    )
                if (
                    self._attn_extra_engines
                    and request.attn_extra_slot_mappings
                ):
                    # arc r396: the extra groups' rows join the lag path
                    # in lockstep -- same chunk range, same mask, each
                    # group's OWN slot mapping (its block table, its
                    # block size). The flush replays mamba -> idx ->
                    # extras -> primary LAST: any extra failure drops the
                    # primary store (no primary row may be banked without
                    # its extra rows -- the attn-hit-implies-extra-hit
                    # invariant); extra rows without the primary row are
                    # harmless dead bytes (the scheduler looks up the
                    # primary only). Tuple element 7 carries the extra
                    # index (the mamba replay reads pmap for kind "m"
                    # only, so the int is invisible to it).
                    for _xi, _xsm in enumerate(request.attn_extra_slot_mappings):
                        self._lmc_pending_stores.append(
                            (
                                "ax",
                                request.req_id,
                                _tok,
                                store_mask,
                                _xsm[: len(slot_mapping)].to(device),
                                skip_leading_tokens,
                                request.request_configs,
                                _xi,
                            )
                        )
            else:
                # arc p620 L3: under the store lock (non-lag immediate
                # path — not the certified chain, guarded regardless).
                with self._lmc_lock_guard():
                    # arc r390: idx rows join the store set BEFORE the
                    # attn rows -- an attn row banked without its idx row
                    # makes a later attn hit fire a load whose idx
                    # retrieve comes up short (a request-time death);
                    # idx-first keeps a store failure at store time with
                    # the miss clean (nothing banked, later lookups
                    # recompute). No transfer_spec: the idx engine is
                    # not a disagg participant.
                    if self.qsa_idx_engine is not None and self._idx_kvcaches:
                        self.qsa_idx_engine.store(
                            token_ids,
                            mask=store_mask,
                            kvcaches=self._idx_kvcaches,
                            slot_mapping=slot_mapping,
                            offset=skip_leading_tokens,
                            request_configs=request.request_configs,
                        )
                    # arc r396: the extras BEFORE the primary (same law as
                    # idx-first: an extra failure stays at store time with
                    # the miss clean -- nothing banked, later lookups
                    # recompute -- never a request-time load death). Extras
                    # are not disagg participants (no transfer_spec).
                    _extra_imm_failed = False
                    for _xi, (_xg, _xeng) in enumerate(self._attn_extra_engines):
                        _xms = request.attn_extra_slot_mappings
                        if not _xms or _xi >= len(_xms):
                            raise RuntimeError(
                                f"arc r396: req {request.req_id} has no slot "
                                f"mapping for extra attention group "
                                f"{_xg['group_idx']}"
                            )
                        try:
                            _xeng.store(
                                token_ids,
                                mask=store_mask,
                                kvcaches=self._attn_extra_kvcaches[_xi],
                                slot_mapping=_xms[_xi][
                                    : len(slot_mapping)
                                ].to(device),
                                offset=skip_leading_tokens,
                                request_configs=request.request_configs,
                            )
                        except Exception:
                            logger.exception(
                                "Immediate extra attn store failed for "
                                "req %s (group %d); dropping its primary "
                                "attn store (consistency law)",
                                request.req_id,
                                _xg["group_idx"],
                            )
                            _extra_imm_failed = True
                    if _extra_imm_failed:
                        continue
                    self.lmcache_engine.store(
                        token_ids,
                        mask=store_mask,
                        kvcaches=kvcaches,
                        slot_mapping=slot_mapping,
                        offset=skip_leading_tokens,
                        transfer_spec=request.disagg_spec,
                        request_configs=request.request_configs,
                    )


            # NOTE(Jiayi): We assume all tokens are saved
            save_spec.skip_leading_tokens = len(token_ids)
            if request.disagg_spec:
                request.disagg_spec.num_transferred_tokens = len(token_ids)

        # arc p620 L6: the late handoff — see the snapshot block at the
        # top of the _lag path. A raise between snapshot and here drops
        # the batch (clean-miss law: unstored chunks recompute on rehit,
        # never partial bytes) — the same failure class the top-of-call
        # dispatch had for the current call's spans.
        if _lag and _late_pending:
            self._lmc_flush_pending(_late_pending)

    def _lmc_mamba_page_map(
        self, request: "ReqMeta"
    ) -> dict[int, list[int]] | None:
        """llm-scaler LMC fix (2026-10-09): per-chunk per-group mamba page
        ids as a {chunk_start_token: [page_id per group]} map, in the same
        token coordinate space the engine hands to to_gpu/from_gpu."""
        pages = getattr(request, "mamba_chunk_pages", None)
        if not pages:
            return None
        cs = self._lmcache_chunk_size
        return {i * cs: p for i, p in enumerate(pages)}

    def _lmc_set_mamba_page_map(self, request: "ReqMeta") -> None:
        m = self._lmc_mamba_page_map(request)
        if m is not None:
            self.mamba_engine.gpu_connector._lmc_chunk_pages = m

    def _lmc_clear_mamba_page_map(self) -> None:
        if self.mamba_engine is not None:
            self.mamba_engine.gpu_connector._lmc_chunk_pages = None

    def _lmc_async_store_enabled(self) -> bool:
        """arc p620 fork delta (2026-11-04, plan P6.20 lane L3): off-thread
        lagged stores, default ON. VLLM_ARC_LMC_ASYNC_STORE=0 restores the
        certified inline (engine-thread) flush byte-exactly."""
        _en = getattr(self, "_lmc_async_store", None)
        if _en is None:
            _en = self._lmc_async_store = (
                os.environ.get("VLLM_ARC_LMC_ASYNC_STORE", "1") != "0"
                # layerwise mode drives the storers from the forward path
                # across many resume points; keep it on the certified
                # inline path (not our certified chain either way).
                and not getattr(self, "use_layerwise", False)
            )
        return _en

    def _lmc_store_machinery(self) -> None:
        """arc p620 L3: lazily create the store lock (+ the arc-lmc-store
        worker thread when the async path is enabled) at the first
        wait_for_save. The lock exists in BOTH modes so every lmcache call
        site guards through one uniform path (uncontended when inline)."""
        if getattr(self, "_lmc_store_lock", None) is None:
            self._lmc_store_queue = queue.Queue(maxsize=2)
            self._lmc_store_lock = threading.RLock()
            if self._lmc_async_store_enabled():
                _t = threading.Thread(
                    target=self._lmc_store_loop,
                    args=(self._lmc_store_queue,),
                    daemon=True,
                    name="arc-lmc-store",
                )
                self._lmc_store_thread = _t
                _t.start()
                logger.info(
                    "LMC store worker ACTIVE (arc p620 L3 off-thread flush, "
                    "queue depth 2, engine-stream ctx; "
                    "VLLM_ARC_LMC_ASYNC_STORE=0 disables)"
                )

    def _lmc_store_loop(self, q: "queue.Queue") -> None:
        """arc p620 L3 worker: drain lagged-store batches FIFO. The body
        runs under the ENGINE stream context so its device ops (the lag
        sync + the D2H gathers) enqueue on the same in-order stream the
        forwards ride — device-side ordering is byte-identical to the
        inline path; only the HOST wait moves off the engine thread. A
        body-level failure drops the batch: unstored chunks recompute on
        later lookups (clean-miss law) — never a partial/poisoned store,
        per-store failures are caught inside the body itself."""
        while True:
            pending, stream = q.get()
            try:
                with torch.xpu.stream(stream), self._lmc_store_lock:
                    self._lmc_flush_body(pending)
            except Exception:
                logger.exception(
                    "LMC off-thread flush failed (batch dropped; unstored "
                    "chunks recompute — clean-miss law)"
                )

    @contextmanager
    def _lmc_lock_guard(self):
        """Serialize this adapter's lmcache-engine calls against the L3
        store worker. None-lock = machinery not created yet = no worker
        exists = no concurrency (single engine thread)."""
        _lock = getattr(self, "_lmc_store_lock", None)
        if _lock is None:
            yield
        else:
            with _lock:
                yield

    def _lmc_flush_pending(self, pending=None) -> None:
        """llm-scaler LMC fix (2026-10-09): execute the one-step-lagged
        stores captured by the previous wait_for_save call. The lag + sync
        guarantees the writing step's KV kernels are enqueued and complete
        before the D2H gathers, killing the cached-zeros divergence.
        Mamba-first ordering law preserved: every pending mamba store runs
        before any attn store, and a failed mamba store drops that
        request's pending attn store so the two engines stay consistent.

        arc p620 fork delta (2026-11-04, plan P6.20 lanes L1+L3): this is
        now a DISPATCHER. r80 (results/2026-11-04-p620-prefill-opt/rig/r80)
        measured the evsync-only form (L1) neutral — on the in-order XPU
        stream a flush-time event sits behind the just-submitted chunk
        forward, so the host wait is the same lockstep either way. The
        block only truly leaves the step path when the WHOLE flush body
        (sync + gathers + CPU-side store insert) runs off the engine
        thread: default hands each pending batch to the arc-lmc-store
        worker captured with the engine stream; queue-full backpressure
        runs the batch inline (the certified behavior, lock-serialized);
        VLLM_ARC_LMC_ASYNC_STORE=0 forces inline always.

        arc p620 L6 (dispatch-late, same day): ``pending`` may carry the
        snapshot wait_for_save took at its top — dispatching that snapshot
        at the TOP made the mamba section below contend with the
        just-started worker body (r82 traces: chunk-step wfs_total p90
        2.3 s while wfs_flush itself is 0.0 ms — the engine waits one full
        body inside the same call). wait_for_save now passes the snapshot
        at its END, after the mamba rows/sweep ran against an idle worker.
        No-arg calls keep the legacy swap-off-self semantics.
        """
        if pending is None:
            pending = getattr(self, "_lmc_pending_stores", None)
            if not pending:
                return
            self._lmc_pending_stores = []
        logger.debug("LMC store lag: flushing %d pending store(s)", len(pending))
        if self._lmc_async_store_enabled() and getattr(
            self, "_lmc_store_thread", None
        ) is not None:
            try:
                self._lmc_store_queue.put_nowait(
                    (pending, torch.xpu.current_stream())
                )
                return
            except queue.Full:
                pass  # backpressure: fall through to inline
        with self._lmc_lock_guard():
            self._lmc_flush_body(pending)

    def _lmc_flush_body(self, pending: list) -> None:
        """The flush itself (former _lmc_flush_pending body). Runs on the
        engine thread (inline mode) or the arc-lmc-store worker (default)
        under the engine stream ctx — same ops, same order, same stream."""
        # One wfs call has passed since these spans were computed; the
        # writing step's kernels are enqueued. Complete them before reading.
        # arc p620 fork delta (2026-11-04, plan P6.20 lane L1 "evsync"):
        # the historical device-wide torch.xpu.synchronize() drains the
        # WHOLE device inside wait_for_save — which the runner's deferred
        # kv-connector finalize calls at the tail of EVERY engine step
        # under spec decode (decode rows keep the pending queue non-empty
        # under LMCACHE_SAVE_DECODE_CACHE=True), so the CPU thread blocks
        # until even the NEXT step's already-submitted forward completes
        # before running its store work — async scheduling degenerates to
        # lockstep (host step time never overlaps device compute).
        # VLLM_ARC_LMC_EVSYNC=0 restores the device sync byte-exactly
        # (A/B + falsification switch, r30 pattern). On the L3 worker the
        # chosen sync blocks the WORKER, never the engine thread.
        if os.environ.get("VLLM_ARC_LMC_EVSYNC", "1") != "0":
            _ev = getattr(self, "_lmc_evsync_event", None)
            if _ev is None:
                _ev = self._lmc_evsync_event = torch.xpu.Event()
            _ev.record()
            _ev.synchronize()
        else:
            torch.xpu.synchronize()
        failed: set[str] = set()
        if self.mamba_engine is not None and self._mamba_kvcaches:
            for kind, rid, token_ids, mask, slot, offset, cfg, pmap in pending:
                if kind != "m":
                    continue
                if pmap is not None:
                    self.mamba_engine.gpu_connector._lmc_chunk_pages = pmap
                try:
                    self.mamba_engine.store(
                        token_ids,
                        mask=mask,
                        kvcaches=self._mamba_kvcaches,
                        slot_mapping=slot,
                        offset=offset,
                        # arc r429: the engine identity tag ALONE, the same
                        # key space as the boundary stores / the seed
                        # retrieve / the scheduler's joint lookup (the
                        # request's own configs scope the attention tier).
                        # (A vestigial seat in the current fork: nothing
                        # appends a kind-"m" pending entry -- the mamba
                        # boundary stores run unlagged in wait_for_save.
                        # Patched for key-space consistency should the lag
                        # path ever return.)
                        request_configs=_arc_kv_tag_only(cfg),
                    )
                except Exception:
                    logger.exception(
                        "Lagged mamba store failed for req %s; dropping its "
                        "pending attn store (consistency law)",
                        rid,
                    )
                    failed.add(rid)
                finally:
                    self._lmc_clear_mamba_page_map()
        else:
            # No mamba engine: every pending mamba closure is vacuous (the
            # snapshot loop only emits them when the engine exists), so
            # nothing to fail.
            pass
        # arc r390 (P7.7b): the idx replay -- after mamba (a mamba failure
        # drops this request's idx rows too: the joint participants stay
        # consistent), before attn (an idx failure must drop the attn
        # store: no attn row may be banked without its idx row, or a later
        # attn hit fires a load whose idx retrieve comes up short -- a
        # request-time death instead of this clean store-time miss).
        idx_failed: set[str] = set()
        if self.qsa_idx_engine is not None and self._idx_kvcaches:
            for kind, rid, token_ids, mask, slot, offset, cfg, _pmap in pending:
                if kind != "i" or rid in failed or rid in idx_failed:
                    continue
                try:
                    self.qsa_idx_engine.store(
                        token_ids,
                        mask=mask,
                        kvcaches=self._idx_kvcaches,
                        slot_mapping=slot,
                        offset=offset,
                        request_configs=cfg,
                    )
                except Exception:
                    logger.exception(
                        "Lagged QSA idx store failed for req %s; dropping "
                        "its pending attn store (consistency law)",
                        rid,
                    )
                    idx_failed.add(rid)
        # arc r396: the extras replay -- after mamba/idx, BEFORE the
        # primary attn store (primary LAST: an extra failure drops the
        # primary store so no primary row is ever banked without its
        # extra rows -- the attn-hit-implies-extra-hit invariant
        # generalized per group; extra rows without the primary row are
        # harmless dead bytes, the scheduler looks up the primary only).
        # Tuple element 7 carries the extra index on "ax" rows.
        extra_failed: set[str] = set()
        if self._attn_extra_engines and self._attn_extra_kvcaches:
            for kind, rid, token_ids, mask, slot, offset, cfg, xidx in pending:
                if kind != "ax" or rid in failed or rid in idx_failed:
                    continue
                if (
                    not isinstance(xidx, int)
                    or not 0 <= xidx < len(self._attn_extra_engines)
                    or xidx >= len(self._attn_extra_kvcaches)
                ):
                    continue
                _xg, _xeng = self._attn_extra_engines[xidx]
                try:
                    _xeng.store(
                        token_ids,
                        mask=mask,
                        kvcaches=self._attn_extra_kvcaches[xidx],
                        slot_mapping=slot,
                        offset=offset,
                        request_configs=cfg,
                    )
                except Exception:
                    logger.exception(
                        "Lagged extra attn store failed for req %s "
                        "(group %d); dropping its pending primary attn "
                        "store (consistency law)",
                        rid,
                        _xg["group_idx"],
                    )
                    extra_failed.add(rid)
        if len(self._attn_kvcaches) > 0:
            kvcaches = self._attn_kvcaches
        else:
            kvcaches = [
                self._arc_attn_pool_view(t)
                for t in self.kv_caches.values()
            ]
        # arc p73 fork delta (2026-11-01, plan P6.13): sliced flush. A
        # deferred one-shot final store (P6.5 rung 2) moves the whole
        # context in ONE contended operation inside a single step — the
        # measured big-store regime (~0.24 GB/s) puts ~4.3 s at 64k into
        # the pre-first-token step, shared with every bystander stream
        # (the M1 end-boundary max-gap + the M2 jam-then-break drain;
        # results/2026-11-01-p65-end-stall-analysis/). LMC_STORE_SLICE_TOKENS
        # (default 0 = off = byte-identical certified behavior) executes
        # at most ~S tokens per flush; the remainder stays pending for
        # the next wfs (fires every step). A slice failure drops the
        # remainder — the clean-miss law is unchanged (unstored chunks
        # recompute; chunks appear atomically per store call).
        _slice_budget = int(os.environ.get("LMC_STORE_SLICE_TOKENS", "0") or 0)
        for entry in pending:
            kind, rid, token_ids, mask, slot, offset, cfg, _pmap = entry
            if (
                kind != "a"
                or rid in failed
                or rid in idx_failed
                or rid in extra_failed
            ):
                continue
            piece = None
            if _slice_budget > 0:
                piece, _cursor, _done = _lmc_slice_store_window(
                    token_ids, mask, slot, offset, _slice_budget,
                    self._lmcache_chunk_size,
                )
            try:
                if piece is None:
                    self.lmcache_engine.store(
                        token_ids,
                        mask=mask,
                        kvcaches=kvcaches,
                        slot_mapping=slot,
                        offset=offset,
                        transfer_spec=None,
                        request_configs=cfg,
                    )
                else:
                    p_tok, p_mask, p_slot, p_off = piece
                    self.lmcache_engine.store(
                        p_tok,
                        mask=p_mask,
                        kvcaches=kvcaches,
                        slot_mapping=p_slot,
                        offset=p_off,
                        transfer_spec=None,
                        request_configs=cfg,
                    )
                    if not _done:
                        self._lmc_pending_stores.append(
                            (
                                kind,
                                rid,
                                token_ids,
                                mask,
                                slot,
                                _cursor,
                                cfg,
                                _pmap,
                            )
                        )
            except Exception:
                logger.exception(
                    "Lagged attn store failed for req %s "
                    "(cached chunk absent; later lookups recompute)",
                    rid,
                )

    @_lmcache_nvtx_annotate
    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        # llm-scaler v133 (async-gate fix): report loads completed by
        # start_load_kv as finished_recving — the scheduler promotes the
        # WAITING_FOR_REMOTE_KS requests and schedules the forward. Loads
        # are inline in the no-forward step, so completion is immediate.
        finished_recving = self._lmc_async_loaded or None
        self._lmc_async_loaded = set()
        return None, finished_recving

    def get_block_ids_with_load_errors(self) -> set[int]:
        """llm-scaler v133 (async-gate fix): blocks whose external load
        failed; the scheduler invalidates them and recomputes the affected
        tokens instead of promoting a poisoned prefix."""
        errs = self._lmc_load_error_blocks
        self._lmc_load_error_blocks = set()
        return errs

    ###################
    # Scheduler side APIs
    ####################

    @_lmcache_nvtx_annotate
    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> int | None:
        """
        Check for external KV cache hit.

        Args:
            request (Request): the request object.
            num_computed_tokens (int): the number of locally
                computed tokens for this request

        Returns:
            the number of tokens that can be loaded from the
            external KV cache beyond what is already computed.
        """
        if self.kv_role == "kv_producer" and not hasattr(
            self.lookup_client, "supports_producer_reuse"
        ):
            return 0

        # Ignore DP attention mock requests (upstream 0.5.6).
        if request.request_id.startswith("mock_req"):
            return 0
        # Degraded mode (upstream 0.5.6): LMCache init failed and no lookup
        # client is available — report no external hits and let vLLM recompute
        # instead of crashing EngineCore during scheduling.
        if self.lookup_client is None:
            return 0

        self._requests_priority[request.request_id] = request.priority

        token_ids = request.prompt_token_ids

        # If the request has multimodal hashes, apply them to the token ids
        mm_hashes, mm_positions = extract_mm_features(request)
        if mm_hashes and mm_positions:
            # TODO(Jiayi): Optimize this
            token_ids_tensor = torch.tensor(request.prompt_token_ids)
            apply_mm_hashes_to_token_ids(token_ids_tensor, mm_hashes, mm_positions)
            token_ids = token_ids_tensor.tolist()

        if request.sampling_params:
            request_configs = extract_request_configs(request.sampling_params)
        else:
            # arc r429: the lookup composes the same key space as the
            # stores (the engine tag alone).
            request_configs = _arc_kv_tag_apply(None)

        if self.skip_last_n_tokens > 0:
            assert token_ids is not None
            token_ids = token_ids[: -self.skip_last_n_tokens]
        lookup_id = request.request_id if self.async_loading else str(uuid.uuid4())

        self._lookup_requests_in_step.append(lookup_id)

        num_external_hit_tokens = self.lookup_client.lookup(
            token_ids,
            lookup_id=lookup_id,
            request_configs=request_configs,
        )

        # llm-scaler v136: joint (attn ∩ mamba) hit over the dedicated
        # mamba zmq lookup pair. The mamba engine banks a boundary state
        # per 512-token chunk (registry snapshots), so a hit here means a
        # resumeable recurrent state exists at that depth. The worker
        # books exactly the joint depth as computed; a mamba miss clamps
        # the promise to 0 and the request recomputes cleanly (the old
        # null-page shortfall crash is unreachable by construction).
        if (
            num_external_hit_tokens is not None
            and num_external_hit_tokens > 0
            and self._mamba_lookup_client is not None
        ):
            # llm-scaler v136: the mamba engine answers with the deepest
            # BANKED boundary (scheduler chunk ends are the only
            # materializable states, so early chunk keys can be absent),
            # NOT a consecutive-prefix hit. Bound the scan by the attn hit
            # (the joint depth can never exceed it) and keep
            # request_configs to the engine identity tag ALONE so the key
            # space matches the store side, which banks boundaries with the
            # same tag (arc r429; pre-r429 both sides passed None).
            #
            # arc p43a fork delta (2026-10-29): never let the joint depth
            # reach num_tokens. The full-hit -1 law below (recompute the
            # last token) would resume at L-1, where no banked boundary
            # exists: the s(L) seed shares running column ceil(L/bs)-1 with
            # L-1, PASSES the glue's column check, and double-consumes the
            # last token's SSM update (silent corruption). Bound the m-walk
            # at L-1: same-L re-hits resume at the deepest banked boundary
            # below L (7168 for 8k prompts) exactly as pre-p43a, while the
            # B=L boundary banked by the re-serve sweep serves continuation
            # prompts (L' > L), where the -1 law cannot fire.
            _m_bound = num_external_hit_tokens
            if _m_bound >= request.num_tokens:
                _m_bound = request.num_tokens - 1
            m_hit = self._mamba_lookup_client.lookup(
                token_ids[:_m_bound],
                lookup_id=f"m-{request.request_id}",
                # arc r429: the engine identity tag ALONE -- the same key
                # space as the mamba stores and the seed retrieve.
                request_configs=_arc_kv_tag_only(),
            )
            self._mamba_lookup_ids.append(f"m-{request.request_id}")
            if m_hit is None:
                m_hit = 0
            m_hit = m_hit // self._lmcache_chunk_size * self._lmcache_chunk_size
            if m_hit < num_external_hit_tokens:
                logger.debug(
                    "LMC joint lookup: req=%s attn_hit=%d mamba_hit=%d -> %d",
                    request.request_id,
                    num_external_hit_tokens,
                    m_hit,
                    m_hit,
                )
                num_external_hit_tokens = m_hit

        if num_external_hit_tokens is None:
            logger.debug(
                "Reqid: %s, Total tokens %d, LMCache hit tokens: None.",
                request.request_id,
                request.num_tokens,
            )
            return None

        # When prompt length is divisible by the block size and all
        # blocks are cached, we need to recompute the last token.
        # This will be removed in the future if vLLM's scheduler provides
        # a better support for this case.
        need_to_allocate = num_external_hit_tokens - num_computed_tokens

        # In, full-prompt-hit case, we need to recompute the last token
        if num_external_hit_tokens == request.num_tokens:
            need_to_allocate -= 1

        logger.debug(
            "Reqid: %s, Total tokens %d, LMCache hit tokens: %d, need to load: %d",
            request.request_id,
            request.num_tokens,
            num_external_hit_tokens,
            need_to_allocate,
        )

        self.load_specs[request.request_id] = LoadSpec(
            vllm_cached_tokens=num_computed_tokens,
            lmcache_cached_tokens=num_external_hit_tokens,
            can_load=False,
        )

        if need_to_allocate <= 0:
            self._lmc_async_pending.discard(request.request_id)
            return 0

        # llm-scaler v133 (async-gate fix): a real allocation means a real
        # load — gate this request through the async handshake (load in a
        # dedicated no-forward step) instead of racing the forward.
        self._lmc_async_pending.add(request.request_id)
        return need_to_allocate

    @_lmcache_nvtx_annotate
    def update_state_after_alloc(
        self,
        request: "Request",
        num_external_tokens: int,
        blocks: "KVCacheBlocks | None" = None,
    ):
        """
        Update KVConnector state after temporary buffer alloc.

        For SharedStorageConnector, update _request_needs_load
        if the CacheManager this allocated blocks for us.
        """

        # Clear local status in lookup client when a new request is
        # successfully scheduled.
        self.lookup_client.clear_lookup_status(request.request_id)
        # llm-scaler v136: the mamba client's lookup_id is deterministic
        # (f"m-{request_id}"), so its cached status must be cleared too.
        if self._mamba_lookup_client is not None:
            self._mamba_lookup_client.clear_lookup_status(
                f"m-{request.request_id}"
            )

        kv_transfer_params = (
            request.kv_transfer_params
            if hasattr(request, "kv_transfer_params")
            else None
        )

        if kv_transfer_params is not None and "disagg_spec" in kv_transfer_params:
            req_disagg_spec = kv_transfer_params["disagg_spec"]

            receiver_id = req_disagg_spec["receiver_host"] + str(
                req_disagg_spec["receiver_init_port"]
            )

            disagg_spec = DisaggSpec(
                req_id=req_disagg_spec["req_id"],
                receiver_id=receiver_id,
                receiver_host=req_disagg_spec["receiver_host"],
                receiver_init_port=req_disagg_spec["receiver_init_port"],
                receiver_alloc_port=req_disagg_spec["receiver_alloc_port"],
            )

            tmp_disagg_tracker[request.request_id] = disagg_spec
        self._unfinished_requests[request.request_id] = request

        if request.request_id not in self.load_specs:
            # No KV tokens from external KV cache, return
            return

        if num_external_tokens == 0:
            # No need to load anything
            self.load_specs[request.request_id].can_load = False
            return

        # Only check for non-prompt-hit case
        if (
            self.load_specs[request.request_id].lmcache_cached_tokens
            != request.num_tokens
        ):
            assert (
                num_external_tokens > 0
                and num_external_tokens
                == self.load_specs[request.request_id].lmcache_cached_tokens
                - self.load_specs[request.request_id].vllm_cached_tokens
            ), (
                f"Mismatch in number of tokens: {num_external_tokens} vs "
                f"{self.load_specs[request.request_id].lmcache_cached_tokens} -"
                f" {self.load_specs[request.request_id].vllm_cached_tokens}"
                f" for request {request.request_id}"
            )

        self.load_specs[request.request_id].can_load = True

        # llm-scaler v133 (async-gate fix): the scheduler will skip this
        # request (WAITING_FOR_REMOTE_KS, zero scheduled tokens), so it
        # never reaches scheduled_new_reqs in build_connector_meta. Build
        # the load ReqMeta HERE — consuming the load spec — and stage it
        # for the next build_connector_meta, which drains it into the
        # connector metadata of the dedicated no-forward load step.
        if request.request_id in self._lmc_async_pending:
            self._lmc_async_pending.discard(request.request_id)
            spec = self.load_specs.pop(request.request_id)
            num_tokens_to_compute = (
                spec.vllm_cached_tokens + num_external_tokens
            )
            # Build the tracker directly from the live Request + the
            # allocated KVCacheBlocks — RequestTracker.from_new_request
            # duck-types NewRequestData (.req_id/.block_ids), which the
            # scheduler-side Request does not provide.
            if blocks is None:
                raise RuntimeError(
                    f"Async load for req {request.request_id} has no "
                    f"allocated blocks; cannot build load metadata"
                )
            mm_hashes, mm_positions = extract_mm_features(request)
            request_tracker = RequestTracker(
                req_id=request.request_id,
                prompt_len=len(request.prompt_token_ids),
                token_ids=request.prompt_token_ids[
                    :num_tokens_to_compute
                ].copy(),
                allocated_block_ids=[
                    list(g) for g in blocks.get_block_ids()
                ],
                num_saved_tokens=spec.lmcache_cached_tokens,
                disagg_spec=tmp_disagg_tracker.pop(request.request_id, None),
                mm_hashes=mm_hashes,
                mm_positions=mm_positions,
                # No stores on the load step — the post-promotion step
                # rebuilds a pure-store meta from the real block table.
                skip_save=True,
                request_configs=(
                    extract_request_configs(request.sampling_params)
                    if request.sampling_params
                    else _arc_kv_tag_apply(None)  # arc r429: same key space
                ),
            )
            self._request_trackers[request.request_id] = request_tracker
            req_meta = ReqMeta.from_request_tracker(
                request_tracker,
                self._block_size,
                self._lmcache_chunk_size,
                load_spec=spec,
                discard_partial_chunks=self._discard_partial_chunks,
                save_decode_cache=self._save_decode_cache,
                mamba_group_idx=self._mamba_group_idx,
                mamba_block_size=self._mamba_tokens_per_page,
                attn_group_idx=self._fa_group_idx,
                mamba_group_idxs=self._mamba_group_ids,
                # arc r396: the primary attention group's OWN block size
                # (spec block, post-HMA-align) + the extra groups.
                attn_block_size=self._attn_block_size,
                attn_extra_groups=(self._attn_extra_groups or None),
                # Tail (running-state) page for the load's boundary->tail
                # mirror; boundary = the loaded region's end (vllm cached
                # + external), same formula as the scheduled branch.
                mamba_tail_idx=(
                    (num_tokens_to_compute + self._mamba_tokens_per_page - 1)
                    // self._mamba_tokens_per_page
                    - 1
                    if (spec.can_load and self._mamba_group_idx is not None)
                    else None
                ),
            )
            if req_meta is not None:
                self._lmc_async_load_metas[request.request_id] = req_meta

    @_lmcache_nvtx_annotate
    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        """Attach the connector metadata to the request object.

        This function should NOT modify other fields in the scheduler_output
        except the `kv_connector_metadata` field.
        Also, calling this function will reset the state of the connector.

        Args:
            scheduler_output (SchedulerOutput): the scheduler output object.
        """

        force_skip_save = self.kv_role == "kv_consumer" or self.force_skip_save

        meta = LMCacheConnectorMetadata()

        # set and update lookup requests for unpin
        meta.lookup_requests_in_step = self._lookup_requests_in_step
        self._lookup_requests_in_step = []
        # llm-scaler v136: mamba boundary-lookup ids for the worker's unpin
        # mirror (deterministic "m-<req_id>").
        meta.mamba_lookup_ids = self._mamba_lookup_ids
        self._mamba_lookup_ids = []

        # llm-scaler v133 (async-gate fix): drain load metas staged by
        # update_state_after_alloc for requests sitting in
        # WAITING_FOR_REMOTE_KS — they are absent from scheduled_new_reqs
        # by design. The worker's no-forward step consumes them.
        if self._lmc_async_load_metas:
            for _rid, _meta in self._lmc_async_load_metas.items():
                meta.add_request(_meta)
                logger.debug(
                    "LMC async load meta staged for req %s (no-forward step)",
                    _rid,
                )
            self._lmc_async_load_metas = {}

        for finished_req_id in scheduler_output.finished_req_ids:
            self._request_trackers.pop(finished_req_id, None)
            self._unfinished_requests.pop(finished_req_id, None)

        for request in scheduler_output.scheduled_new_reqs:
            # Right now, we only load KV for new requests
            load_spec = self.load_specs.pop(request.req_id, None)
            num_tokens_to_compute = (
                request.num_computed_tokens
                + scheduler_output.num_scheduled_tokens[request.req_id]
            )
            lmcache_cached_tokens = 0
            if load_spec is not None:
                lmcache_cached_tokens = load_spec.lmcache_cached_tokens
            request_priority = self._requests_priority.pop(request.req_id, 0)

            skip_save = force_skip_save or (
                self.config.priority_limit is not None
                and request_priority > self.config.priority_limit
            )

            request_tracker = RequestTracker.from_new_request(
                self.config,
                request,
                num_tokens_to_compute,
                lmcache_cached_tokens,
                skip_save,
            )
            self._request_trackers[request.req_id] = request_tracker

            req_meta = ReqMeta.from_request_tracker(
                request_tracker,
                self._block_size,
                self._lmcache_chunk_size,
                load_spec=load_spec,
                discard_partial_chunks=self._discard_partial_chunks,
                save_decode_cache=self._save_decode_cache,
                mamba_group_idx=self._mamba_group_idx,
                mamba_block_size=self._mamba_tokens_per_page,
                attn_group_idx=self._fa_group_idx,
                mamba_group_idxs=self._mamba_group_ids,
                # arc r396: the primary attention group's OWN block size
                # (spec block, post-HMA-align) + the extra groups.
                attn_block_size=self._attn_block_size,
                attn_extra_groups=(self._attn_extra_groups or None),
                # llm-scaler LMC fix: tail (running-state) page for the
                # load's boundary->tail mirror. Only loads need it; index
                # mirrors preprocess_mamba's curr_state_idx (spec cancels).
                mamba_tail_idx=(
                    (num_tokens_to_compute + self._mamba_tokens_per_page - 1)
                    // self._mamba_tokens_per_page
                    - 1
                    if (
                        load_spec is not None
                        and load_spec.can_load
                        and self._mamba_group_idx is not None
                    )
                    else None
                ),
            )
            if req_meta is not None:
                meta.add_request(req_meta)

        cached_reqs = scheduler_output.scheduled_cached_reqs

        # NOTE: For backward compatibility with vllm version < 0.9.2,
        # In the latest vllm version, the type of scheduled_cached_reqs has
        # changed from list to object `CachedRequestData`
        if isinstance(cached_reqs, list):
            for i, req in enumerate(cached_reqs):
                request_tracker = self._request_trackers[req.req_id]
                request_tracker.update(req.new_token_ids, req.new_block_ids)

                req_meta = ReqMeta.from_request_tracker(
                    request_tracker,
                    self._block_size,
                    self._lmcache_chunk_size,
                    load_spec=None,
                    discard_partial_chunks=self._discard_partial_chunks,
                    mamba_group_idx=self._mamba_group_idx,
                    mamba_block_size=self._mamba_tokens_per_page,
                    attn_group_idx=self._fa_group_idx,
                    mamba_group_idxs=self._mamba_group_ids,
                    # arc r396: the primary attention group's OWN block
                    # size (spec block, post-HMA-align) + the extras.
                    attn_block_size=self._attn_block_size,
                    attn_extra_groups=(self._attn_extra_groups or None),
                )
                if req_meta is not None:
                    meta.add_request(req_meta)
            return meta

        for i, req_id in enumerate(cached_reqs.req_ids):
            request_tracker = self._request_trackers[req_id]
            num_new_tokens = scheduler_output.num_scheduled_tokens[req_id]
            if cached_request := self._unfinished_requests.get(req_id):
                num_current_tokens = len(request_tracker.token_ids)
                new_token_ids = cached_request.all_token_ids[
                    num_current_tokens : num_current_tokens + num_new_tokens
                ]
            else:
                raise ValueError(
                    f"Request {req_id} is not in _unfinished_requests, "
                    f"but it is scheduled to be cached"
                )
            new_block_ids = cached_reqs.new_block_ids[i]

            request_tracker.update(new_token_ids, new_block_ids)

            req_meta = ReqMeta.from_request_tracker(
                request_tracker,
                self._block_size,
                self._lmcache_chunk_size,
                load_spec=None,
                discard_partial_chunks=self._discard_partial_chunks,
                save_decode_cache=self._save_decode_cache,
                mamba_group_idx=self._mamba_group_idx,
                mamba_block_size=self._mamba_tokens_per_page,
                attn_group_idx=self._fa_group_idx,
                mamba_group_idxs=self._mamba_group_ids,
                # arc r396: the primary attention group's OWN block size
                # (spec block, post-HMA-align) + the extra groups.
                attn_block_size=self._attn_block_size,
                attn_extra_groups=(self._attn_extra_groups or None),
            )
            if req_meta is not None:
                meta.add_request(req_meta)

        return meta

    @_lmcache_nvtx_annotate
    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        params = (
            request.kv_transfer_params
            if hasattr(request, "kv_transfer_params")
            else None
        )
        return_params = None

        # NOTE: Used to stream back the first token
        # for disagg prefill
        if params is not None and "ret_first_tok" in params:
            return_params = {
                "first_tok": request._output_token_ids[0],
            }

        return False, return_params
