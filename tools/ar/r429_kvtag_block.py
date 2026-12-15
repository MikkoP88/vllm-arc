"""r429 -- THE KEY-IDENTITY REGISTRY + THE VALUE CAPTURE-LADDER overlay block
+ its maker.

The r429 adapter patch (vllm_v1_adapter.py) composes ONE role-symmetric
engine KV-dtype identity signature (lmcache.tag.kv_dtype) into every
LMCache key seat -- the F1 gap the r426/r427 banks located: a
CacheEngineKey is (model_name, world_size, worker_id, chunk_hash, dtype),
so two engine boots whose KV caches are NOT byte-compatible (a different
idx dtype, a different mamba state dtype, a different cache mode) share
one key space, and a persistent tier would cross-load them. This block
closes the tag's claim by capture and walks the VALUE path it guards,
end to end (the plan's CAP-1..CAP-4 ladder, the r424/r427 registry
pattern EXTENDED -- the overlay probe at the connector seats, the proven
in-image bind, zero serve delta):

  [kvkey]  the KEY SEAT (TokenDatabase._make_key_by_hash -- defined ONCE
           on the ABC; ChunkedTokenDatabase and SegmentTokenDatabase both
           call it): every key this process makes, cfg= / tag= / lost= /
           sig8= (+ the full signature once per new value).
  [kvop]   the ENGINE OPS (LMCacheEngine.store / retrieve / lookup):
           keys= the keys the op made, tag= of them tagged, the
           cumulative kn/kt/ku/kl counters; [kvhit] the lookup
           authority's StorageManager.batched_contains.
  [cap1]   POOL-VIEW, the store SOURCE (armed window only): idx pool
           blocks re-gathered after the real from_gpu vs the object;
           mamba frozen boundary seed vs the object prefix.
  [cap2]   MEMORYOBJ, the STORE COPY (armed only): the object's md5
           BEFORE the real StorageManager.batched_put (it ref-counts every
           object down) + the CAP-1 link term c1=.
  [cap3]   STORAGE, the READ-BACK (always): at batched_get, the object the
           backend returned -- judged= / rt= against the key's armed put.
  [cap4]   RESTORE, the LOAD PLACEMENT (always): idx pool blocks read back
           after the real to_gpu vs the object; the mamba holder the
           connector parked (hold=) and the TRUE placement -- the p41
           glue's _lmc_seed_write pool pages read back vs the seed (eqp=).

The in-image seats (read from the p74t image, lmcache 0.5.6+arc1 --
cache_engine.py d311f903, storage_manager.py b65d3aac, token_database.py
fb2ab784):
  LMCacheEngine.store      synchronous: process_tokens -> allocate ->
                           gpu_connector.batched_from_gpu -> storage_manager
                           .batched_put
  LMCacheEngine.retrieve   _process_tokens_internal -> storage_manager
                           .batched_get(keys=, location=)
  LMCacheEngine.lookup     process_tokens + storage_manager.batched_contains
                           (the "m-*" boundary walk: per-key contains)
  StorageManager.batched_put   backend.batched_submit_put_task, then
                               memory_obj.ref_count_down() on EVERY object
  StorageManager.batched_get   the first active backend's
                               batched_get_blocking (LocalCPUBackend is
                               zero-copy: the hot cache holds the very
                               MemoryObj the pool allocated)
THE LIVE-CONFIG LAW: local_cpu=True, local_disk=None, remote_url=None --
NO persistent tier across boots, so the cross-boot cross-load A/B is
impossible by construction in this deployment. The isolation proof (two
identities, one StorageManager: cross-tag MISS / same-tag HIT) is the
in-image offline proof's (r429_tagproof.py); the live leg proves the
claim it can -- every key at every seat carries the declared signature
-- and walks the value chain.

THE SEAT LAWS (each from the committed kit bytes):
  the connector outer wrap lands ONLY on a method that already carries
  the r427 mark (_arc_mx_mark) -- never over a bare method (the r427
  registry must see every transfer first), and never sets that mark
  itself (its own is _arc_kv_mark, the re-entry discriminator);
  the seed write is the glue module's global AND the mamba_utils module
  attribute (arc_p41_patch aliases the same module object) -- both
  names are read at call time, so both are swapped to ONE wrapper;
  the key seat, the engine ops and the storage manager are lmcache
  classes -- installed by a deferred poll (this body runs inside
  lmcache's own import chain: the detector wheel hook), never imported
  by the boot (the r427 import-order law).
  the labels come from LMCacheEngineBuilder._instances (the live
  registry), by identity -- never from a pinned name.

THE STREAM LAW: the boot lines ([kvwrap] / [kvseedwrap]) ride stderr;
the registry lines print at transfer time on stdout like every other
registry. Capture only: the worst case is a *-FAIL line, never a raised
engine. THE ARM LAW: the block is INERT unless VLLM_ARC_R429_LADDER=1
(the live serve and the r429 tag proof set it; the three pinned preflight
proofs assert exact stdout/stderr slices against the r427 vehicle, so the
appended block must never install beside them). The emitted file is the
tracked r427 vehicle BYTE-IDENTICAL plus ONE blank line plus this block
(the P0c prefix law, asserted by the maker; the maker is md5-gated on
the r427 source).
"""

import hashlib
import sys
from pathlib import Path

SRC = Path("tools/ar/r427_overlays/r427_mxrt_probe_det.py")
SRC_MD5 = "52cef638be7e194a0e3baacf780c246f"
DST = Path("tools/ar/r429_overlays/r429_kvtag_probe_det.py")
DIFF = Path("tools/ar/r429_overlays/DERIVATION-r429-kvtag.txt")

KV_BLOCK = r'''
# ---- THE r429 KEY-IDENTITY REGISTRY + THE VALUE CAPTURE LADDER
# (appended by the r429 generator; every byte above is the r427 vehicle,
# byte-identical). ----
# The r429 adapter patch composes ONE role-symmetric engine KV-dtype
# identity signature (lmcache.tag.kv_dtype) into every LMCache key seat.
# This block closes that claim by capture and walks the VALUE path it
# guards, end to end (the plan's CAP-1..CAP-4 ladder):
#   [kvkey]  THE KEY SEAT -- every CacheEngineKey this process makes
#            (TokenDatabase._make_key_by_hash, defined ONCE on the ABC;
#            both token databases call it): cfg= the request-configs
#            presence, tag= the tag in the KEY, lost= the cfg carried it
#            and the key did not, sig8= the tag value's md5 prefix (the
#            full signature once per new value -- the key-space line the
#            boot [kvtag] line declares), dt= the key's dtype term,
#            h= the chunk hash. The counters never stop (kn/kt/ku/kl
#            ride every [kvop] line) after the per-key lines cap.
#   [kvop]   THE ENGINE OPS -- store / retrieve / lookup on
#            LMCacheEngine: keys= the keys this op made, tag= of them
#            tagged, ret= (lookup) the hit depth; [kvhit] the lookup
#            authority's batched_contains (n / hit / tag).
#   [cap1]   POOL-VIEW, the store SOURCE (armed window only): idx -- the
#            pool blocks re-gathered AFTER the real from_gpu vs the
#            object it filled (eq=<layers equal>/<layers>); mam -- the
#            frozen boundary seed vs the object prefix (eq=, pad=,
#            pages=).
#   [cap2]   MEMORYOBJ, the STORE COPY (armed only): the object's md5
#            BEFORE the real put (batched_put ref-counts every object
#            down); c1= the CAP-1 link -- mx:1 = the exact object the r427
#            registry saw at the connector seat (idx/mam, whole-object
#            digest); rt:h/n = the r424 row-registry hits (attention).
#   [cap3]   STORAGE, the READ-BACK (always): at batched_get, the object
#            the backend returned -- judged= the key had an armed put,
#            rt= its digest equals that put's (THE STORE->LOAD TERM).
#   [cap4]   RESTORE, the LOAD PLACEMENT (always): idx -- the pool blocks
#            read back AFTER the real to_gpu vs the object; mam -- the
#            holder the connector parked (hold=) and the TRUE placement,
#            the p41 glue's _lmc_seed_write pool pages read back vs the
#            seed (eqp=), eq3= the seed is a cap3 load, eqh= a parked
#            holder. (Attention's CAP-1/CAP-4 are the r420 fm seam:
#            [fm2] frozen pool rows vs the stored bundle, [fm3] the
#            written pool rows vs the loaded bundle.)
# Every line names its object by digest (dg=): cap1 <-> cap2 <-> cap3
# <-> cap4 either carry the same bytes or the chain breaks at a NAMED
# seat. Capture only: the worst case is a *-FAIL line, never a raised
# engine. The boot lines ([kvwrap] / [kvseedwrap]) ride stderr (the r427
# stream law); the registry lines print on stdout like every other.
_KV_PID = os.getpid()
_KV_TAG = "kv_dtype"  # the engine identity tag name (lmcache.tag.kv_dtype)
_KV_PFX = "lmcache.tag."
_KV_FLAG = _RT_P1_FLAG  # the runner's arm signal (every registry rides it)
_KV_KEYMAX = 60000  # per-key lines per process; the counters never stop
_KV_LOCK = threading.Lock()
_KV_CTX = threading.local()  # the op context the key seat counts into
_KV_KN = [0]  # keys made (per process)
_KV_KT = [0]  # ... carrying the tag
_KV_KU = [0]  # ... untagged
_KV_KL = [0]  # ... tag-lost (the cfg carried it, the key did not)
_KV_SIGS = {}  # tag value -> the first key index that carried it
_KV_PUT = {}  # id(storage_manager) -> {key string: the armed put's md5}
_KV_PUTN = [0]  # armed objects hashed at the put seat
_KV_GETN = [0]  # objects hashed at the get seat
_KV_DG3 = {}  # tier -> the load-side object digests (cap3)
_KV_HDG = set()  # the mamba holder digests the connector parked
_KV_LM = ("lmcache.v1.token_database", "lmcache.v1.cache_engine",
          "lmcache.v1.storage_backend.storage_manager")
_KV_SEED_MOD = "vllm_gaudi.xpu.patches.mamba_lmcache_glue"
_KV_SEED_MU = "vllm.v1.worker.mamba_utils"
# THE ARM LAW: this block is INERT (no installs, no boot lines, no poll
# threads -- a truly zero-delta exec) unless the env names it. The three
# pinned preflight proofs (r420 / r424 / r428) exec THE OVERLAY THE LEG
# SERVES and assert EXACT stdout/stderr slices on their own registry
# lines; they were authored against the r427 vehicle, not this block, so
# this block must never install beside them. The live leg sets the env in
# the serve launch env; the r429 tag proof sets it for its own exec arms.
_KV_ARM = os.environ.get("VLLM_ARC_R429_LADDER") == "1"


def _kv_sig(cfg):
    """The engine identity tag value in a request-configs mapping, or None."""
    try:
        v = cfg.get(_KV_PFX + _KV_TAG)
    except AttributeError:
        return None
    return None if v is None else str(v)


def _kv_ktags(key):
    """The key's own tag table ({name: value}) -- read from the KEY."""
    out = {}
    try:
        for name, val in (getattr(key, "tags", None) or ()):
            out[str(name)] = str(val)
    except Exception:  # noqa: BLE001
        pass
    return out


def _kv_note_key(key, cfg):
    """The key seat's record. THE LOST TERM: the request configs carried the
    tag and the made key does not -- the seat dropped it (the F1 defect's
    last hiding place). The full signature prints once per NEW tag value
    per process: the census pins it byte-equal to the boot [kvtag] sig."""
    with _KV_LOCK:
        i = _KV_KN[0]
        _KV_KN[0] += 1
        incfg = _kv_sig(cfg)
        sig = _kv_ktags(key).get(_KV_TAG)
        hastag = int(sig is not None)
        if hastag:
            _KV_KT[0] += 1
        else:
            _KV_KU[0] += 1
        lost = int(incfg is not None and not hastag)
        _KV_KL[0] += lost
        ctx = getattr(_KV_CTX, "op", None)
        if ctx is not None:
            ctx[0] += 1
            ctx[1] += hastag
        if i >= _KV_KEYMAX:
            if i == _KV_KEYMAX:
                print(f"[kvkey] CAP n={i} pid={_KV_PID}", flush=True)
            return
        fresh = hastag and sig not in _KV_SIGS
        if fresh:
            _KV_SIGS[sig] = i
        tail = f" sig={sig}" if fresh else ""
        print(f"[kvkey] n={i} cfg={int(bool(cfg))} tag={hastag} lost={lost} "
              f"sig8={'-' if sig is None else hashlib.md5(sig.encode()).hexdigest()[:8]} "
              f"dt={getattr(key, 'dtype', None)} "
              f"h={getattr(key, 'chunk_hash', None)} pid={_KV_PID}{tail}",
              flush=True)


def _kv_wrap_mk(fn):
    # over TokenDatabase._make_key_by_hash (the ABC) and any subclass
    # override: the real key is made first, then recorded
    def wrapped(self, chunk_hash, request_configs=None, *a, **kw):
        key = fn(self, chunk_hash, request_configs, *a, **kw)
        try:
            _kv_note_key(key, request_configs)
        except Exception as e:  # noqa: BLE001
            print(f"[kvkey] KEY-FAIL {e!r} pid={_KV_PID}", flush=True)
        return key

    wrapped._arc_kv_mark = True
    wrapped.__name__ = "_make_key_by_hash"
    return wrapped


def _kv_install_mk(cls):
    # the ABC first, then every subclass that carries its OWN override (a
    # subclass without one resolves the ABC's wrapper through the MRO)
    n = 0
    fn = cls.__dict__.get("_make_key_by_hash")
    if fn is not None:
        if not getattr(fn, "_arc_kv_mark", False):
            cls._make_key_by_hash = _kv_wrap_mk(fn)
        n += 1
    for sub in cls.__subclasses__():
        n += _kv_install_mk(sub)
    return n


def _kv_tier(conn):
    cname = type(conn).__name__ if conn is not None else "-"
    if cname == "MambaPageConnector":
        return "mam"
    if cname == "QSAIdxPageConnector":
        return "idx"
    return "attn"


def _kv_instances():
    try:
        b = sys.modules["lmcache.v1.cache_engine"].LMCacheEngineBuilder
        return list(getattr(b, "_instances", {}).items())
    except Exception:  # noqa: BLE001
        return []


def _kv_short(name):
    return name.split("vllm-instance-")[-1]


def _kv_lab_eng(engine):
    for name, inst in _kv_instances():
        if inst is engine:
            return _kv_short(name), _kv_tier(
                getattr(engine, "gpu_connector", None))
    return "?", _kv_tier(getattr(engine, "gpu_connector", None))


def _kv_lab_sm(sm):
    for name, inst in _kv_instances():
        if getattr(inst, "storage_manager", None) is sm:
            return _kv_short(name), _kv_tier(
                getattr(inst, "gpu_connector", None))
    return "?", "-"


def _kv_wrap_op(fn, op):
    # LMCacheEngine.store / retrieve / lookup: the thread-local op context
    # counts the keys this op makes (the key seat runs on the same thread,
    # synchronously inside the op -- the lookup server thread included)
    def wrapped(self, *a, **kw):
        ctx = [0, 0]
        _KV_CTX.op = ctx
        try:
            ret = fn(self, *a, **kw)
        finally:
            _KV_CTX.op = None
        try:
            if op == "lookup":
                cfg = a[6] if len(a) > 6 else kw.get("request_configs")
                lid = a[4] if len(a) > 4 else kw.get("lookup_id")
                walk = ("m" if str(lid).startswith("m-") else "a") if lid else "-"
                rt = f" ret={ret}" if isinstance(ret, int) else ""
            else:
                cfg = kw.get("request_configs")
                walk = "-"
                rt = ""
            lab, tier = _kv_lab_eng(self)
            with _KV_LOCK:
                kn, kt, ku, kl = _KV_KN[0], _KV_KT[0], _KV_KU[0], _KV_KL[0]
            print(f"[kvop] op={op} eng={lab} tier={tier} cfg={int(bool(cfg))} "
                  f"keys={ctx[0]} tag={ctx[1]} walk={walk} kn={kn} kt={kt} "
                  f"ku={ku} kl={kl}{rt} pid={_KV_PID}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[kvop] OP-FAIL op={op} {e!r} pid={_KV_PID}", flush=True)
        return ret

    wrapped._arc_kv_mark = True
    wrapped.__name__ = op
    return wrapped


def _kv_attn_rows(t):
    """The attention object's rows in the r424 registry's own form (per-layer
    K/V byte slices, layer order) -> (hits, n, p1n, zhits), or None when the
    layout is not the KV_2LTD [2, L, T, HS] form."""
    if t.dim() != 4 or int(t.shape[0]) != 2:
        return None
    n = int(t.shape[2])
    if n <= 0:
        return None
    raws = [_fm_raw(t[:, lid, :, :].transpose(0, 1))
            for lid in range(int(t.shape[1]))]
    rbs = _rt_row_bytes(raws, n)
    hits = p1n = zhits = 0
    for j in range(n):
        parts = _rt_row_parts(raws, rbs, j)
        dg = _rt_row_digest(parts)
        if dg in _RT_ROWS:
            hits += 1
            p1n += int(dg in _RT_P1)
            zhits += int(_rt_is_zero(parts))
    return hits, n, p1n, zhits


def _kv_c1(tier, t, raw):
    """The CAP-1 link term for a [cap2]/[cap3] line: were these exact bytes
    registered at the store-side pool readback? idx/mam: the whole object
    (the r427 registry, by md5 digest); attention: each token row (the r424
    registry)."""
    if tier in ("idx", "mam"):
        reg = _MX_ROWS.get(tier) or {}
        return f"c1=mx:{int(hashlib.md5(raw).digest() in reg)}"
    if tier == "attn":
        r = _kv_attn_rows(t)
        if r is None:
            return "c1=rt:layout"
        return f"c1=rt:{r[0]}/{r[1]}:p{r[2]}:z{r[3]}"
    return "c1=-"


def _kv_wrap_put(fn):
    # CAP-2 over StorageManager.batched_put (armed puts only): the digest
    # is taken BEFORE the real put
    def wrapped(self, keys, memory_objs, *a, **kw):
        try:
            if os.path.exists(_KV_FLAG):
                lab, tier = _kv_lab_sm(self)
                reg = _KV_PUT.setdefault(id(self), {})
                for k, o in zip(keys, memory_objs):
                    raw, t = _fm_raw(o.tensor), o.tensor
                    dg = hashlib.md5(raw).hexdigest()
                    reg[k.to_string()] = dg
                    with _KV_LOCK:
                        _KV_PUTN[0] += 1
                        pi = _KV_PUTN[0]
                    print(f"[cap2] eng={lab} i={pi} h={k.chunk_hash} dg={dg} "
                          f"bytes={len(raw)} tag={int(_KV_TAG in _kv_ktags(k))} "
                          f"{_kv_c1(tier, t, raw)} arm=1 pid={_KV_PID}",
                          flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[cap2] CAP-FAIL {e!r} pid={_KV_PID}", flush=True)
        return fn(self, keys, memory_objs, *a, **kw)

    wrapped._arc_kv_mark = True
    wrapped.__name__ = "batched_put"
    return wrapped


def _kv_wrap_get(fn):
    # CAP-3 over StorageManager.batched_get (always): the object the
    # backend returned, judged against the key's ARMED put
    def wrapped(self, keys=None, location=None, *a, **kw):
        objs = fn(self, keys, location, *a, **kw)
        try:
            lab, tier = _kv_lab_sm(self)
            reg = _KV_PUT.get(id(self)) or {}
            d3 = _KV_DG3.setdefault(tier, set())
            miss = 0
            for k, o in zip(keys, objs):
                if o is None:
                    miss += 1
                    continue
                raw, t = _fm_raw(o.tensor), o.tensor
                dg = hashlib.md5(raw).hexdigest()
                d3.add(dg)
                pdg = reg.get(k.to_string())
                judged = int(pdg is not None)
                rt = int(dg == pdg) if judged else -1
                with _KV_LOCK:
                    _KV_GETN[0] += 1
                    gi = _KV_GETN[0]
                print(f"[cap3] eng={lab} i={gi} h={k.chunk_hash} dg={dg} "
                      f"bytes={len(raw)} tag={int(_KV_TAG in _kv_ktags(k))} "
                      f"judged={judged} rt={rt} {_kv_c1(tier, t, raw)} "
                      f"pid={_KV_PID}", flush=True)
            if miss:
                print(f"[cap3] eng={lab} miss={miss} pid={_KV_PID}",
                      flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[cap3] CAP-FAIL {e!r} pid={_KV_PID}", flush=True)
        return objs

    wrapped._arc_kv_mark = True
    wrapped.__name__ = "batched_get"
    return wrapped


def _kv_wrap_contains(fn):
    # the lookup authority: the prefix hit depth the scheduler is promised
    def wrapped(self, keys, *a, **kw):
        ret = fn(self, keys, *a, **kw)
        try:
            hit = ret[0] if isinstance(ret, tuple) else -1
            tagged = sum(1 for k in keys if _KV_TAG in _kv_ktags(k))
            lab, tier = _kv_lab_sm(self)
            pin = a[1] if len(a) > 1 else kw.get("pin", False)
            print(f"[kvhit] eng={lab} n={len(keys)} hit={hit} tag={tagged} "
                  f"pin={int(bool(pin))} pid={_KV_PID}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[kvhit] CAP-FAIL {e!r} pid={_KV_PID}", flush=True)
        return ret

    wrapped._arc_kv_mark = True
    wrapped.__name__ = "batched_contains"
    return wrapped


def _kv_wrap_idx(fn, load):
    # CAP-1 (store: the pool blocks re-gathered AFTER the real from_gpu,
    # compared with the object it filled) / CAP-4 (load: the pool blocks
    # read back AFTER the real to_gpu, compared with the object it wrote)
    def wrapped(self, memory_obj, start, end, **kw):
        ret = fn(self, memory_obj, start, end, **kw)
        mark = "cap4" if load else "cap1"
        try:
            armed = int(os.path.exists(_KV_FLAG))
            if load or armed:
                ids = self._block_ids(kw["slot_mapping"], start, end)
                n = len(ids)
                spb, rb, nl = (self.states_per_block, self.row_bytes,
                               self.num_layers)
                obj = memory_obj.tensor.view(torch.uint8).reshape(
                    nl, n, spb, rb)
                eq = 0
                for li, t in enumerate(self.kvcaches):
                    _tt = t[0] if isinstance(t, (list, tuple)) else t
                    got = _tt.index_select(0, ids).view(torch.uint8).reshape(
                        n, spb, rb)
                    eq += int(_fm_raw(got) == _fm_raw(obj[li]))
                print(f"[{mark}] tier=idx start={int(start)} "
                      f"blocks={ids.tolist()} "
                      f"dg={hashlib.md5(_fm_raw(obj)).hexdigest()} "
                      f"eq={eq}/{nl} arm={armed} pid={_KV_PID}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[{mark}] CAP-FAIL tier=idx {e!r} pid={_KV_PID}",
                  flush=True)
        return ret

    wrapped._arc_kv_mark = True
    wrapped.__name__ = "to_gpu" if load else "from_gpu"
    return wrapped


def _kv_wrap_mam_store(fn):
    # CAP-1 over MambaPageConnector.batched_from_gpu: the frozen boundary
    # seed the connector was handed vs the object it filled (the CEIL pad
    # law: the object may carry a zero tail the seed does not)
    def wrapped(self, memory_objs, starts, ends, **kw):
        pre = None
        try:
            seeds = kw.get("lmc_seed_bytes")
            if seeds is not None and os.path.exists(_KV_FLAG):
                pre = [_fm_raw(seeds[i]) for i in range(len(seeds))]
        except Exception:  # noqa: BLE001
            pre = None
        ret = fn(self, memory_objs, starts, ends, **kw)
        try:
            if pre is not None:
                objs, sts = list(memory_objs), list(starts)
                for i, sraw in enumerate(pre):
                    if i >= len(objs) or i >= len(sts):
                        break
                    oraw = _fm_raw(objs[i].tensor)
                    pages = (getattr(self, "_lmc_chunk_pages", None)
                             or {}).get(int(sts[i]))
                    print(f"[cap1] tier=mam i={i} start={int(sts[i])} "
                          f"dg={hashlib.md5(sraw).hexdigest()} "
                          f"odg={hashlib.md5(oraw).hexdigest()} "
                          f"eq={int(oraw[:len(sraw)] == sraw)} "
                          f"pad={len(oraw) - len(sraw)} "
                          f"pages={len(pages) if pages else -1} arm=1 "
                          f"pid={_KV_PID}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[cap1] CAP-FAIL tier=mam {e!r} pid={_KV_PID}",
                  flush=True)
        return ret

    wrapped._arc_kv_mark = True
    wrapped.__name__ = "batched_from_gpu"
    return wrapped


def _kv_wrap_mam_load(fn):
    # CAP-4 over MambaPageConnector.batched_to_gpu: the holder the
    # connector parked vs the deepest loaded object (the seed's origin)
    def wrapped(self, memory_objs, starts=None, ends=None, **kw):
        holder = kw.get("lmc_seed")
        ret = fn(self, memory_objs, starts, ends, **kw)
        try:
            if holder is not None and holder.get("bytes") is not None:
                objs = list(memory_objs)
                hdg = hashlib.md5(_fm_raw(holder["bytes"])).hexdigest()
                odg = (hashlib.md5(_fm_raw(objs[-1].tensor)).hexdigest()
                       if objs else "-")
                with _KV_LOCK:
                    _KV_HDG.add(hdg)
                print(f"[cap4] tier=mam hold tokens={holder.get('tokens')} "
                      f"nobj={len(objs)} dg={hdg} odg={odg} "
                      f"hold={int(hdg == odg)} pid={_KV_PID}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[cap4] CAP-FAIL tier=mam-hold {e!r} pid={_KV_PID}",
                  flush=True)
        return ret

    wrapped._arc_kv_mark = True
    wrapped.__name__ = "batched_to_gpu"
    return wrapped


def _kv_wrap_seedwrite(fn):
    # CAP-4, the mamba TRUE placement: the p41 glue's _lmc_seed_write
    # (the pool pages the resume carries FROM). The readback walks the
    # pages the way the writer does -- only when the writer wrote.
    def wrapped(req_id, seed_tokens, prev_state_idx, block_size, req_state,
                kv_cache_config, mamba_group_ids, forward_context,
                seed_bytes, *a, **kw):
        pre = None
        try:
            pre = _fm_raw(seed_bytes)
        except Exception:  # noqa: BLE001
            pre = None
        ret = fn(req_id, seed_tokens, prev_state_idx, block_size, req_state,
                 kv_cache_config, mamba_group_ids, forward_context,
                 seed_bytes, *a, **kw)
        try:
            dg = hashlib.md5(pre).hexdigest() if pre is not None else "-"
            eq = tot = -1
            off = 0
            if (pre is not None and prev_state_idx is not None
                    and prev_state_idx >= 0
                    and seed_tokens // block_size - 1 == prev_state_idx):
                eq = tot = 0
                for gid in mamba_group_ids:
                    bid = req_state.block_ids[gid][prev_state_idx]
                    for layer_name in kv_cache_config.kv_cache_groups[
                            gid].layer_names:
                        for st in forward_context[layer_name].kv_cache:
                            pg = st[bid].reshape(-1).view(torch.uint8).reshape(
                                -1)
                            eq += int(_fm_raw(pg) == pre[off:off + pg.numel()])
                            off += pg.numel()
                            tot += 1
            print(f"[cap4] tier=mam write req={req_id} B={seed_tokens} "
                  f"idx={prev_state_idx} "
                  f"bytes={len(pre) if pre is not None else -1} dg={dg} "
                  f"eqp={eq}/{tot} eq3={int(dg in (_KV_DG3.get('mam') or set()))} "
                  f"eqh={int(dg in _KV_HDG)} pid={_KV_PID}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[cap4] CAP-FAIL tier=mam-write {e!r} pid={_KV_PID}",
                  flush=True)
        return ret

    wrapped._arc_kv_mark = True
    wrapped.__name__ = "_lmc_seed_write"
    return wrapped


def _kv_install_lmcache():
    """None = not ready (a module absent or mid-import). Installs the key
    seat, the three engine ops and the three storage-manager seats."""
    mods = []
    for name in _KV_LM:
        mod = sys.modules.get(name)
        if mod is None or getattr(
                getattr(mod, "__spec__", None), "_initializing", False):
            return None
        mods.append(mod)
    nk = _kv_install_mk(mods[0].TokenDatabase)
    eng = mods[1].LMCacheEngine
    no = 0
    for op in ("store", "retrieve", "lookup"):
        fn = eng.__dict__.get(op)
        if fn is None:
            continue
        if not getattr(fn, "_arc_kv_mark", False):
            setattr(eng, op, _kv_wrap_op(fn, op))
        no += 1
    sm = mods[2].StorageManager
    ns = 0
    for name, wf in (("batched_put", _kv_wrap_put),
                     ("batched_get", _kv_wrap_get),
                     ("batched_contains", _kv_wrap_contains)):
        fn = sm.__dict__.get(name)
        if fn is None:
            continue
        if not getattr(fn, "_arc_kv_mark", False):
            setattr(sm, name, wf(fn))
        ns += 1
    return nk, no, ns


def _kv_install_conn():
    """None = not ready. The outer wrap lands ONLY on a method that already
    carries the r427 mark (the r427 wrap is installed first, sees every
    transfer first); NEVER over a bare method."""
    mod = sys.modules.get(_MX_ADAPTER)
    if mod is None or getattr(
            getattr(mod, "__spec__", None), "_initializing", False):
        return None
    n = 0
    for cname, name, wf in (
            ("QSAIdxPageConnector", "from_gpu",
             lambda f: _kv_wrap_idx(f, False)),
            ("QSAIdxPageConnector", "to_gpu",
             lambda f: _kv_wrap_idx(f, True)),
            ("MambaPageConnector", "batched_from_gpu", _kv_wrap_mam_store),
            ("MambaPageConnector", "batched_to_gpu", _kv_wrap_mam_load)):
        c = getattr(mod, cname, None)
        fn = c.__dict__.get(name) if c is not None else None
        # the top of the stack must be the r427 wrap (first install) or this
        # block's own (a re-poll / a re-exec) -- never a bare method
        if fn is None or not (getattr(fn, "_arc_mx_mark", False)
                              or getattr(fn, "_arc_kv_mark", False)):
            return None
        if not getattr(fn, "_arc_kv_mark", False):
            setattr(c, name, wf(fn))
        n += 1
    return n, 4


def _kv_seedget(m):
    """Three-arg getattr is NOT exception-safe over a hostile sys.modules:
    a lazy module's __getattr__ may raise anything (AttributeError is only
    the polite case), and torch.ops hands out a PHANTOM _OpNamespace for
    ANY name (never a raise -- the "torch.ops" seat, caught live
    in-image); the phantom raises one level deeper, on its OWN attribute
    probe.  A SEAT IS A REAL FUNCTION (it carries __code__); a candidate
    that is not, or cannot answer its own mark probe, is not a seat.  One
    hostile module costs its OWN seat, never the whole install -- the
    LIVE leg walks the EngineCore's full population."""
    try:
        v = getattr(m, "_lmc_seed_write", None)
        if v is not None:
            if not hasattr(v, "__code__"):
                return None
            getattr(v, "_arc_kv_mark", False)
        return v
    except Exception:  # noqa: BLE001
        return None


def _kv_install_seed():
    """None = not ready. The seed-write seat: the glue module's global and
    every module attribute holding the SAME function object (mamba_utils --
    the arc_p41_patch alias), all swapped to ONE wrapper."""
    gm = sys.modules.get(_KV_SEED_MOD)
    fn0 = _kv_seedget(gm)
    if fn0 is None:
        mu = sys.modules.get(_KV_SEED_MU)
        fn0 = _kv_seedget(mu)
        if fn0 is None:
            for m in list(sys.modules.values()):
                got = _kv_seedget(m)
                if got is not None:
                    fn0 = got
                    break
        if fn0 is None:
            return None
    w = fn0 if getattr(fn0, "_arc_kv_mark", False) else _kv_wrap_seedwrite(fn0)
    seats = []
    seen = set()
    for m in list(sys.modules.values()):
        cur = _kv_seedget(m)
        if cur is None or id(m) in seen:
            continue
        seen.add(id(m))
        try:
            nm = getattr(m, "__name__", "?")
        except Exception:  # noqa: BLE001
            nm = "?"
        if not getattr(cur, "_arc_kv_mark", False):
            try:
                m._lmc_seed_write = w
            except Exception:  # noqa: BLE001
                continue
        seats.append(nm)
    return len(seats), ",".join(sorted(seats))


def _kv_poll_a():
    deadline = time.monotonic() + 420.0
    a = b = None
    while time.monotonic() < deadline:
        try:
            if a is None:
                a = _kv_install_lmcache()
            b = _kv_install_conn()
        except Exception as e:  # noqa: BLE001
            _mx_bootline(f"[kvwrap] PROBE-FAIL {e!r} pid={_KV_PID}")
            return
        if a is not None and b is not None:
            _mx_bootline(f"[kvwrap] installed keys={a[0]} ops={a[1]} "
                         f"sm={a[2]} conn={b[0]}/{b[1]} deferred=1 "
                         f"pid={_KV_PID}")
            return
        time.sleep(0.05)
    lm = "ready" if a is not None else "absent"
    _mx_bootline(f"[kvwrap] NOT-INSTALLED timeout lmcache={lm} "
                 f"conn={0 if b is None else b[0]}/4 pid={_KV_PID}")


def _kv_poll_seed():
    deadline = time.monotonic() + 600.0
    while time.monotonic() < deadline:
        try:
            s = _kv_install_seed()
        except Exception as e:  # noqa: BLE001
            _mx_bootline(f"[kvseedwrap] PROBE-FAIL {e!r} pid={_KV_PID}")
            return
        if s is not None:
            _mx_bootline(f"[kvseedwrap] installed seats={s[0]} at={s[1]} "
                         f"deferred=1 pid={_KV_PID}")
            return
        time.sleep(0.2)
    _mx_bootline(f"[kvseedwrap] NOT-INSTALLED timeout seed-absent "
                 f"pid={_KV_PID}")


def _kv_boot():
    # NEVER imports anything: the detector wheel hook fires inside
    # lmcache's own import chain. Install at once only when every seat is
    # already complete; otherwise defer to the daemon polls. Unarmed: the
    # block is INERT (the arm law -- the pinned preflight proofs).
    if not _KV_ARM:
        return
    try:
        a = _kv_install_lmcache()
        b = _kv_install_conn()
        if a is not None and b is not None:
            _mx_bootline(f"[kvwrap] installed keys={a[0]} ops={a[1]} "
                         f"sm={a[2]} conn={b[0]}/{b[1]} deferred=0 "
                         f"pid={_KV_PID}")
        else:
            lm = "ready" if a is not None else "absent"
            _mx_bootline(f"[kvwrap] deferred lmcache={lm} "
                         f"conn={0 if b is None else b[0]}/4 pid={_KV_PID}")
            threading.Thread(target=_kv_poll_a, name="r429kv",
                             daemon=True).start()
    except Exception as e:  # noqa: BLE001
        _mx_bootline(f"[kvwrap] PROBE-FAIL {e!r} pid={_KV_PID}")
    try:
        s = _kv_install_seed()
        if s is not None:
            _mx_bootline(f"[kvseedwrap] installed seats={s[0]} at={s[1]} "
                         f"deferred=0 pid={_KV_PID}")
        else:
            _mx_bootline(f"[kvseedwrap] deferred seed-absent pid={_KV_PID}")
            # the seed seats are worker-side by construction (the p41 glue
            # + mamba_utils import in the TP workers' init only); the
            # EngineCore never imports them, so a 600-s waiter there is
            # structurally doomed and its NOT-INSTALLED timeout reads as a
            # seed_fail the census cannot tell from a real one (the live
            # leg's single RED). The EngineCore is identified at boot by
            # its own running module -- vllm.v1.engine.core is in
            # sys.modules there before lmcache's chain fires, and the
            # worker graph never imports it (probed on the image's own
            # bytes: gpu_worker's graph + after-mamba both False); the
            # deferred line above is the EngineCore's healthy TERMINAL
            # form. Arm the waiter only where the seed can still appear;
            # a genuinely broken worker still times out LOUD (seed_fail).
            if "vllm.v1.engine.core" not in sys.modules:
                threading.Thread(target=_kv_poll_seed, name="r429kvs",
                                 daemon=True).start()
    except Exception as e:  # noqa: BLE001
        _mx_bootline(f"[kvseedwrap] PROBE-FAIL {e!r} pid={_KV_PID}")


_kv_boot()
'''


def main():
    src = SRC.read_bytes()
    got = hashlib.md5(src).hexdigest()
    if got != SRC_MD5:
        print(f"R429_KVTAG_BLOCK: FAIL (the r427 overlay drifted: md5 {got} != pin {SRC_MD5})")
        return 1
    block = KV_BLOCK.encode("utf-8")
    # the P0c law BY CONSTRUCTION: the vehicle's own last newline, ONE blank
    # line, then the block's first line -- the raw string opens with a
    # newline, so exactly that one is dropped
    assert src.endswith(b"\n"), "the r427 vehicle must end with a newline"
    assert block.startswith(b"\n# ---- THE r429 "), "the block opens on its header line"
    new = src + b"\n" + block[1:]
    # the block reuses the vehicle's own module-level names (no new import)
    veh = src  # the vehicle IS every byte before the appended block
    for name in ("threading", "time", "os", "sys", "hashlib", "itertools"):
        assert f"\nimport {name}".encode() in veh, name
    # ... and the vehicle's own helpers/state the block reads (P0c: every
    # referenced name is proven present in the vehicle bytes)
    for name in ("_fm_raw", "_rt_row_bytes", "_rt_row_parts", "_rt_row_digest",
                 "_rt_is_zero", "_RT_ROWS", "_RT_P1", "_RT_P1_FLAG", "_MX_ROWS",
                 "_MX_ADAPTER", "_mx_bootline"):
        assert name.encode() in veh, name
    DST.parent.mkdir(parents=True, exist_ok=True)
    DST.write_bytes(new)
    assert new[: len(src)] == src
    assert new[len(src) : len(src) + 1] == b"\n"
    assert new[len(src) + 1 :] == block[1:]
    assert b"\r" not in block
    DIFF.write_text(
        "the r429 kvtag ladder = the tracked r427 overlay (md5 " + SRC_MD5 + ")\n"
        "+ ONE blank line + the r429 block (the P0c prefix law).\n"
        "src bytes=" + str(len(src)) + " new bytes=" + str(len(new)) + "\n"
        "the seats: TokenDatabase._make_key_by_hash (the key seat),\n"
        "LMCacheEngine.store/retrieve/lookup, StorageManager.batched_put/\n"
        "batched_get/batched_contains, the four r427-marked connector\n"
        "methods (outer wrap only), the p41 glue _lmc_seed_write.\n"
        "the arm law: VLLM_ARC_R429_LADDER=1 arms the block (the live\n"
        "serve sets it; the r429 tag proof sets it for its exec arms);\n"
        "absent it is INERT -- no installs, no boot lines, no poll\n"
        "threads -- so the three pinned preflight proofs (r420/r424/r428,\n"
        "authored against the r427 vehicle, exact-slice assertions) stay\n"
        "green over the extended overlay byte-unchanged.\n"
        "the stream law: boot lines on stderr, registry lines on stdout.\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"R429_KVTAG_BLOCK_OK src={got} new={hashlib.md5(new).hexdigest()} "
          f"src_bytes={len(src)} new_bytes={len(new)} block_lines={KV_BLOCK.count(chr(10))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
