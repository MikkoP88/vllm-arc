#!/usr/bin/env python3
"""r435 -- THE CPU-LRU EVICTION + LOOKUP-DECISION overlay block + maker.

Appended to the tracked r431 overlay per the P0c prefix law (base bytes +
ONE blank line + this block). The emit chain re-derives the overlay through
THIS maker at emit time and md5-gates it against the pin (the maker law:
the emitted bytes are RE-DERIVED, never read from a stale file; the
maker's own OK line carries src=/new= md5s, two readers, one pin).

THE ARM LAW (the r429/r431 blocks' own, verbatim): the block is INERT -- no
rebinds, no boot lines, no threads -- unless VLLM_ARC_R435_EVICT=1 names it,
so the pinned preflight proofs (r420 / r424 / r428, exact-slice assertions
authored against the r427/r429 vehicle) stay green over the extended overlay
byte-unchanged, and the unarmed exec is a truly zero-delta exec. The live
leg sets the env in the serve launch env, beside VLLM_ARC_R429_LADDER=1
(the r429 key/op/hit seats the attribution reads).

THE SEATS (every one read from the leg image's own bytes, lmcache 0.5.6-NA
on p74t -- lru.py 4442234e, local_cpu_backend.py fece6980,
storage_manager.py b65d3aac, cache_engine.py d311f903, byte-identical on
cert32):

  [r435evict]  LRUCachePolicy.get_evict_candidates (the eviction funnel of
               BOTH allocation paths; prints the LRU front + the returned
               candidates), LRUCachePolicy.update_on_force_evict (the STORE
               path: batched_allocate pops the hot cache directly -- no
               batched_remove, no EVICT kv-op, a logger.debug line only),
               LocalCPUBackend.remove (the LOAD path: allocate() evicts via
               batched_remove(force=False), which never reaches
               update_on_force_evict). One line per evicted chunk bundle
               (the layer keys share the chunk hash; lid=0 prints).
  [r435pool]   the per-backend census once the engines exist: policy,
               pool GB, chunk tokens, full-chunk bytes, the chunk budget,
               allocator type/size, use_hot, layerwise. THE CAPACITY RECORD.
  [r435occ]    a 3-s sampler: hot-cache entries per backend (the fill
               curve; the eviction question's positive closure when the
               curve never reaches the budget).
  [r435look]   LMCacheEngine.lookup: the lookup id, pin, the return, and
               the chunk hashes the walk made (the key collector rides the
               r429 key seat's module-global name).
  [r435store]  LMCacheEngine.store: the chunk hashes the store made.
  [r435mwalk]  StorageManager.contains: the mamba boundary walk's
               per-boundary probe (hash, pin, the location or None).
  [r435match]  the committed adapter's get_num_new_matched_tokens return
               with the two client answers recorded in-flight (attn / mam)
               and the scheduler's local prefix hit (local): the request's
               lookup decision in one line -- the EXTHR per-request record
               (queries = ntok - local) and the MIX1 class.
  [r435alloc]  update_state_after_alloc: the external tokens the scheduler
               actually allocated (the EXTHR hit record).

PER-PROCESS SEAT COVERAGE (the r434 KITPROOF lesson applied at design
time): no process imports every seat at exec time -- the r429 bank shows
all three roles (TP0 / TP1 / EngineCore) installing DEFERRED, the lmcache
modules arriving after the detector exec -- and the EngineCore never
builds an engine (no storage backends). The installer is therefore PER
GROUP and tolerant: a module absent in a process is skipped there, never
a refusal; the engine seats land ONLY over the r429 wrap (the layer
below, by its own _arc_kv_mark); the poll is terminal when the census is
non-empty and unchanged for 5 s with nothing waiting AND the adapter
group is present -- or a 120 s adapter grace has been spent over a
storage-only census (the defensive form: a role process imports the
connector module before it builds its engines, so the grace firing there
would itself be a finding; an EMPTY census never terminates before the
1800 s deadline, so a process that imports nothing ends in the
timeout=1 line the runner attributes by pid). The runner gates the
census per process class (adapter seats in the EngineCore, the six
storage seats in both workers), keyed on pid= (the vLLM logger prefix
race drops prefixes, never the line).

The module-global rebinding of _kv_note_key happens ONLY under the arm
(the unarmed exec never reaches it -- the P0c inert law).

THE CENSUS THREAD PLACEMENT (the launch-3 lesson, 2026-12-19): the pool
census + fill sampler start in EVERY armed process -- never behind an
import-test role guess. The first cut reused the r429 block's own
identification (`"vllm.v1.engine.core" not in sys.modules`, "the worker
graph never imports it") and that test was FALSE in every live process:
the platform's r421 exec-hook table (vllm_gaudi/xpu/platform.py) imports
vllm.v1.engine.core before this body runs, so the thread never started
and the pool/occ families were silent for the whole leg (pools=0/occ=0 in
the boot census) while the store/look families ran from both workers and
the match/alloc seats from the EngineCore. Each process now reports its
own backends with pid=; a process holding none records NOT-CENSUSED after
its wait (an honest per-process fact -- the EngineCore itself). The
runner's closure keys the chunk budget per (pid, tier, backend), so two
worker pools are never divided by one another's budget. The KITPROOF's
armed arm proves the START + the emission offline: a stand-in instance
with a policy-bearing backend must yield the [r435pool] row and at least
one [r435occ] sample before the proof exits.
"""

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE_REL = "tools/ar/r431_overlays/r431_gemma_probe_det.py"
OUT_REL = "tools/ar/r435_overlays/r435_evict_probe_det.py"
BASE_MD5 = "9eeaa3d4f2cfdba4619c255fe0676625"  # the r431 overlay (the r434 bind pin)

R435_BLOCK = '''\
# ============ arc r435 (2026-12-18): THE CPU-LRU EVICTION + LOOKUP DECISION =
# Appended per the P0c law (base bytes + ONE blank line + this block).
# THE ARM LAW (the r429/r431 blocks' own, verbatim): INERT -- no rebinds,
# no boot lines, no threads -- unless VLLM_ARC_R435_EVICT=1 names it, so
# the pinned preflight proofs (r420 / r424 / r428) stay green over the
# extended overlay byte-unchanged. The seats are read from the leg
# image's own bytes (lmcache 0.5.6-NA): see tools/ar/r435_overlay_block.py.
_R435_ARM = os.environ.get("VLLM_ARC_R435_EVICT") == "1"
if _R435_ARM:
    import contextlib  # noqa: E402

    _R435_LOCK = threading.Lock()
    _R435_N = [0, 0, 0, 0]  # cand / store-path bundles / load-path keys / forced
    _R435_CAP = 60000  # the per-process [r435evict] line cap (the CAP form)
    _R435_LAB = {}  # id(cache_policy) -> eng/tier/backend (the census fills it)
    _R435_BE = {}  # id(cache_policy) -> (tag, backend) (the sampler reads it)
    _R435_X = threading.local()  # the per-thread key collector
    _R435_MISS = object()
    _R435_FRONT = 3
    _R435_HSMAX = 16
    _R435_STABLE = 50  # poll ticks (100 ms) with an unchanged census = terminal
    _R435_ADAPTER_GRACE = 120.0  # s: a NON-EMPTY census without the adapter
    # group waits this long for the connector module before it is read as
    # absent in THIS process (a role process imports the connector module
    # BEFORE it builds its engines, so the grace is defensive: it turns a
    # would-be silent adapter=0 in a role process -- the match/alloc seats
    # never landing -- into a line the runner's census names)

    def _r435_t():
        return int(time.time() * 1000)

    def _r435_lab(pol):
        return _R435_LAB.get(id(pol), "?")

    def _r435_h(key):
        # the r429 [kvkey] line's own raw form (h=<chunk_hash>): decimal
        # for the int hashes the token database makes -- byte-consistent
        # with the key lines the analysis matches against
        return str(getattr(key, "chunk_hash", "-"))

    def _r435_note_key(key, cfg):
        # the r429 key seat's module-global name, rebound under the arm:
        # every key the walks make lands in the thread's collector when
        # one is open (before the key line's cap, so the collection never
        # stops); the r429 record is delegated UNCHANGED
        c = getattr(_R435_X, "keys", None)
        if c is not None:
            with contextlib.suppress(Exception):
                c.append(_r435_h(key))
        return _R435_BASE_NOTE(key, cfg)

    _R435_BASE_NOTE = _kv_note_key
    _kv_note_key = _r435_note_key

    def _r435_wrap_cand(fn):
        # the eviction funnel of BOTH allocation paths (allocate: want=1;
        # batched_allocate: want=min(64, len(hot_cache))): the LRU front
        # (the next victims) + the returned candidates. The caller holds
        # the backend's cpu_lock on this thread -- the reads are safe.
        def wrapped(self, cache_dict, num_candidates=1, *a, **kw):
            ret = fn(self, cache_dict, num_candidates=num_candidates)
            try:
                with _R435_LOCK:
                    i = _R435_N[0]
                    _R435_N[0] += 1
                if i < _R435_CAP:
                    front = []
                    for k in cache_dict:
                        front.append(_r435_h(k))
                        if len(front) >= _R435_FRONT:
                            break
                    ev = [_r435_h(k) for k in (ret or ())]
                    print(f"[r435evict] cand i={i} eng={_r435_lab(self)} "
                          f"n_cache={len(cache_dict)} want={num_candidates} "
                          f"got={len(ev)} front={','.join(front)} "
                          f"ev={','.join(ev)} t={_r435_t()} pid={_KV_PID}",
                          flush=True)
                elif i == _R435_CAP:
                    print(f"[r435evict] CAP n={i} pid={_KV_PID}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[r435evict] NOTE-FAIL cand {e!r} pid={_KV_PID}",
                      flush=True)
            return ret

        wrapped._arc_r435_mark = True
        wrapped.__name__ = "get_evict_candidates"
        return wrapped

    def _r435_wrap_fevict(fn):
        # the STORE path's eviction (batched_allocate: update_on_force_evict
        # per layer key + hot_cache.pop + batched_free -- no kv-op, a
        # logger.debug line only): one line per evicted bundle
        def wrapped(self, key, *a, **kw):
            ret = fn(self, key, *a, **kw)
            try:
                with _R435_LOCK:
                    i = _R435_N[1]
                    _R435_N[1] += 1
                lid = getattr(key, "layer_id", "-")
                if i < _R435_CAP and (lid == 0 or lid == "-"):
                    print(f"[r435evict] store i={i} eng={_r435_lab(self)} "
                          f"h={_r435_h(key)} lid={lid} t={_r435_t()} "
                          f"pid={_KV_PID}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[r435evict] NOTE-FAIL store {e!r} pid={_KV_PID}",
                      flush=True)
            return ret

        wrapped._arc_r435_mark = True
        wrapped.__name__ = "update_on_force_evict"
        return wrapped

    def _r435_wrap_remove(fn):
        # LocalCPUBackend.remove: force=False is the LOAD path's internal
        # eviction (allocate() -> batched_remove(force=False)); force=True
        # is an external removal (clear / admin). Both recorded.
        def wrapped(self, key, force=True, *a, **kw):
            ret = fn(self, key, force, *a, **kw)
            try:
                with _R435_LOCK:
                    if force:
                        i = _R435_N[3]
                        _R435_N[3] += 1
                        kind = "force"
                    else:
                        i = _R435_N[2]
                        _R435_N[2] += 1
                        kind = "load"
                if i < _R435_CAP:
                    pol = getattr(self, "cache_policy", None)
                    print(f"[r435evict] {kind} i={i} eng={_r435_lab(pol)} "
                          f"h={_r435_h(key)} "
                          f"lid={getattr(key, 'layer_id', '-')} ret={ret} "
                          f"t={_r435_t()} pid={_KV_PID}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[r435evict] NOTE-FAIL remove {e!r} pid={_KV_PID}",
                      flush=True)
            return ret

        wrapped._arc_r435_mark = True
        wrapped.__name__ = "remove"
        return wrapped

    def _r435_wrap_contains(fn):
        # StorageManager.contains: the mamba boundary walk's per-boundary
        # probe (cache_engine.lookup's "m-*" arm calls it directly -- never
        # batched_contains, so the r429 [kvhit] seat never sees the walk)
        def wrapped(self, key, *a, **kw):
            ret = fn(self, key, *a, **kw)
            try:
                lab, tier = _kv_lab_sm(self)
                pin = a[1] if len(a) > 1 else kw.get("pin", False)
                print(f"[r435mwalk] eng={lab} tier={tier} "
                      f"h={_r435_h(key)} pin={int(bool(pin))} loc={ret} "
                      f"t={_r435_t()} pid={_KV_PID}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[r435mwalk] NOTE-FAIL {e!r} pid={_KV_PID}", flush=True)
            return ret

        wrapped._arc_r435_mark = True
        wrapped.__name__ = "contains"
        return wrapped

    def _r435_wrap_engop(fn, op):
        # LMCacheEngine.lookup / store, the SECOND layer over the r429 wrap
        # (the r429 [kvop] line prints first, this one after): the keys the
        # op made, collected through the r429 key seat on this thread
        def wrapped(self, *a, **kw):
            keys = []
            _R435_X.keys = keys
            try:
                ret = fn(self, *a, **kw)
            finally:
                _R435_X.keys = None
            try:
                lab, tier = _kv_lab_eng(self)
                hs = ",".join(keys[:_R435_HSMAX])
                if op == "lookup":
                    lid = a[4] if len(a) > 4 else kw.get("lookup_id")
                    pin = a[5] if len(a) > 5 else kw.get("pin", False)
                    print(f"[r435look] eng={lab} tier={tier} lid={lid} "
                          f"pin={int(bool(pin))} nkeys={len(keys)} ret={ret} "
                          f"hs={hs} t={_r435_t()} pid={_KV_PID}", flush=True)
                else:
                    print(f"[r435store] eng={lab} tier={tier} "
                          f"nkeys={len(keys)} hs={hs} t={_r435_t()} "
                          f"pid={_KV_PID}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[r435{op}] NOTE-FAIL {e!r} pid={_KV_PID}", flush=True)
            return ret

        wrapped._arc_r435_mark = True
        wrapped.__name__ = op
        return wrapped

    def _r435_wrap_match(fn):
        # the committed adapter's get_num_new_matched_tokens(request,
        # num_computed_tokens): the two client answers recorded in-flight
        # (instance-attribute wraps, restored in the finally), the
        # scheduler's local prefix hit, and the return (the tokens to load)
        def wrapped(self, request, num_computed_tokens, *a, **kw):
            rec = {}
            saved = []
            try:
                for attr, name in (("lookup_client", "attn"),
                                   ("_mamba_lookup_client", "mam")):
                    obj = getattr(self, attr, None)
                    f0 = None if obj is None else getattr(obj, "lookup", None)
                    if f0 is None:
                        continue
                    own = (obj.__dict__.get("lookup", _R435_MISS)
                           if hasattr(obj, "__dict__") else _R435_MISS)
                    saved.append((obj, own))

                    def rec_wrap(f0=f0, name=name):
                        def w(*aa, **kk):
                            r = f0(*aa, **kk)
                            rec[name] = r
                            return r
                        return w
                    obj.lookup = rec_wrap()
            except Exception as e:  # noqa: BLE001
                rec["setup_fail"] = repr(e)  # printed on the line, never lost
            try:
                ret = fn(self, request, num_computed_tokens, *a, **kw)
            finally:
                for obj, own in saved:
                    try:
                        if own is _R435_MISS:
                            del obj.__dict__["lookup"]
                        else:
                            obj.lookup = own
                    except Exception:  # noqa: BLE001
                        pass
            try:
                print(f"[r435match] req={getattr(request, 'request_id', '?')} "
                      f"ntok={getattr(request, 'num_tokens', '?')} "
                      f"local={num_computed_tokens} "
                      f"attn={rec.get('attn', '-')} "
                      f"mam={rec.get('mam', '-')} ret={ret}"
                      f"{' setup_fail=' + rec['setup_fail'] if 'setup_fail' in rec else ''} "
                      f"t={_r435_t()} pid={_KV_PID}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[r435match] NOTE-FAIL {e!r} pid={_KV_PID}", flush=True)
            return ret

        wrapped._arc_r435_mark = True
        wrapped.__name__ = "get_num_new_matched_tokens"
        return wrapped

    def _r435_wrap_alloc(fn):
        # update_state_after_alloc(request, num_external_tokens): what the
        # scheduler allocated for the request -- the EXTHR hit record
        def wrapped(self, request, num_external_tokens, *a, **kw):
            ret = fn(self, request, num_external_tokens, *a, **kw)
            try:
                print(f"[r435alloc] req={getattr(request, 'request_id', '?')} "
                      f"ext={num_external_tokens} t={_r435_t()} "
                      f"pid={_KV_PID}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[r435alloc] NOTE-FAIL {e!r} pid={_KV_PID}", flush=True)
            return ret

        wrapped._arc_r435_mark = True
        wrapped.__name__ = "update_state_after_alloc"
        return wrapped

    def _r435_field(ns, expr):
        # one census cell: a fixed literal expression over the namespace
        # (never input); a failed read prints its own class, never "-"
        try:
            return str(eval(expr, ns))  # noqa: S307
        except Exception as e:  # noqa: BLE001
            return f"-({type(e).__name__})"

    def _r435_rows():
        rows = []
        for name, inst in _kv_instances():
            sm = getattr(inst, "storage_manager", None)
            backs = getattr(sm, "storage_backends", None) or {}
            for bname, be in backs.items():
                pol = getattr(be, "cache_policy", None)
                if pol is None:
                    continue
                lab = _kv_short(name)
                tier = _kv_tier(getattr(inst, "gpu_connector", None))
                _R435_LAB[id(pol)] = f"{lab}/{tier}/{bname}"
                _R435_BE[id(pol)] = (f"{tier}/{bname}", be)
                rows.append((lab, tier, bname, pol, be, inst))
        return rows

    def _r435_census():
        # the pool census: waits for a policy-bearing backend in THIS
        # process (any process may hold an engine -- never a role guess)
        deadline = time.monotonic() + 600.0
        while time.monotonic() < deadline:
            try:
                rows = _r435_rows()
            except Exception as e:  # noqa: BLE001
                _mx_bootline(f"[r435pool] PROBE-FAIL {e!r} pid={_KV_PID}")
                return
            if rows:
                for lab, tier, bname, pol, be, inst in rows:
                    ns = {"be": be, "inst": inst, "pol": pol}
                    print(f"[r435pool] eng={lab} tier={tier} be={bname} "
                          f"policy={_r435_field(ns, 'type(pol).__name__')} "
                          f"use_hot={_r435_field(ns, 'int(be.use_hot)')} "
                          f"cpu_gb={_r435_field(ns, 'be.config.max_local_cpu_size')} "
                          f"chunk_tok={_r435_field(ns, 'be.config.chunk_size')} "
                          f"layerwise={_r435_field(ns, 'int(be.layerwise)')} "
                          f"chunk_bytes={_r435_field(ns, 'be.get_full_chunk_size_bytes()')} "
                          f"budget={_r435_field(ns, 'be.calculate_chunk_budget()')} "
                          f"alloc={_r435_field(ns, 'type(be.memory_allocator).__name__')} "
                          f"size={_r435_field(ns, 'be.memory_allocator.size')} "
                          f"hot={_r435_field(ns, 'len(be.hot_cache)')} "
                          f"pid={_KV_PID}", flush=True)
                break
            time.sleep(0.5)
        else:
            _mx_bootline(f"[r435pool] NOT-CENSUSED timeout pid={_KV_PID}")
            return
        # the sampler: the fill curve, one line per process per tick
        end = time.monotonic() + 3600.0
        while time.monotonic() < end:
            time.sleep(3.0)
            try:
                cells = []
                for _pol_id, (tag, be) in sorted(_R435_BE.items()):
                    try:
                        cells.append(f"{tag}={len(be.hot_cache)}")
                    except Exception:  # noqa: BLE001
                        cells.append(f"{tag}=-")
                print(f"[r435occ] t={_r435_t()} {' '.join(cells)} "
                      f"pid={_KV_PID}", flush=True)
            except Exception as e:  # noqa: BLE001
                _mx_bootline(f"[r435occ] NOTE-FAIL {e!r} pid={_KV_PID}")

    _R435_SEATS = (
        # (group, module, class, attribute, wrapper factory)
        ("policy", "lmcache.v1.storage_backend.cache_policy.lru",
         "LRUCachePolicy", "get_evict_candidates", _r435_wrap_cand),
        ("policy", "lmcache.v1.storage_backend.cache_policy.lru",
         "LRUCachePolicy", "update_on_force_evict", _r435_wrap_fevict),
        ("backend", "lmcache.v1.storage_backend.local_cpu_backend",
         "LocalCPUBackend", "remove", _r435_wrap_remove),
        ("sm", "lmcache.v1.storage_backend.storage_manager",
         "StorageManager", "contains", _r435_wrap_contains),
        ("eng", "lmcache.v1.cache_engine", "LMCacheEngine", "lookup",
         _r435_wrap_engop),
        ("eng", "lmcache.v1.cache_engine", "LMCacheEngine", "store",
         _r435_wrap_engop),
    )

    def _r435_install():
        """(census, waiting): the per-group count of the seats installed in
        THIS process (a module absent here is skipped -- never a refusal);
        waiting = an engine seat is held for the r429 wrap (the layer
        below), which has not landed yet."""
        n = {}
        waiting = False
        for grp, mname, cname, attr, wf in _R435_SEATS:
            mod = sys.modules.get(mname)
            if mod is None or getattr(
                    getattr(mod, "__spec__", None), "_initializing", False):
                continue
            cls = getattr(mod, cname, None)
            if cls is None:
                continue
            f = cls.__dict__.get(attr)
            if f is None:
                continue
            if not getattr(f, "_arc_r435_mark", False):
                if grp == "eng" and not getattr(f, "_arc_kv_mark", False):
                    waiting = True
                    continue
                setattr(cls, attr, wf(f, attr) if grp == "eng" else wf(f))
            n[grp] = n.get(grp, 0) + 1
        amod = sys.modules.get(_MX_ADAPTER)
        if amod is not None and not getattr(
                getattr(amod, "__spec__", None), "_initializing", False):
            seen = set()
            for cname in ("LMCacheConnectorV1Impl", "LMCacheConnectorV1"):
                cls = getattr(amod, cname, None)
                if cls is None or id(cls) in seen:
                    continue
                seen.add(id(cls))
                for attr, wf in (
                        ("get_num_new_matched_tokens", _r435_wrap_match),
                        ("update_state_after_alloc", _r435_wrap_alloc)):
                    f = cls.__dict__.get(attr)
                    if f is None:
                        continue
                    if not getattr(f, "_arc_r435_mark", False):
                        setattr(cls, attr, wf(f))
                    n["adapter"] = n.get("adapter", 0) + 1
        return n, waiting

    def _r435_seats(n):
        return (f"seats={sum(v for k, v in n.items() if k != 'adapter')} "
                f"adapter={n.get('adapter', 0)}")

    def _r435_poll():
        # the deferred install (the normal path -- the r429 bank shows every
        # role installing deferred): waits for the late imports and for the
        # r429 wrap; terminal when the census is non-empty and UNCHANGED
        # for 5 s with nothing waiting
        deadline = time.monotonic() + 1800.0
        last = None
        stable = 0
        adapter_wait_from = None
        while time.monotonic() < deadline:
            try:
                n, waiting = _r435_install()
            except Exception as e:  # noqa: BLE001
                _mx_bootline(f"[r435wrap] PROBE-FAIL {e!r} pid={_KV_PID}")
                return
            # the adapter grace: a census that holds storage seats but not
            # the adapter group keeps the poll open for the grace period
            # (the terminal below needs the adapter present OR the grace
            # spent) -- an EMPTY census never terminates here
            if n and "adapter" not in n:
                if adapter_wait_from is None:
                    adapter_wait_from = time.monotonic()
            else:
                adapter_wait_from = None
            adapter_late = (
                adapter_wait_from is not None
                and time.monotonic() - adapter_wait_from >= _R435_ADAPTER_GRACE)
            if n == last and not waiting:
                stable += 1
            else:
                stable = 0
                last = n
            if stable >= _R435_STABLE and n and ("adapter" in n or adapter_late):
                _mx_bootline(f"[r435wrap] installed {_r435_seats(n)} "
                             f"deferred=1 pid={_KV_PID}")
                return
            time.sleep(0.1)
        _mx_bootline(f"[r435wrap] installed seats=- adapter=- deferred=1 "
                     f"timeout=1 pid={_KV_PID}")

    def _r435_boot():
        try:
            n, waiting = _r435_install()
        except Exception as e:  # noqa: BLE001
            n = {}
            waiting = False
            _mx_bootline(f"[r435wrap] PROBE-FAIL {e!r} pid={_KV_PID}")
        _mx_bootline(f"[r435wrap] boot {_r435_seats(n)} "
                     f"waiting={int(waiting)} pid={_KV_PID}")
        threading.Thread(target=_r435_poll, name="r435w",
                         daemon=True).start()
        # the census + sampler in EVERY armed process, each row carrying
        # its own pid= -- NEVER a role guess (the launch-3 lesson): this
        # ran under the r429 block's own identification, `"vllm.v1.engine.
        # core" not in sys.modules` ("the worker graph never imports
        # it"), and on the live rig that test was FALSE in every process
        # -- the platform's r421 exec-hook table imports vllm.v1.engine.
        # core before this body runs -- so the thread NEVER started and
        # the pool/occ families were silent for the whole leg while the
        # store/look families ran from BOTH workers (one engine + CPU
        # backend each) and the adapter match/alloc seats ran from the
        # EngineCore. A process without a policy-bearing backend records
        # NOT-CENSUSED after its wait: an honest per-process fact, never
        # a failure.
        threading.Thread(target=_r435_census, name="r435c",
                         daemon=True).start()

    _r435_boot()
    _mx_bootline(f"[r435] eviction+lookup instrument armed pid={_KV_PID}")
'''


def main() -> int:
    base = (ROOT / BASE_REL).read_bytes()
    src = hashlib.md5(base).hexdigest()
    if src != BASE_MD5:
        print(f"R435_OVERLAY_BASE_STALE src={src} want={BASE_MD5}")
        return 1
    if not base.endswith(b"\n"):
        print("R435_OVERLAY_BASE_NO_NL")
        return 1
    out = base + b"\n" + R435_BLOCK.encode("utf-8")
    new = hashlib.md5(out).hexdigest()
    (ROOT / OUT_REL).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / OUT_REL).write_bytes(out)
    back = (ROOT / OUT_REL).read_bytes()
    ok = (back == out and back.count(bytes([13])) == 0
          and back.count(b"[r435match]") >= 1)
    print(f"R435_OVERLAY_OK src={src} new={new} bytes={len(out)} "
          f"readback={int(back == out)} cr={back.count(bytes([13]))}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
