import importlib
import inspect
import os
import sys
import threading
import types

ARM = os.environ.get("VLLM_ARC_R435_EVICT") == "1"


def build(cls, vals):
    # construct with the keys the signature names (never a guessed arity)
    names = [p for p in inspect.signature(cls.__init__).parameters
             if p != "self"]
    return cls(**{p: vals[p] for p in names if p in vals})


def orig(w, name):
    for c in getattr(w, "__closure__", None) or ():
        v = c.cell_contents
        if isinstance(v, types.FunctionType) and v.__name__ == name:
            return v
    return None


try:
    from vllm_gaudi.xpu.patches.lmcache_hma_connector import (
        _install_src_overrides,
    )
    _install_src_overrides()
    print("KITPROOF src_overrides_installed")
    d = importlib.import_module(
        "vllm_gaudi.xpu.patches.lmcint.lmc_kvfmt_detector")
    a = importlib.import_module(
        "vllm_gaudi.xpu.patches.lmcint.vllm_v1_adapter")
    t = importlib.import_module(
        "vllm_gaudi.xpu.patches.lmcint.lmc_twohs_transfer")
    print("KITPROOF det_import ok arm_r435=%s arm_r429=%s rebind=%d" % (
        getattr(d, "_R435_ARM", None), getattr(d, "_KV_ARM", None),
        hasattr(d, "_r435_note_key")))
    print("KITPROOF adapter_import ok impl=%s xfer_install=%s" % (
        hasattr(a, "LMCacheConnectorV1Impl"), hasattr(t, "_install")))
    if not ARM:
        base_note = getattr(d, "_kv_note_key", None)
        print("INERT arm_r435=%s note_is_base=%d" % (
            getattr(d, "_R435_ARM", None),
            int(getattr(base_note, "__name__", "") == "_kv_note_key")))
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)

    import time

    # the late imports a worker's engine build brings (here by hand)
    for m in ("lmcache.v1.token_database", "lmcache.v1.cache_engine",
              "lmcache.v1.storage_backend.storage_manager",
              "lmcache.v1.storage_backend.local_cpu_backend",
              "lmcache.v1.storage_backend.cache_policy.lru"):
        importlib.import_module(m)
    import lmcache.v1.cache_engine as ce
    import lmcache.v1.storage_backend.cache_policy.lru as lru
    import lmcache.v1.storage_backend.local_cpu_backend as lcb
    import lmcache.v1.storage_backend.storage_manager as smm

    # THE CENSUS STAND-IN (the launch-3 class, proven HERE GPU-less): the
    # pool census + fill sampler never started live -- a role guess
    # encoded as an import test ("vllm.v1.engine.core" not in
    # sys.modules) that the platform's r421 exec-hook made false in every
    # process. The thread now starts in every armed process; this stand-in
    # is the shape _r435_rows() reads (LMCacheEngineBuilder._instances ->
    # storage_manager.storage_backends -> backend.cache_policy) -- the
    # census thread must find it, print its [r435pool] row with the
    # budget below, and the sampler must print [r435occ] within the 7-s
    # wait (the real backends arrive only with a worker's engine build)
    class Cfg:
        max_local_cpu_size = 4
        chunk_size = 256

    class Back:
        cache_policy = build(lru.LRUCachePolicy, {})
        use_hot = True
        config = Cfg()
        layerwise = False
        memory_allocator = types.SimpleNamespace(size=1024)
        hot_cache = {}

        def get_full_chunk_size_bytes(self):
            return 4096

        def calculate_chunk_budget(self):
            return 1024

    ce.LMCacheEngineBuilder._instances["vllm-instance-r435proof"] = (
        types.SimpleNamespace(
            storage_manager=types.SimpleNamespace(
                storage_backends={"LocalCPUBackend": Back()}),
            gpu_connector=None))

    # the r429 seats by hand (offline the poll has no engine build to wait
    # for): the engine seats must land ONLY over these
    print("KITPROOF r429_lmcache_seats %r" % (d._kv_install_lmcache(),))

    class FC:
        def __init__(self, v):
            self.v = v

        def lookup(self, tokens, lookup_id=None, request_configs=None):
            return self.v

    class Self:
        lookup_client = FC(5760)
        _mamba_lookup_client = FC(5760)

    class Req:
        request_id = "proof-req"
        num_tokens = 6176

    def fake_match(self, request, n):
        # a stand-in body that CALLS the clients (the recording's exercise)
        at = self.lookup_client.lookup(request)
        mm = self._mamba_lookup_client.lookup(request)
        return min(at, mm) - n

    s = Self()
    w = d._r435_wrap_match(fake_match)
    r = w(s, Req(), 0)
    left = sum("lookup" in o.__dict__
               for o in (s.lookup_client, s._mamba_lookup_client))
    print("KITPROOF match_form ok ret=%r lookup_left=%d" % (r, left))
    assert r == 5760, r

    class K:
        chunk_hash = 123456789
        layer_id = 0

    pol = build(lru.LRUCachePolicy, {})
    got = pol.get_evict_candidates({}, 1)
    pol.update_on_force_evict(K())
    print("KITPROOF evict_forms ok got=%r" % (got,))

    try:
        import torch
        from lmcache.utils import CacheEngineKey
        # dtype is a torch.dtype (utils.py:423), validated against the
        # TORCH_DTYPE_TO_STR_DTYPE keys -- never a string
        k = build(CacheEngineKey, dict(model_name="m", world_size=2,
                                       worker_id=0, chunk_hash=123456789,
                                       dtype=torch.float16,
                                       request_configs=None))
        lk = k.split_layers(1)[0]
        hot = {k: 1}
        print("KITPROOF rekey layer_type=%s eq=%d in_chunk_dict=%d "
              "hash_eq=%d" % (type(lk).__name__, int(lk == k),
                              int(lk in hot), int(hash(lk) == hash(k))))
    except Exception as e:  # noqa: BLE001
        print("KITPROOF rekey FAIL %r" % (e,))

    time.sleep(7.0)  # the poll's 5-s stability + margin
    # THE MODULE-IDENTITY LAW (the first armed proof's own defect): the
    # scheduler's class lives in sys.modules[_MX_ADAPTER] -- the VENDORED
    # name the src-override finder serves -- NOT in the kit-path module
    # object; read the marks there, and record the identity facts
    am = sys.modules[d._MX_ADAPTER]
    print("KITPROOF adapter_identity same_module=%d v1_is_impl=%d "
          "impl_mro=%s" % (
              int(am is a),
              int(getattr(am, "LMCacheConnectorV1", None)
                  is getattr(am, "LMCacheConnectorV1Impl", None)),
              ",".join(c.__name__ for c in am.LMCacheConnectorV1Impl.__mro__[:3])))
    marks = {
        "cand": lru.LRUCachePolicy.__dict__.get("get_evict_candidates"),
        "fevict": lru.LRUCachePolicy.__dict__.get("update_on_force_evict"),
        "remove": lcb.LocalCPUBackend.__dict__.get("remove"),
        "sm_contains": smm.StorageManager.__dict__.get("contains"),
        "eng_lookup": ce.LMCacheEngine.__dict__.get("lookup"),
        "eng_store": ce.LMCacheEngine.__dict__.get("store"),
        "adapter_match": am.LMCacheConnectorV1Impl.__dict__.get(
            "get_num_new_matched_tokens"),
        "adapter_alloc": am.LMCacheConnectorV1Impl.__dict__.get(
            "update_state_after_alloc"),
    }
    print("KITPROOF seats %s" % " ".join(
        "%s=%d" % (k2, int(getattr(v, "_arc_r435_mark", False)))
        for k2, v in marks.items()))
    for name in ("adapter_match", "adapter_alloc", "eng_lookup", "eng_store"):
        o = orig(marks[name], marks[name].__name__)
        print("KITPROOF sig %s %s" % (name, inspect.signature(o)
                                      if o is not None else "NOT-FOUND"))
    # THE CENSUS THREAD START (the launch-3 regression pin): the thread
    # must be ALIVE past the 7-s wait (it found the stand-in and is in its
    # sampler loop; a dead thread = a raised census = the silent family).
    # engine_core_in_sys_modules is a RECORDED FACT, never a gate: under
    # the retired import-test condition THIS proof context decided whether
    # the thread started here while the live rig decided otherwise.
    census_n = sum(1 for t in threading.enumerate() if t.name == "r435c")
    print("KITPROOF census_thread alive=%d engine_core_in_sys_modules=%d "
          "proc=%s" % (
              census_n,
              int("vllm.v1.engine.core" in sys.modules),
              __import__("multiprocessing").current_process().name))
except Exception as e:  # noqa: BLE001
    print("KITPROOF FAIL %r" % (e,))
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)
