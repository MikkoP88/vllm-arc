"""r421 dbg4: bisect the a7 admission spin. Replicates main's pre-CP3
sequence exactly, then drives ONE warmup-shaped request through the
proof's own Replay with per-step state prints. The a7-vs-dbg3 deltas are
toggleable: --patch (the fake LookupClientFactory) and --cp12 (the CP1/
CP2 sibling connectors)."""
import argparse
import importlib.util
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--patch", type=int, default=1)
ap.add_argument("--cp12", type=int, default=1)
args = ap.parse_args()

spec = importlib.util.spec_from_file_location("xproof", "/tmp/x.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["xproof"] = mod
spec.loader.exec_module(mod)

# the proof's own CP0 boot order: the wheel hooks BEFORE any connector
# resolution (the platform registers the patched lmcache_connector module)
from vllm_gaudi.xpu.platform import _install_wheel_hooks  # noqa: E402
_install_wheel_hooks()
import vllm.distributed.kv_transfer.kv_connector.v1.lmcache_connector as lmc_conn  # noqa: E402, F401

stub = mod.build_stub_vllm_config()
import vllm.v1.kv_cache_interface as kv_iface  # noqa: E402
import vllm.v1.core.kv_cache_utils as kv_utils  # noqa: E402

worker_cfg = mod.build_worker_config(kv_iface)

import vllm.distributed.kv_transfer.kv_connector.v1.lmcache_integration.vllm_v1_adapter as inst_adapter  # noqa: E402

fake_factory = None
if args.patch:
    HITS = {mod.PASS1_TOKENS: mod.PASS2_HIT}
    fake_factory = mod._FakeFactory(HITS)
    inst_adapter.LookupClientFactory = fake_factory

conn_w = conn_d = None
if args.cp12:
    from vllm.distributed.kv_transfer.kv_connector.factory import (
        KVConnectorFactory,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorRole,
    )
    conn_w = KVConnectorFactory.create_connector(
        config=stub, role=KVConnectorRole.SCHEDULER,
        kv_cache_config=worker_cfg)
    sched_cfg = kv_utils.generate_scheduler_kv_cache_config([worker_cfg])
    conn_d = KVConnectorFactory.create_connector(
        config=stub, role=KVConnectorRole.SCHEDULER,
        kv_cache_config=sched_cfg)
else:
    sched_cfg = kv_utils.generate_scheduler_kv_cache_config([worker_cfg])

from vllm.v1.core.single_type_kv_cache_manager import (  # noqa: E402
    register_all_kvcache_specs,
)
register_all_kvcache_specs(stub)
sbs, hbs = kv_utils.resolve_kv_cache_block_sizes(sched_cfg, stub)
hasher = mod.make_hasher(stub, hbs)

sched = mod._build_engine("dbg4", stub, sched_cfg)
worker = mod._ScriptedWorker()
rep = mod.Replay(sched, worker)

# the waiting-branch visibility: is _get_local_prefix_cache_hit ever called?
gpch_calls = []
_gp = sched._get_local_prefix_cache_hit


def gpch(req):
    out = _gp(req)
    gpch_calls.append((req.request_id, out[1]))
    return out


sched._get_local_prefix_cache_hit = gpch

from vllm.sampling_params import SamplingParams  # noqa: E402
sp = SamplingParams(max_tokens=2, temperature=0.0, ignore_eos=True,
                    detokenize=False)
worker.script("dbg4-r", 2, None)
req = mod.new_request("dbg4-r", 128, hasher, sp)
rep.add(req)

draft_slots = stub.speculative_config.max_num_new_slots_for_drafting
cli_cls = type(
    sched.connector._lmcache_engine.lookup_client).__name__
print(f"DBG4 patch={args.patch} cp12={args.cp12} "
      f"max_sched={sched.max_num_scheduled_tokens} "
      f"input_budget={sched.scheduler_config.max_num_batched_tokens} "
      f"draft_slots={draft_slots} pause={sched.pause_state} "
      f"running_cap={sched.max_num_running_reqs} "
      f"lookup_cli={cli_cls}", flush=True)

for i in range(10):
    rep.step()
    print(f"DBG4 step {i}: waiting={len(sched.waiting)} "
          f"skipped={len(sched.skipped_waiting)} running={len(sched.running)} "
          f"computed={req.num_computed_tokens} status={req.status} "
          f"stale={req.num_stale_output_tokens} "
          f"finished={req.is_finished()} queue={len(rep.queue)} "
          f"adm={rep.admissions} hits={dict(rep.local_hits)} "
          f"gpch={gpch_calls} events={len(rep.events)}", flush=True)
    if req.is_finished():
        print("DBG4 done: finished", flush=True)
        break
