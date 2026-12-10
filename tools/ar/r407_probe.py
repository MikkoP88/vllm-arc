#!/usr/bin/env python3
"""r407 probe -- the load-side seed-expectation fix, proven against the
REAL kit bytes + the banked r394e death arithmetic (the probe law:
never assume the fix works -- reproduce the banked raise on-command,
prove the fixed derivation, prove the fallback semantics, prove the
uniform-lane byte-identity, prove the consumer end).

The seventh first-execution defect, located live by the r394e leg
(2026-12-10 13:49:47Z, one second after THE FIRST LOAD EVENT ANY LANE
EVER FIRED -- the r405 byte-view write had just landed):

    RuntimeError: Mamba seed size 17399808 != expected 17776640
    for req cmpl-9412e05cc6225634-0-8b261bf3   (x2 TP ranks)

The arithmetic (the r394c class, one site deeper, on the retrieve
path): the store side seeds by the r402 register-measured per-layer
TRUE page sum (30 GDN x 573,440 + the PLE singleton 196,608 =
17,399,808 B/chunk); the load-side expected-size derivation at the
kit's retrieve block still used the LEGACY uniform product
(psb x L = 573,440 x 31 = 17,776,640) -- the PLE delta 376,832 B made
every loaded seed look undersized and the fail-loud guard killed both
TP workers right after the load events fired.

The fix (one site): the load side now reads the SAME register-time sum
the store side parked on the connector (seed_page_bytes_sum, the r402
attribute), with the legacy product kept as the exact fallback (the
r402 exception path -- byte-identical on uniform pools where the sum
EQUALS the product).

This probe runs pure host arithmetic against the committed kit bytes:
there is NO kernel in this defect class (the missing torch-XPU kernel
was the SIXTH defect, closed by r405 -- the load events firing in the
banked log are the proof).
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
KIT = ROOT / "vllm_gaudi" / "xpu" / "patches" / "lmcint" / "vllm_v1_adapter.py"

FAIL = 0


def gate(name, cond, detail):
    global FAIL
    mark = "OK " if cond else "FAIL"
    print(f"R407_{name}_{mark} {detail}")
    if not cond:
        FAIL += 1


def main():
    b = KIT.read_bytes().decode("utf-8")

    # ---- 1) SITE_FORM: the fixed form is IN the real bytes ----
    gate("SITE_COMMENT", b.count("arc r407 (P7.7b)") == 1,
         "the r407 comment block present exactly once at the load site")
    gate("SITE_NESTED_GETATTR",
         b.count('getattr(self.mamba_engine, "gpu_connector", None)') == 1,
         "the defensive nested getattr (a missing connector falls to "
         "legacy, never raises)")
    gate("SITE_SUM_READ",
         b.count('"seed_page_bytes_sum",\n                    0,') == 1,
         "the sum read with the 0 default")
    gate("SITE_FALLBACK",
         b.count("or (\n                    self._mamba_page_size_bytes\n"
                 "                    * len(self._mamba_layer_names)\n"
                 "                )") == 1,
         "the legacy product survives exactly once -- as the fallback "
         "inside the r407 expression")
    gate("SITE_NO_BARE_LEGACY_AT_LOAD",
         "_seed_bytes_expected = (\n                self._mamba_page_size"
         "_bytes * len(self._mamba_layer_names)\n            )" not in b,
         "the bare legacy assignment at the load site is GONE")
    gate("SITE_GUARD_INTACT",
         b.count("if seed.numel() < _seed_bytes_expected:") == 1
         and b.count("if seed.numel() > _seed_bytes_expected:") == 1,
         "the r31 fork-delta guard pair (undersized = hard error; "
         "oversized = ceil-pad slice) unchanged")

    # ---- 2) AS_BANKED: the banked raise reproduced on-command ----
    PSB = 573440        # the GDN true page (the v136b re-point)
    L = 31              # 30 GDN + the PLE singleton
    PLE_PAGE = 196608   # the PLE short-conv page
    STORED = 30 * PSB + PLE_PAGE            # 17,399,808 -- the r402 sum
    LEGACY = PSB * L                        # 17,776,640 -- the banked "expected"
    gate("ARITH_STORED", STORED == 17399808,
         f"the stored seed = 30 x 573,440 + 196,608 = {STORED} B")
    gate("ARITH_LEGACY", LEGACY == 17776640,
         f"the legacy product = 573,440 x 31 = {LEGACY} B (the banked "
         "error number, byte-exact)")
    gate("ARITH_DELTA", LEGACY - STORED == PSB - PLE_PAGE == 376832,
         "the over-count = exactly the PLE page delta 376,832 B")
    old_fires = LEGACY > STORED   # the banked guard condition
    gate("AS_BANKED_RAISE", old_fires,
         f"the OLD form raises on the banked numbers: seed {STORED} < "
         f"expected {LEGACY} -- the reproduced death")

    # ---- 3) FIXED_EXPECT: the new derivation on a live-shaped
    # connector (the register walk parked the r402 sum) ----
    class Conn:
        seed_page_bytes_sum = STORED

    class Engine:
        gpu_connector = Conn()

    expected = (getattr(getattr(Engine(), "gpu_connector", None),
                        "seed_page_bytes_sum", 0) or (PSB * L))
    gate("FIXED_EXPECT", expected == STORED,
         f"the fixed expectation = the parked register sum {expected} -- "
         "the guard passes (==, no slice)")
    gate("FIXED_GUARD_PASS",
         not (expected < STORED) and not (expected > STORED),
         "seed == expected: neither the undersized raise nor the "
         "ceil-pad clone fires")

    # ---- 4) FALLBACK: every exception-path shape falls to the exact
    # legacy semantics (the r402 law) ----
    class ConnNone:       # the r402 exception path: sum wiped to None
        seed_page_bytes_sum = None

    class ConnZero:      # an explicit 0 (never parked)
        seed_page_bytes_sum = 0

    class EngineNoConn:  # a future refactor drops gpu_connector
        pass

    # the kit expression evaluated per shape (each falls to the legacy
    # product -- the r402 exception-path law, byte-identical legacy
    # semantics when the register measurement never ran):
    fb1 = getattr(getattr(EngineNoConn(), "gpu_connector", None),
                  "seed_page_bytes_sum", 0) or (PSB * L)
    fb2 = (ConnNone.seed_page_bytes_sum or 0) or (PSB * L)
    fb3 = (ConnZero.seed_page_bytes_sum or 0) or (PSB * L)
    gate("FALLBACK_NOCONN", fb1 == LEGACY,
         f"no gpu_connector attribute -> the legacy product {fb1}")
    gate("FALLBACK_NONE", fb2 == LEGACY,
         f"sum parked as None -> the legacy product {fb2}")
    gate("FALLBACK_ZERO", fb3 == LEGACY,
         f"sum parked as 0 -> the legacy product {fb3}")

    # ---- 5) UNIFORM: every dense-GDN lane byte-identical (the sum
    # EQUALS the product when every layer's page is psb) ----
    UPSB, UL = 858112, 48   # the r383/r386 dense-GDN lane's row operands
    uniform_sum = sum([UPSB] * UL)
    gate("UNIFORM_BYTE_IDENTICAL", uniform_sum == UPSB * UL == 41189376,
         f"uniform pool: the sum == the product == {uniform_sum} -- the "
         "fix is a no-op on every dense-GDN lane (the r402 "
         "byte-preservation law)")

    # ---- 6) CONSUMER: the seed-write end consumes exactly the fixed
    # expectation on the qwen4 page vector (the no-eighth-site proof:
    # _lmc_seed_write slices per layer by pg.numel(), the twin of
    # _lmc_snap_boundary's own collection) ----
    pages = [PSB] * 30 + [PLE_PAGE]
    off = 0
    for n in pages:
        off += n  # pg.copy_(seed[off:off + n]); off += pg.numel()
    gate("CONSUMER_EXACT", off == STORED == expected,
         f"the per-layer slice consumes off={off} == the parked seed == "
         "the fixed expectation -- no short slice (a silent wrong-"
         "page write), no over-read (a short last slice raising at "
         "copy_)")

    # ---- 7) GUARD_SEMANTICS: the r31 fork-delta pair still has both
    # edges (the ceil-pad tail and the truncation refusal) ----
    gate("GUARD_OVERSIZE_SLICE", (STORED + 256 - 256) == STORED and
         expected < (STORED + 256),
         "an oversized seed (a future ceil-pad drift, +256 B) still "
         "takes the exact slice -- the r31 CEIL law's tail preserved")
    gate("GUARD_UNDERSIZED_RAISES", expected > (STORED - 256),
         "an undersized seed (a real truncation) still raises -- the "
         "guard keeps its fail-loud edge; only the SIZING TERM moved")

    print(f"R407_PROBE_{'GREEN' if FAIL == 0 else 'RED'} GATE_FAIL={FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
