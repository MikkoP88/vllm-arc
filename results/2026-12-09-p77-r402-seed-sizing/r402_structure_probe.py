"""r402 structure probe: pin the seed-sizing patch's forms, multiplicities,
and ordering chains on the TRACKED kit bytes. This is the p74n build
needle-set derivation input (the r397 derived-not-asserted law: the set
discriminates the p74m-era kit from the r402 kit by construction -- run it
against BOTH trees to prove the discrimination, then freeze the p74n build's
FORMS/GONE_FORMS from the same needles).

stdlib-only; reads the kit file and prints PASS/FAIL per pin.
"""
import sys

KIT = (
    r"C:\Projects\vllm-arc\vllm_gaudi\xpu\patches\lmcint\vllm_v1_adapter.py"
)


def main() -> int:
    text = open(KIT, "r", encoding="utf-8", newline="").read()
    fails = 0

    def pin(name: str, needle: str, expect: int) -> None:
        nonlocal fails
        got = text.count(needle)
        ok = got == expect
        if not ok:
            fails += 1
        print(f"{'PASS' if ok else 'FAIL'} {name}: {got} (expect {expect})")

    def chain(name: str, a: str, b: str) -> None:
        nonlocal fails
        ia = text.find(a)
        ib = text.find(b)
        ok = ia != -1 and ib != -1 and ia < ib
        if not ok:
            fails += 1
        print(
            f"{'PASS' if ok else 'FAIL'} ORDER {name}: "
            f"@{ia} < @{ib} ({'ok' if ok else 'BROKEN'})"
        )

    # --- NEW r402 positive forms ---
    pin("ctor: seed_page_bytes_sum param", "seed_page_bytes_sum: int | None = None,", 1)
    pin("ctor: field assignment", "self.seed_page_bytes_sum = seed_page_bytes_sum", 1)
    pin("get_shape: sum-first comment", "arc r402 (P7.7b): size the row from the per-LAYER true page", 1)
    pin("get_shape: reads the sum", "_bpt = self.seed_page_bytes_sum", 1)
    pin("get_shape: legacy fallback", "_bpt = self.page_size_bytes * self.num_layers", 1)
    pin("get_shape: ceil row on _bpt", "-(-_bpt // self.tokens_per_page),", 1)
    pin("canary: comment", "arc r402 (P7.7b): the drift canary.", 1)
    pin("canary: full-chunk condition", "and (end - start) == self.tokens_per_page", 1)
    pin("canary: register-sum equality", "and src.numel() != self.seed_page_bytes_sum", 1)
    pin("canary: raise text", "arc r402: full-chunk seed ", 1)
    pin("register: measure-every-layer comment", "arc r402 (P7.7b): measure EVERY mamba layer, not just", 1)
    pin("register: per-layer loop", "for _ln in self._mamba_layer_names:", 1)
    pin("register: per-layer page list", "_layer_pages.append(_lbytes)", 1)
    pin("register: sum accumulation", "_seed_sum += _lbytes", 1)
    pin("register: layer0 from the list", "layer_page_bytes = _layer_pages[0]", 1)
    pin("register: legacy row deriv", "_legacy_bpt = max(", 1)
    pin("register: sum row deriv", "_sum_bpt = (", 1)
    pin("register: exception wipes the sum", "                    _seed_sum = 0\n                    _layer_pages = []", 1)
    pin("register: connector field set", "self.mamba_engine.gpu_connector.seed_page_bytes_sum = (", 1)
    pin("register: row-block condition", "if _sum_bpt != _legacy_bpt or (", 1)
    pin("register: r31 law carried to the sum", "# arc r31 fork delta (2026-10-29) applied to the r402", 1)
    pin("register: kv_shape row is _sum_bpt", "                        _sum_bpt,", 1)
    pin("register: census log line", "arc r402 seed sizing: %d mamba layers, per-chunk ", 1)
    pin("register: distinct-page census", "sorted(set(_layer_pages)),", 1)

    # --- PRESERVED forms (the r398/r400 backbone + the v136b machinery) ---
    pin("v136b: dtype override log", "Mamba dtype page override: spec page_size_bytes %d ", 1)
    pin("v136b: psb re-point", "self._mamba_page_size_bytes = layer_page_bytes", 1)
    pin("v136b: connector psb re-point", "self.mamba_engine.gpu_connector.page_size_bytes = (", 1)
    pin("r31: the C v136 guard comment", "# arc r31 fork delta (2026-10-29): the C v136 object sizing", 1)
    pin("r31: the get_shape CEIL law", "# arc r31 fork delta (2026-10-29): CEIL, not floor", 1)
    pin("r400: the pool-classes comment", "Two pool classes (arc r400, the r394b", 1)
    pin("r398: the regions census log", "Mamba pool (arc r398 per-group regions): storage ", 1)
    pin("r398: dedup key shape", "tuple(t.shape),", 1)
    pin("r398: seedless store refuse", "arc r398: seedless mamba store on a padded multi-group ", 1)
    pin("sched: the mirror ceil form", "-self._mamba_page_size_bytes", 2)
    pin("guard: the store size guard (1 raise + 1 r402 comment mention)", "Mamba store seed size mismatch: ", 2)
    pin("guard: the <chunk tolerance", "and dst.numel() - src.numel() > (end - start)", 1)

    # --- GONE p74m-era stale forms (the stale-kit discrimination) ---
    pin("GONE: layer[0]-only measurement", "_mt = kv_caches.get(self._mamba_layer_names[0])", 0)
    pin("GONE: the old row operand", "-layer_page_bytes", 0)
    pin("GONE: the old zero-init", "layer_page_bytes = 0", 0)
    pin("GONE: the old multi-line row head", "-(\n                                -layer_page_bytes", 0)

    # --- ORDERING chains ---
    chain("get_shape comment BEFORE the sum read",
          "arc r402 (P7.7b): size the row from the per-LAYER true page",
          "_bpt = self.seed_page_bytes_sum")
    chain("canary BEFORE the r31 tolerance guard",
          "arc r402: full-chunk seed ",
          "# arc r31 fork delta (2026-10-29): the C v136 object sizing")
    chain("register comment BEFORE the measurement",
          "arc r402 (P7.7b): measure EVERY mamba layer, not just",
          "_seed_sum = 0")
    chain("measurement BEFORE the row derivs",
          "_seed_sum += _lbytes",
          "_legacy_bpt = max(")
    chain("row derivs BEFORE the connector field set",
          "_legacy_bpt = max(",
          "self.mamba_engine.gpu_connector.seed_page_bytes_sum = (")
    chain("connector field set BEFORE the row block",
          "self.mamba_engine.gpu_connector.seed_page_bytes_sum = (",
          "if _sum_bpt != _legacy_bpt or (")
    chain("dtype log BEFORE the psb re-point",
          "Mamba dtype page override: spec page_size_bytes %d ",
          "self._mamba_page_size_bytes = layer_page_bytes")
    chain("psb re-point BEFORE the row block",
          "self._mamba_page_size_bytes = layer_page_bytes",
          "if _sum_bpt != _legacy_bpt or (")
    chain("row block BEFORE the census log",
          "if _sum_bpt != _legacy_bpt or (",
          "arc r402 seed sizing: %d mamba layers, per-chunk ")
    chain("the r402 census BEFORE the r400 regions code",
          "arc r402 seed sizing: %d mamba layers, per-chunk ",
          "Two pool classes (arc r400, the r394b")

    if fails:
        print(f"R402_STRUCTURE_FAIL {fails}")
        return 1
    print("R402_STRUCTURE_ALL_GREEN")
    return 0


if __name__ == "__main__":
    sys.exit(main())
