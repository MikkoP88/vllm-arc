"""r400 structure probe: pin the block-outermost stride-law patch's forms,
multiplicities, and ordering chains on the TRACKED kit bytes. This is the
p74m build needle-set derivation input (the r397 derived-not-asserted law:
the set discriminates the p74l-era kit from the r400 kit by construction).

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

    # --- NEW r400 positive forms ---
    pin("comment: two pool classes", "Two pool classes (arc r400, the r394b", 1)
    pin("comment: block-outermost law head", "arc r400 (the r394b honest RED): the page-row", 1)
    pin("assert: strided span", "arc r400: mamba strided region spans ", 1)
    pin("assert: stride law", "arc r400: mamba layer page stride ", 1)
    pin("assert: region bound", "arc r400: mamba group region ", 1)
    pin("form: as_strided", "torch.as_strided(", 1)
    pin("form: strided shape", "(_npages, len(g_layers), _g_psb)", 1)
    pin("form: strided strides", "(_stride0_b, _g_psb, 1)", 1)
    pin("form: _pool_bpb deriv", "_pool_bpb = (", 1)
    pin("form: nbytes // npages", "storage.nbytes() // _npages", 1)
    pin("form: nbytes % npages", "storage.nbytes() % _npages == 0", 1)
    pin("form: span head", "_span = (", 1)
    pin("form: span block term", "(_npages - 1) * _stride0_b", 1)
    pin("form: span layer term", "+ len(g_layers) * _g_psb\n", 1)
    pin("form: span bound check", "_span <= storage.nbytes()", 1)

    # --- PRESERVED else-branch (dense / layer-outer) forms ---
    pin("dense: stride0 in set", "_stride0_b in (", 1)
    pin("dense: L*psb member", "len(g_layers) * _g_psb,", 1)
    pin("dense: region head", "_region = _npages * len(g_layers) * _g_psb", 1)
    pin("dense: contiguous append", ".view(_npages * len(g_layers), _g_psb)", 1)

    # --- r398 BACKBONE carried unchanged (additive-on-base proof) ---
    pin("r398: exact-branch gate", "num_blocks * page_bytes == storage.nbytes()", 1)
    pin("r398: padded-page gate arm", "page_bytes == _psb_padded", 1)
    pin("r398: _g_psb cross-check", "int(_t1.storage_offset()) * _eb - _off0_b", 1)
    pin("r398: census log", "Mamba pool (arc r398 per-group regions): storage ", 1)
    pin("r398: dedup key offset", "int(t.storage_offset()),", 1)
    pin("r398: dedup key shape", "tuple(t.shape),", 1)
    pin("r398: seedless store refuse", "arc r398: seedless mamba store on a padded multi-group ", 1)
    pin("r398: seedless load refuse", "arc r398: seedless mamba load on a padded multi-group ", 1)

    # --- GONE p74l-era stale forms (the stale-kit discrimination) ---
    pin("GONE: old stride-law text", "the dense (B,L) page-grid law broke", 0)
    pin("GONE: old r398 stride assert", "arc r398: mamba layer page stride ", 0)
    pin("GONE: old r398 region assert", "arc r398: mamba group region ", 0)
    pin("GONE: old leading comment", "# wheel's own compute_layout_strides page-grid assert makes", 0)

    # --- ORDERING chains ---
    chain("exact gate BEFORE the r400 law", "num_blocks * page_bytes == storage.nbytes()", "arc r400 (the r394b honest RED)")
    chain("comment BEFORE _pool_bpb", "Two pool classes (arc r400, the r394b", "_pool_bpb = (")
    chain("_pool_bpb BEFORE as_strided", "_pool_bpb = (", "torch.as_strided(")
    chain("span assert BEFORE strided append", "arc r400: mamba strided region spans ", "torch.as_strided(")
    chain("strided branch BEFORE else", "torch.as_strided(", "arc r400: mamba layer page stride ")
    chain("else stride law BEFORE region bound", "arc r400: mamba layer page stride ", "arc r400: mamba group region ")
    chain("else region bound BEFORE append", "arc r400: mamba group region ", ".view(_npages * len(g_layers), _g_psb)")
    chain("the loop closes BEFORE the census log", "torch.as_strided(", "Mamba pool (arc r398 per-group regions)")

    if fails:
        print(f"R400_STRUCTURE_FAIL {fails}")
        return 1
    print("R400_STRUCTURE_ALL_GREEN")
    return 0


if __name__ == "__main__":
    sys.exit(main())
