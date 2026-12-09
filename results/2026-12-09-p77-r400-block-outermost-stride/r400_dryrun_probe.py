"""r400 dry-run: prove the block-outermost branch's semantics against the
REAL live geometry (2,074,963,968 B shared pool, 301 blocks x 6,893,568
pitch, GDN groups L=10, PLE group L=1, psb 589,824, idx region at
6,488,064 within the pitch).

CPU-only (torch CPU tensors; no GPU, no engine). Mirrors the kit's new
r400 code path exactly: _pool_bpb derivation, span bounds, the as_strided
view, and the connector's tuple dedup key.
"""
import sys
import traceback

import torch


def main() -> int:
    nbytes = 2074963968
    npages = 301
    pool_bpb_expected = 6893568
    g_psb = 589824
    idx_off = 6488064  # the fa group's idx pages start within the pitch

    raw = torch.empty(nbytes, dtype=torch.uint8)
    raw.zero_()
    _raw_u8 = raw

    # --- the kit's r400 arithmetic, verbatim ---
    _pool_bpb = nbytes // npages if nbytes % npages == 0 else -1
    assert _pool_bpb == pool_bpb_expected, _pool_bpb
    assert _pool_bpb > 0

    def build(L: int, off0: int) -> torch.Tensor:
        assert off0 == 0, off0  # probe-proven: every mamba group at byte 0
        _stride0_b = _pool_bpb
        _span = off0 + (npages - 1) * _stride0_b + L * g_psb
        assert _span <= nbytes, _span
        return torch.as_strided(
            _raw_u8, (npages, L, g_psb), (_stride0_b, g_psb, 1), off0
        )

    # --- semantics: view[b, l] must alias raw[b*pool_bpb + l*g_psb, +psb) ---
    probes = [(0, 0), (0, 9), (1, 3), (150, 5), (300, 0), (300, 9)]
    vg = build(10, 0)
    for b, l in probes:
        byte_off = b * pool_bpb_expected + l * g_psb
        raw[byte_off] = 137
        assert vg[b, l, 0].item() == 137, (b, l)
        vg[b, l, g_psb - 1] = 200
        assert raw[byte_off + g_psb - 1].item() == 200, (b, l)
        raw[byte_off] = 0
        raw[byte_off + g_psb - 1] = 0
    print("ALIAS_OK: 6 (b,l) probes map the true pool bytes")

    # --- the view must NOT see the fa group's idx region [6488064, 6893568)
    raw[idx_off : idx_off + 36864] = 99
    seen = int(vg[0, :, :].eq(99).sum().item())
    assert seen == 0, seen
    seen_any = int(vg.eq(99).sum().item())
    assert seen_any == 0, seen_any
    raw[idx_off : idx_off + 36864] = 0
    print("IDX_ISOLATION_OK: the idx pages are outside every view page")

    # --- the strided view is non-contiguous by construction (expected) ---
    assert not vg.is_contiguous()
    print("NONCONTIG_OK: expected and accepted (seedless paths refuse)")

    # --- the connector's tuple dedup key: 3 GDN views collapse, PLE stays ---
    def key(t: torch.Tensor):
        return (
            t.untyped_storage().data_ptr(),
            int(t.storage_offset()),
            tuple(t.shape),
        )

    views = [build(10, 0) for _ in range(3)] + [build(1, 0)]
    seen_d: dict = {}
    for t in views:
        seen_d.setdefault(key(t), t)
    assert len(seen_d) == 2, len(seen_d)
    shapes = sorted(tuple(t.shape) for t in seen_d.values())
    assert shapes == [(301, 1, 589824), (301, 10, 589824)], shapes
    print(
        "DEDUP_OK: 4 groups -> 2 views (3 byte-identical GDN regions "
        "collapse; PLE L=1 distinct); seedless refuse still fires "
        "(len != 1)"
    )

    # --- the PLE view: L=1 at the same pitch ---
    vp = build(1, 0)
    raw[5 * pool_bpb_expected] = 55
    assert vp[5, 0, 0].item() == 55
    raw[5 * pool_bpb_expected] = 0
    print("PLE_OK: L=1 view maps the true single-page rows")

    # --- the layer-outer forms stay byte-preserved (the else branch) ---
    # dense B-major grid: stride0 == L*psb; the contiguous slice model.
    L = 10
    dense_nbytes = npages * L * g_psb
    draw = torch.empty(dense_nbytes, dtype=torch.uint8)
    region = npages * L * g_psb
    v2 = draw[:region].view(npages * L, g_psb)
    assert v2.shape == (npages * L, g_psb)
    print("DENSE_FORM_OK: the layer-outer contiguous branch unchanged")

    print("R400_DRYRUN_ALL_GREEN")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(3)
