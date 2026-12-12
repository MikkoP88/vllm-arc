"""p74s_image_assert.py -- the r419 P7.7b r418-kit candidate in-image
proof. Runs INSIDE the image build (byte-staged, not arg-templated).
Proves against the image's OWN INSTALLED bytes: the 2-file kit overlay
(the r418 detector + the r43 transfer shadow) installed byte-identical
to the staged committed bytes; the SEVEN inherited kit md5s (the
adapter -- byte-identical to the p74r bytes, proven by the ship's
delta gate -- + the r387-proven 6; the shadow is an overlay file now,
its installed md5 proven by the byte law); the converged-repair forms
live (r389 walk + r390 third class + r393 itemsize + r396
per-attention-group + r398 the mamba pool-view fix + r400 the
block-outermost stride-law fix + r402 the per-layer seed-sizing fix +
r405 the load-path byte-view fix + r407 the load-side
seed-expectation fix + the r410 FA2-pool view + fail-loud refusal +
detector pair-row guard + the r412 ninth-defect detector fix + THE
r418 TENTH-DEFECT FIX: the detector publishes the certified page
views keyed by data pointer + the shadow's ptrs branch consumes
them) with the 26 stale forms PROVEN GONE (the stale-image
refusal: 16 carried adapter + 9 detector [4 p74p-era + 3 p74q-era
+ 2 NEW p74r-era] + 1 shadow [the convicted stride-blind from-ptr
line]); the AST structure census; the r398 + r400 + r402 + r405 +
r407 + r410 ORDERING LAWS (carried) + THE r412 DETECTOR ORDERING
LAW (carried) + THE r418 DETECTOR + SHADOW ORDERING LAWS (the
tenth-defect comment before the registry attr before the getter
before the publish def before the registry write before the publish
comment before the announce; the shadow's tenth-defect comment
before its registry attr before its getter before the page-view def
before the fallback announce before the refusal before the
consumption); py_compile clean over the whole kit; the import
smoke (the kit module imports through the ENGINE path, the new
symbols live) + the inherited registration/adapter chain + THE
DETECTOR ROUTE PROOF (extended with the r418 publish forms) + THE
PUBLISH PROOF (the shared registry on lmcache_native + the
reshape-refusal class + the single-install law) + THE SHADOW ROUTE
PROOF (the registered-view consumption live, the convicted from-ptr
line GONE) + THE R418 HANDSHAKE (the r410 register geometry at
scaled size: the REAL stock register path [the r412 recovery
inside] -> the INSTALLED detector publishing -> the INSTALLED
shadow's ptrs branch, the registered D2H/H2D byte-true vs the
engine's own addressing law, the stride-blind negative control
convicted, the geometry guard fail-loud) + the r372 idx-dtype
resolver + THE ITEMSIZE PROBE. CPU-only (no device dependency;
--network none safe)."""
import hashlib
import pathlib
import py_compile

SP = pathlib.Path("/opt/venv/lib/python3.12/site-packages")
ST = pathlib.Path("/tmp/p74sst")

# 1) the byte law: the staged files installed byte-identical (2 files)
man = {}
for ln in (ST / "overlay.md5").read_text(encoding="utf-8").splitlines():
    md5, _, rel = ln.partition("  ")
    man[rel.lstrip("*").strip()] = md5
assert len(man) == 2, "manifest files {} != 2".format(len(man))
for rel in sorted(man):
    p = SP / rel
    assert p.is_file(), "missing installed {}".format(rel)
    got = hashlib.md5(p.read_bytes()).hexdigest()
    assert got == man[rel], "{}: installed {} != staged {}".format(rel, got, man[rel])
print("P74S_BYTES_OK 2 files installed byte-identical (the r418"
      " detector md5 {} + the r43 shadow md5 {})".format(
          hashlib.md5((SP / "vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py").read_bytes()).hexdigest(),
          hashlib.md5((SP / "vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py").read_bytes()).hexdigest()))

# 2) the SEVEN inherited kit md5s (the adapter -- byte-identical
#    to the p74r bytes, proven by the ship's delta gate -- + the
#    r387-proven 6; the shadow is an overlay file now, its installed
#    md5 proven by the byte law; a corrupted base refuses here)
INHERITED = [
    ("vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py",
     "1c4ae5e92f6179db074c93952d89a869"),
    ("vllm_gaudi/xpu/patches/lmcache_hma_connector.py",
     "8348b5bbf3d1ea1d318594d2e7740ccf"),
    ("vllm_gaudi/xpu/patches/mamba_lmcache_glue.py",
     "631473074ec3ac3a4e2ef5c3226f534e"),
    ("vllm_gaudi/xpu/patches/mamba_hybrid_snap_glue.py",
     "fcfd5db732ca318f8b24ff5a2f82e06c"),
    ("vllm_gaudi/xpu/patches/lmc_mx_boot_gate.py",
     "04408d2e12cbdd8587cac4633624b7bc"),
    ("vllm_gaudi/xpu/patches/lmcint/__init__.py",
     "1f3e97d33cc8c0875c68138ff44b2e4b"),
    ("vllm_gaudi/xpu/patches/lmcint/utils.py",
     "b5300ee017ce5e3c833b0d438372066b"),
]
for rel, want in INHERITED:
    p = SP / rel
    assert p.is_file(), "missing inherited kit file {}".format(rel)
    got = hashlib.md5(p.read_bytes()).hexdigest()
    assert got == want, "INHERITED KIT DRIFTED {}: {} != {}".format(rel, got, want)
print("P74S_INHERITED_OK the 7 inherited kit files byte-identical (the"
      " adapter == the p74r bytes + the r387-proven 6 -- the overlay is"
      " 2 files, the shadow's installed md5 proven by the byte law"
      " above)")

# 3) THE LIVE WIRING-FORM ASSERT: the converged set present in the
#    INSTALLED modules, the stale forms GONE (byte-form keys, never
#    bare tokens)
KQA = SP / "vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py"
KQD = SP / "vllm_gaudi/xpu/patches/lmcint/lmc_kvfmt_detector.py"
text = KQA.read_text(encoding="utf-8")
text2 = KQD.read_text(encoding="utf-8")
KTS = SP / "vllm_gaudi/xpu/patches/lmcint/lmc_twohs_transfer.py"
text3 = KTS.read_text(encoding="utf-8")

# (label, needle, expected_count)
FORMS_AD = [
    ("the r389 wrapper branch", "if isinstance(spec, UniformTypeKVCacheSpecs):", 1),
    ("the r389 idx third class", "isinstance(layer_spec, MLAAttentionSpec)", 1),
    ("the r389 compressed discriminator", 'getattr(layer_spec, "tokens_per_state", 1) > 1', 1),
    ("the r389 plain mamba chain", "elif isinstance(spec, MambaSpec):", 1),
    ("the r389 plain attn chain", "elif isinstance(spec, (FullAttentionSpec, SlidingWindowSpec)):", 1),
    ("the r390 connector", "class QSAIdxPageConnector(GPUConnectorInterface):", 1),
    ("the r390 idx engine builder", "def _init_qsa_idx_engine(", 1),
    ("the r390 dedicated engine name", 'engine_name = f"{ENGINE_NAME}-qsa_idx"', 1),
    ("the r390 register census", "QSA idx register: %d tensors (blocks=%d, ", 1),
    ("the r390 dtype override census", "QSA idx dtype override: row_bytes %d -> %d ", 1),
    ("the r390 pool census", "QSA idx engine CPU pool scaled %d GB -> %d GB (ratio=%s, ", 1),
    ("the r390 vacuity guard", "arc r390: QSA idx engine built but no idx tensors ", 1),
    ("the r390 retrieve equality", "QSA idx retrieve mismatch for req ", 1),
    ("the r393 itemsize guard", 'if not hasattr(_kv_dtype, "itemsize"):', 1),
    ("the r393 chunk-bytes itemsize", "_attn_chunk_bytes = int(_kv_dtype.itemsize)", 1),
    ("the r393 row-bytes itemsize", "row_bytes=int(_ihs * _idt.itemsize)", 1),
    ("the r396 walk-entry widening", 'len(getattr(kv_cache_config, "kv_cache_groups", [])) > 1', 1),
    ("the r396 walk gate", "if _walk_needed:", 1),
    ("the r396 per-group census append", "attn_groups.append(", 2),
    ("the r396 primary layer-names law", 'attn_groups[0]["layer_names"]', 2),
    ("the r396 chunk LCM raise", "chunk-shrink class", 1),
    ("the r396 chunk LCM modulo", 'config.chunk_size % int(_ag["block_size"]) != 0', 1),
    ("the r396 layerwise disable", "Multi-group attention models do not support", 1),
    ("the r396 census log", "LMCache multi-group attention:", 1),
    ("the r396 scheduler mirror", "_sched_kvh, _sched_hs = self._attn_primary_geom", 1),
    ("the r396 worker extras loop", "f\"{ENGINE_NAME}-attn{_xg['group_idx']}\"", 1),
    ("the r396 extra engine log", "LMCache attn extra engine built:", 1),
    ("the r396 per-group gate raise", "carries mixed per-layer ", 1),
    ("the r396 per-group gate bug text", "bug, not a model limitation", 1),
    ("the walk-less gate (historical, kept)", "boot with ARC_LMC=0 for this model.", 1),
    ("the r396 pure-attn register branch", "if self._attn_layer_names and self._mamba_group_idx is None:", 1),
    ("the r396 multi-group register log", "Multi-group register_kv_caches: %d primary attn ", 1),
    ("the r396 extras registration block", "self._attn_extra_kvcaches.append(_xkvs)", 1),
    ("the r396 extras registration log", "LMCache extra attn register:", 1),
    ("the r396 extras missing raise", "'s tensors missing from ", 1),
    ("the r396 generalized vacuity", "extra attention engines built but not all", 1),
    ("the r396 lag ax tuple", '"ax",', 1),
    ("the r396 flush extra_failed set", "extra_failed: set[str] = set()", 1),
    ("the r396 flush attn skip law", "or rid in extra_failed", 1),
    ("the r396 immediate extras flag", "_extra_imm_failed = False", 1),
    ("the r396 immediate consistency law", "Immediate extra attn store failed", 1),
    ("the r396 flush consistency law", "dropping its pending primary attn", 1),
    ("the r396 load extras retrieve", "x_ret = _xeng.retrieve(", 1),
    ("the r396 load extras slot slice", "slot_mapping=_xms[_xi].to(device)[", 1),
    ("the r396 load equality raise", "Extra attn retrieve mismatch", 1),
    ("the r396 extras served counter", "extras_served = 0", 1),
    ("the r396 instrument extras form", '"extras=%d tokens",', 1),
    ("the r396 r43 guard", "attn pool view permute is not contiguous", 1),
    ("the r396 r43 refusal law", "refusing to reshape a silent copy", 1),
    ("the r396 factory attn_bs resolve", "_attn_bs = attn_block_size if attn_block_size is not None else block_size", 1),
    ("the r396 factory extra mapping loop", "enumerate(request.attn_extra_slot_mappings)", 1),
    ("the r396 call-site attn_block_size", "attn_block_size=self._attn_block_size,", 4),
    ("the r396 call-site extra groups", "attn_extra_groups=(self._attn_extra_groups or None),", 4),
    ("the kept tensor element_size", "_tt.element_size() * self.width_elems != self.row_bytes", 1),
    ("the kept meas tensor element_size", "_meas_row = _meas_width * _i0.element_size()", 1),
    ("the r398 group-layers field", "self._mamba_group_layers: list[list[str]] = []", 1),
    ("the r398 padded-page field", "self._mamba_page_size_padded: int | None = None", 1),
    ("the r398 walk local group lists (field+local)", "mamba_group_layers: list[list[str]] = []", 2),
    ("the r398 walk group_mamba_names", "group_mamba_names: list[str] = []", 1),
    ("the r398 uniform-arm append", "mamba_group_layers.append(list(group_mamba_names))", 1),
    ("the r398 mambaspec-arm append", "mamba_group_layers.append(list(group.layer_names))", 1),
    ("the r398 walk assign group layers", "self._mamba_group_layers = mamba_group_layers", 1),
    ("the r398 mambaspec-arm padded assign", "self._mamba_page_size_padded = spec.page_size_bytes", 1),
    ("the r398 padded-page bare count", "self._mamba_page_size_padded", 4),
    ("the r398 group-layers bare count", "self._mamba_group_layers", 3),
    ("the r398 walk append count", "mamba_group_layers.append(", 2),
    ("the r398 exact-branch storage gate", "num_blocks * page_bytes == storage.nbytes()", 1),
    ("the r398 exact-branch padded gate", "page_bytes == _psb_padded", 1),
    ("the r398 padded capture read", "_psb_padded = self._mamba_page_size_padded", 1),
    ("the r398 padded capture assert", "arc r398: mamba pool view reached without the walk's ", 1),
    ("the r398 legacy view now gated", "raw.view(torch.uint8).view(num_blocks, page_bytes)", 1),
    ("the r398 region-views init", "pool_views = []", 1),
    ("the r398 raw u8 base", "_raw_u8 = raw.view(torch.uint8)", 1),
    ("the r398 register group loop", "for g_layers in self._mamba_group_layers:", 1),
    ("the r398 empty-group assert", "arc r398: empty mamba group layer list", 1),
    ("the r398 group-head missing assert", "arc r398: mamba group head tensor missing ", 1),
    ("the r398 head element_size", "_eb = _t0.element_size()", 1),
    ("the r398 head npages", "_npages = int(_t0.shape[0])", 1),
    ("the r398 head stride0 bytes", "_stride0_b = int(_t0.stride(0)) * _eb", 1),
    ("the r398 head offset bytes", "_off0_b = int(_t0.storage_offset()) * _eb", 1),
    ("the r398 second-tensor assert", "arc r398: mamba group second tensor ", 1),
    ("the r398 psb seed", "_g_psb = _psb_padded", 1),
    ("the r398 psb cross-check", "_g_psb == _psb_padded", 1),
    ("the r398 psb cross-check arithmetic", "int(_t1.storage_offset()) * _eb - _off0_b", 1),
    ("the r398 page-grid law text (carried into the r400 assert)", "the page-grid layout law", 1),
    ("the r398 npages assert", "assert _npages > 0", 1),
    ("the else-branch stride law frame", "assert _stride0_b in (", 1),
    ("the else-branch stride L*psb form", "len(g_layers) * _g_psb,", 1),
    ("the else-branch region bytes", "_region = _npages * len(g_layers) * _g_psb", 1),
    ("the else-branch bounds assert", "assert _off0_b + _region <= storage.nbytes()", 1),
    ("the else-branch region view", ".view(_npages * len(g_layers), _g_psb)", 1),
    ("the r398 region census log", "Mamba pool (arc r398 per-group regions): storage ", 1),
    ("the r398 kvcaches assign", "self._mamba_kvcaches = pool_views", 1),
    ("the r398 post_init views", "self.mamba_engine.post_init(kvcaches=pool_views)", 1),
    ("the r398 views wiring count", "kvcaches=pool_views", 2),
    ("the r398 tuple dedup decl", "seen: dict[tuple, torch.Tensor] = {}", 1),
    ("the r398 tuple key offset", "int(t.storage_offset()),", 1),
    ("the r398 tuple key shape", "tuple(t.shape),", 1),
    ("the r398 seedless store guard", "arc r398: seedless mamba store on a padded multi-group ", 1),
    ("the r398 seedless load guard", "arc r398: seedless mamba load on a padded multi-group ", 1),
    ("the r398 seedless single-view law", "if len(self.kvcaches or []) != 1:", 2),
    ("the r398 seed law text count", "the v136 boundary-", 2),
    ("the span-bounds law text (carried: the r400 span assert reuses it)", "does not describe this pool", 1),
    ("the r400 two-pool-classes comment", "Two pool classes (arc r400, the r394b", 1),
    ("the r400 block-outermost law head", "arc r400 (the r394b honest RED): the page-row", 1),
    ("the r400 strided span assert", "arc r400: mamba strided region spans ", 1),
    ("the r400 stride-law assert", "arc r400: mamba layer page stride ", 1),
    ("the r400 region-bound assert", "arc r400: mamba group region ", 1),
    ("the r400 as_strided window", "torch.as_strided(", 1),
    ("the r400 strided shape", "(_npages, len(g_layers), _g_psb)", 1),
    ("the r400 strided strides", "(_stride0_b, _g_psb, 1)", 1),
    ("the r400 pool pitch deriv", "_pool_bpb = (", 1),
    ("the r400 pool pitch division", "storage.nbytes() // _npages", 1),
    ("the r400 pool pitch exactness gate", "storage.nbytes() % _npages == 0", 1),
    ("the r400 span head", "_span = (", 1),
    ("the r400 span block term", "(_npages - 1) * _stride0_b", 1),
    ("the r400 span layer term (the newline tail form: bash-literal)", "+ len(g_layers) * _g_psb", 1),
    ("the r400 span bound check", "_span <= storage.nbytes()", 1),
    ("the r402 ctor sum param", "seed_page_bytes_sum: int | None = None,", 1),
    ("the r402 ctor field assign", "self.seed_page_bytes_sum = seed_page_bytes_sum", 1),
    ("the r402 get_shape law comment", "arc r402 (P7.7b): size the row from the per-LAYER true page", 1),
    ("the r402 get_shape sum read", "_bpt = self.seed_page_bytes_sum", 1),
    ("the r402 legacy fallback read", "_bpt = self.page_size_bytes * self.num_layers", 1),
    ("the r402 ceil row on _bpt", "-(-_bpt // self.tokens_per_page),", 1),
    ("the r402 canary comment", "arc r402 (P7.7b): the drift canary.", 1),
    ("the r402 canary full-chunk condition", "and (end - start) == self.tokens_per_page", 1),
    ("the r402 canary register-sum equality", "and src.numel() != self.seed_page_bytes_sum", 1),
    ("the r402 canary raise text", "arc r402: full-chunk seed ", 1),
    ("the r402 measure-every-layer comment", "arc r402 (P7.7b): measure EVERY mamba layer, not just", 1),
    ("the r402 per-layer loop", "for _ln in self._mamba_layer_names:", 1),
    ("the r402 per-layer page list", "_layer_pages.append(_lbytes)", 1),
    ("the r402 sum accumulation", "_seed_sum += _lbytes", 1),
    ("the r402 layer0 from the list", "layer_page_bytes = _layer_pages[0]", 1),
    ("the r402 legacy row deriv", "_legacy_bpt = max(", 1),
    ("the r402 sum row deriv", "_sum_bpt = (", 1),
    ("the r402 exception list-wipe tail (the bash-literal needle law)", "_layer_pages = []", 1),
    ("the r402 sum init + exception wipe (the bash-literal needle law)", "_seed_sum = 0", 2),
    ("the r402 connector field set", "self.mamba_engine.gpu_connector.seed_page_bytes_sum = (", 1),
    ("the r402 row-block condition", "if _sum_bpt != _legacy_bpt or (", 1),
    ("the r402 r31-law-carried comment", "# arc r31 fork delta (2026-10-29) applied to the r402", 1),
    ("the r402 kv_shape row (the rewrapped unique form)", "                        _sum_bpt,", 1),
    ("the r402 census log line", "arc r402 seed sizing: %d mamba layers, per-chunk ", 1),
    ("the r402 distinct-page census", "sorted(set(_layer_pages)),", 1),
    ("the r405 comment head", "arc r405 (P7.7b): torch-XPU ships no index_copy_xpu kernel", 1),
    ("the r405 sixth-defect naming", "died at this exact write on the FIRST authorized external", 1),
    ("the r405 tier analysis line", "champion idx posture; the main-attn + mamba tiers ride", 1),
    ("the r405 route law line", "moves the same bytes -- fp8 (itemsize 1, the r393 law),", 1),
    ("the r405 MX-inheritance line", "inherit the same route (the all-MX-and-fp8 directive).", 1),
    ("the r405 probe-proof line", "GREEN): the dtype-typed form raises exactly as banked,", 1),
    ("the r405 byte-view route", "_tt.view(torch.uint8).index_copy_(0, ids, rows_u8)", 1),
    ("the r405 byte rows deriv head", "rows_u8 = (", 1),
    ("the r405 byte rows reshape", ".reshape(n, 1, self.states_per_block, self.row_bytes)", 1),
    ("the r407 comment head", "arc r407 (P7.7b): the load-side expected seed size shares", 1),
    ("the r407 by-construction line", "the r402 register-time sizing terms BY CONSTRUCTION -- the", 1),
    ("the r407 true-page-sum line", "per-layer TRUE page sum the register walk measured and", 1),
    ("the r407 connector-parking line", "parked on the connector (seed_page_bytes_sum), with the", 1),
    ("the r407 fallback line", "legacy uniform product kept as the exact fallback when", 1),
    ("the r407 exception-path line", "that measurement never ran (the r402 exception path) and", 1),
    ("the r407 uniform-byte line", "byte-identical on uniform pools where the sum EQUALS the", 1),
    ("the r407 dense-lane line", "product (every dense-GDN lane). The r394e leg located the", 1),
    ("the r407 PLE-delta line", "asymmetry live on qwen4: the PLE singleton's 196,608 B page", 1),
    ("the r407 over-count line", "by 376,832 B (17,776,640 vs the stored 17,399,808), so the", 1),
    ("the r407 first-load line", "first load event any lane ever fired -- one site past the", 1),
    ("the r407 guard-death line", 'r405 byte-view write -- died at the guard below ("Mamba', 1),
    ("the r407 banked-raise line", 'seed size 17399808 != expected 17776640" x2 TP ranks). The', 1),
    ("the r407 symmetry line", "store side seeds by the measured sum; the load side now", 1),
    ("the r407 symmetry tail", "expects the same bytes.", 1),
    ("the r407 nested getattr", 'getattr(self.mamba_engine, "gpu_connector", None),', 1),
    ("the r407 sum read", '"seed_page_bytes_sum",', 1),
    ("the r410 producing-branch comment head", "arc r410 (2026-12-10): the FlashAttention wrapper pool class", 1),
    ("the r410 wheel-contract naming", "The wheel's FlashAttentionImpl", 1),
    ("the r410 pool-contract source cite", "flash_attn.py:1184 -- the docstring", 1),
    ("the r410 K/V order read side", "kv_cache.transpose(1, 2).split(head_size, dim=-1) -> key FIRST,", 1),
    ("the r410 K/V order both directions", "flash_attn.py:1233 the attention read side, :1454", 1),
    ("the r410 write-side order line", "the reshape_and_cache_flash write side -- the definitive K/V byte", 1),
    ("the r410 banked-geometry line", "strides (6893568, 512, 512, 1)) and splits the row as", 1),
    ("the r410 both-prior-branches-reject line", "r43 guard wants shape[1] == 2; the TQ branch is flag-gated off on", 1),
    ("the r410 self-consistent-wrong class line", "a transfer self-consistent", 1),
    ("the r410 live-conviction cite line", "r409b live conviction, results/2026-12-10-p77-r409b-lmc-probe).", 1),
    ("the r410 view-law comment head", "The byte-true view: unflatten the pair row (a pure view op on a", 1),
    ("the r410 view construction", "t.unflatten(3, (2, _hs)).permute(0, 2, 1, 3, 4)", 1),
    ("the r410 row-min guard", "int(t.shape[3]) >= 256", 1),
    ("the r410 row-even guard", "and int(t.shape[3]) % 2 == 0", 1),
    ("the r410 head-size deriv", "_hs = int(t.shape[3]) // 2", 1),
    ("the r410 data_ptr identity proof", "_view.data_ptr() != t.data_ptr()", 1),
    ("the r410 stride-triple proof s4", "or int(_vs[4]) != 1", 1),
    ("the r410 stride-triple proof s3", "or int(_vs[3]) != _hs", 1),
    ("the r410 stride-triple proof s1", "or int(_vs[1]) != 2 * _hs", 1),
    ("the r410 in-branch refusal head", "arc r410: FA2 attn pool view is not byte-true", 1),
    ("the r410 fail-loud refusal head", "arc r410: unrecognized attn pool class", 1),
    ("the r410 salad-class naming (the in-branch refusal tail)", "r394f/r409b salad class)", 1),
    ("the r410 register-time refusal law line", "a class no branch recognizes must refuse at", 1),
    ("the r410 r396-posture line", "REGISTER (the r396 posture), never corrupt at request time", 1),
    ("the r410 r43-pattern line", "the same fail-loud pattern that made the dense lane byte-true", 1),
    ("the r410 element-addressing law line", "element (P, N, 0, two, hs) addresses byte P*stride0 +", 1),
    ("the r410 BLNHC-pitch line", "page stride the wrapper group's full pitch 6,893,568),", 1),
    ("the r410 detector+shadow handoff line", "admits exactly this strided class and the r43 shadow transfer", 1),
    ("the r410 pitch-free law tail", "stride-true for any page pitch, contiguous or not.", 1),
    ("the r410 proof-law line", "data_ptr identity -- a silent unflatten/permute copy can never", 1),
    ("the r410 proof-law tail", "the stride triple (the pair-row addressing).", 1),
    ("the r410 fall-through count law (3 surviving sites, the 4th was the convicted fall-through)", "        return t", 3),
]
for label, form, want in FORMS_AD:
    got = text.count(form)
    assert got == want, "kit form {} count {} != {} ({!r})".format(label, got, want, form)
FORMS_DE = [
    ('the r410 detector comment head', 'arc r410: the OLD t.is_contiguous() gate here rejected', 1),
    ('the r410 reformed outer guard', 'if (t.dim() == 5 and int(t.shape[0]) >= 16 and int(t.shape[3]) == 2', 1),
    ('the r410 stride read', '_s = t.stride()', 1),
    ('the r410 head-size capture', '_hs = int(t.shape[4])', 1),
    ('the r410 strided= announce form', 'strided={not t.is_contiguous()}', 1),
    ('the r410 header lane-class line', 'BLNHC-strided on the r410 FlashAttention-wrapper lane', 1),
    ('the r410 pitch-free line', 'the page pitch (stride0) stays free -- the', 1),
    ('the r410 admitted-class line', 'the pair-row class the', 1),
    ('the r410 advanced-indexing line', 'advanced indexing is stride-true for', 1),
    ('the r410 banked-geometry class line', "the qwen4 FlashAttention wrapper's BLNHC strided views", 1),
    ('the r410 stock-fallback naming line', 'dropped the lane back onto stock', 1),
    ('the r410 salad-conviction line', 'layout-wrong transfer the r394f/r409b salad class', 1),
    ('the r412 ninth-defect comment head', 'arc r412 (the ninth defect, located live at r394g): the', 1),
    ('the r412 register-time recovery cite', 'initialize_kvcaches_ptr ->', 1),
    ('the r412 recovery op cite', 'attempt_permute_to_contiguous_view, gpu_connectors.py:145)', 1),
    ('the r412 recovery law line', 're-sorts the strided kit views BEFORE discover() ever sees', 1),
    ('the r412 sort-move line', 'descending stride sort moves NH dim-2 -> dim-1', 1),
    ('the r412 nh2 flag', '_nh2 = int(_s[1]) == 2 * _hs', 1),
    ('the r412 nh1 flag', '_nh1 = int(_s[2]) == 2 * _hs and int(t.shape[1]) == 1', 1),
    ('the r412 disjunction gate', 'and (_nh2 or _nh1):', 1),
    ('the r412 metadata-only canonicalization', 'kv_caches = [x.permute(0, 2, 1, 3, 4) for x in kv_caches]', 1),
    ('the r412 recovered-form tag', '_form = "dim1rec"', 1),
    ('the r412 announce form= tail', 'f"form={_form})",', 1),
    ('the r412 honest-correction tail', 'the register-time recovery proved otherwise,', 1),
    ('the r412 header dim-2 line', 'NH at dim 2 (the view', 1),
    ('the r412 header dim-1 line', 'NH at dim 1 (the', 1),
    ('the r412 header canonicalization line', 'dim-1 form back with a metadata-only permute', 1),
    ('the r412 header residual-reshape law', 'residual reshape canonicalization only ever sees contiguous', 1),
    ('the r412 nh2-keeps-triple law', '_nh2 keeps the r410 triple', 1),
    ('the r412 order law line', 'A contiguous dim-1 form satisfies BOTH flags; _nh2', 1),
    ("the lmcache_native import (the registry's shared object)", 'import lmcache.lmcache_native as lmcache_native', 1),
    ('the r418 rewrap of the r412 correction note', 'the pointer. r412 correction: this note originally', 1),
    ('the r418 tenth-defect comment head', 'arc r418 (2026-12-12): the tenth defect -- the PTRS-FORM STRIDE LOSS.', 1),
    ('the r418 connector-cite line', 'xpu_connectors.py:130) and hands THAT to', 1),
    ('the r418 live-form law line', 'multi_layer_kv_transfer -- the live form is always ptrs (the r394i', 1),
    ('the r418 registry attr', '_REG_ATTR = "_arc_pool_page_views"', 1),
    ('the r418 registry getter def', 'def _arc_pool_registry():', 1),
    ('the r418 registry read', 'reg = getattr(lmcache_native, _REG_ATTR, None)', 1),
    ('the r418 registry create', 'setattr(lmcache_native, _REG_ATTR, reg)', 1),
    ('the r418 publish function def', 'def _arc_publish_pool_views(kv_caches, bs):', 1),
    ('the r418 page-view reshape', 'page = x.reshape(int(x.shape[0]), bs, 2, int(x.shape[4]))', 1),
    ('the r418 copy refusal head', 'arc r418: the page-view reshape COPIED (data_ptr ', 1),
    ('the r418 copy refusal tail', 'publish a third buffer to the transfer registry', 1),
    ('the r418 registry write', 'reg[int(x.data_ptr())] = page', 1),
    ('the r418 publish def + call', '_arc_publish_pool_views(kv_caches, bs)', 2),
    ('the r418 publish comment', 'arc r418: publish the certified views -- the', 1),
    ('the r418 correction note head', '(r418 correction: that holds ONLY for the', 1),
]
for label, form, want in FORMS_DE:
    got = text2.count(form)
    assert got == want, "detector form {} count {} != {} ({!r})".format(label, got, want, form)
GONE_FORMS_AD = [
    ("the p74j one-line load-event instrument", 'LMCache load event: req=%s attn=%d idx=%d tokens",'),
    ("the p74j dtype element_size call (the r392 death)", "_kv_dtype.element_size()"),
    ("the p74j idt element_size call (the r393 latent twin)", "_idt.element_size()"),
    ("the p74k unconditional legacy view (the r394 death)", "pool_view = raw.view(torch.uint8).view(num_blocks, page_bytes)"),
    ("the p74k bare data_ptr dedup key", "seen.setdefault(t.untyped_storage().data_ptr(), t)"),
    ("the p74k single-view wiring", "[pool_view]"),
    ("the p74l stride-law text (the r394b death assert tail)", "dense (B,L) page-grid law broke on group "),
    ("the p74l r398 stride assert (the r394b death)", "arc r398: mamba layer page stride "),
    ("the p74l r398 region assert", "arc r398: mamba group region "),
    ("the p74l region-branch leading comment", "# wheel's own compute_layout_strides page-grid assert makes"),
    ("the p74m layer[0]-only measurement (the r394c sizing death)", "_mt = kv_caches.get(self._mamba_layer_names[0])"),
    ("the p74m old row operand", "-layer_page_bytes"),
    ("the p74m old zero-init", "layer_page_bytes = 0"),
    ("the p74n dtype-viewed rows chain tail (the r394d load-path death site)", ".reshape(n, 1, self.states_per_block, self.width_elems)"),
    ("the p74n dtype-typed pool write (the exact r394d death line)", "_tt.index_copy_(0, ids, rows)"),
    ("the p74o one-line legacy load-side product (the r394e seed-guard death)", "self._mamba_page_size_bytes * len(self._mamba_layer_names)"),
]
for label, form in GONE_FORMS_AD:
    got = text.count(form)
    assert got == 0, ("STALE KIT FORM STILL PRESENT: {} count {} --"
                      " this image would re-die the r392/r394/r394b"
                      " class at the first fp8-KV register / mamba"
                      " pool view / mamba page-stride".format(label, got))
GONE_FORMS_DE = [
    ('the p74p contiguity gate (the r409b GUARD-IN conviction)', 't.is_contiguous() and int(t.shape[0]) >= 16'),
    ('the p74p header contiguity-only line', 'contiguous zero-copy 5-D view'),
    ('the p74p header canonicalize tail', 'canonicalizes via reshape (contiguous => view).'),
    ('the p74p one-line announce tail (no strided=)', 'TWO=2 HS={int(t.shape[4])})",'),
    ('the r410 pair-row stride triple', 'int(_s[4]) == 1 and int(_s[3]) == _hs and int(_s[1]) == 2 * _hs'),
    ('the r410 header no-canonicalize line', 'r410 strided class always arrives with NH already at dim 2, so the'),
    ('the r410 silent-copy-law tail', 'the r396 silent-copy law cannot fire here.'),
    ('the p74r r412 note head (the line the r418 rewrap retired)', 'any pitch. (r412 correction: this note originally'),
    ('the r412 honest-correction note head (the p74r line form, rewrapped at r418)', '(r412 correction: this note originally'),
]
for label, form in GONE_FORMS_DE:
    got = text2.count(form)
    assert got == 0, ("STALE DETECTOR FORM STILL PRESENT: {} count {} --"
                      " this image would re-die the r394f/r409b salad"
                      " class (the unviewed-pool transfer)".format(label, got))
FORMS_TS = [
    ('the r43 header', 'arc r43 (2026-10-29): TWO_HS interleaved-pool branch for the torch-baseline', 1),
    ('the r43 source-override law', 'Source-override kit file (p41b exec_module pattern); the installed', 1),
    ('the TWO_HS format pin', '_TWO_HS = int(EngineKVFormat.NL_X_NB_BS_NH_TWO_HS)', 1),
    ('the H2D direction pin', '_H2D = int(TransferDirection.H2D)', 1),
    ('the format pass-through guard', 'if fmt != _TWO_HS or block_size <= 0:', 1),
    ('the layer shape derivation', 'layer_shape = (num_blocks, block_size, 2, hidden_size)', 1),
    ('the block index derivation', 'block_indices = valid_slots // block_size', 1),
    ('the block offset derivation', 'block_offsets = valid_slots % block_size', 1),
    ('the h2d flag', 'h2d = int(direction) == _H2D', 1),
    ('the presence announce', '"[r43xfer] TWO_HS interleaved branch live: "', 1),
    ('the list-form branch', 'paged = key_value_ptrs[layer_id]', 1),
    ('the store source view', 'src = key_value[:, layer_id, valid_mask_kv, :].transpose(0, 1)', 1),
    ('the h2d store index', 'paged[block_indices, block_offsets, :, :] = src.to(paged_memory_device, non_blocking=False)', 1),
    ('the d2h load index', 'gathered = paged[block_indices, block_offsets, :, :].to(kv_device, non_blocking=False)', 1),
    ('the load writeback', 'key_value[:, layer_id, valid_mask_kv, :] = gathered.transpose(0, 1)', 1),
    ('the orig capture', '_ORIG = mod.multi_layer_kv_transfer', 1),
    ('the from-ptr install capture', '_TENSOR_FROM_PTR = mod._tensor_from_ptr', 1),
    ("the install global decl (the second hand-authored r418 candidate this run reclassified: the OLD shadow's _install already declared it)", 'global _ORIG, _TENSOR_FROM_PTR', 1),
    ('the install hook', 'mod.multi_layer_kv_transfer = _arc_multi_layer_kv_transfer', 1),
    ('the r418 tenth-defect comment head', 'arc r418 (2026-12-12): the tenth defect -- the PTRS-FORM STRIDE LOSS. The', 1),
    ('the r418 connector-cite line', 'uint64 pointer tensor at register time (xpu_connectors.py:130) and passes', 1),
    ('the r418 lmcache_native import', 'import lmcache.lmcache_native as lmcache_native', 1),
    ('the r418 from-ptr capture slot', '_TENSOR_FROM_PTR = None', 1),
    ('the r418 unregistered flag', '_UNREGISTERED_WARNED = False', 1),
    ('the r418 registry attr', '_REG_ATTR = "_arc_pool_page_views"', 1),
    ('the r418 registry getter def', 'def _arc_pool_registry():', 1),
    ('the r418 registry read', 'reg = getattr(lmcache_native, _REG_ATTR, None)', 1),
    ('the r418 registry create', 'setattr(lmcache_native, _REG_ATTR, reg)', 1),
    ('the r418 page-view function def', 'def _arc_page_view(ptr, layer_shape, dtype, device):', 1),
    ('the r418 unregistered global decl', 'global _UNREGISTERED_WARNED', 1),
    ('the r418 registry lookup', 'page = _arc_pool_registry().get(ptr)', 1),
    ('the r418 fallback announce', '"[r43xfer] UNREGISTERED pool ptr -- C-contiguous fallback "', 1),
    ('the r418 fallback return', 'return _TENSOR_FROM_PTR(ptr, layer_shape, dtype, device)', 1),
    ('the r418 shape guard', 'if tuple(page.shape) != tuple(layer_shape):', 1),
    ('the r418 refusal head', '"arc r418: the registered page view "', 1),
    ('the r418 refusal tail', '"refusing the transfer"', 1),
    ('the r418 certified-view comment', 'arc r418: the registered stride-true view, never the', 1),
    ('the r418 page-view consumption', 'paged = _arc_page_view(ptr, layer_shape, key_value.dtype, paged_memory_device)', 1),
]
for label, form, want in FORMS_TS:
    got = text3.count(form)
    assert got == want, "shadow form {} count {} != {} ({!r})".format(label, got, want, form)
GONE_FORMS_TS = [
    ('the p74r stride-blind from-ptr reconstruction (the tenth defect)', 'paged = _TENSOR_FROM_PTR(ptr, layer_shape, key_value.dtype, paged_memory_device)'),
]
for label, form in GONE_FORMS_TS:
    got = text3.count(form)
    assert got == 0, ("STALE SHADOW FORM STILL PRESENT: {} count {} --"
                      " this image would re-fire the tenth-defect"
                      " stride-loss class (the from-ptr"
                      " reconstruction)".format(label, got))
print("P74S_KIT_FORM_OK the converged set lives in the installed kit"
      " (312 forms at expected counts: the r389 wrapper-first walk, the"
      " r390 third cache class, the r393 itemsize law, the r396"
      " per-attention-group engines end-to-end, the r398 mamba"
      " pool-view fix end-to-end, the r400 block-outermost stride-law"
      " fix end-to-end, the r402 per-layer seed-sizing fix end-to-end,"
      " the r405 load-path byte-view fix end-to-end, the r407 load-side"
      " seed-expectation fix end-to-end, the r410 FA2-pool view +"
      " fail-loud refusal + detector pair-row guard end-to-end + the"
      " r412 ninth-defect detector fix + THE r418 TENTH-DEFECT FIX"
      " [the 201 adapter forms incl. the fall-through count law + the"
      " 47 detector forms: 31 carried [12 r410 + 18 r412 + the registry's"
      " shared-object import] + 16 NEW r418 + the 38 shadow forms: 19"
      " carried r43 + 19 NEW r418]; the 26 stale forms GONE --"
      " 16 carried adapter [3 p74j-era + 3 p74k-era + 4 p74l-era +"
      " 3 p74m-era + 2 p74n-era + 1 p74o-era] + 9 detector [4 p74p-era"
      " carried + 3 p74q-era + 2 NEW p74r-era] + 1 shadow [the"
      " convicted stride-blind from-ptr reconstruction])")

# 4) THE AST STRUCTURE CENSUS: the connector's method census + the
#    walk isinstance LINE order (BOTH arms) + the engine builders
import ast

tree = ast.parse(text)
classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
funcs = {n.name: n for n in tree.body
         if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
conn = classes.get("QSAIdxPageConnector")
assert conn is not None, "QSAIdxPageConnector missing"
methods = [m.name for m in conn.body
           if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
assert methods == ["__init__", "get_shape", "initialize_kvcaches_ptr",
                   "_block_ids", "from_gpu", "to_gpu",
                   "batched_from_gpu", "batched_to_gpu"], \
    "connector methods drifted: {}".format(methods)
assert "_init_qsa_idx_engine" in funcs, "_init_qsa_idx_engine missing"
assert "_init_lmcache_engine" in funcs, "_init_lmcache_engine missing"
# _arc_attn_pool_view is a METHOD of the impl class (the r43 view
# guard lives there), NOT a module-level function -- assert it on the
# class body
_impl_view = any(
    isinstance(m, ast.FunctionDef) and m.name == "_arc_attn_pool_view"
    for m in classes["LMCacheConnectorV1Impl"].body)
assert _impl_view, "_arc_attn_pool_view missing from LMCacheConnectorV1Impl"
init = None
for m in classes["LMCacheConnectorV1Impl"].body:
    if isinstance(m, ast.FunctionDef) and m.name == "__init__":
        init = m
        break
assert init is not None, "LMCacheConnectorV1Impl.__init__ not found"

tests = []
for node in ast.walk(ast.Module(body=init.body, type_ignores=[])):
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "isinstance" and node.args):
        second = node.args[1]
        if isinstance(second, ast.Name):
            tests.append((node.lineno, second.id))
        elif isinstance(second, ast.Tuple):
            tests.extend((node.lineno, e.id) for e in second.elts
                         if isinstance(e, ast.Name))
tests.sort()
watch = ("UniformTypeKVCacheSpecs", "MambaSpec", "MLAAttentionSpec",
         "FullAttentionSpec", "SlidingWindowSpec")
seq = [t for _, t in tests if t in watch]
uni = [i for i, t in enumerate(seq) if t == "UniformTypeKVCacheSpecs"]
mla = [i for i, t in enumerate(seq) if t == "MLAAttentionSpec"]
full = [i for i, t in enumerate(seq) if t == "FullAttentionSpec"]
assert uni and min(uni) < min(full), (
    "walk isinstance LINE order wrong: {} (the wrapper branch must come"
    " FIRST)".format(seq))
assert min(mla) < min(full), (
    "walk isinstance LINE order wrong: {} (the MLA-compressed class"
    " must classify before every Full/Sliding classification -- the"
    " subclass trap)".format(seq))
assert "MambaSpec" in seq, "mamba classification vanished from the walk"
print("P74S_AST_OK the connector's 8 methods + the module-level engine"
      " builders + the walk isinstance LINE order ({}): the wrapper"
      " branch FIRST, the MLA-compressed class before every"
      " Full/Sliding classification".format(seq))

# 4b) THE ORDERING LAWS (text-offset level: a reorder that keeps every
#     form but breaks a chain refuses the build)
def before(a, b):
    ia = text.index(a)
    ib = text.index(b)
    assert ia < ib, "order law broke: {!r} ({}) !< {!r} ({})".format(
        a, ia, b, ib)

def before2(a, b):
    ia = text2.index(a)
    ib = text2.index(b)
    assert ia < ib, "detector order law broke: {!r} ({}) !< {!r} ({})".format(
        a, ia, b, ib)

def before3(a, b):
    ia = text3.index(a)
    ib = text3.index(b)
    assert ia < ib, "shadow order law broke: {!r} ({}) !< {!r} ({})".format(
        a, ia, b, ib)

# the r398 register chain: the padded capture read BEFORE the exact gate
# BEFORE the region loop BEFORE the census log BEFORE the wiring
before("_psb_padded = self._mamba_page_size_padded",
       "num_blocks * page_bytes == storage.nbytes()")
before("num_blocks * page_bytes == storage.nbytes()",
       "pool_views = []")
before("pool_views = []",
       "for g_layers in self._mamba_group_layers:")
before("for g_layers in self._mamba_group_layers:",
       "Mamba pool (arc r398 per-group regions): storage ")
before("Mamba pool (arc r398 per-group regions): storage ",
       "self._mamba_kvcaches = pool_views")
# the r398 guard order: the store (to_gpu) guard BEFORE the load (from_gpu)
# guard -- to_gpu precedes from_gpu in the connector class
before("arc r398: seedless mamba store on a padded multi-group ",
       "arc r398: seedless mamba load on a padded multi-group ")
# the r398 dedup order: the tuple key assembled BEFORE the dedup collapse
before("seen: dict[tuple, torch.Tensor] = {}",
       "int(t.storage_offset()),")
before("int(t.storage_offset()),",
       "kvs = list(seen.values())")
# the r398 walk-order law: the field decls BEFORE the walk locals BEFORE
# the walk assign (the register site consumes the capture)
before("self._mamba_page_size_padded: int | None = None",
       "self._mamba_page_size_padded = spec.page_size_bytes")
before("self._mamba_page_size_padded = spec.page_size_bytes",
       "_psb_padded = self._mamba_page_size_padded")
print("P74S_R398_ORDER_OK the r398 ordering chains live (the register"
      " chain: padded capture -> exact gate -> region loop -> census"
      " log -> wiring; the store guard before the load guard; the"
      " tuple key before the dedup collapse; the field decls before"
      " the walk capture before the register read)")

# the r400 ordering laws: the block-outermost stride-law region
before("num_blocks * page_bytes == storage.nbytes()",
       "arc r400 (the r394b honest RED): the page-row")
before("Two pool classes (arc r400, the r394b",
       "_pool_bpb = (")
before("_pool_bpb = (",
       "torch.as_strided(")
before("arc r400: mamba strided region spans ",
       "torch.as_strided(")
before("torch.as_strided(",
       "arc r400: mamba layer page stride ")
before("arc r400: mamba layer page stride ",
       "arc r400: mamba group region ")
before("arc r400: mamba group region ",
       ".view(_npages * len(g_layers), _g_psb)")
before("torch.as_strided(",
       "Mamba pool (arc r398 per-group regions)")
print("P74S_R400_ORDER_OK the r400 ordering chains live (the exact"
      " gate before the r400 law head; the two-pool-classes comment"
      " before the pool-pitch derivation before the span assert"
      " before the strided append; the strided branch BEFORE the"
      " else stride law; the else region bound BEFORE the .view"
      " append; the loop closes BEFORE the census log)")

# the r402 ordering laws: the per-layer seed-sizing region
before("arc r402 (P7.7b): size the row from the per-LAYER true page",
       "_bpt = self.seed_page_bytes_sum")
before("arc r402: full-chunk seed ",
       "# arc r31 fork delta (2026-10-29): the C v136 object sizing")
before("arc r402 (P7.7b): measure EVERY mamba layer, not just",
       "_seed_sum = 0")
before("_seed_sum += _lbytes",
       "_legacy_bpt = max(")
before("_legacy_bpt = max(",
       "self.mamba_engine.gpu_connector.seed_page_bytes_sum = (")
before("self.mamba_engine.gpu_connector.seed_page_bytes_sum = (",
       "if _sum_bpt != _legacy_bpt or (")
before("Mamba dtype page override: spec page_size_bytes %d ",
       "self._mamba_page_size_bytes = layer_page_bytes")
before("self._mamba_page_size_bytes = layer_page_bytes",
       "if _sum_bpt != _legacy_bpt or (")
before("if _sum_bpt != _legacy_bpt or (",
       "arc r402 seed sizing: %d mamba layers, per-chunk ")
before("arc r402 seed sizing: %d mamba layers, per-chunk ",
       "Two pool classes (arc r400, the r394b")
print("P74S_R402_ORDER_OK the r402 ordering chains live (the get_shape"
      " law comment before the sum read; the canary before the r31"
      " tolerance guard; the register comment before the measurement"
      " before the row derivs before the connector field set before"
      " the row block before the census log; the census before the"
      " r400 regions code)")

# the r405 ordering laws: the load-path byte-view route
before("arc r405 (P7.7b): torch-XPU ships no index_copy_xpu kernel",
       "rows_u8 = (")
before("rows_u8 = (",
       "_tt.view(torch.uint8).index_copy_(0, ids, rows_u8)")
print("P74S_R405_ORDER_OK the r405 ordering chains live (the sixth-"
      "defect comment before the byte rows deriv before the byte-view"
      " write -- the load-path route cannot silently reorder)")

# the r407 ordering laws: the load-side seed-expectation site
before("_seed_bytes_expected = (",
       "arc r407 (P7.7b): the load-side expected seed size shares")
before("arc r407 (P7.7b): the load-side expected seed size shares",
       "getattr(self.mamba_engine, \"gpu_connector\", None),")
before("getattr(self.mamba_engine, \"gpu_connector\", None),",
       "\"seed_page_bytes_sum\",")
before("\"seed_page_bytes_sum\",",
       "if seed.numel() < _seed_bytes_expected:")
print("P74S_R407_ORDER_OK the r407 ordering chains live (the"
      " assignment head before the seventh-defect comment before the"
      " nested getattr before the sum read; the fixed expectation"
      " lands BEFORE the guard pair that consumes it -- the sizing"
      " term cannot silently move)")

# 4g) THE r410 ORDERING LAWS (carried from p74q: the FA2-pool view +
#     the fail-loud refusal -- the adapter half; the chains the r413
#     needle derivation re-proved on the committed bytes; re-proven
#     here on the installed bytes at text-offset level)
before("arc r43 (2026-10-29): this engine's hybrid FA-XPU pool",
       "arc r410 (2026-12-10): the FlashAttention wrapper pool class")
before("arc r410 (2026-12-10): the FlashAttention wrapper pool class",
       "and int(t.shape[3]) % 2 == 0")
before("and int(t.shape[3]) % 2 == 0",
       "t.unflatten(3, (2, _hs)).permute(0, 2, 1, 3, 4)")
before("t.unflatten(3, (2, _hs)).permute(0, 2, 1, 3, 4)",
       "_view.data_ptr() != t.data_ptr()")
before("arc r410: FA2 attn pool view is not byte-true",
       "arc r410: unrecognized attn pool class")
before("arc r410: unrecognized attn pool class",
       "def register_kv_caches")
print("P74S_R410_ORDER_OK the r410 ADAPTER ordering chains live (the"
      " r43 branch before the FA2 branch, the comment before the row-even"
      " guard before the view before the data_ptr proof, the in-branch"
      " refusal before the fail-loud tail refusal before the next"
      " method)")
# 4g-det) the detector half, the r412 form: the header lane-class
#     line before the function; the r410 comment before the stride read
#     before the r412 ninth-defect comment before the _nh2 flag before
#     the _nh1 flag before the disjunction gate before the
#     metadata-only canonicalization before the bs resolve before the
#     announce -- and the form= tail lands LAST in the announce (the
#     r394h re-leg presence gate order)
before2("BLNHC-strided on the r410 FlashAttention-wrapper lane",
        "def _arc_discover")
before2("arc r410: the OLD t.is_contiguous() gate here rejected",
        "_s = t.stride()")
before2("_s = t.stride()",
        "arc r412 (the ninth defect, located live at r394g): the")
before2("arc r412 (the ninth defect, located live at r394g): the",
        "_nh2 = int(_s[1]) == 2 * _hs")
before2("_nh2 = int(_s[1]) == 2 * _hs",
        "_nh1 = int(_s[2]) == 2 * _hs and int(t.shape[1]) == 1")
before2("_nh1 = int(_s[2]) == 2 * _hs and int(t.shape[1]) == 1",
        "and (_nh2 or _nh1):")
before2("and (_nh2 or _nh1):",
        "kv_caches = [x.permute(0, 2, 1, 3, 4) for x in kv_caches]")
before2("kv_caches = [x.permute(0, 2, 1, 3, 4) for x in kv_caches]",
        "if int(t.shape[2]) == 1 and int(t.shape[1]) >= 16:")
before2("if int(t.shape[2]) == 1 and int(t.shape[1]) >= 16:",
        "[r43kvfmt] arc interleaved attn pool -> ")
before2("[r43kvfmt] arc interleaved attn pool -> ",
        "strided={not t.is_contiguous()}")
before2("strided={not t.is_contiguous()}",
        "form={_form}")
print("P74S_R412_ORDER_OK the r412 detector ordering chains live (the"
      " header lane-class line before the function; the r410 comment"
      " before the stride read before the r412 ninth-defect comment"
      " before the _nh2 flag before the _nh1 flag before the"
      " disjunction gate before the metadata-only canonicalization"
      " before the bs resolve before the announce -- the strided= tail"
      " before the form= tail, the form= LAST)")

# 4h) THE r418 ORDERING LAWS (the tenth-defect fix, BOTH kit halves --
#     text-offset level, the COMPLETE chain: every r418 form in its
#     committed source order, each link anchored on its neighbour -- a
#     reorder that keeps every form but breaks a link refuses the build)
# the detector half: the import -> the tenth-defect comment head -> the
# connector cite -> the live-form law -> the registry attr -> the getter
# def -> the registry read -> the registry create -> the publish def ->
# the page-view reshape -> the copy refusal -> the registry write -> the
# correction note -> the r412 note rewrap -> the honest-correction tail
# -> the publish comment -> the strided= announce -> the form= tail
before2("import lmcache.lmcache_native as lmcache_native",
        "arc r418 (2026-12-12): the tenth defect -- the PTRS-FORM STRIDE LOSS.")
before2("arc r418 (2026-12-12): the tenth defect -- the PTRS-FORM STRIDE LOSS.",
        "xpu_connectors.py:130) and hands THAT to")
before2("xpu_connectors.py:130) and hands THAT to",
        "multi_layer_kv_transfer -- the live form is always ptrs (the r394i")
before2("multi_layer_kv_transfer -- the live form is always ptrs (the r394i",
        '_REG_ATTR = "_arc_pool_page_views"')
before2('_REG_ATTR = "_arc_pool_page_views"',
        "def _arc_pool_registry():")
before2("def _arc_pool_registry():",
        "reg = getattr(lmcache_native, _REG_ATTR, None)")
before2("reg = getattr(lmcache_native, _REG_ATTR, None)",
        "setattr(lmcache_native, _REG_ATTR, reg)")
before2("setattr(lmcache_native, _REG_ATTR, reg)",
        "def _arc_publish_pool_views(kv_caches, bs):")
before2("def _arc_publish_pool_views(kv_caches, bs):",
        "page = x.reshape(int(x.shape[0]), bs, 2, int(x.shape[4]))")
before2("page = x.reshape(int(x.shape[0]), bs, 2, int(x.shape[4]))",
        "arc r418: the page-view reshape COPIED (data_ptr ")
before2("arc r418: the page-view reshape COPIED (data_ptr ",
        "publish a third buffer to the transfer registry")
before2("publish a third buffer to the transfer registry",
        "reg[int(x.data_ptr())] = page")
before2("reg[int(x.data_ptr())] = page",
        "(r418 correction: that holds ONLY for the")
before2("(r418 correction: that holds ONLY for the",
        "the pointer. r412 correction: this note originally")
before2("the pointer. r412 correction: this note originally",
        "the register-time recovery proved otherwise,")
before2("the register-time recovery proved otherwise,",
        "arc r418: publish the certified views -- the")
before2("arc r418: publish the certified views -- the",
        "strided={not t.is_contiguous()}")
before2("strided={not t.is_contiguous()}",
        'f"form={_form})",')
print("P74S_R418_DET_ORDER_OK the r418 detector ordering chain live:"
      " the import -> the tenth-defect comment -> the connector cite ->"
      " the live-form law -> the registry attr -> the getter -> the"
      " registry read -> the registry create -> the publish def -> the"
      " page-view reshape -> the copy refusal -> the registry write ->"
      " the correction note -> the r412 note rewrap -> the"
      " honest-correction tail -> the publish comment -> the announce")
# the shadow half: the r43 header -> the tenth-defect comment head -> the
# connector cite -> the import -> the from-ptr capture slot -> the
# unregistered flag -> the registry attr -> the getter def -> the registry
# read -> the registry create -> the page-view def -> the unregistered
# global decl -> the registry lookup -> the fallback announce -> the
# fallback return -> the shape guard -> the refusal -> [the r43 body] ->
# the certified-view comment -> the consumption -> the store source view
before3("arc r43 (2026-10-29): TWO_HS interleaved-pool branch for the torch-baseline",
        "arc r418 (2026-12-12): the tenth defect -- the PTRS-FORM STRIDE LOSS. The")
before3("arc r418 (2026-12-12): the tenth defect -- the PTRS-FORM STRIDE LOSS. The",
        "uint64 pointer tensor at register time (xpu_connectors.py:130) and passes")
before3("uint64 pointer tensor at register time (xpu_connectors.py:130) and passes",
        "import lmcache.lmcache_native as lmcache_native")
before3("import lmcache.lmcache_native as lmcache_native",
        "_TENSOR_FROM_PTR = None")
before3("_TENSOR_FROM_PTR = None",
        "_UNREGISTERED_WARNED = False")
before3("_UNREGISTERED_WARNED = False",
        '_REG_ATTR = "_arc_pool_page_views"')
before3('_REG_ATTR = "_arc_pool_page_views"',
        "def _arc_pool_registry():")
before3("def _arc_pool_registry():",
        "reg = getattr(lmcache_native, _REG_ATTR, None)")
before3("reg = getattr(lmcache_native, _REG_ATTR, None)",
        "setattr(lmcache_native, _REG_ATTR, reg)")
before3("setattr(lmcache_native, _REG_ATTR, reg)",
        "def _arc_page_view(ptr, layer_shape, dtype, device):")
before3("def _arc_page_view(ptr, layer_shape, dtype, device):",
        "global _UNREGISTERED_WARNED")
before3("global _UNREGISTERED_WARNED",
        "page = _arc_pool_registry().get(ptr)")
before3("page = _arc_pool_registry().get(ptr)",
        '"[r43xfer] UNREGISTERED pool ptr -- C-contiguous fallback "')
before3('"[r43xfer] UNREGISTERED pool ptr -- C-contiguous fallback "',
        "return _TENSOR_FROM_PTR(ptr, layer_shape, dtype, device)")
before3("return _TENSOR_FROM_PTR(ptr, layer_shape, dtype, device)",
        "if tuple(page.shape) != tuple(layer_shape):")
before3("if tuple(page.shape) != tuple(layer_shape):",
        '"arc r418: the registered page view "')
before3('"arc r418: the registered page view "',
        '"refusing the transfer"')
before3('"refusing the transfer"',
        "paged = key_value_ptrs[layer_id]")
before3("paged = key_value_ptrs[layer_id]",
        "arc r418: the registered stride-true view, never the")
before3("arc r418: the registered stride-true view, never the",
        "paged = _arc_page_view(ptr, layer_shape, key_value.dtype, paged_memory_device)")
before3("paged = _arc_page_view(ptr, layer_shape, key_value.dtype, paged_memory_device)",
        "src = key_value[:, layer_id, valid_mask_kv, :].transpose(0, 1)")
print("P74S_R418_SHADOW_ORDER_OK the r418 shadow ordering chain live:"
      " the r43 header -> the tenth-defect comment -> the connector cite"
      " -> the import -> the capture slot -> the unregistered flag -> the"
      " registry attr -> the getter -> the registry read -> the registry"
      " create -> the page-view def -> the unregistered decl -> the"
      " registry lookup -> the fallback announce -> the fallback return"
      " -> the shape guard -> the refusal -> the list-form branch -> the"
      " certified-view comment -> the consumption -> the store source")

# 5) py_compile the overlay + the whole kit tree
py_compile.compile(str(KQA), doraise=True)
py_compile.compile(str(KQD), doraise=True)
py_compile.compile(str(KTS), doraise=True)
kit_py = sorted((SP / "vllm_gaudi/xpu/patches/lmcint").glob("*.py"))
assert len(kit_py) == 5, "lmcint .py count {} != 5".format(len(kit_py))
for p in kit_py:
    py_compile.compile(str(p), doraise=True)
for rel, _ in INHERITED:
    if rel.endswith(".py"):
        py_compile.compile(str(SP / rel), doraise=True)
print("P74S_PYCOMPILE_OK the r410+r412+r418 kit + the whole lmcint tree +"
      " the inherited patch files")

# 6) the import smoke + the inherited chain re-proofs: the kit module
#    imports through the ENGINE path with the symbols live, the
#    registration + the adapter + the r372 idx-dtype resolver + THE
#    ITEMSIZE PROBE (the r393 law, re-proven on THIS image) + THE NEW
#    DETECTOR ROUTE PROOF (the r411 addition)
import os  # noqa: E402
import torch  # noqa: E402
# THE ITEMSIZE PROBE: dtype-byte math rides .itemsize -- re-prove the
# API assumption on THIS image's torch before any boot rides it (the
# r393 lesson: py_compile passes code assuming a modern-torch API; the
# first EXECUTION on the real wheel is what kills it)
assert torch.uint8.itemsize == 1 and not callable(torch.uint8.itemsize)
assert torch.bfloat16.itemsize == 2
assert torch.float16.itemsize == 2
assert torch.float32.itemsize == 4
assert torch.float8_e4m3fn.itemsize == 1
assert torch.float8_e5m2.itemsize == 1
print("P74S_ITEMSIZE_OK the dtype itemsize INT attribute probe-proven"
      " on THIS image (uint8=1 bfloat16=2 float16=2 float32=4"
      " fp8_e4m3fn=1 fp8_e5m2=1, none callable)")
import vllm_gaudi.models as m  # noqa: E402
assert m._HPU_AVAILABLE is False, "expected no habana on the arc image"
m.register_model()
from vllm.model_executor.models.registry import ModelRegistry  # noqa: E402
for name in ("Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration",
             "Qwen4ExpMTP", "Qwen4MoeForConditionalGeneration"):
    assert name in ModelRegistry.models, "unregistered: " + name
print("P74S_REGISTRATION_OK 4 lazy paths live in ModelRegistry")
from vllm.transformers_utils.config import _CONFIG_REGISTRY  # noqa: E402
assert "qwen4_moe" in _CONFIG_REGISTRY, "adapter not applied"
assert _CONFIG_REGISTRY["qwen4_moe"].model_type == "qwen4_moe"
print("P74S_ADAPTER_OK qwen4_moe registered")
import importlib  # noqa: E402
from vllm_gaudi.xpu.patches.lmcache_hma_connector import (  # noqa: E402
    _install_src_overrides,
)
# THE RESOLUTION-ORDER LAW (the r42/p45 circular-import lesson): the kit
# NEVER imports bare -- the src-override finder installs FIRST (exactly
# the boot order: the lmcache_connector hook runs _install ->
# _install_src_overrides -> the vendored lmcache_integration package
# execs the fork's light lmcint/__init__ instead of the stock one).
# Importing through the ENGINE path proves the real boot chain works
# with the r410 kit.
_install_src_overrides()
kit = importlib.import_module(
    "vllm.distributed.kv_transfer.kv_connector.v1."
    "lmcache_integration.vllm_v1_adapter")
assert hasattr(kit, "QSAIdxPageConnector"), "the r390 connector missing at import"
assert hasattr(kit, "_init_qsa_idx_engine"), "the idx engine builder missing at import"
assert hasattr(kit, "_init_lmcache_engine"), "the r396 engine builder missing at import"
assert hasattr(kit.LMCacheConnectorV1Impl, "_arc_attn_pool_view"), \
    "the r43 pool view missing from the impl class at import"
print("P74S_IMPORT_OK the r410+r412 kit imports through the ENGINE path"
      " (src-override finder first, the lmcint sources swapped in --"
      " QSAIdxPageConnector + _init_qsa_idx_engine +"
      " _init_lmcache_engine + _arc_attn_pool_view live)")
# THE DETECTOR ROUTE PROOF (extended at r413, probe-proven CPU-only
# on the p74q image pre-build): the ninth-defect fix's detector half
# installs through the ENGINE-path wheel hook -- the exact registration
# route the r394h re-leg's [r43kvfmt] presence gate watches live. A kit
# detector that compiles but never installs (the r409b shadow=False
# class) refuses HERE.
from vllm_gaudi.xpu.platform import _install_wheel_hooks  # noqa: E402
_install_wheel_hooks()
import inspect  # noqa: E402
dmod = importlib.import_module(
    "lmcache.v1.gpu_connector.kv_format.detectors.vllm")
_disc = dmod.VLLM_Detector.discover
assert getattr(_disc, "__qualname__", "") == "_arc_discover", \
    "the r43 detector override not installed on the ENGINE path"
_dsrc = inspect.getsource(_disc)
assert "strided={not t.is_contiguous()}" in _dsrc, \
    "the installed detector override is not the r410+r412 bytes"
assert "_nh1 = int(_s[2]) == 2 * _hs and int(t.shape[1]) == 1" in _dsrc, \
    "the r412 recovered-form guard missing from the installed override"
assert "kv_caches = [x.permute(0, 2, 1, 3, 4) for x in kv_caches]" in _dsrc, \
    "the r412 metadata-only canonicalization missing from the override"
assert 'f"form={_form})",' in _dsrc, \
    "the r412 form= announce tail missing from the installed override"
assert _dsrc.count("_arc_publish_pool_views(kv_caches, bs)") == 1, (
    "the r418 publish CALL missing from the override source (count {}"
    " -- the def-only class)".format(
        _dsrc.count("_arc_publish_pool_views(kv_caches, bs)")))
assert "arc r418: publish the certified views -- the" in _dsrc, \
    "the r418 publish comment missing from the installed override"
assert "(r418 correction: that holds ONLY for the" in _dsrc, \
    "the r418 correction note missing from the installed override"
assert "t.is_contiguous() and int(t.shape[0])" not in _dsrc, \
    "the p74p-era contiguity gate still present in the override"
assert "int(_s[4]) == 1 and int(_s[3]) == _hs and int(_s[1]) == 2 * _hs" \
    not in _dsrc, \
    "the r410-era dim-1-only triple still present (the ninth-defect" \
    " crash class)"
print("P74S_DETECTOR_OK the r412 detector override installs through"
      " the ENGINE-path wheel hook (VLLM_Detector.discover ->"
      " _arc_discover, the _nh1 flag + the metadata-only permute + the"
      " form= tail live in its source, the p74p-era contiguity gate +"
      " the r410-era dim-1-only triple GONE)")
# THE PUBLISH PROOF (r418): the detector half single-installed, in the
# wheel-hook kit namespace; the shared page-view registry is the ONE
# dict both kit halves resolve from lmcache_native -- created ON
# DEMAND by whichever half lands first (never at import, never in
# _install), so it is proven THROUGH the halves' own resolvers, never
# assumed present (the r418 proof's F2 law: shared + empty until the
# first discover); the class-attr bind intact
import sys  # noqa: E402
import lmcache.lmcache_native as lmcache_native  # noqa: E402
_KITD = "vllm_gaudi.xpu.patches.lmcint.lmc_kvfmt_detector"
_KITS = "vllm_gaudi.xpu.patches.lmcint.lmc_twohs_transfer"
_dg = _disc.__globals__
assert _dg["__name__"] == _KITD, \
    "the installed discover runs outside the wheel-hook kit namespace: {}".format(
        _dg.get("__name__"))
assert sys.modules[_KITD].__dict__ is _dg, \
    "the registered kit detector module is not the discover's namespace"
assert _dg["_ORIG_DISCOVER"] is not _disc and callable(_dg["_ORIG_DISCOVER"]), \
    "the kit detector module never installed (the single-install law)"
assert vars(dmod.VLLM_Detector)["discover"] is _disc, \
    "the wheel hook bound a different discover than the class carries"
_reg_d = _dg["_arc_pool_registry"]()
assert getattr(lmcache_native, "_arc_pool_page_views", None) is _reg_d \
    and _reg_d == {}, \
    "the detector's resolver did not create the shared registry EMPTY" \
    " (before the first discover)"
print("P74S_PUBLISH_OK the r418 publish machinery live (the registry on"
      " lmcache_native created on demand + shared by both kit halves,"
      " the kit detector single-installed in the wheel-hook kit"
      " namespace, the class bound)")
# THE SHADOW ROUTE PROOF (r418): the transfer override installs through
# the same ENGINE-path wheel hook, the module globals show the
# single-install law + the from-ptr helper capture (the convicted
# stride-blind reconstruction line is GONE from the installed bytes,
# proven form-level above)
tmod = importlib.import_module("lmcache.v1.platform.torch_ops")
_xfer = tmod.multi_layer_kv_transfer
assert getattr(_xfer, "__qualname__", "") == "_arc_multi_layer_kv_transfer", \
    "the r43+r418 shadow override not installed on the ENGINE path"
_xg = _xfer.__globals__
assert _xg["__name__"] == _KITS, \
    "the installed transfer runs outside the wheel-hook kit namespace: {}".format(
        _xg.get("__name__"))
assert sys.modules[_KITS].__dict__ is _xg, \
    "the registered kit shadow module is not the transfer's namespace"
assert _xg is not _dg, \
    "the two kit halves share ONE namespace (the two-namespace law broke)"
assert _xg["_arc_pool_registry"]() is _reg_d, \
    "the shadow's resolver does not return the detector's shared registry"
assert _xg["_ORIG"] is not _xfer and callable(_xg["_ORIG"]), \
    "the kit shadow module never installed (the single-install law)"
assert "torch_ops" in getattr(_xg["_ORIG"], "__module__", ""), \
    "the captured ORIG is not the stock torch_ops transfer"
assert _xg["_TENSOR_FROM_PTR"] is tmod._tensor_from_ptr, \
    "the from-ptr capture slot not bound to the stock helper"
print("P74S_SHADOW_OK the r418 shadow override installs through the"
      " ENGINE-path wheel hook (multi_layer_kv_transfer ->"
      " _arc_multi_layer_kv_transfer, ORIG captured, the from-ptr helper"
      " bound, the stride-blind from-ptr reconstruction GONE from the"
      " installed bytes; the two kit halves run in SEPARATE kit"
      " namespaces over ONE shared registry)")
# THE R418 HANDSHAKE (the tenth-defect fix end-to-end on the
# INSTALLED kit, CPU-only, no device dependency): the REAL stock
# register path (the pointer-tensor hand-off at xpu_connectors.py:130)
# -> the installed detector publishing -> the installed shadow's ptrs
# branch; the registered transfers byte-true vs the engine's own
# addressing law; the stride-blind p74r law reproduced under the LOUD
# fallback as the negative control (the r418_ptrsproof scaled form:
# NB=32 NL=11 BS=16 HS=128 -- the same page-pitch law, ratio NL)
import contextlib  # noqa: E402
import io  # noqa: E402
NB, NL, BS, HS = 32, 11, 16, 128
ROW = 2 * HS
LSPAN = BS * ROW
PPITCH = NL * LSPAN
POOL_BYTES = NB * PPITCH
from lmcache.utils import EngineType  # noqa: E402
from lmcache.v1.gpu_connector import gpu_connectors as gc_mod  # noqa: E402
from lmcache.v1.gpu_connector.utils import (  # noqa: E402
    get_block_size, get_num_blocks, normalize_kv_and_discover_format,
)
# the true-law bytes: the engine's row law at pool offset
# blk*PPITCH + l*LSPAN + tok*ROW + two*HS + hs -- PAT is (NL, NB, BS, 2, HS)
lay_g = ((torch.arange(NL).view(NL, 1, 1, 1, 1) * 251
          + torch.arange(NB).view(1, NB, 1, 1, 1) * 7
          + torch.arange(BS).view(1, 1, BS, 1, 1) * 3) & 0xFF).to(torch.uint8)
tw_g = (torch.arange(2).view(1, 1, 1, 2, 1) * 131
        + torch.arange(HS).view(1, 1, 1, 1, HS))
PAT = ((lay_g ^ tw_g) & 0xFF).to(torch.uint8)
# the pool backing: the (NB, NL, BS, 2, HS) page-pitch law (a reshape
# of PAT -- a fresh contiguous leaf)
pool_flat = PAT.permute(1, 0, 2, 3, 4).reshape(-1)
assert int(pool_flat.numel()) == POOL_BYTES, "the pool law broke"
lay_views = [
    pool_flat[l * LSPAN:].as_strided((NB, BS, 1, 2, HS),
                                     (PPITCH, ROW, LSPAN, HS, 1))
    for l in range(NL)
]
assert all(int(v.data_ptr()) == int(pool_flat.data_ptr()) + l * LSPAN
           for l, v in enumerate(lay_views)), "the per-layer view law broke"
ptrs = torch.empty(NL, dtype=torch.uint64)
ptrs.numpy()[:] = [w.data_ptr() for w in lay_views]
with contextlib.redirect_stdout(io.StringIO()) as reg_out:
    rec = gc_mod.attempt_permute_to_contiguous_view(list(lay_views))
    kvf, canon = normalize_kv_and_discover_format(rec, EngineType.VLLM)
_TWO = int(lmcache_native.EngineKVFormat.NL_X_NB_BS_NH_TWO_HS)
assert int(kvf) == _TWO, \
    "the stock register path lost the TWO_HS format: {}".format(kvf)
assert "strided=True" in reg_out.getvalue() and "form=dim1rec" \
    in reg_out.getvalue(), "the announce did not carry the recovered form"
reg = getattr(lmcache_native, "_arc_pool_page_views")
assert reg is _reg_d and len(reg) == NL, \
    "the first register published {} keys != the {} layer views".format(
        len(reg), NL)
assert set(int(v.data_ptr()) for v in lay_views) == set(reg.keys()), \
    "the publish missed layer pointers"
for l in range(NL):
    page = reg[int(lay_views[l].data_ptr())]
    assert tuple(page.shape) == (NB, BS, 2, HS), \
        "the published page shape {} wrong".format(page.shape)
    assert tuple(page.stride()) == (PPITCH, ROW, HS, 1), \
        "the published page strides {} broke the page-pitch law".format(
            page.stride())
    assert int(page.data_ptr()) == int(lay_views[l].data_ptr()), \
        "the published page COPIED (data_ptr moved)"
assert (get_num_blocks(canon, kvf), get_block_size(canon, kvf)) == (NB, BS), \
    "the stock spec read {}/{} != {}/{}".format(
        get_num_blocks(canon, kvf), get_block_size(canon, kvf), NB, BS)
slots = torch.arange(NB * BS, dtype=torch.int64)
blk_i = slots // BS
tok_i = slots % BS
dir_d2h = int(lmcache_native.TransferDirection.D2H)
fx = tmod.multi_layer_kv_transfer
bundle = torch.zeros(2, NL, NB * BS, HS, dtype=torch.uint8)
real_tfp = _xg["_TENSOR_FROM_PTR"]
tfp_calls = []
def _counting_tfp(*a, **kw):
    tfp_calls.append(1)
    return real_tfp(*a, **kw)
_xg["_TENSOR_FROM_PTR"] = _counting_tfp
try:
    with contextlib.redirect_stdout(io.StringIO()) as d2h_out:
        fx(bundle, ptrs, slots, "cpu", NB * BS, dir_d2h, kvf,
           block_size=BS, head_size=HS)
finally:
    _xg["_TENSOR_FROM_PTR"] = real_tfp
assert len(tfp_calls) == 0, \
    "the registered D2H rebuilt a view through _tensor_from_ptr"
assert "UNREGISTERED" not in d2h_out.getvalue(), \
    "the registered D2H fired the loud fallback"
assert "TWO_HS interleaved branch live" in d2h_out.getvalue(), \
    "the transfer announce missing"
# the true law: bundle[two, l, i, :] == PAT[l, blk_i, tok_i, two, :]
exp_true = torch.zeros(2, NL, NB * BS, HS, dtype=torch.uint8)
for two in range(2):
    exp_true[two] = PAT[:, blk_i, tok_i, two, :]
assert torch.equal(bundle, exp_true), \
    "the registered D2H bytes differ from the engine's own law"
# the stride-blind p74r law (the tenth defect): the C-contiguous stride
# product over layer_shape reads address' = (l + blk) * LSPAN +
# tok * ROW -- WRONG at every block >= 1 (the page pitch folded)
off_blind = ((torch.arange(NL).view(NL, 1) + blk_i.view(1, -1)) * LSPAN
             + tok_i.view(1, -1) * ROW)
blind_rows = pool_flat[off_blind.unsqueeze(-1)
                       + torch.arange(ROW).view(1, 1, ROW)]
exp_blind = blind_rows.view(NL, NB * BS, 2, HS).permute(2, 0, 1, 3)
assert not torch.equal(bundle, exp_blind), \
    "the registered D2H equals the blind law (the fix is not live)"
# per ROW: the two laws agree on every block-0 row and differ on EVERY
# blk>=1 row (the pattern law is collision-free at this geometry)
_row_neq = (bundle != exp_blind).any(dim=3).any(dim=1).any(dim=0)
assert int(_row_neq.numel()) == NB * BS \
    and not bool(_row_neq[:BS].any()) and bool(_row_neq[BS:].all()), \
    "the two laws must agree on every block-0 row and differ on every" \
    " blk>=1 row (block-0 differing {}, blk>=1 differing {} of {})".format(
        int(_row_neq[:BS].sum()), int(_row_neq[BS:].sum()), NB * BS - BS)
# the geometry guard: a registered page viewed at the WRONG geometry
# refuses loudly, never transfers
try:
    fx(bundle, ptrs, slots, "cpu", NB * BS, dir_d2h, kvf,
       block_size=BS + 1, head_size=HS)
    raise AssertionError("the geometry mismatch did not refuse")
except ValueError as exc:
    assert "arc r418" in str(exc) and "refusing the transfer" in str(exc), \
        "the refusal is not the loud r418 form: {}".format(exc)
except AssertionError:
    raise
# the registered H2D into a second pool: a PARTIAL slot plan, so the
# residue rows prove no foreign bleed (residue + exactly the
# true-law writes)
RESIDUE = 0x5B
pool2 = torch.full((POOL_BYTES,), RESIDUE, dtype=torch.uint8)
lay_views2 = [
    pool2[l * LSPAN:].as_strided((NB, BS, 1, 2, HS),
                                 (PPITCH, ROW, LSPAN, HS, 1))
    for l in range(NL)
]
ptrs2 = torch.empty(NL, dtype=torch.uint64)
ptrs2.numpy()[:] = [w.data_ptr() for w in lay_views2]
with contextlib.redirect_stdout(io.StringIO()):
    rec2 = gc_mod.attempt_permute_to_contiguous_view(list(lay_views2))
    kvf2, canon2 = normalize_kv_and_discover_format(rec2, EngineType.VLLM)
assert int(kvf2) == _TWO, \
    "the second register lost the TWO_HS format"
h2d_blks = [0, 3, 7, 16, 31]
# the partial block: three tokens of block 11, through an explicit index
# tensor (the proof never leans on nested-tuple subscript semantics)
tok_part = torch.tensor([2, 5, 9], dtype=torch.int64)
slots2 = torch.tensor(
    [b * BS + t for b in h2d_blks for t in range(BS)]
    + [11 * BS + t for t in (2, 5, 9)], dtype=torch.int64)
n2 = int(slots2.numel())
hb = slots2 // BS
ht = slots2 % BS
bundle2 = torch.zeros(2, NL, n2, HS, dtype=torch.uint8)
for two in range(2):
    bundle2[two] = PAT[:, hb, ht, two, :]
dir_h2d = int(lmcache_native.TransferDirection.H2D)
with contextlib.redirect_stdout(io.StringIO()) as h2d_out:
    fx(bundle2, ptrs2, slots2, "cpu", NB * BS, dir_h2d, kvf2,
       block_size=BS, head_size=HS)
assert "UNREGISTERED" not in h2d_out.getvalue(), \
    "the registered H2D fired the loud fallback"
pool_law = PAT.permute(1, 0, 2, 3, 4)
exp_pool2 = torch.full((POOL_BYTES,), RESIDUE, dtype=torch.uint8)
exp2 = exp_pool2.view(NB, NL, BS, 2, HS)
exp2[h2d_blks] = pool_law[h2d_blks]
exp2[11, :, tok_part] = pool_law[11, :, tok_part]
assert torch.equal(pool2, exp_pool2), \
    "the registered H2D is not residue + exactly the true-law writes" \
    " (rows restored, no foreign bleed)"
# THE NEGATIVE CONTROL (the p74r law reproduced under the LOUD
# fallback): with the registry EMPTY the fallback announces ONCE,
# rebuilds every layer through the blind stride product, and the
# bundle equals the blind law -- the exact tenth-defect class the fix
# refuses
reg_save = dict(reg)
reg.clear()
tfp_calls2 = []
def _counting_tfp2(*a, **kw):
    tfp_calls2.append(1)
    return real_tfp(*a, **kw)
_xg["_TENSOR_FROM_PTR"] = _counting_tfp2
bundle3 = torch.zeros(2, NL, NB * BS, HS, dtype=torch.uint8)
try:
    with contextlib.redirect_stdout(io.StringIO()) as fb_out:
        fx(bundle3, ptrs, slots, "cpu", NB * BS, dir_d2h, kvf,
           block_size=BS, head_size=HS)
finally:
    _xg["_TENSOR_FROM_PTR"] = real_tfp
    reg.update(reg_save)
fb_s = fb_out.getvalue()
assert fb_s.count("UNREGISTERED pool ptr -- C-contiguous fallback") == 1, \
    "the fallback announce is not once-only ({} firings)".format(
        fb_s.count("UNREGISTERED"))
assert len(tfp_calls2) == NL, \
    "the fallback from-ptr calls {} != one per layer".format(len(tfp_calls2))
assert torch.equal(bundle3, exp_blind), \
    "the fallback did not reproduce the blind law (the tenth-defect bytes)"
print("P74S_HANDSHAKE_OK the r418 handshake live on the installed kit"
      " (the real stock register path -> the installed detector"
      " publishing -> the installed shadow's ptrs branch: the registered"
      " D2H byte-true vs the engine's own law with ZERO from-ptr"
      " reconstructions and every blk>=1 row discriminated from the"
      " blind law, the geometry mismatch refusing loudly, the registered"
      " H2D == residue + exactly the true-law writes, the unregistered"
      " fallback LOUD once + the blind law reproduced byte for byte)")
from vllm_gaudi.xpu.qwen4.indexer_qsa import (  # noqa: E402
    resolve_indexer_kv_dtype,
)
os.environ.pop("VLLM_QSA_INDEXER_KV_DTYPE", None)
dt, srcv = resolve_indexer_kv_dtype()
assert dt is torch.bfloat16 and srcv == "auto", \
    "unset resolve {} {} != bfloat16/auto".format(dt, srcv)
os.environ["VLLM_QSA_INDEXER_KV_DTYPE"] = "fp8"
dt, srcv = resolve_indexer_kv_dtype()
assert dt is torch.float8_e4m3fn and srcv == "fp8", \
    "fp8 resolve {} {} != float8_e4m3fn/fp8".format(dt, srcv)
os.environ.pop("VLLM_QSA_INDEXER_KV_DTYPE", None)
print("P74S_IDXDTYPE_OK the r372 resolver still resolves (unset ->"
      " bfloat16/auto; fp8 -> float8_e4m3fn)")
print("P74S_IMAGE_ASSERTS_OK")
