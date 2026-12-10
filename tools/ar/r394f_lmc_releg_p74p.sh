#!/bin/bash
# r394f_lmc_releg_p74p.sh -- the P7.7b LMCache RE-LEG (SEVENTH) on the
# CONVERGED IMAGE p74p (r393 itemsize + r396 per-attention-group +
# r398 mamba pool-view + r400 block-outermost stride + r402
# per-layer seed-sizing + r405 load-path byte-view + r407
# load-side seed-expectation forms): the
# churn-cell gate -- the load must fire AND the workers survive
# it, the served record carrying the ANSWER -- +
# THE MIXED-SOURCE ARM (local + external in one request, the
# upstream-#4247 corruption class probed on the fork kit).
#
# THE RUNG (plan P7.7b; the register chain r388 -> r392 -> r394 ->
# r394b -> r394c -> r394d -> r394e each died ONE site further -- six
# register defects + the load-path pool write + the load-side seed
# expectation -- each fixed in its own increment; this is the
# SEVENTH re-leg, on the image that carries ALL SEVEN fixes;
# banks results/2026-12-08-p77-r392-lmc-releg/ +
# results/2026-12-08-p77-r393-itemsize-fix/ +
# results/2026-12-09-p77-r396-gemma-twohead-fix/ +
# results/2026-12-09-p77-r397-p74k-build/ +
# results/2026-12-09-p77-r394-lmc-releg/ +
# results/2026-12-09-p77-r398-mamba-pool-view/ +
# results/2026-12-09-p77-r399-p74l-build/ +
# results/2026-12-09-p77-r394b-lmc-releg/ +
# results/2026-12-09-p77-r400-block-outermost-stride/ +
# results/2026-12-09-p77-r401-p74m-build/ +
# results/2026-12-09-p77-r394c-lmc-releg/ +
# results/2026-12-09-p77-r402-seed-sizing/ +
# results/2026-12-09-p77-r403-p74n-build/ +
# results/2026-12-09-p77-r404-lmc-audit/ +
# results/2026-12-09-p77-r394d-lmc-releg/ +
# results/2026-12-09-p77-r405-byte-view/ +
# results/2026-12-10-p77-r406-p74o-build/ +
# results/2026-12-10-p77-r394e-lmc-releg/ +
# results/2026-12-10-p77-r407-seed-expect/ +
# results/2026-12-10-p77-r408-p74p-build/):
#   - the r392 leg ran the repaired kit's FIRST RUNTIME EXECUTION on
#     p74j: cell A died honest-RED at the r390 sizing site's first
#     execution (vllm_v1_adapter.py:1925 -- torch.dtype objects carry
#     NO element_size on torch 2.13.0+xpu; the guard tripped on the
#     fp8-KV storage dtype under the champion fp8 main-KV posture, the
#     FIRST lane ever to reach the site), BUT the walk repair was
#     LIVE-PROVEN first: the idx census, the chunk clamp, the hybrid
#     mode, and the merged mamba engine all fired x2 TP ranks, and
#     cell B (LMC-off) ran GREEN end-to-end (pool 323,205, the battery
#     byte-identical, acceptance in the r383 band).
#   - the r392 CENSUS CORRECTION (the re-derived gates): the r392
#     runner pinned 10/30/10 -- the LIVE bytes say 11/31/11. The MTP
#     draft layer rides the classes too: 10 full_attention + the DRAFT
#     attn = 11 attn layers (index-shared per the r383 :2206 law), 30
#     GDN + the PLE short_conv = 31 mamba layers, 10 target idx + the
#     draft's OWN QSA indexer = 11 compressed idx caches. Two of the 18
#     r392 FAILs were substance-GREEN form-stale on exactly these
#     counts; THIS runner re-derives all four census gates from the
#     r392 bank's recorded bytes.
#   - the r393 fix (+12/-4): the dtype itemsize INT attribute
#     (uint8=1, fp8_e4m3fn=1, bfloat16=2 -- probe-proven on the p74j
#     image BEFORE the fix shipped), the fail-loud guard re-pointed to
#     hasattr(itemsize), the :1941 latent twin fixed in the same edit.
#   - the r396 fix (+724/-64): per-ATTENTION-GROUP engines (the gemma
#     two-head-size refusal retired per the owner all-models LMC
#     directive), the attn_block_size factory param (the latent
#     64-vs-1152 qwen4 mapping defect), the r43 view guard, the chunk
#     LCM law, the walk widened to len(kv_cache_groups) > 1. ON QWEN4:
#     ONE attention group -> _attn_extra_groups=[] -> NO extras
#     engines fire -- the extras register line is ABSENT and every load
#     event carries extras=0 (this runner BANKS those facts, never
#     gates them; the gemma leg will see six groups and the lines
#     PRESENT).
#   - the r394 leg (the SECOND re-leg, on p74k) died HONEST RED at
#     the THIRD first-execution register defect -- the mamba
#     whole-pool view on the HMA shared buffer (both TP workers
#     23:23:09Z ~3 min into cell A's boot: RuntimeError shape
#     '[3517, 589981]' is invalid for input of size 2074963968;
#     on qwen4's HMA wheel ALL pool classes share ONE raw buffer,
#     num_blocks PRIME, page_bytes the floor artifact off by 791
#     from the padded page -- the legacy whole-storage [num_blocks,
#     page_bytes] view cannot exist by construction) -- but the
#     census set REPRODUCED live first, x2 TP ranks (11/31/11 + the
#     chunk clamp + both pool scales + the v136b override + the
#     r396 fail-loud set QUIET + the engine banner
#     kv_shape=(11, 2, 1152, 1, 256)), and cell B (LMC-off) ran
#     GREEN end-to-end (pool 323,205 the exact r386/r388/r392
#     record, the battery byte-count-identical, acceptance in the
#     r383 band -- the death LMC-specific). THE LMCINSTALL GATE
#     RE-LOCATED A STALE FORM: the llm-scaler-era r30/r31
#     '[lmcache_connector] _install OK' print is NOT part of the
#     current serve path (the kit binds via the src-override
#     finder BEFORE that legacy print ever fires; the r392 leg
#     recorded the IDENTICAL FAIL with boots reaching the census
#     set) -- THIS runner RE-POINTS that gate to the LMCINIT
#     binding form.
#   - the r398 fix (kit +200/-15, the 50c4f075 content commit): the
#     legacy whole-storage view survives GATED (taken ONLY when
#     num_blocks * page_bytes == storage.nbytes() AND page_bytes ==
#     the walk's padded-page capture -- every proven dense-GDN
#     lane byte-preserved, the gate proven on banked dense live
#     numbers 6035 x 917504 exact); otherwise per-GROUP dense
#     page-REGION views derived from the tensors THEMSELVES, never
#     from config counts (the group head tensor's storage_offset x
#     element_size -> region start; the second layer's offset
#     delta -> _g_psb cross-checked against the walk capture -- a
#     layout drift REFUSES at boot never corrupts at first store;
#     bounds-checked; the view [pages x layers, psb_padded] uint8,
#     one per group). THE SEED-PATH LAW (why region views are
#     safe): both live mamba store/load paths ride the v136
#     boundary SEEDS and never touch the pool pages -- the
#     seedless single-view to_gpu/from_gpu now REFUSE LOUDLY on
#     multi-view pools. THE CONNECTOR DEDUP TRAP: the dedup key
#     is now the tuple (data_ptr, storage_offset, shape) -- bare
#     data_ptr() would collapse the FOUR distinct per-group views
#     of the one shared buffer down to the first.
#   - the r394b leg (the THIRD re-leg, on p74l) died HONEST RED at
#     the FOURTH first-execution register defect -- the r398
#     guard's page-stride assert (both TP workers 01:25:19Z ~3 min
#     into cell A's boot: "arc r398: mamba layer page stride 6893568
#     B is neither L*psb (10*589824) nor psb on group head
#     language_model.model.layers.0.linear_attn", x3 in the log) --
#     the fail-loud design doing its work (refusing at boot, never
#     corrupting at first store) -- but the boot was DEEPER than
#     any prior qwen4 LMC boot and the census set REPRODUCED live
#     first, x2 TP ranks (11/31/11 + the chunk clamp + both pool
#     scales + the v136b override + the r396 fail-loud set QUIET +
#     the re-pointed LMCINIT binding gate GREEN), and cell B
#     (LMC-off) ran GREEN end-to-end (pool 323,205 the FOUR-
#     generation record, the battery byte-count-identical,
#     acceptance in the r383 band).
#   - the r400 fix (kit +50 net lines, the 9f644424 content commit;
#     5180 -> 5230 lines): THREE accepted page-row stride forms --
#     the POOL PITCH (_pool_bpb = storage.nbytes() // _npages on
#     exact division; _stride0_b == _pool_bpb -> the byte-true
#     per-group view a STRIDED window torch.as_strided(_raw_u8,
#     (_npages, L, _g_psb), (_stride0_b, _g_psb, 1), _off0_b) with
#     a span bounds assert), L*psb (dense B-major, byte-unchanged),
#     psb (layer-outer, byte-unchanged) -- anything else refuses
#     loudly, every new assert text named r400; the exact/legacy
#     whole-storage branch gates FIRST and is untouched; the walk
#     census log untouched. THE BLOCK-OUTERMOST STRIDE LAW (the
#     r400 layout probe, CPU-only in the p74l image, reproducing
#     the live geometry TO THE BYTE via the wheel's own
#     get_kv_cache_groups): the live layout is BLNHC,
#     interleaved_block_stride = bytes_per_block = the WIDEST
#     group's per-block sum (6,893,568 B), groups alias from byte
#     0 of each block pitch, runtime safety = EXCLUSIVE BLOCK-ID
#     OWNERSHIP across groups (one shared free list; num_blocks=301,
#     buffer 2,074,963,968 B). THE DEDUP CONSEQUENCE CORRECT BY
#     CONSTRUCTION: the three GDN groups produce byte-identical
#     strided views -- the tuple dedup key (data_ptr,
#     storage_offset, shape) collapses them to ONE; the PLE group
#     (301,1,589824) stays distinct -> 2 pool_views -> the
#     seedless single-view refuse stays armed. THE SEMANTIC DRY-RUN
#     GREEN in the image (allocates the REAL 2,074,963,968-byte
#     pool on CPU and runs the fix's exact code path:
#     ALIAS_OK/IDX_ISOLATION_OK/NONCONTIG_OK/DEDUP_OK/PLE_OK/
#     DENSE_FORM_OK, R400_DRYRUN_ALL_GREEN).
#   - the r394c leg (the FOURTH re-leg, on p74m) ran THE FIRST
#     FULLY-BOOTED qwen4 LMC CELL EVER (health-200 06:29Z, any
#     image any leg): the r400 strided pool-view PASSED live x2
#     TP ranks at the exact r394b death site, the census 11/31/11
#     x2 with the idx register site run for the FIRST time,
#     acceptance IN the r383 band under LMC, the battery + warm
#     rehit byte-identical, cell B GREEN end-to-end (pool 323,205
#     the five-generation record, delta -6,317 exactly the r388
#     record) -- BUT the kit's own consistency guard refused ALL
#     232 mamba stores (ZERO corruption, the lockstep handler
#     skipped the matching attn stores, serving at full
#     correctness on the native path) -> the mamba CPU tier
#     EMPTY -> the load never fired (the eviction margin MET:
#     cum 402,566 > pool 316,888) -> an HONEST RED at the FIFTH
#     register defect: the obj row 15,432 B/token vs the
#     per-LAYER true page sum 17,399,808 B/chunk = 15,104
#     B/token (the spec walk cannot see the PLE's true page --
#     GDN + PLE publish the IDENTICAL padded page 589,824 via
#     max->pad->inject). THE CHURNIDENT FINDING: pass 2 diverged
#     from pass 1 WITH loads=0 -> a NATIVE temp-0 recompute ->
#     native-under-churn nondeterminism on the 8K probe class
#     (the r384 determinism law held for the SHORT battery only)
#     -- TWICE-CONFIRMED upstream by the r404 audit (the canon
#     Caveat "not bit-exact ... score-level comparison" + the
#     upstream XPU CI lane #7186 "full and cached prefill can
#     choose different greedy tokens. RR_COMPARE_COMPLETIONS:
#     0", Dec 8).
#   - the r402 fix (kit +115/-24, the 9e0cbbe1 content commit,
#     PR #385; 5230 -> 5321 lines / 255,284 B): (1) the register-
#     time per-layer measurement -- EVERY mamba layer's first-block
#     true bytes measured at register time (the register-time twin
#     of _lmc_snap_boundary's own page collection -- object and
#     seed share sizing terms BY CONSTRUCTION), summed into
#     _seed_sum with the census logged ("arc r402 seed sizing:
#     31 mamba layers, per-chunk true page sum 17399808 B ... obj
#     row 15432 -> 15104"); (2) get_shape ceil(sum/tpp) when
#     measured, the byte-identical legacy fallback until then;
#     (3) the metadata.kv_shape re-point on the row drift OR the
#     v136b dtype drift alone; (4) the full-chunk drift canary in
#     batched_from_gpu. Dense lanes byte-preserved (the r383 fp8
#     row 24,906 both forms; the r31 ceil law 897); the per-chunk
#     over-allocation 377,856 -> 0.
#   - the r394d leg (the FIFTH re-leg, on p74n) ran ALL FIVE register
#     fixes LIVE-PASSED: the r402 census x2 TP ranks ("arc r402 seed
#     sizing: 31 mamba layers, per-chunk true page sum 17399808 B",
#     obj row 15,432 -> 15,104 B/token, ZERO seed-size mismatches),
#     THE MAMBA TIER STORED FOR THE FIRST TIME (32 store events
#     through the lag-path capture + the mamba -> idx -> attn flush
#     replay -- the 232-refusal era closed), pool 316,888 the
#     six-generation record, acceptance IN the r383 band mean 2.61,
#     the widened 512-cap probe COMPLETED with the KNOWN ANSWER 1400
#     present (the r394c record was CUT mid-reasoning at the 64 cap
#     before the answer -- the instrument defect fixed), cell B GREEN
#     end-to-end (323,205 the r386 record EXACTLY, acceptance
#     identical to cell A -- the A/B axis LMC ONLY) -- THEN THE SIXTH
#     DEFECT: the first AUTHORIZED external lookup of any lane ran
#     the LOAD path's first runtime execution and both TP workers
#     died at the kit's to_gpu pool write (vllm_v1_adapter.py:1457):
#     NotImplementedError "index_copy_xpu" not implemented for
#     'Float8_e4m3fn' -- the fp8-TYPED idx pool under the r372
#     champion idx posture; the main-attn tier is uint8-typed
#     (kv_dtype torch.uint8) and the mamba tier rides the seed path,
#     so ONLY the idx tier died; the store side gathers OUT of the
#     pool (index_select reads work on any dtype), only the load-side
#     write hit the missing torch-XPU kernel -- a defect that could
#     not surface earlier because the five-defect register chain and
#     the empty-tier era stood in front of it. The four FAILs every
#     one the death cascade (loads=0 at the first authorized load;
#     the empty 500 body; the dead-engine MIX NA; TRACEBACK 6 -- zero
#     unexpected classes).
#   - the r405 fix (kit +19/-5, the 6281109a content commit, PR
#     #388; 5,321 -> 5,335 lines): ONE site -- the idx-tier to_gpu
#     pool write routes through the uint8 BYTE VIEW for every dtype:
#     row_bytes == width_elems x itemsize, so the pool's byte view is
#     shape-identical to the byte rows and the copy moves the same
#     bytes; fp8 (itemsize 1, the r393 law) + bfloat16 (itemsize 2,
#     the unset-lane idx posture) + every MX lane inherit the same
#     route -- DTYPE-GENERAL by construction (the owner
#     all-MX-and-fp8 directive: the LMC-green set spans ALL quant
#     lanes). Probe-proven XPU-live on the p74n image BEFORE shipping
#     (the banked death reproduced on-command + the uint8 kernel
#     proven + the fp8/bf16 view routes + the exact kit shape path
#     row-for-row + the itemsize law).
#   - the r394e leg (the SIXTH re-leg, on p74o) ran THE LOAD FIRED
#     -- the first ACTUAL LMC retrieval ever recorded on any lane
#     (the churn-load gate x2 TP ranks, attn=12672 idx=12672
#     extras=0, 13:49:47Z: the full register -> store x32 -> the
#     joint prefix lookup -> the retrieve -> the r405 byte-view
#     idx-pool write path END-TO-END for the first time, the r394d
#     index_copy_xpu death class CLOSED) + the mamba tier stored
#     for the second consecutive leg + LOADEQ idx == attn on every
#     fired load + cell A the fastest boot of the chain on the
#     champion posture verbatim + cell B the LMC-off control GREEN
#     end-to-end (pool 323,205 the SEVEN-generation record) + the
#     A/B battery BYTE-IDENTICAL -- THEN THE SEVENTH DEFECT, one
#     second after the load events fired: both TP workers died at
#     the kit's vllm_v1_adapter.py:3614, RuntimeError "Mamba seed
#     size 17399808 != expected 17776640" x2 TP ranks (the r394c
#     sizing class ONE SITE DEEPER on the RETRIEVE path: the store
#     side seeds by the r402 register-measured per-layer TRUE page
#     sum 30 GDN x 573,440 + the PLE singleton 196,608 = 17,399,808
#     B/chunk while the load-side expected-seed derivation still
#     used the LEGACY uniform product psb x L = 17,776,640; the PLE
#     page delta 376,832 B made every loaded seed look undersized
#     and the r31 fail-loud guard killed both workers -- a defect
#     that could not surface before the six earlier fixes and the
#     byte-view write stood in front of it). The verdict HONEST RED
#     GATE_FAIL=3, every FAIL the one death cascade.
#   - the r407 fix (kit +25/-1, the c95a9744 content commit, PR
#     #390; 5,335 -> 5,359 lines / 257,713 B): ONE site -- the
#     load-side _seed_bytes_expected now reads the SAME register-
#     time sum the store side parked on the connector (the
#     defensive nested getattr on gpu_connector.seed_page_bytes_sum
#     with a 0 default -- a missing connector never raises) with
#     the legacy product the exact fallback (the r402 exception
#     path: the measurement never ran -> the exact legacy
#     semantics) + byte-identity on every uniform pool (the sum
#     EQUALS the product there -- every dense-GDN lane) -- and the
#     r31 guard pair UNTOUCHED (undersized still raises, oversized
#     still takes the ceil-pad slice; only the SIZING TERM moved).
#     Probe-proven against the REAL committed kit bytes, 19 gates
#     0 FAIL (the raise reproduced on-command + the fixed
#     expectation + the guard pair + the three fallback forms +
#     UNIFORM byte-identity + the CONSUMER gate -- no short slice,
#     no over-read).
#   - THIS leg rides the CONVERGED image p74p (the improvement-
#     convergence law: never re-leg on an older image): vllm-arc:
#     v0.30.0-b70-p74p = p74o + the 1-file lmcint kit overlay of
#     the c95a9744 content commit (PR #390; built_by=r408; the
#     installed kit md5 7454b639 -- the r408 build proved the
#     169+16 needle set + all SIXTEEN in-image assert markers on
#     the image's own installed bytes, GREEN ON THE FIRST ATTEMPT
#     [the fifth consecutive] via the local dry-run law; a re-leg
#     on p74o dies at the load-side seed guard one second after
#     the first load event fires -- the banked traceback the
#     proof). THE DECISIVE LEG: every r394e gate stays + THE NEW
#     SEED-GUARD PASS-BY-ABSENCE (zero "Mamba seed size" raise
#     lines, read post-churn with the load events); THE LOAD FIRES
#     and this time the workers SURVIVE it -- the pass-2 record
#     CARRIES the KNOWN ANSWER 1400 (the score-level identity
#     contract), the leg the whole register chain has been walking
#     toward. The serve vehicle UNCHANGED: the rig's r386 build
#     c02fa7a2, VERIFIED IN PLACE, never re-shipped.
#   - THE r392 RUNNER's LATENT CHURN DEFECT (located at authoring time,
#     never live-exercised -- cell A died before the churn cell): the
#     corpus builder writes churn_%02d.json but the churn loop read
#     %02d.json -- every iteration would have spun on a MISSING file
#     with pt=0, cum=0, and the churn gate failed VACUOUSLY with
#     honest-looking markers. Fixed here: the loop reads churn_$(printf
#     '%02d' $i).json. THE STORES1 TAIL DEFECT fixed here too (the
#     r392 :1348 unbound-variable death when cell A dies before the
#     churn cell -- ${STORES1:-NA}).
#
# THE CHURN-CELL GATE (the r388b-design NON-VACUOUS LMC-only gate; the
# end-to-end telemetry law -- the load path finally measured):
#   PASS 1  a long probe (~8k tokens, deterministic corpus,
#           max_tokens 512 -- WIDENED from the r394c 64: the banked
#           r394c pass-1 record was CUT mid-reasoning BEFORE the
#           answer, so the old byte gate compared truncated
#           reasoning; both records must now COMPLETE) through the
#           NATIVE path -- fresh prompt, no cache anywhere; on
#           completion the lag-path store captures + flushes ->
#           "Stored N out of total N tokens." events fire (the probe's
#           prefix chunks land in the 16 GiB CPU store).
#   CHURN   unique prompts (~8k tokens each) until the accumulated
#           prompt tokens exceed pool*5/4 (the LMC-on pool record
#           316,888; the native GPU prefix cache is LRU -- every cached
#           block from BEFORE the churn evicts once the churn exceeds
#           the pool; the CPU store survives: ~6 GB << 16 GiB, the
#           probe's chunks stay banked).
#   PASS 2  the SAME probe again: native local hit 0 (evicted), the LMC
#           external lookup full (>= the 1024-token MIN_RETRIEVE
#           floor) -> THE LOAD FIRES: the kit's load-event line (the
#           r394e leg fired the FIRST retrieval ever recorded on any
#           lane; THIS leg proves the workers SURVIVE the load and
#           the served record carries the ANSWER) (and the
#           mamba-tier proof BY CONSTRUCTION: the joint prefix lookup
#           clamps to the shallowest tier, so a fired load MEANS the
#           mamba tier stored AND served -- the r394c empty-tier era
#           closed). THE IDENTITY CONTRACT IS SCORE-LEVEL (the r404
#           audit law F.1, twice-confirmed upstream: "Generation is
#           not bit-exact between a cached and a fresh run: GDN
#           backends do not support vLLM's batch-invariant mode.
#           Validate with a score-level comparison, not a token-level
#           diff"): BOTH records must carry the probe's KNOWN ANSWER
#           (the manifest count 1400 -- the banked pass-2 record
#           proves the ground truth) + the nan-logprob canary + no
#           salad run to the 512 cap. The BYTE comparison is BANKED,
#           never gated (the r394c CHURNIDENT record: native-under-
#           churn diverges on this 8K probe class with loads=0).
#   THE VACUITY CONTROL (two-sided): ZERO load events through the
#           whole native phase -- battery + warm-rehit + the entire
#           churn (fresh or native-hit requests never fire the
#           instrument); the instrument reads 0, then fires exactly
#           when the external path serves. A cross-restart variant is
#           OUT of scope (local_cpu-only store dies with the process
#           -- a future lane).
#
# THE MIXED-SOURCE ARM (NEW in r394; the upstream-#4247 corruption
# class probed on the fork kit -- upstream's own matrix: 0-local +
# 46k-external STABLE, 36,864-local + 9,216-external CORRUPTED on GDN
# hybrids; MTP multi-step retrieve the sharpest probe [no-MTP
# bit-identical, MTP corrupts deterministically] and this lane IS
# MTP-enabled; completion_tokens == max_tokens the salad
# discriminator):
#   MIX-CHURN  a SECOND churn batch (fresh seeds, pool*5/4 more
#           tokens) evicts everything GPU-resident INCLUDING the
#           probe's pass-2-loaded blocks. The probe's CPU-store
#           chunks survive: pass 2's full-prefix lookup pins + hits
#           them and the v0.5.6 LRUCachePolicy.update_on_hit ->
#           OrderedDict.move_to_end chain (local_cpu_backend
#           contains(pin=True) -> keys_in_request -> the lookup's
#           finally: touch_cache(); the async client passes pin=True
#           too -- proven from the upstream clone) makes the probe's
#           chunks the NEWEST in every CPU backend, so the MIX-churn's
#           own stores evict the OLDER churn-1 entries, never the
#           probe. If this derivation breaks, MIX1's load reads 0 =
#           an honest recorded RED naming the CPU-LRU class.
#   MIX1    the probe's FIRST ~600 GENERATOR WORDS (a strict token
#           prefix of the probe -- words(1, 600) is a prefix of
#           words(1, 1400), both deterministic): fresh native blocks
#           none, external = the chunk-aligned prefix (~2304 tokens,
#           the mamba boundary clamp may lower it) -> THE LOAD FIRES
#           (>= 1 event) and MIX1's blocks become GPU-resident =
#           the SHALLOW LOCAL LAYER.
#   MIX2    the FULL probe again: local hit = MIX1's block-aligned
#           resident span (the native prefix cache -- the same
#           N2/N4-class mechanism the warm-rehit probe proves),
#           external = the DEEPER TAIL from the LMC store. THE MIXED
#           ASSEMBLY rides the kit's own token_mask mechanism
#           (masked_token_count = vllm_cached // chunk * chunk;
#           retrieve over [0, joint) with the local prefix masked
#           False -- upstream 0.5.6-native, never exercised on the
#           fork: every prior external was from=0).
#   GATES   MIX1 load >= 1 AND MIX2 load >= 1; every fired line
#           carries idx == attn AND extras=0; THE ARITHMETIC TRIPLE:
#           PASS2_ATTN - MIX2_ATTN ~= MIX1's chunk-aligned span
#           (tolerance one chunk 1152 -- the mask-depth law); and
#           THE SALAD DISCRIMINATOR, SCORE-LEVEL (the same r404
#           law): MIX2's record must carry the KNOWN ANSWER (1400)
#           + the nan canary + completion_tokens < the 512 cap
#           (a run to max_tokens = upstream's own corruption
#           signature); the byte + length comparisons vs CHURN1
#           are BANKED, never gated. MIX1's own completion is a
#           RECORD, never compared (the truncation carries no
#           question).
#
# THE CAPTURE POINTS (named BEFORE the leg):
#   1. THE WALK CENSUS: "LMCache compressed idx layers: 11 (third cache
#      class; block=... head=... tokens_per_state=... dtype=...)" -- the
#      MLAAttentionSpec third class classified (the r392-recorded LIVE
#      form: 10 target idx + the draft's OWN QSA indexer = 11).
#   2. THE REGISTER CENSUS: "Hybrid register_kv_caches: 11 attn tensors
#      (engine expects 11 layers)" + "QSA idx register: 11 tensors
#      (blocks=..., states_per_block=..., width=..., row_bytes=...)"
#      -- the index-share law live (ONE block-id space; the 11th tensor
#      = the draft attn riding index-share; the register never fired in
#      r392 -- the itemsize death came first -- so 11/11 is derived
#      from the census correction + the kit source, the honest-risks
#      frame).
#   3. THE IDX ENGINE SURFACE: "QSA idx engine CPU pool scaled 16 GB ->
#      N GB (ratio=...)" + the qsa_idx engine ids + "Mamba engine CPU
#      pool scaled" (the merged mamba engine) + "LMCache hybrid mode:
#      attn layers=11 mamba layers=31" (the r392-recorded LIVE form, NOT
#      the r388 dense fallback).
#   4. THE DENSE-FALLBACK BANNER GONE: the r388 signature
#      "kv_shape=(41, 2, 1024, 1, 256)" ABSENT (pass-by-absence -- the
#      r388 death mode's own metadata line).
#   5. THE FAIL-LOUD SET ALL SILENT (pass-by-absence): the p628
#      uniform-row gate (BOTH forms -- the r396 per-group raise AND
#      the historical whole-pool text), the mamba differing-page-
#      geometry raise, the idx differing-geometry raise, the r390
#      vacuity guard, the idx retrieve mismatch, AND THE r396 SET:
#      the chunk LCM raise ("arc r396: lmcache chunk_size"), the r43
#      view guard ("arc r396: attn pool view permute is not
#      contiguous"), the extras missing-tensors raise, the extras
#      vacuity raise ("arc r396: extra attention engines built but
#      not all registered").
#   5b. THE r400 POOL-VIEW WINDOW (the site the r394b leg died at):
#      the per-group regions record "Mamba pool (arc r398
#      per-group regions): storage ..." PRESENT (>= 1 -- the
#      STRIDED per-group path taken on the HMA shared pool; the
#      line carries the 2-view shapes record) + the legacy
#      exact-branch line "Mamba pool: storage " ABSENT (the exact
#      gate can never match this pool: num_blocks 301 PRIME,
#      page_bytes the 589981 floor != the 589824 padded page) + the
#      r398 raise set ("arc r398: " -- 8 forms incl. BOTH seedless
#      refuses) + the r400 raise set ("arc r400: " -- 3 forms)
#      ALL SILENT + the r394b death text "is neither L*psb ("
#      ABSENT (the stale-kit LOG discriminator: the p74l-era kit
#      dies with exactly that text).
#   6. THE STORE FIRES (churn pass 1): "Stored N out of total N
#      tokens." events.
#   7. THE LOAD-EVENT INSTRUMENT: 0 pre-pass-2, >= 1 post-pass-2, and
#      every fired line carries idx == attn AND extras=0 (the lockstep
#      invariant's observable + the qwen4 single-attn-group record;
#      the r396-extended form "req=%s attn=%d idx=%d extras=%d
#      tokens").
#   8. THE LMC-SERVED SCORE-IDENTITY: both records carry the KNOWN
#      ANSWER 1400 + the nan canary + no salad run (byte banked).
#   8b. THE MIXED-SOURCE ARM: MIX1 + MIX2 loads fire; the arithmetic
#      triple (PASS2_ATTN - MIX2_ATTN ~= MIX1's chunk-aligned span);
#      MIX2's generation BYTE-IDENTICAL to the native record (the
#      #4247 corruption class probed); the qwen4 extras facts BANKED
#      (zero "LMCache extra attn register" lines expected, extras=0
#      on every load event).
#   9. THE POOL DELTA: cell A (LMC on) vs cell B (LMC off, the same
#      posture) -- the LMC memory cost (the r388 record -6,317); pool
#      floor >= 250,000 both cells.
#  10. THE ACCEPTANCE WINDOWS IN THE r383 BAND both cells (the r384
#      determinism law: in-band acceptance = the correctness proof; a
#      collapse = the wrong-logits family = RED).
#  11. HYGIENE + THE PROCESS-ENVIRON CENSUS: the 10-var LMCACHE_*
#      chain in the serve process environ (cell A) + ZERO LMCACHE_*
#      (cell B -- the knob-off proof) + zero oom/kernel-fault/
#      traceback both cells + the champion axes holding under LMC
#      (the r386 set verbatim).
#  PLUS the cross-cell battery byte-identity (LMC changes nothing) and
#  the warm-rehit byte-identity (the native cache-hit path).
#
# THE REPAIRED INSTRUMENTS (the r388 honest-record defects, fixed here):
#   - KVTC: the r388 dict-form grep ("'kv_connector': '...") can never
#     match the args echo's OBJECT form -- the repaired gate greps
#     "KVTransferConfig(kv_connector='LMCacheConnectorV1'" (the byte
#     form proven in the r388 bank serve.log).
#   - KVTIB: the r388 test line was missing its closing "]" -- '['
#     errored exit 2 and the || branch fired as a FALSE FAIL; the
#     repaired line is a complete test.
#
# Gates (GATE_FAIL is a count; R394F_LMC_VERDICT GREEN = zero):
#   R394F_MANIFEST_OK     the p74p manifest quintet (fork_sha
#                         c95a9744 / built_by=r408 / p74o parent
#                         6281109a / p74n grandparent 9e0cbbe1 /
#                         p74m great-grandparent 9f644424) + the
#                         installed
#                         FORM pins (the r383 trio + THE W13B ARM SET)
#                         + THE LMC KIT SET (the converged adapter md5
#                         7454b639 +
#                         the unchanged HMA connector -- the stale-
#                         image refusal)
#   R394F_SERVESCRIPT_OK  the rig's r386 build (c02fa7a2) + the
#                         passthrough FORM byte-checked + the r383
#                         backup on disk
#   R394F_NLAYERS/MTPCFG/FACOUNT/PLESTORE_OK   the staged-checkpoint
#                         preflight
#   R394F_A_*             cell A: the r386 graph-cell gate set + the
#                         LMC engine surface + the register census
#                         (11/11) + THE IDX CENSUS SET (1-5, the
#                         re-derived 11/31/11 forms) + THE r400
#                         POOL-VIEW WINDOW (5b: the per-group regions
#                         record PRESENT + the legacy exact-branch
#                         line ABSENT + the r398/r400 raise sets
#                         silent + the r394b death text absent) + THE
#                         r396 PASS-BY-ABSENCE SET + the REPAIRED
#                         KVTC + the champion axes + the environ
#                         census + pool + the battery + the warm-rehit
#                         + the acceptance band + THE CHURN-CELL
#                         GATES (6-8) + THE r407 SEED-GUARD
#                         PASS-BY-ABSENCE + THE MIXED-SOURCE ARM (8b)
#   R394F_B_*             cell B (LMC-off control): the r386 records
#                         reproduced + the LMC-absence proofs (no
#                         Registering, no hybrid-mode, no store
#                         worker, no idx census lines, no load events,
#                         no LMCacheConnectorV1 [the REPAIRED KVTIB],
#                         no LMCACHE_* environ lines)
#   R394F_ABTHEO_OK       the A/B record (pool delta + the acceptance
#                         pair + the cross-cell identity)
#   R394F_RAM_OK/KHEALTH  zero oom/kill + zero kernel-fault dmesg
#   R394F_W14_RESTORE_OK  the trap restore reached HEALTH_OK/GEN_OK or
#                         ALREADY_HEALTHY
# Banked evidence (no gate): the LMC window bytes (every register/
# census/store/override line), the load-event lines, the churn corpus
# arithmetic + the hit-rate lines, the capture windows, the memory
# lines, the throughput lines, the process-environ captures, the full
# serve logs docker-cp'd to the bank dir, THE QWEN4 EXTRAS FACTS
# (zero "LMCache extra attn register" lines + extras=0 on every load
# event -- the single-attn-group record; the gemma leg will flip
# both), MIX1's full completion record.
#
# THE HONEST-RISKS NOTE (the r388 protocol): if cell A dies at boot
# again, the capture points locate the class -- a death INSIDE the
# register window with the walk census ABSENT = the stale-image class
# (the manifest/kit-md5 preflight should have caught it); a death with
# the walk census PRESENT and the register census ABSENT = a NEW
# register-path defect class (the vacuity guard / the index-share
# raise are fail-loud and their lines name themselves); a death AT
# the pool view with an "arc r398: "/"arc r400: " raise = the
# stride-law class (the r400 dry-run's forms name the exact form; the
# r394b death was exactly this class carrying the pre-r400 two-form
# text "is neither L*psb ("); a death ONE SECOND
#     AFTER the load events with a "Mamba seed size" raise = the
#     r394e seed-guard class (the kit-md5 preflight names a stale
#     kit; a fired raise on the pinned r407 bytes = a NEW sizing
#     drift -- read the window). If the load
# never fires in pass 2: either the eviction arithmetic fell short
# (honest record: cum vs pool, raise the churn target) or the external
# path broke (the r388b preemption law re-read from the banked bytes).
# IN THE MIXED ARM: a MIX1 load of 0 = the probe's CPU-store chunks
# evicted under the mix-churn's pressure (the CPU-LRU class -- the
# refresh derivation's assumption broke; the honest record, the mamba
# pool ratio knob is the known lever); a MIX2 load of 0 with MIX1 > 0
# = the local layer swallowed the external (the mask-depth law's
# boundary -- record the arithmetic); a MIX2 DIVERGENCE from the native
# record = THE #4247 CORRUPTION CLASS ON THE FORK KIT (the sharpest
# possible RED: read MIX2's completion + the load-event numbers).
# Every failure is an honest recorded RED, never a gate fudge.
#
# W14 discipline: docker stop radiance-test before the leg (it owns
# host port 8000); the EXIT trap restores W14 via the CLEAN recipe
# (r262_w14_restore.sh). Foreign containers (radiance-test,
# vxk-arc3-builder, litellm-proxy) are never killed.
#
# Launch (ship + launch in SEPARATE ssh calls, md5-verified;
# pre-mkdir the log dir BEFORE the launch):
#   local:  scp tools/ar/r394f_lmc_releg_p74p.sh <rig>:/root/build/
#           (the ship + the launch NEVER one ssh call -- the
#            ssh-ship-race law; md5 verify both sides)
#   ssh rig: md5sum /root/build/r394f_lmc_releg_p74p.sh   # == the
#             local md5; and /root/build/serve_arc_b70.sh == c02fa7a2
#   ssh rig: mkdir -p /root/build/p77_r394f_lmc_releg
#   ssh rig: nohup setsid bash /root/build/r394f_lmc_releg_p74p.sh \
#     > /root/build/p77_r394f_lmc_releg/leg.log 2>&1 &
set -uo pipefail
R=/root/build
IMG=vllm-arc:v0.30.0-b70-p74p
CNAME=arc-p74p
MODELM=/models/qwen4-35b-a3b-fp8
SERVED=qwen4-35b-a3b-fp8
PLE=/pleoffload_q4a3b
CACHE_GB=15
D=$R/p77_r394f_lmc_releg
GATE_FAIL=0
SERVE_MD5=c02fa7a2ea0b999eb6c74b3316e53ecc   # the rig's r386 build
                      # (the r372 repo form + the r383 rig-side delta +
                      # the default-identical IEXP_W13B passthrough) --
                      # VERIFIED IN PLACE, never re-shipped
SERVE_BAK_MD5=3039353f870d7912c489d1ee00357833  # the r383 backup
PASS_FORM='${IEXP_W13B:+export IEXP_W13B=${IEXP_W13B};}'
PIN=c95a9744eddb61184c7d3530bd8e1e24491ee8a5      # p74p (the r408 build)
PARENT=6281109abd73a764179be7429bb4136c20d39298   # p74o
GRAND=9e0cbbe10dbe9c635cfd5b861c141529a06671e8   # p74n
GREAT=9f64442479d0bea3efdcfd8b4abb4f010683e9fd   # p74m
KIT_MD5=7454b6392fc3825c4317a7a6e44d6d2b         # the CONVERGED kit adapter (r393+r396+r398+r400+r402+r405+r407)
HMA_MD5=8348b5bbf3d1ea1d318594d2e7740ccf          # the unchanged HMA connector
INT6_BYTES=15360344064
SCALES_BYTES=1280028672
CHURN_CORPUS_N=110     # unique churn prompts (~8k tokens each)
CHURN_TARGET=400000     # raised to pool*5/4 once the cell-A pool is read
MIXMIXW=600            # MIX1's word count -- a strict prefix of the probe's
                       # 1400 (the deterministic generator makes words(1,600)
                       # a prefix of words(1,1400))
mkdir -p "$D"

# ---- the r301 canonical forms (kernel health, W14 restore, boot wait,
# the text battery) -- the r388 runner's own bytes ----
kmark() { cut -d' ' -f1 /proc/uptime | cut -d. -f1; }
khealth() {
  local T0=$2 N=""
  dmesg 2>/dev/null | awk -v t0="$T0" \
    '{ s = $1; gsub(/[][]/, "", s); if ((s + 0) >= (t0 + 0)) print }' \
    | grep -E 'Engine reset|exec queue reset|devcoredump|GPU HANG|[Dd]evice lost' \
    > "$1/kernel_faults.txt" || true
  N=$(wc -l < "$1/kernel_faults.txt")
  echo "kernel_fault_lines=$N" >> "$1/markers.txt" 2>/dev/null || true
  echo "KHEALTH: $3 kernel_fault_lines=$N (label $3)"
  [ "$N" = "0" ]
}

w14_restore() {
  docker rm -f $CNAME >/dev/null 2>&1
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -q '^arc-'; then
    echo "W14_RESTORE_SKIPPED (arc leg in flight -- its trap owns the restore)"
    return 0
  fi
  mkdir -p $R/logs
  bash $R/r262_w14_restore.sh > "$D/w14_restore.log" 2>&1
  local rc=$?
  grep -hE "^W14_(STALE_BATON_DIRS_REMOVED|SERVE_LAUNCHED|HEALTH_OK|GEN_OK|GEN_FAIL|RESTORE_FAIL|FINAL|ALREADY_HEALTHY)" \
    "$D/w14_restore.log" || true
  echo "W14_RESTORE rc=$rc $(date -u +%Y-%m-%dT%H:%M:%SZ) log=$D/w14_restore.log"
}
trap w14_restore EXIT

gcount() {
  local c
  c=$(docker exec $CNAME grep -c "$1" /root/serve_full.log 2>/dev/null)
  echo "${c:-0}" | head -1
}

boot_wait() {  # $1 = label; 210 polls x 10s = 35 min
  local i=0 ok="" SEEN=0 ABSENT=0
  while [ $i -lt 210 ]; do
    curl -sf -m 4 http://127.0.0.1:8000/health >/dev/null 2>&1 && { ok=1; break; }
    if ! docker inspect $CNAME >/dev/null 2>&1; then
      ABSENT=$((ABSENT+1)); [ "$ABSENT" -gt 5 ] && { echo "[$1] CONTAINER_ABSENT poll=$i"; break; }
    else ABSENT=0; fi
    if docker exec $CNAME pgrep -f EngineCore >/dev/null 2>&1; then SEEN=1; else
      local tb; tb=$(gcount "Traceback (most recent call last)")
      [ "${tb:-0}" -gt 0 ] && { echo "[$1] TRACEBACK poll=$i"; break; }
      [ "$SEEN" = "1" ] && [ $i -gt 12 ] && { echo "[$1] ENGINE_DEAD poll=$i"; break; }
    fi
    i=$((i + 1)); sleep 10
  done
  [ "$ok" = "1" ]
}

text_battery() {  # $1 = leg dir $2 = served model -- the r149 3-prompt
  local CD=$1 mdl=$2
  : > "$CD/probe.out"
  for q in "What is the capital of France? Answer with just the city name." \
           "Write a Python function that returns the n-th Fibonacci number using iteration." \
           "Name three chemical elements that are gases at room temperature."; do
    curl -s -m 180 http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
      -d "{\"model\":\"$mdl\",\"prompt\":\"$q\",\"max_tokens\":64,\"temperature\":0,\"logprobs\":1}" \
      | python3 -c 'import json,math,sys
r=json.load(sys.stdin); c=r["choices"][0]; t=c.get("text") or ""
lp=(c.get("logprobs") or {}); vals=[x for x in (lp.get("token_logprobs") or []) if x is not None]
n=sum(1 for v in vals if isinstance(v,float) and math.isnan(v))
print("PROMPT_OK", len(t), repr(t[:160]), "LP_N", len(vals), "LP_NAN", n)
print("PROMPT_FULL", repr(t))' >> "$CD/probe.out" 2>&1
  done
  cat "$CD/probe.out"
  grep -q "PROMPT_OK" "$CD/probe.out" || { echo "TEXT_BATTERY: FAIL (no PROMPT_OK) $CD"; GATE_FAIL=$((GATE_FAIL+1)); return; }
  [ "$(grep -c PROMPT_OK "$CD/probe.out" || true)" = "3" ] || { echo "TEXT_BATTERY: FAIL (missing answers) $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  local LPNAN LPN0
  LPNAN=$(grep -cE "LP_NAN [1-9]" "$CD/probe.out" || true)
  LPN0=$(grep -cE "LP_N 0 " "$CD/probe.out" || true)
  [ "${LPNAN:-0}" = "0" ] || { echo "LP_NAN: FAIL ($LPNAN prompts with nan logprobs) $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  [ "${LPN0:-0}" = "0" ] || { echo "LP_NAN: FAIL ($LPN0 prompts returned no logprobs) $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  grep -q "Paris" "$CD/probe.out" || { echo "P1_PARIS: FAIL $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  grep -q "Traceback" "$CD/probe.out" && { echo "TEXT_BATTERY: FAIL (traceback) $CD"; GATE_FAIL=$((GATE_FAIL+1)); }
  sha256sum "$CD/probe.out" > "$CD/probe.sha256"
}

# THE WARM RE-HIT PROBE (the native cache-hit integrity law): the
# SECOND identical Paris request through the resident native prefix
# cache must return the BYTE-IDENTICAL text (temp-0).
warm_rehit_probe() {  # $1 = leg dir $2 = served model
  local CD=$1 mdl=$2 P1 P2
  curl -s -m 180 http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"$mdl\",\"prompt\":\"What is the capital of France? Answer with just the city name.\",\"max_tokens\":64,\"temperature\":0,\"logprobs\":1}" \
    | python3 -c 'import json,math,sys
r=json.load(sys.stdin); c=r["choices"][0]; t=c.get("text") or ""
lp=(c.get("logprobs") or {}); vals=[x for x in (lp.get("token_logprobs") or []) if x is not None]
n=sum(1 for v in vals if isinstance(v,float) and math.isnan(v))
print("WARM_OK", len(t), "LP_N", len(vals), "LP_NAN", n)
print("WARM_FULL", repr(t))' > "$CD/probe_warm.out" 2>&1
  cat "$CD/probe_warm.out"
  grep -q "WARM_OK" "$CD/probe_warm.out" \
    || { echo "R394F_A_WARMREQ: FAIL (the warm re-send returned nothing -- read $CD/probe_warm.out)"; GATE_FAIL=$((GATE_FAIL+1)); return; }
  # the hit-line census from the serve log (bank, never gate -- the
  # observable-level question is the run's own discovery)
  : > "$CD/lmc_hit_lines.txt"
  docker exec $CNAME grep -n "Retrieved .* tokens" /root/serve_full.log | tail -6 >> "$CD/lmc_hit_lines.txt" 2>/dev/null || true
  docker exec $CNAME grep -n "LMCache hit tokens" /root/serve_full.log | tail -6 >> "$CD/lmc_hit_lines.txt" 2>/dev/null || true
  docker exec $CNAME grep -n "LMC joint lookup" /root/serve_full.log | tail -6 >> "$CD/lmc_hit_lines.txt" 2>/dev/null || true
  docker exec $CNAME grep -n "Prefix cache hit rate" /root/serve_full.log | tail -8 >> "$CD/lmc_hit_lines.txt" 2>/dev/null || true
  docker exec $CNAME grep -n "Stored .* tokens" /root/serve_full.log | tail -4 >> "$CD/lmc_hit_lines.txt" 2>/dev/null || true
  cat "$CD/lmc_hit_lines.txt"
  # THE BYTE-IDENTITY GATE: Paris#1 (the battery) vs the warm re-send
  P1=$(grep -m1 "^PROMPT_FULL" "$CD/probe_cellA.out" 2>/dev/null || true)
  P2=$(grep -m1 "^WARM_FULL" "$CD/probe_warm.out" 2>/dev/null || true)
  if [ -n "$P1" ] && [ "$P1" = "PROMPT_FULL${P2#WARM_FULL}" ]; then
    echo "R394F_A_WARMREHIT_OK (the warm re-send BYTE-IDENTICAL to the cold Paris generation -- the native cache-hit path changes NOTHING; the N2/N4-class integrity law)"
  else
    echo "R394F_A_WARMREHIT: FAIL (the warm re-send diverged from the cold Paris generation: cold='$P1' warm='$P2' -- the cache path CORRUPTED the outputs = RED; read $CD/probe_warm.out)"; GATE_FAIL=$((GATE_FAIL+1))
  fi
}

kv_pool_capture() {  # $1 = serve log $2 = out file
  local L=$1 O=$2
  : > "$O"
  grep -m2 -n "Available KV cache memory" "$L" >> "$O" 2>/dev/null || echo "avail_line_absent" >> "$O"
  grep -m2 -n "XPU KV cache size" "$L" >> "$O" 2>/dev/null || echo "size_line_absent" >> "$O"
  grep -m2 -n "Maximum concurrency" "$L" >> "$O" 2>/dev/null || echo "concurrency_line_absent" >> "$O"
  grep -m2 -n "Setting attention block size" "$L" >> "$O" 2>/dev/null || true
  grep -m2 -n "Padding mamba page size" "$L" >> "$O" 2>/dev/null || true
  cat "$O"
}

kv_tokens() {
  grep -m1 -o "XPU KV cache size: [0-9,]* tokens" "$1" 2>/dev/null \
    | grep -o "[0-9,]*" | tail -1 | tr -d ',' || true
}

accept_traffic() {  # $1 = leg dir $2 = served model $3 = tag -- THE
  # ACCEPTANCE-BATTERY WIDENER (the r394c B_ACCEPT lesson: the
  # control cell read mean 2.27 / pos1 0.80 over drafted=45, a
  # small-sample marginal with byte-identical outputs; 24
  # deterministic UNIQUE prompts drive more decode windows before
  # the band read so the acceptance gates see a real sample. THE
  # FLOORS NEVER CHANGE -- this widens the sample only. Seeds
  # 3000+ are disjoint from the churn 1000+/5000+ corpora and each
  # prompt is ~90 tokens, far under the store floor: no store, no
  # churn pollution.)
  local CD=$1 mdl=$2 tag=$3 i=0
  mkdir -p "$CD/accept_traffic"
  python3 - "$CD/accept_traffic" <<'PYEOF'
import json, sys
d = sys.argv[1]
def words(seed, n):
    base = ["alpha","bravo","charlie","delta","echo","foxtrot","golf","hotel",
            "india","juliet","kilo","lima","mike","november","oscar","papa",
            "quebec","romeo","sierra","tango","uniform","victor","whiskey",
            "xray","yankee","zulu"]
    x = (seed * 7919 + 13) % (2**31)
    out = []
    for i in range(n):
        x = (x * 1103515245 + 12345) % (2**31)
        out.append(base[x % 26] + "-" + str(i) + "-" + str(x % 9973))
    return " ".join(out)
for s in range(24):
    p = ("Briefing " + str(s) + ". " + words(3000 + s, 60)
         + " End of briefing. Summarize the briefing in one sentence.")
    with open(d + "/at_%02d.json" % s, "w", newline="\n") as f:
        json.dump({"prompt": p, "max_tokens": 48, "temperature": 0,
                   "logprobs": 1}, f)
PYEOF
  : > "$CD/accept_traffic_$tag.out"
  for i in $(seq 0 23); do
    curl -s -m 120 http://127.0.0.1:8000/v1/completions \
      -H 'Content-Type: application/json' --data-binary @"$CD/accept_traffic/at_$(printf '%02d' $i).json" \
      | python3 -c 'import json,math,sys
try:
    r=json.load(sys.stdin); c=r["choices"][0]; t=c.get("text") or ""
    lp=(c.get("logprobs") or {}); vals=[x for x in (lp.get("token_logprobs") or []) if x is not None]
    n=sum(1 for v in vals if isinstance(v,float) and math.isnan(v))
    print("AT_OK", len(t), "LP_NAN", n)
except Exception:
    print("AT_FAIL")' >> "$CD/accept_traffic_$tag.out" 2>&1
  done
  local ATN
  ATN=$(grep -c "AT_OK" "$CD/accept_traffic_$tag.out" 2>/dev/null || true)
  echo "accept_traffic_$tag: ${ATN:-0}/24 completions (the acceptance sample widener -- BANKED)" | tee -a "$D/markers.txt"
}

# accept_parse <file>: prints the r383 parse PLUS pos1 (the band gate's
# axis) from the LAST SpecDecoding window
accept_parse() {
  python3 -c '
import re, sys
lines = open(sys.argv[1], encoding="utf-8", errors="replace").read().strip().splitlines()
last = lines[-1] if lines else ""
m = re.search(r"Per-position acceptance rate: (.*?), Avg Draft acceptance rate: ([0-9.]+)%", last)
rates = [x for x in ((m.group(1).split(", ") if m else [])) if x]
ma = re.search(r"Mean acceptance length: ([0-9.]+)", last)
ac = re.search(r"Accepted: (\d+) tokens", last)
dr = re.search(r"Drafted: (\d+) tokens", last)
try:
    pos1 = "{:.4f}".format(float(rates[0])) if rates else "NA"
except ValueError:
    pos1 = "NA"
print("PARSE lines={} mean_len={} rates_n={} accepted={} drafted={} avg_pct={} pos1={}".format(
    len(lines), ma.group(1) if ma else "NA", len(rates), ac.group(1) if ac else "NA",
    dr.group(1) if dr else "NA", m.group(2) if m else "NA", pos1))
' "$1" 2>&1 | tail -1
}

# the capture-window bank (the r386 form verbatim)
capture_window_bank() {  # $1 = out file
  local O=$1
  : > "$O"
  docker exec $CNAME grep -n "ArcXpuPlatform: graph posture" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n -B1 -A3 "Capturing model for speculator" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -c "Capturing CUDA graphs (FULL)" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -o "Capturing CUDA graphs (FULL): *[0-9]*%|[^ ]* *| [0-9]*/[0-9]*" /root/serve_full.log \
    | tail -3 >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "Capturing prefill CUDA graphs" /root/serve_full.log | head -2 >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "Capturing decode CUDA graphs" /root/serve_full.log | head -2 >> "$O" 2>/dev/null || true
  cat "$O"
}

# the LMC window bank (cell A's own derivation: every register/census/
# store/override line the kit logs at INFO -- the byte forms from the
# fork kit source, never guessed; the r392 additions cover the whole
# third-class surface)
lmc_window_bank() {  # $1 = out file
  local O=$1
  : > "$O"
  # (r394b re-location: the llm-scaler-era '[lmcache_connector]
  #  _install OK' print is NOT on the current serve path -- the kit
  #  binds via the src-override finder BEFORE that legacy print
  #  fires; the binding record is the LMCINIT line below, never this
  #  retired form)
  docker exec $CNAME grep -n "LMCache initialized for role" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "Registering KV caches" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "Hybrid register_kv_caches" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "LMCache hybrid mode" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "forcing lmcache chunk_size" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "Mamba dtype page override" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n -F "Mamba pool" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "arc r398: " /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "arc r400: " /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "Mamba engine CPU pool scaled" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "LMC store worker ACTIVE" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "LMCache compressed idx layers" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "QSA idx register" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "QSA idx engine CPU pool scaled" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "QSA idx dtype override" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "qsa_idx" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "LMCache load event" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "arc r390" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "Mamba groups with differing page geometry" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "Compressed idx layers with differing geometry" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "arc p628" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "Hybrid models do not support layerwise" /root/serve_full.log >> "$O" 2>/dev/null || true
  docker exec $CNAME grep -n "EAGLE detected" /root/serve_full.log >> "$O" 2>/dev/null || true
  cat "$O"
}

# ---- THE CHURN-CELL MACHINERY (the r388b design) ----
build_churn_corpus() {  # $1 = dir -- deterministic unique prompts,
  # ~8k tokens each (the probe spans ~7 LMC chunks and ~6 hash blocks,
  # both far beyond the 1024-token MIN_RETRIEVE floor). ALSO writes
  # mix1_probe.json: the probe's FIRST $MIXMIXW generator words -- a
  # STRICT token prefix (words(1,600) is a prefix of words(1,1400):
  # the generator is deterministic per (seed, i)), the mixed-source
  # arm's shallow local layer.
  mkdir -p "$1"
  python3 - "$1" "$MIXMIXW" <<'PYEOF'
import json, sys
d = sys.argv[1]
mixw = int(sys.argv[2])
def words(seed, n):
    base = ["alpha","bravo","charlie","delta","echo","foxtrot","golf","hotel",
            "india","juliet","kilo","lima","mike","november","oscar","papa",
            "quebec","romeo","sierra","tango","uniform","victor","whiskey",
            "xray","yankee","zulu"]
    x = (seed * 7919 + 13) % (2**31)
    out = []
    for i in range(n):
        x = (x * 1103515245 + 12345) % (2**31)
        out.append(base[x % 26] + "-" + str(i) + "-" + str(x % 9973))
    return " ".join(out)
probe = ("The following is a technical inventory manifest. "
         + words(1, 1400)
         + " END OF MANIFEST. Based solely on this manifest, state its total item count as a single number.")
with open(d + "/churn_probe.json", "w", newline="\n") as f:
    json.dump({"prompt": probe, "max_tokens": 512, "temperature": 0,
               "logprobs": 1}, f)
# MIX1 -- the probe's first MIXMIXW words: a strict token prefix (the
# same preamble + words(1, MIXMIXW), a prefix of the same word list)
mix1 = ("The following is a technical inventory manifest. " + words(1, mixw))
with open(d + "/mix1_probe.json", "w", newline="\n") as f:
    json.dump({"prompt": mix1, "max_tokens": 64, "temperature": 0,
               "logprobs": 1}, f)
for s in range(110):
    p = ("Reference ledger " + str(s) + ". " + words(1000 + s, 1400)
         + " End of ledger. Reply with the single word: done.")
    with open(d + "/churn_%02d.json" % s, "w", newline="\n") as f:
        json.dump({"prompt": p, "max_tokens": 2, "temperature": 0}, f)
PYEOF
}

build_churn_corpus2() {  # $1 = dir -- the MIXED-ARM churn batch: fresh
  # seeds (5000+, disjoint from the 1000+ batch) so every prompt is
  # unique content -> real eviction pressure on the GPU LRU
  mkdir -p "$1"
  python3 - "$1" <<'PYEOF'
import json, sys
d = sys.argv[1]
def words(seed, n):
    base = ["alpha","bravo","charlie","delta","echo","foxtrot","golf","hotel",
            "india","juliet","kilo","lima","mike","november","oscar","papa",
            "quebec","romeo","sierra","tango","uniform","victor","whiskey",
            "xray","yankee","zulu"]
    x = (seed * 7919 + 13) % (2**31)
    out = []
    for i in range(n):
        x = (x * 1103515245 + 12345) % (2**31)
        out.append(base[x % 26] + "-" + str(i) + "-" + str(x % 9973))
    return " ".join(out)
for s in range(110):
    p = ("Reference digest " + str(s) + ". " + words(5000 + s, 1400)
         + " End of digest. Reply with the single word: done.")
    with open(d + "/churn2_%02d.json" % s, "w", newline="\n") as f:
        json.dump({"prompt": p, "max_tokens": 2, "temperature": 0}, f)
PYEOF
}

churn_probe_pass() {  # $1 = tag (CHURN1/CHURN2/MIX1/MIX2) $2 = out file
  # [$3 = the json payload, default the churn probe] -- the long probe
  # through the completions API; records the full text + usage + the
  # nan-logprob canary
  local J="${3:-$D/churn/churn_probe.json}"
  curl -s -m 600 http://127.0.0.1:8000/v1/completions \
    -H 'Content-Type: application/json' --data-binary @"$J" \
    | python3 -c '
import json, math, sys
tag = sys.argv[1]
try:
    r = json.load(sys.stdin)
except Exception as e:
    print(tag + "_PARSE_FAIL", str(e)); sys.exit(0)
u = r.get("usage") or {}
c = (r.get("choices") or [{}])[0]
t = c.get("text") or ""
lp = (c.get("logprobs") or {})
vals = [x for x in (lp.get("token_logprobs") or []) if x is not None]
n = sum(1 for v in vals if isinstance(v, float) and math.isnan(v))
print(tag + "_OK", "prompt_tokens", u.get("prompt_tokens"),
      "completion_tokens", u.get("completion_tokens"),
      "LP_N", len(vals), "LP_NAN", n)
print(tag + "_FULL", repr(t))' "$1" > "$2" 2>&1
  cat "$2"
}

churn_cell() {  # THE CHURN-CELL GATE: pass 1 (native + store) ->
  # CHURN (LRU eviction) -> pass 2 (THE LOAD FIRES + byte-identity)
  local cum=0
  local pt=0
  local i=0
  local t0=0
  local P1C=""
  local P2C=""
  build_churn_corpus "$D/churn"
  echo "R394F_CHURN_BEGIN (target=$CHURN_TARGET tokens vs pool=${TOKA:-NA} -- the LRU eviction arithmetic; corpus=$CHURN_CORPUS_N prompts)"
  # PASS 1 -- the long probe through the NATIVE path (fresh: no cache
  # anywhere; the store events fire on completion)
  churn_probe_pass CHURN1 "$D/churn_pass1.out"
  grep -q "^CHURN1_OK" "$D/churn_pass1.out" \
    || { echo "R394F_A_CHURN1: FAIL (pass 1 returned nothing -- read $D/churn_pass1.out)"; GATE_FAIL=$((GATE_FAIL+1)); CHURN_CUM=$cum; return; }
  grep -qE "LP_NAN [1-9]" "$D/churn_pass1.out" \
    && { echo "R394F_A_CHURN1_NAN: FAIL (nan logprobs on the native-path probe)"; GATE_FAIL=$((GATE_FAIL+1)); }
  sleep 20   # the lag-path store flush (off-thread) completes
  STORES1=$(gcount "Stored .* out of total .* tokens")
  echo "churn_pass1_store_lines=$STORES1 (expect >= 1: the probe's prefix chunks stored to the CPU tier)" | tee -a "$D/markers.txt"
  [ "${STORES1:-0}" -ge 1 ] \
    && echo "R394F_A_CHURNSTORE_OK (the STORE events fired x$STORES1 -- the lag-path capture + the mamba -> idx -> attn flush replay through the repaired walk)" \
    || { echo "R394F_A_CHURNSTORE: FAIL (no store events for the probe -- the store set never captured; read the serve log store window)"; GATE_FAIL=$((GATE_FAIL+1)); }
  # CHURN -- unique prompts until cum >= CHURN_TARGET (the native GPU
  # prefix cache is LRU: once the churn exceeds the pool every cached
  # block from before the churn -- the probe's included -- evicts)
  : > "$D/churn_cum.txt"
  while [ $i -lt $CHURN_CORPUS_N ] && [ "$cum" -lt "$CHURN_TARGET" ]; do
    t0=$(date +%s)
    pt=$(curl -s -m 900 http://127.0.0.1:8000/v1/completions \
      -H 'Content-Type: application/json' --data-binary @"$D/churn/churn_$(printf '%02d' $i).json" \
      | python3 -c '
import json, sys
try:
    r = json.load(sys.stdin)
    print((r.get("usage") or {}).get("prompt_tokens") or 0)
except Exception:
    print(0)' 2>&1 | tail -1)
    case "$pt" in ''|*[!0-9]*) pt=0;; esac
    cum=$((cum + pt))
    echo "CHURN i=$i prompt_tokens=$pt cum=$cum dt=$(( $(date +%s) - t0 ))s" >> "$D/churn_cum.txt"
    i=$((i+1))
  done
  tail -4 "$D/churn_cum.txt"
  echo "churn_total_tokens=$cum (target $CHURN_TARGET; the GPU pool ${TOKA:-NA} -- the probe's blocks are LRU-evicted once cum exceeds the pool)" | tee -a "$D/markers.txt"
  # THE VACUITY CONTROL (the two-sided proof's negative side): ZERO
  # load events through the ENTIRE native phase -- the battery + the
  # warm-rehit + the whole churn (fresh or native-hit requests never
  # fire the instrument)
  LOADS0=$(gcount "LMCache load event: req=")
  echo "load_events_pre_pass2=$LOADS0 (must be 0 -- the instrument's vacuity control)" | tee -a "$D/markers.txt"
  [ "${LOADS0:-1}" = "0" ] \
    && echo "R394F_A_LOADVACUITY_OK (ZERO load events through the whole native phase -- the instrument is not vacuous; it fires ONLY when the external path actually serves)" \
    || { echo "R394F_A_LOADVACUITY: FAIL ($LOADS0 load events before pass 2 -- the instrument fired outside the LMC path; read the lines)"; GATE_FAIL=$((GATE_FAIL+1)); }
  # PASS 2 -- the SAME probe: the native blocks evicted -> local hit 0,
  # the LMC external lookup full -> THE LOAD FIRES
  churn_probe_pass CHURN2 "$D/churn_pass2.out"
  grep -q "^CHURN2_OK" "$D/churn_pass2.out" \
    || { echo "R394F_A_CHURN2: FAIL (pass 2 returned nothing -- read $D/churn_pass2.out)"; GATE_FAIL=$((GATE_FAIL+1)); CHURN_CUM=$cum; return; }
  grep -qE "LP_NAN [1-9]" "$D/churn_pass2.out" \
    && { echo "R394F_A_CHURN2_NAN: FAIL (nan logprobs on the LMC-loaded probe -- the loaded rows corrupted the path)"; GATE_FAIL=$((GATE_FAIL+1)); }
  docker exec $CNAME grep -n "LMCache load event: req=" /root/serve_full.log > "$D/load_event_lines.txt" 2>/dev/null || true
  cat "$D/load_event_lines.txt"
  LOADS2=$(wc -l < "$D/load_event_lines.txt")
  echo "load_events_after_pass2=$LOADS2 (expect >= 1 -- the retrieval must fire AND the workers survive it)" | tee -a "$D/markers.txt"
  [ "${LOADS2:-0}" -ge 1 ] \
    && echo "R394F_A_CHURNLOAD_OK (THE LOAD FIRED x$LOADS2 -- the churn cell's non-vacuity proof: the probe served from the LMC store AND the workers SURVIVED the load -- the r394e death site passed, the seventh defect closed live; the r388b vacuity era CLOSED)" \
    || { echo "R394F_A_CHURNLOAD: FAIL (the load never fired: cum=$cum vs pool=${TOKA:-NA} -- either the eviction fell short [honest: record + raise the churn target] or the external path broke; read $D/churn_cum.txt + the serve log)"; GATE_FAIL=$((GATE_FAIL+1)); }
  # the load-event equality law (the lockstep invariant's observable:
  # every fired line carries idx == attn -- the kit raises on mismatch,
  # so a fired mismatched line would be a contradiction)
  MISM=$(sed 's/.*attn=\([0-9][0-9]*\) idx=\([0-9][0-9]*\).*/\1 \2/' "$D/load_event_lines.txt" 2>/dev/null | awk '$1 != $2' | wc -l)
  [ "${MISM:-0}" = "0" ] \
    && echo "R394F_A_LOADEQ_OK (every fired load event carries idx == attn -- the lockstep store/retrieve invariant held)" \
    || { echo "R394F_A_LOADEQ: FAIL ($MISM mismatched load-event lines)"; GATE_FAIL=$((GATE_FAIL+1)); }
  # THE SCORE-LEVEL IDENTITY GATE (the r404 audit law F.1,
  # twice-confirmed upstream: the canon Caveat "Generation is not
  # bit-exact between a cached and a fresh run: GDN backends do not
  # support vLLM's batch-invariant mode. Validate with a score-level
  # comparison, not a token-level diff" + the upstream XPU CI lane
  # #7186 "On XPU, full and cached prefill can choose different
  # greedy tokens. RR_COMPARE_COMPLETIONS: 0"). The probe's KNOWN
  # ANSWER: the manifest carries 1400 items -- BOTH records must
  # carry it (the banked r394c pass-2 record proves the ground
  # truth; the 512 cap lets the native reasoning COMPLETE). The
  # nan canary gates each pass separately; the salad gate is the
  # LMC record's run to the cap. The BYTE comparison is BANKED,
  # never gated (the r394c CHURNIDENT record: native-under-churn
  # diverges on this 8K probe class with loads=0).
  P1C=$(grep -m1 "^CHURN1_FULL" "$D/churn_pass1.out" 2>/dev/null || true)
  P2C=$(grep -m1 "^CHURN2_FULL" "$D/churn_pass2.out" 2>/dev/null || true)
  if [ "$P1C" = "CHURN1_FULL${P2C#CHURN2_FULL}" ]; then
    echo "churn_identity: BYTE-IDENTICAL (the strongest signal -- banked, never gated)" | tee -a "$D/markers.txt"
  else
    echo "churn_identity: byte-diverged (BANKED never gated -- the twice-confirmed not-bit-exact law; native='$P1C' lmc='$P2C')" | tee -a "$D/markers.txt"
  fi
  CT1C=$(grep -m1 "^CHURN1_OK" "$D/churn_pass1.out" 2>/dev/null | grep -o "completion_tokens [0-9]*" | cut -d' ' -f2 || true)
  CT2C=$(grep -m1 "^CHURN2_OK" "$D/churn_pass2.out" 2>/dev/null | grep -o "completion_tokens [0-9]*" | cut -d' ' -f2 || true)
  echo "churn_completion_tokens: native=$CT1C lmc=$CT2C (BANKED -- lengths may differ natively; the salad gate is the lmc run to the 512 cap)" | tee -a "$D/markers.txt"
  S1C=$(printf '%s\n' "$P1C" | grep -c "1400" || true)
  S2C=$(printf '%s\n' "$P2C" | grep -c "1400" || true)
  SCOREOK=1
  [ -n "$P1C" ] || SCOREOK=0
  [ -n "$P2C" ] || SCOREOK=0
  [ "${S1C:-0}" -ge 1 ] || SCOREOK=0
  [ "${S2C:-0}" -ge 1 ] || SCOREOK=0
  [ "${CT2C:-0}" != "512" ] || SCOREOK=0
  if [ "$SCOREOK" = "1" ]; then
    echo "R394F_A_CHURNSCORE_OK (the score-level identity contract held: the native record carries the KNOWN ANSWER 1400, the LMC-served record carries it, no salad run -- the loaded attn+idx+mamba rows preserved the ANSWER through the external path; the byte comparison banked per the twice-confirmed not-bit-exact law)"
  else
    echo "R394F_A_CHURNSCORE: FAIL (score-level identity broke: native_1400='${S1C:-0}' lmc_1400='${S2C:-0}' lmc_ct='$CT2C' -- the loaded rows corrupted the ANSWER or salad = RED; read $D/churn_pass1.out $D/churn_pass2.out)"; GATE_FAIL=$((GATE_FAIL+1))
  fi
  # the eviction/hit-rate + store evidence (bank)
  docker exec $CNAME grep -n "Prefix cache hit rate" /root/serve_full.log | tail -8 > "$D/churn_hitrate.txt" 2>/dev/null || true
  cat "$D/churn_hitrate.txt"
  docker exec $CNAME grep -n "Stored .* out of total .* tokens" /root/serve_full.log | tail -12 > "$D/churn_store_lines.txt" 2>/dev/null || true
  docker exec $CNAME grep -n "SpecDecoding metrics:" /root/serve_full.log | tail -4 > "$D/spec_metrics_churn.txt" 2>/dev/null || true
  sha256sum "$D/churn/churn_probe.json" > "$D/churn_probe.sha256" 2>/dev/null || true
  CHURN_CUM=$cum
}

churn_cell_mixed() {  # THE MIXED-SOURCE ARM (NEW r394): the upstream-
  # #4247 corruption class probed on the fork kit -- a nonzero LOCAL
  # native prefix extended by a deeper EXTERNAL tail in ONE request
  # (upstream's matrix: 0-local/46k-ext stable, 36864-local/9216-ext
  # CORRUPTED on GDN hybrids; MTP multi-step retrieve the sharpest
  # probe and this lane IS MTP-enabled). RIDES the kit's own token_mask
  # mechanism (vllm_cached // chunk * chunk masked False -> the
  # retrieve over [0, joint) lands ONLY the unmasked tail) -- never
  # exercised on the fork: every prior external was from=0.
  # PRECONDITION: the churn cell's pass-1 record exists (the native
  # baseline for the byte-identity); the probe's CPU-store chunks are
  # LRU-fresh (pass 2's full-prefix lookup pinned + touched them -- the
  # v0.5.6 update_on_hit -> move_to_end chain) so they survive the
  # mix-churn's own CPU pressure.
  local cum=0
  local pt=0
  local i=0
  local t0=0
  local MIXBASE=0
  local MIXTOT=0
  local MIX1_LOADS=0
  local MIX2_LOADS=0
  local PASS2_ATTN=0
  local MIX1_ATTN=0
  local MIX2_ATTN=0
  local MIX1C=""
  local MIX2C=""
  local P1C_MX=""
  if ! grep -q "^CHURN1_OK" "$D/churn_pass1.out" 2>/dev/null; then
    echo "R394F_MIXARM_SKIPPED (no pass-1 native record -- the churn cell already recorded its failure; the mixed arm has no baseline)" | tee -a "$D/markers.txt"
    return
  fi
  build_churn_corpus2 "$D/churn2"
  docker exec $CNAME grep -n "LMCache load event: req=" /root/serve_full.log > "$D/load_event_all.txt" 2>/dev/null || true
  MIXBASE=$(wc -l < "$D/load_event_all.txt" 2>/dev/null || echo 0)
  echo "R394F_MIX_BEGIN (mix_base_loads=$MIXBASE target=$CHURN_TARGET tokens -- evicts the probe's pass-2-loaded GPU blocks; corpus2=110 fresh-seed prompts; the probe's CPU chunks LRU-fresh from pass 2's pinned lookup)" | tee -a "$D/markers.txt"
  # MIX-CHURN -- fresh-seed prompts until cum >= CHURN_TARGET (the GPU
  # LRU evicts the probe's pass-2 blocks -- the newest -- LAST)
  : > "$D/mix_churn_cum.txt"
  while [ $i -lt $CHURN_CORPUS_N ] && [ "$cum" -lt "$CHURN_TARGET" ]; do
    t0=$(date +%s)
    pt=$(curl -s -m 900 http://127.0.0.1:8000/v1/completions \
      -H 'Content-Type: application/json' --data-binary @"$D/churn2/churn2_$(printf '%02d' $i).json" \
      | python3 -c '
import json, sys
try:
    r = json.load(sys.stdin)
    print((r.get("usage") or {}).get("prompt_tokens") or 0)
except Exception:
    print(0)' 2>&1 | tail -1)
    case "$pt" in ''|*[!0-9]*) pt=0;; esac
    cum=$((cum + pt))
    echo "MIXCHURN i=$i prompt_tokens=$pt cum=$cum dt=$(( $(date +%s) - t0 ))s" >> "$D/mix_churn_cum.txt"
    i=$((i+1))
  done
  tail -4 "$D/mix_churn_cum.txt"
  echo "mix_churn_total_tokens=$cum (target $CHURN_TARGET -- everything GPU-resident from pass 2 evicted)" | tee -a "$D/markers.txt"
  # MIX1 -- the probe's STRICT PREFIX: local 0 (all evicted), external
  # = the chunk-aligned prefix -> THE LOAD FIRES + MIX1's blocks become
  # GPU-resident = the shallow local layer. MIX1's own completion is a
  # RECORD (the truncation carries no question -- never compared).
  churn_probe_pass MIX1 "$D/mix1_pass.out" "$D/churn/mix1_probe.json"
  grep -q "^MIX1_OK" "$D/mix1_pass.out" \
    || { echo "R394F_A_MIX1: FAIL (the strict-prefix probe returned nothing -- read $D/mix1_pass.out)"; GATE_FAIL=$((GATE_FAIL+1)); return; }
  grep -qE "LP_NAN [1-9]" "$D/mix1_pass.out" \
    && { echo "R394F_A_MIX1_NAN: FAIL (nan logprobs on the prefix probe)"; GATE_FAIL=$((GATE_FAIL+1)); }
  docker exec $CNAME grep -n "LMCache load event: req=" /root/serve_full.log > "$D/load_event_all.txt" 2>/dev/null || true
  MIXTOT=$(wc -l < "$D/load_event_all.txt" 2>/dev/null || echo 0)
  MIX1_LOADS=$(( MIXTOT - MIXBASE ))
  echo "mix1_load_events=$MIX1_LOADS (expect >= 1: the prefix's external load -- the shallow layer)" | tee -a "$D/markers.txt"
  [ "${MIX1_LOADS:-0}" -ge 1 ] \
    && echo "R394F_A_MIX1LOAD_OK (MIX1's external load fired x$MIX1_LOADS -- the strict prefix served from the LMC store)" \
    || { echo "R394F_A_MIX1LOAD: FAIL (0 loads for MIX1 -- the probe's CPU chunks evicted under the mix-churn [the CPU-LRU class: the refresh derivation broke] OR the local layer swallowed the prefix [the N-class blocks not evicted]); read $D/mix_churn_cum.txt + $D/load_event_all.txt"; GATE_FAIL=$((GATE_FAIL+1)); return; }
  # MIX2 -- the FULL probe: local = MIX1's block-aligned resident span,
  # external = the DEEPER TAIL -> THE MASKED MIXED ASSEMBLY
  churn_probe_pass MIX2 "$D/mix2_pass.out" "$D/churn/churn_probe.json"
  grep -q "^MIX2_OK" "$D/mix2_pass.out" \
    || { echo "R394F_A_MIX2: FAIL (the full probe returned nothing -- read $D/mix2_pass.out)"; GATE_FAIL=$((GATE_FAIL+1)); return; }
  grep -qE "LP_NAN [1-9]" "$D/mix2_pass.out" \
    && { echo "R394F_A_MIX2_NAN: FAIL (nan logprobs on the mixed-assembly probe -- the loaded tail corrupted the path)"; GATE_FAIL=$((GATE_FAIL+1)); }
  docker exec $CNAME grep -n "LMCache load event: req=" /root/serve_full.log > "$D/load_event_all.txt" 2>/dev/null || true
  MIXTOT=$(wc -l < "$D/load_event_all.txt" 2>/dev/null || echo 0)
  MIX2_LOADS=$(( MIXTOT - MIXBASE - MIX1_LOADS ))
  echo "mix2_load_events=$MIX2_LOADS (expect >= 1: the DEEPER TAIL from the LMC store -- the mixed assembly)" | tee -a "$D/markers.txt"
  [ "${MIX2_LOADS:-0}" -ge 1 ] \
    && echo "R394F_A_MIX2LOAD_OK (MIX2's tail load fired x$MIX2_LOADS -- LOCAL + EXTERNAL in one request, the #4247 class probed)" \
    || { echo "R394F_A_MIX2LOAD: FAIL (0 tail loads for MIX2 -- the local layer swallowed the whole external span [joint == local: the mask-depth boundary] OR the store lookup missed; read $D/load_event_all.txt + $D/mix2_pass.out)"; GATE_FAIL=$((GATE_FAIL+1)); return; }
  # THE ARITHMETIC TRIPLE (the mask-depth law): PASS2_ATTN (the full-
  # external span, local 0) - MIX2_ATTN (the tail-only span, local =
  # MIX1's resident blocks) ~= MIX1's chunk-aligned external span
  # (MIX1_ATTN). Tolerance one chunk (1152) for the mamba boundary
  # clamp's chunk drift.
  local MIX1_END=0
  MIX1_END=$(( MIXBASE + MIX1_LOADS ))
  PASS2_ATTN=$(sed -n "${MIXBASE}p" "$D/load_event_all.txt" 2>/dev/null | sed 's/.*attn=\([0-9][0-9]*\).*/\1/')
  MIX1_ATTN=$(sed -n "$((MIXBASE+1)),${MIX1_END}p" "$D/load_event_all.txt" 2>/dev/null | sed 's/.*attn=\([0-9][0-9]*\).*/\1/' | tail -1)
  MIX2_ATTN=$(sed -n "$((MIX1_END+1)),${MIXTOT}p" "$D/load_event_all.txt" 2>/dev/null | sed 's/.*attn=\([0-9][0-9]*\).*/\1/' | tail -1)
  case "$PASS2_ATTN" in ''|*[!0-9]*) PASS2_ATTN=0;; esac
  case "$MIX1_ATTN" in ''|*[!0-9]*) MIX1_ATTN=0;; esac
  case "$MIX2_ATTN" in ''|*[!0-9]*) MIX2_ATTN=0;; esac
  echo "mix_arithmetic: pass2_attn=$PASS2_ATTN mix2_attn=$MIX2_ATTN mix1_attn=$MIX1_ATTN (mask_depth=$(( PASS2_ATTN - MIX2_ATTN )) vs mix1_attn=$MIX1_ATTN, tolerance 1152)" | tee -a "$D/markers.txt"
  python3 -c 'import sys
a, b, c = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
sys.exit(0 if abs((a - b) - c) <= 1152 and a > b > 0 else 1)' \
    "$PASS2_ATTN" "$MIX2_ATTN" "$MIX1_ATTN" \
    && echo "R394F_A_MIXARITH_OK (the mask-depth law held: pass2_attn=$PASS2_ATTN - mix2_attn=$MIX2_ATTN = $(( PASS2_ATTN - MIX2_ATTN )) ~= mix1_attn=$MIX1_ATTN -- the local layer masked EXACTLY the shallow span, the external landed the deeper tail: THE MIXED ASSEMBLY PROVEN BY TELEMETRY)" \
    || { echo "R394F_A_MIXARITH: FAIL (pass2=$PASS2_ATTN mix2=$MIX2_ATTN mix1=$MIX1_ATTN -- the spans do not decompose; read $D/load_event_all.txt)"; GATE_FAIL=$((GATE_FAIL+1)); }
  # THE EXTRAS=0 CENSUS on every fired line so far (the qwen4 single-
  # attn-group record -- gated here because a NONZERO extras on qwen4
  # would mean the group census changed = a defect, and extras>0 with
  # attn==idx would still pass the equality law -- this is the only
  # place the extras field is censused)
  MIXEXTRA=$(sed -n "1,${MIXTOT}p" "$D/load_event_all.txt" 2>/dev/null | grep -vc "extras=0 " || true)
  [ "${MIXEXTRA:-0}" = "0" ] \
    && echo "R394F_A_MIXEXTRAS_OK (every fired load event carries extras=0 -- the qwen4 single-attn-group record held through the mixed path)" \
    || { echo "R394F_A_MIXEXTRAS: FAIL ($MIXEXTRA fired lines without extras=0 -- qwen4 must carry NO extras engines; the group census changed = read the boot census)"; GATE_FAIL=$((GATE_FAIL+1)); }
  # THE SALAD DISCRIMINATOR, SCORE-LEVEL (the same r404 law): the
  # mixed-assembled record must carry the KNOWN ANSWER (1400) + the
  # nan canary (gated at the pass) + no run to the 512 cap; the
  # byte + length comparisons vs the native record are BANKED
  # (native-under-churn divergence applies to MIX2 equally -- the
  # #4247 corruption class is caught by the ANSWER + the salad
  # signature + the canaries, never by byte equality)
  P1C_MX=$(grep -m1 "^CHURN1_FULL" "$D/churn_pass1.out" 2>/dev/null || true)
  MIX2C=$(grep -m1 "^MIX2_FULL" "$D/mix2_pass.out" 2>/dev/null || true)
  if [ "$P1C_MX" = "CHURN1_FULL${MIX2C#MIX2_FULL}" ]; then
    echo "mix_identity: BYTE-IDENTICAL (banked -- the strongest signal)" | tee -a "$D/markers.txt"
  else
    echo "mix_identity: byte-diverged (BANKED never gated -- the not-bit-exact law; native='$P1C_MX' mixed='$MIX2C')" | tee -a "$D/markers.txt"
  fi
  CT1=$(grep -m1 "^CHURN1_OK" "$D/churn_pass1.out" 2>/dev/null | grep -o "completion_tokens [0-9]*" | cut -d' ' -f2 || true)
  CT2=$(grep -m1 "^MIX2_OK" "$D/mix2_pass.out" 2>/dev/null | grep -o "completion_tokens [0-9]*" | cut -d' ' -f2 || true)
  echo "mix_completion_tokens: native=$CT1 mixed=$CT2 (BANKED -- lengths may differ natively)" | tee -a "$D/markers.txt"
  S2M=$(printf '%s\n' "$MIX2C" | grep -c "1400" || true)
  MIXSCOREOK=1
  [ -n "$MIX2C" ] || MIXSCOREOK=0
  [ "${S2M:-0}" -ge 1 ] || MIXSCOREOK=0
  [ "${CT2:-0}" != "512" ] || MIXSCOREOK=0
  if [ "$MIXSCOREOK" = "1" ]; then
    echo "R394F_A_MIXSCORE_OK (the mixed-assembled record carries the KNOWN ANSWER 1400 + no salad run -- the #4247 corruption class closed at the score level on the fork kit; byte + length comparisons banked)"
  else
    echo "R394F_A_MIXSCORE: FAIL (the mixed record lost the ANSWER or ran to the cap: mixed_1400='${S2M:-0}' ct='$CT2' -- the #4247 signature = RED; read $D/mix2_pass.out + $D/load_event_all.txt)"; GATE_FAIL=$((GATE_FAIL+1))
  fi
  # the bank evidence (records, never gates): MIX1's full completion +
  # the mix load-event lines + the hit-rate tail
  cp "$D/load_event_all.txt" "$D/mix_load_events.txt" 2>/dev/null || true
  docker exec $CNAME grep -n "Prefix cache hit rate" /root/serve_full.log | tail -6 > "$D/mix_hitrate.txt" 2>/dev/null || true
  MIX_CUM=$cum
}

# ---- preflight ----
echo "R394F_LMC_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG cellA=$MODELM+ARC_SPEC=3+ARC_SPEC_INDEX_SHARE=1+IEXP_W13B=1+ARC_GRAPH=1+ARC_LMC=1 (the CONVERGED KIT p74p: r393 itemsize + r396 per-attention-group + r398 mamba pool-view + r400 block-outermost stride + r402 per-layer seed-sizing + r405 load-path byte-view + r407 load-side seed-expectation forms) cellB=the-r386-cellA-posture(LMC-off) kv=fp8_e4m3 idx=fp8 bank=$D (the P7.7b LMCache RE-LEG: the re-derived 11/31/11 censuses + THE r400 POOL-VIEW WINDOW + THE CHURN-CELL GATE [pass 1 store, CHURN to LRU eviction, pass 2 THE LOAD FIRES + the score-level identity; the workers must SURVIVE the load and carry the ANSWER] + THE MIXED-SOURCE ARM [local + external in one request -- the #4247 class probed])"
KM=$(kmark); echo "kernel_mark=$KM"
free -g > "$D/ram_before.txt" 2>/dev/null || true

docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74p_fork_sha=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74p_fork_sha=$PIN" \
  || { echo "R394F_MANIFEST_STALE (no p74p_fork_sha=$PIN -- not the r408 build)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74p_built_by=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74p_built_by=r408" \
  || { echo "R394F_NOT_THE_R408_BUILD"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74p_parent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74p_parent=p74o_fork_sha=$PARENT" \
  || { echo "R394F_PARENT_PIN_MISMATCH (need the p74o parent pin 6281109a)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74p_grandparent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74p_grandparent=p74n_fork_sha=$GRAND" \
  || { echo "R394F_GRANDPARENT_PIN_MISMATCH (need the p74n grandparent pin 9e0cbbe1)"; exit 1; }
docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -o "p74p_greatgrandparent=.*" /etc/vllm-arc/IMAGE_MANIFEST' 2>/dev/null \
  | grep -q "p74p_greatgrandparent=p74m_fork_sha=$GREAT" \
  || { echo "R394F_GREATGRANDPARENT_PIN_MISMATCH (need the p74m great-grandparent pin 9f644424)"; exit 1; }
# the installed FORM pins the lane DEPENDS ON (the r363b law): the r383
# trio verbatim (unchanged bytes -- the p74m/p74n/p74o/p74p overlays touched only
# the kit adapter)
IDXN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^                \"QSA indexer cache: raw_key=bfloat16 compressed=%s source=%s\",$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/indexer_qsa.py' 2>/dev/null)
IDXN=$(echo "${IDXN:-IDX_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$IDXN" = "1" ] \
  || { echo "R394F_IDXDTYPE_FORM_STALE (installed indexer_qsa.py record-message count='$IDXN' != 1)"; exit 1; }
TLOGN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^        logger.info($" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/offload/ple_nvme.py' 2>/dev/null)
TLOGN=$(echo "${TLOGN:-PLEF_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$TLOGN" = "1" ] \
  || { echo "R394F_LAYERLOG_FORM_STALE (installed ple_nvme.py logger.info count='$TLOGN' != 1)"; exit 1; }
FLAGV4N=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^            self.mx_v4 = self.kv_cache_dtype in (\"mxk8v4\", \"mxfp4\")$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/qsa.py' 2>/dev/null)
FLAGV4N=$(echo "${FLAGV4N:-QSA_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$FLAGV4N" = "1" ] \
  || { echo "R394F_FLAGCONTRACT_FORM_STALE (installed qsa.py in-tuple mx_v4 derivation count='$FLAGV4N' != 1)"; exit 1; }
# THE W13B ARM SET (the r386 preflight set verbatim -- the posture rides it)
WENVN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^_W13B = os.environ.get(\"IEXP_W13B\", \"0\") == \"1\"$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/draft_quant.py' 2>/dev/null)
WENVN=$(echo "${WENVN:-W13B_ABSENT}" | head -1 | tr -d '[:space:]')
[ "$WENVN" = "1" ] \
  || { echo "R394F_W13B_ARM_STALE (installed draft_quant.py module-level env read count='$WENVN' != 1)"; exit 1; }
WINSTN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^def _install_fused_draft() -> None:$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/draft_quant.py' 2>/dev/null)
WINSTN=$(echo "${WINSTN:-0}" | head -1 | tr -d '[:space:]')
[ "$WINSTN" = "1" ] \
  || { echo "R394F_W13B_ARM_STALE (installed _install_fused_draft count='$WINSTN' != 1)"; exit 1; }
WARBN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "W13b fused draft decode armed" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/draft_quant.py' 2>/dev/null)
WARBN=$(echo "${WARBN:-0}" | head -1 | tr -d '[:space:]')
[ "$WARBN" = "1" ] \
  || { echo "R394F_W13B_ARM_STALE (installed armed-banner text count='$WARBN' != 1)"; exit 1; }
WAMRN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -c "^    if _W13B:$" /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/qwen4/draft_quant.py' 2>/dev/null)
WAMRN=$(echo "${WAMRN:-0}" | head -1 | tr -d '[:space:]')
[ "$WAMRN" = "1" ] \
  || { echo "R394F_W13B_ARM_STALE (installed arm-branch count='$WAMRN' != 1)"; exit 1; }
WQSAN=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'grep -Fc "    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH" /opt/venv/lib/python3.12/site-packages/vllm/models/qwen4_exp/common/qsa_cache.py' 2>/dev/null)
WQSAN=$(echo "${WQSAN:-0}" | head -1 | tr -d '[:space:]')
[ "$WQSAN" = "1" ] \
  || { echo "R394F_W13B_TARGET_STALE (installed wheel qsa_cache.py QSAMetadataBuilder UNIFORM_BATCH declaration count='$WQSAN' != 1)"; exit 1; }
# THE LMC KIT SET (the stale-image refusal): the converged adapter md5 +
# the unchanged HMA connector -- the r408 build's in-image asserts
# re-proved the full set (the 169-form needles + the 16 stale forms GONE);
# the runner spot-checks the two files the register walk itself depends on
KITMD5_A=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py 2>/dev/null | cut -d" " -f1' 2>/dev/null | head -1)
[ "${KITMD5_A:-x}" = "$KIT_MD5" ] \
  || { echo "R394F_LMCKIT_STALE (lmcint/vllm_v1_adapter.py md5='$KITMD5_A' != $KIT_MD5 -- the r393+r396+r398+r400+r402+r405+r407 converged kit did NOT land; the stale-kit arm fired)"; exit 1; }
KITMD5_B=$(docker run --rm --entrypoint /bin/bash "$IMG" -c \
  'md5sum /opt/venv/lib/python3.12/site-packages/vllm_gaudi/xpu/patches/lmcache_hma_connector.py 2>/dev/null | cut -d" " -f1' 2>/dev/null | head -1)
[ "${KITMD5_B:-x}" = "$HMA_MD5" ] \
  || { echo "R394F_LMCKIT_STALE (lmcache_hma_connector.py md5='$KITMD5_B' != $HMA_MD5 -- the HMA connector drifted)"; exit 1; }
echo "R394F_MANIFEST_OK (p74p @ $PIN, the r408 build, p74o parent, p74n grandparent, p74m great-grandparent; the lane's installed-byte dependencies re-proven: the r383 trio + THE W13B ARM SET + THE LMC KIT SET [the converged adapter $KIT_MD5 + the HMA connector $HMA_MD5])"

# ---- the serve build: the rig's r386 build (ZERO serve delta this leg;
# the r388 precedent -- verified in place, never re-shipped) ----
RM=$(md5sum $R/serve_arc_b70.sh 2>/dev/null | cut -d' ' -f1)
[ "${RM:-x}" = "$SERVE_MD5" ] \
  || { echo "R394F_SERVESCRIPT_REFUSED (rig='$RM' want='$SERVE_MD5' -- the r386 build is the leg's pin; if drifted, restore from .r383bak + re-apply the r383 spec-flag delta + the r386 passthrough [the banked as-run tools]; NEVER ship the repo's r372-lineage copy over it)"; exit 1; }
PASSN=$(grep -Fc "$PASS_FORM" $R/serve_arc_b70.sh 2>/dev/null || true)
PASSN=$(echo "${PASSN:-0}" | head -1)
[ "$PASSN" = "1" ] \
  || { echo "R394F_SERVESCRIPT_REFUSED (the passthrough FORM count='$PASSN' != 1 -- the pinned md5 without the passthrough bytes is impossible; the script drifted)"; exit 1; }
BAKM=$(md5sum $R/serve_arc_b70.sh.r383bak 2>/dev/null | cut -d' ' -f1)
[ "${BAKM:-x}" = "$SERVE_BAK_MD5" ] \
  || { echo "R394F_SERVESCRIPT_BAK_REFUSED (the r383 backup md5='$BAKM' != $SERVE_BAK_MD5 -- the restore path must stay byte-exact)"; exit 1; }
echo "R394F_SERVESCRIPT_OK ($SERVE_MD5 the rig's r386 build + the r383 backup restorable @ $SERVE_BAK_MD5 -- ZERO serve delta this leg: the LMC block is the base script's own ARC_LMC-gated model-agnostic path)"

# ---- the staged-config derivations (the r379 HOST-PROBE law) ----
[ -f "$MODELM/config.json" ] \
  || { echo "R394F_NLAYERS_REFUSED (config.json absent at $MODELM)"; exit 1; }
NL=$(python3 -c 'import json
c = json.load(open("'"$MODELM"'/config.json"))
t = c.get("text_config") or c
print(t["num_hidden_layers"])' 2>&1 | tail -1)
case "$NL" in
  ''|*[!0-9]*) echo "R394F_NLAYERS_REFUSED (derivation failed: '$NL')"; exit 1;;
esac
[ "$NL" = "40" ] \
  || { echo "R394F_NLAYERS_REFUSED (num_hidden_layers='$NL' != 40)"; exit 1; }
echo "R394F_NLAYERS_OK (text_config.num_hidden_layers=$NL, host python3)"
MTPN=$(python3 -c 'import json
c = json.load(open("'"$MODELM"'/config.json"))
t = c.get("text_config") or c
m = t.get("mtp") or {}
v = t.get("mtp_num_hidden_layers", m.get("num_hidden_layers", "ABSENT"))
print(v)' 2>&1 | tail -1)
[ "$MTPN" = "1" ] \
  || { echo "R394F_MTPCFG_REFUSED (the mtp layer derivation='$MTPN' != 1)"; exit 1; }
echo "R394F_MTPCFG_OK (the mtp layer count=1 -- the 1-layer draft)"
# THE REGISTER-CENSUS EXPECTATION derivation (the r387 layer-census law:
# the config's own layer_types array -- the gate's expected count derives
# from the staged bytes, never guessed)
FA=$(python3 -c 'import json
c = json.load(open("'"$MODELM"'/config.json"))
t = c.get("text_config") or c
lt = t.get("layer_types") or []
print(sum(1 for x in lt if x == "full_attention"))' 2>&1 | tail -1)
case "$FA" in
  ''|*[!0-9]*) echo "R394F_FACOUNT_REFUSED (the full_attention derivation failed: '$FA')"; exit 1;;
esac
[ "$FA" = "10" ] \
  || { echo "R394F_FACOUNT_REFUSED (full_attention layers='$FA' != 10 -- the r387-derived register expectation broken at the staged bytes)"; exit 1; }
echo "R394F_FACOUNT_OK (the staged config's own layer_types: full_attention=$FA -> the register census expects $FA attn tensors)"
[ -f "$MODELM/model.safetensors.index.json" ] \
  || { echo "R394F_CHAMPION_MODEL_REFUSED ($MODELM absent)"; exit 1; }

# ---- the PLE store ----
TB=$(stat -c %s "$PLE/ple_ngram.int6" 2>/dev/null || echo -n)
SB=$(stat -c %s "$PLE/ple_ngram.scales.f16" 2>/dev/null || echo -n)
[ "$TB" = "$INT6_BYTES" ] && [ "$SB" = "$SCALES_BYTES" ] \
  || { echo "R394F_PLESTORE_REFUSED (the champion store at $PLE: int6 '${TB:-absent}' scales '${SB:-absent}')"; exit 1; }
echo "R394F_PLESTORE_OK ($PLE: int6 $TB B + scales $SB B)"

if docker ps --format '{{.Names}}' | grep -q '^arc-'; then
  echo "R394F_REFUSED (an arc leg is already live -- never a second leg)"; exit 1
fi

# ---- W14 stop (owns host port 8000; stopped, never killed) ----
docker stop radiance-test
echo "R394F_W14_STOPPED $(date -u +%H:%M:%SZ)"

# ===================== CELL A: champion + spec + W13b + graphs + LMC (the REPAIRED kit) =====================
env ARC_IMAGE=$IMG ARC_NAME=$CNAME \
    ARC_MODEL=$MODELM ARC_SERVED=$SERVED \
    ARC_TEXTONLY=1 ARC_SPEC=3 ARC_SPEC_INDEX_SHARE=1 ARC_GRAPH=1 ARC_LMC=1 \
    IEXP_W13B=1 \
    ARC_PLE_NVME=$PLE \
    ARC_PLE_CACHE_GB=$CACHE_GB \
    ARC_QSA_FUSED=1 \
    ARC_INDEXER_KV_DTYPE=fp8 \
    ARC_KVDTYPE=fp8_e4m3 \
    bash $R/serve_arc_b70.sh > "$D/bootA.txt" 2>&1
grep -q "ARC_SERVE_P7 textonly=1 compile=graph topk=fused plecache=15g idxdtype=fp8" "$D/bootA.txt" \
  || { echo "R394F_A_P7LINE: FAIL (the P7 line does not show compile=graph)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_P7 textonly=1 compile=graph topk=fused plecache=15g idxdtype=fp8" "$D/bootA.txt" \
  && echo "R394F_A_P7LINE_OK (bootA: compile=graph)"
grep -q "ARC_SERVE_KNOBS dtype=<config-driven> kvdtype=fp8_e4m3" "$D/bootA.txt" \
  || { echo "R394F_A_KVD_BOOT: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_KNOBS dtype=<config-driven> kvdtype=fp8_e4m3" "$D/bootA.txt" \
  && echo "R394F_A_KVD_BOOT_OK (bootA: kvdtype=fp8_e4m3)"
grep -q "ARC_SERVE_LAUNCHED .*graph=1 spec=3 gmu=" "$D/bootA.txt" \
  || { echo "R394F_A_LAUNCH: FAIL (the launch echo does not show graph=1 spec=3)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED .*graph=1 spec=3 gmu=" "$D/bootA.txt" \
  && echo "R394F_A_LAUNCH_OK (bootA: graph=1 spec=3 + ARC_LMC=1 [the runner env -- the LMC knob is the ONLY delta vs the r386 cell A])"
grep -q "ARC_SERVE_LAUNCHED .*quant=<config-driven> qcfg= graph=1" "$D/bootA.txt" \
  || { echo "R394F_A_QCFG_BOOT: FAIL (the UNSET quant posture lost on the LMC cell)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED .*quant=<config-driven> qcfg= graph=1" "$D/bootA.txt" \
  && echo "R394F_A_QCFG_BOOT_OK (the unset-quant posture under LMC)"
grep -q "ARC_SERVE_SKIN family=qwen4" "$D/bootA.txt" \
  || { echo "R394F_A_SKIN: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED" "$D/bootA.txt" \
  || { echo "R394F_A_LAUNCH: FAIL (no launch echo)"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -qE "FATAL: ARC_TEMPLATE|FATAL: ARC_RPARSER|FATAL: ARC_TPARSER" "$D/bootA.txt" \
  && { echo "R394F_A_SKIN: FAIL (a skin guard fired)"; GATE_FAIL=$((GATE_FAIL+1)); }
if grep -q "ARC_SERVE_LAUNCHED .*model=$MODELM" "$D/bootA.txt"; then
  echo "R394F_A_MODEL_OK (the champion FP8 checkpoint dir in the launch echo)"
else
  echo "R394F_A_MODEL: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- cell A boot wait ----
if boot_wait "cellA_spec_graph_lmc_releg"; then
  echo "R394F_A_BOOT_OK (cell A health-200 -- the champion + the draft under FULL_DECODE_ONLY graphs + the W13b fused-draft arm + ARC_LMC=1 ON THE REPAIRED KIT: the walk survived the register, the third cache class live) $(date -u +%H:%M:%SZ)"
else
  echo "R394F_A_BOOT: FAIL (cell A did not reach health -- THE RE-LEG'S OWN SURFACE: read $D/bootA.txt + the serve log for the register window [the capture points locate the class: the walk census ABSENT = the stale-image class; the walk census PRESENT + the register census ABSENT = a NEW register-path defect; every fail-loud line names itself] $(date -u +%H:%M:%SZ)"; GATE_FAIL=$((GATE_FAIL+1))
fi
free -g > "$D/ram_after_bootA.txt" 2>/dev/null || true

if curl -sf -m 10 http://127.0.0.1:8000/v1/models | grep -q "$SERVED"; then
  echo "R394F_A_IDENTITY_OK ($SERVED)"
else
  echo "R394F_A_IDENTITY: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- THE LMC GATES (the r387/r388 set + THE IDX CENSUS SET; every byte
# form from the fork kit source -- grep -F where a literal bracket or
# paren could class) ----
# RE-POINTED (r394b, per the landed r394 NEXT): the r392-era gate
# greped the llm-scaler r30/r31 '[lmcache_connector] _install OK'
# print -- STALE, not on the current serve path (the kit binds via
# the src-override finder BEFORE that legacy print ever fires; the
# r392 AND r394 legs both recorded the identical FAIL with boots
# reaching the full census set). The binding proof is the LMCINIT
# banner:
LMCINST=$(gcount "LMCache initialized for role")
[ "${LMCINST:-0}" -ge 1 ] \
  && echo "R394F_A_LMCINSTALL_OK (the kit BINDING x$LMCINST via the src-override finder -- the LMCINIT binding form; the stale llm-scaler-era print RETIRED, the r392/r394 FAIL class closed)" \
  || { echo "R394F_A_LMCINSTALL: FAIL (no 'LMCache initialized for role' binding banner -- the kit never bound into the serve process)"; GATE_FAIL=$((GATE_FAIL+1)); }
LMCINIT=$(gcount "LMCache initialized for role")
[ "${LMCINIT:-0}" -ge 1 ] \
  && echo "R394F_A_LMCINIT_OK (the engine init x$LMCINIT -- role/version/metadata banner)" \
  || { echo "R394F_A_LMCINIT: FAIL (no init banner)"; GATE_FAIL=$((GATE_FAIL+1)); }
REGN=$(gcount "Registering KV caches")
[ "${REGN:-0}" -ge 1 ] \
  && echo "R394F_A_REGISTER_OK (Registering KV caches x$REGN)" \
  || { echo "R394F_A_REGISTER: FAIL (no register line -- the connector never saw the kv_caches dict)"; GATE_FAIL=$((GATE_FAIL+1)); }
# THE REGISTER CENSUS -- the r392-corrected 11-attn expectation (10
# full_attention QSA layers + the DRAFT attn riding index-share = 11;
# the r392 runner pinned 10 and the register never fired there -- the
# itemsize death came first -- so 11/11 is derived from the census
# correction + the kit source), -F the literal parens
CENSUS=$(docker exec $CNAME grep -Fc "Hybrid register_kv_caches: 11 attn tensors (engine expects 11 layers)" /root/serve_full.log 2>/dev/null)
CENSUS=$(echo "${CENSUS:-0}" | head -1)
echo "register_census_11_lines=$CENSUS (the r392 census correction: 10 full_attention + the draft attn = 11 attn tensors; the dense-lane form was '17 attn tensors (engine expects 17 layers)')" | tee -a "$D/markers.txt"
[ "${CENSUS:-0}" -ge 1 ] \
  && echo "R394F_A_CENSUS_OK (Hybrid register_kv_caches: 11 attn tensors x$CENSUS -- THE CENSUS-CORRECTED REGISTER CENSUS MEASURED LIVE ON THE CONVERGED KIT)" \
  || { echo "R394F_A_CENSUS: FAIL (the 11-tensor census form count='$CENSUS' -- grep the serve log for 'Hybrid register_kv_caches' to read the ACTUAL census; a mismatch = an honest record, the derivation's assumption broken = RED)"; GATE_FAIL=$((GATE_FAIL+1)); }
# THE MAMBA MERGE CENSUS (the kit's own hybrid-mode line, the r392-RECORDED
# LIVE form: attn=11 mamba=31 -- 10 target full_attention + the draft attn;
# 30 GDN + the PLE short_conv)
MBMERGE=$(docker exec $CNAME grep -Fc "LMCache hybrid mode: attn layers=11 mamba layers=31" /root/serve_full.log 2>/dev/null)
MBMERGE=$(echo "${MBMERGE:-0}" | head -1)
echo "mamba_census_lines=$MBMERGE (expect >= 1: attn layers=11 mamba layers=31 -- the r392-recorded live form; the two mamba spec classes walked into ONE merged engine at the SAME padded page, AND the wrapper-group walk classified the full set incl. the draft + PLE riders)" | tee -a "$D/markers.txt"
[ "${MBMERGE:-0}" -ge 1 ] \
  && echo "R394F_A_MAMBA_CENSUS_OK (LMCache hybrid mode: attn layers=11 mamba layers=31 -- THE r392-RECORDED LIVE FORM REPRODUCED ON THE CONVERGED KIT: the r392 leg's 10/30 pin was the stale one, this is the honest census)" \
  || { echo "R394F_A_MAMBA_CENSUS: FAIL (count='$MBMERGE' -- grep 'LMCache hybrid mode' for the actual census; 0 lines = the wrapper-blind r388 failure mode REFIREING = the stale kit, read the manifest/kit-md5 preflight output)"; GATE_FAIL=$((GATE_FAIL+1)); }
# ---- THE IDX CENSUS SET (the r390 third cache class live; the counts
# RE-DERIVED from the r392 bank's recorded bytes: 10 target idx + the
# draft's OWN QSA indexer = 11) ----
IDXC=$(docker exec $CNAME grep -Fc "LMCache compressed idx layers: 11 (third cache class; " /root/serve_full.log 2>/dev/null)
IDXC=$(echo "${IDXC:-0}" | head -1)
echo "idx_walk_census_lines=$IDXC (expect >= 1: 11 compressed idx layers -- the MLAAttentionSpec third class classified BEFORE the Full/Sliding branch; the r392 LIVE form said 11, its 10-pin was form-stale)" | tee -a "$D/markers.txt"
[ "${IDXC:-0}" -ge 1 ] \
  && echo "R394F_A_IDXWALK_OK (LMCache compressed idx layers: 11 x$IDXC -- THE THIRD-CLASS WALK CENSUS: the compressed QSA idx cache classified incl. the draft's own indexer, the r388 wrapper-blind death mode's exact missing observable)" \
  || { echo "R394F_A_IDXWALK: FAIL (the walk census count='$IDXC' -- the idx layers never classified; grep 'LMCache compressed idx layers' for the actual census)"; GATE_FAIL=$((GATE_FAIL+1)); }
IDXREG=$(docker exec $CNAME grep -Fc "QSA idx register: 11 tensors (" /root/serve_full.log 2>/dev/null)
IDXREG=$(echo "${IDXREG:-0}" | head -1)
echo "idx_register_census_lines=$IDXREG (expect >= 1: 11 idx tensors under the index-share law -- ONE block-id space, the QSA pages packed beside the main KV pages)" | tee -a "$D/markers.txt"
[ "${IDXREG:-0}" -ge 1 ] \
  && echo "R394F_A_IDXREG_OK (QSA idx register: 11 tensors x$IDXREG -- THE R390 REGISTER CENSUS: the third cache class wired into the store/retrieve set, the register-tail vacuity guard passed)" \
  || { echo "R394F_A_IDXREG: FAIL (the idx register census count='$IDXREG' -- grep 'QSA idx register' for the actual census; absent with the engine built = the vacuity guard should have fired [find its line])"; GATE_FAIL=$((GATE_FAIL+1)); }
IDXPOOL=$(docker exec $CNAME grep -Fc "QSA idx engine CPU pool scaled " /root/serve_full.log 2>/dev/null)
IDXPOOL=$(echo "${IDXPOOL:-0}" | head -1)
echo "idx_pool_scale_lines=$IDXPOOL (expect >= 1: the dedicated CPU-only sync engine, the FLOORED attn/idx ratio -- the idx horizon >= the attn horizon)" | tee -a "$D/markers.txt"
[ "${IDXPOOL:-0}" -ge 1 ] \
  && echo "R394F_A_IDXPOOL_OK (the idx engine CPU pool scale line x$IDXPOOL -- the third engine built, the attn engine the lookup authority)" \
  || { echo "R394F_A_IDXPOOL: FAIL (no idx pool scale line -- the dedicated engine never built despite the idx classification; read the register window)"; GATE_FAIL=$((GATE_FAIL+1)); }
IDXDTO=$(gcount "QSA idx dtype override")
echo "idx_dtype_override_lines=$IDXDTO (banked, never gated -- fires only when the spec's declared row bytes LIE about the registered tensor dtype; the register census's row_bytes value is the dtype-true record either way)" | tee -a "$D/markers.txt"
# THE DENSE-FALLBACK BANNER GONE (the r388 death signature, pass-by-absence)
DENSEFB=$(gcount "kv_shape=(41, 2, 1024, 1, 256)")
echo "dense_fallback_banner_lines=$DENSEFB (must be 0 -- the r388 metadata fallback form)" | tee -a "$D/markers.txt"
[ "${DENSEFB:-1}" = "0" ] \
  && echo "R394F_A_DENSEFALLBACK_GONE (ZERO r388 dense-fallback banners -- the metadata carries the TRUE hybrid walk, the wrapper-blind signature absent)" \
  || { echo "R394F_A_DENSEFALLBACK: FAIL ($DENSEFB dense-fallback banner lines -- the r388 metadata fallback REFIREING: the walk classified nothing; read the manifest/kit-md5 preflight output)"; GATE_FAIL=$((GATE_FAIL+1)); }
# ---- THE r400 POOL-VIEW WINDOW (capture point 5b -- the register
# site the r394b leg died at; on qwen4 the per-group branch MUST run:
# the HMA pool is never exact [num_blocks 301 PRIME, page_bytes the
# 589981 floor != the 589824 padded page] and the live layout is
# BLOCK-OUTERMOST BLNHC -> every group strides(0) at the pool pitch
# 6,893,568 B -- the strided-window form the r400 fix carries) ----
MBPOOLV=$(docker exec $CNAME grep -Fc "Mamba pool (arc r398 per-group regions): storage " /root/serve_full.log 2>/dev/null)
MBPOOLV=$(echo "${MBPOOLV:-0}" | head -1)
echo "mamba_poolview_lines=$MBPOOLV (expect >= 1: the per-group STRIDED regions record -- carries the 2-view shapes [the 3 GDN groups' byte-identical strided views dedup to ONE + the PLE singleton distinct]; the r400 path live on the pool class the r394b leg died on)" | tee -a "$D/markers.txt"
[ "${MBPOOLV:-0}" -ge 1 ] \
  && echo "R394F_A_POOLVIEW_OK (the per-group regions record x$MBPOOLV -- THE r400 STRIDED PATH LIVE: the register PASSED the exact site the r394b leg died at, the three-form stride law accepted the pool-pitch form)" \
  || { echo "R394F_A_POOLVIEW: FAIL (no per-group regions line -- the register died BEFORE the pool view [read the walk window + $D/lmc_window_cellA.txt] or took the legacy exact branch [impossible on this pool; the LEGACYBRANCH gate below names it])"; GATE_FAIL=$((GATE_FAIL+1)); }
docker exec $CNAME grep -n -F "Mamba pool" /root/serve_full.log > "$D/mamba_poolview_window.txt" 2>/dev/null || true
cat "$D/mamba_poolview_window.txt" 2>/dev/null || true
LEGACYV=$(docker exec $CNAME grep -Fc "Mamba pool: storage " /root/serve_full.log 2>/dev/null)
LEGACYV=$(echo "${LEGACYV:-0}" | head -1)
echo "mamba_legacy_pool_lines=$LEGACYV (must be 0 on this pool -- the exact branch is the dense-GDN lanes' byte-preserved form)" | tee -a "$D/markers.txt"
[ "${LEGACYV:-1}" = "0" ] \
  && echo "R394F_A_LEGACYBRANCH_GONE (ZERO legacy exact-branch pool lines -- the per-group STRIDED path is the one this pool class takes; the dense lanes' byte-identical behavior preserved by the exact gate elsewhere)" \
  || { echo "R394F_A_LEGACYBRANCH: FAIL ($LEGACYV legacy pool lines on the HMA pool -- the exact gate matched a pool it must not [num_blocks*page_bytes == nbytes AND page == padded]: read $D/mamba_poolview_window.txt)"; GATE_FAIL=$((GATE_FAIL+1)); }
# THE r398 + r400 RAISE SETS ALL SILENT (pass-by-absence; every raise
# text carries 'arc r398: ' / 'arc r400: ' -- the INFO regions record
# carries '(arc r398 per-group' with NO colon, so the colon-form
# census counts raises only)
R398RAISE=$(docker exec $CNAME grep -Fc "arc r398: " /root/serve_full.log 2>/dev/null)
R398RAISE=$(echo "${R398RAISE:-0}" | head -1)
[ "${R398RAISE:-1}" = "0" ] \
  && echo "R394F_A_R398_QUIET (ZERO arc r398 raises -- the whole r398 fail-loud set quiet: the padded-page capture, the group tensors, the derived-page cross-check, the page count, AND BOTH seedless refuses [store + load] -- the live store/load paths ride the v136 boundary seeds as designed, never the pool pages)" \
  || { echo "R394F_A_R398RAISE: FAIL ($R398RAISE arc r398 raise lines -- read the raise window; a seedless refuse = a live path hit the pool pages [the seed contract broke]; a walk-capture raise = the walk's padded-page capture missing)"; GATE_FAIL=$((GATE_FAIL+1)); }
R400RAISE=$(docker exec $CNAME grep -Fc "arc r400: " /root/serve_full.log 2>/dev/null)
R400RAISE=$(echo "${R400RAISE:-0}" | head -1)
[ "${R400RAISE:-1}" = "0" ] \
  && echo "R394F_A_R400_QUIET (ZERO arc r400 raises -- the three-form stride law held: the pool-pitch strided window accepted, the span bounds assert + the region bounds assert passed)" \
  || { echo "R394F_A_R400RAISE: FAIL ($R400RAISE arc r400 raise lines -- a stride/bounds form FIRED: read the raise window; the r400 dry-run's forms [ALIAS/IDX_ISOLATION/NONCONTIG/DEDUP] name the class)"; GATE_FAIL=$((GATE_FAIL+1)); }
OLDTWOF=$(docker exec $CNAME grep -Fc "is neither L*psb (" /root/serve_full.log 2>/dev/null)
OLDTWOF=$(echo "${OLDTWOF:-0}" | head -1)
[ "${OLDTWOF:-1}" = "0" ] \
  && echo "R394F_A_OLDSTRIDE_GONE (ZERO old two-form stride-raise texts -- the r394b DEATH SIGNATURE absent from the log: the p74l-era kit text is GONE from this image's bytes, the stale-image refusal proven at the LOG level too)" \
  || { echo "R394F_A_OLDSTRIDE: FAIL ($OLDTWOF lines carrying the r394b death text 'is neither L*psb (' -- the OLD two-form r398 guard FIRED: the p74l kit ran, not the r400 kit [re-read the manifest/kit-md5 preflight output; the installed kit md5 is the pinned truth])"; GATE_FAIL=$((GATE_FAIL+1)); }
# ---- THE r402 SEED-SIZING CENSUS (the fifth fix's live record --
# the needles byte-derived from the kit's own logger line: 31
# mamba layers, the per-chunk true page sum 17399808 B, obj row
# 15432 -> 15104 B/token) ----
SEEDN=$(gcount "arc r402 seed sizing: 31 mamba layers, per-chunk true page sum 17399808 B")
echo "r402_seed_census_lines=$SEEDN (expect >= 2 -- x2 TP ranks; the register-time per-layer measurement ran)" | tee -a "$D/markers.txt"
[ "${SEEDN:-0}" -ge 2 ] \
  && echo "R394F_A_R402CENSUS_OK (the per-layer seed-sizing census x$SEEDN -- the register measured EVERY mamba layer's true bytes: 30 GDN x 573,440 + the PLE 196,608 = 17,399,808 B/chunk, obj row 15,432 -> 15,104 B/token -- the r394c fifth-defect arithmetic LIVE)" \
  || { echo "R394F_A_R402CENSUS: FAIL (the seed-sizing census absent or short -- the r402 measurement never ran on this boot [re-read the kit-md5 preflight] or the layer count changed; read $D/lmc_window_cellA.txt)"; GATE_FAIL=$((GATE_FAIL+1)); }
SEEDMIS=$(gcount "Mamba store seed size mismatch")
[ "${SEEDMIS:-1}" = "0" ] \
  && echo "R394F_A_SEEDMIS_QUIET (ZERO seed-size mismatches -- the r394c fifth-defect signature ABSENT: every mamba store sized against the per-layer true sum; the 232-refusal era closed)" \
  || { echo "R394F_A_SEEDMIS: FAIL ($SEEDMIS seed-size mismatch lines -- the r394c death signature on THIS image: the r402 fix did not land [re-read the kit-md5 preflight] or a NEW layout drift class fired [read the mismatch window])"; GATE_FAIL=$((GATE_FAIL+1)); }
SKIPN=$(gcount "skipping its attn store to keep the two engines consistent")
echo "lockstep_skip_lines=$SKIPN (BANKED, never gated -- 232 on r394c [every refusal's consequence]; 0 expected now that the mamba stores succeed, but a skip WITHOUT a mismatch raise would name a NEW failure class)" | tee -a "$D/markers.txt"
# THE FAIL-LOUD SET -- ALL SILENT (pass-by-absence)
CHUNKF=$(gcount "forcing lmcache chunk_size")
[ "${CHUNKF:-0}" -ge 1 ] \
  && echo "R394F_A_CHUNK_OK (the chunk-size forcing to mamba tokens_per_page x$CHUNKF)" \
  || { echo "R394F_A_CHUNK: FAIL (no forcing line -- the chunk clamp never ran)"; GATE_FAIL=$((GATE_FAIL+1)); }
GEOMRAISE=$(gcount "Mamba groups with differing page geometry")
[ "${GEOMRAISE:-1}" = "0" ] \
  && echo "R394F_A_GEOMETRY_OK (ZERO differing-page-geometry raises -- the max->pad->inject chain held: GDN + PLE one geometry at the walk)" \
  || { echo "R394F_A_GEOMETRY: FAIL ($GEOMRAISE raises -- the r387 derivation BROKE at the boot: the two mamba spec classes reached the walk with different geometry; read the raise window)"; GATE_FAIL=$((GATE_FAIL+1)); }
IDXGEOMRAISE=$(gcount "Compressed idx layers with differing geometry")
[ "${IDXGEOMRAISE:-1}" = "0" ] \
  && echo "R394F_A_IDXGEOM_OK (ZERO idx differing-geometry raises -- the cross-layer idx uniformity held)" \
  || { echo "R394F_A_IDXGEOM: FAIL ($IDXGEOMRAISE raises -- the idx layers reached the walk with differing geometry)"; GATE_FAIL=$((GATE_FAIL+1)); }
# ---- THE ALIGN-MODE ASSERT (the r404 audit law F.3: GDN supports
# ONLY align -- upstream: "GDN does not support the all mode";
# the byte-true args-echo form proven in the r394c bank serve
# logs: 'mamba_cache_mode': 'align') ----
ALIGNA=$(docker exec $CNAME grep -Fc "'mamba_cache_mode': 'align'" /root/serve_full.log 2>/dev/null)
ALIGNA=$(echo "${ALIGNA:-0}" | head -1)
[ "${ALIGNA:-0}" -ge 1 ] \
  && echo "R394F_A_ALIGNMODE_OK (the args echo carries mamba_cache_mode=align -- the upstream-mandated snapshot mode asserted live; the mamba retrieve rides the last-matched-block page per the audit law F.2)" \
  || { echo "R394F_A_ALIGNMODE: FAIL (no 'mamba_cache_mode': 'align' in the args echo -- the serve posture drifted from the mandated align mode)"; GATE_FAIL=$((GATE_FAIL+1)); }
P628=$(gcount "arc p628")
[ "${P628:-1}" = "0" ] \
  && echo "R394F_A_P628_OK (ZERO p628 row-width raises -- BOTH forms quiet: the r396 per-group gate AND the historical whole-pool text; the uniform hd256 attn rows passed the fail-loud gate THE R388 BOOT DIED AT)" \
  || { echo "R394F_A_P628: FAIL ($P628 p628 lines -- a uniform-row gate FIRED: mixed row widths at the attn tensors; read the raise window)"; GATE_FAIL=$((GATE_FAIL+1)); }
# ---- THE r396 PASS-BY-ABSENCE SET (the converged kit's own new
# fail-loud guards -- on qwen4 ALL of them must stay silent: the chunk
# clamp 1024->1152 runs first and 1152 % 1152 == 0 satisfies the LCM
# law, the attn pool view permutes contiguous, and ONE attention
# group means no extras engines exist to go missing) ----
LCMRAISE=$(gcount "arc r396: lmcache chunk_size")
[ "${LCMRAISE:-1}" = "0" ] \
  && echo "R394F_A_LCM_QUIET (ZERO chunk-LCM raises -- the chunk clamp 1024->1152 satisfies chunk % tokens_per_block == 0 on every group; the 440-vs-880 mixed-geometry chunk-shrink class cannot fire)" \
  || { echo "R394F_A_LCM: FAIL ($LCMRAISE chunk-LCM raises -- the clamped chunk is NOT a multiple of a group's block; read the raise window)"; GATE_FAIL=$((GATE_FAIL+1)); }
R43VIEW=$(gcount "arc r396: attn pool view permute is not contiguous")
[ "${R43VIEW:-1}" = "0" ] \
  && echo "R394F_A_R43VIEW_QUIET (ZERO r43 view-guard raises -- the registered pool views permute contiguous, a store's reshape writes the REAL pool not a silent copy)" \
  || { echo "R394F_A_R43VIEW: FAIL ($R43VIEW view-guard raises -- a pool view layout drift; read the raise window)"; GATE_FAIL=$((GATE_FAIL+1)); }
XMISSRAISE=$(gcount "arc r396: extra attention group")
[ "${XMISSRAISE:-1}" = "0" ] \
  && echo "R394F_A_XMISS_QUIET (ZERO extras missing-tensors raises)" \
  || { echo "R394F_A_XMISS: FAIL ($XMISSRAISE extras missing-tensors raises -- an extra group's tensors absent from kv_caches; read the raise window)"; GATE_FAIL=$((GATE_FAIL+1)); }
XVACRAISE=$(gcount "arc r396: extra attention engines built but not all")
[ "${XVACRAISE:-1}" = "0" ] \
  && echo "R394F_A_XVAC_QUIET (ZERO extras vacuity raises)" \
  || { echo "R394F_A_XVAC: FAIL ($XVACRAISE extras vacuity raises -- engines built without their tensors wired; read the raise window)"; GATE_FAIL=$((GATE_FAIL+1)); }
MGROUPDIS=$(gcount "Multi-group attention models do not support layerwise")
echo "multigroup_layerwise_disable_lines=$MGROUPDIS (banked, never gated -- qwen4 carries ONE attention group so the r396 layerwise/blending disable must NOT fire here; its firing would mean the group census changed)" | tee -a "$D/markers.txt"
VACGUARD=$(gcount "arc r390: QSA idx engine built but no idx tensors")
[ "${VACGUARD:-1}" = "0" ] \
  && echo "R394F_A_VACGUARD_QUIET (ZERO vacuity-guard raises -- the idx engine's tensors wired)" \
  || { echo "R394F_A_VACGUARD: FAIL ($VACGUARD vacuity-guard raises -- the engine built but its tensors never registered; read the raise window)"; GATE_FAIL=$((GATE_FAIL+1)); }
RETMIS=$(gcount "QSA idx retrieve mismatch")
[ "${RETMIS:-1}" = "0" ] \
  && echo "R394F_A_RETMIS_QUIET (ZERO retrieve-mismatch raises -- the lockstep invariant held through every retrieval)" \
  || { echo "R394F_A_RETMIS: FAIL ($RETMIS retrieve-mismatch raises -- an attn hit without its idx hit; read the raise window)"; GATE_FAIL=$((GATE_FAIL+1)); }
# ---- THE QWEN4 EXTRAS FACTS (banked, never gated: the r396 per-group
# design's qwen4 record -- ONE attention group -> _attn_extra_groups=[]
# -> NO extras engines; the gemma leg will see SIX groups and BOTH
# facts flip) ----
EXTRASREG=$(docker exec $CNAME grep -Fc "LMCache extra attn register: " /root/serve_full.log 2>/dev/null)
EXTRASREG=$(echo "${EXTRASREG:-0}" | head -1)
echo "extras_register_lines=$EXTRASREG (BANKED, never gated: expect 0 on qwen4 -- the single-attn-group record; nonzero = the group census changed, re-read the assembly)" | tee -a "$D/markers.txt"
EXTRASENG=$(docker exec $CNAME grep -Fc "attn1" /root/serve_full.log 2>/dev/null)
EXTRASENG=$(echo "${EXTRASENG:-0}" | head -1)
echo "extras_engine_id_lines=$EXTRASENG (BANKED, never gated: expect 0 on qwen4 -- no '-attn1' engine ids in the engine banner)" | tee -a "$D/markers.txt"
# (the store-worker read lives POST-CHURN now -- the worker starts
# LAZILY on the first store need, so the banner can post after
# the battery: the r394c leg's banner fired 06:29:06, AFTER the
# post-boot read -- the timing lesson)
PAGEOV=$(gcount "Mamba dtype page override")
echo "mamba_dtype_page_override_lines=$PAGEOV (banked, never gated -- the v136b raw-storage view record; the lmc_window captures it)" | tee -a "$D/markers.txt"
# the EAGLE detection (the spec lane under LMC -- the draft adds NO
# tensor: the :2206 warning, never gated, banked)
EAGLEN=$(gcount "EAGLE detected")
echo "eagle_detect_lines=$EAGLEN (banked, never gated -- the draft-layer detection record under LMC)" | tee -a "$D/markers.txt"
lmc_window_bank "$D/lmc_window_cellA.txt"

# ---- THE GRAPH GATES (the r386 set verbatim -- the posture must hold
# under LMC + the third cache class) ----
GPL=$(gcount "graph posture cudagraph_mode=FULL_DECODE_ONLY")
echo "graph_posture_FULL_lines=$GPL (expect >= 2)" | tee -a "$D/markers.txt"
[ "${GPL:-0}" -ge 2 ] \
  && echo "R394F_A_POSTURE_OK (the graph posture line x$GPL: FULL_DECODE_ONLY held under LMC)" \
  || { echo "R394F_A_POSTURE: FAIL (FULL_DECODE_ONLY posture lines='$GPL' < 2)"; GATE_FAIL=$((GATE_FAIL+1)); }
GPT=$(gcount "(VLLM_XPU_ENABLE_XPU_GRAPH=True)")
[ "${GPT:-0}" -ge 2 ] \
  || { echo "R394F_A_GRAPHTOKEN: FAIL ('$GPT')"; GATE_FAIL=$((GATE_FAIL+1)); }
W13BAN=$(gcount "W13b fused draft decode armed")
echo "w13b_banner_lines=$W13BAN (expect >= 2)" | tee -a "$D/markers.txt"
[ "${W13BAN:-0}" -ge 2 ] \
  && echo "R394F_A_W13B_ARMED_OK (the armed banner x$W13BAN)" \
  || { echo "R394F_A_W13B_ARMED: FAIL (banner lines='$W13BAN' < 2)"; GATE_FAIL=$((GATE_FAIL+1)); }
W13BF=$(gcount "W13b install failed")
[ "${W13BF:-0}" = "0" ] \
  || { echo "R394F_A_W13B_INSTALL: FAIL ('$W13BF')"; GATE_FAIL=$((GATE_FAIL+1)); }
W13BR=$(gcount "W13b: metadata without a relaunch closure")
[ "${W13BR:-0}" = "0" ] \
  || { echo "R394F_A_W13B_REFUSAL: FAIL ('$W13BR')"; GATE_FAIL=$((GATE_FAIL+1)); }
FBFALL=$(gcount "Fused multi-step draft decode is not supported")
echo "fused_fallback_lines_cellA=$FBFALL (must be 0 -- the fused path holds under LMC + the idx engine)" | tee -a "$D/markers.txt"
if [ "${FBFALL:-1}" = "0" ]; then
  echo "R394F_A_FUSEDPATH_OK (ZERO :120 fallback lines under LMC)"
else
  echo "R394F_A_FUSEDPATH: FAIL ($FBFALL fallback lines -- the LMC composition broke the fused path)"; GATE_FAIL=$((GATE_FAIL+1))
fi
SPECAP=$(gcount "Capturing model for speculator")
echo "speculator_capture_lines=$SPECAP (expect >= 2)" | tee -a "$D/markers.txt"
[ "${SPECAP:-0}" -ge 2 ] \
  && echo "R394F_A_SPECCAP_OK (the speculator capture x$SPECAP under LMC)" \
  || { echo "R394F_A_SPECCAP: FAIL ('$SPECAP' < 2)"; GATE_FAIL=$((GATE_FAIL+1)); }
TGTBAR=$(gcount "Capturing CUDA graphs (FULL)")
SPECBARS=$(gcount "Capturing prefill CUDA graphs")
SPECBARS2=$(gcount "Capturing decode CUDA graphs")
echo "capture_bars_cellA: target_FULL_bars=$TGTBAR spec_prefill=$SPECBARS spec_decode=$SPECBARS2" | tee -a "$D/markers.txt"
if [ "${TGTBAR:-0}" -ge 1 ] && [ "${SPECBARS:-0}" -ge 1 ] && [ "${SPECBARS2:-0}" -ge 1 ]; then
  echo "R394F_A_BARS_OK (all three capture surfaces present)"
else
  echo "R394F_A_BARS: FAIL (target='$TGTBAR' prefill='$SPECBARS' decode='$SPECBARS2')"; GATE_FAIL=$((GATE_FAIL+1))
fi
capture_window_bank "$D/capture_window_cellA.txt"

# ---- cell A THE SPEC GATES (the r383/r386 set) ----
AARGS_N=0
for pat in "'speculative_config': {'method': 'mtp'" \
           "'num_speculative_tokens': 3" \
           "'draft_sample_method': 'probabilistic'" \
           "'index_share_for_mtp_iteration': True"; do
  if [ "$(gcount "$pat")" -ge 1 ]; then AARGS_N=$((AARGS_N+1)); fi
done
echo "spec_args_echo_fields=$AARGS_N/4" | tee -a "$D/markers.txt"
[ "$AARGS_N" = "4" ] \
  && echo "R394F_A_ARGS_SPEC_OK (the args echo 4/4)" \
  || { echo "R394F_A_ARGS_SPEC: FAIL ($AARGS_N/4)"; GATE_FAIL=$((GATE_FAIL+1)); }
ECSP=$(gcount "speculative_config=SpeculativeConfig(method='mtp'")
ECNP=$(gcount "num_spec_tokens=3")
if [ "${ECSP:-0}" -ge 1 ] && [ "${ECNP:-0}" -ge 1 ]; then
  echo "R394F_A_ECHO_SPEC_OK (the EngineCore echo pair)"
else
  echo "R394F_A_ECHO_SPEC: FAIL ('$ECSP'/'$ECNP')"; GATE_FAIL=$((GATE_FAIL+1))
fi
DRES=$(gcount "Resolved architecture: Qwen4ExpMTP")
TRES=$(gcount "Resolved architecture: Qwen4MoeForConditionalGeneration")
docker exec $CNAME grep -n -B3 -A8 "Resolved architecture: Qwen4" /root/serve_full.log > "$D/draftload_window_cellA.txt" 2>/dev/null || true
docker exec $CNAME grep -n -B2 -A4 "Overriding draft model max model len" /root/serve_full.log >> "$D/draftload_window_cellA.txt" 2>/dev/null || true
echo "draft_resolution: draft=Qwen4ExpMTP:$DRES target=Qwen4MoeForConditionalGeneration:$TRES" | tee -a "$D/markers.txt"
if [ "${DRES:-0}" = "1" ] && [ "${TRES:-0}" -ge 1 ]; then
  echo "R394F_A_DRAFTRES_OK (the fork's own resolution pair)"
else
  echo "R394F_A_DRAFTRES: FAIL ('$DRES'/'$TRES')"; GATE_FAIL=$((GATE_FAIL+1))
fi
DLEN=$(gcount "Overriding draft model max model len from 1048576 to 262144")
[ "${DLEN:-0}" -ge 1 ] \
  && echo "R394F_A_DRAFTLEN_OK (the draft max-len clamp x$DLEN)" \
  || { echo "R394F_A_DRAFTLEN: FAIL ('$DLEN')"; GATE_FAIL=$((GATE_FAIL+1)); }
KW=$(gcount "Enabling num_speculative_tokens > 1 will run")
[ "${KW:-0}" -ge 1 ] \
  && echo "R394F_A_KWARN_OK (the k>1 warning x$KW)" \
  || { echo "R394F_A_KWARN: FAIL ('$KW')"; GATE_FAIL=$((GATE_FAIL+1)); }
DKW=$(gcount "is enabled but no KV cache group could be identified as the draft model's")
echo "spec_posture_records_cellA: draft_kv_group_warn=$DKW (banked, never gated -- the r383 :2206 class: the draft rides the target groups, adds NO tensor to the register walk)" | tee -a "$D/markers.txt"
# THE KV-TRANSFER-CONFIG ECHO -- THE REPAIRED KVTC (the r388 instrument
# defect fixed: the args echo prints the OBJECT form, never the dict
# form -- the byte shape proven in the r388 bank serve.log)
KVTC=$(gcount "KVTransferConfig(kv_connector='LMCacheConnectorV1'")
[ "${KVTC:-0}" -ge 1 ] \
  && echo "R394F_A_KVTC_OK (the kv-transfer-config OBJECT form in the args echo x$KVTC -- LMCacheConnectorV1 + kv_both + mamba_pool_ratio; the REPAIRED gate form, the r388 dict-form blind spot closed)" \
  || { echo "R394F_A_KVTC: FAIL (no KVTransferConfig(kv_connector='LMCacheConnectorV1' in the args echo -- the LMC_FLAG never reached the CLI)"; GATE_FAIL=$((GATE_FAIL+1)); }

# ---- cell A champion axes (the r383/r386 set) ----
CNONE=$(gcount "CompilationMode.NONE")
[ "${CNONE:-0}" -ge 1 ] \
  || { echo "R394F_A_COMPILE: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${CNONE:-0}" -ge 1 ] && echo "R394F_A_COMPILE_OK (CompilationMode.NONE under LMC)"
DBF=$(gcount "dtype=torch.bfloat16")
[ "${DBF:-0}" -ge 1 ] || { echo "R394F_A_DTYPE: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${DBF:-0}" -ge 1 ] && echo "R394F_A_DTYPE_OK (dtype=torch.bfloat16 x$DBF)"
KVEA=$(gcount "kv_cache_dtype=fp8_e4m3")
[ "${KVEA:-0}" -ge 1 ] || { echo "R394F_A_KVD_ECHO: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${KVEA:-0}" -ge 1 ] && echo "R394F_A_KVD_ECHO_OK (kv_cache_dtype=fp8_e4m3 x$KVEA)"
KVSA=$(gcount "Using fp8_e4m3 data type to store kv cache")
[ "${KVSA:-0}" -ge 1 ] || { echo "R394F_A_KVD_STORE: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${KVSA:-0}" -ge 1 ] && echo "R394F_A_KVD_STORE_OK (the fp8 store line x$KVSA)"
MXTOTA=$(gcount "QSA main-KV cache:")
[ "${MXTOTA:-0}" = "0" ] \
  || { echo "R394F_A_MXOFF: FAIL ($MXTOTA main-KV records)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${MXTOTA:-0}" = "0" ] && echo "R394F_A_MXOFF_OK (ZERO main-KV records)"
QTA=$(gcount "Quantized .* layers of types:")
echo "quantlines_cellA: total_lines=$QTA (must be 0)" | tee -a "$D/markers.txt"
if [ "${QTA:-0}" = "0" ]; then
  echo "R394F_A_QUANTOFF_OK (ZERO Quantized lines)"
else
  echo "R394F_A_QUANTOFF: FAIL ($QTA)"; GATE_FAIL=$((GATE_FAIL+1))
fi
MSD=$(gcount "mamba_ssm_cache_dtype': 'float16'")
MSB=$(gcount "Setting attention block size to 1152 tokens")
MSP=$(gcount "Padding mamba page size by 2.86%")
if [ "${MSD:-0}" -ge 1 ] && [ "${MSB:-0}" -ge 2 ] && [ "${MSP:-0}" -ge 2 ]; then
  echo "R394F_A_MAMBA_OK (mamba dtype + the SPEC-posture geometry 1152/2.86% under LMC)"
else
  echo "R394F_A_MAMBA: FAIL (dtype='$MSD' 1152='$MSB' padding='$MSP' -- the r386 record 1/2/2)"; GATE_FAIL=$((GATE_FAIL+1))
fi
TLG=$(gcount "cache_pages=3932160")
TLB=$(gcount "cache_pages=2097152")
if [ "${TLG:-0}" -ge 1 ] && [ "${TLB:-0}" = "0" ]; then
  echo "R394F_A_LAYERLOG_OK (the 15 GiB tier x$TLG + zero 8 GB defaults)"
else
  echo "R394F_A_LAYERLOG: FAIL ('$TLG'/'$TLB')"; GATE_FAIL=$((GATE_FAIL+1))
fi
IDXA=$(gcount "QSA indexer cache: raw_key=bfloat16 compressed=float8_e4m3fn source=fp8")
IDXAD=$(gcount "QSA indexer cache: raw_key=bfloat16 compressed=bfloat16 source=auto")
docker exec $CNAME grep -n "QSA indexer cache:" /root/serve_full.log > "$D/idx_records_cellA.txt" 2>/dev/null || true
echo "idx_records_cellA: fp8_lines=$IDXA auto_lines=$IDXAD" | tee -a "$D/markers.txt"
if [ "${IDXA:-0}" -ge 1 ] && [ "${IDXAD:-0}" = "0" ]; then
  echo "R394F_A_IDXD_RECORD_OK (the champion idx posture)"
else
  echo "R394F_A_IDXD_RECORD: FAIL ('$IDXA'/'$IDXAD')"; GATE_FAIL=$((GATE_FAIL+1))
fi
IDXW=$(gcount "Unknown vLLM environment variable detected: VLLM_QSA_INDEXER_KV_DTYPE")
[ "${IDXW:-0}" -ge 1 ] || { echo "R394F_A_IDXD_ENVWARN: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${IDXW:-0}" -ge 1 ] && echo "R394F_A_IDXD_ENVWARN_OK (x$IDXW)"

# ---- cell A the process-environ census (the LMC chain + the r386 set) ----
docker exec $CNAME bash -c 'for p in $( (pgrep -f "vllm serve"; pgrep -f EngineCore) | sort -un ); do c=$(cat /proc/$p/comm 2>/dev/null); [ "$c" = bash ] && continue; echo "== pid $p comm=$c"; tr "\0" "\n" < /proc/$p/environ | grep -E "^(VLLM_QSA_INDEXER_KV_DTYPE|VLLM_PLE_CACHE_GB|IEXP_QSA_FUSED_TOPK|IEXP_W13B|VLLM_XPU_ENABLE_XPU_GRAPH|LMCACHE_LOCAL_CPU|LMCACHE_CHUNK_SIZE|LMCACHE_LOG_LEVEL|LMCACHE_MAX_LOCAL_CPU_SIZE)="; done' \
  > "$D/process_env_cellA.txt" 2>&1 || true
cat "$D/process_env_cellA.txt"
PIDSA=$(grep -c "^== pid" "$D/process_env_cellA.txt" 2>/dev/null || true)
PIDSA=$(echo "${PIDSA:-0}" | head -1)
W13BENV=$(grep -c "^IEXP_W13B=1$" "$D/process_env_cellA.txt" 2>/dev/null || true)
W13BENV=$(echo "${W13BENV:-0}" | head -1)
XPUENV=$(grep -c "^VLLM_XPU_ENABLE_XPU_GRAPH=1$" "$D/process_env_cellA.txt" 2>/dev/null || true)
XPUENV=$(echo "${XPUENV:-0}" | head -1)
IDXENVA=$(grep -c "^VLLM_QSA_INDEXER_KV_DTYPE=fp8$" "$D/process_env_cellA.txt" 2>/dev/null || true)
IDXENVA=$(echo "${IDXENVA:-0}" | head -1)
LMCENV1=$(grep -c "^LMCACHE_LOCAL_CPU=True$" "$D/process_env_cellA.txt" 2>/dev/null || true)
LMCENV1=$(echo "${LMCENV1:-0}" | head -1)
LMCENV2=$(grep -c "^LMCACHE_CHUNK_SIZE=1024$" "$D/process_env_cellA.txt" 2>/dev/null || true)
LMCENV2=$(echo "${LMCENV2:-0}" | head -1)
LMCENV3=$(grep -c "^LMCACHE_LOG_LEVEL=INFO$" "$D/process_env_cellA.txt" 2>/dev/null || true)
LMCENV3=$(echo "${LMCENV3:-0}" | head -1)
LMCENV4=$(grep -c "^LMCACHE_MAX_LOCAL_CPU_SIZE=16$" "$D/process_env_cellA.txt" 2>/dev/null || true)
LMCENV4=$(echo "${LMCENV4:-0}" | head -1)
echo "cellA_environ_census: pids=$PIDSA w13b_env=$W13BENV xpu_graph_env=$XPUENV idx_env=$IDXENVA lmc_localcpu=$LMCENV1 lmc_chunk=$LMCENV2 lmc_loglevel=$LMCENV3 lmc_maxcpusize=$LMCENV4" | tee -a "$D/markers.txt"
if [ "${PIDSA:-0}" -ge 1 ] && [ "${W13BENV:-0}" -ge 1 ] && [ "${XPUENV:-0}" -ge 1 ] && [ "${IDXENVA:-0}" -ge 1 ] && [ "${LMCENV1:-0}" -ge 1 ] && [ "${LMCENV2:-0}" -ge 1 ] && [ "${LMCENV3:-0}" -ge 1 ] && [ "${LMCENV4:-0}" -ge 1 ]; then
  echo "R394F_A_ENV_OK ($PIDSA processes censused: IEXP_W13B=1 + VLLM_XPU_ENABLE_XPU_GRAPH=1 + the idx env + THE LMCACHE_* CHAIN present in the serve process environ -- ARC_LMC=1 reached the engine)"
else
  echo "R394F_A_ENV: FAIL (pids='$PIDSA' w13b='$W13BENV' xpu='$XPUENV' idx='$IDXENVA' lmc_localcpu='$LMCENV1' lmc_chunk='$LMCENV2' lmc_loglevel='$LMCENV3' lmc_maxcpusize='$LMCENV4')"; GATE_FAIL=$((GATE_FAIL+1))
fi

docker cp $CNAME:/root/serve_full.log "$D/serve.log" >/dev/null 2>&1 || \
  docker exec $CNAME cat /root/serve_full.log > "$D/serve.log" 2>/dev/null || true
echo "== cell A KV pool arithmetic (bank) =="
kv_pool_capture "$D/serve.log" "$D/kv_pool_cellA.txt"
TOKA=$(kv_tokens "$D/serve.log")
echo "kv_tokens_cellA=${TOKA:-absent} (the r388 LMC-on record 316,888 -- the third cache class is CPU-side, the GPU pool should reproduce it; the A/B delta vs cell B IS the LMC memory cost)" | tee -a "$D/markers.txt"
if [ -n "${TOKA:-}" ] && [ "$TOKA" -ge 250000 ]; then
  echo "R394F_A_POOL_OK (cell A: $TOKA tokens >= the 250,000 floor)"
elif [ -n "${TOKA:-}" ]; then
  echo "R394F_A_POOL: FAIL (cell A: $TOKA < 250,000 -- the LMC composition consumed the KV budget beyond the honest band; read $D/kv_pool_cellA.txt)"; GATE_FAIL=$((GATE_FAIL+1))
else
  echo "R394F_A_POOL: FAIL (no XPU KV cache size line)"; GATE_FAIL=$((GATE_FAIL+1))
fi
# THE CHURN TARGET derivation (pool*5/4 -- the LRU eviction arithmetic
# self-calibrates to the measured pool)
if [ -n "${TOKA:-}" ] && [ "$TOKA" -ge 250000 ]; then
  CHURN_TARGET=$(( TOKA * 5 / 4 ))
  echo "churn_target=pool*5/4=$CHURN_TARGET tokens (the LRU eviction margin)" | tee -a "$D/markers.txt"
fi

# ---- cell A generations (the e2e proof through captured fused draft
# + the LMC store path) ----
text_battery "$D" "$SERVED"
cp "$D/probe.out" "$D/probe_cellA.out" 2>/dev/null || true
cp "$D/probe.sha256" "$D/probe_cellA.sha256" 2>/dev/null || true

# ---- THE WARM RE-HIT PROBE (the native cache-hit integrity) ----
warm_rehit_probe "$D" "$SERVED"

# ---- THE ACCEPTANCE-BATTERY WIDENER (the r394c B_ACCEPT lesson) ----
accept_traffic "$D" "$SERVED" A

# ---- THE ACCEPTANCE GATE (capture point 10: the r383 band; the r384
# determinism law: in-band acceptance = the correctness proof; captured
# BEFORE the churn cell so the band reads the battery's windows, never
# the churn requests') ----
sleep 20
docker exec $CNAME grep -n "SpecDecoding metrics:" /root/serve_full.log > "$D/spec_metrics_cellA.txt" 2>/dev/null || true
docker cp $CNAME:/root/serve_full.log "$D/serve.log" >/dev/null 2>&1 || true
grep -n "SpecDecoding metrics:" "$D/serve.log" >> "$D/spec_metrics_cellA.txt" 2>/dev/null || true
sort -u -o "$D/spec_metrics_cellA.txt" "$D/spec_metrics_cellA.txt"
cat "$D/spec_metrics_cellA.txt"
ACCPARSE_A=$(accept_parse "$D/spec_metrics_cellA.txt")
echo "R394F_A_$ACCPARSE_A" | tee -a "$D/markers.txt"
ACLN_A=$(echo "$ACCPARSE_A" | grep -o "lines=[0-9]*" | cut -d= -f2)
ACAC_A=$(echo "$ACCPARSE_A" | grep -o "accepted=[0-9]*" | cut -d= -f2)
ACRN_A=$(echo "$ACCPARSE_A" | grep -o "rates_n=[0-9]*" | cut -d= -f2)
ACMEAN_A=$(echo "$ACCPARSE_A" | grep -o "mean_len=[0-9.]*" | cut -d= -f2)
ACPOS1_A=$(echo "$ACCPARSE_A" | grep -o "pos1=[0-9.]*" | cut -d= -f2)
BANDOK=1
[ -n "${ACLN_A:-}" ] && [ "${ACLN_A:-0}" -ge 1 ] || BANDOK=0
[ -n "${ACAC_A:-}" ] && [ "${ACAC_A:-0}" -gt 0 ] || BANDOK=0
[ "${ACRN_A:-0}" -ge 3 ] || BANDOK=0
python3 -c 'import sys
ok = 1
try:
    if float(sys.argv[1]) < 2.30: ok = 0
    if float(sys.argv[2]) < 0.75: ok = 0
except (ValueError, IndexError):
    ok = 0
sys.exit(0 if ok else 1)' "${ACMEAN_A:-NA}" "${ACPOS1_A:-NA}" || BANDOK=0
if [ "$BANDOK" = "1" ]; then
  echo "R394F_A_ACCEPT_OK (THE ACCEPTANCE GATE GREEN: lines=$ACLN_A accepted=$ACAC_A rates_n=$ACRN_A mean=$ACMEAN_A pos1=$ACPOS1_A -- IN the r383 band [mean 2.45-2.67, pos1 0.818-0.884]; the r384 law: deterministic under temp-0 -- the LMC path + the third cache class left the draft acceptance UNDISTURBED = the correctness proof; a collapse fails MASSIVELY, these floors never tune)"
else
  echo "R394F_A_ACCEPT: FAIL (lines='${ACLN_A:-absent}' accepted='${ACAC_A:-absent}' rates_n='${ACRN_A:-absent}' mean='${ACMEAN_A:-absent}' pos1='${ACPOS1_A:-absent}' -- a BELOW-BAND value under LMC = the LMC store/retrieve corrupted the draft path = RED; read $D/spec_metrics_cellA.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- THE CHURN-CELL GATE (capture points 6-8: THE LOAD PATH MEASURED
# -- the first actual LMC retrieval on any lane) ----
churn_cell

# ---- THE STORE-WORKER GATE (re-pointed POST-CHURN -- the worker
# starts LAZILY on the first store need; the r394c leg's banner
# fired AFTER the post-boot read [the timing lesson]; the churn
# cell's stores have now certainly fired, CHURNSTORE proved them) ----
STOREW=$(gcount "LMC store worker ACTIVE")
[ "${STOREW:-0}" -ge 1 ] \
  && echo "R394F_A_STOREWORKER_OK (the off-thread store flush x$STOREW -- read POST-CHURN per the r394c lazy-worker timing lesson)" \
  || { echo "R394F_A_STOREWORKER: FAIL (no store-worker line even after the churn stores -- the worker never started; read the store window)"; GATE_FAIL=$((GATE_FAIL+1)); }

# ---- THE r407 SEED-GUARD PASS-BY-ABSENCE (read POST-CHURN with
# the load events: the r394e leg died HERE one second after the
# first load event any lane ever fired -- the r31 fail-loud
# guard's raise text "Mamba seed size N != expected N"; the r407
# fix moved the load-side sizing term to the connector-parked
# register sum, so on THIS image the raise must never fire) ----
SEEDGUARD=$(gcount "Mamba seed size")
[ "${SEEDGUARD:-1}" = "0" ] \
  && echo "R394F_A_SEEDGUARD_QUIET (ZERO 'Mamba seed size' raises post-churn -- the r394e death signature ABSENT: the load-side expected-seed derivation reads the connector-parked r402 register sum, the loaded seeds sized right, the workers SURVIVED the load -- the seventh defect closed live)" \
  || { echo "R394F_A_SEEDGUARD: FAIL ($SEEDGUARD 'Mamba seed size' raise lines -- the r394e death class REFIREING: the seed expectation still disagrees with the stored seed [re-read the kit-md5 preflight: the pinned kit is the r407 bytes] or a NEW sizing drift fired; read the raise window + $D/load_event_lines.txt)"; GATE_FAIL=$((GATE_FAIL+1)); }

# ---- THE MIXED-SOURCE ARM (capture point 8b: local + external in ONE
# request -- the #4247 corruption class probed on the fork kit) ----
churn_cell_mixed

# the fused-selection + throughput records (bank)
FUSEDN=$(gcount "_qsa_topk_expand")
echo "R394F_A_FUSED_KERNEL_LINES=${FUSEDN:-0}" | tee -a "$D/markers.txt"
docker exec $CNAME grep -n "Avg generation throughput" /root/serve_full.log > "$D/throughput_cellA.txt" 2>/dev/null || true
docker stats --no-stream $CNAME > "$D/ctr_stats_cellA.txt" 2>/dev/null || true
docker cp $CNAME:/root/serve_full.log "$D/serveA_final.log" >/dev/null 2>&1 || true

# ===================== CELL B: the r386 cell-A posture VERBATIM (LMC-off) =====================
echo "R394F_CELLB_BEGIN (the r386 cell-A posture VERBATIM: ARC_SPEC=3 + ARC_SPEC_INDEX_SHARE=1 + IEXP_W13B=1 + ARC_GRAPH=1, ARC_LMC=0 -- the A/B axis is LMC ONLY)"
docker rm -f $CNAME >/dev/null 2>&1
free -g > "$D/ram_between_cells.txt" 2>/dev/null || true
env ARC_IMAGE=$IMG ARC_NAME=$CNAME \
    ARC_MODEL=$MODELM ARC_SERVED=$SERVED \
    ARC_TEXTONLY=1 ARC_SPEC=3 ARC_SPEC_INDEX_SHARE=1 ARC_GRAPH=1 ARC_LMC=0 \
    IEXP_W13B=1 \
    ARC_PLE_NVME=$PLE \
    ARC_PLE_CACHE_GB=$CACHE_GB \
    ARC_QSA_FUSED=1 \
    ARC_INDEXER_KV_DTYPE=fp8 \
    ARC_KVDTYPE=fp8_e4m3 \
    bash $R/serve_arc_b70.sh > "$D/bootB.txt" 2>&1
grep -q "ARC_SERVE_P7 textonly=1 compile=graph topk=fused plecache=15g idxdtype=fp8" "$D/bootB.txt" \
  || { echo "R394F_B_P7LINE: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_P7 textonly=1 compile=graph topk=fused plecache=15g idxdtype=fp8" "$D/bootB.txt" \
  && echo "R394F_B_P7LINE_OK (bootB: compile=graph)"
grep -q "ARC_SERVE_LAUNCHED .*graph=1 spec=3 gmu=" "$D/bootB.txt" \
  || { echo "R394F_B_LAUNCH: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED .*graph=1 spec=3 gmu=" "$D/bootB.txt" \
  && echo "R394F_B_LAUNCH_OK (bootB: graph=1 spec=3 -- the r386 cell-A posture verbatim)"
grep -q "ARC_SERVE_LAUNCHED .*quant=<config-driven> qcfg= graph=1" "$D/bootB.txt" \
  || { echo "R394F_B_QCFG_BOOT: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED .*quant=<config-driven> qcfg= graph=1" "$D/bootB.txt" \
  && echo "R394F_B_QCFG_BOOT_OK (the unset-quant posture on the control)"
grep -q "ARC_SERVE_SKIN family=qwen4" "$D/bootB.txt" \
  || { echo "R394F_B_SKIN: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
grep -q "ARC_SERVE_LAUNCHED" "$D/bootB.txt" \
  || { echo "R394F_B_LAUNCH: FAIL (no launch echo)"; GATE_FAIL=$((GATE_FAIL+1)); }

if boot_wait "cellB_spec_graph_lmcoff"; then
  echo "R394F_B_BOOT_OK (cell B health-200 -- the r386 cell-A posture: the LMC-off control) $(date -u +%H:%M:%SZ)"
else
  echo "R394F_B_BOOT: FAIL (cell B did not reach health -- the r386-posture control failed: a NON-LMC regression, read $D/bootB.txt) $(date -u +%H:%M:%SZ)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if curl -sf -m 10 http://127.0.0.1:8000/v1/models | grep -q "$SERVED"; then
  echo "R394F_B_IDENTITY_OK"
else
  echo "R394F_B_IDENTITY: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi
docker cp $CNAME:/root/serve_full.log "$D/serveB.log" >/dev/null 2>&1 || \
  docker exec $CNAME cat /root/serve_full.log > "$D/serveB.log" 2>/dev/null || true

# ---- cell B THE LMC-ABSENCE PROOFS (the knob-off identity -- the
# repaired KVTIB + the idx census lines) ----
REGNB=$(grep -c "Registering KV caches" "$D/serveB.log" 2>/dev/null || true)
REGNB=$(echo "${REGNB:-0}" | head -1)
echo "register_lines_cellB=$REGNB (must be 0 -- the knob-off proof)" | tee -a "$D/markers.txt"
[ "${REGNB:-1}" = "0" ] \
  && echo "R394F_B_LMC_ABSENT_OK (ZERO Registering lines -- no connector under ARC_LMC=0)" \
  || { echo "R394F_B_LMC_ABSENT: FAIL ($REGNB register lines on the LMC-off cell)"; GATE_FAIL=$((GATE_FAIL+1)); }
HYBIB=$(grep -c "LMCache hybrid mode" "$D/serveB.log" 2>/dev/null || true)
HYBIB=$(echo "${HYBIB:-0}" | head -1)
[ "${HYBIB:-1}" = "0" ] \
  || { echo "R394F_B_LMC_ABSENT: FAIL ($HYBIB hybrid-mode lines on the LMC-off cell)"; GATE_FAIL=$((GATE_FAIL+1)); }
# THE REPAIRED KVTIB (the r388 instrument defect fixed: the test line
# now carries its closing bracket -- the r388 '[' exit-2 FALSE FAIL
# class closed; the substance was GREEN on the r388 banked bytes)
KVTIB=$(grep -c "LMCacheConnectorV1" "$D/serveB.log" 2>/dev/null || true)
KVTIB=$(echo "${KVTIB:-0}" | head -1)
[ "${KVTIB:-1}" = "0" ] \
  || { echo "R394F_B_LMC_ABSENT: FAIL ($KVTIB LMCacheConnectorV1 lines on the LMC-off cell)"; GATE_FAIL=$((GATE_FAIL+1)); }
# the idx census lines -- ABSENT on the control (the whole third-class
# surface lives inside the connector)
IDXWALKB=$(grep -c "LMCache compressed idx layers" "$D/serveB.log" 2>/dev/null || true)
IDXWALKB=$(echo "${IDXWALKB:-0}" | head -1)
[ "${IDXWALKB:-1}" = "0" ] \
  || { echo "R394F_B_LMC_ABSENT: FAIL ($IDXWALKB idx-walk census lines on the LMC-off cell)"; GATE_FAIL=$((GATE_FAIL+1)); }
IDXREGB=$(grep -c "QSA idx register" "$D/serveB.log" 2>/dev/null || true)
IDXREGB=$(echo "${IDXREGB:-0}" | head -1)
[ "${IDXREGB:-1}" = "0" ] \
  || { echo "R394F_B_LMC_ABSENT: FAIL ($IDXREGB idx register census lines on the LMC-off cell)"; GATE_FAIL=$((GATE_FAIL+1)); }
LOADEVB=$(grep -c "LMCache load event" "$D/serveB.log" 2>/dev/null || true)
LOADEVB=$(echo "${LOADEVB:-0}" | head -1)
[ "${LOADEVB:-1}" = "0" ] \
  || { echo "R394F_B_LMC_ABSENT: FAIL ($LOADEVB load-event lines on the LMC-off cell)"; GATE_FAIL=$((GATE_FAIL+1)); }
STOREWB=$(grep -c "LMC store worker ACTIVE" "$D/serveB.log" 2>/dev/null || true)
STOREWB=$(echo "${STOREWB:-0}" | head -1)
[ "${STOREWB:-1}" = "0" ] \
  && echo "R394F_B_LMC_ABSENT_OK (no connector, no hybrid-mode, no idx census lines, no load events, no LMCacheConnectorV1, no store worker -- the knob-off identity proven with the REPAIRED KVTIB form)" \
  || { echo "R394F_B_LMC_ABSENT: FAIL ($STOREWB store-worker lines on the LMC-off cell)"; GATE_FAIL=$((GATE_FAIL+1)); }
ALIGNB=$(grep -c "'mamba_cache_mode': 'align'" "$D/serveB.log" 2>/dev/null || true)
ALIGNB=$(echo "${ALIGNB:-0}" | head -1)
[ "${ALIGNB:-0}" -ge 1 ] \
  && echo "R394F_B_ALIGNMODE_OK (the control cell's args echo carries mamba_cache_mode=align too -- the A/B axis is LMC ONLY, the mamba mode identical)" \
  || { echo "R394F_B_ALIGNMODE: FAIL (the control's args echo lost the align mode -- the posture drifted)"; GATE_FAIL=$((GATE_FAIL+1)); }

# ---- cell B the r386 records reproduced (the graph-cell gate set) ----
W13BB=$(grep -c "W13b fused draft decode armed" "$D/serveB.log" 2>/dev/null || true)
W13BB=$(echo "${W13BB:-0}" | head -1)
echo "w13b_banner_lines_cellB=$W13BB (expect >= 2 -- the r386 record)" | tee -a "$D/markers.txt"
[ "${W13BB:-0}" -ge 2 ] \
  && echo "R394F_B_W13B_OK (the armed banner x$W13BB -- the r386 record reproduced)" \
  || { echo "R394F_B_W13B: FAIL ('$W13BB' < 2)"; GATE_FAIL=$((GATE_FAIL+1)); }
FBFB=$(grep -c "Fused multi-step draft decode is not supported" "$D/serveB.log" 2>/dev/null || true)
FBFB=$(echo "${FBFB:-0}" | head -1)
echo "fused_fallback_lines_cellB=$FBFB (must be 0 -- the r386 cell-A record)" | tee -a "$D/markers.txt"
if [ "${FBFB:-1}" = "0" ]; then
  echo "R394F_B_FUSEDPATH_OK (ZERO fallback lines -- the r386 fused posture reproduced)"
else
  echo "R394F_B_FUSEDPATH: FAIL ($FBFB fallback lines -- the control cell lost the fused path)"; GATE_FAIL=$((GATE_FAIL+1))
fi
SPECAPB=$(grep -c "Capturing model for speculator" "$D/serveB.log" 2>/dev/null || true)
SPECAPB=$(echo "${SPECAPB:-0}" | head -1)
echo "speculator_capture_lines_cellB=$SPECAPB (expect >= 2 -- the r386 record)" | tee -a "$D/markers.txt"
[ "${SPECAPB:-0}" -ge 2 ] \
  && echo "R394F_B_SPECCAP_OK (the speculator capture x$SPECAPB)" \
  || { echo "R394F_B_SPECCAP: FAIL ('$SPECAPB' < 2)"; GATE_FAIL=$((GATE_FAIL+1)); }
GPLB=$(grep -c "graph posture cudagraph_mode=FULL_DECODE_ONLY" "$D/serveB.log" 2>/dev/null || true)
GPLB=$(echo "${GPLB:-0}" | head -1)
[ "${GPLB:-0}" -ge 2 ] \
  && echo "R394F_B_POSTURE_OK (the FULL posture line x$GPLB)" \
  || { echo "R394F_B_POSTURE: FAIL ('$GPLB' < 2)"; GATE_FAIL=$((GATE_FAIL+1)); }

# ---- cell B the spec gates (the r386 BARGS_N single-name form: ONE
# name at init, increment, and test -- the as-run r386 self-reference
# lesson; -F the composed-JSON literals) ----
BARGS_N=0
for pat in "'speculative_config': {'method': 'mtp'" \
           "'num_speculative_tokens': 3" \
           "'draft_sample_method': 'probabilistic'" \
           "'index_share_for_mtp_iteration': True"; do
  if [ "$(grep -c -F "$pat" "$D/serveB.log" 2>/dev/null || true)" -ge 1 ]; then BARGS_N=$((BARGS_N+1)); fi
done
echo "spec_args_echo_fields_cellB=$BARGS_N/4" | tee -a "$D/markers.txt"
[ "$BARGS_N" = "4" ] \
  && echo "R394F_B_ARGS_SPEC_OK (4/4 -- the composed CLI JSON on the control)" \
  || { echo "R394F_B_ARGS_SPEC: FAIL ($BARGS_N/4)"; GATE_FAIL=$((GATE_FAIL+1)); }

# ---- cell B the champion axes (the r386 set) ----
KVEB=$(grep -c "kv_cache_dtype=fp8_e4m3" "$D/serveB.log" 2>/dev/null || true)
KVEB=$(echo "${KVEB:-0}" | head -1)
[ "${KVEB:-0}" -ge 1 ] || { echo "R394F_B_KVD_ECHO: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
KVS=$(grep -c "Using fp8_e4m3 data type to store kv cache" "$D/serveB.log" 2>/dev/null || true)
[ "${KVS:-0}" -ge 1 ] || { echo "R394F_B_KVD_STORE: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
QTB=$(grep -c "Quantized .* layers of types:" "$D/serveB.log" 2>/dev/null || true)
[ "${QTB:-0}" = "0" ] || { echo "R394F_B_QUANTOFF: FAIL ($QTB)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${QTB:-0}" = "0" ] && echo "R394F_B_QUANTOFF_OK (ZERO Quantized lines)"
MXB=$(grep -c "QSA main-KV cache:" "$D/serveB.log" 2>/dev/null || true)
[ "${MXB:-0}" = "0" ] || { echo "R394F_B_MXOFF: FAIL ($MXB)"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${MXB:-0}" = "0" ] && echo "R394F_B_MXOFF_OK (ZERO main-KV records)"
MSBB=$(grep -c "Setting attention block size to 1152 tokens" "$D/serveB.log" 2>/dev/null || true)
[ "${MSBB:-0}" -ge 2 ] || { echo "R394F_B_MAMBA: FAIL (1152 lines='$MSBB')"; GATE_FAIL=$((GATE_FAIL+1)); }
[ "${MSBB:-0}" -ge 2 ] && echo "R394F_B_MAMBA_OK (the spec geometry 1152 reproduced)"
TLGB=$(grep -c "cache_pages=3932160" "$D/serveB.log" 2>/dev/null || true)
[ "${TLGB:-0}" -ge 1 ] || { echo "R394F_B_LAYERLOG: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }
IDXB=$(grep -c "QSA indexer cache: raw_key=bfloat16 compressed=float8_e4m3fn source=fp8" "$D/serveB.log" 2>/dev/null || true)
[ "${IDXB:-0}" -ge 1 ] || { echo "R394F_B_IDXD: FAIL"; GATE_FAIL=$((GATE_FAIL+1)); }

# cell B the environ census (the LMC chain MUST be absent -- the knob-off
# proof at the process level)
docker exec $CNAME bash -c 'for p in $( (pgrep -f "vllm serve"; pgrep -f EngineCore) | sort -un ); do c=$(cat /proc/$p/comm 2>/dev/null); [ "$c" = bash ] && continue; echo "== pid $p comm=$c"; tr "\0" "\n" < /proc/$p/environ | grep -E "^(VLLM_QSA_INDEXER_KV_DTYPE|IEXP_W13B|VLLM_XPU_ENABLE_XPU_GRAPH|LMCACHE_LOCAL_CPU|LMCACHE_CHUNK_SIZE)="; done' \
  > "$D/process_env_cellB.txt" 2>&1 || true
PIDSB=$(grep -c "^== pid" "$D/process_env_cellB.txt" 2>/dev/null || true)
PIDSB=$(echo "${PIDSB:-0}" | head -1)
LMCENVB=$(grep -c "^LMCACHE_" "$D/process_env_cellB.txt" 2>/dev/null || true)
LMCENVB=$(echo "${LMCENVB:-0}" | head -1)
IDXENVB=$(grep -c "^VLLM_QSA_INDEXER_KV_DTYPE=fp8$" "$D/process_env_cellB.txt" 2>/dev/null || true)
IDXENVB=$(echo "${IDXENVB:-0}" | head -1)
echo "cellB_environ_census: pids=$PIDSB lmc_env_lines=$LMCENVB idx_env=$IDXENVB" | tee -a "$D/markers.txt"
if [ "${PIDSB:-0}" -ge 1 ] && [ "${LMCENVB:-1}" = "0" ] && [ "${IDXENVB:-0}" -ge 1 ]; then
  echo "R394F_B_ENV_OK ($PIDSB processes censused: ZERO LMCACHE_* lines -- the knob-off proof at the process level + the idx env present)"
else
  echo "R394F_B_ENV: FAIL (pids='$PIDSB' lmc='$LMCENVB' idx='$IDXENVB')"; GATE_FAIL=$((GATE_FAIL+1))
fi

echo "== cell B KV pool arithmetic (bank) =="
kv_pool_capture "$D/serveB.log" "$D/kv_pool_cellB.txt"
TOKB=$(kv_tokens "$D/serveB.log")
echo "kv_tokens_cellB=${TOKB:-absent} (the r386/r388 LMC-off record 323,205 -- the A/B delta IS the LMC memory cost)" | tee -a "$D/markers.txt"
if [ -n "${TOKB:-}" ] && [ "$TOKB" -ge 250000 ]; then
  echo "R394F_B_POOL_OK (cell B: $TOKB tokens >= the 250,000 floor; the r386 record 323,205)"
elif [ -n "${TOKB:-}" ]; then
  echo "R394F_B_POOL: FAIL (cell B: $TOKB < 250,000 -- the control drifted from the r386 record)"; GATE_FAIL=$((GATE_FAIL+1))
else
  echo "R394F_B_POOL: FAIL (no XPU KV cache size line)"; GATE_FAIL=$((GATE_FAIL+1))
fi

text_battery "$D" "$SERVED"
cp "$D/probe.out" "$D/probe_cellB.out" 2>/dev/null || true
cp "$D/probe.sha256" "$D/probe_cellB.sha256" 2>/dev/null || true

# ---- THE ACCEPTANCE-BATTERY WIDENER (the r394c B_ACCEPT lesson:
# the same 24-prompt traffic on the control so BOTH cells read a
# real sample -- the A/B axis stays LMC ONLY) ----
accept_traffic "$D" "$SERVED" B

# cell B the acceptance record + THE BAND
sleep 20
docker exec $CNAME grep -n "SpecDecoding metrics:" /root/serve_full.log > "$D/spec_metrics_cellB.txt" 2>/dev/null || true
grep -n "SpecDecoding metrics:" "$D/serveB.log" >> "$D/spec_metrics_cellB.txt" 2>/dev/null || true
sort -u -o "$D/spec_metrics_cellB.txt" "$D/spec_metrics_cellB.txt"
cat "$D/spec_metrics_cellB.txt"
ACCPARSE_B=$(accept_parse "$D/spec_metrics_cellB.txt")
echo "R394F_B_$ACCPARSE_B" | tee -a "$D/markers.txt"
ACLN_B=$(echo "$ACCPARSE_B" | grep -o "lines=[0-9]*" | cut -d= -f2)
ACAC_B=$(echo "$ACCPARSE_B" | grep -o "accepted=[0-9]*" | cut -d= -f2)
ACRN_B=$(echo "$ACCPARSE_B" | grep -o "rates_n=[0-9]*" | cut -d= -f2)
ACMEAN_B=$(echo "$ACCPARSE_B" | grep -o "mean_len=[0-9.]*" | cut -d= -f2)
ACPOS1_B=$(echo "$ACCPARSE_B" | grep -o "pos1=[0-9.]*" | cut -d= -f2)
BANDBOK=1
[ -n "${ACLN_B:-}" ] && [ "${ACLN_B:-0}" -ge 1 ] || BANDBOK=0
[ -n "${ACAC_B:-}" ] && [ "${ACAC_B:-0}" -gt 0 ] || BANDBOK=0
[ "${ACRN_B:-0}" -ge 3 ] || BANDBOK=0
python3 -c 'import sys
ok = 1
try:
    if float(sys.argv[1]) < 2.30: ok = 0
    if float(sys.argv[2]) < 0.75: ok = 0
except (ValueError, IndexError):
    ok = 0
sys.exit(0 if ok else 1)' "${ACMEAN_B:-NA}" "${ACPOS1_B:-NA}" || BANDBOK=0
if [ "$BANDBOK" = "1" ]; then
  echo "R394F_B_ACCEPT_OK (the control-cell acceptance IN the band: lines=$ACLN_B accepted=$ACAC_B rates_n=$ACRN_B mean=$ACMEAN_B pos1=$ACPOS1_B)"
else
  echo "R394F_B_ACCEPT: FAIL (lines='${ACLN_B:-absent}' accepted='${ACAC_B:-absent}' rates_n='${ACRN_B:-absent}' mean='${ACMEAN_B:-absent}' pos1='${ACPOS1_B:-absent}')"; GATE_FAIL=$((GATE_FAIL+1))
fi
docker exec $CNAME grep -n "Avg generation throughput" /root/serve_full.log > "$D/throughput_cellB.txt" 2>/dev/null || true
docker stats --no-stream $CNAME > "$D/ctr_stats_cellB.txt" 2>/dev/null || true

# ---- THE A/B RECORD (the pool delta + the churn record + identity
# never a gate -- the cross-cell pair is the LMC-neutrality record) ----
if [ -s "$D/probe_cellB.out" ] && [ -s "$D/probe_cellA.out" ]; then
  {
    echo "== LMC RE-LEG A/B (cell A: +ARC_LMC=1 on the CONVERGED kit p74p vs cell B: the r386 cell-A posture verbatim), 3 prompts =="
    diff <(grep "^PROMPT_FULL" "$D/probe_cellA.out") <(grep "^PROMPT_FULL" "$D/probe_cellB.out") \
      && echo "COMPARE: BYTE-IDENTICAL generations on all 3 prompts across LMC-on and LMC-off -- LMC CHANGES NOTHING (the strongest neutrality signal, deterministic per the r384 law)" \
      || echo "COMPARE: DIVERGED (the LMC-on vs LMC-off divergence record; identity is never a gate; the P7.8 faces measure quality)"
    echo "kv_tokens cellA(LMC)=${TOKA:-absent} cellB(LMC-off)=${TOKB:-absent}"
    if [ -n "${TOKA:-}" ] && [ -n "${TOKB:-}" ]; then
      echo "ab_pool_delta=$((TOKA - TOKB)) tokens (cell A minus cell B -- THE LMC MEMORY COST: the r388 record -6,317)"
    fi
    echo "acceptance cellA: $ACCPARSE_A"
    echo "acceptance cellB: $ACCPARSE_B"
    echo "register census: cellA=Hybrid register_kv_caches: 11 attn tensors x$CENSUS + LMCache compressed idx layers: 11 x$IDXC + QSA idx register: 11 tensors x$IDXREG (the r392 census correction 11/31/11) / cellB register lines=$REGNB"
    echo "extras facts: register_lines=${EXTRASREG:-NA} engine_id_lines=${EXTRASENG:-NA} (expect 0/0 -- the qwen4 single-attn-group record)"
    echo "churn cell: cum=${CHURN_CUM:-NA} tokens (target $CHURN_TARGET) store_lines=${STORES1:-NA} load_events_pre_pass2=${LOADS0:-NA} load_events_post_pass2=${LOADS2:-NA} seed_guard_raises=${SEEDGUARD:-NA}"
    echo "mixed arm: churn_cum=${MIX_CUM:-NA} mix1_loads=${MIX1_LOADS:-NA} mix2_loads=${MIX2_LOADS:-NA} arithmetic pass2_attn=${PASS2_ATTN:-NA} mix2_attn=${MIX2_ATTN:-NA} mix1_attn=${MIX1_ATTN:-NA} (the mask-depth law)"
    P1W=$(grep -m1 "^PROMPT_FULL" "$D/probe_cellA.out" 2>/dev/null || true)
    P2W=$(grep -m1 "^WARM_FULL" "$D/probe_warm.out" 2>/dev/null || true)
    if [ -n "$P1W" ] && [ "$P1W" = "PROMPT_FULL${P2W#WARM_FULL}" ]; then
      echo "warm-rehit: BYTE-IDENTICAL (the native cache-hit path left the cold generation unchanged -- the N2/N4-class integrity law)"
    else
      echo "warm-rehit: see leg.log + $D/probe_warm.out + $D/lmc_hit_lines.txt (the as-run gate record)"
    fi
    P1C_R=$(grep -m1 "^CHURN1_FULL" "$D/churn_pass1.out" 2>/dev/null || true)
    P2C_R=$(grep -m1 "^CHURN2_FULL" "$D/churn_pass2.out" 2>/dev/null || true)
    if [ -n "$P1C_R" ] && [ "$P1C_R" = "CHURN1_FULL${P2C_R#CHURN2_FULL}" ]; then
      echo "churn-pass2: BYTE-IDENTICAL (the LMC-served pass-2 generation == the native-path pass-1 record -- the churn cell's correctness proof)"
    else
      echo "churn-pass2: see $D/churn_pass1.out + $D/churn_pass2.out + $D/load_event_lines.txt (the as-run churn-cell gate record)"
    fi
    P1C_MXR=$(grep -m1 "^CHURN1_FULL" "$D/churn_pass1.out" 2>/dev/null || true)
    P2C_MXR=$(grep -m1 "^MIX2_FULL" "$D/mix2_pass.out" 2>/dev/null || true)
    if [ -n "$P1C_MXR" ] && [ "$P1C_MXR" = "CHURN1_FULL${P2C_MXR#MIX2_FULL}" ]; then
      echo "mixed-pass: BYTE-IDENTICAL (the local+external mixed assembly reproduced the native computation exactly -- the #4247 class closed on the fork kit)"
    else
      echo "mixed-pass: see $D/mix1_pass.out + $D/mix2_pass.out + $D/mix_load_events.txt (the as-run mixed-arm gate record)"
    fi
  } > "$D/ab_compare.txt" 2>&1
  cat "$D/ab_compare.txt"
fi
[ -n "${TOKA:-}" ] && [ -n "${TOKB:-}" ] \
  && echo "ab_pool_delta=$((TOKA - TOKB)) tokens (A=$TOKA LMC vs B=$TOKB LMC-off; the LMC memory cost record) -- the r388 record -6,317" | tee -a "$D/markers.txt"

docker rm -f $CNAME >/dev/null 2>&1
free -g > "$D/ram_after.txt" 2>/dev/null || true

TBA=$(grep -c "Traceback (most recent call last)" "$D/serveA_final.log" 2>/dev/null || true)
TBA=$(echo "${TBA:-0}" | head -1)
[ "$TBA" = "0" ] || { echo "R394F_A_TRACEBACK: FAIL ($TBA in cell A serve log -- the LMC register window is the re-leg's surface)"; GATE_FAIL=$((GATE_FAIL+1)); }
TBB=$(grep -c "Traceback (most recent call last)" "$D/serveB.log" 2>/dev/null || true)
TBB=$(echo "${TBB:-0}" | head -1)
[ "$TBB" = "0" ] || { echo "R394F_B_TRACEBACK: FAIL ($TBB in cell B serveB.log)"; GATE_FAIL=$((GATE_FAIL+1)); }

# ---- the RAM-budget gate ----
dmesg 2>/dev/null | awk -v t0="$KM" \
  '{ s = $1; gsub(/[][]/, "", s); if ((s + 0) >= (t0 + 0)) print }' \
  | grep -iE "out of memory|oom-kill|oom_reaper|killed process" \
  > "$D/oom_scan.txt" || true
OOMN=$(wc -l < "$D/oom_scan.txt")
echo "oom_lines=$OOMN" >> "$D/markers.txt" 2>/dev/null || true
echo "RAM: oom_lines=$OOMN"
if [ "$OOMN" = "0" ]; then
  echo "R394F_RAM_OK (zero oom/kill lines at/after the leg mark)"
else
  echo "R394F_RAM: FAIL ($OOMN oom/kill lines)"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- kernel health ----
if khealth "$D" "$KM" "lmc_releg_ab"; then
  echo "R394F_KHEALTH_OK"
else
  echo "R394F_KHEALTH: FAIL"; GATE_FAIL=$((GATE_FAIL+1))
fi

# ---- verdict (the EXIT trap restores W14 -- r262 blocks until healthy) ----
if [ "$GATE_FAIL" = "0" ]; then
  echo "R394F_LMC_VERDICT GREEN GATE_FAIL=0 CELL_A=lmc_tokens_${TOKA:-NA}_mean_${ACMEAN_A:-NA}_pos1_${ACPOS1_A:-NA} CELL_B=lmcoff_tokens_${TOKB:-NA}_mean_${ACMEAN_B:-NA}_pos1_${ACPOS1_B:-NA} CHURN=cum_${CHURN_CUM:-NA}_loads_${LOADS2:-NA}_pre_${LOADS0:-NA}_seedguard_${SEEDGUARD:-NA} MIX=churn_${MIX_CUM:-NA}_m1loads_${MIX1_LOADS:-NA}_m2loads_${MIX2_LOADS:-NA}_arith_${PASS2_ATTN:-NA}-${MIX2_ATTN:-NA}-${MIX1_ATTN:-NA}$( [ -n "${TOKA:-}" ] && [ -n "${TOKB:-}" ] && echo _lmc_cost_delta_$((TOKA - TOKB)) ) $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "R394F_NEXT: the GREEN close-out (pull, bank, VERDICT + SHA256SUMS + born-redaction [the serve logs carry the mq_connect_ip class] + the docs re-tells with the span law + the freeze chain + instruments + the banking PR) -- THE DECISIVE LEG'S DELIVERABLES: THE LOAD PATH SURVIVED ITS FIRST FULL SERVING (the seed guard quiet, the load events fired, the workers lived, the pass-2 record CARRIES the KNOWN ANSWER 1400, the score-level identity contract held, the churn cell GREEN end-to-end) + THE MIXED-SOURCE ASSEMBLY GREEN (MIX1 + MIX2 loads, the mask-depth arithmetic, the ANSWER carried) + every r394e gate green (the 11/31/11 censuses, the idx register, the dedicated engines, the per-group STRIDED regions record, the r398/r400 raise sets quiet, the qwen4 extras facts banked 0/0) + the pool cost re-recorded -- then the per-lane LMC matrix per the all-MX-and-FP8 lane directive (fp8/mxfp8/mxfp4/mxk8v4 -- the r405+r407 fixes dtype-general so every lane inherits them), then the dense qwen3.8 churn-cell load proof (the zero-ring expectation), then the NEW gemma LMC leg (the excluded-layer register census + the gemma skin law), then the multimodal + compile-lane rungs, P7.8 the faces battery, P7.8b the professionalization sweep (the 2026-12-10 directive), P7.9 cert (the WIDENED all-models precondition), P7.10 the docs-currency final phase (the LAST phase)"
else
  echo "R394F_LMC_VERDICT RED GATE_FAIL=$GATE_FAIL CELL_A=lmc_tokens_${TOKA:-NA}_loads_${LOADS2:-NA}_MIX_m1_${MIX1_LOADS:-NA}_m2_${MIX2_LOADS:-NA} CELL_B=lmcoff_tokens_${TOKB:-NA} $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "R394F_NEXT: read $D/serve.log + $D/serveA_final.log + $D/serveB.log + $D/bootA.txt + $D/bootB.txt + $D/lmc_window_cellA.txt + $D/load_event_lines.txt + $D/load_event_all.txt + $D/churn_cum.txt + $D/mix_churn_cum.txt + $D/mix1_pass.out + $D/mix2_pass.out + $D/markers.txt, fix boot-loud, re-leg (the honest record; the capture points name the class)"
fi
