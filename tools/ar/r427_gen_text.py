"""r427 -- the narrative constants for the DEGENERATE-RATE RESOLUTION leg (the
runner header + banner + NEXT lines, the overlay pins block, the mx proof
preflight, and the ship's own header texts). Every long shell line rides the
column-0 ``+`` continuation idiom through ``J`` (the plus_law); every byte
here is r427-authored, never a retype of carried r426 prose -- the r426
history citations that appear are deliberate and stay lowercase.
"""

import r425_make_runner as prev

J = prev.J

HEAD_A = r"""# r427_degrate_mxrt_p74t.sh -- THE r427 DEGENERATE-RATE RESOLUTION LEG ON p74t
# (cell C + the battery v2 + THE MX CENSUS), ONE verdict. DERIVED, NEVER
# HAND-EDITED: the output of tools/ar/r427_make_runner.py over the tracked
# r426 runner (md5 @@SRC_MD5@@) -- the derivation diff ships at
# tools/ar/r427_overlays/DERIVATION-r427_degrate_mxrt_p74t.sh.diff
#
# CELL C -- the r426 cell-C leg carried VERBATIM (the r423 gates + the FM
# census + the fix-round reader laws + the warm trigger + the chunk-plan
# gate) with the r427 changes:
#   1. THE DEGENERATE-RATE RESOLUTION BATTERY (v2): the r426 verdict's own
#      honest FAIL was a small-population cross-read (2-of-11 loaded
#      degenerate vs 0-of-10 native); the count monopoly is RETIRED. v2
#      grows the Fisher population to 17+17 (10+10 greedy + 6+6 sampled)
#      and adds THE ISOLATION ARM (R*L = the same probe KV loaded four
#      more times vs R*N = the same prompt native four more times).
#      Contract ladder, first match: UNREADABLE / SIGNATURE-BROKEN /
#      ISOLATION-CONVICTED (4/4 loaded degenerate, 0/4 native) /
#      BROKEN-DEGENERATE-RATE (the one-sided hypergeometric p < 0.05) /
#      ORACLE-UNSTABLE / HELD-KNOWN / BROKEN-INFERIOR / HELD-NONINF --
#      only HELD-* is green. The r426 pair classifier rides BYTE-IDENTICAL
#      (one grading scale); the two r426 degenerate texts (the L4 greedy +
#      the LS2 sampled) are the cross-boot REPRO terms (RECORDED).
#   2. THE MX REGISTRY (the r409b consumer-side hunt, the idx + mamba
#      tiers): the r427 overlay = the r424 vehicle + THE IDX/MAMBA
#      ROUND-TRIP REGISTRY at the two connectors the r424 scope law named.
#      THE OBJECT LAW (the in-image lmcache 0.5.6 source): every object a
#      connector sees is ONE chunk and the load returns the STORED object
#      itself with its chunk start -- so the whole-object byte digest at
#      store is a valid identity oracle at load (hit), the chunk start a
#      valid key-lineage term (pos) and the pass-1 arm flag a valid
#      armed-lineage term (p1n, gated on the FIRST external load alone).
#      Eight gates (R427_C_MX*); NEVER a pinned object count and NEVER a
#      global p1n equality.
#   3. CELL F RETIRED (GREEN in the r426 bank: the oracle convicted
#      nondeterministic at the source, the robust majority 1400 on every
#      population) -- the battery's own 21 natives carry the control.
#   4. THE MX PROOF joins the preflight: three offline CPU proofs gate the
#      vehicles BEFORE the W14 stop (a REFUSAL = the shipped bytes, no
#      boot happened).
#   5. THE LAUNCH-CHAIN HARDENING (the attempt-1 record, banked at
#      results/2026-12-14-p77-r427-degrate-mxrt/leg/attempt1): ONE stray
#      quote on the mx proof command swallowed the host lines after it --
#      W14 was never stopped, the arc server died on the port W14 owns,
#      and every cell measured W14's engine while the leg only COUNTED a
#      failed identity gate. Two gates are now HARD (exit 1; the EXIT trap
#      restores W14): the W14 stop is VERIFIED (no radiance-test process +
#      no listener on host port 8000) and the identity responder must be
#      this leg's own live EngineCore. The quote law rides the generator
#      (quote_law) and the selftest convicts the attempt-1 bytes.
# W14 is restored CLEAN at close-out (the EXIT trap; never left on an
# arc image).
#
# THE RECIPE:
#   ARC_RIG=<user>@<rig-host> tools/ar/r427_ship_degrate.sh
#   ssh <user>@<rig-host> '@@LAUNCH@@' < /dev/null
#
"""

HEAD_B = """#   (poll /root/build/p77_r427_degrate_mxrt/leg.log for R427_DEGRATE_VERDICT)
#
"""

BEGIN = J(r'''echo "R427_LMC_BEGIN $(date -u +%Y-%m-%dT%H:%M:%SZ) image=$IMG
+ cellC=$MODELM+ARC_SPEC=3+ARC_SPEC_INDEX_SHARE=1
+ +IEXP_W13B=1+ARC_GRAPH=1+ARC_LMC=1+ARC_PD_LMCDIAG_DET(the-r420-probe+the-r424-round-trip-registry
+ +the-r427-idx-mamba-registry:instance-attr-wrap)
+ kv=fp8_e4m3 idx=fp8 bank=$D PROBE_CAP=$PROBE_CAP (THE r427 DEGENERATE-RATE RESOLUTION LEG ON p74t: CELL C = the r426
+ cell-C leg carried VERBATIM [the r423 gates + the FM census + the fix-round reader laws + the warm trigger + the
+ chunk-plan gate] + the r427 changes [THE BATTERY v2: the Fisher population 17+17 + THE ISOLATION ARM + the contract
+ ladder; THE MX REGISTRY: the idx + mamba round-trip gates at their connector seams under THE OBJECT LAW] -- cell F
+ retired, GREEN in the r426 bank; ONE verdict; THREE offline proof preflights gate the vehicles BEFORE the boot)"''')

NEXT_GREEN = J(r'''  echo "R427_NEXT: the GREEN close-out through THE GATED LANDING TOOL (pull, bank, VERDICT +
+ SHA256SUMS + born-redaction [the serve logs carry the address classes -- the STAGED leak_sweep re-run is
+ the arbiter] + the bank-time two-reader recounts [rt_lines / rt_map / the bound + arm files / r421_lines /
+ fm_capture_lines / the chunk windows + load term / the battery v2 census + oracle + records + the 42 raw
+ responses / the mx census: the 42 window files + mx_census.txt + the whole-log mx_boot line] + the docs
+ re-tells with the span law + the freeze chain) -- THE LEG'S DELIVERABLES: THE DEGENERATE-RATE RESOLUTION
+ [the battery v2: 17+17 Fisher + the isolation arm, the contract ladder's verdict -- the r426 honest FAIL
+ resolved as the small-population noise its verdict named OR convicted as a real loaded-side class] + THE MX
+ CENSUS [the idx + mamba round trip at the connector seams: identity hit / key lineage pos / the armed
+ lineage on the FIRST external load] + cell C's carried verdicts [the round-trip + lineage + the MTP
+ discriminator + the r421 gates + the FM census] -- then the frozen-snapshot compare -> the EXTHR
+ window-accounting capture point + the MIX1 CPU-LRU class (armed: mix1_probe.json) -> the per-lane LMC
+ matrix (fp8 / mxfp8 / mxfp4 / mxk8v4) -> the dense qwen3.8 churn-cell load proof -> the NEW gemma LMC leg
+ -> the multimodal + compile-lane rungs -> P7.8 the faces battery (the pre-upgrade baseline) -> P8.0-P8.6
+ the v0.33.0 base upgrade -> P7.8b the professionalization sweep -> P7.9 cert (the WIDENED all-models
+ precondition, ON THE UPGRADED BASE) -> P7.10 the docs-currency final phase (the LAST phase)"''')

NEXT_RED = J(r'''  echo "R427_NEXT: read the corpora FIRST -- $D/mxproof.txt [the mx registry's preflight proof] +
+ $D/rtproof.txt [the rt registry's preflight proof] + $D/probeproof.txt [the vehicle preflight proof] +
+ $D/markers.txt [the r421_boot_census + fmwrap_seat + r421_census + fm_census + fmreg_census + unreg_census
+ + the mtp marks + the discriminator + rep_guard + rt_census + the rt_drain / rt_lineage lines + churn_class
+ [the RECORDED pair covariate] + the chunk_gate + chunk_load lines + the warm_trigger lines + bat_mark + the
+ battery_sig / oracle / battery_verdict lines + the r43_presence_c record + the cellC_record + the mx_census
+ / mx_boot / mx_gate lines + the R427_C_MX* lines + R427_MX_END + r427_hypotheses] + $D/rt_lines.txt +
+ $D/rt_map.txt + $D/rt_line_lo.txt + $D/rt_line_hi.txt + $D/rt_arm_lo.txt + $D/rt_arm_hi.txt +
+ $D/r421_lines.txt + $D/fm_capture_lines.txt + $D/serveC_final.log + $D/serveC_afterbat.log + $D/bootC.txt
+ + $D/chunkwin/ [pre.txt + win.txt] + $D/chunk_load.txt + $D/bat/ [census.txt + oracle.txt + records.txt +
+ manifest.txt + marks.txt + payloads.txt + the .out records + the raw _resp.json responses + win/ (the 42
+ window logs)] + $D/mx_census.txt + $D/churn_pass1.out + $D/churn_pass2.out + $D/load_event_lines.txt +
+ $D/ram_*.txt + $D/w14_restore.log -- the honest decomposition: an MXPROOF / RTPROOF / PROBEPROOF REFUSAL
+ = the shipped bytes (fix + re-ship, no boot happened); a HARD STOP [R427_W14_STOP: FAIL = W14 still running
+ or host port 8000 still held after the stop; R427_C_IDENTITY: FAIL = the port's responder is not this leg's
+ own live EngineCore] ends the leg BEFORE the verdict line, the trap restored W14 -- the launch-chain class
+ [read the leg log tail + $D/bootC.txt + $D/serveC_final.log; fix the chain, re-leg]; the RTCOUNT / RTMISS /
+ RTLINE FAILs = the r425 record [read rt_census + rt_map + the lineage states]; the churn_class line = the
+ RECORDED pair covariate
+ (THE ROBUST CONTRACT is R427_BAT_CONTRACT); the R427_A_P1WINDOW FAIL = the warm trigger did not flush
+ [pre=EXACT at the interlock census: the accounting still closes; win DRIFT = a plan violation -- read
+ $D/chunkwin/win.txt]; the R427_A_CHUNKLOAD FAIL = a load event off the k-set (read $D/chunk_load.txt); the
+ R427_BAT_* FAILs = the battery's own decomposition [UNREADABLE = a record missing/unparseable;
+ SIGNATURE-BROKEN = a pass ran outside its mode; ISOLATION-CONVICTED = the R*L repeats degenerate 4/4
+ loaded and 0/4 native -- a deterministic loaded-content class; BROKEN-DEGENERATE-RATE = the loaded-side
+ enrichment real at p < 0.05 over 17+17; ORACLE-UNSTABLE = no coherent native record; BROKEN-INFERIOR =
+ the loaded known-rate under native by > 0.15; HELD-* = green]; the R427_C_MX* FAILs = the mx census's own
+ decomposition [MXWRAP = the registry seat died or a capture raised; MXARM = no ARMED store at a tier;
+ MXLOAD = miss>0 [the wrong-object class at idx/mamba] or an empty loaded pass; MXPOS = posm>0 [the
+ key-lineage class] or posk=0 [UNREADABLE on this leg]; MXP1 = the FIRST external load returned bytes whose
+ store lay outside the armed pass-1 window; MXNAT = a native pass loaded an external object; MXVAC = only
+ all-zero objects matched; MXWINDOWS = a window file missing] -- read $D/mx_census.txt; the MTPACC / FM2 /
+ FM3 / SEEDDROP / SEEDGUARD / EXTHR / traceback / RAM / KHEALTH classes carry the r425/r423 records; a boot
+ death = the overlay/mount class or the r421 fail-loud raise, fix, re-leg (the honest record)"''')

# the pins block: replaces the r426 OVERLAY_DET + OVERLAY_DET_MD5 pair (the
# r424 vehicle) -- the r427 vehicle in the bind seat, its derivation source
# pinned beside it, the mx proof's own pin; every md5 a generator-derived
# token, never typed here
PINS_BLOCK = r'''OVERLAY_DET=$R/r427/r427_mxrt_probe_det.py  # the cell-C FM2/FM3
                        # probe overlay + THE r424 ROUND-TRIP
                        # REGISTRY + THE r427 IDX/MAMBA REGISTRY
                        # (DERIVED by tools/ar/
                        # r427_mxrt_block.py from the committed
                        # r424 vehicle, md5-gated: its committed
                        # bytes + ONE blank line + the appended
                        # registry block; the P0c prefix law
                        # asserted by the maker; container-layer
                        # bind, the image bytes never touched)
OVERLAY_DET_MD5=@@MXRT_MD5@@
R424_DET=$R/r424/r424_rt_probe_det.py  # the r427 overlay's DERIVATION
                        # SOURCE, shipped beside it: the mx proof
                        # mounts both for the prefix law; the r420
                        # + r424 proofs ran GREEN over the r427
                        # vehicle BEFORE the ship (banked at
                        # preflight_mx/)
R424_DET_MD5=@@R424_MD5@@
MXPROOF=$R/r427/r427_mxproof.py  # the mx registry's offline CPU
                      # proof (the same transient recipe -- NO
                      # engine boot, NO GPU; the registry proven
                      # on the image's own torch over the
                      # installed kit adapter's two connector
                      # classes BEFORE the live leg)
MXPROOF_MD5=@@MXPROOF_MD5@@
'''

# the r427 mx proof preflight: seated BEFORE the W14 stop (every proof
# refuses before any engine byte moves); the docker command is the r424
# proof block's own form with the mounts + arguments swapped -- its
# SP=.../LD_LIBRARY_PATH prefix is derived from the r420 block's bytes by
# the generator, never retyped
MXPROOF_BLOCK_HEAD = r'''# ---- THE r427 MX PROOF PREFLIGHT (the idx/mamba registry's own offline
# CPU proof: the same transient class -- docker run --rm --network none,
# NO engine boot, NO GPU; its FAIL is a REFUSAL: no live leg on a registry
# the census cannot read. The docker block below is the r424 proof
# preflight's OWN bytes re-derived by the generator [the r427 overlay +
# its r424 derivation source + the installed adapter's md5 mounted beside
# it, the script + proof names swapped] -- the same quoting form: the
# single-quoted command ENDS on the last md5 argument, the host redirect
# sits on the continued line) ----
MXMD=$(md5sum "$MXPROOF" 2>/dev/null | cut -d' ' -f1)
if [ "$MXMD" != "$MXPROOF_MD5" ]; then
  echo "R427_MXPROOF: REFUSED (mx proof=$MXMD want=$MXPROOF_MD5 -- ship tools/ar/r427_mxproof.py to $R/r427/
+ first, md5-verified, in its own ssh call)"; exit 1
fi
R4MD=$(md5sum "$R424_DET" 2>/dev/null | cut -d' ' -f1)
if [ "$R4MD" != "$R424_DET_MD5" ]; then
  echo "R427_MXPROOF: REFUSED (the r424 derivation source=$R4MD want=$R424_DET_MD5 -- ship
+ tools/ar/r424_overlays/r424_rt_probe_det.py to $R/r424/ first, md5-verified; the mx proof mounts it for the
+ prefix law)"; exit 1
fi
'''

# the docker command (token @@MX_PREFIX@@ = the r420 proof block's own
# SP=.../export LD_LIBRARY_PATH=... prefix, extracted from the body).
# THE QUOTE LAW (the attempt-1 record): the single-quoted command OPENS on
# the 'SP= line and CLOSES on the last md5 argument's own quote -- the
# line ends OUTSIDE the single quotes and the host redirect follows on the
# continued line. The attempt-1 form carried ONE stray trailing quote after
# the adapter md5; it re-opened the single-quote segment and swallowed every
# host line through the next apostrophe (the OK echo, `docker stop
# radiance-test`, the STOPPED echo). The generator's quote_law counts the
# quotes on every proof command line (the attempt-1 line: 7, odd; this
# line: 6, even) and the selftest executes the block under a stubbed docker.
MXPROOF_BLOCK_DOCKER = J(r'''docker run --rm --network none \
  -v "$MXPROOF":/tmp/mx.py:ro \
  -v "$OVERLAY_DET":/tmp/ov.py:ro \
  -v "$R424_DET":/tmp/r424.py:ro \
  --entrypoint /bin/bash "$IMG" -c \
  '@@MX_PREFIX@@ /opt/venv/bin/python /tmp/mx.py --overlay /tmp/ov.py --overlay-md5 '"$OVERLAY_DET_MD5"'
+ --r424 /tmp/r424.py --r424-md5 '"$R424_DET_MD5"'
+ --adapter $SP/vllm_gaudi/xpu/patches/lmcint/vllm_v1_adapter.py --adapter-md5 '"$KIT_MD5" \
  > "$D/mxproof.txt" 2>&1 || true
''')

MXPROOF_BLOCK_TAIL = r'''tail -3 "$D/mxproof.txt" 2>/dev/null || true
if grep -q "^R427_MXPROOF_OK" "$D/mxproof.txt" 2>/dev/null; then
  echo "R427_MXPROOF_OK (the mx registry's offline CPU proof GREEN on this image's own bytes + the shipped
+ overlay + its committed r424 source + the installed kit adapter -- the store + load line forms in the
+ census form, the HIT arm [stored-object == retrieved-object at both connector seats], the miss arm, the
+ zero-row law, the batched delegation, the deferred install, the capture-failure law [an RT-FAIL line, never
+ a raised engine]; the full run banked at $D/mxproof.txt)"
else
  echo "R427_MXPROOF: REFUSED (the mx proof did not reach R427_MXPROOF_OK -- read $D/mxproof.txt; NO live
+ leg on a registry the census cannot read: a deterministic FAIL convicts the shipped bytes [fix + re-ship],
+ a RAM-class death shows as the allocation error [re-run after free -g])"; exit 1
fi

'''

# THE LAUNCH-CHAIN HARDENING (the attempt-1 record, banked at
# results/2026-12-14-p77-r427-degrate-mxrt/leg/attempt1): ONE stray single
# quote on the mx proof command line swallowed the host lines that followed
# it into the container-side script -- the host never ran its OK echo,
# `docker stop radiance-test` or the STOPPED echo; W14 kept host port 8000,
# the arc server died on "Address already in use", W14's own health-200
# answered boot_wait, the identity gate FAILED and the leg only COUNTED it:
# every cell measured W14's engine. Two gates are now HARD (exit 1; the EXIT
# trap at the top of the runner restores W14): the W14 stop is VERIFIED (no
# radiance-test process AND no listener on host port 8000), and the identity
# responder must be THIS leg's own live EngineCore at THIS leg's identity.
# The static quote law rides the generator (r427_gen_splice.quote_law);
# the selftest's ARM F executes every proof block under a stubbed docker and
# convicts the banked attempt-1 bytes.
W14_STOP_BLOCK = J(r'''# ---- W14 stop (owns host port 8000; stopped, never killed) ----
# VERIFIED r427 (the attempt-1 record): a stop whose host lines a quoting
# defect swallowed left W14 serving port 8000 -- the arc server died on
# "Address already in use" and every cell measured W14's engine. The stop
# is a GATE: the leg STOPS unless radiance-test is gone AND host port 8000
# has no listener (the EXIT trap restores W14).
docker stop radiance-test
if docker ps --format '{{.Names}}' | grep -qx radiance-test; then
  echo "R427_W14_STOP: FAIL (radiance-test still running after docker stop -- never boot the arc server
+ beside the port owner; the leg STOPS HERE, the trap restores W14)"; exit 1
fi
command -v ss >/dev/null 2>&1 \
  || { echo "R427_W14_STOP: FAIL (ss absent -- the host port gate cannot read; never boot blind; the leg
+ STOPS HERE, the trap restores W14)"; exit 1; }
if ss -ltn 2>/dev/null | grep -qE ':8000[[:space:]]'; then
  echo "R427_W14_STOP: FAIL (host port 8000 still has a listener after the W14 stop -- an unknown server owns
+ the port; never boot beside it; the leg STOPS HERE, the trap restores W14)"; exit 1
fi
echo "R427_W14_STOPPED $(date -u +%H:%M:%SZ) (verified: no radiance-test process, host port 8000 unbound)"
''')

IDENTITY_BLOCK = J(r'''# r427: THE IDENTITY GATE IS A HARD STOP (the attempt-1 record): W14's own
# health-200 answered boot_wait while the arc server lay dead on "Address
# already in use" -- this gate FAILED and the leg merely COUNTED it: every
# cell measured W14's engine. The responder on host port 8000 must be THIS
# leg's identity AND this leg's own live EngineCore; anything else stops
# the leg (the EXIT trap restores W14).
if curl -sf -m 10 http://127.0.0.1:8000/v1/models | grep -q "$SERVED" \
   && docker exec $CNAME pgrep -f EngineCore >/dev/null 2>&1; then
  echo "R427_C_IDENTITY_OK (the responder on host port 8000 is $CNAME's own
+ live EngineCore at the identity $SERVED)"
else
  echo "R427_C_IDENTITY: FAIL (the responder on host port 8000 is NOT this leg's
+ own live EngineCore at the identity $SERVED -- ANOTHER SERVER OWNS THE PORT or
+ the engine died; every cell would measure the wrong engine; the leg STOPS HERE,
+ the trap restores W14; read $D/bootC.txt + $D/serveC_final.log)"; exit 1
fi
''')

SHIP_INTRO = r"""# r427_ship_degrate.sh -- ship the r427 DEGENERATE-RATE RESOLUTION leg
# tool set to the rig. NO image, NO engine bytes: the p74t image is BUILT
# and in place (r422, PR #409); this ship moves only the leg's own
# instruments:
"""

# the r427 vehicles lead the bullet list; the r424 overlay's role changed
# (the r427 overlay's derivation source + the mx proof's second mount), so
# its bullet is re-authored rather than extracted
SHIP_MX_BULLETS = r"""#   - the r427 probe overlay (tools/ar/r427_overlays/
#     r427_mxrt_probe_det.py: DERIVED by tools/ar/r427_mxrt_block.py from
#     the committed r424 vehicle -- its bytes BYTE-IDENTICAL + ONE blank
#     line + THE IDX/MAMBA ROUND-TRIP REGISTRY BLOCK at the
#     QSAIdxPageConnector + MambaPageConnector transfer seats; the P0c
#     prefix law asserted by the maker) -- container-layer bind, the
#     image bytes never touched
#   - the mx registry's offline CPU proof (r427_mxproof.py: the same
#     transient recipe -- docker run --rm --network none, NO engine boot,
#     NO GPU -- the registry on the image's own torch over the installed
#     kit adapter's two connector classes: the line forms, the HIT arm,
#     the miss arm, the zero-row law, the batched delegation, the
#     deferred install, the capture-failure law; it prints ITS OWN
#     R427_MXPROOF_OK marker, which the runner greps by that name; a
#     FAIL = REFUSAL, no live leg on an unreadable registry)
#   - the r424 probe overlay (tools/ar/r424_overlays/r424_rt_probe_det.py
#     -- the r427 overlay's DERIVATION SOURCE, shipped beside it: the mx
#     proof mounts both for the prefix law; the r420 + r424 proofs ran
#     GREEN over the r427 vehicle BEFORE this ship, banked at
#     preflight_mx/)
"""

SHIP_RUNNER_BULLET = r"""#   - the derived runner (r427_degrate_mxrt_p74t.sh, the r426 derivation:
#     the r426 cell-C leg VERBATIM [the churn cell + the r421 slot-plan
#     gates + the FM census + the round-trip census under the fix-round
#     reader laws + the warm trigger + the chunk-plan gate] + THE BATTERY
#     v2 [the Fisher population 17+17 + THE ISOLATION ARM + the contract
#     ladder] + THE MX CENSUS [the idx + mamba round-trip gates at their
#     connector seams under THE OBJECT LAW] -- cell F retired, GREEN in
#     the r426 bank; ONE verdict)
"""

SHIP_DERIVED = r"""# DERIVED, NEVER HAND-EDITED: this file too is the output of
# tools/ar/r427_make_runner.py (over the tracked r426 ship tool, md5
# @@SHIP_SRC_MD5@@) -- the runner md5 pin below is computed from the
# EMITTED runner bytes, never typed; the derivation diff ships at
# tools/ar/r427_overlays/DERIVATION-r427_ship_degrate.sh.diff
"""

SHIP_BANNER = J(r'''echo "== r427 degenerate-rate ship (the r427 vehicle [the r420 probe + the r424 round-trip registry
+ + the r427 idx/mamba registry + the r416 control + the THREE offline proofs] + the r426 cell-C leg carried
+ + THE BATTERY v2 + THE MX CENSUS -- cell F retired, GREEN in the r426 bank)"''')

# the ship's md5-ok line (replaces the r426 ship's 5-files line; the two
# r427 vehicles join the list in the ship's own check order)
SHIP_MD5_OK = J(r'''echo "R427_SHIP_MD5_OK (7 files: the r427 overlay $MXOVERLAY_MD5 + the mx proof $MXPROOF_MD5
+ + the r424 overlay $OVERLAY_MD5 + the r416 control $R416_MD5 + the r420 proof $PROOF_MD5 + the rt proof
+ $RTPROOF_MD5 + the runner $RUNNER_MD5)"''')

# the hard-stop note under the ship's launch block (the attempt-1 record: a
# swallowed host chain ran the whole leg on the WRONG engine -- the leg now
# STOPS at the W14 stop or the identity gate, before any cell)
SHIP_HARDSTOP = r"""#   (a HARD STOP -- R427_W14_STOP: FAIL [W14 still running or host port
#   8000 still held after the stop] or R427_C_IDENTITY: FAIL [the port's
#   responder is not this leg's own live EngineCore] -- ends the leg
#   BEFORE the verdict line; the leg log's last line is the trap's
#   W14_RESTORE rc=; fix the chain, re-leg)
"""
