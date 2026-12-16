R421_HOOK=$(gcount "wheel hook core <- patches.sched_kv_config_handoff OK")
R421_WRAP=$(gcount "arc r421: generate_scheduler_kv_cache_config wrapped")
R421_WALK_TOT=$(gcount "LMCache scheduler walk source=")
R421_WALK=$(gcount "LMCache scheduler walk source=handoff (fa_gidx=[1-9][0-9]* fa_gidxs=\[[1-9][0-9]*\] idx_layers=11)")
R421_WALK_EC=$(gcount "^(EngineCore pid=[0-9]*) .*LMCache scheduler walk source=")
R421_SRCFALL=$(gcount "LMCache scheduler walk source=scheduler-config")
R421_HM_OK=$(gcount "LMCache hybrid mode: attn layers=11 mamba layers=31 (fa_gidx=[1-9][0-9]* fa_gidxs=\[[1-9][0-9]*\] ")
R421_HM_BAD=$(gcount "fa_gidx=0 fa_gidxs=\[\]")
R421_IDX11=$(gcount "LMCache compressed idx layers: 11 ")
R421_IDX22=$(gcount "LMCache compressed idx layers: 22 ")
R421_RAISE=$(gcount "arc r421: LMCache scheduler-role walk classified")
R421_HKFAIL=$(gcount "wheel hook .* FAILED")
R421_ATTRFAIL=$(gcount "arc r421: sched_kv_config_handoff could not attach")
docker exec $CNAME grep -E "arc r421: |LMCache scheduler walk source|LMCache hybrid mode|LMCache compressed idx layers|ArcXpuPlatform: .*wheel hook" /root/serve_full.log > "$D/r421_lines.txt" 2>/dev/null || true
R421_WALK_FA=$(sed -n "s/.*LMCache scheduler walk source=handoff (fa_gidx=\([1-9][0-9]*\).*/\1/p" "$D/r421_lines.txt" 2>/dev/null | head -1)
R421_HM_FA=$(sed -n "s/.*LMCache hybrid mode: attn layers=11 mamba layers=31 (fa_gidx=\([1-9][0-9]*\).*/\1/p" "$D/r421_lines.txt" 2>/dev/null | head -1)
echo "r421_census hook_ok=$R421_HOOK wrap=$R421_WRAP walk=$R421_WALK walk_total=$R421_WALK_TOT walk_enginecore=$R421_WALK_EC source_fallback=$R421_SRCFALL hybrid_ok=$R421_HM_OK hybrid_prefix=$R421_HM_BAD idx11=$R421_IDX11 idx22=$R421_IDX22 raise=$R421_RAISE hook_failed=$R421_HKFAIL attach_failed=$R421_ATTRFAIL walk_fa=$R421_WALK_FA hm_fa=$R421_HM_FA lines=$(wc -l < "$D/r421_lines.txt" 2>/dev/null || echo 0)" | tee -a "$D/markers.txt"
if [ "${R421_HOOK:-0}" -ge 1 ] && [ "${R421_WRAP:-0}" -ge 1 ]; then
  echo "R430_C_R421HOOK_OK (the r421 hook ARMED: the platform wheel-hook OK line x$R421_HOOK + the wrap printed x$R421_WRAP -- the worker-config handoff is installed on this engine)"
else
  echo "R430_C_R421HOOK: FAIL (hook_ok=${R421_HOOK:-NA} wrap=${R421_WRAP:-NA} hook_failed=${R421_HKFAIL:-NA} attach_failed=${R421_ATTRFAIL:-NA} -- the r421 hook is NOT armed: zero = the _WHEEL_HOOKS entry or the hook file never loaded [the kit-md5 preflight names which]; a FAILED line = the patch raised at install = the unhooked flatten LIVE = RED)"; GATE_FAIL=$((GATE_FAIL+1))
fi
if [ "${R421_WALK_TOT:-0}" = "1" ] && [ "${R421_WALK:-0}" = "1" ] && [ "${R421_WALK_EC:-0}" = "1" ] && [ "${R421_HM_OK:-0}" = "3" ] && [ "${R421_IDX11:-0}" = "3" ] && [ -n "${R421_WALK_FA:-}" ] && [ "${R421_WALK_FA:-}" = "${R421_HM_FA:-}" ]; then
  echo "R430_C_R421WALK_OK (THE r421 FIX AT THE LIVE SEAM: the scheduler-role walk read the worker-config handoff -- walk source=handoff, fa_gidx=$R421_WALK_FA [the lane's own full-attention group index -- the kv-cache group list is page-size ordered, so the index is LANE GEOMETRY (fp8/mxfp8 5, mxk8v4 6), never pinned; cross-checked EQUAL to the hybrid sibling's own fa_gidx], idx_layers=11 -- exactly once, in the EngineCore; the hybrid + idx sibling lines in their fixed shapes x$R421_HM_OK / x$R421_IDX11 [two workers + the EngineCore])"
else
  echo "R430_C_R421WALK: FAIL (walk_total=${R421_WALK_TOT:-NA} handoff=${R421_WALK:-NA} enginecore=${R421_WALK_EC:-NA} source_fallback=${R421_SRCFALL:-NA} hybrid_fixed=${R421_HM_OK:-NA} hybrid_prefix=${R421_HM_BAD:-NA} walk_fa=${R421_WALK_FA:-NA} hm_fa=${R421_HM_FA:-NA} idx11=${R421_IDX11:-NA} idx22=${R421_IDX22:-NA} -- total 0 = no scheduler-role walk line [never printed, or a pre-r421 adapter]; source_fallback>0 or the prefix shape = the WRONG-SLOT-PLAN CLASS LIVE [the walk consumed the flattened config]; walk_fa=/hm_fa= empty or UNEQUAL = the walk and the hybrid sibling disagree on the attention group index [D19: the index itself is lane geometry -- the equality is the invariant]; total>1 = more than one scheduler-role init; read $D/r421_lines.txt)"; GATE_FAIL=$((GATE_FAIL+1))
fi
