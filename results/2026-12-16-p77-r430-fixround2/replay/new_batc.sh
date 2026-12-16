  # r430 fix round 2: the MTP window markers read BARE under set -u and the
  # mxk8v4 crash arm killed the runner here (MTP_E1: unbound variable at the
  # old line 1322 -- the engine died before the P1 window opened, the
  # verdict line never printed again). An unset marker banks a truly EMPTY
  # window (NOT the naive ${MTP_E1:-0}: a backward sed range 1,0 captures
  # serve-log line 1 -- a vacuity trap); a FAIL arm MUST reach the verdict
  if [ -n "${MTP_S1:-}" ] && [ -n "${MTP_E1:-}" ]; then
    sed -n "$((MTP_S1 + 1)),${MTP_E1}p" "$D/serveC_afterbat.log" > "$D/bat/win/P1.log" 2>/dev/null || true
  else
    : > "$D/bat/win/P1.log" 2>/dev/null || true
  fi
  if [ -n "${MTP_S2:-}" ] && [ -n "${MTP_E2:-}" ]; then
    sed -n "$((MTP_S2 + 1)),${MTP_E2}p" "$D/serveC_afterbat.log" > "$D/bat/win/P2.log" 2>/dev/null || true
  else
    : > "$D/bat/win/P2.log" 2>/dev/null || true
  fi
