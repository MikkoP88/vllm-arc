  docker exec $CNAME sh -c "grep -E '\[fmreg\] reg_n=[0-9]+ shape=\([0-9, ]+\) strides=\([0-9, ]+\)' /root/serve_full.log" > "$D/fmreg_shapes.txt" 2>/dev/null || true
  FM_ROW=$(awk -v want="$EXP_SLOT" '
    {tot++
     rk = "?"
     if (match($0, /\(Worker_TP[0-9]+ pid=/)) {
       rk = substr($0, RSTART + 1, RLENGTH - 6)
     }
     n = index($0, "strides=(")
     if (n == 0 || rk == "?") { bad++; next }
     s = substr($0, n + 9)
     sub(/\).*/, "", s)
     m = split(s, d, ",")
     if (m < 2) { bad++; next }
     gsub(/[^0-9]/, "", d[2]); b = d[2] + 0
     if (b > 0 && b == want) { ok++; cnt[rk]++ } else bad++
    }
    END { printf "%d/%d/%d/%d/%d", ok, tot, bad, cnt["Worker_TP0"], cnt["Worker_TP1"] }' "$D/fmreg_shapes.txt" 2>/dev/null || echo "0/0/1/0/0")
  FM_OKN=${FM_ROW%%/*}
  FM_TAIL=${FM_ROW#*/}
  FM_TOTN=${FM_TAIL%%/*}
  FM_TAIL2=${FM_TAIL#*/}
  FM_BADN=${FM_TAIL2%%/*}
  FM_TAIL3=${FM_TAIL2#*/}
  FM_TP0=${FM_TAIL3%%/*}
  FM_TP1=${FM_TAIL3#*/}
  FM_FAILN=$(gcount "\[fmreg\] .*-FAIL")
  FMREG_TOT=$FM_TOTN
  echo "bootinv_census fmreg_row_ok=$FM_OKN fmreg_tot=$FM_TOTN tp0=$FM_TP0 tp1=$FM_TP1 fmreg_bad=$FM_BADN fmreg_fail=$FM_FAILN want_slot=$EXP_SLOT seat=post-first-store" | tee -a "$D/markers.txt" >/dev/null
  if [ "${FM_TP0:-0}" = "1" ] && [ "${FM_TP1:-0}" = "1" ] && [ "${FM_OKN:-0}" = "${FM_TOTN:-0}" ] && [ "${FM_FAILN:-1}" = "0" ]; then
    echo "R430_C_BOOTINV_OK (the row-width triad held at the post-first-store seat: the image's mx_layout slot_bytes == the QSA construction record == every [fmreg] announce's strides[1] [x$FM_OKN, both TP ranks exactly once each: tp0=$FM_TP0 tp1=$FM_TP1], zero announce failures -- metadata row == pool-view row == mx_layout.slot_bytes at $EXP_SLOT B)"
  else
    echo "R430_C_BOOTINV: FAIL (fmreg strides[1] ok=$FM_OKN of tot=$FM_TOTN tp0=$FM_TP0 tp1=$FM_TP1 bad=$FM_BADN fail=$FM_FAILN want=$EXP_SLOT -- the registered pool view's row diverged from the lane's slot width, a rank absent or duplicated, or the announce never fired [no store reached the pool -- read the R430_A_CHURNSTORE line]; read $D/fmreg_shapes.txt + the [fmreg] lines in the engine log)"
    GATE_FAIL=$((GATE_FAIL+1))
  fi
