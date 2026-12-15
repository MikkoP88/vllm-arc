docker exec $CNAME sh -c "grep -oE '\[fmreg\] reg_n=[0-9]+ shape=\([0-9, ]+\) strides=\([0-9, ]+\)' /root/serve_full.log" > "$D/fmreg_shapes.txt" 2>/dev/null || true
FM_ROW=$(awk -v want="$EXP_SLOT" '
  {tot++
   n = index($0, "strides=(")
   if (n == 0) { bad++; next }
   s = substr($0, n + 9)
   sub(/\).*/, "", s)
   m = split(s, d, ",")
   if (m < 2) { bad++; next }
   a = d[m-1] + 0
   gsub(/[^0-9]/, "", d[m]); b = d[m] + 0
   if (a > 0 && b > 0 && a * b == want) ok++
   else bad++
  }
  END { printf "%d/%d/%d", ok, tot, bad }' "$D/fmreg_shapes.txt" 2>/dev/null || echo "0/0/1")
FM_OKN=${FM_ROW%%/*}
FM_TAIL=${FM_ROW#*/}
FM_TOTN=${FM_TAIL%%/*}
FM_BADN=${FM_TAIL#*/}
FM_FAILN=$(gcount "\[fmreg\] .*-FAIL")
FMREG_TOT=$FM_TOTN
echo "bootinv_census fmreg_row_ok=$FM_OKN fmreg_tot=$FM_TOTN fmreg_bad=$FM_BADN fmreg_fail=$FM_FAILN want_slot=$EXP_SLOT" | tee -a "$D/markers.txt" >/dev/null
cp "$D/fmreg_shapes.txt" "$D/fmreg_shapes_boot.txt" 2>/dev/null || true
if [ "${FM_OKN:-0}" -ge 2 ] && [ "${FM_OKN:-0}" = "${FM_TOTN:-0}" ] && [ "${FM_FAILN:-1}" = "0" ]; then
  echo "R430_C_BOOTINV_OK (the row-width triad held at boot: the image's mx_layout slot_bytes == the QSA construction record == every [fmreg] announce's row bytes [x$FM_OKN, both ranks], zero announce failures -- metadata row == pool-view row == mx_layout.slot_bytes at $EXP_SLOT B)"
else
  echo "R430_C_BOOTINV: FAIL (fmreg row-bytes ok=$FM_OKN of tot=$FM_TOTN bad=$FM_BADN fail=$FM_FAILN want=$EXP_SLOT -- the registered pool view's row diverged from the lane's slot width; read $D/fmreg_shapes_boot.txt + the [fmreg] lines in the engine log)"
  GATE_FAIL=$((GATE_FAIL+1))
fi
