#!/bin/bash
# scratch probe 2 (r425 close-out): arc container lifecycle events, 3 h
now=$(date +%s)
OUT=/root/build/p77_r425_lmc_cells
docker events --since $((now - 10800)) --until "$now" --filter type=container \
  --format '{{.TimeNano}} {{.Action}} {{.Actor.Attributes.name}}' \
  | grep -E ' arc-' > "$OUT/w14_arc_events_raw.txt"
echo "--- action histogram (all arc containers, 3 h)"
awk '{ print $2 }' "$OUT/w14_arc_events_raw.txt" | sort | uniq -c
echo "--- lifecycle events (create/start/kill/die/destroy/stop)"
awk '$2 ~ /^(create|start|kill|die|destroy|stop|restart)/ {
    printf "%s %-8s %s\n", strftime("%H:%M:%S", int($1 / 1000000000)), $2, $3 }' \
  "$OUT/w14_arc_events_raw.txt" | tail -40
echo "--- the destroy-filtered query the restore would run"
docker events --since $((now - 3600)) --until "$now" --filter type=container \
  --filter event=destroy --format '{{.TimeNano}} {{.Actor.Attributes.name}}' | tail -5
echo "rc=$?"
