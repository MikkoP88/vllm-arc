#!/bin/bash
# scratch probe (r425 close-out): every docker event for arc containers, 3 h
now=$(date +%s)
echo "--- all arc events last 3h"
docker events --since $((now - 10800)) --until "$now" --filter type=container \
  --format '{{.TimeNano}} {{.Action}} {{.Actor.Attributes.name}}' \
  | grep -E ' arc-' \
  | awk '{ printf "%s %s %s\n", strftime("%H:%M:%S", int($1 / 1000000000)), $2, $3 }' \
  | tail -70
echo "--- ps -a"
docker ps -a --format '{{.Names}} {{.Image}} {{.Status}}' | head -12
