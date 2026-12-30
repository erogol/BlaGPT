#!/bin/sh
# Exit 0 when the probes end, a failure occurs, or the runner stops.
[ -f /nvme/t46_runs/probe_done.flag ] && exit 0
[ -f /nvme/t46_runs/failed.flag ] && exit 0
grep -q -E "Z\] END probe .* ok=False" /nvme/t46_runs/runner.log && exit 0
pgrep -f t46_runner.py > /dev/null || exit 0
exit 1