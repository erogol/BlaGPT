#!/bin/sh
# Check every VAST result file against SHA256SUMS copied from this server.
set -eu
cd /data/tts/erogol/blagpt-atlantic-1b/t46
sha256sum -c SHA256SUMS > /nvme/vast_final_check.log
wc -l /nvme/vast_final_check.log
printf 'SHA mismatches: none\n'
