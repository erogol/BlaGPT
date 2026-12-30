#!/bin/sh
# Refresh the VAST mirror (no checkpoints), then write sha256 lists for pod and mirror.
set -eu
VAST=/data/tts/erogol/blagpt-atlantic-1b/t46
cp -f /nvme/t46_runs/runner.log "$VAST/runs/runner.log"
cd /nvme
find t46_runs t46_configs t46_runner.py -type f -exec sha256sum {} + > /nvme/pod.sha256
cd /nvme/BlaGPT/bla_gpt
find logs -type f -exec sha256sum {} + >> /nvme/pod.sha256
cd "$VAST"
find . -type f -exec sha256sum {} + > /nvme/vast.sha256
wc -l /nvme/pod.sha256 /nvme/vast.sha256
find /nvme/t46_runs /nvme/BlaGPT -type f \( -name '*.pt' -o -name '*.pth' -o -name '*.safetensors' \) | wc -l