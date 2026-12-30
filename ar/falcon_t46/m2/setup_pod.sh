#!/bin/sh
set -eu
mkdir -p /nvme/BlaGPT /nvme/t46_runs /nvme/t46_configs
tar -xzf /nvme/src.tar.gz -C /nvme/BlaGPT
mkdir -p /nvme/BlaGPT/.git
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader
ls -d /data/tts/erogol/blagpt-atlantic-1b/slm_10b /data/tts/erogol/blagpt-atlantic-1b/hf_val_cache
du -sh /data/tts/erogol/blagpt-atlantic-1b/hf_val_cache
df -h /nvme
python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'count', torch.cuda.device_count())"