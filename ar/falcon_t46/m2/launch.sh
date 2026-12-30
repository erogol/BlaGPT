#!/bin/sh
set -eu
cd /nvme/BlaGPT
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE python3 -m pytest -q -p no:cacheprovider -n 0 tests/test_t45_falcon.py tests/test_t46_hybrid.py
cd /nvme
nohup python3 -u /nvme/t46_runner.py > /nvme/t46_runs/runner.log 2>&1 &
echo "runner pid $!"