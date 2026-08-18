#!/bin/bash
# dynhamr rerun shard 5 (GPU 5)
set -euo pipefail
cd /video_check/data/lyc/HAMER_and_HAWOR

echo "=== dynhamr rerun shard 5 / GPU 5 ==="
CUDA_VISIBLE_DEVICES=5 /video_check/data/envs/ego_eval/bin/python \
  scripts/run_dynhamr.py \
  --egodex_root data/egodex/test \
  --out_root predictions \
  --uid_file schedules/uids_dynhamr_rerun_shard5.txt \
  --max_frames 900 \
  --gpu 0 \
  --focal 736.6339 \
  2>&1 | tee -a schedules/logs/dynhamr_rerun_shard5.log

echo "=== shard 5 done ==="
