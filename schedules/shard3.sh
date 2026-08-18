#!/bin/bash
# auto-generated shard 3 (gpu 5, 36 episodes)
set -uo pipefail
cd /video_check/data/lyc/HAMER_and_HAWOR

echo "=== shard 3 / gpu 5: dynhamr ==="
CUDA_VISIBLE_DEVICES=5 /video_check/data/envs/ego_eval/bin/python /video_check/data/lyc/HAMER_and_HAWOR/scripts/run_dynhamr.py --egodex_root /video_check/data/lyc/HAMER_and_HAWOR/data/egodex/test --out_root /video_check/data/lyc/HAMER_and_HAWOR/predictions --uid_file /video_check/data/lyc/HAMER_and_HAWOR/schedules/uids_shard3.txt --max_frames 900 --gpu 0 --focal 736.6339 --cleanup_after 2>&1 | tee -a /video_check/data/lyc/HAMER_and_HAWOR/schedules/logs/shard3_dynhamr.log

echo "=== shard 3 done ==="
