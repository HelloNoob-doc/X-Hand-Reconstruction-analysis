#!/bin/bash
# auto-generated shard 5 (gpu 7, 36 episodes)
set -uo pipefail
cd /video_check/data/lyc/HAMER_and_HAWOR

echo "=== shard 5 / gpu 7: dynhamr ==="
CUDA_VISIBLE_DEVICES=7 /video_check/data/envs/ego_eval/bin/python /video_check/data/lyc/HAMER_and_HAWOR/scripts/run_dynhamr.py --egodex_root /video_check/data/lyc/HAMER_and_HAWOR/data/egodex/test --out_root /video_check/data/lyc/HAMER_and_HAWOR/predictions --uid_file /video_check/data/lyc/HAMER_and_HAWOR/schedules/uids_shard5.txt --max_frames 900 --gpu 0 --focal 736.6339 --cleanup_after 2>&1 | tee -a /video_check/data/lyc/HAMER_and_HAWOR/schedules/logs/shard5_dynhamr.log

echo "=== shard 5 done ==="
