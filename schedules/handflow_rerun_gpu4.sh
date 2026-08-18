#!/bin/bash
cd /video_check/data/lyc/HAMER_and_HAWOR
CUDA_VISIBLE_DEVICES=4 /video_check/data/envs/ego_eval/bin/python scripts/run_handflow.py \
  --egodex_root data/egodex/test \
  --handflow_root /video_check/data/lyc/HandFlow \
  --fm_ckpt /video_check/data/lyc/HandFlow/weights/handflow_denoiser.pt \
  --out_root predictions \
  --uid assemble_disassemble_furniture_bench_lamp__20 \
  --gpu 0 \
  --focal 736.6339 \
  --cleanup_after
