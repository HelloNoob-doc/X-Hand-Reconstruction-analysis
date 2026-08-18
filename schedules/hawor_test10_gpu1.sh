#!/bin/bash
cd "/video_check/data/lyc/HAMER_and_HAWOR"
CUDA_VISIBLE_DEVICES=1 /video_check/data/envs/hawor/bin/python scripts/run_hawor.py \
  --egodex_root data/egodex/test \
  --hawor_root /video_check/data/lyc/do-as-i-do/reconstruction/modules/HaWoR \
  --out_root predictions \
  --uid assemble_disassemble_furniture_bench_stool__77
