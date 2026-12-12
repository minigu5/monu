#!/bin/bash
# 17호기에서 실행: run.sh <모터 수 4|6|8> <GPU 번호> [추가 인자]
N=$1; G=$2; shift 2
HERE="$(cd "$(dirname "$0")" && pwd)"
cd ~/monu/IsaacLab
CUDA_VISIBLE_DEVICES=$G PYTHONPATH="$HERE" ~/.local/bin/uv run isaaclab train \
  --rl_library rsl_rl --external_callback monu_tasks.register --task "Monu-${TERRAIN:-Stairs}-$N" "$@" physics=newton_mjwarp
echo EXIT=$?
