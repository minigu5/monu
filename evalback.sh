#!/bin/bash
# 17호기: 146mm 계단을 전진·후진으로 평가. 사용: evalback.sh <GPU> <후보:시드:런폴더>...
G=$1; shift
mkdir -p ~/monu/eval/dir; cd ~/monu/IsaacLab
for item in "$@"; do
  IFS=: read -r K S RUN <<<"$item"
  for V in 0.5 -0.5; do
    MONU_RISE=0.146 MONU_SPEED=$V MONU_OUT=~/monu/eval/dir/${K}_s${S}_$V.json PYTHONPATH=~/monu/robot CUDA_VISIBLE_DEVICES=$G \
      ~/.local/bin/uv run python ~/monu/robot/eval.py --task Monu-Buy$K-6 --checkpoint logs/rsl_rl/buy$K/$RUN/model_2999.pt \
      --num_envs 200 --external_callback monu_tasks.register physics=newton_mjwarp > ~/monu/eval/dir/${K}_s${S}_$V.log 2>&1
  done
done
