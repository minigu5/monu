#!/bin/bash
# 17호기: 올라가기·느리게·17cm·내려가기. 사용: evalstab.sh <변형> <시드> <GPU> <체크포인트>
V=$1; S=$2; G=$3; C=$4
cd ~/monu/IsaacLab
for item in base:0.146:0.5:0 slow:0.146:0.3:0 high:0.17:0.5:0 down:0.146:0.5:1 heavy:0.146:0.5:0:1.4; do
  IFS=: read -r NAME R SP DN M <<<"$item"
  MONU_RISE=$R MONU_SPEED=$SP MONU_DOWN=$DN MONU_MASS=${M:-1.0} MONU_OUT=~/monu/eval/stab/${V}_s${S}_$NAME.json PYTHONPATH=~/monu/robot CUDA_VISIBLE_DEVICES=$G \
    ~/.local/bin/uv run python ~/monu/robot/eval.py --task Monu-Stab$V-6 --checkpoint $C --num_envs 200 \
    --external_callback monu_tasks.register physics=newton_mjwarp > ~/monu/eval/stab/${V}_s${S}_$NAME.log 2>&1
done
