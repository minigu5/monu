#!/bin/bash
# 17호기: 구매 전 후보 평가. 사용: evalbuy.sh <후보 60W02 등> <GPU>
K=$1; G=$2; S=${3:-}
mkdir -p ~/monu/eval; cd ~/monu/IsaacLab
C=$(ls -d logs/rsl_rl/buy$K/*/model_2999.pt | tail -1)
run() { NAME=$1; shift
  env "$@" MONU_OUT=~/monu/eval/buy${S}_${K}_$NAME.json PYTHONPATH=~/monu/robot CUDA_VISIBLE_DEVICES=$G ~/.local/bin/uv run python ~/monu/robot/eval.py \
    --task Monu-Buy$K-6 --checkpoint $C --num_envs 200 --external_callback monu_tasks.register physics=newton_mjwarp > ~/monu/eval/buy${S}_${K}_$NAME.log 2>&1; }
run base MONU_RISE=0.146
run slow MONU_RISE=0.146 MONU_SPEED=0.3
run fast MONU_RISE=0.146 MONU_SPEED=0.8
run down MONU_RISE=0.146 MONU_DOWN=1
run heavy MONU_RISE=0.146 MONU_MASS=1.4
run high MONU_RISE=0.17
