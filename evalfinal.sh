#!/bin/bash
# 17호기: 안정화 정책 강건성 평가. 사용: evalfinal.sh <작업> <실험 폴더> <태그> <GPU> <시드...>
TASK=$1; EXP=$2; TAG=$3; G=$4; shift 4
mkdir -p ~/monu/eval/final; cd ~/monu/IsaacLab
for S in "$@"; do
  # 실험 폴더 안의 런은 시드 순서(0,1,2)대로 만들어진다
  C=$(ls -d logs/rsl_rl/$EXP/*/model_1999.pt | sed -n "$((S+1))p")
  for item in down:MONU_DOWN=1 fast:MONU_SPEED=0.8 heavy:MONU_MASS=1.4 narrow:MONU_TREAD=0.24 wide:MONU_TREAD=0.32 back:MONU_SPEED=-0.5; do
    IFS=: read -r NAME KV <<<"$item"
    env MONU_RISE=0.146 $KV MONU_OUT=~/monu/eval/final/${TAG}_s${S}_$NAME.json PYTHONPATH=~/monu/robot CUDA_VISIBLE_DEVICES=$G \
      ~/.local/bin/uv run python ~/monu/robot/eval.py --task $TASK --checkpoint $C --num_envs 200 \
      --external_callback monu_tasks.register physics=newton_mjwarp > ~/monu/eval/final/${TAG}_s${S}_$NAME.log 2>&1
  done
done
