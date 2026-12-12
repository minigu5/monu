#!/bin/bash
# 17호기: 후보를 난수 바꿔 반복 학습·평가. 사용: seeds.sh <GPU> <후보...>
G=$1; shift
for S in 1 2; do
  for K in "$@"; do
    TERRAIN=Buy$K ~/monu/robot/run.sh 6 $G --num_envs 4096 --seed $S > ~/monu/buy${K}_s$S.log 2>&1
    ~/monu/robot/evalbuy.sh $K $G s$S
  done
done
