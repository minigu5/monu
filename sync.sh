#!/bin/bash
# 이 폴더의 코드를 17호기 세션으로 복사
cd "$(dirname "$0")" && tar czf - monu_tasks run.sh eval.py evalall.sh evalrise.sh evallong.sh evalgen.sh evalrobust.sh evalspeed.sh evalbuy.sh seeds.sh evalback.sh stab.sh evalfinal.sh evalstab.sh stage2.sh 2>/dev/null | ssh dshs-d55f73bb 'mkdir -p ~/monu/robot && tar xzf - -C ~/monu/robot'
