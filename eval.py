"""학습된 정책을 실측 계단(높이 RISE, 폭 TREAD)에서 평가하고 관절 토크를 잰다.

사용(17호기): MONU_RISE=0.146 uv run python eval.py --task Monu-Stairs-6 --checkpoint <model.pt> \
    --num_envs 200 --external_callback monu_tasks.register physics=newton_mjwarp
환경 변수: MONU_RISE, MONU_TREAD, MONU_SPEED(명령 속도), MONU_LEG_SCALE/MONU_WHEEL_SCALE(모터 한계 배율), MONU_OUT(JSON 저장 경로)
"""

import contextlib
import json
import math
import os
import sys

from isaaclab.app import launch_simulation
from isaaclab_rl.entrypoints.backends import play_rsl_rl as P
from isaaclab_rl.entrypoints.common import apply_env_overrides, close_env, create_isaaclab_env
from isaaclab_rl.rsl_rl import (
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    create_rsl_rl_runner,
    handle_deprecated_rsl_rl_cfg,
)
from isaaclab_tasks.utils import resolve_task_config

from monu_tasks import robot as R

RISE = float(os.environ.get("MONU_RISE", 0.146))
TREAD = float(os.environ.get("MONU_TREAD", 0.28))
SPEED = float(os.environ.get("MONU_SPEED", 0.5))
LEG_SCALE = float(os.environ.get("MONU_LEG_SCALE", 1.0))
WHEEL_SCALE = float(os.environ.get("MONU_WHEEL_SCALE", 1.0))
DOWN = os.environ.get("MONU_DOWN") == "1"  # 1이면 내려가기(중앙 꼭대기에서 출발)
STEPS_UP = 8  # 계단 칸 수(platform_width=1.0 기준)


def configure(env_cfg):
    gen = env_cfg.scene.terrain.terrain_generator
    key = "pyramid_stairs" if DOWN else "pyramid_stairs_inv"
    sub = gen.sub_terrains[key]
    gen.sub_terrains = {key: sub}
    sub.proportion = 1.0
    sub.step_height_range = (RISE, RISE)
    sub.step_width = TREAD
    sub.platform_width = 1.0
    gen.num_rows, gen.num_cols, gen.curriculum = 5, 5, False
    env_cfg.scene.terrain.max_init_terrain_level = None
    cmd = env_cfg.commands.base_velocity
    cmd.heading_command = False
    cmd.rel_standing_envs = 0.0
    cmd.rel_heading_envs = 0.0
    cmd.resampling_time_range = (1e6, 1e6)
    cmd.ranges.lin_vel_x = (SPEED, SPEED)
    cmd.ranges.lin_vel_y = (0.0, 0.0)
    cmd.ranges.ang_vel_z = (0.0, 0.0)
    env_cfg.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)}
    env_cfg.events.reset_base.params["velocity_range"] = {k: (0.0, 0.0) for k in ("x", "y", "z", "roll", "pitch", "yaw")}
    mass = float(os.environ.get("MONU_MASS", 1.0))  # 몸통 무게 배율
    if mass == 1.0:
        env_cfg.events.add_base_mass = None
    else:
        env_cfg.events.add_base_mass.params.update(mass_distribution_params=(mass, mass), distribution="uniform")
    env_cfg.events.base_com = None
    env_cfg.curriculum.terrain_levels = None
    env_cfg.episode_length_s = 20.0
    if LEG_SCALE != 1.0 or WHEEL_SCALE != 1.0:
        for name, k in (("legs", LEG_SCALE), ("wheels", WHEEL_SCALE)):
            a = env_cfg.scene.robot.actuators[name]
            a.actuator_effort_limit *= k
            a.saturation_effort *= k


def main(argv):
    import torch

    args_cli = P._parse_args(argv)
    check_rsl_rl_version()
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=True)
    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        agent_cfg = P.cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, P.check_rsl_rl_version())
        apply_env_overrides(args_cli, env_cfg)
        configure(env_cfg)
        env_cfg.seed = agent_cfg.seed
        env = create_isaaclab_env(args_cli.task, env_cfg, args_cli, convert_marl_to_single_agent=False)
        cleanup.callback(lambda: close_env(env))
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(env, agent_cfg)
        runner.load(args_cli.checkpoint)
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        u = env.unwrapped
        robot = u.scene["robot"]
        n = u.num_envs
        dev = u.device
        motors = int(args_cli.task.split("-")[-1])
        names = list(robot.joint_names)
        eff_limit = {}
        for jn in names:
            for act in u.cfg.scene.robot.actuators.values():
                if any(__import__("re").fullmatch(p, jn) for p in act.joint_names_expr):
                    eff_limit[jn] = float(act.actuator_effort_limit) if not isinstance(act.actuator_effort_limit, dict) else 1.0
        is_leg4 = [jn.endswith("_leg_joint") for jn in names]

        obs = env.get_observations()
        z0 = robot.data.root_pos_w[:, 2].clone()
        max_dz = torch.zeros(n, device=dev)
        fell = torch.zeros(n, dtype=torch.bool, device=dev)
        alive = torch.ones(n, dtype=torch.bool, device=dev)
        peak = torch.zeros(n, len(names), device=dev)
        sq = torch.zeros(n, len(names), device=dev)
        cnt = torch.zeros(n, device=dev)
        sat = torch.zeros(n, len(names), device=dev)
        vpeak = torch.zeros(n, len(names), device=dev)
        steps = int(u.cfg.episode_length_s / u.step_dt) - 1
        lim = torch.tensor([eff_limit[j] for j in names], device=dev)
        for _ in range(steps):
            with torch.inference_mode():
                obs, _, dones, extras = env.step(policy(obs))
                policy.reset(dones)
            # 이번 스텝에 처음 끝난 환경: 시간 초과가 아니면 넘어진 것
            tout = extras.get("time_outs", torch.zeros_like(dones)).bool()
            newly = dones.bool() & alive
            fell |= newly & ~tout
            alive &= ~dones.bool()
            dz = robot.data.root_pos_w[:, 2] - z0
            if DOWN:
                dz = -dz  # 내려간 깊이를 양수로
            max_dz = torch.where(alive, torch.maximum(max_dz, dz), max_dz)
            tau = robot.data.applied_torque.abs()
            if motors == 4:
                # 직선 관절 힘 → 모터 토크: 레버 = 0.44 sin(acos(다리길이/0.44))
                q = robot.data.joint_pos
                for i, flag in enumerate(is_leg4):
                    if flag:
                        ell = (R.LEG_LEN - q[:, i]).clamp(0.17, 0.43)
                        tau[:, i] = tau[:, i] * (R.THIGH + R.SHANK) * torch.sin(torch.acos(ell / (R.THIGH + R.SHANK)))
            use = alive & (dz > 0.02)  # 오르는 구간만
            m = use.float().unsqueeze(1)
            peak = torch.maximum(peak, tau * m)
            sq += tau**2 * m
            cnt += use.float()
            sat += ((tau >= 0.95 * lim) & use.unsqueeze(1)).float()
            vpeak = torch.maximum(vpeak, robot.data.joint_vel.abs() * m)
        # 성공: 넘어지지 않고 STEPS_UP칸의 90% 이상 올라감
        ok = (~fell) & (max_dz >= 0.9 * STEPS_UP * RISE)
        res = {
            "task": args_cli.task,
            "rise_mm": RISE * 1000,
            "tread_mm": TREAD * 1000,
            "speed": SPEED,
            "down": DOWN,
            "mass_scale": float(os.environ.get("MONU_MASS", 1.0)),
            "leg_scale": LEG_SCALE,
            "wheel_scale": WHEEL_SCALE,
            "envs": n,
            "success_rate": float(ok.float().mean()),
            "fall_rate": float(fell.float().mean()),
            "mean_max_climb_steps": float((max_dz / RISE).mean()),
            "joints": {},
        }
        sel = ok if ok.any() else (cnt > 0)
        for i, jn in enumerate(names):
            if not sel.any():
                break
            c = cnt[sel].clamp(min=1)
            res["joints"][jn] = {
                "peak_p50": float(peak[sel, i].median()),
                "peak_p95": float(torch.quantile(peak[sel, i], 0.95)),
                "peak_max": float(peak[sel, i].max()),
                "rms": float(torch.sqrt(sq[sel, i] / c).mean()),
                "frac_time_at_limit": float((sat[sel, i] / c).mean()),
                "speed_peak_p95": float(torch.quantile(vpeak[sel, i], 0.95)),
                "limit": float(lim[i]),
            }
        text = json.dumps(res, ensure_ascii=False, indent=1)
        print("EVAL_JSON_BEGIN\n" + text + "\nEVAL_JSON_END")
        out = os.environ.get("MONU_OUT")
        if out:
            with open(out, "w") as f:
                f.write(text)


if __name__ == "__main__":
    main(sys.argv[1:])
