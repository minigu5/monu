"""속도 추종용 추가 보상."""

import torch
from isaaclab.managers import ManagerTermBase


def lin_vel_x_error_l1(env, command_name: str) -> torch.Tensor:
    """앞뒤 속도 명령과 실제 몸 속도 차이의 절댓값(포화 없는 벌점). 멈춰 서 있으면 계속 손해."""
    asset = env.scene["robot"]
    cmd = env.command_manager.get_command(command_name)[:, 0]
    return torch.abs(cmd - asset.data.root_lin_vel_b[:, 0])


def ascend_level(env, env_ids) -> torch.Tensor:
    """오르막 계단 열(20열 중 8~15열)의 평균 난이도 단계. 학습 중 '계단을 거부하는지' 보는 기록용."""
    terrain = env.scene.terrain
    mask = (terrain.terrain_types >= 8) & (terrain.terrain_types < 16)
    return terrain.terrain_levels[mask].float().sum() / mask.sum().clamp(min=1)


class wheel_lift_on_contact(ManagerTermBase):
    """바퀴가 계단 옆면(수평 힘)에 부딪힌 뒤 짧은 시간 동안, 바퀴가 새로 올라간 높이만큼 점수.

    제자리에서 점수를 반복해 타지 못하도록, 같은 바퀴는 수평으로 REARM_DIST 이상 이동해야 다시 켜진다.
    학습 때의 접촉 정보만 쓰며 정책 관측에는 들어가지 않는다.
    """

    WINDOW, FORCE, REARM_DIST, MAX_GAIN = 0.4, 20.0, 0.15, 0.2

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n = env.num_envs
        self.timer = torch.zeros(n, 2, device=env.device)
        self.z0 = torch.zeros(n, 2, device=env.device)
        self.best = torch.zeros(n, 2, device=env.device)
        self.xy = torch.full((n, 2, 2), 1e6, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.timer[ids] = 0.0
        self.xy[ids] = 1e6

    def __call__(self, env, sensor_cfg, asset_cfg, opposing_only: bool = False) -> torch.Tensor:
        forces = env.scene.sensors[sensor_cfg.name].data.net_normal_forces_w_history.torch[:, :, sensor_cfg.body_ids]
        horiz = forces[..., :2].norm(dim=-1)
        hit = (horiz > self.FORCE) & (horiz > forces[..., 2].abs())
        if opposing_only:  # 진행 방향(몸이 보는 쪽)을 뒤로 미는 충돌만
            heading = env.scene[asset_cfg.name].data.heading_w.torch
            fwd = torch.stack((torch.cos(heading), torch.sin(heading)), dim=-1)
            hit &= (forces[..., :2] * fwd[:, None, None, :]).sum(dim=-1) < -0.5 * horiz
        blocked = hit.any(dim=1)
        pos = env.scene[asset_cfg.name].data.body_pos_w.torch[:, asset_cfg.body_ids]
        arm = blocked & (self.timer <= 0) & ((pos[..., :2] - self.xy).norm(dim=-1) > self.REARM_DIST)
        self.timer = torch.where(arm, self.WINDOW, self.timer - env.step_dt)
        self.z0 = torch.where(arm, pos[..., 2], self.z0)
        self.best = torch.where(arm, 0.0, self.best)
        self.xy = torch.where(arm.unsqueeze(-1), pos[..., :2], self.xy)
        gain = (pos[..., 2] - self.z0).clamp(0.0, self.MAX_GAIN)
        new = torch.where(self.timer > 0, (gain - self.best).clamp(min=0.0), 0.0)
        self.best = self.best + new
        return new.sum(dim=1) / env.step_dt  # 보상 관리자가 dt를 곱하므로 높이[m]가 그대로 남는다


def descend_level(env, env_ids) -> torch.Tensor:
    """내리막 계단 열(20열 중 0~7열)의 평균 난이도 단계."""
    terrain = env.scene.terrain
    mask = terrain.terrain_types < 8
    return terrain.terrain_levels[mask].float().sum() / mask.sum().clamp(min=1)
