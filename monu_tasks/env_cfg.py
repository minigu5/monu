"""모터 4·6·8개 바퀴-다리 로봇의 계단 오르기 속도 추종 환경.

세 구조에 같은 지형·보상·학습 횟수를 쓴다. 지형 높이 스캔을 관측에 넣는다(로봇이 계단을 "본다"고 가정).
"""

import math
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity import mdp
from isaaclab_tasks.core.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg, RewardsCfg

from . import mdp_extra
from . import robot as R

BUILD = Path(__file__).resolve().parent.parent / "build"
STAIR_RISE, STAIR_TREAD = 0.146, 0.28  # 학교 계단 실측


def robot_cfg(motors: int, wheel_motor: str = "rs02", leg_limit: float = R.LEG_TORQUE) -> ArticulationCfg:
    if motors == 4:
        joints = {".*_leg_joint": 0.0, ".*_wheel_joint": 0.0}
        legs = DCMotorCfg(
            joint_names_expr=[".*_leg_joint"],
            actuator_effort_limit=R.LEG_TORQUE / R.LEVER,
            saturation_effort=R.LEG_TORQUE / R.LEVER,
            actuator_velocity_limit=R.LEG_SPEED * R.LEVER,
            armature=0.02 / R.LEVER**2,
            stiffness=80.0 / R.LEVER**2,
            damping=2.0 / R.LEVER**2,
        )
    else:
        joints = {".*_hip_joint": R.STAND, ".*_knee_joint": -2 * R.STAND, ".*_wheel_joint": 0.0}
        if motors == 8:
            joints[".*_roll_joint"] = 0.0
        legs = DCMotorCfg(
            joint_names_expr=[".*_hip_joint", ".*_knee_joint"] + ([".*_roll_joint"] if motors == 8 else []),
            actuator_effort_limit=leg_limit,  # 전류 제한(여유 확인용)
            saturation_effort=R.LEG_TORQUE,
            actuator_velocity_limit=R.LEG_SPEED,
            armature=0.02,
            stiffness=80.0,
            damping=2.0,
        )
    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=R.write_usd(motors, BUILD, wheel_motor),
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, max_depenetration_velocity=1.0),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=False),
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, R.STAND_HEIGHT + 0.02), joint_pos=joints),
        actuators={
            "legs": legs,
            "wheels": DCMotorCfg(
                joint_names_expr=[".*_wheel_joint"],
                actuator_effort_limit=R.WHEEL_MOTORS[wheel_motor][0],
                saturation_effort=R.WHEEL_MOTORS[wheel_motor][0],
                actuator_velocity_limit=R.WHEEL_MOTORS[wheel_motor][1],
                armature=0.005,
                stiffness=0.0,
                damping=1.0,
            ),
        },
    )


@configclass
class MonuRewards(RewardsCfg):
    termination = RewTerm(func=mdp.is_terminated, weight=-200.0)
    base_height_l2 = RewTerm(
        func=mdp.base_height_l2,
        weight=-5.0,
        params={"target_height": R.STAND_HEIGHT, "sensor_cfg": SceneEntityCfg("height_scanner")},
    )
    roll_deviation = None


@configclass
class MonuStairsEnvCfg(LocomotionVelocityRoughEnvCfg):
    motors: int = 6
    wheel_motor: str = "rs02"
    leg_limit: float = R.LEG_TORQUE
    rewards: MonuRewards = MonuRewards()

    def __post_init__(self):
        super().__post_init__()
        n = self.motors
        self.sim.use_newton_actuators = True
        self.scene.robot = robot_cfg(n, self.wheel_motor, self.leg_limit)

        # 지형: 평지 + 올라가는/내려가는 계단. 난이도 3~17cm, 폭은 실측 28cm
        gen = self.scene.terrain.terrain_generator
        subs = gen.sub_terrains
        gen.sub_terrains = {k: subs[k] for k in ("pyramid_stairs", "pyramid_stairs_inv", "random_rough")}
        for k, p in (("pyramid_stairs", 0.4), ("pyramid_stairs_inv", 0.4), ("random_rough", 0.2)):
            gen.sub_terrains[k].proportion = p
        for k in ("pyramid_stairs", "pyramid_stairs_inv"):
            gen.sub_terrains[k].step_height_range = (0.03, 0.17)
            gen.sub_terrains[k].step_width = STAIR_TREAD
        gen.sub_terrains["random_rough"].noise_range = (0.0, 0.03)
        gen.sub_terrains["random_rough"].noise_step = 0.01

        # 명령: 옆걸음 없음
        cmd = self.commands.base_velocity
        cmd.ranges.lin_vel_x = (-1.0, 1.0)
        cmd.ranges.lin_vel_y = (0.0, 0.0)

        # 행동: 다리는 위치, 바퀴는 속도
        leg_names = [".*_leg_joint"] if n == 4 else [".*_hip_joint", ".*_knee_joint"]
        if n == 8:
            leg_names.append(".*_roll_joint")
        self.actions.joint_pos = mdp.JointPositionActionCfg(
            asset_name="robot", joint_names=leg_names, scale=0.12 if n == 4 else 0.5, use_default_offset=True
        )
        self.actions.wheel_vel = mdp.JointVelocityActionCfg(
            asset_name="robot", joint_names=[".*_wheel_joint"], scale=20.0, use_default_offset=True
        )
        # 바퀴 각도는 끝없이 커지므로 관측에서 뺀다
        self.observations.policy.joint_pos.params = {"asset_cfg": SceneEntityCfg("robot", joint_names=leg_names)}

        self.rewards.track_lin_vel_xy_exp.weight = 2.0
        self.rewards.track_ang_vel_z_exp.weight = 1.0
        self.rewards.lin_vel_z_l2.weight = -0.3
        self.rewards.flat_orientation_l2.weight = -1.0
        self.rewards.dof_torques_l2.weight = -2.0e-5
        self.rewards.dof_torques_l2.params = {"asset_cfg": SceneEntityCfg("robot", joint_names=leg_names)}
        self.rewards.dof_acc_l2.params = {"asset_cfg": SceneEntityCfg("robot", joint_names=leg_names)}
        self.rewards.feet_air_time = None
        self.rewards.undesired_contacts.params["sensor_cfg"].body_names = (
            ".*_shank" if n == 4 else ".*_(thigh|shank)"
        )
        if n == 8:
            self.rewards.roll_deviation = RewTerm(
                func=mdp.joint_deviation_l1,
                weight=-0.2,
                params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_roll_joint"])},
            )
        self.events.reset_robot_joints.params["position_range"] = (0.9, 1.1)
        self.events.reset_base.params["velocity_range"] = {k: (-0.2, 0.2) for k in ("x", "y", "z", "roll", "pitch", "yaw")}
        self.events.physics_material.params["static_friction_range"] = (0.6, 1.0)
        self.events.physics_material.params["dynamic_friction_range"] = (0.5, 0.8)


@configclass
class Monu4EnvCfg(MonuStairsEnvCfg):
    motors: int = 4


@configclass
class Monu6EnvCfg(MonuStairsEnvCfg):
    motors: int = 6


@configclass
class Monu8EnvCfg(MonuStairsEnvCfg):
    motors: int = 8


@configclass
class Monu6FlatEnvCfg(Monu6EnvCfg):
    """평지 점검용: 모델이 균형 잡고 달릴 수 있는지 확인한다."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.height_scanner = None
        self.observations.policy.height_scan = None
        self.rewards.base_height_l2.params["sensor_cfg"] = None
        self.curriculum.terrain_levels = None


@configclass
class CriticObs(ObsGroup):
    """학습 때만 쓰는 정답 정보(실제 로봇에는 없음): 몸 속도와 지형 높이 스캔."""

    base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
    base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
    projected_gravity = ObsTerm(func=mdp.projected_gravity)
    velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
    joint_pos = ObsTerm(func=mdp.joint_pos_rel)
    joint_vel = ObsTerm(func=mdp.joint_vel_rel)
    actions = ObsTerm(func=mdp.last_action)
    height_scan = ObsTerm(
        func=mdp.height_scan, params={"sensor_cfg": SceneEntityCfg("height_scanner")}, clip=(-1.0, 1.0)
    )

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class Monu6BlindEnvCfg(Monu6EnvCfg):
    """몸 감각만 쓰는 6모터: 관절·자세·명령·직전 행동의 최근 기록. 몸 속도·지형 스캔은 비평가(critic)만 본다."""

    history: int = 8

    def __post_init__(self):
        super().__post_init__()
        pol = self.observations.policy
        pol.base_lin_vel = None
        pol.height_scan = None
        pol.history_length = self.history
        pol.flatten_history_dim = True
        crit = CriticObs()
        crit.joint_pos.params = {"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_joint", ".*_knee_joint"])}
        self.observations.critic = crit


@configclass
class Monu6BlindLongEnvCfg(Monu6BlindEnvCfg):
    history: int = 24


@configclass
class Monu6BlindSlowEnvCfg(Monu6BlindEnvCfg):
    """A: 속도 추종을 더 엄격하게(std 0.25), 명령은 앞으로 0.1~1.0m/s 위주. 느린 명령에서 멈춰 서는 것을 막는다."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_lin_vel_xy_exp.params["std"] = 0.25
        self.commands.base_velocity.ranges.lin_vel_x = (0.1, 1.0)


@configclass
class Monu6BlindSlowL1EnvCfg(Monu6BlindSlowEnvCfg):
    """B: A + 앞뒤 속도 오차 L1 벌점(멈춰 있으면 계속 깎임)."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.vel_x_l1 = RewTerm(
            func=mdp_extra.lin_vel_x_error_l1, weight=-1.0, params={"command_name": "base_velocity"}
        )


# 구매 전 확인용: 바퀴 모터(rs02/rs06) × 다리 토크 한도(60/45N·m)
@configclass
class Buy60W02EnvCfg(Monu6EnvCfg):
    pass


@configclass
class Buy60W06EnvCfg(Monu6EnvCfg):
    wheel_motor: str = "rs06"


@configclass
class Buy45W02EnvCfg(Monu6EnvCfg):
    leg_limit: float = 45.0


@configclass
class Buy45W06EnvCfg(Monu6EnvCfg):
    wheel_motor: str = "rs06"
    leg_limit: float = 45.0


# 학습 안정화 비교 (다리 60N·m, 바퀴 RS06)
@configclass
class StabAEnvCfg(Buy60W06EnvCfg):
    """A: 전진 명령만."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 1.0)
        self.curriculum.ascend_level = CurrTerm(func=mdp_extra.ascend_level)
        self.curriculum.descend_level = CurrTerm(func=mdp_extra.descend_level)


@configclass
class StabBEnvCfg(StabAEnvCfg):
    """B: A + 비평가는 잡음 없는 정답 정보, 정책의 높이 스캔 잡음 ±2cm."""

    def __post_init__(self):
        super().__post_init__()
        noise = self.observations.policy.height_scan.noise
        noise.n_min, noise.n_max = -0.02, 0.02
        crit = CriticObs()
        crit.joint_pos.params = {"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_joint", ".*_knee_joint"])}
        self.observations.critic = crit


@configclass
class StabCEnvCfg(StabAEnvCfg):
    """C: A + 계단에 부딪힌 바퀴를 들면 점수."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.wheel_lift = RewTerm(
            func=mdp_extra.wheel_lift_on_contact,
            weight=5.0,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_wheel"),
                "asset_cfg": SceneEntityCfg("robot", body_names=".*_wheel"),
            },
        )


@configclass
class StabDEnvCfg(StabAEnvCfg):
    """D: 환경은 A와 같고, 학습 설정에서 탐색(entropy)만 늘린다."""


@configclass
class StabFEnvCfg(StabCEnvCfg):
    """F: C에서 들기 점수를 '진행을 막는 충돌'로 좁히고 가중치를 낮춤."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.wheel_lift.weight = 2.0
        self.rewards.wheel_lift.params["opposing_only"] = True


@configclass
class StabEEnvCfg(StabAEnvCfg):
    """E: C 체크포인트에서 이어 학습하는 2단계(환경은 A와 같음)."""


# 모터 비교: F 방식에서 모터 하나씩만 바꾼다 (기준 F = 다리 60N·m + RS06)
@configclass
class StabF60W02EnvCfg(StabFEnvCfg):
    wheel_motor: str = "rs02"


@configclass
class StabF45W06EnvCfg(StabFEnvCfg):
    leg_limit: float = 45.0


@configclass
class StabF45W02EnvCfg(StabFEnvCfg):
    leg_limit: float = 45.0
    wheel_motor: str = "rs02"
