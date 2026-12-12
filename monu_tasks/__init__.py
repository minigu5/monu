"""Monu 바퀴-다리 로봇 Isaac Lab 환경 등록."""

import gymnasium as gym

# (작업 이름, 환경 설정 클래스, 학습 설정 클래스)
TASKS = [
    *[(f"Monu-Stairs-{n}", f"Monu{n}EnvCfg", f"Monu{n}PPOCfg") for n in (4, 6, 8)],
    ("Monu-Flat-6", "Monu6FlatEnvCfg", "Monu6PPOCfg"),
    ("Monu-Blind-6", "Monu6BlindEnvCfg", "Monu6BlindPPOCfg"),
    ("Monu-BlindLong-6", "Monu6BlindLongEnvCfg", "Monu6BlindLongPPOCfg"),
    ("Monu-BlindSlow-6", "Monu6BlindSlowEnvCfg", "Monu6BlindSlowPPOCfg"),
    ("Monu-BlindSlowL1-6", "Monu6BlindSlowL1EnvCfg", "Monu6BlindSlowL1PPOCfg"),
    *[(f"Monu-Buy{k}-6", f"Buy{k}EnvCfg", f"Buy{k}PPOCfg") for k in ("60W02", "60W06", "45W02", "45W06")],
    *[(f"Monu-Stab{v}-6", f"Stab{v}EnvCfg", f"Stab{v}PPOCfg") for v in ("A", "B", "C", "D", "E", "F", "F60W02", "F45W06", "F45W02")],
]


def register() -> None:
    for task, env_cfg, agent in TASKS:
        if task in gym.registry:
            continue
        gym.register(
            id=task,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"{__name__}.env_cfg:{env_cfg}",
                "rsl_rl_cfg_entry_point": f"{__name__}.agents:{agent}",
                "default_agent": "rsl_rl",
            },
        )


register()
