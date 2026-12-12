from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity.config.go2.agents.rsl_rl_ppo_cfg import UnitreeGo2RoughPPORunnerCfg


@configclass
class Monu4PPOCfg(UnitreeGo2RoughPPORunnerCfg):
    experiment_name = "monu4"
    max_iterations = 2000


@configclass
class Monu6PPOCfg(Monu4PPOCfg):
    experiment_name = "monu6"


@configclass
class Monu8PPOCfg(Monu4PPOCfg):
    experiment_name = "monu8"


@configclass
class Monu6BlindPPOCfg(Monu4PPOCfg):
    experiment_name = "monu6_blind"
    max_iterations = 6000

    def __post_init__(self):
        super().__post_init__()
        self.obs_groups = {"actor": ["policy"], "critic": ["critic"]}


@configclass
class Monu6BlindLongPPOCfg(Monu6BlindPPOCfg):
    experiment_name = "monu6_blindlong"


@configclass
class Monu6BlindSlowPPOCfg(Monu6BlindPPOCfg):
    experiment_name = "monu6_blindslow"


@configclass
class Monu6BlindSlowL1PPOCfg(Monu6BlindPPOCfg):
    experiment_name = "monu6_blindslowl1"


@configclass
class Buy60W02PPOCfg(Monu4PPOCfg):
    experiment_name = "buy60W02"
    max_iterations = 3000


@configclass
class Buy60W06PPOCfg(Monu4PPOCfg):
    experiment_name = "buy60W06"
    max_iterations = 3000


@configclass
class Buy45W02PPOCfg(Monu4PPOCfg):
    experiment_name = "buy45W02"
    max_iterations = 3000


@configclass
class Buy45W06PPOCfg(Monu4PPOCfg):
    experiment_name = "buy45W06"
    max_iterations = 3000


@configclass
class StabAPPOCfg(Monu4PPOCfg):
    experiment_name = "stabA"
    max_iterations = 2000


@configclass
class StabBPPOCfg(StabAPPOCfg):
    experiment_name = "stabB"

    def __post_init__(self):
        super().__post_init__()
        self.obs_groups = {"actor": ["policy"], "critic": ["critic"]}


@configclass
class StabCPPOCfg(StabAPPOCfg):
    experiment_name = "stabC"


@configclass
class StabDPPOCfg(StabAPPOCfg):
    experiment_name = "stabD"

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.entropy_coef = 0.03


@configclass
class StabEPPOCfg(StabAPPOCfg):
    experiment_name = "stabE"
    max_iterations = 1000  # 이어 학습할 때는 추가 횟수


@configclass
class StabFPPOCfg(StabAPPOCfg):
    experiment_name = "stabF"


@configclass
class StabF60W02PPOCfg(StabAPPOCfg):
    experiment_name = "stabF60W02"


@configclass
class StabF45W06PPOCfg(StabAPPOCfg):
    experiment_name = "stabF45W06"


@configclass
class StabF45W02PPOCfg(StabAPPOCfg):
    experiment_name = "stabF45W02"
