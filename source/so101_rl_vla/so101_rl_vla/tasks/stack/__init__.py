"""注册训练、采集和 VLA 评测三个环境。"""

import gymnasium as gym

from . import agents

_COMMON = {
    "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:SO101StackPPORunnerCfg",
}

gym.register(
    id="SO101-RL2VLA-Stack-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={"env_cfg_entry_point": f"{__name__}.stack_env_cfg:SO101StackEnvCfg", **_COMMON},
    disable_env_checker=True,
)
gym.register(
    id="SO101-RL2VLA-Stack-Collect-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={"env_cfg_entry_point": f"{__name__}.stack_env_cfg:SO101StackCollectEnvCfg", **_COMMON},
    disable_env_checker=True,
)
gym.register(
    id="SO101-RL2VLA-Stack-Eval-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={"env_cfg_entry_point": f"{__name__}.stack_env_cfg:SO101StackEvalEnvCfg", **_COMMON},
    disable_env_checker=True,
)
