from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class SO101StackPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """低维状态 PPO；网络无需处理图像。"""

    num_steps_per_env = 32
    max_iterations = 3000
    save_interval = 50
    # 观察维度和奖励均已改变，必须使用新目录，禁止误加载旧 checkpoint。
    experiment_name = "so101_rl2vla_stack_soarm101_grasp_v2"
    empirical_normalization = True
    clip_actions = 1.0
    policy = RslRlPpoActorCriticCfg(
        # 对准策略已出现后，适度提高早期动作采样方差，增加闭爪并抬升的探索次数。
        init_noise_std=1.25,
        actor_hidden_dims=[512, 256, 128, 128],
        critic_hidden_dims=[512, 256, 128, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.012,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-4,
        schedule="adaptive",
        gamma=0.98,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
