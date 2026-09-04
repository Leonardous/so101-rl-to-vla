"""回放 RSL-RL PPO，并把成功 episode 录制为双相机 HDF5 数据。

数据中的 action 是 PPO 的 6 维环境动作；VLA 评测时也向同一环境动作接口输出，
从而杜绝“关节弧度与归一化 PPO 动作混用”的隐蔽错误。
"""

import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--output", default="datasets/ppo_success.hdf5")
parser.add_argument("--episodes", type=int, default=500)
parser.add_argument("--max-steps", type=int, default=500)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
launcher = AppLauncher(args)
simulation_app = launcher.app

import gymnasium as gym
import torch
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner

import so101_rl_vla.tasks  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parent))
from domain_randomization import randomize_visuals
from hdf5_writer import EpisodeWriter

TASK = "SO101-RL2VLA-Stack-Collect-v0"


def main():
    env_cfg = parse_env_cfg(TASK, device=args.device, num_envs=1)
    agent_cfg = load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point")
    raw_env = gym.make(TASK, cfg=env_cfg)
    env = RslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    writer = EpisodeWriter(args.output)

    observations, _ = env.get_observations()
    saved = 0
    params = randomize_visuals(env.unwrapped.sim.stage)
    writer.begin(params)
    with torch.inference_mode():
        while simulation_app.is_running() and saved < args.episodes:
            state = env.unwrapped.scene["robot"].data.joint_pos[0].cpu().numpy()
            wrist = env.unwrapped.scene["wrist_camera"].data.output["rgb"][0].cpu().numpy()
            scene = env.unwrapped.scene["scene_camera"].data.output["rgb"][0].cpu().numpy()
            actions = policy(observations)
            actions = torch.clamp(actions, -agent_cfg.clip_actions, agent_cfg.clip_actions)
            next_obs, rewards, dones, extras = env.step(actions)
            writer.append(state, actions[0].cpu().numpy(), wrist, scene, rewards[0].item())
            observations = next_obs

            if bool(dones[0]):
                # Termination Manager 会给出具体终止项；仅成功轨迹进入训练集。
                episode_log = extras.get("log", {})
                # Isaac Lab 在自动 reset 前把各终止项计数写入 extras。
                success = float(episode_log.get("Episode_Termination/success", 0.0)) > 0.0
                if success:
                    result = writer.save()
                    saved += 1
                    print(f"[采集] 成功 {saved}/{args.episodes}: demo_{result[0]}，{result[1]} 帧")
                else:
                    writer.discard()
                params = randomize_visuals(env.unwrapped.sim.stage)
                writer.begin(params)

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
