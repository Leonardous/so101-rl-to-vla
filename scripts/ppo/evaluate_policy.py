"""在固定数量的 episode 上评估 SO101 PPO checkpoint。

该脚本只读取 checkpoint，不保存模型、视频或日志。Isaac Lab 会在 ``step`` 内自动
重置已经结束的并行环境，因此这里在 ``_reset_idx`` 调用前捕获 episode 的最终状态，
避免把重置后新方块的位置混入上一个 episode 的统计。
"""

from __future__ import annotations

import argparse
import types
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="有限 episode 的 SO101 PPO 策略评估")
parser.add_argument("--checkpoint", type=str, required=True, help="待评估的 RSL-RL checkpoint 路径")
parser.add_argument("--episodes", type=int, default=64, help="累计完成多少个 episode 后退出")
parser.add_argument("--num_envs", "--num-envs", dest="num_envs", type=int, default=32, help="并行环境数")
parser.add_argument("--seed", type=int, default=42, help="环境随机种子")
parser.add_argument("--task", type=str, default="SO101-RL2VLA-Stack-v0", help="Isaac Lab 任务名")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.episodes <= 0:
    parser.error("--episodes 必须大于 0")
if args_cli.num_envs <= 0:
    parser.error("--num_envs 必须大于 0")

checkpoint_path = Path(args_cli.checkpoint).expanduser().resolve()
if not checkpoint_path.is_file():
    parser.error(f"checkpoint 不存在：{checkpoint_path}")

# 评估不需要窗口或相机；强制 headless，确保脚本可无人值守地自动退出。
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils import load_cfg_from_registry

import isaaclab_tasks  # noqa: F401  # 注册 Isaac Lab 内置任务
import so101_rl_vla.tasks  # noqa: F401  # 注册本工程任务


class EpisodeTracker:
    """在 GPU 上累计各并行环境当前 episode 的诊断量。"""

    def __init__(self, env):
        self.env = env
        self.device = env.device
        self.num_envs = env.num_envs
        self.all_env_ids = torch.arange(self.num_envs, device=self.device)

        self.start_z = torch.zeros(self.num_envs, device=self.device)
        self.start_xy = torch.zeros((self.num_envs, 2), device=self.device)
        self.max_lift = torch.zeros(self.num_envs, device=self.device)
        self.min_tcp_distance = torch.full((self.num_envs,), torch.inf, device=self.device)
        self.max_xy_drift = torch.zeros(self.num_envs, device=self.device)
        self.ever_lifted = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.step_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.closed_action_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        self.completed_count = 0
        self.completed: dict[str, list[torch.Tensor]] = {
            "success": [],
            "ever_lifted": [],
            "max_lift": [],
            "min_tcp_distance": [],
            "max_xy_drift": [],
            "step_count": [],
            "closed_action_count": [],
        }
        self.start_new_episodes(self.all_env_ids)

    def _current_positions(self):
        cube_pos = self.env.scene["movable_cube"].data.root_pos_w
        tcp_pos = self.env.scene["ee_frame"].data.target_pos_w[:, 0]
        return cube_pos, tcp_pos

    def start_new_episodes(self, env_ids: torch.Tensor):
        """用自动 reset 后的新状态初始化对应环境的统计缓存。"""
        if env_ids.numel() == 0:
            return
        cube_pos, _ = self._current_positions()
        self.start_z[env_ids] = cube_pos[env_ids, 2]
        self.start_xy[env_ids] = cube_pos[env_ids, :2]
        self.max_lift[env_ids] = 0.0
        self.min_tcp_distance[env_ids] = torch.inf
        self.max_xy_drift[env_ids] = 0.0
        self.ever_lifted[env_ids] = False
        self.step_count[env_ids] = 0
        self.closed_action_count[env_ids] = 0
        self.capture_state(env_ids)

    def capture_state(self, env_ids: torch.Tensor):
        """将当前物理状态合并进指定环境的 episode 极值。"""
        if env_ids.numel() == 0:
            return
        cube_pos, tcp_pos = self._current_positions()
        lift = cube_pos[env_ids, 2] - self.start_z[env_ids]
        tcp_distance = torch.linalg.vector_norm(cube_pos[env_ids] - tcp_pos[env_ids], dim=-1)
        xy_drift = torch.linalg.vector_norm(cube_pos[env_ids, :2] - self.start_xy[env_ids], dim=-1)

        self.max_lift[env_ids] = torch.maximum(self.max_lift[env_ids], lift)
        self.min_tcp_distance[env_ids] = torch.minimum(self.min_tcp_distance[env_ids], tcp_distance)
        self.max_xy_drift[env_ids] = torch.maximum(self.max_xy_drift[env_ids], xy_drift)
        self.ever_lifted[env_ids] |= lift > 0.01

    def record_actions(self, actions: torch.Tensor):
        """统计策略动作；本任务最后一维小于零表示闭合夹爪。"""
        self.step_count += 1
        self.closed_action_count += (actions[:, -1] < 0.0).long()

    def complete_episodes(self, env_ids: torch.Tensor, success: torch.Tensor):
        """在 Isaac Lab 重置环境之前保存已经结束的 episode。"""
        if env_ids.numel() == 0:
            return
        self.capture_state(env_ids)
        values = {
            "success": success[env_ids].float(),
            "ever_lifted": self.ever_lifted[env_ids].float(),
            "max_lift": self.max_lift[env_ids],
            "min_tcp_distance": self.min_tcp_distance[env_ids],
            "max_xy_drift": self.max_xy_drift[env_ids],
            "step_count": self.step_count[env_ids],
            "closed_action_count": self.closed_action_count[env_ids],
        }
        for name, value in values.items():
            self.completed[name].append(value.detach().cpu())
        self.completed_count += env_ids.numel()

    def result(self, episode_limit: int) -> dict[str, torch.Tensor]:
        """按完成顺序截取用户要求数量的 episode。"""
        return {
            name: torch.cat(chunks, dim=0)[:episode_limit]
            for name, chunks in self.completed.items()
        }


def print_result(result: dict[str, torch.Tensor], checkpoint: Path):
    episode_count = len(result["success"])
    success_count = int(result["success"].sum().item())
    lifted_count = int(result["ever_lifted"].sum().item())
    total_steps = int(result["step_count"].sum().item())
    total_closed = int(result["closed_action_count"].sum().item())
    closed_fraction = total_closed / total_steps if total_steps > 0 else 0.0

    print("\n========== SO101 PPO 评估结果 ==========", flush=True)
    print(f"checkpoint：{checkpoint}", flush=True)
    print(f"episode 数：{episode_count}", flush=True)
    print(f"成功率：{success_count / episode_count:.2%} ({success_count}/{episode_count})", flush=True)
    print(
        f"曾抬起比例（相对出生中心高度 > 1 cm）："
        f"{lifted_count / episode_count:.2%} ({lifted_count}/{episode_count})",
        flush=True,
    )
    print(
        f"最大抬升高度：episode 均值 {result['max_lift'].mean().item():.4f} m；"
        f"全局最大值 {result['max_lift'].max().item():.4f} m",
        flush=True,
    )
    print(f"最小 TCP-方块距离均值：{result['min_tcp_distance'].mean().item():.4f} m", flush=True)
    print(f"方块最大 XY 漂移均值：{result['max_xy_drift'].mean().item():.4f} m", flush=True)
    print(f"夹爪闭合动作比例：{closed_fraction:.2%} ({total_closed}/{total_steps})", flush=True)


def main():
    env = None
    try:
        env_cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
        agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
        env_cfg.scene.num_envs = args_cli.num_envs
        env_cfg.seed = args_cli.seed
        agent_cfg.seed = args_cli.seed
        if args_cli.device is not None:
            env_cfg.sim.device = args_cli.device
            agent_cfg.device = args_cli.device

        gym_env = gym.make(args_cli.task, cfg=env_cfg)
        env = RslRlVecEnvWrapper(gym_env, clip_actions=agent_cfg.clip_actions)

        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(str(checkpoint_path))
        # get_inference_policy 返回 actor 均值，不采样训练时的高斯噪声。
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        obs, _ = env.get_observations()

        tracker = EpisodeTracker(env.unwrapped)
        base_env = env.unwrapped
        if "success" not in base_env.termination_manager.active_terms:
            raise RuntimeError(f"任务 {args_cli.task} 没有名为 success 的终止项")

        # ManagerBasedRLEnv.step 会先 reset 再返回。临时包装实例方法，在 reset 前
        # 捕获最终物理状态；该修改只存在于当前评估进程，不会写回环境或配置。
        original_reset_idx = base_env._reset_idx

        def capturing_reset_idx(self, env_ids):
            success = self.termination_manager.get_term("success")
            tracker.complete_episodes(env_ids, success)
            original_reset_idx(env_ids)

        base_env._reset_idx = types.MethodType(capturing_reset_idx, base_env)

        while simulation_app.is_running() and tracker.completed_count < args_cli.episodes:
            with torch.inference_mode():
                actions = policy(obs)
            tracker.record_actions(actions)
            obs, _, dones, _ = env.step(actions)

            done_mask = dones.bool()
            active_ids = torch.nonzero(~done_mask, as_tuple=False).squeeze(-1)
            done_ids = torch.nonzero(done_mask, as_tuple=False).squeeze(-1)
            tracker.capture_state(active_ids)
            # 此时 done 环境已经由 Isaac Lab 自动 reset，可开始下一 episode。
            tracker.start_new_episodes(done_ids)

        if tracker.completed_count < args_cli.episodes:
            raise RuntimeError(
                f"仿真提前结束：只完成 {tracker.completed_count}/{args_cli.episodes} 个 episode"
            )
        print_result(tracker.result(args_cli.episodes), checkpoint_path)
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
