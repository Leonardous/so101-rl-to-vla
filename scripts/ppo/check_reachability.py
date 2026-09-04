"""用随机关节目标检查 SO101 是否覆盖当前方块工作区。

这不是训练脚本；它用于在改 USD、基座朝向或动作范围后快速发现“任务能运行但物体不可达”的问题。
"""

import argparse

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="检查 SO101 末端工作空间")
parser.add_argument("--samples", type=int, default=1024, help="总共采样的关节姿态数")
parser.add_argument("--num-envs", type=int, default=32, help="并行环境数；分批采样可避免重复克隆大 USD")
parser.add_argument("--settle-steps", type=int, default=45, help="每个姿态等待的控制步数")
parser.add_argument("--tolerance", type=float, default=0.045, help="认为目标可达的最大末端距离（米）")
parser.add_argument(
    "--action-limit",
    type=float,
    default=1.0,
    help="随机关节动作采样范围 [-limit, limit]；可用于验证缩小动作空间后的可达性",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

from isaaclab_tasks.utils import parse_env_cfg

import so101_rl_vla.tasks  # noqa: F401  # 注册环境
from so101_rl_vla.tasks.stack.constants import (
    SMALL_CUBE_HALF_HEIGHT,
    SMALL_CUBE_X_RANGE,
    SMALL_CUBE_Y_RANGE,
    TARGET_CUBE_HALF_HEIGHT,
    TARGET_CUBE_X_RANGE,
    TARGET_CUBE_Y_RANGE,
)


TASK = "SO101-RL2VLA-Stack-v0"


def _goal_grid(device):
    """覆盖拿取区、放置区，并检查桌面/抬起/堆叠三个高度。"""
    # 只组合真实会出现的位置和所需高度，避免检查不会生成物体的交叉区域。
    small = torch.cartesian_prod(
        torch.linspace(*SMALL_CUBE_X_RANGE, 7, device=device),
        torch.linspace(*SMALL_CUBE_Y_RANGE, 5, device=device),
        torch.tensor([SMALL_CUBE_HALF_HEIGHT, 0.075], device=device),
    )
    target = torch.cartesian_prod(
        torch.linspace(*TARGET_CUBE_X_RANGE, 7, device=device),
        torch.linspace(*TARGET_CUBE_Y_RANGE, 5, device=device),
        torch.tensor([0.075, TARGET_CUBE_HALF_HEIGHT + SMALL_CUBE_HALF_HEIGHT + TARGET_CUBE_HALF_HEIGHT], device=device),
    )
    return torch.cat((small, target), dim=0)


def main():
    if not 0.0 < args.action_limit <= 1.0:
        raise ValueError("--action-limit 必须位于 (0, 1] 内")
    torch.manual_seed(42)
    cfg = parse_env_cfg(TASK, device=args.device, num_envs=args.num_envs)
    cfg.seed = 42
    env = gym.make(TASK, cfg=cfg)
    env.reset(seed=42)

    scene = env.unwrapped.scene
    ee_batches, quat_batches, joint_batches = [], [], []
    # 每个并行环境固定一个关节目标，等待 PD 控制器收敛后读取末端位置。
    num_batches = (args.samples + args.num_envs - 1) // args.num_envs
    for _ in range(num_batches):
        actions = torch.empty((args.num_envs, 6), device=env.unwrapped.device).uniform_(
            -args.action_limit, args.action_limit
        )
        actions[:, 5] = 1.0  # 检查工作空间时保持夹爪张开。
        for _ in range(args.settle_steps):
            env.step(actions)
        ee_batches.append((scene["ee_frame"].data.target_pos_w[:, 0] - scene.env_origins).clone())
        quat_batches.append(scene["ee_frame"].data.target_quat_w[:, 0].clone())
        joint_batches.append(scene["robot"].data.joint_pos.clone())
    ee = torch.cat(ee_batches, dim=0)[: args.samples]
    ee_quat = torch.cat(quat_batches, dim=0)[: args.samples]
    joint_pos = torch.cat(joint_batches, dim=0)[: args.samples]
    goals = _goal_grid(ee.device)
    nearest = torch.cdist(goals, ee).amin(dim=1)
    covered = nearest < args.tolerance

    xyz_min = ee.amin(dim=0).cpu().tolist()
    xyz_max = ee.amax(dim=0).cpu().tolist()
    print(f"末端采样范围 min={xyz_min} max={xyz_max}", flush=True)
    print(
        f"工作区网格覆盖率={covered.float().mean().item():.1%} "
        f"({int(covered.sum())}/{len(covered)})，最差最近距离={nearest.max().item():.4f} m",
        flush=True,
    )

    # 顺便给出一个远离桌面的安全悬停姿态，便于重新选择机器人默认关节角。
    from isaaclab.utils.math import quat_apply

    # SO-ARM101 的手指从 gripper_link 沿 local -Z 伸出。
    local_finger_axis = torch.tensor([0.0, 0.0, -1.0], device=ee.device).repeat(len(ee), 1)
    finger_direction = quat_apply(ee_quat, local_finger_axis)
    downward_angle = torch.acos(torch.clamp(-finger_direction[:, 2], -1.0, 1.0))
    hover = torch.tensor([0.145, 0.0, 0.120], device=ee.device)
    hover_cost = torch.linalg.vector_norm(ee - hover, dim=-1) + 0.04 * downward_angle
    best = int(torch.argmin(hover_cost))
    print(
        f"推荐悬停样本：tcp={ee[best].cpu().tolist()} "
        f"down_angle={downward_angle[best].item():.3f} rad "
        f"joints={joint_pos[best].cpu().tolist()}",
        flush=True,
    )

    env.close()
    if covered.float().mean() < 0.80:
        raise SystemExit("可达性检查失败：不到 80% 的工作区网格落在容差内。")
    simulation_app.close()


if __name__ == "__main__":
    main()
