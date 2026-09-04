"""检查 SO-ARM101 两侧夹指接触传感器和基础夹持能力。

该脚本不训练策略。它用离线运动学求得的一组动作张开夹爪接近固定方块、闭合，
再将 TCP 抬高。整个过程不瞬移方块，用于修改 URDF、碰撞体或接触阈值后的
快速回归检查。
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="SO-ARM101 双指接触自检")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app


import gymnasium as gym
import torch

from isaaclab_tasks.utils import parse_env_cfg

import so101_rl_vla.tasks  # noqa: F401


TASK = "SO101-RL2VLA-Stack-v0"


def contact_force(scene, name):
    """返回每个环境中过滤到小方块的最大法向接触力。"""
    forces = scene[name].data.force_matrix_w
    return torch.linalg.vector_norm(forces, dim=-1).amax(dim=(-1, -2))


def main():
    # 用 7x7 网格同时扫描方块相对当前 TCP 的 XY 偏差，验证真实碰撞体的夹持中心。
    offsets = torch.cartesian_prod(
        torch.linspace(-0.024, 0.024, 7),
        torch.linspace(-0.024, 0.024, 7),
    )
    num_envs = len(offsets)
    cfg = parse_env_cfg(TASK, device=args.device, num_envs=num_envs)
    cfg.seed = 7
    env = gym.make(TASK, cfg=cfg)
    env.reset(seed=7)
    base_env = env.unwrapped
    scene = base_env.scene

    # 动作语义是 default_joint_pos + 0.5 * action。这两组动作分别对应固定方块
    # 中心附近和其正上方约 6 cm，均保持指尖方向向下。
    grasp_action = torch.tensor(
        [[0.73351, 0.01326, 1.0, -0.55008, -1.0, 1.0]], device=base_env.device
    ).repeat(num_envs, 1)
    lift_action = torch.tensor(
        [[0.85833, -0.85286, 0.92355, -0.06909, 0.99921, -1.0]], device=base_env.device
    ).repeat(num_envs, 1)
    default_open = torch.zeros((num_envs, 6), device=base_env.device)
    default_open[:, -1] = 1.0

    # 先让夹爪完全张开。
    for _ in range(40):
        env.step(default_open)

    cube = scene["movable_cube"]
    offsets = offsets.to(base_env.device)
    cube_pose = cube.data.root_pose_w.clone()
    cube_pose[:, 0] = scene.env_origins[:, 0] + 0.18 + offsets[:, 0]
    cube_pose[:, 1] = scene.env_origins[:, 1] - 0.06 + offsets[:, 1]
    cube_pose[:, 2] = 0.0125
    cube.write_root_pose_to_sim(cube_pose)
    cube.write_root_velocity_to_sim(torch.zeros((num_envs, 6), device=base_env.device))
    start_cube_z = cube.data.root_pos_w[:, 2].clone()

    max_fixed = torch.zeros(num_envs, device=base_env.device)
    max_moving = torch.zeros(num_envs, device=base_env.device)
    consecutive_both = torch.zeros(num_envs, dtype=torch.long, device=base_env.device)
    max_consecutive_both = torch.zeros_like(consecutive_both)

    def step_and_measure(action):
        nonlocal max_fixed, max_moving, consecutive_both, max_consecutive_both
        env.step(action)
        fixed = contact_force(scene, "fixed_finger_contact")
        moving = contact_force(scene, "moving_finger_contact")
        max_fixed = torch.maximum(max_fixed, fixed)
        max_moving = torch.maximum(max_moving, moving)
        both = (fixed > 0.05) & (moving > 0.05)
        consecutive_both = torch.where(both, consecutive_both + 1, torch.zeros_like(consecutive_both))
        max_consecutive_both = torch.maximum(max_consecutive_both, consecutive_both)

    # 先张开接近，避免闭着夹爪把方块从桌面推走。
    for step in range(100):
        alpha = (step + 1) / 100.0
        action = default_open + alpha * (grasp_action - default_open)
        step_and_measure(action)
    for _ in range(20):
        step_and_measure(grasp_action)

    # 保持手臂姿态，先完成闭爪。
    closed_grasp_action = grasp_action.clone()
    closed_grasp_action[:, -1] = -1.0
    for _ in range(50):
        step_and_measure(closed_grasp_action)

    # 双指夹住后平滑抬高，并在顶部保持。
    for step in range(100):
        alpha = (step + 1) / 100.0
        action = closed_grasp_action + alpha * (lift_action - closed_grasp_action)
        step_and_measure(action)
    for _ in range(30):
        step_and_measure(lift_action)

    gripper_id = scene["robot"].find_joints("gripper")[0][0]
    gripper_pos = scene["robot"].data.joint_pos[:, gripper_id]
    cube_pos = cube.data.root_pos_w - scene.env_origins
    tcp_pos = scene["ee_frame"].data.target_pos_w[:, 0] - scene.env_origins
    final_distance = torch.linalg.vector_norm(cube_pos - tcp_pos, dim=-1)
    lift_height = cube.data.root_pos_w[:, 2] - start_cube_z
    success = (max_consecutive_both >= 3) & (lift_height > 0.03) & (final_distance < 0.04)
    score = lift_height - final_distance
    best_ids = torch.argsort(score, descending=True)[:5]

    print("\n========== SO-ARM101 夹爪接触自检 ==========", flush=True)
    print(f"扫描环境数：{num_envs}；成功夹起：{int(success.sum())}", flush=True)
    for env_id in best_ids.cpu().tolist():
        print(
            f"env={env_id:02d} offset_xy={offsets[env_id].cpu().tolist()} "
            f"lift={lift_height[env_id].item():.4f}m distance={final_distance[env_id].item():.4f}m "
            f"both_steps={int(max_consecutive_both[env_id])} "
            f"forces=({max_fixed[env_id].item():.3f},{max_moving[env_id].item():.3f})N "
            f"gripper={gripper_pos[env_id].item():.4f}rad "
            f"cube_minus_tcp={(cube_pos[env_id] - tcp_pos[env_id]).cpu().tolist()}",
            flush=True,
        )

    passed = bool(torch.any(success))
    env.close()
    if not passed:
        raise RuntimeError("夹爪接触自检失败：扫描范围内没有形成稳定双指接触并保持方块抬升。")
    simulation_app.close()


if __name__ == "__main__":
    main()
