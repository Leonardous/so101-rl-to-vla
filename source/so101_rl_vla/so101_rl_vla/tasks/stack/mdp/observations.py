from __future__ import annotations

import torch
from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformer

from ..constants import SMALL_CUBE_HALF_HEIGHT, TARGET_CUBE_HALF_HEIGHT


def task_state(env, movable_cfg=SceneEntityCfg("movable_cube"), target_cfg=SceneEntityCfg("target_cube"), ee_cfg=SceneEntityCfg("ee_frame")) -> torch.Tensor:
    """返回 PPO 使用的真值任务状态，全部转换到各并行环境的局部坐标。"""
    movable: RigidObject = env.scene[movable_cfg.name]
    target: RigidObject = env.scene[target_cfg.name]
    ee: FrameTransformer = env.scene[ee_cfg.name]
    origin = env.scene.env_origins
    movable_pos = movable.data.root_pos_w - origin
    target_pos = target.data.root_pos_w - origin
    ee_pos = ee.data.target_pos_w[:, 0] - origin
    return torch.cat((movable_pos, movable.data.root_quat_w, target_pos, ee_pos, movable_pos - ee_pos, movable_pos - target_pos), dim=-1)


def task_phase(env, target_lift=0.12, min_lift=0.0, xy_tolerance=0.035, height_tolerance=0.018) -> torch.Tensor:
    """返回由环境状态判定的堆叠阶段，范围为 0 至 4。"""
    small = env.scene["movable_cube"].data.root_pos_w
    large = env.scene["target_cube"].data.root_pos_w
    ee = env.scene["ee_frame"].data.target_pos_w[:, 0]
    table_height = env.scene.env_origins[:, 2] + SMALL_CUBE_HALF_HEIGHT
    stack_height = large[:, 2] + TARGET_CUBE_HALF_HEIGHT + SMALL_CUBE_HALF_HEIGHT
    lift_height = small[:, 2] - table_height
    xy_distance = torch.linalg.vector_norm((small - large)[:, :2], dim=-1)
    tcp_distance = torch.linalg.vector_norm(small - ee, dim=-1)
    closed = env.action_manager.get_term("gripper").raw_actions[:, 0] < 0.0
    held = closed & (tcp_distance < 0.04) & (lift_height > min_lift)
    phase = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    phase = torch.where(held, torch.ones_like(phase), phase)
    phase = torch.where(held & (lift_height >= target_lift - 0.04), torch.full_like(phase, 2.0), phase)
    phase = torch.where(
        held & (xy_distance < xy_tolerance) & (small[:, 2] > stack_height + height_tolerance),
        torch.full_like(phase, 3.0),
        phase,
    )
    released = (~closed) & (xy_distance < xy_tolerance) & (torch.abs(small[:, 2] - stack_height) < height_tolerance)
    phase = torch.where(released, torch.full_like(phase, 4.0), phase)
    return phase.unsqueeze(-1)


def task_success(env, xy_tolerance=0.035, height_tolerance=0.018, release_distance=0.055) -> torch.Tensor:
    """小方块位于大方块顶面，且末端已经松开并离开，才算成功。"""
    small = env.scene["movable_cube"].data.root_pos_w
    large = env.scene["target_cube"].data.root_pos_w
    ee = env.scene["ee_frame"].data.target_pos_w[:, 0]
    expected_z = large[:, 2] + TARGET_CUBE_HALF_HEIGHT + SMALL_CUBE_HALF_HEIGHT
    centered = torch.linalg.vector_norm((small - large)[:, :2], dim=-1) < xy_tolerance
    correct_height = torch.abs(small[:, 2] - expected_z) < height_tolerance
    released = torch.linalg.vector_norm(ee - small, dim=-1) > release_distance
    return centered & correct_height & released
