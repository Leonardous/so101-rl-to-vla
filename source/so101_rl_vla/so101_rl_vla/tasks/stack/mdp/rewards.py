from __future__ import annotations

import torch
from isaaclab.utils.math import quat_apply

from ..constants import SMALL_CUBE_HALF_HEIGHT, TARGET_CUBE_HALF_HEIGHT

def _stack_height(env):
    large_z = env.scene["target_cube"].data.root_pos_w[:, 2]
    return large_z + TARGET_CUBE_HALF_HEIGHT + SMALL_CUBE_HALF_HEIGHT

def _closed_gripper(env):
    return env.action_manager.get_term("gripper").raw_actions[:, 0] < 0.0


def _previous_value(env, attribute, current):
    """返回每个环境上一控制步的值，并更新缓存。"""
    previous = getattr(env, attribute, None)
    if previous is None or previous.shape != current.shape or previous.device != current.device:
        previous = current.clone()
        setattr(env, attribute, previous)
    delta = current - previous
    previous.copy_(current)
    return delta

def reach_small_cube(env, std=0.05, max_distance=0.15):
    """阶段 1：仅在 TCP 足够接近小方块时提供有上限的接近奖励。"""
    if std <= 0.0 or max_distance <= 0.0:
        raise ValueError("std 和 max_distance 必须大于 0")
    small = env.scene["movable_cube"].data.root_pos_w
    ee = env.scene["ee_frame"].data.target_pos_w[:, 0]
    distance = torch.linalg.vector_norm(small - ee, dim=-1)
    return torch.where(distance < max_distance, 1.0 - torch.tanh(distance / std), torch.zeros_like(distance))

def close_gripper_near_cube(env, std=0.02, max_distance=0.035):
    """在夹持中心靠近小方块时引导闭合夹爪，连接接近与离散抓稳奖励。"""
    if std <= 0.0 or max_distance <= 0.0:
        raise ValueError("std 和 max_distance 必须大于 0")
    small = env.scene["movable_cube"].data.root_pos_w
    ee = env.scene["ee_frame"].data.target_pos_w[:, 0]
    distance = torch.linalg.vector_norm(small - ee, dim=-1)
    close_reward = 1.0 - torch.tanh(distance / std)
    return _closed_gripper(env).float() * torch.where(
        distance < max_distance, close_reward, torch.zeros_like(distance)
    )

def stable_grasp(env, xy_tolerance=0.018, z_tolerance=0.028, min_lift=0.008):
    """阶段 2：夹爪闭合、方块位于两指中心且离桌时给离散抓稳奖励。

    当前 SO-ARM101 资产未配置左右指尖接触传感器，因此以两指中心 TCP 的横向和
    高度对准约束排除对角线擦碰；后续接入双指接触力后可将此门控替换为接触判定。
    """
    if xy_tolerance <= 0.0 or z_tolerance <= 0.0 or min_lift < 0.0:
        raise ValueError("抓取容差必须大于 0，min_lift 必须大于或等于 0")
    small = env.scene["movable_cube"].data.root_pos_w
    ee = env.scene["ee_frame"].data.target_pos_w[:, 0]
    xy_aligned = torch.linalg.vector_norm((small - ee)[:, :2], dim=-1) < xy_tolerance
    z_aligned = torch.abs(small[:, 2] - ee[:, 2]) < z_tolerance
    table_height = env.scene.env_origins[:, 2] + SMALL_CUBE_HALF_HEIGHT
    lifted = small[:, 2] > table_height + min_lift
    return (_closed_gripper(env) & xy_aligned & z_aligned & lifted).float()

def lift_to_transfer_height(env, target_lift=0.12, min_lift=0.005, xy_tolerance=0.025, z_tolerance=0.035):
    """阶段 3：方块离桌超过 0.5 cm 后连续奖励向运输高度抬升。"""
    if target_lift <= min_lift or min_lift < 0.0 or xy_tolerance <= 0.0 or z_tolerance <= 0.0:
        raise ValueError("target_lift 必须大于 min_lift，且对齐容差必须大于 0")
    small = env.scene["movable_cube"].data.root_pos_w
    ee = env.scene["ee_frame"].data.target_pos_w[:, 0]
    table_height = env.scene.env_origins[:, 2] + SMALL_CUBE_HALF_HEIGHT
    lift_height = small[:, 2] - table_height
    xy_aligned = torch.linalg.vector_norm((small - ee)[:, :2], dim=-1) < xy_tolerance
    z_aligned = torch.abs(small[:, 2] - ee[:, 2]) < z_tolerance
    held = _closed_gripper(env) & xy_aligned & z_aligned
    lift_progress = torch.clamp((lift_height - min_lift) / (target_lift - min_lift), min=0.0, max=1.0)
    return held.float() * lift_progress

def gripper_upward_penalty(env, min_lift=0.025, max_downward_z=-0.5, trend_scale=0.02):
    """夹爪偏离朝下范围后，继续向上翻转才产生惩罚。"""
    if min_lift < 0.0 or not -1.0 <= max_downward_z < 1.0 or trend_scale <= 0.0:
        raise ValueError("min_lift、max_downward_z 或 trend_scale 参数无效")
    small = env.scene["movable_cube"].data.root_pos_w
    ee_quat = env.scene["ee_frame"].data.target_quat_w[:, 0]
    finger_axis = torch.zeros_like(small)
    finger_axis[:, 2] = -1.0
    finger_direction = quat_apply(ee_quat, finger_axis)
    upward_trend = _previous_value(env, "_gripper_finger_z", finger_direction[:, 2])
    table_height = env.scene.env_origins[:, 2] + SMALL_CUBE_HALF_HEIGHT
    lifted = small[:, 2] > table_height + min_lift
    outside_downward_range = finger_direction[:, 2] > max_downward_z
    return lifted.float() * outside_downward_range.float() * torch.clamp(upward_trend / trend_scale, min=0.0, max=1.0)


def shoulder_elbow_lift_guidance(env, min_lift=0.025, joint_change_scale=0.25):
    """小方块离桌后奖励肩肘参与抬升，避免只用腕关节改变末端高度。"""
    if min_lift < 0.0 or joint_change_scale <= 0.0:
        raise ValueError("min_lift 必须大于或等于 0，joint_change_scale 必须大于 0")
    robot = env.scene["robot"]
    joint_pos = robot.data.joint_pos
    shoulder_lift_id = robot.find_joints("shoulder_lift")[0][0]
    elbow_flex_id = robot.find_joints("elbow_flex")[0][0]
    shoulder_elbow_change = torch.abs(joint_pos[:, shoulder_lift_id]) + torch.abs(joint_pos[:, elbow_flex_id])
    small_z = env.scene["movable_cube"].data.root_pos_w[:, 2]
    table_height = env.scene.env_origins[:, 2] + SMALL_CUBE_HALF_HEIGHT
    lifted = small_z > table_height + min_lift
    return lifted.float() * torch.tanh(shoulder_elbow_change / joint_change_scale)


def wrist_flex_deviation_penalty(env, min_lift=0.025, neutral_position=1.57, tolerance=0.15, std=0.25):
    """方块离桌后惩罚 wrist_flex 偏离朝下的默认姿态。"""
    if min_lift < 0.0 or tolerance < 0.0 or std <= 0.0:
        raise ValueError("min_lift 和 tolerance 必须大于或等于 0，std 必须大于 0")
    robot = env.scene["robot"]
    wrist_flex_id = robot.find_joints("wrist_flex")[0][0]
    deviation = torch.clamp(torch.abs(robot.data.joint_pos[:, wrist_flex_id] - neutral_position) - tolerance, min=0.0)
    small_z = env.scene["movable_cube"].data.root_pos_w[:, 2]
    table_height = env.scene.env_origins[:, 2] + SMALL_CUBE_HALF_HEIGHT
    lifted = small_z > table_height + min_lift
    return lifted.float() * torch.tanh(deviation / std)


def transport_xy_alignment(env, target_lift=0.12, min_lift=0.0, height_std=0.10, xy_std=0.15, hold_distance=0.04):
    """阶段 4：仅抓稳时，按小方块相对目标 XY 距离的单步变化给奖惩。"""
    if target_lift <= min_lift or min_lift < 0.0 or height_std <= 0.0 or xy_std <= 0.0:
        raise ValueError("运输奖励参数必须大于 0")
    if hold_distance <= 0.0:
        raise ValueError("hold_distance 必须大于 0")
    small = env.scene["movable_cube"].data.root_pos_w
    large = env.scene["target_cube"].data.root_pos_w
    ee = env.scene["ee_frame"].data.target_pos_w[:, 0]
    table_height = env.scene.env_origins[:, 2] + SMALL_CUBE_HALF_HEIGHT
    lift_height = small[:, 2] - table_height
    # 与 lift 奖励从离桌起重叠，保证抓住方块后立即存在朝目标移动的连续梯度。
    # 较大的 XY 标准差让远离目标时仍有可学习的正反馈，接近中心时再逐渐变陡。
    lifted_gate = torch.clamp((lift_height - min_lift) / (target_lift - min_lift), min=0.0, max=1.0)
    height_alignment = 1.0 - torch.tanh(torch.abs(lift_height - target_lift) / height_std)
    xy_distance = torch.linalg.vector_norm((small - large)[:, :2], dim=-1)
    # 上一帧距离减当前距离：靠近为正、远离为负。缓存持续更新，避免在
    # 门控重新打开的第一帧把此前未抓住时的位移误算成运输趋势。
    distance_progress = -_previous_value(env, "_transport_xy_distance", xy_distance)
    xy_trend = torch.clamp(distance_progress / xy_std, min=-1.0, max=1.0)
    held = _closed_gripper(env) & (torch.linalg.vector_norm(small - ee, dim=-1) < hold_distance)
    return held.float() * lifted_gate * height_alignment * xy_trend

def lower_onto_target(env, xy_tolerance=0.035, height_window=0.06, hold_distance=0.04):
    """阶段 5：仅在仍抓住方块时，奖励向目标顶面受控下降。"""
    if xy_tolerance <= 0.0 or height_window <= 0.0 or hold_distance <= 0.0:
        raise ValueError("xy_tolerance、height_window 和 hold_distance 必须大于 0")
    small = env.scene["movable_cube"].data.root_pos_w
    large = env.scene["target_cube"].data.root_pos_w
    ee = env.scene["ee_frame"].data.target_pos_w[:, 0]
    xy_aligned = torch.linalg.vector_norm((small - large)[:, :2], dim=-1) < xy_tolerance
    height_above_target = small[:, 2] - _stack_height(env)
    descending_progress = 1.0 - torch.clamp(height_above_target / height_window, min=0.0, max=1.0)
    held = _closed_gripper(env) & (torch.linalg.vector_norm(small - ee, dim=-1) < hold_distance)
    return held.float() * xy_aligned.float() * descending_progress


def target_cube_displacement(env, tolerance=0.01):
    """返回蓝色目标块相对本轮出生位置的超额位移。"""
    if tolerance < 0.0:
        raise ValueError("tolerance 必须大于或等于 0")
    if not hasattr(env, "_target_cube_spawn_xy_local"):
        return torch.zeros(env.num_envs, device=env.device)
    target = env.scene["target_cube"].data.root_pos_w
    origin = env.scene.env_origins
    spawn_pos = torch.zeros_like(target)
    spawn_pos[:, :2] = env._target_cube_spawn_xy_local
    spawn_pos[:, 2] = TARGET_CUBE_HALF_HEIGHT
    displacement = torch.linalg.vector_norm(target - origin - spawn_pos, dim=-1)
    return torch.clamp(displacement - tolerance, min=0.0)


def target_cube_displaced(env, maximum_displacement=0.35):
    """蓝色块被撞离出生位置过远时终止，丢弃异常物理轨迹。"""
    if maximum_displacement <= 0.0:
        raise ValueError("maximum_displacement 必须大于 0")
    return target_cube_displacement(env, tolerance=0.0) > maximum_displacement

def release_on_target(env, xy_tolerance=0.035, height_tolerance=0.018):
    """阶段 6：方块居中且接近顶面时，松开夹爪给离散奖励。"""
    if xy_tolerance <= 0.0 or height_tolerance <= 0.0:
        raise ValueError("放置容差必须大于 0")
    small = env.scene["movable_cube"].data.root_pos_w
    large = env.scene["target_cube"].data.root_pos_w
    xy_aligned = torch.linalg.vector_norm((small - large)[:, :2], dim=-1) < xy_tolerance
    at_stack_height = torch.abs(small[:, 2] - _stack_height(env)) < height_tolerance
    return (xy_aligned & at_stack_height & ~_closed_gripper(env)).float()

def stack_success_reward(env):
    """完成堆叠并使末端离开后给最终成功奖励。"""
    from .observations import task_success

    return task_success(env).float()
