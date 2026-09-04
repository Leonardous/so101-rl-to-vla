from __future__ import annotations

import math
import torch

from ..constants import (
    SMALL_CUBE_HALF_HEIGHT,
    SMALL_CUBE_X_RANGE,
    SMALL_CUBE_Y_RANGE,
    TARGET_CUBE_HALF_HEIGHT,
    TARGET_CUBE_X_RANGE,
    TARGET_CUBE_Y_RANGE,
)


def _write_pose(obj, pos, yaw, env_ids, reset_velocity=True):
    count = len(env_ids)
    pose = obj.data.default_root_state[env_ids, :7].clone()
    pose[:, :3] = pos
    pose[:, 3] = torch.cos(yaw / 2)
    pose[:, 4:6] = 0.0
    pose[:, 6] = torch.sin(yaw / 2)
    obj.write_root_pose_to_sim(pose, env_ids=env_ids)
    # PhysX 不允许给 kinematic 刚体写速度。动态小方块需要清零速度，固定目标块只写 pose。
    if reset_velocity:
        obj.write_root_velocity_to_sim(torch.zeros((count, 6), device=pos.device), env_ids=env_ids)


def _resolve_env_ids(env, env_ids):
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    elif not isinstance(env_ids, torch.Tensor):
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=env.device)
    else:
        env_ids = env_ids.to(device=env.device, dtype=torch.long)
    return env_ids.reshape(-1)


def _sample_xy(env, count, x_range, y_range, position_fraction):
    """围绕范围中心采样 XY，并按课程比例缩放半宽。"""
    center = torch.tensor(
        ((x_range[0] + x_range[1]) * 0.5, (y_range[0] + y_range[1]) * 0.5), device=env.device
    )
    half_width = torch.tensor(
        ((x_range[1] - x_range[0]) * 0.5, (y_range[1] - y_range[0]) * 0.5), device=env.device
    )
    return center + torch.empty((count, 2), device=env.device).uniform_(-1.0, 1.0) * half_width * position_fraction


def _target_spawn_cache(env, env_ids, device):
    """返回目标块上一轮局部坐标及其有效掩码，必要时初始化缓存。"""
    cache_changed = (
        not hasattr(env, "_target_cube_spawn_xy_local")
        or env._target_cube_spawn_xy_local.shape != (env.num_envs, 2)
        or env._target_cube_spawn_xy_local.device != device
        or not hasattr(env, "_target_cube_spawn_valid")
        or env._target_cube_spawn_valid.shape != (env.num_envs,)
        or env._target_cube_spawn_valid.device != device
    )
    if cache_changed:
        env._target_cube_spawn_xy_local = torch.zeros((env.num_envs, 2), device=env.device)
        env._target_cube_spawn_valid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return env._target_cube_spawn_xy_local[env_ids], env._target_cube_spawn_valid[env_ids]


def _sample_target_xy(
    env,
    small_xy,
    previous_target_xy,
    has_previous_target,
    target_position_fraction,
    min_separation,
    min_target_reset_displacement,
    alternate_target_side,
    target_radius_range,
):
    """采样符合间距、臂展、左右交替及跨 episode 位移约束的目标位置。"""
    count = len(small_xy)
    large_xy = _sample_xy(env, count, TARGET_CUBE_X_RANGE, TARGET_CUBE_Y_RANGE, target_position_fraction)

    def invalid_target(candidate):
        overlaps_small = torch.linalg.vector_norm(small_xy - candidate, dim=-1) < min_separation
        radius = torch.linalg.vector_norm(candidate, dim=-1)
        outside_reach = (radius < target_radius_range[0]) | (radius > target_radius_range[1])
        repeats_previous = has_previous_target & (
            torch.linalg.vector_norm(candidate - previous_target_xy, dim=-1) < min_target_reset_displacement
        )
        repeats_side = has_previous_target & bool(alternate_target_side) & (
            candidate[:, 1] * previous_target_xy[:, 1] >= 0.0
        )
        return overlaps_small | outside_reach | repeats_previous | repeats_side

    invalid = invalid_target(large_xy)
    for _ in range(32):
        if not torch.any(invalid):
            break
        large_xy[invalid] = _sample_xy(
            env, count, TARGET_CUBE_X_RANGE, TARGET_CUBE_Y_RANGE, target_position_fraction
        )[invalid]
        invalid = invalid_target(large_xy)

    if not torch.any(invalid):
        return large_xy

    bad_ids = torch.nonzero(invalid, as_tuple=False).squeeze(-1)
    fallback_points = torch.cartesian_prod(
        torch.linspace(*TARGET_CUBE_X_RANGE, 9, device=env.device),
        torch.linspace(*TARGET_CUBE_Y_RANGE, 9, device=env.device),
    )
    candidate_points = fallback_points.unsqueeze(0).expand(len(bad_ids), -1, -1)
    distance_to_small = torch.linalg.vector_norm(candidate_points - small_xy[bad_ids, None, :], dim=-1)
    distance_to_previous = torch.linalg.vector_norm(candidate_points - previous_target_xy[bad_ids, None, :], dim=-1)
    radius = torch.linalg.vector_norm(candidate_points, dim=-1)
    valid_fallback = (
        (distance_to_small >= min_separation)
        & (radius >= target_radius_range[0])
        & (radius <= target_radius_range[1])
    )
    valid_with_displacement = valid_fallback & (
        (~has_previous_target[bad_ids, None]) | (distance_to_previous >= min_target_reset_displacement)
    )
    if alternate_target_side:
        valid_with_displacement &= (~has_previous_target[bad_ids, None]) | (
            candidate_points[:, :, 1] * previous_target_xy[bad_ids, None, 1] < 0.0
        )
    # 小随机区域中，上一轮位置可能位于几何中心，此时不存在满足硬性最小位移的
    # 点。物理间距和可达半径始终不可放宽；仅将跨回合位移降为尽量大的软目标。
    use_displacement = torch.any(valid_with_displacement, dim=1, keepdim=True)
    valid_fallback = torch.where(use_displacement, valid_with_displacement, valid_fallback)
    if torch.any(~torch.any(valid_fallback, dim=1)):
        raise RuntimeError("蓝色目标块在当前随机区域内找不到满足物理约束的位置")

    distance_to_previous = torch.where(
        has_previous_target[bad_ids, None], distance_to_previous, torch.full_like(distance_to_previous, float("inf"))
    )
    score = torch.minimum(distance_to_small, distance_to_previous)
    score = torch.where(valid_fallback, score, torch.full_like(score, -1.0))
    large_xy[bad_ids] = candidate_points[torch.arange(len(bad_ids), device=env.device), torch.argmax(score, dim=1)]
    return large_xy


def _update_small_cube_spawn_cache(env, env_ids, small_pos, device):
    cache_changed = (
        not hasattr(env, "_small_cube_spawn_xy")
        or env._small_cube_spawn_xy.shape != (env.num_envs, 2)
        or env._small_cube_spawn_xy.device != device
        or not hasattr(env, "_small_cube_has_been_lifted")
        or env._small_cube_has_been_lifted.shape != (env.num_envs,)
        or env._small_cube_has_been_lifted.device != device
    )
    if cache_changed:
        env._small_cube_spawn_xy = torch.zeros((env.num_envs, 2), device=env.device)
        env._small_cube_has_been_lifted = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    env._small_cube_spawn_xy[env_ids] = small_pos[:, :2]
    env._small_cube_has_been_lifted[env_ids] = False


def reset_two_cubes(
    env,
    env_ids,
    initial_position_fraction=1.0,
    target_position_fraction=1.0,
    curriculum_start_steps=0,
    curriculum_steps=1,
    min_separation=0.075,
    min_target_reset_displacement=0.15,
    alternate_target_side=True,
    target_radius_range=(0.10, 0.34),
):
    """在两个物体各自的可达范围内独立随机位置和朝向。

    ``initial_position_fraction`` 和 ``target_position_fraction`` 控制位置范围比例。
    任务配置将两者设为 1，因此从第一次 reset 就使用完整范围。课程参数仍保留，
    方便以后做消融实验；当前配置只让初始帧 yaw 为零，后续 reset 使用完整角度。
    """
    if not 0.0 <= initial_position_fraction <= 1.0:
        raise ValueError("initial_position_fraction 必须位于 [0, 1] 内")
    if not 0.0 <= target_position_fraction <= 1.0:
        raise ValueError("target_position_fraction 必须位于 [0, 1] 内")
    if curriculum_start_steps < 0:
        raise ValueError("curriculum_start_steps 必须大于或等于 0")
    if curriculum_steps <= 0:
        raise ValueError("curriculum_steps 必须大于 0")
    if min_separation <= 0.0:
        raise ValueError("min_separation 必须大于 0")
    if min_target_reset_displacement < 0.0:
        raise ValueError("min_target_reset_displacement 必须大于或等于 0")
    if len(target_radius_range) != 2 or not 0.0 <= target_radius_range[0] < target_radius_range[1]:
        raise ValueError("target_radius_range 必须是递增的两个非负数")

    env_ids = _resolve_env_ids(env, env_ids)
    n = len(env_ids)
    origins = env.scene.env_origins[env_ids]

    # common_step_counter 是所有并行环境共享的控制步计数，不需要乘 num_envs。
    step_counter = getattr(env, "common_step_counter", 0)
    if isinstance(step_counter, torch.Tensor):
        step_counter = step_counter.item()
    progress = min(
        max((float(step_counter) - float(curriculum_start_steps)) / float(curriculum_steps), 0.0), 1.0
    )
    small_position_fraction = initial_position_fraction + (1.0 - initial_position_fraction) * progress
    yaw_half_range = math.pi * progress

    small_xy = _sample_xy(env, n, SMALL_CUBE_X_RANGE, SMALL_CUBE_Y_RANGE, small_position_fraction)
    previous_target_xy, has_previous_target = _target_spawn_cache(env, env_ids, origins.device)
    large_xy = _sample_target_xy(
        env,
        small_xy,
        previous_target_xy,
        has_previous_target,
        target_position_fraction,
        min_separation,
        min_target_reset_displacement,
        alternate_target_side,
        target_radius_range,
    )

    small_pos = torch.cat(
        (small_xy, torch.full((n, 1), SMALL_CUBE_HALF_HEIGHT, device=env.device)), dim=-1
    ) + origins
    large_pos = torch.cat(
        (large_xy, torch.full((n, 1), TARGET_CUBE_HALF_HEIGHT, device=env.device)), dim=-1
    ) + origins
    small_yaw = torch.empty(n, device=env.device).uniform_(-yaw_half_range, yaw_half_range)
    large_yaw = torch.empty(n, device=env.device).uniform_(-yaw_half_range, yaw_half_range)
    _write_pose(env.scene["movable_cube"], small_pos, small_yaw, env_ids)
    _write_pose(env.scene["target_cube"], large_pos, large_yaw, env_ids)
    # 清除趋势奖励的跨 episode 历史，防止 reset 后的位置跳变被误判为动作效果。
    if hasattr(env, "_transport_xy_distance"):
        env._transport_xy_distance[env_ids] = torch.linalg.vector_norm(small_pos[:, :2] - large_pos[:, :2], dim=-1)
    if hasattr(env, "_gripper_finger_z"):
        env._gripper_finger_z[env_ids] = 0.0
    env._target_cube_spawn_xy_local[env_ids] = large_xy
    env._target_cube_spawn_valid[env_ids] = True
    _update_small_cube_spawn_cache(env, env_ids, small_pos, origins.device)


def reset_robot_to_default(env, env_ids, asset_name="robot"):
    """直接写入配置默认关节状态，不经过 soft-limit 二次裁剪。

    Isaac Lab 的 ``reset_joints_by_offset`` 即使偏移为零也会把 wrist_flex=1.57
    裁到 90% soft limit（约 1.492 rad），而零动作又以 1.57 为目标，导致每个
    episode 首步产生无意义跳变。参考 lift 环境使用的也是直接默认状态重置。
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    elif not isinstance(env_ids, torch.Tensor):
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=env.device)
    else:
        env_ids = env_ids.to(device=env.device, dtype=torch.long)
    env_ids = env_ids.reshape(-1)

    robot = env.scene[asset_name]
    joint_pos = robot.data.default_joint_pos[env_ids].clone()
    joint_vel = robot.data.default_joint_vel[env_ids].clone()
    robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
    robot.set_joint_position_target(joint_pos, env_ids=env_ids)
    robot.set_joint_velocity_target(joint_vel, env_ids=env_ids)
