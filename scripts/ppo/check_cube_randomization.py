"""在真实 Isaac Sim 环境中检查两个方块的 reset 随机化。

脚本连续重置环境并记录相对环境原点的 XY 坐标。若实际写入 PhysX 后的坐标
跨度过小、超出配置范围，或者两个方块间距不足，会直接以非零状态退出。
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="检查 SO101 堆叠任务的方块位置随机化")
parser.add_argument("--resets", type=int, default=12, help="连续 reset 次数")
parser.add_argument("--num_envs", type=int, default=16, help="并行环境数")
parser.add_argument(
    "--disable_fabric",
    action="store_true",
    help="关闭 Fabric，并额外核对 USD/Viewport 使用的变换",
)
parser.add_argument(
    "--sync_viewport",
    action="store_true",
    help="保持 Fabric 启用，同时开启 GUI/相机所用的目标块 USD 位姿同步",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.resets < 2:
    parser.error("--resets 至少为 2")
if args.num_envs < 1:
    parser.error("--num_envs 至少为 1")
args.headless = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app


import gymnasium as gym
import torch

from isaaclab_tasks.utils import parse_env_cfg

import so101_rl_vla.tasks  # noqa: F401  # 注册本工程任务
from so101_rl_vla.tasks.stack.constants import (
    SMALL_CUBE_X_RANGE,
    SMALL_CUBE_Y_RANGE,
    TARGET_CUBE_X_RANGE,
    TARGET_CUBE_Y_RANGE,
)


TASK = "SO101-RL2VLA-Stack-v0"


def _check_range(name: str, values: torch.Tensor, x_range, y_range):
    """检查实际坐标边界和随机跨度，并打印便于人工核对的摘要。"""
    xy_min = values.amin(dim=0)
    xy_max = values.amax(dim=0)
    span = xy_max - xy_min
    unique_mm = torch.unique(torch.round(values * 1000.0), dim=0).shape[0]
    sample_count = values.shape[0]

    print(
        f"{name}：x=[{xy_min[0]:.4f}, {xy_max[0]:.4f}] m，"
        f"y=[{xy_min[1]:.4f}, {xy_max[1]:.4f}] m，"
        f"跨度=({span[0]:.4f}, {span[1]:.4f}) m，"
        f"毫米级不同位置={unique_mm}/{sample_count}",
        flush=True,
    )

    tolerance = 1.0e-4
    if xy_min[0] < x_range[0] - tolerance or xy_max[0] > x_range[1] + tolerance:
        raise RuntimeError(f"{name} 的 X 坐标超出配置范围 {x_range}")
    if xy_min[1] < y_range[0] - tolerance or xy_max[1] > y_range[1] + tolerance:
        raise RuntimeError(f"{name} 的 Y 坐标超出配置范围 {y_range}")

    expected_x_span = x_range[1] - x_range[0]
    expected_y_span = y_range[1] - y_range[0]
    # 采样数量默认有 192 个，正常应覆盖大部分区间；阈值留出随机波动余量。
    if span[0] < expected_x_span * 0.55 or span[1] < expected_y_span * 0.55:
        raise RuntimeError(f"{name} 的实际随机跨度过小，reset 可能仍在使用固定位置")
    if unique_mm < min(20, sample_count // 2):
        raise RuntimeError(f"{name} 的不同位置数量过少：{unique_mm}/{sample_count}")


def main():
    env = None
    try:
        cfg = parse_env_cfg(TASK, device=args.device, num_envs=args.num_envs)
        cfg.seed = 2026
        if args.disable_fabric:
            cfg.sim.use_fabric = False
        if args.disable_fabric or args.sync_viewport:
            cfg.sync_target_pose_to_viewport = True
        env = gym.make(TASK, cfg=cfg)

        small_samples = []
        target_samples = []
        target_samples_by_reset = []
        min_separation = float("inf")
        min_target_reset_displacement = float("inf")
        previous_target_xy = None
        usd_target_xy_first_reset = None
        for reset_index in range(args.resets):
            # 只在第一次设置 seed；后续调用沿同一随机数生成器继续采样。
            env.reset(seed=2026 if reset_index == 0 else None)
            base_env = env.unwrapped
            # 推进一步物理，使 RigidObject 缓存失效并从 PhysX/Fabric 重新读取。
            # 这可以发现“Python reset 缓存随机，但实际视口仍停在同一位置”的问题。
            actions = torch.zeros(
                (args.num_envs, base_env.action_manager.total_action_dim),
                device=base_env.device,
            )
            actions[:, -1] = 1.0  # 检查期间保持夹爪张开。
            env.step(actions)
            scene = base_env.scene
            origins_xy = scene.env_origins[:, :2]
            small_xy = scene["movable_cube"].data.root_pos_w[:, :2] - origins_xy
            target_xy = scene["target_cube"].data.root_pos_w[:, :2] - origins_xy
            small_samples.append(small_xy.clone())
            target_samples.append(target_xy.clone())
            target_samples_by_reset.append(target_xy.clone())
            if reset_index == 0 and (args.disable_fabric or args.sync_viewport):
                # 读取显式同步后的 USD 坐标，而不是 RigidObject 的 Python 缓存。
                from pxr import Usd, UsdGeom

                stage = base_env.sim.stage
                xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
                usd_xy = []
                for env_index in range(args.num_envs):
                    prim = stage.GetPrimAtPath(f"/World/envs/env_{env_index}/TargetCube")
                    world = xform_cache.GetLocalToWorldTransform(prim).ExtractTranslation()
                    usd_xy.append(
                        [
                            float(world[0]) - float(origins_xy[env_index, 0].item()),
                            float(world[1]) - float(origins_xy[env_index, 1].item()),
                        ]
                    )
                usd_target_xy_first_reset = torch.tensor(usd_xy)
            min_separation = min(
                min_separation,
                torch.linalg.vector_norm(small_xy - target_xy, dim=-1).min().item(),
            )
            if previous_target_xy is not None:
                min_target_reset_displacement = min(
                    min_target_reset_displacement,
                    torch.linalg.vector_norm(target_xy - previous_target_xy, dim=-1).min().item(),
                )
            previous_target_xy = target_xy.clone()

        small_samples = torch.cat(small_samples).cpu()
        target_samples = torch.cat(target_samples).cpu()
        target_samples_by_reset = torch.stack(target_samples_by_reset).cpu()
        print(f"真实仿真 reset：{args.resets} 次 × {args.num_envs} 环境", flush=True)
        _check_range("小方块", small_samples, SMALL_CUBE_X_RANGE, SMALL_CUBE_Y_RANGE)
        _check_range("蓝色目标块", target_samples, TARGET_CUBE_X_RANGE, TARGET_CUBE_Y_RANGE)
        print(f"两个方块的实际最小 XY 间距：{min_separation:.4f} m", flush=True)
        print(
            f"蓝色目标块相邻 reset 的最小位移：{min_target_reset_displacement:.4f} m",
            flush=True,
        )
        if min_separation < 0.075 - 1.0e-4:
            raise RuntimeError("两个方块的实际间距小于 0.075 m")
        if min_target_reset_displacement < 0.15 - 1.0e-4:
            raise RuntimeError("蓝色目标块相邻 reset 的位移小于 0.15 m")

        first_reset = target_samples_by_reset[0]
        first_reset_unique = torch.unique(torch.round(first_reset * 1000.0), dim=0).shape[0]
        temporal_span = target_samples_by_reset.amax(dim=0) - target_samples_by_reset.amin(dim=0)
        moving_envs = ((temporal_span[:, 0] > 0.10) & (temporal_span[:, 1] > 0.10)).sum().item()
        print(
            f"第一次 reset 的并行环境不同位置：{first_reset_unique}/{args.num_envs}；"
            f"跨 reset 的 XY 跨度均超过 10 cm：{moving_envs}/{args.num_envs}",
            flush=True,
        )
        print(f"env_0..7 第一次蓝色块 XY：{first_reset[:8].tolist()}", flush=True)
        if first_reset_unique < max(1, int(args.num_envs * 0.8)):
            raise RuntimeError("同一次 reset 中，大部分并行环境的蓝色块位置相同")
        if moving_envs < max(1, int(args.num_envs * 0.8)):
            raise RuntimeError("同一环境跨 reset 的蓝色块位置变化不足")
        if usd_target_xy_first_reset is not None:
            usd_error = torch.linalg.vector_norm(
                usd_target_xy_first_reset - first_reset, dim=-1
            ).amax().item()
            usd_unique = torch.unique(torch.round(usd_target_xy_first_reset * 1000.0), dim=0).shape[0]
            print(
                f"USD/Viewport 第一次 reset 不同位置：{usd_unique}/{args.num_envs}；"
                f"与 PhysX 最大误差={usd_error:.6f} m",
                flush=True,
            )
            if usd_unique < max(1, int(args.num_envs * 0.8)) or usd_error > 1.0e-3:
                raise RuntimeError("USD/Viewport 变换没有与 PhysX 随机位置同步")
        print("检查通过：两个方块均在每次 reset 时独立随机。", flush=True)
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
