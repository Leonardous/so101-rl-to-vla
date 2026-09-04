"""打印 SO101 夹爪刚体原点和几何包围盒，辅助标定 TCP。"""

import argparse

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser()
parser.add_argument("--gripper", choices=("open", "closed"), default="open")
parser.add_argument("--disable-fabric", action="store_true", help="让 USD stage 同步物理关节姿态")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
launcher = AppLauncher(args)
simulation_app = launcher.app

import gymnasium as gym
from pxr import Usd, UsdGeom, UsdPhysics

from isaaclab_tasks.utils import parse_env_cfg

import so101_rl_vla.tasks  # noqa: F401


def _format_vec(value):
    return tuple(round(float(x), 6) for x in value)


def main():
    cfg = parse_env_cfg("SO101-RL2VLA-Stack-v0", device=args.device, num_envs=1)
    cfg.seed = 42
    cfg.sim.use_fabric = not args.disable_fabric
    env = gym.make("SO101-RL2VLA-Stack-v0", cfg=cfg)
    env.reset(seed=42)
    # 使用真实动作接口把夹爪移动到待检查位置。
    import torch

    action = torch.zeros((1, 6), device=env.unwrapped.device)
    action[:, 5] = 1.0 if args.gripper == "open" else -1.0
    for _ in range(45):
        env.step(action)
    scene = env.unwrapped.scene
    stage = env.unwrapped.sim.stage
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())

    robot = scene["robot"]
    print(
        f"关节位置：{dict(zip(robot.data.joint_names, [round(float(x), 6) for x in robot.data.joint_pos[0]]))}",
        flush=True,
    )
    print(
        f"TCP 位置：{_format_vec(scene['ee_frame'].data.target_pos_w[0, 0])}",
        flush=True,
    )
    print("刚体原点：", flush=True)
    for index, name in enumerate(robot.data.body_names):
        print(f"  {name:24s} {_format_vec(robot.data.body_pos_w[0, index])}", flush=True)

    print("夹爪几何的世界包围盒（标出是否带 CollisionAPI）：", flush=True)
    robot_prim = stage.GetPrimAtPath("/World/envs/env_0/Robot")
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    # 资产是 instanceable USD，必须显式遍历 instance proxy 才能看到内部 mesh。
    for prim in Usd.PrimRange(robot_prim, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Gprim):
            continue
        path = str(prim.GetPath())
        if "gripper" not in path.lower() and "jaw" not in path.lower():
            continue
        world_range = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
        print(
            f"  {path} collision={prim.HasAPI(UsdPhysics.CollisionAPI)}\n"
            f"    min={_format_vec(world_range.GetMin())} max={_format_vec(world_range.GetMax())} "
            f"center={_format_vec(world_range.GetMidpoint())}",
            flush=True,
        )
        mesh = UsdGeom.Mesh(prim)
        points = mesh.GetPointsAttr().Get()
        if points:
            matrix = cache.GetLocalToWorldTransform(prim)
            world_points = [matrix.Transform(point) for point in points]
            for z_limit in (0.02, 0.04, 0.06):
                tip_points = [point for point in world_points if point[2] <= z_limit]
                if not tip_points:
                    continue
                tip_min = [min(float(point[i]) for point in tip_points) for i in range(3)]
                tip_max = [max(float(point[i]) for point in tip_points) for i in range(3)]
                print(
                    f"    顶点 z<={z_limit:.2f}: min={_format_vec(tip_min)} max={_format_vec(tip_max)}",
                    flush=True,
                )

    gripper = stage.GetPrimAtPath("/World/envs/env_0/Robot/gripper_link")
    print(f"gripper_link world matrix={cache.GetLocalToWorldTransform(gripper)}", flush=True)
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
