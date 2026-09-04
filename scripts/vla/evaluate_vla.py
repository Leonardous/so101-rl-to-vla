"""在随机视觉条件下评测 VLA，输出成功率、置信区间和轨迹效率。"""

import argparse
import json
import math
from pathlib import Path
import socket
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--host", default="127.0.0.1")
parser.add_argument("--port", type=int, default=9877)
parser.add_argument("--episodes", type=int, default=100)
parser.add_argument("--replan-interval", type=int, default=10)
parser.add_argument("--max-steps", type=int, default=500)
parser.add_argument("--output", default="outputs/vla_eval.json")
parser.add_argument("--seed", type=int, default=2026)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
launcher = AppLauncher(args)
simulation_app = launcher.app

import gymnasium as gym
import numpy as np
import torch
from isaaclab_tasks.utils import parse_env_cfg
import so101_rl_vla.tasks  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dataset"))
from domain_randomization import randomize_visuals
from protocol import encode_image, recv_json, send_json

TASK = "SO101-RL2VLA-Stack-Eval-v0"


def wilson(successes, total, z=1.96):
    """二项成功率的 95% Wilson 区间，小样本也比正态近似可靠。"""
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [center - radius, center + radius]


def request_chunk(sock, stream, env):
    scene = env.unwrapped.scene
    send_json(sock, {
        "state": scene["robot"].data.joint_pos[0].cpu().tolist(),
        "wrist": encode_image(scene["wrist_camera"].data.output["rgb"][0].cpu().numpy()),
        "scene": encode_image(scene["scene_camera"].data.output["rgb"][0].cpu().numpy()),
    })
    return recv_json(stream)["chunk"]


def main():
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cfg = parse_env_cfg(TASK, device=args.device, num_envs=1)
    cfg.episode_length_s = args.max_steps * cfg.decimation * cfg.sim.dt
    env = gym.make(TASK, cfg=cfg)
    env.reset(seed=args.seed)
    randomize_visuals(env.unwrapped.sim.stage)
    results, successes = [], 0

    with socket.create_connection((args.host, args.port)) as sock, sock.makefile("rb") as stream:
        chunk, chunk_index = [], 0
        episode_step, best_xy = 0, float("inf")
        while simulation_app.is_running() and len(results) < args.episodes:
            if not chunk or episode_step % args.replan_interval == 0 or chunk_index >= len(chunk):
                chunk = request_chunk(sock, stream, env)
                chunk_index = 0
            action = torch.as_tensor(chunk[chunk_index], dtype=torch.float32, device=env.unwrapped.device).unsqueeze(0)
            chunk_index += 1
            action.clamp_(-1.0, 1.0)

            small = env.unwrapped.scene["movable_cube"].data.root_pos_w[0]
            large = env.unwrapped.scene["target_cube"].data.root_pos_w[0]
            best_xy = min(best_xy, torch.linalg.vector_norm((small - large)[:2]).item())
            _, _, terminated, truncated, info = env.step(action)
            episode_step += 1
            if bool(terminated[0] or truncated[0]):
                success = float(info.get("log", {}).get("Episode_Termination/success", 0.0)) > 0.0
                successes += int(success)
                results.append({"episode": len(results), "success": success, "steps": episode_step, "best_xy_error_m": best_xy})
                print(f"[评测] {len(results)}/{args.episodes} success={success} running_rate={successes / len(results):.1%}")
                episode_step, best_xy, chunk = 0, float("inf"), []
                randomize_visuals(env.unwrapped.sim.stage)

    summary = {
        "task": "把小方块拿起来，放到大方块上面。",
        "seed": args.seed,
        "episodes": len(results),
        "successes": successes,
        "success_rate": successes / len(results),
        "success_rate_95ci": wilson(successes, len(results)),
        "mean_success_steps": float(np.mean([x["steps"] for x in results if x["success"]])) if successes else None,
        "mean_best_xy_error_m": float(np.mean([x["best_xy_error_m"] for x in results])),
        "replan_interval": args.replan_interval,
        "details": results,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "details"}, ensure_ascii=False, indent=2))
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
