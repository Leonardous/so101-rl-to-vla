"""在转换前检查轨迹长度、维度、NaN 和动作范围。"""

import argparse
import h5py
import numpy as np


def audit(path):
    problems, frames = [], 0
    with h5py.File(path, "r") as f:
        demos = f.get("data", {})
        episode_count = len(demos)
        for name, demo in demos.items():
            arrays = {
                "state": demo["states/articulation/robot/joint_position"][:],
                "action": demo["actions"][:],
                "wrist": demo["obs/wrist"][:],
                "scene": demo["obs/scene"][:],
            }
            lengths = {key: len(value) for key, value in arrays.items()}
            if len(set(lengths.values())) != 1:
                problems.append(f"{name}: 长度不一致 {lengths}")
            if arrays["state"].shape[1:] != (6,) or arrays["action"].shape[1:] != (6,):
                problems.append(f"{name}: state/action 不是 6 维")
            if not np.isfinite(arrays["state"]).all() or not np.isfinite(arrays["action"]).all():
                problems.append(f"{name}: 存在 NaN/Inf")
            if np.max(np.abs(arrays["action"])) > 1.001:
                problems.append(f"{name}: PPO 动作超出 [-1,1]")
            frames += len(arrays["action"])
    return {"episodes": episode_count, "frames": frames, "problems": problems}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    args = parser.parse_args()
    result = audit(args.path)
    print(f"episodes={result['episodes']} frames={result['frames']}")
    for problem in result["problems"]:
        print(f"ERROR: {problem}")
    raise SystemExit(bool(result["problems"]))


if __name__ == "__main__":
    main()
