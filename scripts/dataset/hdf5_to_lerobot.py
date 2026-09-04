"""将 PPO 成功轨迹转换为 LeRobot v3 数据集。"""

import argparse
from pathlib import Path
import h5py
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
ACTION_NAMES = ["arm_0", "arm_1", "arm_2", "arm_3", "arm_4", "gripper_binary"]
DEFAULT_PROMPT = "把小方块拿起来，放到大方块上面。"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--repo-id", default="local/so101_rl_stack")
    parser.add_argument("--fps", type=int, default=50)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--codec", default="libsvtav1")
    args = parser.parse_args()

    features = {
        "observation.state": {"dtype": "float32", "shape": (6,), "names": JOINT_NAMES},
        "action": {"dtype": "float32", "shape": (6,), "names": ACTION_NAMES},
        "observation.images.wrist": {"dtype": "video", "shape": (240, 320, 3), "names": ["height", "width", "channels"]},
        "observation.images.scene": {"dtype": "video", "shape": (240, 320, 3), "names": ["height", "width", "channels"]},
    }
    dataset = LeRobotDataset.create(
        repo_id=args.repo_id, root=Path(args.output), fps=args.fps, robot_type="so101",
        features=features, use_videos=True, vcodec=args.codec,
    )
    with h5py.File(args.input, "r") as source:
        names = sorted(source["data"], key=lambda x: int(x.split("_")[-1]))
        for name in names:
            demo = source[f"data/{name}"]
            states = demo["states/articulation/robot/joint_position"][:]
            actions = demo["actions"][:]
            wrist = demo["obs/wrist"][:]
            scene = demo["obs/scene"][:]
            for state, action, wrist_rgb, scene_rgb in zip(states, actions, wrist, scene, strict=True):
                dataset.add_frame({
                    "observation.state": state.astype(np.float32),
                    "action": action.astype(np.float32),
                    "observation.images.wrist": wrist_rgb,
                    "observation.images.scene": scene_rgb,
                    "task": args.prompt,
                })
            dataset.save_episode()
            print(f"[转换] {name}: {len(states)} 帧")


if __name__ == "__main__":
    main()
