"""按 episode 缓存并写入 HDF5，避免失败轨迹污染 VLA 数据集。"""

from pathlib import Path
import h5py
import numpy as np


class EpisodeWriter:
    def __init__(self, path):
        self.path = Path(path)
        self.frames = []

    def begin(self, domain_parameters):
        self.frames = []
        self.domain_parameters = domain_parameters

    def append(self, state, action, wrist_rgb, scene_rgb, reward):
        self.frames.append((
            np.asarray(state, np.float32), np.asarray(action, np.float32),
            np.asarray(wrist_rgb, np.uint8)[..., :3], np.asarray(scene_rgb, np.uint8)[..., :3], float(reward),
        ))

    def discard(self):
        self.frames = []

    def save(self):
        if not self.frames:
            return None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(self.path, "a") as f:
            root = f.require_group("data")
            ids = [int(k.removeprefix("demo_")) for k in root if k.startswith("demo_")]
            index = max(ids, default=-1) + 1
            demo = root.create_group(f"demo_{index}")
            states, actions, wrist, scene, rewards = map(np.stack, zip(*self.frames))
            demo.create_dataset("actions", data=actions, compression="gzip")
            state_group = demo.require_group("states/articulation/robot")
            state_group.create_dataset("joint_position", data=states, compression="gzip")
            initial_group = demo.require_group("initial_state/articulation/robot")
            initial_group.create_dataset("joint_position", data=states[:1])
            obs = demo.require_group("obs")
            obs.create_dataset("wrist", data=wrist, compression="gzip")
            obs.create_dataset("scene", data=scene, compression="gzip")
            demo.create_dataset("rewards", data=rewards)
            for key, value in self.domain_parameters.items():
                demo.attrs[key] = value
            demo.attrs["success"] = True
            demo.attrs["num_samples"] = len(states)
            root.attrs["total"] = int(root.attrs.get("total", 0)) + len(states)
        count = len(self.frames)
        self.frames = []
        return index, count
