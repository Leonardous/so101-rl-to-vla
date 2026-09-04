"""在 LeRobot 环境运行的 SmolVLA 推理服务器。"""

import argparse
import socket
from pathlib import Path
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.utils import build_inference_frame

from protocol import decode_image, recv_json, send_json

JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


class PolicyServer:
    def __init__(self, checkpoint, dataset, prompt, device):
        model_dir = Path(checkpoint)
        if (model_dir / "pretrained_model").exists():
            model_dir /= "pretrained_model"
        self.policy = SmolVLAPolicy.from_pretrained(str(model_dir)).eval().to(device)
        self.metadata = LeRobotDatasetMetadata(Path(dataset))
        self.preprocess, self.postprocess = make_pre_post_processors(self.policy.config, dataset_stats=self.metadata.stats)
        self.prompt, self.device = prompt, device

    @torch.inference_mode()
    def predict(self, request):
        obs = {
            **{name: value for name, value in zip(JOINT_NAMES, request["state"], strict=True)},
            "wrist": decode_image(request["wrist"]),
            "scene": decode_image(request["scene"]),
        }
        frame = build_inference_frame(observation=obs, ds_features=self.metadata.features, device=self.device)
        frame["language_instruction"] = [self.prompt]
        action = self.postprocess(self.policy.predict_action_chunk(self.preprocess(frame)))
        return action.squeeze(0).cpu().tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--prompt", default="把小方块拿起来，放到大方块上面。")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9877)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    server = PolicyServer(args.checkpoint, args.dataset, args.prompt, args.device)
    with socket.create_server((args.host, args.port), reuse_port=True) as listener:
        print(f"[VLA] 正在监听 {args.host}:{args.port}")
        while True:
            connection, _ = listener.accept()
            with connection, connection.makefile("rb") as stream:
                try:
                    while True:
                        request = recv_json(stream)
                        send_json(connection, {"chunk": server.predict(request)})
                except ConnectionError:
                    pass


if __name__ == "__main__":
    main()
