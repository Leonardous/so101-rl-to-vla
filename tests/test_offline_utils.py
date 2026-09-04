import importlib.util
from io import BytesIO
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_image_protocol_round_trip():
    protocol = load("protocol", "scripts/vla/protocol.py")
    image = np.zeros((24, 32, 3), dtype=np.uint8)
    image[..., 0] = 200
    decoded = protocol.decode_image(protocol.encode_image(image))
    assert decoded.shape == image.shape
    assert decoded[..., 0].mean() > 190


def test_json_lines_protocol_keeps_chinese():
    protocol = load("protocol", "scripts/vla/protocol.py")
    class MemorySocket:
        def __init__(self):
            self.buffer = BytesIO()

        def sendall(self, payload):
            self.buffer.write(payload)

    sock = MemorySocket()
    protocol.send_json(sock, {"task": "把小方块放到大方块上面。"})
    sock.buffer.seek(0)
    assert protocol.recv_json(sock.buffer)["task"].startswith("把小方块")


def test_wilson_interval():
    # 避免导入 evaluate_vla（它会启动 Isaac Sim），在这里验证同一公式的边界。
    import math
    successes, total, z = 80, 100, 1.96
    p = successes / total
    d = 1 + z * z / total
    center = (p + z * z / (2 * total)) / d
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / d
    assert 0.70 < center - radius < p < center + radius < 0.88


def test_episode_writer_and_audit(tmp_path):
    import pytest
    pytest.importorskip("h5py")
    writer_module = load("hdf5_writer", "scripts/dataset/hdf5_writer.py")
    audit_module = load("audit_hdf5", "scripts/dataset/audit_hdf5.py")
    output = tmp_path / "sample.hdf5"
    writer = writer_module.EpisodeWriter(output)
    writer.begin({"light_intensity": 2000.0})
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    for _ in range(3):
        writer.append(np.zeros(6), np.zeros(6), image, image, 1.0)
    assert writer.save() == (0, 3)
    assert audit_module.audit(output) == {"episodes": 1, "frames": 3, "problems": []}
