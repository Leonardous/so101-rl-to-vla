"""VLA 服务端与 Isaac Sim 客户端共用的 JSON-Lines 协议。"""

import base64
from io import BytesIO
import json
import numpy as np
from PIL import Image


def encode_image(array):
    stream = BytesIO()
    Image.fromarray(np.asarray(array, dtype=np.uint8)[..., :3]).save(stream, format="JPEG", quality=90)
    return base64.b64encode(stream.getvalue()).decode("ascii")


def decode_image(text):
    return np.asarray(Image.open(BytesIO(base64.b64decode(text))).convert("RGB"))


def send_json(sock, value):
    sock.sendall((json.dumps(value, ensure_ascii=False) + "\n").encode("utf-8"))


def recv_json(file_obj):
    line = file_obj.readline()
    if not line:
        raise ConnectionError("连接已关闭")
    return json.loads(line)
