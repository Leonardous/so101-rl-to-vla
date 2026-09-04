"""仅对视觉采集/评测生效的外观域随机化。"""

import random


def randomize_visuals(stage, env_path="/World/envs/env_0"):
    """随机颜色与灯光，并返回可写入数据集的参数。

    材质属性名依赖 USD 资产；若某个 prim 不存在会安全跳过，不影响物理轨迹。
    """
    from pxr import Gf, UsdShade

    params = {
        "small_rgb": [random.uniform(0.1, 1.0) for _ in range(3)],
        "large_rgb": [random.uniform(0.1, 1.0) for _ in range(3)],
        "light_rgb": [random.uniform(0.75, 1.0) for _ in range(3)],
        "light_intensity": random.uniform(1200.0, 5000.0),
    }

    def set_color(prim_path, rgb):
        prim = stage.GetPrimAtPath(prim_path)
        if not prim.IsValid():
            return
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        if material:
            # 不假设 Isaac Lab 自动生成材质时使用固定的 Shader prim 名称。
            shader, _, _ = material.ComputeSurfaceSource()
            if shader:
                color_input = shader.GetInput("diffuse_color_constant") or shader.GetInput("diffuseColor")
                if color_input:
                    color_input.Set(Gf.Vec3f(*rgb))

    set_color(f"{env_path}/MovableCube", params["small_rgb"])
    set_color(f"{env_path}/TargetCube", params["large_rgb"])
    light = stage.GetPrimAtPath("/World/Light")
    if light.IsValid():
        light.GetAttribute("inputs:intensity").Set(params["light_intensity"])
        light.GetAttribute("inputs:color").Set(Gf.Vec3f(*params["light_rgb"]))
    return params
