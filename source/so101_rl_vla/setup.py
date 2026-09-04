from setuptools import find_packages, setup

setup(
    name="so101-rl-vla",
    version="0.1.0",
    packages=find_packages(),
    include_package_data=True,
    # 即使不是 editable install，也把机器人 URDF、碰撞/视觉网格和上游许可证
    # 一并装进 wheel，保证本包不会偷偷依赖相邻的机器人仓库。
    package_data={
        "so101_rl_vla": [
            "assets/robots/so101/LICENSE",
            "assets/robots/so101/urdf/*.urdf",
            "assets/robots/so101/urdf/assets/*.stl",
            "assets/robots/so101/urdf/assets/*.part",
        ],
        "so101_rl_vla.tasks.stack.agents": ["*.yaml"],
    },
)
