"""项目内置的 SO-ARM101 URDF 与执行器配置。

机器人文件来自 ``isaac_so_arm101`` 的 ``trs_so101`` 资产目录，已经连同 STL、
Onshape 元数据和上游许可证一起放入本 Python 包。运行时只解析这里的本地 URDF，
不再依赖相邻仓库或用户机器上的绝对资产路径。
"""

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg


SO101_ASSET_DIR = Path(__file__).resolve().parent / "assets" / "robots" / "so101"
SO101_URDF_PATH = SO101_ASSET_DIR / "urdf" / "so_arm101.urdf"

if not SO101_URDF_PATH.is_file():
    raise FileNotFoundError(f"项目内置 SO-ARM101 URDF 不存在：{SO101_URDF_PATH}")


# 除 prim_path 外，本配置忠实采用 isaac_so_arm101 的 SO_ARM101_CFG。显式把转换后
# 的 USD 缓存在资产目录内，可避免每次启动都重新转换 13 个 STL；URDF 仍是唯一源资产。
SO101_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        asset_path=str(SO101_URDF_PATH),
        usd_dir=str(SO101_ASSET_DIR / "usd"),
        usd_file_name="so_arm101.usd",
        fix_base=True,
        replace_cylinders_with_capsules=True,
        # stable_grasp 奖励需要区分固定指、活动指是否同时接触小方块。
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=0,
        ),
        # URDF 自身没有 drive 参数，实际 PD 增益统一由下面的 actuator 设置。
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        rot=(1.0, 0.0, 0.0, 0.0),
        joint_pos={
            "shoulder_pan": 0.0,
            "shoulder_lift": 0.0,
            "elbow_flex": 0.0,
            "wrist_flex": 1.57,
            "wrist_roll": 0.0,
            "gripper": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    actuators={
        "arm": ImplicitActuatorCfg(
            joint_names_expr=["shoulder_.*", "elbow_flex", "wrist_.*"],
            effort_limit_sim=1.9,
            velocity_limit_sim=1.5,
            stiffness={
                "shoulder_pan": 200.0,
                "shoulder_lift": 170.0,
                "elbow_flex": 120.0,
                "wrist_flex": 80.0,
                "wrist_roll": 50.0,
            },
            damping={
                "shoulder_pan": 80.0,
                "shoulder_lift": 65.0,
                "elbow_flex": 45.0,
                "wrist_flex": 30.0,
                "wrist_roll": 20.0,
            },
        ),
        "gripper": ImplicitActuatorCfg(
            joint_names_expr=["gripper"],
            effort_limit_sim=2.5,
            velocity_limit_sim=1.5,
            stiffness=60.0,
            damping=20.0,
        ),
    },
    soft_joint_pos_limit_factor=0.9,
)
