from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg, FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.utils import configclass

from so101_rl_vla.robot_cfg import SO101_CFG
from . import mdp
from .constants import (
    GRIPPER_CLOSED_POS,
    GRIPPER_OPEN_POS,
    SMALL_CUBE_HALF_HEIGHT,
    SMALL_CUBE_SIZE,
    TARGET_CUBE_HALF_HEIGHT,
    TARGET_CUBE_SIZE,
    TCP_OFFSET,
)


@configclass
class StackSceneCfg(InteractiveSceneCfg):
    """PPO 训练场景：无相机，适合数千环境并行。"""

    robot: ArticulationCfg = SO101_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.25, 0.0, -0.04)),
        spawn=sim_utils.CuboidCfg(size=(0.55, 0.45, 0.08), collision_props=sim_utils.CollisionPropertiesCfg()),
    )
    movable_cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/MovableCube",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.15, -0.07, SMALL_CUBE_HALF_HEIGHT)),
        spawn=sim_utils.CuboidCfg(
            # USD 两指完全张开后，最窄有效开口约 37 mm；25 mm 方块留有可靠进入余量。
            size=(SMALL_CUBE_SIZE, SMALL_CUBE_SIZE, SMALL_CUBE_SIZE),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.025),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(solver_position_iteration_count=16, solver_velocity_iteration_count=2),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=0.8),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.18, 0.05)),
        ),
    )
    target_cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/TargetCube",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.15, 0.08, TARGET_CUBE_HALF_HEIGHT)),
        spawn=sim_utils.CuboidCfg(
            size=(TARGET_CUBE_SIZE, TARGET_CUBE_SIZE, TARGET_CUBE_SIZE),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.12),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(solver_position_iteration_count=16, solver_velocity_iteration_count=2),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=0.8),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.05, 0.25, 0.95)),
        ),
    )
    ee_frame = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_link",
        target_frames=[FrameTransformerCfg.FrameCfg(
            prim_path="{ENV_REGEX_NS}/Robot/gripper_link", name="tool", offset=OffsetCfg(pos=TCP_OFFSET)
        )],
    )
    ground = AssetBaseCfg(prim_path="/World/Ground", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2500.0))


@configclass
class CollectSceneCfg(StackSceneCfg):
    """采集/评测场景：单环境双相机。"""

    wrist_camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/gripper_link/WristCamera",
        update_period=1.0 / 30.0, height=240, width=320, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=1.85, horizontal_aperture=3.1, clipping_range=(0.01, 2.0)),
        offset=CameraCfg.OffsetCfg(pos=(0.015, 0.04, 0.02), rot=(0.0, 0.0, 1.0, 0.0), convention="ros"),
    )
    scene_camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/SceneCamera",
        update_period=1.0 / 30.0, height=240, width=320, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=3.4, horizontal_aperture=8.0, clipping_range=(0.01, 3.0)),
        offset=CameraCfg.OffsetCfg(pos=(0.90, -0.35, 0.65), rot=(0.45, 0.18, 0.33, 0.81), convention="ros"),
    )


@configclass
class ActionsCfg:
    # 固定 30 Hz 策略周期内的五个关节位置增量，单位为 rad。
    arm = mdp.JointIncrementActionCfg(
        asset_name="robot",
        joint_names=["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"],
        increments=(0.035, 0.035, 0.035, 0.035, 0.035),
        lower_limits=(-1.91986, -1.74533, -1.69, -1.65806, -2.74385),
        upper_limits=(1.91986, 1.74533, 1.69, 1.65806, 2.84121),
    )
    gripper = mdp.BinaryJointPositionActionCfg(
        asset_name="robot", joint_names=["gripper"],
        open_command_expr={"gripper": GRIPPER_OPEN_POS}, close_command_expr={"gripper": GRIPPER_CLOSED_POS},
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, scale=0.1)
        task = ObsTerm(func=mdp.task_state)
        phase = ObsTerm(func=mdp.task_phase)
        last_action = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.concatenate_terms = True
            self.enable_corruption = False

    policy: PolicyCfg = PolicyCfg()


@configclass
class RewardsCfg:
    # 降低前期稠密奖励的累积优势；抓稳后运输是主要连续引导。
    reach = RewTerm(func=mdp.reach_small_cube, weight=0.5)
    # 必须进入 2.5 cm 夹持窗口才奖励闭爪；较小 std 使最接近方块中心时的
    # 连续梯度更明显，避免在边缘擦碰时过早闭合。
    close_gripper = RewTerm(
        func=mdp.close_gripper_near_cube,
        weight=1.25,
        params={"std": 0.012, "max_distance": 0.025},
    )
    stable_grasp = RewTerm(func=mdp.stable_grasp, weight=2.0)
    lift = RewTerm(func=mdp.lift_to_transfer_height, weight=2.5)
    gripper_upward = RewTerm(func=mdp.gripper_upward_penalty, weight=-2.0)
    wrist_flex_deviation = RewTerm(func=mdp.wrist_flex_deviation_penalty, weight=-0.75)
    transport = RewTerm(func=mdp.transport_xy_alignment, weight=10.0)
    lower = RewTerm(func=mdp.lower_onto_target, weight=3.0)
    target_displacement = RewTerm(func=mdp.target_cube_displacement, weight=-20.0)
    release = RewTerm(func=mdp.release_on_target, weight=4.0)
    success = RewTerm(func=mdp.stack_success_reward, weight=80.0)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-3e-3)
    joint_velocity = RewTerm(func=mdp.joint_vel_l2, weight=-6e-5, params={"asset_cfg": SceneEntityCfg("robot")})


@configclass
class EventsCfg:
    reset_cubes = EventTerm(
        func=mdp.reset_two_cubes,
        mode="reset",
        # 两个方块从第一次 reset 起就在各自完整可达范围内独立随机采样。
        # reset_two_cubes 仍会强制两者保持最小间距，避免出生时相交。
        params={
            "initial_position_fraction": 1.0,
            "target_position_fraction": 1.0,
            "curriculum_start_steps": 0,
            "curriculum_steps": 1,
            # 蓝色块位于小方块相反一侧；相邻 episode 至少移动 15 cm。
            # 当前目标 Y 范围全为正，不能启用左右交替，否则第二次 reset 起找不到合法点。
            "min_target_reset_displacement": 0.15,
            "alternate_target_side": False,
            "target_radius_range": (0.10, 0.34),
        },
    )
    reset_robot = EventTerm(
        func=mdp.reset_joints_by_offset, mode="reset",
        params={"position_range": (-0.03, 0.03), "velocity_range": (0.0, 0.0)},
    )


@configclass
class TerminationsCfg:
    timeout = DoneTerm(func=mdp.time_out, time_out=True)
    success = DoneTerm(func=mdp.task_success)
    dropped = DoneTerm(
        func=mdp.root_height_below_minimum,
        params={"minimum_height": -0.06, "asset_cfg": SceneEntityCfg("movable_cube")},
    )
    target_displaced = DoneTerm(func=mdp.target_cube_displaced, params={"maximum_displacement": 0.05})


@configclass
class SO101StackEnvCfg(ManagerBasedRLEnvCfg):
    scene: StackSceneCfg = StackSceneCfg(num_envs=2048, env_spacing=1.8, replicate_physics=True)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    events: EventsCfg = EventsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    commands = None
    curriculum = None
    def __post_init__(self):
        # 120 Hz 物理步进且每四步更新一次策略，控制频率恒定为 30 Hz。
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 1.0 / 120.0
        self.sim.render_interval = self.decimation


@configclass
class SO101StackCollectEnvCfg(SO101StackEnvCfg):
    scene: CollectSceneCfg = CollectSceneCfg(num_envs=1, env_spacing=1.8, replicate_physics=False)
    def __post_init__(self):
        super().__post_init__()
        # 动态方块和机械臂都由 Fabric 同步到 RTX；不要关闭它。
        self.sim.use_fabric = True
        self.observations.policy.enable_corruption = False


@configclass
class SO101StackEvalEnvCfg(SO101StackCollectEnvCfg):
    """VLA 评测与采集使用同样的视觉分布，避免评测协议暗中变化。"""
