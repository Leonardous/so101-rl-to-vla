"""堆叠任务共享的几何常量，避免环境、奖励与 reset 各自硬编码。"""

SMALL_CUBE_SIZE = 0.025
SMALL_CUBE_HALF_HEIGHT = SMALL_CUBE_SIZE / 2.0
TARGET_CUBE_SIZE = 0.080
TARGET_CUBE_HALF_HEIGHT = TARGET_CUBE_SIZE / 2.0

# 在参考工程的 ±0.5 rad 关节动作范围内，用 SO-ARM101 URDF 实测/采样后选出的
# 稳定工作区。拿取区和放置区分列两侧，完整随机范围仍留在机械臂可靠可达区域。
SMALL_CUBE_X_RANGE = (0.14, 0.22)
SMALL_CUBE_Y_RANGE = (-0.09, -0.03)
# 目标块使用更大的独立随机区间。其中心在 X/Y 两方向都能明显变化，且与小方块
# 分居桌面两侧；reset 事件还会强制保持最小间距，避免初始重叠。
TARGET_CUBE_X_RANGE = (0.11, 0.25)
TARGET_CUBE_Y_RANGE = (0.015, 0.13)

# 与内置 so_arm101.urdf 的参考 Isaac Lab 配置一致：以 gripper_link 为基准，
# local -Z 指向指尖，偏置后的点位于两指实际夹取区域。
TCP_OFFSET = (0.010, 0.0, -0.090)

# URDF 虽给出了更宽的机械限位，但参考 SO-ARM101 任务只在可靠夹取区间内控制。
GRIPPER_OPEN_POS = 0.500
# URDF 下限为 -0.174533 rad。0 rad 未到真实闭合位置，夹持 25 mm 方块时会
# 留出明显间隙；保留少量限位余量以避免位置驱动持续顶住硬限位。
GRIPPER_CLOSED_POS = -0.160
