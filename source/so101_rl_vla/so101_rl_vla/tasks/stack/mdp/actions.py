"""SO101 专用动作项。"""

from __future__ import annotations

import torch
from isaaclab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from isaaclab.managers.action_manager import ActionTerm
from isaaclab.utils import configclass


class SafeJointPositionAction(JointPositionAction):
    """把 ``[-1, 1]`` 对称映射到默认姿态附近，并限制在关节安全范围内。

    旧实现把负、正半轴分别拉伸到整个安全范围。默认姿态不在范围中心，因此随机
    零均值动作会产生明显的关节偏置，而且接近 ``+-1`` 时目标位置跳变很大。这里改成
    和参考工程一致的 ``default + scale * action`` 语义，再做一道硬限位保护。这样零动作
    始终对应安全悬停姿态，PPO 的高斯探索也保持近似对称。
    """

    cfg: "SafeJointPositionActionCfg"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if not (
            len(cfg.scales) == len(cfg.lower_limits) == len(cfg.upper_limits) == self.action_dim
        ):
            raise ValueError("scales/lower_limits/upper_limits 的长度必须与 SO101 手臂动作维度一致")
        self._center = self._asset.data.default_joint_pos[:, self._joint_ids].clone()
        self._safe_scale = torch.tensor(cfg.scales, dtype=torch.float32, device=self.device).unsqueeze(0)
        self._lower = torch.tensor(cfg.lower_limits, dtype=torch.float32, device=self.device).unsqueeze(0)
        self._upper = torch.tensor(cfg.upper_limits, dtype=torch.float32, device=self.device).unsqueeze(0)
        if torch.any(self._safe_scale <= 0.0):
            raise ValueError("scales 中的每个值都必须大于 0")
        if torch.any(self._center < self._lower) or torch.any(self._center > self._upper):
            raise ValueError("机器人默认悬停关节角必须位于动作安全范围内")

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = torch.clamp(actions, -1.0, 1.0)
        targets = self._center + self._raw_actions * self._safe_scale
        self._processed_actions = torch.clamp(targets, min=self._lower, max=self._upper)


class JointIncrementAction(JointPositionAction):
    """将每个策略动作解释为固定控制周期内的关节位置增量。"""

    cfg: "JointIncrementActionCfg"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if not (
            len(cfg.increments) == len(cfg.lower_limits) == len(cfg.upper_limits) == self.action_dim
        ):
            raise ValueError("increments/lower_limits/upper_limits 的长度必须与手臂动作维度一致")
        self._increment = torch.tensor(cfg.increments, dtype=torch.float32, device=self.device).unsqueeze(0)
        self._lower = torch.tensor(cfg.lower_limits, dtype=torch.float32, device=self.device).unsqueeze(0)
        self._upper = torch.tensor(cfg.upper_limits, dtype=torch.float32, device=self.device).unsqueeze(0)
        if torch.any(self._increment <= 0.0):
            raise ValueError("increments 中的每个值都必须大于 0")

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = torch.clamp(actions, -1.0, 1.0)
        current_pos = self._asset.data.joint_pos[:, self._joint_ids]
        targets = current_pos + self._raw_actions * self._increment
        self._processed_actions = torch.clamp(targets, min=self._lower, max=self._upper)


@configclass
class SafeJointPositionActionCfg(JointPositionActionCfg):
    """对称安全关节位置动作配置；各元组顺序必须与 ``joint_names`` 一致。"""

    class_type: type[ActionTerm] = SafeJointPositionAction
    scales: tuple[float, ...] = ()
    lower_limits: tuple[float, ...] = ()
    upper_limits: tuple[float, ...] = ()


@configclass
class JointIncrementActionCfg(JointPositionActionCfg):
    """安全关节增量动作配置；增量以单个策略控制周期为单位。"""

    class_type: type[ActionTerm] = JointIncrementAction
    increments: tuple[float, ...] = ()
    lower_limits: tuple[float, ...] = ()
    upper_limits: tuple[float, ...] = ()
