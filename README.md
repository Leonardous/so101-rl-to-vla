# SO101 RL → VLA

本工程实现一条单任务闭环：先用真值状态训练 PPO 专家，再用专家在随机外观下生成双相机示范，最后微调并评测 SmolVLA。

**唯一语言任务**：`把小方块拿起来，放到大方块上面。`

## 1. 设计原则

训练阶段与视觉学习阶段有意分离：

```text
PPO：关节状态 + 物体/末端真值位姿 → 归一化动作
                 ↓ 成功策略
采集：双相机 + 关节状态 + 同一归一化动作 + 随机外观
                 ↓ LeRobot v3
VLA：双相机 + 关节状态 + 中文指令 → PPO 环境动作
                 ↓
闭环仿真评测：成功率、95% CI、完成步数、最佳 XY 误差
```

数据集只保存 PPO 成功 episode，避免失败示范降低行为克隆上限。动作统一为环境接收的 6 维动作，关节弧度作为 `observation.state` 单独保存。

## 2. 目录

```text
source/so101_rl_vla/             Isaac Lab 外部任务包
  so101_rl_vla/robot_cfg.py      SO101 USD、执行器与默认关节配置
  so101_rl_vla/tasks/stack/      场景、MDP、奖励、reset、PPO 配置
scripts/ppo/                     PPO 命令入口说明
scripts/dataset/                 PPO 回放、域随机化、HDF5、LeRobot 转换
scripts/vla/                     SmolVLA 训练、推理服务和闭环评测
tests/                           不启动 Isaac Sim 的离线测试
```

工程复用了旧项目的 SO101 USD/关节命名、Manager-Based 任务结构、双相机 HDF5 方案和 SmolVLA 预/后处理流程，但把三方块任务改成了一个小方块和一个固定大方块。

## 3. 环境准备

本机已经准备好两个相互隔离的 Conda 环境：

- `env_isaaclab`：Python 3.11、Isaac Lab 2.2.0（包版本 0.44.9）、RSL-RL 2.3.3；
- `env_lerobot`：Python 3.12、LeRobot 0.5.0、Transformers 5.3.0。

不要把两套依赖强行安装到同一环境；Isaac Sim 与 VLA 的依赖较重且版本约束不同。下面假设：

```bash
export ISAACLAB_ROOT=/path/to/IsaacLab
cd /home/jasper/Desktop/RL_to_VLA/so101-rl-to-vla
```

本机直接激活 PPO/仿真环境（工程已用 editable 方式安装）：

```bash
conda activate env_isaaclab
export ISAACLAB_ROOT=/home/jasper/workspace/IsaacLab_22
```

在其他机器上，把外部任务以 editable 方式装入 Isaac Lab Python：

```bash
$ISAACLAB_ROOT/isaaclab.sh -p -m pip install -e source/so101_rl_vla
```

处理数据、训练和服务 VLA 时切换环境：

```bash
conda activate env_lerobot
python -m pip install -r requirements-vla.txt
```

这里固定 `transformers==5.3.0`；实测更新到 5.16.1 会在 LeRobot 0.5.0 导入策略包时触发 GR00T dataclass 错误，并连带阻止 SmolVLA 导入。

默认 USD 复用相邻的 `SO101-IsaacSim`。使用其他模型时：

```bash
export SO101_USD_PATH=/absolute/path/to/so101.usd
```

USD 必须包含当前工程使用的关节和 prim：

```text
Shoulder_Rotation Shoulder_Pitch Elbow Wrist_Pitch Wrist_Roll Gripper
Robot/Base
Robot/Fixed_Gripper
```

如果新 USD 的命名不同，应先修改 `robot_cfg.py` 与 `ee_frame`，不要通过模糊匹配掩盖错误。

## 4. 阶段一：训练 PPO 专家

最简单的启动方式是在工程根目录执行：

```bash
./train_ppo.sh
```

它会直接定位 `env_isaaclab` 中的 Python，不受当前终端激活的是 `base` 还是其他环境影响；默认以 64 个并行环境打开图形界面。第一次启动可能需要一两分钟加载 Isaac Sim。正式训练通常使用更多环境并关闭界面：

```bash
./train_ppo.sh --headless --num-envs 1024
```

如果只想检查资产和任务能否初始化：

```bash
./train_ppo.sh --smoke-test
```

训练前也可以重新采样末端工作空间，防止修改 USD、基座方向或动作范围后让方块变得不可达：

```bash
./train_ppo.sh --check-reachability
```

当前 TCP 已根据两指几何设置到实际捏取中心；图形训练时会显示一个 3 cm 坐标标记。1024 姿态检查覆盖了 100%（140/140）的拿取、运输和放置网格，最差最近距离约 3.76 cm。

环境配置本身默认 2048 个并行环境；一键脚本为了便于观察，在图形模式下覆盖为 64。此机器建议先用 1024 个环境做正式无界面训练：

```bash
cd /home/jasper/Desktop/RL_to_VLA/so101-rl-to-vla
/home/jasper/miniforge3/envs/env_isaaclab/bin/python scripts/ppo/train.py \
  --task SO101-RL2VLA-Stack-v0 \
  --num_envs 1024 \
  --headless
```

显存不足可先降到 512。主要设置：120 Hz 物理、30 Hz 控制、12 秒上限；PPO 观察关节位置/速度、小方块、大方块及末端真值位姿。

奖励课程为：靠近小方块 → 抬起 → 运输到大方块顶面 → 居中并释放。首次抬起前，
小方块相对出生点的 XY 位移在 2 cm 内不惩罚，超过后会受到平滑增加、最大权重为
`-4.0` 的防推惩罚；方块一旦抬起过，该项在本 episode 内永久关闭。成功判定同时要求：

- XY 中心误差小于 3.5 cm；
- 小方块中心高度接近大方块顶面；
- 末端离开小方块至少 5.5 cm。

训练完成后用本工程的 play 入口检查 checkpoint（它会注册 SO101 外部任务）：

```bash
/home/jasper/miniforge3/envs/env_isaaclab/bin/python scripts/ppo/play.py \
  --task SO101-RL2VLA-Stack-v0 \
  --num_envs 16 \
  --checkpoint /path/to/model.pt
```

建议 PPO 在至少 1000 个独立 reset 上达到 90% 以上成功率后再生成数据。

## 5. 阶段二：PPO 生成视觉数据

采集环境加入腕部和第三视角相机，每个 episode 随机化：

- 小方块和大方块的位置、yaw；
- 两个方块的 RGB 颜色；
- 灯光亮度和色偏。

```bash
cd $ISAACLAB_ROOT
./isaaclab.sh -p /home/jasper/Desktop/RL_to_VLA/so101-rl-to-vla/scripts/dataset/collect_ppo_rollouts.py \
  --checkpoint /path/to/model.pt \
  --output /home/jasper/Desktop/RL_to_VLA/so101-rl-to-vla/datasets/ppo_success.hdf5 \
  --episodes 500 \
  --enable_cameras
```

先检查 HDF5：

```bash
python scripts/dataset/audit_hdf5.py datasets/ppo_success.hdf5
```

再在 LeRobot 环境转换：

```bash
python scripts/dataset/hdf5_to_lerobot.py \
  --input datasets/ppo_success.hdf5 \
  --output datasets/lerobot_so101_stack \
  --repo-id local/so101_rl_stack
```

转换器不会沿用旧工程的 `state[t-1]` 修正：本采集器本身就在执行动作前保存 `state[t]`，因此样本已严格对齐为 `(image_t, state_t, action_t)`。

## 6. 阶段三：训练 SmolVLA

```bash
python scripts/vla/train_smolvla.py \
  --base-model /path/to/SmolVLA-base \
  --dataset datasets/lerobot_so101_stack \
  --repo-id local/so101_rl_stack \
  --output models/smolvla_stack_v1 \
  --steps 20000 \
  --batch-size 32
```

默认学习率 `1e-5`、4 帧观察、AMP，并关闭额外图像增强。仿真采集已经覆盖颜色与光照变化，再做强随机裁剪可能破坏小方块的空间信息。

训练前建议保留最后 10% 的随机种子只用于评测；不要用训练成功轨迹本身报告闭环成功率。

## 7. 阶段四：闭环评测 VLA

模型和 Isaac Sim 分属两个环境，采用 TCP 分离。

终端 A（LeRobot 环境）：

```bash
cd so101-rl-to-vla/scripts/vla
python vla_policy_server.py \
  --checkpoint ../../models/smolvla_stack_v1/checkpoints/020000 \
  --dataset ../../datasets/lerobot_so101_stack
```

终端 B（Isaac Lab 环境）：

```bash
cd $ISAACLAB_ROOT
./isaaclab.sh -p /home/jasper/Desktop/RL_to_VLA/so101-rl-to-vla/scripts/vla/evaluate_vla.py \
  --episodes 100 \
  --replan-interval 10 \
  --output /home/jasper/Desktop/RL_to_VLA/so101-rl-to-vla/outputs/vla_eval.json \
  --enable_cameras
```

`replan-interval=10` 表示每 10 个控制步用最新视觉重新规划，同时真正执行 chunk 中的多个动作。评测固定独立 seed，并输出：

- 闭环任务成功率；
- 成功率的 Wilson 95% 置信区间；
- 成功轨迹平均完成步数；
- 每条轨迹达到过的最佳 XY 对齐误差；
- 每个 episode 的明细。

建议验收门槛：100 个未见随机场景中成功率 ≥80%，且 95% 置信区间下界 ≥70%。随后再增加一组更强灯光/颜色范围的 OOD 测试，避免只报告同分布结果。

## 8. 离线检查

不安装 Isaac Sim 也能运行协议与工具测试：

```bash
python -m pip install -r requirements-offline.txt
pytest -q
python -m compileall -q .
```

## 9. 当前需要现场确认的一项

SO101 USD 的 6 个关节、刚体 prim、夹爪开口、TCP 和物体工作区已经在实际仿真中确认。剩余需要在进入数据采集阶段前确认的是摄像头外参：代码给出的是复用初始值，必须在 Isaac Sim GUI 中确认小方块、大方块和夹爪在整个工作区均可见。

这项工作不影响当前无相机 PPO 训练。
