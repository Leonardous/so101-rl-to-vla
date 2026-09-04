#!/usr/bin/env bash
# 一键启动 SO101 的 PPO 训练。默认打开 Isaac Sim 图形界面。

set -euo pipefail

# 某些 IDE 终端会传入 TERM=dumb，Isaac Lab 启动脚本中的终端初始化会因此退出。
if [[ "${TERM:-}" == "" || "${TERM:-}" == "dumb" ]]; then
    export TERM=xterm-256color
fi

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-/home/jasper/workspace/IsaacLab_22}"
CONDA_ENV="${ISAACLAB_ENV:-env_isaaclab}"
PYTHON_BIN="${ISAACLAB_PYTHON:-}"
TASK="SO101-RL2VLA-Stack-v0"
NUM_ENVS="${NUM_ENVS:-64}"
MAX_ITERATIONS="${MAX_ITERATIONS:-3000}"
SEED="${SEED:-42}"
HEADLESS=0
EXTRA_ARGS=()

show_help() {
    cat <<'EOF'
用法：
  ./train_ppo.sh                         # 64 环境，打开图形界面
  ./train_ppo.sh --num-envs 256          # 自定义并行环境数
  ./train_ppo.sh --headless              # 无界面正式训练
  ./train_ppo.sh --smoke-test            # 1 环境、1 次迭代，快速检查
  ./train_ppo.sh --check-reachability     # 训练前检查物体工作区是否可达
  ./train_ppo.sh --check-randomization    # 连续 reset，检查两个方块是否真正随机
  ./train_ppo.sh --max-iterations 500

可选环境变量：
  ISAACLAB_ROOT  Isaac Lab 根目录
  ISAACLAB_ENV   Conda 环境名，默认 env_isaaclab
  ISAACLAB_PYTHON 可选：直接指定 Isaac Lab 环境的 Python
  NUM_ENVS       默认并行环境数
  MAX_ITERATIONS 默认训练迭代数
  SEED           随机种子

未识别的参数会原样传给 Isaac Lab 的 RSL-RL train.py。
EOF
}

resolve_isaaclab_python() {
    # 不依赖当前终端是否激活了 base/env_isaaclab。Isaac Lab 的启动器只根据
    # CONDA_PREFIX 选 Python，嵌套 conda run 时某些终端会把 base 前缀传进去，
    # 因此这里解析目标环境后直接调用其中的 Python。
    if [[ -z "$PYTHON_BIN" ]]; then
        if ! command -v conda >/dev/null 2>&1; then
            echo "错误：找不到 conda，请先初始化 Conda shell。" >&2
            exit 1
        fi

        local env_prefix
        if [[ "$CONDA_ENV" == /* ]]; then
            env_prefix="$CONDA_ENV"
        else
            env_prefix="$(conda env list | awk -v env_name="$CONDA_ENV" '$1 == env_name { print $NF; exit }')"
        fi
        if [[ -z "$env_prefix" ]]; then
            echo "错误：找不到 Conda 环境：$CONDA_ENV" >&2
            echo "可通过 ISAACLAB_ENV=环境名 或 ISAACLAB_PYTHON=/绝对路径/python 指定。" >&2
            exit 1
        fi
        PYTHON_BIN="$env_prefix/bin/python"
    fi

    if [[ ! -x "$PYTHON_BIN" ]]; then
        echo "错误：Isaac Lab Python 不存在或不可执行：$PYTHON_BIN" >&2
        exit 1
    fi
    if ! "$PYTHON_BIN" -c "import importlib.util; raise SystemExit(importlib.util.find_spec('isaaclab') is None)"; then
        echo "错误：$PYTHON_BIN 中没有安装 isaaclab。" >&2
        exit 1
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --headless)
            HEADLESS=1
            shift
            ;;
        --num-envs|--num_envs)
            [[ $# -ge 2 ]] || { echo "错误：$1 缺少数值" >&2; exit 2; }
            NUM_ENVS="$2"
            shift 2
            ;;
        --max-iterations|--max_iterations)
            [[ $# -ge 2 ]] || { echo "错误：$1 缺少数值" >&2; exit 2; }
            MAX_ITERATIONS="$2"
            shift 2
            ;;
        --seed)
            [[ $# -ge 2 ]] || { echo "错误：--seed 缺少数值" >&2; exit 2; }
            SEED="$2"
            shift 2
            ;;
        --smoke-test)
            NUM_ENVS=1
            MAX_ITERATIONS=1
            HEADLESS=1
            shift
            ;;
        --check-reachability)
            resolve_isaaclab_python
            cd "$PROJECT_DIR"
            exec "$PYTHON_BIN" "$PROJECT_DIR/scripts/ppo/check_reachability.py" --headless
            ;;
        --check-randomization)
            resolve_isaaclab_python
            cd "$PROJECT_DIR"
            # 严格检查 PhysX 以及 GUI/相机实际使用的 USD 可视变换。
            exec "$PYTHON_BIN" "$PROJECT_DIR/scripts/ppo/check_cube_randomization.py" \
                --headless --disable_fabric
            ;;
        -h|--help)
            show_help
            exit 0
            ;;
        *)
            EXTRA_ARGS+=("$1")
            shift
            ;;
    esac
done

resolve_isaaclab_python

if [[ ! -x "$ISAACLAB_ROOT/isaaclab.sh" ]]; then
    echo "错误：找不到 $ISAACLAB_ROOT/isaaclab.sh" >&2
    echo "可以通过 ISAACLAB_ROOT=/正确路径 ./train_ppo.sh 指定。" >&2
    exit 1
fi

ROBOT_URDF="$PROJECT_DIR/source/so101_rl_vla/so101_rl_vla/assets/robots/so101/urdf/so_arm101.urdf"
if [[ ! -f "$ROBOT_URDF" ]]; then
    echo "错误：找不到项目内置 SO-ARM101 URDF：$ROBOT_URDF" >&2
    echo "请确认工程目录完整，urdf/assets 下还应包含配套 STL。" >&2
    exit 1
fi

COMMAND=(
    "$PYTHON_BIN"
    "$PROJECT_DIR/scripts/ppo/train.py"
    --task "$TASK"
    --num_envs "$NUM_ENVS"
    --max_iterations "$MAX_ITERATIONS"
    --seed "$SEED"
)

if [[ "$HEADLESS" -eq 1 ]]; then
    COMMAND+=(--headless)
fi
COMMAND+=("${EXTRA_ARGS[@]}")

echo "[SO101] Isaac Lab：$ISAACLAB_ROOT"
echo "[SO101] Conda 环境：$CONDA_ENV"
echo "[SO101] Python：$PYTHON_BIN"
echo "[SO101] 内置机器人 URDF：$ROBOT_URDF"
echo "[SO101] 并行环境：$NUM_ENVS；迭代数：$MAX_ITERATIONS；seed：$SEED"
if [[ "$HEADLESS" -eq 1 ]]; then
    echo "[SO101] 运行模式：无界面"
else
    echo "[SO101] 运行模式：图形界面（关闭窗口或按 Ctrl+C 可停止）"
fi
echo "[SO101] 日志目录：$PROJECT_DIR/logs/rsl_rl/so101_rl2vla_stack_soarm101_grasp_v2"

cd "$PROJECT_DIR"
exec "${COMMAND[@]}"
