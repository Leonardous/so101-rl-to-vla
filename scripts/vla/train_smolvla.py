"""生成并执行可复现的 SmolVLA 微调命令。"""

import argparse
import subprocess


def build_command(args):
    return [
        "lerobot-train",
        f"--policy.path={args.base_model}",
        "--policy.load_vlm_weights=false",
        "--policy.use_amp=true",
        "--policy.n_obs_steps=4",
        f"--policy.optimizer_lr={args.learning_rate}",
        "--policy.optimizer_betas=[0.9,0.95]",
        "--policy.optimizer_weight_decay=1e-10",
        "--policy.optimizer_grad_clip_norm=10.0",
        "--policy.device=cuda",
        f"--dataset.repo_id={args.repo_id}",
        f"--dataset.root={args.dataset}",
        "--dataset.streaming=false",
        # 仿真端已经随机化颜色和光照，默认不再做可能破坏几何关系的随机裁剪。
        "--dataset.image_transforms.enable=false",
        f"--output_dir={args.output}",
        "--job_name=so101_rl_to_vla_stack",
        "--wandb.enable=false",
        "--policy.push_to_hub=false",
        f"--steps={args.steps}",
        f"--batch_size={args.batch_size}",
        "--save_freq=2000",
        "--log_freq=100",
        f"--num_workers={args.workers}",
        f"--seed={args.seed}",
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--repo-id", default="local/so101_rl_stack")
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    command = build_command(args)
    separator = " " + "\\" + "\n  "
    print(separator.join(command))
    if not args.dry_run:
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
