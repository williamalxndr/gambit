"""Train ETHUSDT policies from a synchronized offline tape and save learning curves."""

import argparse
import csv
from datetime import date
import json
import math
from pathlib import Path


def plot_curve(csv_path, path, show=False):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    log = pd.read_csv(csv_path)
    train = log[log.split == "train"]
    validation = log[log.split == "validation"]
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    if not train.empty:
        rolling = train.net_log_return.rolling(50, min_periods=1).mean()
        ax.plot(train.timesteps, rolling, color="#666666", label="Training · rolling mean (50 episodes)")
    if not validation.empty:
        x = validation.timesteps
        mean = validation.net_log_return
        sd = validation.std_net_log_return
        ax.fill_between(x, mean - sd, mean + sd, color="#1F6F5F", alpha=.14)
        ax.plot(x, mean, color="#1F6F5F", marker="o", label="Validation · mean ± 1 sample SD")
    ax.axhline(0, color="#bbbbbb", lw=.8)
    ax.set(title="ETHUSDT perpetual · net learning curve", xlabel="Environment steps",
           ylabel="Net log equity return per episode")
    ax.grid(axis="y", alpha=.2)
    ax.spines[["right", "top"]].set_visible(False)
    if not log.empty:
        ax.legend(frameon=False)
    fig.savefig(path, dpi=200)
    if show:
        plt.show()
    plt.close(fig)


def train(args):
    import numpy as np
    import torch
    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from gambit.ethusdt import PerpetualReplay, ReplayConfig

    torch.set_num_threads(args.threads)
    train_paths, val_paths = [], []
    for path in sorted(args.tape.glob("date=*/tape.parquet")):
        day = date.fromisoformat(path.parent.name.removeprefix("date="))
        if args.train_start <= day < args.val_start:
            train_paths.append(path)
        elif args.val_start <= day < args.test_start:
            val_paths.append(path)
    if not train_paths or not val_paths:
        raise ValueError("Both training and validation need prepared ETHUSDT tape partitions")
    config = ReplayConfig(args.interval_ms, args.latency_ms, args.horizon, args.initial_equity,
                          args.taker_fee, args.max_eth, args.max_notional_fraction, args.qty_step,
                          args.min_qty, args.min_notional)
    training = VecNormalize(
        DummyVecEnv([lambda: Monitor(PerpetualReplay(train_paths, config))]),
        norm_obs=True, norm_reward=False, gamma=1.0,
    )
    validation = PerpetualReplay(val_paths, config)
    validation_starts = validation.validation_starts(args.val_episodes)
    if len(validation_starts) < 2:
        raise ValueError("Need at least two validation starts")
    args.output.mkdir(parents=True, exist_ok=True)
    log_path = args.output / "learning_curve.csv"
    if log_path.exists():
        raise FileExistsError(f"{log_path} already exists. Choose a new --output directory.")
    manifest = {k: str(v) if isinstance(v, (Path, date)) else v for k, v in vars(args).items()}
    manifest.update(train_files=[str(path) for path in train_paths],
                    validation_files=[str(path) for path in val_paths], validation_starts=validation_starts)
    (args.output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    policy = PPO if args.algo == "PPO" else SAC
    settings = ({"n_steps": 1000, "batch_size": 100} if args.algo == "PPO"
                else {"train_freq": 4, "gradient_steps": 1})
    model = policy("MlpPolicy", training, gamma=1.0, seed=args.seed, device="cpu", **settings)
    best = -math.inf
    with log_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["split", "timesteps", "net_log_return", "std_net_log_return", "episodes"])

        class LearningLog(BaseCallback):
            def _on_step(self):
                for info in self.locals["infos"]:
                    if "episode" in info:
                        writer.writerow(["train", self.num_timesteps, info["episode"]["r"], "", 1])
                return True

        callback = LearningLog()
        for target in range(args.validate_every, args.timesteps + 1, args.validate_every):
            model.learn(args.validate_every, reset_num_timesteps=False, callback=callback)
            if model.num_timesteps != target:
                raise RuntimeError("Unexpected training step count")
            scored = []
            for start in validation_starts:
                obs, _ = validation.reset(options={"start": start})
                done = False
                while not done:
                    action, _ = model.predict(training.normalize_obs(obs), deterministic=True)
                    obs, _, done, _, info = validation.step(action)
                scored.append(math.log(info["equity"] / config.initial_equity))
            score = float(np.mean(scored))
            writer.writerow(["validation", target, score, float(np.std(scored, ddof=1)), len(scored)])
            stream.flush()
            if score > best:
                best = score
                model.save(args.output / "best_model")
                training.save(args.output / "normalization.pkl")
                manifest["best_timesteps"] = target
                manifest["validation_mean_net_log_return"] = score
                (args.output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
            print(f"{target:,} steps · validation net log return {score:+.6f}", flush=True)
            plot_curve(log_path, args.output / "learning_curve.png")
    training.close()
    validation.close()
    if args.show:
        plot_curve(log_path, args.output / "learning_curve.png", show=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plot-only", type=Path, help="Render an existing learning_curve.csv")
    cli.add_argument("--show", action="store_true")
    cli.add_argument("--tape", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--algo", choices=["PPO", "SAC"], default="PPO")
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--threads", type=int, default=1)
    cli.add_argument("--timesteps", type=int, default=100_000)
    cli.add_argument("--validate-every", type=int, default=10_000)
    cli.add_argument("--val-episodes", type=int, default=24)
    cli.add_argument("--interval-ms", type=int, default=1000)
    cli.add_argument("--horizon", type=int, default=180)
    for flag in ("train-start", "val-start", "test-start"):
        cli.add_argument(f"--{flag}", type=date.fromisoformat)
    cli.add_argument("--latency-ms", type=int)
    for flag in ("initial-equity", "taker-fee", "max-eth", "max-notional-fraction",
                 "qty-step", "min-qty", "min-notional"):
        cli.add_argument(f"--{flag}", type=float)
    args = cli.parse_args()
    if args.plot_only:
        plot_curve(args.plot_only, args.plot_only.with_suffix(".png"), args.show)
        return
    if args.output is None:
        args.output = Path("experiments/results/ETHUSDT") / args.algo / f"seed_{args.seed}"
    required = ("tape", "train_start", "val_start", "test_start", "latency_ms", "initial_equity",
                "taker_fee", "max_eth", "max_notional_fraction", "qty_step", "min_qty", "min_notional")
    missing = ["--" + k.replace("_", "-") for k in required if getattr(args, k) is None]
    if missing:
        cli.error("Training requires " + ", ".join(missing))
    if (not args.train_start < args.val_start < args.test_start
            or not 0 < args.latency_ms < args.interval_ms
            or not all(math.isfinite(getattr(args, key)) for key in required[5:])
            or min(args.initial_equity, args.max_eth, args.qty_step, args.min_qty,
                   args.max_notional_fraction) <= 0
            or not 0 <= args.taker_fee < 1 or args.min_notional < 0 or args.max_notional_fraction > 1
            or args.horizon < 2 or args.val_episodes < 2 or args.threads < 1 or args.seed < 0
            or args.validate_every <= 0 or args.timesteps <= 0 or args.timesteps % args.validate_every
            or (args.algo == "PPO" and args.validate_every % 1000)
            or (args.algo == "SAC" and args.validate_every % 4)):
        cli.error("Invalid dates, fees, risk inputs or inconsistent training checkpoints")
    train(args)


if __name__ == "__main__":
    main()
