"""Train ETHUSDT policies from a synchronized offline tape and save learning curves."""

import argparse
import csv
import json
import math
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path

DEFAULT_NET_ARCH = [256, 256, 128]
EPISODE_COLUMNS = (
    "policy", "start_ms", "end_ms", "net_log_return", "net_pnl_usdt", "taker_fees_usdt",
    "funding_usdt", "turnover_usdt", "fills", "max_drawdown",
)


def parse_net_arch(value):
    """Choose explicit layer widths or reproduce the SB3 architecture baseline."""
    if value == "default":
        return None
    try:
        widths = [int(item) for item in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use comma-separated widths such as 256,256,128") from error
    if any(width <= 0 for width in widths):
        raise argparse.ArgumentTypeError("All hidden layers must be positive")
    return widths


def tape_paths(root, first, stop):
    return [
        path for path in sorted(root.glob("date=*/tape.parquet"))
        if first <= date.fromisoformat(path.parent.name.removeprefix("date=")) < stop
    ]


def build_splits(args, *, holdout=False):
    from gambit.ethusdt import PerpetualReplay, ReplayConfig

    config = ReplayConfig(args.interval_ms, args.latency_ms, args.horizon, args.initial_equity,
                          args.taker_fee, args.max_eth, args.max_notional_fraction, args.qty_step,
                          args.min_qty, args.min_notional, args.lookback, args.book_features == "l2",
                          args.book_features == "minute", args.minute_features)
    dates = {"train": (args.train_start, args.val_start), "validation": (args.val_start, args.test_start)}
    if holdout:
        dates["holdout"] = (args.test_start, args.test_end)
    splits = {}
    for label, (first, stop) in dates.items():
        paths = tape_paths(args.tape, first, stop)
        if not paths:
            raise ValueError(f"No prepared ETHUSDT tape partitions for {label} [{first}, {stop})")
        splits[label] = PerpetualReplay(paths, config)
    if len({env.minute_contract for env in splits.values()}) != 1:
        raise ValueError("Minute-summary data definitions differ across experiment splits")
    if len(splits["validation"].validation_starts(2)) < 2:
        raise ValueError("Need at least two non-overlapping validation episodes")
    return splits


def preflight(args):
    """Validate complete train, validation, and holdout inputs without fitting or scoring."""
    from gambit.ethusdt import ACCOUNT_FEATURE_NAMES

    splits = build_splits(args, holdout=True)
    info = {}
    for label, env in splits.items():
        obs, _ = env.reset(options={"start": 0})
        env.step([0.0])
        info[label] = {"first_partition": env.paths[0].parent.name, "last_partition": env.paths[-1].parent.name,
                       "partitions": len(env.paths), "eligible_starts": env.eligible_count,
                       "nonoverlapping_episodes": len(env.validation_starts()), "observation_size": len(obs)}
        env.close()
    print(json.dumps({"splits": info, "market_features": env.feature_names, "account_features": ACCOUNT_FEATURE_NAMES,
                      "minute_summary_contract": json.loads(env.minute_contract) if env.minute_contract else None}, indent=2))


def score_episodes(env, starts, label, action_for_observation):
    """Use the same market windows and cost model for every policy."""
    for start in starts:
        obs, initial = env.reset(options={"start": start})
        opening = peak = env.config.initial_equity
        fees = funding = turnover = max_drawdown = 0.0
        fills = 0
        while True:
            obs, _, done, truncated, info = env.step(action_for_observation(obs))
            fees += info["taker_fee_usdt"]
            funding += info["funding_usdt"]
            turnover += info["notional_usdt"]
            fills += int(info["filled_eth"] != 0)
            equity = info["equity"]
            peak = max(peak, equity)
            max_drawdown = max(max_drawdown, 1 - equity / peak)
            if truncated:
                raise ValueError("Evaluation episode was truncated")
            if done:
                break
        yield dict(zip(EPISODE_COLUMNS, (
            label, initial["decision_ms"], info["decision_ms"], math.log(equity / opening),
            equity - opening, fees, funding, turnover, fills, max_drawdown,
        )))


def baseline_episodes(env, starts):
    yield from score_episodes(env, starts, "cash", lambda _: [0.0])
    yield from score_episodes(env, starts, "l1_imbalance", lambda _: [env.imbalance])


def normalized_policy(model, normalizer):
    return lambda obs: model.predict(normalizer.normalize_obs(obs), deterministic=True)[0]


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
    for name, text, color in (("cash", "Cash baseline", "#969696"),
                              ("l1_imbalance", "L1 imbalance baseline", "#4B4B4B")):
        baseline = log[log.split == "validation_" + name]
        if not baseline.empty:
            ax.axhline(float(baseline.net_log_return.iloc[0]), color=color, ls="--", lw=.9, label=text)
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

    from gambit.ethusdt import ACCOUNT_FEATURE_NAMES

    torch.set_num_threads(args.threads)
    splits = build_splits(args)
    training_env, validation = splits["train"], splits["validation"]
    training = VecNormalize(
        DummyVecEnv([lambda: Monitor(training_env)]),
        norm_obs=True, norm_reward=False, gamma=1.0,
    )
    validation_starts = validation.validation_starts(args.val_episodes)
    args.output.mkdir(parents=True, exist_ok=True)
    log_path = args.output / "learning_curve.csv"
    if log_path.exists():
        raise FileExistsError(f"{log_path} already exists. Choose a new --output directory.")
    manifest = {k: str(v) if isinstance(v, (Path, date)) else v for k, v in vars(args).items()}
    manifest.update(
        tape=str(args.tape.resolve()), replay=asdict(training_env.config),
        train_files=[str(path.resolve()) for path in training_env.paths],
        validation_files=[str(path.resolve()) for path in validation.paths], validation_starts=validation_starts,
        observation_size=validation.observation_space.shape[0],
        market_features=training_env.feature_names, account_features=ACCOUNT_FEATURE_NAMES,
        minute_summary_contract=training_env.minute_contract.decode() if training_env.minute_contract else None,
    )
    (args.output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    policy = PPO if args.algo == "PPO" else SAC
    settings = ({"n_steps": 1000, "batch_size": 100} if args.algo == "PPO"
                else {"train_freq": 4, "gradient_steps": 1, "buffer_size": min(args.timesteps, 300_000)})
    policy_kwargs = {} if args.net_arch is None else {"net_arch": list(args.net_arch)}
    model = policy("MlpPolicy", training, gamma=1.0, seed=args.seed, device="cpu",
                   policy_kwargs=policy_kwargs, **settings)
    manifest["trainable_policy_parameters"] = sum(p.numel() for p in model.policy.parameters() if p.requires_grad)
    best = -math.inf
    with log_path.open("x", newline="") as stream, (
        args.output / "validation_episodes.csv"
    ).open("w", newline="") as episodes_stream:
        writer = csv.writer(stream)
        writer.writerow(["split", "timesteps", "net_log_return", "std_net_log_return", "episodes"])
        episodes = csv.DictWriter(episodes_stream, ("timesteps", *EPISODE_COLUMNS))
        episodes.writeheader()
        reference = list(baseline_episodes(validation, validation_starts))
        episodes.writerows({"timesteps": 0, **row} for row in reference)
        for name in ("cash", "l1_imbalance"):
            scores = [r["net_log_return"] for r in reference if r["policy"] == name]
            writer.writerow([f"validation_{name}", 0, float(np.mean(scores)),
                             float(np.std(scores, ddof=1)), len(scores)])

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
            scored = list(score_episodes(
                validation, validation_starts, args.algo, normalized_policy(model, training)
            ))
            episodes.writerows({"timesteps": target, **row} for row in scored)
            episodes_stream.flush()
            scored = [row["net_log_return"] for row in scored]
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


def evaluate_holdout(args):
    import torch
    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from gambit.ethusdt import PerpetualReplay, ReplayConfig

    run = args.evaluate_only
    manifest = json.loads((run / "run.json").read_text())
    if "test_end" not in manifest or "replay" not in manifest or "best_timesteps" not in manifest:
        raise ValueError("Holdout evaluation needs a completed run with locked test dates")
    config = ReplayConfig(**manifest["replay"])
    latency = config.latency_ms if args.latency_ms is None else args.latency_ms
    if latency != config.latency_ms and args.tape is None:
        raise ValueError("A different latency requires --tape pointing to a tape rebuilt with that latency")
    config = replace(config, fee_rate=config.fee_rate * args.fee_multiplier, latency_ms=latency)
    if not 0 <= config.fee_rate < 1:
        raise ValueError("Scaled taker fee must be less than one")
    root = args.tape if args.tape is not None else Path(manifest["tape"])
    first, stop = (date.fromisoformat(manifest[key]) for key in ("test_start", "test_end"))
    paths = tape_paths(root, first, stop)
    dest = args.output if args.output is not None else run / f"holdout-fee-{args.fee_multiplier:g}x-{latency}ms.csv"
    if dest.exists():
        raise FileExistsError(f"{dest} already exists. Choose a new --output file.")
    torch.set_num_threads(args.threads)
    env = PerpetualReplay(paths, config)
    if env.minute_contract is not None and env.minute_contract.decode() != manifest.get("minute_summary_contract"):
        raise ValueError("Holdout minute-summary definition differs from the trained policy")
    starts = env.validation_starts(args.test_episodes or None)
    model_class = {"PPO": PPO, "SAC": SAC}[manifest["algo"]]
    model = model_class.load(run / "best_model.zip", device="cpu")
    vec = DummyVecEnv([lambda: env])
    norm = VecNormalize.load(run / "normalization.pkl", vec)
    norm.training = False
    norm.norm_reward = False
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_name(f".{dest.name}.tmp")
    try:
        with temp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, ("taker_fee_rate", "latency_ms", *EPISODE_COLUMNS))
            writer.writeheader()
            execution = {"taker_fee_rate": config.fee_rate, "latency_ms": latency}
            writer.writerows({**execution, **row} for row in
                             score_episodes(env, starts, manifest["algo"], normalized_policy(model, norm)))
            writer.writerows({**execution, **row} for row in baseline_episodes(env, starts))
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)
        vec.close()
    print(f"Saved {len(starts):,} matched holdout episodes per policy to {dest}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--plot-only", type=Path, help="Render an existing learning_curve.csv")
    mode.add_argument("--evaluate-only", type=Path, help="Run locked holdout from a completed run directory")
    mode.add_argument("--preflight", action="store_true", help="Validate all tape splits without training")
    cli.add_argument("--show", action="store_true")
    cli.add_argument("--tape", type=Path)
    cli.add_argument("--output", type=Path, help="Train output directory or holdout CSV")
    cli.add_argument("--algo", choices=["PPO", "SAC"], default="PPO")
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--threads", type=int, default=1)
    cli.add_argument("--timesteps", type=int, default=1_000_000)
    cli.add_argument("--validate-every", type=int, default=50_000)
    cli.add_argument("--val-episodes", type=int, default=24)
    cli.add_argument("--test-episodes", type=int, default=128, help="Holdout episodes, or 0 for all")
    cli.add_argument("--fee-multiplier", type=float, default=1.0, help="Holdout fee stress")
    cli.add_argument("--interval-ms", type=int, help="Default: 60,000 for minute summaries, otherwise 1,000")
    cli.add_argument("--horizon", type=int, help="Episode steps; default 60 for minute summaries, otherwise 180")
    cli.add_argument("--lookback", type=int, default=32, help="Consecutive decision rows in each observation")
    cli.add_argument("--book-features", choices=["l1", "l2", "minute"], default="l2")
    cli.add_argument("--minute-features", type=lambda value: tuple(item.strip() for item in value.split(",")),
                     default=(), help="Optional ordered subset of named minute features for ablation")
    cli.add_argument("--net-arch", type=parse_net_arch, default=DEFAULT_NET_ARCH,
                     help="Comma-separated hidden widths (256,256,128), or default for the SB3 baseline")
    for flag in ("train-start", "val-start", "test-start", "test-end"):
        cli.add_argument(f"--{flag}", type=date.fromisoformat)
    cli.add_argument("--latency-ms", type=int)
    for flag in ("initial-equity", "taker-fee", "max-eth", "max-notional-fraction",
                 "qty-step", "min-qty", "min-notional"):
        cli.add_argument(f"--{flag}", type=float)
    args = cli.parse_args()
    if args.plot_only:
        plot_curve(args.plot_only, args.plot_only.with_suffix(".png"), args.show)
        return
    if args.evaluate_only:
        if args.test_episodes < 0 or not math.isfinite(args.fee_multiplier) or args.fee_multiplier < 1 or args.threads < 1:
            cli.error("Invalid holdout episode count, fee multiplier or thread count")
        evaluate_holdout(args)
        return
    if args.interval_ms is None:
        args.interval_ms = 60_000 if args.book_features == "minute" else 1000
    if args.horizon is None:
        args.horizon = 60 if args.book_features == "minute" else 180
    if args.output is None:
        args.output = Path(__file__).resolve().parent / "results/ETHUSDT" / args.algo / f"seed_{args.seed}"
    numeric = ("initial_equity", "taker_fee", "max_eth", "max_notional_fraction",
               "qty_step", "min_qty", "min_notional")
    required = ("tape", "train_start", "val_start", "test_start", "test_end", "latency_ms", *numeric)
    missing = ["--" + k.replace("_", "-") for k in required if getattr(args, k) is None]
    if missing:
        cli.error("Required replay inputs: " + ", ".join(missing))
    if (not args.train_start < args.val_start < args.test_start < args.test_end
            or not 0 < args.latency_ms < args.interval_ms
            or not all(math.isfinite(getattr(args, key)) for key in numeric)
            or min(args.initial_equity, args.max_eth, args.qty_step, args.min_qty,
                   args.max_notional_fraction) <= 0
            or not 0 <= args.taker_fee < 1 or args.min_notional < 0 or args.max_notional_fraction > 1
            or args.horizon < 2 or args.lookback < 1 or args.val_episodes < 2 or args.threads < 1 or args.seed < 0
            or args.validate_every <= 0 or args.timesteps <= 0 or args.timesteps % args.validate_every
            or (args.algo == "PPO" and args.validate_every % 1000)
            or (args.algo == "SAC" and args.validate_every % 4)):
        cli.error("Invalid dates, fees, risk inputs or inconsistent training checkpoints")
    if args.preflight:
        preflight(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
