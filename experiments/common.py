"""Shared data splits, model paths, and chronological replay for the experiments."""

from hashlib import sha256
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import gambit  # registers Gambit environments


ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
ASSETS = ("XAUUSD-v0", "USDIDR-v0", "BTCUSD-v0")
ALGORITHMS = ("PPO", "SAC")
SEEDS = (0, 1, 2)
CUTS = pd.to_datetime(["2009-01-01", "2021-01-01", "2024-01-01", "2027-01-01"], utc=True)
WARMUP = 51  # Gambit defaults: 32 + 20 - 1
TRAIN_HORIZON = 63


def dataset_path(name, timeframe):
    return DATA / name.removesuffix("-v0") / f"{timeframe}.csv"


def requested_assets(args, parser):
    if args.all == bool(args.env):
        parser.error("choose one of --all or --env")
    names = ASSETS if args.all else (args.env,)
    available = []
    for name in names:
        if dataset_path(name, args.timeframe).exists():
            available.append(name)
        else:
            print(f"Skipping {name}: no {args.timeframe} dataset", flush=True)
    return available


def split_env(name, timeframe, split):
    """Read one partition and earlier observation-only history."""
    path = dataset_path(name, timeframe)
    idx = ("train", "val", "test").index(split)
    left, right = CUTS[idx:idx + 2]
    frame = pd.read_csv(path)
    release = pd.to_datetime(frame["available_at"], utc=True)
    # Keep only the left warm-up plus the requested partition in the actual env.
    first, stop = map(int, release.searchsorted([left, right]))
    warm_start = max(0, first - WARMUP)
    frame = frame.iloc[warm_start:stop]
    if idx == 0:
        horizon = TRAIN_HORIZON
    else:
        horizon = stop - first - 2
    if horizon < 1 or (idx > 0 and first - warm_start < WARMUP):
        raise ValueError(f"{name} has insufficient {timeframe} {split} coverage for a complete replay")
    # The train partition of this already sliced tape excludes warm-up by its start index.
    return gym.make(f"Gambit/{name}", data=frame, timeframe=timeframe,
                    split_dates=(right, right + pd.Timedelta(days=1)),
                    episode_length=horizon, random_start=(split == "train"))


def model_path(name, timeframe, algorithm, seed):
    return MODELS / name / timeframe / algorithm / f"seed_{seed}"


def training_fingerprint(name, timeframe):
    """Identify the training and validation rows only, independent of future test data."""
    frame = pd.read_csv(dataset_path(name, timeframe))
    release = pd.to_datetime(frame["available_at"], utc=True)
    fit = frame.loc[(release >= CUTS[0]) & (release < CUTS[2])]
    return sha256(pd.util.hash_pandas_object(fit, index=False).values.tobytes()).hexdigest()


def write_json(path, info):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(info, indent=2) + "\n")
    temp.replace(path)


def replay(env, predict):
    """One account from the first decision through the last passive mark."""
    obs, info = env.reset()
    start = env.unwrapped.index
    reward_sum = cost = 0.0
    trades = 0
    for step in range(env.unwrapped.episode_length):
        obs, reward, finished, truncated, info = env.step(predict(obs, step))
        reward_sum += reward
        cost += info["transaction_cost"]
        trades += info["executed_quantity"] != 0
        if truncated or finished != (step + 1 == env.unwrapped.episode_length):
            raise RuntimeError("Replay ended outside the configured financial horizon")
    values = np.asarray(env.unwrapped.equity_history)
    dates = env.unwrapped.data.events[start:env.unwrapped.index + 1]
    if not np.isclose(reward_sum, np.log(values[-1] / values[0]), atol=1e-10):
        raise ArithmeticError("Net log rewards did not reconcile to terminal equity")
    return pd.Series(values, index=dates, name="equity"), float(cost), int(trades)
