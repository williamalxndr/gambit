"""Train PPO and SAC with SB3, selecting by chronological validation log growth."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import time

import numpy as np
import stable_baselines3 as sb3
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import torch

from common import (
    ALGORITHMS, ASSETS, CUTS, SEEDS, TRAIN_HORIZON, model_path, replay, requested_assets,
    split_env, training_fingerprint, write_json,
)


TIMESTEPS = 100_000
CHECKPOINT_EVERY = 25_000
SETTINGS = {
    "PPO": {"n_steps": 1000, "batch_size": 100},
    "SAC": {"buffer_size": TIMESTEPS, "learning_starts": 1000, "batch_size": 128,
            "train_freq": 4, "gradient_steps": 1},
}


def train_one(name, timeframe, algorithm, seed, force):
    torch.set_num_threads(1)
    path = model_path(name, timeframe, algorithm, seed)
    path.mkdir(parents=True, exist_ok=True)
    manifest = path / "training.json"
    fingerprint = training_fingerprint(name, timeframe)
    config = {
        "env": name, "timeframe": timeframe, "algorithm": algorithm, "seed": seed,
        "train_timesteps": TIMESTEPS, "gamma": 1.0, "episode_length": TRAIN_HORIZON,
        "fit_data_sha256": fingerprint, "split_boundaries_utc": [t.isoformat() for t in CUTS],
        "sb3_version": sb3.__version__, "torch_version": torch.__version__,
        "settings": SETTINGS[algorithm], "normalize_market_only": True,
    }
    if not force and manifest.exists() and (path / "best_model.zip").exists() and (
        path / "normalization.pkl"
    ).exists():
        saved = json.loads(manifest.read_text())
        if all(saved.get(k) == v for k, v in config.items()):
            print(f"{name} {algorithm} seed {seed} already complete", flush=True)
            return
    train = VecNormalize(
        DummyVecEnv([lambda: split_env(name, timeframe, "train")]),
        norm_obs_keys=["market"], norm_reward=False, gamma=1.0,
    )
    validation = split_env(name, timeframe, "val")
    training_env = train.venv.envs[0].unwrapped
    config["execution_rates"] = {
        key: getattr(training_env, key) for key in
        ("buy_fee", "sell_fee", "buy_spread", "sell_spread", "buy_slippage", "sell_slippage")
    }
    config["training_events_utc"] = [training_env.data.events[i].isoformat() for i in (0, -1)]
    print(f"{name} {algorithm} seed {seed} training", flush=True)
    started = time.monotonic()
    model = getattr(sb3, algorithm)("MultiInputPolicy", train, seed=seed, gamma=1.0,
                                    device="cpu", **SETTINGS[algorithm])
    scores = []
    best = -np.inf
    best_step = None
    for _ in range(TIMESTEPS // CHECKPOINT_EVERY):
        model.learn(CHECKPOINT_EVERY, reset_num_timesteps=False)
        before = float(train.obs_rms["market"].count)
        curve, _, _ = replay(validation, lambda obs, _: model.predict(
            train.normalize_obs(obs), deterministic=True
        )[0])
        if float(train.obs_rms["market"].count) != before:
            raise RuntimeError("Validation updated training normalization")
        growth = float(np.log(curve.iloc[-1] / curve.iloc[0]))
        scores.append({"timesteps": model.num_timesteps, "validation_log_return": growth})
        if growth > best:
            best, best_step = growth, model.num_timesteps
            model.save(path / "best_model")
            train.save(path / "normalization.pkl")
        print(f"{name} {algorithm} seed {seed} {model.num_timesteps:,}/{TIMESTEPS:,}  "
              f"validation log return {growth:+.5f}", flush=True)
    if model.num_timesteps != TIMESTEPS:
        raise RuntimeError(f"Expected {TIMESTEPS} training steps, got {model.num_timesteps}")
    write_json(manifest, {
        **config, "validation_events_utc": [t.isoformat() for t in curve.index[[0, -1]]],
        "best_timesteps": best_step, "validation": scores,
        "duration_seconds": round(time.monotonic() - started, 2),
    })
    train.close()
    validation.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=ASSETS)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--algo", choices=ALGORITHMS)
    parser.add_argument("--timeframe", choices=["1h"], default="1h")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent CPU training runs")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    for name in requested_assets(args, parser):
        jobs = [(name, args.timeframe, algo, seed, args.force)
                for algo, seed in product((args.algo,) if args.algo else ALGORITHMS, SEEDS)]
        if args.workers == 1:
            for job in jobs:
                train_one(*job)
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for job in [pool.submit(train_one, *args) for args in jobs]:
                    job.result()


if __name__ == "__main__":
    main()
