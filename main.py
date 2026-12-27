"""Run one synthetic, frictionless episode for each registered market."""

import gymnasium as gym
import numpy as np

import gambit
from gambit.env.data import synthetic_data


def main():
    print("Synthetic prices, frictionless execution, constant 50% target")
    target = np.array([0.5], dtype=np.float32)
    for seed, (symbol, asset) in enumerate(gambit.ASSETS.items()):
        env = gym.make(f"Gambit/{symbol}-v0", data=synthetic_data(symbol, seed=seed), split="test")
        _, info = env.reset()
        initial = info["equity"]
        total = 0.0
        while True:
            _, reward, terminated, truncated, info = env.step(target)
            total += reward
            if terminated or truncated:
                break
        print(f"{env.spec.id}  {asset.quote} {initial:,.2f} -> {info['equity']:,.2f}  "
              f"log return {total:+.6f}  marks {len(env.unwrapped.equity_history)}")
        env.close()


if __name__ == "__main__":
    main()
