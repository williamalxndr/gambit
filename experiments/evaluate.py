"""Evaluate the saved validation winners and baselines on the untouched test period."""

import argparse
import json
from functools import partial

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd
import stable_baselines3 as sb3
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import torch

from common import ALGORITHMS, ASSETS, RESULTS, SEEDS, model_path, replay, requested_assets, split_env


BASELINES = {"Buy and Hold": 1.0, "Cash Only": 0.0, "Constant 50%": 0.5}
POLICIES = (*ALGORITHMS, *BASELINES)
METRICS = ("initial_equity", "final_equity", "cumulative_return_pct", "annualized_return_pct",
           "sharpe_ratio", "sortino_ratio", "maximum_drawdown_pct", "total_transaction_costs",
           "number_of_trades")


def metrics(curve, cost, trades):
    ratio = curve.iloc[-1] / curve.iloc[0]
    years = (curve.index[-1] - curve.index[0]) / pd.Timedelta(days=365.25)
    # Sample the last observed equity on each UTC date. Include the initial mark.
    daily = curve.loc[~curve.index.normalize().duplicated(keep="last")]
    if daily.index[0] != curve.index[0]:
        daily = pd.concat([curve.iloc[:1], daily])
    returns = daily.pct_change().dropna()
    factor = np.sqrt(len(returns) / years)
    sigma = returns.std(ddof=1)
    downside = np.sqrt(np.square(returns.clip(upper=0)).mean())
    drawdown = (1 - curve / curve.cummax()).max()
    return dict(zip(METRICS, (
        float(curve.iloc[0]), float(curve.iloc[-1]), 100 * (ratio - 1), 100 * (ratio ** (1 / years) - 1),
        returns.mean() / sigma * factor if sigma > 0 else np.nan,
        returns.mean() / downside * factor if downside > 0 else np.nan,
        100 * drawdown, cost, trades,
    )))


def baseline_action(obs, step, *, policy):
    if policy == "Buy and Hold" and step > 0:
        # All available cash went into the initial buy under the default funding rules.
        return obs["account"][:1]
    return np.array([BASELINES[policy]], dtype=np.float32)


def model_predict(model, normalizer, obs, step):
    return model.predict(normalizer.normalize_obs(obs), deterministic=True)[0]


def plot_curves(folder, name, values, drawdown=False):
    """Plot actual wealth or drawdown as seed means and min–max seed bands."""
    asset = name.removesuffix("-v0")
    styles = {"PPO": ("#1F6F5F", "-", 1.5), "SAC": ("#1F6F5F", "--", 1.4),
              "Buy and Hold": ("#242424", "-", 1.25), "Cash Only": ("#666666", ":", 1.1),
              "Constant 50%": ("#4E4E4E", "-.", 1.1)}
    # Compute each path's drawdown before averaging across seeds.
    plot = (values / values.cummax() - 1) * 100 if drawdown else values
    fig, ax = plt.subplots(figsize=(8.1, 4.5), dpi=200, facecolor="white")
    fig.subplots_adjust(left=.12, right=.97, top=.76, bottom=.16)
    plotted = {}
    for label in POLICIES:
        color, linestyle, width = styles[label]
        if label in ALGORITHMS:
            columns = [f"{label} seed {seed}" for seed in SEEDS]
            group = plot[columns]
            ax.fill_between(plot.index, group.min(axis=1), group.max(axis=1),
                            color=color, alpha=.10, linewidth=0)
            y = group.mean(axis=1)
        else:
            y = plot[label]
        plotted[label] = y
        ax.plot(plot.index, y, color=color, linestyle=linestyle, linewidth=width, label=label)
    if drawdown:
        deepest = min(plotted, key=lambda policy: plotted[policy].min())
        headline = f"{deepest} had the deepest {asset} drawdown"
        y_label = "Drawdown from peak (%)"
        output = "drawdown_curves"
    else:
        leader = max(plotted, key=lambda policy: plotted[policy].iloc[-1])
        headline = f"{leader} finished with the highest {asset} equity"
        y_label = "Equity (USD)"
        output = "equity_curves"
    fig.text(.12, .95, headline, fontsize=14, weight="semibold", va="top", color="#171717")
    first, last = plot.index[[0, -1]].strftime("%d %b %Y")
    fig.text(.12, .893, f"{first} to {last} UTC  ·  Hourly replay  ·  Zero configured charges",
             fontsize=8.5, color="#5E6462", va="top")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.12, .854),
               ncols=5, frameon=False, fontsize=8.5, borderaxespad=0)
    fig.text(.12, .04, "PPO and SAC lines show the mean of three seeds. Shading shows the seed range.",
             fontsize=8.5, color="#5E6462")
    ax.set_ylabel(y_label, fontsize=9)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    date_ticks = mdates.MonthLocator(bymonth=[1, 7])
    ax.xaxis.set_major_locator(date_ticks)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.grid(axis="y", color="#E4E7E5", linewidth=.65)
    ax.set_axisbelow(True)
    ax.spines[["right", "top"]].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#BDC3C0")
        ax.spines[spine].set_linewidth(.7)
    ax.tick_params(length=3, width=.7, color="#929995", labelsize=8.5)
    ax.margins(x=.01, y=.06)
    fig.savefig(folder / f"{output}.png", dpi=200)
    fig.savefig(folder / f"{output}.svg")
    plt.close(fig)


def evaluate(name, timeframe):
    env = split_env(name, timeframe, "test")
    actual_costs = {key: getattr(env.unwrapped, key) for key in
                    ("buy_fee", "sell_fee", "buy_spread", "sell_spread", "buy_slippage", "sell_slippage")}
    paths = {}
    for algorithm in ALGORITHMS:
        for seed in SEEDS:
            path = model_path(name, timeframe, algorithm, seed)
            files = [path / f for f in ("training.json", "best_model.zip", "normalization.pkl")]
            if not all(f.is_file() for f in files):
                raise FileNotFoundError(f"Train {name} {algorithm} seed {seed} before evaluating")
            manifest = json.loads(files[0].read_text())
            if manifest["execution_rates"] != actual_costs:
                raise ValueError(f"Evaluation execution rates differ from training in {path}")
            paths[algorithm, seed] = (path, manifest)
    individual, curves = [], {}
    vec_env = DummyVecEnv([lambda: env])
    for (algorithm, seed), (path, config) in paths.items():
        model = getattr(sb3, algorithm).load(path / "best_model.zip", device="cpu")
        norm = VecNormalize.load(path / "normalization.pkl", vec_env)
        norm.training = False
        norm.norm_reward = False
        name_on_plot = f"{algorithm} seed {seed}"
        curves[name_on_plot], cost, trades = replay(env, partial(model_predict, model, norm))
        individual.append(dict(policy=algorithm, seed=seed, statistic="individual", n_seeds=1,
                               checkpoint_timesteps=config["best_timesteps"],
                               **metrics(curves[name_on_plot], cost, trades)))
        print(f"{name} {name_on_plot}  final equity {curves[name_on_plot].iloc[-1]:,.2f}", flush=True)
    for policy in BASELINES:
        curves[policy], cost, trades = replay(env, partial(baseline_action, policy=policy))
        if policy == "Buy and Hold" and trades != 1:
            raise RuntimeError("The Buy and Hold baseline must enter exactly once")
        individual.append(dict(policy=policy, statistic="baseline", **metrics(curves[policy], cost, trades)))
    data = pd.DataFrame(individual)
    summaries = []
    for algorithm, group in data[data.statistic == "individual"].groupby("policy", sort=False):
        for statistic, values in (("mean", group[list(METRICS)].mean()),
                                  ("std", group[list(METRICS)].std(ddof=1))):
            summaries.append(dict(policy=algorithm, statistic=statistic, n_seeds=len(group), **values))
    data = pd.concat([data, pd.DataFrame(summaries)], ignore_index=True)
    values = pd.DataFrame(curves).rename_axis("event_time_utc")
    data.insert(0, "env", name)
    data.insert(1, "timeframe", timeframe)
    data.insert(2, "test_start_utc", values.index[0].isoformat())
    data.insert(3, "test_end_utc", values.index[-1].isoformat())
    data.insert(4, "marks", len(values))
    folder = RESULTS / name
    folder.mkdir(parents=True, exist_ok=True)
    plot_curves(folder, name, values)
    plot_curves(folder, name, values, drawdown=True)
    values.to_csv(folder / "curves.csv")
    data.to_csv(folder / "summary.csv", index=False)
    env.close()
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=ASSETS)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--timeframe", choices=["1h"], default="1h")
    args = parser.parse_args()
    torch.set_num_threads(1)
    names = requested_assets(args, parser)
    if not names:
        return
    results = {name: evaluate(name, args.timeframe) for name in names}
    # Preserve the other assets' results when refreshing one environment.
    for name in ASSETS:
        path = RESULTS / name / "summary.csv"
        if name not in results and path.is_file():
            results[name] = pd.read_csv(path)
    pd.concat([results[name] for name in ASSETS if name in results], ignore_index=True).to_csv(
        RESULTS / "summary.csv", index=False
    )


if __name__ == "__main__":
    main()
