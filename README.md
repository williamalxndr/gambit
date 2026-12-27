# Gambit v0

Gambit replays historical sessions for a fully funded, long-only account. Three
Gymnasium IDs share one `TradingEnv`. Each action sets a target fraction of
wealth in the base asset. Cash and portfolio equity are in the quote currency.

| Environment | Base holding | Initial cash | Calendar and intended reference |
| --- | --- | ---: | --- |
| `Gambit/XAUUSD-v0` | Fine troy ounces of gold | USD 10,000 | London PM sessions, LBMA PM USD |
| `Gambit/USDIDR-v0` | USD balance | IDR 100,000,000 | Bank Indonesia publication sessions, JISDOR |
| `Gambit/BTCUSD-v0` | Spot BTC | USD 10,000 | Every UTC day, Kraken BTC/USD daily last trade |

## Install and run

From the repository root with Python 3.10 or newer, run

```sh
python3 -m venv venv
source venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q
python main.py
```

The tests include Gymnasium's `check_env` for all three IDs. The example runs
one **synthetic, frictionless** test episode per asset with a constant 50% target.
If macOS marks files in a synced `.venv` as hidden, Python can skip the editable
install's startup file. The non-hidden `venv` above avoids that issue.

## Hourly PPO and SAC experiments

Install the optional Stable-Baselines3, PyTorch and plotting dependencies in a
Python environment supported by PyTorch. The recorded runs used Python 3.14.

```sh
python -m pip install -e '.[experiments]'
python experiments/train.py --env XAUUSD-v0 --algo PPO --timeframe 1h
python experiments/train.py --all --workers 4
python experiments/evaluate.py --env XAUUSD-v0
python experiments/evaluate.py --all
```

Each algorithm trains for 100,000 transitions per seed (0, 1, 2) with
`gamma=1.0`. PPO uses 1,000-step rollouts. SAC performs one update per
four new steps, with a 1,000-step warm-up. Both use SB3's default network
architectures and raw environment rewards. The policy receives unmodified
bounded account features and market observations standardized with training-only
running statistics. Each saved model has its own normalization state.

The splits use UTC availability and begin in 2009, 2021 and 2024, ending before
2027. Gold and Bitcoin use all available rows inside each period. Bitcoin begins
in 2012. USD/IDR is skipped because the repository contains only daily data for it.
Training samples random 63-step episodes. Every 25,000 steps, deterministic
validation runs one continuous account through the entire validation period.
The checkpoint with the highest terminal validation log growth is saved, with
the earlier checkpoint used for a tie. The held-out test follows the same
single-account replay policy. The horizon feature spans the full test episode,
which is longer than the sampled training episodes.

The experiments use the environment's default zero fees, spreads and slippage
for every policy, including buy and hold, cash and the constant 50% target.
Gold bar closes come from bid-only data and are used as the replay price. Fills
occur at the next observed hourly close, including after weekends or gaps.
The hourly loader preserves the calendar-day gap feature and skips empty hours
without filling them. Final equity is marked to market after the final passive
interval.

Models, frozen normalization and validation logs are under `experiments/models/`.
Results under `experiments/results/` include individual seeds, arithmetic means,
sample standard deviations and deterministic baselines. CAGR uses elapsed calendar
time. Sharpe and Sortino use observed UTC daily closes and a zero risk-free rate,
with annualization based on the number of return observations per elapsed year.
Undefined ratios are blank. Maximum drawdown uses every mark. Trades count fills
with nonzero size. Plots show the seed mean and observed range for learned policies.

## Training and evaluation

```python
import gymnasium as gym
import numpy as np
import gambit  # registers the environments
from gambit.env.data import synthetic_data

data = synthetic_data("BTCUSD", periods=1000, seed=7)  # or a local "btc.csv"
# Illustrative fee assumptions only. Use the same scenario for both splits.
settings = dict(data=data, buy_fee=0.001, sell_fee=0.001, initial_balance=10_000)
train = gym.make("Gambit/BTCUSD-v0", split="train", random_start=True, **settings)
obs, info = train.reset(seed=42)
action = np.array([0.5], dtype=np.float32)
obs, reward, terminated, truncated, info = train.step(action)

test = gym.make("Gambit/BTCUSD-v0", split="test", random_start=False, **settings)
for start in test.unwrapped.evaluation_starts:
    obs, info = test.reset(options={"start_index": start})
    total = 0.0
    while True:
        obs, reward, terminated, truncated, info = test.step(action)
        total += reward
        if terminated or truncated:
            break
    print(start, total, info["equity"])
train.close()
test.close()
```

The first eligible decision needs `window_size + volatility_window - 1` prior
marks (51 by default). The default cuts are 70% and 85% of elapsed time from
that first usable release to the last release. Rows belong to `train`, `val` or
`test` by **UTC availability**, with each cut included in the later partition.
For common cross-asset boundaries pass the same
`split_dates=("2022-01-01", "2023-01-01")` to each instance. Dates mean UTC midnight.

Training samples uniformly from all eligible starts by default. Validation and
test reset to the first eligible start unless given a zero-based input row
position. `env.unwrapped.eligible_starts` lists valid positions and
`evaluation_starts` selects chronological, disjoint blocks of `H + 2` marks.
Warm-up may read earlier public rows across the left boundary. All decisions,
fills and passive marks stay inside the partition. Incomplete blocks are skipped.
A partition with no complete episode raises an error.

## Historical data

Run the acquisition script from the repository root with the Python dependencies
installed and `curl` on your path.

```sh
python scripts/download_data.py --asset all --timeframe all
python scripts/download_data.py --asset BTCUSD --timeframe all
python scripts/download_data.py --asset XAUUSD --timeframe 1h
```

The downloader uses every available HistData XAU/USD minute archive listed in
its public index, the Bitstamp BTC/USD minute snapshot published by Zielak
(mczielinski) under CC BY-SA 4.0, and the BIS daily USD/IDR reference series.
It caches completed downloads under `data/.cache`. After an interruption, rerun
the same command to reuse completed gold archives and refresh the newest file.
Bitstamp and BIS
publish replacement snapshots. A refresh fetches the new snapshot before
replacing the cached one. Use `--offline` to rebuild CSVs from local archives.
The CSV files and cache are ignored by Git.

See `data/metadata.json` for provenance, date ranges, coverage gaps, and provider
limitations. Higher intervals aggregate closed one-minute bars without filling gaps.
BTC volume is measured in BTC. Gold OHLC values are bid quotes from HistData.
The gold feed has neither ask quotes nor traded volume, and BIS publishes a
reference price without OHLC or volume. BIS observations use an assumed Jakarta
end-of-day availability because the archive lacks original release timestamps
and vintages. Use a point-in-time feed for experiments that require them.

The downloadable CSVs include both the requested timestamp and price column names
and the aliases the loader reads. Gambit still expects one row per daily session.
Use contiguous daily segments and pass confirmed holiday closures where needed.
Intraday exports are for separate research. For downloaded gold, the daily
session is labeled in London time, with weekend opens assigned to Monday.

Supply one contiguous segment as a pandas DataFrame or local CSV, ordered
oldest first with one unique row per session. For example, a synthetic BTC row
could look like this.

```csv
session_date,event_time,available_at,price,tradable
2024-01-01,2024-01-02T00:00:00Z,2024-01-02T00:01:00Z,100.00,true
```

| Column | Meaning |
| --- | --- |
| `session_date` | Local calendar date without time or offset. Use Europe/London, Asia/Jakarta or UTC as appropriate. |
| `event_time` | Timezone-aware event timestamp for that session. A BTC close can use the following UTC midnight. |
| `available_at` | Earliest defensible timezone-aware release, at or after the event and strictly before the next event. |
| `price` | Positive finite quote currency per base unit. |
| `bid`, `ask` | Optional synchronized pair throughout the segment. Both must be positive, uncrossed and have midpoint `price`. |
| `tradable` | Optional boolean or 0/1, default true. False marks a valuation-only row and cancels any incoming order. |

Timestamps are normalized to UTC. Calendar gaps use local dates. Gold and FX
expect weekdays minus explicitly supplied closures, e.g.
`holidays=["2024-01-01"]`. Supply the actual benchmark calendar for the period.
BTC requires consecutive days, including weekends. Separate missing sessions
or unknown releases into independent segments with fresh warm-up. Never forward-fill
an executable price. Use completed BTC sessions and document fallback marks,
source, timezone, release policy, permissions, data version and costs. The
package distribution includes neither market archives nor a holiday database.

## Model and ledger

For fixed data and settings the finite-horizon POMDP has deterministic
transitions and observations. Its hidden state is the row, decisions left,
cash `B`, units `q`, peak equity `K` and fee-inclusive mean unit cost.
Equity `E = B + q*p` and exposure `w = q*p/E` are derived in float64.

The policy receives a float32 Dict. Write `b(x,s) = x / (s + abs(x))`.

- **market** has shape `(window_size, 3)` (default 32 rows, oldest first).
  Columns are log return and trailing population volatility, both transformed
  by `b(x, feature_scale)`, then elapsed local days transformed by `b(days, 1)`.
  Defaults are `volatility_window=20` and `feature_scale=0.01`.
- **account** has shape `(5,)` and contains `w`, `b(log(E/E0), 1)`,
  drawdown `1-E/K`, decisions left divided by horizon, and
  `b(log(p/E0), 1)` for one base unit.

A float32 Box action of shape `(1,)` requests post-cost exposure in [0, 1].
Zero sells all units, one invests all cash, and the reported interior weight
holds. Constraints can leave cash or dust. At the current price, let
`d = a*E - q*p`. A buy locks the all-in budget
`(1 + kb)*d/(1 + a*kb)`. A sale locks `-d/(p*(1 - a*ks))` units.
The estimates use only current quotes and configured rates.

At the next row, actual quotes replace synthetic concessions. Otherwise
ask and bid are `p*(1 + buy_spread)` and `p*(1 - sell_spread)`. Apply adverse
`buy_slippage` or `sell_slippage`, then charge `buy_fee` or `sell_fee` on fill
value in quote currency. The all-in rates are `kb = buy_price*(1+buy_fee)/p - 1`
and `ks = 1 - sell_price*(1-sell_fee)/p`. All rates default to zero, a
frictionless scenario on single-price data. Supply calibrated or explicitly
assumed rates as fractions. Avoid charging an included cost twice.

Fills respect `max_trade_size` and `position_limit` in base units, round down
to `quantity_step`, then check `min_quantity` and `min_notional` at the side
price before fees. Defaults allow continuous fractional units without caps or
minimums. Unfilled remainders expire. Only previously held units earn the move
to the fill. Cash changes by the signed purchase or sale proceeds less commission.
The ledger checks that marked equity equals prior equity plus the old position's
price change less total execution cost.

Reward is `log(E_next) - log(E)`. Use **gamma = 1** in the learner so episode
reward sums to `log(E_terminal/E_initial)`. Costs enter equity once.
With `episode_length=63`, the final step includes the last fill and one further
passive mark. Both enter `env.unwrapped.equity_history` and drawdown. The 65th
mark terminates the episode without liquidation or truncation.

Use `info` for accounting, committed orders, signed fills, status, fees, total
cost, execution and final exposure, cumulative realized P&L and current unrealized
P&L. The terminal `hypothetical_exit_value` assumes a single feasible sale at
the final mark. It is `None` when `unsellable_residual` is positive and never
affects reward.

## Scope and reference

Historical replay is price-taking. There is no interactive market response or
guarantee of an executable fill at a reference price. Gold and FX benchmark fills
are synthetic. BTC prints provide no depth guarantee. Settlement is immediate
with zero interest and carry. There is no leverage, borrowing, short selling,
financing, market impact or stochastic execution.

Design reference — *Gambit v0 · Trading environment specification*, 27 December
2026, §§B2, C1–C7, D1–D4 and E2. The worked ledger in §F2 is reproduced in
`tests/test_accounting.py`.

## ETHUSDT order book replay

The offline ETHUSDT workflow preserves Bybit book depth in the source ZIP
and generates causal Parquet features from local data. See the
[ETHUSDT training protocol](docs/ethusdt-training.md) for the loader, CLI,
execution assumptions, and inputs needed before training.
