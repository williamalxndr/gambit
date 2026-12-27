"""Bounded taker-only ETHUSDT replay for offline policy research."""

from dataclasses import dataclass
from functools import lru_cache
import math

import gymnasium as gym
import numpy as np
import pyarrow.parquet as pq

from .l2 import sweep_levels


MARKET = ("bid_price", "ask_price", "mid_price", "microprice", "imbalance_l1", "ofi_l1")
INPUT_COLUMNS = (
    "decision_ms", "book_asof_ms", "mark_asof_ms", "mark_price", *MARKET, "arrival_ms",
    "arrival_asof_ms", "bid_levels", "ask_levels", "funding_before_usdt_per_eth",
    "funding_after_usdt_per_eth",
)


@dataclass(frozen=True)
class ReplayConfig:
    interval_ms: int
    latency_ms: int
    horizon: int
    initial_equity: float
    fee_rate: float
    max_eth: float
    max_notional_fraction: float
    qty_step: float
    min_qty: float
    min_notional: float


@lru_cache(maxsize=3)
def load_tape(path):
    return pq.ParquetFile(path).read(columns=list(INPUT_COLUMNS))


class PerpetualReplay(gym.Env):
    """Flat initial account, fixed risk cap, terminal taker close, net log-equity reward."""

    def __init__(self, paths, config):
        self.paths = list(paths)
        self.config = config
        # Each pair describes a continuous range of eligible starts inside one UTC day.
        self.starts = []
        self.counts = []
        for path in self.paths:
            tape = pq.ParquetFile(path).read(columns=["decision_ms", "arrival_ms"])
            times = tape["decision_ms"].to_numpy()
            if (np.diff(times) <= 0).any() or (
                tape["arrival_ms"].to_numpy() - times != config.latency_ms
            ).any():
                raise ValueError(f"Invalid timing or mismatched latency in {path}")
            edges = np.r_[0, np.flatnonzero(np.diff(times) != config.interval_ms) + 1, len(times)]
            for left, right in zip(edges[:-1], edges[1:]):
                count = int(right - left - config.horizon)
                if count > 0:
                    self.starts.append((path, int(left)))
                    self.counts.append(count)
        self.cumulative = np.cumsum(self.counts, dtype=np.int64)
        if not len(self.cumulative):
            raise ValueError("No complete ETHUSDT episodes in the selected date range")
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (8,), dtype=np.float32)
        self.done = True

    @property
    def eligible_count(self):
        return int(self.cumulative[-1])

    def validation_starts(self, maximum):
        """Select evenly spaced, non-overlapping episodes within this split."""
        offsets = np.r_[0, self.cumulative[:-1]]
        step = self.config.horizon + 1
        block_counts = np.asarray([(count - 1) // step + 1 for count in self.counts])
        blocks = np.cumsum(block_counts)
        chosen = np.linspace(0, blocks[-1] - 1, min(maximum, blocks[-1]), dtype=np.int64)
        groups = blocks.searchsorted(chosen, side="right")
        previous = np.r_[0, blocks[:-1]]
        return (offsets[groups] + (chosen - previous[groups]) * step).tolist()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        selection = (options or {}).get("start")
        if selection is None:
            selection = self.np_random.integers(self.eligible_count)
        if not 0 <= selection < self.eligible_count:
            raise ValueError("Requested start is outside this split")
        group = int(self.cumulative.searchsorted(selection, side="right"))
        path, start = self.starts[group]
        offset = int(selection - (self.cumulative[group - 1] if group else 0))
        self.tape = load_tape(path).slice(start + offset, self.config.horizon + 1)
        self.i = 0
        self.position = 0.0
        self.equity = self.config.initial_equity
        self.done = False
        return self._observation(self._row()), {}

    def _row(self):
        return {name: self.tape[name][self.i].as_py() for name in INPUT_COLUMNS}

    def _observation(self, row):
        if (not row["book_asof_ms"] < row["decision_ms"]
                or not row["mark_asof_ms"] < row["decision_ms"]):
            raise ValueError("Observation uses a future price timestamp")
        mid = row["mid_price"]
        bid, ask, mark = row["bid_price"], row["ask_price"], row["mark_price"]
        if not 0 < bid < ask or not mid > 0 or not mark > 0:
            raise ValueError("Invalid ETHUSDT price")
        values = np.array([
            (ask - bid) / mid, (row["microprice"] - mid) / mid, row["imbalance_l1"],
            np.arcsinh(row["ofi_l1"]), (mid - mark) / mark, self.position / self.config.max_eth,
            math.log(self.equity / self.config.initial_equity),
            (self.config.horizon - self.i) / self.config.horizon,
        ], dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Invalid ETHUSDT observation")
        return values

    def step(self, action):
        if self.done:
            raise gym.error.ResetNeeded("Reset before stepping")
        action = np.asarray(action)
        if action.shape != (1,) or not -1 <= action[0] <= 1:
            raise ValueError("Expected one finite target position fraction in [-1, 1]")
        config = self.config
        current = self._row()
        self.i += 1
        nxt = self._row()
        if not current["decision_ms"] < current["arrival_ms"] < nxt["decision_ms"]:
            raise ValueError("Arrival is outside the decision interval")
        if not current["arrival_asof_ms"] < current["arrival_ms"]:
            raise ValueError("Execution book is not available before arrival")
        self.done = self.i == config.horizon
        before = self.equity
        mark = current["mark_price"]
        old_position = self.position
        cap = min(config.max_eth, config.max_notional_fraction * before / mark)
        lots = math.floor(abs(float(action[0])) * cap / config.qty_step)
        target = 0.0 if self.done else math.copysign(lots * config.qty_step, float(action[0]))
        difference = target - old_position
        quantity = abs(difference)
        fees = signed = change_pnl = 0.0
        if quantity >= config.min_qty and quantity * mark >= config.min_notional and quantity > 0:
            side = "buy" if difference > 0 else "sell"
            fill = sweep_levels((current["bid_levels"], current["ask_levels"]), side, quantity,
                                config.fee_rate)
            signed = math.copysign(fill.filled_eth, difference)
            fees = fill.fee_usdt
            if fill.filled_eth:
                change_pnl = signed * (nxt["mark_price"] - fill.vwap)
        self.position = old_position + signed
        if self.done and abs(self.position) > config.qty_step * 1e-8:
            raise RuntimeError("Insufficient executable size for terminal close; change the risk cap or tape")
        funding = (
            old_position * current["funding_before_usdt_per_eth"]
            + self.position * current["funding_after_usdt_per_eth"]
        )
        self.equity += old_position * (nxt["mark_price"] - mark) + change_pnl - fees - funding
        if not math.isfinite(self.equity) or self.equity <= 0:
            raise ArithmeticError("Equity failed; this replay has no liquidation model")
        reward = math.log(self.equity / before)
        info = {"equity": self.equity, "position_eth": self.position, "taker_fee_usdt": fees,
                "funding_usdt": funding, "filled_eth": signed}
        return self._observation(nxt), reward, self.done, False, info
