"""Bounded taker-only ETHUSDT replay for offline policy research."""

import math
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path

import gymnasium as gym
import numpy as np
import pyarrow.parquet as pq

from .ethusdt_minutes import MINUTE_CONTRACT_KEY, MINUTE_FEATURES, MINUTE_MS
from .l2 import DAY_MS, DECISION_DEPTH, sweep_levels

MARKET = ("bid_price", "ask_price", "mid_price", "microprice", "imbalance_l1", "ofi_l1")
LEDGER_COLUMNS = ("decision_ms", "mark_asof_ms", "mark_price")
OBSERVATION_COLUMNS = (*LEDGER_COLUMNS, "book_asof_ms", *MARKET)
MINUTE_COLUMNS = (*LEDGER_COLUMNS, "summary_window_end_ms", "summary_available_ms", *MINUTE_FEATURES)
BOOK_FEATURE_NAMES = ("relative_spread", "microprice_offset", "imbalance_l1", "ofi_l1", "mark_basis")
ACCOUNT_FEATURE_NAMES = ("position_fraction", "log_equity_ratio", "remaining_fraction")
EXECUTION_COLUMNS = (
    "arrival_ms", "arrival_asof_ms", "bid_levels", "ask_levels", "funding_before_usdt_per_eth",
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
    lookback: int = 1
    use_depth: bool = False
    use_minute_summary: bool = False
    minute_features: tuple[str, ...] = ()


@lru_cache(maxsize=3)
def load_tape(path, use_depth, use_minute_summary=False):
    return pq.ParquetFile(path).read(columns=[*observation_columns(use_depth, use_minute_summary), *EXECUTION_COLUMNS])


def observation_columns(use_depth, use_minute_summary):
    if use_minute_summary:
        return MINUTE_COLUMNS
    return (*OBSERVATION_COLUMNS, *(DECISION_DEPTH if use_depth else ()))


class PerpetualReplay(gym.Env):
    """Flat initial account, fixed risk cap, terminal taker close, net log-equity reward."""

    def __init__(self, paths, config):
        self.paths = [Path(path) for path in paths]
        self.config = config
        if config.lookback < 1 or not 0 < config.latency_ms < config.interval_ms:
            raise ValueError("Lookback and decision/arrival clocks must be valid")
        self.minute_contract = None
        if config.use_minute_summary:
            if config.interval_ms != MINUTE_MS or config.use_depth:
                raise ValueError("Minute summaries require a 60,000 ms interval and their own observation profile")
            self.feature_names = tuple(config.minute_features) or MINUTE_FEATURES
            if not set(self.feature_names).issubset(MINUTE_FEATURES) or len(set(self.feature_names)) != len(self.feature_names):
                raise ValueError("Invalid or duplicate selected minute features")
        else:
            if config.minute_features:
                raise ValueError("Only the minute-summary profile supports minute feature selection")
            depth_names = ("imbalance_l5", "imbalance_l10", "log_bid_qty_l10", "log_ask_qty_l10")
            self.feature_names = (*BOOK_FEATURE_NAMES, *(depth_names if config.use_depth else ()))
        required = {*observation_columns(config.use_depth, config.use_minute_summary), *EXECUTION_COLUMNS}
        # Each pair describes a continuous range of eligible starts inside one UTC day.
        self.starts = []
        self.counts = []
        for path in self.paths:
            source = pq.ParquetFile(path)
            missing = required.difference(source.schema_arrow.names)
            if config.use_depth and set(DECISION_DEPTH).intersection(missing):
                raise ValueError(f"{path} lacks decision-time L2 features. Rebuild it or choose --book-features l1.")
            if missing:
                raise ValueError(f"{path} lacks replay columns: {', '.join(sorted(missing))}")
            metadata = source.schema_arrow.metadata or {}
            interval = metadata.get(b"decision_ms")
            if interval is not None and int(interval) != config.interval_ms:
                raise ValueError(f"Mismatched decision interval in {path}")
            clocks = ["decision_ms", "arrival_ms"]
            if config.use_minute_summary:
                contract = metadata.get(MINUTE_CONTRACT_KEY)
                if not contract or metadata.get(b"instrument") != b"Bybit linear ETHUSDT":
                    raise ValueError(f"{path} lacks an ETHUSDT minute-summary contract; use adapt_ethusdt_minutes.py")
                if self.minute_contract not in (None, contract):
                    raise ValueError("Minute-summary data definitions differ across selected partitions")
                self.minute_contract = contract
                clocks = [*MINUTE_COLUMNS, *EXECUTION_COLUMNS[:2]]
            tape = source.read(columns=clocks)
            times = tape["decision_ms"].to_numpy()
            if not np.isfinite(times).all() or (np.diff(times) <= 0).any() or (
                tape["arrival_ms"].to_numpy() - times != config.latency_ms
            ).any():
                raise ValueError(f"Invalid timing or mismatched latency in {path}")
            if config.use_minute_summary:
                if not all(np.isfinite(tape[name].to_numpy()).all() for name in clocks):
                    raise ValueError(f"Nonfinite minute state or execution clock in {path}")
                if ((tape["summary_window_end_ms"].to_numpy() > tape["summary_available_ms"].to_numpy()).any()
                        or (tape["summary_available_ms"].to_numpy() > times).any()
                        or (tape["mark_asof_ms"].to_numpy() >= times).any()
                        or (tape["arrival_asof_ms"].to_numpy() >= tape["arrival_ms"].to_numpy()).any()
                        or (tape["mark_price"].to_numpy() <= 0).any()):
                    raise ValueError(f"Invalid minute readiness, mark, or execution clock in {path}")
            partition = path.parent.name
            if partition.startswith("date="):
                day = date.fromisoformat(partition.removeprefix("date="))
                day_start = (day - date(1970, 1, 1)).days * DAY_MS
                if ((times < day_start) | (times >= day_start + DAY_MS)).any():
                    raise ValueError(f"Decision time outside its UTC partition: {path}")
            edges = np.r_[0, np.flatnonzero(np.diff(times) != config.interval_ms) + 1, len(times)]
            for left, right in zip(edges[:-1], edges[1:]):
                count = int(right - left - config.horizon - config.lookback + 1)
                if count > 0:
                    self.starts.append((path, int(left)))
                    self.counts.append(count)
        self.cumulative = np.cumsum(self.counts, dtype=np.int64)
        if not len(self.cumulative):
            raise ValueError("No complete ETHUSDT episodes in the selected date range")
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, (len(self.feature_names) * config.lookback + len(ACCOUNT_FEATURE_NAMES),), dtype=np.float32
        )
        self.done = True

    @property
    def eligible_count(self):
        return int(self.cumulative[-1])

    def validation_starts(self, maximum=None):
        """Select chronological episodes with disjoint replay and warm-up windows."""
        offsets = np.r_[0, self.cumulative[:-1]]
        step = self.config.horizon + self.config.lookback
        block_counts = np.asarray([(count - 1) // step + 1 for count in self.counts])
        blocks = np.cumsum(block_counts)
        n = blocks[-1] if maximum is None else min(maximum, blocks[-1])
        chosen = np.linspace(0, blocks[-1] - 1, n, dtype=np.int64)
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
        self.tape = load_tape(path, self.config.use_depth, self.config.use_minute_summary).slice(
            start + offset, self.config.horizon + self.config.lookback
        )
        self.times = self.tape["decision_ms"].to_numpy()
        self.marks = self.tape["mark_price"].to_numpy()
        self.market = self._market_features()
        self.i = 0
        self.position = 0.0
        self.equity = self.config.initial_equity
        self.done = False
        return self._observation(), {"decision_ms": int(self.times[self._index])}

    @property
    def _index(self):
        return self.i + self.config.lookback - 1

    @property
    def imbalance(self):
        """Latest L1 imbalance, exposed to the deterministic comparison policy."""
        return float(self.tape["imbalance_l1"][self._index].as_py())

    def _market_features(self):
        if self.config.use_minute_summary:
            return np.column_stack([self.tape[name].to_numpy() for name in self.feature_names]).astype(np.float32)
        fields = (*OBSERVATION_COLUMNS, *(DECISION_DEPTH if self.config.use_depth else ()))
        values = {name: self.tape[name].to_numpy() for name in fields}
        if not all(np.isfinite(column).all() for column in values.values()):
            raise ValueError("Nonfinite ETHUSDT observation inputs")
        if ((values["book_asof_ms"] >= self.times).any() or
                (values["mark_asof_ms"] >= self.times).any()):
            raise ValueError("Observation uses a future price timestamp")
        mid, bid, ask = (values[name] for name in ("mid_price", "bid_price", "ask_price"))
        if ((bid <= 0) | (ask <= bid) | (mid <= 0) | (self.marks <= 0)).any():
            raise ValueError("Invalid ETHUSDT price")
        columns = [
            (ask - bid) / mid, (values["microprice"] - mid) / mid, values["imbalance_l1"],
            np.arcsinh(values["ofi_l1"]), (mid - self.marks) / self.marks,
        ]
        if self.config.use_depth:
            bid_size, ask_size = values["bid_qty_l10"], values["ask_qty_l10"]
            if ((bid_size <= 0) | (ask_size <= 0)).any():
                raise ValueError("Invalid ETHUSDT decision depth")
            columns.extend([
                values["imbalance_l5"], values["imbalance_l10"], np.log1p(bid_size), np.log1p(ask_size)
            ])
        market = np.column_stack(columns).astype(np.float32)
        if not np.isfinite(market).all():
            raise ValueError("Invalid ETHUSDT market feature")
        return market

    def _observation(self):
        history = self.market[self.i:self._index + 1].ravel()
        account = np.array([
            self.position / self.config.max_eth,
            math.log(self.equity / self.config.initial_equity),
            (self.config.horizon - self.i) / self.config.horizon,
        ], dtype=np.float32)
        return np.concatenate((history, account))

    def step(self, action):
        if self.done:
            raise gym.error.ResetNeeded("Reset before stepping")
        action = np.asarray(action)
        if action.shape != (1,) or not -1 <= action[0] <= 1:
            raise ValueError("Expected one finite target position fraction in [-1, 1]")
        config = self.config
        idx = self._index
        current = {name: self.tape[name][idx].as_py() for name in EXECUTION_COLUMNS}
        if not self.times[idx] < current["arrival_ms"] < self.times[idx + 1]:
            raise ValueError("Arrival is outside the decision interval")
        if not current["arrival_asof_ms"] < current["arrival_ms"]:
            raise ValueError("Execution book is not available before arrival")
        self.i += 1
        self.done = self.i == config.horizon
        before = self.equity
        mark, next_mark = self.marks[idx:idx + 2]
        old_position = self.position
        cap = min(config.max_eth, config.max_notional_fraction * before / mark)
        lots = math.floor(abs(float(action[0])) * cap / config.qty_step)
        target = 0.0 if self.done else math.copysign(lots * config.qty_step, float(action[0]))
        difference = target - old_position
        quantity = abs(difference)
        fees = signed = change_pnl = notional = 0.0
        if quantity >= config.min_qty and quantity * mark >= config.min_notional and quantity > 0:
            side = "buy" if difference > 0 else "sell"
            fill = sweep_levels((current["bid_levels"], current["ask_levels"]), side, quantity,
                                config.fee_rate)
            signed = math.copysign(fill.filled_eth, difference)
            fees = fill.fee_usdt
            notional = fill.notional_usdt
            if fill.filled_eth:
                change_pnl = signed * (next_mark - fill.vwap)
        self.position = old_position + signed
        if self.done and abs(self.position) > config.qty_step * 1e-8:
            raise RuntimeError("Insufficient executable size for terminal close; change the risk cap or tape")
        funding = (
            old_position * current["funding_before_usdt_per_eth"]
            + self.position * current["funding_after_usdt_per_eth"]
        )
        self.equity += old_position * (next_mark - mark) + change_pnl - fees - funding
        if not math.isfinite(self.equity) or self.equity <= 0:
            raise ArithmeticError("Equity failed; this replay has no liquidation model")
        reward = math.log(self.equity / before)
        info = {"equity": self.equity, "position_eth": self.position, "taker_fee_usdt": fees,
                "funding_usdt": funding, "filled_eth": signed, "notional_usdt": notional,
                "decision_ms": int(self.times[self._index])}
        return self._observation(), reward, self.done, False, info
