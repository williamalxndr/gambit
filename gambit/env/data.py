"""Validate a single contiguous replay segment and prepare causal observations."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .assets import ASSETS, Asset


@dataclass(frozen=True)
class MarketData:
    dates: pd.DatetimeIndex
    events: pd.DatetimeIndex
    available: pd.DatetimeIndex
    price: np.ndarray
    bid: np.ndarray | None
    ask: np.ndarray | None
    tradable: np.ndarray
    features: np.ndarray


def _timestamps(column):
    # Reject ambiguous timestamps before normalizing mixed offsets (e.g. London DST).
    times = [pd.Timestamp(value) for value in column]
    if any(pd.isna(t) or t.tzinfo is None for t in times):
        raise ValueError(f"{column.name} requires resolved, timezone-aware timestamps")
    return pd.to_datetime(times, utc=True)


def _prices(column):
    if column.dtype.kind in "bcMm":
        raise ValueError(f"{column.name} must contain numeric prices")
    values = column.to_numpy(dtype=np.float64, copy=True, na_value=np.nan)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError(f"{column.name} must contain positive finite prices")
    return values


def _features(prices, dates, m, scale):
    # Row j uses returns j-m+1 through j. Rows before m are never observable.
    returns = np.diff(np.log(prices))
    windows = np.lib.stride_tricks.sliding_window_view(returns, m)
    volatility = windows.std(axis=1, ddof=0)
    gaps = np.diff(dates.to_numpy(dtype="datetime64[D]")).astype(np.float64)
    features = np.full((len(prices), 3), np.nan, dtype=np.float32)
    features[1:, 0] = returns / (scale + np.abs(returns))
    features[m:, 1] = volatility / (scale + volatility)
    features[1:, 2] = gaps / (1 + gaps)
    return features


def load_data(data, asset: Asset, volatility_window, feature_scale, holidays=(), timeframe="1d"):
    """Snapshot a DataFrame or local CSV. No sorting, backfilling or resampling."""
    frame = data if isinstance(data, pd.DataFrame) else pd.read_csv(Path(data))
    required = {"session_date", "event_time", "available_at", "price"}
    if not frame.columns.is_unique or not required.issubset(frame):
        raise ValueError(f"Expected unique columns including {sorted(required)}")
    if len(frame) <= volatility_window:
        raise ValueError("Insufficient price history for volatility_window")

    dates = pd.DatetimeIndex(frame["session_date"], copy=True)
    if dates.hasnans or dates.tz is not None or not dates.equals(dates.normalize()):
        raise ValueError("session_date must contain local calendar dates")
    if timeframe == "1d":
        if not dates.is_monotonic_increasing or not dates.is_unique:
            raise ValueError("Session dates must be strictly increasing")
        closures = pd.DatetimeIndex(holidays)
        if closures.hasnans or closures.tz is not None or not closures.equals(closures.normalize()):
            raise ValueError("holidays must contain local calendar dates")
        if asset.daily and len(closures):
            raise ValueError("UTC daily sessions cannot omit holidays")
        expected = pd.date_range(dates[0], dates[-1], freq="D" if asset.daily else "B")
        if not dates.equals(expected.difference(closures)):
            raise ValueError(f"Missing or unexpected {asset.calendar} session. Check holidays or split the data.")
    elif timeframe != "1h":
        raise ValueError("timeframe must be '1d' or '1h'")

    events = _timestamps(frame["event_time"])
    available = _timestamps(frame["available_at"])
    local = events.tz_convert(asset.timezone).tz_localize(None)
    matches = local.normalize() == dates
    if timeframe == "1h":
        if len(holidays) or (events != events.floor("h")).any():
            raise ValueError("Hourly rows require UTC hour-end events and use the observed bar calendar")
        local_open = (events - pd.Timedelta(hours=1)).tz_convert(asset.timezone).tz_localize(None)
        matches = local_open.normalize() == dates
        # Missing hours and closures stay gaps. Match the next available real bar.
    elif asset.daily:  # A UTC close can be stamped at the exclusive end of the day.
        close = dates + pd.Timedelta(days=1)
        matches |= local == close
        if (available < close.tz_localize("UTC")).any():
            raise ValueError("A BTC daily reference cannot be available before the UTC day closes")
    if not matches.all():
        raise ValueError("event_time is inconsistent with the local session_date")
    if not events.is_monotonic_increasing or not events.is_unique:
        raise ValueError("Events must be strictly increasing")
    if (available < events).any() or (available[:-1] >= events[1:]).any():
        raise ValueError("Require event_time <= available_at < next event_time")

    price = _prices(frame["price"])
    if ("bid" in frame) != ("ask" in frame):
        raise ValueError("Supply both bid and ask or neither")
    bid = ask = None
    if "bid" in frame:
        bid, ask = _prices(frame["bid"]), _prices(frame["ask"])
        midpoint = bid + (ask - bid) / 2
        if (bid > price).any() or (price > ask).any() or not np.allclose(
            price, midpoint, rtol=1e-12, atol=0
        ):
            raise ValueError("Require bid <= price <= ask and price equal to the midpoint")

    tradable = np.ones(len(frame), dtype=bool)
    if "tradable" in frame:
        if not frame["tradable"].isin([True, False]).all():
            raise ValueError("tradable must contain booleans or 0/1")
        tradable = frame["tradable"].to_numpy(dtype=bool, copy=True)

    features = _features(price, dates, volatility_window, feature_scale)
    for values in (price, bid, ask, tradable, features):
        if values is not None:
            values.setflags(write=False)
    return MarketData(dates, events, available, price, bid, ask, tradable, features)


def eligible_starts(available, split, split_dates, warmup, horizon):
    """Partition by UTC release time, with inclusive left and exclusive right edges."""
    if split not in ("train", "val", "test"):
        raise ValueError("split must be 'train', 'val' or 'test'")
    if len(available) < warmup + horizon + 2:
        raise ValueError("Insufficient history for warm-up and a complete episode")
    if split_dates is None:
        first = available[warmup]
        span = available[-1] - first
        boundaries = [first + fraction * span for fraction in (0.70, 0.85)]
    else:
        boundaries = pd.to_datetime(list(split_dates), utc=True)
        if len(boundaries) != 2 or not boundaries[0] < boundaries[1]:
            raise ValueError("split_dates must be two increasing UTC boundaries")
    val, test = map(int, available.searchsorted(boundaries))
    left, right = {"train": (0, val), "val": (val, test), "test": (test, len(available))}[split]
    starts = range(max(left, warmup), right - horizon - 1)
    if not starts:
        raise ValueError(f"No complete episode in {split} after warm-up and the final passive mark")
    return starts


def synthetic_data(asset="BTCUSD", periods=1000, seed=0):
    """Original synthetic data for examples and tests, with no holiday or venue calibration."""
    config = ASSETS[asset]
    dates = pd.date_range("2020-01-01", periods=periods, freq="D" if config.daily else "B")
    offset = pd.Timedelta(days=1) if config.daily else pd.Timedelta(hours=15)
    events = (dates + offset).tz_localize(config.timezone)
    rng = np.random.default_rng(seed)
    price = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, periods)))
    return pd.DataFrame({
        "session_date": dates,
        "event_time": events,
        "available_at": events + pd.Timedelta(minutes=1),
        "price": price,
    })
