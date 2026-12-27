"""Causal ETHUSDT minute-summary observations, separate from the execution ledger."""

import numpy as np
import pandas as pd

MINUTE_MS = 60_000
VOLATILITY_WINDOW = 10
MINUTE_INPUTS = (
    "spread", "mid_price", "microprice", "imbalance_l1", "imbalance_l5", "imbalance_l10",
    "bid_qty_l10", "ask_qty_l10", "volume_delta", "big_trade_activity", "big_trade_delta",
)
MINUTE_FEATURES = (
    "relative_spread", "microprice_offset", "imbalance_l1", "imbalance_l5", "imbalance_l10",
    "log_bid_qty_l10", "log_ask_qty_l10", "signed_volume_log", "log_big_trade_activity", "signed_big_trade_log",
    "mid_log_return_1m", "realized_volatility_10m", "absorption_proxy",
)
MINUTE_CONTRACT_KEY = b"minute_summary_contract"


def epoch_ms(values, unit):
    """Require an exact integer timestamp, with an explicit timezone for ISO inputs."""
    if unit == "iso":
        if not values.astype("string").str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$").fillna(False).all():
            raise ValueError("ISO summary timestamps require an explicit UTC offset or Z")
        parsed = pd.to_datetime(values, format="ISO8601", utc=True)
        ms = parsed.astype("datetime64[ms, UTC]")
        if not (parsed == ms).all():
            raise ValueError("Summary timestamps must have millisecond precision or coarser")
        return ms.astype("int64")
    numbers = pd.to_numeric(values, errors="raise")
    if not np.isfinite(numbers).all() or (numbers % 1 != 0).any():
        raise ValueError("Summary timestamps must be finite whole epoch values")
    # Bound numeric input before any cast or multiplication.
    max_epoch = 253_402_300_799 if unit == "s" else 253_402_300_799_999
    if ((numbers < 0) | (numbers > max_epoch)).any():
        raise ValueError("Summary timestamp is outside the supported epoch range")
    return numbers.astype("int64") * (1000 if unit == "s" else 1)


def minute_features(summary):
    """Transform available, complete bars; restarting trailing features after every gap."""
    if summary.empty:
        return pd.DataFrame(columns=["decision_ms", "summary_available_ms", *MINUTE_FEATURES])
    values = summary.loc[:, list(MINUTE_INPUTS)].apply(pd.to_numeric, errors="raise")
    if (not np.isfinite(values.to_numpy(dtype=float)).all()
            or (values[["spread", "mid_price", "microprice", "bid_qty_l10", "ask_qty_l10"]] <= 0).any().any()
            or (values[["imbalance_l1", "imbalance_l5", "imbalance_l10"]].abs() > 1).any().any()
            or (values["big_trade_activity"] < 0).any()):
        raise ValueError("Invalid minute-summary market values in complete bars")
    groups = summary.decision_ms.diff().ne(MINUTE_MS).cumsum()
    mid_returns = np.log(values.mid_price).groupby(groups).diff()
    volatility = mid_returns.pow(2).groupby(groups).transform(
        lambda window: window.rolling(VOLATILITY_WINDOW, min_periods=VOLATILITY_WINDOW).sum()
    ).pow(.5)
    signed_flow = np.sign(values.volume_delta) * np.log1p(values.volume_delta.abs())
    features = pd.DataFrame({
        "decision_ms": summary.decision_ms, "summary_available_ms": summary.summary_available_ms,
        "relative_spread": values.spread / values.mid_price,
        "microprice_offset": values.microprice / values.mid_price - 1,
        "imbalance_l1": values.imbalance_l1, "imbalance_l5": values.imbalance_l5,
        "imbalance_l10": values.imbalance_l10, "log_bid_qty_l10": np.log1p(values.bid_qty_l10),
        "log_ask_qty_l10": np.log1p(values.ask_qty_l10), "signed_volume_log": signed_flow,
        "log_big_trade_activity": np.log1p(values.big_trade_activity), "mid_log_return_1m": mid_returns,
        "signed_big_trade_log": np.sign(values.big_trade_delta) * np.log1p(values.big_trade_delta.abs()),
        "realized_volatility_10m": volatility,
        "absorption_proxy": signed_flow / (1 + 10_000 * mid_returns.abs()),
    })
    ready = features.loc[volatility.notna()]
    if not np.isfinite(ready.loc[:, list(MINUTE_FEATURES)].to_numpy(dtype=np.float32)).all():
        raise ValueError("Nonfinite derived minute-summary state")
    return ready
