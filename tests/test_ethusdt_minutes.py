from argparse import Namespace
from datetime import date

import pandas as pd
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("orjson")
pytest.importorskip("sortedcontainers")

from scripts.adapt_ethusdt_minutes import load_summary


def test_native_minute_bar_availability_and_gap_warmup(tmp_path):
    start = (date(2024, 9, 2) - date(1970, 1, 1)).days * 86_400_000
    rows = []
    for minute in range(1, 29):
        end = start + 60_000 * minute
        row = {"ts_ms": end, "available_ms": end + (1 if minute == 13 else 0), "book_samples": 60,
               "bid": 2505.37, "ask": 2505.38, "volume_delta_usd": -647071,
               "big_trades": 5, "big_trade_delta_usd": -364324}
        for level in range(1, 11):
            row.update({f"bid_price_{level}": 2505.37 - .01 * (level - 1), f"bid_size_{level}": 2,
                        f"ask_price_{level}": 2505.38 + .01 * (level - 1), f"ask_size_{level}": 1})
        rows.append(row)
    summary = tmp_path / "minute.csv"
    pd.DataFrame(rows).to_csv(summary, index=False)
    args = Namespace(summary=summary, native=True, columns=None, timestamp_unit="ms", timestamp_label="end",
                     summary_lag_minutes=0, assume_available_at_close=False, assume_complete_bars=False,
                     volume_delta_unit="usdt", big_trade_unit="count", big_trade_definition="100000 USDT")
    state, counts, _ = load_summary(args, start)
    assert counts["late_rows"] == 1
    assert ((state.decision_ms - start) // 60_000).tolist() == [11, 12, 24, 25, 26, 27, 28]
    first = state.iloc[0]
    assert first.imbalance_l10 == pytest.approx(1 / 3)
    assert first.signed_big_trade_log < 0 and first.realized_volatility_10m == 0
    args.summary_lag_minutes = 1
    delayed, counts, _ = load_summary(args, start)
    assert counts["late_rows"] == 0
    assert (delayed.decision_ms - delayed.summary_window_end_ms).eq(60_000).all()
