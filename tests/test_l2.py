from collections import Counter

import pytest

pytest.importorskip("orjson")
pytest.importorskip("sortedcontainers")

from gambit.l2 import OrderBook, Update, sampled_books, taker_sweep


def update(at, uid, *, snapshot=False, bids=(), asks=()):
    return Update(at, None, at, uid, uid * 10, snapshot, list(bids), list(asks))


def test_depth_delta_delete_gap_and_snapshot_recovery():
    book = OrderBook(2)
    assert not book.apply(update(1, 50, snapshot=True, bids=[(99, 2), (98, 3)],
                                 asks=[(101, 1), (102, 5)]))
    book.apply(update(2, 51, bids=[(99, 0), (100, 7), (97, 1)]))
    assert book.levels()[0] == [(100, 7), (98, 3)]
    assert book.apply(update(3, 53, asks=[(101, 7)])) == "sequence_gap"
    assert book.best() is None
    assert book.apply(update(4, 54, asks=[(101, 3)])) == "awaiting_snapshot"
    book.apply(update(5, 80, snapshot=True, bids=[(100, 2)], asks=[(101, 8)]))
    assert book.best() == (100, 2, 101, 8)
    assert book.apply(update(6, 81, bids=[(102, 3)])) == "empty_or_crossed"
    assert book.levels() is None


def test_causal_cutoff_stale_book_and_ofi():
    msgs = [
        update(50, 1, snapshot=True, bids=[(99, 2)], asks=[(101, 4)]),
        update(200, 2, bids=[(99, 6)]),
        update(250, 3, asks=[(101, 3)]),
        update(600, 4, snapshot=True, bids=[(100, 9)], asks=[(102, 1)]),
    ]
    counts = Counter()
    rows = list(sampled_books(msgs, 2, 0, 600, 100, 180, counts))
    assert rows[0]["bid_qty"] == 2 and rows[0]["ofi_l1"] is None
    assert rows[1]["bid_qty"] == 2 and rows[1]["ofi_l1"] == 0
    assert rows[2]["bid_qty"] == 6 and rows[2]["ofi_l1"] == 5
    assert rows[2]["microprice"] == pytest.approx((101 * 6 + 99 * 3) / 9)
    assert not rows[4]["book_valid"] and rows[4]["book_row_id"] is None
    assert not rows[5]["book_valid"] and "mid_price" not in rows[5]
    assert counts["post_window_messages"] == 1
    assert counts["messages"] == 4


def test_taker_sweep_visible_liquidity_and_explicit_quote_fee():
    book = OrderBook(3)
    book.apply(update(1, 1, snapshot=True, bids=[(99, 3), (98, 4)],
                      asks=[(101, 2), (102, 1), (104, 4)]))
    buy = taker_sweep(book, "buy", 5, 0.001, limit_price=102)
    assert (buy.filled_eth, buy.unfilled_eth, buy.notional_usdt) == (3, 2, 304)
    assert buy.fee_usdt == pytest.approx(0.304)
    assert buy.vwap == pytest.approx(304 / 3)
    sell = taker_sweep(book, "sell", 5, 0, limit_price=99)
    assert (sell.filled_eth, sell.unfilled_eth, sell.notional_usdt) == (3, 2, 297)
    rejected = taker_sweep(book, "buy", 1, 0, limit_price=100)
    assert rejected.filled_eth == 0 and rejected.vwap is None
    with pytest.raises(ValueError, match="valid book"):
        taker_sweep(OrderBook(3), "buy", 1, 0)


def test_archive_schema_preserves_both_clocks_and_rejects_wrong_symbol(tmp_path):
    import json
    from zipfile import ZipFile

    from gambit.l2 import read_updates

    path = tmp_path / "2026-12-25_ETHUSDT_ob200.data.zip"
    msg = {"topic": "orderbook.200.ETHUSDT", "type": "snapshot", "ts": 100, "cts": 102,
           "data": {"s": "ETHUSDT", "b": [["99", "2"]], "a": [["101", "2"]], "u": 5, "seq": 50}}
    with ZipFile(path, "w") as archive:
        archive.writestr(path.name.removesuffix(".zip"), json.dumps(msg) + "\n")
    replay, = read_updates(path)
    assert (replay.published_ms, replay.engine_ms, replay.available_ms) == (100, 102, 102)
    msg["data"]["s"] = "BTCUSDT"
    with ZipFile(path, "w") as archive:
        archive.writestr(path.name.removesuffix(".zip"), json.dumps(msg) + "\n")
    with pytest.raises(ValueError, match="wrong instrument"):
        list(read_updates(path))


def test_perpetual_ledger_funding_fill_fee_and_terminal_close(tmp_path):
    import math

    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    from gambit.ethusdt import PerpetualReplay, ReplayConfig

    path = tmp_path / "tape.parquet"
    rows = []
    for i, price in enumerate((100, 102, 104, 104, 105, 106, 106, 107)):
        t = 1000 * (i + 1)
        rows.append({
            "decision_ms": t, "book_asof_ms": t - 1, "mark_asof_ms": t - 1, "mark_price": price,
            "bid_price": price - 1, "ask_price": price + 1, "mid_price": price,
            "microprice": price, "imbalance_l1": 0.0, "ofi_l1": 0.0,
            "arrival_ms": t + 25, "arrival_asof_ms": t + 24,
            "bid_levels": [[price - 1 if i != 1 else 103, 2.0]],
            "ask_levels": [[price + 1 if i != 1 else 104, 2.0]],
            "funding_before_usdt_per_eth": 0.03, "funding_after_usdt_per_eth": 0.02,
        })
    pq.write_table(pa.Table.from_pylist(rows), path)
    env = PerpetualReplay([path], ReplayConfig(1000, 25, 2, 1000, .001, 1, 1, .1, .1, 0))
    assert env.validation_starts(10) == [0, 3]
    env.reset(options={"start": 0})
    observation, r1, terminated, _, info = env.step([1])
    assert not terminated and info["position_eth"] == 1
    assert info["equity"] == pytest.approx(1000.879)
    assert info["funding_usdt"] == pytest.approx(0.02)
    assert observation[5] == 1
    _, r2, terminated, truncated, info = env.step([1])
    assert terminated and not truncated and info["position_eth"] == 0
    assert info["equity"] == pytest.approx(1001.746)
    assert r1 + r2 == pytest.approx(math.log(info["equity"] / 1000))


def test_training_tape_builder_separates_funding_before_and_after_arrival(tmp_path):
    from argparse import Namespace
    from datetime import date, timedelta
    import json
    from pathlib import Path
    import runpy
    from zipfile import ZipFile

    pytest.importorskip("pyarrow")
    import pandas as pd
    from pyarrow.parquet import ParquetFile

    cli = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/build_ethusdt_tape.py"))
    day = date(2024, 1, 1)
    lo = cli["to_ms"](day)
    hour = 3_600_000
    source = tmp_path / f"{day}_ETHUSDT_ob200.data.zip"
    row = {"topic": "orderbook.200.ETHUSDT", "type": "snapshot", "ts": lo - 100,
           "data": {"s": "ETHUSDT", "b": [["99", "2"]], "a": [["101", "2"]], "u": 1, "seq": 1}}
    with ZipFile(source, "w") as z:
        z.writestr(source.name.removesuffix(".zip"), json.dumps(row) + "\n")
    mark = tmp_path / "mark.parquet"
    pd.DataFrame({"available_ms": [lo - 100], "mark_price": [100]}).to_parquet(mark)
    funding = tmp_path / "funding.csv"
    pd.DataFrame({
        "settled_ms": [lo - hour, lo + 6 * hour + 500, lo + 7 * hour, lo + 25 * hour],
        "funding_rate": [.001, .001, .002, .001],
        "settlement_mark_price": [100, 100, 102, 100],
    }).to_csv(funding, index=False)
    cli["build"](Namespace(
        archive=source, mark=mark, funding=funding, funding_from=day,
        funding_until=day + timedelta(days=1), funding_max_gap_ms=86_400_000,
        interval_ms=6 * hour, latency_ms=1000, max_book_age_ms=86_400_000,
        max_mark_age_ms=86_400_000, output=tmp_path / "output",
    ))
    tape = ParquetFile(tmp_path / "output" / f"date={day}" / "tape.parquet").read()
    assert tape.num_rows == 3
    first = tape.slice(0, 1).to_pylist()[0]
    assert first["decision_ms"] == lo + 6 * hour
    assert first["arrival_ms"] == first["decision_ms"] + 1000
    assert first["funding_before_usdt_per_eth"] == pytest.approx(.1)
    assert first["funding_after_usdt_per_eth"] == pytest.approx(.204)
