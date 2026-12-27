"""Build one UTC day of training tape from an authorized Bybit book, mark and funding history."""

import argparse
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from gambit.l2 import DAY_MS, DECISION_DEPTH, archive_key, read_updates, sampled_books

FEATURES = ("bid_price", "ask_price", "mid_price", "microprice", "imbalance_l1", "ofi_l1", *DECISION_DEPTH)
LEVELS = pa.list_(pa.list_(pa.float64(), 2))
SCHEMA = pa.schema([
    ("decision_ms", pa.int64()), ("book_asof_ms", pa.int64()), ("mark_asof_ms", pa.int64()),
    ("mark_price", pa.float64()),
    *((key, pa.float64()) for key in FEATURES),
    ("arrival_ms", pa.int64()), ("arrival_asof_ms", pa.int64()),
    ("bid_levels", LEVELS), ("ask_levels", LEVELS),
    ("funding_before_usdt_per_eth", pa.float64()), ("funding_after_usdt_per_eth", pa.float64()),
])
# Explicit venue input files are required; the builder has no networking code.


def to_ms(day):
    return (day - date(1970, 1, 1)).days * DAY_MS


def build(args):
    day, depth = archive_key(args.archive)
    lo, hi = to_ms(day), to_ms(day + timedelta(days=1))
    if not to_ms(args.funding_from) <= lo < hi <= to_ms(args.funding_until):
        raise ValueError("The funding coverage declaration must include the whole UTC day")
    mark = pd.read_parquet(args.mark, columns=["available_ms", "mark_price"])
    funding = pd.read_csv(args.funding, usecols=["settled_ms", "funding_rate", "settlement_mark_price"])
    mt = mark.available_ms.to_numpy(dtype=np.int64)
    mp = mark.mark_price.to_numpy(dtype=np.float64)
    ft = funding.settled_ms.to_numpy(dtype=np.int64)
    fr = funding.funding_rate.to_numpy(dtype=np.float64)
    fm = funding.settlement_mark_price.to_numpy(dtype=np.float64)
    if (not len(mt) or not len(ft) or (np.diff(mt) <= 0).any() or (np.diff(ft) <= 0).any()
            or not np.isfinite(mp).all() or not np.isfinite(fr).all() or not np.isfinite(fm).all()
            or (mp <= 0).any() or (fm <= 0).any()):
        raise ValueError("Invalid mark or funding history")
    # Require settlements with enough surrounding history to detect a missing payment.
    first, last = np.searchsorted(ft, [lo, hi])
    if first == 0 or last >= len(ft) or (
        np.diff(ft[first - 1 : last + 1]) > args.funding_max_gap_ms
    ).any():
        raise ValueError("Funding coverage is incomplete at or around this day")

    cuts = np.arange(lo + args.interval_ms, hi + 1, args.interval_ms, dtype=np.int64)
    marks = mt.searchsorted(cuts, side="left") - 1
    arrivals = cuts + args.latency_ms
    fund_sums = np.concatenate(([0.0], np.cumsum(fr * fm)))
    funding_cuts = ft.searchsorted(cuts, side="right")
    funding_arrivals = ft.searchsorted(arrivals, side="right")
    obs = sampled_books(read_updates(args.archive), depth, lo, hi,
                        args.interval_ms, args.max_book_age_ms, Counter(), depth_features=True)
    exec_books = sampled_books(read_updates(args.archive), depth, lo + args.latency_ms,
                               hi + args.latency_ms, args.interval_ms, args.max_book_age_ms,
                               Counter(), levels=True)
    folder = args.output / f"date={day}"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "tape.parquet"
    temp = folder / ".tape.parquet.tmp"
    rows, count = [], 0
    schema = SCHEMA.with_metadata({
        b"instrument": b"Bybit linear ETHUSDT", b"utc_date": str(day).encode(),
        b"format_version": b"2", b"archive_depth": str(depth).encode(),
        b"decision_ms": str(args.interval_ms).encode(), b"latency_ms": str(args.latency_ms).encode(),
        b"book_zip": args.archive.name.encode(), b"mark_file": args.mark.name.encode(),
        b"funding_file": args.funding.name.encode(),
    })
    try:
        with pq.ParquetWriter(temp, schema, compression="zstd") as writer:
            for i, (current, execution) in enumerate(zip(obs, exec_books, strict=True)):
                j = marks[i]
                if (not current["window_complete"] or not execution["book_valid"] or j < 0
                        or cuts[i] - mt[j] > args.max_mark_age_ms or i == len(cuts) - 1):
                    continue
                rows.append({
                    "decision_ms": int(cuts[i]), "book_asof_ms": int(cuts[i] - current["book_age_ms"]),
                    "mark_asof_ms": int(mt[j]), "mark_price": float(mp[j]),
                    **{key: current[key] for key in FEATURES},
                    "arrival_ms": int(arrivals[i]),
                    "arrival_asof_ms": int(arrivals[i] - execution["book_age_ms"]),
                    "bid_levels": execution["bid_levels"], "ask_levels": execution["ask_levels"],
                    "funding_before_usdt_per_eth": float(fund_sums[funding_arrivals[i]] - fund_sums[funding_cuts[i]]),
                    "funding_after_usdt_per_eth": float(fund_sums[funding_cuts[i + 1]] - fund_sums[funding_arrivals[i]]),
                })
                count += 1
                if len(rows) == 2048:
                    writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
                    rows.clear()
            if rows:
                writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
        if not count:
            raise ValueError("No usable synchronized book and mark rows")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    print(f"{day} {count:,} decision rows with execution tape, {target}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", required=True, type=Path)
    cli.add_argument("--mark", required=True, type=Path, help="Parquet with available_ms and mark_price")
    cli.add_argument("--funding", required=True, type=Path, help="CSV with settled_ms, funding_rate, settlement_mark_price")
    cli.add_argument("--funding-from", required=True, type=date.fromisoformat)
    cli.add_argument("--funding-until", required=True, type=date.fromisoformat, help="Exclusive UTC date")
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--interval-ms", type=int, default=1000)
    for flag in ("latency-ms", "max-book-age-ms", "max-mark-age-ms", "funding-max-gap-ms"):
        cli.add_argument(f"--{flag}", required=True, type=int)
    args = cli.parse_args()
    if (not 0 < args.latency_ms < args.interval_ms or DAY_MS % args.interval_ms
            or min(args.max_book_age_ms, args.max_mark_age_ms, args.funding_max_gap_ms) <= 0):
        cli.error("Require positive age and funding bounds and 0 < latency < decision interval")
    build(args)


if __name__ == "__main__":
    main()
