"""Verify local ETHUSDT ZIPs and write causal features without network access."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import date
import json
from pathlib import Path
from zipfile import BadZipFile

import pyarrow as pa
import pyarrow.parquet as pq

from gambit.l2 import DAY_MS, archive_key, read_updates, sampled_books


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = pa.schema([
    ("decision_ms", pa.int64()), ("book_valid", pa.bool_()), ("window_complete", pa.bool_()),
    ("messages_in_window", pa.int32()), ("ofi_l1", pa.float64()), ("book_row_id", pa.int64()),
    ("book_age_ms", pa.int64()),
    *((name, pa.float64()) for name in ("bid_price", "ask_price", "bid_qty", "ask_qty", "spread",
                                      "mid_price", "microprice", "imbalance_l1")),
])


def convert(path, root, interval, max_age, replace):
    day, depth = archive_key(path)
    folder = root / f"{interval}ms" / f"date={day}"
    target = folder / "book.parquet"
    report = root / "quality" / f"{interval}ms" / f"{day}.json"
    stat = path.stat()
    settings = {"archive": path.name, "archive_bytes": stat.st_size, "archive_mtime_ns": stat.st_mtime_ns,
                "date": str(day), "depth": depth, "interval_ms": interval, "max_age_ms": max_age,
                "format_version": 1}
    if not replace and target.exists() and report.exists():
        old = json.loads(report.read_text())
        if all(old.get(k) == v for k, v in settings.items()):
            return old
    folder.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    tmp = folder / ".book.parquet.tmp"
    rows = []
    counts = Counter()
    start = (day - date(1970, 1, 1)).days * DAY_MS
    try:
        with pq.ParquetWriter(tmp, SCHEMA, compression="zstd") as writer:
            for row in sampled_books(read_updates(path), depth, start, start + DAY_MS,
                                     interval, max_age, counts):
                rows.append(row)
                if len(rows) == 8192:
                    writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
                    rows.clear()
            if rows:
                writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
        if not counts["valid_rows"]:
            raise ValueError(f"No usable book rows in {path.name}")
        result = {**settings, **counts, "parquet_bytes": tmp.stat().st_size}
        tmp.replace(target)
        tmp_report = report.with_suffix(".tmp")
        tmp_report.write_text(json.dumps(result, indent=2) + "\n")
        tmp_report.replace(report)
        return result
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=ROOT / "data/raw/ethusdt")
    parser.add_argument("--output-root", type=Path, default=ROOT / "data/processed/ethusdt")
    parser.add_argument("--start", type=date.fromisoformat)
    parser.add_argument("--end", type=date.fromisoformat)
    parser.add_argument("--interval-ms", type=int, default=1000)
    parser.add_argument("--max-age-ms", type=int, default=500)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--archive", type=Path, help="Explicit ZIP path, including a .part for CRC checks")
    args = parser.parse_args()
    if (args.interval_ms <= 0 or DAY_MS % args.interval_ms or args.max_age_ms <= 0
            or args.workers <= 0 or (args.start and args.end and args.start > args.end)):
        parser.error("Invalid interval, freshness, date range or worker count")
    candidates = [args.archive] if args.archive else sorted((args.raw_root / "book").glob("*.zip"))
    by_day = {}
    for path in candidates:
        day, depth = archive_key(path)
        if (args.start is None or day >= args.start) and (args.end is None or day <= args.end):
            if day not in by_day or depth > archive_key(by_day[day])[1]:
                by_day[day] = path
    if not by_day:
        parser.error("No completed archives in the selected date range")
    failures = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {day: pool.submit(convert, path, args.output_root, args.interval_ms,
                                 args.max_age_ms, args.replace)
                for day, path in sorted(by_day.items())}
        for day, job in jobs.items():
            try:
                result = job.result()
                print(f"{day}  {result['messages']:,} events  "
                      f"{result['valid_rows']:,}/{result['rows']:,} valid rows  "
                      f"{result['parquet_bytes']:,} bytes", flush=True)
            except (OSError, ValueError, BadZipFile) as error:
                failures += 1
                print(f"{day} failed: {error}", flush=True)
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
