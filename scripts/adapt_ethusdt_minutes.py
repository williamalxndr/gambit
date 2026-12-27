"""Join an ETHUSDT one-minute summary to a verified same-day perpetual execution tape."""

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from gambit.ethusdt import EXECUTION_COLUMNS, LEDGER_COLUMNS
from gambit.ethusdt_minutes import (
    MINUTE_CONTRACT_KEY,
    MINUTE_FEATURES,
    MINUTE_INPUTS,
    MINUTE_MS,
    epoch_ms,
    minute_features,
)
from gambit.l2 import DAY_MS


def load_summary(args, day_start):
    path = args.summary
    frame = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)
    if args.native:
        frame = native_summary(frame)
    mapping = json.loads(args.columns.read_text()) if args.columns else {}
    names = ("timestamp", "available_ms", "window_complete", "symbol", *MINUTE_INPUTS)
    if not isinstance(mapping, dict) or not set(mapping).issubset(names) or any(
        not isinstance(value, str) for value in mapping.values()
    ):
        raise ValueError("Column map must map canonical field names to source column names")
    sources = {name: mapping.get(name, name) for name in names}
    if len(set(sources.values())) != len(sources):
        raise ValueError("Each canonical field needs a different source column")
    required = {
        "timestamp", *MINUTE_INPUTS, *mapping,
        *(() if args.assume_available_at_close else ("available_ms",)),
        *(() if args.assume_complete_bars else ("window_complete",)),
    }
    missing = sorted(name for name in required if sources[name] not in frame.columns)
    if missing:
        raise ValueError("Missing summary columns: " + ", ".join(missing) + ". Use --columns for source names.")
    frame = pd.DataFrame({name: frame[source] for name, source in sources.items() if source in frame.columns})
    if "symbol" in frame and not frame.symbol.eq("ETHUSDT").all():
        raise ValueError("Minute summary contains a symbol other than ETHUSDT")
    ends = epoch_ms(frame.timestamp, args.timestamp_unit)
    if args.timestamp_label == "start":
        ends += MINUTE_MS
    if (ends.duplicated().any() or (ends % MINUTE_MS != 0).any()
            or ((ends <= day_start) | (ends > day_start + DAY_MS)).any()):
        raise ValueError("Expected unique minute buckets belonging to the execution tape's UTC date")
    frame["decision_ms"] = ends + args.summary_lag_minutes * MINUTE_MS
    frame["summary_window_end_ms"] = ends
    clock = "available_ms" in frame
    frame["summary_available_ms"] = epoch_ms(frame.available_ms, args.timestamp_unit) if clock else ends
    if (frame.summary_available_ms < ends).any():
        raise ValueError("A completed summary cannot be published before its bucket ends")
    quality = "window_complete" in frame
    if quality:
        complete = frame.window_complete.astype("string").str.lower().map({
            "true": True, "false": False, "1": True, "0": False,
        })
        if complete.isna().any():
            raise ValueError("window_complete must contain explicit true/false or 1/0 values")
    else:
        complete = pd.Series(True, index=frame.index)
    timely = frame.summary_available_ms.le(frame.decision_ms)
    eligible = frame.loc[complete & timely].sort_values("decision_ms")
    features = minute_features(eligible)
    features["summary_window_end_ms"] = eligible.loc[features.index, "summary_window_end_ms"].astype("int64")
    counts = {"summary_rows": len(frame), "incomplete_rows": int((~complete).sum()),
              "late_rows": int((~timely).sum()), "warmup_rows": len(eligible) - len(features)}
    contract = {"version": 1, "lag_minutes": args.summary_lag_minutes, "volume_delta_unit": args.volume_delta_unit,
                "big_trade_unit": args.big_trade_unit, "big_trade_definition": args.big_trade_definition.strip(),
                "availability": "recorded" if clock else "declared_at_close",
                "completeness": "recorded" if quality else "declared_complete"}
    return features, counts, contract


def native_summary(frame):
    """Read the user's minute export with endpoint quotes and ten depth levels."""
    columns = ["ts_ms", "book_samples", "bid", "ask", "volume_delta_usd", "big_trades", "big_trade_delta_usd"]
    columns += [f"{side}_{field}_{level}" for side in ("bid", "ask")
                for field in ("price", "size") for level in range(1, 11)]
    missing = set(columns).difference(frame.columns)
    if missing:
        raise ValueError("Native minute export lacks: " + ", ".join(sorted(missing)))
    values = frame[columns].apply(pd.to_numeric, errors="raise")
    bid, ask = values.bid, values.ask
    bq = values[[f"bid_size_{n}" for n in range(1, 11)]].to_numpy()
    aq = values[[f"ask_size_{n}" for n in range(1, 11)]].to_numpy()
    bp = values[[f"bid_price_{n}" for n in range(1, 11)]].to_numpy()
    ap = values[[f"ask_price_{n}" for n in range(1, 11)]].to_numpy()
    complete = (values.book_samples.gt(0) & ask.gt(bid) & np.isclose(bp[:, 0], bid, rtol=0, atol=1e-8)
                & np.isclose(ap[:, 0], ask, rtol=0, atol=1e-8) & (bq > 0).all(axis=1) & (aq > 0).all(axis=1)
                & (bp > 0).all(axis=1) & (np.diff(bp, axis=1) < 0).all(axis=1) & (np.diff(ap, axis=1) > 0).all(axis=1))
    out = pd.DataFrame({"timestamp": values.ts_ms, "window_complete": complete, "spread": ask - bid,
                        "mid_price": (bid + ask) / 2, "microprice": (ask * bq[:, 0] + bid * aq[:, 0]) / (bq[:, 0] + aq[:, 0]),
                        "bid_qty_l10": bq.sum(axis=1), "ask_qty_l10": aq.sum(axis=1),
                        "volume_delta": values.volume_delta_usd, "big_trade_activity": values.big_trades,
                        "big_trade_delta": values.big_trade_delta_usd})
    for n in (1, 5, 10):
        buy, sell = bq[:, :n].sum(axis=1), aq[:, :n].sum(axis=1)
        out[f"imbalance_l{n}"] = (buy - sell) / (buy + sell)
    for name in ("available_ms", "symbol"):
        if name in frame:
            out[name] = frame[name]
    if "window_complete" in frame:
        out["window_complete"] = out.window_complete & frame.window_complete.astype("string").str.lower().isin(["true", "1"])
    return out


def adapt(args):
    source = pq.ParquetFile(args.execution_tape)
    metadata = source.schema_arrow.metadata or {}
    day = date.fromisoformat(metadata.get(b"utc_date", b"").decode())
    if metadata.get(b"instrument") != b"Bybit linear ETHUSDT" or metadata.get(b"decision_ms") != b"60000":
        raise ValueError("Execution tape must be built for Bybit linear ETHUSDT at --interval-ms 60000")
    if MINUTE_CONTRACT_KEY in metadata:
        raise ValueError("Provide the original execution tape produced by scripts/build_ethusdt_tape.py")
    day_start = (day - date(1970, 1, 1)).days * DAY_MS
    summary, counts, contract = load_summary(args, day_start)
    ledger = source.read(columns=[*LEDGER_COLUMNS, *EXECUTION_COLUMNS])
    times = ledger["decision_ms"].to_numpy()
    if not len(times) or (np.diff(times) <= 0).any() or (
        (times % MINUTE_MS != 0) | (times <= day_start) | (times >= day_start + DAY_MS)
    ).any():
        raise ValueError("Execution tape has invalid minute decisions for its UTC date")
    align = summary.set_index("decision_ms").reindex(times)
    matched = align.summary_available_ms.notna().to_numpy()
    if not matched.any():
        raise ValueError("No usable minute summaries match the execution tape after quality and warm-up checks")
    table = ledger.filter(pa.array(matched))
    for name in ("summary_available_ms", "summary_window_end_ms", *MINUTE_FEATURES):
        dtype = pa.int64() if name.endswith("_ms") else pa.float32()
        table = table.append_column(name, pa.array(align.loc[matched, name], type=dtype, safe=False))
    counts.update(execution_rows=len(times), matched_rows=table.num_rows,
                  unmatched_execution_rows=int((~matched).sum()))
    table = table.replace_schema_metadata({
        **metadata, b"format_version": b"3", MINUTE_CONTRACT_KEY: json.dumps(contract, sort_keys=True).encode(),
        b"summary_file": args.summary.name.encode(), b"summary_coverage": json.dumps(counts).encode(),
    })
    target = args.output / f"date={day}" / "tape.parquet"
    if args.execution_tape.resolve() == target.resolve() or (target.exists() and not args.replace):
        raise FileExistsError(f"Refusing to overwrite {target}; choose another output root or use --replace")
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".tmp")
    try:
        pq.write_table(table, temp, compression="zstd")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    print(json.dumps({"file": str(target), "date": str(day), **counts}))
    return target


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--summary", type=Path, required=True, help="One UTC day as CSV, CSV.gz, or Parquet")
    cli.add_argument("--native", action="store_true", help="Use the ts_ms, bid/ask, and ten-level minute export schema")
    cli.add_argument("--execution-tape", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True, help="Partitioned output root, separate from input")
    cli.add_argument("--columns", type=Path, help="JSON mapping canonical names to actual source columns")
    cli.add_argument("--timestamp-label", choices=["start", "end"], required=True)
    cli.add_argument("--timestamp-unit", choices=["ms", "s", "iso"], required=True)
    cli.add_argument("--summary-lag-minutes", type=int, default=0)
    cli.add_argument("--volume-delta-unit", choices=["eth", "usdt"], required=True)
    cli.add_argument("--big-trade-unit", choices=["count", "eth", "usdt"], required=True)
    cli.add_argument("--big-trade-definition", required=True, help="Fixed threshold/rule used by the data producer")
    cli.add_argument("--assume-complete-bars", action="store_true", help="Declare verified completeness when no flag exists")
    cli.add_argument("--assume-available-at-close", action="store_true", help="Declare verified close availability if no clock exists")
    cli.add_argument("--replace", action="store_true")
    args = cli.parse_args()
    if args.summary_lag_minutes < 0 or not args.big_trade_definition.strip():
        cli.error("Require a nonnegative publication lag and a documented big-trade definition")
    if args.native and (args.timestamp_label != "end" or args.timestamp_unit != "ms"
                        or args.volume_delta_unit != "usdt" or args.big_trade_unit != "count"):
        cli.error("Native export requires minute-end epoch ms, USDT volume delta, and big-trade counts")
    adapt(args)


if __name__ == "__main__":
    main()
