"""Download historical spot data for local research and export Gambit CSVs."""

import argparse
from contextlib import contextmanager
import csv
from html import unescape
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.parse import urlencode, urljoin
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd


DATA = Path(__file__).resolve().parents[1] / "data"
CACHE = DATA / ".cache"
FRAMES = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240, "1d": 1440}
BITSTAMP = "https://www.kaggle.com/api/v1/datasets/download/mczielinski/bitcoin-historical-data"
BIS = "https://data.bis.org/static/bulk/WS_XRU_csv_col.zip"
HISTDATA = "https://www.histdata.com"
GOLD_INDEX = HISTDATA + "/download-free-forex-data/?/ascii/1-minute-bar-quotes/xauusd"
OHLCV = ["open", "high", "low", "close", "volume"]
COLUMNS = ["session_date", "event_timestamp", "availability_timestamp", "reference_price", *OHLCV,
           "event_time", "available_at", "price"]
SOURCE = {
    "BTCUSD": {
        "provider": "Bitstamp via Kaggle (Zielak / mczielinski)",
        "instrument": "Bitstamp spot BTC/USD", "url": BITSTAMP, "timezone": "UTC",
        "license": "CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/",
        "volume_unit": "BTC",
    },
    "USDIDR": {
        "provider": "Bank for International Settlements",
        "instrument": "BIS D.ID.IDR.A, IDR per USD daily reference rate", "url": BIS,
        "timezone": "Asia/Jakarta",
        "license": "BIS terms of permitted use, https://data.bis.org/help/legal",
        "volume_unit": None,
    },
    "XAUUSD": {
        "provider": "HistData.com",
        "instrument": "XAU/USD spot gold bid quotes, USD per troy ounce", "url": GOLD_INDEX,
        "timezone": "Europe/London",
        "license": "Public local backtesting download, https://www.histdata.com/2020/05/20/welcome-to-histdata-com/",
        "volume_unit": None,
    },
}


def curl(url, *args):
    return subprocess.check_output(
        ["curl", "--fail", "--silent", "--show-error", "--location", "--retry", "2",
         "--retry-max-time", "90", "--connect-timeout", "12", "--max-time", "300", *args, url]
    )


def archive(name, url, *args, refresh=False):
    """Cache by source and replace only with a structurally valid ZIP."""
    dest = CACHE / name
    part = dest.with_suffix(".zip.part")
    if dest.exists() and not refresh:
        return dest
    if not (part.is_file() and not refresh and zip_complete(part)):
        curl(url, *args, "--output", str(part))
    if not zip_complete(part):
        raise ValueError(f"Invalid ZIP returned for {name}")
    part.replace(dest)
    return dest


def zip_complete(path):
    try:
        with ZipFile(path) as zipped:
            return bool(zipped.namelist())
    except BadZipFile:
        return False


def gold_archives(offline):
    if offline:
        paths = sorted(CACHE.glob("hist-*.zip"),
                       key=lambda path: tuple(map(int, path.stem.split("-")[1:])))
        annual = {path.stem for path in paths if path.stem.count("-") == 1}
        paths = [path for path in paths
                 if path.stem.count("-") == 1 or path.stem[:9] not in annual]
        if not paths:
            raise ValueError("No cached HistData XAU/USD files")
        return paths
    index = curl(GOLD_INDEX).decode()
    links = set(re.findall(r'href="(/download-free-forex-historical-data/\?/ascii/'
                           r'1-minute-bar-quotes/xauusd/\d{4}(?:/\d{1,2})?)"', index))
    if not links:
        raise ValueError("HistData index returned no XAU/USD minute archives")
    annual_years = {link.rsplit("/", 1)[-1] for link in links if len(link.rsplit("/", 1)[-1]) == 4}
    ordered = sorted(links, key=lambda value: tuple(map(int, value.split("xauusd/")[1].split("/"))))
    paths = []
    for link in ordered:
        name = "hist-" + link.split("xauusd/")[1].replace("/", "-")
        # The provider replaces the monthly list with a full-year archive after year end.
        if "-" in name[5:] and name[5:9] in annual_years:
            continue
        path = CACHE / (name + ".zip")
        # The newest file may be extended under the same name during publication.
        refresh = link == ordered[-1] and path.exists()
        if not path.exists() or refresh:
            url = urljoin(HISTDATA, unescape(link))
            part = path.with_suffix(".zip.part")
            if refresh or not (part.is_file() and zip_complete(part)):
                form = curl(url).decode()
                form = re.search(r'<form id="file_down".*?</form>', form, re.S)
                if form is None:
                    raise ValueError(f"No HistData download form for {name}")
                fields = dict(re.findall(r'name="([^"]+)"[^>]*value="([^"]*)"', form[0]))
                if not fields.get("tk") or fields.get("fxpair") != "XAUUSD":
                    raise ValueError(f"Invalid HistData XAU/USD form for {name}")
                time.sleep(1)
                archive(path.name, HISTDATA + "/get.php", "--referer", url,
                        "--data", urlencode(fields), refresh=refresh)
                time.sleep(1)
            else:
                part.replace(path)
            print(f"Cached {name}", flush=True)
        paths.append(path)
    return paths


@contextmanager
def zipped_csv(path):
    with ZipFile(path) as zipped:
        names = [name for name in zipped.namelist() if name.lower().endswith(".csv")
                 and not name.startswith("__MACOSX/")]
        if len(names) != 1:
            raise ValueError(f"Expected exactly one CSV in {path.name}")
        with zipped.open(names[0]) as stream:
            yield stream


def atomic_json(path, value):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def minute_parts(asset, paths, quality, clock):
    previous = None
    for path in paths:
        with zipped_csv(path) as stream:
            if asset == "BTCUSD":
                reader = pd.read_csv(stream, chunksize=200_000)
            else:
                reader = pd.read_csv(stream, sep=";", header=None, names=["timestamp", *OHLCV],
                                     chunksize=200_000)
            for frame in reader:
                frame.columns = frame.columns.str.lower()
                if asset == "BTCUSD":
                    stamps = pd.to_datetime(frame.pop("timestamp"), unit="s", utc=True)
                else:
                    # HistData uses fixed EST (UTC-05:00), even in summer.
                    stamps = (pd.to_datetime(frame.pop("timestamp"), format="%Y%m%d %H%M%S", utc=True)
                              + pd.Timedelta(hours=5))
                frame.index = pd.DatetimeIndex(stamps)
                if frame.index.hasnans or (frame.index != frame.index.floor("min")).any():
                    raise ValueError(f"Invalid minute timestamps in {path.name}")
                if not frame.index.is_monotonic_increasing:
                    frame = frame.sort_index(kind="stable")
                    quality["reordered_chunks"] += 1
                if previous is not None and frame.index[0] <= previous:
                    raise ValueError(f"Overlapping or unsorted chunks in {path.name}")
                previous = frame.index[-1]
                clock["source_end"] = min(previous + pd.Timedelta(minutes=1), clock["now"])
                if frame.index.has_duplicates:
                    duplicated = frame.loc[frame.index.duplicated(keep=False)]
                    conflicts = (duplicated.groupby(level=0).nunique(dropna=False) > 1).any(axis=1)
                    ambiguous = conflicts.index[conflicts]
                    quality["conflicting_minutes"] += len(ambiguous)
                    quality["conflicting_timestamps_utc"].extend(ambiguous.strftime("%Y-%m-%dT%H:%M:%SZ"))
                    keep = ~frame.index.duplicated() & ~frame.index.isin(ambiguous)
                    quality["duplicate_rows"] += int((~keep).sum())
                    frame = frame.loc[keep]
                valid_time = frame.index + pd.Timedelta(minutes=1) <= clock["now"]
                quality["incomplete_minutes"] += int((~valid_time).sum())
                frame = frame.loc[valid_time]
                if asset == "BTCUSD":
                    no_trades = frame.volume.eq(0)
                    quality["zero_volume_minutes"] += int(no_trades.sum())
                    frame = frame.loc[~no_trades]
                values = frame[OHLCV[:4]].to_numpy()
                valid = (np.isfinite(values).all(axis=1) & (values > 0).all(axis=1)
                         & (frame.high >= frame[["open", "close"]].max(axis=1))
                         & (frame.low <= frame[["open", "close"]].min(axis=1)))
                if asset == "BTCUSD":
                    valid &= np.isfinite(frame.volume) & (frame.volume > 0)
                quality["invalid_minutes"] += int((~valid).sum())
                frame = frame.loc[valid]
                if asset == "XAUUSD":
                    frame = frame.drop(columns="volume")
                if not frame.empty:
                    yield frame


def bucket_starts(index, asset, timeframe):
    if asset == "XAUUSD" and timeframe == "1d":
        day = index.tz_convert("Europe/London").tz_localize(None).normalize()
        # Assign weekend opening quotes to the following Monday session.
        weekday = day.day_of_week
        return day + pd.to_timedelta(np.where(weekday >= 5, 7 - weekday, 0), unit="D")
    return index.floor(f"{FRAMES[timeframe]}min")


def bucket_close(index, asset, timeframe):
    if asset == "XAUUSD" and timeframe == "1d":
        return (index + pd.Timedelta(days=1)).tz_localize("Europe/London").tz_convert("UTC")
    return index + pd.Timedelta(minutes=FRAMES[timeframe])


def emit(path, frame, session, event, available, stats, starts, timeframe, asset):
    if frame.empty:
        return
    session = pd.DatetimeIndex(session)
    starts = pd.DatetimeIndex(starts)
    quotes = pd.DataFrame(index=frame.index)
    quotes["session_date"] = session.strftime("%Y-%m-%d")
    quotes["event_timestamp"] = event.strftime("%Y-%m-%dT%H:%M:%SZ")
    quotes["availability_timestamp"] = (quotes["event_timestamp"] if event is available
                                         else available.strftime("%Y-%m-%dT%H:%M:%SZ"))
    quotes["reference_price"] = frame["close"] if "close" in frame else frame["price"]
    for name in OHLCV:
        quotes[name] = frame[name] if name in frame else np.nan
    quotes["event_time"] = quotes["event_timestamp"]
    quotes["available_at"] = quotes["availability_timestamp"]
    quotes["price"] = quotes["reference_price"]
    if not stats["rows"]:
        stats["first_session_date"] = quotes["session_date"].iloc[0]
        stats["first_event_utc"] = quotes["event_timestamp"].iloc[0]
    quotes[COLUMNS].to_csv(path, mode="a", index=False, header=not stats["rows"])

    current = starts if not stats["rows"] else starts.insert(0, stats["_last_start"])
    if timeframe == "1d" and asset != "BTCUSD":
        dates = current.to_numpy(dtype="datetime64[D]")
        missing = np.maximum(0, np.busday_count(dates[:-1] + np.timedelta64(1, "D"), dates[1:]))
    else:
        seconds = np.diff(current.to_numpy(dtype="datetime64[s]")).astype("int64")
        missing = seconds // (60 * FRAMES[timeframe]) - 1
    stats["missing_intervals"] += int(missing.sum())
    stats["gaps"] += int((missing > 0).sum())
    stats["rows"] += len(frame)
    stats["last_session_date"] = quotes["session_date"].iloc[-1]
    stats["last_event_utc"] = quotes["event_timestamp"].iloc[-1]
    stats["_last_start"] = starts[-1]


def write_bars(asset, frames, paths, temporary, stats, quality, clock):
    pending = {}
    for part in minute_parts(asset, paths, quality, clock):
        rules = dict(open="first", high="max", low="min", close="last")
        if "volume" in part:
            rules["volume"] = "sum"
        for timeframe in frames:
            bars = part if timeframe == "1m" else part.groupby(
                bucket_starts(part.index, asset, timeframe)
            ).agg(rules)
            if timeframe in pending:
                bars = pd.concat([pending[timeframe], bars])
                if bars.index.has_duplicates:
                    first = bars.iloc[:2].groupby(level=0).agg(rules)
                    bars = pd.concat([first, bars.iloc[2:]])
            # Hold the last coarse bucket until the next chunk settles its OHLC.
            if timeframe != "1m":
                pending[timeframe] = bars.iloc[-1:]
                bars = bars.iloc[:-1]
            emit_bars(asset, timeframe, bars, temporary[timeframe], stats[timeframe])
    for timeframe, bars in pending.items():
        completed = bucket_close(bars.index, asset, timeframe) <= clock["source_end"]
        emit_bars(asset, timeframe, bars.loc[completed], temporary[timeframe], stats[timeframe])


def emit_bars(asset, timeframe, bars, path, stats):
    if bars.empty:
        return
    end = bucket_close(bars.index, asset, timeframe)
    if asset == "XAUUSD" and timeframe == "1d":
        session = bars.index
        event = end - pd.Timedelta(seconds=1)
    else:
        session = bars.index.tz_convert(SOURCE[asset]["timezone"])
        event = end
    emit(path, bars, session, event, end, stats, bars.index, timeframe, asset)


def write_bis(path, temporary, stats, quality, clock):
    with zipped_csv(path) as stream:
        # The column-oriented archive holds one row per series.
        reader = csv.DictReader((line.decode("utf-8-sig") for line in stream))
        rows = [row for row in reader if row["Series"] == "D:ID:IDR:A"]
    if len(rows) != 1:
        raise ValueError("BIS archive must contain exactly one daily D:ID:IDR:A series")
    values = {k: float(v) for k, v in rows[0].items() if re.fullmatch(r"\d{4}-\d{2}-\d{2}", k)
              and v}
    dates = pd.DatetimeIndex(sorted(values))
    available = (dates + pd.Timedelta(days=1)).tz_localize("Asia/Jakarta").tz_convert("UTC")
    keep = available <= clock["now"]
    dates, available = dates[keep], available[keep]
    reference = pd.DataFrame({"price": [values[key] for key in dates.strftime("%Y-%m-%d")]},
                             index=dates)
    quality["missing_reference_values"] = int(reference.price.isna().sum())
    reference = reference.dropna()
    if not np.isfinite(reference.price).all() or (reference.price <= 0).any():
        raise ValueError("Invalid BIS daily reference price")
    dates = reference.index
    available = (dates + pd.Timedelta(days=1)).tz_localize("Asia/Jakarta").tz_convert("UTC")
    emit(temporary, reference, dates, available - pd.Timedelta(seconds=1), available,
         stats, dates, "1d", "USDIDR")


def acquire(asset, frames, metadata, offline):
    if asset == "USDIDR":
        frames = [f for f in frames if f == "1d"]
        metadata["unavailable"]["USDIDR"] = {
            f: "No accessible, verified historical intraday series for onshore USD/IDR."
            for f in FRAMES if f != "1d"
        }
        if not frames:
            return
    folder = DATA / asset
    folder.mkdir(parents=True, exist_ok=True)
    temporary = {f: folder / (f + ".csv.tmp") for f in frames}
    for path in temporary.values():
        path.unlink(missing_ok=True)
    clock = {"now": pd.Timestamp.now(tz="UTC")}
    stats = {f: {"rows": 0, "gaps": 0, "missing_intervals": 0} for f in frames}
    quality = ({} if asset == "USDIDR" else
               dict(duplicate_rows=0, conflicting_minutes=0, conflicting_timestamps_utc=[],
                    invalid_minutes=0, zero_volume_minutes=0, incomplete_minutes=0,
                    reordered_chunks=0))
    if asset == "XAUUSD":
        paths = gold_archives(offline)
    else:
        name, url = ("bitstamp.zip", BITSTAMP) if asset == "BTCUSD" else ("bis.zip", BIS)
        cached = CACHE / name
        if offline:
            if not cached.exists():
                part = cached.with_suffix(".zip.part")
                if not part.exists() or not zip_complete(part):
                    raise ValueError(f"No complete cached source for {asset}")
                part.replace(cached)
            paths = [cached]
        elif not cached.exists():
            paths = [archive(name, url)]
        else:
            # These providers publish replacement snapshots. Keep the last good one on error.
            paths = [archive(name, url, refresh=True)]
    if asset == "USDIDR":
        write_bis(paths[0], temporary["1d"], stats["1d"], quality, clock)
    else:
        write_bars(asset, frames, paths, temporary, stats, quality, clock)
    for frame in frames:
        result = stats[frame]
        if not result["rows"]:
            raise ValueError(f"No valid data for {asset} {frame}")
        result.pop("_last_start")
        output = folder / (frame + ".csv")
        temporary[frame].replace(output)
        derived = frame != "1m" and asset != "USDIDR"
        metadata["datasets"][f"{asset}/{frame}"] = {
            **SOURCE[asset], **result, "asset": asset, "timeframe": frame, "path": str(output.relative_to(DATA)),
            "size_bytes": output.stat().st_size, "method": "resampled from 1m" if derived else "direct",
            "timestamp_timezone": "UTC", "source_archives": [p.name for p in paths],
            "gap_basis": ("weekdays including unclassified holidays" if frame == "1d" and asset != "BTCUSD"
                          else "wall-clock intervals including closures where applicable"),
            "updated_utc": clock["now"].isoformat(),
            "validation": {k: v for k, v in quality.items() if k != "conflicting_timestamps_utc"},
        }
        print(f"{asset:6} {frame:3} {result['rows']:>10,}  "
              f"{result['first_session_date']} to {result['last_session_date']}  "
              f"{output.stat().st_size:>14,} bytes", flush=True)
    metadata.setdefault("conflicting_timestamps_utc", {})[asset] = quality.get(
        "conflicting_timestamps_utc", []
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", choices=["all", *SOURCE], default="all")
    parser.add_argument("--timeframe", choices=["all", *FRAMES], default="all")
    parser.add_argument("--offline", action="store_true", help="Rebuild from existing source archives")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    manifest = DATA / "metadata.json"
    metadata = (json.loads(manifest.read_text()) if manifest.exists()
                else {"datasets": {}, "unavailable": {}, "errors": {}})
    metadata["availability"] = {
        "BTCUSD": "Completed bar close in UTC; publication/transport latency is not in the archive.",
        "XAUUSD": "Completed bar close; daily sessions end at London midnight. Earlier event for "
                  "daily bars is the final second of the session, not an observed tick timestamp.",
        "USDIDR": "BIS is a revised date-only reference series. Jakarta end-of-day availability "
                  "is an assumed replay convention, not a verified historical publication timestamp.",
    }
    metadata["provider_notes"] = {
        "Yahoo Finance": "Automated collection requires prior Yahoo authorization.",
        "Dukascopy": "Direct feed did not connect. Official bulk S3 is AWS Requester Pays.",
        "Kraken": "Official archive and REST endpoints failed HTTPS checks from this workspace.",
        "Bank Indonesia": "Public JISDOR offers daily fixes only; official API connection reset. "
                          "BIS series is separately identified and contains no JISDOR splice.",
        "LBMA": "Historical licensed/non-commercial access is via the Members' Portal.",
        "HistData": "Minute OHLC is bid-only. Volume is unavailable. Input clock is fixed UTC-05:00.",
        "Bitstamp": "Kaggle source snapshot; zero-volume and invalid candles removed. "
                    "No historical order book fields are present.",
        "Portara/CQG": "Lists a commercial USD/IDR FX series with one-minute history from 1997.",
        "Infoway": "Lists historical USD/IDR OHLC, including minutes, via an authenticated API.",
    }
    frames = list(FRAMES) if args.timeframe == "all" else [args.timeframe]
    failed = False
    for asset in SOURCE if args.asset == "all" else [args.asset]:
        try:
            acquire(asset, frames, metadata, args.offline)
            metadata["errors"].pop(asset, None)
        except (ValueError, OSError, KeyError, BadZipFile, subprocess.CalledProcessError) as error:
            metadata["errors"][asset] = str(error)
            print(f"{asset}: {error}", file=sys.stderr, flush=True)
            failed = True
        atomic_json(manifest, metadata)
        if asset == "USDIDR":
            for frame in frames:
                if frame != "1d":
                    print(f"{asset} {frame}: {metadata['unavailable'][asset][frame]}", flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
