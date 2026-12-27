from pathlib import Path
import runpy
from zipfile import ZipFile

import pandas as pd


DOWNLOAD = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/download_data.py"))


def test_bar_resampling_preserves_observed_prices_and_filters_incomplete(tmp_path):
    source = tmp_path / "bitstamp.zip"
    with ZipFile(source, "w") as archive:
        archive.writestr("btcusd_1-min_data.csv",
                         "Timestamp,Open,High,Low,Close,Volume\n"
                         "1704067200,10,13,8,12,2\n"
                         "1704067260,12,12,12,12,0\n"
                         "1704067440,12,15,11,14,3\n"
                         "1704067500,14,16,13,15,1\n"
                         "1704067560,15,17,14,16,1\n"
                         "1704067560,15,19,14,16,1\n")
    quality = dict(duplicate_rows=0, conflicting_minutes=0, conflicting_timestamps_utc=[],
                   incomplete_minutes=0, invalid_minutes=0, reordered_chunks=0, zero_volume_minutes=0)
    frames = ["1m", "5m"]
    paths = {frame: tmp_path / (frame + ".csv") for frame in frames}
    stats = {frame: dict(rows=0, gaps=0, missing_intervals=0) for frame in frames}
    clock = {"now": pd.Timestamp("2024-01-01T00:06:00Z")}
    DOWNLOAD["write_bars"]("BTCUSD", frames, [source], paths, stats, quality, clock)

    one, five = (pd.read_csv(paths[frame]) for frame in frames)
    assert len(one) == 3 and stats["1m"]["missing_intervals"] == 3
    assert quality["zero_volume_minutes"] == quality["conflicting_minutes"] == 1
    assert five[["open", "high", "low", "close", "volume"]].values.tolist() == [[10, 15, 8, 14, 5]]
    assert five.event_timestamp.tolist() == ["2024-01-01T00:05:00Z"]
    assert one.event_timestamp.equals(one.event_time)
    assert one.availability_timestamp.equals(one.available_at)
    assert one.reference_price.equals(one.price)


def test_bis_exports_reference_without_ohlcv_and_preserves_missing_days(tmp_path):
    source = tmp_path / "bis.zip"
    with ZipFile(source, "w") as archive:
        archive.writestr("rates.csv", "Series,2024-01-01,2024-01-02,2024-01-03\n"
                         "D:ID:IDR:A,16000,NaN,16200\nD:XY:USD:A,1,1,1\n")
    path = tmp_path / "daily.csv"
    stats, quality = dict(rows=0, gaps=0, missing_intervals=0), {}
    DOWNLOAD["write_bis"](source, path, stats, quality,
                          {"now": pd.Timestamp("2024-02-01T00:00:00Z")})
    daily = pd.read_csv(path)
    assert daily.price.tolist() == [16000, 16200]
    assert daily[["open", "high", "low", "close", "volume"]].isna().all().all()
    assert stats["missing_intervals"] == quality["missing_reference_values"] == 1
    assert daily.available_at[0] == "2024-01-01T17:00:00Z"
