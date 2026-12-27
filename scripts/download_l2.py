"""Inventory and download Bybit's public ETHUSDT linear perpetual data."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import time
from urllib.parse import urlencode
from zipfile import BadZipFile, ZipFile


ROOT = Path(__file__).resolve().parents[1] / "data/raw/ethusdt"
SOURCES = {
    "book": "https://quote-saver.bycsi.com/orderbook/linear/ETHUSDT/",
    "trades": "https://public.bybit.com/trading/ETHUSDT/",
}
PATTERNS = {
    "book": r'(\d{4}-\d{2}-\d{2})_ETHUSDT_ob(\d+)\.data\.zip',
    "trades": r'ETHUSDT(\d{4}-\d{2}-\d{2})\.csv\.gz',
}
FUNDING_API = "https://api.bybit.com/v5/market/funding/history"
GIB = 1024 ** 3


def atomic_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def curl(url, *args):
    return subprocess.run(
        ["curl", "--silent", "--show-error", "--fail", "--location",
         "--connect-timeout", "10", "--max-time", "600", "--retry", "2",
         "--retry-max-time", "60", *args, url],
        capture_output=True, check=False,
    )


def checked(response):
    if response.returncode:
        raise OSError(response.stderr.decode().strip() or f"curl exited {response.returncode}")
    return response.stdout


def catalog(kind):
    page = checked(curl(SOURCES[kind])).decode()
    links = re.findall(r'href="([^"]+)"', page)
    days = defaultdict(list)
    today = datetime.now(timezone.utc).date()
    for filename in links:
        match = re.fullmatch(PATTERNS[kind], filename)
        if not match:
            continue
        day = date.fromisoformat(match[1])
        if day < today:
            days[day].append((int(match[2]) if kind == "book" else 0, filename))
    if not days:
        raise ValueError(f"No ETHUSDT {kind} archive entries found")
    return {day: max(variants)[1] for day, variants in sorted(days.items())}


def file_meta(url):
    headers = checked(curl(url, "--head")).decode().strip().split("\r\n\r\n")[-1]
    size = re.findall(r"^content-length:\s*(\d+)", headers, flags=re.I | re.M)
    etag = re.findall(r"^etag:\s*([^\r\n]+)", headers, flags=re.I | re.M)
    if not size or int(size[-1]) <= 0:
        raise ValueError(f"No valid Content-Length for {url}")
    return int(size[-1]), etag[-1] if etag else None


def valid_archive(path, kind, name):
    try:
        if kind == "book":
            with ZipFile(path) as archive:
                return archive.namelist() == [name.removesuffix(".zip")] and (
                    archive.getinfo(name.removesuffix(".zip")).file_size > 0
                )
        with path.open("rb") as stream:
            return stream.read(2) == b"\x1f\x8b"
    except (OSError, BadZipFile):
        return False


def transfer(root, kind, name, meta):
    size, etag = meta
    path = root / kind / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        if path.stat().st_size == size and valid_archive(path, kind, name):
            return
        raise ValueError(f"Existing archive failed integrity checks: {path}")
    part = path.with_suffix(path.suffix + ".part")
    state = path.with_suffix(path.suffix + ".partial.json")
    if part.is_file() and part.stat().st_size == size and valid_archive(part, kind, name):
        part.replace(path)
        state.unlink(missing_ok=True)
        return
    request = []
    if part.exists() and etag and state.exists() and json.loads(state.read_text()) == [size, etag]:
        if 0 < part.stat().st_size < size:
            request = ["--continue-at", "-", "--header", f"If-Range: {etag}"]
    atomic_json(state, [size, etag])
    response = curl(SOURCES[kind] + name, *request, "--output", str(part))
    if response.returncode == 33 and request:
        # Some CDN responses lack Range support. Restart this one archive.
        response = curl(SOURCES[kind] + name, "--output", str(part))
    checked(response)
    if part.stat().st_size != size or not valid_archive(part, kind, name):
        raise ValueError(f"Invalid completed archive: {part}")
    part.replace(path)
    state.unlink(missing_ok=True)


def coverage(days):
    first, last = min(days), max(days)
    missing = [str(first + timedelta(days=i)) for i in range((last - first).days + 1)
               if first + timedelta(days=i) not in days]
    return {"first": str(first), "last": str(last), "days": len(days), "missing_dates": missing}


def fetch_funding(root, first, last):
    folder = root / "funding"
    folder.mkdir(exist_ok=True)
    earliest = day_ms(first)
    end = day_ms(last + timedelta(days=1)) - 1
    count = 0
    oldest = newest = None
    while end >= earliest:
        # Fixed-sized date pages aren't assumed. Each cursor precedes the oldest API row.
        path = folder / f"end_{end}.json"
        params = urlencode({"category": "linear", "symbol": "ETHUSDT", "limit": 200, "endTime": end})
        page = path.read_bytes() if path.exists() else checked(curl(f"{FUNDING_API}?{params}"))
        result = json.loads(page)
        if result.get("retCode") != 0:
            raise ValueError(f"Bybit funding API: {result.get('retMsg', result)}")
        records = result["result"]["list"]
        if any(row["symbol"] != "ETHUSDT" for row in records):
            raise ValueError("Unexpected funding instrument")
        times = sorted(int(row["fundingRateTimestamp"]) for row in records)
        if times and (times[-1] > end or len(set(times)) != len(times)):
            raise ValueError("Invalid funding cursor or duplicate settlements")
        if not path.exists():
            temp = path.with_suffix(".part")
            temp.write_bytes(page)
            temp.replace(path)
            time.sleep(.5)
        if not times:
            break
        selected = [stamp for stamp in times if stamp >= earliest]
        if selected:
            count += len(selected)
            oldest = selected[0]
            newest = selected[-1] if newest is None else newest
        end = times[0] - 1
    return {"rows": count, "first_ms": oldest, "last_ms": newest}


def day_ms(day):
    return int(datetime.combine(day, datetime.min.time(), timezone.utc).timestamp()) * 1000


def size_plan(kind, days, workers):
    names = list(days.values())
    if kind == "book":
        groups = defaultdict(list)
        for name in names:
            groups[name.split("_ob")[-1]].append(name)
    else:
        groups = {"trades": names}
    summary = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for group, files in groups.items():
            targets = sorted({files[round(i * (len(files) - 1) / 6)] for i in range(7)})
            observed = dict(zip(targets, (m[0] for m in pool.map(
                file_meta, (SOURCES[kind] + f for f in targets)
            ))))
            estimate = round(statistics.mean(observed.values()) * len(files))
            summary.append({"format": group, "files": len(files), "size_samples": observed,
                            "estimated_bytes": estimate})
    return summary


def download_files(root, catalogs, args):
    # Work in chronological day order, pairing streams whenever both are accessible.
    jobs = sorted((day, kind, name) for kind, dates in catalogs.items() for day, name in dates.items())
    downloaded = defaultdict(int)
    errors = []
    used = sum(f.stat().st_size for f in root.rglob("*") if f.is_file())
    limit = int(args.max_gib * GIB) if args.max_gib is not None else float("inf")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for offset in range(0, len(jobs), args.workers):
            batch = []
            for _, kind, name in jobs[offset:offset + args.workers]:
                path = root / kind / name
                if path.is_file() and valid_archive(path, kind, name):
                    continue
                batch.append((kind, name, pool.submit(file_meta, SOURCES[kind] + name)))
            transfers = []
            budget_hit = False
            pending_bytes = 0
            for kind, name, request in batch:
                try:
                    meta = request.result()
                    part = root / kind / (name + ".part")
                    extra = max(0, meta[0] - (part.stat().st_size if part.exists() else 0))
                    if (used + pending_bytes + extra > limit or
                            shutil.disk_usage(root).free - pending_bytes - extra < args.reserve_gib * GIB):
                        budget_hit = True
                        break
                    pending_bytes += extra
                    transfers.append((kind, name, pool.submit(transfer, root, kind, name, meta)))
                except (OSError, ValueError) as exc:
                    errors.append({"kind": kind, "file": name, "error": str(exc)})
            for kind, name, task in transfers:
                try:
                    task.result()
                    downloaded[kind] += 1
                    print(f"Saved {kind}/{name}", flush=True)
                except (OSError, ValueError) as exc:
                    errors.append({"kind": kind, "file": name, "error": str(exc)})
            used = sum(f.stat().st_size for f in root.rglob("*") if f.is_file())
            if budget_hit:
                return dict(downloaded), errors, True
    return dict(downloaded), errors, False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=ROOT)
    parser.add_argument("--start", type=date.fromisoformat, help="First UTC date, inclusive")
    parser.add_argument("--end", type=date.fromisoformat, help="Last UTC date, inclusive")
    parser.add_argument("--kinds", nargs="+", choices=["book", "trades", "funding"],
                        default=["book", "trades", "funding"])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--plan", action="store_true", help="Inventory and HEAD samples only")
    parser.add_argument("--max-gib", type=float, help="Total compressed data cap for this raw root")
    parser.add_argument("--reserve-gib", type=float, default=8, help="Free space to leave on the volume")
    args = parser.parse_args()
    if (args.workers not in range(1, 9) or args.reserve_gib < 0 or
            (args.max_gib is not None and args.max_gib <= 0) or
            (args.start and args.end and args.start > args.end)):
        parser.error("Invalid worker count, disk budget or date range")
    root = args.raw_root
    root.mkdir(parents=True, exist_ok=True)
    catalogs = {}
    report = {"symbol": "ETHUSDT", "category": "linear perpetual",
              "free_bytes_before": shutil.disk_usage(root).free, "sources": {}, "errors": {}}
    for kind in (kind for kind in SOURCES if kind in args.kinds):
        try:
            days = catalog(kind)
            subset = {d: n for d, n in days.items() if
                      (args.start is None or d >= args.start) and (args.end is None or d <= args.end)}
            report["sources"][kind] = {"url": SOURCES[kind], **coverage(days)}
            if subset:
                samples = size_plan(kind, subset, args.workers)
                catalogs[kind] = subset
                estimate = sum(group["estimated_bytes"] for group in samples)
                report["sources"][kind]["size_plan"] = samples
                print(f"{kind} {coverage(days)}; selected {len(subset):,} files, "
                      f"estimated {estimate / GIB:,.1f} GiB compressed", flush=True)
            else:
                print(f"{kind}: no files in requested date range", flush=True)
        except (OSError, ValueError) as exc:
            report["errors"][kind] = str(exc)
            print(f"{kind}: {exc}", flush=True)
    if args.plan:
        atomic_json(root / "plan.json", report)
        return
    atomic_json(root / "download_report.json", report)
    if "funding" in args.kinds:
        try:
            first = args.start or date(2018, 1, 1)
            last = args.end or datetime.now(timezone.utc).date()
            report["funding"] = fetch_funding(root, first, last)
        except (OSError, ValueError, KeyError) as exc:
            report["errors"]["funding"] = str(exc)
            print(f"funding: {exc}", flush=True)
    report["downloaded"], report["failed_files"], report["disk_budget_reached"] = download_files(
        root, catalogs, args
    )
    for kind, days in catalogs.items():
        local = {day: name for day, name in days.items() if (root / kind / name).is_file()}
        info = (coverage(local) if local else {"days": 0})
        info["size_bytes"] = sum((root / kind / name).stat().st_size for name in local.values())
        info["requested_days_pending"] = len(days) - len(local)
        report["sources"][kind]["local"] = info
    report["free_bytes_after"] = shutil.disk_usage(root).free
    atomic_json(root / "download_report.json", report)


if __name__ == "__main__":
    main()
