"""Causal replay of Bybit ETHUSDT linear perpetual order book archives."""

import math
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from zipfile import ZipFile

import orjson
from sortedcontainers import SortedDict

DAY_MS = 86_400_000
ARCHIVE = re.compile(r"(\d{4}-\d\d-\d\d)_ETHUSDT_ob(\d+)\.data\.zip(?:\.part)?")
DECISION_DEPTH = ("imbalance_l5", "imbalance_l10", "bid_qty_l10", "ask_qty_l10")


@dataclass(frozen=True, slots=True)
class Update:
    published_ms: int
    engine_ms: int | None
    available_ms: int
    update_id: int
    sequence: int
    snapshot: bool
    bids: list
    asks: list


def archive_key(path):
    match = ARCHIVE.fullmatch(Path(path).name)
    if match is None:
        raise ValueError(f"Expected a Bybit ETHUSDT depth archive: {path}")
    return date.fromisoformat(match[1]), int(match[2])


def read_updates(path):
    """Yield updates in wire order and verify the ZIP checksum on exhaustion."""
    day, depth = archive_key(path)
    member = f"{day}_ETHUSDT_ob{depth}.data"
    previous_ts = previous_available = 0
    with ZipFile(path) as archive:
        if archive.namelist() != [member]:
            raise ValueError(f"Unexpected members in {path}")
        with archive.open(member) as stream:
            for line_number, line in enumerate(stream, start=1):
                try:
                    row = orjson.loads(line)
                    payload = row["data"]
                    if (row["topic"] != f"orderbook.{depth}.ETHUSDT"
                            or payload["s"] != "ETHUSDT"
                            or row["type"] not in ("snapshot", "delta")):
                        raise ValueError("wrong instrument, depth or message type")
                    published = int(row["ts"])
                    engine = int(row["cts"]) if row.get("cts") is not None else None
                    if published <= 0 or published < previous_ts or (engine is not None and engine <= 0):
                        raise ValueError("invalid or regressing publication timestamp")
                    # Gating on both clocks is conservative when their ordering disagrees.
                    available = max(published, engine or published, previous_available)
                    previous_ts, previous_available = published, available
                    yield Update(published, engine, available, int(payload["u"]), int(payload["seq"]),
                                 row["type"] == "snapshot", payload["b"], payload["a"])
                except (TypeError, ValueError, KeyError) as error:
                    raise ValueError(f"{path.name}:{line_number}: {error}") from error


class OrderBook:
    """Maintain published depth and invalidate after a discontinuity until a snapshot."""

    def __init__(self, depth):
        if depth <= 0:
            raise ValueError("Depth must be positive")
        self.depth = depth
        self.bids, self.asks = SortedDict(), SortedDict()
        self.valid = False
        self.update_id = self.sequence = None

    def apply(self, update):
        """Apply an absolute-size delta, returning a quality issue if invalidated."""
        if update.update_id < 0 or update.sequence < 0:
            raise ValueError("Negative update ID or sequence")
        if update.snapshot:
            self.bids.clear()
            self.asks.clear()
            self.valid = True
        elif not self.valid:
            return "awaiting_snapshot"
        elif update.update_id != self.update_id + 1 or update.sequence < self.sequence:
            self.valid = False
            return "sequence_gap"

        for side, changes, sign in ((self.bids, update.bids, -1), (self.asks, update.asks, 1)):
            for price, qty in changes:
                price, qty = float(price), float(qty)
                if not (math.isfinite(price) and price > 0 and math.isfinite(qty) and qty >= 0):
                    raise ValueError("Invalid order book price or quantity")
                key = sign * price
                if qty:
                    side[key] = qty
                else:
                    side.pop(key, None)
            # Remove levels outside the archive's published depth.
            while len(side) > self.depth:
                side.popitem()
        self.update_id, self.sequence = update.update_id, update.sequence
        if not self.bids or not self.asks or -self.bids.peekitem(0)[0] >= self.asks.peekitem(0)[0]:
            self.valid = False
            return "empty_or_crossed"
        return None

    def best(self):
        if not self.valid:
            return None
        bid, bid_qty = self.bids.peekitem(0)
        ask, ask_qty = self.asks.peekitem(0)
        return -bid, bid_qty, ask, ask_qty

    def levels(self, n=None):
        """Bid and ask levels ordered from best outward, as (price, ETH size)."""
        if not self.valid:
            return None
        n = self.depth if n is None else n
        bids = [(-price, qty) for price, qty in self.bids.items()[:n]]
        return bids, list(self.asks.items()[:n])


def order_flow(previous, current):
    """Signed change at the best quotes, including price-level changes."""
    b0, qb0, a0, qa0 = previous
    b1, qb1, a1, qa1 = current
    return ((qb1 if b1 >= b0 else 0) - (qb0 if b1 <= b0 else 0)
            - (qa1 if a1 <= a0 else 0) + (qa0 if a1 >= a0 else 0))


@dataclass(frozen=True, slots=True)
class TakerFill:
    filled_eth: float
    unfilled_eth: float
    notional_usdt: float
    fee_usdt: float

    @property
    def vwap(self):
        return self.notional_usdt / self.filled_eth if self.filled_eth else None


def taker_sweep(book, side, quantity_eth, fee_rate, *, limit_price=None):
    """Walk the visible book at an already chosen execution instant."""
    levels = book.levels()
    if levels is None:
        raise ValueError("Execution requires a valid book")
    return sweep_levels(levels, side, quantity_eth, fee_rate, limit_price=limit_price)


def sweep_levels(levels, side, quantity_eth, fee_rate, *, limit_price=None):
    if (side not in ("buy", "sell") or not math.isfinite(quantity_eth) or quantity_eth <= 0
            or not math.isfinite(fee_rate) or not 0 <= fee_rate < 1):
        raise ValueError("Invalid side, order quantity or explicit fee fraction")
    if limit_price is not None and (not math.isfinite(limit_price) or limit_price <= 0):
        raise ValueError("Limit price must be finite and positive")
    bids, asks = levels
    if not bids or not asks or bids[0][0] >= asks[0][0]:
        raise ValueError("Execution requires a nonempty, uncrossed book")
    remaining, notionals = quantity_eth, []
    previous = None
    for price, available in asks if side == "buy" else bids:
        if (not math.isfinite(price) or price <= 0 or not math.isfinite(available) or available <= 0
                or (previous is not None and (price <= previous if side == "buy" else price >= previous))):
            raise ValueError("Invalid or unsorted execution depth")
        if limit_price is not None and (price > limit_price if side == "buy" else price < limit_price):
            break
        previous = price
        taken = min(available, remaining)
        notionals.append(taken * price)
        remaining -= taken
        if remaining <= 0:
            break
    notional = math.fsum(notionals)
    return TakerFill(quantity_eth - remaining, remaining, notional, fee_rate * notional)


def sampled_books(
    updates, depth, first_ms, last_ms, interval_ms, max_age_ms, quality, *, levels=False, depth_features=False
):
    """Emit end-of-window features using only updates available strictly before the cutoff."""
    if interval_ms <= 0 or max_age_ms <= 0 or (last_ms - first_ms) % interval_ms:
        raise ValueError("Decision interval must divide the window and freshness must be positive")
    book = OrderBook(depth)
    updates = iter(updates)
    update = next(updates, None)
    last = None
    row_id = -1

    def advance(event):
        nonlocal last, row_id
        row_id += 1
        quality["messages"] += 1
        quality["snapshots"] += int(event.snapshot)
        quality["first_published_ms"] = quality.get("first_published_ms", event.published_ms)
        quality["last_published_ms"] = event.published_ms
        quality["max_gap_ms"] = max(quality["max_gap_ms"],
                                    event.available_ms - last.available_ms if last else 0)
        issue = book.apply(event)
        if issue:
            quality[issue] += 1
        last = event
        return issue

    while update is not None and update.available_ms < first_ms:
        advance(update)
        update = next(updates, None)
    for cutoff in range(first_ms + interval_ms, last_ms + 1, interval_ms):
        window_start = cutoff - interval_ms
        complete = bool(book.valid and last and window_start - last.available_ms <= max_age_ms)
        ofi, count = 0.0, 0
        while update is not None and update.available_ms < cutoff:
            before = book.best()
            if last is None or update.available_ms - last.available_ms > max_age_ms:
                complete = False
            if advance(update) or update.snapshot:
                complete = False
            after = book.best()
            if before is not None and after is not None and not update.snapshot:
                ofi += order_flow(before, after)
            count += 1
            update = next(updates, None)
        bs = book.best()
        valid = bool(bs is not None and cutoff - last.available_ms <= max_age_ms)
        complete = valid and complete
        quality["rows"] += 1
        quality["valid_rows"] += int(valid)
        quality["complete_windows"] += int(complete)
        row = {
            "decision_ms": cutoff, "book_valid": valid, "window_complete": complete,
            "messages_in_window": count, "ofi_l1": ofi if complete else None,
            "book_row_id": row_id if valid else None,
            "book_age_ms": cutoff - last.available_ms if last else None,
        }
        if valid:
            bid, bq, ask, aq = bs
            row.update(
                bid_price=bid, ask_price=ask, bid_qty=bq, ask_qty=aq, spread=ask - bid,
                mid_price=(bid + ask) / 2, microprice=(ask * bq + bid * aq) / (bq + aq),
                imbalance_l1=(bq - aq) / (bq + aq),
            )
            if levels:
                row["bid_levels"], row["ask_levels"] = book.levels()
            if depth_features:
                bids, asks = book.levels(10)
                bid5, ask5 = sum(qty for _, qty in bids[:5]), sum(qty for _, qty in asks[:5])
                bid10, ask10 = sum(qty for _, qty in bids), sum(qty for _, qty in asks)
                row.update(
                    imbalance_l5=(bid5 - ask5) / (bid5 + ask5),
                    imbalance_l10=(bid10 - ask10) / (bid10 + ask10),
                    bid_qty_l10=bid10,
                    ask_qty_l10=ask10,
                )
        yield row
    # Some Bybit packs end with the following day's opening snapshot. Audit the
    # entire archive, but keep that snapshot out of this day's features.
    while update is not None:
        quality["post_window_messages"] += 1
        advance(update)
        update = next(updates, None)


def open_features(root, interval_ms=1000):
    """Open partitioned features for Arrow scans filtered by UTC date."""
    import pyarrow.dataset as ds

    return ds.dataset(Path(root) / f"{interval_ms}ms", format="parquet", partitioning="hive")
