"""Instrument conventions. Costs and size rules belong to the experiment."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Asset:
    base: str
    quote: str
    unit: str
    instrument: str
    calendar: str
    timezone: str
    initial_balance: float
    daily: bool = False


ASSETS = {
    "XAUUSD": Asset(
        "XAU", "USD", "fine troy ounce", "funded gold balance",
        "London PM", "Europe/London", 10_000.0,
    ),
    "USDIDR": Asset(
        "USD", "IDR", "USD", "funded currency conversion",
        "Bank Indonesia", "Asia/Jakarta", 100_000_000.0,
    ),
    "BTCUSD": Asset(
        "BTC", "USD", "BTC", "spot bitcoin",
        "UTC days", "UTC", 10_000.0, daily=True,
    ),
}
