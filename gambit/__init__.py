"""Import Gambit to register its three Gymnasium environments."""

from gymnasium import register

from .env.assets import ASSETS

for symbol in ASSETS:
    register(
        id=f"Gambit/{symbol}-v0",
        entry_point="gambit.env.trading:TradingEnv",
        kwargs={"asset": symbol},
    )
