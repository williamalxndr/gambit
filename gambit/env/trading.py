"""A funded, long-only account on a fixed historical price path."""

import math
from decimal import Decimal
from numbers import Integral, Real

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .assets import ASSETS
from .data import eligible_starts, load_data


# Allow only a few float64 operations' worth of roundoff at the scale of the ledger.
TOL = 32 * math.ulp(1.0)


def _number(name, value, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if value < 0 or (positive and value == 0):
        raise ValueError(f"{name} must be {'positive' if positive else 'nonnegative'}")
    return float(value)


def _bounded_log(value, initial):
    growth = math.log(value) - math.log(initial)
    return growth / (1 + abs(growth))


class TradingEnv(gym.Env):
    """One decision per step, with an extra passive mark on the last step."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        data,
        *,
        asset,
        split="train",
        split_dates=None,
        random_start=None,
        window_size=32,
        volatility_window=20,
        feature_scale=0.01,
        episode_length=63,
        initial_balance=None,
        buy_fee=0.0,
        sell_fee=0.0,
        buy_spread=0.0,
        sell_spread=0.0,
        buy_slippage=0.0,
        sell_slippage=0.0,
        quantity_step=None,
        min_quantity=0.0,
        min_notional=0.0,
        max_trade_size=None,
        position_limit=None,
        holidays=(),
        timeframe="1d",
    ):
        self.asset = ASSETS[asset]
        if initial_balance is None:
            initial_balance = self.asset.initial_balance
        self.initial_balance = _number("initial_balance", initial_balance, positive=True)
        for size in (window_size, volatility_window, episode_length):
            if isinstance(size, bool) or not isinstance(size, Integral) or size < 1:
                raise ValueError("Window sizes and episode_length must be positive integers")
        self.window_size = int(window_size)
        self.episode_length = int(episode_length)
        scale = _number("feature_scale", feature_scale, positive=True)
        if random_start is None:
            random_start = split == "train"
        if not isinstance(random_start, bool) or (random_start and split != "train"):
            raise ValueError("random_start must be boolean and may only be true for train")
        self.random_start = random_start

        self.buy_fee = _number("buy_fee", buy_fee)
        self.sell_fee = _number("sell_fee", sell_fee)
        self.buy_spread = _number("buy_spread", buy_spread)
        self.sell_spread = _number("sell_spread", sell_spread)
        self.buy_slippage = _number("buy_slippage", buy_slippage)
        self.sell_slippage = _number("sell_slippage", sell_slippage)
        if max(self.sell_fee, self.sell_spread, self.sell_slippage) >= 1:
            raise ValueError("Sell rates must be less than one")
        self.min_quantity = _number("min_quantity", min_quantity)
        self.min_notional = _number("min_notional", min_notional)
        self.quantity_step = None if quantity_step is None else _number(
            "quantity_step", quantity_step, positive=True
        )
        self.max_trade_size = math.inf if max_trade_size is None else _number(
            "max_trade_size", max_trade_size
        )
        self.position_limit = math.inf if position_limit is None else _number(
            "position_limit", position_limit
        )

        self.data = load_data(data, self.asset, int(volatility_window), scale, holidays, timeframe)
        self.eligible_starts = eligible_starts(
            self.data.available, split, split_dates,
            self.window_size + int(volatility_window) - 1, self.episode_length,
        )
        self.evaluation_starts = self.eligible_starts[:: self.episode_length + 2]
        self.action_space = spaces.Box(0.0, 1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Dict({
            "market": spaces.Box(
                np.tile(np.array([-1, 0, 0], np.float32), (self.window_size, 1)),
                np.ones((self.window_size, 3), np.float32),
            ),
            "account": spaces.Box(
                np.array([0, -1, 0, 0, -1], np.float32), np.ones(5, np.float32)
            ),
        })
        self.remaining = 0

    @property
    def price(self):
        return float(self.data.price[self.index])

    @property
    def equity(self):
        value = self.cash + self.holdings * self.price
        if not math.isfinite(value) or value <= 0:
            raise ArithmeticError(f"Invalid portfolio equity {value} at row {self.index}")
        return value

    @property
    def allocation(self):
        return self.holdings * self.price / self.equity

    def _observation(self):
        end = self.index + 1
        return {
            "market": self.data.features[end - self.window_size:end].copy(),
            "account": np.array([
                self.allocation,
                _bounded_log(self.equity, self.initial_balance),
                1 - self.equity / self.peak_equity,
                self.remaining / self.episode_length,
                _bounded_log(self.price, self.initial_balance),  # one base unit
            ], dtype=np.float32),
        }

    def _info(self):
        return {
            "cash": self.cash,
            "holdings": self.holdings,
            "equity": self.equity,
            "allocation": self.allocation,
            "average_cost": self.average_cost,
            "realized_pnl": self.realized_pnl,
            "unrealized_pnl": self.holdings * (self.price - self.average_cost),
            "peak_equity": self.peak_equity,
            "drawdown": 1 - self.equity / self.peak_equity,
            "max_drawdown": self.max_drawdown,
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        starts = self.eligible_starts
        if options and "start_index" in options:
            start = options["start_index"]
            if isinstance(start, bool) or not isinstance(start, Integral) or start not in starts:
                raise ValueError("start_index must be eligible for this partition and horizon")
        elif self.random_start:
            start = self.np_random.integers(starts.start, starts.stop)
        else:
            start = starts.start
        self.index = int(start)
        self.remaining = self.episode_length
        self.cash = self.peak_equity = self.initial_balance
        self.holdings = self.average_cost = self.realized_pnl = self.max_drawdown = 0.0
        self.equity_history = [self.initial_balance]
        return self._observation(), self._info()

    def _prices_and_costs(self):
        """C4 at the current cursor, used first to estimate and later to fill."""
        p = self.price
        if self.data.bid is None:
            ask = p * (1 + self.buy_spread)
            bid = p * (1 - self.sell_spread)
        else:
            ask = float(self.data.ask[self.index])
            bid = float(self.data.bid[self.index])
        buy = ask * (1 + self.buy_slippage)
        sell = bid * (1 - self.sell_slippage)
        kb = buy * (1 + self.buy_fee) / p - 1
        ks = 1 - sell * (1 - self.sell_fee) / p
        if not (0 < buy < math.inf and 0 < sell < math.inf and 0 <= kb < math.inf and 0 <= ks < 1):
            raise ValueError(f"Invalid side price or all-in cost at row {self.index}")
        return buy, sell, kb, ks

    def _order(self, target):
        """C3. Return a locked (quote budget, units to sell) before advancing."""
        if target == 0:
            return 0.0, self.holdings
        if target == 1:
            return self.cash, 0.0
        if target == float(np.float32(self.allocation)):
            return 0.0, 0.0
        _, _, kb, ks = self._prices_and_costs()
        d = target * self.equity - self.holdings * self.price
        if d >= 0:
            z = d / (1 + target * kb)
            return min(self.cash, (1 + kb) * z), 0.0
        z = d / (1 - target * ks)
        return 0.0, min(self.holdings, -z / self.price)

    def _quantity_sum(self, a, b):
        # Keep already-gridded lots on their decimal grid across partial sales.
        # Without this, 0.3 - 0.1 can leave only one sellable 0.1 lot.
        result = a + b
        if self.quantity_step is None or not math.isfinite(result):
            return result
        corrected = float(Decimal(str(a)) + Decimal(str(b)))
        if abs(corrected - result) > TOL * max(abs(a), abs(b)):
            raise ArithmeticError("Excessive quantity rounding error")
        return corrected

    def _fill(self, budget, sale):
        """Return signed base units, execution price and fill status without settling."""
        if not budget and not sale:
            return 0.0, None, "hold"
        if not self.data.tradable[self.index]:
            return 0.0, None, "not_tradable"

        buy, sell, _, _ = self._prices_and_costs()
        side = buy if budget else sell
        requested = budget / (buy * (1 + self.buy_fee)) if budget else sale
        cap = self.max_trade_size
        if budget:
            capacity = self._quantity_sum(self.position_limit, -self.holdings)
            cap = min(cap, max(0.0, capacity))
        units = min(requested, cap)
        if not math.isfinite(units):
            raise ArithmeticError(f"Nonfinite fill quantity at row {self.index}")
        if units == 0:
            return 0.0, None, "size_limit"
        if self.quantity_step is not None:
            # Floor on the stated decimal grid (e.g. 0.3 / 0.1 is three lots).
            grid = Decimal(str(self.quantity_step))
            units = float((Decimal(str(units)) // grid) * grid)
            if not units:
                return 0.0, None, "below_grid"
        if units < self.min_quantity:
            return 0.0, None, "below_min_quantity"
        if units * side < self.min_notional:
            return 0.0, None, "below_min_notional"
        status = "partial" if units < requested else "filled"
        return units if budget else -units, side, status

    def _settle(self, units, side, budget, status):
        """Book the fill once. Commission is paid in the quote currency."""
        if units == 0:
            return 0.0, 0.0
        value = abs(units) * side
        fee = value * (self.buy_fee if units > 0 else self.sell_fee)
        cost = (side - self.price) * units + fee
        holdings = self._quantity_sum(self.holdings, units)
        if units > 0:
            spent = value + fee
            if spent > budget + TOL * budget:
                raise ArithmeticError(f"Buy exceeded its budget at row {self.index}")
            if status == "filled":
                # An uncapped quote-sized buy consumes exactly its all-in budget.
                if not math.isclose(spent, budget, rel_tol=TOL):
                    raise ArithmeticError(f"Buy budget did not reconcile at row {self.index}")
                spent = budget
            cash = self.cash - spent
        else:
            cash = self.cash + value - fee
        if (cash < -TOL * self.cash or holdings < 0
                or not math.isfinite(cash) or not math.isfinite(holdings)):
            raise ArithmeticError(f"Infeasible settlement at row {self.index}")
        if units > 0:
            self.average_cost = (self.holdings * self.average_cost + value + fee) / holdings
        else:
            self.realized_pnl += -units * (side - self.average_cost) - fee
            if holdings == 0:
                self.average_cost = 0.0
        self.holdings, self.cash = holdings, max(0.0, cash)
        return fee, cost

    def _mark(self):
        equity = self.equity
        self.equity_history.append(equity)
        self.peak_equity = max(self.peak_equity, equity)
        self.max_drawdown = max(self.max_drawdown, 1 - equity / self.peak_equity)

    def step(self, action):
        if not self.remaining:
            raise gym.error.ResetNeeded("Call reset() before the first step or after termination")
        action = np.asarray(action)
        if action.shape != (1,) or action.dtype.kind not in "iuf" or not 0 <= action[0] <= 1:
            raise ValueError("Action must be one finite number in [0, 1] with shape (1,)")
        target = float(action[0])
        equity, price, inventory = self.equity, self.price, self.holdings
        budget, sale = self._order(target)

        self.index += 1
        units, side, status = self._fill(budget, sale)
        fee, cost = self._settle(units, side, budget, status)
        expected = equity + inventory * (self.price - price) - cost
        if not math.isclose(self.equity, expected, rel_tol=TOL, abs_tol=TOL * max(equity, cost)):
            raise ArithmeticError(f"Self-financing identity failed at row {self.index}")
        self._mark()
        execution_equity, execution_allocation = self.equity, self.allocation
        self.remaining -= 1
        terminated = self.remaining == 0
        if terminated:
            self.index += 1
            self._mark()

        reward = math.log(self.equity) - math.log(equity)
        info = self._info()
        info.update(
            requested_allocation=target,
            order_side="buy" if budget else "sell" if sale else "hold",
            committed_budget=budget,
            committed_sell_quantity=sale,
            executed_quantity=units,
            execution_price=side,
            execution_equity=execution_equity,
            execution_allocation=execution_allocation,
            commission=fee,
            transaction_cost=cost,
            status=status,
        )
        if terminated:
            # C7 counterfactual only. No additional order, mark or change to reward.
            sold, exit_price, _ = self._fill(0.0, self.holdings)
            info["unsellable_residual"] = self._quantity_sum(self.holdings, sold)
            info["hypothetical_exit_value"] = None
            if not self.holdings:
                info["hypothetical_exit_value"] = self.cash
            elif sold == -self.holdings:
                info["hypothetical_exit_value"] = self.cash - sold * exit_price * (1 - self.sell_fee)
        return self._observation(), reward, terminated, False, info
