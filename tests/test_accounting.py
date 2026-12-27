import math

import numpy as np
import pytest

from gambit.env.data import synthetic_data
from gambit.env.trading import TradingEnv


def replay(prices, balance=1000, *, tradable=None, spreads=None, **kwargs):
    """Prepend one warm-up mark, then replay every supplied price in train."""
    data = synthetic_data(periods=len(prices) + 1)
    data["price"] = [prices[0], *prices]
    if tradable is not None:
        data["tradable"] = [True, *tradable]
    if spreads is not None:
        concessions = np.array([spreads[0], *spreads])
        data["bid"] = data.price - concessions
        data["ask"] = data.price + concessions
    env = TradingEnv(
        data, asset="BTCUSD", initial_balance=balance,
        window_size=1, volatility_window=1, episode_length=len(prices) - 2,
        split_dates=("2025-01-01", "2026-01-01"), **kwargs,
    )
    env.reset()
    return env


def test_f2_worked_example():
    env = replay([100, 125, 150], 1004, buy_fee=0.008, sell_fee=0.008)
    obs, reward, done, truncated, info = env.step([0.5])
    assert done and not truncated
    assert info["committed_budget"] == 504
    assert info["execution_price"] == 125
    assert info["executed_quantity"] == info["holdings"] == 4
    assert info["commission"] == info["transaction_cost"] == 4
    assert info["average_cost"] == 126 and info["cash"] == 500
    assert info["realized_pnl"] == 0 and info["unrealized_pnl"] == 96
    assert info["execution_equity"] == 1000
    assert info["equity"] == 1100
    assert env.equity_history == [1004, 1000, 1100]
    assert info["max_drawdown"] == pytest.approx(4 / 1004)
    assert info["hypothetical_exit_value"] == pytest.approx(1095.20)
    assert obs["account"][0] == pytest.approx(600 / 1100)
    assert reward == pytest.approx(math.log(1100 / 1004))


def test_final_passive_mark_keeps_intermediate_peak():
    env = replay([100, 100, 200, 50])
    env.step([1])
    obs, reward, done, _, info = env.step([1])
    assert done and info["holdings"] == 10 and info["cash"] == 0
    assert info["peak_equity"] == 2000
    assert info["drawdown"] == info["max_drawdown"] == obs["account"][2] == 0.75
    assert env.equity_history == [1000, 1000, 2000, 500]
    assert reward == pytest.approx(math.log(0.5))


@pytest.mark.parametrize("costs", [
    {},
    dict(buy_fee=0.004, sell_fee=0.003, buy_slippage=0.02, sell_slippage=0.01,
         buy_spread=0.015, sell_spread=0.025),
])
def test_flat_tape_hits_target_and_pays_once(costs):
    targets = [0, 0.73, 0.21, 1, 0.5, 0]
    env = replay([100] * (len(targets) + 2), **costs)
    total_cost = 0
    for a in targets:
        before = env.equity
        _, reward, _, _, info = env.step([a])
        total_cost += info["transaction_cost"]
        assert info["allocation"] == pytest.approx(a)
        assert info["equity"] == pytest.approx(1000 - total_cost)
        assert reward == pytest.approx(math.log(info["equity"] / before))
        assert info["cash"] >= 0 and info["holdings"] >= 0
    assert (total_cost > 0) == bool(costs)
    assert info["average_cost"] == info["holdings"] == 0
    assert info["realized_pnl"] == pytest.approx(-total_cost)


def test_float32_weight_is_hold_but_boundaries_use_all_residuals():
    env = replay([100, 100, 137, 140, 140, 140], buy_fee=0.01, sell_fee=0.02)
    obs, *_ = env.step([0.3])
    assert float(obs["account"][0]) != env.allocation
    _, _, _, _, info = env.step(obs["account"][:1])
    assert info["status"] == info["order_side"] == "hold"
    assert info["transaction_cost"] == info["commission"] == info["executed_quantity"] == 0
    assert info["allocation"] != pytest.approx(0.3)
    cash = env.cash
    assert env.step([1])[4]["committed_budget"] == cash
    units = env.holdings
    assert env.step([0])[4]["committed_sell_quantity"] == units
    assert env.holdings == 0

    env = replay([100] * 4)
    obs, *_ = env.step([1 - 1e-9])
    assert obs["account"][0] == 1 and env.cash > 0
    assert env.step(obs["account"][:1])[4]["order_side"] == "buy"


def test_price_jump_cannot_reverse_locked_buy():
    for price in (50, 200):
        env = replay([100, 100, price, price])
        env.step([0.5])
        info = env.step([0.6])[4]
        assert info["order_side"] == "buy" and info["committed_budget"] == 100
        assert info["executed_quantity"] == 100 / price
        assert info["allocation"] == pytest.approx((5 * price + 100) / (500 + 5 * price))


def test_observed_quotes_override_spreads_and_future_quotes_only_affect_fills():
    for next_price, half_spread in [(40, 2), (200, 9)]:
        env = replay(
            [100, 100, next_price, next_price], spreads=[1, 3, half_spread, 1],
            buy_spread=0.4, sell_spread=0.4, buy_slippage=0.01, sell_slippage=0.02,
            buy_fee=0.03, sell_fee=0.04,
        )
        first = env.step([0.5])[4]
        kb = 1.01 * 1.01 * 1.03 - 1
        budget = 500 * (1 + kb) / (1 + 0.5 * kb)
        assert first["committed_budget"] == pytest.approx(budget)
        assert first["execution_price"] == pytest.approx(103 * 1.01)
        assert first["holdings"] == pytest.approx(budget / (103 * 1.01 * 1.03))
        assert first["average_cost"] == pytest.approx(103 * 1.01 * 1.03)
        ks = 1 - 0.97 * 0.98 * 0.96
        sale = (100 * env.holdings - 0.4 * env.equity) / (100 * (1 - 0.4 * ks))
        info = env.step([0.4])[4]
        assert info["order_side"] == "sell"
        assert info["committed_sell_quantity"] == pytest.approx(sale)
        assert info["executed_quantity"] == pytest.approx(-sale)
        side = (next_price - half_spread) * 0.98
        assert info["execution_price"] == pytest.approx(side)
        assert info["commission"] == pytest.approx(0.04 * side * sale)
        assert info["transaction_cost"] == pytest.approx((next_price - side * 0.96) * sale)
        assert info["realized_pnl"] == pytest.approx(sale * (side * 0.96 - first["average_cost"]))
        assert info["average_cost"] == first["average_cost"]


@pytest.mark.parametrize("rule, status", [
    ({"min_quantity": 5.01}, "below_min_quantity"),
    ({"min_notional": 501.0}, "below_min_notional"),
    ({"quantity_step": 6}, "below_grid"),
    ({"position_limit": 0}, "size_limit"),
])
def test_rejected_orders_cost_nothing(rule, status):
    env = replay([100, 100, 125], buy_fee=0.01, **rule)
    _, reward, _, _, info = env.step([0.5])
    assert info["status"] == status
    assert info["execution_price"] is None and info["holdings"] == 0
    assert info["commission"] == info["transaction_cost"] == reward == 0


def test_caps_grid_and_unsellable_residual():
    env = replay([100] * 6, max_trade_size=2.9, position_limit=3.2,
                 quantity_step=0.5, min_quantity=1.0)
    first = env.step([1])[4]
    assert first["executed_quantity"] == 2.5 and first["status"] == "partial"
    assert env.step([1])[4]["status"] == "below_min_quantity"
    env.step([0.2])
    assert env.holdings == 2.5
    info = env.step([0.1])[4]
    assert info["holdings"] == 1 and info["hypothetical_exit_value"] == 1000

    env = replay([100] * 4, quantity_step=0.5, min_notional=150)
    env.step([0.25])
    info = env.step([0.1])[4]
    assert info["holdings"] == info["unsellable_residual"] == 1
    assert info["hypothetical_exit_value"] is None


def test_full_budget_has_no_spurious_change_but_partial_fill_keeps_cash():
    env = replay([85] * 4, buy_fee=0.005)
    assert env.step([1])[4]["cash"] == 0
    assert env.step([1])[4]["status"] == "hold"
    env = replay([85] * 3, buy_fee=0.005, quantity_step=1)
    info = env.step([1])[4]
    assert info["holdings"] == 11
    assert info["cash"] == pytest.approx(1000 - 11 * 85 * 1.005)


def test_decimal_lots_remain_sellable_after_partial_sale():
    env = replay([100] * 5, balance=100, quantity_step=0.1)
    env.step([0.3])
    assert env.step([0.2])[4]["holdings"] == 0.2
    info = env.step([0])[4]
    assert info["executed_quantity"] == -0.2
    assert info["holdings"] == info["average_cost"] == 0
    assert info["cash"] == 100


def test_nontradable_mark_cancels_order_and_still_revalues():
    env = replay([100, 100, 80, 90], tradable=[True, True, False, False], sell_fee=0.05)
    env.step([1])
    _, reward, _, _, info = env.step([0])
    assert info["status"] == "not_tradable" and info["execution_price"] is None
    assert info["holdings"] == info["unsellable_residual"] == 10
    assert info["hypothetical_exit_value"] is None
    assert info["transaction_cost"] == info["commission"] == 0
    assert env.equity_history == [1000, 1000, 800, 900]
    assert info["max_drawdown"] == pytest.approx(0.2)
    assert reward == pytest.approx(math.log(0.9))


def test_ledger_identity_and_telescoping_reward_on_varying_prices():
    rng = np.random.default_rng(8)
    prices = rng.uniform(10, 200, size=102)
    env = replay(prices, quantity_step=0.001, buy_spread=0.05, sell_spread=0.03,
                 buy_fee=0.01, sell_fee=0.02, buy_slippage=0.02, sell_slippage=0.01)
    rewards = []
    for t, target in enumerate(rng.choice([0.0, 0.18, 0.77, 1.0], size=100)):
        before, cash, q = env.equity, env.cash, env.holdings
        _, reward, _, _, info = env.step([target])
        rewards.append(reward)
        units = info["executed_quantity"]
        assert units >= -q and env.holdings >= 0 and env.cash >= 0
        if units > 0:
            spent = units * info["execution_price"] + info["commission"]
            assert spent <= info["committed_budget"] + 1e-10 * before
            assert info["committed_budget"] <= cash
        marked = before + q * (prices[t + 1] - prices[t]) - info["transaction_cost"]
        assert info["execution_equity"] == pytest.approx(marked)
        assert info["equity"] == pytest.approx(env.cash + env.holdings * env.price)
        assert info["realized_pnl"] + info["unrealized_pnl"] == pytest.approx(env.equity - 1000)
    assert sum(rewards) == pytest.approx(math.log(env.equity / 1000))


@pytest.mark.parametrize("invalid", [0, -1, np.inf, np.nan])
def test_invalid_equity_is_an_error(invalid):
    env = replay([100] * 3)
    env.cash = invalid
    with pytest.raises(ArithmeticError, match="equity"):
        env.step([1])
