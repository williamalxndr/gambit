import gymnasium as gym
import numpy as np
import pandas as pd
import pytest
from gymnasium.utils.env_checker import check_env

import gambit
from gambit.env.data import synthetic_data
from gambit.env.trading import TradingEnv


def make_env(data=None, **kwargs):
    if data is None:
        data = synthetic_data()
    return TradingEnv(data, asset="BTCUSD", **kwargs)


@pytest.mark.parametrize("symbol, balance", [
    ("XAUUSD", 10_000), ("USDIDR", 100_000_000), ("BTCUSD", 10_000),
])
def test_registered_env(symbol, balance):
    env = gym.make(f"Gambit/{symbol}-v0", data=synthetic_data(symbol))
    assert type(env.unwrapped) is TradingEnv
    assert env.unwrapped.asset == gambit.ASSETS[symbol]
    check_env(env.unwrapped)
    assert env.action_space == gym.spaces.Box(0, 1, (1,), np.float32)
    obs, info = env.reset(seed=42)
    assert info["cash"] == info["equity"] == balance
    assert info["holdings"] == info["average_cost"] == 0
    assert set(obs) == {"market", "account"}
    assert obs["market"].shape == (32, 3)
    assert obs["account"].shape == (5,)
    assert obs["account"][:4].tolist() == [0, 0, 0, 1]
    assert env.observation_space.contains(obs)
    start = env.unwrapped.index
    for t in range(63):
        obs, reward, terminated, truncated, _ = env.step(np.array([0.5], np.float32))
        assert env.observation_space.contains(obs)
        assert all(a.dtype == np.float32 for a in obs.values())
        assert obs["account"][3] == pytest.approx((62 - t) / 63)
        assert isinstance(reward, float)
        assert terminated is (t == 62)
        assert truncated is False
    assert env.unwrapped.index == start + 64
    assert len(env.unwrapped.equity_history) == 65
    with pytest.raises(gym.error.ResetNeeded):
        env.step([0])
    env.close()


def test_seed_and_independent_snapshots():
    data = synthetic_data()
    a, b = make_env(data), make_env(data)
    a_obs, _ = a.reset(seed=17)
    b_obs, _ = b.reset(seed=17)
    assert a.index == b.index
    np.testing.assert_array_equal(a_obs["market"], b_obs["market"])
    data["price"] = 1
    a_obs["market"][:] = 0
    a.step([1])
    assert b.holdings == 0 and b.price > 1
    again, _ = a.reset(seed=17)
    np.testing.assert_array_equal(again["market"], b_obs["market"])
    assert a.index == b.index
    assert not a.data.price.flags.writeable
    assert not a.data.features.flags.writeable


@pytest.mark.parametrize("action", [
    0.5, [], [1, 0], [[1]], [np.nan], [np.inf], [-np.inf], [-1e-10],
    [1 + 1e-10], [1j], ["0.5"], [True],
])
def test_invalid_action_does_not_advance(action):
    env = make_env()
    env.reset(seed=1)
    start = env.index
    with pytest.raises(ValueError, match="Action"):
        env.step(action)
    assert env.index == start and env.remaining == 63


def test_trailing_features_and_causality():
    data = synthetic_data()
    future = data.copy()
    future.loc[5:, "price"] *= 10
    obs = []
    for frame in (data, future):
        env = make_env(frame, window_size=3, volatility_window=2, feature_scale=0.04,
                       random_start=False)
        obs.append(env.reset()[0])
        assert env.index == 4
    for key in ("market", "account"):
        np.testing.assert_array_equal(obs[0][key], obs[1][key])
    u = np.diff(np.log(data.price.to_numpy()[:5]))
    v = np.array([np.std(u[i:i + 2], ddof=0) for i in range(3)])
    expected = np.column_stack((u[1:] / (0.04 + abs(u[1:])), v / (0.04 + v), [0.5] * 3))
    np.testing.assert_allclose(obs[0]["market"], expected, rtol=1e-6)
    ratio = np.log(data.price.iloc[4] / 10_000)
    assert obs[0]["account"][4] == pytest.approx(ratio / (1 + abs(ratio)))


def test_csv_dst_and_declared_closures(tmp_path):
    data = synthetic_data("XAUUSD", periods=350)
    # Friday to Tuesday across the London spring clock change and a declared closure.
    holiday = pd.Timestamp("2020-03-30")
    data = data[data.session_date != holiday].reset_index(drop=True)
    path = tmp_path / "gold.csv"
    data.to_csv(path, index=False)
    with pytest.raises(ValueError, match="session"):
        TradingEnv(path, asset="XAUUSD")
    env = TradingEnv(path, asset="XAUUSD", holidays=[holiday])
    i = int(data.index[data.session_date == pd.Timestamp("2020-03-31")][0])
    obs, _ = env.reset(options={"start_index": i})
    assert obs["market"][-1, 2] == pytest.approx(4 / 5)
    assert env.data.events[i] - env.data.events[i - 1] == pd.Timedelta(hours=95)


def test_partitions_use_release_times_and_disjoint_blocks():
    data = synthetic_data(periods=100)
    data.loc[50, "available_at"] += pd.Timedelta(hours=2)
    cuts = (data.event_time[50] + pd.Timedelta(hours=1), data.available_at[75])
    for split, left, right in [("train", 5, 50), ("val", 50, 75), ("test", 75, 100)]:
        env = make_env(data, split=split, split_dates=cuts, window_size=3,
                       volatility_window=3, episode_length=5, random_start=False)
        assert env.eligible_starts == range(left, right - 6)
        assert env.evaluation_starts == range(left, right - 6, 7)
        obs, info = env.reset(seed=7)
        assert env.index == left
        assert info["equity"] == env.initial_balance and len(env.equity_history) == 1
        np.testing.assert_array_equal(obs["market"], env.data.features[left - 2:left + 1])
        for bad in (left - 1, right - 6, left + 0.5, True):
            with pytest.raises(ValueError, match="start_index"):
                env.reset(options={"start_index": bad})
        env.reset(options={"start_index": env.eligible_starts[-1]})
        for _ in range(5):
            env.step([0.5])
        assert env.index == right - 1
        assert len(env.equity_history) == 7


def test_btc_last_trade_only_available_after_day_closes():
    data = synthetic_data()
    data["event_time"] -= pd.Timedelta(minutes=5)
    make_env(data)  # the actual last trade may precede the closing boundary
    data["available_at"] = data.event_time
    with pytest.raises(ValueError, match="UTC day closes"):
        make_env(data)


def test_default_split_uses_elapsed_time_after_warmup():
    data = synthetic_data("USDIDR", 200)
    env = TradingEnv(data, asset="USDIDR", split="val", episode_length=3)
    times = data.available_at
    start, span = times.iloc[51], times.iloc[-1] - times.iloc[51]
    left = times.searchsorted(start + 0.70 * span)
    right = times.searchsorted(start + 0.85 * span)
    assert env.eligible_starts == range(left, right - 4)
    for seed in (1, 23):
        env.reset(seed=seed)
        assert env.index == left


@pytest.mark.parametrize("kwargs", [
    {"episode_length": 0}, {"volatility_window": 2.5}, {"window_size": -1},
    {"feature_scale": np.nan}, {"initial_balance": 0}, {"sell_fee": 1},
    {"sell_spread": 1.1}, {"buy_slippage": -0.1}, {"buy_fee": np.inf},
    {"quantity_step": 0}, {"min_quantity": -1}, {"min_notional": -1},
    {"position_limit": -1}, {"max_trade_size": -1}, {"split": "unknown"},
    {"split": "test", "random_start": True}, {"split_dates": ("2021", "2020")},
])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        make_env(**kwargs)


@pytest.mark.parametrize("problem", [
    "duplicate", "unsorted", "missing_day", "naive", "missing_time", "early", "late",
    "wrong_date", "zero", "nan", "infinite", "one_side", "crossed", "off_mid",
    "bad_bid", "bad_flag", "short", "short_split",
])
def test_invalid_data(problem):
    data = synthetic_data(periods=200)
    if problem == "duplicate":
        data.iloc[3] = data.iloc[2]
    elif problem == "unsorted":
        data = data.iloc[::-1]
    elif problem == "missing_day":
        data = data.drop(3)
    elif problem == "naive":
        data["event_time"] = data.event_time.dt.tz_localize(None)
    elif problem == "missing_time":
        data.loc[3, "available_at"] = pd.NaT
    elif problem == "early":
        data.loc[3, "available_at"] = data.event_time[3] - pd.Timedelta(seconds=1)
    elif problem == "late":
        data.loc[3, "available_at"] = data.event_time[4]
    elif problem == "wrong_date":
        data.loc[3, "event_time"] += pd.Timedelta(hours=2)
    elif problem in ("zero", "nan", "infinite"):
        data.loc[3, "price"] = {"zero": 0, "nan": np.nan, "infinite": np.inf}[problem]
    elif problem == "one_side":
        data["bid"] = data.price
    elif problem in ("crossed", "off_mid", "bad_bid"):
        data["bid"] = data.price - 1
        data["ask"] = data.price + 1
        data.loc[3, "bid"] = {"crossed": 200, "off_mid": data.price[3], "bad_bid": 0}[problem]
    elif problem == "bad_flag":
        data["tradable"] = "unknown"
    elif problem == "short":
        data = data.iloc[:115]
    elif problem == "short_split":
        data = data.iloc[:117]
    with pytest.raises(ValueError):
        make_env(data)


def test_hourly_replay_accepts_session_repeats_and_skips_empty_hours():
    closes = pd.to_datetime([
        "2024-03-29T21:00Z", "2024-03-29T22:00Z", "2024-03-31T23:00Z",
        "2024-04-01T00:00Z", "2024-04-01T01:00Z",
    ], utc=True)
    opens = (closes - pd.Timedelta(hours=1)).tz_convert("Europe/London")
    frame = pd.DataFrame({
        "session_date": opens.strftime("%Y-%m-%d"),
        "event_time": closes, "available_at": closes,
        "price": [99.0, 100.0, 110.0, 120.0, 130.0],
    })
    config = dict(window_size=1, volatility_window=1, episode_length=2,
                  split_dates=("2025-01-01", "2026-01-01"))
    with pytest.raises(ValueError, match="strictly increasing"):
        gym.make("Gambit/XAUUSD-v0", data=frame, **config)
    env = gym.make("Gambit/XAUUSD-v0", data=frame, timeframe="1h", **config)
    env.reset()
    obs, reward, done, _, info = env.step(np.array([1.0], dtype=np.float32))
    assert not done and info["execution_price"] == 110
    assert obs["market"][0, 2] == pytest.approx(2 / 3)
    assert reward == pytest.approx(0)
    _, reward, done, _, info = env.step(np.array([1.0], dtype=np.float32))
    assert done and info["equity"] == pytest.approx(10_000 * 130 / 110)
    frame.loc[2, "available_at"] = closes[3]
    with pytest.raises(ValueError, match="next event_time"):
        gym.make("Gambit/XAUUSD-v0", data=frame, timeframe="1h", **config)
