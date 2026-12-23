import numpy as np
import pandas as pd
import pytest

import backtest as B

rng = np.random.default_rng(7)


def make_panel(n_syms=5, n_days=800, seed=3):
    """Random-walk price panel on business days."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    rets = rng.normal(0.0003, 0.012, (n_days, n_syms))
    prices = 100 * np.cumprod(1 + rets, axis=0)
    return pd.DataFrame(prices, index=dates, columns=[f"S{i}" for i in range(n_syms)])


class TestRebalanceDates:
    def test_quarter_ends(self):
        dates = pd.bdate_range("2021-01-01", "2021-12-31")
        rd = B.rebalance_dates(dates)
        assert len(rd) == 4
        # last trading day of each quarter is in the index
        assert all(d in dates for d in rd)


class TestNoLookahead:
    def test_future_prices_do_not_change_past_weights(self):
        prices = make_panel()
        r1 = B.walk_forward(prices, method="min_vol", min_history=252,
                            max_weight=0.6, cost_pct=0.0)

        perturbed = prices.copy()
        cutoff = pd.Timestamp("2022-06-01")
        perturbed.loc[perturbed.index > cutoff] *= 3.0
        r2 = B.walk_forward(perturbed, method="min_vol", min_history=252,
                            max_weight=0.6, cost_pct=0.0)

        past = [d for d in r1["weights"] if d <= cutoff]
        assert past, "need at least one rebalance before the cutoff"
        for d in past:
            assert np.allclose(r1["weights"][d].values, r2["weights"][d].values), \
                f"weights at {d} changed when future prices changed"


class TestCostsAndEdgeCases:
    def test_costs_reduce_equity(self):
        prices = make_panel()
        free = B.walk_forward(prices, method="equal", min_history=252,
                              max_weight=1.0, cost_pct=0.0)["curve"]
        costly = B.walk_forward(prices, method="equal", min_history=252,
                                max_weight=1.0, cost_pct=1.0)["curve"]
        assert costly.iloc[-1] < free.iloc[-1]

    def test_symbol_that_stops_trading(self):
        prices = make_panel()
        prices.iloc[500:, 0] = np.nan  # S0 stops trading mid-way
        res = B.walk_forward(prices, method="equal", min_history=252,
                             max_weight=0.6, cost_pct=0.5)
        assert len(res["curve"]) > 0
        # the ended symbol must still appear in at least one historical weight
        assert any("S0" in w.index for w in res["weights"].values())

    def test_compare_methods(self):
        prices = make_panel()
        curves, stats = B.compare_methods(prices, min_history=252,
                                          max_weight=0.6, cost_pct=0.3)
        assert set(curves.columns) == {"min_vol", "max_sharpe", "equal"}
        assert len(stats) == 3
        assert (stats["max_drawdown"] <= 0).all()

    def test_not_enough_history(self):
        prices = make_panel(n_days=100)
        with pytest.raises(ValueError):
            B.walk_forward(prices, min_history=252)
