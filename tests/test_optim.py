import numpy as np
import pandas as pd
import pytest

import optim as O

rng = np.random.default_rng(42)


def make_returns(n_syms=5, n_days=400, seed=0):
    rng = np.random.default_rng(seed)
    means = rng.uniform(-0.001, 0.002, n_syms)
    cov = rng.uniform(0, 1, (n_syms, n_syms))
    cov = cov @ cov.T / 10 + np.diag(rng.uniform(0.2, 0.5, n_syms))
    x = rng.multivariate_normal(means, cov, n_days)
    return pd.DataFrame(x, columns=[f"S{i}" for i in range(n_syms)])


class TestShrinkage:
    def test_psd_symmetric(self):
        r = make_returns(n_syms=8, n_days=120)  # N close to T -> shrinkage matters
        cov = O.ledoit_wolf_cov(r)
        assert np.allclose(cov, cov.T)
        assert np.linalg.eigvalsh(cov).min() > 0

    def test_between_sample_and_target(self):
        r = make_returns(n_syms=5, n_days=500)
        S = np.cov(r.to_numpy(), rowvar=False)
        cov = O.ledoit_wolf_cov(r)
        # shrunk matrix must not exceed the sample's total variance wildly
        assert np.trace(cov) == pytest.approx(np.trace(S), rel=0.2)

    def test_few_observations_still_psd(self):
        r = make_returns(n_syms=10, n_days=15)
        cov = O.ledoit_wolf_cov(r)
        assert np.linalg.eigvalsh(cov).min() > 0


class TestOptimisers:
    @pytest.fixture()
    def mu_cov(self):
        r = make_returns(n_syms=6, n_days=500, seed=1)
        return O.annualize(r)

    def test_min_vol_valid(self, mu_cov):
        mu, cov = mu_cov
        w = O.min_volatility(cov, max_weight=0.4)
        assert w.sum() == pytest.approx(1.0)
        assert (w >= -1e-9).all() and (w <= 0.4 + 1e-9).all()

    def test_max_sharpe_beats_equal(self, mu_cov):
        mu, cov = mu_cov
        w = O.max_sharpe(mu, cov, rf=0.05, max_weight=0.5)
        we = O.equal_weights(len(mu))
        s_opt = O.portfolio_stats(w, mu, cov, 0.05)["sharpe"]
        s_eq = O.portfolio_stats(we, mu, cov, 0.05)["sharpe"]
        assert s_opt >= s_eq - 1e-6

    def test_min_vol_is_min_vol(self, mu_cov):
        mu, cov = mu_cov
        w = O.min_volatility(cov, max_weight=0.5)
        we = O.equal_weights(len(mu))
        assert w @ cov @ w <= we @ cov @ we + 1e-12

    def test_infeasible_max_weight(self, mu_cov):
        _, cov = mu_cov
        with pytest.raises(ValueError):
            O.min_volatility(cov, max_weight=0.1)  # 0.1 * 6 < 1

    def test_frontier_monotone(self, mu_cov):
        mu, cov = mu_cov
        f = O.efficient_frontier(mu, cov, n_points=10, max_weight=0.5)
        assert len(f) >= 3
        assert f["ret"].is_monotonic_increasing
        assert f["vol"].is_monotonic_increasing


class TestShares:
    def test_never_exceeds_amount(self):
        w = pd.Series([0.5, 0.5], index=["A", "B"])
        prices = pd.Series([500.0, 1234.5], index=["A", "B"])
        df = O.shares_to_buy(w, prices, amount=100_000)
        assert df.attrs["total_cost"] <= 100_000
        assert df.attrs["leftover_cash"] >= 0
        assert (df["shares"] == df["shares"].astype(int)).all()

    def test_expensive_stock_buys_none(self):
        w = pd.Series([1.0], index=["A"])
        prices = pd.Series([1e9], index=["A"])
        df = O.shares_to_buy(w, prices, amount=10_000)
        assert df.iloc[0]["shares"] == 0
