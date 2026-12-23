"""Portfolio optimisation for NEPSE stocks.

* Ledoit-Wolf shrinkage covariance (constant-correlation target).
* Long-only weights, fully invested, optional max weight per stock.
* Min-volatility, max-Sharpe and equal-weight portfolios + efficient frontier.
* Whole-share purchase planning with Nepali brokerage/SEBON/DP charges.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

TRADING_DAYS = 252


# --------------------------------------------------------------------------
# returns and covariance
# --------------------------------------------------------------------------
def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple daily returns from a date x symbol price matrix.

    No filling: a symbol that did not trade keeps NaN on that date.
    """
    return prices.pct_change(fill_method=None).iloc[1:]


def complete_case_returns(returns: pd.DataFrame, min_days: int = 60
                          ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop symbols with < min_days observations and keep dates where every
    remaining symbol has a return (listwise deletion).

    Returns (returns_aligned, per_symbol_counts).
    """
    counts = returns.notna().sum().rename("obs").to_frame()
    keep = counts.index[counts["obs"] >= min_days]
    r = returns[keep].dropna(how="any")
    counts["used"] = counts.index.isin(keep)
    return r, counts


def ledoit_wolf_cov(returns: pd.DataFrame) -> np.ndarray:
    """Ledoit-Wolf shrinkage of the sample covariance toward the
    constant-correlation target (LW 2004, shrinkage formula as in sklearn).

    Returns the N x N shrunk covariance matrix (daily units).
    """
    X = returns.dropna().to_numpy(dtype=float)
    T, N = X.shape
    if T < 2 or N == 1:
        return np.cov(X, rowvar=False).reshape(N, N)

    X = X - X.mean(axis=0)
    S = (X.T @ X) / T
    var = np.diag(S).copy()
    std = np.sqrt(var)
    # average off-diagonal correlation
    corr = S / np.outer(std, std)
    r_bar = (corr.sum() - N) / (N * (N - 1))
    F = r_bar * np.outer(std, std)
    np.fill_diagonal(F, var)

    # pi_hat: sum of asymptotic variances of S entries
    X2 = X ** 2
    pi_mat = (X2.T @ X2) / T - S ** 2
    pi_hat = pi_mat.sum()

    # rho_hat: sum of asymptotic covariances between S and F
    theta = (X ** 3).T @ X / T          # theta_ij = mean(x_i^3 * x_j)
    rho_hat = np.trace(theta)
    for i in range(N):
        for j in range(N):
            if i != j:
                rho_hat += (r_bar / 2) * np.sqrt(var[j] / var[i]) * theta[i, j]

    gamma = ((S - F) ** 2).sum()
    kappa = 1.0 if gamma == 0 else max(0.0, min(1.0, (pi_hat - rho_hat) / gamma / T))
    return kappa * F + (1 - kappa) * S


def annualize(returns: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Annualised mean returns and covariance for the given daily returns."""
    mu = returns.mean().to_numpy() * TRADING_DAYS
    cov_daily = ledoit_wolf_cov(returns)
    return mu, cov_daily * TRADING_DAYS


# --------------------------------------------------------------------------
# optimisers
# --------------------------------------------------------------------------
def equal_weights(n: int) -> np.ndarray:
    return np.full(n, 1.0 / n)


def _setup(n: int, max_weight: float):
    if max_weight * n < 1.0 - 1e-12:
        raise ValueError(
            f"max weight {max_weight:.0%} x {n} stocks cannot reach 100%")
    w0 = np.full(n, 1.0 / n)
    bounds = [(0.0, max_weight)] * n
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    return w0, bounds, cons


def min_volatility(cov: np.ndarray, max_weight: float = 0.25) -> np.ndarray:
    """Long-only minimum-variance weights."""
    n = cov.shape[0]
    w0, bounds, cons = _setup(n, max_weight)
    res = minimize(lambda w: w @ cov @ w, w0, method="SLSQP", bounds=bounds,
                   constraints=cons, options={"maxiter": 500, "ftol": 1e-12})
    if not res.success:
        raise RuntimeError(f"optimiser failed: {res.message}")
    return _clean(res.x)


def max_sharpe(mu: np.ndarray, cov: np.ndarray, rf: float,
               max_weight: float = 0.25) -> np.ndarray:
    """Long-only maximum Sharpe ratio weights (rf annual, e.g. 0.06)."""
    n = cov.shape[0]
    w0, bounds, cons = _setup(n, max_weight)

    def neg_sharpe(w: np.ndarray) -> float:
        vol = np.sqrt(w @ cov @ w)
        return -(w @ mu - rf) / vol if vol > 0 else 1e9

    res = minimize(neg_sharpe, w0, method="SLSQP", bounds=bounds,
                   constraints=cons, options={"maxiter": 500, "ftol": 1e-12})
    if not res.success:
        raise RuntimeError(f"optimiser failed: {res.message}")
    return _clean(res.x)


def _clean(w: np.ndarray) -> np.ndarray:
    w = np.clip(w, 0.0, None)
    return w / w.sum()


def efficient_frontier(mu: np.ndarray, cov: np.ndarray, n_points: int = 25,
                       max_weight: float = 0.25) -> pd.DataFrame:
    """Min-volatility portfolio for a sweep of target returns."""
    n = cov.shape[0]
    w0, bounds, cons = _setup(n, max_weight)
    lo = float(min_volatility(cov, max_weight) @ mu)
    targets = np.linspace(lo, float(mu.max() * 0.999), n_points)
    rows = []
    for target in targets:
        cons_t = cons + [{"type": "eq", "fun": lambda w, t=target: w @ mu - t}]
        res = minimize(lambda w: w @ cov @ w, w0, method="SLSQP",
                       bounds=bounds, constraints=cons_t,
                       options={"maxiter": 300, "ftol": 1e-10})
        if res.success:
            w = _clean(res.x)
            rows.append({
                "target_return": target,
                "ret": float(w @ mu),
                "vol": float(np.sqrt(w @ cov @ w)),
            })
    df = pd.DataFrame(rows).drop_duplicates(subset="vol").sort_values("vol")
    return df.reset_index(drop=True)


def portfolio_stats(w: np.ndarray, mu: np.ndarray, cov: np.ndarray,
                    rf: float) -> dict:
    """Annual return, volatility, Sharpe for weights w (rf annual)."""
    ret = float(w @ mu)
    vol = float(np.sqrt(w @ cov @ w))
    return {"ret": ret, "vol": vol,
            "sharpe": (ret - rf) / vol if vol > 0 else np.nan}


# --------------------------------------------------------------------------
# whole-share purchase planning
# --------------------------------------------------------------------------
def shares_to_buy(weights: pd.Series, prices: pd.Series, amount: float,
                  brokerage_pct: float = 0.36, sebon_pct: float = 0.015,
                  dp_charge: float = 25.0) -> pd.DataFrame:
    """Whole shares per symbol for a target allocation of ``amount`` NPR.

    Buys greedily by target value; each purchase costs
    shares * price * (1 + brokerage + sebon). A DP charge is assumed on the
    total buy. Leftover cash is reported, not re-invested.
    """
    fee_rate = 1.0 + (brokerage_pct + sebon_pct) / 100.0
    rows = []
    spent = 0.0
    for sym in weights.index:
        budget = weights[sym] * amount
        price = float(prices[sym])
        shares = int(max(0, np.floor(budget / (price * fee_rate))))
        cost = shares * price * fee_rate
        spent += cost
        rows.append({"symbol": sym, "weight": weights[sym],
                     "price": price, "shares": shares, "cost": cost})
    df = pd.DataFrame(rows)
    leftover = amount - spent - dp_charge
    df.attrs["leftover_cash"] = leftover
    df.attrs["total_cost"] = spent + dp_charge
    return df
