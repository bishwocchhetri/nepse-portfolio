"""Walk-forward backtesting with quarterly rebalancing and costs.

Rules
-----
* Weights at each rebalance date are chosen from data strictly *before*
  that date (expanding window, minimum history enforced).
* Rebalances happen on the last trading day of each quarter.
* Costs are charged on turnover at each rebalance
  (brokerage + SEBON + DP + tax expressed as one editable % ).
* A symbol that stops trading keeps its last price for valuation
  ("frozen"), so delisted/merged stocks stay in the history instead of
  vanishing - avoiding survivorship bias in past universes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import optim as O


def rebalance_dates(index: pd.DatetimeIndex, freq: str = "QE") -> pd.DatetimeIndex:
    """Last available trading day of each quarter in the index."""
    period = "Q" if freq.upper().startswith("Q") else freq
    s = pd.Series(index=index, data=index)
    return pd.DatetimeIndex(s.groupby(index.to_period(period)).max().values)


def _valuation_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Prices for portfolio valuation: last observed price carried forward.

    This does not invent prices - a holding does not disappear because it
    did not trade; its last traded price is used until a new one appears.
    """
    return prices.ffill()


def _forward_returns(prices: pd.DataFrame) -> pd.DataFrame:
    v = _valuation_prices(prices)
    return v.pct_change().fillna(0.0)


def walk_forward(
    prices: pd.DataFrame,
    method: str = "min_vol",
    min_history: int = O.TRADING_DAYS,
    max_weight: float = 0.25,
    rf: float = 0.06,
    cost_pct: float = 0.5,
    window: str | None = None,
) -> dict:
    """Run one walk-forward backtest.

    Parameters
    ----------
    prices   : date x symbol close (adjusted) matrix
    method   : 'min_vol' | 'max_sharpe' | 'equal'
    min_history : trading days required before the first rebalance
    window   : None = expanding window; or an int number of days for a
               rolling window

    Returns dict with equity curve (after costs), weights history, turnover,
    and stats.
    """
    rets = _forward_returns(prices)
    if len(prices.index) < min_history:
        raise ValueError(
            f"need at least {min_history} trading days of history, "
            f"got {len(prices.index)}")
    rdates = rebalance_dates(prices.index)
    rdates = rdates[rdates >= prices.index[min_history - 1]]
    if len(rdates) < 2:
        raise ValueError("not enough history for a walk-forward backtest")

    weights_hist: dict[pd.Timestamp, pd.Series] = {}
    prev_w: pd.Series | None = None
    equity = [1.0]
    curve_idx = [rdates[0]]
    costs_total = 0.0
    turnovers: list[float] = []

    for k, t in enumerate(rdates[:-1]):
        hist_end = prices.index.get_loc(t)
        start = 0 if window is None else max(0, hist_end - window)
        hist = prices.iloc[start:hist_end]          # strictly before t
        rets_hist = O.daily_returns(hist)
        r_aligned, _ = O.complete_case_returns(rets_hist, min_days=60)
        if r_aligned.shape[0] < 60 or r_aligned.shape[1] < 2:
            continue
        mu, cov = O.annualize(r_aligned)
        symbols = r_aligned.columns
        try:
            if method == "min_vol":
                w = O.min_volatility(cov, max_weight)
            elif method == "max_sharpe":
                w = O.max_sharpe(mu, cov, rf, max_weight)
            else:
                w = O.equal_weights(len(symbols))
        except (RuntimeError, ValueError):
            continue
        w_series = pd.Series(w, index=symbols)
        weights_hist[t] = w_series

        # costs on turnover (first rebalance buys from cash -> full turnover)
        turnover = 1.0 if prev_w is None else float(
            (w_series.reindex(prev_w.index.union(w_series.index))
             .fillna(0) - prev_w.reindex(prev_w.index.union(w_series.index))
             .fillna(0)).abs().sum() / 2 * 2)  # one-way sum
        turnovers.append(turnover)
        cost = turnover * cost_pct / 100.0
        costs_total += cost

        # hold until next rebalance
        nxt = rdates[k + 1]
        seg = rets.loc[(rets.index > t) & (rets.index <= nxt), symbols]
        port_ret = (1 + seg @ w_series.values)
        port_ret.iloc[0] *= (1 - cost)
        for dt, r in port_ret.items():
            equity.append(equity[-1] * r)
            curve_idx.append(dt)
        prev_w = w_series

    curve = pd.Series(equity[1:], index=pd.DatetimeIndex(curve_idx[1:]),
                      name=method)
    daily = curve.pct_change().dropna()
    stats = {
        "method": method,
        "total_return": curve.iloc[-1] - 1,
        "annual_return": (curve.iloc[-1] ** (O.TRADING_DAYS / len(curve)) - 1),
        "annual_vol": daily.std() * np.sqrt(O.TRADING_DAYS),
        "sharpe": ((curve.iloc[-1] ** (O.TRADING_DAYS / len(curve)) - 1) - rf)
        / (daily.std() * np.sqrt(O.TRADING_DAYS)),
        "max_drawdown": float((curve / curve.cummax() - 1).min()),
        "rebalances": len(weights_hist),
        "total_costs": costs_total,
    }
    return {"curve": curve, "weights": weights_hist, "stats": stats,
            "turnover": turnovers}


def compare_methods(prices: pd.DataFrame, methods=("min_vol", "max_sharpe", "equal"),
                    **kwargs) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run several methods on the same universe; returns (curves, stats)."""
    curves, stats = {}, []
    for m in methods:
        try:
            res = walk_forward(prices, method=m, **kwargs)
        except ValueError:
            continue
        curves[m] = res["curve"]
        stats.append(res["stats"])
    return pd.DataFrame(curves), pd.DataFrame(stats)
