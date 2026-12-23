"""Streamlit UI for the NEPSE portfolio lab.

All widgets, charts and tables live here; app.py is the thin entry point.
Charts use st.echarts_chart (native ECharts in Streamlit >= 1.57).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import backtest as B
import data as D
import optim as O

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DISCLAIMER = ("Educational tool only - this is not investment advice. "
              "Past NEPSE prices do not predict future returns.")
PERCENT = "percent"


# --------------------------------------------------------------------------
# cached loaders
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_prices() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "clean_prices.csv", parse_dates=["published_date"])


@st.cache_data(show_spinner=False)
def load_reports() -> tuple[pd.DataFrame, pd.DataFrame]:
    drops = pd.read_csv(DATA_DIR / "drops_report.csv",
                        parse_dates=["published_date", "event_date"])
    invalid = pd.read_csv(DATA_DIR / "invalid_ohlc_rows.csv",
                          parse_dates=["published_date"])
    return drops, invalid


@st.cache_data(show_spinner=False)
def run_backtest(prices: pd.DataFrame, method: str, max_weight: float, rf: float,
                 cost_pct: float, window: int | None) -> dict:
    return B.walk_forward(prices, method=method, min_history=O.TRADING_DAYS,
                          max_weight=max_weight, rf=rf, cost_pct=cost_pct,
                          window=window)


# --------------------------------------------------------------------------
# chart helpers (ECharts option builders)
# --------------------------------------------------------------------------
def multi_line_option(df: pd.DataFrame, x_col: str = "date",
                      value_fmt: str | None = PERCENT,
                      y_name: str = "") -> dict:
    """Wide df: one x column + one column per series."""
    series = [
        {"type": "line", "name": col, "showSymbol": False,
         "encode": {"x": x_col, "y": col}}
        for col in df.columns if col != x_col
    ]
    tooltip = {"trigger": "axis"}
    if value_fmt:
        tooltip["valueFormatter"] = value_fmt
    return {
        "tooltip": tooltip,
        "legend": {},
        "dataset": {"source": df.reset_index(drop=True)},
        "xAxis": {"type": "time" if pd.api.types.is_datetime64_any_dtype(df[x_col])
                  else "category"},
        "yAxis": {"type": "value", "name": y_name,
                  **({"axisLabel": {"formatter": value_fmt}} if value_fmt else {})},
        "series": series,
    }


def drawdown_option(df: pd.DataFrame) -> dict:
    opt = multi_line_option(df, y_name="Drawdown")
    for s in opt["series"]:
        s["areaStyle"] = {"opacity": 0.15}
    return opt


def weights_option(w: pd.Series, title: str) -> dict:
    wdf = (pd.DataFrame({"symbol": w.index, "weight": w.to_numpy()})
           .sort_values("weight"))
    return {
        "tooltip": {"valueFormatter": PERCENT},
        "dataset": {"source": wdf},
        "xAxis": {"type": "value", "axisLabel": {"formatter": PERCENT}},
        "yAxis": {"type": "category"},
        "series": [{
            "type": "bar", "name": title,
            "encode": {"x": "weight", "y": "symbol"},
            "label": {"show": True, "formatter": PERCENT},
        }],
    }


def frontier_option(frontier: pd.DataFrame, points: dict[str, tuple[float, float]]) -> dict:
    mark = [{"name": name, "coord": [float(v), float(r)]}
            for name, (v, r) in points.items()]
    return {
        "tooltip": {"valueFormatter": PERCENT},
        "dataset": {"source": frontier[["vol", "ret"]]},
        "xAxis": {"type": "value", "name": "Volatility",
                  "axisLabel": {"formatter": PERCENT}},
        "yAxis": {"type": "value", "name": "Expected return",
                  "axisLabel": {"formatter": PERCENT}},
        "series": [{
            "type": "line", "name": "Efficient frontier", "showSymbol": False,
            "encode": {"x": "vol", "y": "ret"},
            "markPoint": {"symbolSize": 55, "data": mark},
        }],
    }


def corr_option(corr: pd.DataFrame) -> dict:
    n = len(corr.columns)
    labels = corr.columns.tolist()
    cells = [[int(j), int(i), round(float(corr.iloc[i, j]), 4)]
             for i in range(n) for j in range(n)]
    return {
        "tooltip": {},
        "xAxis": {"type": "category", "data": labels},
        "yAxis": {"type": "category", "data": labels},
        "visualMap": {"min": -1, "max": 1, "calculable": True,
                      "orient": "horizontal", "left": "center", "bottom": 0,
                      "inRange": {"color": ["#2166ac", "#f7f7f7", "#b2182b"]}},
        "series": [{"type": "heatmap", "data": cells,
                    "label": {"show": n <= 10}}],
    }


# --------------------------------------------------------------------------
# small utilities
# --------------------------------------------------------------------------
def fmt_pct(x: float) -> str:
    return f"{x:.1%}" if pd.notna(x) else "-"


def latest_prices(prices: pd.DataFrame, symbols: list[str]) -> pd.Series:
    last = (prices[prices["symbol"].isin(symbols)]
            .sort_values("published_date").groupby("symbol").tail(1))
    return last.set_index("symbol")["close_adj"]


def portfolio_curves(rets: pd.DataFrame, weight_sets: dict[str, pd.Series]) -> pd.DataFrame:
    out = {}
    for name, w in weight_sets.items():
        r = rets[w.index].fillna(0.0) @ w.to_numpy()
        out[name] = (1 + r).cumprod()
    df = pd.DataFrame(out)
    df.index.name = "date"
    return df


def drawdowns(curves: pd.DataFrame) -> pd.DataFrame:
    return curves / curves.cummax() - 1


# --------------------------------------------------------------------------
# main page
# --------------------------------------------------------------------------
def render() -> None:
    prices = load_prices()
    drops, invalid = load_reports()
    all_symbols = sorted(prices["symbol"].unique())
    min_date = prices["published_date"].min().date()
    max_date = prices["published_date"].max().date()

    st.title("NEPSE portfolio lab", anchor=False)
    st.caption(DISCLAIMER)

    # ---------------- sidebar inputs ----------------
    with st.sidebar:
        st.header("Inputs", divider=True)
        default_syms = (prices.groupby("symbol").size().sort_values(ascending=False)
                        .index[:6].tolist())
        selected = st.multiselect(
            "Stocks (3-15)", all_symbols, default=default_syms,
            max_selections=15, help="Pick between 3 and 15 NEPSE symbols.")
        date_range = st.date_input(
            "Date range", value=(pd.Timestamp("2023-01-01").date(), max_date),
            min_value=min_date, max_value=max_date)
        amount = st.number_input("Investment amount (NPR)", min_value=1_000.0,
                                 value=100_000.0, step=10_000.0)
        max_w_pct = st.slider("Maximum weight per stock (%)", 5, 100, 25, step=5)

        st.subheader("Market and fees")
        rf = st.number_input("Risk-free rate (% p.a.)", min_value=0.0, value=6.0,
                             step=0.5) / 100
        brokerage = st.number_input("Brokerage (%)", min_value=0.0, value=0.36,
                                    step=0.01, format="%.3f")
        sebon = st.number_input("SEBON fee (%)", min_value=0.0, value=0.015,
                                step=0.001, format="%.3f")
        dp_charge = st.number_input("DP charge (NPR)", min_value=0.0, value=25.0)
        cost_pct = st.number_input(
            "Backtest cost per traded value (%)", min_value=0.0, value=0.5,
            step=0.1,
            help="Brokerage + SEBON + DP + tax, charged on turnover at each "
                 "quarterly rebalance.")

    # ---------------- validation ----------------
    if not (3 <= len(selected) <= 15):
        st.info("Select between 3 and 15 stocks in the sidebar to start.")
        st.stop()
    if not (isinstance(date_range, tuple) and len(date_range) == 2):
        st.info("Choose a start and end date.")
        st.stop()

    start, end = (pd.Timestamp(d) for d in date_range)
    max_weight = max_w_pct / 100

    window = prices[(prices["symbol"].isin(selected)) &
                    (prices["published_date"] >= start) &
                    (prices["published_date"] <= end)]

    # liquidity rule: at least 250 trading days inside the window
    counts = window.groupby("symbol").size()
    short = counts[counts < O.TRADING_DAYS]
    kept = counts[counts >= O.TRADING_DAYS].index.tolist()
    if len(short):
        with st.expander(f"{len(short)} stock(s) excluded: fewer than 250 "
                         f"trading days in the selected window", icon=":material/filter_alt:"):
            st.caption("A stock needs at least 250 trading days inside the window "
                       "for a meaningful covariance and return estimate. "
                       "Widen the date range or drop these symbols:")
            st.dataframe(short.rename("trading days").to_frame(),
                         alt="Excluded stocks and their trading-day counts")
    if len(kept) < 2:
        st.error("Fewer than 2 stocks remain after the liquidity filter. "
                 "Select a longer date range or more liquid stocks.")
        st.stop()

    mat = D.price_matrix(window, kept, column="close_adj")
    rets = O.daily_returns(mat)
    aligned, per_symbol = O.complete_case_returns(rets, min_days=60)
    if aligned.shape[0] < 60 or aligned.shape[1] < 2:
        st.error("Too few common trading days across the selected stocks "
                 f"({aligned.shape[0]}). Try stocks that trade on similar days or "
                 "a different date range.")
        st.stop()

    thin = per_symbol[(per_symbol["used"]) &
                      (per_symbol["obs"] < aligned.shape[0] * 0.8)]
    if len(thin):
        st.warning(f"Low liquidity: {', '.join(thin.index)} traded on many fewer "
                   "days than the rest - their prices are stale on some dates.",
                   icon=":material/water_drop:")

    mu, cov = O.annualize(aligned)
    symbols = aligned.columns.tolist()
    n = len(symbols)

    weights: dict[str, pd.Series] = {}
    try:
        weights["Min volatility"] = pd.Series(O.min_volatility(cov, max_weight), index=symbols)
        weights["Max Sharpe"] = pd.Series(O.max_sharpe(mu, cov, rf, max_weight), index=symbols)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    weights["Equal weight"] = pd.Series(O.equal_weights(n), index=symbols)
    stats = {name: O.portfolio_stats(w.to_numpy(), mu, cov, rf)
             for name, w in weights.items()}

    # ---------------- KPI row ----------------
    with st.container(horizontal=True):
        st.metric("Stocks optimised", str(n), border=True)
        st.metric("Common trading days", f"{aligned.shape[0]:,}", border=True)
        st.metric("Window", f"{start:%Y-%m-%d} to {end:%Y-%m-%d}", border=True)
        best = max(stats, key=lambda k: stats[k]["sharpe"])
        st.metric("Best Sharpe", f"{stats[best]['sharpe']:.2f}", best, border=True)

    tab_opt, tab_charts, tab_bt, tab_dq = st.tabs(
        ["Optimise", "Charts", "Backtest", "Data quality"])

    # ---------------- optimise tab ----------------
    with tab_opt:
        st.subheader("Portfolio comparison", divider=True)
        cmp = pd.DataFrame([
            {"Portfolio": name, "Expected return": s["ret"],
             "Volatility": s["vol"], "Sharpe": s["sharpe"]}
            for name, s in stats.items()
        ])
        st.dataframe(
            cmp, hide_index=True,
            column_config={
                "Expected return": st.column_config.NumberColumn(format=PERCENT),
                "Volatility": st.column_config.NumberColumn(format=PERCENT),
                "Sharpe": st.column_config.NumberColumn(format="%.2f"),
            },
            alt="Expected return, volatility and Sharpe ratio per portfolio")

        st.subheader("Weights and purchase plan", divider=True)
        method = st.segmented_control("Portfolio", list(weights), default="Min volatility",
                                      required=True, key="method_select")
        w = weights[method]
        px = latest_prices(prices, symbols)
        plan = O.shares_to_buy(w, px, amount, brokerage_pct=brokerage,
                               sebon_pct=sebon, dp_charge=dp_charge)
        c1, c2 = st.columns([3, 2], gap="medium")
        with c1:
            display = plan.assign(
                invested=plan["shares"] * plan["price"])
            st.dataframe(
                display, hide_index=True,
                column_config={
                    "symbol": st.column_config.TextColumn("Symbol", pinned=True),
                    "weight": st.column_config.NumberColumn("Target weight", format=PERCENT),
                    "price": st.column_config.NumberColumn("Price (NPR)", format="%.2f"),
                    "shares": st.column_config.NumberColumn("Shares", format="%d"),
                    "cost": st.column_config.NumberColumn("Cost incl. fees", format="%.2f"),
                },
                alt="Whole shares to buy per stock for the selected portfolio")
        with c2:
            st.metric("Invested (incl. fees)",
                      f"NPR {plan.attrs['total_cost']:,.0f}", border=True)
            st.metric("Leftover cash",
                      f"NPR {max(plan.attrs['leftover_cash'], 0):,.0f}", border=True)
            st.caption(f"Assumes {brokerage}% brokerage, {sebon}% SEBON and "
                       f"NPR {dp_charge:.0f} DP charge. Whole shares only.")

    # ---------------- charts tab ----------------
    with tab_charts:
        frontier = O.efficient_frontier(mu, cov, n_points=25, max_weight=max_weight)
        points = {name: (s["vol"], s["ret"]) for name, s in stats.items()}
        with st.card("Efficient frontier", icon=":material/scatter_plot:",
                     caption="Annualised, from the shrinkage covariance"):
            st.echarts_chart(frontier_option(frontier, points),
                             alt="Efficient frontier with min-volatility, "
                                 "max-Sharpe and equal-weight portfolios marked")

        method_chart = st.segmented_control(
            "Weights to chart", list(weights), default="Min volatility", required=True,
            key="weights_chart_method")
        with st.card(f"Weight allocation - {method_chart}", icon=":material/bar_chart:"):
            st.echarts_chart(weights_option(weights[method_chart], method_chart),
                             height=60 + 22 * n,
                             alt=f"Bar chart of portfolio weights for {method_chart}")

        with st.card("Correlation heatmap", icon=":material/grid_on:",
                     caption="Daily returns over the window"):
            st.echarts_chart(corr_option(aligned.corr()),
                             alt="Heatmap of pairwise correlations between the selected stocks")

        curves = portfolio_curves(aligned, weights)
        curve_df = curves.reset_index()
        with st.card("Cumulative return", icon=":material/trending_up:",
                     caption="Static weights, daily rebalanced, no costs"):
            st.echarts_chart(multi_line_option(curve_df, y_name="Growth of NPR 1"),
                             alt="Cumulative portfolio growth for the three weighting schemes")
        dd_df = drawdowns(curves).reset_index()
        with st.card("Drawdown", icon=":material/trending_down:"):
            st.echarts_chart(drawdown_option(dd_df),
                             alt="Drawdown from the running peak for the three weighting schemes")

    # ---------------- backtest tab ----------------
    with tab_bt:
        st.subheader("Walk-forward backtest", divider=True)
        st.caption("Weights are chosen on past data only, rebalanced quarterly, "
                   "and charged costs on turnover. The first rebalance needs "
                   "250 trading days of history.")
        rolling = st.toggle("Rolling 3-year estimation window",
                            value=False, key="bt_rolling",
                            help="Off: expanding window. On: only the last 3 years "
                                 "before each rebalance are used.")
        if st.button("Run backtest", type="primary", icon=":material/play_arrow:",
                     key="bt_run"):
            st.session_state["bt_panel"] = D.price_matrix(window, kept, column="close_adj")
            st.session_state["bt_params"] = dict(
                max_weight=max_weight, rf=rf, cost_pct=cost_pct,
                window=756 if rolling else None)
        if "bt_panel" in st.session_state:
            panel = st.session_state["bt_panel"]
            params = st.session_state["bt_params"]
            curves_bt, stats_bt = {}, []
            for label, method in [("Min volatility", "min_vol"),
                                  ("Max Sharpe", "max_sharpe"),
                                  ("Equal weight", "equal")]:
                try:
                    res = run_backtest(panel, method, **params)
                except ValueError as exc:
                    st.warning(f"{label}: {exc}")
                    continue
                curves_bt[label] = res["curve"]
                stats_bt.append({"Portfolio": label, **res["stats"]})
            if curves_bt:
                bt_df = pd.DataFrame(curves_bt)
                bt_df.index.name = "date"
                st.echarts_chart(
                    multi_line_option(bt_df.reset_index()),
                    alt="Walk-forward equity curves after costs for the three strategies")
                stats_df = pd.DataFrame(stats_bt).drop(columns=["method"])
                st.dataframe(
                    stats_df, hide_index=True,
                    column_config={
                        "total_return": st.column_config.NumberColumn("Total return", format=PERCENT),
                        "annual_return": st.column_config.NumberColumn("Annual return", format=PERCENT),
                        "annual_vol": st.column_config.NumberColumn("Annual vol", format=PERCENT),
                        "sharpe": st.column_config.NumberColumn("Sharpe", format="%.2f"),
                        "max_drawdown": st.column_config.NumberColumn("Max drawdown", format=PERCENT),
                        "rebalances": st.column_config.NumberColumn("Rebalances", format="%d"),
                        "total_costs": st.column_config.NumberColumn("Total costs", format=PERCENT),
                    },
                    alt="Backtest statistics per strategy")
                st.caption("Costs are modelled as a flat percentage of traded value. "
                           "Prices are adjusted for confirmed corporate actions only. "
                           "Symbols that stopped trading keep their last price "
                           "in historical tests.")

    # ---------------- data quality tab ----------------
    with tab_dq:
        st.subheader("Data quality report", divider=True)
        n_conf = int((drops["status"] == "confirmed").sum())
        c1, c2, c3 = st.columns(3)
        c1.metric("Drops over 15% flagged", len(drops), border=True)
        c2.metric("Confirmed corporate actions", n_conf, border=True)
        c3.metric("Unexplained (unadjusted)", len(drops) - n_conf, border=True)
        st.caption("One-day falls below -15% were matched against bonus/right-share "
                   "records from ShareSansar. Confirmed events are back-adjusted in "
                   "close_adj; the rest are listed below and left unadjusted.")

        status_filter = st.pills("Show", ["confirmed", "unexplained", "all"],
                                 default="all", selection_mode="single",
                                 key="dq_status")
        show = drops if status_filter in ("all", None) else \
            drops[drops["status"].str.startswith(status_filter)]
        st.dataframe(
            show[["symbol", "published_date", "prev_close", "close", "ret",
                  "event", "event_date", "theoretical_drop", "status"]],
            hide_index=True,
            column_config={
                "ret": st.column_config.NumberColumn("Observed drop", format=PERCENT),
                "theoretical_drop": st.column_config.NumberColumn(
                    "Theoretical drop", format=PERCENT),
            },
            alt="Flagged one-day drops with corporate-action matching status")

        with st.expander(f"Invalid OHLC rows ({len(invalid)})", icon=":material/report:"):
            st.caption("Rows whose open/close fall outside the day's range or have "
                       "non-positive prices. Returns use close only, so these rows "
                       "stay in the panel but are listed for transparency.")
            st.dataframe(invalid, hide_index=True,
                         alt="Rows with inconsistent OHLC values")

        st.download_button(
            "Download cleaned prices (CSV)", icon=":material/download:",
            data=(DATA_DIR / "clean_prices.csv").read_bytes(),
            file_name="clean_prices.csv", mime="text/csv")

    st.divider()
    st.caption(DISCLAIMER)
