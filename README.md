# NEPSE Portfolio Lab

Portfolio optimisation for Nepal Stock Exchange (NEPSE) stocks: data cleaning,
minimum-volatility / maximum-Sharpe / equal-weight portfolios, efficient
frontier, correlation heatmap, purchase planning in whole shares with Nepali
fees, and walk-forward backtests with quarterly rebalancing and costs.

**Educational tool only - this is not investment advice.** Past NEPSE prices
do not predict future returns.

## Live

- App (Render): https://nepse-portfolio-lab.onrender.com
- Landing page (Vercel): https://nepse-portfolio-landing-g9gba0jfn-bishwo.vercel.app
- Code (GitHub): https://github.com/bishwocchhetri/nepse-portfolio

The Render free plan sleeps when idle - the first visit can take ~30-60 s to wake.

## Quick start

```bash
pip install -r requirements.txt
streamlit run app.py
```

Requires Python 3.10+ (tested with 3.15 locally, 3.12 in CI).

## Project layout

```
app.py                 Streamlit entry point (thin)
src/data.py            loading, OHLC validation, >15% drop flagging,
                       corporate-action matching and back-adjustment
src/optim.py           Ledoit-Wolf shrinkage covariance, min-vol / max-Sharpe,
                       efficient frontier, whole-share purchase planner
src/backtest.py        walk-forward backtest, quarterly rebalancing, costs
src/ui.py              all Streamlit widgets, charts and tables
scripts/clean_data.py  runs the cleaning pipeline and writes the reports
scripts/fetch_sharesansar.py  scrapes dividend history (book-closure dates)
data/                  price data and reports (see below)
tests/                 pytest suite for data, optim and backtest
```

## Data pipeline

Input: `data/nepse_companies_clean.csv` - 319k rows, 327 listed companies,
2020-01-01 to the latest session, from the open
[binayabaral/nepal-market-data](https://github.com/binayabaral/nepal-market-data)
mirror of NEPSE end-of-day data. It refreshes daily: the `update-data`
GitHub Action runs `scripts/update_prices.py` every trading day, which
rebuilds the panel, fetches dividends for recently-dropping symbols, re-runs
the cleaning pipeline and commits the result (Render redeploys on push).

`scripts/clean_data.py` produces:

- `data/invalid_ohlc_rows.csv` - 238 rows with high < low, open/close outside
  the day's range, or zero prices (2 rows). Returns use **close only**, so these
  rows stay in the panel but are listed for transparency.
- `data/drops_report.csv` - every one-day fall below -15%, matched against
  dividend records (ShareSansar, with book-closure dates) and right-share
  records within a +/-10-day window around the ex-date. Drops whose observed
  fall is close to the theoretical ex-price drop are **confirmed** and
  **back-adjusted**; the rest stay **unexplained**, unadjusted, and are listed
  in the app's Data quality tab (counts change as data refreshes).
- `data/clean_prices.csv` - the panel plus `close_adj` (back-adjusted close,
  original `close` untouched).

Rules: no invented prices on non-trading days; returns are computed on each
symbol's own trading calendar; one corporate event adjusts a series at most
once.

## Single-stock analysis

The app has two modes. **Single stock** analyses one scrip on whatever history
the window holds - no 250-day rule, no multi-stock requirement - with KPIs
(annual return, volatility, Sharpe, max drawdown, VaR 95%), candlestick,
cumulative return, drawdown and return distribution charts, plus CSV download.

## Optimisation

- Covariance: **Ledoit-Wolf shrinkage** toward a constant-correlation target.
- Long-only weights summing to 100%, optional maximum weight per stock
  (default 25%). Infeasible caps (max x n < 100%) are rejected with a message.
- Efficient frontier by minimising variance over a sweep of target returns.
- Purchase plan: whole shares, brokerage, SEBON fee and DP charge editable;
  leftover cash is reported, never force-invested.
- Stocks with fewer than the **minimum trading days** (editable, default 250)
  inside the selected window are excluded from portfolio optimisation, with
  the reason shown. Stocks trading on far fewer days than the rest trigger
  a low-liquidity warning.

## Backtest

- Walk-forward: weights at each quarterly rebalance use **only data before**
  that date (expanding window by default, optional rolling 3-year window),
  at least 250 trading days of history.
- Costs are charged on turnover at every rebalance (editable %).
- Symbols that stop trading keep their last price for valuation, so
  delisted/merged stocks stay in historical tests instead of vanishing
  (survivorship bias).
- Compared against equal weights on the same dates.

## Tests

```bash
python -m pytest tests -q
```

28 tests cover OHLC validation, drop flagging without price filling,
corporate-action matching/adjustment, shrinkage covariance properties,
optimiser constraints, no-lookahead in the backtest (perturbing future prices
must not change past weights), cost effects and symbols that stop trading.

## Deploy

- **Render** (runs the Streamlit app): `render.yaml` is included - create a
  Render Blueprint from the repo, or a Web Service with
  `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`.
- **Vercel** (cannot run Streamlit - it is a serverless platform for
  static/JS apps): `landing/` holds a static landing page you can deploy to
  Vercel (set the project root to `landing/`). The Streamlit app itself must
  live on Render (or Streamlit Community Cloud).
- **GitHub**: push this repo; `.github/workflows/tests.yml` runs the test
  suite on every push and pull request.

## Limitations

- **Survivorship in the app's default universe.** The clean file only holds
  companies still listed today. The backtest code keeps symbols that stop
  trading, but to include merged banks you must feed it a panel that still
  contains them (e.g. `nepse_stocks_all_2020_2026.csv`); the shipped app data
  does not.
- **Unadjusted for unexplained drops.** 19 large one-day falls remain
  unadjusted; long-run returns across those events are distorted.
- **Bonus vs. cash.** Only bonus shares and rights are adjusted, not cash
  dividends (price return, not total return).
- **Thin trading.** On days a stock does not trade there is no price; the
  backtest carries the last price forward for valuation (returns of 0), and
  the optimiser uses only dates where all selected stocks traded. Illiquid
  stocks can therefore look artificially low-volatility.
- **Fees approximated.** Brokerage tiers, SEBON fee, DP charge and taxes are
  modelled as flat percentages of traded value.
- **History is short.** 2020-2026 includes the 2020 crash, the 2021 bubble and
  its collapse - six years is a small sample for covariance estimation.
- **No shorting, no leverage**; NEPSE circuit limits and liquidity caps are
  not modelled.
- Data may contain exchange errors (238 inconsistent OHLC rows were found).

## Data sources and licences

- Prices: NEPSE end-of-day data via the MIT-licensed
  [binayabaral/nepal-market-data](https://github.com/binayabaral/nepal-market-data).
- Dividend / right-share records: ShareSansar company pages and the open
  [bikakhilesh/dividend-history](https://github.com/bikakhilesh/dividend-history) repository.
- NEPSE publishes market data free to browse; commercial redistribution may
  require a licence from NEPSE.
