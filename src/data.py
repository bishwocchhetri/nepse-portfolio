"""Data loading, validation and corporate-action adjustment for NEPSE prices.

Design decisions
----------------
* Returns are computed from ``close`` only (per spec). Rows whose close is
  invalid are excluded from returns; other OHLC problems are reported but the
  row is kept because the close is what we use.
* Non-trading days are never filled with invented prices. Each symbol keeps
  its own trading calendar; returns are computed on consecutive trading rows.
* One-day falls over 15% are matched against dividend / right-share records
  (book-closure date within a window). A match is "confirmed" only when the
  observed drop is close to the theoretical ex-price drop. Confirmed events
  are back-adjusted; everything else is listed unadjusted in the report.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PRICE_COLS = ["open", "high", "low", "close"]
DROP_THRESHOLD = -0.15
MATCH_WINDOW_DAYS = 10
# a match is confirmed when |observed drop - theoretical drop| <= this
CONFIRM_TOLERANCE = 0.08


def load_prices(path: str | Path) -> pd.DataFrame:
    """Load the price CSV, parse dates and sort by symbol/date."""
    df = pd.read_csv(path, parse_dates=["published_date"])
    required = {"symbol", "published_date", *PRICE_COLS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    return df.sort_values(["symbol", "published_date"]).reset_index(drop=True)


def validate_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    """Return one row per invalid OHLC record with a reason string.

    Invalid means: a non-positive price, high < low, or open/close outside
    the [low, high] range. Reason strings are joined with ';'.
    """
    reasons = pd.DataFrame({"reason": ""}, index=df.index)
    for col in PRICE_COLS:
        bad = df[col] <= 0
        reasons.loc[bad, "reason"] += f"{col}<=0;"
    bad = df["high"] < df["low"]
    reasons.loc[bad, "reason"] += "high<low;"
    for col in ["open", "close"]:
        reasons.loc[df[col] > df["high"], "reason"] += f"{col}>high;"
        reasons.loc[df[col] < df["low"], "reason"] += f"{col}<low;"
    out = df[reasons["reason"] != ""].copy()
    out["reason"] = reasons.loc[out.index, "reason"].str.rstrip(";")
    return out[["symbol", "published_date", *PRICE_COLS, "reason"]]


def add_returns(df: pd.DataFrame) -> pd.DataFrame:
    """One-day simple returns on each symbol's own trading calendar.

    Rows with a non-positive close are dropped from the return series only.
    """
    df = df.copy()
    close = df["close"].where(df["close"] > 0)
    df["ret"] = close.groupby(df["symbol"]).pct_change()
    return df


def flag_drops(df: pd.DataFrame, threshold: float = DROP_THRESHOLD) -> pd.DataFrame:
    """One-day falls below ``threshold`` (e.g. -15%)."""
    out = df[df["ret"] < threshold].copy()
    out["prev_close"] = df.groupby("symbol")["close"].shift(1).loc[out.index]
    return out[["symbol", "published_date", "prev_close", "close", "ret"]]


def load_dividends(path: str | Path) -> pd.DataFrame:
    """Bonus/cash dividend records with a book-closure date.

    Expects the ShareSansar format scraped by scripts/fetch_sharesansar.py:
    columns bonus_share, cash_dividend, bookclose_date, symbol.
    """
    d = pd.read_csv(path)
    # values look like "2022-03-31 [Closed]" - keep the date, drop the marker
    d["bookclose_date"] = (d["bookclose_date"].astype(str)
                           .str.replace(r"\s*\[.*\]$", "", regex=True))
    d["Book Closure Date"] = pd.to_datetime(d["bookclose_date"], errors="coerce",
                                           format="mixed")
    d = d.dropna(subset=["Book Closure Date"])
    d["bonus_pct"] = pd.to_numeric(d["bonus_share"], errors="coerce").fillna(0.0)
    d["cash_pct"] = pd.to_numeric(d["cash_dividend"], errors="coerce").fillna(0.0)
    # multiple rows (cash + bonus announced separately) can share a closure date
    d = (d.groupby(["symbol", "Book Closure Date"], as_index=False)
           .agg(bonus_pct=("bonus_pct", "sum"), cash_pct=("cash_pct", "sum")))
    return d[d["bonus_pct"] > 0]


def load_rights(path: str | Path) -> pd.DataFrame:
    """Right share issues: ratio like '1:0.5', issue price, book closure."""
    r = pd.read_csv(path)
    r["Book Closure Date"] = pd.to_datetime(r["Book Closure Date"], errors="coerce")
    r = r.dropna(subset=["Book Closure Date"])

    def parse_ratio(x: str) -> float:
        try:
            base, extra = str(x).replace(",", ".").split(":")
            return float(extra) / float(base)
        except (ValueError, ZeroDivisionError):
            return np.nan

    r["right_ratio"] = r["Ratio"].map(parse_ratio)
    r["issue_price"] = pd.to_numeric(r["Price"], errors="coerce").fillna(100.0)
    r = r.dropna(subset=["right_ratio"])
    return r.rename(columns={"Symbol": "symbol"})[
        ["symbol", "Book Closure Date", "right_ratio", "issue_price"]]


def match_drops_to_actions(
    drops: pd.DataFrame,
    dividends: pd.DataFrame,
    rights: pd.DataFrame,
    window_days: int = MATCH_WINDOW_DAYS,
    tolerance: float = CONFIRM_TOLERANCE,
) -> pd.DataFrame:
    """Match each >15% drop to the nearest corporate action, if any.

    Theoretical ex-price factor for bonus only: 1 / (1 + b)
    For rights: (1 + r * issue_price / cum_price) / (1 + r)
    Confirmed when |observed drop - theoretical drop| <= tolerance.
    """
    out = drops.copy().reset_index(drop=True)
    out["event"] = ""
    out["event_date"] = pd.NaT
    out["theoretical_drop"] = np.nan
    out["status"] = "unexplained"

    div_by_sym = {s: g for s, g in dividends.groupby("symbol")}
    rts_by_sym = {s: g for s, g in rights.groupby("symbol")}

    for i, row in out.iterrows():
        best = None  # (distance, date, label, theoretical drop)
        for label, table in (("bonus", div_by_sym.get(row.symbol)),
                             ("rights", rts_by_sym.get(row.symbol))):
            if table is None:
                continue
            near = table[(table["Book Closure Date"] - row.published_date).abs()
                         <= pd.Timedelta(days=window_days)]
            for _, ev in near.iterrows():
                if label == "bonus":
                    factor = 1.0 / (1.0 + ev.bonus_pct / 100.0)
                    desc = f"bonus {ev.bonus_pct:g}%"
                    if ev.cash_pct > 0:
                        desc += f" + cash {ev.cash_pct:g}%"
                else:
                    r = ev.right_ratio
                    factor = (1.0 + r * ev.issue_price / row.prev_close) / (1.0 + r)
                    desc = f"rights 1:{r:g} @ {ev.issue_price:g}"
                theo = factor - 1.0
                dist = abs((ev["Book Closure Date"] - row.published_date).days)
                if best is None or dist < best[0]:
                    best = (dist, ev["Book Closure Date"], desc, theo)

        if best is not None:
            _, ev_date, desc, theo = best
            out.loc[i, "event"] = desc
            out.loc[i, "event_date"] = ev_date
            out.loc[i, "theoretical_drop"] = theo
            if abs(row.ret - theo) <= tolerance:
                out.loc[i, "status"] = "confirmed"

    out["adjust_factor"] = np.where(
        out["status"] == "confirmed", 1.0 + out["theoretical_drop"], 1.0)
    # guard: one corporate event may adjust the series at most once
    conf = out[out["status"] == "confirmed"].copy()
    conf["dist"] = (conf["ret"] - conf["theoretical_drop"]).abs()
    keep = conf.sort_values("dist").drop_duplicates(["symbol", "event_date"]).index
    dup = conf.index.difference(keep)
    out.loc[dup, ["status", "adjust_factor"]] = ["unexplained (duplicate event)", 1.0]
    return out


def apply_adjustments(df: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Back-adjust close for confirmed corporate actions.

    For each confirmed event at date T with factor f (<1), all closes strictly
    before T are multiplied by f so the series is continuous.
    Adds column ``close_adj``; the original close is kept untouched.
    """
    df = df.copy()
    df["close_adj"] = df["close"].astype(float)
    confirmed = matches[matches["status"] == "confirmed"]
    for sym, group in confirmed.groupby("symbol"):
        idx = df["symbol"] == sym
        for _, ev in group.iterrows():
            before = idx & (df["published_date"] < ev.published_date)
            df.loc[before, "close_adj"] *= ev.adjust_factor
    return df


def price_matrix(df: pd.DataFrame, symbols: list[str], start=None, end=None,
                 column: str = "close_adj") -> pd.DataFrame:
    """Date x symbol wide matrix of prices (one column per symbol).

    Keeps only dates on which at least one selected symbol traded; missing
    values are NOT filled (see Backtest / UI for explicit alignment rules).
    """
    sub = df[df["symbol"].isin(symbols)]
    if start is not None:
        sub = sub[sub["published_date"] >= pd.Timestamp(start)]
    if end is not None:
        sub = sub[sub["published_date"] <= pd.Timestamp(end)]
    return sub.pivot_table(index="published_date", columns="symbol",
                           values=column, aggfunc="last").sort_index()


def eligible_symbols(df: pd.DataFrame, min_days: int = 250) -> tuple[list[str], pd.DataFrame]:
    """Symbols with at least ``min_days`` trading days, plus the excluded ones."""
    counts = df.groupby("symbol").size().rename("trading_days").to_frame()
    counts["eligible"] = counts["trading_days"] >= min_days
    eligible = counts.index[counts["eligible"]].tolist()
    return eligible, counts[~counts["eligible"]].reset_index()
