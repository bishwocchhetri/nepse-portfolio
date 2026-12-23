"""Step 1: run cleaning, corporate-action matching and write reports."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import data as D  # noqa: E402

DATA = ROOT / "data"

prices = D.load_prices(DATA / "nepse_companies_clean_2020_2026.csv")
dividends = D.load_dividends(DATA / "sharesansar_dividends.csv")
rights = D.load_rights(DATA / "right_share_history.csv")

print(f"prices: {len(prices):,} rows, {prices['symbol'].nunique()} symbols")
print(f"dividend events (bonus only): {len(dividends):,}  "
      f"from {dividends['Book Closure Date'].min().date()} "
      f"to {dividends['Book Closure Date'].max().date()}")
print(f"right-share events: {len(rights):,}")

# 1) invalid OHLC rows
invalid = D.validate_ohlc(prices)
invalid.to_csv(DATA / "invalid_ohlc_rows.csv", index=False)
print(f"\ninvalid OHLC rows: {len(invalid)}")
print(invalid["reason"].str.split(";").explode().value_counts().to_string())

# 2) returns and >15% drops
prices = D.add_returns(prices)
drops = D.flag_drops(prices)
print(f"\ndrops < -15%: {len(drops)} across {drops['symbol'].nunique()} symbols")

# 3) match against corporate actions
matches = D.match_drops_to_actions(drops, dividends, rights)
matches.to_csv(DATA / "drops_report.csv", index=False)
print("\nmatch status:")
print(matches["status"].value_counts().to_string())
print("\nevents matched but NOT confirmed (listed, unadjusted):")
print(matches[matches["status"] == "unexplained"]
      .assign(nearest_event=lambda m: m["event"].replace("", pd.NA))
      .dropna(subset=["nearest_event"])
      .head(20)
      .to_string(index=False))

# 4) apply adjustments for confirmed events only
prices = D.apply_adjustments(prices, matches)
prices[["symbol", "published_date", "open", "high", "low", "close",
        "close_adj", "per_change", "traded_quantity", "traded_amount",
        "status"]].to_csv(DATA / "clean_prices.csv", index=False)
print(f"\nwrote {DATA / 'clean_prices.csv'} "
      f"({(prices['close_adj'] != prices['close']).sum():,} rows adjusted)")
