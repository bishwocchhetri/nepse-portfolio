"""Step 1a: exploratory data-quality report for the NEPSE price file."""
import pandas as pd

SRC = r"C:\Users\bisho\nepse-portfolio\data\nepse_companies_clean_2020_2026.csv"

df = pd.read_csv(SRC, parse_dates=["published_date"])
print(f"rows: {len(df):,}   symbols: {df['symbol'].nunique()}   "
      f"range: {df['published_date'].min().date()} -> {df['published_date'].max().date()}")
print("status values:", df["status"].value_counts().to_dict())

# duplicates
dup = df.duplicated(subset=["symbol", "published_date"]).sum()
print("duplicate (symbol, date) rows:", dup)

# missing / non-positive prices
price_cols = ["open", "high", "low", "close"]
print("\nmissing values per column:")
print(df.isna().sum().to_string())

for c in price_cols:
    n_bad = (df[c] <= 0).sum()
    print(f"{c}: <=0 -> {n_bad}")

# OHLC consistency
bad_hl = (df["high"] < df["low"]).sum()
bad_h = df[["open", "close"]].gt(df["high"], axis=0).any(axis=1).sum()
bad_l = df[["open", "close"]].lt(df["low"], axis=0).any(axis=1).sum()
print(f"\nOHLC violations: high<low={bad_hl}, open/close>high={bad_h}, open/close<low={bad_l}")

# one-day drops > 15% (consecutive trading rows per symbol)
df = df.sort_values(["symbol", "published_date"])
df["ret"] = df.groupby("symbol")["close"].pct_change()
drops = df[df["ret"] < -0.15].copy()
print(f"\none-day drops < -15%: {len(drops)} across {drops['symbol'].nunique()} symbols")

# also spikes > +15% for reference
spikes = df[df["ret"] > 0.15]
print(f"one-day jumps > +15%: {len(spikes)} across {spikes['symbol'].nunique()} symbols")

drops["prev_close"] = df.groupby("symbol")["close"].shift(1).loc[drops.index]
drops[["symbol", "published_date", "prev_close", "close", "ret"]].to_csv(
    r"C:\Users\bisho\nepse-portfolio\data\drops_over_15pct.csv", index=False)
print("\nworst 15 drops:")
print(drops.nlargest(15, "ret")[["symbol", "published_date", "prev_close", "close", "ret"]].to_string(index=False))

# how many symbols have enough history
cnt = df.groupby("symbol").size()
print(f"\nsymbols with <250 trading days: {(cnt < 250).sum()}")
print(f"median trading days per symbol: {cnt.median():.0f}")
