"""Refresh the NEPSE dataset from the open mirror and rebuild all artifacts.

Intended to run daily in CI (see .github/workflows/update-data.yml):
1. download the latest mirror snapshot and rebuild the company price panel
2. refresh right-share records
3. fetch dividend records for symbols with recent >15% drops
4. re-run scripts/clean_data.py (writes clean_prices.csv and the reports)

Safe to run by hand:  python scripts/update_prices.py
"""
from __future__ import annotations

import io
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

PANEL = DATA / "nepse_companies_clean.csv"
DIVIDENDS = DATA / "sharesansar_dividends.csv"
RIGHTS = DATA / "right_share_history.csv"
RIGHTS_URL = ("https://raw.githubusercontent.com/bikakhilesh/dividend-history/"
              "main/right_share_history.csv")
MIRROR_ZIP = ("https://codeload.github.com/binayabaral/nepal-market-data/"
              "zip/refs/heads/main")
UA = {"User-Agent": "nepse-portfolio-lab educational-data-fetcher"}
RECENT_DROP_DAYS = 45


def _fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    return urllib.request.urlopen(req, timeout=180).read()


def rebuild_panel() -> pd.DataFrame:
    """Download the mirror and rebuild the listed-company price panel."""
    zf = zipfile.ZipFile(io.BytesIO(_fetch(MIRROR_ZIP)))
    names = zf.namelist()
    root = names[0].split("/")[0]
    ref = pd.read_csv(zf.open(f"{root}/data/reference/nepse-symbols.csv"))
    keep = ref[(ref["status"] == "listed")
               & ref["instrument_type"].isin(["ordinary", "promoter_share"])]
    files = {n.rsplit("/", 1)[-1][:-4]: n for n in names
             if n.startswith(f"{root}/data/nepse/") and n.endswith(".csv")}

    frames = []
    missing = []
    for sym in keep["symbol"]:
        fname = sym if sym in files else sym.replace("/", "_")
        if fname not in files:
            missing.append(sym)
            continue
        d = pd.read_csv(zf.open(files[fname]), parse_dates=["published_date"])
        d = d[d["published_date"] >= "2020-01-01"]
        if len(d):
            d.insert(0, "symbol", sym)
            frames.append(d)
    panel = (pd.concat(frames, ignore_index=True)
             .sort_values(["symbol", "published_date"])
             .drop_duplicates(["symbol", "published_date"]))
    print(f"panel: {len(panel):,} rows, {panel['symbol'].nunique()} symbols, "
          f"up to {panel['published_date'].max()} "
          f"({len(missing)} listed symbols had no file)")
    panel.to_csv(PANEL, index=False)
    return panel


def refresh_rights() -> None:
    try:
        blob = _fetch(RIGHTS_URL)
        RIGHTS.write_bytes(blob)
        print(f"right shares refreshed ({len(pd.read_csv(io.BytesIO(blob)))} rows)")
    except Exception as exc:  # keep the previous snapshot on failure
        print(f"right-share refresh skipped: {exc}")


def update_dividends(panel: pd.DataFrame) -> None:
    """Merge fresh dividend records for symbols with a recent >15% drop."""
    import fetch_sharesansar as F

    px = panel.copy()
    px["published_date"] = pd.to_datetime(px["published_date"])
    px = px.sort_values(["symbol", "published_date"])
    rets = px.groupby("symbol")["close"].pct_change()
    cutoff = px["published_date"].max() - pd.Timedelta(days=RECENT_DROP_DAYS)
    hot = sorted(px.loc[(rets < -0.15) & (px["published_date"] >= cutoff),
                        "symbol"].unique())
    if not hot:
        print("no recent >15% drops; dividends unchanged")
        return
    print(f"fetching dividends for {len(hot)} recently-dropping symbols")
    opener = F.make_opener()
    rows = []
    for sym in hot:
        try:
            token, cid = F.get_page(opener, sym)
            if token and cid:
                for row in F.get_dividends(opener, token, cid):
                    row["symbol"] = sym
                    rows.append(row)
        except Exception as exc:
            print(f"  {sym}: failed ({exc})")
    if not rows:
        return
    fresh = pd.DataFrame(rows)
    if DIVIDENDS.exists():
        old = pd.read_csv(DIVIDENDS)
        merged = (pd.concat([old, fresh], ignore_index=True)
                  .drop_duplicates(subset=["symbol", "year", "bookclose_date",
                                           "bonus_share", "cash_dividend"]))
    else:
        merged = fresh
    merged.to_csv(DIVIDENDS, index=False)
    print(f"dividends merged: {len(merged)} rows")


def main() -> None:
    panel = rebuild_panel()
    refresh_rights()
    update_dividends(panel)
    print("re-running the cleaning pipeline...")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "clean_data.py")],
                   check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
