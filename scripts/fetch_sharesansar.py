"""Fetch dividend history (with book-closure dates) from ShareSansar.

Only uses the Python standard library. For each symbol it loads the company
page (keeping cookies), extracts the CSRF token and company id, then queries
the server-side DataTables endpoint used by the page itself.
"""
import http.cookiejar
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "sharesansar_dividends.csv"

BASE = "https://www.sharesansar.com"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) educational-data-research"}
DELAY_SECONDS = 1.0


def make_opener() -> urllib.request.OpenerDirector:
    jar = http.cookiejar.CookieJar()
    return urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))


def get_page(opener, symbol: str) -> tuple[str, str | None]:
    req = urllib.request.Request(f"{BASE}/company/{symbol}", headers=UA)
    html = opener.open(req, timeout=45).read().decode("utf-8", "replace")
    token = re.search(r'name="_token"\s+content="([^"]+)"', html) or \
        re.search(r'content="([^"]+)"\s+name="_token"', html)
    cid = re.search(r'id="companyid"[^>]*>\s*(\d+)\s*<', html)
    return (token.group(1) if token else None), (cid.group(1) if cid else None)


def get_dividends(opener, token: str, company_id: str) -> list[dict]:
    """Page through the DataTables endpoint; the server caps length at 10."""
    rows: list[dict] = []
    start = 0
    while True:
        data = urllib.parse.urlencode({
            "draw": 1, "start": start, "length": 10, "company": company_id,
            "_token": token,
        }).encode()
        req = urllib.request.Request(
            f"{BASE}/company-dividend", data=data,
            headers={**UA, "X-CSRF-Token": token,
                     "X-Requested-With": "XMLHttpRequest",
                     "Content-Type": "application/x-www-form-urlencoded"})
        payload = json.loads(opener.open(req, timeout=45).read())
        page = payload.get("data", [])
        rows.extend(page)
        start += 10
        if not page or start >= payload.get("recordsTotal", 0):
            return rows


def main(symbols: list[str]) -> None:
    opener = make_opener()
    rows: list[dict] = []
    failed: list[str] = []
    for i, sym in enumerate(symbols, 1):
        try:
            token, cid = get_page(opener, sym)
            if not token or not cid:
                failed.append(sym)
                continue
            for row in get_dividends(opener, token, cid):
                row["symbol"] = sym
                rows.append(row)
            print(f"[{i}/{len(symbols)}] {sym}: ok", flush=True)
        except Exception as exc:  # keep going on network/parse errors
            print(f"[{i}/{len(symbols)}] {sym}: FAILED {exc}", flush=True)
            failed.append(sym)
        time.sleep(DELAY_SECONDS)

    if rows:
        import csv
        keys = sorted({k for r in rows for k in r})
        with open(OUT, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {OUT} ({len(rows)} rows)")
    print(f"failed symbols: {len(failed)}: {' '.join(failed)}")


if __name__ == "__main__":
    syms = sys.argv[1:]
    main(syms)
