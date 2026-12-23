import numpy as np
import pandas as pd
import pytest

import data as D


def make_prices(symbol="AAA", closes=None, start="2020-01-01"):
    closes = closes or [100, 101, 102, 103, 104]
    dates = pd.bdate_range(start, periods=len(closes))
    return pd.DataFrame({
        "symbol": symbol,
        "published_date": dates,
        "open": closes,
        "high": [c + 1 for c in closes],
        "low": [c - 1 for c in closes],
        "close": closes,
    })


class TestValidate:
    def test_clean_rows_pass(self):
        assert D.validate_ohlc(make_prices()).empty

    def test_high_below_low(self):
        df = make_prices()
        df.loc[2, "high"] = df.loc[2, "low"] - 5
        bad = D.validate_ohlc(df)
        assert len(bad) == 1
        assert "high<low" in bad.iloc[0]["reason"]

    def test_close_outside_range(self):
        df = make_prices()
        df.loc[1, "close"] = df.loc[1, "high"] + 10
        bad = D.validate_ohlc(df)
        assert len(bad) == 1
        assert "close>high" in bad.iloc[0]["reason"]

    def test_zero_price(self):
        df = make_prices()
        df.loc[0, "low"] = 0
        bad = D.validate_ohlc(df)
        assert "low<=0" in bad.iloc[0]["reason"]


class TestDrops:
    def test_flags_only_large_drops(self):
        df = make_prices(closes=[100, 90, 84, 85, 60])  # -10%, -6.7%, -29.4%
        df = D.add_returns(df)
        drops = D.flag_drops(df)
        assert len(drops) == 1
        assert drops.iloc[0]["published_date"] == df.iloc[4]["published_date"]
        assert drops.iloc[0]["ret"] == pytest.approx(60 / 85 - 1)

    def test_no_fill_across_gap(self):
        df = pd.concat([make_prices(closes=[100, 101]),
                        make_prices(closes=[50], start="2020-02-01")])
        df = df.sort_values("published_date").reset_index(drop=True)
        df = D.add_returns(df)
        # the return across a suspension uses the two real prices only -
        # nothing is invented for the missing days in between
        assert df.iloc[2]["ret"] == pytest.approx(50 / 101 - 1)


class TestCorporateActions:
    def _drops(self, prev=100.0, close=80.0, date="2021-06-15"):
        return pd.DataFrame({
            "symbol": ["AAA"], "published_date": [pd.Timestamp(date)],
            "prev_close": [prev], "close": [close], "ret": [close / prev - 1],
        })

    def _dividends(self, date="2021-06-16", bonus=25.0):
        return pd.DataFrame({"symbol": ["AAA"],
                             "Book Closure Date": [pd.Timestamp(date)],
                             "bonus_pct": [bonus], "cash_pct": [0.0]})

    def test_confirmed_when_drop_matches_bonus(self):
        m = D.match_drops_to_actions(self._drops(), self._dividends(),
                                     pd.DataFrame(columns=["symbol", "Book Closure Date",
                                                           "right_ratio", "issue_price"]))
        assert m.iloc[0]["status"] == "confirmed"
        assert m.iloc[0]["theoretical_drop"] == pytest.approx(-0.2)
        assert m.iloc[0]["adjust_factor"] == pytest.approx(0.8)

    def test_unexplained_when_mismatch(self):
        m = D.match_drops_to_actions(self._drops(prev=100, close=55),
                                     self._dividends(),
                                     pd.DataFrame(columns=["symbol", "Book Closure Date",
                                                           "right_ratio", "issue_price"]))
        assert m.iloc[0]["status"] == "unexplained"
        assert m.iloc[0]["adjust_factor"] == 1.0

    def test_unexplained_when_far_away(self):
        m = D.match_drops_to_actions(self._drops(), self._dividends(date="2022-01-05"),
                                     pd.DataFrame(columns=["symbol", "Book Closure Date",
                                                           "right_ratio", "issue_price"]))
        assert m.iloc[0]["status"] == "unexplained"

    def test_apply_adjustments_continuity(self):
        df = make_prices(closes=[100, 90, 72, 73])  # bonus day: 90 -> 72 (-20%)
        m = pd.DataFrame({"symbol": ["AAA"],
                          "published_date": [df.iloc[2]["published_date"]],
                          "status": ["confirmed"], "adjust_factor": [0.8]})
        out = D.apply_adjustments(df, m)
        adj = out["close_adj"].to_list()
        # pre-event prices scaled by 0.8, post untouched
        assert adj == pytest.approx([80, 72, 72, 73])
        assert out["close"].to_list() == [100, 90, 72, 73]


class TestHelpers:
    def test_price_matrix_does_not_fill(self):
        df = pd.concat([make_prices("AAA", [1, 2]), make_prices("BBB", [5], start="2020-01-02")])
        mat = D.price_matrix(df, ["AAA", "BBB"], column="close")
        assert pd.isna(mat.loc[pd.Timestamp("2020-01-01"), "BBB"])

    def test_eligible_symbols(self):
        df = pd.concat([make_prices("AAA", list(range(1, 300))),
                        make_prices("BBB", [1, 2, 3])])
        eligible, excluded = D.eligible_symbols(df, min_days=250)
        assert eligible == ["AAA"]
        assert list(excluded["symbol"]) == ["BBB"]
