"""Trading around the clock: sessions, overnight bars, the 8 pm trading day and orders outside regular hours.
Nothing connects anywhere.

Run:  python strategy_app/tests/test_hours.py   (or pytest)
"""
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as alp                                   # noqa: E402
from engine import Settings, backtest                # noqa: E402
from strategies import Signals                       # noqa: E402

NY = "America/New_York"
FULL, HALF = (240, 570, 960, 1200), (240, 570, 780, 1020)
# Mon Nov 23 - Fri Nov 27 2026; Thanksgiving Thu 26 is closed, Fri 27 is a half day.
CAL = {date(2026, 11, d): FULL for d in (23, 24, 25)} | {date(2026, 11, 27): HALF, date(2026, 11, 30): FULL}


def at(text):
    return pd.Timestamp(text, tz=NY)


def test_sessions():
    cases = {"2026-11-23 03:59": "overnight",          # Monday's trading day starts Sunday 8 pm
             "2026-11-22 20:00": "overnight", "2026-11-22 23:59": "overnight", "2026-11-23 00:00": "overnight",
             "2026-11-23 04:00": "pre-market", "2026-11-23 09:29": "pre-market", "2026-11-23 09:30": "regular",
             "2026-11-23 15:59": "regular", "2026-11-23 16:00": "after-hours", "2026-11-23 19:59": "after-hours",
             "2026-11-23 20:00": "overnight",
             "2026-11-25 20:00": "closed", "2026-11-26 12:00": "closed",          # Thanksgiving: no overnight before it
             "2026-11-26 20:00": "overnight", "2026-11-27 12:59": "regular",      # half day
             "2026-11-27 13:00": "after-hours", "2026-11-27 16:59": "after-hours", "2026-11-27 17:00": "closed",
             "2026-11-27 20:00": "closed", "2026-11-28 12:00": "closed",          # Friday night and the weekend
             "2026-11-29 19:59": "closed", "2026-11-29 20:00": "overnight"}
    got = {k: alp.session_at(at(k), CAL) for k in cases}
    assert got == cases, {k: v for k, v in got.items() if v != cases[k]}


def bars(stamps, close):
    idx = pd.DatetimeIndex([at(s) for s in stamps])
    c = pd.Series(close, index=idx, dtype=float)
    return pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1.0})


def test_overnight_bars_are_merged():
    day = bars(["2026-12-07 19:55", "2026-12-07 21:00", "2026-12-08 04:00"], [1, 2, 3])
    night = bars(["2026-12-07 20:00", "2026-12-07 21:00", "2026-12-08 03:55", "2026-12-08 04:00"], [10, 20, 30, 40])
    m = alp.merge_overnight(day, night)
    assert [f"{t:%d %H:%M}" for t in m.index] == ["07 19:55", "07 20:00", "07 21:00", "08 03:55", "08 04:00"]
    assert m.close.tolist() == [1, 10, 20, 30, 3], "overnight feed at night, day feed by day"
    gap = alp.merge_overnight(day, night.iloc[:1])
    assert gap.close.tolist() == [1, 10, 2, 3], "day-feed bars fill overnight gaps"
    assert alp.merge_overnight(day, night.iloc[:0]).equals(day)


def test_limit_prices():
    assert alp.limit_for("buy", 99.9, 100.0, 99.5, 0.5) == 100.5
    assert alp.limit_for("sell", 99.9, 100.0, 99.5, 0.5) == round(99.9 * 0.995, 2)
    assert alp.limit_for("buy", 0, 0, 50.0, 1.0) == 50.5, "no quote: use the last price"
    assert alp.limit_for("sell", 0.5, 0.505, 0.502, 1.0) == round(0.5 * 0.99, 4), "4 decimals under $1"
    assert alp.limit_for("sell", 124.26, 137.11, 137.0, 0.5) == round(137.0 * 0.995, 2), "too wide: last price"
    assert alp.limit_for("buy", 140.0, 140.1, 130.0, 0.5) == round(130.0 * 1.005, 2), "far from the last price"


def test_trading_day_runs_8pm_to_8pm():
    """A position opened overnight is not closed at midnight by 'flat at end of day', but is at 8 pm."""
    stamps = list(pd.date_range(at("2026-12-07 20:00"), at("2026-12-08 20:55"), freq="5min"))
    df = bars([f"{t:%Y-%m-%d %H:%M}" for t in stamps], np.linspace(100, 110, len(stamps)))
    e = pd.Series(df.index == at("2026-12-07 21:00"), index=df.index)
    r = backtest(df, Signals(entry=e, exit=e & False), Settings(start_equity=1e5, eod_flat=True, warmup=1))
    t = r.trades.iloc[0]
    assert pd.Timestamp(t.entry_time) == at("2026-12-07 21:05")
    assert pd.Timestamp(t.exit_time) == at("2026-12-08 19:55"), t.exit_time      # last bar before 8 pm


def test_live_orders_outside_regular_hours():
    """After-hours: a limit order past the quote; a slow one is re-priced; a weekend sends nothing."""
    from test_profiles import Lab, ok, put, current
    ix = pd.date_range(at("2026-12-01 04:00"), periods=300, freq="5min")
    st = {"n": 200, "held": {}, "sent": [], "open": [], "cancelled": [], "session": "after-hours"}

    def fake_bars(dc, sym, *a, **k):
        px = pd.Series(100.0, index=ix[:st["n"]])
        return pd.DataFrame({"open": px, "high": px + 1, "low": px - 1, "close": px, "volume": 1.0})

    def any_hours(tc, sym, qty, side, session, px):
        st["sent"].append((sym, side, qty, session, px))
        st["open"].append(NS(id=f"o{len(st['sent'])}", client_order_id=alp.ORDER_TAG + "x", order_type="limit",
                             limit_price=px, submitted_at=pd.Timestamp.now(tz="UTC") - pd.Timedelta(seconds=600)))
        return NS(status="accepted")
    fakes = dict(data_client=lambda *a: None, trading_client=lambda *a: None,
                 market_session=lambda tc: (st["session"], ""), account_summary=lambda tc: {"Equity": 1.0, "Buying power": 1.0},
                 all_positions=lambda tc: dict(st["held"]), fetch_bars=fake_bars, drop_incomplete_last_bar=lambda b, tf: b,
                 open_orders=lambda *a, **k: list(st["open"]), submit_any_hours=any_hours,
                 submit_market=mock.Mock(side_effect=AssertionError("no market orders after hours")),
                 cancel_order=lambda tc, oid: (st["cancelled"].append(oid), st["open"].clear()),
                 latest_quote=lambda *a: (99.0, 100.0), order_list=lambda *a, **k: [])
    with Lab() as lab, mock.patch.multiple(alp, **fakes):
        at_ = lab.app()
        s = current(at_)

        def run(self, df, **kw):
            e = pd.Series(np.arange(len(df)) == 204, index=df.index)
            return Signals(entry=e, exit=e & False)
        with mock.patch.object(type(s), "run", run), mock.patch.object(type(s), "warmup", lambda *a: 5), \
                mock.patch.object(type(s), "version", lambda *a: "v"):
            at_.session_state["api_key"] = at_.session_state["api_secret"] = "pretend"
            put(at_, "source", "Alpaca")
            put(at_, "tf", "5 Min")
            put(at_, "rth", False)
            put(at_, "overnight", True)
            put(at_, "live_lookback", 300)
            put(at_, "live_qty", 7)
            put(at_, "live_cushion", 1.0)
            put(at_, "live_place", True)
            assert at_.session_state["live_anytime"], "on by default"
            next(b for b in at_.button if b.key == "live_start_btn").click()
            ok(at_.run())
            st["n"] = 205
            ok(at_.run())
            assert st["sent"] == [("SPY", "buy", 7, "after-hours", 101.0)], st["sent"]
            ok(at_.run())                                              # not filled for 10 minutes: cancelled
            assert st["cancelled"] == ["o1"] and not st["open"]
            ok(at_.run())
            assert len(st["sent"]) == 1, "an unfilled opening order is not sent again"
            st["held"]["SPY"] = 7.0                                    # held, then the strategy says exit
            st["session"] = "closed"
            st["n"] = 210
            put(at_, "live_symbols", "SPY")
            assert len(st["sent"]) == 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
