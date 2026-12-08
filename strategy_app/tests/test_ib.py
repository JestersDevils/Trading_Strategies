"""Interactive Brokers: data, paper-only orders, IB's refusal reasons, sessions, and live trading in the app.
Checked against a pretend IB; nothing connects anywhere.

Run:  python strategy_app/tests/test_ib.py   (or pytest)
"""
import asyncio
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as alp                                   # noqa: E402
import ibkr                                          # noqa: E402

NY = "America/New_York"


class FakeIB:
    """Five-minute TRADES bars around the clock, one 'week' per request, and an order book that can refuse."""

    def __init__(self, account="DU123", refuse=None):
        self.account, self.refuse, self.requests, self.placed = account, refuse, [], []
        self.all = pd.date_range("2026-10-01", "2026-12-04 21:00", freq="5min", tz="UTC")

    def managedAccounts(self):
        return [self.account]

    def isConnected(self):
        return True

    async def reqHeadTimeStampAsync(self, *a, **k):
        return None

    async def reqHistoricalDataAsync(self, contract, end, duration, bar, what, useRTH, formatDate, timeout=60, **k):
        self.requests.append((end, duration, bar, what))
        span = self.all[(self.all <= end) & (self.all > end - timedelta(days=7))]
        return [NS(date=t.to_pydatetime(), open=1.0, high=1.0, low=1.0, close=float(i), volume=7)
                for i, t in enumerate(span)]

    def placeOrder(self, contract, order):
        self.placed.append((contract, order))
        order.orderId = len(self.placed)
        status, log = "Submitted", [NS(time=datetime.now(timezone.utc), status="Submitted", message="", errorCode=0)]
        if self.refuse:
            status = "Inactive"
            log.append(NS(time=datetime.now(timezone.utc), status="Inactive", message=self.refuse[1],
                          errorCode=self.refuse[0]))
        return NS(contract=contract, order=order, fills=[], log=log,
                  orderStatus=NS(status=status, filled=0.0, avgFillPrice=0.0))


def session(ib, account=""):
    s = ibkr.Session.__new__(ibkr.Session)
    s.ib, s.wanted_account, s.contracts, s.hours, s.client_id = ib, account, {}, {}, 27
    s.ensure = lambda: s
    s.contract = lambda sym, exchange="SMART": NS(symbol=sym, exchange=exchange)
    s.run = lambda make, timeout=0: asyncio.run(make())
    return s


def test_intraday_bars_are_joined_from_weekly_requests():
    ib = FakeIB()
    start, end = datetime(2026, 10, 20, tzinfo=timezone.utc), datetime(2026, 11, 20, 18, tzinfo=timezone.utc)
    df = ibkr.fetch_bars(session(ib), "SPY", "5 Min", start, end, regular_hours=False)
    want = ib.all[(ib.all >= start) & (ib.all <= end)]
    assert len(ib.requests) == 5 and list(df.index) == list(want.tz_convert(NY))
    rth = ibkr.fetch_bars(session(FakeIB()), "SPY", "5 Min", start, end)
    assert len(rth) and (rth.index.hour * 60 + rth.index.minute).min() >= 570 and rth.index.hour.max() < 16


def test_orders_only_go_to_paper_accounts_and_are_tagged():
    paper = FakeIB("DU123")
    o = ibkr.submit_market(session(paper), "SPY", 3, "buy")
    sent = paper.placed[0][1]
    assert o.status == "new" and sent.action == "BUY" and sent.account == "DU123" and sent.tif == "DAY"
    assert alp.is_ours(o) and sent.orderRef.startswith(alp.ORDER_TAG), "the app knows its own orders"
    live = FakeIB("U999")
    for send in (lambda s: ibkr.submit_market(s, "SPY", 1, "buy"), lambda s: ibkr.submit_stop(s, "SPY", 1, "buy", 1.0),
                 lambda s: ibkr.submit_any_hours(s, "SPY", 1, "buy", "after-hours", 1.0)):
        with pytest.raises(PermissionError):
            send(session(live))
    assert not live.placed


def test_refused_order_raises_ibs_full_reason():
    ib = FakeIB(refuse=(201, "Order rejected - reason: The account has insufficient buying power."))
    with pytest.raises(ibkr.IBOrderError) as e:
        ibkr.submit_market(session(ib), "SPY", 1000, "buy")
    assert str(e.value) == "IB error 201: Order rejected - reason: The account has insufficient buying power."


def test_orders_outside_regular_hours():
    ib = FakeIB()
    s = session(ib)
    ibkr.submit_any_hours(s, "SPY", 2, "sell", "regular", 99.0)
    ibkr.submit_any_hours(s, "SPY", 2, "sell", "after-hours", 99.0)
    ibkr.submit_any_hours(s, "SPY", 2, "buy", "overnight", 101.0)
    got = [(c.exchange, o.orderType, o.outsideRth, getattr(o, "lmtPrice", None)) for c, o in ib.placed]
    assert got[0][:2] == ("SMART", "MKT")
    assert got[1] == ("SMART", "LMT", True, 99.0) and got[2] == ("OVERNIGHT", "LMT", True, 101.0), got


def test_sessions_from_ib_trading_hours():
    trading = ibkr.parse_hours("20261207:0400-20261207:2000;20261208:0400-20261208:2000;20261209:CLOSED", "US/Eastern")
    liquid = ibkr.parse_hours("20261207:0930-20261207:1600;20261208:0930-20261208:1600;20261209:CLOSED", "US/Eastern")
    cal = ibkr.calendar_from_hours(trading, liquid)
    assert cal == {date(2026, 12, 7): (240, 570, 960, 1200), date(2026, 12, 8): (240, 570, 960, 1200)}
    at = lambda t: pd.Timestamp(t, tz=NY)
    assert [alp.session_at(at(t), cal) for t in ("2026-12-07 08:00", "2026-12-07 10:00", "2026-12-07 17:00",
                                                 "2026-12-07 21:00", "2026-12-08 21:00")] == \
        ["pre-market", "regular", "after-hours", "overnight", "closed"]


def test_order_records_match_alpacas():
    trade = NS(contract=NS(symbol="NVDA"), fills=[], log=[NS(time=datetime(2026, 12, 8, 15, tzinfo=timezone.utc),
                                                                status="Inactive", message="Not shortable",
                                                                errorCode=201)],
               order=NS(orderId=4, permId=99, orderRef=alp.ORDER_TAG + "x", action="SELL", totalQuantity=5.0,
                        orderType="LMT", lmtPrice=120.5, auxPrice=1.7976931348623157e308, outsideRth=True),
               orderStatus=NS(status="Inactive", filled=0.0, avgFillPrice=0.0))
    v = ibkr.order_view(trade)
    assert (v.id, v.symbol, v.status, v.side, v.order_type, v.limit_price, v.stop_price, v.extended_hours) == \
        ("4", "NVDA", "rejected", "sell", "limit", 120.5, None, True)
    assert v.reason == "IB error 201: Not shortable" and v.failed_at is not None
    table = alp.orders_table([v])
    assert table.iloc[0][["Stock", "Status", "Sent by", "Hours"]].tolist() == ["NVDA", "rejected", "this app", "extended"]


def test_settings_keep_the_ib_connection():
    import settings
    c = settings.ib_connection({"ib": {"host": "", "port": "x", "client_id": "5", "account": " du1 "}})
    assert c == {"host": "127.0.0.1", "port": 7497, "client_id": 5, "account": "DU1"}
    import tomllib
    text = settings.render({**settings.DEFAULTS, "ib": {"host": "h", "port": "4002", "client_id": "9", "account": "DU7"}})
    assert tomllib.loads(text)["ib"] == {"host": "h", "port": 4002, "client_id": 9, "account": "DU7"}


def test_live_trading_through_interactive_brokers():
    """The app's live loop with Interactive Brokers as the broker: it trades through ibkr, never Alpaca."""
    from test_profiles import Lab, ok, put, current
    from strategies import Signals
    ix = pd.bdate_range("2024-01-01", periods=300, tz=NY)
    st = {"n": 200, "held": {}, "orders": []}

    def bars(sess, sym, *a, **k):
        px = pd.Series(100.0, index=ix[:st["n"]])
        return pd.DataFrame({"open": px, "high": px + 1, "low": px - 1, "close": px, "volume": 1.0})

    def market(sess, sym, qty, side):
        st["orders"].append((sym, side, qty))
        return NS(id="1", status="new")
    fake_sess = NS(account="DU123")
    ib_fakes = dict(connect=lambda **k: fake_sess, market_session=lambda s: ("regular", ""),
                    account_summary=lambda s: {"Equity": 1e6, "Buying power": 4e6, "Cash": 1e6, "Status": "paper DU123"},
                    all_positions=lambda s: dict(st["held"]), fetch_bars=bars, fetch_recent=bars,
                    open_orders=lambda *a, **k: [], submit_market=market, cancel_order=lambda *a: None,
                    order_list=lambda *a, **k: [])
    nothing = mock.Mock(side_effect=AssertionError("Alpaca must not be used"))
    alp_fakes = {f: nothing for f in ("trading_client", "data_client", "submit_market", "all_positions")}
    with Lab() as lab, mock.patch.multiple(ibkr, **ib_fakes), mock.patch.multiple(alp, **alp_fakes), \
            mock.patch.object(alp, "drop_incomplete_last_bar", lambda b, tf: b):
        at = lab.app()
        s = current(at)

        def run(self, df, **kw):
            e = pd.Series(np.arange(len(df)) == 204, index=df.index)
            return Signals(entry=e, exit=e & False)
        with mock.patch.object(type(s), "run", run), mock.patch.object(type(s), "warmup", lambda *a: 5), \
                mock.patch.object(type(s), "version", lambda *a: "v"):
            put(at, "source", "Interactive Brokers")
            assert any("Interactive Brokers" in m.value for m in at.markdown), "backtest ran on IB data"
            next(b for b in at.button if b.key == "ib_test_btn").click()
            ok(at.run())
            assert any("Connected to account DU123, a **paper** account" in x.value for x in at.success)
            put(at, "live_lookback", 300)
            put(at, "live_place", True)
            assert any(t.label == "Place orders on my Interactive Brokers paper account" for t in at.toggle)
            next(b for b in at.button if b.key == "live_start_btn").click()
            ok(at.run())
            assert any("via Interactive Brokers" in m.value for m in at.markdown if 'class="live-banner"' in m.value)
            st["n"] = 205
            ok(at.run())
            assert st["orders"] == [("SPY", "buy", 10)], st["orders"]
            assert not nothing.called


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
