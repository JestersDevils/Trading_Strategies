"""Trade errors: the full reason is shown, the app re-reads Alpaca and follows it, and the trade history lists every
order. Checked against a pretend Alpaca; nothing is sent anywhere.

Run:  python strategy_app/tests/test_trade_errors.py   (or pytest)
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as alp                                   # noqa: E402
from strategies import Signals                       # noqa: E402

REFUSED = json.dumps({"code": 40310000, "message": "insufficient buying power", "buying_power": "512.03",
                      "cost_basis": "1000.5"})


class FakeAPIError(Exception):
    status_code = 403


def order(oid, sym, status, ours=True, side="buy", qty=5, when="2030-01-01 15:00"):
    t = pd.Timestamp(when, tz="UTC")
    return NS(id=oid, symbol=sym, status=status, client_order_id=(alp.ORDER_TAG if ours else "manual-") + oid,
              side=side, qty=qty, filled_qty=qty if status == "filled" else 0, filled_avg_price=10.0 if status == "filled" else None,
              order_type="market", type="market", limit_price=None, stop_price=None, extended_hours=False,
              submitted_at=t, created_at=t, filled_at=t if status == "filled" else None,
              failed_at=t if status == "rejected" else None)


def test_full_error_text():
    text = alp.error_text(FakeAPIError(REFUSED))
    assert text == ("HTTP 403 · Alpaca code 40310000: insufficient buying power "
                    "(buying_power = 512.03, cost_basis = 1000.5)"), text
    assert alp.error_text(RuntimeError("connection reset")) == "connection reset"
    long = "x" * 2000
    assert alp.error_text(RuntimeError(long)) == long, "never shortened"


def test_trade_history_table():
    t = alp.orders_table([order("1", "NVDA", "filled"), order("2", "TSLA", "rejected", ours=False, side="sell")])
    assert t.Stock.tolist() == ["NVDA", "TSLA"] and t["Sent by"].tolist() == ["this app", "you / other"]
    assert t.Filled.tolist() == [5.0, 0.0] and t.Status.tolist() == ["filled", "rejected"]


def test_refused_order_shows_the_reason_and_follows_alpaca():
    from test_profiles import Lab, ok, put, current
    ix = pd.bdate_range("2024-01-01", periods=300, tz="America/New_York")
    st = {"n": 200, "held": {}, "tries": 0, "history": [], "open": []}

    def fake_bars(dc, sym, *a, **k):
        px = pd.Series(100.0, index=ix[:st["n"]])
        return pd.DataFrame({"open": px, "high": px + 1, "low": px - 1, "close": px, "volume": 1.0})

    def market(tc, sym, qty, side):
        st["tries"] += 1
        if sym == "SPY":
            raise FakeAPIError(REFUSED)
        st["history"].insert(0, order(f"a{st['tries']}", sym, "rejected", side=side, qty=qty,
                                      when=str(pd.Timestamp.now(tz="UTC"))))
        return NS(id=f"a{st['tries']}", status="accepted")
    fakes = dict(data_client=lambda *a: None, trading_client=lambda *a: None, market_session=lambda tc: ("regular", ""),
                 account_summary=lambda tc: {"Equity": 1.0, "Buying power": 1.0},
                 all_positions=lambda tc: dict(st["held"]), fetch_bars=fake_bars, drop_incomplete_last_bar=lambda b, tf: b,
                 open_orders=lambda *a, **k: list(st["open"]), submit_market=market, cancel_order=lambda *a: None,
                 order_list=lambda *a, **k: list(st["history"]))
    with Lab() as lab, mock.patch.multiple(alp, **fakes):
        at = lab.app()
        s = current(at)

        def run(self, df, **kw):
            e = pd.Series(np.arange(len(df)) == 204, index=df.index)          # buy at bar 204
            return Signals(entry=e, exit=e & False)
        with mock.patch.object(type(s), "run", run), mock.patch.object(type(s), "warmup", lambda *a: 5), \
                mock.patch.object(type(s), "version", lambda *a: "v"):
            at.session_state["api_key"] = at.session_state["api_secret"] = "pretend"
            put(at, "source", "Alpaca")
            put(at, "live_lookback", 300)
            put(at, "live_symbols", "SPY NVDA")
            put(at, "live_place", True)
            assert not any(c.label == "Chart" for c in at.selectbox), "no chart picker on the Live page"
            assert not at.get("plotly_chart") or all(p.key != "live_chart" for p in at.get("plotly_chart"))
            next(b for b in at.button if b.key == "live_start_btn").click()
            ok(at.run())
            st["n"] = 205
            ok(at.run())                                       # SPY refused at once; NVDA accepted
            assert st["tries"] == 2
            lv = at.session_state["live"]
            spy = next(x for x in lv["trade_errors"] if x["Stock"] == "SPY")
            assert spy["Reason"].startswith(alp.error_text(FakeAPIError(REFUSED))) and "not retried" in spy["Reason"] and "buy 10 SPY" in spy["Order"], spy
            assert any("insufficient buying power (buying_power = 512.03" in e.value for e in at.error)
            assert lv["syms"]["SPY"]["desired"] == 0, "Alpaca holds no SPY: the app follows Alpaca"
            assert any("SPY: refreshed from Alpaca" in x and "now following Alpaca" in x for x in lv["log"])
            # NVDA was accepted, then Alpaca rejected it: found in the order history and reported once
            nv = [x for x in lv["trade_errors"] if x["Stock"] == "NVDA"]
            assert len(nv) == 1 and "accepted the order, then rejected it" in nv[0]["Reason"], lv["trade_errors"]
            assert lv["syms"]["NVDA"]["desired"] == 0
            st["n"] = 206
            ok(at.run())
            assert st["tries"] == 2, "a refused order is not sent again and again"
            assert len(lv["trade_errors"]) == 2, "each rejection is reported once"
            hist = next(d.value for d in at.dataframe if "Sent by" in d.value.columns)
            assert hist.Stock.tolist() == ["NVDA"] and hist.Status.tolist() == ["rejected"]
            next(b for b in at.button if b.key == "live_clear_errors").click()
            ok(at.run())
            assert not at.session_state["live"]["trade_errors"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
