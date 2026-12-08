"""Live trading keeps running without the page, and every trade event pops up, beeps and notifies.
Checked against a pretend Alpaca; nothing is sent anywhere and no sound is played.

Run:  python strategy_app/tests/test_live_engine.py   (or pytest)
"""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as alp                                   # noqa: E402
import live_engine                                   # noqa: E402
import notify                                        # noqa: E402
from engine import Settings                          # noqa: E402
from strategies import Signals                       # noqa: E402

IX = pd.bdate_range("2024-01-01", periods=300, tz="America/New_York")


def pretend_alpaca(st):
    def bars(dc, sym, *a, **k):
        px = pd.Series(100.0, index=IX[:st["n"]])
        return pd.DataFrame({"open": px, "high": px + 1, "low": px - 1, "close": px, "volume": 1.0})

    def market(tc, sym, qty, side):
        if sym in st.get("refuse", ()):
            raise RuntimeError(json.dumps({"code": 40310000, "message": "insufficient buying power"}))
        oid = f"o{len(st['orders']) + 1}"
        st["orders"].append((sym, side, qty))
        st["history"].insert(0, NS(id=oid, symbol=sym, status="new", client_order_id=alp.ORDER_TAG + oid, side=side,
                                   qty=qty, filled_qty=0, filled_avg_price=None, order_type="market", type="market",
                                   limit_price=None, stop_price=None, extended_hours=False,
                                   submitted_at=pd.Timestamp.now(tz="UTC"), created_at=None, filled_at=None,
                                   failed_at=None))
        return NS(id=oid, status="accepted")
    return dict(data_client=lambda *a: None, trading_client=lambda *a: None, market_session=lambda tc: ("regular", ""),
                account_summary=lambda tc: {"Equity": 1.0, "Buying power": 1.0},
                all_positions=lambda tc: dict(st["held"]), fetch_bars=bars, drop_incomplete_last_bar=lambda b, tf: b,
                open_orders=lambda *a, **k: [], submit_market=market, cancel_order=lambda *a: None,
                order_list=lambda *a, **k: list(st["history"]))


def fill_all(st, price=101.5):
    for o in st["history"]:
        if o.status == "new":
            o.status, o.filled_qty, o.filled_avg_price = "filled", o.qty, price
            st["held"][o.symbol] = st["held"].get(o.symbol, 0) + (o.qty if o.side == "buy" else -o.qty)


def test_keeps_running_after_a_page_refresh_and_alerts_every_trade_event():
    from test_profiles import Lab, ok, put, current
    st = {"n": 200, "held": {}, "orders": [], "history": [], "refuse": {"NVDA"}}
    alerts = []
    with Lab() as lab, mock.patch.multiple(alp, **pretend_alpaca(st)):
        at = lab.app()
        s = current(at)

        def run(self, df, **kw):
            e = pd.Series(np.arange(len(df)) == 204, index=df.index)
            return Signals(entry=e, exit=e & False)
        with mock.patch.object(type(s), "run", run), mock.patch.object(type(s), "warmup", lambda *a: 5), \
                mock.patch.object(type(s), "version", lambda *a: "v"), \
                mock.patch.object(notify, "notify", lambda kind, title, text, **k: alerts.append((kind, text, k))):
            at.session_state["api_key"] = at.session_state["api_secret"] = "pretend"
            put(at, "source", "Alpaca")
            put(at, "live_lookback", 300)
            put(at, "live_symbols", "SPY NVDA")
            put(at, "live_place", True)
            next(b for b in at.button if b.key == "live_start_btn").click()
            ok(at.run())

            # The browser page is refreshed: a brand-new session. Only the keys come with it, as from settings.toml.
            from streamlit.testing.v1 import AppTest
            from test_profiles import APP
            again = AppTest.from_file(str(APP / "app.py"), default_timeout=120)
            again.session_state["api_key"] = again.session_state["api_secret"] = "pretend"
            ok(again.run())
            assert again.session_state["live_place"] is True, "orders stay ON after a refresh"
            banner = next(m.value for m in again.markdown if 'class="live-banner"' in m.value)
            assert "IS RUNNING" in banner and "orders ON" in banner, banner
            badge = [m.value for m in again.sidebar.markdown if "live-badge" in m.value]
            assert badge and "Live Trading Is Running" in badge[0], "the status is always in the sidebar"

            st["n"] = 205                                             # signal: buy both
            ok(again.run())
            assert st["orders"] == [("SPY", "buy", 10)], st["orders"]
            kinds = [a[0] for a in alerts]
            assert kinds.count("attempted") == 2 and kinds.count("error") == 1, alerts
            assert any("insufficient buying power" in a[1] for a in alerts if a[0] == "error")
            assert alerts[0][2] == {"sound": True, "desktop": True}
            toasts = [x.value for x in again.toast]
            assert any("buy 10 SPY" in x for x in toasts) and any("insufficient buying power" in x for x in toasts), toasts

            fill_all(st)                                              # the broker fills SPY
            ok(again.run())
            filled = [a for a in alerts if a[0] == "filled"]
            assert len(filled) == 1 and "buy 10 SPY" in filled[0][1] and "@ 101.50" in filled[0][1], alerts
            assert any("filled" in x.value for x in again.toast)
            ok(again.run())
            assert len([a for a in alerts if a[0] == "filled"]) == 1, "each fill is announced once"

            put(again, "live_sound", False)                           # switches reach the running engine
            st["refuse"] = set()
            st["held"]["SPY"] = 0.0                                   # SPY was sold by hand: no change until a signal
            ok(again.run())
            assert live_engine.get().cfg.sound is False


def test_the_background_thread_trades_without_any_page():
    st = {"n": 200, "held": {}, "orders": [], "history": []}

    class Strat:
        def run(self, df, **kw):
            e = pd.Series(np.arange(len(df)) == 204, index=df.index)
            return Signals(entry=e, exit=e & False)

        def warmup(self, p):
            return 5

        def live_start(self, p):
            return None
    live_engine.reset()
    with mock.patch.multiple(alp, **pretend_alpaca(st)), mock.patch.object(notify, "notify", lambda *a, **k: None), \
            mock.patch.object(live_engine, "THREADED", True):
        cfg = live_engine.Config(
            key=("k",), broker="Alpaca", bk=alp, clients=lambda: (None, None), strategy=Strat(), strat_name="Test",
            params={"SPY": {}}, stocks=["SPY"], sig_of={"SPY": "v"}, detail_of={"SPY": "d"},
            settings=Settings(start_equity=1e5), direction="long", tf="1 Day", intraday=False, regular=True,
            overnight=False, lookback=300, refresh=1.0, quote_feed="iex", bar_feed="iex", order_qty=4, dollars=None,
            sync=False, place=True, anytime=False, cushion=0.5, reprice=60)
        eng = live_engine.get()
        eng.start(cfg)
        try:
            deadline = time.time() + 20
            while time.time() < deadline and not eng.state["checked"]:
                time.sleep(0.1)
            assert eng.state["checked"], "the thread checks on its own"
            st["n"] = 205
            while time.time() < deadline and not st["orders"]:
                time.sleep(0.1)
            assert st["orders"] == [("SPY", "buy", 4)], st["orders"]
        finally:
            eng.stop()
            eng.thread.join(5)
            live_engine.reset()
        assert not eng.thread.is_alive(), "Stop ends the thread"


def test_alert_bursts_are_merged():
    import queue
    q = queue.Queue()
    q.put(("attempted", "t", "buy 1 SPY", True, True))
    assert notify.take(q) == ("attempted", "t", "buy 1 SPY", True, True), "a single alert is left as it is"
    for i, kind in enumerate(["attempted", "attempted", "error", "filled", "attempted"]):
        q.put((kind, "t", f"event {i}", True, False))
    kind, _, text, sound, desktop = notify.take(q)
    assert kind == "error" and text == "event 0 (and 4 more trade events: see the Live paper tab)" and q.empty()
    assert sound and not desktop


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
