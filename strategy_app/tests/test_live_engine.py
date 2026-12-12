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


# ---------------------------------------------------------------- failed orders: only closes are retried
class Flat:
    """A strategy that never wants a position, so whatever is held gets closed."""
    def __init__(self, want=0):
        self.want = want

    def run(self, df, **kw):
        e = pd.Series(self.want > 0, index=df.index)
        return Signals(entry=e, exit=pd.Series(self.want < 0, index=df.index))      # with direction short: a short

    def warmup(self, p):
        return 5

    def live_start(self, p):
        return None


def broker(st):
    """A pretend broker that refuses the order kinds in st['refuse'] ('limit', 'market') and records every order."""
    def order(kind):
        def submit(tc, sym, qty, side, *a):
            st["sent"].append((kind, side, qty))
            if kind in st["refuse"]:
                raise RuntimeError(json.dumps({"code": 40310000, "message": f"{kind} order refused"}))
            oid = f"o{len(st['sent'])}"
            o = NS(id=oid, symbol=sym, status="accepted", client_order_id=alp.ORDER_TAG + oid, side=side, qty=qty,
                   order_type=kind, limit_price=a[-1] if a else None,
                   submitted_at=pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=10))
            st["open"].append(o)                                   # accepted, and it never fills
            return o
        return submit
    pa = pretend_alpaca({"n": 250, "held": {}, "orders": [], "history": []})
    pa.update(all_positions=lambda tc: dict(st["held"]), market_session=lambda tc: (st["session"], ""),
              submit_market=order("market"), submit_any_hours=order("limit"),
              latest_quote=lambda *a, **k: (99.9, 100.1), order_list=lambda *a, **k: [],
              open_orders=lambda tc, sym, exclude=None: [o for o in st["open"] if str(o.id) != str(exclude)],
              cancel_order=lambda tc, oid: st["open"].__setitem__(slice(None),
                                                                [o for o in st["open"] if o.id != oid]))
    return pa


def engine_for(strat, session="regular"):
    live_engine.reset()
    cfg = live_engine.Config(
        key=("k",), broker="Alpaca", bk=alp, clients=lambda: (None, None), strategy=strat, strat_name="Test",
        params={"SPY": {}}, stocks=["SPY"], sig_of={"SPY": "v"}, detail_of={"SPY": "d"},
        settings=Settings(start_equity=1e5), direction="long", tf="1 Day", intraday=False, regular=True,
        overnight=False, lookback=300, refresh=60, quote_feed="iex", bar_feed="iex", order_qty=4, dollars=None,
        sync=True, place=True, anytime=True, cushion=0.5, reprice=60)
    eng = live_engine.get()
    eng.start(cfg)
    return eng


def run_checks(st, strat, n):
    alerts = []
    with mock.patch.multiple(alp, **broker(st)), mock.patch.object(live_engine, "THREADED", False), \
            mock.patch.object(notify, "notify", lambda kind, title, text, **k: alerts.append((kind, text))):
        eng = engine_for(strat)
        try:
            for _ in range(n):
                eng.poll()
        finally:
            eng.stop()
            live_engine.reset()
    return eng, alerts


def test_a_refused_close_after_hours_is_retried_then_sent_at_market():
    st = {"held": {"SPY": 10.0}, "sent": [], "open": [], "refuse": {"limit"}, "session": "after-hours"}
    eng, alerts = run_checks(st, Flat(), 4)
    assert st["sent"] == [("limit", "sell", 10.0), ("limit", "sell", 10.0), ("market", "sell", 10.0)], st["sent"]
    errs = eng.state["trade_errors"]
    assert len(errs) == 2 and "goes out as a market order" in errs[0]["Reason"], errs
    assert "try 2 of 5" in errs[1]["Reason"] and "limit order refused" in errs[1]["Reason"]


def test_a_close_that_never_fills_is_repriced_then_sent_at_market():
    st = {"held": {"SPY": 10.0}, "sent": [], "open": [], "refuse": set(), "session": "pre-market"}
    eng, _ = run_checks(st, Flat(), 6)
    kinds = [k for k, *_ in st["sent"]]
    assert kinds == ["limit", "limit", "market"], st["sent"]


def test_a_refused_opening_order_is_not_retried():
    st = {"held": {}, "sent": [], "open": [], "refuse": {"market"}, "session": "regular"}
    eng, alerts = run_checks(st, Flat(want=1), 4)
    assert st["sent"] == [("market", "buy", 4)], st["sent"]
    assert "Opening orders are not retried" in eng.state["trade_errors"][0]["Reason"]
    assert eng.state["syms"]["SPY"]["desired"] == 0, "follows the broker: flat"


def test_a_close_that_keeps_failing_gives_up_after_five_tries():
    st = {"held": {"SPY": -5.0}, "sent": [], "open": [], "refuse": {"market"}, "session": "regular"}
    eng, alerts = run_checks(st, Flat(), 8)
    assert st["sent"] == [("market", "buy", 5.0)] * 5, st["sent"]
    assert "Gave up after 5 tries to close SPY" in eng.state["trade_errors"][0]["Reason"]
    assert eng.state["syms"]["SPY"]["desired"] == -1, "after giving up it follows the broker"
    assert sum(k == "error" for k, _ in alerts) == 5


def test_the_account_and_positions_refresh_every_minute_between_strategy_checks():
    st = {"held": {"SPY": 3.0}, "sent": [], "open": [], "refuse": set(), "session": "regular"}
    reads = []
    fake = broker(st)
    fake.update(account_summary=lambda tc: reads.append(time.time()) or {"Equity": 1.0, "Buying power": 1.0},
                account_settings=lambda tc: {"Shorting enabled": True},
                position_details=lambda tc: [{"Stock": s, "Shares": q} for s, q in st["held"].items()])
    with mock.patch.multiple(alp, **fake), mock.patch.object(notify, "notify", lambda *a, **k: None), \
            mock.patch.object(live_engine, "THREADED", True), mock.patch.object(live_engine, "ACCOUNT_EVERY", 0.5):
        eng = engine_for(Flat(want=1))
        eng.cfg = live_engine.replace(eng.cfg, refresh=1000.0, place=False)    # strategy checks hours apart
        try:
            deadline = time.time() + 15
            while time.time() < deadline and len(reads) < 4:
                time.sleep(0.1)
            assert len(reads) >= 4, "the account is read again and again between strategy checks"
            st["held"]["NVDA"] = -2.0                                       # a position opened by hand shows up
            deadline = time.time() + 5
            while time.time() < deadline and len(eng.state["position_details"]) < 2:
                time.sleep(0.1)
            assert {r["Stock"] for r in eng.state["position_details"]} == {"SPY", "NVDA"}
            assert eng.state["positions"] == {"SPY": 3.0, "NVDA": -2.0}
            assert eng.state["account_settings"] == {"Shorting enabled": True} and not eng.state["account_error"]
            assert st["sent"] == [], "refreshing the account never trades"
        finally:
            eng.stop()
            eng.thread.join(5)
            live_engine.reset()


def test_close_all_stops_trading_cancels_orders_and_closes_every_position():
    """After hours: AAPL's limit closes fill; TSLA's limit is refused twice, then a market order closes it."""
    st = {"held": {"AAPL": 5.0, "TSLA": -3.0}, "sent": [], "open": [], "refuse": set(), "session": "after-hours",
          "cancel_all": 0}
    fake = broker(st)
    refused = {"n": 0}

    def limit(tc, sym, qty, side, session, px):
        st["sent"].append(("limit", sym, side, qty, px))
        if sym == "TSLA":
            refused["n"] += 1
            raise RuntimeError(json.dumps({"code": 42210000, "message": "no shares to borrow back"}))
        st["held"][sym] = 0.0                                        # fills at once
        return NS(id=f"L{len(st['sent'])}", status="filled", symbol=sym, filled_qty=qty, filled_avg_price=px)

    def market(tc, sym, qty, side):
        st["sent"].append(("market", sym, side, qty, None))
        st["held"][sym] = 0.0
        return NS(id=f"M{len(st['sent'])}", status="filled", symbol=sym, filled_qty=qty, filled_avg_price=200.0)
    fake.update(submit_any_hours=limit, submit_market=market,
                cancel_all_orders=lambda tc: st.__setitem__("cancel_all", st["cancel_all"] + 1),
                position_details=lambda tc: [{"Stock": s, "Shares": q, "Price": 100.0} for s, q in st["held"].items()
                                             if q],
                account_settings=lambda tc: {})
    alerts = []
    with mock.patch.multiple(alp, **fake), mock.patch.object(live_engine, "THREADED", False), \
            mock.patch.object(notify, "notify", lambda kind, title, text, **k: alerts.append((kind, text))):
        eng = engine_for(Flat(want=1))
        try:
            assert eng.state["running"]
            eng.close_all(eng.cfg)
            assert not eng.state["running"], "close all stops live trading first"
            assert st["cancel_all"] == 1
            for _ in range(4):
                eng.flatten_step()
        finally:
            live_engine.reset()
    assert st["sent"][0] == ("limit", "AAPL", "sell", 5.0, 99.4), st["sent"]                # 100 less 0.5 % cushion
    tsla = [x for x in st["sent"] if x[1] == "TSLA"]
    assert [x[0] for x in tsla] == ["limit", "limit", "market"] and tsla[-1][2] == "buy", tsla
    assert st["held"] == {"AAPL": 0.0, "TSLA": 0.0} and eng.state["flatten"] == []
    assert any("CLOSE ALL: finished" in line for line in eng.state["log"])
    assert sum(k == "filled" for k, _ in alerts) == 2 and sum(k == "error" for k, _ in alerts) == 2, alerts


def test_close_all_button_asks_first_then_closes_everything():
    from test_profiles import Lab, ok, put
    st = {"n": 200, "held": {"SPY": 4.0, "QQQ": -2.0}, "orders": [], "history": []}
    fake = pretend_alpaca(st)
    cancels = []
    fake.update(open_orders=lambda tc, sym, exclude=None: [o for o in st["history"] if o.symbol == sym
                                                           and o.status == "new"],
                cancel_all_orders=lambda tc: cancels.append(1), account_settings=lambda tc: {"Shorting enabled": True},
                position_details=lambda tc: [{"Stock": s, "Shares": q, "Price": 100.0} for s, q in st["held"].items()
                                             if q])
    with Lab() as lab, mock.patch.multiple(alp, **fake):
        at = lab.app()
        at.session_state["api_key"] = at.session_state["api_secret"] = "pretend"
        put(at, "source", "Alpaca")
        put(at, "live_symbols", "SPY")
        ok(at.run())
        assert any("Positions" in m.value and "all 2" in m.value for m in at.markdown), "positions show while stopped"
        next(b for b in at.button if b.key == "close_all_btn").click()
        ok(at.run())
        assert not st["orders"] and not cancels, "nothing happens before you confirm"
        assert any("Close all 2 positions" in e.value for e in at.error)
        next(b for b in at.button if b.key == "close_all_yes").click()
        ok(at.run())
        assert cancels == [1]
        assert sorted(st["orders"]) == [("QQQ", "buy", 2.0), ("SPY", "sell", 4.0)], st["orders"]
        banner = next(m.value for m in at.markdown if 'class="live-banner"' in m.value)
        assert "CLOSING ALL POSITIONS" in banner, banner
        fill_all(st)
        ok(at.run())
        ok(at.run())
        assert live_engine.get().state["flatten"] == []
        banner = next(m.value for m in at.markdown if 'class="live-banner"' in m.value)
        assert "IS STOPPED" in banner, banner


def test_clicking_a_position_opens_its_chart_in_a_pop_up():
    from test_profiles import Lab, ok, put
    st = {"n": 250, "held": {"SPY": 4.0}, "orders": [], "history": []}
    fake = pretend_alpaca(st)
    fill_time = IX[240].tz_convert("UTC")
    st["history"].append(NS(id="f1", symbol="SPY", status="filled", client_order_id=alp.ORDER_TAG + "f1", side="buy",
                            qty=4, filled_qty=4, filled_avg_price=99.5, order_type="market", type="market",
                            limit_price=None, stop_price=None, extended_hours=False, submitted_at=fill_time,
                            created_at=None, filled_at=fill_time, failed_at=None))
    fake.update(account_settings=lambda tc: {},
                position_details=lambda tc: [{"Stock": "SPY", "Shares": 4.0, "Avg price": 99.5, "Price": 100.0,
                                              "Market value": 400.0, "Unrealized P&L": 2.0, "P&L %": 0.5,
                                              "Today P&L": 1.0}])
    with Lab() as lab, mock.patch.multiple(alp, **fake):
        at = lab.app()
        at.session_state["api_key"] = at.session_state["api_secret"] = "pretend"
        put(at, "source", "Alpaca")
        put(at, "live_symbols", "SPY")
        ok(at.run())
        assert any("Click a row to open its chart" in c.value for c in at.caption)
        at.session_state["pos_chart"] = "SPY"                          # what a click on the SPY row sets
        ok(at.run())
        figs = [p for p in at.get("plotly_chart") if "pos_chart_fig" in str(p.proto.id)]
        assert figs, "the pop-up shows the chart"
        spec = json.loads(figs[0].proto.spec)
        names = [t.get("name") for t in spec["data"]]
        assert "Buy fills" in names, names
        assert any("Avg 99.50" in (a.get("text") or "") for a in spec["layout"].get("annotations", []))
        assert any("Unrealized P&L" in m.label for m in at.metric)


# ---------------------------------------------------------------- stop loss / take profit kept at the broker
def exits_broker(st):
    """broker() plus exit orders, average prices and a quote that the test can move."""
    fake = broker(st)
    st.setdefault("calls", [])

    def submit_exits(tc, sym, qty, side, stop=None, target=None):
        st["calls"].append(("exits", sym, side, qty, stop, target))
        if st.get("refuse_exits"):
            raise RuntimeError(json.dumps({"code": 40310000, "message": "exit orders refused"}))
        n = len(st["calls"])
        leg = NS(id=f"x{n}b", symbol=sym, client_order_id="alpaca-leg", side=side, qty=qty, order_type="stop",
                 status="held", submitted_at=pd.Timestamp.now(tz="UTC"), limit_price=None)
        o = NS(id=f"x{n}", symbol=sym, status="new", client_order_id=alp.EXIT_TAG + str(n), side=side, qty=qty,
               order_type="limit", limit_price=target, submitted_at=pd.Timestamp.now(tz="UTC"), legs=[leg])
        st["open"] += [o, leg]
        return o

    def cancel(tc, oid):
        st["calls"].append(("cancel", oid))
        st["open"][:] = [o for o in st["open"] if o.id != oid and not (oid.startswith("x") and o.id == oid + "b")]

    def market(tc, sym, qty, side):
        st["calls"].append(("market", sym, side, qty))
        if any(alp.is_exit(o) for o in st["open"]):
            raise RuntimeError(json.dumps({"code": 40310000, "message": "insufficient qty available for order"}))
        st["held"][sym] = 0.0
        return NS(id=f"m{len(st['calls'])}", status="filled", symbol=sym, filled_qty=qty, filled_avg_price=100.0)

    def limit(tc, sym, qty, side, session, px):
        st["calls"].append(("limit", sym, side, qty, px))
        st["held"][sym] = 0.0
        return NS(id=f"l{len(st['calls'])}", status="filled", symbol=sym, filled_qty=qty, filled_avg_price=px)
    fake.update(submit_exits=submit_exits, cancel_order=cancel, submit_market=market, submit_any_hours=limit,
                latest_quote=lambda *a, **k: st.get("quote", (0.0, 0.0)), account_settings=lambda tc: {},
                position_details=lambda tc: [{"Stock": s_, "Shares": q, "Avg price": 100.0, "Price": 100.0}
                                             for s_, q in st["held"].items() if q])
    return fake


def exits_engine(strat, sl=1.0, tp=2.0, **kw):
    eng = engine_for(strat)
    eng.cfg = live_engine.replace(eng.cfg, settings=live_engine.replace(eng.cfg.settings, global_stop_pct=sl,
                                                                        global_target_pct=tp), **kw)
    return eng


def test_exits_are_kept_at_the_broker_and_a_filled_stop_is_followed():
    st = {"held": {"SPY": 10.0}, "sent": [], "open": [], "refuse": set(), "session": "regular"}
    alerts = []
    with mock.patch.multiple(alp, **exits_broker(st)), mock.patch.object(live_engine, "THREADED", False), \
            mock.patch.object(notify, "notify", lambda kind, title, text, **k: alerts.append((kind, text))):
        eng = exits_engine(Flat(want=1))
        try:
            eng.poll()
            eng.poll()
            assert [c for c in st["calls"] if c[0] == "exits"] == [("exits", "SPY", "sell", 10.0, 99.0, 102.0)], \
                st["calls"]
            assert eng.state["syms"]["SPY"]["exits"]["ids"] == ["x1", "x1b"]
            assert any("stop loss 99 / take profit 102" in t for k, t in alerts if k == "attempted"), alerts
            # the broker's stop fills: the position is gone and the app does not buy it back
            st["held"]["SPY"] = 0.0
            st["open"].clear()
            eng.poll()
            eng.poll()
            assert not [c for c in st["calls"] if c[0] in ("market", "limit")], st["calls"]
            assert eng.state["syms"]["SPY"]["desired"] == 0 and "exits" not in eng.state["syms"]["SPY"]
        finally:
            eng.stop()
            live_engine.reset()


def test_a_strategy_exit_cancels_the_broker_exits_first():
    st = {"held": {"SPY": 10.0}, "sent": [], "open": [], "refuse": set(), "session": "regular"}
    with mock.patch.multiple(alp, **exits_broker(st)), mock.patch.object(live_engine, "THREADED", False), \
            mock.patch.object(notify, "notify", lambda *a, **k: None):
        eng = exits_engine(Flat(want=1))
        try:
            eng.poll()
            eng.state["syms"]["SPY"]["desired"] = 0                  # the strategy says get out
            eng.poll()
        finally:
            eng.stop()
            live_engine.reset()
    kinds = [c[0] for c in st["calls"]]
    assert kinds[0] == "exits" and kinds[-1] == "market" and set(kinds[1:-1]) == {"cancel"}, st["calls"]
    assert st["held"]["SPY"] == 0.0


def test_outside_regular_hours_the_app_watches_the_levels():
    st = {"held": {"SPY": 10.0}, "sent": [], "open": [], "refuse": set(), "session": "after-hours",
          "quote": (100.4, 100.6)}
    with mock.patch.multiple(alp, **exits_broker(st)), mock.patch.object(live_engine, "THREADED", False), \
            mock.patch.object(notify, "notify", lambda *a, **k: None):
        eng = exits_engine(Flat(want=1))
        try:
            eng.poll()
            assert [c[0] for c in st["calls"]] == ["exits"], "placed (they trigger once regular hours start)"
            st["quote"] = (98.7, 98.9)                                 # below the 99 stop loss after hours
            eng.poll()
            eng.poll()
        finally:
            eng.stop()
            live_engine.reset()
    kinds = [c[0] for c in st["calls"]]
    assert kinds[0] == "exits" and kinds[-1] == "limit" and set(kinds[1:-1]) == {"cancel"}, st["calls"]
    assert st["calls"][-1][2] == "sell" and st["held"]["SPY"] == 0.0
    assert any("stop loss 99 reached" in line for line in eng.state["log"])


def test_refused_exit_orders_are_watched_by_the_app_instead():
    st = {"held": {"SPY": -5.0}, "sent": [], "open": [], "refuse": set(), "session": "regular",
          "refuse_exits": True, "quote": (100.0, 100.2)}
    with mock.patch.multiple(alp, **exits_broker(st)), mock.patch.object(live_engine, "THREADED", False), \
            mock.patch.object(notify, "notify", lambda *a, **k: None):
        eng = exits_engine(Flat(want=-1), sl=0.0, tp=0.5)
        eng.cfg = live_engine.replace(eng.cfg, direction="short",
                                      settings=live_engine.replace(eng.cfg.settings, direction="short"))
        try:
            eng.poll()
            eng.poll()
            assert [c for c in st["calls"] if c[0] == "exits"] == [("exits", "SPY", "buy", 5.0, None, 99.5)], \
                "a short's take profit is below; refused once, not re-sent every check"
            assert "watches these levels itself" in eng.state["trade_errors"][0]["Reason"]
            st["quote"] = (99.3, 99.4)                                 # the take profit is reached
            eng.poll()
        finally:
            eng.stop()
            live_engine.reset()
    assert st["calls"][-1][0] == "market" and st["calls"][-1][2] == "buy" and st["held"]["SPY"] == 0.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
