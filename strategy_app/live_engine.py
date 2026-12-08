"""Live paper trading that keeps running when the web page is refreshed or closed.

One Engine per app server runs the trading loop in its own background thread. The page only sends it settings
(`Config`) and shows its `state`. Nothing here touches Streamlit, so the loop does not depend on any browser tab.
The loop stops when you press Stop, or when the app's server itself stops.

Each check: read the account from the broker, download the newest closed bars for every stock, run the strategy, and
move each stock's paper position toward what the strategy wants. Trade events (order sent, order filled, error) are
recorded in `state["events"]` for the page's pop-ups, and announced with a sound and a desktop notification.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

import data as alp
import live as live_rules
import notify
from engine import backtest

THREADED = True                    # tests switch this off and call poll() themselves
SIDE_TXT = {1: "🟢 LONG", -1: "🔴 SHORT", 0: "⚪ FLAT"}
WORD = {1: "LONG", -1: "SHORT", 0: "FLAT", None: "no position yet"}


@dataclass
class Config:
    """Everything the loop needs, captured from the page. Never read from a browser session."""
    key: tuple                     # stocks, timeframe, strategy, model versions, broker: a change needs Restart
    broker: str                    # "Alpaca" or "Interactive Brokers"
    bk: object                     # the broker's functions (data.py or ibkr.py)
    clients: object                # () -> (trading client, data client)
    strategy: object
    strat_name: str
    params: dict                   # live parameters for each stock
    stocks: list                   # stocks that can trade
    sig_of: dict
    detail_of: dict                # per stock: settings that are picked up at the next closed bar
    settings: object               # engine.Settings for the live run
    direction: str
    tf: str
    intraday: bool
    regular: bool
    overnight: bool
    lookback: int
    refresh: float
    quote_feed: str                # feed for quotes (Alpaca) / bars
    bar_feed: str
    order_qty: int | None
    dollars: float | None
    sync: bool
    place: bool
    anytime: bool
    cushion: float
    reprice: float
    sound: bool = True
    desktop: bool = True
    label: str = ""                # for the banner: "Strategy on SPY, NVDA (5 Min) via Alpaca"

    def size_for(self, price: float) -> int:
        return int(self.order_qty) if self.order_qty is not None else int(float(self.dollars) // max(float(price), 0.01))


def new_state() -> dict:
    return {"running": False, "key": None, "log": [], "syms": {}, "trade_errors": [], "seen_rejects": set(),
            "error": "", "checked": None, "since": None, "paused": "", "events": [], "next_event": 1,
            "rows": [], "account": None, "session": "", "clock": "", "history": None, "history_error": "",
            "watch": {}, "label": "", "place": False, "refresh": 30.0, "waiting": False}


class Engine:
    def __init__(self):
        self.state = new_state()
        self.cfg: Config | None = None
        self.lock = threading.RLock()
        self.thread: threading.Thread | None = None
        self.wake = threading.Event()

    # ------------------------------------------------------------------ control (called by the page)
    def start(self, cfg: Config):
        """Start, or restart with new stocks / strategy. A restart keeps the stocks whose setup did not change."""
        with self.lock:
            st = self.state
            restart = st["running"]
            old = st["syms"] if restart else {}
            st["syms"] = {s: old[s] if s in old and old[s].get("sig") == cfg.sig_of[s] else
                          dict(last_bar=None, last_target=None, desired=None, stop_order_id=None,
                               detail=cfg.detail_of[s], sig=cfg.sig_of[s]) for s in cfg.stocks}
            st.update(running=True, key=cfg.key, checked=None, error="", paused="", since=time.time())
            self.cfg = cfg
            self._publish(cfg)
            self.log(f"{'Restarted' if restart else 'Started'} {cfg.strat_name} on {short_list(cfg.stocks, 12)} {cfg.tf} "
                     f"via {cfg.broker}")
        self._ensure_thread()

    def stop(self):
        with self.lock:
            self.state["running"] = False
            self.log("Stopped")
        self.wake.set()

    def update(self, cfg: Config):
        """New settings from the page for the same stocks and strategy: used from the next check on."""
        with self.lock:
            if self.state["running"] and self.state["key"] == cfg.key:
                self.cfg = cfg
                self._publish(cfg)

    def pause(self, reason: str):
        """While paused the loop keeps checking but sends no orders. '' resumes."""
        with self.lock:
            if reason and not self.state["paused"]:
                self.log(f"Paused: {reason}")
            elif not reason and self.state["paused"]:
                self.log("Resumed")
            self.state["paused"] = reason

    def _publish(self, cfg):
        self.state.update(label=cfg.label, place=cfg.place, refresh=float(cfg.refresh))

    def _ensure_thread(self):
        if not THREADED or (self.thread is not None and self.thread.is_alive()):
            return
        self.thread = threading.Thread(target=self._loop, daemon=True, name="live-trading")
        self.thread.start()

    def _loop(self):
        while self.state["running"]:
            started = time.time()
            try:
                self.poll()
            except Exception as e:                       # never let one bad check end the loop
                with self.lock:
                    self.state["error"] = f"Unexpected error: {alp.error_text(e)}"
                    self.log(self.state["error"])
            self.wake.clear()
            wait = max(1.0, float(self.cfg.refresh if self.cfg else 30) - (time.time() - started))
            self.wake.wait(wait)

    # ------------------------------------------------------------------ helpers
    def log(self, msg: str):
        self.state["log"].insert(0, f"{datetime.now():%H:%M:%S}  {msg}")
        del self.state["log"][300:]

    def event(self, kind: str, text: str):
        """A trade event for the page's pop-up, the sound and the desktop notification."""
        st = self.state
        st["events"].append({"id": st["next_event"], "kind": kind, "text": text, "time": f"{datetime.now():%H:%M:%S}"})
        st["next_event"] += 1
        del st["events"][:-100]
        cfg = self.cfg
        title = {"attempted": "Order sent", "filled": "Order filled", "error": "Trade error"}[kind]
        notify.notify(kind, f"Strategy Lab · {title}", text, sound=bool(cfg and cfg.sound),
                      desktop=bool(cfg and cfg.desktop))

    def send(self, cfg, what: str, submit):
        """Send one order. Raises alp.OrderFailed with the broker's full reason if it is refused or rejected at once."""
        self.event("attempted", what)
        try:
            o = submit()
        except Exception as e:
            raise alp.OrderFailed(what, alp.error_text(e)) from e
        status = str(getattr(o.status, "value", o.status))
        if status == "rejected":
            raise alp.OrderFailed(what, f"{cfg.broker} rejected the order as soon as it arrived (status 'rejected'). "
                                        + (getattr(o, "reason", "") or f"{cfg.broker}'s order record gives no reason.")
                                        + f" Order id {getattr(o, 'id', '?')}.")
        self.state["watch"][str(o.id)] = {"what": what, "status": status}
        if status == "filled":
            self._filled(str(o.id), o)
        return o

    def _filled(self, oid, o):
        w = self.state["watch"].pop(oid, {"what": f"order {oid}"})
        px = getattr(o, "filled_avg_price", None)
        qty = getattr(o, "filled_qty", None)
        self.event("filled", f"{w['what']}: filled" + (f" {float(qty):g} shares" if qty else "")
                   + (f" @ {float(px):.2f}" if px else ""))
        self.log(f"{getattr(o, 'symbol', '')}: FILLED {w['what']}" + (f" @ {float(px):.2f}" if px else ""))

    def trade_error(self, cfg, tc, sym: str, what: str, reason: str):
        """Record a trade error with its whole reason, then make the app match the broker for that stock."""
        self.state["trade_errors"].insert(0, {"Time": f"{datetime.now():%Y-%m-%d %H:%M:%S}", "Stock": sym,
                                              "Order": what, "Reason": reason})
        del self.state["trade_errors"][100:]
        self.log(f"{sym}: TRADE ERROR · {what} · {reason}")
        self.event("error", f"{what}: {reason}")
        return self.resync(cfg, tc, sym)

    def resync(self, cfg, tc, sym: str):
        """Read the stock's position and open orders again from the broker. Where the app's own idea differs, the
        broker wins: the app's target becomes the position the broker holds, so a refused order is not sent again and
        again. While one of the app's orders is still open, the target is left alone until that order is done."""
        bk, me = cfg.bk, self.state["syms"].get(sym)
        try:
            held = float(bk.all_positions(tc).get(sym, 0.0))
            still_open = bk.open_orders(tc, sym)
        except Exception as e:
            self.log(f"{sym}: could not refresh from {cfg.broker}: {alp.error_text(e)}")
            return None
        ids = {str(o.id) for o in still_open}
        notes = []
        if me is not None:
            if me.get("stop_order_id") and me["stop_order_id"] not in ids:
                notes.append("the stop order the app was tracking is no longer open")
                me["stop_order_id"] = None
            actual = int(np.sign(held))
            ours = [o for o in still_open if alp.is_ours(o) and str(o.id) != str(me.get("stop_order_id"))]
            if ours:
                notes.append(f"{len(ours)} of the app's orders are still open, so the target is left as it is for now")
            elif me.get("desired") is not None and me["desired"] != actual or (me.get("desired") is None and actual):
                notes.append(f"the app was aiming for {WORD[me.get('desired')]}, {cfg.broker} shows {WORD[actual]}: "
                             f"now following {cfg.broker}")
                me["desired"] = actual
        self.log(f"{sym}: refreshed from {cfg.broker}: {held:g} shares held, {len(ids)} open order(s). "
                 + ("; ".join(notes) if notes else f"{cfg.broker} matches the app."))
        return held

    def check_orders(self, cfg, tc, orders):
        """Fills and late rejections of the app's own orders, each reported once."""
        st = self.state
        since = pd.Timestamp(st.get("since") or time.time(), unit="s", tz="UTC")
        for o in orders:
            oid, status = str(o.id), str(getattr(o.status, "value", o.status))
            if oid in st["watch"]:
                if status == "filled":
                    self._filled(oid, o)
                elif status in ("canceled", "expired"):
                    st["watch"].pop(oid, None)
            when = o.submitted_at or o.created_at
            if status != "rejected" or not alp.is_ours(o) or oid in st["seen_rejects"] or not when \
                    or pd.Timestamp(when) < since:
                continue
            st["seen_rejects"].add(oid)
            st["watch"].pop(oid, None)
            side = getattr(o.side, "value", o.side)
            what = f"{side} {float(o.qty or 0):g} {o.symbol} ({getattr(o.order_type, 'value', o.order_type)})"
            said = getattr(o, "reason", "")                        # Interactive Brokers says why; Alpaca does not
            self.trade_error(cfg, tc, o.symbol, what, f"{cfg.broker} accepted the order, then rejected it"
                             + (f" at {pd.Timestamp(o.failed_at).tz_convert(alp.NY):%H:%M:%S} ET" if o.failed_at else "")
                             + (f": {said}." if said else
                                f". {cfg.broker}'s order record gives no reason. Common causes: not enough buying "
                                "power, the stock cannot be shorted, or it is not tradable in this session.")
                             + " Order id " + oid + ".")

    def reconcile(self, cfg, tc, dc, sym: str, want: int, qty: int, held: float, stop_id, session: str,
                  last: float) -> str:
        """Move one stock's paper position one step toward `want` (+1 long, 0 flat, -1 short).
        A reversal takes two checks: close first, then open once the close has filled.

        In regular hours it sends market orders. Outside them, with 'any hour' on, it sends day limit orders marked for
        extended hours, priced a cushion past the quote, and re-prices any that have not filled in time.
        Returns a short note for the screen, or ''."""
        bk = cfg.bk
        if int(np.sign(held)) == want:
            return ""
        waiting = bk.open_orders(tc, sym, exclude=stop_id)
        if waiting:
            stale = [o for o in waiting if alp.is_ours(o)
                     and "limit" in str(getattr(o, "order_type", "") or getattr(o, "type", ""))
                     and alp.order_age(o) > cfg.reprice]
            for o in stale:
                bk.cancel_order(tc, str(o.id))
                self.state["watch"].pop(str(o.id), None)
                self.log(f"{sym}: limit order @ {o.limit_price} not filled after {cfg.reprice:g} s, cancelled; "
                         "a new one at a fresh price goes out at the next check")
            if not stale:
                self.log(f"{sym}: waiting for open orders to fill before sending more")
            return "waiting for an order to fill"
        after_hours = session != "regular" and cfg.anytime
        if after_hours and session == "closed":
            return "market closed (weekend or holiday): the order waits for the next session"
        close = held != 0
        side = ("sell" if held > 0 else "buy") if close else ("buy" if want > 0 else "sell")
        n = abs(held) if close else qty
        if n < 1 and not close:
            self.log(f"{sym}: the order size is less than one share at this price, so nothing was sent")
            return "order size under one share"
        what = "to close" if close else f"to open {'long' if want > 0 else 'short'}"
        if after_hours:
            bid, ask = bk.latest_quote(dc, sym, cfg.quote_feed, session)
            px = alp.limit_for(side, bid, ask, last, cfg.cushion)
            o = self.send(cfg, f"{side} {n:g} {sym} {what}, {session} limit @ {px:g}",
                          lambda: bk.submit_any_hours(tc, sym, n, side, session, px))
            self.log(f"{sym}: ORDER {side} {n:g} {what}, {session} limit @ {px:g} → "
                     f"{getattr(o.status, 'value', o.status)}")
        else:
            o = self.send(cfg, f"{side} {n:g} {sym} {what} (market)", lambda: bk.submit_market(tc, sym, n, side))
            self.log(f"{sym}: ORDER {side} {n:g} {what} → {getattr(o.status, 'value', o.status)}"
                     + ("" if session == "regular" else " (waits for the 9:30 open)"))
        return ""

    def step(self, cfg, tc, dc, s, bars, r_live, held, session) -> str:
        """Act on one stock's newest closed bar."""
        me = self.state["syms"].setdefault(s, dict(last_bar=None, last_target=None, desired=None, stop_order_id=None,
                                                   detail=cfg.detail_of[s], sig=cfg.sig_of[s]))
        fs, target, last_bar = r_live.final_state, r_live.final_state["target"], bars.index[-1]
        changed = me["detail"] != cfg.detail_of[s]
        new_bar = last_bar != me["last_bar"]
        if me["last_bar"] is None:
            self.log(f"{s}: first evaluation on bar {last_bar:%Y-%m-%d %H:%M}: strategy is {WORD[target]}")
            me["desired"] = target if cfg.sync else None
        elif new_bar:
            self.log(f"{s}: new bar {last_bar:%Y-%m-%d %H:%M} close {bars.close.iloc[-1]:.2f}")
            want = live_rules.on_new_bar(me["desired"], me["last_target"], me["last_bar"], target, r_live.wanted, changed)
            if changed:
                self.log(f"{s}: new settings are now in use")
            if want != me["desired"]:
                self.log(f"{s}: SIGNAL → {WORD[want]}")
            me["desired"] = want
        if new_bar:
            me["detail"], changed = cfg.detail_of[s], False
        first = me["last_bar"] is None
        note = ""
        bk = cfg.bk
        try:
            if changed and cfg.place and me.get("stop_order_id"):
                bk.cancel_order(tc, me["stop_order_id"])          # it was made with the old settings
                me["stop_order_id"] = None
                self.log(f"{s}: cancelled the waiting stop order: settings changed")
            qty = cfg.size_for(bars.close.iloc[-1])
            if new_bar and cfg.place:
                # cancel last bar's unfilled stop-entry order, place a new one if the strategy wants it
                if me.get("stop_order_id"):
                    bk.cancel_order(tc, me["stop_order_id"])
                    me["stop_order_id"] = None
                so = fs["stop_order"]
                if so and held == 0 and session != "regular" and cfg.anytime and not first:
                    self.log(f"{s}: stop order @ {so[1]:.2f} skipped: stop orders only work in regular hours")
                elif so and held == 0 and not first and qty >= 1:
                    side = "buy" if so[0] > 0 else "sell"
                    o = self.send(cfg, f"{side} stop {qty} {s} @ {so[1]:.2f}",
                                  lambda: bk.submit_stop(tc, s, qty, side, round(float(so[1]), 2)))
                    me["stop_order_id"] = str(o.id)
                    self.log(f"{s}: ORDER {side} stop {qty} @ {so[1]:.2f} for the next bar")
            # While new settings wait for the bar to close, only closing is allowed.
            if cfg.place and me["desired"] is not None and not (changed and held == 0):
                note = self.reconcile(cfg, tc, dc, s, me["desired"], qty, held, me.get("stop_order_id"), session,
                                      float(bars.close.iloc[-1]))
        finally:                             # the bar counts as handled even if an order failed, so it is not retried
            me["last_bar"] = last_bar
            if not changed:                                  # waiting settings must not count as a signal
                me["last_target"] = target
        return note

    def fetch(self, cfg, dc, s):
        """Runs in a worker thread: the newest closed bars for one stock."""
        span = alp.bar_duration(cfg.tf) * int(cfg.lookback)
        start = datetime.now(timezone.utc) - (span * 5.8 if cfg.intraday else span * 1.6) - timedelta(days=5)
        anchor = cfg.strategy.live_start(cfg.params[s])
        if anchor is not None:
            start = anchor.to_pydatetime()
        bars = alp.drop_incomplete_last_bar(cfg.bk.fetch_recent(dc, s, cfg.tf, start, cfg.bar_feed, cfg.regular,
                                                                cfg.overnight), cfg.tf)
        return bars if anchor is not None else bars.iloc[-int(cfg.lookback):]

    # ------------------------------------------------------------------ one check
    def poll(self, cfg: Config | None = None, act: bool = True):
        """One check of every stock. act=False only looks (the page's 'Check account' button while stopped)."""
        with self.lock:
            cfg = cfg or self.cfg
            st = self.state
            if cfg is None:
                return
            active = act and st["running"] and st["key"] == cfg.key and not st["paused"]
            bk = cfg.bk
            try:
                tc, dc = cfg.clients()
                session, clock = bk.market_session(tc)
                acct = bk.account_summary(tc)
                positions = bk.all_positions(tc)
            except Exception as e:
                st["error"] = f"{cfg.broker} error: {alp.error_text(e)}"
                return
            st.update(account=acct, session=session, clock=clock, positions=positions)
            with ThreadPoolExecutor(max_workers=max(1, min(8, len(cfg.stocks)))) as pool:
                jobs = {s: pool.submit(self.fetch, cfg, dc, s) for s in cfg.stocks}
            live_settings = replace(cfg.settings, eod_flat=False)
            rows, problems, waiting = [], [], False
            for s in cfg.stocks:
                held = float(positions.get(s, 0.0))
                row = {"Stock": s, "Held (shares)": held, "Strategy wants": "", "Trading toward": "",
                       "Last close": None, "Last closed bar": None, "Note": ""}
                rows.append(row)
                try:
                    bars = jobs[s].result()
                except Exception as e:
                    row["Note"] = f"data request failed: {alp.error_text(e)}"
                    problems.append(f"{s}: {row['Note']}")
                    continue
                if len(bars) < 30:
                    row["Note"] = "not enough closed bars yet"
                    continue
                p = cfg.params[s]
                r_live = backtest(bars, cfg.strategy.run(bars, **p), replace(live_settings, warmup=cfg.strategy.warmup(p)))
                fs = r_live.final_state
                if active:
                    try:
                        row["Note"] = self.step(cfg, tc, dc, s, bars, r_live, held, session)
                    except Exception as e:
                        what, reason = (e.what, e.reason) if isinstance(e, alp.OrderFailed) else \
                            ("checking orders and positions", alp.error_text(e))
                        fresh = self.trade_error(cfg, tc, s, what, reason)
                        row["Note"] = f"trade error: {reason}"
                        problems.append(f"{s}: trade error ({what}): {reason}")
                        if fresh is not None:
                            row["Held (shares)"] = fresh             # the broker's figure, read again after the error
                me = st["syms"].get(s) if active else None
                row.update({"Strategy wants": SIDE_TXT[fs["target"]], "Last close": round(float(bars.close.iloc[-1]), 2),
                            "Last closed bar": f"{bars.index[-1]:%Y-%m-%d %H:%M}"})
                if me:
                    row["Trading toward"] = SIDE_TXT[me["desired"]] if me["desired"] is not None else "waiting for a signal"
                    if me["detail"] != cfg.detail_of[s]:
                        row["Note"] = row["Note"] or "new settings wait for the next bar"
                        waiting = True
                if fs["stop_order"] and not row["Note"]:
                    row["Note"] = f"stop order @ {fs['stop_order'][1]:.2f}"
            try:
                st["history"] = bk.order_list(tc)
                st["history_error"] = ""
                if active and cfg.place:
                    self.check_orders(cfg, tc, st["history"])
            except Exception as e:
                st["history_error"] = alp.error_text(e)
            st.update(rows=rows, waiting=waiting, looked=time.time())
            if st["running"]:
                st["error"] = " ".join(problems)
                if active:
                    st["checked"] = time.time()


def short_list(names, n: int = 6) -> str:
    names = list(names)
    return ", ".join(names) if len(names) <= n else ", ".join(names[:n]) + f" and {len(names) - n} more"


_engine: Engine | None = None
_engine_lock = threading.Lock()


def get() -> Engine:
    """The one engine for this app server (it outlives page refreshes and browser tabs)."""
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = Engine()
        return _engine


def reset():
    """Forget the engine (tests). Stops its loop first."""
    global _engine
    with _engine_lock:
        if _engine is not None:
            _engine.state["running"] = False
            _engine.wake.set()
        _engine = None
