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

# Failed orders: only closing orders are retried. Outside regular hours a close is first tried with limit orders; after
# LIMIT_TRIES failed or unfilled limits it goes out as a market order. After MAX_CLOSE_TRIES failures in all the app
# gives up, follows the broker and asks you to close the stock by hand.
LIMIT_TRIES = 2
MAX_CLOSE_TRIES = 5
FLATTEN_EVERY = 5.0                # seconds between checks while closing every position
ACCOUNT_EVERY = 60.0               # seconds between refreshes of the account, its settings, positions and orders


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
    broker_exits: bool = True      # keep the global stop loss / take profit as real orders at the broker

    def size_for(self, price: float) -> int:
        return int(self.order_qty) if self.order_qty is not None else int(float(self.dollars) // max(float(price), 0.01))


def new_state() -> dict:
    return {"running": False, "key": None, "log": [], "syms": {}, "trade_errors": [], "seen_rejects": set(),
            "error": "", "checked": None, "since": None, "paused": "", "events": [], "next_event": 1,
            "rows": [], "account": None, "session": "", "clock": "", "history": None, "history_error": "",
            "watch": {}, "label": "", "place": False, "refresh": 30.0, "waiting": False,
            "positions": {}, "account_settings": {}, "position_details": [], "account_at": None, "account_tried": None,
            "account_error": "", "flatten": []}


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
            if st["flatten"]:
                self.log(f"Close all ended by Start; not yet closed: {', '.join(st['flatten'])}")
                st["flatten"] = []
            st.update(running=True, key=cfg.key, checked=None, error="", paused="", since=time.time())
            self.cfg = cfg
            self._publish(cfg)
            self.log(f"{'Restarted' if restart else 'Started'} {cfg.strat_name} on {short_list(cfg.stocks, 12)} {cfg.tf} "
                     f"via {cfg.broker}")
        self._ensure_thread()
        self.wake.set()                                  # a restart checks at once instead of at the next due time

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
        """Check the strategy every `refresh` seconds, and the account every ACCOUNT_EVERY seconds in between."""
        next_poll = 0.0
        while self.state["running"] or self.state["flatten"]:
            try:
                if self.state["flatten"]:
                    self.flatten_step()
                elif self.state["running"] and time.time() >= next_poll:
                    next_poll = time.time() + float(self.cfg.refresh if self.cfg else 30)
                    self.poll()
                elif self.account_due():
                    self.refresh_account()
            except Exception as e:                       # never let one bad check end the loop
                with self.lock:
                    self.state["error"] = f"Unexpected error: {alp.error_text(e)}"
                    self.log(self.state["error"])
            self.wake.clear()
            due = min(next_poll, (self.state.get("account_tried") or 0) + ACCOUNT_EVERY)
            if self.state["flatten"]:
                due = min(due, time.time() + FLATTEN_EVERY)
            if self.wake.wait(max(1.0, due - time.time())):
                next_poll = 0.0                          # woken by Start or new settings: check now

    # ------------------------------------------------------------------ the account
    def account_due(self) -> bool:
        return time.time() - (self.state.get("account_tried") or 0) >= ACCOUNT_EVERY

    def read_account(self, cfg, tc):
        """Account figures, settings and positions, straight from the broker (it is the golden source)."""
        st, bk = self.state, cfg.bk
        st["account_tried"] = time.time()
        acct = bk.account_summary(tc)
        positions = bk.all_positions(tc)
        st.update(account=acct, positions=positions, account_at=time.time())
        extra = []
        for key, fn in (("account_settings", "account_settings"), ("position_details", "position_details")):
            try:
                st[key] = getattr(bk, fn)(tc)
            except Exception as e:
                extra.append(f"{fn.replace('_', ' ')}: {alp.error_text(e)}")
        st["account_error"] = "; ".join(extra)
        return acct, positions

    def refresh_account(self, cfg: Config | None = None):
        """Refresh the account, its settings, every position and the order history (no trading)."""
        with self.lock:
            cfg = cfg or self.cfg
            if cfg is None:
                return
            st = self.state
            try:
                tc, _ = cfg.clients()
                session, clock = cfg.bk.market_session(tc)
                st.update(session=session, clock=clock)
                self.read_account(cfg, tc)
                st["history"] = cfg.bk.order_list(tc)
                st["history_error"] = ""
                if st["running"] and st["key"] == cfg.key and cfg.place:
                    self.check_orders(cfg, tc, st["history"])     # fills and rejections are announced promptly
            except Exception as e:
                st["account_tried"] = time.time()
                st["account_error"] = f"{cfg.broker} error: {alp.error_text(e)}"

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

    def send(self, cfg, what: str, submit, close: bool = False):
        """Send one order. Raises alp.OrderFailed with the broker's full reason if it is refused or rejected at once;
        its `.closing` says whether the order was closing a position (only those are retried)."""
        self.event("attempted", what)
        try:
            o = submit()
        except Exception as e:
            err = alp.OrderFailed(what, alp.error_text(e))
            err.closing = close
            raise err from e
        status = str(getattr(o.status, "value", o.status))
        if status == "rejected":
            err = alp.OrderFailed(what, f"{cfg.broker} rejected the order as soon as it arrived (status 'rejected'). "
                                        + (getattr(o, "reason", "") or f"{cfg.broker}'s order record gives no reason.")
                                        + f" Order id {getattr(o, 'id', '?')}.")
            err.closing = close
            raise err
        self.state["watch"][str(o.id)] = {"what": what, "status": status, "close": close}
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

    def close_failed(self, sym: str) -> tuple[bool, str]:
        """Count one failed or unfilled closing order. Returns (retry?, what happens next)."""
        me = self.state["syms"].get(sym)
        if me is None:
            return False, ""
        n = me["close_tries"] = me.get("close_tries", 0) + 1
        if n >= MAX_CLOSE_TRIES:
            me["close_tries"], me["gave_up"] = 0, True
            return False, (f"Gave up after {n} tries to close {sym}: the app now follows the broker's position. "
                           f"Close {sym} by hand.")
        nxt = "as a market order" if n >= LIMIT_TRIES else "again"
        return True, f"Closing orders are retried: try {n + 1} of {MAX_CLOSE_TRIES} goes out {nxt} at the next check."

    def trade_error(self, cfg, tc, sym: str, what: str, reason: str, closing: bool | None = None):
        """Record a trade error with its whole reason, then make the app match the broker for that stock.
        closing: True for a failed order that was closing a position (retried, so the app keeps aiming to close),
        False for any other failed order (not retried), None for an error that was not an order."""
        retry = False
        if closing:
            retry, plan = self.close_failed(sym)
        else:
            plan = "Opening orders are not retried: the app follows the broker." if closing is False else ""
        reason = f"{reason} {plan}".strip()
        self.state["trade_errors"].insert(0, {"Time": f"{datetime.now():%Y-%m-%d %H:%M:%S}", "Stock": sym,
                                              "Order": what, "Reason": reason})
        del self.state["trade_errors"][100:]
        self.log(f"{sym}: TRADE ERROR · {what} · {reason}")
        self.event("error", f"{what}: {reason}")
        return self.resync(cfg, tc, sym, keep=retry)

    def resync(self, cfg, tc, sym: str, keep: bool = False):
        """Read the stock's position and open orders again from the broker. Where the app's own idea differs, the
        broker wins: the app's target becomes the position the broker holds, so a refused order is not sent again and
        again. While one of the app's orders is still open, the target is left alone until that order is done.
        keep=True (a failed close that will be retried) leaves the target alone so the close is tried again."""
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
            elif keep and actual:
                notes.append(f"{cfg.broker} still shows {WORD[actual]}: the app keeps trying to close it")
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
            w = st["watch"].pop(oid, None) or {}
            if w.get("exit"):
                me = st["syms"].get(o.symbol) or {}
                if me.get("exits"):
                    me["exits"].update(ids=[], failed=True)
                self.trade_error(cfg, tc, o.symbol, w["what"], f"{cfg.broker} rejected the stop loss / take profit "
                                 f"order. The app watches these levels itself instead. Order id {oid}.")
                continue
            side = getattr(o.side, "value", o.side)
            what = w.get("what") or f"{side} {float(o.qty or 0):g} {o.symbol} ({getattr(o.order_type, 'value', o.order_type)})"
            said = getattr(o, "reason", "")                        # Interactive Brokers says why; Alpaca does not
            self.trade_error(cfg, tc, o.symbol, what, f"{cfg.broker} accepted the order, then rejected it"
                             + (f" at {pd.Timestamp(o.failed_at).tz_convert(alp.NY):%H:%M:%S} ET" if o.failed_at else "")
                             + (f": {said}." if said else
                                f". {cfg.broker}'s order record gives no reason. Common causes: not enough buying "
                                "power, the stock cannot be shorted, or it is not tradable in this session.")
                             + " Order id " + oid + ".", closing=bool(w.get("close")))

    def reconcile(self, cfg, tc, dc, sym: str, want: int, qty: int, held: float, stop_id, session: str,
                  last: float) -> str:
        """Move one stock's paper position one step toward `want` (+1 long, 0 flat, -1 short).
        A reversal takes two checks: close first, then open once the close has filled.

        In regular hours it sends market orders. Outside them, with 'any hour' on, it sends day limit orders marked for
        extended hours, priced a cushion past the quote, and re-prices any that have not filled in time.
        Returns a short note for the screen, or ''."""
        bk = cfg.bk
        me = self.state["syms"].setdefault(sym, {})
        if int(np.sign(held)) == want or held == 0:
            me["close_tries"] = 0                   # nothing left to close: the next close starts counting afresh
        if int(np.sign(held)) == want:
            return ""
        keep = set((me.get("exits") or {}).get("ids") or [])
        waiting = [o for o in bk.open_orders(tc, sym, exclude=stop_id) if not alp.is_exit(o) and str(o.id) not in keep]
        if waiting:
            done = me.setdefault("cancelled", [])  # orders the app already cancelled (the broker may still list them)
            stale = [o for o in waiting if alp.is_ours(o) and str(o.id) not in done
                     and "limit" in str(getattr(o, "order_type", "") or getattr(o, "type", ""))
                     and alp.order_age(o) > cfg.reprice]
            for o in stale:
                bk.cancel_order(tc, str(o.id))
                done.append(str(o.id))
                del done[:-50]
                self.state["watch"].pop(str(o.id), None)
                side = str(getattr(o.side, "value", o.side)).lower()
                if (held > 0 and side == "sell") or (held < 0 and side == "buy"):          # it was closing
                    retry, plan = self.close_failed(sym)
                    if not retry:
                        me["desired"] = int(np.sign(held))
                        self.event("error", f"{sym}: closing limit @ {o.limit_price} never filled. {plan}")
                    self.log(f"{sym}: closing limit order @ {o.limit_price} not filled after {cfg.reprice:g} s, "
                             f"cancelled. {plan}")
                else:                                                                       # it was opening
                    me["desired"], me["adopt"] = None, True
                    self.log(f"{sym}: opening limit order @ {o.limit_price} not filled after {cfg.reprice:g} s, "
                             "cancelled. Opening orders are not retried: waiting for the next signal")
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
        if close:                      # the broker holds the shares for open exit orders, so those go first
            self.drop_exits(cfg, tc, sym, "the position is being closed")
        tries = me.get("close_tries", 0) if close else 0
        if tries:
            what += f" (try {tries + 1} of {MAX_CLOSE_TRIES})"
        px = 0.0
        if after_hours and tries < LIMIT_TRIES:
            bid, ask = bk.latest_quote(dc, sym, cfg.quote_feed, session)
            px = alp.limit_for(side, bid, ask, last, cfg.cushion)
            if not px > 0:
                self.log(f"{sym}: no quote or last price to set a limit price, so a market order is sent instead")
        if px > 0:
            o = self.send(cfg, f"{side} {n:g} {sym} {what}, {session} limit @ {px:g}",
                          lambda: bk.submit_any_hours(tc, sym, n, side, session, px), close=close)
            self.log(f"{sym}: ORDER {side} {n:g} {what}, {session} limit @ {px:g} → "
                     f"{getattr(o.status, 'value', o.status)}")
        else:
            fallback = after_hours and close and tries >= LIMIT_TRIES   # the limit kept failing: make sure it closes
            o = self.send(cfg, f"{side} {n:g} {sym} {what} (market"
                          + (f", after {tries} failed limit orders)" if fallback else ")"),
                          lambda: bk.submit_market(tc, sym, n, side), close=close)
            self.log(f"{sym}: ORDER {side} {n:g} {what} → {getattr(o.status, 'value', o.status)}"
                     + ("" if session == "regular" else
                        " (market orders only work in regular hours: it waits for the 9:30 open)"))
        return ""

    # ------------------------------------------------------------------ stop loss / take profit at the broker
    def drop_exits(self, cfg, tc, sym: str, why: str, wait: bool = True):
        """Cancel the stop loss / take profit kept at the broker for one stock, including ones left from an earlier
        run. wait=True waits (up to 3 s) until the broker has let go of the shares they held."""
        me = self.state["syms"].get(sym) or {}
        ex = me.pop("exits", None)
        todo = set((ex or {}).get("ids") or [])
        try:
            todo |= {str(o.id) for o in cfg.bk.open_orders(tc, sym) if alp.is_exit(o)}
        except Exception:
            pass
        for oid in todo:
            cfg.bk.cancel_order(tc, oid)
            self.state["watch"].pop(oid, None)
        if todo and wait:
            deadline = time.time() + 3
            while time.time() < deadline:
                try:
                    if not todo & {str(o.id) for o in cfg.bk.open_orders(tc, sym)}:
                        break
                except Exception:
                    break
                time.sleep(0.25)
        if todo:
            self.log(f"{sym}: cancelled its stop loss / take profit at {cfg.broker}: {why}")

    def keep_exits(self, cfg, tc, dc, sym: str, held: float, avg, session: str, last: float) -> str:
        """Keep the global stop loss / take profit as real orders at the broker, priced from the broker's average
        price, and in line with the position. Outside regular hours (when stop orders do not trigger) and if the
        broker refused them, the app checks the price itself at every check and closes the position when a level is
        reached."""
        me = self.state["syms"].get(sym)
        s = cfg.settings
        if me is None:
            return ""
        on = cfg.broker_exits and (s.global_stop_pct > 0 or s.global_target_pct > 0)
        ex = me.get("exits")
        if not on or held == 0 or not avg:
            if ex:
                self.drop_exits(cfg, tc, sym, "turned off" if not on else "no position", wait=False)
            return ""
        if me.get("desired") is not None and me["desired"] != int(np.sign(held)):
            return ""                                                # the app is closing or reversing it anyway
        d = 1 if held > 0 else -1
        avg = float(avg)
        stop = alp.tick(avg * (1 - d * s.global_stop_pct / 100)) if s.global_stop_pct > 0 else None
        tgt = alp.tick(avg * (1 + d * s.global_target_pct / 100)) if s.global_target_pct > 0 else None
        if session != "regular" or (ex and ex.get("failed")):
            px = float(last)
            try:
                bid, ask = cfg.bk.latest_quote(dc, sym, cfg.quote_feed, session)
                if bid and ask and ask >= bid:
                    px = (float(bid) + float(ask)) / 2
            except Exception:
                pass
            hit = (f"stop loss {stop:g}" if stop is not None and (px - stop) * d <= 0 else
                   f"take profit {tgt:g}" if tgt is not None and (px - tgt) * d >= 0 else "")
            if hit:
                self.drop_exits(cfg, tc, sym, f"{hit} reached")
                me["desired"] = 0
                self.log(f"{sym}: {hit} reached at {px:.2f} ({session}): closing now")
                return self.reconcile(cfg, tc, dc, sym, 0, 0, held, me.get("stop_order_id"), session,
                                      px) or f"{hit} reached: closing"
        n = abs(held)
        same = ex and ex["qty"] == n and ex["stop"] == stop and ex["target"] == tgt
        if same:
            return "stop loss / take profit watched by the app" if ex.get("failed") else ""
        self.drop_exits(cfg, tc, sym, "new levels" if ex else "clearing old ones")
        side = "sell" if held > 0 else "buy"
        what = (f"{side} {n:g} {sym} exits at {cfg.broker}: " + " / ".join(
            x for x in (f"stop loss {stop:g}" if stop is not None else "",
                        f"take profit {tgt:g}" if tgt is not None else "") if x))
        try:
            o = self.send(cfg, what, lambda: cfg.bk.submit_exits(tc, sym, n, side, stop, tgt))
        except alp.OrderFailed as e:
            me["exits"] = {"ids": [], "qty": n, "stop": stop, "target": tgt, "failed": True}
            self.trade_error(cfg, tc, sym, e.what, f"{e.reason} The app watches these levels itself instead and "
                                                   "closes the position when one is reached.")
            return "stop loss / take profit watched by the app"
        ids = [str(o.id)] + [str(leg.id) for leg in (getattr(o, "legs", None) or [])]
        for oid in ids:
            self.state["watch"][oid] = {"what": what, "status": "new", "close": False, "exit": True}
        me["exits"] = {"ids": ids, "qty": n, "stop": stop, "target": tgt}
        self.log(f"{sym}: {what} (kept at {cfg.broker} until filled or cancelled)")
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
        if me.pop("adopt", False) and me["desired"] is None:
            me["desired"] = int(np.sign(held))        # an unfilled opening order was dropped: take what the broker holds
            self.log(f"{s}: following {cfg.broker}: {WORD[me['desired']]}")
        first = me["last_bar"] is None
        note = ""
        bk = cfg.bk
        if me.get("exits") and held == 0:
            ex = me["exits"]
            self.drop_exits(cfg, tc, s, "the position is closed", wait=False)
            me["desired"], me["close_tries"] = 0, 0
            self.log(f"{s}: the position was closed at {cfg.broker} (stop loss {ex['stop']} / take profit "
                     f"{ex['target']}, or by hand): following {cfg.broker}, waiting for the next signal")
            note = "closed by its stop loss / take profit"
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
                                      float(bars.close.iloc[-1])) or note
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

    # ------------------------------------------------------------------ close every position
    def close_all(self, cfg: Config):
        """The page's 'Close all positions' button: stop live trading so nothing reopens, cancel every open order,
        then close every position in the account. Closing orders follow the usual rules: market in regular hours;
        outside them limit orders first and a market order after LIMIT_TRIES, retried up to MAX_CLOSE_TRIES."""
        with self.lock:
            st = self.state
            if st["running"]:
                st["running"] = False
                self.log("Stopped live trading: closing all positions")
            self.cfg = cfg
            tc, _ = cfg.clients()
            cfg.bk.cancel_all_orders(tc)
            positions = {s: q for s, q in cfg.bk.all_positions(tc).items() if q}
            for s in positions:
                me = st["syms"].setdefault(s, {})
                me.update(close_tries=0, gave_up=False, desired=0, stop_order_id=None)
                me.pop("exits", None)                       # cancelled with every other open order
            st["flatten"] = sorted(positions)
            st["watch"].clear()
            self.log(f"CLOSE ALL: cancelled every open order; closing {len(positions)} position(s): "
                     + (short_list(sorted(positions), 30) or "none"))
            self.event("attempted", f"Close all positions: {len(positions)} to close" if positions
                       else "Close all positions: there were none")
        if positions:
            time.sleep(0.5)                               # let the broker finish the cancels before closing
            self.flatten_step()
            self._ensure_thread()
            self.wake.set()

    def flatten_step(self):
        """One round of closing every position on the close-all list."""
        with self.lock:
            st, cfg = self.state, self.cfg
            if not st["flatten"] or cfg is None:
                return
            bk = cfg.bk
            try:
                tc, dc = cfg.clients()
                session, clock = bk.market_session(tc)
                st.update(session=session, clock=clock)
                _, positions = self.read_account(cfg, tc)
                prices = {r["Stock"]: r.get("Price") for r in st.get("position_details") or []}
            except Exception as e:
                st["error"] = f"{cfg.broker} error while closing all positions: {alp.error_text(e)}"
                return
            for s in list(st["flatten"]):
                me = st["syms"].setdefault(s, {})
                held = float(positions.get(s, 0.0))
                if held == 0:
                    st["flatten"].remove(s)
                    self.log(f"{s}: closed")
                    continue
                try:
                    self.reconcile(cfg, tc, dc, s, 0, 0, held, None, session, float(prices.get(s) or 0.0))
                except Exception as e:
                    what, reason = (e.what, e.reason) if isinstance(e, alp.OrderFailed) else                         ("closing the position", alp.error_text(e))
                    self.trade_error(cfg, tc, s, what, reason, closing=True)
                if me.pop("gave_up", False):
                    st["flatten"].remove(s)
            try:
                st["history"] = bk.order_list(tc)
                self.check_orders(cfg, tc, st["history"])
            except Exception as e:
                st["history_error"] = alp.error_text(e)
            if not st["flatten"]:
                self.log("CLOSE ALL: finished")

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
                st.update(session=session, clock=clock)
                acct, positions = self.read_account(cfg, tc)
            except Exception as e:
                st["error"] = f"{cfg.broker} error: {alp.error_text(e)}"
                return
            with ThreadPoolExecutor(max_workers=max(1, min(8, len(cfg.stocks)))) as pool:
                jobs = {s: pool.submit(self.fetch, cfg, dc, s) for s in cfg.stocks}
            live_settings = replace(cfg.settings, eod_flat=False)
            details = {r["Stock"]: r for r in st.get("position_details") or []}       # the broker's average prices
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
                        if cfg.place:
                            avg = (details.get(s) or {}).get("Avg price")
                            row["Note"] = self.keep_exits(cfg, tc, dc, s, held, avg, session,
                                                          float(bars.close.iloc[-1])) or row["Note"]
                    except Exception as e:
                        what, reason = (e.what, e.reason) if isinstance(e, alp.OrderFailed) else \
                            ("checking orders and positions", alp.error_text(e))
                        closing = getattr(e, "closing", False) if isinstance(e, alp.OrderFailed) else None
                        fresh = self.trade_error(cfg, tc, s, what, reason, closing=closing)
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
