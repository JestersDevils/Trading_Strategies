"""Interactive Brokers market data and PAPER trading (ib_async, through TWS or IB Gateway on this computer).

The functions here have the same names and arguments as the Alpaca ones in data.py, so the app can use either
broker: where data.py takes an Alpaca client, these take the IB `Session` from connect(). Orders come back as
simple records with the same fields as Alpaca's, so the trade history and error checks work for both.

Before using it: log in to TWS (or IB Gateway) with your PAPER login and turn on the API
(Configure > API > Settings > 'Enable ActiveX and Socket Clients'). Paper TWS listens on port 7497, paper IB Gateway
on 4002. Orders are refused for any account that is not a paper account (paper accounts start with D).

ib_async needs an asyncio event loop, but Streamlit runs the page in plain threads. So one background thread
owns the loop and the connection, and every call below is handed to that thread and waited for.
"""
from __future__ import annotations

import asyncio
import math
import threading
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pandas as pd

import data as alp                                  # shared helpers: timeframes, sessions, limit prices, order tags

NY = alp.NY
FEED = "ib"                                         # part of the stored file names: IB bars are kept apart
IB_BAR = {"1 Min": "1 min", "5 Min": "5 mins", "15 Min": "15 mins", "30 Min": "30 mins",
          "1 Hour": "1 hour", "4 Hour": "4 hours", "1 Day": "1 day", "1 Week": "1 week"}
# How much history one request asks for, inside IB's limits for each bar size.
CHUNK = {"1 Min": ("1 D", timedelta(days=1)), "5 Min": ("1 W", timedelta(days=7)),
         "15 Min": ("1 W", timedelta(days=7)), "30 Min": ("1 M", timedelta(days=28)),
         "1 Hour": ("1 M", timedelta(days=28)), "4 Hour": ("1 M", timedelta(days=28))}
DONE = {"Filled", "Cancelled", "ApiCancelled", "Inactive"}
STATUS = {"PendingSubmit": "pending_new", "ApiPending": "pending_new", "PreSubmitted": "new", "Submitted": "new",
          "PendingCancel": "pending_cancel", "Filled": "filled", "Cancelled": "canceled", "ApiCancelled": "canceled",
          "Inactive": "rejected"}
TYPES = {"MKT": "market", "LMT": "limit", "STP": "stop", "STP LMT": "stop_limit"}
NOTICES = {399, 2104, 2106, 2107, 2108, 2158, 10167, 10197}     # IB messages that are information, not refusals


class IBOrderError(Exception):
    """Interactive Brokers refused an order. The text is everything IB said, with its error codes."""


# --------------------------------------------------------------------------- connection
class Session:
    """One connection to TWS / IB Gateway, with its own event loop thread."""

    def __init__(self, host: str, port: int, client_id: int, account: str = ""):
        self.host, self.port, self.client_id, self.wanted_account = host, int(port), int(client_id), account
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True, name=f"ib-{client_id}")
        self.thread.start()
        self.ib = None
        self.contracts: dict[str, object] = {}
        self.hours: dict[str, tuple] = {}
        self.lock = threading.Lock()

    def run(self, make, timeout: float = 120):
        """Run make() (a coroutine function) on the loop thread and wait for its result."""
        return asyncio.run_coroutine_threadsafe(make(), self.loop).result(timeout)

    def ensure(self) -> "Session":
        with self.lock:
            if self.ib is not None and self.ib.isConnected():
                return self

            async def go():
                from ib_async import IB
                ib = IB()
                await ib.connectAsync(self.host, self.port, clientId=self.client_id, timeout=10,
                                      account=self.wanted_account)
                return ib
            try:
                self.ib = self.run(go, 30)
            except Exception as e:
                self.ib = None
                raise ConnectionError(
                    f"Could not connect to TWS / IB Gateway at {self.host}:{self.port} (client id {self.client_id}). "
                    f"Is it running and logged in, with the API turned on? ({type(e).__name__}: {e})") from e
            return self

    @property
    def account(self) -> str:
        accounts = self.ib.managedAccounts()
        if self.wanted_account:
            if self.wanted_account not in accounts:
                raise ValueError(f"Account {self.wanted_account} is not in this login. It has: {', '.join(accounts)}")
            return self.wanted_account
        return accounts[0] if accounts else ""

    def contract(self, symbol: str, exchange: str = "SMART"):
        key = (symbol.upper(), exchange)
        if key not in self.contracts:
            async def go():
                from ib_async import Stock
                found = await self.ib.qualifyContractsAsync(Stock(symbol.upper(), exchange, "USD"))
                return found[0] if found else None
            c = self.run(go)
            if c is None or not getattr(c, "conId", 0):
                raise ValueError(f"Interactive Brokers doesn't know the US stock '{symbol.upper()}'"
                                 + (f" on {exchange}" if exchange != "SMART" else ""))
            self.contracts[key] = c
        return self.contracts[key]

    def close(self):
        if self.ib is not None:
            self.loop.call_soon_threadsafe(self.ib.disconnect)


_sessions: dict[tuple, Session] = {}
_sessions_lock = threading.Lock()


def connect(host: str = "127.0.0.1", port: int = 7497, client_id: int = 27, account: str = "") -> Session:
    """The shared connection for these details, connecting if needed."""
    key = (host or "127.0.0.1", int(port), int(client_id), (account or "").upper())
    with _sessions_lock:
        sess = _sessions.get(key)
        if sess is None:
            for other_key, other in list(_sessions.items()):       # IB allows one connection per client id
                if other_key[2] == key[2]:
                    other.close()
                    del _sessions[other_key]
            sess = _sessions[key] = Session(*key)
    return sess.ensure()


def is_paper(account: str) -> bool:
    """IB paper accounts start with D (DU... for individuals). Live accounts start with U."""
    return account.upper().startswith("D")


def paper_account(sess: Session) -> str:
    """The account to trade, refusing anything that is not a paper account."""
    acct = sess.account
    if not is_paper(acct):
        raise PermissionError(f"Account {acct} is not a paper account. This app only trades paper accounts: log in to "
                              "TWS or IB Gateway with your paper trading login.")
    return acct


# --------------------------------------------------------------------------- market data
def _frame(bars, daily: bool) -> pd.DataFrame:
    if not bars:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"],
                            index=pd.DatetimeIndex([], tz=NY, name="timestamp"), dtype=float)
    rows = [(b.date, b.open, b.high, b.low, b.close, max(float(b.volume), 0.0)) for b in bars]
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    if daily:                                       # dates: label each day at midnight New York time
        idx = pd.DatetimeIndex(pd.to_datetime(df.pop("ts"))).tz_localize(NY)
    else:
        idx = pd.DatetimeIndex(pd.to_datetime(df.pop("ts"), utc=True)).tz_convert(NY)
    df.index = idx.rename("timestamp")
    df = df.astype(float)
    return df[~df.index.duplicated(keep="last")].sort_index()


def weekly(df: pd.DataFrame) -> pd.DataFrame:
    """Daily bars to weekly bars, each labelled on the Monday of its week."""
    if df.empty:
        return df
    monday = df.index.normalize() - pd.to_timedelta(df.index.day_of_week, unit="D")
    g = df.groupby(monday)
    out = pd.DataFrame({"open": g.open.first(), "high": g.high.max(), "low": g.low.min(),
                        "close": g.close.last(), "volume": g.volume.sum()})
    out.index = pd.DatetimeIndex(out.index, name="timestamp")
    return out


def fetch_bars(sess: Session, symbol: str, tf_label: str, start: datetime, end: datetime | None = None,
               feed: str = FEED, regular_hours: bool = True) -> pd.DataFrame:
    """Download bars and return a DataFrame indexed by New York time with open/high/low/close/volume.

    Intraday bars are IB's TRADES bars, 4 am - 8 pm (adjusted for splits, not dividends). Daily and weekly bars are
    ADJUSTED_LAST (adjusted for splits and dividends); weekly bars are built from the daily ones."""
    sess.ensure()
    contract = sess.contract(symbol)
    now = datetime.now(timezone.utc)
    end = min(end or now, now)
    if not alp.is_intraday(tf_label):
        years = max(1, math.ceil((now - start).days / 365.25 + 0.05))

        async def daily():                          # IB only adjusts a request that ends now
            return await sess.ib.reqHistoricalDataAsync(contract, "", f"{years} Y", "1 day", "ADJUSTED_LAST",
                                                        useRTH=True, formatDate=1, timeout=120)
        df = _frame(sess.run(daily, 180), daily=True)
        if tf_label == "1 Week":
            df = weekly(df)
        lo = pd.Timestamp(start).tz_convert(NY).normalize() - pd.Timedelta(days=6 if tf_label == "1 Week" else 0)
        return df[(df.index >= lo) & (df.index <= pd.Timestamp(end).tz_convert(NY))]

    duration, step = CHUNK[tf_label]

    async def first_trade():
        try:
            return await sess.ib.reqHeadTimeStampAsync(contract, "TRADES", useRTH=False, formatDate=2)
        except Exception:
            return None
    head = sess.run(first_trade)
    if isinstance(head, datetime):
        start = max(start, head if head.tzinfo else head.replace(tzinfo=timezone.utc))
    parts, cursor = [], end
    while cursor > start:
        async def chunk(at=cursor):
            return await sess.ib.reqHistoricalDataAsync(contract, at.astimezone(timezone.utc), duration,
                                                        IB_BAR[tf_label], "TRADES", useRTH=False, formatDate=2,
                                                        timeout=120)
        part = _frame(sess.run(chunk, 180), daily=False)
        if len(part):
            parts.append(part)
            cursor = min(part.index[0].tz_convert("UTC").to_pydatetime(), cursor - step)
        else:
            cursor -= step                              # a holiday week, or before the symbol's first trade
    df = pd.concat(parts) if parts else _frame([], False)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]
    return alp.regular_only(df, tf_label) if regular_hours else df


def fetch_recent(sess: Session, symbol: str, tf_label: str, start: datetime, feed: str = FEED,
                 regular_hours: bool = True, overnight: bool = False) -> pd.DataFrame:
    """Bars up to now for the live loop. IB's bars cover 4 am - 8 pm; there are no overnight bars."""
    return fetch_bars(sess, symbol, tf_label, start, None, feed, regular_hours)


def latest_quote(sess: Session, symbol: str, feed: str = FEED, session: str = "regular") -> tuple[float, float]:
    """(bid, ask). Without a live quote subscription IB sends no quotes, so this returns zeros and the limit price is
    set from the last bar's close instead (see data.limit_for)."""
    return 0.0, 0.0


# --------------------------------------------------------------------------- account and sessions
def account_summary(sess: Session) -> dict:
    sess.ensure()
    acct = sess.account

    async def go():
        return await sess.ib.accountSummaryAsync(acct)
    vals = {v.tag: v.value for v in sess.run(go) if v.account == acct and v.currency in ("USD", "BASE", "")}

    def num(tag):
        try:
            return float(vals.get(tag, "nan"))
        except ValueError:
            return float("nan")
    return {"Equity": num("NetLiquidation"), "Cash": num("TotalCashValue"), "Buying power": num("BuyingPower"),
            "Status": ("paper " if is_paper(acct) else "LIVE ") + acct}


def account_settings(sess: Session) -> dict:
    """The account's status and margin figures, as Interactive Brokers reports them now."""
    sess.ensure()
    acct = sess.account

    async def go():
        return await sess.ib.accountSummaryAsync(acct)
    vals = {v.tag: v.value for v in sess.run(go) if v.account == acct and v.currency in ("USD", "BASE", "")}
    want = {"AccountType": "Account type", "NetLiquidation": "Equity", "TotalCashValue": "Cash",
            "BuyingPower": "Buying power", "AvailableFunds": "Available funds", "ExcessLiquidity": "Excess liquidity",
            "InitMarginReq": "Initial margin", "MaintMarginReq": "Maintenance margin", "Cushion": "Cushion",
            "Leverage-S": "Leverage", "DayTradesRemaining": "Day trades left"}
    out = {"Account": acct, "Paper": is_paper(acct)}
    out.update({label: vals[tag] for tag, label in want.items() if tag in vals})
    return out


def position_details(sess: Session) -> list[dict]:
    """Every stock position in the account with its price and profit."""
    sess.ensure()
    acct = sess.account

    async def go():
        return sess.ib.portfolio(acct)
    rows = []
    for p in sess.run(go):
        if p.contract.secType != "STK" or not float(p.position):
            continue
        cost = float(p.averageCost) * float(p.position)
        rows.append({"Stock": p.contract.symbol, "Shares": float(p.position), "Avg price": float(p.averageCost),
                     "Price": float(p.marketPrice), "Market value": float(p.marketValue),
                     "Unrealized P&L": float(p.unrealizedPNL),
                     "P&L %": round(float(p.unrealizedPNL) / abs(cost) * 100, 2) if cost else None, "Today P&L": None})
    return rows


def all_positions(sess: Session) -> dict[str, float]:
    """Shares held in each stock (negative = short)."""
    sess.ensure()
    acct = sess.account

    async def go():
        return sess.ib.positions(acct)
    return {p.contract.symbol: float(p.position) for p in sess.run(go)
            if p.contract.secType == "STK" and float(p.position)}


def parse_hours(text: str, tz: str) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """IB's tradingHours / liquidHours, e.g. '20261204:0930-20261204:1600;20261205:CLOSED', as (open, close)."""
    tz = {"US/Eastern": NY, "EST5EDT": NY, "EST": NY, "": NY}.get(tz or "", tz)
    spans = []
    for part in (text or "").split(";"):
        if "-" not in part or "CLOSED" in part:
            continue
        a, b = part.split("-", 1)
        try:
            spans.append((pd.Timestamp(datetime.strptime(a, "%Y%m%d:%H%M")).tz_localize(tz),
                          pd.Timestamp(datetime.strptime(b, "%Y%m%d:%H%M")).tz_localize(tz)))
        except ValueError:
            continue
    return spans


def calendar_from_hours(trading: list, liquid: list) -> dict:
    """{date: (session_open, open, close, session_close)} in minutes after midnight, the format data.session_at uses.
    trading = extended hours spans (4 am - 8 pm), liquid = regular hours spans (9:30 - 4 pm)."""
    mins = lambda t: t.hour * 60 + t.minute
    days = {}
    for a, b in liquid:
        ext = [(x, y) for x, y in trading if x.date() == a.date()]
        s_open = mins(min(x for x, _ in ext)) if ext else mins(a)
        s_close = mins(max(y for _, y in ext)) if ext else mins(b)
        days[a.date()] = (s_open, mins(a), mins(b) if b.date() == a.date() else 24 * 60, s_close)
    return days


def trading_calendar(sess: Session, symbol: str = "SPY") -> dict:
    """Session times for the coming days, from IB's contract details, refreshed once a day."""
    sess.ensure()
    today = datetime.now(timezone.utc).date().isoformat()
    cached = sess.hours.get(symbol)
    if not cached or cached[0] != today:
        contract = sess.contract(symbol)

        async def go():
            return await sess.ib.reqContractDetailsAsync(contract)
        details = sess.run(go)
        d = details[0] if details else None
        days = calendar_from_hours(parse_hours(d.tradingHours, d.timeZoneId),
                                   parse_hours(d.liquidHours, d.timeZoneId)) if d else {}
        sess.hours[symbol] = cached = (today, days)
    return cached[1]


def market_session(sess: Session) -> tuple[str, str]:
    """(session, text for the screen), like data.market_session."""
    cal = trading_calendar(sess)
    now = pd.Timestamp.now(tz=NY)
    session = alp.session_at(now.to_pydatetime(), cal)
    nxt = [pd.Timestamp(d).tz_localize(NY) + pd.Timedelta(minutes=v[1]) for d, v in sorted(cal.items())]
    nxt = [t for t in nxt if t > now]
    return session, (f"{alp.SESSIONS[session]} · Interactive Brokers paper account {sess.account}"
                     + (f" · next regular open {nxt[0]:%a %b %d %H:%M} ET" if nxt and session != "regular" else ""))


# --------------------------------------------------------------------------- orders
def _when(trade):
    times = [getattr(e, "time", None) for e in (getattr(trade, "log", None) or [])]
    times = [t for t in times if t is not None]
    return pd.Timestamp(times[0]) if times else None


def _reason(trade) -> str:
    """Everything IB said against this order: each message with its error code."""
    said = [e for e in (getattr(trade, "log", None) or []) if getattr(e, "message", "")
            and getattr(e, "errorCode", 0) not in NOTICES]
    return " | ".join(f"IB error {e.errorCode}: {e.message}" if getattr(e, "errorCode", 0) else e.message
                      for e in said)


def _price(v):
    return None if v is None or v != v or abs(v) > 1e300 else float(v)


def order_view(trade) -> SimpleNamespace:
    """An IB trade as a record with the same fields as an Alpaca order."""
    o, s = trade.order, trade.orderStatus
    status = STATUS.get(s.status, str(s.status).lower())
    if status == "new" and float(s.filled or 0) > 0:
        status = "partially_filled"
    when = _when(trade)
    fills = [f for f in (getattr(trade, "fills", None) or [])]
    filled_at = pd.Timestamp(fills[-1].time) if fills and getattr(fills[-1], "time", None) else None
    return SimpleNamespace(
        # Orders sent through the API keep their positive order id from the start; orders typed into TWS have none,
        # so they go by IB's permanent id.
        id=str(o.orderId) if o.orderId and o.orderId > 0 else f"perm-{o.permId}", order_id=o.orderId, client_order_id=o.orderRef or "", symbol=trade.contract.symbol,
        status=status, side="buy" if o.action == "BUY" else "sell", qty=float(o.totalQuantity),
        filled_qty=float(s.filled or 0), filled_avg_price=_price(s.avgFillPrice) or None,
        order_type=TYPES.get(o.orderType, o.orderType.lower()), type=TYPES.get(o.orderType, o.orderType.lower()),
        limit_price=_price(o.lmtPrice), stop_price=_price(o.auxPrice), extended_hours=bool(o.outsideRth),
        submitted_at=when, created_at=when, filled_at=filled_at if status == "filled" else None,
        failed_at=when if status == "rejected" else None, reason=_reason(trade), trade=trade)


def _place(sess: Session, symbol: str, make_order, exchange: str = "SMART", tag: str = alp.ORDER_TAG) -> SimpleNamespace:
    """Send one order to the paper account and wait a moment for IB's answer. Raises IBOrderError with IB's full
    reason if IB refuses it."""
    sess.ensure()
    acct = paper_account(sess)
    contract = sess.contract(symbol, exchange)

    async def go():
        order = make_order(acct)
        order.orderRef = tag + uuid.uuid4().hex[:18]
        trade = sess.ib.placeOrder(contract, order)
        for _ in range(15):                           # up to 1.5 s for the first status or a refusal
            await asyncio.sleep(0.1)
            if trade.orderStatus.status not in ("PendingSubmit", "ApiPending", ""):
                break
        return trade
    trade = sess.run(go)
    view = order_view(trade)
    if trade.orderStatus.status in ("Cancelled", "ApiCancelled", "Inactive") and view.reason:
        raise IBOrderError(view.reason)
    return view


def _action(side: str) -> str:
    return "BUY" if side == "buy" else "SELL"


def submit_market(sess: Session, symbol: str, qty: float, side: str):
    from ib_async import MarketOrder
    return _place(sess, symbol, lambda acct: MarketOrder(_action(side), qty, tif="DAY", account=acct))


def submit_stop(sess: Session, symbol: str, qty: float, side: str, stop_price: float):
    """Stop-entry order (buy stop above / sell stop below the market), valid for the day."""
    from ib_async import StopOrder
    return _place(sess, symbol, lambda acct: StopOrder(_action(side), qty, stop_price, tif="DAY", account=acct))


def submit_exits(sess: Session, symbol: str, qty: float, side: str, stop: float | None = None,
                 target: float | None = None):
    """Stop loss and/or take profit for an open position, kept at IB until cancelled (GTC), in one OCA group: when
    one fills IB cancels the other. Returns the first order; its `legs` hold the second."""
    from ib_async import LimitOrder, StopOrder
    group = alp.EXIT_TAG + uuid.uuid4().hex[:12]
    makers = []
    if stop:
        makers.append(lambda acct: StopOrder(_action(side), qty, round(float(stop), 2), tif="GTC", account=acct,
                                             ocaGroup=group, ocaType=1))
    if target:
        makers.append(lambda acct: LimitOrder(_action(side), qty, round(float(target), 2), tif="GTC", outsideRth=True,
                                              account=acct, ocaGroup=group, ocaType=1))
    views = [_place(sess, symbol, m, tag=alp.EXIT_TAG) for m in makers]
    first = views[0]
    first.legs = views[1:]
    return first


def submit_any_hours(sess: Session, symbol: str, qty: float, side: str, session: str, limit_price: float):
    """A market order in regular hours; outside them a day limit order allowed to fill outside regular hours.
    Overnight (8 pm - 4 am) orders go to IB's OVERNIGHT venue, which only takes limit orders."""
    if session == "regular":
        return submit_market(sess, symbol, qty, side)
    from ib_async import LimitOrder
    return _place(sess, symbol, lambda acct: LimitOrder(_action(side), qty, limit_price, tif="DAY", outsideRth=True,
                                                        account=acct),
                  exchange="OVERNIGHT" if session == "overnight" else "SMART")


def _trades(sess: Session, completed: bool = False) -> list:
    sess.ensure()
    acct = sess.account

    async def go():
        found = list(await sess.ib.reqAllOpenOrdersAsync())
        if completed:
            try:
                found += list(await sess.ib.reqCompletedOrdersAsync(False))
            except Exception:
                pass
        found += [t for t in sess.ib.trades() if t not in found]   # this session's orders, with their logs
        return found
    seen, out = set(), []
    for t in sess.run(go, 60):
        key = t.order.permId or (t.order.clientId, t.order.orderId)
        if key in seen or t.order.account not in ("", acct):
            continue
        seen.add(key)
        out.append(t)
    return out


def open_orders(sess: Session, symbol: str, exclude: str | None = None) -> list:
    return [order_view(t) for t in _trades(sess) if t.contract.symbol == symbol.upper()
            and t.orderStatus.status not in DONE and str(order_view(t).id) != str(exclude)]


def cancel_order(sess: Session, order_id: str) -> None:
    """Cancel by the id the app was given (IB's permanent id). Errors are ignored: already filled or cancelled."""
    try:
        for t in _trades(sess):
            if str(order_view(t).id) == str(order_id) and t.orderStatus.status not in DONE:
                sess.run(lambda: _cancel(sess, t))
    except Exception:
        pass


def cancel_all_orders(sess: Session) -> None:
    """Cancel every open order in the account (IB's global cancel)."""
    sess.ensure()

    async def go():
        sess.ib.reqGlobalCancel()
    sess.run(go)


async def _cancel(sess, trade):
    sess.ib.cancelOrder(trade.order)
    await asyncio.sleep(0.3)


def order_list(sess: Session, limit: int = 500) -> list:
    """Working and completed orders in the account, newest first. IB keeps completed orders for a few days."""
    views = [order_view(t) for t in _trades(sess, completed=True)]
    oldest = pd.Timestamp("1970-01-01", tz="UTC")
    views.sort(key=lambda v: v.submitted_at if v.submitted_at is not None else oldest, reverse=True)
    return views[:limit]
