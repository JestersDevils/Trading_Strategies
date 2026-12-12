"""Alpaca market data and paper-trading helpers (alpaca-py).

Keys are only ever passed in from the app's session; this module writes nothing to disk.
"""
from __future__ import annotations

import json
import time as _time
import uuid
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockLatestQuoteRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderClass, OrderSide, QueryOrderStatus, TimeInForce
from alpaca.trading.requests import (GetCalendarRequest, GetOrdersRequest, LimitOrderRequest, MarketOrderRequest,
                                     StopLossRequest, StopOrderRequest, TakeProfitRequest)

NY = "America/New_York"
NIGHT_FEED = "boats"          # Blue Ocean ATS: the overnight session, 8 pm - 4 am ET
ORDER_TAG = "slab-"           # client order ids of orders this app sends
EXIT_TAG = ORDER_TAG + "x-"   # ... and of the stop loss / take profit it keeps at the broker for an open position
SESSIONS = {"overnight": "Overnight (8 pm - 4 am ET)", "pre-market": "Pre-market (4 - 9:30 am ET)",
            "regular": "Regular hours (9:30 am - 4 pm ET)", "after-hours": "After-hours (4 - 8 pm ET)",
            "closed": "Closed (weekend or holiday)"}

TIMEFRAMES: dict[str, tuple[int, TimeFrameUnit]] = {
    "1 Min": (1, TimeFrameUnit.Minute),
    "5 Min": (5, TimeFrameUnit.Minute),
    "15 Min": (15, TimeFrameUnit.Minute),
    "30 Min": (30, TimeFrameUnit.Minute),
    "1 Hour": (1, TimeFrameUnit.Hour),
    "4 Hour": (4, TimeFrameUnit.Hour),
    "1 Day": (1, TimeFrameUnit.Day),
    "1 Week": (1, TimeFrameUnit.Week),
}


def bar_duration(tf_label: str) -> timedelta:
    amount, unit = TIMEFRAMES[tf_label]
    return {
        TimeFrameUnit.Minute: timedelta(minutes=amount),
        TimeFrameUnit.Hour: timedelta(hours=amount),
        TimeFrameUnit.Day: timedelta(days=amount),
        TimeFrameUnit.Week: timedelta(weeks=amount),
    }[unit]


def is_intraday(tf_label: str) -> bool:
    return TIMEFRAMES[tf_label][1] in (TimeFrameUnit.Minute, TimeFrameUnit.Hour)


def data_client(key: str, secret: str) -> StockHistoricalDataClient:
    return StockHistoricalDataClient(api_key=key, secret_key=secret)


def trading_client(key: str, secret: str) -> TradingClient:
    # Hard-wired to the paper endpoint: this app never touches a live account.
    return TradingClient(api_key=key, secret_key=secret, paper=True)


def fetch_bars(client: StockHistoricalDataClient, symbol: str, tf_label: str,
               start: datetime, end: datetime | None = None, feed: str = "iex",
               regular_hours: bool = True) -> pd.DataFrame:
    """Download bars and return a DataFrame indexed by New York time with open/high/low/close/volume."""
    amount, unit = TIMEFRAMES[tf_label]
    req = StockBarsRequest(
        symbol_or_symbols=symbol.upper(),
        timeframe=TimeFrame(amount, unit),
        start=start,
        end=end,
        adjustment=Adjustment.ALL,
        feed=DataFeed(feed),
    )
    raw = client.get_stock_bars(req).df
    if raw is None or raw.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    if isinstance(raw.index, pd.MultiIndex):
        raw = raw.xs(symbol.upper(), level="symbol")
    df = raw[["open", "high", "low", "close", "volume"]].astype(float)
    df.index = pd.to_datetime(df.index, utc=True).tz_convert(NY)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return regular_only(df, tf_label) if regular_hours else df


def in_overnight(index: pd.DatetimeIndex) -> np.ndarray:
    """Bars in the overnight session, 8 pm - 4 am New York time."""
    t = index.tz_convert(NY) if index.tz is not None else index
    m = np.asarray(t.hour * 60 + t.minute)
    return (m >= 20 * 60) | (m < 4 * 60)


def merge_overnight(day: pd.DataFrame, night: pd.DataFrame) -> pd.DataFrame:
    """Day-feed bars from 4 am to 8 pm plus overnight-feed bars from 8 pm to 4 am (day-feed bars fill any gaps)."""
    if night is None or night.empty:
        return day
    if day is None or day.empty:
        return night[in_overnight(night.index)]
    night = night[in_overnight(night.index)]
    gaps = day[in_overnight(day.index) & ~day.index.isin(night.index)]
    out = pd.concat([day[~in_overnight(day.index)], night, gaps]).sort_index()
    return out[~out.index.duplicated(keep="first")]


def fetch_recent(client, symbol: str, tf_label: str, start: datetime, feed: str = "iex",
                 regular_hours: bool = True, overnight: bool = False) -> pd.DataFrame:
    """Bars up to now for the live loop. SIP and overnight bars fall back to 16 minutes ago on a free data plan."""
    def get(f):
        try:
            return fetch_bars(client, symbol, tf_label, start, None, f, False)
        except Exception as e:
            if not any(w in str(e).lower() for w in ("subscription", "recent", "403")):
                raise
            return fetch_bars(client, symbol, tf_label, start, datetime.now(timezone.utc) - timedelta(minutes=16), f, False)
    df = get(feed)
    if overnight and not regular_hours and is_intraday(tf_label):
        df = merge_overnight(df, get(NIGHT_FEED))
    return regular_only(df, tf_label) if regular_hours else df


def regular_only(df: pd.DataFrame, tf_label: str) -> pd.DataFrame:
    if len(df) and is_intraday(tf_label):
        # Keep bars whose interval overlaps 9:30-16:00 ET (hourly bars are labelled 9:00, 10:00, ...).
        t = df.index.hour * 60 + df.index.minute
        dur = bar_duration(tf_label).total_seconds() / 60
        df = df[(t + dur > 9 * 60 + 30) & (t < 16 * 60)]
    return df


def drop_incomplete_last_bar(df: pd.DataFrame, tf_label: str, now: datetime | None = None) -> pd.DataFrame:
    """Signals are only computed on closed bars; drop the bar that is still forming."""
    if df.empty:
        return df
    now = now or datetime.now(timezone.utc)
    if is_intraday(tf_label):
        closes_at = df.index[-1] + bar_duration(tf_label)
        if closes_at.tz_convert("UTC") > now:
            return df.iloc[:-1]
    else:
        # A daily/weekly bar is complete only after the 16:00 New York close.
        last = df.index[-1].tz_convert(NY)
        now_ny = pd.Timestamp(now).tz_convert(NY)
        period_end = last.normalize() + (pd.Timedelta(days=4) if tf_label == "1 Week" else pd.Timedelta(0))
        if now_ny < period_end + pd.Timedelta(hours=16):
            return df.iloc[:-1]
    return df


# --------------------------------------------------------------------------- paper trading
def account_summary(tc: TradingClient) -> dict:
    acct = tc.get_account()
    return {"Equity": float(acct.equity), "Cash": float(acct.cash),
            "Buying power": float(acct.buying_power), "Status": str(acct.status.value if hasattr(acct.status, "value") else acct.status)}


def account_settings(tc: TradingClient) -> dict:
    """The account's status and trading settings, as Alpaca reports them now."""
    a = tc.get_account()
    v = lambda x: getattr(x, "value", x)                                       # noqa: E731
    out = {"Account": a.account_number, "Status": v(a.status), "Equity": float(a.equity),
           "Last close equity": float(a.last_equity or 0), "Cash": float(a.cash),
           "Buying power": float(a.buying_power), "Day-trading buying power": float(a.daytrading_buying_power or 0),
           "Margin multiplier": a.multiplier, "Shorting enabled": a.shorting_enabled,
           "Pattern day trader": a.pattern_day_trader, "Day trades (last 5 days)": a.daytrade_count,
           "Trading blocked": a.trading_blocked, "Account blocked": a.account_blocked,
           "Trading suspended by you": a.trade_suspended_by_user, "Options level": a.options_trading_level}
    try:
        c = tc.get_account_configurations()
        out.update({"Setting · no shorting": c.no_shorting, "Setting · max margin": c.max_margin_multiplier,
                    "Setting · PDT check": v(c.pdt_check), "Setting · day-trade buying power check": v(c.dtbp_check),
                    "Setting · fractional trading": c.fractional_trading, "Setting · suspend trading": c.suspend_trade})
    except Exception:
        pass
    return out


def position_details(tc: TradingClient) -> list[dict]:
    """Every position in the account with its price and profit."""
    f = lambda x: float(x) if x not in (None, "") else None                    # noqa: E731
    return [{"Stock": p.symbol, "Shares": f(p.qty), "Avg price": f(p.avg_entry_price), "Price": f(p.current_price),
             "Market value": f(p.market_value), "Unrealized P&L": f(p.unrealized_pl),
             "P&L %": round(f(p.unrealized_plpc) * 100, 2) if p.unrealized_plpc is not None else None,
             "Today P&L": f(p.unrealized_intraday_pl)} for p in tc.get_all_positions()]


def position_qty(tc: TradingClient, symbol: str) -> float:
    for p in tc.get_all_positions():
        if p.symbol == symbol.upper():
            return float(p.qty)
    return 0.0


def all_positions(tc: TradingClient) -> dict[str, float]:
    """Shares held in each stock (negative = short), with one request."""
    return {p.symbol: float(p.qty) for p in tc.get_all_positions()}


def market_is_open(tc: TradingClient) -> tuple[bool, str]:
    clock = tc.get_clock()
    nxt = clock.next_open if not clock.is_open else clock.next_close
    label = "closes" if clock.is_open else "opens"
    return bool(clock.is_open), f"Market {'open' if clock.is_open else 'closed'} - {label} {pd.Timestamp(nxt).tz_convert(NY):%a %b %d %H:%M} ET"


def session_at(now: datetime, calendar: dict) -> str:
    """Which trading session `now` falls in: overnight, pre-market, regular, after-hours or closed.

    calendar: {date: (session_open, open, close, session_close)} as minutes after midnight New York time.
    The trading day runs 8 pm to 8 pm: the overnight session belongs to the next day's date."""
    t = pd.Timestamp(now).tz_convert(NY)
    day = (t + pd.Timedelta(hours=4)).date()
    if day not in calendar:
        return "closed"
    s_open, r_open, r_close, s_close = calendar[day]
    if t.date() < day:
        return "overnight"
    m = t.hour * 60 + t.minute
    if m < s_open:
        return "overnight"
    if m < r_open:
        return "pre-market"
    if m < r_close:
        return "regular"
    if m < s_close:
        return "after-hours"
    return "closed"


_calendar = {"at": 0.0, "days": {}}


def trading_calendar(tc: TradingClient) -> dict:
    """Session times for the next few weeks from Alpaca, refreshed every hour."""
    if _time.time() - _calendar["at"] > 3600:
        today = datetime.now(timezone.utc).astimezone().date()
        mins = lambda x: int(str(x)[:2]) * 60 + int(str(x)[2:4])
        days = {}
        for c in tc.get_calendar(GetCalendarRequest(start=today - timedelta(days=3), end=today + timedelta(days=21))):
            days[c.date] = (mins(c.session_open), c.open.hour * 60 + c.open.minute,
                            c.close.hour * 60 + c.close.minute, mins(c.session_close))
        _calendar.update(at=_time.time(), days=days)
    return _calendar["days"]


def market_session(tc: TradingClient) -> tuple[str, str]:
    """(session, text for the screen)."""
    session = session_at(datetime.now(timezone.utc), trading_calendar(tc))
    clock = tc.get_clock()
    nxt = clock.next_close if clock.is_open else clock.next_open
    return session, (f"{SESSIONS[session]} · regular hours {'close' if clock.is_open else 'open'} "
                     f"{pd.Timestamp(nxt).tz_convert(NY):%a %b %d %H:%M} ET")


def latest_quote(client, symbol: str, feed: str, session: str) -> tuple[float, float]:
    """(bid, ask) now; overnight quotes come from Alpaca's overnight feed. Zeros when there is no quote."""
    try:
        f = DataFeed.OVERNIGHT if session == "overnight" else DataFeed(feed if feed in ("iex", "sip") else "iex")
        q = client.get_stock_latest_quote(StockLatestQuoteRequest(symbol_or_symbols=symbol.upper(), feed=f))
        q = q[symbol.upper()] if isinstance(q, dict) else q
        return float(q.bid_price or 0), float(q.ask_price or 0)
    except Exception:
        return 0.0, 0.0


def limit_for(side: str, bid: float, ask: float, last: float, cushion_pct: float) -> float:
    """A limit price that should fill at once: a cushion past the ask (buy) or bid (sell). The last price is used
    instead when there is no quote, or the quote is crossed, wider than 2 % or more than 3 % from the last price."""
    ref = (ask if side == "buy" else bid) or last
    wide = bid and ask and (ask - bid) / ((ask + bid) / 2) > 0.02           # stale or empty book after hours
    if ask and bid and ask < bid or wide or (last and abs(ref / last - 1) > 0.03):
        ref = last                                                          # trust the last trade instead
    px = ref * (1 + cushion_pct / 100) if side == "buy" else ref * (1 - cushion_pct / 100)
    return round(px, 2) if px >= 1 else round(px, 4)


def submit_any_hours(tc: TradingClient, symbol: str, qty: float, side: str, session: str, limit_price: float):
    """A market order in regular hours; outside them a day limit order marked for extended hours."""
    if session == "regular":
        return submit_market(tc, symbol, qty, side)
    order = LimitOrderRequest(symbol=symbol.upper(), qty=qty, side=OrderSide.BUY if side == "buy" else OrderSide.SELL,
                              time_in_force=TimeInForce.DAY, limit_price=limit_price, extended_hours=True,
                              client_order_id=ORDER_TAG + uuid.uuid4().hex[:20])
    return tc.submit_order(order)


def submit_market(tc: TradingClient, symbol: str, qty: float, side: str):
    order = MarketOrderRequest(symbol=symbol.upper(), qty=qty,
                               side=OrderSide.BUY if side == "buy" else OrderSide.SELL,
                               time_in_force=TimeInForce.DAY, client_order_id=ORDER_TAG + uuid.uuid4().hex[:20])
    return tc.submit_order(order)


def submit_stop(tc: TradingClient, symbol: str, qty: float, side: str, stop_price: float):
    """Stop-entry order (buy stop above / sell stop below the market), valid for the day."""
    order = StopOrderRequest(symbol=symbol.upper(), qty=qty,
                             side=OrderSide.BUY if side == "buy" else OrderSide.SELL,
                             time_in_force=TimeInForce.DAY, stop_price=stop_price,
                             client_order_id=ORDER_TAG + uuid.uuid4().hex[:20])
    return tc.submit_order(order)


def tick(px: float) -> float:
    """A price Alpaca accepts: whole cents from $1 up, 4 decimals below."""
    return round(float(px), 2) if px >= 1 else round(float(px), 4)


def submit_exits(tc: TradingClient, symbol: str, qty: float, side: str, stop: float | None = None,
                 target: float | None = None):
    """Stop loss and/or take profit for an open position, kept at Alpaca until cancelled (GTC). Both: one OCO order
    (a take-profit limit and a stop; when one fills Alpaca cancels the other). The order's `legs` hold the second
    part. Alpaca's stop orders only trigger in regular hours."""
    s = OrderSide.BUY if side == "buy" else OrderSide.SELL
    cid = EXIT_TAG + uuid.uuid4().hex[:18]
    if stop and target:
        req = LimitOrderRequest(symbol=symbol.upper(), qty=qty, side=s, time_in_force=TimeInForce.GTC,
                                order_class=OrderClass.OCO, take_profit=TakeProfitRequest(limit_price=tick(target)),
                                stop_loss=StopLossRequest(stop_price=tick(stop)), client_order_id=cid)
    elif stop:
        req = StopOrderRequest(symbol=symbol.upper(), qty=qty, side=s, time_in_force=TimeInForce.GTC,
                               stop_price=tick(stop), client_order_id=cid)
    else:
        req = LimitOrderRequest(symbol=symbol.upper(), qty=qty, side=s, time_in_force=TimeInForce.GTC,
                                limit_price=tick(target), client_order_id=cid)
    return tc.submit_order(req)


def is_exit(order) -> bool:
    return str(getattr(order, "client_order_id", "") or "").startswith(EXIT_TAG)


def cancel_order(tc: TradingClient, order_id: str) -> None:
    try:
        tc.cancel_order_by_id(order_id)
    except Exception:
        pass                                   # already filled or cancelled


def cancel_all_orders(tc: TradingClient) -> None:
    """Cancel every open order in the account."""
    tc.cancel_orders()


def open_orders(tc: TradingClient, symbol: str, exclude: str | None = None) -> list:
    orders = tc.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[symbol.upper()]))
    return [o for o in orders if str(o.id) != str(exclude)]


def is_ours(order) -> bool:
    return str(getattr(order, "client_order_id", "") or "").startswith(ORDER_TAG)


def order_age(order) -> float:
    """Seconds since the order was submitted."""
    when = getattr(order, "submitted_at", None) or getattr(order, "created_at", None)
    return (datetime.now(timezone.utc) - pd.Timestamp(when).to_pydatetime()).total_seconds() if when else 0.0


class OrderFailed(Exception):
    """An order Alpaca refused. `what` says which order, `reason` is everything Alpaca said about it."""

    def __init__(self, what: str, reason: str):
        super().__init__(f"{what}: {reason}")
        self.what, self.reason = what, reason


def error_text(e: Exception) -> str:
    """The whole reason for an error, as Alpaca gave it: HTTP status, Alpaca's code, message and every other detail."""
    raw = str(e).strip()
    status = None
    try:
        status = getattr(e, "status_code", None)
    except Exception:
        pass
    try:
        body = json.loads(raw)
    except (ValueError, TypeError):
        body = None
    if isinstance(body, dict):
        parts = [f"HTTP {status}" if status else "", f"Alpaca code {body['code']}" if body.get("code") else ""]
        text = " · ".join(p for p in parts if p)
        text = (text + ": " if text else "") + str(body.get("message", "")).strip()
        extra = {k: v for k, v in body.items() if k not in ("code", "message")}
        if extra:
            text += " (" + ", ".join(f"{k} = {v}" for k, v in extra.items()) + ")"
        return text
    return (f"HTTP {status}: " if status else "") + (raw or type(e).__name__)


def order_list(tc: TradingClient, limit: int = 500) -> list:
    """The account's most recent orders for every stock, newest first (Alpaca returns at most 500)."""
    return tc.get_orders(GetOrdersRequest(status=QueryOrderStatus.ALL, limit=limit, direction="desc"))


def orders_table(orders: list) -> pd.DataFrame:
    def when(x):
        return pd.Timestamp(x).tz_convert(NY).strftime("%Y-%m-%d %H:%M:%S") if x else None

    def val(x):
        return getattr(x, "value", x)

    def num(x):
        return float(x) if x not in (None, "") else None
    rows = [{"Submitted": when(o.submitted_at or o.created_at), "Stock": o.symbol, "Side": val(o.side),
             "Type": val(o.order_type or o.type), "Shares": num(o.qty), "Filled": num(o.filled_qty),
             "Avg price": num(o.filled_avg_price), "Limit": num(o.limit_price), "Stop": num(o.stop_price),
             "Hours": "extended" if o.extended_hours else "regular", "Status": val(o.status),
             "Filled at": when(o.filled_at), "Sent by": "this app" if is_ours(o) else "you / other",
             "Order id": str(o.id)} for o in orders]
    return pd.DataFrame(rows, columns=["Submitted", "Stock", "Side", "Type", "Shares", "Filled", "Avg price", "Limit",
                                       "Stop", "Hours", "Status", "Filled at", "Sent by", "Order id"])


def recent_orders(tc: TradingClient, symbol: str, limit: int = 20) -> pd.DataFrame:
    orders = tc.get_orders(GetOrdersRequest(status=QueryOrderStatus.ALL, symbols=[symbol.upper()], limit=limit))
    rows = [{"submitted": pd.Timestamp(o.submitted_at).tz_convert(NY) if o.submitted_at else None,
             "side": getattr(o.side, "value", o.side), "qty": o.qty, "filled": o.filled_qty,
             "avg price": o.filled_avg_price, "status": getattr(o.status, "value", o.status)} for o in orders]
    return pd.DataFrame(rows)
