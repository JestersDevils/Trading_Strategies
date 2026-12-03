"""Alpaca market data and paper-trading helpers (alpaca-py).

Keys are only ever passed in from the app's session; this module writes nothing to disk.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, QueryOrderStatus, TimeInForce
from alpaca.trading.requests import GetOrdersRequest, MarketOrderRequest, StopOrderRequest

NY = "America/New_York"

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


def position_qty(tc: TradingClient, symbol: str) -> float:
    for p in tc.get_all_positions():
        if p.symbol == symbol.upper():
            return float(p.qty)
    return 0.0


def market_is_open(tc: TradingClient) -> tuple[bool, str]:
    clock = tc.get_clock()
    nxt = clock.next_open if not clock.is_open else clock.next_close
    label = "closes" if clock.is_open else "opens"
    return bool(clock.is_open), f"Market {'open' if clock.is_open else 'closed'} - {label} {pd.Timestamp(nxt).tz_convert(NY):%a %b %d %H:%M} ET"


def submit_market(tc: TradingClient, symbol: str, qty: float, side: str):
    order = MarketOrderRequest(symbol=symbol.upper(), qty=qty,
                               side=OrderSide.BUY if side == "buy" else OrderSide.SELL,
                               time_in_force=TimeInForce.DAY)
    return tc.submit_order(order)


def submit_stop(tc: TradingClient, symbol: str, qty: float, side: str, stop_price: float):
    """Stop-entry order (buy stop above / sell stop below the market), valid for the day."""
    order = StopOrderRequest(symbol=symbol.upper(), qty=qty,
                             side=OrderSide.BUY if side == "buy" else OrderSide.SELL,
                             time_in_force=TimeInForce.DAY, stop_price=stop_price)
    return tc.submit_order(order)


def cancel_order(tc: TradingClient, order_id: str) -> None:
    try:
        tc.cancel_order_by_id(order_id)
    except Exception:
        pass                                   # already filled or cancelled


def open_orders(tc: TradingClient, symbol: str, exclude: str | None = None) -> list:
    orders = tc.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[symbol.upper()]))
    return [o for o in orders if str(o.id) != str(exclude)]


def recent_orders(tc: TradingClient, symbol: str, limit: int = 20) -> pd.DataFrame:
    orders = tc.get_orders(GetOrdersRequest(status=QueryOrderStatus.ALL, symbols=[symbol.upper()], limit=limit))
    rows = [{"submitted": pd.Timestamp(o.submitted_at).tz_convert(NY) if o.submitted_at else None,
             "side": getattr(o.side, "value", o.side), "qty": o.qty, "filled": o.filled_qty,
             "avg price": o.filled_avg_price, "status": getattr(o.status, "value", o.status)} for o in orders]
    return pd.DataFrame(rows)
