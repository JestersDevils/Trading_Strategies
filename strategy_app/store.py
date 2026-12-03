"""Market data store: keeps Alpaca bars in Postgres so each bar is downloaded once.

    get_bars(...)   bars from the database plus whatever is missing from Alpaca (falls back to Alpaca alone)

Alpaca's prices are adjusted for splits and dividends, so old prices change when a new one happens. Every download
therefore re-fetches a few stored days; if they no longer match, that symbol's stored bars are replaced.
The password is not kept in this project: Postgres reads it from %APPDATA%\\postgresql\\pgpass.conf.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

import data as alp
import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS bars (
    symbol text NOT NULL, timeframe text NOT NULL, feed text NOT NULL, ts timestamptz NOT NULL,
    open float8 NOT NULL, high float8 NOT NULL, low float8 NOT NULL, close float8 NOT NULL, volume float8 NOT NULL,
    PRIMARY KEY (symbol, timeframe, feed, ts));
CREATE TABLE IF NOT EXISTS coverage (
    symbol text NOT NULL, timeframe text NOT NULL, feed text NOT NULL,
    start_ts timestamptz NOT NULL, end_ts timestamptz NOT NULL, updated timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (symbol, timeframe, feed));
"""
COLS = ["open", "high", "low", "close", "volume"]
KEY = "symbol = %s AND timeframe = %s AND feed = %s"
last_error = ""                                  # why the database was not used last time, if it was not


def enabled() -> bool:
    return settings.load()["database"]["enabled"].lower() == "true"


def connect(user: str | None = None, dbname: str | None = None, **kw):
    import psycopg
    d = settings.load()["database"]
    return psycopg.connect(host=d["host"], port=d["port"], dbname=dbname or d["dbname"], user=user or d["user"],
                           connect_timeout=3, **kw)


def settled(tf: str, now: datetime) -> datetime:
    """Bars that start before this are finished and safe to keep."""
    if alp.is_intraday(tf):
        return now - alp.bar_duration(tf) - timedelta(minutes=30)
    today = pd.Timestamp(now).tz_convert(alp.NY).normalize()
    return (today - pd.Timedelta(days=7 if tf == "1 Week" else 0)).to_pydatetime()


def read(conn, key, start, end) -> pd.DataFrame:
    rows = conn.execute(f"SELECT ts, open, high, low, close, volume FROM bars WHERE {KEY} AND ts >= %s AND ts <= %s "
                        "ORDER BY ts", (*key, start, end)).fetchall()
    df = pd.DataFrame(rows, columns=["timestamp", *COLS])
    df.index = pd.to_datetime(df.pop("timestamp"), utc=True).dt.tz_convert(alp.NY)
    return df.astype(float)


def write(conn, key, df: pd.DataFrame) -> None:
    with conn.cursor() as cur:
        cur.execute("CREATE TEMP TABLE IF NOT EXISTS incoming (LIKE bars) ON COMMIT DROP")
        cur.execute("TRUNCATE incoming")
        with cur.copy("COPY incoming FROM STDIN") as copy:
            for ts, row in zip(df.index, df[COLS].to_numpy().tolist()):
                copy.write_row((*key, ts.to_pydatetime(), *row))
        cur.execute("INSERT INTO bars SELECT * FROM incoming ON CONFLICT (symbol, timeframe, feed, ts) DO UPDATE SET "
                    "open = EXCLUDED.open, high = EXCLUDED.high, low = EXCLUDED.low, close = EXCLUDED.close, "
                    "volume = EXCLUDED.volume")


def changed(stored: pd.DataFrame, new: pd.DataFrame) -> bool:
    both = stored.index.intersection(new.index)
    if len(both) < len(stored):                  # bars vanished, or the two don't line up
        return True
    a, b = stored.loc[both, "close"].to_numpy(), new.loc[both, "close"].to_numpy()
    return bool((np.abs(a / b - 1) > 1e-6).any())


def _sync(conn, key, fetch, start, end, now) -> pd.DataFrame:
    tf = key[1]
    keep_before = settled(tf, now)
    conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", ("|".join(key),))   # one writer per series
    cov = conn.execute(f"SELECT start_ts, end_ts FROM coverage WHERE {KEY}", key).fetchone()
    if cov and cov[0] <= start and end <= cov[1]:
        return read(conn, key, start, end)                                   # nothing to download

    overlap = timedelta(days={"1 Day": 10, "1 Week": 35}.get(tf, 5))
    fresh = None
    if cov:
        back = max(cov[0], cov[1] - overlap)
        fresh = fetch(back, max(end, cov[1]))
        old = read(conn, key, back, cov[1])
        if changed(old, fresh):                                              # split, dividend or correction
            conn.execute(f"DELETE FROM bars WHERE {KEY}", key)
            conn.execute(f"DELETE FROM coverage WHERE {KEY}", key)
            start_all, end_all, cov = min(start, cov[0]), max(end, cov[1]), None
        elif start < cov[0]:
            older = fetch(start, cov[0])
            fresh = pd.concat([older[older.index < cov[0]], fresh])
    if not cov:
        if fresh is None:
            start_all, end_all = start, end
        fresh = fetch(start_all, end_all)
    if fresh.empty and not cov:
        return fresh                                                         # unknown symbol: remember nothing
    begin = min(start, cov[0]) if cov else start_all
    stop = max(cov[1], min(end, keep_before)) if cov else min(end_all, keep_before)
    if stop > begin:
        keep = fresh[(fresh.index <= stop) & (fresh.index < keep_before)]
        write(conn, key, keep)
        conn.execute("INSERT INTO coverage (symbol, timeframe, feed, start_ts, end_ts) VALUES (%s, %s, %s, %s, %s) "
                     "ON CONFLICT (symbol, timeframe, feed) DO UPDATE SET start_ts = EXCLUDED.start_ts, "
                     "end_ts = EXCLUDED.end_ts, updated = now()", (*key, begin, stop))
    stored = read(conn, key, start, end)
    out = pd.concat([stored, fresh[(fresh.index >= start) & (fresh.index <= end)]])
    return out[~out.index.duplicated(keep="last")].sort_index()


def get_bars(client, symbol, tf, start, end=None, feed="iex", regular_hours=True, fetch=None) -> pd.DataFrame:
    """Same result as data.fetch_bars, using the database where possible."""
    global last_error
    now = datetime.now(timezone.utc)
    end = end or now

    def download(a, b):
        return alp.fetch_bars(client, symbol, tf, a, b, feed, False)
    fetch = fetch or download
    df = None
    if enabled():
        try:
            import psycopg
            errors = (psycopg.Error, OSError)
        except ImportError as e:
            last_error = f"psycopg is not installed ({e})"
            errors = None
        if errors:
            try:
                with connect() as conn:
                    df = _sync(conn, (symbol.upper(), tf, feed), fetch, start, end, now)
                last_error = ""
            except errors as e:                  # the app keeps working without the database
                last_error = str(e).strip().splitlines()[0][:200]
                df = None
    if df is None:
        df = fetch(start, end)
    return alp.regular_only(df, tf) if regular_hours else df


def summary() -> pd.DataFrame:
    with connect() as conn:
        rows = conn.execute(
            "SELECT c.symbol, c.timeframe, c.feed, count(b.ts), min(b.ts), max(b.ts), c.updated FROM coverage c "
            "LEFT JOIN bars b USING (symbol, timeframe, feed) GROUP BY c.symbol, c.timeframe, c.feed, c.updated "
            "ORDER BY 1, 2, 3").fetchall()
    df = pd.DataFrame(rows, columns=["Symbol", "Timeframe", "Feed", "Bars", "First bar", "Last bar", "Updated"])
    for c in ("First bar", "Last bar", "Updated"):
        df[c] = pd.to_datetime(df[c], utc=True).dt.tz_convert(alp.NY)
    return df


def delete(symbol: str) -> None:
    with connect() as conn:
        for table in ("bars", "coverage"):
            conn.execute(f"DELETE FROM {table} WHERE symbol = %s", (symbol.upper(),))
