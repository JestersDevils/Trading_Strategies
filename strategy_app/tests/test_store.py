"""Market-data store checks with made-up prices. Needs the Postgres database (setup_db.py).

Run:  python strategy_app/tests/test_store.py   (or pytest)
"""
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import store   # noqa: E402

SYM = "ZZTEST.STORE"
NOW = datetime.now(timezone.utc).replace(microsecond=0)


class Fake:
    """Stands in for Alpaca: one bar per 30 minutes, and records what was asked for."""

    def __init__(self):
        self.calls, self.factor = [], 1.0

    def __call__(self, a, b):
        self.calls.append((a, b))
        ix = pd.date_range("2024-01-01", NOW.replace(tzinfo=None), freq="30min", tz="UTC").tz_convert("America/New_York")
        px = 100 + np.sin(np.arange(len(ix)) / 50)
        df = pd.DataFrame({k: px * self.factor for k in ("open", "high", "low", "close")}, index=ix)
        df["volume"] = 1.0
        return df[(df.index >= a) & (df.index <= b)]


def get(f, a, b):
    got = store.get_bars(None, SYM, "30 Min", a, b, "sip", False, fetch=f)
    assert store.last_error == "", store.last_error
    want = Fake()
    want.factor = f.factor
    pd.testing.assert_frame_equal(got, want(a, b), check_names=False, check_freq=False, check_index_type=False)
    return got


def test_store():
    store.delete(SYM)
    try:
        f, day = Fake(), timedelta(days=1)
        get(f, NOW - 60 * day, NOW - 20 * day)
        assert len(f.calls) == 1
        get(f, NOW - 50 * day, NOW - 25 * day)
        assert len(f.calls) == 1, "data already stored must not be downloaded again"
        get(f, NOW - 90 * day, NOW - 20 * day)                      # older dates
        assert sum((b - a).days for a, b in f.calls[1:]) <= 36, "only the missing part and a short overlap"
        get(f, NOW - 90 * day, NOW)                                 # newer dates, up to a bar still forming
        with store.connect() as c:
            last = c.execute("SELECT max(ts) FROM bars WHERE symbol = %s", (SYM,)).fetchone()[0]
        assert last < NOW - timedelta(minutes=60), "unfinished bars must not be stored"
        get(f, NOW - 90 * day, NOW)
        f.factor = 0.5                                              # a 2-for-1 split changes every old price
        get(f, NOW - 30 * day, NOW)
        get(f, NOW - 90 * day, NOW - 30 * day)                      # older stored bars were replaced too
    finally:
        store.delete(SYM)


def test_app_works_without_database():
    real, f = store.connect, Fake()

    def down(*a, **k):
        import psycopg
        raise psycopg.OperationalError("database is off")
    store.connect = down
    try:
        got = store.get_bars(None, SYM, "30 Min", NOW - timedelta(days=3), NOW, "sip", False, fetch=f)
        assert len(got) and "off" in store.last_error
    finally:
        store.connect, store.last_error = real, ""


if __name__ == "__main__":
    for fn in (test_store, test_app_works_without_database):
        fn()
        print("PASS", fn.__name__)
