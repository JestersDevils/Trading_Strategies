"""Saved strategy settings, checked in the real app with made-up prices and a temporary folder.

Run:  python strategy_app/tests/test_profiles.py   (or pytest)
"""
import json
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path
from unittest import mock

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
import combine as cb                                 # noqa: E402
import profiles                                      # noqa: E402
import settings                                      # noqa: E402
from strategies import REGISTRY                      # noqa: E402
from streamlit.testing.v1 import AppTest             # noqa: E402

A, B = "RSI & oscillators", "Supertrend"


class Lab:
    """A temporary settings folder, no Alpaca keys, and a way to open a fresh copy of the app."""

    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old, profiles.FOLDER, profiles.last_error = profiles.FOLDER, Path(self.tmp.name), ""
        cfg = {k: dict(v) for k, v in settings.DEFAULTS.items()}
        self.p = mock.patch.object(settings, "load", lambda: {**{k: dict(v) for k, v in cfg.items()}, "error": None})
        self.p.start()
        return self

    def __exit__(self, *a):
        self.p.stop()
        profiles.FOLDER = self.old
        self.tmp.cleanup()

    def app(self):
        return ok(AppTest.from_file(str(APP / "app.py"), default_timeout=120).run())

    def saved(self, name):
        return json.loads(profiles.path_for(name).read_text(encoding="utf-8"))["settings"]


def ok(at):
    assert not at.exception, at.exception
    return at


def w(at, key):
    for kind in ("selectbox", "number_input", "checkbox", "text_input", "date_input", "slider", "radio", "select_slider", "toggle"):
        for x in at.get(kind):
            if x.key == key:
                return x
    raise KeyError(key)


def put(at, key, v):
    w(at, key).set_value(v)
    return ok(at.run())


def current(at):
    return REGISTRY[w(at, f"strategy::{w(at, 'category').value}").value]


def number_param(s):
    return next(p for p in s.params if p.kind == "int" and p.default + 1 <= p.max)


def test_settings_survive_a_restart_and_switching():
    with Lab() as lab:
        at = lab.app()
        put(at, "category", A)
        s = current(at)
        p = number_param(s)
        key, want = f"p::{s.name}::{p.name}", p.default + 1
        put(at, key, want)
        put(at, "symbol", "AAPL")
        put(at, "risk::slippage", 7.5)
        put(at, f"sx::{s.name}", False)
        put(at, "end", date.today() - timedelta(days=30))
        put(at, "category", B)                                       # another strategy
        assert w(at, "symbol").value == "SPY", "its saved symbol comes back"
        assert w(at, "end").value == date.today(), "a date from another strategy must not carry over"
        assert w(at, "risk::slippage").value == 1.0
        put(at, "risk::slippage", 3.0)
        put(at, "category", A)                                       # and back

        def check(at):
            assert w(at, "category").value == A and w(at, key).value == want and w(at, "symbol").value == "AAPL"
            assert w(at, "risk::slippage").value == 7.5 and w(at, f"sx::{s.name}").value is False
            assert w(at, "end").value == date.today() - timedelta(days=30)
        check(at)
        ok(at.run())
        check(at)
        check(lab.app())                                             # app closed and opened again
        files = "".join(f.read_text(encoding="utf-8") for f in profiles.FOLDER.glob("*.json"))
        assert not any(k in files for k in profiles.NEVER)


def test_switch_and_edit_in_the_same_click_is_kept():
    with Lab() as lab:
        at = lab.app()
        s = current(at)
        w(at, "risk::slippage").set_value(9.0)
        w(at, "category").set_value(A)
        ok(at.run())
        assert lab.saved(s.name)["risk::slippage"] == 9.0


def test_combined_pair_has_its_own_file():
    with Lab() as lab:
        at = lab.app()
        a = current(at)
        p = number_param(a)
        key = f"p::{a.name}::{p.name}"
        put(at, key, p.default + 1)
        put(at, "combine", True)
        assert w(at, key).value == p.default + 1, "a new pair starts from the strategy's own inputs"
        put(at, "combo_window", 12)
        put(at, key, p.default)
        pair = next(v for v in map(lambda f: json.loads(f.read_text(encoding="utf-8")), profiles.FOLDER.glob("*.json"))
                    if " + " in v["strategy"])
        assert pair["settings"]["combo_window"] == 12
        at = lab.app()
        assert w(at, "combine").value and w(at, "combo_window").value == 12 and w(at, key).value == p.default
        put(at, "combine", False)
        assert w(at, key).value == p.default + 1, "the pair must not change the single strategy"


def test_reset_and_untouched_dates_follow_today():
    with Lab() as lab:
        at = lab.app()
        s = current(at)
        assert "end" not in lab.saved(s.name)
        put(at, "risk::slippage", 4.0)
        next(b for b in at.button if "Reset this" in b.label).click()
        ok(at.run())
        assert w(at, "risk::slippage").value == 1.0 and lab.saved(s.name)["risk::slippage"] == 1.0


def test_bad_files_never_break_the_app():
    with Lab() as lab:
        at = lab.app()
        s = current(at)
        path, p = profiles.path_for(s.name), number_param(s)
        key = f"p::{s.name}::{p.name}"
        path.write_text(json.dumps({"strategy": s.name, "settings": {
            key: 10**9, "risk::slippage": "abc", "risk::stop": "nope", "end": "2999-01-01", "start::1 Day": "x",
            "tf": "7 Min", "symbol": 5, "rth": 1, "risk::pct": None}}), encoding="utf-8")
        at = lab.app()
        assert w(at, key).value == p.max and w(at, "risk::slippage").value == 1.0 and w(at, "tf").value == "1 Day"
        path.write_text("{damaged", encoding="utf-8")
        at = lab.app()
        assert any("could not be read" in x.value for x in at.warning)
        assert path.with_name(path.name + ".broken").exists()
        with mock.patch.object(profiles.os, "replace", side_effect=OSError("disk is full")):
            put(at, "risk::slippage", 2.0)
            assert any("not saved" in x.value for x in at.warning)


def test_every_strategy_reloads_exactly_and_has_its_own_file():
    names = list(REGISTRY) + [cb.Combined(a, b).name for a in REGISTRY.values() for b in REGISTRY.values() if a is not b]
    assert len({profiles.path_for(n).name for n in names}) == len(names)
    assert max(len(profiles.path_for(n).name) for n in names) < 150
    for s in REGISTRY.values():
        for p in s.params:
            lim = {} if p.kind in ("bool", "choice") else {"low": p.min, "high": p.max}
            stored = json.loads(json.dumps(p.default))
            assert profiles.clean(stored, p.default, p.choices, **lim) == p.default, (s.name, p.name)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
