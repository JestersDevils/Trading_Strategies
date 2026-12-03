"""Local settings file (strategy_app/settings.toml) holding the Alpaca keys and app defaults.

settings.toml is git-ignored, so the keys never get committed. settings.example.toml is
the committed template. Values in settings.toml win over the ALPACA_API_KEY /
ALPACA_SECRET_KEY environment variables.
"""
from __future__ import annotations

import os
import tomllib
from pathlib import Path

PATH = Path(__file__).resolve().parent / "settings.toml"

DEFAULTS = {
    "alpaca": {"api_key": "", "secret_key": "", "feed": "iex"},
    "defaults": {"symbol": "SPY", "timeframe": "1 Day"},
    "storage": {"enabled": "true", "folder": ""},
}

TEMPLATE = '''# Strategy Lab settings. This file is git-ignored: your keys stay on this computer.
# Edit the values between the quotes and save. Then, in the app's 'Alpaca connection' panel, press
# 'Reload settings' (or refresh the browser page with F5).

[alpaca]
# Paper-trading keys from https://app.alpaca.markets  (Paper Trading > API Keys)
api_key = "{api_key}"
secret_key = "{secret_key}"
# "iex" (free, real-time, IEX exchange only) or "sip" (all exchanges; recent 15 min need a paid plan)
feed = "{feed}"

[defaults]
# What the app opens with
symbol = "{symbol}"
# One of: 1 Min, 5 Min, 15 Min, 30 Min, 1 Hour, 4 Hour, 1 Day, 1 Week
timeframe = "{timeframe}"

[storage]
# Keeps downloaded market data in Parquet files (read with DuckDB). Set to false to download every time instead.
enabled = {enabled}
# Where to keep the files. Empty = strategy_app/market_data
folder = "{folder}"
'''


def _escape(v: str) -> str:
    return str(v).replace("\\", "\\\\").replace('"', '\\"')


def render(values: dict) -> str:
    flat = {**values["alpaca"], **values["defaults"], **DEFAULTS["storage"], **values.get("storage", {})}
    flat["enabled"] = str(flat["enabled"]).lower()
    return TEMPLATE.format(**{k: _escape(v) for k, v in flat.items()})


def load() -> dict:
    """Settings merged over defaults; environment variables fill in keys the file leaves blank."""
    data = {k: dict(v) for k, v in DEFAULTS.items()}
    error = None
    if PATH.exists():
        try:
            parsed = tomllib.loads(PATH.read_text(encoding="utf-8-sig"))
            for section, vals in DEFAULTS.items():
                for key in vals:
                    if key in parsed.get(section, {}):
                        data[section][key] = str(parsed[section][key]).strip()
        except (tomllib.TOMLDecodeError, UnicodeDecodeError, OSError) as e:
            error = f"Could not read {PATH.name}: {e}"
    if not data["alpaca"]["api_key"]:
        data["alpaca"]["api_key"] = os.environ.get("ALPACA_API_KEY", "")
    if not data["alpaca"]["secret_key"]:
        data["alpaca"]["secret_key"] = os.environ.get("ALPACA_SECRET_KEY", "")
    data["error"] = error
    return data


def save(api_key: str, secret_key: str, feed: str, symbol: str, timeframe: str) -> Path:
    PATH.write_text(render({"alpaca": {"api_key": api_key, "secret_key": secret_key, "feed": feed},
                            "defaults": {"symbol": symbol, "timeframe": timeframe},
                            "storage": load()["storage"]}), encoding="utf-8")
    return PATH


def ensure_file() -> Path:
    """Create settings.toml from the template if it does not exist yet."""
    if not PATH.exists():
        PATH.write_text(render(DEFAULTS), encoding="utf-8")
    return PATH
