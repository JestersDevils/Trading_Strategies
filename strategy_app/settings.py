"""Local settings file (strategy_app/settings.toml) holding the Alpaca keys, the Interactive Brokers connection and
app defaults.

settings.toml is git-ignored, so the keys never get committed. settings.example.toml is
the committed template. Values in settings.toml win over the ALPACA_API_KEY /
ALPACA_SECRET_KEY environment variables.

The Odds API key is shared with NFL Lines Lab (nfl_lines_lab/.env, ODDS_API_KEY): one key and one monthly credit
budget for both apps. That file wins when it has a key; saving the key here writes it there too.
"""
from __future__ import annotations

import os
import tomllib
from pathlib import Path

PATH = Path(__file__).resolve().parent / "settings.toml"

DEFAULTS = {
    "alpaca": {"api_key": "", "secret_key": "", "feed": "iex"},
    "ib": {"host": "127.0.0.1", "port": "7497", "client_id": "27", "account": ""},
    "defaults": {"symbol": "SPY", "timeframe": "1 Day"},
    "storage": {"enabled": "true", "folder": ""},
    "odds": {"api_key": ""},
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

[ib]
# Interactive Brokers paper trading, through TWS or IB Gateway running on this computer.
# In TWS: log in with your PAPER login, then Configure > API > Settings > tick 'Enable ActiveX and Socket Clients'.
# Port: 7497 = paper TWS, 4002 = paper IB Gateway. The client id must differ from other programs using the same TWS.
# Account: your paper account number (starts with DU). Leave empty to use the first account in the login.
host = "{host}"
port = {port}
client_id = {client_id}
account = "{account}"

[odds]
# The Odds API key for the Sports lead-lag tab (sportsbook odds). Free key: https://the-odds-api.com (500 credits a month)
api_key = "{odds_key}"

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
    flat = {**values["alpaca"], **DEFAULTS["ib"], **values.get("ib", {}), **values["defaults"], **DEFAULTS["storage"],
            **values.get("storage", {})}
    for k in ("port", "client_id"):                       # whole numbers in the file
        flat[k] = str(int(flat[k])) if str(flat[k]).strip().isdigit() else DEFAULTS["ib"][k]
    flat["enabled"] = str(flat["enabled"]).lower()
    flat["odds_key"] = {**DEFAULTS["odds"], **values.get("odds", {})}["api_key"]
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
    data["odds"]["api_key"] = shared_odds_key() or data["odds"]["api_key"] or os.environ.get("ODDS_API_KEY", "")
    for key, env in (("host", "IB_HOST"), ("port", "IB_PORT"), ("client_id", "IB_CLIENT_ID"), ("account", "IB_ACCOUNT")):
        if os.environ.get(env) and data["ib"][key] in ("", DEFAULTS["ib"][key]):
            data["ib"][key] = os.environ[env]
    data["error"] = error
    return data


def ib_connection(cfg: dict | None = None) -> dict:
    """The [ib] values ready to use: a whole-number port and client id, and the account in capitals."""
    ib = {**DEFAULTS["ib"], **((cfg or load()).get("ib") or {})}
    num = lambda v, d: int(v) if str(v).strip().isdigit() else int(d)
    return {"host": str(ib["host"]).strip() or DEFAULTS["ib"]["host"], "port": num(ib["port"], DEFAULTS["ib"]["port"]),
            "client_id": num(ib["client_id"], DEFAULTS["ib"]["client_id"]), "account": str(ib["account"]).strip().upper()}


def save(api_key: str, secret_key: str, feed: str, symbol: str, timeframe: str, ib: dict | None = None,
         odds_key: str | None = None) -> Path:
    now = load()
    PATH.write_text(render({"alpaca": {"api_key": api_key, "secret_key": secret_key, "feed": feed},
                            "ib": {k: str(v) for k, v in (ib or now["ib"]).items()},
                            "defaults": {"symbol": symbol, "timeframe": timeframe},
                            "storage": now["storage"],
                            "odds": {"api_key": now["odds"]["api_key"] if odds_key is None else odds_key}}),
                    encoding="utf-8")
    return PATH


def nfl_env() -> Path:
    """NFL Lines Lab's .env, next to this app in the same repo."""
    return PATH.parent.parent / "nfl_lines_lab" / ".env"


def shared_odds_key() -> str:
    """The Odds API key NFL Lines Lab keeps in its .env, or "" when there is none."""
    try:
        for line in nfl_env().read_text(encoding="utf-8-sig").splitlines():
            k, sep, v = line.partition("=")
            if sep and k.strip() == "ODDS_API_KEY":
                return v.strip().strip("'\"")
    except OSError:
        pass
    return ""


def set_shared_odds_key(key: str) -> bool:
    """Write the key into NFL Lines Lab's .env (only when that app is in the repo). True when written."""
    env = nfl_env()
    if not env.parent.is_dir():
        return False
    lines = env.read_text(encoding="utf-8-sig").splitlines() if env.exists() else []
    out, done = [], False
    for line in lines:
        if line.partition("=")[0].strip() == "ODDS_API_KEY" and "=" in line:
            out.append(f"ODDS_API_KEY={key}")
            done = True
        else:
            out.append(line)
    if not done:
        out.append(f"ODDS_API_KEY={key}")
    env.write_text("\n".join(out) + "\n", encoding="utf-8")
    return True


def save_odds_key(key: str) -> Path:
    """Change only the Odds API key (here and in NFL Lines Lab's .env); everything else stays as it is."""
    set_shared_odds_key(key.strip())
    now = load()
    PATH.write_text(render({"alpaca": now["alpaca"], "ib": now["ib"], "defaults": now["defaults"],
                            "storage": now["storage"], "odds": {"api_key": key.strip()}}), encoding="utf-8")
    return PATH


def ensure_file() -> Path:
    """Create settings.toml from the template if it does not exist yet."""
    if not PATH.exists():
        PATH.write_text(render(DEFAULTS), encoding="utf-8")
    return PATH
