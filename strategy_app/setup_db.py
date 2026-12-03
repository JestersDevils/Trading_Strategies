"""Create the market-data database. Safe to run again.

    python strategy_app/setup_db.py

Needs Postgres running and two lines in %APPDATA%\\postgresql\\pgpass.conf (Linux/Mac: ~/.pgpass):
    localhost:5432:*:postgres:<admin password>
    localhost:5432:*:strategy_lab:<any password you choose for the app>
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import settings  # noqa: E402
import store     # noqa: E402


def app_password(d) -> str:
    path = Path(os.environ["APPDATA"]) / "postgresql" / "pgpass.conf" if os.name == "nt" else Path.home() / ".pgpass"
    for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        part = line.split(":", 4)
        if len(part) == 5 and part[0] in (d["host"], "*") and part[1] in (d["port"], "*") and part[3] == d["user"]:
            return part[4]
    sys.exit(f"No password for {d['user']} in {path}. See the top of setup_db.py.")


def main():
    from psycopg import sql
    d = settings.load()["database"]
    user, db = sql.Identifier(d["user"]), sql.Identifier(d["dbname"])
    with store.connect(user="postgres", dbname="postgres", autocommit=True) as c:
        exists = c.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (d["user"],)).fetchone()
        c.execute(sql.SQL("{} ROLE {} LOGIN PASSWORD {}").format(
            sql.SQL("ALTER" if exists else "CREATE"), user, sql.Literal(app_password(d))))
        if not c.execute("SELECT 1 FROM pg_database WHERE datname = %s", (d["dbname"],)).fetchone():
            c.execute(sql.SQL("CREATE DATABASE {} OWNER {}").format(db, user))
        c.execute("ALTER SYSTEM SET listen_addresses = 'localhost'")    # this computer only (after a Postgres restart)
    with store.connect() as c:
        c.execute(store.SCHEMA)
    print(f"Database '{d['dbname']}' is ready.")


if __name__ == "__main__":
    main()
