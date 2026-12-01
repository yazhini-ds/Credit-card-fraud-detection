"""
MySQL helper.
If MySQL (or mysql-connector-python) is not available, the app still runs;
transactions are simply not stored and /history shows a notice.
"""
import os

try:
    import mysql.connector
except ImportError:
    mysql = None

DB_NAME = os.environ.get("MYSQL_DB", "fraud_db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS transactions (
    id                INT AUTO_INCREMENT PRIMARY KEY,
    email             VARCHAR(255) NOT NULL,
    amount            DECIMAL(12,2) NOT NULL,
    fraud_probability FLOAT NOT NULL,
    prediction        VARCHAR(10) NOT NULL,
    status            VARCHAR(20) NOT NULL,
    created_at        TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
"""

_ready = False


def _connect(with_db: bool = True):
    kwargs = dict(
        host=os.environ.get("MYSQL_HOST", "localhost"),
        user=os.environ.get("MYSQL_USER", "root"),
        password=os.environ.get("MYSQL_PASSWORD", ""),
        connection_timeout=5,
    )
    if with_db:
        kwargs["database"] = DB_NAME
    return mysql.connector.connect(**kwargs)


def init_db() -> None:
    """Create the database and table if they do not exist yet."""
    global _ready
    if mysql is None:
        print("[DB] mysql-connector-python not installed - running without a database")
        return
    try:
        conn = _connect(with_db=False)
        cur = conn.cursor()
        cur.execute(f"CREATE DATABASE IF NOT EXISTS `{DB_NAME}`")
        cur.execute(f"USE `{DB_NAME}`")
        cur.execute(SCHEMA)
        conn.commit()
        cur.close()
        conn.close()
        _ready = True
        print(f"[DB] Connected. Using database '{DB_NAME}'")
    except Exception as exc:  # wrong password, server not running, etc.
        print(f"[DB] MySQL not available ({exc}) - running without a database")


def available() -> bool:
    return _ready


def log_transaction(email, amount, probability, prediction, status):
    """Insert a row and return its id (or None if the DB is unavailable)."""
    if not _ready:
        return None
    try:
        conn = _connect()
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO transactions (email, amount, fraud_probability, prediction, status) "
            "VALUES (%s, %s, %s, %s, %s)",
            (email, round(float(amount), 2), float(probability), prediction, status),
        )
        conn.commit()
        txn_id = cur.lastrowid
        cur.close()
        conn.close()
        return txn_id
    except Exception as exc:
        print(f"[DB] could not save transaction: {exc}")
        return None


def update_status(txn_id, status) -> None:
    if not _ready or txn_id is None:
        return
    try:
        conn = _connect()
        cur = conn.cursor()
        cur.execute("UPDATE transactions SET status = %s WHERE id = %s", (status, txn_id))
        conn.commit()
        cur.close()
        conn.close()
    except Exception as exc:
        print(f"[DB] could not update transaction {txn_id}: {exc}")


def recent(limit: int = 50):
    """Latest transactions, newest first."""
    if not _ready:
        return []
    try:
        conn = _connect()
        cur = conn.cursor(dictionary=True)
        cur.execute(
            "SELECT id, email, amount, fraud_probability, prediction, status, created_at "
            "FROM transactions ORDER BY id DESC LIMIT %s",
            (int(limit),),
        )
        rows = cur.fetchall()
        cur.close()
        conn.close()
        return rows
    except Exception as exc:
        print(f"[DB] could not read transactions: {exc}")
        return []
