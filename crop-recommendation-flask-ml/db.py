"""MySQL helpers for storing prediction history.

The app still runs without a database; history is simply unavailable.
"""
import os

from dotenv import load_dotenv

load_dotenv()


def _connect():
    import mysql.connector  # imported here so the app can run without MySQL set up

    return mysql.connector.connect(
        host=os.getenv("DB_HOST", "localhost"),
        user=os.getenv("DB_USER", "root"),
        password=os.getenv("DB_PASSWORD", ""),
        database=os.getenv("DB_NAME", "crop_db"),
    )


def save_prediction(values, crop):
    """Insert one prediction. Returns True on success, False if MySQL is unavailable."""
    try:
        conn = _connect()
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO predictions "
            "(nitrogen, phosphorus, potassium, temperature, humidity, ph, rainfall, recommended_crop) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
            (*values, crop),
        )
        conn.commit()
        cur.close()
        conn.close()
        return True
    except Exception as exc:
        print(f"[db] could not save prediction: {exc}")
        return False


def get_history(limit=20):
    """Return recent predictions (newest first) and whether MySQL was reachable."""
    try:
        conn = _connect()
        cur = conn.cursor(dictionary=True)
        cur.execute(
            "SELECT nitrogen, phosphorus, potassium, temperature, humidity, ph, rainfall, "
            "recommended_crop, created_at FROM predictions ORDER BY id DESC LIMIT %s",
            (limit,),
        )
        rows = cur.fetchall()
        cur.close()
        conn.close()
        return rows, True
    except Exception as exc:
        print(f"[db] could not read history: {exc}")
        return [], False
