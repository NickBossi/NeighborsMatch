# Functions for database storage and cleanup

from __future__ import annotations

import sqlite3
from pathlib import Path
import pandas as pd

DEFAULT_DB_PATH = Path("results/binary_tree_results/binary.db")


def get_connection(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS learning_curves (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            gnn_type TEXT NOT NULL,
            depth INTEGER NOT NULL,
            num_layers INTEGER NOT NULL,
            epoch INTEGER NOT NULL,
            train_acc REAL NOT NULL,
            test_acc REAL NOT NULL,
            loss REAL NOT NULL,
            lr REAL NOT NULL,
            layer_norm INTEGER NOT NULL,
            activation INTEGER NOT NULL,
            residual INTEGER NOT NULL,
            last_layer_fa INTEGER NOT NULL,
            UNIQUE(run_id, epoch)
        )
    """)
    conn.commit()
    return conn


def insert_metric(
    conn: sqlite3.Connection,
    run_id: str,
    gnn_type: str,
    depth: int,
    num_layers: int,
    epoch: int,
    train_acc: float,
    test_acc: float,
    loss: float,
    lr: float,
    layer_norm: bool,
    activation: bool,
    residual: bool,
    last_layer_fa: bool,
) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO learning_curves
            (run_id, gnn_type, depth, num_layers, epoch,
             train_acc, test_acc, loss, lr,
             layer_norm, activation, residual, last_layer_fa)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            run_id, gnn_type, depth, num_layers, epoch,
            train_acc, test_acc, loss, lr,
            int(layer_norm), int(activation), int(residual), int(last_layer_fa),
        ),
    )
    conn.commit()


def print_database(db_path: Path = DEFAULT_DB_PATH) -> None:
    conn = sqlite3.connect(db_path)
    tables = pd.read_sql_query("SELECT name FROM sqlite_master WHERE type='table';", conn)
    if tables.empty:
        print("The database is empty (no tables found).")
        conn.close()
        return
    for table_name in tables['name']:
        print(f"\n--- Table: {table_name} ---")
        df = pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
        print(df.to_string(index=False) if not df.empty else "Table is empty.")
    conn.close()


def delete_runs_by_depth(depth: int, db_path: Path = DEFAULT_DB_PATH) -> None:
    """Delete all rows from learning_curves with the given depth."""
    conn = sqlite3.connect(db_path)
    cursor = conn.execute("DELETE FROM learning_curves WHERE depth = ?", (depth,))
    deleted = cursor.rowcount
    conn.commit()
    conn.execute("VACUUM")
    conn.close()
    print(f"Deleted {deleted} rows with depth={depth} from {db_path}")


def delete_runs_except(keep_run_ids: list[str], db_path: Path = DEFAULT_DB_PATH) -> None:
    """Delete all rows from learning_curves whose run_id is not in keep_run_ids."""
    conn = sqlite3.connect(db_path)
    placeholders = ",".join("?" * len(keep_run_ids))
    cursor = conn.execute(
        f"DELETE FROM learning_curves WHERE run_id NOT IN ({placeholders})",
        keep_run_ids,
    )
    deleted = cursor.rowcount
    conn.commit()
    conn.execute("VACUUM")
    conn.close()
    print(f"Deleted {deleted} rows. Kept run_ids: {keep_run_ids}")

if __name__ == "__main__":
    print_database()