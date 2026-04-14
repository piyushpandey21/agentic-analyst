"""
ingestion/sql_connector.py
───────────────────────────
Connects to SQL databases and loads data via a query or table name.

Supported databases
───────────────────
  SQLite   — built-in, no extra package needed
  PostgreSQL — requires: psycopg2-binary
  MySQL      — requires: pymysql

Connection string formats
─────────────────────────
  SQLite    :  sqlite:///path/to/file.db   or  sqlite:///:memory:
  PostgreSQL:  postgresql+psycopg2://user:pass@host:5432/dbname
  MySQL     :  mysql+pymysql://user:pass@host:3306/dbname
"""

from __future__ import annotations
import sqlite3
import pandas as pd
from .base import BaseConnector, IngestionResult

MAX_ROWS = 200_000   # safety cap — agent can lift this explicitly


class SQLConnector(BaseConnector):
    name = "sql"

    # ── public entry points ─────────────────────────────────────────────

    def load(
        self,
        connection_string: str,
        query: str | None = None,
        table: str | None = None,
        limit: int = MAX_ROWS,
    ) -> IngestionResult:
        """
        Load data from a SQL database.

        Parameters
        ----------
        connection_string : SQLAlchemy-style URI or path for SQLite.
        query             : Raw SQL SELECT to execute. Takes priority over `table`.
        table             : Table name to SELECT * FROM (with LIMIT applied).
        limit             : Max rows to load. Default 200 000.
        """
        if not query and not table:
            return self._make_error("SQL", "Provide either `query` or `table`.")

        # Build final query
        if query:
            final_query = query
        else:
            final_query = f"SELECT * FROM {table} LIMIT {limit}"

        source_label = f"SQL · {self._short_uri(connection_string)}"

        # Route to the right engine
        if connection_string.startswith("sqlite"):
            return self._load_sqlite(connection_string, final_query, source_label)
        else:
            return self._load_sqlalchemy(connection_string, final_query, source_label)

    def list_tables(self, connection_string: str) -> list[str]:
        """Return table names in the database (used by UI)."""
        try:
            if connection_string.startswith("sqlite"):
                path = self._sqlite_path(connection_string)
                conn = sqlite3.connect(path)
                cur = conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
                tables = [r[0] for r in cur.fetchall()]
                conn.close()
                return tables
            else:
                engine = self._get_engine(connection_string)
                if engine is None:
                    return []
                from sqlalchemy import inspect as sa_inspect
                inspector = sa_inspect(engine)
                return inspector.get_table_names()
        except Exception:
            return []

    def get_schema(self, connection_string: str, table: str) -> dict:
        """Return column names and types for a table."""
        try:
            if connection_string.startswith("sqlite"):
                path = self._sqlite_path(connection_string)
                conn = sqlite3.connect(path)
                cur = conn.execute(f"PRAGMA table_info({table})")
                cols = {row[1]: row[2] for row in cur.fetchall()}
                conn.close()
                return cols
            else:
                engine = self._get_engine(connection_string)
                if engine is None:
                    return {}
                from sqlalchemy import inspect as sa_inspect
                inspector = sa_inspect(engine)
                return {
                    c["name"]: str(c["type"])
                    for c in inspector.get_columns(table)
                }
        except Exception:
            return {}

    # ── SQLite (stdlib — always available) ──────────────────────────────

    def _load_sqlite(
        self, connection_string: str, query: str, source_label: str
    ) -> IngestionResult:
        warnings: list[str] = []
        path = self._sqlite_path(connection_string)

        try:
            conn = sqlite3.connect(path)
            df = pd.read_sql_query(query, conn)
            conn.close()
        except sqlite3.OperationalError as exc:
            return self._make_error(source_label, f"SQLite error: {exc}")
        except Exception as exc:
            return self._make_error(source_label, f"Unexpected error: {exc}")

        if len(df) == MAX_ROWS:
            warnings.append(
                f"Result capped at {MAX_ROWS:,} rows. Add a stricter WHERE or LIMIT clause to see more."
            )

        return self._make_success(
            df,
            source=source_label,
            warnings=warnings,
            metadata={"query": query, "db_type": "sqlite"},
        )

    # ── SQLAlchemy (PostgreSQL / MySQL) ──────────────────────────────────

    def _load_sqlalchemy(
        self, connection_string: str, query: str, source_label: str
    ) -> IngestionResult:
        engine = self._get_engine(connection_string)
        if engine is None:
            return self._make_error(
                source_label,
                "Could not create database engine. "
                "Install psycopg2-binary (PostgreSQL) or pymysql (MySQL).",
            )

        warnings: list[str] = []
        try:
            with engine.connect() as conn:
                df = pd.read_sql(query, conn)
        except Exception as exc:
            return self._make_error(source_label, f"Database error: {exc}")

        if len(df) == MAX_ROWS:
            warnings.append(f"Result capped at {MAX_ROWS:,} rows.")

        db_type = connection_string.split(":")[0].split("+")[0]
        return self._make_success(
            df,
            source=source_label,
            warnings=warnings,
            metadata={"query": query, "db_type": db_type},
        )

    # ── helpers ──────────────────────────────────────────────────────────

    def _sqlite_path(self, uri: str) -> str:
        """Extract file path from sqlite:///path or return :memory:"""
        if uri == "sqlite:///:memory:":
            return ":memory:"
        return uri.replace("sqlite:///", "").replace("sqlite://", "")

    def _get_engine(self, connection_string: str):
        try:
            from sqlalchemy import create_engine
            return create_engine(connection_string)
        except ImportError:
            return None
        except Exception:
            return None

    def _short_uri(self, uri: str) -> str:
        """Strip password from URI for display."""
        try:
            from urllib.parse import urlparse
            p = urlparse(uri)
            return f"{p.scheme}://{p.hostname}/{p.path.lstrip('/')}"
        except Exception:
            return uri[:40] + "…" if len(uri) > 40 else uri