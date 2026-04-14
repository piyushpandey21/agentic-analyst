"""
ingestion/manager.py
─────────────────────
IngestionManager is the single entry point the rest of the system uses.
It wraps all connectors and exposes a clean load() API.

Usage
─────
    from ingestion.manager import IngestionManager

    mgr = IngestionManager()
    result = mgr.load_file(file_obj, "sales.csv")
    result = mgr.load_sql("sqlite:///mydb.db", table="orders")
    result = mgr.load_api("https://api.example.com/data")
    result = mgr.load_pdf(file_obj, "report.pdf")

    if result.success:
        df = result.df
"""

from __future__ import annotations
import pandas as pd
from .base import IngestionResult
from .file_connector import FileConnector
from .sql_connector import SQLConnector
from .api_connector import APIConnector
from .pdf_connector import PDFConnector


class IngestionManager:
    """Central coordinator for all data source connectors."""

    def __init__(self):
        self._file = FileConnector()
        self._sql  = SQLConnector()
        self._api  = APIConnector()
        self._pdf  = PDFConnector()

    # ── file ─────────────────────────────────────────────────────────────

    def load_file(
        self,
        file_obj,
        filename: str,
        sheet_name: str | int = 0,
        parse_dates: bool = True,
    ) -> IngestionResult:
        """Load a CSV, TSV, or Excel file."""
        return self._file.load(
            file_obj, filename,
            sheet_name=sheet_name,
            parse_dates=parse_dates,
        )

    def get_excel_sheets(self, file_obj) -> list[str]:
        """Get sheet names from an Excel file before loading."""
        return self._file.get_excel_sheets(file_obj)

    # ── sql ──────────────────────────────────────────────────────────────

    def load_sql(
        self,
        connection_string: str,
        query: str | None = None,
        table: str | None = None,
        limit: int = 200_000,
    ) -> IngestionResult:
        """Load data from a SQL database."""
        return self._sql.load(
            connection_string,
            query=query,
            table=table,
            limit=limit,
        )

    def list_sql_tables(self, connection_string: str) -> list[str]:
        return self._sql.list_tables(connection_string)

    def get_sql_schema(self, connection_string: str, table: str) -> dict:
        return self._sql.get_schema(connection_string, table)

    # ── api ──────────────────────────────────────────────────────────────

    def load_api(
        self,
        url: str,
        method: str = "GET",
        headers: dict | None = None,
        params: dict | None = None,
        body: dict | None = None,
        auth_type: str = "none",
        auth_token: str = "",
        json_data_path: str = "",
        paginate: bool = False,
        **kwargs,
    ) -> IngestionResult:
        """Fetch data from a REST API."""
        return self._api.load(
            url, method=method,
            headers=headers, params=params, body=body,
            auth_type=auth_type, auth_token=auth_token,
            json_data_path=json_data_path,
            paginate=paginate,
            **kwargs,
        )

    # ── pdf ──────────────────────────────────────────────────────────────

    def load_pdf(
        self,
        file_obj,
        filename: str,
        extract_mode: str = "auto",
        page_range: tuple[int, int] | None = None,
    ) -> IngestionResult:
        """Extract tables or text from a PDF file."""
        return self._pdf.load(
            file_obj, filename,
            extract_mode=extract_mode,
            page_range=page_range,
        )

    # ── merge multiple sources ────────────────────────────────────────────

    def merge(
        self,
        results: list[IngestionResult],
        how: str = "concat",   # "concat" | "join"
        on: str | None = None,
        join_how: str = "inner",
    ) -> IngestionResult:
        """
        Combine multiple IngestionResults into one.

        Parameters
        ----------
        results  : List of successful IngestionResult objects.
        how      : "concat" stacks them vertically.
                   "join" merges on a shared key column.
        on       : Column name for join (required when how="join").
        join_how : Type of join: inner, left, right, outer.
        """
        valid = [r for r in results if r.success and r.df is not None]
        if not valid:
            return IngestionResult(
                success=False, df=None, source="merge",
                error="No valid sources to merge."
            )

        sources = " + ".join(r.source for r in valid)
        warnings: list[str] = []

        if how == "concat":
            try:
                df = pd.concat([r.df for r in valid], ignore_index=True)
                if len(valid) > 1:
                    warnings.append(
                        f"Concatenated {len(valid)} sources. "
                        "Column names must match for meaningful analysis."
                    )
            except Exception as exc:
                return IngestionResult(
                    success=False, df=None, source=sources,
                    error=f"Concat failed: {exc}"
                )

        elif how == "join":
            if not on:
                return IngestionResult(
                    success=False, df=None, source=sources,
                    error="Provide a join key column via `on`."
                )
            try:
                df = valid[0].df
                for r in valid[1:]:
                    df = df.merge(r.df, on=on, how=join_how)
            except Exception as exc:
                return IngestionResult(
                    success=False, df=None, source=sources,
                    error=f"Join failed: {exc}"
                )
        else:
            return IngestionResult(
                success=False, df=None, source=sources,
                error=f"Unknown merge strategy '{how}'. Use 'concat' or 'join'."
            )

        return IngestionResult(
            success=True, df=df, source=f"Merged · {sources}",
            warnings=warnings,
            metadata={"merged_sources": len(valid), "strategy": how},
        )