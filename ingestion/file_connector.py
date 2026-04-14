"""
ingestion/file_connector.py
────────────────────────────
Handles CSV, TSV, and Excel (.xlsx / .xls) files.

Supports:
  - Auto-encoding detection for CSV
  - Multi-sheet Excel with sheet selection
  - Date column auto-parsing
  - Large file row-limit warning
"""

from __future__ import annotations
import io
import pandas as pd
from .base import BaseConnector, IngestionResult

ROW_WARNING_THRESHOLD = 500_000


class FileConnector(BaseConnector):
    name = "file"

    # ── public entry point ──────────────────────────────────────────────
    def load(
        self,
        file_obj,
        filename: str,
        sheet_name: str | int = 0,
        parse_dates: bool = True,
    ) -> IngestionResult:
        """
        Parameters
        ----------
        file_obj   : file-like object (from st.file_uploader or open())
        filename   : original filename to determine format
        sheet_name : for Excel — sheet name or 0-based index
        parse_dates: attempt to parse date-like columns automatically
        """
        ext = filename.rsplit(".", 1)[-1].lower()

        if ext in ("csv", "tsv", "txt"):
            return self._load_csv(file_obj, filename, ext, parse_dates)
        elif ext in ("xlsx", "xls", "xlsm"):
            return self._load_excel(file_obj, filename, sheet_name, parse_dates)
        else:
            return self._make_error(
                filename,
                f"Unsupported file type '.{ext}'. Supported: csv, tsv, xlsx, xls.",
            )

    def get_excel_sheets(self, file_obj) -> list[str]:
        """Return sheet names for an Excel file (used by UI to let user pick)."""
        try:
            xf = pd.ExcelFile(file_obj)
            return xf.sheet_names
        except Exception:
            return []

    # ── CSV ─────────────────────────────────────────────────────────────
    def _load_csv(
        self,
        file_obj,
        filename: str,
        ext: str,
        parse_dates: bool,
    ) -> IngestionResult:
        warnings: list[str] = []
        sep = "\t" if ext == "tsv" else ","

        encodings = ["utf-8", "utf-8-sig", "latin-1", "cp1252"]
        df = None
        used_encoding = None

        raw = file_obj.read() if hasattr(file_obj, "read") else file_obj
        for enc in encodings:
            try:
                df = pd.read_csv(
                    io.BytesIO(raw) if isinstance(raw, bytes) else io.StringIO(raw),
                    sep=sep,
                    encoding=enc,
                    low_memory=False,
                )
                used_encoding = enc
                break
            except (UnicodeDecodeError, pd.errors.ParserError):
                continue

        if df is None:
            return self._make_error(filename, "Could not decode the file. Try saving it as UTF-8.")

        if used_encoding and used_encoding != "utf-8":
            warnings.append(f"File decoded using '{used_encoding}' encoding.")

        if parse_dates:
            df, date_cols = self._auto_parse_dates(df)
            if date_cols:
                warnings.append(f"Auto-parsed date columns: {', '.join(date_cols)}")

        if len(df) > ROW_WARNING_THRESHOLD:
            warnings.append(
                f"Large file: {len(df):,} rows. Consider sampling for faster analysis."
            )

        return self._make_success(
            df,
            source=f"CSV · {filename}",
            warnings=warnings,
            metadata={"filename": filename, "encoding": used_encoding, "separator": sep},
        )

    # ── Excel ────────────────────────────────────────────────────────────
    def _load_excel(
        self,
        file_obj,
        filename: str,
        sheet_name: str | int,
        parse_dates: bool,
    ) -> IngestionResult:
        warnings: list[str] = []

        try:
            raw = file_obj.read() if hasattr(file_obj, "read") else file_obj
            xf = pd.ExcelFile(io.BytesIO(raw) if isinstance(raw, bytes) else raw)
            sheets = xf.sheet_names

            if isinstance(sheet_name, int) and sheet_name >= len(sheets):
                sheet_name = 0
                warnings.append(f"Requested sheet index out of range. Loaded '{sheets[0]}'.")

            df = pd.read_excel(xf, sheet_name=sheet_name)

        except Exception as exc:
            return self._make_error(filename, f"Excel read error: {exc}")

        if parse_dates:
            df, date_cols = self._auto_parse_dates(df)
            if date_cols:
                warnings.append(f"Auto-parsed date columns: {', '.join(date_cols)}")

        if len(df) > ROW_WARNING_THRESHOLD:
            warnings.append(f"Large file: {len(df):,} rows.")

        active_sheet = sheets[sheet_name] if isinstance(sheet_name, int) else sheet_name

        return self._make_success(
            df,
            source=f"Excel · {filename} · sheet '{active_sheet}'",
            warnings=warnings,
            metadata={
                "filename": filename,
                "sheets": sheets,
                "active_sheet": active_sheet,
            },
        )

    # ── helpers ──────────────────────────────────────────────────────────
    def _auto_parse_dates(self, df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        """Try to parse object columns that look like dates."""
        date_cols: list[str] = []
        date_keywords = ("date", "time", "dt", "timestamp", "created", "updated", "at")

        for col in df.select_dtypes(include="object").columns:
            if any(kw in col.lower() for kw in date_keywords):
                try:
                    parsed = pd.to_datetime(df[col], infer_datetime_format=True, errors="coerce")
                    if parsed.notna().mean() > 0.8:
                        df[col] = parsed
                        date_cols.append(col)
                except Exception:
                    pass

        return df, date_cols