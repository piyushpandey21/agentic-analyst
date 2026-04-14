"""
ingestion/pdf_connector.py
───────────────────────────
Extracts structured data from PDF files.

Strategy (tried in order):
  1. PyMuPDF  (fitz)      — fast, good table detection
  2. pdfplumber           — excellent table extraction
  3. pdfminer.six         — text-only fallback
  4. stdlib fallback      — returns raw bytes info if all else fails

The connector always returns a DataFrame. For text-heavy PDFs
with no tables, it returns a two-column DF: [page, text].
"""

from __future__ import annotations
import io
import re
import pandas as pd
from .base import BaseConnector, IngestionResult


class PDFConnector(BaseConnector):
    name = "pdf"

    def load(
        self,
        file_obj,
        filename: str,
        extract_mode: str = "auto",   # "auto" | "tables" | "text"
        page_range: tuple[int, int] | None = None,
    ) -> IngestionResult:
        """
        Parameters
        ----------
        file_obj     : file-like or bytes
        filename     : original filename
        extract_mode : "auto" = try tables first, fall back to text
                       "tables" = only extract tables
                       "text" = only extract text → DataFrame
        page_range   : (start, end) 1-based page numbers, inclusive.
                       None means all pages.
        """
        raw = file_obj.read() if hasattr(file_obj, "read") else file_obj
        source = f"PDF · {filename}"

        # Try extractors in priority order
        result = None

        if extract_mode in ("auto", "tables"):
            result = self._try_pymupdf(raw, filename, source, page_range)
            if result and result.success and result.row_count > 0:
                return result

            result = self._try_pdfplumber(raw, filename, source, page_range)
            if result and result.success and result.row_count > 0:
                return result

        if extract_mode in ("auto", "text"):
            result = self._try_text_extraction(raw, filename, source, page_range)
            if result and result.success:
                return result

        return self._make_error(
            source,
            "Could not extract data from PDF. "
            "Install pymupdf or pdfplumber for better PDF support: "
            "pip install pymupdf pdfplumber"
        )

    # ── PyMuPDF extractor ────────────────────────────────────────────────

    def _try_pymupdf(self, raw: bytes, filename: str, source: str, page_range) -> IngestionResult | None:
        try:
            import fitz  # type: ignore
        except ImportError:
            return None

        warnings: list[str] = []
        all_tables: list[pd.DataFrame] = []
        all_text_pages: list[dict] = []

        try:
            doc = fitz.open(stream=raw, filetype="pdf")
            pages = self._page_indices(doc.page_count, page_range)

            for i in pages:
                page = doc[i]
                # Try structured table extraction
                try:
                    tabs = page.find_tables()
                    for tab in tabs.tables:
                        df_tab = tab.to_pandas()
                        if not df_tab.empty:
                            df_tab["_page"] = i + 1
                            all_tables.append(df_tab)
                except Exception:
                    pass

                # Always capture text for fallback
                text = page.get_text("text").strip()
                if text:
                    all_text_pages.append({"page": i + 1, "text": text})

            doc.close()
        except Exception as exc:
            return self._make_error(source, f"PyMuPDF error: {exc}")

        if all_tables:
            df = pd.concat(all_tables, ignore_index=True)
            warnings.append(f"Extracted {len(all_tables)} table(s) using PyMuPDF.")
            return self._make_success(
                df, source, warnings,
                metadata={"extractor": "pymupdf", "mode": "tables", "filename": filename}
            )

        if all_text_pages:
            df = pd.DataFrame(all_text_pages)
            warnings.append("No tables found. Extracted raw text per page.")
            return self._make_success(
                df, source, warnings,
                metadata={"extractor": "pymupdf", "mode": "text", "filename": filename}
            )

        return None

    # ── pdfplumber extractor ─────────────────────────────────────────────

    def _try_pdfplumber(self, raw: bytes, filename: str, source: str, page_range) -> IngestionResult | None:
        try:
            import pdfplumber  # type: ignore
        except ImportError:
            return None

        warnings: list[str] = []
        all_tables: list[pd.DataFrame] = []

        try:
            with pdfplumber.open(io.BytesIO(raw)) as pdf:
                pages = self._page_indices(len(pdf.pages), page_range)
                for i in pages:
                    page = pdf.pages[i]
                    for table in page.extract_tables():
                        if table and len(table) > 1:
                            df_tab = pd.DataFrame(table[1:], columns=table[0])
                            df_tab["_page"] = i + 1
                            all_tables.append(df_tab)
        except Exception as exc:
            return self._make_error(source, f"pdfplumber error: {exc}")

        if all_tables:
            df = pd.concat(all_tables, ignore_index=True)
            warnings.append(f"Extracted {len(all_tables)} table(s) using pdfplumber.")
            return self._make_success(
                df, source, warnings,
                metadata={"extractor": "pdfplumber", "mode": "tables", "filename": filename}
            )

        return None

    # ── Text-only fallback ────────────────────────────────────────────────

    def _try_text_extraction(self, raw: bytes, filename: str, source: str, page_range) -> IngestionResult | None:
        """
        Try pdfminer, then attempt a very basic PDF text parse.
        Always returns something if the file is a valid PDF.
        """
        try:
            from pdfminer.high_level import extract_pages  # type: ignore
            from pdfminer.layout import LTTextContainer    # type: ignore

            pages_text: list[dict] = []
            all_pages = list(extract_pages(io.BytesIO(raw)))
            indices = self._page_indices(len(all_pages), page_range)

            for i in indices:
                page_layout = all_pages[i]
                text = ""
                for element in page_layout:
                    if isinstance(element, LTTextContainer):
                        text += element.get_text()
                if text.strip():
                    pages_text.append({"page": i + 1, "text": text.strip()})

            if pages_text:
                df = pd.DataFrame(pages_text)
                return self._make_success(
                    df, source,
                    warnings=["Extracted text-only (no tables found). Install pymupdf for better extraction."],
                    metadata={"extractor": "pdfminer", "mode": "text", "filename": filename}
                )
        except ImportError:
            pass
        except Exception:
            pass

        # Last resort: minimal raw parse
        return self._minimal_pdf_parse(raw, filename, source, page_range)

    def _minimal_pdf_parse(self, raw: bytes, filename: str, source: str, page_range) -> IngestionResult | None:
        """
        Very basic PDF text extraction using only stdlib.
        Finds text streams between BT...ET markers.
        Works on simple PDFs; complex layouts may give garbled output.
        """
        try:
            text = raw.decode("latin-1", errors="replace")
            # Extract text between BT (begin text) and ET (end text) markers
            blocks = re.findall(r"BT(.*?)ET", text, re.DOTALL)
            lines: list[str] = []
            for block in blocks:
                tj_matches = re.findall(r"\((.*?)\)\s*Tj", block)
                for m in tj_matches:
                    cleaned = m.strip()
                    if cleaned:
                        lines.append(cleaned)

            if lines:
                df = pd.DataFrame({"text": lines})
                return self._make_success(
                    df, source,
                    warnings=[
                        "Used minimal built-in PDF parser. "
                        "Install pymupdf for accurate extraction: pip install pymupdf"
                    ],
                    metadata={"extractor": "stdlib", "mode": "text", "filename": filename}
                )
        except Exception:
            pass

        return None

    # ── helpers ──────────────────────────────────────────────────────────

    def _page_indices(self, total: int, page_range: tuple[int, int] | None) -> list[int]:
        if page_range is None:
            return list(range(total))
        start = max(0, page_range[0] - 1)
        end = min(total, page_range[1])
        return list(range(start, end))