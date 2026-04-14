"""
ingestion/base.py
─────────────────
Base class and shared types for all data connectors.
Every connector returns an IngestionResult so the rest of
the system always gets the same shape regardless of source.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import pandas as pd


@dataclass
class IngestionResult:
    """
    Unified result returned by every connector.

    Attributes
    ----------
    success    : True if data was loaded without fatal errors.
    df         : The loaded data as a pandas DataFrame.
    source     : Human-readable label e.g. "CSV · sales.csv".
    row_count  : Number of rows in df.
    col_count  : Number of columns in df.
    warnings   : Non-fatal issues found during loading.
    error      : Fatal error message (set when success=False).
    metadata   : Extra info specific to each connector type.
    """
    success:   bool
    df:        Optional[pd.DataFrame]
    source:    str
    row_count: int                   = 0
    col_count: int                   = 0
    warnings:  list[str]             = field(default_factory=list)
    error:     Optional[str]         = None
    metadata:  dict                  = field(default_factory=dict)

    def __post_init__(self):
        if self.df is not None:
            self.row_count = len(self.df)
            self.col_count = len(self.df.columns)


class BaseConnector:
    """All connectors inherit from this and implement `load()`."""

    name: str = "base"

    def load(self, **kwargs) -> IngestionResult:
        raise NotImplementedError

    def _make_error(self, source: str, error: str) -> IngestionResult:
        return IngestionResult(success=False, df=None, source=source, error=error)

    def _make_success(
        self,
        df: pd.DataFrame,
        source: str,
        warnings: list[str] | None = None,
        metadata: dict | None = None,
    ) -> IngestionResult:
        return IngestionResult(
            success=True,
            df=df,
            source=source,
            warnings=warnings or [],
            metadata=metadata or {},
        )