"""Flexible table loading helpers shared by BioClaw plotting Skills."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from .tabular import _detect_header_row, _normalized_header, _read_table


def load_table(path: Path, params: dict[str, Any], warnings: list[str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read common delimited/spreadsheet formats and detect a preamble/header row."""
    requested = params.get("header_row", "auto")
    sheet = params.get("sheet_name", 0)
    if requested == "auto":
        header_row, confidence = _detect_header_row(path, sheet)
    else:
        header_row, confidence = requested, 1.0
    frame = _read_table(path, sheet, header=header_row)
    frame.columns = [str(column).strip() for column in frame.columns]
    if frame.empty or frame.shape[1] < 2:
        raise ValueError("The input table must contain data rows and at least two columns")
    adaptations = []
    if (header_row or 0) > 0:
        adaptations.append(f"Skipped {header_row} preamble row(s) before the detected header")
    if requested == "auto" and confidence < 0.58:
        warnings.append(f"Header-row detection confidence is low ({confidence:.2f}); review detected columns")
    return frame, {
        "layout": "table",
        "headerRow": header_row,
        "headerConfidence": round(confidence, 3),
        "skippedPreambleRows": header_row or 0,
        "rows": int(frame.shape[0]),
        "columns": int(frame.shape[1]),
        "adaptations": adaptations,
    }


def resolve_column(frame: pd.DataFrame, requested: Any, aliases: Iterable[str], *, required: bool = True) -> str | None:
    """Resolve an explicit or aliased column name without silently choosing unrelated data."""
    normalized_aliases = {_normalized_header(alias) for alias in aliases}
    if isinstance(requested, str) and requested and requested != "auto":
        normalized = _normalized_header(requested)
        match = next((column for column in frame.columns if _normalized_header(column) == normalized), None)
        if match is None and required:
            raise ValueError(f"Column '{requested}' was not found; available columns: {', '.join(frame.columns)}")
        return match
    match = next((column for column in frame.columns if _normalized_header(column) in normalized_aliases), None)
    if match is None and required:
        raise ValueError(f"Could not identify a required column; available columns: {', '.join(frame.columns)}")
    return match


def numeric_series(frame: pd.DataFrame, column: str, *, allow_missing: bool = False) -> pd.Series:
    converted = pd.to_numeric(frame[column], errors="coerce")
    invalid = converted.isna() & frame[column].notna() & frame[column].astype(str).str.strip().ne("")
    if invalid.any():
        rows = ", ".join(str(index + 2) for index in invalid[invalid].index[:5])
        raise ValueError(f"Column '{column}' contains non-numeric values near rows {rows}")
    if not allow_missing and converted.isna().any():
        raise ValueError(f"Column '{column}' contains missing values")
    return converted


def dataframe_preview(frame: pd.DataFrame, max_rows: int = 60, max_columns: int = 18) -> dict[str, Any]:
    visible = frame.iloc[:max_rows, :max_columns]
    values = visible.astype(object).where(pd.notna(visible), None).values.tolist()
    return {
        "columns": [str(column) for column in visible.columns],
        "rows": values,
        "totalRows": int(frame.shape[0]),
        "totalColumns": int(frame.shape[1]),
        "truncated": frame.shape[0] > max_rows or frame.shape[1] > max_columns,
    }
