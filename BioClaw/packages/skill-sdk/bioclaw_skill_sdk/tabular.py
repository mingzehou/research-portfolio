"""Reusable local-only tabular input profiling for BioClaw Skills."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_FEATURE_ALIASES = {"feature", "featureid", "gene", "geneid", "symbol", "id", "otu", "asv", "protein", "metabolite", "基因", "基因id", "特征", "特征id"}
DEFAULT_SAMPLE_ALIASES = {"sample", "sampleid", "samplename", "样本", "样本id", "样本名"}
DEFAULT_VALUE_ALIASES = {"value", "expression", "abundance", "count", "counts", "intensity", "tpm", "fpkm", "表达量", "丰度", "数值"}


def _normalized_header(value: Any) -> str:
    return "".join(character for character in str(value).strip().lower() if character not in " _-.")


def _excel_engine(name: str) -> str | None:
    if name.endswith((".xlsx", ".xlsm")):
        return "openpyxl"
    if name.endswith(".xls"):
        return "xlrd"
    if name.endswith(".ods"):
        return "odf"
    return None


def _read_delimited(path: Path, header: int | None, rows: int | None = None) -> pd.DataFrame:
    name = path.name.lower()
    options: dict[str, Any] = {"header": header, "nrows": rows}
    if name.endswith((".csv", ".csv.gz")):
        return pd.read_csv(path, **options)
    if name.endswith((".tsv", ".tab", ".tsv.gz", ".tab.gz")):
        return pd.read_csv(path, sep="\t", **options)
    if name.endswith((".txt", ".txt.gz")):
        return pd.read_csv(path, sep=None, engine="python", **options)
    raise ValueError("Unsupported delimited table format")


def _read_table(path: Path, sheet_name: str | int, header: int | None, rows: int | None = None) -> pd.DataFrame:
    engine = _excel_engine(path.name.lower())
    if engine:
        return pd.read_excel(path, engine=engine, sheet_name=sheet_name, header=header, nrows=rows)
    return _read_delimited(path, header=header, rows=rows)


def _header_score(preview: pd.DataFrame, row_index: int) -> float:
    header = preview.iloc[row_index]
    non_empty = header[header.notna() & header.astype(str).str.strip().ne("")]
    if len(non_empty) < 2:
        return -1.0
    data = preview.iloc[row_index + 1 : row_index + 9, list(non_empty.index)]
    if data.empty:
        return -1.0
    numeric_density = data.apply(lambda column: pd.to_numeric(column, errors="coerce").notna().mean()).mean()
    textual_ratio = pd.to_numeric(non_empty, errors="coerce").isna().mean()
    uniqueness = non_empty.astype(str).nunique() / len(non_empty)
    coverage = len(non_empty) / max(1, preview.shape[1])
    return float(numeric_density * 0.64 + textual_ratio * 0.18 + uniqueness * 0.12 + coverage * 0.06)


def _detect_header_row(path: Path, sheet_name: str | int) -> tuple[int, float]:
    preview = _read_table(path, sheet_name, header=None, rows=24)
    candidates = range(min(10, max(1, len(preview) - 1)))
    scored = [(index, _header_score(preview, index)) for index in candidates]
    row, score = max(scored, key=lambda item: item[1])
    return row, max(0.0, min(1.0, score))


def _resolve_column(frame: pd.DataFrame, requested: Any, aliases: set[str]) -> Any | None:
    if isinstance(requested, str) and requested and requested != "auto":
        exact = next((column for column in frame.columns if str(column) == requested), None)
        if exact is not None:
            return exact
        normalized = _normalized_header(requested)
        return next((column for column in frame.columns if _normalized_header(column) == normalized), None)
    return next((column for column in frame.columns if _normalized_header(column) in aliases), None)


def _numeric_wide_matrix(frame: pd.DataFrame, params: dict[str, Any], warnings: list[str], feature_aliases: set[str], sample_aliases: set[str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    feature_column = _resolve_column(frame, params.get("feature_column"), feature_aliases)
    requested_index = params.get("index_column", "auto")
    if isinstance(requested_index, int):
        if requested_index < 0 or requested_index >= len(frame.columns):
            raise ValueError("index_column is outside the available column range")
        index_column = frame.columns[requested_index]
    else:
        index_column = feature_column
        if index_column is None:
            first_column = frame.columns[0]
            first_values = frame[first_column]
            if first_values.is_unique and pd.to_numeric(first_values, errors="coerce").notna().mean() < 0.5:
                index_column = first_column

    adaptations: list[str] = []
    if index_column is None:
        labels = [f"Row_{index + 1:06d}" for index in range(len(frame))]
        data = frame.copy()
        warnings.append("No unique feature-label column was detected; generated explicit row labels for this run")
        adaptations.append("Generated row labels because the source table did not contain a clear feature identifier")
    else:
        labels = frame[index_column].astype(str).str.strip().tolist()
        data = frame.drop(columns=[index_column])
        adaptations.append(f"Used '{index_column}' as the feature-label column")

    numeric_columns: dict[str, pd.Series] = {}
    ignored_columns: list[str] = []
    for column in data.columns:
        converted = pd.to_numeric(data[column], errors="coerce")
        non_empty = data[column].notna() & data[column].astype(str).str.strip().ne("")
        invalid = converted.isna() & non_empty
        if invalid.any() and converted.notna().any():
            rows = [str(index + 2) for index in np.flatnonzero(invalid.to_numpy())[:5]]
            raise ValueError(f"Column '{column}' mixes numeric and non-numeric values near rows {', '.join(rows)}")
        if converted.notna().any():
            numeric_columns[str(column)] = converted
        else:
            ignored_columns.append(str(column))
    if len(numeric_columns) < 2:
        raise ValueError("Could not identify at least two numeric sample columns; check headers or choose long-format column mappings")

    numeric = pd.DataFrame(numeric_columns, index=frame.index)
    numeric.index = labels
    if ignored_columns:
        warnings.append("Ignored non-numeric annotation columns: " + ", ".join(ignored_columns))
        adaptations.append("Ignored non-numeric annotation columns instead of treating them as expression values")

    if index_column is not None and _normalized_header(index_column) in sample_aliases:
        numeric = numeric.transpose()
        adaptations.append("Detected samples in rows from the index header and transposed the matrix")
        layout = "transposed-wide"
    else:
        layout = "wide"
    return numeric, {
        "layout": layout,
        "featureColumn": str(index_column) if index_column is not None else None,
        "sampleColumn": None,
        "valueColumn": None,
        "ignoredColumns": ignored_columns,
        "adaptations": adaptations,
    }


def load_numeric_matrix(path: Path, params: dict[str, Any], warnings: list[str], *, feature_aliases: set[str] | None = None, sample_aliases: set[str] | None = None, value_aliases: set[str] | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load a numeric matrix and return a complete, auditable input profile."""
    feature_aliases = DEFAULT_FEATURE_ALIASES | (feature_aliases or set())
    sample_aliases = DEFAULT_SAMPLE_ALIASES | (sample_aliases or set())
    value_aliases = DEFAULT_VALUE_ALIASES | (value_aliases or set())
    name = path.name.lower()
    supported = (".csv", ".tsv", ".tab", ".txt", ".csv.gz", ".tsv.gz", ".tab.gz", ".txt.gz", ".xlsx", ".xlsm", ".xls", ".ods")
    if not name.endswith(supported):
        raise ValueError("Unsupported table format")

    sheet_name = params.get("sheet_name", 0)
    requested_header = params.get("header_row", "auto")
    if requested_header == "auto":
        header_row, header_confidence = _detect_header_row(path, sheet_name)
    else:
        header_row = requested_header
        header_confidence = 1.0
    frame = _read_table(path, sheet_name, header=header_row)
    if frame.shape[0] < 2 or frame.shape[1] < 2:
        raise ValueError("The matrix must contain at least 2 rows and 2 numeric columns")
    if header_row is None:
        frame.columns = [f"Column_{index + 1}" for index in range(frame.shape[1])]
    else:
        frame.columns = [str(column).strip() for column in frame.columns]

    feature_column = _resolve_column(frame, params.get("feature_column"), feature_aliases)
    sample_column = _resolve_column(frame, params.get("sample_column"), sample_aliases)
    value_column = _resolve_column(frame, params.get("value_column"), value_aliases)
    layout = params.get("layout", "auto")
    use_long = layout == "long" or (layout == "auto" and feature_column is not None and sample_column is not None and value_column is not None)

    if use_long:
        if feature_column is None or sample_column is None or value_column is None:
            raise ValueError("Long-format input requires feature, sample, and value columns; specify their column names")
        selected = frame[[feature_column, sample_column, value_column]].copy()
        selected[value_column] = pd.to_numeric(selected[value_column], errors="coerce")
        if selected[value_column].isna().any():
            raise ValueError(f"Long-format value column '{value_column}' contains missing or non-numeric values")
        if selected.duplicated([feature_column, sample_column]).any():
            raise ValueError("Long-format input contains duplicate feature/sample pairs; aggregate them explicitly before plotting")
        numeric = selected.pivot(index=feature_column, columns=sample_column, values=value_column)
        profile = {
            "layout": "long-to-wide",
            "featureColumn": str(feature_column),
            "sampleColumn": str(sample_column),
            "valueColumn": str(value_column),
            "ignoredColumns": [str(column) for column in frame.columns if column not in {feature_column, sample_column, value_column}],
            "adaptations": ["Detected tidy/long input and pivoted feature, sample, and value columns into a matrix"],
        }
    else:
        numeric, profile = _numeric_wide_matrix(frame, params, warnings, feature_aliases, sample_aliases)

    if not numeric.index.is_unique:
        raise ValueError("Feature labels must be unique after input-layout normalization")
    if numeric.isna().any().any():
        raise ValueError("Missing values are not allowed without an explicit strategy")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("The matrix contains infinite values")
    numeric.index = numeric.index.astype(str)
    numeric.columns = numeric.columns.astype(str)
    profile.update({
        "headerRow": header_row,
        "headerConfidence": round(header_confidence, 3),
        "skippedPreambleRows": header_row or 0,
        "rows": int(numeric.shape[0]),
        "columns": int(numeric.shape[1]),
    })
    if requested_header == "auto" and header_confidence < 0.58:
        warnings.append(f"Header-row detection confidence is low ({header_confidence:.2f}); review the input profile before interpreting results")
    if (header_row or 0) > 0:
        profile["adaptations"].append(f"Skipped {header_row} preamble row(s) before the detected header")
    return numeric, profile
