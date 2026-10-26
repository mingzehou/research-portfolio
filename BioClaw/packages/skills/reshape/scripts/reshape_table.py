#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bioclaw_skill_sdk import artifact, dataframe_preview, finish_axes, finish_result, log_entry, resolve_palette, save_figure, setup_theme, write_json

SKILL_ID, VERSION = "bioclaw.reshape", "1.0.1"
DEFAULTS = {
    "direction": "auto", "id_columns": None, "value_columns": None, "index_columns": None,
    "column_column": "auto", "value_column": "auto", "variable_name": "sample",
    "output_value_name": "value", "aggregation": "error", "drop_missing_values": False,
    "header_row": "auto", "sheet_name": 0, "title": None, "figure_width": 10,
    "figure_height": 6, "font_scale": 0.9, "dpi": 300,
}
FEATURE_ALIASES = {"feature", "featureid", "gene", "geneid", "symbol", "otu", "asv", "protein", "metabolite", "基因", "特征"}
SAMPLE_ALIASES = {"sample", "sampleid", "samplename", "condition", "group", "样本", "分组"}
VALUE_ALIASES = {"value", "expression", "abundance", "count", "counts", "intensity", "tpm", "fpkm", "表达量", "丰度", "数值"}


def norm(value: Any) -> str:
    return "".join(ch for ch in str(value).strip().lower() if ch not in " _-.")


def read_table(path: Path, sheet_name: str | int, header_row: str | int) -> tuple[pd.DataFrame, int]:
    header = 0 if header_row == "auto" else int(header_row)
    name = path.name.lower()
    if name.endswith((".xlsx", ".xlsm", ".xls", ".ods")):
        engine = "openpyxl" if name.endswith((".xlsx", ".xlsm")) else "xlrd" if name.endswith(".xls") else "odf"
        frame = pd.read_excel(path, engine=engine, sheet_name=sheet_name, header=header)
    elif name.endswith((".tsv", ".tab", ".tsv.gz", ".tab.gz")):
        frame = pd.read_csv(path, sep="\t", header=header)
    elif name.endswith((".txt", ".txt.gz")):
        frame = pd.read_csv(path, sep=None, engine="python", header=header)
    elif name.endswith((".csv", ".csv.gz")):
        frame = pd.read_csv(path, header=header)
    else:
        raise ValueError("Unsupported table format")
    if frame.empty or frame.shape[1] < 2:
        raise ValueError("The table must contain at least one data row and two columns")
    frame.columns = [str(col).strip() for col in frame.columns]
    return frame, header


def find_column(frame: pd.DataFrame, requested: str | None, aliases: set[str]) -> str | None:
    if requested and requested != "auto":
        target = norm(requested)
        return next((str(col) for col in frame.columns if str(col) == requested or norm(col) == target), None)
    return next((str(col) for col in frame.columns if norm(col) in aliases), None)


def resolve_columns(frame: pd.DataFrame, requested: list[str] | None, role: str) -> list[str]:
    if not requested:
        return []
    resolved: list[str] = []
    for name in requested:
        column = find_column(frame, name, set())
        if column is None:
            raise ValueError(f"Could not find {role} column '{name}'")
        resolved.append(column)
    return resolved


def infer_direction(frame: pd.DataFrame, requested: str) -> tuple[str, str]:
    if requested != "auto":
        return requested, "explicit user selection"
    feature = find_column(frame, "auto", FEATURE_ALIASES)
    sample = find_column(frame, "auto", SAMPLE_ALIASES)
    value = find_column(frame, "auto", VALUE_ALIASES)
    if feature and sample and value and len({feature, sample, value}) == 3:
        return "long_to_wide", "detected feature, sample, and value columns"
    return "wide_to_long", "did not detect a complete feature/sample/value long-table signature"


def wide_to_long(frame: pd.DataFrame, params: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any], int]:
    id_columns = resolve_columns(frame, params["id_columns"], "ID")
    value_columns = resolve_columns(frame, params["value_columns"], "value")
    if not id_columns:
        candidates = []
        for col in frame.columns:
            series = frame[col]
            numeric_ratio = pd.to_numeric(series, errors="coerce").notna().mean()
            if numeric_ratio < 0.5 and series.astype(str).nunique(dropna=True) >= max(1, int(series.notna().sum() * 0.8)):
                candidates.append(str(col))
        id_columns = candidates[:1] or [str(frame.columns[0])]
    if not value_columns:
        value_columns = [str(col) for col in frame.columns if str(col) not in id_columns and pd.to_numeric(frame[col], errors="coerce").notna().mean() >= 0.8]
    if not value_columns:
        raise ValueError("No numeric measurement columns were found for wide-to-long conversion")
    working = frame.copy()
    for column in value_columns:
        working[column] = pd.to_numeric(working[column], errors="coerce")
    result = working.melt(
        id_vars=id_columns, value_vars=value_columns,
        var_name=params["variable_name"], value_name=params["output_value_name"],
    )
    missing_before = int(result[params["output_value_name"]].isna().sum())
    if params["drop_missing_values"]:
        result = result.dropna(subset=[params["output_value_name"]]).reset_index(drop=True)
    mapping = {
        "direction": "wide_to_long", "idColumns": id_columns, "measurementColumns": value_columns,
        "variableColumn": params["variable_name"], "valueColumn": params["output_value_name"],
        "droppedMissingValues": missing_before if params["drop_missing_values"] else 0,
    }
    return result, mapping, 0


def long_to_wide(frame: pd.DataFrame, params: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any], int]:
    index_columns = resolve_columns(frame, params["index_columns"], "index")
    if not index_columns:
        feature = find_column(frame, "auto", FEATURE_ALIASES)
        index_columns = [feature or str(frame.columns[0])]
    column_column = find_column(frame, params["column_column"], SAMPLE_ALIASES)
    value_column = find_column(frame, params["value_column"], VALUE_ALIASES)
    if column_column is None:
        excluded = set(index_columns)
        column_column = next((str(col) for col in frame.columns if str(col) not in excluded and pd.to_numeric(frame[col], errors="coerce").notna().mean() < 0.5), None)
    if value_column is None:
        excluded = set(index_columns + ([column_column] if column_column else []))
        value_column = next((str(col) for col in frame.columns if str(col) not in excluded and pd.to_numeric(frame[col], errors="coerce").notna().mean() >= 0.8), None)
    if not column_column or not value_column:
        raise ValueError("Long-to-wide conversion requires index, column, and numeric value roles")
    working = frame[index_columns + [column_column, value_column]].copy()
    working[value_column] = pd.to_numeric(working[value_column], errors="coerce")
    if working[value_column].isna().any() and not params["drop_missing_values"]:
        raise ValueError(f"Value column '{value_column}' contains missing or non-numeric cells")
    if params["drop_missing_values"]:
        working = working.dropna(subset=[value_column])
    duplicate_mask = working.duplicated(index_columns + [column_column], keep=False)
    duplicate_rows = int(duplicate_mask.sum())
    if duplicate_rows and params["aggregation"] == "error":
        raise ValueError(f"Found {duplicate_rows} rows with duplicate index/column combinations; choose an explicit aggregation strategy")
    if duplicate_rows:
        pivot = pd.pivot_table(
            working, index=index_columns, columns=column_column, values=value_column,
            aggfunc=params["aggregation"], dropna=False,
        )
    else:
        pivot = working.pivot(index=index_columns, columns=column_column, values=value_column)
    result = pivot.reset_index()
    result.columns = [str(col) for col in result.columns]
    mapping = {
        "direction": "long_to_wide", "indexColumns": index_columns, "columnColumn": column_column,
        "valueColumn": value_column, "aggregation": params["aggregation"], "duplicateRowsAggregated": duplicate_rows,
    }
    return result, mapping, duplicate_rows


def run(params_path: Path, output_dir: Path) -> dict[str, Any]:
    started_at, started = datetime.now(timezone.utc).isoformat(), perf_counter()
    params = DEFAULTS | json.loads(params_path.read_text(encoding="utf-8-sig"))
    output_dir.mkdir(parents=True, exist_ok=True)
    source = Path(params["input_path"]).resolve(strict=True)
    warnings: list[str] = []
    logs = [log_entry("initialization", "运行已开始", f"已载入长宽表转换 Skill v{VERSION}。")]
    frame, header_row = read_table(source, params["sheet_name"], params["header_row"])
    direction, reason = infer_direction(frame, params["direction"])
    if direction == "wide_to_long":
        result, mapping, duplicate_rows = wide_to_long(frame, params)
    else:
        result, mapping, duplicate_rows = long_to_wide(frame, params)
    if result.empty:
        raise ValueError("The conversion produced an empty table")

    mapping.update({
        "sourceRows": int(frame.shape[0]), "sourceColumns": int(frame.shape[1]),
        "outputRows": int(result.shape[0]), "outputColumns": int(result.shape[1]),
        "headerRow": header_row, "decisionReason": reason,
    })
    if params["direction"] == "auto":
        warnings.append(f"Automatic direction selected {direction}; review the saved column mapping")
    if duplicate_rows:
        warnings.append(f"Aggregated {duplicate_rows} rows with duplicate key combinations using {params['aggregation']}")

    table_path = output_dir / "reshaped_table.csv"
    result.to_csv(table_path, index=False)
    mapping_path = output_dir / "column_mapping.json"
    write_json(mapping_path, mapping)
    effective_path = output_dir / "params.json"
    write_json(effective_path, {key: value for key, value in params.items() if key != "input_path"})

    setup_theme(params["font_scale"])
    colors = resolve_palette("bioclaw", 4)
    fig, axes = plt.subplots(1, 2, figsize=(float(params["figure_width"]), float(params["figure_height"])))
    dimensions = [frame.shape[0], frame.shape[1], result.shape[0], result.shape[1]]
    labels = ["Input\nrows", "Input\ncolumns", "Output\nrows", "Output\ncolumns"]
    axes[0].bar(labels, dimensions, color=colors)
    for idx, value in enumerate(dimensions):
        axes[0].text(idx, value + max(dimensions) * 0.025, f"{value:,}", ha="center", fontweight="bold")
    finish_axes(axes[0], title="Table dimensions", x_label=None, y_label="Count", show_grid=True)
    axes[1].axis("off")
    axes[1].text(0.05, 0.93, "RESHAPE DECISION", color="#64748b", fontsize=10.5, fontweight="bold", va="top")
    axes[1].text(0.05, 0.77, direction.replace("_", " → ").upper(), color=colors[0], fontsize=19, fontweight="bold")
    details = [f"Reason: {reason}"]
    if direction == "wide_to_long":
        details += [f"ID: {', '.join(mapping['idColumns'])}", f"Measurements: {len(mapping['measurementColumns'])}", f"Output roles: {mapping['variableColumn']} + {mapping['valueColumn']}"]
    else:
        details += [f"Index: {', '.join(mapping['indexColumns'])}", f"Columns from: {mapping['columnColumn']}", f"Values from: {mapping['valueColumn']}"]
    axes[1].text(0.05, 0.6, "\n".join(details), color="#334155", fontsize=11, va="top", linespacing=1.7)
    axes[1].text(0.05, 0.12, "Original file preserved\nMapping saved for reproducibility", color="#0f766e", fontsize=10.5, fontweight="semibold")
    fig.suptitle(params["title"] or "Long / wide table conversion", fontsize=16, fontweight="bold")
    fig.tight_layout()
    images = save_figure(fig, output_dir, "reshape_summary", int(params["dpi"]))

    logs += [
        log_entry("input", "输入表读取完成", f"读取 {frame.shape[0]} 行 × {frame.shape[1]} 列，表头行为 {header_row}。"),
        log_entry("decision", "转换方向已确定", f"使用 {direction}；依据：{reason}。"),
        log_entry("mapping", "列角色映射完成", json.dumps(mapping, ensure_ascii=False)),
        log_entry("completion", "运行成功完成", f"输出 {result.shape[0]} 行 × {result.shape[1]} 列，并保存列映射。"),
    ]
    artifacts = images + [
        artifact(table_path, "table", "转换后的表格", "text/csv"),
        artifact(mapping_path, "other", "列映射与转换记录", "application/json"),
        artifact(effective_path, "parameters", "有效参数", "application/json"),
    ]
    return finish_result(
        output_dir=output_dir, skill_id=SKILL_ID, version=VERSION, title="长宽表转换",
        input_summary={"name": source.name, "rows": int(frame.shape[0]), "columns": int(frame.shape[1]), "format": source.suffix.lower().lstrip(".")},
        parameters={key: value for key, value in params.items() if key != "input_path"}, warnings=warnings,
        artifacts=artifacts,
        views=[{"id":"preview","label":"预览","kind":"image","artifact":"reshape_summary.png"},{"id":"data","label":"数据","kind":"table","artifact":table_path.name,"table":dataframe_preview(result)}],
        summary=f"已按 {direction} 将 {frame.shape[0]}×{frame.shape[1]} 的输入转换为 {result.shape[0]}×{result.shape[1]}，原始文件未修改。",
        facts=[{"label":"转换方向","value":direction},{"label":"输入尺寸","value":f"{frame.shape[0]} × {frame.shape[1]}"},{"label":"输出尺寸","value":f"{result.shape[0]} × {result.shape[1]}"},{"label":"聚合重复行","value":str(duplicate_rows)}],
        logs=logs, started_at=started_at, duration_ms=int((perf_counter()-started)*1000), extra={"columnMapping": mapping},
    )


def main() -> int:
    parser=argparse.ArgumentParser();parser.add_argument("--params",type=Path,required=True);parser.add_argument("--output-dir",type=Path,required=True);args=parser.parse_args()
    try:
        result=run(args.params.resolve(strict=True),args.output_dir.resolve());print(json.dumps({"status":result["status"],"artifacts":len(result["artifacts"])},ensure_ascii=False));return 0
    except Exception as error:
        print(json.dumps({"status":"failed","error":str(error)},ensure_ascii=False),file=sys.stderr);return 1


if __name__ == "__main__": raise SystemExit(main())
