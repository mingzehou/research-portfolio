#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bioclaw_skill_sdk import artifact, dataframe_preview, finish_axes, finish_result, log_entry, resolve_palette, save_figure, setup_theme, write_json

SKILL_ID, VERSION = "bioclaw.deduplicate", "1.0.1"
DEFAULTS = {
    "id_column": "auto", "numeric_method": "mean", "text_method": "first",
    "text_separator": "; ", "trim_ids": True, "case_sensitive": True, "sort_output": False,
    "header_row": "auto", "sheet_name": 0, "title": None, "figure_width": 10,
    "figure_height": 6, "font_scale": 0.9, "dpi": 300,
}
ID_ALIASES = {"id", "gene", "geneid", "symbol", "feature", "featureid", "otu", "asv", "protein", "metabolite", "基因", "特征"}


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


def resolve_id(frame: pd.DataFrame, requested: str | None) -> str:
    if requested and requested != "auto":
        target = norm(requested)
        found = next((str(col) for col in frame.columns if str(col) == requested or norm(col) == target), None)
        if found:
            return found
        raise ValueError(f"Could not find ID column '{requested}'")
    alias = next((str(col) for col in frame.columns if norm(col) in ID_ALIASES), None)
    if alias:
        return alias
    return str(frame.columns[0])


def classify_columns(frame: pd.DataFrame, id_column: str) -> tuple[list[str], list[str]]:
    numeric_columns: list[str] = []
    text_columns: list[str] = []
    for column in frame.columns:
        column = str(column)
        if column == id_column:
            continue
        source = frame[column]
        non_empty = source[source.notna() & source.astype(str).str.strip().ne("")]
        converted = pd.to_numeric(non_empty, errors="coerce")
        if len(non_empty) and converted.notna().all():
            numeric_columns.append(column)
        elif converted.notna().any():
            raise ValueError(f"Column '{column}' mixes numeric and non-numeric values; clean it before aggregation")
        else:
            text_columns.append(column)
    return numeric_columns, text_columns


def text_aggregator(method: str, separator: str) -> Callable[[pd.Series], Any]:
    def values(series: pd.Series) -> list[str]:
        return list(dict.fromkeys(series.dropna().astype(str).str.strip().loc[lambda s: s.ne("")].tolist()))
    if method == "first":
        return lambda series: (values(series) or [""])[0]
    if method == "last":
        return lambda series: (values(series) or [""])[-1]
    if method == "concat":
        return lambda series: separator.join(values(series))
    def require_equal(series: pd.Series) -> str:
        unique = values(series)
        if len(unique) > 1:
            raise ValueError(f"Text aggregation is set to error but a duplicate group contains conflicting values: {unique[:3]}")
        return (unique or [""])[0]
    return require_equal


def run(params_path: Path, output_dir: Path) -> dict[str, Any]:
    started_at, started = datetime.now(timezone.utc).isoformat(), perf_counter()
    params = DEFAULTS | json.loads(params_path.read_text(encoding="utf-8-sig"))
    output_dir.mkdir(parents=True, exist_ok=True)
    source = Path(params["input_path"]).resolve(strict=True)
    warnings: list[str] = []
    logs = [log_entry("initialization", "运行已开始", f"已载入重复 ID 聚合 Skill v{VERSION}。")]
    frame, header_row = read_table(source, params["sheet_name"], params["header_row"])
    id_column = resolve_id(frame, params["id_column"])
    original_ids = frame[id_column].astype("string")
    if original_ids.isna().any() or original_ids.str.strip().eq("").any():
        raise ValueError(f"ID column '{id_column}' contains blank values")
    display_ids = original_ids.str.strip() if params["trim_ids"] else original_ids
    group_keys = display_ids if params["case_sensitive"] else display_ids.str.casefold()
    working = frame.copy()
    working["__group_key__"] = group_keys
    working["__display_id__"] = display_ids
    numeric_columns, text_columns = classify_columns(frame, id_column)
    for column in numeric_columns:
        working[column] = pd.to_numeric(working[column], errors="coerce")

    counts = working.groupby("__group_key__", sort=False).size()
    repeated = counts[counts > 1]
    duplicate_groups = int(len(repeated))
    duplicate_rows = int(repeated.sum())
    duplicate_detail_rows: list[dict[str, Any]] = []
    for key, count in repeated.items():
        group = working.loc[working["__group_key__"] == key]
        conflicts = [column for column in text_columns if group[column].dropna().astype(str).str.strip().replace("", np.nan).dropna().nunique() > 1]
        duplicate_detail_rows.append({
            "id": str(group["__display_id__"].iloc[0]), "occurrences": int(count),
            "source_rows": ";".join(str(index + 2) for index in group.index.tolist()),
            "conflicting_text_columns": "; ".join(conflicts),
        })
    duplicate_detail = pd.DataFrame(duplicate_detail_rows, columns=["id", "occurrences", "source_rows", "conflicting_text_columns"])

    if duplicate_groups and params["numeric_method"] == "error" and numeric_columns:
        raise ValueError(f"Found {duplicate_groups} duplicated ID groups; choose a numeric aggregation strategy")
    numeric_method = params["numeric_method"] if params["numeric_method"] != "error" else "first"
    aggregations: dict[str, Any] = {column: numeric_method for column in numeric_columns}
    aggregate_text = text_aggregator(params["text_method"], params["text_separator"])
    aggregations.update({column: aggregate_text for column in text_columns})
    aggregations["__display_id__"] = "first"
    if duplicate_groups:
        grouped = working.groupby("__group_key__", sort=False, dropna=False).agg(aggregations).reset_index(drop=True)
    else:
        grouped = working[["__display_id__"] + numeric_columns + text_columns].copy()
        warnings.append("No duplicated identifiers were found; the output preserves all input rows")
    result = grouped.rename(columns={"__display_id__": id_column})[[id_column] + [str(col) for col in frame.columns if str(col) != id_column]]
    if params["sort_output"]:
        result = result.sort_values(id_column, key=lambda series: series.astype(str).str.casefold()).reset_index(drop=True)

    table_path = output_dir / "deduplicated_table.csv"
    result.to_csv(table_path, index=False)
    detail_path = output_dir / "duplicate_groups.csv"
    duplicate_detail.to_csv(detail_path, index=False)
    report = {
        "idColumn": id_column, "inputRows": int(frame.shape[0]), "outputRows": int(result.shape[0]),
        "duplicateGroups": duplicate_groups, "duplicateRows": duplicate_rows,
        "removedByAggregation": int(frame.shape[0] - result.shape[0]), "numericColumns": numeric_columns,
        "textColumns": text_columns, "numericMethod": params["numeric_method"], "textMethod": params["text_method"],
        "trimIds": params["trim_ids"], "caseSensitive": params["case_sensitive"], "headerRow": header_row,
    }
    report_path = output_dir / "aggregation_report.json"
    write_json(report_path, report)
    effective_path = output_dir / "params.json"
    write_json(effective_path, {key:value for key,value in params.items() if key != "input_path"})

    setup_theme(params["font_scale"])
    colors = resolve_palette("bioclaw", 4)
    fig, axes = plt.subplots(1, 2, figsize=(float(params["figure_width"]), float(params["figure_height"])))
    bars = [int(frame.shape[0]), int(result.shape[0]), duplicate_groups]
    labels = ["Input rows", "Unique IDs", "Duplicate groups"]
    axes[0].bar(labels, bars, color=[colors[1], colors[0], colors[3]])
    for index, value in enumerate(bars):
        axes[0].text(index, value + max(bars + [1]) * 0.025, str(value), ha="center", fontweight="bold")
    finish_axes(axes[0], title="Aggregation overview", x_label=None, y_label="Count", show_grid=True)
    axes[0].tick_params(axis="x", rotation=10)
    if not duplicate_detail.empty:
        shown = duplicate_detail.sort_values("occurrences").tail(12)
        axes[1].barh(shown["id"], shown["occurrences"], color=colors[2])
        for index, value in enumerate(shown["occurrences"]):
            axes[1].text(value + 0.03, index, str(value), va="center", fontsize=9)
        finish_axes(axes[1], title="Largest duplicate groups", x_label="Occurrences", y_label=None, show_grid=True)
    else:
        axes[1].axis("off")
        axes[1].text(0.5,0.58,"No duplicate IDs found",ha="center",va="center",fontsize=18,fontweight="bold",color=colors[0],transform=axes[1].transAxes)
        axes[1].text(0.5,0.43,"The output preserves all rows",ha="center",va="center",fontsize=11,color="#64748b",transform=axes[1].transAxes)
    fig.suptitle(params["title"] or "Duplicate identifier aggregation", fontsize=16, fontweight="bold")
    fig.text(0.5,0.01,f"Numeric: {params['numeric_method']} · Text: {params['text_method']} · Original file preserved",ha="center",color="#64748b")
    fig.tight_layout(rect=[0,0.04,1,0.95])
    images = save_figure(fig, output_dir, "deduplication_summary", int(params["dpi"]))

    logs += [
        log_entry("input", "输入表读取完成", f"载入 {frame.shape[0]} 行 × {frame.shape[1]} 列，ID 列为 {id_column}。"),
        log_entry("duplicates", "重复 ID 检查完成", f"发现 {duplicate_groups} 组重复 ID，共涉及 {duplicate_rows} 行。"),
        log_entry("aggregation", "聚合策略已执行", f"数值列使用 {params['numeric_method']}，文本列使用 {params['text_method']}。"),
        log_entry("completion", "运行成功完成", f"输出 {result.shape[0]} 条唯一 ID 记录和重复组明细。"),
    ]
    artifacts = images + [artifact(table_path,"table","唯一 ID 聚合表","text/csv"),artifact(detail_path,"table","重复 ID 组明细","text/csv"),artifact(report_path,"other","聚合报告","application/json"),artifact(effective_path,"parameters","有效参数","application/json")]
    return finish_result(
        output_dir=output_dir, skill_id=SKILL_ID, version=VERSION, title="重复 ID 聚合",
        input_summary={"name":source.name,"rows":int(frame.shape[0]),"columns":int(frame.shape[1]),"format":source.suffix.lower().lstrip(".")},
        parameters={key:value for key,value in params.items() if key!="input_path"}, warnings=warnings, artifacts=artifacts,
        views=[{"id":"preview","label":"预览","kind":"image","artifact":"deduplication_summary.png"},{"id":"data","label":"聚合结果","kind":"table","artifact":table_path.name,"table":dataframe_preview(result)},{"id":"duplicates","label":"重复组","kind":"table","artifact":detail_path.name,"table":dataframe_preview(duplicate_detail)}],
        summary=f"在 {frame.shape[0]} 行中发现 {duplicate_groups} 组重复 ID，按 {params['numeric_method']} / {params['text_method']} 规则生成 {result.shape[0]} 条唯一记录。",
        facts=[{"label":"ID 列","value":id_column},{"label":"重复组","value":str(duplicate_groups)},{"label":"输入行数","value":str(frame.shape[0])},{"label":"输出行数","value":str(result.shape[0])}],
        logs=logs, started_at=started_at, duration_ms=int((perf_counter()-started)*1000), extra={"aggregation":report},
    )


def main() -> int:
    parser=argparse.ArgumentParser();parser.add_argument("--params",type=Path,required=True);parser.add_argument("--output-dir",type=Path,required=True);args=parser.parse_args()
    try:
        result=run(args.params.resolve(strict=True),args.output_dir.resolve());print(json.dumps({"status":result["status"],"artifacts":len(result["artifacts"])},ensure_ascii=False));return 0
    except Exception as error:
        print(json.dumps({"status":"failed","error":str(error)},ensure_ascii=False),file=sys.stderr);return 1


if __name__ == "__main__": raise SystemExit(main())
