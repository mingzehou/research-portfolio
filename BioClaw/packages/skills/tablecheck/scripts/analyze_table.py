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

from bioclaw_skill_sdk import (
    artifact,
    dataframe_preview,
    finish_axes,
    finish_result,
    log_entry,
    resolve_palette,
    save_figure,
    setup_theme,
    write_json,
)

SKILL_ID = "bioclaw.tablecheck"
VERSION = "1.0.1"
DEFAULTS = {
    "header_row": "auto",
    "sheet_name": 0,
    "id_column": "auto",
    "orientation": "auto",
    "missing_warning_pct": 20,
    "max_preview_rows": 30,
    "title": None,
    "figure_width": 11,
    "figure_height": 7.5,
    "font_scale": 0.9,
    "dpi": 300,
}

ID_ALIASES = {
    "id", "gene", "geneid", "symbol", "feature", "featureid", "otu", "asv",
    "protein", "metabolite", "sample", "sampleid", "样本", "基因", "特征",
}
FEATURE_ALIASES = {"gene", "geneid", "feature", "featureid", "otu", "asv", "protein", "metabolite", "基因", "特征"}
SAMPLE_ALIASES = {"sample", "sampleid", "samplename", "样本", "样本id", "样本名"}
VALUE_ALIASES = {"value", "abundance", "expression", "count", "counts", "intensity", "tpm", "fpkm", "丰度", "表达量", "数值"}


def normalized(value: Any) -> str:
    return "".join(ch for ch in str(value).strip().lower() if ch not in " _-.")


def excel_engine(name: str) -> str | None:
    if name.endswith((".xlsx", ".xlsm")):
        return "openpyxl"
    if name.endswith(".xls"):
        return "xlrd"
    if name.endswith(".ods"):
        return "odf"
    return None


def read_raw(path: Path, sheet_name: str | int, header: int | None, rows: int | None = None) -> pd.DataFrame:
    name = path.name.lower()
    engine = excel_engine(name)
    if engine:
        return pd.read_excel(path, engine=engine, sheet_name=sheet_name, header=header, nrows=rows)
    options: dict[str, Any] = {"header": header, "nrows": rows}
    if name.endswith((".csv", ".csv.gz")):
        return pd.read_csv(path, **options)
    if name.endswith((".tsv", ".tab", ".tsv.gz", ".tab.gz")):
        return pd.read_csv(path, sep="\t", **options)
    if name.endswith((".txt", ".txt.gz")):
        return pd.read_csv(path, sep=None, engine="python", **options)
    raise ValueError("Unsupported table format; choose CSV, TSV, TXT, XLSX, XLSM, XLS, or ODS")


def header_score(preview: pd.DataFrame, row_index: int) -> float:
    candidate = preview.iloc[row_index]
    non_empty = candidate[candidate.notna() & candidate.astype(str).str.strip().ne("")]
    if len(non_empty) < 2 or row_index + 1 >= len(preview):
        return -1
    below = preview.iloc[row_index + 1 : row_index + 9, list(non_empty.index)]
    numeric_density = below.apply(lambda col: pd.to_numeric(col, errors="coerce").notna().mean()).mean()
    textual_header = pd.to_numeric(non_empty, errors="coerce").isna().mean()
    uniqueness = non_empty.astype(str).nunique() / len(non_empty)
    known_names = ID_ALIASES | FEATURE_ALIASES | SAMPLE_ALIASES | VALUE_ALIASES | {
        "group", "condition", "treatment", "batch", "replicate", "pvalue", "padj",
        "log2fc", "annotation", "分组", "处理", "批次", "注释",
    }
    semantic_ratio = sum(normalized(value) in known_names for value in non_empty) / len(non_empty)
    # A real header is usually textual and is supported by several data rows below it.
    # Late data rows can otherwise look deceptively header-like when only one row remains.
    evidence = min(1.0, len(below) / 3)
    late_row_penalty = min(row_index, 9) * 0.012
    return float(
        numeric_density * 0.35 * evidence
        + textual_header * 0.35
        + uniqueness * 0.1
        + semantic_ratio * 0.25
        - late_row_penalty
    )


def detect_header(path: Path, sheet_name: str | int) -> tuple[int, float]:
    preview = read_raw(path, sheet_name, header=None, rows=24)
    scores = [(idx, header_score(preview, idx)) for idx in range(min(10, max(1, len(preview) - 1)))]
    row, score = max(scores, key=lambda item: item[1])
    return row, round(max(0.0, min(1.0, score)), 3)


def resolve_id_column(frame: pd.DataFrame, requested: str | None) -> str | None:
    if requested and requested != "auto":
        exact = next((str(col) for col in frame.columns if str(col) == requested), None)
        if exact:
            return exact
        target = normalized(requested)
        return next((str(col) for col in frame.columns if normalized(col) == target), None)
    alias = next((str(col) for col in frame.columns if normalized(col) in ID_ALIASES), None)
    if alias:
        return alias
    first = str(frame.columns[0])
    series = frame.iloc[:, 0]
    if series.astype(str).nunique(dropna=True) >= max(1, int(series.notna().sum() * 0.8)) and pd.to_numeric(series, errors="coerce").notna().mean() < 0.5:
        return first
    return None


def infer_orientation(frame: pd.DataFrame, id_column: str | None, requested: str) -> tuple[str, float, list[str]]:
    if requested != "auto":
        return requested, 1.0, ["Used the orientation explicitly selected by the user"]
    names = {normalized(col) for col in frame.columns}
    evidence: list[str] = []
    if {"feature", "sample", "value"}.issubset(names) or (names & FEATURE_ALIASES and names & SAMPLE_ALIASES and names & VALUE_ALIASES):
        return "records_by_columns", 0.95, ["Detected feature, sample, and value roles in a tidy/long table"]
    if id_column and normalized(id_column) in SAMPLE_ALIASES:
        return "samples_by_features", 0.9, [f"The identifier header '{id_column}' denotes samples"]
    if id_column and normalized(id_column) in FEATURE_ALIASES:
        return "features_by_samples", 0.9, [f"The identifier header '{id_column}' denotes biological features"]
    numeric_columns = sum(pd.to_numeric(frame[col], errors="coerce").notna().mean() >= 0.8 for col in frame.columns)
    if id_column and numeric_columns >= 2:
        evidence.append("A mostly unique text identifier is followed by multiple numeric columns")
        return "features_by_samples", 0.68, evidence
    return "records_by_columns", 0.45, ["No strong matrix-role headers were found; treated rows as records"]


def column_profile(frame: pd.DataFrame, id_column: str | None) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for column in frame.columns:
        series = frame[column]
        non_empty = series[series.notna() & series.astype(str).str.strip().ne("")]
        numeric = pd.to_numeric(non_empty, errors="coerce")
        numeric_ratio = float(numeric.notna().mean()) if len(non_empty) else 0.0
        role = "identifier" if str(column) == id_column else ("numeric" if numeric_ratio >= 0.95 else "mixed" if numeric_ratio > 0 else "categorical")
        rows.append({
            "column": str(column),
            "role": role,
            "pandas_type": str(series.dtype),
            "non_missing": int(series.notna().sum()),
            "missing": int(series.isna().sum()),
            "missing_pct": round(float(series.isna().mean() * 100), 3),
            "unique": int(series.nunique(dropna=True)),
            "numeric_pct": round(numeric_ratio * 100, 3),
            "examples": " | ".join(non_empty.astype(str).drop_duplicates().head(3).tolist()),
        })
    return pd.DataFrame(rows)


def run(params_path: Path, output_dir: Path) -> dict[str, Any]:
    started_at = datetime.now(timezone.utc).isoformat()
    started = perf_counter()
    params = DEFAULTS | json.loads(params_path.read_text(encoding="utf-8-sig"))
    output_dir.mkdir(parents=True, exist_ok=True)
    source = Path(params["input_path"]).resolve(strict=True)
    warnings: list[str] = []
    logs = [log_entry("initialization", "运行已开始", f"已载入表格诊断 Skill v{VERSION}。")]

    if params["header_row"] == "auto":
        header_row, header_confidence = detect_header(source, params["sheet_name"])
    else:
        header_row, header_confidence = int(params["header_row"]), 1.0
    frame = read_raw(source, params["sheet_name"], header=header_row)
    if frame.empty or frame.shape[1] < 2:
        raise ValueError("The table must contain at least one data row and two columns")
    frame.columns = [str(col).strip() for col in frame.columns]
    id_column = resolve_id_column(frame, params["id_column"])
    orientation, orientation_confidence, evidence = infer_orientation(frame, id_column, params["orientation"])
    profile = column_profile(frame, id_column)

    duplicate_rows = 0
    duplicate_groups = 0
    duplicate_table = pd.DataFrame(columns=["id", "occurrences"])
    if id_column:
        values = frame[id_column].astype(str).str.strip()
        counts = values.value_counts(dropna=False)
        repeated = counts[counts > 1]
        duplicate_groups = int(len(repeated))
        duplicate_rows = int(repeated.sum())
        duplicate_table = repeated.rename_axis("id").reset_index(name="occurrences")

    mixed_columns = profile.loc[profile["role"] == "mixed", "column"].tolist()
    high_missing = profile.loc[profile["missing_pct"] >= float(params["missing_warning_pct"]), "column"].tolist()
    infinite_cells = 0
    for column in frame.columns:
        numeric = pd.to_numeric(frame[column], errors="coerce")
        infinite_cells += int(np.isinf(numeric.to_numpy(dtype=float, na_value=np.nan)).sum())

    recommendations: list[dict[str, str]] = []
    if header_row > 0:
        recommendations.append({"severity": "info", "issue": "前导说明行", "recommendation": f"运行时跳过表头前 {header_row} 行，并核对识别出的列名。"})
    if duplicate_groups:
        recommendations.append({"severity": "warning", "issue": "重复 ID", "recommendation": "使用重复 ID 聚合 Skill，并明确选择均值、中位数、求和或保留首条。"})
        warnings.append(f"Detected {duplicate_groups} duplicated identifier groups in '{id_column}'")
    if mixed_columns:
        recommendations.append({"severity": "warning", "issue": "数值与文本混合", "recommendation": "检查这些列中的单位、缺失标记或误填文本：" + ", ".join(mixed_columns[:8])})
        warnings.append("Mixed numeric/text columns: " + ", ".join(mixed_columns[:8]))
    if high_missing:
        recommendations.append({"severity": "warning", "issue": "高缺失率", "recommendation": "先确认缺失机制，再决定删除或填补：" + ", ".join(high_missing[:8])})
        warnings.append("High-missing columns: " + ", ".join(high_missing[:8]))
    if infinite_cells:
        recommendations.append({"severity": "error", "issue": "无穷值", "recommendation": "在下游统计前将无穷值追溯到计算来源并显式处理。"})
        warnings.append(f"Detected {infinite_cells} infinite numeric cells")
    if orientation_confidence < 0.6:
        recommendations.append({"severity": "info", "issue": "方向判断置信度较低", "recommendation": "在运行矩阵分析前确认行代表特征、样本还是普通记录。"})
    if not recommendations:
        recommendations.append({"severity": "ok", "issue": "未发现阻断问题", "recommendation": "表格结构适合继续分析；仍应核对实验设计和变量含义。"})

    profile_path = output_dir / "column_profile.csv"
    profile.to_csv(profile_path, index=False)
    duplicate_path = output_dir / "duplicate_ids.csv"
    duplicate_table.to_csv(duplicate_path, index=False)
    recommendation_table = pd.DataFrame(recommendations)
    recommendation_path = output_dir / "recommendations.csv"
    recommendation_table.to_csv(recommendation_path, index=False)
    report = {
        "rows": int(frame.shape[0]), "columns": int(frame.shape[1]), "headerRow": header_row,
        "headerConfidence": header_confidence, "idColumn": id_column, "orientation": orientation,
        "orientationConfidence": orientation_confidence, "orientationEvidence": evidence,
        "missingCells": int(frame.isna().sum().sum()), "duplicateIdGroups": duplicate_groups,
        "duplicateRows": duplicate_rows, "mixedColumns": mixed_columns, "highMissingColumns": high_missing,
        "infiniteCells": infinite_cells,
    }
    report_path = output_dir / "diagnostic_report.json"
    write_json(report_path, report)
    effective_path = output_dir / "params.json"
    write_json(effective_path, {key: value for key, value in params.items() if key != "input_path"})

    setup_theme(params["font_scale"])
    colors = resolve_palette("bioclaw", 5)
    fig, axes = plt.subplots(2, 2, figsize=(float(params["figure_width"]), float(params["figure_height"])))
    axes[0, 0].axis("off")
    axes[0, 0].text(0.04, 0.92, "TABLE OVERVIEW", fontsize=11, color="#64748b", fontweight="bold", va="top")
    axes[0, 0].text(0.04, 0.7, f"{frame.shape[0]:,}", fontsize=31, color=colors[0], fontweight="bold")
    axes[0, 0].text(0.28, 0.72, "rows", fontsize=12, color="#475569")
    axes[0, 0].text(0.04, 0.43, f"{frame.shape[1]:,}", fontsize=31, color=colors[1], fontweight="bold")
    axes[0, 0].text(0.28, 0.45, "columns", fontsize=12, color="#475569")
    axes[0, 0].text(0.04, 0.18, f"Orientation: {orientation}\nID column: {id_column or 'not detected'}", fontsize=10.5, color="#334155", va="top")

    shown = profile.sort_values("missing_pct", ascending=True).tail(12)
    axes[0, 1].barh(shown["column"], shown["missing_pct"], color=colors[2])
    finish_axes(axes[0, 1], title="Missing values by column", x_label="Missing (%)", y_label=None, show_grid=True)
    axes[0, 1].set_xlim(0, max(100, float(shown["missing_pct"].max()) * 1.1))

    numeric_shown = profile.sort_values("numeric_pct", ascending=True).tail(12)
    axes[1, 0].barh(numeric_shown["column"], numeric_shown["numeric_pct"], color=colors[0])
    finish_axes(axes[1, 0], title="Numeric content by column", x_label="Numeric cells (%)", y_label=None, show_grid=True)
    axes[1, 0].set_xlim(0, 100)

    labels = ["Missing\ncells", "Duplicate\nID groups", "Mixed\ncolumns", "Infinite\ncells"]
    values = [int(frame.isna().sum().sum()), duplicate_groups, len(mixed_columns), infinite_cells]
    axes[1, 1].bar(labels, values, color=[colors[3], colors[1], colors[4], "#dc2626"])
    for index, value in enumerate(values):
        axes[1, 1].text(index, value + max(values + [1]) * 0.03, str(value), ha="center", fontweight="bold")
    finish_axes(axes[1, 1], title="Detected issue counts", x_label=None, y_label="Count", show_grid=True)
    fig.suptitle(params["title"] or "Scientific table diagnostic", fontsize=16, fontweight="bold")
    fig.tight_layout()
    images = save_figure(fig, output_dir, "table_diagnostic", int(params["dpi"]))

    logs += [
        log_entry("input", "表格读取完成", f"识别表头行为 {header_row}，载入 {frame.shape[0]} 行 × {frame.shape[1]} 列。"),
        log_entry("profiling", "列结构检查完成", f"推断 ID 列为 {id_column or '无'}，方向为 {orientation}。"),
        log_entry("quality", "质量问题汇总完成", f"发现 {duplicate_groups} 组重复 ID、{len(mixed_columns)} 个混合类型列和 {len(high_missing)} 个高缺失列。"),
        log_entry("completion", "运行成功完成", "诊断图、列画像、重复 ID 表和建议均已保存。"),
    ]
    artifacts = images + [
        artifact(profile_path, "table", "列结构画像", "text/csv"),
        artifact(duplicate_path, "table", "重复 ID 明细", "text/csv"),
        artifact(recommendation_path, "table", "修复建议", "text/csv"),
        artifact(report_path, "other", "结构化诊断报告", "application/json"),
        artifact(effective_path, "parameters", "有效参数", "application/json"),
    ]
    blocking = len(mixed_columns) + infinite_cells
    summary = f"检查了 {frame.shape[0]} 行 × {frame.shape[1]} 列；发现 {duplicate_groups} 组重复 ID、{int(frame.isna().sum().sum())} 个缺失单元格和 {blocking} 类可能阻断数值分析的问题。"
    return finish_result(
        output_dir=output_dir, skill_id=SKILL_ID, version=VERSION, title="表格与矩阵诊断",
        input_summary={"name": source.name, "format": source.suffix.lower().lstrip("."), "rows": int(frame.shape[0]), "columns": int(frame.shape[1])},
        parameters={key: value for key, value in params.items() if key != "input_path"}, warnings=warnings,
        artifacts=artifacts,
        views=[
            {"id": "preview", "label": "预览", "kind": "image", "artifact": "table_diagnostic.png"},
            {"id": "data", "label": "列画像", "kind": "table", "artifact": profile_path.name, "table": dataframe_preview(profile)},
            {"id": "recommendations", "label": "建议", "kind": "table", "artifact": recommendation_path.name, "table": dataframe_preview(recommendation_table)},
        ],
        summary=summary,
        facts=[
            {"label": "数据规模", "value": f"{frame.shape[0]} × {frame.shape[1]}"},
            {"label": "推断方向", "value": orientation},
            {"label": "重复 ID 组", "value": str(duplicate_groups)},
            {"label": "缺失单元格", "value": str(int(frame.isna().sum().sum()))},
        ],
        logs=logs, started_at=started_at, duration_ms=int((perf_counter() - started) * 1000),
        extra={"inputProfile": report},
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = run(args.params.resolve(strict=True), args.output_dir.resolve())
        print(json.dumps({"status": result["status"], "artifacts": len(result["artifacts"])}, ensure_ascii=False))
        return 0
    except Exception as error:
        print(json.dumps({"status": "failed", "error": str(error)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
