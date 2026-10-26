#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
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
import seaborn as sns

from bioclaw_skill_sdk import artifact, dataframe_preview, finish_result, log_entry, save_figure, setup_theme, write_json

SKILL_ID, VERSION = "bioclaw.transpose", "1.0.1"
DEFAULTS = {
    "current_orientation": "auto", "target_orientation": "features_by_samples",
    "index_column": "auto", "output_index_name": None, "header_row": "auto", "sheet_name": 0,
    "title": None, "palette": "bioclaw", "figure_width": 10, "figure_height": 7,
    "font_scale": 0.9, "dpi": 300,
}
FEATURE_ALIASES = {"gene", "geneid", "feature", "featureid", "otu", "asv", "protein", "metabolite", "基因", "特征"}
SAMPLE_ALIASES = {"sample", "sampleid", "samplename", "individual", "样本", "样本id", "样本名"}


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
    if frame.shape[0] < 2 or frame.shape[1] < 3:
        raise ValueError("The matrix must contain at least two rows and two numeric data columns")
    frame.columns = [str(col).strip() for col in frame.columns]
    return frame, header


def resolve_index(frame: pd.DataFrame, requested: str | int) -> str:
    if isinstance(requested, int):
        if requested >= len(frame.columns):
            raise ValueError("index_column is outside the available column range")
        return str(frame.columns[requested])
    if requested != "auto":
        target = norm(requested)
        match = next((str(col) for col in frame.columns if str(col) == requested or norm(col) == target), None)
        if not match:
            raise ValueError(f"Could not find index column '{requested}'")
        return match
    first = str(frame.columns[0])
    values = frame[first]
    if values.isna().any() or values.astype(str).str.strip().eq("").any():
        raise ValueError("The first column contains blank row identifiers; select a valid index column")
    return first


def label_pattern_score(labels: list[str], patterns: tuple[str, ...]) -> float:
    if not labels:
        return 0.0
    matched = sum(any(re.search(pattern, label, flags=re.IGNORECASE) for pattern in patterns) for label in labels[:50])
    return matched / min(50, len(labels))


def infer_orientation(index_name: str, row_labels: list[str], column_labels: list[str], requested: str) -> tuple[str, float, list[str]]:
    if requested != "auto":
        return requested, 1.0, ["Used the orientation explicitly selected by the user"]
    normalized = norm(index_name)
    if normalized in SAMPLE_ALIASES:
        return "samples_by_features", 0.95, [f"Index header '{index_name}' is a sample alias"]
    if normalized in FEATURE_ALIASES:
        return "features_by_samples", 0.95, [f"Index header '{index_name}' is a feature alias"]
    sample_patterns = (r"^(sample|control|treat|ck|wt|rep|s)[-_]?\d+", r"^(control|treatment)")
    feature_patterns = (r"^(gene|zm|at|os|glyma|otu|asv|protein)[-_]?[a-z0-9]+", r"^[a-z]{2,}\d{4,}")
    row_sample = label_pattern_score(row_labels, sample_patterns)
    row_feature = label_pattern_score(row_labels, feature_patterns)
    col_sample = label_pattern_score(column_labels, sample_patterns)
    col_feature = label_pattern_score(column_labels, feature_patterns)
    sample_by_feature = (row_sample + col_feature) / 2
    feature_by_sample = (row_feature + col_sample) / 2
    if sample_by_feature > feature_by_sample and sample_by_feature >= 0.35:
        return "samples_by_features", round(min(0.9, 0.5 + sample_by_feature / 2), 3), ["Row labels resemble sample names and column labels resemble feature identifiers"]
    if feature_by_sample >= 0.35:
        return "features_by_samples", round(min(0.9, 0.5 + feature_by_sample / 2), 3), ["Row labels resemble feature identifiers and column labels resemble sample names"]
    if len(row_labels) > len(column_labels) * 2:
        return "features_by_samples", 0.58, ["The matrix has substantially more rows than columns, which is common for feature-by-sample data"]
    return "samples_by_features", 0.45, ["No strong label evidence was found; used the compact-matrix shape as a weak heuristic"]


def heatmap_sample(ax: plt.Axes, matrix: pd.DataFrame, title: str, cmap: str) -> None:
    sampled = matrix.iloc[: min(24, len(matrix)), : min(18, matrix.shape[1])]
    sns.heatmap(sampled, cmap=cmap, center=float(np.nanmedian(sampled.to_numpy())), ax=ax, cbar_kws={"shrink": 0.65})
    ax.set_title(title, fontsize=12, fontweight="semibold", pad=10)
    ax.set_xlabel(f"{matrix.shape[1]} columns")
    ax.set_ylabel(f"{matrix.shape[0]} rows")
    ax.tick_params(axis="x", labelrotation=45, labelsize=7)
    ax.tick_params(axis="y", labelsize=7)


def run(params_path: Path, output_dir: Path) -> dict[str, Any]:
    started_at, started = datetime.now(timezone.utc).isoformat(), perf_counter()
    params = DEFAULTS | json.loads(params_path.read_text(encoding="utf-8-sig"))
    output_dir.mkdir(parents=True, exist_ok=True)
    source = Path(params["input_path"]).resolve(strict=True)
    warnings: list[str] = []
    logs = [log_entry("initialization", "运行已开始", f"已载入矩阵方向识别 Skill v{VERSION}。")]
    frame, header_row = read_table(source, params["sheet_name"], params["header_row"])
    index_column = resolve_index(frame, params["index_column"])
    row_labels = frame[index_column].astype(str).str.strip()
    if row_labels.duplicated().any():
        repeated = row_labels[row_labels.duplicated(keep=False)].drop_duplicates().head(5).tolist()
        raise ValueError("Row identifiers must be unique before transposition; duplicated values include: " + ", ".join(repeated))
    data = frame.drop(columns=[index_column])
    numeric = data.apply(pd.to_numeric, errors="coerce")
    invalid = numeric.isna() & data.notna() & data.astype(str).apply(lambda col: col.str.strip().ne(""))
    if invalid.any().any():
        columns = invalid.any()[invalid.any()].index.astype(str).tolist()
        raise ValueError("Matrix data columns contain non-numeric values: " + ", ".join(columns[:8]))
    if numeric.isna().any().any():
        raise ValueError("Matrix data contains missing values; handle them explicitly before transposition")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Matrix data contains infinite values")
    numeric.index = row_labels
    numeric.index.name = index_column
    numeric.columns = data.columns.astype(str)

    current, confidence, evidence = infer_orientation(index_column, numeric.index.tolist(), numeric.columns.tolist(), params["current_orientation"])
    target = params["target_orientation"]
    transposed = current != target
    result = numeric.transpose() if transposed else numeric.copy()
    if params["output_index_name"]:
        result.index.name = params["output_index_name"]
    elif transposed:
        result.index.name = "Feature" if target == "features_by_samples" else "Sample"
    if confidence < 0.6:
        warnings.append("Orientation confidence is low; verify row and column roles before downstream analysis")
    if not transposed:
        warnings.append("The matrix already matched the requested target orientation; values were preserved without transposition")

    table_path = output_dir / "oriented_matrix.csv"
    result.to_csv(table_path, index=True)
    orientation = {
        "sourceRows": int(numeric.shape[0]), "sourceColumns": int(numeric.shape[1]),
        "currentOrientation": current, "targetOrientation": target, "transposed": transposed,
        "confidence": confidence, "evidence": evidence, "indexColumn": index_column,
        "outputRows": int(result.shape[0]), "outputColumns": int(result.shape[1]), "headerRow": header_row,
    }
    orientation_path = output_dir / "orientation.json"
    write_json(orientation_path, orientation)
    effective_path = output_dir / "params.json"
    write_json(effective_path, {key: value for key, value in params.items() if key != "input_path"})

    setup_theme(params["font_scale"])
    cmap = {"bioclaw": "vlag", "viridis": "viridis", "mako": "mako", "rocket": "rocket"}[params["palette"]]
    fig, axes = plt.subplots(1, 2, figsize=(float(params["figure_width"]), float(params["figure_height"])))
    heatmap_sample(axes[0], numeric, f"Input · {current.replace('_', ' ')}", cmap)
    heatmap_sample(axes[1], result, f"Output · {target.replace('_', ' ')}", cmap)
    fig.suptitle(params["title"] or ("Matrix transposed" if transposed else "Matrix orientation verified"), fontsize=16, fontweight="bold")
    fig.text(0.5, 0.01, f"Decision confidence {confidence:.0%} · Original file preserved", ha="center", color="#64748b")
    fig.tight_layout(rect=[0, 0.04, 1, 0.95])
    images = save_figure(fig, output_dir, "orientation_preview", int(params["dpi"]))

    logs += [
        log_entry("input", "矩阵读取完成", f"载入 {numeric.shape[0]} 行 × {numeric.shape[1]} 列有限数值。"),
        log_entry("orientation", "当前方向已识别", f"判断为 {current}，置信度 {confidence:.2f}；依据：{'；'.join(evidence)}。"),
        log_entry("transform", "目标方向已生成", f"目标为 {target}；{'已执行转置' if transposed else '无需转置'}。"),
        log_entry("completion", "运行成功完成", "方向记录、输出矩阵和预览图均已保存。"),
    ]
    artifacts = images + [artifact(table_path,"table","目标方向矩阵","text/csv"),artifact(orientation_path,"other","方向判断记录","application/json"),artifact(effective_path,"parameters","有效参数","application/json")]
    preview = result.reset_index().iloc[:30, : min(12, result.shape[1] + 1)]
    return finish_result(
        output_dir=output_dir, skill_id=SKILL_ID, version=VERSION, title="矩阵转置与方向识别",
        input_summary={"name":source.name,"rows":int(numeric.shape[0]),"columns":int(numeric.shape[1]),"format":source.suffix.lower().lstrip(".")},
        parameters={key:value for key,value in params.items() if key!="input_path"}, warnings=warnings, artifacts=artifacts,
        views=[{"id":"preview","label":"预览","kind":"image","artifact":"orientation_preview.png"},{"id":"data","label":"数据","kind":"table","artifact":table_path.name,"table":dataframe_preview(preview)}],
        summary=f"输入方向判断为 {current}（置信度 {confidence:.0%}），{'已转置' if transposed else '已保持'}为 {target}，输出 {result.shape[0]}×{result.shape[1]}。",
        facts=[{"label":"当前方向","value":current},{"label":"目标方向","value":target},{"label":"执行转置","value":"是" if transposed else "否"},{"label":"判断置信度","value":f"{confidence:.0%}"}],
        logs=logs, started_at=started_at, duration_ms=int((perf_counter()-started)*1000), extra={"orientation":orientation},
    )


def main() -> int:
    parser=argparse.ArgumentParser();parser.add_argument("--params",type=Path,required=True);parser.add_argument("--output-dir",type=Path,required=True);args=parser.parse_args()
    try:
        result=run(args.params.resolve(strict=True),args.output_dir.resolve());print(json.dumps({"status":result["status"],"artifacts":len(result["artifacts"])},ensure_ascii=False));return 0
    except Exception as error:
        print(json.dumps({"status":"failed","error":str(error)},ensure_ascii=False),file=sys.stderr);return 1


if __name__ == "__main__": raise SystemExit(main())
