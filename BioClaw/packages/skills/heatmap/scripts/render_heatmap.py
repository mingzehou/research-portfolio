#!/usr/bin/env python3
"""Deterministic BioClaw clustered heatmap renderer."""

from __future__ import annotations

import argparse
import json
import math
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
from matplotlib.colors import LinearSegmentedColormap

try:
    from bioclaw_skill_sdk import load_numeric_matrix
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "sdk" / "python"))
    from bioclaw_skill_sdk import load_numeric_matrix


PALETTES = {
    "blue-white-red": LinearSegmentedColormap.from_list("bioclaw_bwr", ["#0753c7", "#ffffff", "#ff301f"]),
    "blue-white-orange": LinearSegmentedColormap.from_list("bioclaw_bwo", ["#0753c7", "#ffffff", "#f07822"]),
    "viridis": "viridis",
    "magma": "magma",
}

SKILL_ID = "bioclaw.heatmap"
SKILL_VERSION = "1.2.0"

DEFAULTS: dict[str, Any] = {
    "layout": "auto",
    "header_row": "auto",
    "index_column": "auto",
    "feature_column": None,
    "sample_column": None,
    "value_column": None,
    "sheet_name": 0,
    "scaling": "row-zscore",
    "cluster_rows": True,
    "cluster_columns": True,
    "metric": "euclidean",
    "method": "ward",
    "palette": "blue-white-red",
    "center": 0,
    "figure_width": 12,
    "figure_height": 9,
    "row_label_size": 8,
    "column_label_size": 10,
    "title": None,
    "font_scale": 1.0,
    "dpi": 300,
    "show_row_labels": True,
    "show_column_labels": True,
    "max_plot_rows": 500,
    "output_stem": "heatmap",
}

def scale_matrix(frame: pd.DataFrame, scaling: str, warnings: list[str]) -> pd.DataFrame:
    if scaling == "none":
        return frame.copy()
    axis = 1 if scaling == "row-zscore" else 0
    mean = frame.mean(axis=axis)
    std = frame.std(axis=axis, ddof=0)
    constant = std == 0
    if constant.any():
        labels = list(std.index[constant].astype(str))
        warnings.append(f"Removed {len(labels)} constant {'rows' if axis == 1 else 'columns'} before z-score scaling")
        frame = frame.drop(index=labels) if axis == 1 else frame.drop(columns=labels)
        mean = frame.mean(axis=axis)
        std = frame.std(axis=axis, ddof=0)
    if axis == 1:
        return frame.sub(mean, axis=0).div(std, axis=0)
    return frame.sub(mean, axis=1).div(std, axis=1)


def validate_clustering(params: dict[str, Any]) -> None:
    if params["method"] == "ward" and params["metric"] != "euclidean":
        raise ValueError("Ward linkage requires the euclidean distance metric")


def artifact(path: Path, kind: str, label: str, media_type: str) -> dict[str, Any]:
    return {
        "kind": kind,
        "path": path.name,
        "bytes": path.stat().st_size,
        "label": label,
        "mediaType": media_type,
    }


def log_entry(stage: str, title: str, detail: str, level: str = "info") -> dict[str, str]:
    return {
        "time": datetime.now(timezone.utc).isoformat(),
        "level": level,
        "stage": stage,
        "title": title,
        "detail": detail,
    }


def table_preview(frame: pd.DataFrame, max_rows: int = 60, max_columns: int = 18) -> dict[str, Any]:
    visible = frame.iloc[:max_rows, :max_columns]
    rows: list[list[Any]] = []
    for index, values in visible.iterrows():
        row: list[Any] = [str(index)]
        for value in values:
            numeric = float(value)
            row.append(round(numeric, 6) if math.isfinite(numeric) else None)
        rows.append(row)
    return {
        "columns": ["特征"] + [str(value) for value in visible.columns],
        "rows": rows,
        "totalRows": int(frame.shape[0]),
        "totalColumns": int(frame.shape[1]) + 1,
        "truncated": frame.shape[0] > max_rows or frame.shape[1] > max_columns,
    }


def input_guide() -> dict[str, Any]:
    skill_root = Path(__file__).resolve().parents[1]
    manifest = json.loads((skill_root / "manifest.json").read_text(encoding="utf-8"))
    contract = manifest.get("inputContract", {})
    guide = contract.get("guide", {})
    examples = []
    for example in contract.get("examples", []):
        example_path = (skill_root / example["path"]).resolve(strict=True)
        frame = pd.read_csv(example_path).head(5)
        examples.append({
            "id": example.get("id"),
            "label": example.get("label", example_path.name),
            "layout": example.get("layout", "unknown"),
            "filename": example_path.name,
            "columns": [str(column) for column in frame.columns],
            "rows": frame.astype(object).where(pd.notna(frame), None).values.tolist(),
        })
    return {
        "title": guide.get("title", "输入格式参考"),
        "description": guide.get("description", "可参照 Skill 自带示例整理输入数据。"),
        "supportedFormats": manifest.get("inputFormats", []),
        "examples": examples,
        "tips": guide.get("tips", []),
    }


def run(params_path: Path, output_dir: Path) -> dict[str, Any]:
    started_at = datetime.now(timezone.utc).isoformat()
    started = perf_counter()
    params = DEFAULTS | json.loads(params_path.read_text(encoding="utf-8-sig"))
    input_path = Path(params["input_path"]).expanduser().resolve(strict=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []
    logs = [log_entry("initialization", "运行已开始", f"已载入表达矩阵热图 Skill v{SKILL_VERSION}，并创建独立结果目录。")]
    validate_clustering(params)
    original, input_profile = load_numeric_matrix(input_path, params, warnings)
    logs.append(log_entry(
        "input",
        "输入矩阵读取完成",
        f"已读取 {input_path.name}：{len(original)} 个特征，{original.shape[1]} 个样本。",
    ))
    logs.append(log_entry(
        "validation",
        "数据校验通过",
        "特征名唯一；数值区域未发现缺失值、非数值单元格或无限值。",
    ))
    if input_profile["adaptations"]:
        logs.append(log_entry(
            "input-layout",
            "输入结构已适配",
            "；".join(input_profile["adaptations"]),
            "warning" if input_profile["ignoredColumns"] else "info",
        ))
    scaled = scale_matrix(original, params["scaling"], warnings)
    scaling_label = {
        "row-zscore": "按行 Z-score 标准化",
        "column-zscore": "按列 Z-score 标准化",
        "none": "未进行数值标准化",
    }[params["scaling"]]
    logs.append(log_entry("preprocessing", "预处理完成", f"{scaling_label}；进入聚类的矩阵规模为 {len(scaled)} 行 × {scaled.shape[1]} 列。"))

    plot_frame = scaled
    selection: dict[str, Any] | None = None
    limit = int(params["max_plot_rows"])
    if len(plot_frame) > limit:
        variance = plot_frame.var(axis=1).sort_values(ascending=False)
        selected = variance.head(limit).index
        plot_frame = plot_frame.loc[selected]
        selection = {"rule": "highest-row-variance", "selected": limit, "total": len(scaled)}
        warnings.append(f"Plot limited to the {limit} rows with highest variance; table artifact keeps all rows")
        logs.append(log_entry(
            "selection",
            "绘图行数已限制",
            f"矩阵超过绘图上限，按行方差选择前 {limit} 行绘图；完整排序矩阵仍会导出。",
            "warning",
        ))

    logs.append(log_entry(
        "clustering",
        "层次聚类参数已确定",
        f"行聚类={bool(params['cluster_rows'])}，列聚类={bool(params['cluster_columns'])}，距离={params['metric']}，连接方法={params['method']}。",
    ))

    if warnings:
        logs.append(log_entry(
            "warnings",
            "运行警告汇总",
            "；".join(warnings),
            "warning",
        ))

    sns.set_theme(style="white", font_scale=float(params["font_scale"]))
    grid = sns.clustermap(
        plot_frame,
        row_cluster=bool(params["cluster_rows"]),
        col_cluster=bool(params["cluster_columns"]),
        metric=params["metric"],
        method=params["method"],
        cmap=PALETTES[params["palette"]],
        center=params["center"],
        figsize=(float(params["figure_width"]), float(params["figure_height"])),
        linewidths=0,
        xticklabels=bool(params["show_column_labels"]),
        yticklabels=bool(params["show_row_labels"]),
        dendrogram_ratio=(0.13, 0.13),
        cbar_pos=(0.96, 0.22, 0.025, 0.25),
    )
    grid.ax_heatmap.tick_params(axis="x", labelsize=float(params["column_label_size"]), rotation=0)
    grid.ax_heatmap.tick_params(axis="y", labelsize=float(params["row_label_size"]), rotation=0)
    grid.ax_heatmap.set_xlabel("")
    grid.ax_heatmap.set_ylabel("")
    if params["title"]:
        grid.fig.suptitle(str(params["title"]), x=0.02, y=1.01, ha="left", fontsize=14, fontweight="bold")

    stem = params["output_stem"]
    image_paths = [output_dir / f"{stem}.{extension}" for extension in ("png", "svg", "pdf")]
    for image_path in image_paths:
        grid.fig.savefig(image_path, dpi=int(params["dpi"]) if image_path.suffix == ".png" else None, bbox_inches="tight")
    plt.close(grid.fig)

    row_order = grid.dendrogram_row.reordered_ind if params["cluster_rows"] else list(range(len(plot_frame)))
    col_order = grid.dendrogram_col.reordered_ind if params["cluster_columns"] else list(range(plot_frame.shape[1]))
    plotted_order = plot_frame.iloc[row_order, col_order]
    remaining = scaled.drop(index=plotted_order.index, errors="ignore")
    complete_order = pd.concat([plotted_order, remaining.reindex(columns=plotted_order.columns)], axis=0)
    matrix_path = output_dir / "clustered_matrix.csv"
    complete_order.to_csv(matrix_path)

    effective_params_path = output_dir / "params.json"
    effective_params_path.write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")
    logs.append(log_entry(
        "rendering",
        "图形与排序矩阵已生成",
        "已生成 PNG、SVG、PDF 热图和 clustered_matrix.csv；有效参数写入 params.json。",
    ))

    completed_at = datetime.now(timezone.utc).isoformat()
    duration_seconds = round(perf_counter() - started, 3)
    logs.append(log_entry(
        "completion",
        "运行成功完成",
        f"本次运行耗时 {duration_seconds} 秒，共产生可预览图片、排序矩阵、参数、日志与来源记录。",
    ))
    log_path = output_dir / "run.log.json"
    log_path.write_text(json.dumps({"schemaVersion": "1.0", "entries": logs}, ensure_ascii=False, indent=2), encoding="utf-8")

    provenance_path = output_dir / "provenance.json"
    provenance_path.write_text(json.dumps({
        "schemaVersion": "1.0",
        "skill": {"id": SKILL_ID, "version": SKILL_VERSION},
        "input": {"name": input_path.name, "rows": len(original), "columns": original.shape[1]},
        "parameters": {key: value for key, value in params.items() if key != "input_path"},
        "execution": {"startedAt": started_at, "finishedAt": completed_at, "durationMs": int(duration_seconds * 1000)},
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    result_path = output_dir / "result.json"
    image_labels = {".png": "PNG 图片", ".svg": "SVG 矢量图", ".pdf": "PDF 图形"}
    image_types = {".png": "image/png", ".svg": "image/svg+xml", ".pdf": "application/pdf"}
    artifacts = [artifact(path, "image", image_labels[path.suffix], image_types[path.suffix]) for path in image_paths] + [
        artifact(matrix_path, "table", "聚类排序矩阵", "text/csv"),
        artifact(effective_params_path, "parameters", "有效运行参数", "application/json"),
        artifact(log_path, "log", "结构化运行日志", "application/json"),
        artifact(provenance_path, "provenance", "结果与来源记录", "application/json"),
    ]
    preview = table_preview(complete_order)
    warning_summary = "；".join(warnings) if warnings else "未产生警告"
    result = {
        "schemaVersion": "1.1",
        "status": "succeeded",
        "skill": {"id": SKILL_ID, "version": SKILL_VERSION},
        "input": {"name": input_path.name, "rows": len(original), "columns": original.shape[1]},
        "inputProfile": input_profile,
        "selection": selection,
        "parameters": {key: value for key, value in params.items() if key != "input_path"},
        "warnings": warnings,
        "artifacts": artifacts,
        "presentation": {
            "title": "表达矩阵热图",
            "views": [
                {"id": "preview", "label": "预览", "kind": "image", "artifact": f"{stem}.png"},
                {"id": "data", "label": "数据", "kind": "table", "artifact": matrix_path.name, "table": preview, "inputGuide": input_guide()},
                {"id": "log", "label": "日志", "kind": "log", "artifact": log_path.name, "entries": logs},
            ],
        },
        "interpretation": {
            "summary": f"表达矩阵包含 {len(original)} 个特征和 {original.shape[1]} 个样本。运行采用{scaling_label}，使用 {params['method']} 连接法和 {params['metric']} 距离对行列进行层次聚类。{warning_summary}。",
            "facts": [
                {"label": "输入规模", "value": f"{len(original)} 行 × {original.shape[1]} 列"},
                {"label": "输入结构", "value": input_profile["layout"]},
                {"label": "标准化", "value": scaling_label},
                {"label": "聚类方法", "value": f"{params['method']} + {params['metric']}"},
                {"label": "配色", "value": params["palette"]},
                {"label": "运行耗时", "value": f"{duration_seconds} 秒"},
            ],
        },
        "execution": {
            "startedAt": started_at,
            "finishedAt": completed_at,
            "durationMs": int(duration_seconds * 1000),
            "runtime": "python",
            "runtimeVersion": sys.version.split()[0],
        },
    }
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = run(args.params.resolve(strict=True), args.output_dir.resolve())
        print(json.dumps({"status": result["status"], "artifacts": len(result["artifacts"])}))
        return 0
    except Exception as error:
        print(json.dumps({"status": "failed", "error": str(error)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
