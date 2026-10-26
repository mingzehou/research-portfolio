#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from bioclaw_skill_sdk import artifact, dataframe_preview, finish_result, log_entry, resolve_palette, save_figure, setup_theme, write_json
from microbiome_common import alpha_metrics, read_abundance


SKILL_ID = "bioclaw.alpha"
VERSION = "1.0.1"
DEFAULTS = {
    "orientation": "auto", "metrics": ["observed_features", "shannon", "simpson", "chao1", "pielou_evenness"],
    "palette": "bioclaw", "title": None, "figure_width": 13, "figure_height": 8,
    "font_scale": 0.86, "dpi": 300, "show_points": True, "header_row": "auto", "sheet_name": 0,
}
LABELS = {
    "observed_features": "Observed features", "shannon": "Shannon", "simpson": "Simpson (1-D)",
    "inverse_simpson": "Inverse Simpson", "chao1": "Chao1", "pielou_evenness": "Pielou evenness",
}


def plot_alpha(table: pd.DataFrame, params: dict, output_dir: Path) -> list[dict]:
    metrics = [metric for metric in params["metrics"] if metric in LABELS]
    if not metrics:
        raise ValueError("至少选择一个有效的 Alpha 多样性指标")
    setup_theme(params["font_scale"])
    columns = 2 if len(metrics) > 1 else 1
    rows = (len(metrics) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(float(params["figure_width"]), float(params["figure_height"])), squeeze=False)
    groups = list(dict.fromkeys(table["group"].tolist()))
    palette = resolve_palette(params["palette"], max(len(groups), 3))
    for index, metric in enumerate(metrics):
        ax = axes.flat[index]
        if len(groups) > 1:
            sns.boxplot(
                data=table, x="group", y=metric, hue="group", order=groups,
                palette=palette, dodge=False, width=0.58, fliersize=0, linewidth=1, ax=ax,
            )
            if ax.get_legend() is not None:
                ax.get_legend().remove()
            if params["show_points"]:
                sns.stripplot(data=table, x="group", y=metric, order=groups, color="#24364d", alpha=0.65, size=4, jitter=0.16, ax=ax)
            ax.set_xlabel("")
            ax.tick_params(axis="x", rotation=16, labelsize=8)
        else:
            ordered = table.sort_values(metric, ascending=False)
            sns.barplot(data=ordered, x="sample", y=metric, color=palette[0], ax=ax)
            ax.tick_params(axis="x", rotation=70, labelsize=6.5)
            ax.set_xlabel("Sample")
        ax.set_ylabel(LABELS[metric])
        ax.set_title(LABELS[metric], loc="left", fontweight="bold", fontsize=11)
        ax.grid(axis="y", color="#e8eef5", linewidth=0.7)
        sns.despine(ax=ax)
    for index in range(len(metrics), rows * columns):
        axes.flat[index].axis("off")
    fig.suptitle(params["title"] or "Alpha diversity profile", x=0.06, ha="left", fontsize=16, fontweight="bold")
    fig.text(0.06, 0.94, f"{len(table)} samples · {len(groups)} group(s)", fontsize=9, color="#66788e")
    fig.tight_layout(rect=(0.03, 0.03, 1, 0.91))
    return save_figure(fig, output_dir, "alpha-diversity", params["dpi"])


def run(params_path: Path, output_dir: Path) -> dict:
    started_at = datetime.now(timezone.utc).isoformat()
    started = perf_counter()
    params = DEFAULTS | json.loads(params_path.read_text(encoding="utf-8-sig"))
    output_dir.mkdir(parents=True, exist_ok=True)
    source = Path(params["input_path"]).resolve(strict=True)
    warnings: list[str] = []
    logs = [log_entry("initialization", "运行已开始", f"已载入 Alpha 多样性 Skill v{VERSION}。")]
    matrix, groups, profile = read_abundance(source, params, warnings)
    table = alpha_metrics(matrix, groups)
    if (table["total_abundance"] < 100).any():
        warnings.append("部分样本总丰度低于 100，丰富度和 Chao1 对测序深度可能较敏感")
    logs.append(log_entry("validation", "丰度矩阵检查完成", f"识别 {matrix.shape[0]} 个样本和 {matrix.shape[1]} 个非零特征。"))
    images = plot_alpha(table, params, output_dir)

    table_path = output_dir / "alpha_diversity.csv"
    summary_path = output_dir / "alpha_group_summary.csv"
    params_out = output_dir / "params.json"
    table.to_csv(table_path, index=False)
    summary = table.groupby("group", as_index=False).agg(
        samples=("sample", "count"), observed_mean=("observed_features", "mean"),
        shannon_mean=("shannon", "mean"), simpson_mean=("simpson", "mean"), chao1_mean=("chao1", "mean"),
    )
    summary.to_csv(summary_path, index=False)
    effective = {key: value for key, value in params.items() if key != "input_path"}
    write_json(params_out, effective)
    logs += [
        log_entry("analysis", "Alpha 指数计算完成", "已计算观察特征数、Shannon、Simpson、Inverse Simpson、Chao1 和 Pielou 均匀度。"),
        log_entry("completion", "运行成功完成", "Alpha 多样性图、逐样本指数表、分组摘要和参数均已保存。"),
    ]
    artifacts = images + [
        artifact(table_path, "table", "逐样本 Alpha 指数", "text/csv"),
        artifact(summary_path, "table", "分组 Alpha 摘要", "text/csv"),
        artifact(params_out, "parameters", "有效参数", "application/json"),
    ]
    richest = table.loc[table["observed_features"].idxmax()]
    return finish_result(
        output_dir=output_dir, skill_id=SKILL_ID, version=VERSION, title="Alpha 多样性",
        input_summary={"name": source.name, "samples": matrix.shape[0], "features": matrix.shape[1]},
        parameters=effective, warnings=warnings, artifacts=artifacts,
        views=[
            {"id": "preview", "label": "预览", "kind": "image", "artifact": "alpha-diversity.png"},
            {"id": "indices", "label": "Alpha 指数", "kind": "table", "artifact": table_path.name, "table": dataframe_preview(table)},
            {"id": "summary", "label": "分组摘要", "kind": "table", "artifact": summary_path.name, "table": dataframe_preview(summary)},
        ],
        summary=f"已为 {len(table)} 个样本计算 6 类 Alpha 多样性指标；观察特征数最高的样本为 {richest['sample']}（{int(richest['observed_features'])}）。",
        facts=[
            {"label": "样本数", "value": str(len(table))}, {"label": "有效特征", "value": str(matrix.shape[1])},
            {"label": "平均 Shannon", "value": f"{table['shannon'].mean():.3f}"}, {"label": "平均观察特征", "value": f"{table['observed_features'].mean():.1f}"},
        ],
        logs=logs, started_at=started_at, duration_ms=int((perf_counter() - started) * 1000), extra={"inputProfile": profile},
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
    except Exception as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
