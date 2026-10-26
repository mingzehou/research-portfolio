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
import numpy as np
import pandas as pd
import seaborn as sns

from bioclaw_skill_sdk import artifact, dataframe_preview, finish_result, log_entry, write_json
from differential_common import (
    choose_groups, cliffs_delta, hedges_g, load_grouped_data, safe_log2fc,
    standardized_result, two_group_test, volcano_coordinates,
)

SKILL_ID, VERSION = "bioclaw.diff2group", "1.0.0"
DEFAULTS = {
    "group_a": "auto", "group_b": "auto", "method": "welch", "padj_threshold": 0.05,
    "effect_threshold": 0.0, "pseudocount": None, "min_replicates": 2,
    "feature_column": "auto", "sample_column": "auto", "group_column": "auto", "value_column": "auto",
    "group_path": None, "group_sample_column": "auto", "group_table_column": "auto",
    "orientation": "auto", "header_row": "auto", "sheet_name": 0,
    "title": None, "figure_width": 11, "figure_height": 8, "font_scale": 0.9, "dpi": 300,
}


def run(params_path: Path, output_dir: Path) -> dict:
    started_at, started = datetime.now(timezone.utc).isoformat(), perf_counter()
    params = DEFAULTS | json.loads(params_path.read_text(encoding="utf-8-sig"))
    output_dir.mkdir(parents=True, exist_ok=True)
    source = Path(params["input_path"]).resolve(strict=True)
    warnings: list[str] = []
    logs = [log_entry("initialization", "运行已开始", f"已载入两组差异分析 Skill v{VERSION}。")]
    tidy, profile = load_grouped_data(source, params, warnings)
    group_a, group_b = choose_groups(tidy["group"], params["group_a"], params["group_b"])
    selected = tidy[tidy["group"].isin([group_a, group_b])].copy()
    logs.append(log_entry("input", "分组与数据已确认", f"比较 {group_b} 相对 {group_a}；共 {selected['feature'].nunique()} 个特征、{selected['sample'].nunique()} 个样本。"))

    rows = []
    insufficient = 0
    for feature, part in selected.groupby("feature", sort=False):
        left = part.loc[part["group"].eq(group_a), "value"].dropna().to_numpy(float)
        right = part.loc[part["group"].eq(group_b), "value"].dropna().to_numpy(float)
        if min(len(left), len(right)) < int(params["min_replicates"]):
            insufficient += 1
        statistic, pvalue, method = two_group_test(left, right, params["method"])
        nonparametric = method == "mannwhitney"
        rows.append({
            "feature": feature, "group_a": group_a, "group_b": group_b,
            "n_a": len(left), "n_b": len(right), "mean_a": np.nanmean(left) if len(left) else np.nan,
            "mean_b": np.nanmean(right) if len(right) else np.nan,
            "mean_difference": np.nanmean(right) - np.nanmean(left) if len(left) and len(right) else np.nan,
            "log2FC": safe_log2fc(left, right, params["pseudocount"]), "statistic": statistic,
            "pvalue": pvalue, "effect_size": cliffs_delta(left, right) if nonparametric else hedges_g(left, right),
            "effect_size_type": "Cliffs_delta" if nonparametric else "Hedges_g", "method": method,
        })
    raw = pd.DataFrame(rows)
    result = standardized_result(raw, comparison=f"{group_b}_vs_{group_a}", padj_threshold=float(params["padj_threshold"]), effect_threshold=float(params["effect_threshold"]))
    if insufficient:
        warnings.append(f"{insufficient} 个特征的至少一组有效重复数低于 {params['min_replicates']}，对应显著性可能为空")
    if result.log2FC.isna().all():
        warnings.append("输入包含负值，未计算 log2FC；本次以组间均值差作为方向性估计")
    significant = int(result.status.ne("Not significant").sum())

    plot = volcano_coordinates(result)
    sns.set_theme(style="whitegrid", font_scale=float(params["font_scale"]))
    fig, axes = plt.subplots(1, 2, figsize=(float(params["figure_width"]), float(params["figure_height"])), gridspec_kw={"width_ratios": [1.45, 1]})
    colors = {"Down": "#2166ac", "Not significant": "#b7c0cc", "Up": "#d94841"}
    sns.scatterplot(data=plot, x="estimate", y="minus_log10_padj", hue="status", hue_order=["Down", "Not significant", "Up"], palette=colors, s=38, alpha=.8, linewidth=0, ax=axes[0])
    axes[0].axhline(-np.log10(float(params["padj_threshold"])), color="#75859a", ls="--", lw=1)
    axes[0].set(xlabel="Effect estimate", ylabel="-log10(adjusted P)", title=params["title"] or f"{group_b} vs {group_a}")
    counts = result.status.value_counts().reindex(["Up", "Down", "Not significant"], fill_value=0)
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette=colors, legend=False, ax=axes[1])
    axes[1].set(xlabel="", ylabel="Features", title="Classification")
    for index, value in enumerate(counts.values):
        axes[1].text(index, value, str(value), ha="center", va="bottom", fontsize=9)
    fig.suptitle("Two-group differential analysis", x=.02, ha="left", fontsize=15, fontweight="bold")
    fig.tight_layout()
    images = []
    for ext, media in (("png", "image/png"), ("svg", "image/svg+xml"), ("pdf", "application/pdf")):
        path = output_dir / f"two_group_differential.{ext}"
        fig.savefig(path, dpi=int(params["dpi"]) if ext == "png" else None, bbox_inches="tight")
        images.append(artifact(path, "image", f"两组差异分析 {ext.upper()}", media))
    plt.close(fig)

    result_path = output_dir / "differential_results.csv"
    summary_path = output_dir / "group_summary.csv"
    params_out = output_dir / "params.json"
    result.to_csv(result_path, index=False)
    selected.groupby(["feature", "group"])["value"].agg(["count", "mean", "median", "std"]).reset_index().to_csv(summary_path, index=False)
    write_json(params_out, {key: value for key, value in params.items() if key not in {"input_path", "group_path"}})
    logs += [
        log_entry("statistics", "差异检验已完成", f"使用 {params['method']} 检验并进行 BH 校正；{significant} 个特征达到设定阈值。"),
        log_entry("completion", "运行成功完成", "标准差异表、分组汇总、图形、参数和日志均已保存。"),
    ]
    artifacts = images + [artifact(result_path, "table", "标准差异结果", "text/csv"), artifact(summary_path, "table", "分组统计", "text/csv"), artifact(params_out, "parameters", "有效参数", "application/json")]
    return finish_result(
        output_dir=output_dir, skill_id=SKILL_ID, version=VERSION, title="两组差异分析",
        input_summary={"name": source.name, "features": int(selected["feature"].nunique()), "samples": int(selected["sample"].nunique()), "groups": [group_a, group_b]},
        parameters={key: value for key, value in params.items() if key not in {"input_path", "group_path"}}, warnings=warnings, artifacts=artifacts,
        views=[{"id": "preview", "label": "预览", "kind": "image", "artifact": "two_group_differential.png"}, {"id": "data", "label": "数据", "kind": "table", "artifact": result_path.name, "table": dataframe_preview(result)}],
        summary=f"完成 {group_b} 相对 {group_a} 的两组差异分析，{significant} 个特征达到阈值。",
        facts=[{"label": "比较", "value": f"{group_b} vs {group_a}"}, {"label": "检验", "value": str(params["method"])}, {"label": "特征数", "value": str(len(result))}, {"label": "显著特征", "value": str(significant)}],
        logs=logs, started_at=started_at, duration_ms=int((perf_counter() - started) * 1000),
        extra={"inputProfile": profile, "downstream": {"standardDifferentialTable": result_path.name, "compatibleSkills": ["bioclaw.volcano", "bioclaw.diffresult"], "suggestedNext": [{"skillId": "bioclaw.heatmap", "requires": "原始矩阵与筛选后的特征 ID"}, {"skillId": "bioclaw.enrichment", "requires": "先将显著特征转换为目标物种的基因 ID 列表"}]}},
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
