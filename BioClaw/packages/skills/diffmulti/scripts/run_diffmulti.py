#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import json
import math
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
from scipy import stats

from bioclaw_skill_sdk import artifact, dataframe_preview, finish_result, log_entry, write_json
from differential_common import bh_adjust, load_grouped_data, safe_log2fc, standardized_result, two_group_test

SKILL_ID, VERSION = "bioclaw.diffmulti", "1.0.0"
DEFAULTS = {
    "method": "welch_anova", "pairwise_method": "welch", "padj_threshold": 0.05, "effect_threshold": 0.0,
    "pseudocount": None, "min_replicates": 2, "top_features": 24,
    "feature_column": "auto", "sample_column": "auto", "group_column": "auto", "value_column": "auto",
    "group_path": None, "group_sample_column": "auto", "group_table_column": "auto",
    "orientation": "auto", "header_row": "auto", "sheet_name": 0,
    "title": None, "figure_width": 12, "figure_height": 9, "font_scale": 0.9, "dpi": 300,
}


def welch_anova(groups: list[np.ndarray]) -> tuple[float, float]:
    if len(groups) < 3 or any(len(group) < 2 for group in groups):
        return math.nan, math.nan
    means = np.array([np.mean(group) for group in groups], float)
    variances = np.array([np.var(group, ddof=1) for group in groups], float)
    sizes = np.array([len(group) for group in groups], float)
    if np.any(variances <= 1e-15):
        statistic, pvalue = stats.f_oneway(*groups)
        return float(statistic), float(pvalue)
    weights = sizes / variances
    total_weight = weights.sum()
    weighted_mean = np.sum(weights * means) / total_weight
    k = len(groups)
    numerator = np.sum(weights * (means - weighted_mean) ** 2) / (k - 1)
    correction = np.sum(((1 - weights / total_weight) ** 2) / (sizes - 1))
    denominator = 1 + (2 * (k - 2) / (k ** 2 - 1)) * correction
    statistic = numerator / denominator
    df2 = (k ** 2 - 1) / (3 * correction) if correction > 0 else math.inf
    return float(statistic), float(stats.f.sf(statistic, k - 1, df2))


def omnibus(groups: list[np.ndarray], method: str) -> tuple[float, float, str]:
    selected = "welch_anova" if method == "auto" else method
    if selected == "welch_anova":
        statistic, pvalue = welch_anova(groups)
    elif selected == "anova":
        statistic, pvalue = stats.f_oneway(*groups)
    elif selected == "kruskal":
        try:
            statistic, pvalue = stats.kruskal(*groups)
        except ValueError:
            statistic, pvalue = math.nan, math.nan
    else:
        raise ValueError(f"不支持的多组检验方法：{method}")
    return float(statistic), float(pvalue), selected


def eta_squared(groups: list[np.ndarray]) -> float:
    combined = np.concatenate(groups)
    grand = float(np.mean(combined))
    between = sum(len(group) * (float(np.mean(group)) - grand) ** 2 for group in groups)
    total = float(np.sum((combined - grand) ** 2))
    return float(between / total) if total > 1e-15 else math.nan


def run(params_path: Path, output_dir: Path) -> dict:
    started_at, started = datetime.now(timezone.utc).isoformat(), perf_counter()
    params = DEFAULTS | json.loads(params_path.read_text(encoding="utf-8-sig"))
    output_dir.mkdir(parents=True, exist_ok=True)
    source = Path(params["input_path"]).resolve(strict=True)
    warnings: list[str] = []
    logs = [log_entry("initialization", "运行已开始", f"已载入多组差异分析 Skill v{VERSION}。")]
    tidy, profile = load_grouped_data(source, params, warnings)
    groups = sorted(tidy["group"].unique().tolist())
    if len(groups) < 3:
        raise ValueError("多组差异分析至少需要 3 个有效分组；两个分组请使用两组差异分析")
    rows, insufficient = [], 0
    for feature, part in tidy.groupby("feature", sort=False):
        arrays = [part.loc[part["group"].eq(group), "value"].dropna().to_numpy(float) for group in groups]
        if any(len(array) < int(params["min_replicates"]) for array in arrays):
            insufficient += 1
        statistic, pvalue, method = omnibus(arrays, params["method"])
        means = {group: float(np.mean(array)) if len(array) else math.nan for group, array in zip(groups, arrays)}
        rows.append({"feature": feature, "statistic": statistic, "pvalue": pvalue, "effect_size": eta_squared(arrays), "effect_size_type": "eta_squared", "method": method, "best_group": max(means, key=lambda key: means[key] if np.isfinite(means[key]) else -math.inf), "max_mean": np.nanmax(list(means.values())), "min_mean": np.nanmin(list(means.values())), **{f"mean_{group}": value for group, value in means.items()}})
    result = pd.DataFrame(rows)
    result["padj"] = bh_adjust(result.pvalue)
    result["significant"] = result.padj.le(float(params["padj_threshold"]))
    significant = int(result.significant.sum())
    if insufficient:
        warnings.append(f"{insufficient} 个特征的至少一组有效重复数低于 {params['min_replicates']}，对应结果需谨慎解释")

    pairwise_frames = []
    for group_a, group_b in itertools.combinations(groups, 2):
        pair_rows = []
        for feature, part in tidy.groupby("feature", sort=False):
            left = part.loc[part["group"].eq(group_a), "value"].dropna().to_numpy(float)
            right = part.loc[part["group"].eq(group_b), "value"].dropna().to_numpy(float)
            method = "mannwhitney" if params["pairwise_method"] == "auto" and params["method"] == "kruskal" else ("welch" if params["pairwise_method"] == "auto" else params["pairwise_method"])
            statistic, pvalue, selected = two_group_test(left, right, method)
            pair_rows.append({"feature": feature, "mean_difference": np.mean(right) - np.mean(left) if len(left) and len(right) else np.nan, "log2FC": safe_log2fc(left, right, params["pseudocount"]), "pvalue": pvalue, "statistic": statistic, "n_a": len(left), "n_b": len(right), "method": selected})
        pairwise_frames.append(standardized_result(pd.DataFrame(pair_rows), comparison=f"{group_b}_vs_{group_a}", padj_threshold=float(params["padj_threshold"]), effect_threshold=float(params["effect_threshold"])))
    pairwise = pd.concat(pairwise_frames, ignore_index=True)
    logs += [log_entry("statistics", "总体检验已完成", f"对 {len(result)} 个特征执行 {params['method']} 与 BH 校正；{significant} 个特征达到阈值。"), log_entry("posthoc", "两两比较已完成", f"已生成 {len(pairwise_frames)} 个组间比较，每个比较独立进行 BH 校正。")]

    top = result.sort_values(["padj", "effect_size"], ascending=[True, False], na_position="last").head(int(params["top_features"]))
    mean_columns = [f"mean_{group}" for group in groups]
    heat = top.set_index("feature")[mean_columns]
    heat.columns = groups
    row_scale = heat.std(axis=1).replace(0, np.nan)
    heat_z = heat.sub(heat.mean(axis=1), axis=0).div(row_scale, axis=0).fillna(0)
    sns.set_theme(style="white", font_scale=float(params["font_scale"]))
    fig, axes = plt.subplots(1, 2, figsize=(float(params["figure_width"]), float(params["figure_height"])), gridspec_kw={"width_ratios": [1.3, 1]})
    sns.heatmap(heat_z, cmap="vlag", center=0, linewidths=.25, cbar_kws={"label": "Row Z-score"}, ax=axes[0])
    axes[0].set(xlabel="Group", ylabel="Feature", title=params["title"] or "Top group-differential patterns")
    ranked = top.sort_values("effect_size").tail(18)
    axes[1].barh(ranked.feature, ranked.effect_size, color="#1769e0")
    axes[1].set(xlabel="Effect size (eta-squared)", ylabel="", title="Largest group effects")
    fig.suptitle("Multi-group differential analysis", x=.02, ha="left", fontsize=15, fontweight="bold")
    fig.tight_layout()
    images = []
    for ext, media in (("png", "image/png"), ("svg", "image/svg+xml"), ("pdf", "application/pdf")):
        path = output_dir / f"multi_group_differential.{ext}"
        fig.savefig(path, dpi=int(params["dpi"]) if ext == "png" else None, bbox_inches="tight")
        images.append(artifact(path, "image", f"多组差异分析 {ext.upper()}", media))
    plt.close(fig)

    result_path, pairwise_path, summary_path, params_out = output_dir / "multi_group_results.csv", output_dir / "pairwise_results.csv", output_dir / "group_summary.csv", output_dir / "params.json"
    result.to_csv(result_path, index=False)
    pairwise.to_csv(pairwise_path, index=False)
    tidy.groupby(["feature", "group"])["value"].agg(["count", "mean", "median", "std"]).reset_index().to_csv(summary_path, index=False)
    write_json(params_out, {key: value for key, value in params.items() if key not in {"input_path", "group_path"}})
    logs.append(log_entry("completion", "运行成功完成", "总体检验、两两比较、分组统计、图形、参数和日志均已保存。"))
    artifacts = images + [artifact(result_path, "table", "多组总体差异结果", "text/csv"), artifact(pairwise_path, "table", "两两差异结果", "text/csv"), artifact(summary_path, "table", "分组统计", "text/csv"), artifact(params_out, "parameters", "有效参数", "application/json")]
    return finish_result(
        output_dir=output_dir, skill_id=SKILL_ID, version=VERSION, title="多组差异分析",
        input_summary={"name": source.name, "features": int(tidy["feature"].nunique()), "samples": int(tidy["sample"].nunique()), "groups": groups},
        parameters={key: value for key, value in params.items() if key not in {"input_path", "group_path"}}, warnings=warnings, artifacts=artifacts,
        views=[{"id": "preview", "label": "预览", "kind": "image", "artifact": "multi_group_differential.png"}, {"id": "data", "label": "总体结果", "kind": "table", "artifact": result_path.name, "table": dataframe_preview(result)}, {"id": "pairwise", "label": "两两比较", "kind": "table", "artifact": pairwise_path.name, "table": dataframe_preview(pairwise)}],
        summary=f"完成 {len(groups)} 组、{len(result)} 个特征的总体检验，{significant} 个特征达到阈值，并生成 {len(pairwise_frames)} 个两两比较。",
        facts=[{"label": "分组数", "value": str(len(groups))}, {"label": "总体检验", "value": str(params["method"])}, {"label": "特征数", "value": str(len(result))}, {"label": "显著特征", "value": str(significant)}],
        logs=logs, started_at=started_at, duration_ms=int((perf_counter() - started) * 1000),
        extra={"inputProfile": profile, "downstream": {"standardDifferentialTable": pairwise_path.name, "compatibleSkills": ["bioclaw.volcano", "bioclaw.diffresult"], "suggestedNext": [{"skillId": "bioclaw.heatmap", "requires": "原始矩阵与筛选后的特征 ID"}, {"skillId": "bioclaw.enrichment", "requires": "先选择具体比较并准备目标物种基因 ID 列表"}]}},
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
