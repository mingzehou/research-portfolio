#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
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

from bioclaw_skill_sdk import artifact, dataframe_preview, finish_result, load_table, log_entry, resolve_palette, save_figure, setup_theme, write_json
from microbiome_common import alpha_metrics, bh_adjust, infer_groups, pairwise_groups, read_abundance


SKILL_ID = "bioclaw.alphatest"
VERSION = "1.0.1"
DEFAULTS = {
    "input_type": "auto", "orientation": "auto", "metric": "auto", "alternative": "two-sided",
    "p_adjust": "BH", "palette": "bioclaw", "title": None, "figure_width": 11.5,
    "figure_height": 6.8, "font_scale": 0.9, "dpi": 300, "show_points": True,
    "header_row": "auto", "sheet_name": 0,
}
METRICS = ["shannon", "simpson", "observed_features", "chao1", "inverse_simpson", "pielou_evenness"]
ALIASES = {
    "sample": {"sample", "sampleid", "sample_id", "样本", "样本名"},
    "group": {"group", "condition", "treatment", "cohort", "分组", "处理", "组别"},
}


def normalized(value: str) -> str:
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", str(value).strip().lower())


def match_column(frame: pd.DataFrame, aliases: set[str]) -> str | None:
    wanted = {normalized(alias) for alias in aliases}
    return next((str(column) for column in frame.columns if normalized(column) in wanted), None)


def read_alpha_input(source: Path, params: dict, warnings: list[str]) -> tuple[pd.DataFrame, dict]:
    frame, profile = load_table(source, params, warnings)
    sample_column = match_column(frame, ALIASES["sample"])
    group_column = match_column(frame, ALIASES["group"])
    metric_columns = [column for column in frame.columns if normalized(column) in {normalized(metric) for metric in METRICS}]
    use_indices = params["input_type"] == "alpha-index-table" or (params["input_type"] == "auto" and group_column and metric_columns)
    if use_indices:
        sample_column = sample_column or str(frame.columns[0])
        table = pd.DataFrame({"sample": frame[sample_column].astype(str).str.strip()})
        if group_column:
            table["group"] = frame[group_column].fillna("未分组").astype(str).str.strip()
        else:
            table["group"] = infer_groups(table["sample"].tolist()).values
            warnings.append("指数表未提供分组列，已尝试从样本名推断分组")
        for column in metric_columns:
            metric_name = normalized(column)
            canonical = next((metric for metric in METRICS if normalized(metric) == metric_name), str(column))
            table[canonical] = pd.to_numeric(frame[column], errors="coerce")
        profile.update({"layout": "alpha-index-table", "samples": len(table), "groups": table["group"].nunique()})
        return table, profile
    matrix, groups, abundance_profile = read_abundance(source, params, warnings)
    warnings.append("输入被识别为丰度矩阵，已先计算 Alpha 指数再执行组间检验")
    return alpha_metrics(matrix, groups), abundance_profile | {"layout": "abundance-matrix-to-alpha"}


def select_metric(table: pd.DataFrame, requested: str) -> str:
    if requested != "auto":
        if requested not in table.columns:
            raise ValueError(f"输入表中没有指标列 {requested}")
        return requested
    return next((metric for metric in METRICS if metric in table.columns and table[metric].notna().sum() >= 3), None) or ""


def run_tests(table: pd.DataFrame, metric: str, alternative: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    valid = table[["sample", "group", metric]].dropna().copy()
    counts = valid.groupby("group").size()
    valid_groups = counts[counts >= 2].index.tolist()
    valid = valid[valid["group"].isin(valid_groups)]
    if len(valid_groups) < 2:
        raise ValueError("组间检验至少需要两个分组，且每组至少两个有效样本")
    arrays = [valid.loc[valid["group"] == group, metric].to_numpy(float) for group in valid_groups]
    if len(valid_groups) == 2:
        statistic, p_value = stats.mannwhitneyu(arrays[0], arrays[1], alternative=alternative)
        effect = 2 * statistic / (len(arrays[0]) * len(arrays[1])) - 1
        global_test = pd.DataFrame([{"metric": metric, "test": "Mann-Whitney U", "groups": 2, "samples": len(valid), "statistic": statistic, "p_value": p_value, "effect_name": "rank_biserial", "effect_size": effect}])
    else:
        statistic, p_value = stats.kruskal(*arrays)
        effect = max((statistic - len(valid_groups) + 1) / (len(valid) - len(valid_groups)), 0.0)
        global_test = pd.DataFrame([{"metric": metric, "test": "Kruskal-Wallis", "groups": len(valid_groups), "samples": len(valid), "statistic": statistic, "p_value": p_value, "effect_name": "epsilon_squared", "effect_size": effect}])
    records = []
    for group_a, group_b in pairwise_groups(valid["group"]):
        values_a = valid.loc[valid["group"] == group_a, metric].to_numpy(float)
        values_b = valid.loc[valid["group"] == group_b, metric].to_numpy(float)
        statistic, p_value = stats.mannwhitneyu(values_a, values_b, alternative=alternative)
        records.append({
            "metric": metric, "group_a": group_a, "group_b": group_b,
            "n_a": len(values_a), "n_b": len(values_b), "median_a": float(np.median(values_a)),
            "median_b": float(np.median(values_b)), "median_difference": float(np.median(values_a) - np.median(values_b)),
            "u_statistic": float(statistic), "p_value": float(p_value),
            "rank_biserial": float(2 * statistic / (len(values_a) * len(values_b)) - 1),
        })
    pairwise = pd.DataFrame(records)
    pairwise["p_adjusted"] = bh_adjust(pairwise["p_value"].tolist())
    pairwise["significant_0_05"] = pairwise["p_adjusted"] < 0.05
    return global_test, pairwise


def plot_test(table: pd.DataFrame, metric: str, global_test: pd.DataFrame, pairwise: pd.DataFrame, params: dict, output_dir: Path) -> list[dict]:
    setup_theme(params["font_scale"])
    fig = plt.figure(figsize=(float(params["figure_width"]), float(params["figure_height"])), constrained_layout=True)
    grid = fig.add_gridspec(1, 2, width_ratios=[2.8, 1.45], wspace=0.08)
    ax = fig.add_subplot(grid[0, 0])
    text_ax = fig.add_subplot(grid[0, 1])
    order = table.groupby("group")[metric].median().sort_values(ascending=False).index.tolist()
    palette = resolve_palette(params["palette"], max(len(order), 3))
    sns.boxplot(
        data=table, x="group", y=metric, hue="group", order=order,
        palette=palette, dodge=False, width=0.56, fliersize=0, ax=ax,
    )
    if ax.get_legend() is not None:
        ax.get_legend().remove()
    if params["show_points"]:
        sns.stripplot(data=table, x="group", y=metric, order=order, color="#24364d", alpha=0.68, jitter=0.16, size=5, ax=ax)
    row = global_test.iloc[0]
    ax.set_title(params["title"] or f"Alpha diversity group comparison · {metric}", loc="left", fontsize=14, fontweight="bold", pad=16)
    ax.text(0, 1.01, f"{row['test']}  p={row['p_value']:.3g}  ·  {row['effect_name']}={row['effect_size']:.3f}", transform=ax.transAxes, fontsize=9, color="#66788e")
    ax.set_xlabel("")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", color="#e8eef5", linewidth=0.7)
    sns.despine(ax=ax)
    text_ax.axis("off")
    text_ax.set_title("Pairwise comparisons", loc="left", fontsize=11, fontweight="bold", pad=16)
    visible = pairwise.sort_values("p_adjusted").head(8)
    lines = []
    for item in visible.itertuples():
        marker = "●" if item.significant_0_05 else "○"
        lines.append(f"{marker} {item.group_a} vs {item.group_b}\n    adjusted p={item.p_adjusted:.3g}  Δmedian={item.median_difference:.3g}")
    text_ax.text(0, 0.96, "\n\n".join(lines), va="top", fontsize=8.4, color="#304258", linespacing=1.25)
    text_ax.text(0, 0.02, "● adjusted p < 0.05", fontsize=8, color="#66788e")
    return save_figure(fig, output_dir, "alpha-group-test", params["dpi"])


def run(params_path: Path, output_dir: Path) -> dict:
    started_at = datetime.now(timezone.utc).isoformat()
    started = perf_counter()
    params = DEFAULTS | json.loads(params_path.read_text(encoding="utf-8-sig"))
    output_dir.mkdir(parents=True, exist_ok=True)
    source = Path(params["input_path"]).resolve(strict=True)
    warnings: list[str] = []
    logs = [log_entry("initialization", "运行已开始", f"已载入 Alpha 多样性组间检验 Skill v{VERSION}。")]
    table, profile = read_alpha_input(source, params, warnings)
    metric = select_metric(table, params["metric"])
    if not metric:
        raise ValueError("没有找到可用于检验的 Alpha 多样性数值列")
    table[metric] = pd.to_numeric(table[metric], errors="coerce")
    table = table.dropna(subset=["sample", "group", metric]).copy()
    logs.append(log_entry("validation", "分组与指标检查完成", f"将对 {table['group'].nunique()} 个分组的 {metric} 指标执行非参数检验。"))
    global_test, pairwise = run_tests(table, metric, params["alternative"])
    images = plot_test(table, metric, global_test, pairwise, params, output_dir)
    data_path = output_dir / "alpha_input_normalized.csv"
    global_path = output_dir / "alpha_global_test.csv"
    pairwise_path = output_dir / "alpha_pairwise_tests.csv"
    params_out = output_dir / "params.json"
    table.to_csv(data_path, index=False)
    global_test.to_csv(global_path, index=False)
    pairwise.to_csv(pairwise_path, index=False)
    effective = {key: value for key, value in params.items() if key != "input_path"} | {"resolved_metric": metric}
    write_json(params_out, effective)
    significant = int(pairwise["significant_0_05"].sum())
    logs += [
        log_entry("analysis", "组间检验完成", f"全局检验 p={global_test.iloc[0]['p_value']:.4g}；{significant}/{len(pairwise)} 个两两比较经 BH 校正后显著。"),
        log_entry("completion", "运行成功完成", "检验图、全局检验、两两比较、规范化输入和参数均已保存。"),
    ]
    artifacts = images + [
        artifact(data_path, "table", "规范化 Alpha 指数", "text/csv"),
        artifact(global_path, "table", "全局组间检验", "text/csv"),
        artifact(pairwise_path, "table", "两两比较", "text/csv"),
        artifact(params_out, "parameters", "有效参数", "application/json"),
    ]
    row = global_test.iloc[0]
    return finish_result(
        output_dir=output_dir, skill_id=SKILL_ID, version=VERSION, title="Alpha 多样性组间检验",
        input_summary={"name": source.name, "samples": len(table), "groups": table["group"].nunique(), "metric": metric},
        parameters=effective, warnings=warnings, artifacts=artifacts,
        views=[
            {"id": "preview", "label": "预览", "kind": "image", "artifact": "alpha-group-test.png"},
            {"id": "global", "label": "全局检验", "kind": "table", "artifact": global_path.name, "table": dataframe_preview(global_test)},
            {"id": "pairwise", "label": "两两比较", "kind": "table", "artifact": pairwise_path.name, "table": dataframe_preview(pairwise)},
            {"id": "data", "label": "Alpha 数据", "kind": "table", "artifact": data_path.name, "table": dataframe_preview(table)},
        ],
        summary=f"对 {table['group'].nunique()} 组样本的 {metric} 完成 {row['test']}（p={row['p_value']:.3g}）；{significant} 个两两比较经 BH 校正后 p<0.05。",
        facts=[
            {"label": "检验指标", "value": metric}, {"label": "全局检验", "value": str(row["test"])},
            {"label": "全局 p 值", "value": f"{row['p_value']:.4g}"}, {"label": "显著两两比较", "value": f"{significant}/{len(pairwise)}"},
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
