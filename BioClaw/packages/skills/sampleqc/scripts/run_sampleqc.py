#!/usr/bin/env python3
from __future__ import annotations

import argparse, json, sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from bioclaw_skill_sdk import artifact, dataframe_preview, finish_result, log_entry, resolve_palette, save_figure, setup_theme, write_json
from omics_common import groupwise_outlier_z, infer_groups, load_omics_matrix, pca_scores

SKILL_ID, VERSION = "bioclaw.sampleqc", "1.0.0"
DEFAULTS = {"orientation": "auto", "feature_column": "auto", "header_row": "auto", "sheet_name": 0, "correlation_threshold": 0.8, "missing_threshold": 0.1, "outlier_z": 3.5, "palette": "bioclaw", "title": None, "figure_width": 13, "figure_height": 9, "font_scale": 0.9, "dpi": 300}


def run(params_path: Path, output_dir: Path) -> dict:
    started_at, started = datetime.now(timezone.utc).isoformat(), perf_counter(); params = DEFAULTS | json.loads(params_path.read_text(encoding="utf-8-sig")); output_dir.mkdir(parents=True, exist_ok=True); source = Path(params["input_path"]).resolve(strict=True); warnings: list[str] = []; logs = [log_entry("initialization", "运行已开始", f"已载入样本质量评估 Skill v{VERSION}。")]
    matrix, profile = load_omics_matrix(source, params, warnings, allow_missing=True, merge_duplicates=True)
    imputed = matrix.apply(lambda row: row.fillna(row.median()), axis=1).fillna(0); correlation = imputed.corr(method="spearman"); groups = infer_groups(list(matrix.columns))
    metrics = pd.DataFrame(index=matrix.columns); metrics.index.name = "sample"; metrics["group"] = groups.reindex(matrix.columns).values; metrics["total_signal"] = imputed.sum(axis=0); metrics["detected_features"] = (imputed > 0).sum(axis=0); metrics["missing_rate"] = matrix.isna().mean(axis=0); metrics["zero_rate"] = (imputed == 0).mean(axis=0); metrics["median_value"] = imputed.median(axis=0); metrics["cv"] = imputed.std(axis=0, ddof=0) / imputed.mean(axis=0).replace(0, np.nan)
    for sample in matrix.columns:
        peers = groups.index[(groups == groups[sample]) & (groups.index != sample)]
        if len(peers) < 2:
            peers = correlation.index[correlation.index != sample]
        metrics.loc[sample, "median_correlation"] = correlation.loc[sample, peers].median() if len(peers) else 1.0
    for column in ["total_signal", "detected_features", "median_correlation"]:
        metrics[f"{column}_robust_z"] = groupwise_outlier_z(metrics[column], groups)
    reasons: list[str] = []
    for row in metrics.itertuples():
        flags = []
        if row.missing_rate > float(params["missing_threshold"]): flags.append("high_missing")
        if row.median_correlation < float(params["correlation_threshold"]): flags.append("low_correlation")
        if abs(row.total_signal_robust_z) > float(params["outlier_z"]): flags.append("total_signal_outlier")
        if abs(row.detected_features_robust_z) > float(params["outlier_z"]): flags.append("detected_feature_outlier")
        reasons.append(";".join(flags))
    metrics["flag_reason"] = reasons; metrics["status"] = np.where(metrics.flag_reason.eq(""), "pass", "review")
    scores, explained = pca_scores(imputed); scores["group"] = groups.reindex(scores.index).values; scores["status"] = metrics.reindex(scores.index).status.values

    setup_theme(params["font_scale"]); fig, axes = plt.subplots(2, 2, figsize=(float(params["figure_width"]), float(params["figure_height"])))
    group_order = list(dict.fromkeys(groups.tolist())); palette = resolve_palette(params["palette"], max(len(group_order), 3)); color_map = {group: palette[i] for i, group in enumerate(group_order)}
    for group in group_order:
        subset = scores[scores.group == group]; axes[0, 0].scatter(subset.PC1, subset.PC2, s=75, color=color_map[group], edgecolor="white", label=group)
        for sample, row in subset.iterrows():
            if row.status == "review": axes[0, 0].annotate(sample, (row.PC1, row.PC2), xytext=(4, 4), textcoords="offset points", fontsize=7, color="#d64c4c")
    if len(group_order) > 1: axes[0, 0].legend(frameon=False, fontsize=8)
    axes[0, 0].set_xlabel(f"PC1 ({explained[0]:.1%})"); axes[0, 0].set_ylabel(f"PC2 ({explained[1]:.1%})"); axes[0, 0].set_title("Sample PCA", loc="left", fontweight="bold")
    axes[0, 1].bar(metrics.index, metrics.total_signal, color=["#d64c4c" if s == "review" else "#1769e0" for s in metrics.status]); axes[0, 1].set_title("Total signal", loc="left", fontweight="bold"); axes[0, 1].tick_params(axis="x", rotation=55, labelsize=7)
    qc_heat = metrics[["missing_rate", "zero_rate", "median_correlation"]].copy(); qc_heat["median_correlation"] = 1 - qc_heat["median_correlation"]
    sns.heatmap(qc_heat.transpose(), cmap="YlOrRd", ax=axes[1, 0], cbar_kws={"label": "Risk scale"}); axes[1, 0].set_title("QC risk indicators", loc="left", fontweight="bold"); axes[1, 0].set_xlabel(""); axes[1, 0].tick_params(axis="x", rotation=55, labelsize=7)
    counts = metrics.status.value_counts().reindex(["pass", "review"], fill_value=0); axes[1, 1].bar(["Pass", "Review"], counts.values, color=["#14a98b", "#d64c4c"]); axes[1, 1].set_title("Sample status", loc="left", fontweight="bold"); axes[1, 1].set_ylabel("Samples")
    fig.suptitle(params["title"] or "Sample quality assessment", x=0.04, ha="left", fontsize=17, fontweight="bold"); fig.text(0.04, 0.94, f"{matrix.shape[1]} samples · {matrix.shape[0]} features · review flags are diagnostic, not automatic exclusions", color="#62748a"); fig.tight_layout(rect=(0.02, 0.02, 1, 0.92)); images = save_figure(fig, output_dir, "sample-quality", params["dpi"])
    metrics_path, scores_path, corr_path, params_out = output_dir / "sample_quality_metrics.csv", output_dir / "sample_pca.csv", output_dir / "sample_correlation.csv", output_dir / "params.json"; metrics.reset_index().to_csv(metrics_path, index=False); scores.rename_axis("sample").reset_index().to_csv(scores_path, index=False); correlation.to_csv(corr_path, index=True, index_label="sample"); effective = {k: v for k, v in params.items() if k != "input_path"}; write_json(params_out, effective)
    review_count = int((metrics.status == "review").sum()); logs += [log_entry("validation", "样本指标计算完成", f"识别 {matrix.shape[1]} 个样本和 {matrix.shape[0]} 个特征。"), log_entry("analysis", "异常模式筛查完成", f"标记 {review_count} 个需要结合实验记录复核的样本。"), log_entry("completion", "运行成功完成", "样本 QC 图、指标表、PCA 与相关矩阵已保存。")]
    artifacts = images + [artifact(metrics_path, "table", "样本质量指标", "text/csv"), artifact(scores_path, "table", "样本 PCA", "text/csv"), artifact(corr_path, "table", "样本相关矩阵", "text/csv"), artifact(params_out, "parameters", "有效参数", "application/json")]
    return finish_result(output_dir=output_dir, skill_id=SKILL_ID, version=VERSION, title="样本质量评估", input_summary={"name": source.name, "features": matrix.shape[0], "samples": matrix.shape[1]}, parameters=effective, warnings=warnings, artifacts=artifacts, views=[{"id": "preview", "label": "质量总览", "kind": "image", "artifact": "sample-quality.png"}, {"id": "metrics", "label": "样本指标", "kind": "table", "artifact": metrics_path.name, "table": dataframe_preview(metrics.reset_index())}, {"id": "pca", "label": "PCA", "kind": "table", "artifact": scores_path.name, "table": dataframe_preview(scores.rename_axis("sample").reset_index())}], summary=f"评估 {matrix.shape[1]} 个样本的信号量、检出特征、缺失、相关性和 PCA 结构；标记 {review_count} 个待复核样本。", facts=[{"label": "样本数", "value": str(matrix.shape[1])}, {"label": "特征数", "value": str(matrix.shape[0])}, {"label": "通过", "value": str(matrix.shape[1] - review_count)}, {"label": "待复核", "value": str(review_count)}], logs=logs, started_at=started_at, duration_ms=int((perf_counter() - started) * 1000), extra={"inputProfile": profile})


def main() -> int:
    p = argparse.ArgumentParser(); p.add_argument("--params", type=Path, required=True); p.add_argument("--output-dir", type=Path, required=True); a = p.parse_args()
    try: r = run(a.params.resolve(strict=True), a.output_dir.resolve()); print(json.dumps({"status": r["status"], "artifacts": len(r["artifacts"])}, ensure_ascii=False)); return 0
    except Exception as exc: print(json.dumps({"status": "failed", "error": str(exc)}, ensure_ascii=False), file=sys.stderr); return 1
if __name__ == "__main__": raise SystemExit(main())
