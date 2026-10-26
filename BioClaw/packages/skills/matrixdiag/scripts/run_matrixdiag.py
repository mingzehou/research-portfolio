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

from bioclaw_skill_sdk import artifact, dataframe_preview, finish_result, log_entry, save_figure, setup_theme, write_json
from omics_common import groupwise_outlier_z, infer_groups, load_omics_matrix


SKILL_ID, VERSION = "bioclaw.matrixdiag", "1.0.0"
DEFAULTS = {
    "orientation": "auto", "feature_column": "auto", "header_row": "auto", "sheet_name": 0,
    "missing_warning": 0.05, "low_correlation": 0.75, "outlier_z": 3.5,
    "title": None, "figure_width": 13, "figure_height": 9, "font_scale": 0.9, "dpi": 300,
}


def add_issue(rows: list[dict], severity: str, item: str, value: str, advice: str) -> None:
    rows.append({"severity": severity, "item": item, "value": value, "recommendation": advice})


def run(params_path: Path, output_dir: Path) -> dict:
    started_at, started = datetime.now(timezone.utc).isoformat(), perf_counter()
    params = DEFAULTS | json.loads(params_path.read_text(encoding="utf-8-sig"))
    output_dir.mkdir(parents=True, exist_ok=True)
    source = Path(params["input_path"]).resolve(strict=True)
    warnings: list[str] = []
    logs = [log_entry("initialization", "运行已开始", f"已载入表达矩阵智能诊断 Skill v{VERSION}。")]
    matrix, profile = load_omics_matrix(source, params, warnings, allow_missing=True)

    values = matrix.to_numpy(dtype=float)
    missing_rate = float(np.isnan(values).mean())
    duplicate_features = int(matrix.index.duplicated(keep=False).sum())
    duplicate_samples = int(matrix.columns.duplicated(keep=False).sum())
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("矩阵没有可用数值")
    zero_rate = float((finite == 0).mean())
    negative_rate = float((finite < 0).mean())
    feature_variance = matrix.var(axis=1, skipna=True)
    constant_features = int((feature_variance.fillna(0) <= 1e-12).sum())
    integer_like = float(np.isclose(finite, np.round(finite), atol=1e-8).mean())
    q99 = float(np.nanquantile(finite, 0.99))
    scale_guess = "原始计数型" if negative_rate == 0 and integer_like > 0.9 and q99 > 50 else ("对数/标准化后" if q99 < 50 else "连续强度型")

    imputed = matrix.apply(lambda row: row.fillna(row.median()), axis=1).fillna(0)
    sample_totals = imputed.sum(axis=0)
    detected = (imputed > 0).sum(axis=0)
    sample_missing = matrix.isna().mean(axis=0)
    correlation = imputed.corr(method="spearman")
    groups = infer_groups(list(matrix.columns))
    median_correlation = pd.Series(index=matrix.columns, dtype=float)
    for sample in matrix.columns:
        peers = groups.index[(groups == groups[sample]) & (groups.index != sample)]
        if len(peers) < 2:
            peers = correlation.index[correlation.index != sample]
        median_correlation[sample] = correlation.loc[sample, peers].median() if len(peers) else 1.0
    sample_metrics = pd.DataFrame({
        "sample": matrix.columns, "total_signal": sample_totals.values,
        "detected_features": detected.values, "missing_rate": sample_missing.values,
        "median_spearman_correlation": median_correlation.reindex(matrix.columns).values,
    })
    sample_metrics["group"] = groups.reindex(matrix.columns).values
    sample_metrics["total_signal_robust_z"] = groupwise_outlier_z(sample_metrics.set_index("sample")["total_signal"], groups).reindex(sample_metrics["sample"]).values
    sample_metrics["flag"] = np.where(
        (sample_metrics.total_signal_robust_z.abs() > float(params["outlier_z"])) |
        (sample_metrics.median_spearman_correlation < float(params["low_correlation"])) |
        (sample_metrics.missing_rate > float(params["missing_warning"])), "review", "pass",
    )

    issues: list[dict] = []
    add_issue(issues, "error" if missing_rate > 0.2 else ("warning" if missing_rate > 0 else "pass"), "缺失值", f"{missing_rate:.2%}", "预处理时明确选择填补或过滤策略")
    add_issue(issues, "warning" if duplicate_features else "pass", "重复特征 ID", str(duplicate_features), "合并前确认重复 ID 的生物学含义")
    add_issue(issues, "error" if duplicate_samples else "pass", "重复样本名", str(duplicate_samples), "样本名必须唯一")
    add_issue(issues, "warning" if constant_features else "pass", "零方差特征", str(constant_features), "建模前移除无变异特征")
    flagged = int((sample_metrics.flag == "review").sum())
    add_issue(issues, "warning" if flagged else "pass", "需复核样本", str(flagged), "结合实验记录判断是否剔除，不自动删除")
    issues_frame = pd.DataFrame(issues)

    setup_theme(params["font_scale"])
    fig, axes = plt.subplots(2, 2, figsize=(float(params["figure_width"]), float(params["figure_height"])))
    colors = ["#e67e22" if flag == "review" else "#1769e0" for flag in sample_metrics.flag]
    axes[0, 0].bar(sample_metrics["sample"], sample_metrics.total_signal, color=colors)
    axes[0, 0].set_title("Sample total signal", loc="left", fontweight="bold")
    axes[0, 0].tick_params(axis="x", rotation=55, labelsize=7)
    sns.heatmap(correlation, cmap="vlag", vmin=-1, vmax=1, square=True, ax=axes[0, 1], cbar_kws={"label": "Spearman r"})
    axes[0, 1].set_title("Sample correlation", loc="left", fontweight="bold")
    axes[0, 1].tick_params(labelsize=6)
    axes[1, 0].hist(feature_variance.replace([np.inf, -np.inf], np.nan).dropna(), bins=30, color="#14a98b", edgecolor="white")
    axes[1, 0].set_title("Feature variance", loc="left", fontweight="bold")
    axes[1, 0].set_xlabel("Variance")
    axes[1, 1].bar(sample_metrics["sample"], sample_metrics.missing_rate * 100, color="#7a8aa0")
    axes[1, 1].axhline(float(params["missing_warning"]) * 100, color="#d64c4c", linestyle="--", linewidth=1)
    axes[1, 1].set_title("Missing values by sample", loc="left", fontweight="bold")
    axes[1, 1].set_ylabel("Missing (%)")
    axes[1, 1].tick_params(axis="x", rotation=55, labelsize=7)
    fig.suptitle(params["title"] or "Expression matrix diagnosis", x=0.04, ha="left", fontsize=17, fontweight="bold")
    scale_plot = {"原始计数型": "raw counts", "对数/标准化后": "log/normalized", "连续强度型": "continuous intensity"}.get(scale_guess, "unknown")
    fig.text(0.04, 0.94, f"{matrix.shape[0]} features · {matrix.shape[1]} samples · inferred scale: {scale_plot}", color="#62748a")
    fig.tight_layout(rect=(0.02, 0.02, 1, 0.92))
    images = save_figure(fig, output_dir, "matrix-diagnosis", params["dpi"])

    issues_path, samples_path, report_path, effective_path = output_dir / "diagnostic_issues.csv", output_dir / "sample_metrics.csv", output_dir / "diagnostic_report.json", output_dir / "params.json"
    issues_frame.to_csv(issues_path, index=False)
    sample_metrics.to_csv(samples_path, index=False)
    report = {"scaleGuess": scale_guess, "missingRate": missing_rate, "zeroRate": zero_rate, "negativeRate": negative_rate, "constantFeatures": constant_features, "flaggedSamples": flagged, "inputProfile": profile}
    write_json(report_path, report)
    effective = {k: v for k, v in params.items() if k != "input_path"}
    write_json(effective_path, effective)
    logs += [
        log_entry("validation", "矩阵结构识别完成", f"识别 {matrix.shape[0]} 个特征和 {matrix.shape[1]} 个样本，推断为{scale_guess}数据。"),
        log_entry("analysis", "质量指标计算完成", f"缺失率 {missing_rate:.2%}，标记 {flagged} 个待复核样本。"),
        log_entry("completion", "运行成功完成", "诊断图、问题清单、样本指标和机器可读报告已保存。"),
    ]
    artifacts = images + [artifact(issues_path, "table", "诊断问题", "text/csv"), artifact(samples_path, "table", "样本指标", "text/csv"), artifact(report_path, "other", "诊断报告", "application/json"), artifact(effective_path, "parameters", "有效参数", "application/json")]
    return finish_result(
        output_dir=output_dir, skill_id=SKILL_ID, version=VERSION, title="表达矩阵智能诊断",
        input_summary={"name": source.name, "features": matrix.shape[0], "samples": matrix.shape[1]}, parameters=effective,
        warnings=warnings, artifacts=artifacts,
        views=[{"id": "preview", "label": "诊断总览", "kind": "image", "artifact": "matrix-diagnosis.png"}, {"id": "issues", "label": "问题", "kind": "table", "artifact": issues_path.name, "table": dataframe_preview(issues_frame)}, {"id": "samples", "label": "样本", "kind": "table", "artifact": samples_path.name, "table": dataframe_preview(sample_metrics)}],
        summary=f"识别为{scale_guess}矩阵；缺失率 {missing_rate:.2%}，发现 {constant_features} 个零方差特征和 {flagged} 个待复核样本。",
        facts=[{"label": "矩阵规模", "value": f"{matrix.shape[0]} × {matrix.shape[1]}"}, {"label": "缺失率", "value": f"{missing_rate:.2%}"}, {"label": "数据尺度", "value": scale_guess}, {"label": "待复核样本", "value": str(flagged)}],
        logs=logs, started_at=started_at, duration_ms=int((perf_counter() - started) * 1000), extra={"inputProfile": profile},
    )


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--params", type=Path, required=True); parser.add_argument("--output-dir", type=Path, required=True); args = parser.parse_args()
    try:
        result = run(args.params.resolve(strict=True), args.output_dir.resolve()); print(json.dumps({"status": result["status"], "artifacts": len(result["artifacts"])}, ensure_ascii=False)); return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, ensure_ascii=False), file=sys.stderr); return 1


if __name__ == "__main__":
    raise SystemExit(main())
