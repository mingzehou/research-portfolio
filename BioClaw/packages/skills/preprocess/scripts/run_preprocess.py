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

from bioclaw_skill_sdk import artifact, dataframe_preview, finish_result, log_entry, save_figure, setup_theme, write_json
from omics_common import impute_matrix, load_omics_matrix, normalize_matrix, pca_scores, transform_matrix

SKILL_ID, VERSION = "bioclaw.preprocess", "1.0.0"
DEFAULTS = {"orientation": "auto", "feature_column": "auto", "header_row": "auto", "sheet_name": 0, "max_missing_feature": 0.3, "min_variance": 0.0, "imputation": "feature_median", "normalization": "auto", "transform": "auto", "standardize": False, "title": None, "figure_width": 13, "figure_height": 9, "font_scale": 0.9, "dpi": 300}


def run(params_path: Path, output_dir: Path) -> dict:
    started_at, started = datetime.now(timezone.utc).isoformat(), perf_counter(); params = DEFAULTS | json.loads(params_path.read_text(encoding="utf-8-sig")); output_dir.mkdir(parents=True, exist_ok=True); source = Path(params["input_path"]).resolve(strict=True); warnings: list[str] = []; logs = [log_entry("initialization", "运行已开始", f"已载入组学矩阵预处理 Skill v{VERSION}。")]
    matrix, profile = load_omics_matrix(source, params, warnings, allow_missing=True, merge_duplicates=True); original = matrix.copy(); before_features = matrix.shape[0]
    missing_by_feature = matrix.isna().mean(axis=1); matrix = matrix.loc[missing_by_feature <= float(params["max_missing_feature"])].copy(); removed_missing = before_features - matrix.shape[0]
    if matrix.empty: raise ValueError("按缺失率过滤后没有剩余特征")
    matrix = impute_matrix(matrix, str(params["imputation"]))
    variance = matrix.var(axis=1, ddof=0); keep = variance > float(params["min_variance"]); removed_variance = int((~keep).sum()); matrix = matrix.loc[keep]
    if matrix.shape[0] < 2: raise ValueError("过滤后有效变异特征少于 2 个")
    finite = matrix.to_numpy(dtype=float); integer_like = float(np.isclose(finite, np.round(finite), atol=1e-8).mean()); q99 = float(np.quantile(finite, 0.99)); raw_like = float(finite.min()) >= 0 and integer_like > 0.9 and q99 > 50
    normalization = "total" if params["normalization"] == "auto" and raw_like else ("none" if params["normalization"] == "auto" else str(params["normalization"])); transform = "log2" if params["transform"] == "auto" and raw_like else ("none" if params["transform"] == "auto" else str(params["transform"]))
    processed = normalize_matrix(matrix, normalization); processed = transform_matrix(processed, transform)
    if bool(params["standardize"]): processed = transform_matrix(processed, "zscore")
    if processed.isna().any().any(): raise ValueError("预处理后仍存在缺失值，请更换填补或标准化策略")
    scores, explained = pca_scores(processed)

    setup_theme(params["font_scale"]); fig, axes = plt.subplots(2, 2, figsize=(float(params["figure_width"]), float(params["figure_height"])))
    axes[0, 0].hist(original.to_numpy().ravel()[np.isfinite(original.to_numpy().ravel())], bins=40, color="#7a8aa0", alpha=0.85); axes[0, 0].set_title("Before preprocessing", loc="left", fontweight="bold"); axes[0, 0].set_xlabel("Value")
    axes[0, 1].hist(processed.to_numpy().ravel(), bins=40, color="#1769e0", alpha=0.85); axes[0, 1].set_title("After preprocessing", loc="left", fontweight="bold"); axes[0, 1].set_xlabel("Value")
    before_total = original.fillna(0).sum(axis=0).reindex(processed.columns); after_total = processed.sum(axis=0); before_relative = before_total / before_total.median(); after_relative = after_total / after_total.median(); x = np.arange(len(processed.columns)); axes[1, 0].plot(x, before_relative, marker="o", label="Before", color="#7a8aa0"); axes[1, 0].plot(x, after_relative, marker="o", label="After", color="#14a98b"); axes[1, 0].axhline(1, color="#dfe6ef", linewidth=0.8); axes[1, 0].set_xticks(x, processed.columns, rotation=55, fontsize=7); axes[1, 0].set_title("Relative sample totals", loc="left", fontweight="bold"); axes[1, 0].set_ylabel("Relative to median"); axes[1, 0].legend(frameon=False)
    axes[1, 1].scatter(scores.PC1, scores.PC2, s=65, color="#1769e0", edgecolor="white"); axes[1, 1].axhline(0, color="#dfe6ef", linewidth=0.8); axes[1, 1].axvline(0, color="#dfe6ef", linewidth=0.8); axes[1, 1].set_xlabel(f"PC1 ({explained[0]:.1%})"); axes[1, 1].set_ylabel(f"PC2 ({explained[1]:.1%})"); axes[1, 1].set_title("Processed sample PCA", loc="left", fontweight="bold")
    fig.suptitle(params["title"] or "Omics matrix preprocessing", x=0.04, ha="left", fontsize=17, fontweight="bold"); fig.text(0.04, 0.94, f"impute: {params['imputation']} · normalize: {normalization} · transform: {transform}", color="#62748a"); fig.tight_layout(rect=(0.02, 0.02, 1, 0.92)); images = save_figure(fig, output_dir, "preprocessing", params["dpi"])
    matrix_path, report_path, scores_path, params_out = output_dir / "processed_matrix.csv", output_dir / "preprocessing_report.csv", output_dir / "sample_pca.csv", output_dir / "params.json"
    processed.to_csv(matrix_path, index=True, index_label="feature"); report = pd.DataFrame([{"input_features": before_features, "output_features": processed.shape[0], "samples": processed.shape[1], "removed_high_missing": removed_missing, "removed_low_variance": removed_variance, "imputation": params["imputation"], "normalization": normalization, "transform": transform, "standardized": bool(params["standardize"])}]); report.to_csv(report_path, index=False); scores.rename_axis("sample").reset_index().to_csv(scores_path, index=False); effective = {k: v for k, v in params.items() if k != "input_path"} | {"resolved_normalization": normalization, "resolved_transform": transform}; write_json(params_out, effective)
    logs += [log_entry("validation", "矩阵过滤完成", f"移除 {removed_missing} 个高缺失特征和 {removed_variance} 个低变异特征。"), log_entry("analysis", "预处理完成", f"执行 {params['imputation']} 填补、{normalization} 标准化和 {transform} 转换。"), log_entry("completion", "运行成功完成", "预处理矩阵、报告、PCA 坐标和图形已保存。")]
    artifacts = images + [artifact(matrix_path, "table", "预处理矩阵", "text/csv"), artifact(report_path, "table", "预处理报告", "text/csv"), artifact(scores_path, "table", "样本 PCA", "text/csv"), artifact(params_out, "parameters", "有效参数", "application/json")]
    return finish_result(output_dir=output_dir, skill_id=SKILL_ID, version=VERSION, title="组学矩阵预处理", input_summary={"name": source.name, "features": before_features, "samples": original.shape[1]}, parameters=effective, warnings=warnings, artifacts=artifacts, views=[{"id": "preview", "label": "预处理总览", "kind": "image", "artifact": "preprocessing.png"}, {"id": "matrix", "label": "处理后矩阵", "kind": "table", "artifact": matrix_path.name, "table": dataframe_preview(processed.rename_axis("feature").reset_index())}, {"id": "report", "label": "报告", "kind": "table", "artifact": report_path.name, "table": dataframe_preview(report)}], summary=f"矩阵由 {before_features} 个特征过滤至 {processed.shape[0]} 个；已执行 {normalization} 标准化和 {transform} 转换。", facts=[{"label": "输入特征", "value": str(before_features)}, {"label": "输出特征", "value": str(processed.shape[0])}, {"label": "标准化", "value": normalization}, {"label": "转换", "value": transform}], logs=logs, started_at=started_at, duration_ms=int((perf_counter() - started) * 1000), extra={"inputProfile": profile})


def main() -> int:
    p = argparse.ArgumentParser(); p.add_argument("--params", type=Path, required=True); p.add_argument("--output-dir", type=Path, required=True); a = p.parse_args()
    try: r = run(a.params.resolve(strict=True), a.output_dir.resolve()); print(json.dumps({"status": r["status"], "artifacts": len(r["artifacts"])}, ensure_ascii=False)); return 0
    except Exception as exc: print(json.dumps({"status": "failed", "error": str(exc)}, ensure_ascii=False), file=sys.stderr); return 1
if __name__ == "__main__": raise SystemExit(main())
