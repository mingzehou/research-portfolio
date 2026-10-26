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

from bioclaw_skill_sdk import artifact, dataframe_preview, finish_result, load_table, log_entry, resolve_column, write_json
from differential_common import bh_adjust, volcano_coordinates

SKILL_ID, VERSION = "bioclaw.diffresult", "1.0.0"
DEFAULTS = {
    "feature_column": "auto", "effect_column": "auto", "pvalue_column": "auto", "padj_column": "auto", "comparison_column": "auto",
    "effect_scale": "auto", "padj_threshold": 0.05, "effect_threshold": 1.0, "drop_invalid": True,
    "header_row": "auto", "sheet_name": 0, "title": None, "figure_width": 11, "figure_height": 8, "font_scale": 0.9, "dpi": 300,
}


def run(params_path: Path, output_dir: Path) -> dict:
    started_at, started = datetime.now(timezone.utc).isoformat(), perf_counter()
    params = DEFAULTS | json.loads(params_path.read_text(encoding="utf-8-sig"))
    output_dir.mkdir(parents=True, exist_ok=True)
    source = Path(params["input_path"]).resolve(strict=True)
    warnings: list[str] = []
    logs = [log_entry("initialization", "运行已开始", f"已载入差异结果整理 Skill v{VERSION}。")]
    frame, profile = load_table(source, params, warnings)
    feature_col = resolve_column(frame, params["feature_column"], {"feature", "featureid", "gene", "geneid", "genesymbol", "symbol", "id", "protein", "proteinid", "metabolite", "基因", "特征"})
    effect_col = resolve_column(frame, params["effect_column"], {"log2foldchange", "log2fc", "logfc", "lfc", "foldchange", "fc", "effect", "estimate", "meandifference", "effectsize", "倍数变化", "差异倍数"})
    pvalue_col = resolve_column(frame, params["pvalue_column"], {"pvalue", "pval", "p", "p值"}, required=False)
    padj_col = resolve_column(frame, params["padj_column"], {"padj", "fdr", "qvalue", "adjustedpvalue", "adjpvalue", "校正p值"}, required=False)
    comparison_col = resolve_column(frame, params["comparison_column"], {"comparison", "contrast", "compare", "比较"}, required=False)
    if pvalue_col is None and padj_col is None:
        raise ValueError("至少需要 P 值或校正 P 值列")
    raw_effect = pd.to_numeric(frame[effect_col], errors="coerce")
    effect_scale = str(params["effect_scale"])
    normalized_name = "".join(ch for ch in effect_col.lower() if ch.isalnum())
    if effect_scale == "auto":
        effect_scale = "fold_change" if "foldchange" in normalized_name and "log" not in normalized_name else ("log2fc" if "log" in normalized_name else "estimate")
    if effect_scale == "fold_change":
        invalid_fc = raw_effect.le(0)
        if invalid_fc.any():
            warnings.append(f"{int(invalid_fc.sum())} 条非正 Fold Change 无法转换为 log2FC")
        estimate = np.log2(raw_effect.where(raw_effect.gt(0)))
        effect_type = "log2FC"
    else:
        estimate = raw_effect
        effect_type = "log2FC" if effect_scale == "log2fc" else "estimate"
    pvalue = pd.to_numeric(frame[pvalue_col], errors="coerce") if pvalue_col else pd.Series(np.nan, index=frame.index)
    padj = pd.to_numeric(frame[padj_col], errors="coerce") if padj_col else pd.Series(bh_adjust(pvalue), index=frame.index)
    if pvalue_col is None:
        pvalue = padj.copy()
        warnings.append("输入未包含原始 P 值，结果中的 pvalue 使用校正 P 值占位")
    invalid_probability = (~pvalue.between(0, 1) & pvalue.notna()) | (~padj.between(0, 1) & padj.notna())
    if invalid_probability.any():
        raise ValueError("显著性列包含 0–1 之外的数值")
    result = pd.DataFrame({
        "feature": frame[feature_col].fillna("").astype(str).str.strip(),
        "comparison": frame[comparison_col].fillna("unspecified").astype(str) if comparison_col else "unspecified",
        "estimate": estimate, "effect_type": effect_type,
        "log2FC": estimate if effect_type == "log2FC" else np.nan,
        "pvalue": pvalue, "padj": padj,
    })
    invalid = result.feature.eq("") | result.estimate.isna() | result.padj.isna()
    if invalid.any():
        warnings.append(f"发现 {int(invalid.sum())} 条缺少特征、效应或显著性的记录")
        if params["drop_invalid"]:
            result = result[~invalid].copy()
    result["status"] = "Not significant"
    significant = result.padj.le(float(params["padj_threshold"])) & result.estimate.abs().ge(float(params["effect_threshold"]))
    result.loc[significant & result.estimate.gt(0), "status"] = "Up"
    result.loc[significant & result.estimate.lt(0), "status"] = "Down"
    result = result.sort_values(["padj", "estimate"], ascending=[True, False], na_position="last").reset_index(drop=True)
    counts = result.status.value_counts().reindex(["Up", "Down", "Not significant"], fill_value=0)
    logs += [log_entry("mapping", "列映射已完成", f"特征={feature_col}，效应={effect_col}，P值={pvalue_col or '无'}，校正P值={padj_col or 'BH重新计算'}。"), log_entry("classification", "显著性分类已完成", f"上调 {counts['Up']}、下调 {counts['Down']}、非显著 {counts['Not significant']}。")]

    plot = volcano_coordinates(result)
    sns.set_theme(style="whitegrid", font_scale=float(params["font_scale"]))
    fig, axes = plt.subplots(1, 2, figsize=(float(params["figure_width"]), float(params["figure_height"])), gridspec_kw={"width_ratios": [1.45, 1]})
    colors = {"Down": "#2166ac", "Not significant": "#b7c0cc", "Up": "#d94841"}
    sns.scatterplot(data=plot, x="estimate", y="minus_log10_padj", hue="status", hue_order=["Down", "Not significant", "Up"], palette=colors, s=38, alpha=.8, linewidth=0, ax=axes[0])
    axes[0].axhline(-np.log10(float(params["padj_threshold"])), color="#75859a", ls="--", lw=1)
    axes[0].set(xlabel="Standardized effect estimate", ylabel="-log10(adjusted P)", title=params["title"] or "Standardized differential results")
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette=colors, legend=False, ax=axes[1])
    axes[1].set(xlabel="", ylabel="Features", title="Classification")
    for index, value in enumerate(counts.values):
        axes[1].text(index, value, str(value), ha="center", va="bottom", fontsize=9)
    fig.suptitle("Differential-result standardization", x=.02, ha="left", fontsize=15, fontweight="bold")
    fig.tight_layout()
    images = []
    for ext, media in (("png", "image/png"), ("svg", "image/svg+xml"), ("pdf", "application/pdf")):
        path = output_dir / f"standardized_differential.{ext}"
        fig.savefig(path, dpi=int(params["dpi"]) if ext == "png" else None, bbox_inches="tight")
        images.append(artifact(path, "image", f"差异结果概览 {ext.upper()}", media))
    plt.close(fig)

    result_path, up_path, down_path, params_out = output_dir / "standardized_differential_results.csv", output_dir / "up_features.csv", output_dir / "down_features.csv", output_dir / "params.json"
    result.to_csv(result_path, index=False)
    result.loc[result.status.eq("Up"), ["feature", "comparison", "estimate", "padj"]].to_csv(up_path, index=False)
    result.loc[result.status.eq("Down"), ["feature", "comparison", "estimate", "padj"]].to_csv(down_path, index=False)
    write_json(params_out, {key: value for key, value in params.items() if key != "input_path"})
    logs.append(log_entry("completion", "运行成功完成", "标准差异表、上下调列表、图形、参数和日志均已保存。"))
    artifacts = images + [artifact(result_path, "table", "标准差异结果", "text/csv"), artifact(up_path, "table", "上调特征列表", "text/csv"), artifact(down_path, "table", "下调特征列表", "text/csv"), artifact(params_out, "parameters", "有效参数", "application/json")]
    return finish_result(
        output_dir=output_dir, skill_id=SKILL_ID, version=VERSION, title="差异结果整理",
        input_summary={"name": source.name, "sourceRows": len(frame), "validRows": len(result), "columns": frame.shape[1]},
        parameters={key: value for key, value in params.items() if key != "input_path"}, warnings=warnings, artifacts=artifacts,
        views=[{"id": "preview", "label": "预览", "kind": "image", "artifact": "standardized_differential.png"}, {"id": "data", "label": "数据", "kind": "table", "artifact": result_path.name, "table": dataframe_preview(result)}],
        summary=f"已整理 {len(result)} 条差异记录：上调 {counts['Up']}、下调 {counts['Down']}、非显著 {counts['Not significant']}。",
        facts=[{"label": "有效记录", "value": str(len(result))}, {"label": "上调", "value": str(counts["Up"])}, {"label": "下调", "value": str(counts["Down"])}, {"label": "效应类型", "value": effect_type}],
        logs=logs, started_at=started_at, duration_ms=int((perf_counter() - started) * 1000),
        extra={"inputProfile": profile, "downstream": {"standardDifferentialTable": result_path.name, "upFeatures": up_path.name, "downFeatures": down_path.name, "compatibleSkills": ["bioclaw.volcano"], "suggestedNext": [{"skillId": "bioclaw.heatmap", "requires": "原始矩阵与 up/down 特征列表"}, {"skillId": "bioclaw.enrichment", "requires": "将 up/down 特征列表转换为目标物种所需的基因 ID"}]}},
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
