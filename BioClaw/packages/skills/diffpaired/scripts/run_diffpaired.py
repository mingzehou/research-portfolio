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
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import seaborn as sns

from bioclaw_skill_sdk import artifact, dataframe_preview, finish_result, log_entry, write_json
from differential_common import choose_groups, load_grouped_data, paired_test, safe_log2fc, standardized_result, volcano_coordinates

SKILL_ID, VERSION = "bioclaw.diffpaired", "1.0.0"
DEFAULTS = {
    "condition_a": "auto", "condition_b": "auto", "method": "paired_t", "padj_threshold": 0.05,
    "effect_threshold": 0.0, "pseudocount": None, "min_pairs": 3,
    "feature_column": "auto", "sample_column": "auto", "group_column": "auto", "value_column": "auto", "pair_column": "auto",
    "group_path": None, "group_sample_column": "auto", "group_table_column": "auto", "group_pair_column": "auto",
    "orientation": "auto", "header_row": "auto", "sheet_name": 0,
    "title": None, "figure_width": 11, "figure_height": 8, "font_scale": 0.9, "dpi": 300,
}


def run(params_path: Path, output_dir: Path) -> dict:
    started_at, started = datetime.now(timezone.utc).isoformat(), perf_counter()
    params = DEFAULTS | json.loads(params_path.read_text(encoding="utf-8-sig"))
    output_dir.mkdir(parents=True, exist_ok=True)
    source = Path(params["input_path"]).resolve(strict=True)
    warnings: list[str] = []
    logs = [log_entry("initialization", "运行已开始", f"已载入配对差异分析 Skill v{VERSION}。")]
    tidy, profile = load_grouped_data(source, params, warnings, require_pair=True)
    condition_a, condition_b = choose_groups(tidy["group"], params["condition_a"], params["condition_b"])
    tidy = tidy[tidy["group"].isin([condition_a, condition_b])].copy()
    rows, incomplete = [], 0
    for feature, part in tidy.groupby("feature", sort=False):
        pairs = part.pivot_table(index="pair", columns="group", values="value", aggfunc="mean")
        if condition_a not in pairs or condition_b not in pairs:
            complete = pairs.iloc[0:0]
        else:
            complete = pairs[[condition_a, condition_b]].dropna()
        if len(complete) < int(params["min_pairs"]):
            incomplete += 1
        left, right = complete.get(condition_a, pd.Series(dtype=float)).to_numpy(float), complete.get(condition_b, pd.Series(dtype=float)).to_numpy(float)
        differences = right - left
        statistic, pvalue, method = paired_test(differences, params["method"])
        dz = float(np.mean(differences) / np.std(differences, ddof=1)) if len(differences) > 1 and np.std(differences, ddof=1) > 1e-15 else np.nan
        rows.append({
            "feature": feature, "condition_a": condition_a, "condition_b": condition_b, "complete_pairs": len(complete),
            "mean_a": np.mean(left) if len(left) else np.nan, "mean_b": np.mean(right) if len(right) else np.nan,
            "mean_difference": np.mean(differences) if len(differences) else np.nan, "log2FC": safe_log2fc(left, right, params["pseudocount"]),
            "statistic": statistic, "pvalue": pvalue, "effect_size": dz, "effect_size_type": "Cohens_dz", "method": method,
        })
    raw = pd.DataFrame(rows)
    result = standardized_result(raw, comparison=f"{condition_b}_vs_{condition_a}_paired", padj_threshold=float(params["padj_threshold"]), effect_threshold=float(params["effect_threshold"]))
    if incomplete:
        warnings.append(f"{incomplete} 个特征的完整配对数低于 {params['min_pairs']}，请谨慎解释或补齐配对")
    significant = int(result.status.ne("Not significant").sum())
    logs.append(log_entry("pairing", "配对关系已核对", f"比较 {condition_b} 相对 {condition_a}；未配对观测按特征分别排除。"))

    plot = volcano_coordinates(result)
    sns.set_theme(style="whitegrid", font_scale=float(params["font_scale"]))
    fig, axes = plt.subplots(1, 2, figsize=(float(params["figure_width"]), float(params["figure_height"])))
    colors = {"Down": "#2166ac", "Not significant": "#b7c0cc", "Up": "#d94841"}
    sns.scatterplot(data=plot, x="estimate", y="minus_log10_padj", hue="status", hue_order=["Down", "Not significant", "Up"], palette=colors, s=38, alpha=.8, linewidth=0, legend=False, ax=axes[0])
    axes[0].set(xlabel="Paired effect estimate", ylabel="-log10(adjusted P)", title=params["title"] or f"{condition_b} vs {condition_a}")
    axes[0].legend(handles=[Line2D([0], [0], marker="o", linestyle="", color=colors[label], label=label, markersize=6) for label in ("Down", "Not significant", "Up")], title="Status", loc="upper left", frameon=True)
    top = result.sort_values("padj", na_position="last").head(18).sort_values("estimate")
    axes[1].barh(top.feature, top.estimate, color=["#d94841" if value > 0 else "#2166ac" for value in top.estimate])
    axes[1].axvline(0, color="#75859a", lw=1)
    axes[1].set(xlabel="Paired effect estimate", ylabel="", title="Top paired changes")
    fig.suptitle("Paired differential analysis", x=.02, ha="left", fontsize=15, fontweight="bold")
    fig.tight_layout()
    images = []
    for ext, media in (("png", "image/png"), ("svg", "image/svg+xml"), ("pdf", "application/pdf")):
        path = output_dir / f"paired_differential.{ext}"
        fig.savefig(path, dpi=int(params["dpi"]) if ext == "png" else None, bbox_inches="tight")
        images.append(artifact(path, "image", f"配对差异分析 {ext.upper()}", media))
    plt.close(fig)

    result_path, params_out = output_dir / "paired_differential_results.csv", output_dir / "params.json"
    result.to_csv(result_path, index=False)
    write_json(params_out, {key: value for key, value in params.items() if key not in {"input_path", "group_path"}})
    logs += [log_entry("statistics", "配对检验已完成", f"使用 {params['method']} 检验并进行 BH 校正；{significant} 个特征达到阈值。"), log_entry("completion", "运行成功完成", "标准配对差异表、图形、参数和日志均已保存。")]
    artifacts = images + [artifact(result_path, "table", "标准配对差异结果", "text/csv"), artifact(params_out, "parameters", "有效参数", "application/json")]
    return finish_result(
        output_dir=output_dir, skill_id=SKILL_ID, version=VERSION, title="配对差异分析",
        input_summary={"name": source.name, "features": int(tidy["feature"].nunique()), "pairs": int(tidy["pair"].nunique()), "conditions": [condition_a, condition_b]},
        parameters={key: value for key, value in params.items() if key not in {"input_path", "group_path"}}, warnings=warnings, artifacts=artifacts,
        views=[{"id": "preview", "label": "预览", "kind": "image", "artifact": "paired_differential.png"}, {"id": "data", "label": "数据", "kind": "table", "artifact": result_path.name, "table": dataframe_preview(result)}],
        summary=f"完成 {condition_b} 相对 {condition_a} 的配对差异分析，{significant} 个特征达到阈值。",
        facts=[{"label": "比较", "value": f"{condition_b} vs {condition_a}"}, {"label": "检验", "value": str(params["method"])}, {"label": "特征数", "value": str(len(result))}, {"label": "显著特征", "value": str(significant)}],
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
