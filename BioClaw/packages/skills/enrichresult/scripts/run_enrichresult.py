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

from bioclaw_skill_sdk import artifact, dataframe_preview, finish_result, load_table, log_entry, write_json
from enrichment_common import standardize_enrichment_table

SKILL_ID, VERSION = "bioclaw.enrichresult", "1.0.0"
DEFAULTS = {
    "term_id_column": "auto", "term_name_column": "auto", "pvalue_column": "auto", "padj_column": "auto",
    "ratio_column": "auto", "count_column": "auto", "set_size_column": "auto", "genes_column": "auto",
    "source_column": "auto", "comparison_column": "auto", "method_column": "auto", "effect_column": "auto",
    "source_name": None, "method_name": None, "padj_threshold": 0.05, "top_n": 20,
    "header_row": "auto", "sheet_name": 0, "title": None, "figure_width": 12, "figure_height": 8,
    "font_scale": 0.9, "dpi": 300,
}


def run(params_path: Path, output_dir: Path) -> dict:
    started_at, started = datetime.now(timezone.utc).isoformat(), perf_counter()
    params = DEFAULTS | json.loads(params_path.read_text(encoding="utf-8-sig"))
    output_dir.mkdir(parents=True, exist_ok=True)
    source = Path(params["input_path"]).resolve(strict=True)
    warnings: list[str] = []
    logs = [log_entry("initialization", "运行已开始", f"已载入富集结果整理 Skill v{VERSION}。")]
    frame, profile = load_table(source, params, warnings)
    result, mapping = standardize_enrichment_table(frame, params, warnings)
    significant = result.loc[result["padj"].le(float(params["padj_threshold"]))].copy()
    source_counts = result["source"].fillna("unspecified").astype(str).value_counts()
    method_counts = result["method"].fillna("unspecified").astype(str).value_counts()
    logs += [
        log_entry("mapping", "字段映射完成", "；".join(f"{key}={value or '无'}" for key, value in mapping.items())),
        log_entry("filtering", "显著性筛选完成", f"有效记录 {len(result)} 条，padj≤{params['padj_threshold']} 的记录 {len(significant)} 条。"),
    ]

    plot = result.head(int(params["top_n"])).copy().sort_values("padj", ascending=False)
    plot["minus_log10_padj"] = -np.log10(plot["padj"].clip(lower=1e-300))
    sns.set_theme(style="whitegrid", font_scale=float(params["font_scale"]))
    fig, axes = plt.subplots(1, 2, figsize=(float(params["figure_width"]), float(params["figure_height"])), gridspec_kw={"width_ratios": [1.55, 1]})
    sizes = pd.to_numeric(plot["overlap_count"], errors="coerce").fillna(1).clip(lower=1)
    sizes = 55 + 230 * sizes / max(float(sizes.max()), 1.0)
    ratio = pd.to_numeric(plot["gene_ratio"], errors="coerce")
    x_values = ratio if ratio.notna().any() else plot["effect"]
    x_label = "Gene ratio" if ratio.notna().any() else "Effect"
    scatter = axes[0].scatter(x_values, np.arange(len(plot)), s=sizes, c=plot["minus_log10_padj"], cmap="viridis", alpha=.9, edgecolor="white", linewidth=.7)
    axes[0].set_yticks(np.arange(len(plot)), plot["term_name"])
    axes[0].set(xlabel=x_label, ylabel="", title="Top standardized enrichment terms")
    cbar = fig.colorbar(scatter, ax=axes[0], pad=.02)
    cbar.set_label("-log10(adjusted P)")
    categories = pd.Series({"All": len(result), "Significant": len(significant), "Comparisons": result["comparison"].nunique(), "Sources": result["source"].nunique()})
    sns.barplot(x=categories.index, y=categories.values, hue=categories.index, palette=["#1265e8", "#18a57b", "#7c65c8", "#e5901a"], legend=False, ax=axes[1])
    axes[1].set(xlabel="", ylabel="Records", title="Standardization summary")
    axes[1].tick_params(axis="x", rotation=20)
    for index, value in enumerate(categories.values):
        axes[1].text(index, value, str(value), ha="center", va="bottom", fontsize=9)
    fig.suptitle(params["title"] or "Enrichment-result standardization", x=.02, ha="left", fontsize=15, fontweight="bold")
    fig.tight_layout()
    images = []
    for ext, media in (("png", "image/png"), ("svg", "image/svg+xml"), ("pdf", "application/pdf")):
        path = output_dir / f"standardized_enrichment.{ext}"
        fig.savefig(path, dpi=int(params["dpi"]) if ext == "png" else None, bbox_inches="tight")
        images.append(artifact(path, "image", f"富集结果概览 {ext.upper()}", media))
    plt.close(fig)

    result_path = output_dir / "standardized_enrichment_results.csv"
    significant_path = output_dir / "significant_enrichment_results.csv"
    mapping_path = output_dir / "column_mapping.json"
    chord_path = output_dir / "gene_pathway_long.csv"
    params_out = output_dir / "params.json"
    result.to_csv(result_path, index=False)
    significant.to_csv(significant_path, index=False)
    write_json(mapping_path, mapping)
    chord_rows = []
    for _, row in result.iterrows():
        chord_rows.extend({"gene": gene, "pathway": row["term_name"], "weight": row["effect"], "comparison": row["comparison"]} for gene in str(row["genes"]).split(";") if gene)
    pd.DataFrame(chord_rows, columns=["gene", "pathway", "weight", "comparison"]).to_csv(chord_path, index=False)
    write_json(params_out, {key: value for key, value in params.items() if key != "input_path"})
    logs.append(log_entry("completion", "运行成功完成", "标准富集表、显著条目、字段映射、基因—通路长表、图形和参数均已保存。"))
    artifacts = images + [
        artifact(result_path, "table", "标准富集结果", "text/csv"), artifact(significant_path, "table", "显著富集条目", "text/csv"),
        artifact(chord_path, "table", "基因—通路长表", "text/csv"), artifact(mapping_path, "parameters", "字段映射", "application/json"),
        artifact(params_out, "parameters", "有效参数", "application/json"),
    ]
    return finish_result(
        output_dir=output_dir, skill_id=SKILL_ID, version=VERSION, title="富集结果整理",
        input_summary={"name": source.name, "sourceRows": len(frame), "validRows": len(result), "columns": frame.shape[1]},
        parameters={key: value for key, value in params.items() if key != "input_path"}, warnings=warnings, artifacts=artifacts,
        views=[{"id": "preview", "label": "预览", "kind": "image", "artifact": "standardized_enrichment.png"}, {"id": "data", "label": "数据", "kind": "table", "artifact": result_path.name, "table": dataframe_preview(result)}],
        summary=f"已统一 {len(result)} 条富集记录，其中 padj≤{params['padj_threshold']} 的记录 {len(significant)} 条。",
        facts=[{"label": "有效记录", "value": str(len(result))}, {"label": "显著记录", "value": str(len(significant))}, {"label": "比较数", "value": str(result["comparison"].nunique())}, {"label": "来源数", "value": str(result["source"].nunique())}],
        logs=logs, started_at=started_at, duration_ms=int((perf_counter() - started) * 1000),
        extra={"inputProfile": profile, "columnMapping": mapping, "sourceSummary": source_counts.to_dict(), "methodSummary": method_counts.to_dict(), "downstream": {"standardEnrichmentTable": result_path.name, "genePathwayLongTable": chord_path.name, "compatibleSkills": ["bioclaw.enrichment", "bioclaw.enrichcompare", "bioclaw.pathwaychord"]}},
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
