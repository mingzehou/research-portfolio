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
from enrichment_common import load_gene_sets, read_gene_list, run_ora

SKILL_ID, VERSION = "bioclaw.ora", "1.0.0"
DEFAULTS = {
    "gmt_path": None, "background_path": None, "gene_column": "auto", "background_gene_column": "auto",
    "term_column": "auto", "description_column": "auto", "case_mode": "preserve", "min_size": 3,
    "max_size": 500, "padj_threshold": 0.05, "top_n": 15, "header_row": "auto", "sheet_name": 0,
    "title": None, "figure_width": 11, "figure_height": 8, "font_scale": 0.9, "dpi": 300,
}


def resolve_gmt(params: dict, script_path: Path) -> Path:
    value = params.get("gmt_path")
    if value:
        return Path(value).resolve(strict=True)
    bundled = script_path.parent.parent / "assets" / "example-pathways.gmt"
    if bundled.exists():
        return bundled.resolve()
    raise ValueError("请同时提供 GMT 基因集文件")


def run(params_path: Path, output_dir: Path) -> dict:
    started_at, started = datetime.now(timezone.utc).isoformat(), perf_counter()
    params = DEFAULTS | json.loads(params_path.read_text(encoding="utf-8-sig"))
    output_dir.mkdir(parents=True, exist_ok=True)
    source = Path(params["input_path"]).resolve(strict=True)
    gmt_path = resolve_gmt(params, Path(__file__).resolve())
    background_path = Path(params["background_path"]).resolve(strict=True) if params.get("background_path") else None
    warnings: list[str] = []
    logs = [log_entry("initialization", "运行已开始", f"已载入过度富集分析 Skill v{VERSION}。")]
    query, query_profile = read_gene_list(source, params, warnings, str(params["case_mode"]), "gene_column")
    terms, gmt_profile, issues = load_gene_sets(gmt_path, params, warnings, str(params["case_mode"]))
    background = None
    if background_path:
        background, background_profile = read_gene_list(background_path, params, warnings, str(params["case_mode"]), "background_gene_column")
    else:
        background_profile = {"source": "gene-set-union"}
        warnings.append("未提供实验背景，本次使用 GMT 全部成员的并集作为背景")
    result, stats = run_ora(query, terms, background, int(params["min_size"]), int(params["max_size"]))
    significant = result.loc[result["padj"].le(float(params["padj_threshold"])) & result["overlap_count"].gt(0)].copy()
    query_set = set(query)
    universe = set(background) if background is not None else set(gene for item in terms.values() for gene in item["genes"])
    unmatched = pd.DataFrame({"gene": sorted(query_set - universe), "reason": "not_in_background"})
    if issues:
        warnings.append(f"GMT 解析过程中记录 {len(issues)} 个格式处理事项，建议先运行 GMT 检查")
    logs += [
        log_entry("input", "输入匹配完成", f"目标基因 {len(query)} 个，进入背景 {stats['queryInUniverse']} 个，背景 {stats['universeSize']} 个。"),
        log_entry("statistics", "ORA 检验完成", f"对 {stats['testedTerms']} 个基因集执行右尾超几何检验和 BH 校正。"),
    ]

    plot = result.loc[result["overlap_count"].gt(0)].head(int(params["top_n"])).sort_values("fold_enrichment")
    if plot.empty:
        plot = result.head(int(params["top_n"])).sort_values("fold_enrichment")
    sns.set_theme(style="whitegrid", font_scale=float(params["font_scale"]))
    fig, axes = plt.subplots(1, 2, figsize=(float(params["figure_width"]), float(params["figure_height"])), gridspec_kw={"width_ratios": [1.6, 1]})
    colors = -np.log10(plot["padj"].clip(lower=1e-300))
    sizes = 55 + 240 * plot["overlap_count"] / max(float(plot["overlap_count"].max()), 1.0)
    scatter = axes[0].scatter(plot["fold_enrichment"], np.arange(len(plot)), s=sizes, c=colors, cmap="viridis", alpha=.9, edgecolor="white", linewidth=.7)
    axes[0].set_yticks(np.arange(len(plot)), plot["term_name"])
    axes[0].set(xlabel="Fold enrichment", ylabel="", title="Top over-represented gene sets")
    cbar = fig.colorbar(scatter, ax=axes[0], pad=.02)
    cbar.set_label("-log10(adjusted P)")
    counts = pd.Series({"Query input": stats["queryInput"], "In universe": stats["queryInUniverse"], "Outside": stats["queryOutsideUniverse"]})
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette=["#1265e8", "#18a57b", "#e5901a"], legend=False, ax=axes[1])
    axes[1].set(xlabel="", ylabel="Genes", title="Input coverage")
    axes[1].tick_params(axis="x", rotation=20)
    for index, value in enumerate(counts.values):
        axes[1].text(index, value, str(value), ha="center", va="bottom", fontsize=9)
    fig.suptitle(params["title"] or "Over-representation analysis", x=.02, ha="left", fontsize=15, fontweight="bold")
    fig.tight_layout()
    images = []
    for ext, media in (("png", "image/png"), ("svg", "image/svg+xml"), ("pdf", "application/pdf")):
        path = output_dir / f"ora.{ext}"
        fig.savefig(path, dpi=int(params["dpi"]) if ext == "png" else None, bbox_inches="tight")
        images.append(artifact(path, "image", f"ORA {ext.upper()}", media))
    plt.close(fig)

    result_path = output_dir / "ora_results.csv"
    significant_path = output_dir / "ora_significant.csv"
    unmatched_path = output_dir / "unmatched_query_genes.csv"
    provenance_path = output_dir / "provenance.json"
    params_out = output_dir / "params.json"
    result.to_csv(result_path, index=False)
    significant.to_csv(significant_path, index=False)
    unmatched.to_csv(unmatched_path, index=False)
    provenance = {
        "method": "right-tail hypergeometric test", "multipleTesting": "Benjamini-Hochberg",
        "geneSetFile": gmt_path.name, "geneSetFormat": gmt_profile.get("format"),
        "backgroundFile": background_path.name if background_path else None, **stats,
    }
    write_json(provenance_path, provenance)
    write_json(params_out, {key: value for key, value in params.items() if key not in {"input_path", "gmt_path", "background_path"}})
    logs.append(log_entry("completion", "运行成功完成", "标准富集表、显著条目、未匹配基因、来源记录、图形和参数均已保存。"))
    artifacts = images + [
        artifact(result_path, "table", "ORA 标准结果", "text/csv"),
        artifact(significant_path, "table", "显著富集条目", "text/csv"),
        artifact(unmatched_path, "table", "未匹配目标基因", "text/csv"),
        artifact(provenance_path, "parameters", "统计与来源记录", "application/json"),
        artifact(params_out, "parameters", "有效参数", "application/json"),
    ]
    return finish_result(
        output_dir=output_dir, skill_id=SKILL_ID, version=VERSION, title="过度富集分析 ORA",
        input_summary={"name": source.name, "queryGenes": len(query), "geneSetFile": gmt_path.name, "geneSets": len(terms), "background": stats["universeSource"]},
        parameters={key: value for key, value in params.items() if key not in {"input_path", "gmt_path", "background_path"}}, warnings=warnings, artifacts=artifacts,
        views=[{"id": "preview", "label": "预览", "kind": "image", "artifact": "ora.png"}, {"id": "data", "label": "数据", "kind": "table", "artifact": result_path.name, "table": dataframe_preview(result)}],
        summary=f"检验 {stats['testedTerms']} 个基因集，padj≤{params['padj_threshold']} 的显著条目 {len(significant)} 个。",
        facts=[{"label": "目标基因", "value": str(stats["queryInUniverse"])}, {"label": "背景基因", "value": str(stats["universeSize"])}, {"label": "检验条目", "value": str(stats["testedTerms"])}, {"label": "显著条目", "value": str(len(significant))}],
        logs=logs, started_at=started_at, duration_ms=int((perf_counter() - started) * 1000),
        extra={"inputProfile": {"query": query_profile, "geneSets": gmt_profile, "background": background_profile}, "provenance": provenance, "downstream": {"standardEnrichmentTable": result_path.name, "compatibleSkills": ["bioclaw.enrichment", "bioclaw.enrichcompare", "bioclaw.enrichresult"], "pathwayChordSource": "将 genes 列拆分为 term_id—gene 长表"}},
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
