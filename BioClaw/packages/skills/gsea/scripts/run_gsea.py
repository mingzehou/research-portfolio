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
from enrichment_common import GENE_ALIASES, enrichment_score, load_gene_sets, normalize_gene, run_preranked_gsea

SKILL_ID, VERSION = "bioclaw.gsea", "1.0.0"
SCORE_ALIASES = {"score", "stat", "statistic", "metric", "rank", "ranking", "t", "tvalue", "wald", "waldstat", "wald_stat", "signedscore", "log2fc", "effect", "排序分数", "统计量", "得分"}
DEFAULTS = {
    "gmt_path": None, "gene_column": "auto", "score_column": "auto", "term_column": "auto", "description_column": "auto",
    "case_mode": "preserve", "min_size": 5, "max_size": 500, "permutations": 1000, "weight": 1.0,
    "seed": 20260823, "padj_threshold": 0.25, "top_n": 15, "header_row": "auto", "sheet_name": 0,
    "title": None, "figure_width": 12, "figure_height": 8, "font_scale": 0.9, "dpi": 300,
}


def resolve_gmt(params: dict, script_path: Path) -> Path:
    if params.get("gmt_path"):
        return Path(params["gmt_path"]).resolve(strict=True)
    bundled = script_path.parent.parent / "assets" / "example-pathways.gmt"
    if bundled.exists():
        return bundled.resolve()
    raise ValueError("请同时提供 GMT 基因集文件")


def load_ranking(path: Path, params: dict, warnings: list[str]) -> tuple[pd.Series, dict]:
    frame, profile = load_table(path, params, warnings)
    gene_col = resolve_column(frame, params["gene_column"], GENE_ALIASES)
    score_col = resolve_column(frame, params["score_column"], SCORE_ALIASES)
    genes = frame[gene_col].map(lambda value: normalize_gene(value, str(params["case_mode"])))
    scores = pd.to_numeric(frame[score_col], errors="coerce")
    data = pd.DataFrame({"gene": genes, "score": scores}).replace([np.inf, -np.inf], np.nan)
    invalid = data["gene"].eq("") | data["score"].isna()
    if invalid.any():
        warnings.append(f"已移除 {int(invalid.sum())} 条缺少基因 ID 或排序分数的记录")
    data = data.loc[~invalid].copy()
    duplicated = int(data["gene"].duplicated(keep=False).sum())
    if duplicated:
        data["abs_score"] = data["score"].abs()
        data = data.sort_values("abs_score", ascending=False).drop_duplicates("gene", keep="first")
        warnings.append(f"发现重复基因记录，已为每个基因保留绝对分数最大的记录（涉及 {duplicated} 行）")
    ranking = data.set_index("gene")["score"].sort_values(ascending=False)
    if len(ranking) < 20:
        raise ValueError("有效排序基因少于 20 个，无法稳定执行预排序 GSEA")
    if ranking.ge(0).all() or ranking.le(0).all():
        warnings.append("排序分数只有一个方向，负向或正向富集的解释会受到限制")
    if ranking.nunique() < max(10, int(len(ranking) * 0.1)):
        warnings.append("排序分数存在较多并列值，leading edge 的边界可能受排序顺序影响")
    profile.update({"geneColumn": str(gene_col), "scoreColumn": str(score_col), "rankedGenes": len(ranking), "duplicateRows": duplicated})
    return ranking, profile


def run(params_path: Path, output_dir: Path) -> dict:
    started_at, started = datetime.now(timezone.utc).isoformat(), perf_counter()
    params = DEFAULTS | json.loads(params_path.read_text(encoding="utf-8-sig"))
    output_dir.mkdir(parents=True, exist_ok=True)
    source = Path(params["input_path"]).resolve(strict=True)
    gmt_path = resolve_gmt(params, Path(__file__).resolve())
    warnings: list[str] = []
    logs = [log_entry("initialization", "运行已开始", f"已载入预排序 GSEA Skill v{VERSION}。")]
    ranking, ranking_profile = load_ranking(source, params, warnings)
    terms, gmt_profile, issues = load_gene_sets(gmt_path, params, warnings, str(params["case_mode"]))
    if issues:
        warnings.append(f"GMT 解析过程中记录 {len(issues)} 个格式处理事项，建议先运行 GMT 检查")
    result, stats = run_preranked_gsea(
        ranking, terms, int(params["min_size"]), int(params["max_size"]), int(params["permutations"]),
        float(params["weight"]), int(params["seed"]),
    )
    significant = result.loc[result["padj"].le(float(params["padj_threshold"]))].copy()
    positive = int((significant["NES"] > 0).sum())
    negative = int((significant["NES"] < 0).sum())
    logs += [
        log_entry("input", "排序列表已准备", f"使用 {stats['rankedGenes']} 个去重基因和 {stats['testedTerms']} 个可检验基因集。"),
        log_entry("statistics", "置换检验完成", f"每个条目执行 {stats['permutations']} 次固定种子基因集置换，并完成 BH 校正。"),
    ]

    top = pd.concat([result.nlargest(max(2, int(params["top_n"]) // 2), "NES"), result.nsmallest(max(2, int(params["top_n"]) // 2), "NES")]).drop_duplicates("term_id")
    top = top.sort_values("NES")
    best = result.iloc[0]
    best_members = set(terms[str(best["term_id"])]["genes"])
    es, running, _ = enrichment_score(ranking.index.to_numpy(dtype=str), ranking.to_numpy(dtype=float), best_members & set(ranking.index), float(params["weight"]))
    hits = np.fromiter((gene in best_members for gene in ranking.index), dtype=bool, count=len(ranking))
    sns.set_theme(style="whitegrid", font_scale=float(params["font_scale"]))
    fig, axes = plt.subplots(1, 2, figsize=(float(params["figure_width"]), float(params["figure_height"])), gridspec_kw={"width_ratios": [1, 1.45]})
    palette = ["#2166ac" if value < 0 else "#d94841" for value in top["NES"]]
    axes[0].barh(top["term_name"], top["NES"], color=palette, alpha=.88)
    axes[0].axvline(0, color="#75859a", lw=1)
    axes[0].set(xlabel="Normalized enrichment score", ylabel="", title="Top positive and negative sets")
    axes[1].plot(np.arange(len(running)), running, color="#1265e8", lw=2)
    axes[1].axhline(0, color="#75859a", lw=1)
    hit_positions = np.flatnonzero(hits)
    axes[1].vlines(hit_positions, ymin=min(float(running.min()), 0) * .1, ymax=max(float(running.max()), 0) * .1, color="#1c2f48", alpha=.35, lw=.6)
    axes[1].set(xlabel="Ranked gene position", ylabel="Running enrichment score", title=f"{best['term_name']}  ES={es:.3f}")
    fig.suptitle(params["title"] or "Preranked gene-set enrichment", x=.02, ha="left", fontsize=15, fontweight="bold")
    fig.tight_layout()
    images = []
    for ext, media in (("png", "image/png"), ("svg", "image/svg+xml"), ("pdf", "application/pdf")):
        path = output_dir / f"gsea.{ext}"
        fig.savefig(path, dpi=int(params["dpi"]) if ext == "png" else None, bbox_inches="tight")
        images.append(artifact(path, "image", f"GSEA {ext.upper()}", media))
    plt.close(fig)

    result_path = output_dir / "gsea_results.csv"
    significant_path = output_dir / "gsea_significant.csv"
    leading_path = output_dir / "gsea_leading_edge.csv"
    ranking_path = output_dir / "ranked_genes_used.csv"
    provenance_path = output_dir / "provenance.json"
    params_out = output_dir / "params.json"
    result.to_csv(result_path, index=False)
    significant.to_csv(significant_path, index=False)
    leading_rows = []
    for _, row in result.iterrows():
        leading_rows.extend({"term_id": row["term_id"], "term_name": row["term_name"], "gene": gene, "NES": row["NES"]} for gene in str(row["genes"]).split(";") if gene)
    pd.DataFrame(leading_rows, columns=["term_id", "term_name", "gene", "NES"]).to_csv(leading_path, index=False)
    ranking.rename("score").rename_axis("gene").reset_index().to_csv(ranking_path, index=False)
    provenance = {"method": "BioClaw preranked GSEA", "nullModel": "same-size random gene-set permutation", "multipleTesting": "Benjamini-Hochberg", "geneSetFile": gmt_path.name, **stats}
    write_json(provenance_path, provenance)
    write_json(params_out, {key: value for key, value in params.items() if key not in {"input_path", "gmt_path"}})
    logs.append(log_entry("completion", "运行成功完成", "GSEA 标准表、显著条目、leading edge、排序列表、图形和来源记录均已保存。"))
    artifacts = images + [
        artifact(result_path, "table", "GSEA 标准结果", "text/csv"), artifact(significant_path, "table", "显著基因集", "text/csv"),
        artifact(leading_path, "table", "Leading edge 成员", "text/csv"), artifact(ranking_path, "table", "实际排序列表", "text/csv"),
        artifact(provenance_path, "parameters", "统计与来源记录", "application/json"), artifact(params_out, "parameters", "有效参数", "application/json"),
    ]
    return finish_result(
        output_dir=output_dir, skill_id=SKILL_ID, version=VERSION, title="预排序 GSEA",
        input_summary={"name": source.name, "rankedGenes": len(ranking), "geneSetFile": gmt_path.name, "geneSets": len(terms)},
        parameters={key: value for key, value in params.items() if key not in {"input_path", "gmt_path"}}, warnings=warnings, artifacts=artifacts,
        views=[{"id": "preview", "label": "预览", "kind": "image", "artifact": "gsea.png"}, {"id": "data", "label": "数据", "kind": "table", "artifact": result_path.name, "table": dataframe_preview(result)}],
        summary=f"检验 {stats['testedTerms']} 个基因集，padj≤{params['padj_threshold']} 的条目 {len(significant)} 个（正向 {positive}，负向 {negative}）。",
        facts=[{"label": "排序基因", "value": str(len(ranking))}, {"label": "检验条目", "value": str(stats["testedTerms"])}, {"label": "正向显著", "value": str(positive)}, {"label": "负向显著", "value": str(negative)}],
        logs=logs, started_at=started_at, duration_ms=int((perf_counter() - started) * 1000),
        extra={"inputProfile": {"ranking": ranking_profile, "geneSets": gmt_profile}, "provenance": provenance, "downstream": {"standardEnrichmentTable": result_path.name, "leadingEdgeTable": leading_path.name, "compatibleSkills": ["bioclaw.enrichment", "bioclaw.enrichcompare", "bioclaw.enrichresult"]}},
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
