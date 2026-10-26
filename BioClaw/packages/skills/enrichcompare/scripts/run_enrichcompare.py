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

from bioclaw_skill_sdk import artifact, dataframe_preview, finish_result, load_table, log_entry, numeric_series, resolve_column, save_figure, setup_theme, write_json

SKILL_ID, VERSION = "bioclaw.enrichcompare", "1.1.0"
DEFAULTS = {"group_column": "auto", "term_column": "auto", "ratio_column": "auto", "count_column": "auto", "pvalue_column": "auto", "top_per_group": 8, "pvalue_cutoff": 0.05, "title": None, "figure_width": 14, "figure_height": 9, "font_scale": 0.9, "dpi": 300, "header_row": "auto", "sheet_name": 0}


def parse_ratio(value) -> float:
    text = str(value).strip()
    if "/" in text:
        left, right = text.split("/", 1); return float(left) / float(right)
    return float(text)


def run(params_path: Path, output_dir: Path) -> dict:
    started_at, started = datetime.now(timezone.utc).isoformat(), perf_counter(); params = DEFAULTS | json.loads(params_path.read_text(encoding="utf-8-sig")); output_dir.mkdir(parents=True, exist_ok=True); source = Path(params["input_path"]).resolve(strict=True); warnings: list[str] = []; logs = [log_entry("initialization", "运行已开始", f"已载入多组富集比较 Skill v{VERSION}。")]
    frame, profile = load_table(source, params, warnings); group_col = resolve_column(frame, params["group_column"], {"group", "cluster", "contrast", "condition", "comparison", "分组", "组别", "比较"}); term_col = resolve_column(frame, params["term_column"], {"term", "term_name", "termname", "description", "pathway", "name", "go", "条目", "通路", "描述"}); p_col = resolve_column(frame, params["pvalue_column"], {"padj", "p.adjust", "fdr", "qvalue", "pvalue", "p值", "校正p值"}); ratio_col = resolve_column(frame, params["ratio_column"], {"generatio", "gene_ratio", "ratio", "richfactor", "rich_factor", "富集比例"}, required=False); count_col = resolve_column(frame, params["count_column"], {"count", "genecount", "gene_count", "hits", "overlap_count", "overlapcount", "数量", "基因数"}, required=False)
    if ratio_col is None and count_col is None: raise ValueError("至少需要 GeneRatio、RichFactor 或 Count 列之一")
    data = pd.DataFrame({"group": frame[group_col].astype(str).str.strip(), "term": frame[term_col].astype(str).str.strip(), "pvalue": numeric_series(frame, p_col, allow_missing=True)})
    data["ratio"] = frame[ratio_col].map(parse_ratio) if ratio_col else numeric_series(frame, count_col, allow_missing=True); data["count"] = numeric_series(frame, count_col, allow_missing=True) if count_col else data["ratio"]
    valid = data.group.ne("") & data.term.ne("") & data.pvalue.gt(0) & data.pvalue.le(1) & data.ratio.ge(0) & data["count"].ge(0); ignored = int((~valid).sum()); data = data.loc[valid].copy()
    if ignored: warnings.append(f"忽略 {ignored} 行缺失或非法富集记录")
    if data.group.nunique() < 2: raise ValueError("多组富集比较至少需要两个分组")
    data = data.groupby(["group", "term"], as_index=False).agg(pvalue=("pvalue", "min"), ratio=("ratio", "max"), count=("count", "max")); data["score"] = -np.log10(data.pvalue.clip(lower=1e-300))
    selected_parts = []
    for group, subset in data.groupby("group", sort=False):
        significant = subset[subset.pvalue <= float(params["pvalue_cutoff"])]
        if significant.empty: significant = subset; warnings.append(f"{group} 没有达到阈值的条目，改为展示最显著条目")
        selected_parts.append(significant.nsmallest(int(params["top_per_group"]), "pvalue"))
    selected = pd.concat(selected_parts, ignore_index=True); top_terms = selected.groupby("term").score.max().nlargest(min(25, selected.term.nunique())).index.tolist(); plotted = data[data.term.isin(top_terms)].copy(); plotted["term"] = pd.Categorical(plotted.term, categories=top_terms[::-1], ordered=True); plotted = plotted.sort_values("term")
    matrix = data.pivot(index="term", columns="group", values="score").reindex(top_terms).fillna(0); group_summary = data.groupby("group").agg(terms=("term", "nunique"), significant_terms=("pvalue", lambda s: int((s <= float(params["pvalue_cutoff"])).sum())), best_pvalue=("pvalue", "min")).reset_index()

    setup_theme(params["font_scale"]); fig, axes = plt.subplots(1, 2, figsize=(float(params["figure_width"]), float(params["figure_height"])), gridspec_kw={"width_ratios": [1.45, 1]})
    groups = list(dict.fromkeys(plotted.group.tolist())); xmap = {g: i for i, g in enumerate(groups)}; ymap = {term: i for i, term in enumerate(top_terms[::-1])}; sizes = 45 + 280 * (plotted["count"] - plotted["count"].min()) / max(float(plotted["count"].max() - plotted["count"].min()), 1e-12); scatter = axes[0].scatter(plotted.group.map(xmap), plotted.term.astype(str).map(ymap), s=sizes, c=plotted.score, cmap="viridis", edgecolor="white", linewidth=0.7); axes[0].set_xticks(range(len(groups)), groups, rotation=30, ha="right"); axes[0].set_yticks(range(len(top_terms)), top_terms[::-1], fontsize=7); axes[0].set_title("Enriched terms across groups", loc="left", fontweight="bold"); fig.colorbar(scatter, ax=axes[0], pad=0.02, label=f"-log10({p_col})")
    sns.heatmap(matrix, cmap="YlGnBu", ax=axes[1], cbar_kws={"label": f"-log10({p_col})"}); axes[1].set_title("Significance matrix", loc="left", fontweight="bold"); axes[1].set_xlabel(""); axes[1].set_ylabel(""); axes[1].tick_params(axis="y", labelsize=6)
    fig.suptitle(params["title"] or "Multi-group enrichment comparison", x=0.04, ha="left", fontsize=17, fontweight="bold"); fig.text(0.04, 0.94, f"{data.group.nunique()} groups · {data.term.nunique()} unique terms · cutoff {params['pvalue_cutoff']}", color="#62748a"); fig.tight_layout(rect=(0.02, 0.02, 1, 0.92)); images = save_figure(fig, output_dir, "enrichment-comparison", params["dpi"])
    selected_path, matrix_path, summary_path, params_out = output_dir / "selected_enrichment_terms.csv", output_dir / "enrichment_score_matrix.csv", output_dir / "group_enrichment_summary.csv", output_dir / "params.json"; selected.to_csv(selected_path, index=False); matrix.to_csv(matrix_path, index=True, index_label="term"); group_summary.to_csv(summary_path, index=False); effective = {k: v for k, v in params.items() if k != "input_path"}; write_json(params_out, effective)
    logs += [log_entry("validation", "多组富集表检查完成", f"识别 {data.group.nunique()} 个组和 {data.term.nunique()} 个唯一条目。"), log_entry("analysis", "跨组比较完成", f"每组选择最多 {params['top_per_group']} 个条目，并构建统一显著性矩阵。"), log_entry("completion", "运行成功完成", "比较图、入选条目、显著性矩阵和分组摘要已保存。")]
    artifacts = images + [artifact(selected_path, "table", "入选富集条目", "text/csv"), artifact(matrix_path, "table", "富集显著性矩阵", "text/csv"), artifact(summary_path, "table", "分组富集摘要", "text/csv"), artifact(params_out, "parameters", "有效参数", "application/json")]
    return finish_result(output_dir=output_dir, skill_id=SKILL_ID, version=VERSION, title="多组富集比较", input_summary={"name": source.name, "rows": len(frame), "groups": data.group.nunique()}, parameters=effective, warnings=warnings, artifacts=artifacts, views=[{"id": "preview", "label": "比较总览", "kind": "image", "artifact": "enrichment-comparison.png"}, {"id": "terms", "label": "条目", "kind": "table", "artifact": selected_path.name, "table": dataframe_preview(selected)}, {"id": "groups", "label": "分组摘要", "kind": "table", "artifact": summary_path.name, "table": dataframe_preview(group_summary)}], summary=f"比较 {data.group.nunique()} 个组的 {data.term.nunique()} 个富集条目，构建统一气泡图和显著性矩阵。", facts=[{"label": "分组数", "value": str(data.group.nunique())}, {"label": "唯一条目", "value": str(data.term.nunique())}, {"label": "展示条目", "value": str(len(top_terms))}, {"label": "显著性列", "value": p_col}], logs=logs, started_at=started_at, duration_ms=int((perf_counter() - started) * 1000), extra={"inputProfile": profile})


def main() -> int:
    p = argparse.ArgumentParser(); p.add_argument("--params", type=Path, required=True); p.add_argument("--output-dir", type=Path, required=True); a = p.parse_args()
    try: r = run(a.params.resolve(strict=True), a.output_dir.resolve()); print(json.dumps({"status": r["status"], "artifacts": len(r["artifacts"])}, ensure_ascii=False)); return 0
    except Exception as exc: print(json.dumps({"status": "failed", "error": str(exc)}, ensure_ascii=False), file=sys.stderr); return 1
if __name__ == "__main__": raise SystemExit(main())
