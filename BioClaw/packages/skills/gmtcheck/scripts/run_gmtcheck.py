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
import pandas as pd
import seaborn as sns

from bioclaw_skill_sdk import artifact, dataframe_preview, finish_result, log_entry, write_json
from enrichment_common import load_gene_sets, membership_table, write_gmt

SKILL_ID, VERSION = "bioclaw.gmtcheck", "1.0.0"
DEFAULTS = {
    "gene_set_format": "auto", "term_column": "auto", "description_column": "auto", "gene_column": "auto",
    "case_mode": "preserve", "min_size": 3, "max_size": 5000, "header_row": "auto", "sheet_name": 0,
    "title": None, "figure_width": 10, "figure_height": 7, "font_scale": 0.9, "dpi": 300,
}


def run(params_path: Path, output_dir: Path) -> dict:
    started_at, started = datetime.now(timezone.utc).isoformat(), perf_counter()
    params = DEFAULTS | json.loads(params_path.read_text(encoding="utf-8-sig"))
    output_dir.mkdir(parents=True, exist_ok=True)
    source = Path(params["input_path"]).resolve(strict=True)
    warnings: list[str] = []
    logs = [log_entry("initialization", "运行已开始", f"已载入基因集与 GMT 检查 Skill v{VERSION}。")]
    terms, profile, issues = load_gene_sets(source, params, warnings, str(params["case_mode"]))
    membership = membership_table(terms)
    summary = pd.DataFrame([
        {
            "term_id": item["term_id"], "term_name": item["description"], "set_size": len(item["genes"]),
            "recommended": int(params["min_size"]) <= len(item["genes"]) <= int(params["max_size"]),
        }
        for item in terms.values()
    ]).sort_values(["recommended", "set_size"], ascending=[False, False]).reset_index(drop=True)
    issue_frame = pd.DataFrame(issues, columns=["line", "level", "code", "detail"])
    unique_genes = int(membership["gene"].nunique())
    outside = int((~summary["recommended"]).sum())
    if outside:
        warnings.append(f"{outside} 个基因集位于建议大小 {params['min_size']}–{params['max_size']} 之外")
    if issues:
        errors = sum(item["level"] == "error" for item in issues)
        warnings.append(f"记录了 {len(issues)} 个格式处理事项，其中 {errors} 个无效行未进入标准结果")
    logs += [
        log_entry("parsing", "基因集解析完成", f"识别 {len(summary)} 个条目和 {unique_genes} 个唯一基因。"),
        log_entry("validation", "结构检查完成", f"问题记录 {len(issue_frame)} 条，建议大小范围外 {outside} 个。"),
    ]

    sns.set_theme(style="whitegrid", font_scale=float(params["font_scale"]))
    fig, axes = plt.subplots(1, 2, figsize=(float(params["figure_width"]), float(params["figure_height"])))
    sns.histplot(summary["set_size"], bins=min(20, max(5, len(summary))), color="#1265e8", edgecolor="white", ax=axes[0])
    axes[0].axvline(int(params["min_size"]), color="#e5901a", ls="--", lw=1.2, label="min size")
    axes[0].axvline(int(params["max_size"]), color="#d34b42", ls="--", lw=1.2, label="max size")
    axes[0].set(xlabel="Genes per set", ylabel="Gene sets", title="Gene-set size distribution")
    axes[0].legend(frameon=False)
    top = summary.nlargest(min(12, len(summary)), "set_size").sort_values("set_size")
    sns.barplot(data=top, x="set_size", y="term_name", hue="recommended", palette={True: "#1265e8", False: "#e5901a"}, legend=False, ax=axes[1])
    axes[1].set(xlabel="Genes", ylabel="", title="Largest gene sets")
    fig.suptitle(params["title"] or "Gene-set collection quality check", x=.02, ha="left", fontsize=15, fontweight="bold")
    fig.tight_layout()
    images = []
    for ext, media in (("png", "image/png"), ("svg", "image/svg+xml"), ("pdf", "application/pdf")):
        path = output_dir / f"gene_set_qc.{ext}"
        fig.savefig(path, dpi=int(params["dpi"]) if ext == "png" else None, bbox_inches="tight")
        images.append(artifact(path, "image", f"基因集检查 {ext.upper()}", media))
    plt.close(fig)

    gmt_path = output_dir / "cleaned_gene_sets.gmt"
    membership_path = output_dir / "gene_set_membership.csv"
    summary_path = output_dir / "gene_set_summary.csv"
    issues_path = output_dir / "gene_set_issues.csv"
    params_out = output_dir / "params.json"
    write_gmt(gmt_path, terms)
    membership.to_csv(membership_path, index=False)
    summary.to_csv(summary_path, index=False)
    issue_frame.to_csv(issues_path, index=False)
    write_json(params_out, {key: value for key, value in params.items() if key != "input_path"})
    logs.append(log_entry("completion", "运行成功完成", "标准 GMT、成员表、条目摘要、问题表、图形和参数均已保存。"))
    artifacts = images + [
        artifact(gmt_path, "table", "标准 GMT", "text/plain"),
        artifact(membership_path, "table", "条目—基因成员表", "text/csv"),
        artifact(summary_path, "table", "基因集摘要", "text/csv"),
        artifact(issues_path, "table", "格式问题记录", "text/csv"),
        artifact(params_out, "parameters", "有效参数", "application/json"),
    ]
    return finish_result(
        output_dir=output_dir, skill_id=SKILL_ID, version=VERSION, title="基因集与 GMT 检查",
        input_summary={"name": source.name, "geneSets": len(summary), "uniqueGenes": unique_genes, "format": profile.get("format")},
        parameters={key: value for key, value in params.items() if key != "input_path"}, warnings=warnings, artifacts=artifacts,
        views=[
            {"id": "preview", "label": "预览", "kind": "image", "artifact": "gene_set_qc.png"},
            {"id": "data", "label": "条目", "kind": "table", "artifact": summary_path.name, "table": dataframe_preview(summary)},
            {"id": "issues", "label": "问题", "kind": "table", "artifact": issues_path.name, "table": dataframe_preview(issue_frame)},
        ],
        summary=f"已整理 {len(summary)} 个基因集、{len(membership)} 条成员关系和 {unique_genes} 个唯一基因。",
        facts=[{"label": "基因集", "value": str(len(summary))}, {"label": "唯一基因", "value": str(unique_genes)}, {"label": "问题记录", "value": str(len(issue_frame))}, {"label": "建议大小外", "value": str(outside)}],
        logs=logs, started_at=started_at, duration_ms=int((perf_counter() - started) * 1000),
        extra={"inputProfile": profile, "downstream": {"cleanedGmt": gmt_path.name, "membershipTable": membership_path.name, "compatibleSkills": ["bioclaw.ora", "bioclaw.gsea"]}},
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
