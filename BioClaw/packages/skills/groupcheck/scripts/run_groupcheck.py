#!/usr/bin/env python3
from __future__ import annotations

import argparse, json, re, sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from bioclaw_skill_sdk import artifact, dataframe_preview, finish_result, load_table, log_entry, resolve_column, save_figure, setup_theme, write_json

SKILL_ID, VERSION = "bioclaw.groupcheck", "1.0.0"
DEFAULTS = {"sample_column": "auto", "group_column": "auto", "batch_column": "auto", "min_group_size": 3, "header_row": "auto", "sheet_name": 0, "title": None, "figure_width": 11, "figure_height": 6.5, "font_scale": 0.9, "dpi": 300}


def run(params_path: Path, output_dir: Path) -> dict:
    started_at, started = datetime.now(timezone.utc).isoformat(), perf_counter(); params = DEFAULTS | json.loads(params_path.read_text(encoding="utf-8-sig")); output_dir.mkdir(parents=True, exist_ok=True)
    source = Path(params["input_path"]).resolve(strict=True); warnings: list[str] = []; logs = [log_entry("initialization", "运行已开始", f"已载入样本分组表校验 Skill v{VERSION}。")]
    frame, profile = load_table(source, params, warnings)
    sample_col = resolve_column(frame, params["sample_column"], {"sample", "sampleid", "samplename", "样本", "样本id", "样本名"})
    group_col = resolve_column(frame, params["group_column"], {"group", "condition", "treatment", "class", "分组", "组别", "处理"})
    batch_col = resolve_column(frame, params["batch_column"], {"batch", "block", "plate", "批次", "区组"}, required=False)
    cleaned = frame.copy(); cleaned[sample_col] = cleaned[sample_col].fillna("").astype(str).str.strip(); cleaned[group_col] = cleaned[group_col].fillna("").astype(str).str.strip()
    issues: list[dict] = []
    blank_sample = cleaned[sample_col].eq(""); blank_group = cleaned[group_col].eq("")
    for idx in cleaned.index[blank_sample]: issues.append({"row": int(idx) + 2, "sample": "", "severity": "error", "issue": "样本名为空", "detail": "填写唯一样本名"})
    for idx in cleaned.index[blank_group]: issues.append({"row": int(idx) + 2, "sample": cleaned.at[idx, sample_col], "severity": "error", "issue": "分组为空", "detail": "填写实验分组"})
    duplicates = cleaned.loc[~blank_sample, sample_col].duplicated(keep=False)
    duplicate_values = set(cleaned.loc[~blank_sample].loc[duplicates, sample_col])
    for sample in sorted(duplicate_values):
        groups = cleaned.loc[cleaned[sample_col] == sample, group_col].dropna().unique().tolist()
        detail = "同一样本对应多个分组" if len(groups) > 1 else "样本名重复"
        issues.append({"row": "multiple", "sample": sample, "severity": "error", "issue": detail, "detail": "保留一条可信记录并确保映射唯一"})
    valid = cleaned.loc[~blank_sample & ~blank_group].copy()
    group_summary = valid.groupby(group_col, dropna=False).agg(samples=(sample_col, "nunique"), rows=(sample_col, "size")).reset_index().rename(columns={group_col: "group"})
    for row in group_summary.itertuples():
        if row.samples < int(params["min_group_size"]): issues.append({"row": "group", "sample": "", "severity": "warning", "issue": f"分组 {row.group} 样本数不足", "detail": f"当前 {row.samples}，建议至少 {params['min_group_size']} 个生物学重复"})
    suspicious = valid[group_col].str.fullmatch(r"(?:na|nan|none|null|unknown|未分组)", case=False, na=False)
    for idx in valid.index[suspicious]: issues.append({"row": int(idx) + 2, "sample": valid.at[idx, sample_col], "severity": "warning", "issue": "分组名称疑似占位符", "detail": valid.at[idx, group_col]})
    issues_frame = pd.DataFrame(issues, columns=["row", "sample", "severity", "issue", "detail"])
    valid_unique = valid.drop_duplicates(sample_col, keep="first")

    setup_theme(params["font_scale"]); fig, axes = plt.subplots(1, 2, figsize=(float(params["figure_width"]), float(params["figure_height"])))
    colors = sns.color_palette("colorblind", max(len(group_summary), 1)); axes[0].bar(group_summary.group.astype(str), group_summary.samples, color=colors[:len(group_summary)]); axes[0].axhline(int(params["min_group_size"]), color="#d64c4c", linestyle="--", linewidth=1); axes[0].set_title("Samples per group", loc="left", fontweight="bold"); axes[0].set_ylabel("Unique samples"); axes[0].tick_params(axis="x", rotation=30)
    severity_counts = issues_frame.severity.value_counts().reindex(["error", "warning"], fill_value=0); axes[1].bar(["Errors", "Warnings"], severity_counts.values, color=["#d64c4c", "#e79c32"]); axes[1].set_title("Validation findings", loc="left", fontweight="bold"); axes[1].set_ylabel("Count")
    fig.suptitle(params["title"] or "Sample grouping validation", x=0.06, ha="left", fontsize=16, fontweight="bold"); fig.text(0.06, 0.91, f"{valid_unique.shape[0]} unique samples · {len(group_summary)} groups" + (f" · batch column: {batch_col}" if batch_col else ""), color="#62748a"); fig.tight_layout(rect=(0.03, 0.03, 1, 0.88)); images = save_figure(fig, output_dir, "group-validation", params["dpi"])
    clean_path, issues_path, summary_path, params_out = output_dir / "cleaned_groups.csv", output_dir / "validation_issues.csv", output_dir / "group_summary.csv", output_dir / "params.json"
    valid_unique.to_csv(clean_path, index=False); issues_frame.to_csv(issues_path, index=False); group_summary.to_csv(summary_path, index=False); effective = {k: v for k, v in params.items() if k != "input_path"}; write_json(params_out, effective)
    errors = int((issues_frame.severity == "error").sum()) if not issues_frame.empty else 0; warning_count = int((issues_frame.severity == "warning").sum()) if not issues_frame.empty else 0
    logs += [log_entry("validation", "分组映射校验完成", f"识别 {valid_unique.shape[0]} 个唯一样本和 {len(group_summary)} 个分组。"), log_entry("analysis", "问题清单已生成", f"发现 {errors} 个错误和 {warning_count} 个警告。"), log_entry("completion", "运行成功完成", "清洗后的分组表、问题清单与分组摘要已保存。")]
    artifacts = images + [artifact(clean_path, "table", "清洗后的分组表", "text/csv"), artifact(issues_path, "table", "校验问题", "text/csv"), artifact(summary_path, "table", "分组摘要", "text/csv"), artifact(params_out, "parameters", "有效参数", "application/json")]
    return finish_result(output_dir=output_dir, skill_id=SKILL_ID, version=VERSION, title="样本分组表校验", input_summary={"name": source.name, "rows": len(frame), "samples": valid_unique.shape[0]}, parameters=effective, warnings=warnings, artifacts=artifacts, views=[{"id": "preview", "label": "校验总览", "kind": "image", "artifact": "group-validation.png"}, {"id": "issues", "label": "问题", "kind": "table", "artifact": issues_path.name, "table": dataframe_preview(issues_frame)}, {"id": "groups", "label": "分组", "kind": "table", "artifact": summary_path.name, "table": dataframe_preview(group_summary)}], summary=f"校验 {valid_unique.shape[0]} 个唯一样本和 {len(group_summary)} 个分组；发现 {errors} 个错误、{warning_count} 个警告。", facts=[{"label": "唯一样本", "value": str(valid_unique.shape[0])}, {"label": "分组数", "value": str(len(group_summary))}, {"label": "错误", "value": str(errors)}, {"label": "警告", "value": str(warning_count)}], logs=logs, started_at=started_at, duration_ms=int((perf_counter() - started) * 1000), extra={"inputProfile": profile})


def main() -> int:
    p = argparse.ArgumentParser(); p.add_argument("--params", type=Path, required=True); p.add_argument("--output-dir", type=Path, required=True); a = p.parse_args()
    try: r = run(a.params.resolve(strict=True), a.output_dir.resolve()); print(json.dumps({"status": r["status"], "artifacts": len(r["artifacts"])}, ensure_ascii=False)); return 0
    except Exception as exc: print(json.dumps({"status": "failed", "error": str(exc)}, ensure_ascii=False), file=sys.stderr); return 1
if __name__ == "__main__": raise SystemExit(main())
