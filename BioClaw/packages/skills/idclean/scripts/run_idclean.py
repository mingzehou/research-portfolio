#!/usr/bin/env python3
from __future__ import annotations

import argparse, json, re, sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from bioclaw_skill_sdk import artifact, dataframe_preview, finish_result, load_table, log_entry, resolve_column, save_figure, setup_theme, write_json

SKILL_ID, VERSION = "bioclaw.idclean", "1.0.0"
DEFAULTS = {"id_column": "auto", "split_multiple": True, "remove_version": True, "case": "preserve", "deduplicate": True, "header_row": "auto", "sheet_name": 0, "title": None, "figure_width": 11, "figure_height": 6.5, "font_scale": 0.9, "dpi": 300}


def classify(identifier: str) -> str:
    upper = identifier.upper()
    if re.fullmatch(r"ENS[A-Z]*[GTP]\d+", upper): return "Ensembl"
    if re.fullmatch(r"(?:N[MRCP]|X[MRP]|Y[PR])_\d+", upper): return "RefSeq"
    if re.fullmatch(r"GO:\d{7}", upper): return "GO"
    if re.fullmatch(r"K\d{5}", upper): return "KEGG KO"
    if re.fullmatch(r"[A-NR-Z0-9][A-Z0-9]{5}(?:[A-Z0-9]{4})?", upper): return "UniProt-like"
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9_.:-]{1,40}", identifier): return "Symbol/generic"
    return "Invalid"


def clean_one(raw: str, params: dict) -> tuple[str, list[str]]:
    actions: list[str] = []; value = str(raw).strip().strip('"\'')
    collapsed = re.sub(r"\s+", "", value)
    if collapsed != value: actions.append("removed whitespace")
    value = collapsed
    if params["remove_version"] and re.search(r"\.\d+$", value): value = re.sub(r"\.\d+$", "", value); actions.append("removed version suffix")
    if params["case"] == "upper" and value != value.upper(): value = value.upper(); actions.append("uppercased")
    elif params["case"] == "lower" and value != value.lower(): value = value.lower(); actions.append("lowercased")
    return value, actions


def run(params_path: Path, output_dir: Path) -> dict:
    started_at, started = datetime.now(timezone.utc).isoformat(), perf_counter(); params = DEFAULTS | json.loads(params_path.read_text(encoding="utf-8-sig")); output_dir.mkdir(parents=True, exist_ok=True); source = Path(params["input_path"]).resolve(strict=True); warnings: list[str] = []; logs = [log_entry("initialization", "运行已开始", f"已载入基因与蛋白 ID 清洗 Skill v{VERSION}。")]
    frame, profile = load_table(source, params, warnings); id_col = resolve_column(frame, params["id_column"], {"id", "gene", "geneid", "protein", "proteinid", "accession", "symbol", "基因", "基因id", "蛋白", "蛋白id", "编号"})
    records: list[dict] = []
    for row_index, raw in frame[id_col].items():
        parts = re.split(r"[;,|]", str(raw)) if params["split_multiple"] else [str(raw)]
        for part in parts:
            cleaned, actions = clean_one(part, params); id_type = classify(cleaned) if cleaned else "Invalid"
            records.append({"source_row": int(row_index) + 2, "original_id": part, "clean_id": cleaned, "id_type": id_type, "valid": bool(cleaned and id_type != "Invalid"), "actions": "; ".join(actions) if actions else "unchanged"})
    mapping = pd.DataFrame(records); mapping["duplicate_after_cleaning"] = mapping.clean_id.duplicated(keep=False) & mapping.clean_id.ne("")
    valid = mapping.loc[mapping.valid].copy(); unique = valid.drop_duplicates("clean_id") if params["deduplicate"] else valid.copy(); invalid = mapping.loc[~mapping.valid].copy()
    modified = int((mapping.actions != "unchanged").sum()); duplicates = int(mapping.duplicate_after_cleaning.sum())
    type_counts = mapping.id_type.value_counts().rename_axis("id_type").reset_index(name="count")
    action_counts = pd.DataFrame({"status": ["Unchanged", "Modified", "Invalid", "Duplicate"], "count": [int((mapping.actions == "unchanged").sum()), modified, len(invalid), duplicates]})
    setup_theme(params["font_scale"]); fig, axes = plt.subplots(1, 2, figsize=(float(params["figure_width"]), float(params["figure_height"])))
    axes[0].barh(type_counts.id_type[::-1], type_counts["count"][::-1], color="#1769e0"); axes[0].set_title("Identifier types", loc="left", fontweight="bold"); axes[0].set_xlabel("Count")
    axes[1].bar(action_counts.status, action_counts["count"], color=["#14a98b", "#3f7ad6", "#d64c4c", "#e79c32"]); axes[1].set_title("Cleaning outcomes", loc="left", fontweight="bold"); axes[1].tick_params(axis="x", rotation=25)
    fig.suptitle(params["title"] or "Gene and protein ID cleaning", x=0.06, ha="left", fontsize=16, fontweight="bold"); fig.text(0.06, 0.91, f"{len(mapping)} parsed IDs · {len(unique)} unique valid IDs", color="#62748a"); fig.tight_layout(rect=(0.03, 0.03, 1, 0.88)); images = save_figure(fig, output_dir, "id-cleaning", params["dpi"])
    mapping_path, unique_path, invalid_path, params_out = output_dir / "id_mapping.csv", output_dir / "clean_unique_ids.csv", output_dir / "invalid_ids.csv", output_dir / "params.json"; mapping.to_csv(mapping_path, index=False); unique[["clean_id", "id_type"]].to_csv(unique_path, index=False); invalid.to_csv(invalid_path, index=False); effective = {k: v for k, v in params.items() if k != "input_path"}; write_json(params_out, effective)
    logs += [log_entry("validation", "ID 列解析完成", f"从 {id_col} 列解析 {len(mapping)} 个 ID。"), log_entry("analysis", "清洗与分类完成", f"修改 {modified} 个 ID，得到 {len(unique)} 个唯一有效 ID，{len(invalid)} 个无效 ID。"), log_entry("completion", "运行成功完成", "ID 映射、唯一 ID 与无效 ID 清单已保存。")]
    artifacts = images + [artifact(mapping_path, "table", "ID 映射", "text/csv"), artifact(unique_path, "table", "唯一有效 ID", "text/csv"), artifact(invalid_path, "table", "无效 ID", "text/csv"), artifact(params_out, "parameters", "有效参数", "application/json")]
    return finish_result(output_dir=output_dir, skill_id=SKILL_ID, version=VERSION, title="基因与蛋白 ID 清洗", input_summary={"name": source.name, "rows": len(frame), "parsedIds": len(mapping)}, parameters=effective, warnings=warnings, artifacts=artifacts, views=[{"id": "preview", "label": "清洗总览", "kind": "image", "artifact": "id-cleaning.png"}, {"id": "mapping", "label": "映射", "kind": "table", "artifact": mapping_path.name, "table": dataframe_preview(mapping)}, {"id": "invalid", "label": "无效 ID", "kind": "table", "artifact": invalid_path.name, "table": dataframe_preview(invalid)}], summary=f"解析 {len(mapping)} 个 ID，得到 {len(unique)} 个唯一有效 ID；修改 {modified} 个并标记 {len(invalid)} 个无效 ID。", facts=[{"label": "解析 ID", "value": str(len(mapping))}, {"label": "唯一有效 ID", "value": str(len(unique))}, {"label": "已修改", "value": str(modified)}, {"label": "无效 ID", "value": str(len(invalid))}], logs=logs, started_at=started_at, duration_ms=int((perf_counter() - started) * 1000), extra={"inputProfile": profile})


def main() -> int:
    p = argparse.ArgumentParser(); p.add_argument("--params", type=Path, required=True); p.add_argument("--output-dir", type=Path, required=True); a = p.parse_args()
    try: r = run(a.params.resolve(strict=True), a.output_dir.resolve()); print(json.dumps({"status": r["status"], "artifacts": len(r["artifacts"])}, ensure_ascii=False)); return 0
    except Exception as exc: print(json.dumps({"status": "failed", "error": str(exc)}, ensure_ascii=False), file=sys.stderr); return 1
if __name__ == "__main__": raise SystemExit(main())
