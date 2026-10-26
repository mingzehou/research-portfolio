#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

from bioclaw_skill_sdk import (
    artifact, dataframe_preview, finish_result, load_table, log_entry,
    numeric_series, resolve_column, resolve_palette, save_figure,
    setup_theme, write_json,
)

SKILL_ID = "bioclaw.chromomap"
VERSION = "1.0.0"
DEFAULTS = {
    "chromosome_column": "auto", "start_column": "auto", "end_column": "auto",
    "label_column": "auto", "group_column": "auto", "chromosome_length_column": "auto",
    "gff_feature_types": ["gene", "QTL", "region"], "palette": "bioclaw",
    "chromosome_color": "#dbe4ef", "title": None, "figure_width": 14,
    "figure_height": 8, "font_scale": 0.9, "dpi": 300, "marker_width": 2.2,
    "show_labels": True, "label_limit": 80, "show_coordinates": True,
    "show_legend": True, "header_row": "auto", "sheet_name": 0,
}


def natural_key(value: object) -> tuple:
    text = re.sub(r"^(chromosome|chr)", "", str(value).strip(), flags=re.I)
    return tuple(int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text))


def parse_attributes(text: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for token in text.strip().strip(";").split(";"):
        token = token.strip()
        if not token:
            continue
        if "=" in token:
            key, value = token.split("=", 1)
        elif " " in token:
            key, value = token.split(" ", 1)
        else:
            continue
        values[key.strip()] = value.strip().strip('"')
    return values


def read_gff(path: Path, feature_types: list[str]) -> tuple[pd.DataFrame, dict]:
    wanted = {item.lower() for item in feature_types}
    rows: list[dict] = []
    lengths: dict[str, int] = {}
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if raw.startswith("##sequence-region"):
            parts = raw.split()
            if len(parts) >= 4:
                lengths[parts[1]] = int(parts[3])
            continue
        if not raw or raw.startswith("#"):
            continue
        fields = raw.split("\t")
        if len(fields) < 9 or (wanted and fields[2].lower() not in wanted):
            continue
        attrs = parse_attributes(fields[8])
        label = attrs.get("Name") or attrs.get("gene") or attrs.get("locus_tag") or attrs.get("ID") or fields[2]
        rows.append({
            "chromosome": fields[0], "start": int(fields[3]), "end": int(fields[4]),
            "label": label, "group": fields[2], "chromosome_length": lengths.get(fields[0]),
        })
    data = pd.DataFrame(rows)
    if not data.empty and lengths:
        data["chromosome_length"] = data["chromosome"].map(lengths)
    return data, {"format": "gff", "layout": "gff", "adaptations": []}


def read_coordinates(source: Path, params: dict, warnings: list[str]) -> tuple[pd.DataFrame, dict]:
    if source.suffix.lower() in {".gff", ".gff3"}:
        data, profile = read_gff(source, params["gff_feature_types"])
        if data.empty:
            raise ValueError("GFF 中没有找到所选类型的特征，请检查 gff_feature_types")
        return data, profile

    frame, profile = load_table(source, params, warnings)
    chrom = resolve_column(frame, params["chromosome_column"], {"chromosome", "chrom", "chr", "seqid", "染色体"})
    start = resolve_column(frame, params["start_column"], {"start", "position", "pos", "bp", "begin", "起点", "位置"})
    end = resolve_column(frame, params["end_column"], {"end", "stop", "终点"}, required=False)
    label = resolve_column(frame, params["label_column"], {"label", "gene", "geneid", "name", "id", "qtl", "基因", "标签"}, required=False)
    group = resolve_column(frame, params["group_column"], {"group", "type", "category", "class", "trait", "分组", "类型", "性状"}, required=False)
    length = resolve_column(frame, params["chromosome_length_column"], {"chromosomelength", "chr_length", "length", "size", "染色体长度"}, required=False)
    starts = numeric_series(frame, start)
    ends = numeric_series(frame, end) if end else starts.copy()
    data = pd.DataFrame({
        "chromosome": frame[chrom].astype(str).str.strip(), "start": starts, "end": ends,
        "label": frame[label].astype(str).str.strip() if label else [f"Locus_{i + 1}" for i in range(len(frame))],
        "group": frame[group].astype(str).str.strip() if group else "Locus",
        "chromosome_length": numeric_series(frame, length, allow_missing=True) if length else np.nan,
    })
    return data, profile


def normalize(data: pd.DataFrame, warnings: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = data.dropna(subset=["chromosome", "start", "end"]).copy()
    data = data[data["chromosome"].str.len() > 0]
    if data.empty:
        raise ValueError("输入中没有可绘制的染色体坐标")
    if (data[["start", "end"]].to_numpy() < 0).any():
        raise ValueError("染色体坐标不能为负数")
    swap = data["start"] > data["end"]
    if swap.any():
        data.loc[swap, ["start", "end"]] = data.loc[swap, ["end", "start"]].to_numpy()
        warnings.append(f"已交换 {int(swap.sum())} 行起止位置颠倒的坐标")
    summaries: list[dict] = []
    inferred: list[str] = []
    for chrom, part in data.groupby("chromosome", sort=False):
        supplied = pd.to_numeric(part["chromosome_length"], errors="coerce").dropna()
        if len(supplied):
            length = float(supplied.max())
            if supplied.nunique() > 1:
                warnings.append(f"{chrom} 存在多个染色体长度，已使用最大值 {int(length)}")
        else:
            length = max(float(part["end"].max()) * 1.03, 1.0)
            inferred.append(str(chrom))
        if float(part["end"].max()) > length:
            raise ValueError(f"{chrom} 的区间终点超过染色体长度")
        data.loc[part.index, "chromosome_length"] = length
        summaries.append({"chromosome": chrom, "chromosome_length": int(round(length)), "loci": int(len(part)), "groups": int(part["group"].nunique())})
    if inferred:
        warnings.append("以下染色体缺少长度，已根据最大坐标推断：" + ", ".join(inferred))
    data["midpoint"] = (data["start"] + data["end"]) / 2
    data["relative_position"] = data["midpoint"] / data["chromosome_length"]
    return data, pd.DataFrame(summaries)


def plot_map(data: pd.DataFrame, summary: pd.DataFrame, params: dict, output_dir: Path) -> list[dict]:
    chromosomes = sorted(summary["chromosome"].astype(str), key=natural_key)
    groups = list(dict.fromkeys(data["group"].astype(str)))
    colors = dict(zip(groups, resolve_palette(params["palette"], len(groups))))
    setup_theme(params["font_scale"])
    width = max(float(params["figure_width"]), len(chromosomes) * 0.85)
    fig, ax = plt.subplots(figsize=(width, float(params["figure_height"])))
    body_width = 0.34
    labelled = 0
    for index, chrom in enumerate(chromosomes):
        part = data[data["chromosome"].astype(str) == chrom].sort_values("midpoint")
        length = float(part["chromosome_length"].iloc[0])
        ax.add_patch(FancyBboxPatch(
            (index - body_width / 2, 0), body_width, 1,
            boxstyle=f"round,pad=0,rounding_size={body_width / 2}",
            facecolor=params["chromosome_color"], edgecolor="#8da0b6", linewidth=1.0,
        ))
        for row_number, row in enumerate(part.itertuples()):
            y0, y1 = float(row.start) / length, float(row.end) / length
            y = float(row.midpoint) / length
            side = -1 if row_number % 2 == 0 else 1
            x0 = index + side * body_width / 2
            x1 = index + side * (body_width / 2 + 0.13)
            color = colors[str(row.group)]
            ax.plot([x0, x1], [y, y], color=color, linewidth=float(params["marker_width"]), solid_capstyle="round")
            if y1 - y0 > 0.004:
                ax.plot([x0, x0], [y0, y1], color=color, linewidth=max(2.0, float(params["marker_width"])))
            if params["show_labels"] and labelled < int(params["label_limit"]):
                ax.text(x1 + side * 0.025, y, str(row.label), ha="right" if side < 0 else "left", va="center", fontsize=7.2, color="#27364b")
                labelled += 1
        ax.text(index, -0.045, chrom, ha="center", va="top", fontsize=9, fontweight="bold")
        if params["show_coordinates"]:
            ax.text(index, -0.012, "0", ha="center", va="bottom", fontsize=6.5, color="#73839a")
            ax.text(index, 1.015, f"{length / 1_000_000:.1f} Mb", ha="center", va="top", fontsize=6.5, color="#73839a")
    ax.set_xlim(-0.8, len(chromosomes) - 0.2)
    ax.set_ylim(1.07, -0.08)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(params["title"] or "Genes and genomic intervals across chromosomes", loc="left", fontsize=15, fontweight="bold", pad=18)
    ax.text(0, 1.01, f"{len(data)} loci · {len(chromosomes)} chromosomes", transform=ax.transAxes, ha="left", va="bottom", color="#65758b", fontsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if params["show_legend"] and groups:
        handles = [Line2D([0], [0], color=colors[group], lw=4, label=group) for group in groups]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.045), ncol=min(5, len(groups)), frameon=False)
    fig.tight_layout()
    return save_figure(fig, output_dir, "chromomap", params["dpi"])


def run(params_path: Path, output_dir: Path) -> dict:
    started_at = datetime.now(timezone.utc).isoformat()
    started = perf_counter()
    params = DEFAULTS | json.loads(params_path.read_text(encoding="utf-8-sig"))
    output_dir.mkdir(parents=True, exist_ok=True)
    source = Path(params["input_path"]).resolve(strict=True)
    warnings: list[str] = []
    logs = [log_entry("initialization", "运行已开始", f"已载入染色体基因分布图 Skill v{VERSION}。")]
    data, profile = read_coordinates(source, params, warnings)
    logs.append(log_entry("input", "坐标读取完成", f"读取 {len(data)} 条候选区间。"))
    data, summary = normalize(data, warnings)
    logs.append(log_entry("validation", "染色体坐标检查完成", f"识别 {len(summary)} 条染色体和 {data['group'].nunique()} 个分组。"))
    images = plot_map(data, summary, params, output_dir)
    loci_path = output_dir / "normalized_loci.csv"
    summary_path = output_dir / "chromosome_summary.csv"
    effective_path = output_dir / "params.json"
    data.to_csv(loci_path, index=False)
    summary.to_csv(summary_path, index=False)
    effective = {key: value for key, value in params.items() if key != "input_path"}
    write_json(effective_path, effective)
    logs.extend([
        log_entry("plotting", "染色体布局完成", "已按各染色体自身长度定位全部区间并完成分组着色。"),
        log_entry("completion", "运行成功完成", "PNG、SVG、PDF、标准化坐标和染色体汇总均已保存。"),
    ])
    artifacts = images + [
        artifact(loci_path, "table", "标准化坐标", "text/csv"),
        artifact(summary_path, "table", "染色体汇总", "text/csv"),
        artifact(effective_path, "parameters", "有效参数", "application/json"),
    ]
    return finish_result(
        output_dir=output_dir, skill_id=SKILL_ID, version=VERSION, title="染色体基因分布图",
        input_summary={"name": source.name, "loci": len(data), "chromosomes": len(summary)},
        parameters=effective, warnings=warnings, artifacts=artifacts,
        views=[
            {"id": "preview", "label": "预览", "kind": "image", "artifact": "chromomap.png"},
            {"id": "loci", "label": "坐标", "kind": "table", "artifact": loci_path.name, "table": dataframe_preview(data)},
            {"id": "chromosomes", "label": "染色体", "kind": "table", "artifact": summary_path.name, "table": dataframe_preview(summary)},
        ],
        summary=f"在 {len(summary)} 条染色体上定位 {len(data)} 个基因或区间，包含 {data['group'].nunique()} 个分组。",
        facts=[
            {"label": "染色体数", "value": str(len(summary))},
            {"label": "区间数", "value": str(len(data))},
            {"label": "分组数", "value": str(data["group"].nunique())},
        ],
        logs=logs, started_at=started_at, duration_ms=int((perf_counter() - started) * 1000),
        extra={"inputProfile": profile},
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
    except Exception as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
