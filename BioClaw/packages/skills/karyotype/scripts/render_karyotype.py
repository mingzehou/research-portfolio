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
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
import numpy as np
import pandas as pd

from bioclaw_skill_sdk import (
    artifact, dataframe_preview, finish_result, load_table, log_entry,
    numeric_series, resolve_column, save_figure, setup_theme, write_json,
)

SKILL_ID = "bioclaw.karyotype"
VERSION = "1.0.0"
DEFAULTS = {
    "chromosome_column": "auto", "chromosome_length_column": "auto",
    "centromere_start_column": "auto", "centromere_end_column": "auto",
    "band_start_column": "auto", "band_end_column": "auto",
    "band_label_column": "auto", "band_color_column": "auto",
    "chromosome_color": "#dbe6f2", "centromere_color": "#f2b84b",
    "outline_color": "#50657d", "title": None, "figure_width": 14,
    "figure_height": 8, "font_scale": 0.9, "dpi": 300,
    "chromosome_width": 0.42, "show_band_labels": False,
    "show_lengths": True, "show_legend": True,
    "header_row": "auto", "sheet_name": 0,
}


def natural_key(value: object) -> tuple:
    text = re.sub(r"^(chromosome|chr)", "", str(value).strip(), flags=re.I)
    return tuple(int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text))


def optional_numeric(frame: pd.DataFrame, column: str | None) -> pd.Series:
    if column is None:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    return numeric_series(frame, column, allow_missing=True)


def read_karyotype(source: Path, params: dict, warnings: list[str]) -> tuple[pd.DataFrame, dict]:
    frame, profile = load_table(source, params, warnings)
    chrom = resolve_column(frame, params["chromosome_column"], {"chromosome", "chrom", "chr", "染色体"})
    length = resolve_column(frame, params["chromosome_length_column"], {"chromosomelength", "chr_length", "length", "size", "染色体长度"})
    cen_start = resolve_column(frame, params["centromere_start_column"], {"centromerestart", "cen_start", "centromere_begin", "着丝粒起点"}, required=False)
    cen_end = resolve_column(frame, params["centromere_end_column"], {"centromereend", "cen_end", "centromere_stop", "着丝粒终点"}, required=False)
    band_start = resolve_column(frame, params["band_start_column"], {"bandstart", "band_start", "segment_start", "区带起点"}, required=False)
    band_end = resolve_column(frame, params["band_end_column"], {"bandend", "band_end", "segment_end", "区带终点"}, required=False)
    band_label = resolve_column(frame, params["band_label_column"], {"bandlabel", "band_label", "band", "label", "区带标签"}, required=False)
    band_color = resolve_column(frame, params["band_color_column"], {"bandcolor", "band_color", "color", "colour", "区带颜色"}, required=False)
    data = pd.DataFrame({
        "chromosome": frame[chrom].astype(str).str.strip(),
        "chromosome_length": numeric_series(frame, length),
        "centromere_start": optional_numeric(frame, cen_start),
        "centromere_end": optional_numeric(frame, cen_end),
        "band_start": optional_numeric(frame, band_start),
        "band_end": optional_numeric(frame, band_end),
        "band_label": frame[band_label].astype(str).str.strip() if band_label else "",
        "band_color": frame[band_color].astype(str).str.strip() if band_color else "",
    })
    return data, profile


def consistent_value(part: pd.DataFrame, column: str, chrom: str, warnings: list[str]) -> float:
    values = pd.to_numeric(part[column], errors="coerce").dropna().unique()
    if not len(values):
        return np.nan
    if len(values) > 1:
        spread = float(np.max(values) - np.min(values))
        if spread > max(1.0, abs(float(np.max(values))) * 1e-6):
            raise ValueError(f"{chrom} 的 {column} 存在不一致的重复值")
        warnings.append(f"{chrom} 的 {column} 存在轻微取整差异，已使用中位数")
    return float(np.median(values))


def normalize(data: pd.DataFrame, warnings: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = data.dropna(subset=["chromosome", "chromosome_length"]).copy()
    data = data[(data["chromosome"].str.len() > 0) & (data["chromosome_length"] > 0)]
    if data.empty:
        raise ValueError("输入中没有有效的染色体与长度")
    for start_col, end_col, label in [
        ("centromere_start", "centromere_end", "着丝粒"),
        ("band_start", "band_end", "区带"),
    ]:
        partial = data[start_col].notna() ^ data[end_col].notna()
        if partial.any():
            raise ValueError(f"{label}起点和终点必须同时提供")
        swap = data[start_col] > data[end_col]
        if swap.any():
            data.loc[swap, [start_col, end_col]] = data.loc[swap, [end_col, start_col]].to_numpy()
            warnings.append(f"已交换 {int(swap.sum())} 行颠倒的{label}起止坐标")
    summary_rows: list[dict] = []
    for chrom, part in data.groupby("chromosome", sort=False):
        length = consistent_value(part, "chromosome_length", str(chrom), warnings)
        cen_start = consistent_value(part, "centromere_start", str(chrom), warnings)
        cen_end = consistent_value(part, "centromere_end", str(chrom), warnings)
        for column in ["centromere_start", "centromere_end", "band_start", "band_end"]:
            values = pd.to_numeric(part[column], errors="coerce").dropna()
            if len(values) and ((values < 0).any() or (values > length).any()):
                raise ValueError(f"{chrom} 的 {column} 超出染色体范围 0–{int(length)}")
        data.loc[part.index, "chromosome_length"] = length
        summary_rows.append({
            "chromosome": chrom, "chromosome_length": int(round(length)),
            "centromere_start": None if np.isnan(cen_start) else int(round(cen_start)),
            "centromere_end": None if np.isnan(cen_end) else int(round(cen_end)),
            "bands": int((part["band_start"].notna() & part["band_end"].notna()).sum()),
        })
    if not data["centromere_start"].notna().any():
        warnings.append("输入未提供着丝粒坐标，已绘制无缢痕的染色体模式图")
    return data, pd.DataFrame(summary_rows)


def safe_color(value: object, fallback: str) -> str:
    text = str(value).strip()
    return text if re.fullmatch(r"#[0-9A-Fa-f]{6}", text) else fallback


def plot_karyotype(data: pd.DataFrame, summary: pd.DataFrame, params: dict, output_dir: Path) -> list[dict]:
    chromosomes = sorted(summary["chromosome"].astype(str), key=natural_key)
    setup_theme(params["font_scale"])
    width = max(float(params["figure_width"]), len(chromosomes) * 0.82)
    fig, ax = plt.subplots(figsize=(width, float(params["figure_height"])))
    max_length = float(summary["chromosome_length"].max())
    body_width = float(params["chromosome_width"])
    for index, chrom in enumerate(chromosomes):
        row = summary[summary["chromosome"].astype(str) == chrom].iloc[0]
        length = float(row["chromosome_length"])
        body = FancyBboxPatch(
            (index - body_width / 2, 0), body_width, length,
            boxstyle=f"round,pad=0,rounding_size={body_width / 2}",
            facecolor=params["chromosome_color"], edgecolor=params["outline_color"],
            linewidth=1.1, zorder=1,
        )
        ax.add_patch(body)
        part = data[data["chromosome"].astype(str) == chrom]
        for band in part.dropna(subset=["band_start", "band_end"]).itertuples():
            y = length - float(band.band_end)
            height = max(float(band.band_end) - float(band.band_start), length * 0.001)
            patch = Rectangle(
                (index - body_width / 2, y), body_width, height,
                facecolor=safe_color(band.band_color, params["chromosome_color"]),
                edgecolor="none", alpha=0.96, zorder=2,
            )
            patch.set_clip_path(body)
            ax.add_patch(patch)
            if params["show_band_labels"] and str(band.band_label).strip():
                ax.text(index + body_width / 2 + 0.06, y + height / 2, str(band.band_label), va="center", fontsize=6.4, color="#40526a")
        if pd.notna(row["centromere_start"]) and pd.notna(row["centromere_end"]):
            c_start, c_end = float(row["centromere_start"]), float(row["centromere_end"])
            y = length - c_end
            height = max(c_end - c_start, length * 0.006)
            cen = Rectangle((index - body_width / 2, y), body_width, height, facecolor=params["centromere_color"], edgecolor="none", zorder=3)
            cen.set_clip_path(body); ax.add_patch(cen)
            middle = y + height / 2
            notch = min(height * 0.32, max_length * 0.012)
            inset = body_width * 0.28
            ax.add_patch(Polygon([[index - body_width / 2 - 0.01, middle - notch], [index - body_width / 2 + inset, middle], [index - body_width / 2 - 0.01, middle + notch]], closed=True, facecolor="white", edgecolor="white", zorder=4))
            ax.add_patch(Polygon([[index + body_width / 2 + 0.01, middle - notch], [index + body_width / 2 - inset, middle], [index + body_width / 2 + 0.01, middle + notch]], closed=True, facecolor="white", edgecolor="white", zorder=4))
        ax.text(index, -max_length * 0.035, chrom, ha="center", va="top", fontsize=9, fontweight="bold")
        if params["show_lengths"]:
            ax.text(index, length + max_length * 0.018, f"{length / 1_000_000:.1f} Mb", ha="center", va="bottom", fontsize=6.8, color="#718197")
    ax.set_xlim(-0.7, len(chromosomes) - 0.3)
    ax.set_ylim(-max_length * 0.09, max_length * 1.1)
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(params["title"] or "Chromosome karyotype", loc="left", fontsize=15, fontweight="bold", pad=18)
    with_centromere = int(summary["centromere_start"].notna().sum())
    ax.text(0, 1.01, f"{len(chromosomes)} chromosomes · {with_centromere} centromeres · shared length scale", transform=ax.transAxes, ha="left", va="bottom", color="#65758b", fontsize=9)
    if params["show_legend"] and with_centromere:
        handles = [
            Line2D([0], [0], color=params["chromosome_color"], lw=8, label="Chromosome body"),
            Line2D([0], [0], color=params["centromere_color"], lw=8, label="Centromere"),
        ]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.035), ncol=2, frameon=False)
    fig.tight_layout()
    return save_figure(fig, output_dir, "karyotype", params["dpi"])


def run(params_path: Path, output_dir: Path) -> dict:
    started_at = datetime.now(timezone.utc).isoformat()
    started = perf_counter()
    params = DEFAULTS | json.loads(params_path.read_text(encoding="utf-8-sig"))
    output_dir.mkdir(parents=True, exist_ok=True)
    source = Path(params["input_path"]).resolve(strict=True)
    warnings: list[str] = []
    logs = [log_entry("initialization", "运行已开始", f"已载入染色体核型图 Skill v{VERSION}。")]
    data, profile = read_karyotype(source, params, warnings)
    logs.append(log_entry("input", "核型表读取完成", f"读取 {len(data)} 行染色体或区带记录。"))
    data, summary = normalize(data, warnings)
    logs.append(log_entry("validation", "坐标检查完成", f"识别 {len(summary)} 条染色体、{int(summary['centromere_start'].notna().sum())} 个着丝粒和 {int(summary['bands'].sum())} 个区带。"))
    images = plot_karyotype(data, summary, params, output_dir)
    normalized_path = output_dir / "normalized_karyotype.csv"
    summary_path = output_dir / "chromosome_summary.csv"
    params_path_out = output_dir / "params.json"
    data.to_csv(normalized_path, index=False)
    summary.to_csv(summary_path, index=False)
    effective = {key: value for key, value in params.items() if key != "input_path"}
    write_json(params_path_out, effective)
    logs.extend([
        log_entry("plotting", "共享尺度核型布局完成", "染色体高度、区带和着丝粒均已按真实坐标绘制。"),
        log_entry("completion", "运行成功完成", "PNG、SVG、PDF、标准化核型表和染色体汇总均已保存。"),
    ])
    artifacts = images + [
        artifact(normalized_path, "table", "标准化核型表", "text/csv"),
        artifact(summary_path, "table", "染色体汇总", "text/csv"),
        artifact(params_path_out, "parameters", "有效参数", "application/json"),
    ]
    return finish_result(
        output_dir=output_dir, skill_id=SKILL_ID, version=VERSION, title="染色体核型图",
        input_summary={"name": source.name, "rows": len(data), "chromosomes": len(summary)},
        parameters=effective, warnings=warnings, artifacts=artifacts,
        views=[
            {"id": "preview", "label": "预览", "kind": "image", "artifact": "karyotype.png"},
            {"id": "karyotype", "label": "核型数据", "kind": "table", "artifact": normalized_path.name, "table": dataframe_preview(data)},
            {"id": "chromosomes", "label": "染色体", "kind": "table", "artifact": summary_path.name, "table": dataframe_preview(summary)},
        ],
        summary=f"按共同长度尺度绘制 {len(summary)} 条染色体，包含 {int(summary['centromere_start'].notna().sum())} 个着丝粒和 {int(summary['bands'].sum())} 个区带。",
        facts=[
            {"label": "染色体数", "value": str(len(summary))},
            {"label": "着丝粒数", "value": str(int(summary["centromere_start"].notna().sum()))},
            {"label": "区带数", "value": str(int(summary["bands"].sum()))},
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
