#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
import numpy as np
import pandas as pd

from bioclaw_skill_sdk import (
    artifact, dataframe_preview, finish_result, load_table, log_entry,
    numeric_series, resolve_column, save_figure, setup_theme, write_json,
)

SKILL_ID = "bioclaw.snpdensity"
VERSION = "1.0.0"
DEFAULTS = {
    "chromosome_column": "auto", "position_column": "auto", "chromosome_length_column": "auto",
    "window_size": 5_000_000, "step_size": 5_000_000, "value_mode": "per_mb",
    "palette": "viridis", "title": None, "figure_width": 14, "figure_height": 7,
    "font_scale": 0.95, "dpi": 300, "show_colorbar": True, "show_grid": False,
    "header_row": "auto", "sheet_name": 0,
}


def natural_key(value: object) -> tuple:
    text = re.sub(r"^(chromosome|chr)", "", str(value).strip(), flags=re.I)
    return tuple(int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text))


def open_text(path: Path):
    return gzip.open(path, "rt", encoding="utf-8", errors="replace") if path.name.lower().endswith(".gz") else path.open("r", encoding="utf-8", errors="replace")


def read_vcf(path: Path) -> tuple[pd.DataFrame, dict, dict]:
    rows: list[tuple[str, int]] = []
    lengths: dict[str, int] = {}
    contig_pattern = re.compile(r"##contig=<(.+)>")
    pair_pattern = re.compile(r"([^=,]+)=([^,>]+)")
    with open_text(path) as handle:
        for line in handle:
            if line.startswith("##contig="):
                match = contig_pattern.match(line.strip())
                if match:
                    values = dict(pair_pattern.findall(match.group(1)))
                    if "ID" in values and values.get("length", "").isdigit():
                        lengths[values["ID"]] = int(values["length"])
                continue
            if not line or line.startswith("#"):
                continue
            fields = line.split("\t", 3)
            if len(fields) >= 2:
                try:
                    rows.append((fields[0].strip(), int(fields[1])))
                except ValueError:
                    continue
    frame = pd.DataFrame(rows, columns=["chromosome", "position"])
    if frame.empty:
        raise ValueError("VCF 中没有读取到有效的 CHROM 和 POS")
    frame["chromosome_length"] = frame["chromosome"].map(lengths)
    profile = {"format": "vcf", "layout": "vcf", "rows": len(frame), "contigsWithLength": len(lengths), "adaptations": ["仅读取 CHROM 与 POS，不载入基因型字段"]}
    return frame, lengths, profile


def read_variants(source: Path, params: dict, warnings: list[str]) -> tuple[pd.DataFrame, dict]:
    lower_name = source.name.lower()
    if lower_name.endswith(".vcf") or lower_name.endswith(".vcf.gz"):
        frame, _, profile = read_vcf(source)
        return frame, profile
    frame, profile = load_table(source, params, warnings)
    chromosome = resolve_column(frame, params["chromosome_column"], {"chromosome", "chrom", "chr", "seqid", "染色体"})
    position = resolve_column(frame, params["position_column"], {"position", "pos", "bp", "site", "start", "位置", "位点"})
    length = resolve_column(frame, params["chromosome_length_column"], {"chromosomelength", "chr_length", "length", "size", "染色体长度"}, required=False)
    result = pd.DataFrame({
        "chromosome": frame[chromosome].astype(str).str.strip(),
        "position": numeric_series(frame, position),
        "chromosome_length": numeric_series(frame, length, allow_missing=True) if length else np.nan,
    })
    return result, profile


def calculate_windows(variants: pd.DataFrame, params: dict, warnings: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    variants = variants.dropna(subset=["chromosome", "position"]).copy()
    variants = variants[variants["chromosome"].str.len() > 0]
    if variants.empty:
        raise ValueError("输入中没有有效的变异坐标")
    if (variants["position"] < 1).any():
        raise ValueError("变异位置必须为大于或等于 1 的 bp 坐标")
    window_size, step_size = int(params["window_size"]), int(params["step_size"])
    window_rows: list[dict] = []
    summaries: list[dict] = []
    inferred: list[str] = []
    for chromosome, part in variants.groupby("chromosome", sort=False):
        supplied = pd.to_numeric(part["chromosome_length"], errors="coerce").dropna()
        max_position = int(part["position"].max())
        if len(supplied):
            chromosome_length = int(supplied.max())
            if supplied.nunique() > 1:
                warnings.append(f"{chromosome} 存在多个染色体长度，已使用最大值 {chromosome_length}")
        else:
            chromosome_length = int(np.ceil(max_position / step_size) * step_size)
            inferred.append(str(chromosome))
        if max_position > chromosome_length:
            raise ValueError(f"{chromosome} 的变异位置超过染色体长度")
        positions = np.sort(part["position"].astype(np.int64).to_numpy())
        starts = np.arange(0, chromosome_length, step_size, dtype=np.int64)
        ends = np.minimum(starts + window_size, chromosome_length)
        left = np.searchsorted(positions, starts, side="left")
        right = np.searchsorted(positions, ends, side="left")
        counts = right - left
        spans = np.maximum(1, ends - starts)
        densities = counts / (spans / 1_000_000)
        for start, end, count, density in zip(starts, ends, counts, densities):
            window_rows.append({
                "chromosome": chromosome, "window_start": int(start), "window_end": int(end),
                "window_midpoint": int((start + end) // 2), "variant_count": int(count),
                "variants_per_mb": round(float(density), 6), "chromosome_length": chromosome_length,
            })
        summaries.append({
            "chromosome": chromosome, "chromosome_length": chromosome_length,
            "variants": len(part), "windows": len(starts),
            "mean_variants_per_mb": round(len(part) / (chromosome_length / 1_000_000), 6),
        })
    if inferred:
        warnings.append("以下染色体缺少长度，已补齐到覆盖最大变异位置的完整步长：" + ", ".join(inferred))
    windows = pd.DataFrame(window_rows)
    windows["display_value"] = windows["variant_count"] if params["value_mode"] == "count" else windows["variants_per_mb"]
    return windows, pd.DataFrame(summaries)


def resolve_cmap(name: str):
    if name == "bioclaw":
        return LinearSegmentedColormap.from_list("bioclaw_density", ["#edf5ff", "#80b9f2", "#075fe4", "#07357f"])
    return plt.get_cmap(name)


def plot_density(windows: pd.DataFrame, params: dict, output_dir: Path) -> list[dict]:
    chromosomes = sorted(windows["chromosome"].astype(str).unique(), key=natural_key)
    setup_theme(params["font_scale"])
    height = max(float(params["figure_height"]), 0.52 * len(chromosomes) + 2.5)
    fig, ax = plt.subplots(figsize=(float(params["figure_width"]), height))
    values = windows["display_value"].astype(float)
    vmax = float(values.max()) if len(values) else 1.0
    norm = Normalize(vmin=0, vmax=max(vmax, 1e-12))
    cmap = resolve_cmap(params["palette"])
    for row_index, chromosome in enumerate(chromosomes):
        part = windows[windows["chromosome"].astype(str) == chromosome]
        chromosome_length = float(part["chromosome_length"].iloc[0]) / 1_000_000
        ax.barh(row_index, chromosome_length, left=0, height=0.68, color="#edf1f6", edgecolor="#bac5d2", linewidth=0.6)
        for row in part.itertuples():
            left = float(row.window_start) / 1_000_000
            width = max(0.000001, float(row.window_end - row.window_start) / 1_000_000)
            ax.barh(row_index, width, left=left, height=0.68, color=cmap(norm(float(row.display_value))), edgecolor="none")
    ax.set_yticks(range(len(chromosomes)), chromosomes)
    ax.invert_yaxis()
    ax.set_xlabel("Genomic position (Mb)", fontweight="semibold")
    ax.set_ylabel("Chromosome", fontweight="semibold")
    ax.set_title(params["title"] or "SNP density across chromosomes", loc="left", fontsize=15, fontweight="bold", pad=18)
    ax.text(0, 1.01, f"{int(windows['variant_count'].sum())} variants · {len(chromosomes)} chromosomes · {int(params['window_size']):,} bp windows", transform=ax.transAxes, ha="left", va="bottom", fontsize=9, color="#65758b")
    if params["show_grid"]:
        ax.grid(True, axis="x", color="#e6ebf2", linewidth=0.8)
    else:
        ax.grid(False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    if params["show_colorbar"]:
        scalar = ScalarMappable(norm=norm, cmap=cmap)
        scalar.set_array([])
        label = "Variants per Mb" if params["value_mode"] == "per_mb" else "Variants per window"
        colorbar = fig.colorbar(scalar, ax=ax, pad=0.02, fraction=0.025)
        colorbar.set_label(label)
        colorbar.outline.set_visible(False)
    fig.tight_layout()
    return save_figure(fig, output_dir, "snpdensity", params["dpi"])


def run(params_path: Path, output_dir: Path) -> dict:
    started_at = datetime.now(timezone.utc).isoformat()
    started = perf_counter()
    params = DEFAULTS | json.loads(params_path.read_text(encoding="utf-8-sig"))
    if int(params["step_size"]) > int(params["window_size"]) * 10:
        raise ValueError("step_size 不能超过 window_size 的 10 倍")
    output_dir.mkdir(parents=True, exist_ok=True)
    source = Path(params["input_path"]).resolve(strict=True)
    warnings: list[str] = []
    logs = [log_entry("initialization", "运行已开始", f"已载入 SNP 密度图 Skill v{VERSION}。")]
    variants, profile = read_variants(source, params, warnings)
    logs.append(log_entry("input", "变异坐标读取完成", f"从 {profile.get('format', 'table')} 输入读取 {len(variants)} 个变异位点。"))
    windows, summary = calculate_windows(variants, params, warnings)
    logs.append(log_entry("analysis", "窗口统计完成", f"生成 {len(windows)} 个窗口，窗口大小 {int(params['window_size']):,} bp，步长 {int(params['step_size']):,} bp。"))
    images = plot_density(windows, params, output_dir)
    windows_path = output_dir / "snp_density_windows.csv"
    summary_path = output_dir / "chromosome_summary.csv"
    effective_path = output_dir / "params.json"
    windows.drop(columns=["display_value"]).to_csv(windows_path, index=False)
    summary.to_csv(summary_path, index=False)
    effective = {key: value for key, value in params.items() if key != "input_path"}
    write_json(effective_path, effective)
    logs.extend([
        log_entry("plotting", "密度图绘制完成", f"色带按 {params['value_mode']} 映射。"),
        log_entry("completion", "运行成功完成", "图形、窗口统计、染色体汇总和参数均已保存。"),
    ])
    artifacts = images + [
        artifact(windows_path, "table", "SNP 密度窗口", "text/csv"),
        artifact(summary_path, "table", "染色体汇总", "text/csv"),
        artifact(effective_path, "parameters", "有效参数", "application/json"),
    ]
    peak = windows.loc[windows["display_value"].idxmax()]
    return finish_result(
        output_dir=output_dir, skill_id=SKILL_ID, version=VERSION, title="SNP 密度图",
        input_summary={"name": source.name, "variants": len(variants), "chromosomes": len(summary)},
        parameters=effective, warnings=warnings, artifacts=artifacts,
        views=[
            {"id": "preview", "label": "预览", "kind": "image", "artifact": "snpdensity.png"},
            {"id": "windows", "label": "窗口", "kind": "table", "artifact": windows_path.name, "table": dataframe_preview(windows.drop(columns=["display_value"]))},
            {"id": "chromosomes", "label": "染色体", "kind": "table", "artifact": summary_path.name, "table": dataframe_preview(summary)},
        ],
        summary=f"对 {len(summary)} 条染色体的 {len(variants)} 个变异进行窗口统计，共得到 {len(windows)} 个密度窗口。",
        facts=[
            {"label": "变异位点", "value": str(len(variants))},
            {"label": "染色体数", "value": str(len(summary))},
            {"label": "窗口数", "value": str(len(windows))},
            {"label": "最高密度窗口", "value": f"{peak['chromosome']}:{int(peak['window_start']):,}-{int(peak['window_end']):,}"},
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
