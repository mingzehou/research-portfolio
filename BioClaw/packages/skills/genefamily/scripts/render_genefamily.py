#!/usr/bin/env python3
from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd
from Bio import Phylo

from bioclaw_skill_sdk import artifact, dataframe_preview, finish_result, log_entry, resolve_palette, save_figure, setup_theme, write_json

SKILL_ID = "bioclaw.genefamily"
VERSION = "1.0.0"
DEFAULTS = {
    "title": None, "palette": "bioclaw", "figure_width": 18, "row_height": 0.48,
    "font_scale": 0.85, "dpi": 300, "show_gene_labels": True,
    "show_motif_labels": True, "show_domain_labels": True, "show_legends": True,
    "tree_line_width": 1.15, "motif_height": 0.46, "domain_height": 0.5,
    "exon_height": 0.48, "panels": ["group", "motif", "domain", "structure"],
}
EXPECTED = {"tree.nwk", "genes.csv", "motifs.csv", "domains.csv", "structures.csv"}


def read_zip(source: Path):
    if source.suffix.lower() != ".zip":
        raise ValueError("基因家族综合图输入必须是 ZIP 数据包")
    with zipfile.ZipFile(source) as archive:
        names = {}
        for info in archive.infolist():
            base = Path(info.filename.replace("\\", "/")).name.lower()
            if not info.is_dir() and base in EXPECTED:
                if info.file_size > 50 * 1024 * 1024:
                    raise ValueError(f"{base} 超过 50 MB 的单文件限制")
                if base in names:
                    raise ValueError(f"ZIP 中存在多个 {base}")
                names[base] = info.filename
        missing = {"tree.nwk", "genes.csv"} - set(names)
        if missing:
            raise ValueError("ZIP 缺少必需文件：" + ", ".join(sorted(missing)))
        tree = Phylo.read(io.StringIO(archive.read(names["tree.nwk"]).decode("utf-8-sig")), "newick")
        tables = {name: pd.read_csv(io.BytesIO(archive.read(path))) for name, path in names.items() if name.endswith(".csv")}
    return tree, tables, sorted(names)


def require_columns(frame, filename, required):
    normalized = {str(column).strip().lower(): column for column in frame.columns}
    missing = required - set(normalized)
    if missing:
        raise ValueError(f"{filename} 缺少列：{', '.join(sorted(missing))}")
    return frame.rename(columns={original: key for key, original in normalized.items()}).copy()


def numeric_intervals(frame, filename, length_column=None):
    frame["gene_id"] = frame["gene_id"].astype(str).str.strip()
    for column in ["start", "end"] + ([length_column] if length_column else []):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame[["start", "end"]].isna().any().any():
        raise ValueError(f"{filename} 的 start/end 含非数值或缺失值")
    swap = frame["start"] > frame["end"]
    if swap.any():
        frame.loc[swap, ["start", "end"]] = frame.loc[swap, ["end", "start"]].to_numpy()
    if (frame[["start", "end"]].to_numpy() < 0).any():
        raise ValueError(f"{filename} 的坐标不能为负数")
    if length_column and (frame[length_column].isna().any() or (frame[length_column] <= 0).any() or (frame["end"] > frame[length_column]).any()):
        raise ValueError(f"{filename} 的区间必须位于 {length_column} 范围内")
    return frame


def validate_tables(tree, tables, warnings):
    genes = [str(item.name).strip() for item in tree.get_terminals()]
    if any(not gene for gene in genes) or len(set(genes)) != len(genes):
        raise ValueError("tree.nwk 的末端名称不能为空或重复")
    tables["genes.csv"] = require_columns(tables["genes.csv"], "genes.csv", {"gene_id", "group"})
    meta = tables["genes.csv"]
    meta["gene_id"] = meta["gene_id"].astype(str).str.strip()
    meta["group"] = meta["group"].fillna("Ungrouped").astype(str).str.strip().replace("", "Ungrouped")
    if meta["gene_id"].duplicated().any():
        raise ValueError("genes.csv 的 gene_id 不能重复")
    specifications = [
        ("motifs.csv", {"gene_id", "start", "end", "motif"}, None),
        ("domains.csv", {"gene_id", "start", "end", "domain", "protein_length"}, "protein_length"),
        ("structures.csv", {"gene_id", "start", "end", "feature", "gene_length"}, "gene_length"),
    ]
    for filename, required, length_column in specifications:
        if filename not in tables:
            warnings.append(f"ZIP 未提供 {filename}，对应面板将不显示")
            tables[filename] = pd.DataFrame(columns=sorted(required))
        else:
            tables[filename] = numeric_intervals(require_columns(tables[filename], filename, required), filename, length_column)
    tree_ids = set(genes)
    for filename, frame in tables.items():
        foreign = sorted(set(frame["gene_id"].astype(str)) - tree_ids)
        if foreign:
            warnings.append(f"{filename} 中 {len(foreign)} 个 ID 不在树中，已忽略：{', '.join(foreign[:8])}")
            tables[filename] = frame[frame["gene_id"].astype(str).isin(tree_ids)].copy()
    missing_meta = [gene for gene in genes if gene not in set(tables["genes.csv"]["gene_id"])]
    if missing_meta:
        warnings.append(f"{len(missing_meta)} 个树末端没有分组，已标记为 Ungrouped")
        tables["genes.csv"] = pd.concat([tables["genes.csv"], pd.DataFrame({"gene_id": missing_meta, "group": "Ungrouped"})], ignore_index=True)
    return genes, tables


def tree_coordinates(tree):
    depths = tree.depths()
    if not any(float(value) > 0 for value in depths.values()):
        depths = tree.depths(unit_branch_lengths=True)
    x = {clade: float(depth) for clade, depth in depths.items()}
    y = {terminal: float(index) for index, terminal in enumerate(tree.get_terminals())}
    for clade in reversed(list(tree.find_clades(order="level"))):
        if clade not in y:
            children = [y[child] for child in clade.clades if child in y]
            y[clade] = float(np.mean(children)) if children else 0.0
    return x, y, max(x.values()) or 1.0


def draw_tree(ax, tree, params):
    x, y, maximum = tree_coordinates(tree)
    for clade in tree.find_clades(order="preorder"):
        if clade.clades:
            child_y = [y[child] for child in clade.clades]
            ax.plot([x[clade], x[clade]], [min(child_y), max(child_y)], color="#53667e", lw=params["tree_line_width"])
            for child in clade.clades:
                ax.plot([x[clade], x[child]], [y[child], y[child]], color="#53667e", lw=params["tree_line_width"])
    if params["show_gene_labels"]:
        for terminal in tree.get_terminals():
            ax.text(x[terminal] + maximum * 0.035, y[terminal], terminal.name, va="center", fontsize=7.5, color="#1f2e43")
    ax.set_xlim(-maximum * 0.03, maximum * (1.48 if params["show_gene_labels"] else 1.08))
    ax.set_title("Phylogeny", loc="left", fontsize=10, fontweight="bold")


def draw_group(ax, genes, metadata, colors):
    mapping = dict(zip(metadata["gene_id"].astype(str), metadata["group"].astype(str)))
    for index, gene in enumerate(genes):
        ax.add_patch(Rectangle((0.12, index - 0.39), 0.76, 0.78, facecolor=colors[mapping.get(gene, "Ungrouped")], edgecolor="white", lw=0.5))
    ax.set_xlim(0, 1); ax.set_title("Group", loc="left", fontsize=10, fontweight="bold")


def lengths_by_gene(frame, genes, column=None):
    result = {}
    for gene in genes:
        part = frame[frame["gene_id"].astype(str) == gene]
        if part.empty:
            result[gene] = 1.0
        elif column:
            result[gene] = float(part[column].max())
        else:
            result[gene] = max(float(part["end"].max()) * 1.05, 1.0)
    return result


def draw_architecture(ax, genes, frame, label_column, length_column, palette, height, title, show_labels):
    categories = list(dict.fromkeys(frame[label_column].astype(str))) if not frame.empty else []
    colors = dict(zip(categories, palette[:len(categories)]))
    lengths = lengths_by_gene(frame, genes, length_column)
    maximum = max(lengths.values()) or 1.0
    for index, gene in enumerate(genes):
        ax.plot([0, lengths[gene]], [index, index], color="#aebac8", lw=1.2, zorder=1)
        for row in frame[frame["gene_id"].astype(str) == gene].itertuples():
            label = str(getattr(row, label_column)); start = float(row.start); end = float(row.end)
            ax.add_patch(Rectangle((start, index - height / 2), max(end - start, maximum * 0.0025), height, facecolor=colors[label], edgecolor="white", lw=0.45, zorder=2))
            if show_labels and end - start > maximum * 0.08:
                ax.text((start + end) / 2, index, label, ha="center", va="center", fontsize=5.7, color="#172334", clip_on=True)
    ax.set_xlim(0, maximum * 1.03); ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
    return colors


def draw_structure(ax, genes, frame, palette, height):
    categories = list(dict.fromkeys(frame["feature"].astype(str))) if not frame.empty else []
    colors = dict(zip(categories, palette[:len(categories)]))
    lengths = lengths_by_gene(frame, genes, "gene_length"); maximum = max(lengths.values()) or 1.0
    for index, gene in enumerate(genes):
        ax.plot([0, lengths[gene]], [index, index], color="#75879c", lw=1.2, zorder=1)
        for row in frame[frame["gene_id"].astype(str) == gene].itertuples():
            label = str(row.feature)
            ax.add_patch(Rectangle((float(row.start), index - height / 2), max(float(row.end) - float(row.start), maximum * 0.0025), height, facecolor=colors[label], edgecolor="white", lw=0.45, zorder=2))
    ax.set_xlim(0, maximum * 1.03); ax.set_title("Gene structure", loc="left", fontsize=10, fontweight="bold")
    return colors


def plot_family(tree, genes, tables, params, output_dir):
    setup_theme(params["font_scale"])
    panels = ["tree"] + [panel for panel in ["group", "motif", "domain", "structure"] if panel in params["panels"]]
    ratios = {"tree": 2.4, "group": 0.42, "motif": 2.1, "domain": 2.1, "structure": 2.4}
    height = max(6.5, 2.2 + len(genes) * float(params["row_height"]))
    fig, axes = plt.subplots(1, len(panels), figsize=(float(params["figure_width"]), height), sharey=True, gridspec_kw={"width_ratios": [ratios[p] for p in panels]})
    axes = [axes] if len(panels) == 1 else list(axes); axis_map = dict(zip(panels, axes))
    palette = resolve_palette(params["palette"], 20); legends = []
    draw_tree(axis_map["tree"], tree, params)
    if "group" in axis_map:
        groups = list(dict.fromkeys(tables["genes.csv"]["group"].astype(str))); colors = dict(zip(groups, palette[:len(groups)]))
        draw_group(axis_map["group"], genes, tables["genes.csv"], colors); legends.append(("Group", colors))
    if "motif" in axis_map:
        legends.append(("Motif", draw_architecture(axis_map["motif"], genes, tables["motifs.csv"], "motif", None, palette, float(params["motif_height"]), "Conserved motifs", params["show_motif_labels"])))
    if "domain" in axis_map:
        legends.append(("Domain", draw_architecture(axis_map["domain"], genes, tables["domains.csv"], "domain", "protein_length", palette[4:] + palette[:4], float(params["domain_height"]), "Protein domains", params["show_domain_labels"])))
    if "structure" in axis_map:
        legends.append(("Feature", draw_structure(axis_map["structure"], genes, tables["structures.csv"], ["#2f7ed8", "#79b7e8", "#8dd3c7", "#fdb462", "#b3de69"], float(params["exon_height"]))))
    for ax in axis_map.values():
        ax.set_ylim(len(genes) - 0.5, -0.5); ax.set_yticks([]); ax.tick_params(axis="x", labelsize=7, colors="#65758b")
        for side in ["top", "right", "left"]: ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#d2dbe6")
    fig.suptitle(params["title"] or "Gene family phylogeny and structure", x=0.02, y=0.995, ha="left", va="top", fontsize=15, fontweight="bold")
    fig.text(0.02, 0.966, f"{len(genes)} genes · aligned to phylogenetic terminal order", ha="left", va="top", color="#65758b", fontsize=9)
    if params["show_legends"]:
        handles = [Patch(facecolor=color, edgecolor="none", label=f"{prefix}: {label}") for prefix, mapping in legends for label, color in mapping.items()]
        if handles:
            fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.008), ncol=min(5, len(handles)), frameon=False, fontsize=7)
    fig.tight_layout(rect=(0.015, 0.07 if params["show_legends"] else 0.02, 0.995, 0.93))
    return save_figure(fig, output_dir, "genefamily", params["dpi"])


def run(params_path, output_dir):
    started_at = datetime.now(timezone.utc).isoformat(); started = perf_counter()
    params = DEFAULTS | json.loads(params_path.read_text(encoding="utf-8-sig")); output_dir.mkdir(parents=True, exist_ok=True)
    source = Path(params["input_path"]).resolve(strict=True); warnings = []
    logs = [log_entry("initialization", "运行已开始", f"已载入基因家族结构综合图 Skill v{VERSION}。")]
    tree, tables, package_files = read_zip(source); logs.append(log_entry("input", "数据包读取完成", "已安全读取：" + "、".join(package_files)))
    genes, tables = validate_tables(tree, tables, warnings); logs.append(log_entry("validation", "跨面板检查完成", f"树包含 {len(genes)} 个末端基因。"))
    images = plot_family(tree, genes, tables, params, output_dir)
    table_names = {"genes.csv": ("normalized_genes.csv", "基因分组"), "motifs.csv": ("normalized_motifs.csv", "保守基序"), "domains.csv": ("normalized_domains.csv", "蛋白结构域"), "structures.csv": ("normalized_structures.csv", "基因结构")}
    table_artifacts = []; views = [{"id": "preview", "label": "预览", "kind": "image", "artifact": "genefamily.png"}]
    for key, frame in tables.items():
        filename, label = table_names[key]; path = output_dir / filename; frame.to_csv(path, index=False)
        table_artifacts.append(artifact(path, "table", label, "text/csv")); views.append({"id": key.split(".")[0], "label": label, "kind": "table", "artifact": filename, "table": dataframe_preview(frame)})
    effective = {key: value for key, value in params.items() if key != "input_path"}; effective_path = output_dir / "params.json"; write_json(effective_path, effective)
    logs += [log_entry("plotting", "多面板对齐完成", "全部面板已按树末端顺序对齐。"), log_entry("completion", "运行成功完成", "图片、标准化表和来源记录均已保存。")]
    artifacts = images + table_artifacts + [artifact(effective_path, "parameters", "有效参数", "application/json")]
    group_count = int(tables["genes.csv"]["group"].nunique())
    return finish_result(output_dir=output_dir, skill_id=SKILL_ID, version=VERSION, title="基因家族结构综合图", input_summary={"name": source.name, "genes": len(genes), "files": package_files}, parameters=effective, warnings=warnings, artifacts=artifacts, views=views, summary=f"对齐展示 {len(genes)} 个基因、{group_count} 个亚家族、{len(tables['motifs.csv'])} 个 motif、{len(tables['domains.csv'])} 个结构域和 {len(tables['structures.csv'])} 个基因结构区间。", facts=[{"label": "基因数", "value": str(len(genes))}, {"label": "亚家族数", "value": str(group_count)}, {"label": "Motif 数", "value": str(len(tables["motifs.csv"]))}, {"label": "结构域数", "value": str(len(tables["domains.csv"]))}], logs=logs, started_at=started_at, duration_ms=int((perf_counter() - started) * 1000), extra={"packageFiles": package_files, "terminalOrder": genes})


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--params", type=Path, required=True); parser.add_argument("--output-dir", type=Path, required=True); args = parser.parse_args()
    try:
        result = run(args.params.resolve(strict=True), args.output_dir.resolve()); print(json.dumps({"status": result["status"], "artifacts": len(result["artifacts"])}, ensure_ascii=False)); return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, ensure_ascii=False), file=sys.stderr); return 1


if __name__ == "__main__":
    raise SystemExit(main())
