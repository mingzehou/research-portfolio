"""Shared gene-set parsing, enrichment statistics and result normalization."""

from __future__ import annotations

import math
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from bioclaw_skill_sdk import load_table, resolve_column


GENE_ALIASES = {
    "gene", "genes", "geneid", "geneids", "symbol", "feature", "featureid",
    "id", "protein", "proteinid", "基因", "基因id", "基因编号", "特征",
}
TERM_ID_ALIASES = {
    "termid", "id", "goid", "pathwayid", "categoryid", "ontologyid",
    "条目id", "通路id", "功能id",
}
TERM_NAME_ALIASES = {
    "term", "termname", "description", "pathway", "name", "category",
    "ontology", "条目", "描述", "通路", "功能",
}
PVALUE_ALIASES = {"pvalue", "pval", "p", "p.value", "p值"}
PADJ_ALIASES = {
    "padj", "p.adjust", "p_adjust", "adjustedpvalue", "adjpvalue", "fdr",
    "qvalue", "q.value", "校正p值", "调整p值",
}
RATIO_ALIASES = {"generatio", "gene_ratio", "ratio", "richfactor", "rich_factor", "富集比例"}
COUNT_ALIASES = {"count", "genecount", "gene_count", "hits", "overlapcount", "基因数", "数量"}
SET_SIZE_ALIASES = {"setsize", "set_size", "termsize", "pathwaysize", "基因集大小"}
GENES_ALIASES = {"geneid", "geneids", "genes", "coreenrichment", "leadingedge", "overlapgenes", "命中基因"}
SOURCE_ALIASES = {"source", "database", "ontology", "category", "数据库", "来源"}
GROUP_ALIASES = {"group", "comparison", "contrast", "cluster", "组别", "比较"}
METHOD_ALIASES = {"method", "analysis", "test", "方法"}
EFFECT_ALIASES = {"nes", "enrichmentscore", "es", "foldenrichment", "oddsratio", "effect", "效应"}


def normalized(value: Any) -> str:
    return re.sub(r"[\s_.\-/\\]+", "", str(value).strip().lower())


def normalize_gene(value: Any, case_mode: str = "preserve") -> str:
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return ""
    if case_mode == "upper":
        return text.upper()
    if case_mode == "lower":
        return text.lower()
    return text


def split_gene_tokens(value: Any) -> list[str]:
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return []
    return [part.strip() for part in re.split(r"[;,|/\s]+", text) if part.strip()]


def deduplicate(values: Iterable[str]) -> list[str]:
    return list(OrderedDict((value, None) for value in values if value).keys())


def read_text_lines(path: Path) -> list[str]:
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return path.read_text(encoding=encoding).splitlines()
        except UnicodeDecodeError:
            continue
    raise ValueError(f"无法识别文本编码：{path.name}")


def parse_gmt(path: Path, case_mode: str = "preserve") -> tuple[OrderedDict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Parse GMT into ordered term records and retain row-level diagnostics."""
    terms: OrderedDict[str, dict[str, Any]] = OrderedDict()
    issues: list[dict[str, Any]] = []
    for line_number, raw in enumerate(read_text_lines(path), start=1):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        fields = raw.rstrip("\r\n").split("\t")
        if len(fields) < 3:
            issues.append({"line": line_number, "level": "error", "code": "too_few_fields", "detail": "GMT 行少于 3 列"})
            continue
        term_id = fields[0].strip()
        description = fields[1].strip()
        genes = [normalize_gene(value, case_mode) for value in fields[2:]]
        empty_count = sum(not gene for gene in genes)
        genes = [gene for gene in genes if gene]
        unique_genes = deduplicate(genes)
        if not term_id:
            issues.append({"line": line_number, "level": "error", "code": "empty_term", "detail": "条目 ID 为空"})
            continue
        if empty_count:
            issues.append({"line": line_number, "level": "warning", "code": "empty_gene", "detail": f"忽略 {empty_count} 个空基因 ID"})
        if len(unique_genes) < len(genes):
            issues.append({"line": line_number, "level": "warning", "code": "duplicate_gene", "detail": f"移除 {len(genes) - len(unique_genes)} 个重复基因 ID"})
        if not unique_genes:
            issues.append({"line": line_number, "level": "error", "code": "empty_gene_set", "detail": "基因集没有有效成员"})
            continue
        if term_id in terms:
            existing = terms[term_id]
            existing["genes"] = deduplicate(existing["genes"] + unique_genes)
            if not existing["description"] and description:
                existing["description"] = description
            issues.append({"line": line_number, "level": "warning", "code": "duplicate_term", "detail": f"重复条目 {term_id} 已合并"})
        else:
            terms[term_id] = {"term_id": term_id, "description": description or term_id, "genes": unique_genes, "source_line": line_number}
    if not terms:
        raise ValueError("GMT 中没有可用的基因集")
    return terms, issues


def parse_long_gene_sets(path: Path, params: dict[str, Any], warnings: list[str], case_mode: str = "preserve") -> tuple[OrderedDict[str, dict[str, Any]], dict[str, Any]]:
    frame, profile = load_table(path, params, warnings)
    term_col = resolve_column(frame, params.get("term_column", "auto"), TERM_ID_ALIASES | TERM_NAME_ALIASES)
    gene_col = resolve_column(frame, params.get("gene_column", "auto"), GENE_ALIASES)
    description_col = resolve_column(frame, params.get("description_column", "auto"), TERM_NAME_ALIASES, required=False)
    terms: OrderedDict[str, dict[str, Any]] = OrderedDict()
    for _, row in frame.iterrows():
        term_id = str(row[term_col]).strip()
        if not term_id or term_id.lower() in {"nan", "none", "null"}:
            continue
        description = str(row[description_col]).strip() if description_col else term_id
        genes = [normalize_gene(value, case_mode) for value in split_gene_tokens(row[gene_col])]
        genes = [gene for gene in genes if gene]
        if term_id not in terms:
            terms[term_id] = {"term_id": term_id, "description": description if description and description.lower() != "nan" else term_id, "genes": [], "source_line": None}
        terms[term_id]["genes"] = deduplicate(terms[term_id]["genes"] + genes)
    terms = OrderedDict((key, value) for key, value in terms.items() if value["genes"])
    if not terms:
        raise ValueError("长表中没有识别到有效的条目—基因关系")
    profile.update({"termColumn": str(term_col), "geneColumn": str(gene_col), "descriptionColumn": None if description_col is None else str(description_col)})
    return terms, profile


def load_gene_sets(path: Path, params: dict[str, Any], warnings: list[str], case_mode: str = "preserve") -> tuple[OrderedDict[str, dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    suffixes = [suffix.lower() for suffix in path.suffixes]
    if ".gmt" in suffixes or str(params.get("gene_set_format", "auto")).lower() == "gmt":
        terms, issues = parse_gmt(path, case_mode)
        profile = {"format": "gmt", "rows": len(terms), "adaptations": ["按 GMT 规范解析"]}
        return terms, profile, issues
    terms, profile = parse_long_gene_sets(path, params, warnings, case_mode)
    return terms, profile | {"format": "long-table", "rows": len(terms)}, []


def write_gmt(path: Path, terms: OrderedDict[str, dict[str, Any]]) -> None:
    lines = ["\t".join([item["term_id"], item["description"], *item["genes"]]) for item in terms.values()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def membership_table(terms: OrderedDict[str, dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for item in terms.values():
        rows.extend({"term_id": item["term_id"], "term_name": item["description"], "gene": gene} for gene in item["genes"])
    return pd.DataFrame(rows, columns=["term_id", "term_name", "gene"])


def read_gene_list(path: Path, params: dict[str, Any], warnings: list[str], case_mode: str = "preserve", column_param: str = "gene_column") -> tuple[list[str], dict[str, Any]]:
    if path.suffix.lower() in {".txt", ".list"}:
        values = []
        for line in read_text_lines(path):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            values.extend(split_gene_tokens(line))
        genes = deduplicate(normalize_gene(value, case_mode) for value in values)
        return genes, {"format": "text-list", "rows": len(values), "geneColumn": None}
    requested_header = params.get("header_row", "auto")
    header = 0 if requested_header == "auto" else requested_header
    name = path.name.lower()
    if name.endswith((".csv", ".csv.gz")):
        frame = pd.read_csv(path, header=header)
    elif name.endswith((".tsv", ".tab", ".tsv.gz", ".tab.gz")):
        frame = pd.read_csv(path, sep="\t", header=header)
    elif name.endswith((".txt", ".txt.gz")):
        frame = pd.read_csv(path, sep=None, engine="python", header=header)
    elif name.endswith((".xlsx", ".xlsm", ".xls", ".ods")):
        frame = pd.read_excel(path, sheet_name=params.get("sheet_name", 0), header=header)
    else:
        raise ValueError("不支持的基因列表格式")
    frame.columns = [str(column).strip() for column in frame.columns]
    if frame.empty or frame.shape[1] < 1:
        raise ValueError("基因列表没有数据行")
    profile = {"format": "table", "headerRow": header, "rows": int(frame.shape[0]), "columns": int(frame.shape[1]), "adaptations": []}
    gene_col = resolve_column(frame, params.get(column_param, "auto"), GENE_ALIASES, required=False)
    if gene_col is None:
        gene_col = str(frame.columns[0])
        warnings.append(f"未识别到标准基因列名，已使用首列“{gene_col}”")
    values = []
    for value in frame[gene_col]:
        values.extend(split_gene_tokens(value))
    genes = deduplicate(normalize_gene(value, case_mode) for value in values)
    if not genes:
        raise ValueError("输入中没有识别到有效基因 ID")
    profile.update({"geneColumn": str(gene_col), "uniqueGenes": len(genes)})
    return genes, profile


def bh_adjust(values: Iterable[float]) -> np.ndarray:
    array = np.asarray(list(values), dtype=float)
    adjusted = np.full(array.shape, np.nan, dtype=float)
    valid = np.isfinite(array)
    if not valid.any():
        return adjusted
    observed = array[valid]
    order = np.argsort(observed)
    ranked = observed[order]
    result = np.minimum.accumulate((ranked * len(ranked) / np.arange(1, len(ranked) + 1))[::-1])[::-1]
    restored = np.empty_like(result)
    restored[order] = np.clip(result, 0, 1)
    adjusted[valid] = restored
    return adjusted


def run_ora(query: Iterable[str], terms: OrderedDict[str, dict[str, Any]], universe: Iterable[str] | None, min_size: int, max_size: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    all_term_genes = set(gene for item in terms.values() for gene in item["genes"])
    universe_set = set(universe) if universe is not None else set(all_term_genes)
    query_original = set(query)
    query_set = query_original & universe_set
    if not query_set:
        raise ValueError("目标基因与背景基因集没有交集，请检查 ID 类型和大小写")
    if len(query_set) >= len(universe_set):
        raise ValueError("目标基因数必须小于背景基因数")
    rows = []
    M, N = len(universe_set), len(query_set)
    tested = 0
    for item in terms.values():
        members = set(item["genes"]) & universe_set
        n = len(members)
        if n < min_size or n > max_size:
            continue
        tested += 1
        overlap = sorted(query_set & members)
        k = len(overlap)
        pvalue = float(hypergeom.sf(k - 1, M, n, N)) if k else 1.0
        expected = N * n / M
        fold = k / expected if expected > 0 else np.nan
        rows.append({
            "term_id": item["term_id"], "term_name": item["description"], "source": "user-gene-set",
            "comparison": "query", "method": "ORA", "set_size": n, "overlap_count": k,
            "gene_ratio": k / N, "background_ratio": n / M, "fold_enrichment": fold,
            "effect": fold, "effect_type": "fold_enrichment", "pvalue": pvalue,
            "genes": ";".join(overlap), "direction": "enriched" if k else "not_enriched",
        })
    if not rows:
        raise ValueError("没有基因集通过大小筛选")
    result = pd.DataFrame(rows)
    result["padj"] = bh_adjust(result["pvalue"])
    result = result.sort_values(["padj", "pvalue", "fold_enrichment"], ascending=[True, True, False]).reset_index(drop=True)
    metadata = {
        "universeSize": M, "queryInput": len(query_original), "queryInUniverse": N,
        "queryOutsideUniverse": len(query_original - universe_set), "testedTerms": tested,
        "universeSource": "provided" if universe is not None else "gene-set-union",
    }
    return result, metadata


def enrichment_score(ranked_genes: np.ndarray, ranked_scores: np.ndarray, members: set[str], weight: float = 1.0) -> tuple[float, np.ndarray, list[str]]:
    hits = np.fromiter((gene in members for gene in ranked_genes), dtype=bool, count=len(ranked_genes))
    hit_count = int(hits.sum())
    if hit_count == 0 or hit_count == len(ranked_genes):
        return 0.0, np.zeros(len(ranked_genes)), []
    weights = np.abs(ranked_scores) ** weight
    hit_weights = weights * hits
    denominator = float(hit_weights.sum())
    if denominator <= 1e-15:
        hit_weights = hits.astype(float)
        denominator = float(hit_count)
    running = np.cumsum(hit_weights / denominator - (~hits).astype(float) / (len(ranked_genes) - hit_count))
    maximum, minimum = int(np.argmax(running)), int(np.argmin(running))
    peak = maximum if abs(running[maximum]) >= abs(running[minimum]) else minimum
    es = float(running[peak])
    if es >= 0:
        leading = ranked_genes[: peak + 1][hits[: peak + 1]].tolist()
    else:
        leading = ranked_genes[peak:][hits[peak:]].tolist()
    return es, running, leading


def run_preranked_gsea(ranking: pd.Series, terms: OrderedDict[str, dict[str, Any]], min_size: int, max_size: int, permutations: int, weight: float, seed: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    ranking = ranking.replace([np.inf, -np.inf], np.nan).dropna()
    ranking.index = ranking.index.astype(str)
    ranking = ranking[~ranking.index.duplicated(keep="first")].sort_values(ascending=False)
    ranked_genes = ranking.index.to_numpy(dtype=str)
    ranked_scores = ranking.to_numpy(dtype=float)
    universe = set(ranked_genes)
    rng = np.random.default_rng(seed)
    rows = []
    tested = 0
    for item in terms.values():
        members = set(item["genes"]) & universe
        size = len(members)
        if size < min_size or size > max_size:
            continue
        tested += 1
        es, _, leading = enrichment_score(ranked_genes, ranked_scores, members, weight)
        null = np.empty(permutations, dtype=float)
        for index in range(permutations):
            sampled = set(rng.choice(ranked_genes, size=size, replace=False).tolist())
            null[index] = enrichment_score(ranked_genes, ranked_scores, sampled, weight)[0]
        if es >= 0:
            same_sign = null[null >= 0]
            denominator = float(np.mean(np.abs(same_sign))) if same_sign.size else float(np.mean(np.abs(null)))
            pvalue = (int(np.sum(same_sign >= es)) + 1) / (len(same_sign) + 1)
        else:
            same_sign = null[null < 0]
            denominator = float(np.mean(np.abs(same_sign))) if same_sign.size else float(np.mean(np.abs(null)))
            pvalue = (int(np.sum(same_sign <= es)) + 1) / (len(same_sign) + 1)
        nes = es / denominator if denominator > 1e-15 else np.nan
        rows.append({
            "term_id": item["term_id"], "term_name": item["description"], "source": "user-gene-set",
            "comparison": "ranked-list", "method": "GSEA-preranked", "set_size": size,
            "overlap_count": size, "gene_ratio": size / len(ranked_genes), "background_ratio": size / len(ranked_genes),
            "ES": es, "NES": nes, "effect": nes, "effect_type": "NES", "pvalue": pvalue,
            "genes": ";".join(leading), "leading_edge_count": len(leading),
            "direction": "positive" if es >= 0 else "negative",
        })
    if not rows:
        raise ValueError("没有基因集通过大小筛选或与排序列表形成足够交集")
    result = pd.DataFrame(rows)
    result["padj"] = bh_adjust(result["pvalue"])
    result = result.sort_values(["padj", "pvalue", "NES"], ascending=[True, True, False]).reset_index(drop=True)
    return result, {"rankedGenes": len(ranking), "testedTerms": tested, "permutations": permutations, "weight": weight, "seed": seed}


def parse_ratio(value: Any) -> float:
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return math.nan
    if "/" in text:
        left, right = text.split("/", 1)
        denominator = float(right)
        return float(left) / denominator if denominator else math.nan
    return float(text)


def resolve_optional(frame: pd.DataFrame, requested: Any, aliases: set[str]) -> str | None:
    return resolve_column(frame, requested, aliases, required=False)


def standardize_enrichment_table(frame: pd.DataFrame, params: dict[str, Any], warnings: list[str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    term_id_col = resolve_optional(frame, params.get("term_id_column", "auto"), TERM_ID_ALIASES)
    term_name_col = resolve_optional(frame, params.get("term_name_column", "auto"), TERM_NAME_ALIASES)
    if term_id_col is None and term_name_col is None:
        raise ValueError("没有识别到富集条目 ID 或名称列")
    if term_id_col is None:
        term_id_col = term_name_col
    if term_name_col is None:
        term_name_col = term_id_col
    pvalue_col = resolve_optional(frame, params.get("pvalue_column", "auto"), PVALUE_ALIASES)
    padj_col = resolve_optional(frame, params.get("padj_column", "auto"), PADJ_ALIASES)
    if pvalue_col is None and padj_col is None:
        raise ValueError("没有识别到 P 值、FDR、qvalue 或校正 P 值列")
    ratio_col = resolve_optional(frame, params.get("ratio_column", "auto"), RATIO_ALIASES)
    count_col = resolve_optional(frame, params.get("count_column", "auto"), COUNT_ALIASES)
    set_size_col = resolve_optional(frame, params.get("set_size_column", "auto"), SET_SIZE_ALIASES)
    genes_col = resolve_optional(frame, params.get("genes_column", "auto"), GENES_ALIASES)
    source_col = resolve_optional(frame, params.get("source_column", "auto"), SOURCE_ALIASES)
    group_col = resolve_optional(frame, params.get("comparison_column", "auto"), GROUP_ALIASES)
    method_col = resolve_optional(frame, params.get("method_column", "auto"), METHOD_ALIASES)
    effect_col = resolve_optional(frame, params.get("effect_column", "auto"), EFFECT_ALIASES)
    pvalue = pd.to_numeric(frame[pvalue_col], errors="coerce") if pvalue_col else pd.to_numeric(frame[padj_col], errors="coerce")
    padj = pd.to_numeric(frame[padj_col], errors="coerce") if padj_col else pd.Series(bh_adjust(pvalue), index=frame.index)
    if padj_col is None:
        warnings.append("输入未包含校正 P 值，已使用 Benjamini–Hochberg 方法计算 padj")
    result = pd.DataFrame({
        "term_id": frame[term_id_col].fillna("").astype(str).str.strip(),
        "term_name": frame[term_name_col].fillna("").astype(str).str.strip(),
        "source": frame[source_col].fillna(params.get("source_name") or "unspecified").astype(str) if source_col else (params.get("source_name") or "unspecified"),
        "comparison": frame[group_col].fillna("unspecified").astype(str) if group_col else "unspecified",
        "method": frame[method_col].fillna(params.get("method_name") or "external").astype(str) if method_col else (params.get("method_name") or "external"),
        "pvalue": pvalue, "padj": padj,
    })
    result["gene_ratio"] = frame[ratio_col].map(parse_ratio) if ratio_col else np.nan
    result["overlap_count"] = pd.to_numeric(frame[count_col], errors="coerce") if count_col else np.nan
    result["set_size"] = pd.to_numeric(frame[set_size_col], errors="coerce") if set_size_col else np.nan
    result["effect"] = pd.to_numeric(frame[effect_col], errors="coerce") if effect_col else result["gene_ratio"]
    result["effect_type"] = str(effect_col or ("gene_ratio" if ratio_col else "unspecified"))
    result["genes"] = frame[genes_col].fillna("").astype(str).str.replace(r"[/,|\s]+", ";", regex=True) if genes_col else ""
    result["direction"] = np.where(result["effect"].fillna(0).lt(0), "negative", "positive")
    invalid = result["term_id"].eq("") | (~result["pvalue"].between(0, 1)) | (~result["padj"].between(0, 1))
    if invalid.any():
        warnings.append(f"已移除 {int(invalid.sum())} 条缺少条目或显著性无效的记录")
        result = result.loc[~invalid].copy()
    if result.empty:
        raise ValueError("标准化后没有有效富集记录")
    result = result.sort_values(["padj", "pvalue", "effect"], ascending=[True, True, False], na_position="last").reset_index(drop=True)
    mapping = {
        "termId": term_id_col, "termName": term_name_col, "pvalue": pvalue_col,
        "padj": padj_col, "geneRatio": ratio_col, "count": count_col,
        "setSize": set_size_col, "genes": genes_col, "source": source_col,
        "comparison": group_col, "method": method_col, "effect": effect_col,
    }
    return result, mapping
