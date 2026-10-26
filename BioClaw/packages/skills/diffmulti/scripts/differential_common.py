"""Shared input and statistics helpers for BioClaw differential-analysis Skills."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy import stats

from bioclaw_skill_sdk import load_table
from omics_common import infer_groups, load_omics_matrix, normalized


ALIASES = {
    "feature": {"feature", "featureid", "gene", "geneid", "symbol", "protein", "proteinid", "metabolite", "id", "基因", "基因id", "蛋白", "特征"},
    "sample": {"sample", "sampleid", "samplename", "样本", "样本id", "样本名"},
    "group": {"group", "condition", "treatment", "class", "cohort", "组别", "分组", "处理", "条件"},
    "value": {"value", "expression", "abundance", "intensity", "measurement", "count", "counts", "表达量", "丰度", "数值"},
    "pair": {"pair", "pairid", "subject", "subjectid", "individual", "patient", "block", "配对", "个体", "受试者"},
}


def _column(frame: pd.DataFrame, requested: Any, role: str, *, required: bool = True) -> str | None:
    if requested not in {None, "", "auto"}:
        match = next((str(c) for c in frame.columns if normalized(c) == normalized(requested)), None)
        if match is None:
            raise ValueError(f"未找到指定的{role}列“{requested}”")
        return match
    aliases = ALIASES[role]
    match = next((str(c) for c in frame.columns if normalized(c) in aliases), None)
    if required and match is None:
        raise ValueError(f"未识别到{role}列，请在运行参数中明确选择")
    return match


def load_grouped_data(
    source: Path,
    params: dict[str, Any],
    warnings: list[str],
    *,
    require_pair: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load long measurements or convert a wide omics matrix into tidy measurements."""
    frame, table_profile = load_table(source, params, warnings)
    feature = _column(frame, params.get("feature_column"), "feature", required=False)
    sample = _column(frame, params.get("sample_column"), "sample", required=False)
    group = _column(frame, params.get("group_column"), "group", required=False)
    value = _column(frame, params.get("value_column"), "value", required=False)
    pair = _column(frame, params.get("pair_column"), "pair", required=False)

    if all((feature, sample, group, value)):
        columns = {feature: "feature", sample: "sample", group: "group", value: "value"}
        if pair:
            columns[pair] = "pair"
        tidy = frame[list(columns)].rename(columns=columns).copy()
        profile = {"layout": "long", "sourceRows": len(frame), "sourceColumns": frame.shape[1], "adaptations": table_profile.get("adaptations", [])}
    else:
        matrix, matrix_profile = load_omics_matrix(source, params, warnings, allow_missing=True, merge_duplicates=True)
        tidy = matrix.rename_axis("feature").reset_index().melt(id_vars="feature", var_name="sample", value_name="value")
        group_path = params.get("group_path")
        if group_path:
            group_source = Path(group_path).resolve(strict=True)
            groups, _ = load_table(group_source, params, warnings)
            sample_col = _column(groups, params.get("group_sample_column"), "sample")
            group_col = _column(groups, params.get("group_table_column"), "group")
            pair_col = _column(groups, params.get("group_pair_column"), "pair", required=False)
            selected = [sample_col, group_col] + ([pair_col] if pair_col else [])
            mapping = groups[selected].rename(columns={sample_col: "sample", group_col: "group", **({pair_col: "pair"} if pair_col else {})})
            mapping["sample"] = mapping["sample"].astype(str).str.strip()
            if mapping["sample"].duplicated().any():
                raise ValueError("分组表包含重复样本，请先运行样本分组表校验")
            tidy = tidy.merge(mapping, on="sample", how="left", validate="many_to_one")
            missing_groups = sorted(tidy.loc[tidy["group"].isna(), "sample"].unique())
            if missing_groups:
                raise ValueError("分组表缺少样本：" + "、".join(missing_groups[:8]))
        else:
            inferred = infer_groups(matrix.columns)
            if inferred.nunique() < 2:
                raise ValueError("无法从样本名可靠推断分组，请提供包含 Sample 和 Group 列的分组表")
            tidy["group"] = tidy["sample"].map(inferred.to_dict())
            warnings.append("未提供分组表，已根据重复的样本名前缀推断分组")
        profile = {**matrix_profile, "layout": "wide-matrix", "sourceRows": int(matrix.shape[0]), "sourceColumns": int(matrix.shape[1])}

    tidy["feature"] = tidy["feature"].fillna("").astype(str).str.strip()
    tidy["sample"] = tidy["sample"].fillna("").astype(str).str.strip()
    tidy["group"] = tidy["group"].fillna("").astype(str).str.strip()
    tidy["value"] = pd.to_numeric(tidy["value"], errors="coerce")
    if "pair" in tidy:
        tidy["pair"] = tidy["pair"].fillna("").astype(str).str.strip()
    tidy = tidy[(tidy["feature"] != "") & (tidy["sample"] != "") & (tidy["group"] != "")].copy()
    invalid = int(tidy["value"].isna().sum())
    if invalid:
        warnings.append(f"{invalid} 个空白或非数值观测将在对应特征检验中排除")
    duplicate_keys = ["feature", "sample"]
    if tidy.duplicated(duplicate_keys).any():
        count = int(tidy.duplicated(duplicate_keys, keep=False).sum())
        tidy = tidy.groupby(duplicate_keys + ["group"] + (["pair"] if "pair" in tidy else []), as_index=False, dropna=False)["value"].mean()
        warnings.append(f"检测到 {count} 条重复特征—样本观测，已按均值合并")
    if require_pair and ("pair" not in tidy or tidy["pair"].eq("").all()):
        raise ValueError("配对分析需要 Pair/Subject 列，或在分组表中提供配对编号")
    if tidy["group"].nunique() < 2:
        raise ValueError("有效分组少于 2 个，无法进行差异分析")
    finite_values = tidy["value"].dropna().to_numpy(float)
    integer_like = bool(len(finite_values) and np.mean(np.isclose(finite_values, np.round(finite_values))) >= 0.98)
    count_like = bool(integer_like and np.nanmin(finite_values) >= 0 and np.nanpercentile(finite_values, 90) >= 50)
    if count_like:
        warnings.append("输入高度接近非负整数计数；当前 Skill 使用普通连续型检验，不等同于 DESeq2/edgeR。若这是原始 RNA-seq counts，请改用专门计数模型")
    profile.update({"observations": len(tidy), "features": int(tidy["feature"].nunique()), "samples": int(tidy["sample"].nunique()), "groups": sorted(tidy["group"].unique().tolist())})
    profile["countLikeInput"] = count_like
    return tidy, profile


def choose_groups(values: Iterable[str], group_a: Any, group_b: Any) -> tuple[str, str]:
    groups = sorted({str(value) for value in values})
    first = None if group_a in {None, "", "auto"} else str(group_a)
    second = None if group_b in {None, "", "auto"} else str(group_b)
    if first or second:
        if not first or not second or first == second:
            raise ValueError("必须选择两个不同的比较组")
        missing = [group for group in (first, second) if group not in groups]
        if missing:
            raise ValueError("输入数据中不存在分组：" + "、".join(missing))
        return first, second
    if len(groups) != 2:
        raise ValueError("输入包含多个分组，请在运行计划中明确选择两个比较组")
    return groups[0], groups[1]


def bh_adjust(values: pd.Series | Iterable[float]) -> np.ndarray:
    raw = np.asarray(list(values), dtype=float)
    adjusted = np.full(raw.shape, np.nan, dtype=float)
    valid = np.isfinite(raw)
    if not valid.any():
        return adjusted
    p = raw[valid]
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1].clip(0, 1)
    restored = np.empty_like(q)
    restored[order] = q
    adjusted[np.flatnonzero(valid)] = restored
    return adjusted


def safe_log2fc(left: np.ndarray, right: np.ndarray, pseudocount: float | None = None) -> float:
    both = np.concatenate([left[np.isfinite(left)], right[np.isfinite(right)]])
    if not len(both) or np.nanmin(both) < 0:
        return math.nan
    positive = both[both > 0]
    pseudo = float(pseudocount) if pseudocount is not None else (float(np.nanmin(positive)) / 2 if len(positive) else 1.0)
    return float(np.log2((float(np.nanmean(right)) + pseudo) / (float(np.nanmean(left)) + pseudo)))


def hedges_g(left: np.ndarray, right: np.ndarray) -> float:
    n1, n2 = len(left), len(right)
    if n1 < 2 or n2 < 2:
        return math.nan
    pooled = ((n1 - 1) * np.var(left, ddof=1) + (n2 - 1) * np.var(right, ddof=1)) / max(n1 + n2 - 2, 1)
    if pooled <= 1e-15:
        return math.nan
    d = (float(np.mean(right)) - float(np.mean(left))) / math.sqrt(pooled)
    correction = 1 - 3 / max(4 * (n1 + n2) - 9, 1)
    return float(d * correction)


def cliffs_delta(left: np.ndarray, right: np.ndarray) -> float:
    if not len(left) or not len(right):
        return math.nan
    differences = right[:, None] - left[None, :]
    return float((np.sum(differences > 0) - np.sum(differences < 0)) / differences.size)


def two_group_test(left: np.ndarray, right: np.ndarray, method: str) -> tuple[float, float, str]:
    left, right = left[np.isfinite(left)], right[np.isfinite(right)]
    if len(left) < 2 or len(right) < 2:
        return math.nan, math.nan, method
    selected = "welch" if method == "auto" else method
    if np.var(left, ddof=1) <= 1e-15 and np.var(right, ddof=1) <= 1e-15:
        return math.nan, math.nan, selected
    if selected == "welch":
        statistic, pvalue = stats.ttest_ind(left, right, equal_var=False, nan_policy="omit")
    elif selected == "mannwhitney":
        statistic, pvalue = stats.mannwhitneyu(left, right, alternative="two-sided", method="auto")
    else:
        raise ValueError(f"不支持的两组检验方法：{method}")
    return float(statistic), float(pvalue), selected


def paired_test(differences: np.ndarray, method: str) -> tuple[float, float, str]:
    differences = differences[np.isfinite(differences)]
    if len(differences) < 2 or np.var(differences, ddof=1) <= 1e-15:
        return math.nan, math.nan, "paired_t" if method == "auto" else method
    selected = "paired_t" if method == "auto" else method
    if selected == "paired_t":
        statistic, pvalue = stats.ttest_1samp(differences, 0, nan_policy="omit")
    elif selected == "wilcoxon":
        statistic, pvalue = stats.wilcoxon(differences, alternative="two-sided", zero_method="wilcox", method="auto")
    else:
        raise ValueError(f"不支持的配对检验方法：{method}")
    return float(statistic), float(pvalue), selected


def standardized_result(
    frame: pd.DataFrame,
    *,
    comparison: str,
    padj_threshold: float,
    effect_threshold: float,
) -> pd.DataFrame:
    result = frame.copy()
    result["comparison"] = comparison
    result["padj"] = bh_adjust(result["pvalue"])
    result["estimate"] = result["log2FC"].where(result["log2FC"].notna(), result["mean_difference"])
    result["effect_type"] = np.where(result["log2FC"].notna(), "log2FC", "mean_difference")
    significant = result.padj.le(padj_threshold) & result.estimate.abs().ge(effect_threshold)
    result["status"] = "Not significant"
    result.loc[significant & result.estimate.gt(0), "status"] = "Up"
    result.loc[significant & result.estimate.lt(0), "status"] = "Down"
    preferred = ["feature", "comparison", "estimate", "effect_type", "log2FC", "mean_difference", "pvalue", "padj", "status"]
    return result[preferred + [column for column in result.columns if column not in preferred]]


def volcano_coordinates(result: pd.DataFrame) -> pd.DataFrame:
    data = result.copy()
    positive = data.loc[data.padj.gt(0) & data.padj.notna(), "padj"]
    floor = float(positive.min() / 10) if len(positive) else 1e-300
    data["minus_log10_padj"] = -np.log10(data.padj.clip(lower=max(floor, 1e-300)))
    return data
