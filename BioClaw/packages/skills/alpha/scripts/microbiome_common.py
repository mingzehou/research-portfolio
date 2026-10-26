"""Shared, package-local helpers for BioClaw microbiome Skills.

The release helper copies this module into every microbiome Skill archive so
each downloaded Skill remains independently executable.
"""

from __future__ import annotations

import re
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

from bioclaw_skill_sdk import load_table


FEATURE_ALIASES = {
    "feature", "features", "taxon", "taxa", "otu", "asv", "species",
    "genus", "family", "物种", "分类单元", "特征", "菌属",
}
SAMPLE_ALIASES = {"sample", "sampleid", "sample_id", "样本", "样本名", "样本编号"}
GROUP_ALIASES = {"group", "condition", "treatment", "cohort", "分组", "处理", "组别"}


def _normalized(value: Any) -> str:
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", str(value).strip().lower())


def _match_column(columns: list[str], aliases: set[str]) -> str | None:
    normalized = {_normalized(alias) for alias in aliases}
    return next((column for column in columns if _normalized(column) in normalized), None)


def infer_group(sample: str) -> str:
    """Infer a conservative group label from common replicate suffixes."""
    value = str(sample).strip()
    patterns = [
        r"^(.+?)[_.-](?:rep|sample|s)?\d+$",
        r"^(.+?)[_.-]\d+$",
        r"^([A-Za-z\u4e00-\u9fff]+)\d+$",
    ]
    for pattern in patterns:
        match = re.match(pattern, value, flags=re.IGNORECASE)
        if match and match.group(1).strip():
            return match.group(1).strip("_.- ")
    return "All samples"


def infer_groups(samples: list[str]) -> pd.Series:
    groups = pd.Series([infer_group(sample) for sample in samples], index=samples, dtype="object")
    if groups.nunique() == len(samples) or (groups == "All samples").all():
        groups[:] = "All samples"
    return groups


def read_abundance(source: Path, params: dict[str, Any], warnings: list[str]) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    """Read either features×samples or samples×features abundance tables."""
    frame, profile = load_table(source, params, warnings)
    frame = frame.dropna(how="all").dropna(axis=1, how="all")
    columns = [str(column) for column in frame.columns]
    requested = params.get("orientation", "auto")
    sample_column = _match_column(columns, SAMPLE_ALIASES)
    group_column = _match_column(columns, GROUP_ALIASES)
    feature_column = _match_column(columns, FEATURE_ALIASES)

    numeric_ratios: dict[str, float] = {}
    for column in columns:
        values = pd.to_numeric(frame[column], errors="coerce")
        numeric_ratios[column] = float(values.notna().mean())
    numeric_columns = [column for column in columns if numeric_ratios[column] >= 0.8]

    if requested == "auto":
        if sample_column and len([column for column in numeric_columns if column != sample_column]) >= 2:
            orientation = "samples-by-features"
        elif feature_column or len(numeric_columns) >= 2:
            orientation = "features-by-samples"
        else:
            raise ValueError("无法识别丰度矩阵方向；请保留样本名、特征名和至少两个数值列")
    else:
        orientation = requested

    if orientation == "samples-by-features":
        label_column = sample_column or columns[0]
        excluded = {label_column}
        if group_column:
            excluded.add(group_column)
        value_columns = [column for column in numeric_columns if column not in excluded]
        if len(value_columns) < 2:
            raise ValueError("样本×特征格式至少需要两个数值特征列")
        samples = frame[label_column].astype(str).str.strip()
        matrix = frame[value_columns].apply(pd.to_numeric, errors="coerce")
        matrix.index = samples
        groups = frame[group_column].fillna("未分组").astype(str).str.strip() if group_column else infer_groups(samples.tolist())
        groups.index = samples
    else:
        label_column = feature_column or next((column for column in columns if column not in numeric_columns), columns[0])
        value_columns = [column for column in numeric_columns if column != label_column]
        if len(value_columns) < 3:
            raise ValueError("特征×样本格式至少需要三个样本数值列")
        features = frame[label_column].astype(str).str.strip()
        values = frame[value_columns].apply(pd.to_numeric, errors="coerce")
        values.index = features
        matrix = values.T
        matrix.index = matrix.index.astype(str)
        groups = infer_groups(matrix.index.tolist())

    matrix = matrix.replace([np.inf, -np.inf], np.nan)
    missing = int(matrix.isna().sum().sum())
    if missing:
        matrix = matrix.fillna(0.0)
        warnings.append(f"检测到 {missing} 个缺失或非数值丰度，已按 0 处理")
    if (matrix < 0).any().any():
        raise ValueError("丰度矩阵不能包含负数")
    duplicate_samples = int(matrix.index.duplicated().sum())
    if duplicate_samples:
        warnings.append(f"检测到 {duplicate_samples} 个重复样本名，已按样本名求和")
        matrix = matrix.groupby(level=0).sum()
        groups = groups.groupby(level=0).first().reindex(matrix.index)
    duplicate_features = int(matrix.columns.duplicated().sum())
    if duplicate_features:
        warnings.append(f"检测到 {duplicate_features} 个重复特征名，已按特征名求和")
        matrix = matrix.T.groupby(level=0).sum().T
    zero_features = matrix.sum(axis=0) <= 0
    zero_samples = matrix.sum(axis=1) <= 0
    if zero_features.any():
        warnings.append(f"已移除 {int(zero_features.sum())} 个全零特征")
        matrix = matrix.loc[:, ~zero_features]
    if zero_samples.any():
        warnings.append(f"已移除 {int(zero_samples.sum())} 个总丰度为零的样本")
        matrix = matrix.loc[~zero_samples]
        groups = groups.reindex(matrix.index)
    if matrix.shape[0] < 3 or matrix.shape[1] < 2:
        raise ValueError("有效丰度矩阵至少需要 3 个样本和 2 个特征")
    profile.update({
        "layout": orientation,
        "samples": int(matrix.shape[0]),
        "features": int(matrix.shape[1]),
        "groups": int(groups.nunique()),
        "labelColumn": label_column,
    })
    return matrix.astype(float), groups.astype(str), profile


def transform_abundance(matrix: pd.DataFrame, method: str) -> pd.DataFrame:
    if method == "relative":
        return matrix.div(matrix.sum(axis=1), axis=0)
    if method == "hellinger":
        relative = matrix.div(matrix.sum(axis=1), axis=0)
        return np.sqrt(relative)
    if method == "log1p":
        return np.log1p(matrix)
    return matrix.copy()


def distance_matrix(matrix: pd.DataFrame, metric: str) -> pd.DataFrame:
    values = matrix.to_numpy(float)
    if metric == "jaccard":
        values = values > 0
    condensed = pdist(values, metric=metric)
    if not np.isfinite(condensed).all():
        raise ValueError("距离计算产生非有限值，请检查全零样本或异常数据")
    return pd.DataFrame(squareform(condensed), index=matrix.index, columns=matrix.index)


def pcoa(distance: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Classical principal coordinates analysis from a distance matrix."""
    d = distance.to_numpy(float)
    n = d.shape[0]
    centering = np.eye(n) - np.ones((n, n)) / n
    gram = -0.5 * centering @ (d ** 2) @ centering
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    positive = eigenvalues > max(float(eigenvalues.max()), 1.0) * 1e-10
    if positive.sum() < 2:
        raise ValueError("距离矩阵不足以产生两个有效排序轴")
    coordinates = eigenvectors[:, positive] * np.sqrt(eigenvalues[positive])
    positive_values = eigenvalues[positive]
    explained = positive_values / positive_values.sum()
    columns = [f"PCoA{i + 1}" for i in range(coordinates.shape[1])]
    return pd.DataFrame(coordinates, index=distance.index, columns=columns), explained, eigenvalues


def alpha_metrics(matrix: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for sample, row in matrix.iterrows():
        counts = row.to_numpy(float)
        positive = counts[counts > 0]
        total = float(positive.sum())
        proportions = positive / total
        observed = int(len(positive))
        shannon = float(-(proportions * np.log(proportions)).sum())
        dominance = float((proportions ** 2).sum())
        f1 = int(np.sum(np.isclose(positive, 1.0)))
        f2 = int(np.sum(np.isclose(positive, 2.0)))
        chao1 = observed + (f1 * (f1 - 1)) / (2 * (f2 + 1))
        records.append({
            "sample": sample,
            "group": str(groups.loc[sample]),
            "observed_features": observed,
            "shannon": shannon,
            "simpson": 1.0 - dominance,
            "inverse_simpson": 1.0 / dominance if dominance else np.nan,
            "chao1": float(chao1),
            "pielou_evenness": shannon / np.log(observed) if observed > 1 else 0.0,
            "total_abundance": total,
        })
    return pd.DataFrame(records)


def bh_adjust(values: list[float]) -> list[float]:
    if not values:
        return []
    array = np.asarray(values, dtype=float)
    order = np.argsort(array)
    ranked = array[order]
    adjusted = np.minimum.accumulate((ranked * len(array) / np.arange(1, len(array) + 1))[::-1])[::-1]
    output = np.empty_like(adjusted)
    output[order] = np.clip(adjusted, 0, 1)
    return output.tolist()


def pairwise_groups(groups: pd.Series) -> list[tuple[str, str]]:
    return list(combinations(sorted(groups.dropna().astype(str).unique()), 2))
