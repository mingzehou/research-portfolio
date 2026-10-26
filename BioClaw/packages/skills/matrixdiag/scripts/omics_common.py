"""Reusable tolerant matrix helpers for BioClaw omics Skills."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bioclaw_skill_sdk import load_table


FEATURE_ALIASES = {
    "feature", "featureid", "gene", "geneid", "symbol", "id", "protein",
    "proteinid", "metabolite", "otu", "asv", "基因", "基因id", "蛋白",
    "蛋白id", "特征", "特征id",
}
SAMPLE_ALIASES = {"sample", "sampleid", "samplename", "样本", "样本id", "样本名"}


def normalized(value: Any) -> str:
    return "".join(ch for ch in str(value).strip().lower() if ch not in " _-.")


def infer_groups(samples: list[str] | pd.Index) -> pd.Series:
    """Infer conservative group labels from repeated sample-name prefixes."""
    labels = []
    for sample in map(str, samples):
        stem = re.sub(r"(?:[_\-.]?(?:rep)?\d+)$", "", sample, flags=re.I).strip("_-. ")
        labels.append(stem or "All")
    counts = pd.Series(labels).value_counts()
    if len(counts) < 2 or (counts < 2).any():
        labels = ["All"] * len(labels)
    return pd.Series(labels, index=list(map(str, samples)), name="group")


def load_omics_matrix(
    path: Path,
    params: dict[str, Any],
    warnings: list[str],
    *,
    allow_missing: bool = True,
    merge_duplicates: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load wide omics matrices while retaining problems that diagnostic Skills must report."""
    frame, profile = load_table(path, params, warnings)
    orientation = str(params.get("orientation", "auto")).lower()
    requested = params.get("feature_column", "auto")
    feature_col = None
    if requested not in {None, "", "auto"}:
        feature_col = next((c for c in frame.columns if normalized(c) == normalized(requested)), None)
        if feature_col is None:
            raise ValueError(f"未找到特征列“{requested}”")
    if feature_col is None:
        feature_col = next((c for c in frame.columns if normalized(c) in FEATURE_ALIASES | SAMPLE_ALIASES), None)
    if feature_col is None:
        first = frame.columns[0]
        values = frame[first]
        if pd.to_numeric(values, errors="coerce").notna().mean() < 0.5:
            feature_col = first

    if feature_col is None:
        labels = [f"Feature_{i + 1:06d}" for i in range(len(frame))]
        data = frame.copy()
        warnings.append("未识别到特征标识列，本次运行生成了临时行名")
    else:
        labels = frame[feature_col].fillna("").astype(str).str.strip().tolist()
        data = frame.drop(columns=[feature_col])

    numeric: dict[str, pd.Series] = {}
    ignored: list[str] = []
    mixed: dict[str, int] = {}
    for column in data.columns:
        original = data[column]
        converted = pd.to_numeric(original, errors="coerce")
        nonempty = original.notna() & original.astype(str).str.strip().ne("")
        valid_fraction = converted.notna().sum() / max(int(nonempty.sum()), 1)
        if converted.notna().sum() >= 2 and valid_fraction >= 0.6:
            numeric[str(column)] = converted.astype(float)
            invalid = int((nonempty & converted.isna()).sum())
            if invalid:
                mixed[str(column)] = invalid
        else:
            ignored.append(str(column))
    if len(numeric) < 2:
        raise ValueError("没有识别到至少两个数值样本列，请检查矩阵方向或表头")

    matrix = pd.DataFrame(numeric, index=frame.index)
    matrix.index = [label or f"Feature_{i + 1:06d}" for i, label in enumerate(labels)]
    adaptations = list(profile.get("adaptations", []))
    if ignored:
        warnings.append("已忽略非数值注释列：" + "、".join(ignored))
    if mixed:
        warnings.append("部分样本列包含非数值单元格，已按缺失值记录：" + "、".join(f"{k}({v})" for k, v in mixed.items()))

    header_is_sample = feature_col is not None and normalized(feature_col) in SAMPLE_ALIASES
    if orientation in {"samples_by_features", "sample-by-feature", "samples-by-features"} or (orientation == "auto" and header_is_sample):
        matrix = matrix.transpose()
        adaptations.append("检测到样本位于行，已转置为特征×样本矩阵")
        layout = "samples-by-features"
    else:
        layout = "features-by-samples"

    matrix.index = matrix.index.astype(str).str.strip()
    matrix.columns = matrix.columns.astype(str).str.strip()
    duplicate_features = int(matrix.index.duplicated(keep=False).sum())
    if duplicate_features and merge_duplicates:
        matrix = matrix.groupby(level=0, sort=False).mean()
        adaptations.append("重复特征 ID 已按均值合并")
    if not allow_missing and matrix.isna().any().any():
        raise ValueError("矩阵包含缺失或非数值单元格，请先选择缺失值处理策略")
    if np.isinf(matrix.to_numpy(dtype=float)).any():
        matrix = matrix.replace([np.inf, -np.inf], np.nan)
        warnings.append("无穷值已转换为缺失值")

    profile.update({
        "layout": layout,
        "featureColumn": None if feature_col is None else str(feature_col),
        "ignoredColumns": ignored,
        "mixedNumericColumns": mixed,
        "adaptations": adaptations,
        "features": int(matrix.shape[0]),
        "samples": int(matrix.shape[1]),
        "duplicateFeatureRows": duplicate_features,
    })
    return matrix, profile


def robust_zscore(values: pd.Series) -> pd.Series:
    values = values.astype(float)
    median = float(values.median())
    mad = float(np.median(np.abs(values - median)))
    if mad <= 1e-12:
        std = float(values.std(ddof=0))
        return (values - median) / (std if std > 1e-12 else 1.0)
    return 0.67448975 * (values - median) / mad


def groupwise_outlier_z(values: pd.Series, groups: pd.Series, min_robust_group: int = 6) -> pd.Series:
    """Estimate within-group outlier scores without over-flagging small replicate groups."""
    aligned_groups = groups.reindex(values.index).fillna("All")
    scores = pd.Series(0.0, index=values.index, dtype=float)
    for _, index in aligned_groups.groupby(aligned_groups).groups.items():
        subset = values.loc[index].astype(float)
        if len(subset) >= min_robust_group:
            scores.loc[index] = robust_zscore(subset)
        else:
            std = float(subset.std(ddof=0))
            scores.loc[index] = (subset - float(subset.mean())) / (std if std > 1e-12 else 1.0)
    return scores


def pca_scores(matrix: pd.DataFrame, components: int = 2) -> tuple[pd.DataFrame, np.ndarray]:
    """Return sample scores from a feature-by-sample matrix using deterministic SVD."""
    values = matrix.transpose().to_numpy(dtype=float)
    column_means = np.nanmean(values, axis=0)
    missing = np.where(np.isnan(values))
    values[missing] = np.take(column_means, missing[1])
    std = values.std(axis=0, ddof=0)
    keep = std > 1e-12
    if int(keep.sum()) < 2:
        raise ValueError("有效变异特征少于 2 个，无法执行 PCA")
    scaled = (values[:, keep] - values[:, keep].mean(axis=0)) / std[keep]
    u, singular, _ = np.linalg.svd(scaled, full_matrices=False)
    n = min(components, u.shape[1])
    scores = u[:, :n] * singular[:n]
    variance = singular ** 2
    explained = variance / max(float(variance.sum()), 1e-12)
    frame = pd.DataFrame(scores, index=matrix.columns, columns=[f"PC{i + 1}" for i in range(n)])
    while frame.shape[1] < 2:
        frame[f"PC{frame.shape[1] + 1}"] = 0.0
    return frame, explained


def impute_matrix(matrix: pd.DataFrame, method: str) -> pd.DataFrame:
    if method == "zero":
        return matrix.fillna(0)
    if method == "feature_median":
        return matrix.apply(lambda row: row.fillna(row.median()), axis=1).fillna(0)
    if method == "sample_median":
        return matrix.apply(lambda col: col.fillna(col.median()), axis=0).fillna(0)
    if method == "none" and matrix.isna().any().any():
        raise ValueError("缺失值策略为 none，但输入矩阵仍包含缺失值")
    return matrix.copy()


def transform_matrix(matrix: pd.DataFrame, method: str) -> pd.DataFrame:
    if method == "none":
        return matrix
    if method in {"log1p", "log2"}:
        minimum = float(np.nanmin(matrix.to_numpy(dtype=float)))
        if minimum < 0:
            raise ValueError("对数转换要求矩阵数值非负")
        return np.log1p(matrix) if method == "log1p" else np.log2(matrix + 1.0)
    if method == "zscore":
        std = matrix.std(axis=1, ddof=0).replace(0, 1)
        return matrix.sub(matrix.mean(axis=1), axis=0).div(std, axis=0)
    raise ValueError(f"不支持的转换方法：{method}")


def normalize_matrix(matrix: pd.DataFrame, method: str) -> pd.DataFrame:
    if method == "none":
        return matrix
    if method == "total":
        totals = matrix.sum(axis=0).replace(0, np.nan)
        return matrix.div(totals, axis=1) * float(np.nanmedian(totals))
    if method == "median":
        medians = matrix.median(axis=0).replace(0, np.nan)
        return matrix.div(medians, axis=1) * float(np.nanmedian(medians))
    if method == "quantile":
        ranked = np.sort(matrix.to_numpy(dtype=float), axis=0)
        means = np.nanmean(ranked, axis=1)
        result = matrix.copy()
        for column in matrix.columns:
            ranks = matrix[column].rank(method="min").astype(int).clip(1, len(means)) - 1
            result[column] = ranks.map(lambda rank: means[rank]).to_numpy()
        return result
    raise ValueError(f"不支持的标准化方法：{method}")
