"""Stable plotting-style helpers shared by BioClaw visualization Skills."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import seaborn as sns

from .result import artifact

BIOCLAW_COLORS = ["#075fe4", "#00a77c", "#f07822", "#8d5bd7", "#e84c4c", "#17a5c8", "#f1b643"]


def resolve_palette(name: str, count: int = 6) -> Any:
    """Return a deterministic palette accepted by seaborn."""
    if name == "bioclaw":
        return sns.color_palette(BIOCLAW_COLORS, n_colors=max(1, count))
    return sns.color_palette(name, n_colors=max(1, count))


def setup_theme(font_scale: float = 1.0) -> None:
    sns.set_theme(style="white", font_scale=float(font_scale))


def finish_axes(
    ax,
    *,
    title: str | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
    show_grid: bool = True,
) -> None:
    if title:
        ax.set_title(title, loc="left", fontsize=14, fontweight="bold", pad=14)
    if x_label is not None:
        ax.set_xlabel(x_label, fontweight="semibold")
    if y_label is not None:
        ax.set_ylabel(y_label, fontweight="semibold")
    if show_grid:
        ax.grid(True, color="#e9eef5", linewidth=0.8, alpha=0.9)
    else:
        ax.grid(False)
    sns.despine(ax=ax)


def save_figure(fig, output_dir: Path, stem: str, dpi: int = 300) -> list[dict[str, Any]]:
    """Save the standard PNG/SVG/PDF artifact set."""
    outputs: list[dict[str, Any]] = []
    for extension, media_type in (
        ("png", "image/png"),
        ("svg", "image/svg+xml"),
        ("pdf", "application/pdf"),
    ):
        path = output_dir / f"{stem}.{extension}"
        fig.savefig(path, dpi=int(dpi) if extension == "png" else None, bbox_inches="tight")
        outputs.append(artifact(path, "image", f"{extension.upper()} 图形", media_type))
    plt.close(fig)
    return outputs
