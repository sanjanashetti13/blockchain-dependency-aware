"""Export Plotly figures for IEEE/journal publication (PNG, SVG, PDF @ 300 DPI)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Optional, Union

import plotly.graph_objects as go

from config import PROJECT_ROOT

DEFAULT_EXPORT_DIR = PROJECT_ROOT / "paper_figures"
DEFAULT_DPI = 300
DEFAULT_WIDTH = 1200
DEFAULT_HEIGHT = 800


def _export_one(
    fig: go.Figure,
    base_path: Path,
    *,
    formats: tuple[str, ...] = ("png", "svg", "pdf"),
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    scale: float = 2.0,
) -> list[Path]:
    """
    Write figure to disk. Plotly uses scale for raster DPI (scale=2 ≈ 144dpi base → ~288+).

    For 300 DPI on 4×6 in at width 1200: scale ≈ 300/96 ≈ 3.125
    """
    written: list[Path] = []
    base_path.parent.mkdir(parents=True, exist_ok=True)

    for fmt in formats:
        out = base_path.with_suffix(f".{fmt}")
        try:
            fig.write_image(
                str(out),
                format=fmt,
                width=width,
                height=height,
                scale=scale,
            )
            written.append(out)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to export {out.name}. Install kaleido: pip install kaleido. ({exc})"
            ) from exc
    return written


def save_figure(
    fig: go.Figure,
    name: str,
    output_dir: Union[str, Path] = DEFAULT_EXPORT_DIR,
    **kwargs,
) -> list[Path]:
    """Export a single named figure."""
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
    return _export_one(fig, Path(output_dir) / safe, **kwargs)


def save_all_figures(
    figures: Mapping[str, go.Figure],
    output_dir: Union[str, Path] = DEFAULT_EXPORT_DIR,
    *,
    formats: tuple[str, ...] = ("png", "svg", "pdf"),
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    scale: float = 3.125,
) -> Dict[str, list[Path]]:
    """
    Export all registered figures to paper_figures/ as PNG, SVG, and PDF.

    Parameters
    ----------
    figures : mapping of slug -> plotly Figure
    scale : raster scale factor (3.125 targets ~300 DPI for default width)
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, list[Path]] = {}

    for slug, fig in figures.items():
        if fig is None:
            continue
        paths = _export_one(
            fig,
            output / slug,
            formats=formats,
            width=width,
            height=height,
            scale=scale,
        )
        manifest[slug] = paths

    readme = output / "README.txt"
    readme.write_text(
        "Publication figures exported from Model Analysis dashboard.\n"
        f"Formats: {', '.join(formats)}\n"
        f"Raster scale: {scale} (target ~{DEFAULT_DPI} DPI)\n",
        encoding="utf-8",
    )
    return manifest
