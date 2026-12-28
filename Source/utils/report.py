"""Tables, plots, and paper reference numbers for the reproduction notebooks.

Every number in a ``PAPER_*`` constant is copied from FaceAnonyMixer
(arXiv:2508.05636v1) and is **not** a measurement of this project. Measured
values only ever come from the ``rows`` or score arrays passed in by a notebook.

Only ``numpy`` is imported at module level; ``matplotlib``, ``PIL``, and
``IPython`` are imported inside functions.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import html
import os
from typing import Any

import numpy as np

# ── Paper reference numbers (arXiv:2508.05636v1) ──────────────────────────────

_MODELS = ("irse50", "ir152", "facenet", "mobileface")
_DATASETS = ("celebahq", "vggface2")
_FMR_LABELS = ("0.1%", "0.01%", "0.001%")


def _psr_table(
    values: Sequence[Sequence[float]],
    averages: Sequence[float] | None = None,
) -> dict[tuple[str, str, str], float]:
    """Index a paper PSR table (one row per FMR) by ``(dataset, model, fmr)``."""
    columns = [(d, m) for d in _DATASETS for m in _MODELS]
    table = {
        (dataset, model, fmr): value
        for fmr, row in zip(_FMR_LABELS, values, strict=True)
        for (dataset, model), value in zip(columns, row, strict=True)
    }
    if averages is not None:
        for fmr, value in zip(_FMR_LABELS, averages, strict=True):
            table[("average", "all", fmr)] = value
    return table


# Table 1, row "Ours": protected vs. original (E1).
PAPER_TAB1 = _psr_table(
    [
        (78.68, 95.47, 99.51, 46.83, 98.61, 99.07, 98.15, 93.52),
        (65.58, 84.28, 97.28, 29.14, 96.76, 97.69, 95.37, 85.19),
        (61.62, 65.68, 91.60, 24.85, 90.67, 92.06, 88.81, 74.09),
    ],
    averages=(88.73, 81.41, 73.67),
)

# Table 2, row "Ours": key 1 vs. key 2 of the same face (E5).
PAPER_TAB2 = _psr_table(
    [
        (86.21, 95.56, 97.58, 47.10, 98.35, 98.75, 97.89, 92.20),
        (66.45, 77.82, 95.56, 30.97, 95.15, 96.14, 95.87, 85.21),
        (45.08, 60.48, 91.53, 19.27, 88.17, 90.47, 82.69, 77.34),
    ],
    averages=(89.21, 80.40, 69.38),
)

# Table 3, row "Ours": mean Face++ confidence (E2, quoted only, never re-run).
# The printed average does not equal the mean of the two datasets (42.62).
PAPER_TAB3 = {("celebahq",): 53.73, ("vggface2",): 31.51, ("average",): 58.37}

# Table 4: reconstructed vs. original (E11).
PAPER_TAB4 = _psr_table(
    [
        (98.02, 98.77, 99.26, 96.79, 97.60, 98.40, 99.15, 93.80),
        (94.57, 97.53, 96.79, 88.97, 94.18, 97.01, 95.12, 86.57),
        (87.74, 92.02, 93.50, 74.24, 91.35, 95.27, 93.80, 75.98),
    ]
)

# Table 5, rows "Original" and "Ours" (E3); the FR model is not stated.
PAPER_TAB5 = {
    ("celebahq", "original", "EER"): 0.027,
    ("celebahq", "original", "AUC"): 0.990,
    ("celebahq", "protected", "EER"): 0.019,
    ("celebahq", "protected", "AUC"): 0.997,
    ("vggface2", "original", "EER"): 0.074,
    ("vggface2", "original", "AUC"): 0.964,
    ("vggface2", "protected", "EER"): 0.059,
    ("vggface2", "protected", "AUC"): 0.975,
}

# Table 6: PSR (%) via IR152 for keys 1-5 (E7). "std" is the population
# standard deviation (ddof=0) of the five values, as recomputed from the table.
PAPER_TAB6 = {
    ("key1",): 95.47,
    ("key2",): 90.47,
    ("key3",): 91.91,
    ("key4",): 96.84,
    ("key5",): 92.87,
    ("std",): 2.33,
}

# Figure 5, panel titles (E6); the FR model is not stated.
PAPER_FIG5 = {
    ("celebahq", "original"): 0.90,
    ("celebahq", "protected"): 0.12,
    ("vggface2", "original"): 0.95,
    ("vggface2", "protected"): 0.05,
}

# Section 4.1 (E4); the dataset is not stated.
PAPER_FID = 37.73

# ── Tables ────────────────────────────────────────────────────────────────────

_MEASURED_KEY = "measured"
_NOT_RUN = "Chưa chạy"
_NO_PAPER_VALUE = "–"


def _format_table(
    rows: Sequence[Mapping[str, Any]],
    paper: Mapping[tuple, float] | None,
    digits: int,
) -> tuple[list[str], list[list[str]]]:
    """Return ``(header, body)`` strings for :func:`show_table`."""
    if not rows:
        raise ValueError("rows must be non-empty.")
    id_columns = [c for c in rows[0] if c != _MEASURED_KEY]

    header = [*id_columns, "Đo được"]
    if paper is not None:
        header += ["Bài báo", "Chênh lệch"]

    body: list[list[str]] = []
    seen: set[tuple] = set()
    n_matched = 0
    for row in rows:
        if set(row) != {*id_columns, _MEASURED_KEY}:
            raise ValueError(
                f"Every row needs the columns {id_columns} and "
                f"'{_MEASURED_KEY}', got {list(row)}."
            )
        key = tuple(row[c] for c in id_columns)
        if key in seen:
            raise ValueError(f"Duplicate table row {key}.")
        seen.add(key)

        measured = row[_MEASURED_KEY]
        cells = [str(value) for value in key]
        cells.append(_NOT_RUN if measured is None else f"{measured:.{digits}f}")
        if paper is not None:
            reference = paper.get(key)
            n_matched += reference is not None
            cells.append(
                _NO_PAPER_VALUE if reference is None else f"{reference:.{digits}f}"
            )
            cells.append(
                _NO_PAPER_VALUE
                if reference is None or measured is None
                else f"{measured - reference:+.{digits}f}"
            )
        body.append(cells)

    if paper is not None and n_matched == 0:
        raise ValueError(
            "No row matches a key in paper; expected keys like "
            f"{next(iter(paper), None)}, got rows like {next(iter(seen))}."
        )
    return header, body


def show_table(
    rows: Sequence[Mapping[str, Any]],
    paper: Mapping[tuple, float] | None = None,
    *,
    title: str | None = None,
    digits: int = 2,
) -> None:
    """Show measured values next to the paper's values and their difference.

    Args:
        rows: One dict per table row. The key ``'measured'`` holds the measured
            number, or ``None`` when it was not run (shown as "Chưa chạy").
            All other keys are identifying columns, shown in insertion order.
        paper: Optional mapping from the tuple of identifying values to the
            number printed in the paper, e.g. ``PAPER_TAB1``. Extra entries are
            ignored; rows without an entry show "–".
        title: Optional caption printed above the table.
        digits: Number of decimals.

    Raises:
        ValueError: If ``rows`` is empty, has duplicate or inconsistent rows,
            or if ``paper`` is given but matches no row at all.

    Note:
        The last column is ``measured - paper``.
    """
    header, body = _format_table(rows, paper, digits)
    widths = [max(map(len, column)) for column in zip(header, *body)]
    lines = [
        "  ".join(cell.ljust(width) for cell, width in zip(line, widths)).rstrip()
        for line in [header, ["-" * width for width in widths], *body]
    ]
    text = "\n".join(([title] if title else []) + lines)

    try:
        from IPython import get_ipython
        from IPython.display import display
    except ImportError:
        print(text)
        return
    if get_ipython() is None:
        print(text)
        return

    caption = f"<caption>{html.escape(title)}</caption>" if title else ""
    head = "".join(f"<th>{html.escape(cell)}</th>" for cell in header)
    lines_html = "".join(
        "<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in line) + "</tr>"
        for line in body
    )
    markup = (
        f"<table>{caption}<thead><tr>{head}</tr></thead>"
        f"<tbody>{lines_html}</tbody></table>"
    )
    display({"text/plain": text, "text/html": markup}, raw=True)


# ── Plots ─────────────────────────────────────────────────────────────────────

# Fixed categorical order; at most three series share a panel.
_COLORS = ("#257de0", "#f47230", "#00b894")
_INK = "#191919"
_INK_MUTED = "#666666"
_GRID = "#e4e4e4"
_PANEL_SIZE = 3.6


def _new_axes(n_rows: int, n_cols: int, height: float = _PANEL_SIZE) -> tuple[Any, Any]:
    """Create a figure with recessive grid and axes; always return a 2D axes array."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(_PANEL_SIZE * n_cols, height * n_rows),
        squeeze=False,
        layout="constrained",
    )
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(color=_GRID, linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(_GRID)
        ax.tick_params(which="both", colors=_INK_MUTED, labelsize=8, length=0)
        ax.title.set_color(_INK)
    return fig, axes


def _finish(fig: Any, title: str | None, save_path: str | None) -> None:
    """Add the figure title, optionally save a PNG, and show the figure."""
    import matplotlib.pyplot as plt

    if title:
        fig.suptitle(title, color=_INK, fontsize=11)
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=150)
    plt.show()


def _check_panels(panels: Mapping[str, Any]) -> None:
    if not panels:
        raise ValueError("panels must be non-empty.")


def _check_series(panel: str, series: Mapping[str, Any]) -> None:
    if not 1 <= len(series) <= len(_COLORS):
        raise ValueError(
            f"Panel '{panel}' needs 1 to {len(_COLORS)} series, got {len(series)}."
        )


def plot_roc(
    panels: Mapping[str, Mapping[str, Mapping[str, Any]]],
    *,
    title: str | None = None,
    save_path: str | None = None,
) -> None:
    """Plot ROC curves, one panel per FR model (paper Fig. 8, E3).

    Args:
        panels: ``{panel title: {series label: result of metrics.eer_auc}}``
            with one to three series per panel.
        title: Optional figure title.
        save_path: Optional PNG path.

    Note:
        The FMR axis is logarithmic so that low-FMR operating points stay
        visible; ROC points at FMR 0 are drawn on the left edge. The dashed
        line is ``FNMR = FMR``, where each curve reads its EER.
    """
    _check_panels(panels)
    fig, axes = _new_axes(1, len(panels))
    for ax, (panel, series) in zip(axes.flat, panels.items()):
        _check_series(panel, series)
        lowest = min(
            float(np.min(np.asarray(r["fpr"])[np.asarray(r["fpr"]) > 0]))
            for r in series.values()
        )
        lowest = min(lowest, 0.1)
        for color, (label, result) in zip(_COLORS, series.items()):
            ax.plot(
                np.maximum(result["fpr"], lowest),
                result["tpr"],
                color=color,
                linewidth=2,
                label=f"{label} (EER {result['eer']:.3f}, AUC {result['auc']:.3f})",
            )
        diagonal = np.geomspace(lowest, 1.0, 200)
        ax.plot(
            diagonal,
            1.0 - diagonal,
            color=_INK_MUTED,
            linewidth=1.5,
            linestyle=(0, (4, 3)),
            label="FNMR = FMR",
        )
        ax.set_xscale("log")
        ax.set_xlim(lowest, 1.0)
        ax.set_ylim(0.0, 1.02)
        ax.set_title(panel, fontsize=10)
        ax.set_xlabel("FMR", fontsize=9)
        ax.legend(fontsize=7, frameon=False, loc="lower right")
    axes[0, 0].set_ylabel("1 − FNMR", fontsize=9)
    _finish(fig, title, save_path)


def plot_scores(
    panels: Mapping[str, Mapping[str, np.ndarray]],
    *,
    thresholds: Mapping[str, float] | None = None,
    bins: int = 60,
    title: str | None = None,
    save_path: str | None = None,
) -> None:
    """Plot cosine score densities, one panel per FR model (paper Fig. 9, E3).

    Args:
        panels: ``{panel title: {series label: 1D score array}}`` with one to
            three series per panel, e.g. genuine and impostor scores.
        thresholds: Optional ``{panel title: decision threshold}``, drawn as a
            dashed vertical line.
        bins: Number of histogram bins shared by the series of a panel.
        title: Optional figure title.
        save_path: Optional PNG path.
    """
    _check_panels(panels)
    fig, axes = _new_axes(1, len(panels))
    for ax, (panel, series) in zip(axes.flat, panels.items()):
        _check_series(panel, series)
        scores = np.concatenate([np.asarray(s) for s in series.values()])
        edges = np.linspace(scores.min(), scores.max(), bins + 1)
        for color, (label, values) in zip(_COLORS, series.items()):
            density, _ = np.histogram(values, bins=edges, density=True)
            ax.stairs(density, edges, color=color, linewidth=2, label=label)
            ax.stairs(density, edges, color=color, alpha=0.1, fill=True)
        if thresholds is not None and panel in thresholds:
            ax.axvline(
                thresholds[panel],
                color=_INK_MUTED,
                linewidth=1.5,
                linestyle=(0, (4, 3)),
                label=f"Ngưỡng {thresholds[panel]:.3f}",
            )
        ax.set_title(panel, fontsize=10)
        ax.set_xlabel("Cosine", fontsize=9)
        ax.legend(fontsize=7, frameon=False)
    axes[0, 0].set_ylabel("Mật độ", fontsize=9)
    _finish(fig, title, save_path)


def plot_unlinkability(
    panels: Mapping[str, Mapping[str, Any]],
    *,
    title: str | None = None,
    save_path: str | None = None,
) -> None:
    """Plot mated / non-mated densities above the local score ``D(s)`` (Fig. 5, E6).

    Densities and ``D(s)`` have different scales, so they get separate axes
    that share the score axis instead of one dual-axis chart.

    Args:
        panels: ``{panel title: result of metrics.d_sys}``. ``D_sys`` is
            appended to each panel title.
        title: Optional figure title.
        save_path: Optional PNG path.
    """
    _check_panels(panels)
    fig, axes = _new_axes(2, len(panels), height=2.4)
    for column, (panel, result) in enumerate(panels.items()):
        top, bottom = axes[0, column], axes[1, column]
        centers = np.asarray(result["bin_centers"])
        for color, label, key in (
            (_COLORS[0], "Mated", "p_mated"),
            (_COLORS[1], "Non-mated", "p_non_mated"),
        ):
            top.plot(centers, result[key], color=color, linewidth=2, label=label)
            top.fill_between(centers, result[key], color=color, alpha=0.1, linewidth=0)
        top.set_title(f"{panel}\nD_sys = {result['d_sys']:.3f}", fontsize=10)
        top.legend(fontsize=7, frameon=False)
        top.tick_params(labelbottom=False)
        bottom.plot(centers, result["d_local"], color=_COLORS[2], linewidth=2)
        bottom.set_ylim(-0.02, 1.02)
        bottom.set_xlabel("Cosine", fontsize=9)
        bottom.sharex(top)
    axes[0, 0].set_ylabel("Mật độ", fontsize=9)
    axes[1, 0].set_ylabel("D(s)", fontsize=9)
    _finish(fig, title, save_path)


def show_grid(
    images: Sequence[Sequence[str]],
    column_titles: Sequence[str],
    *,
    row_titles: Sequence[str] | None = None,
    title: str | None = None,
    size: int = 256,
    save_path: str | None = None,
) -> None:
    """Show a grid of images read from disk (paper Fig. 6, 7, 11-16).

    Args:
        images: Rows of image paths; each row needs one path per column title.
        column_titles: Column headers.
        row_titles: Optional row labels, one per row.
        title: Optional figure title.
        size: Display resolution in pixels (images are resized to a square).
        save_path: Optional PNG path. The file contains faces: do not commit it.
    """
    import matplotlib.pyplot as plt
    from PIL import Image

    if not images or any(len(row) != len(column_titles) for row in images):
        raise ValueError(
            f"images must be non-empty and have {len(column_titles)} paths per row."
        )
    if row_titles is not None and len(row_titles) != len(images):
        raise ValueError(f"Expected {len(images)} row titles, got {len(row_titles)}.")

    fig, axes = plt.subplots(
        len(images),
        len(column_titles),
        figsize=(1.8 * len(column_titles), 1.9 * len(images)),
        squeeze=False,
        layout="constrained",
    )
    for i, row in enumerate(images):
        for j, path in enumerate(row):
            with Image.open(path) as img:
                axes[i, j].imshow(np.asarray(img.convert("RGB").resize((size, size))))
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            axes[i, j].spines[:].set_visible(False)
            if i == 0:
                axes[i, j].set_title(column_titles[j], fontsize=9, color=_INK)
        if row_titles is not None:
            axes[i, 0].set_ylabel(row_titles[i], fontsize=8, color=_INK_MUTED)
    _finish(fig, title, save_path)
