from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


from figure_io import OUT, DATA, read, relabel
EV=1.60218
SUMMARY_CSV=DATA/"strategy_summary.csv"
DETAIL_CSV=DATA/"strategy_detail.csv"
OFFLINE_CASE_AUDIT_CSV=DATA/"offline_dataset_case_audit.csv"
P1_DETAIL_CSV=DATA/"p1_probe_detail.csv"
REP_EF = 0.067097
REP_BIAS_INDEX = 18
REP_BIAS_VOLTAGE = 0.17

FNO_STRATEGY_DIRS = [
    "FNO_pure_operator",
    "FNO_nn_guided_damping",
    "FNO_defect_corrected_nn_burst",
    "FNO_continuation_short_nn_correction",
]

CASE_STRATEGIES = [
    "traditional",
    "MLP_pure_operator",
    "FNO_pure_operator",
    "FNO_nn_guided_damping",
    "FNO_defect_corrected_nn_burst",
    "FNO_continuation_short_nn_correction",
]

DISPLAY_NAME = {
    "traditional": "Conventional",
    "MLP_pure_operator": "Pure MLP",
    "FNO_pure_operator": "Pure FNO",
    "FNO_nn_guided_damping": "FNO-GD",
    "FNO_defect_corrected_nn_burst": "FNO-DC",
    "FNO_continuation_short_nn_correction": "FNO-CC",
}

COLORS = {
    "traditional": "#303030",
    "MLP": "#cc6677",
    "U-Net": "#ddcc77",
    "DeepONet": "#117733",
    "FNO": "#4477aa",
    "MLP_pure_operator": "#cc6677",
    "FNO_pure_operator": "#4477aa",
    "FNO_nn_guided_damping": "#228833",
    "FNO_defect_corrected_nn_burst": "#ee7733",
    "FNO_continuation_short_nn_correction": "#aa4499",
}

DIAGRAM = {
    "ink": "#17233c",
    "muted": "#5d6678",
    "line": "#8b95a7",
    "blue": "#3269a8",
    "blue_fill": "#eaf2fb",
    "teal": "#16837f",
    "teal_fill": "#e7f5f3",
    "orange": "#d8641b",
    "orange_fill": "#fff1e7",
    "purple": "#7355a6",
    "purple_fill": "#f1edfa",
    "rose": "#c6426e",
    "rose_fill": "#faebf1",
    "green": "#3b7f45",
    "green_fill": "#edf6ea",
    "gold": "#a87516",
    "gold_fill": "#fff7dc",
}


@dataclass
class FigureResult:
    filename: str
    source: str
    note: str


def maybe_float(value: str | float | int | None) -> float:
    if value is None:
        return math.nan
    if isinstance(value, (float, int)):
        return float(value)
    text = str(value).strip()
    if not text:
        return math.nan
    if text.lower() in {"true", "false"}:
        return 1.0 if text.lower() == "true" else 0.0
    try:
        return float(text)
    except ValueError:
        return math.nan


def maybe_bool(value: str | bool | None) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def finite(value: float) -> bool:
    return math.isfinite(value)


def savefig(fig, filename):
    if filename in ("fig1_workflow_comparison.pdf","fig12_p1_density_vs_potential_transfer.pdf"):
        relabel(fig)
    fig.savefig(OUT/filename, bbox_inches="tight")
    plt.close(fig)
    return filename

def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "-",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def get_strategy_summary(rows: list[dict[str, str]], strategy_dir: str) -> dict[str, str] | None:
    for row in rows:
        if row.get("strategy_dir") == strategy_dir:
            return row
    return None


def diagram_canvas(figsize: tuple[float, float]) -> tuple[plt.Figure, plt.Axes]:
    fig = plt.figure(figsize=figsize, facecolor="white")
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.98])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    return fig, ax


def diagram_box(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    text: str,
    *,
    edge: str,
    face: str = "white",
    fontsize: float = 10,
    weight: str = "normal",
    linestyle: str = "-",
    linewidth: float = 1.25,
    zorder: float = 2,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.006,rounding_size=0.012",
        facecolor=face,
        edgecolor=edge,
        linewidth=linewidth,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=DIAGRAM["ink"],
        fontweight=weight,
        linespacing=1.25,
        zorder=zorder + 1,
    )
    return patch


def diagram_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = DIAGRAM["ink"],
    linewidth: float = 1.35,
    linestyle: str = "-",
    mutation_scale: float = 12,
    connectionstyle: str = "arc3,rad=0",
    zorder: float = 3,
) -> FancyArrowPatch:
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        linewidth=linewidth,
        linestyle=linestyle,
        color=color,
        connectionstyle=connectionstyle,
        shrinkA=1.5,
        shrinkB=1.5,
        zorder=zorder,
    )
    ax.add_patch(arrow)
    return arrow


def draw_curve(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    kind: str,
    color: str,
    linestyle: str = "-",
    linewidth: float = 1.4,
) -> None:
    xs = np.linspace(0, 1, 160)
    if kind == "potential":
        values = 0.58 + 0.22 * np.cos(4 * np.pi * xs) + 0.08 * np.cos(2 * np.pi * xs)
    elif kind == "density":
        values = 0.12 + 0.78 * (
            0.92 * np.exp(-((xs - 0.31) / 0.13) ** 2)
            + np.exp(-((xs - 0.72) / 0.14) ** 2)
        )
        values /= values.max()
    elif kind == "wave":
        envelope = np.exp(-((xs - 0.5) / 0.28) ** 2)
        values = 0.5 + 0.36 * envelope * np.sin(14 * np.pi * xs)
    else:
        values = 0.5 + 0.28 * np.sin(2 * np.pi * xs)
    ax.plot(
        x + width * xs,
        y + height * values,
        color=color,
        linestyle=linestyle,
        linewidth=linewidth,
        solid_capstyle="round",
        clip_on=False,
        zorder=5,
    )


def draw_grid(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    rows: int,
    cols: int,
    colors: list[str],
    edge: str = "#667085",
    linewidth: float = 0.45,
) -> None:
    cell_w = width / cols
    cell_h = height / rows
    for row in range(rows):
        for col in range(cols):
            color = colors[min(row, len(colors) - 1)]
            ax.add_patch(
                Rectangle(
                    (x + col * cell_w, y + (rows - row - 1) * cell_h),
                    cell_w,
                    cell_h,
                    facecolor=color,
                    edgecolor=edge,
                    linewidth=linewidth,
                    zorder=3,
                )
            )


def draw_conditions(ax: plt.Axes, x: float, y: float, width: float, height: float, color: str) -> None:
    labels = ["Bias", "Doping", "Heterostructure"]
    segment = width / 3
    for index, label in enumerate(labels):
        left = x + index * segment
        ax.text(
            left + segment / 2,
            y + height * 0.88,
            label,
            ha="center",
            va="center",
            fontsize=7.2 if index == 2 else 8.5,
            color=DIAGRAM["ink"],
        )
        if index == 0:
            ax.text(left + segment * 0.02, y + height * 0.54, r"$V$", ha="left", va="center", fontsize=7.2, color=DIAGRAM["ink"])
        elif index == 1:
            ax.text(left + segment * 0.02, y + height * 0.54, r"$N_D$", ha="left", va="center", fontsize=7.2, color=DIAGRAM["ink"])
        ax.text(left + segment * 0.90, y + height * 0.09, r"$x$", ha="right", va="center", fontsize=7.2, color=DIAGRAM["ink"])
        if index < 2:
            sx = np.array([0.08, 0.28, 0.28, 0.58, 0.58, 0.82])
            sy = np.array([0.22, 0.22, 0.58, 0.58, 0.22, 0.22])
            ax.plot(
                left + segment * sx,
                y + height * sy,
                color=color,
                linewidth=1.2,
                zorder=5,
            )
        else:
            for level, alpha in enumerate([0.20, 0.38, 0.20]):
                ax.add_patch(
                    Rectangle(
                        (left + segment * 0.16, y + height * (0.18 + level * 0.2)),
                        segment * 0.68,
                        height * 0.18,
                        facecolor=color,
                        edgecolor=color,
                        alpha=alpha,
                        linewidth=0.8,
                        zorder=4,
                    )
                )


def fig1_workflow_comparison() -> FigureResult:
    fig, ax = diagram_canvas((12.0, 6.5))
    ax.plot([0.5, 0.5], [0.055, 0.92], color="#a9b0bc", linewidth=1.0)
    ax.text(
        0.25,
        0.955,
        "Traditional self-consistent solver",
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold",
        color=DIAGRAM["ink"],
    )
    ax.text(
        0.75,
        0.955,
        "Neural-network accelerated solver",
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold",
        color=DIAGRAM["ink"],
    )

    for offset, accent, fill, learned in [
        (0.0, DIAGRAM["orange"], DIAGRAM["orange_fill"], False),
        (0.5, DIAGRAM["teal"], DIAGRAM["teal_fill"], True),
    ]:
        diagram_box(
            ax,
            0.035 + offset,
            0.735,
            0.18,
            0.15,
            "",
            edge=DIAGRAM["blue"],
            face=DIAGRAM["blue_fill"],
        )
        ax.text(
            0.125 + offset,
            0.855,
            r"Potential $U_k(x)$",
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color=DIAGRAM["ink"],
        )
        draw_curve(
            ax,
            0.06 + offset,
            0.75,
            0.13,
            0.05,
            kind="potential",
            color=DIAGRAM["blue"],
        )
        ax.text(0.048 + offset, 0.78, r"$U$", ha="center", va="center", fontsize=8.2, color=DIAGRAM["ink"])
        ax.text(0.198 + offset, 0.748, r"$x$", ha="center", va="center", fontsize=8.2, color=DIAGRAM["ink"])
        diagram_box(
            ax,
            0.26 + offset,
            0.735,
            0.205,
            0.15,
            "",
            edge=DIAGRAM["blue"],
            face="#f8fafc",
        )
        ax.text(
            0.3625 + offset,
            0.855,
            "Device conditions",
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color=DIAGRAM["ink"],
        )
        draw_conditions(ax, 0.275 + offset, 0.748, 0.175, 0.08, DIAGRAM["blue"])

        solver_title = "Neural density model" if learned else "Quantum transport solver"
        solver_subtitle = "ML / neural network" if learned else "Schrödinger / NEGF / Wigner"
        diagram_box(
            ax,
            0.14 + offset,
            0.515,
            0.235,
            0.13,
            "",
            edge=accent,
            face=fill,
        )
        ax.text(
            0.2575 + offset,
            0.625,
            solver_title,
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color=DIAGRAM["ink"],
        )
        ax.text(
            0.2575 + offset,
            0.598,
            solver_subtitle,
            ha="center",
            va="center",
            fontsize=9.2,
            color=DIAGRAM["muted"],
        )
        if learned:
            for layer, x_layer in enumerate([0.195, 0.25, 0.305]):
                count = 3 if layer != 1 else 4
                for node in range(count):
                    y_node = 0.53 + node * (0.045 / max(count - 1, 1))
                    ax.scatter(
                        [x_layer + offset],
                        [y_node],
                        s=20,
                        facecolor="white",
                        edgecolor=accent,
                        linewidth=0.8,
                        zorder=6,
                    )
                if layer < 2:
                    next_count = 4 if layer == 0 else 3
                    for node in range(count):
                        y1 = 0.53 + node * (0.045 / max(count - 1, 1))
                        for next_node in range(next_count):
                            y2 = 0.53 + next_node * (0.045 / max(next_count - 1, 1))
                            ax.plot(
                                [x_layer + offset, [0.25, 0.305][layer] + offset],
                                [y1, y2],
                                color=accent,
                                linewidth=0.35,
                                alpha=0.7,
                                zorder=4,
                            )
        else:
            draw_curve(
                ax,
                0.175 + offset,
                0.53,
                0.165,
                0.05,
                kind="wave",
                color=accent,
            )
            ax.text(0.164 + offset, 0.558, r"$\psi$", ha="center", va="center", fontsize=8.2, color=DIAGRAM["ink"])
            ax.text(0.346 + offset, 0.526, r"$x$", ha="center", va="center", fontsize=8.2, color=DIAGRAM["ink"])

        density_label = r"Predicted density $\widehat n_k(x)$" if learned else r"Electron density $n_k(x)$"
        diagram_box(
            ax,
            0.15 + offset,
            0.305,
            0.215,
            0.12,
            "",
            edge=accent,
            face="#ffffff",
        )
        ax.text(
            0.2575 + offset,
            0.405,
            density_label,
            ha="center",
            va="center",
            fontsize=10.2,
            fontweight="bold",
            color=DIAGRAM["ink"],
        )
        draw_curve(
            ax,
            0.18 + offset,
            0.315,
            0.155,
            0.05,
            kind="density",
            color=accent,
        )
        ax.text(0.169 + offset, 0.343, r"$n$", ha="center", va="center", fontsize=8.2, color=DIAGRAM["ink"])
        ax.text(0.346 + offset, 0.313, r"$x$", ha="center", va="center", fontsize=8.2, color=DIAGRAM["ink"])
        diagram_box(
            ax,
            0.15 + offset,
            0.105,
            0.215,
            0.12,
            "",
            edge=accent,
            face="#ffffff",
        )
        ax.text(
            0.2575 + offset,
            0.205,
            "Poisson solver",
            ha="center",
            va="center",
            fontsize=10.3,
            fontweight="bold",
            color=DIAGRAM["ink"],
        )
        draw_curve(
            ax,
            0.18 + offset,
            0.125,
            0.155,
            0.055,
            kind="potential",
            color=accent,
        )
        ax.text(0.169 + offset, 0.15, r"$\phi$", ha="center", va="center", fontsize=8.2, color=DIAGRAM["ink"])
        ax.text(0.346 + offset, 0.12, r"$x$", ha="center", va="center", fontsize=8.2, color=DIAGRAM["ink"])

        diagram_arrow(ax, (0.125 + offset, 0.735), (0.205 + offset, 0.65), color=accent)
        diagram_arrow(ax, (0.36 + offset, 0.735), (0.31 + offset, 0.65), color=accent)
        diagram_arrow(ax, (0.257 + offset, 0.515), (0.257 + offset, 0.425), color=accent)
        diagram_arrow(ax, (0.257 + offset, 0.305), (0.257 + offset, 0.225), color=accent)
        channel_x = 0.018 if not learned else 0.515
        box_x = 0.15 + offset
        ax.plot(
            [box_x, channel_x, channel_x],
            [0.16, 0.16, 0.81],
            color=accent,
            linewidth=1.35,
            solid_capstyle="round",
            zorder=3,
        )
        diagram_arrow(ax, (channel_x, 0.81), (0.035 + offset, 0.81), color=accent)
        label_x = 0.022 if not learned else 0.52
        ax.text(
            label_x,
            0.44,
            "updated\n" + r"$U_{k+1}(x)$",
            ha="left",
            va="center",
            fontsize=9.5,
            color=accent,
            fontweight="bold",
            linespacing=1.3,
        )

    path = savefig(fig, "fig1_workflow_comparison.pdf")
    return FigureResult(
        Path(path).name,
        "Programmatic schematic",
        "Generated a vector comparison of conventional and neural-density self-consistent loops.",
    )


def fig2_dataset_construction() -> FigureResult:
    fig, ax = diagram_canvas((12.0, 6.5))
    title_y = 0.945
    sections = [
        (0.09, ".mat files"),
        (0.325, "iteration history"),
        (0.54, "preprocess"),
    ]
    for x, text in sections:
        ax.text(
            x,
            title_y,
            text,
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold",
            color=DIAGRAM["ink"],
        )

    for index in range(4):
        ax.add_patch(
            Rectangle(
                (0.025 + index * 0.012, 0.60 - index * 0.026),
                0.12,
                0.27,
                facecolor="white",
                edgecolor=DIAGRAM["blue"],
                linewidth=1.1,
                zorder=2 + index,
            )
        )
    ax.text(
        0.121,
        0.72,
        "sample_1.mat\n\n...\n\nsample_M.mat",
        ha="center",
        va="center",
        fontsize=10.0,
        color=DIAGRAM["ink"],
        linespacing=1.25,
        zorder=7,
    )
    diagram_box(
        ax,
        0.018,
        0.14,
        0.16,
        0.35,
        "",
        edge=DIAGRAM["blue"],
        face="#ffffff",
    )
    ax.text(
        0.098,
        0.46,
        "Each .mat file contains",
        ha="center",
        va="center",
        fontsize=9.7,
        fontweight="bold",
        color=DIAGRAM["ink"],
    )
    stored_rows = [
        ("U_history", r"$[N_x \times N_{iter}]$"),
        ("n_history", r"$[N_x \times N_{iter}]$"),
        ("dU_history", r"$[N_x \times N_{iter}]$"),
    ]
    for (name, shape), y in zip(stored_rows, [0.405, 0.35, 0.295]):
        diagram_box(
            ax,
            0.029,
            y - 0.021,
            0.138,
            0.042,
            "",
            edge="#7aa7d8",
            face=DIAGRAM["blue_fill"],
            linewidth=0.8,
        )
        ax.text(0.043, y, name, ha="left", va="center", fontsize=8.4, color=DIAGRAM["blue"], fontweight="bold")
        ax.text(0.158, y, shape, ha="right", va="center", fontsize=8.2, color=DIAGRAM["ink"])
    ax.plot([0.03, 0.166], [0.259, 0.259], color=DIAGRAM["line"], linewidth=0.8, linestyle="--")
    ax.text(0.098, 0.235, "metadata", ha="center", va="center", fontsize=9.5, fontweight="bold", color=DIAGRAM["ink"])
    diagram_box(
        ax,
        0.032,
        0.188,
        0.132,
        0.038,
        r"$E_f$   (scalar)",
        edge=DIAGRAM["teal"],
        face=DIAGRAM["green_fill"],
        fontsize=8.6,
        linewidth=0.8,
    )
    diagram_box(
        ax,
        0.032,
        0.145,
        0.132,
        0.038,
        r"$N_D$   (scalar)",
        edge=DIAGRAM["teal"],
        face=DIAGRAM["green_fill"],
        fontsize=8.6,
        linewidth=0.8,
    )

    diagram_box(
        ax,
        0.205,
        0.14,
        0.22,
        0.74,
        "",
        edge=DIAGRAM["blue"],
        face="#ffffff",
    )
    ax.text(0.315, 0.845, r"$U_k(x)$", ha="center", va="center", fontsize=13, fontweight="bold", color=DIAGRAM["blue"])
    matrix_x = [0.235, 0.287, 0.372]
    matrix_labels = [r"$k=1$", r"$2$", r"$N_{iter}$"]
    for x, label in zip(matrix_x, matrix_labels):
        ax.text(x + 0.017, 0.803, label, ha="center", va="center", fontsize=8.6, color=DIAGRAM["ink"])
        draw_grid(
            ax,
            x,
            0.68,
            0.034,
            0.10,
            rows=6,
            cols=3,
            colors=["#edf4fb", "#dae8f7", "#c5dcf2", "#a7cae9", "#75a9d8", "#3f82c4"],
            edge="#58708f",
            linewidth=0.35,
        )
    ax.text(0.337, 0.735, r"$\cdots$", ha="center", va="center", fontsize=13, color=DIAGRAM["ink"])
    ax.text(0.221, 0.73, r"$x$", ha="center", va="center", fontsize=9.3, color=DIAGRAM["ink"])
    for idx, style in enumerate(["-", "--", ":"]):
        draw_curve(
            ax,
            0.23,
            0.555 - idx * 0.008,
            0.175,
            0.075,
            kind="potential",
            color=DIAGRAM["blue"],
            linestyle=style,
            linewidth=1.05,
        )
    ax.plot([0.224, 0.41], [0.525, 0.525], color="#c6cad1", linewidth=0.8)
    ax.text(0.315, 0.485, r"$n_k(x)$", ha="center", va="center", fontsize=13, fontweight="bold", color=DIAGRAM["teal"])
    for x, label in zip(matrix_x, matrix_labels):
        ax.text(x + 0.017, 0.448, label, ha="center", va="center", fontsize=8.6, color=DIAGRAM["ink"])
        draw_grid(
            ax,
            x,
            0.325,
            0.034,
            0.10,
            rows=6,
            cols=3,
            colors=["#e7f5f2", "#d1ece7", "#b5e1da", "#8fd2c8", "#5dbbae", "#24998a"],
            edge="#426f6b",
            linewidth=0.35,
        )
    ax.text(0.337, 0.38, r"$\cdots$", ha="center", va="center", fontsize=13, color=DIAGRAM["ink"])
    ax.text(0.221, 0.375, r"$x$", ha="center", va="center", fontsize=9.3, color=DIAGRAM["ink"])
    for idx, style in enumerate(["-", "--", ":"]):
        draw_curve(
            ax,
            0.23,
            0.195 - idx * 0.008,
            0.175,
            0.075,
            kind="density",
            color=DIAGRAM["teal"],
            linestyle=style,
            linewidth=1.05,
        )

    diagram_box(
        ax,
        0.455,
        0.14,
        0.15,
        0.74,
        "",
        edge=DIAGRAM["teal"],
        face="#f8fbfb",
    )
    preprocessing = [
        ("1", "1. filter valid\niterations", DIAGRAM["orange"]),
        ("2", "2. interpolate to\ncommon 1D grid", DIAGRAM["teal"]),
        ("3", "3. normalize", DIAGRAM["blue"]),
        ("4", "4. add coordinate\nand doping-condition\nchannels", DIAGRAM["purple"]),
    ]
    y_positions = [0.79, 0.61, 0.42, 0.23]
    for (number, label, color), y in zip(preprocessing, y_positions):
        ax.scatter([0.48], [y], s=150, facecolor="white", edgecolor=color, linewidth=1.3, zorder=5)
        ax.text(0.48, y, number, ha="center", va="center", fontsize=9.2, fontweight="bold", color=color, zorder=6)
        label_size = 8.2 if number == "4" else 8.8
        ax.text(0.505, y, label, ha="left", va="center", fontsize=label_size, color=color, fontweight="bold", linespacing=1.2)
    for y1, y2 in zip(y_positions[:-1], y_positions[1:]):
        diagram_arrow(ax, (0.53, y1 - 0.06), (0.53, y2 + 0.06), color=DIAGRAM["blue"], mutation_scale=9)

    diagram_box(
        ax,
        0.64,
        0.49,
        0.34,
        0.39,
        "",
        edge=DIAGRAM["blue"],
        face="#ffffff",
    )
    ax.plot([0.83, 0.83], [0.49, 0.88], color="#aeb5c0", linewidth=0.8)
    ax.text(0.735, 0.84, "input", ha="center", va="center", fontsize=12, fontweight="bold", color=DIAGRAM["blue"])
    ax.text(0.735, 0.795, r"$[U,\;x/L,\;\log_{10}(N_D)]$", ha="center", va="center", fontsize=10)
    ax.text(0.735, 0.73, "grid points", ha="center", va="center", fontsize=9, color=DIAGRAM["ink"])
    draw_grid(
        ax,
        0.69,
        0.545,
        0.09,
        0.15,
        rows=6,
        cols=5,
        colors=["#d9e8f7", "#d9e8f7", "#dff1ee", "#dff1ee", "#e9f4dc", "#e9f4dc"],
    )
    ax.text(0.675, 0.62, "samples", ha="center", va="center", fontsize=8.5, color=DIAGRAM["ink"], rotation=90)
    ax.text(0.797, 0.665, r"$U$", ha="left", va="center", fontsize=9.5, color=DIAGRAM["ink"])
    ax.text(0.797, 0.62, r"$x/L$", ha="left", va="center", fontsize=9.5, color=DIAGRAM["ink"])
    ax.text(0.797, 0.575, r"$\log_{10}(N_D)$", ha="left", va="center", fontsize=8.7, color=DIAGRAM["ink"])
    ax.text(0.805, 0.53, "channels", ha="center", va="center", fontsize=8.3, color=DIAGRAM["ink"], rotation=28)
    ax.text(0.905, 0.84, "target", ha="center", va="center", fontsize=12, fontweight="bold", color=DIAGRAM["teal"])
    ax.text(0.905, 0.795, r"$n(x)$", ha="center", va="center", fontsize=10.5)
    ax.text(0.905, 0.73, "grid points", ha="center", va="center", fontsize=9, color=DIAGRAM["ink"])
    draw_grid(
        ax,
        0.865,
        0.545,
        0.08,
        0.15,
        rows=6,
        cols=5,
        colors=["#d9efea", "#c9e8e1", "#b9e0d8", "#a9d8cf", "#99d0c6", "#89c8bd"],
    )
    ax.text(0.85, 0.62, "samples", ha="center", va="center", fontsize=8.5, color=DIAGRAM["ink"], rotation=90)
    diagram_arrow(ax, (0.815, 0.62), (0.85, 0.62), color=DIAGRAM["teal"], mutation_scale=11)

    diagram_box(
        ax,
        0.64,
        0.14,
        0.34,
        0.22,
        "",
        edge=DIAGRAM["blue"],
        face="#ffffff",
    )
    split_specs = [
        ("train", 0.66, DIAGRAM["blue_fill"], DIAGRAM["blue"]),
        ("val", 0.775, DIAGRAM["gold_fill"], DIAGRAM["gold"]),
        ("test", 0.89, DIAGRAM["green_fill"], DIAGRAM["green"]),
    ]
    for label, x, face, edge in split_specs:
        diagram_box(ax, x, 0.19, 0.07, 0.10, "", edge=edge, face=face)
        draw_grid(
            ax,
            x + 0.015,
            0.205,
            0.04,
            0.04,
            rows=3,
            cols=4,
            colors=[face, face, face],
            edge=edge,
            linewidth=0.35,
        )
        ax.text(x + 0.035, 0.275, label, ha="center", va="center", fontsize=9.5, fontweight="bold", color=edge)
    ax.text(0.81, 0.395, "train / val / test", ha="center", va="center", fontsize=11.5, fontweight="bold", color=DIAGRAM["ink"])
    diagram_arrow(ax, (0.81, 0.49), (0.81, 0.405), color=DIAGRAM["teal"], mutation_scale=11)

    diagram_arrow(ax, (0.18, 0.52), (0.205, 0.52), color=DIAGRAM["blue"], mutation_scale=12)
    diagram_arrow(ax, (0.425, 0.52), (0.455, 0.52), color=DIAGRAM["blue"], mutation_scale=12)
    diagram_arrow(ax, (0.605, 0.52), (0.64, 0.52), color=DIAGRAM["teal"], mutation_scale=12)

    legend_specs = [
        (0.04, DIAGRAM["blue"], "data source"),
        (0.18, DIAGRAM["teal"], "data flow"),
        (0.31, DIAGRAM["orange"], "filtering (quality control)"),
    ]
    for x, color, label in legend_specs:
        diagram_arrow(ax, (x, 0.055), (x + 0.035, 0.055), color=color, mutation_scale=10)
        ax.text(x + 0.045, 0.055, label, ha="left", va="center", fontsize=8.5, color=DIAGRAM["ink"])

    path = savefig(fig, "fig2_dataset_construction.pdf")
    return FigureResult(
        Path(path).name,
        "Programmatic schematic",
        "Generated a vector data pipeline from stored trajectories to case-level learning splits.",
    )


def fig7_fno_speedup_error_pareto() -> FigureResult:
    rows = read_csv_rows(SUMMARY_CSV)
    strategies = FNO_STRATEGY_DIRS
    metric_specs = [
        ("mean_u_rel_l2", "U RelL2"),
        ("mean_n_rel_l2", "n RelL2"),
        ("mean_current_rel_error_nonzero", "current-density error"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.6), constrained_layout=True)
    pareto_labels = {
        "FNO_pure_operator": "Pure",
        "FNO_nn_guided_damping": "FNO-GD",
        "FNO_defect_corrected_nn_burst": "FNO-DC",
        "FNO_continuation_short_nn_correction": "FNO-CC",
    }
    label_offsets = {
        "FNO_pure_operator": (4, 4),
        "FNO_nn_guided_damping": (4, 4),
        "FNO_defect_corrected_nn_burst": (4, -8),
        "FNO_continuation_short_nn_correction": (4, 6),
    }
    for ax, (err_field, title) in zip(axes, metric_specs):
        for strategy in strategies:
            row = get_strategy_summary(rows, strategy)
            if not row:
                continue
            speed = maybe_float(row.get("aggregate_gummel_speedup_valid"))
            err = maybe_float(row.get(err_field))
            if not finite(speed) or not finite(err) or err <= 0:
                continue
            ax.scatter(speed, err, s=70, color=COLORS[strategy], edgecolor="white", zorder=3)
            ax.annotate(
                pareto_labels.get(strategy, DISPLAY_NAME[strategy]),
                xy=(speed, err),
                xytext=label_offsets.get(strategy, (4, 4)),
                textcoords="offset points",
                fontsize=7,
                ha="left",
                va="center",
            )
        ax.set_yscale("log")
        ax.set_xlabel("paired self-consistent-loop speedup")
        ax.set_ylabel(title)
        ax.set_title(title)
    path = savefig(fig, "fig7_fno_speedup_error_pareto.pdf")
    return FigureResult(Path(path).name, "strategy_summary.csv", "Generated FNO Pareto figure.")


def fig9_residual_convergence_case() -> FigureResult:
    fig, ax = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
    for strategy in CASE_STRATEGIES:
        residual = np.array(read("representative_case.json")[strategy]["residual"])
        residual = residual[np.isfinite(residual)]
        if residual.size == 0:
            continue
        x = np.arange(1, residual.size + 1)
        is_mlp = strategy == "MLP_pure_operator"
        ax.semilogy(
            x,
            residual,
            marker="s" if is_mlp else "o",
            markersize=3,
            linewidth=1.8 if is_mlp else 1.5,
            linestyle="--" if is_mlp else "-",
            color=COLORS[strategy],
            label=DISPLAY_NAME[strategy],
            zorder=4 if is_mlp else 2,
        )
    ax.axhline(1e-6, color="#555555", linestyle="--", linewidth=1.0, label="tolerance")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Update norm")
    ax.set_title(f"Update norm history, $E_f={REP_EF/EV:.4f}$ eV, $U_b$={REP_BIAS_VOLTAGE:.2f} V")
    ax.legend(frameon=False, ncol=2, fontsize=7, loc="upper right")
    path = savefig(fig, "fig9_residual_convergence_case.pdf")
    return FigureResult(
        Path(path).name,
        "strategy_diagnostics.residual_history",
        "Generated six-strategy residual convergence including the uniform-1e-6 MLP pure operator.",
    )


def fig10_profile_comparison_case() -> FigureResult:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8), constrained_layout=True)
    for strategy in CASE_STRATEGIES:
        data = read("representative_case.json")[strategy]
        u = np.array(data["u"])
        n = np.array(data["n"])
        nx = max(u.size, n.size)
        x_u = np.linspace(0.0, 1.0, u.size)
        x_n = np.linspace(0.0, 1.0, n.size)
        is_mlp = strategy == "MLP_pure_operator"
        line_kwargs = {
            "linewidth": 1.8 if is_mlp else 1.4,
            "linestyle": "--" if is_mlp else "-",
            "color": COLORS[strategy],
            "label": DISPLAY_NAME[strategy],
            "zorder": 4 if is_mlp else 2,
        }
        axes[0].plot(x_u, u, **line_kwargs)
        axes[1].plot(x_n, n, **line_kwargs)
    axes[0].set_title("Final potential")
    axes[0].set_xlabel("$x/L$")
    axes[0].set_ylabel("$U(x)$")
    axes[1].set_title("Final density")
    axes[1].set_xlabel("$x/L$")
    axes[1].set_ylabel("$n(x)$")
    axes[1].ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
    axes[0].legend(frameon=False, fontsize=7, ncol=2, loc="upper right")
    fig.suptitle(f"Profile comparison, $E_f={REP_EF/EV:.4f}$ eV, $U_b$={REP_BIAS_VOLTAGE:.2f} V", y=1.05, fontsize=11)
    path = savefig(fig, "fig10_profile_comparison_case.pdf")
    return FigureResult(
        Path(path).name,
        "outputuv_full u/n_history",
        "Generated six-strategy U/n profiles including the uniform-1e-6 MLP pure operator.",
    )


def build_heatmap(rows: list[dict[str, str]], strategy: str, metric: str) -> tuple[np.ndarray, list[float], list[float]]:
    srows = [row for row in rows if row.get("strategy_dir") == strategy]
    efs = sorted({maybe_float(row["ef"]) for row in srows if finite(maybe_float(row["ef"]))})
    biases = sorted({maybe_float(row["bias_voltage"]) for row in srows if finite(maybe_float(row["bias_voltage"]))})
    grid = np.full((len(efs), len(biases)), np.nan)
    ef_index = {ef: i for i, ef in enumerate(efs)}
    bias_index = {bias: j for j, bias in enumerate(biases)}
    for row in srows:
        ef = maybe_float(row.get("ef"))
        bias = maybe_float(row.get("bias_voltage"))
        value = maybe_float(row.get(metric))
        if not maybe_bool(row.get("strict_converged")) or not maybe_bool(row.get("finite_profile")):
            value = math.nan
        if finite(ef) and finite(bias) and finite(value) and value > 0:
            grid[ef_index[ef], bias_index[bias]] = value
    return grid, efs, biases


def fig11_error_heatmap() -> FigureResult:
    rows = read_csv_rows(DETAIL_CSV)
    strategies = ["MLP_pure_operator", "FNO_pure_operator", "FNO_nn_guided_damping", "FNO_defect_corrected_nn_burst"]
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.6), constrained_layout=True, sharex=True, sharey=True)
    axes = axes.ravel()
    grids = []
    for strategy in strategies:
        grid, efs, biases = build_heatmap(rows, strategy, "u_rel_l2")
        grids.append(grid)
    all_values = np.concatenate([g[np.isfinite(g)] for g in grids if np.isfinite(g).any()])
    vmin = max(float(np.nanmin(all_values)), 1e-8) if all_values.size else 1e-8
    vmax = float(np.nanmax(all_values)) if all_values.size else 1.0
    norm = LogNorm(vmin=vmin, vmax=vmax)
    image = None
    for ax, strategy, grid in zip(axes, strategies, grids):
        grid, efs, biases = build_heatmap(rows, strategy, "u_rel_l2")
        masked = np.ma.masked_invalid(grid)
        image = ax.imshow(masked, aspect="auto", origin="lower", cmap="viridis", norm=norm)
        ax.set_title(DISPLAY_NAME[strategy])
        ax.set_xticks(np.arange(0, len(biases), max(1, len(biases) // 6)))
        ax.set_xticklabels([f"{biases[i]:.2f}" for i in ax.get_xticks().astype(int)], rotation=35, ha="right")
        ax.set_yticks(np.arange(len(efs)))
        ax.set_yticklabels([f"{ef/EV:.4f}" for ef in efs])
        ax.set_xlabel("Bias (V)")
        ax.set_ylabel("$E_f$ (eV)")
        ax.set_facecolor("#eeeeee")
    if image is not None:
        cbar = fig.colorbar(image, ax=axes, shrink=0.88)
        cbar.set_label("$U$ RelL2")
    path = savefig(fig, "fig11_error_heatmap.pdf")
    return FigureResult(Path(path).name, "strategy_detail.csv", "Generated Ef-bias U RelL2 heatmaps.")


def fig12_p1_density_vs_potential_transfer() -> FigureResult:
    rows = read_csv_rows(P1_DETAIL_CSV)
    models = [
        ("MLP offline-best", "#943c12", "^"),
        ("FNO offline-best", "#155a8a", "o"),
    ]
    fig, ax = plt.subplots(figsize=(5.15, 3.65), constrained_layout=True)
    for model_name, color, marker in models:
        model_rows = [
            row
            for row in rows
            if row.get("model_name") == model_name
            and maybe_bool(row.get("finite"))
            and maybe_float(row.get("density_rel_l2")) > 0
            and maybe_float(row.get("potential_next_rel_l2")) > 0
        ]
        assert len(model_rows) == 100, model_name
        ax.scatter(
            [maybe_float(row["density_rel_l2"]) for row in model_rows],
            [maybe_float(row["potential_next_rel_l2"]) for row in model_rows],
            s=28,
            marker=marker,
            facecolors="none" if marker == "^" else color,
            edgecolors=color,
            linewidths=1.05 if marker == "^" else .45,
            label=model_name,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Same-state density RelL2", fontsize=12)
    ax.set_ylabel("Next-potential RelL2", fontsize=12)
    ax.set_title("Density error versus propagated potential error", fontsize=12.5, pad=7)
    ax.tick_params(which="major", labelsize=10.5, colors="#202020")
    ax.set_axisbelow(True)
    ax.grid(False, which="minor")
    ax.grid(True, which="major", color="#d5d9db", linewidth=.6, alpha=1)
    ax.legend(frameon=False, fontsize=10.5, loc="upper left")
    path = savefig(fig, "fig12_p1_density_vs_potential_transfer.pdf")
    return FigureResult(
        Path(path).name,
        "P1 p1_probe_detail.csv",
        "Generated checkpoint-consistent same-state perturbation comparison.",
    )


def fig13_offline_dataset_distribution() -> FigureResult:
    rows = read_csv_rows(OFFLINE_CASE_AUDIT_CSV)
    splits = ["train", "validation", "test"]
    split_labels = {"train": "Train", "validation": "Validation", "test": "Test"}
    split_colors = {"train": "#4477aa", "validation": "#228833", "test": "#cc6677"}
    closed_loop_efs = np.array([0.023953, 0.067097, 0.098348, 0.123456]) / EV
    closed_loop_biases = np.arange(0.0, 0.36, 0.01)

    parsed = [
        {
            "split": row["split"],
            "ef": maybe_float(row["ef_eV"]) / EV,
            "bias": maybe_float(row["bias_voltage_V"]),
            "kept": maybe_float(row["kept_iterations"]),
        }
        for row in rows
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), constrained_layout=True)

    ax = axes[0, 0]
    for split in splits:
        selected = [row for row in parsed if row["split"] == split]
        ax.scatter(
            [row["bias"] for row in selected],
            [row["ef"] for row in selected],
            s=15,
            alpha=0.55,
            color=split_colors[split],
            label=split_labels[split],
            edgecolors="none",
        )
    grid_bias, grid_ef = np.meshgrid(closed_loop_biases, closed_loop_efs)
    ax.scatter(
        grid_bias.ravel(),
        grid_ef.ravel(),
        s=14,
        marker="x",
        linewidths=0.75,
        color="#202020",
        label="Closed-loop grid",
        zorder=5,
    )
    ax.set_xlabel("Bias (V)")
    ax.set_ylabel("$E_f$ (eV)")
    ax.set_title("Condition coverage")
    ax.legend(
        frameon=False,
        fontsize=7,
        ncol=2,
        loc="upper right",
        bbox_to_anchor=(0.99, 0.89),
    )

    all_efs = sorted({row["ef"] for row in parsed})
    ef_width = 0.0036
    ax = axes[0, 1]
    bottom = np.zeros(len(all_efs))
    for split in splits:
        counts = np.array(
            [sum(row["split"] == split and np.isclose(row["ef"], ef) for row in parsed) for ef in all_efs]
        )
        ax.bar(
            all_efs,
            counts,
            width=ef_width,
            bottom=bottom,
            color=split_colors[split],
            label=split_labels[split],
            edgecolor="white",
            linewidth=0.25,
        )
        bottom += counts
    for ef in closed_loop_efs:
        ax.axvline(ef, color="#202020", linestyle="--", linewidth=0.65, alpha=0.75)
    ax.set_xlabel("$E_f$ (eV)")
    ax.set_ylabel("Cases")
    ax.set_title("Case count by $E_f$")
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper right")

    all_biases = sorted({row["bias"] for row in parsed})
    ax = axes[1, 0]
    bottom = np.zeros(len(all_biases))
    for split in splits:
        counts = np.array(
            [sum(row["split"] == split and np.isclose(row["bias"], bias) for row in parsed) for bias in all_biases]
        )
        ax.bar(
            all_biases,
            counts,
            width=0.008,
            bottom=bottom,
            color=split_colors[split],
            label=split_labels[split],
            edgecolor="white",
            linewidth=0.25,
        )
        bottom += counts
    ax.set_xlabel("Bias (V)")
    ax.set_ylabel("Cases")
    ax.set_title("Case count by bias")

    ax = axes[1, 1]
    bins = np.arange(0.5, max(row["kept"] for row in parsed) + 1.5, 4)
    for split in splits:
        values = [row["kept"] for row in parsed if row["split"] == split]
        ax.hist(
            values,
            bins=bins,
            color=split_colors[split],
            label=split_labels[split],
            alpha=0.58,
        )
    ax.set_yscale("log")
    ax.set_xlabel("Kept states per trajectory")
    ax.set_ylabel("Cases")
    ax.set_title("Trajectory-length distribution")
    ax.legend(frameon=False, fontsize=7)

    path = savefig(fig, "fig13_offline_dataset_distribution.pdf")
    return FigureResult(
        Path(path).name,
        "offline_dataset_case_audit.csv",
        "Generated case-level parameter coverage, split counts, and trajectory-length distribution.",
    )



if __name__=="__main__":
    setup_style()
    fig1_workflow_comparison()
    fig12_p1_density_vs_potential_transfer()
    fig2_dataset_construction()
    fig7_fno_speedup_error_pareto()
    fig9_residual_convergence_case()
    fig10_profile_comparison_case()
    fig11_error_heatmap()
    fig13_offline_dataset_distribution()
