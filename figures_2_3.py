# -*- coding: utf-8 -*-
"""Figures 2 and 3: fate factors and midpoint CFs at both time horizons.

Uses the validated deterministic results from model.py.
"""

from model import HERE, POLYMERS, REF_MACRO, REF_MICRO, FC, geometry
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

from matplotlib.lines import Line2D
from matplotlib.ticker import (LogLocator, LogFormatterMathtext, NullFormatter, MaxNLocator)

# ==========================================================
# 1. CONFIGURATION
# ==========================================================

CSV_PATH = HERE / "results" / "CF_all_summary.csv"
OUT = HERE / "figures"

SHOW_FIGURES = False

# Export settings

EXPORT_FORMATS = ("svg", "pdf", "png")
PNG_DPI = 600

# Numbering follows the manuscript: infinite horizon first.
# Horizon-specific filenames make the distinction explicit.

HORIZONS = {"infinite": "figure_2_infinite", "short": "figure_3_100years"}

DYNAMIC_APPROACH = "new_dynamic_revised"

MICRO_SHAPE, MICRO_SIZE = REF_MICRO
FATE_SHAPE, FATE_SIZE = REF_MACRO

# Geometries for CF comparison

MACRO_SIZES = {"film": [0.05, 1.0], "fiber": [0.05, 1.0], "sphere": [10.0, 100.0]}

FRACTIONS = [0.005, 0.10, 1.00]

# ==========================================================
# 2. FIGURE DESIGN
# ==========================================================

# Physical dimensions in mm

W, H = 187.0, 210.0

LEFT = 29.0
RIGHT = 4.0
AX_W = W - LEFT - RIGHT

# Panel positions: left, top, width, height (mm)

FATE_RECT = (LEFT, 10.5, AX_W, 79.5)
CF_RECT = (LEFT, 109.0, AX_W, 63.0)
TABLE_RECT = (LEFT, 181.0, AX_W, 15.0)

FATE_LEGEND_Y = 94.0
CF_LEGEND_Y = 198.0

def configure_style():
    mpl.rcParams.update({
    
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 7.4,
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "svg.fonttype": "none",
        "svg.hashsalt": "Fig2_3",
        "pdf.fonttype": 42,
        "savefig.bbox": None,
        "axes.grid": False,
        "hatch.linewidth": 0.45
    })

# Static approaches:
# colour, marker, label

STATIC = {

    "marilca_static": (
        "#DC143C", "D", "MarILCA static"
    ),
    "new_static": (
        "#4169E1", "X", "Revised static"
    )
}

COMPACT_MARKERS = {"film": "s", "fiber": "^", "sphere": "o"}

# Fate colours and corresponding CSV columns

FATE_COMPONENTS = [

    (
        "FF_MP_s_point",
        "MP₂, sediment",
        "#E2B23A"
    ),
    (
        "FF_MaP_s_point",
        "MaP, sediment",
        "#A06A1C"
    ),
    (
        "FF_MP_w_point",
        "MP₂, water",
        "#3BA0D6"
    ),
    (
        "FF_MaP_w_point",
        "MaP, water",
        "#0B2D45"
    )
]

REMOVED_COMPONENTS = [

    (
        "FF_removed_burial_point",
        "Removed, deep burial",
        "#999999"
    ),
    (
        "FF_removed_co2_point",
        "Removed, mineralization",
        "#C9C9C9"
    )
]

# ==========================================================
# 3. LOAD AND SELECT RESULTS
# ==========================================================

def load_results():
    df = pd.read_csv(CSV_PATH, float_precision="round_trip")
    df = df[
        df.polymer.isin(POLYMERS)
        & (df.micro_shape == MICRO_SHAPE)
        & np.isclose(df.micro_size_mm, MICRO_SIZE)
    ].copy()
    missing = set(POLYMERS) - set(df.polymer)
    if missing:
        raise ValueError(f"Missing polymers: {missing}")
    return df

def select(df, horizon, approach, shape=None, size=None):
    sub = df[(df.horizon == horizon) & (df.approach == approach)]
    if shape is not None:
        sub = sub[(sub.macro_shape == shape) & np.isclose(sub.macro_size_mm, size)]
    if sub.polymer.duplicated().any():
        raise ValueError(f"Duplicate rows: {horizon}, " f"{approach}, {shape}, {size}")
    sub = sub.set_index("polymer").reindex(POLYMERS)
    if sub.approach.isna().any():
        raise ValueError(f"Missing results: {horizon}, " f"{approach}, {shape}, {size}")
    return sub

def dynamic(df, horizon, shape, size):
    return select(df, horizon, DYNAMIC_APPROACH, shape, size)

def values(sub, column):
    v = sub[column].to_numpy(float)
    if not np.isfinite(v).all() or (v < -1e-8).any():
        raise ValueError(f"Invalid values in {column}")
    return np.maximum(v, 0)

# ==========================================================
# 4. PARAMETER TABLE AND COMMON CF SCALE
# ==========================================================

def ssdr_from_rate(k, shape, size_mm):
    """Recover SSDR in um/yr using the shared geometry parameterization."""
    fc = pd.Series(FC).reindex(k.index).to_numpy()
    return k / geometry((shape, size_mm), fc) * 1e6

def parameters(df):
    mar = select(df, "short", "marilca_static")
    new = select(df, "short", "new_static")
    dyn = dynamic(df, "short", FATE_SHAPE, FATE_SIZE)
    return pd.DataFrame({
        "SSDR_deg": ssdr_from_rate(
            mar.kdeg_w_point,
            MICRO_SHAPE,
            MICRO_SIZE
        ),
        "SSDR_biodeg": ssdr_from_rate(
            new.kbiodeg_w_point,
            MICRO_SHAPE,
            MICRO_SIZE
        ),
        "SSDR_frag": ssdr_from_rate(
            dyn.kfrag_w_point,
            FATE_SHAPE,
            FATE_SIZE
        ),
        "k_sed": dyn.ksed_point
    }).T

def cf_limits(df):
    """Common logarithmic scale for both horizons."""
    all_cf = []
    for h in HORIZONS:
        for approach in STATIC:
            base = values(select(df, h, approach), "CFmid_total_point")
            all_cf.append(base[:, None] * np.array(FRACTIONS))
        for shape, sizes in MACRO_SIZES.items():
            for size in sizes:
                all_cf.append(values(dynamic(df, h, shape, size), "CFmid_total_point"))
    v = np.concatenate([np.ravel(a) for a in all_cf])
    positive = v[v > 0]
    if positive.size == 0:
        raise ValueError("No positive CFs")
    if (v == 0).any():
        print(f"Warning: {(v == 0).sum()} zero CFs " "cannot be shown on a log axis.")
    return positive.min() / 2, positive.max() * 2

def add_axes(fig, rectangle):
    """Create axes using positions expressed in mm."""
    x, y, w, h = rectangle
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])

def table_number(v):
    if 0 < v < 1e-4 or v >= 1e4:
        m, e = f"{v:.2e}".split("e")
        return rf"${float(m):g}\times10^{{{int(e)}}}$"
    return f"{v:.3g}"

def plot_table(fig, params):
    ax = add_axes(fig, TABLE_RECT)
    ax.set_axis_off()
    a = params.to_numpy(float)
    if not np.isfinite(a).all() or (a < 0).any():
        raise ValueError("Invalid parameter table")

    # Soft red-white-green colour scale
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "parameters",
        ["#F6D6D6", "#FBFBFB", "#D3F0D4"]
    )
    colors = np.ones((*a.shape, 4))

    # Common scale for SSDRs
    # Separate scale for sedimentation
    for block in (slice(0, 3), slice(3, 4)):
        v = a[block]
        positive = v[v > 0]
        if positive.size:
            lo, hi = np.log10([positive.min(), positive.max()])
            if hi > lo:
                scale = (np.log10(np.maximum(v, positive.min())) - lo) / (hi - lo)
            else:
                scale = np.full(v.shape, 0.5)
            colors[block] = cmap(scale)
    table = ax.table(
        cellText=[
            [table_number(v) for v in row]
            for row in a
        ],
        cellColours=colors,
        cellLoc="center",
        bbox=[0, 0, 1, 1]
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7.0)
    for cell in table.get_celld().values():
        cell.PAD = 0.02
        cell.set_edgecolor("#D0D0D0")
        cell.set_linewidth(0.35)
    labels = [
        r"SSDR$_{deg}$ ($\mu$m·yr$^{-1}$)",
        r"SSDR$_{biodeg}$ ($\mu$m·yr$^{-1}$)",
        r"SSDR$_{frag}$ ($\mu$m·yr$^{-1}$)",
        r"$k_{sed}$ (yr$^{-1}$)"
    ]
    for i, label in enumerate(labels):
        ax.text(
            -0.012,
            1 - (i + 0.5) / 4,
            label,
            transform=ax.transAxes,
            fontsize=7.1,
            ha="right",
            va="center"
        )

# ==========================================================
# 5. COMMON AXIS STYLE
# ==========================================================

def polymer_axis(ax):
    x = np.arange(len(POLYMERS))
    ax.set_xlim(-0.5, len(POLYMERS) - 0.5)
    ax.set_xticks(x, POLYMERS)
    ax.tick_params(axis="x", length=0, pad=2)

    # Discrete separation between polymers
    for xi in x[:-1]:
        ax.axvline(xi + 0.5, color=".92", lw=0.5, zorder=0)
    return x

def format_cf_axis(ax, ylims):
    ax.set_yscale("log")
    ax.set_ylim(*ylims)
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=15))
    ax.yaxis.set_major_formatter(LogFormatterMathtext())
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=100))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="y", which="minor", length=1.3, width=0.4)
    ax.set_ylabel(r"CF (PAF·m$^3$·yr per kg of MaP)", labelpad=5)

# ==========================================================
# 6. PANEL A — FATE FACTORS
# ==========================================================

def plot_fate(fig, df, horizon):
    ax = add_axes(fig, FATE_RECT)
    sub = dynamic(df, horizon, FATE_SHAPE, FATE_SIZE)
    x = polymer_axis(ax)
    bottom = np.zeros(len(POLYMERS))
    components = FATE_COMPONENTS.copy()
    if horizon == "short":
        components += REMOVED_COMPONENTS
    for column, label, color in components:
        v = values(sub, column)
        hatch = ("////" if column.startswith("FF_removed") else None)
        ax.bar(
            x,
            v,
            bottom=bottom,
            width=0.76,
            color=color,
            edgecolor="white",
            linewidth=0.35,
            label=label,
            hatch=hatch
        )
        bottom += v
    if horizon == "short":
        # Complete 100-year time budget
        np.testing.assert_allclose(bottom, 100., rtol=0, atol=1e-5)
        ax.set_ylim(0, 100)
        ax.set_yticks(np.arange(0, 101, 20))
    else:
        ax.set_ylim(0, max(bottom.max() * 1.055, 1e-12))
        ax.yaxis.set_major_locator(MaxNLocator(7))
    ax.set_ylabel("Fate factor (kg·yr per kg of MaP)", labelpad=5)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3 if horizon == "short" else 2,
        bbox_to_anchor=(
            (LEFT + AX_W / 2) / W,
            1 - FATE_LEGEND_Y / H
        ),
        frameon=False,
        borderaxespad=0,
        columnspacing=1.1,
        handlelength=1.6,
        handletextpad=0.45,
        labelspacing=0.3
    )

# 7. PANEL B — CF COMPARISON

def plot_cf(fig, df, horizon, ylims):
    ax = add_axes(fig, CF_RECT)
    x = polymer_axis(ax)
    handles = []

    # ------------------------------------------------------
    # STATIC APPROACHES
    #
    # Bottom: 0.5%
    # Intermediate: 10%
    # Top: 100%
    # ------------------------------------------------------
    for (approach, style), offset in zip(STATIC.items(), [-0.34, -0.17]):
        color, marker, label = style
        base = values(select(df, horizon, approach), "CFmid_total_point")
        pos = base > 0
        xx = x[pos] + offset
        base = base[pos]

        # Line connecting 0.5% and 100%
        ax.vlines(
            xx,
            base * FRACTIONS[0],
            base * FRACTIONS[-1],
            color=color,
            lw=1.1,
            alpha=0.85,
            zorder=2
        )

        # Three identical markers: 0.5%, 10%, 100%
        for fraction in FRACTIONS:
            ax.plot(
                xx,
                base * fraction,
                ls="none",
                marker=marker,
                ms=3.5,
                color=color,
                markeredgewidth=0.4,
                zorder=4
            )
        handles.append(Line2D([0], [0], color=color, marker=marker, ms=3.5, lw=1.1, label=label))

    # ------------------------------------------------------
    # DYNAMIC APPROACH
    #
    # Filled marker: smaller size
    # Open marker: larger size
    # ------------------------------------------------------
    for (shape, sizes), offset in zip(MACRO_SIZES.items(), [0.03, 0.20, 0.37]):
        small_size, large_size = sorted(sizes)
        cf_small = values(dynamic(df, horizon, shape, small_size), "CFmid_total_point")
        cf_large = values(dynamic(df, horizon, shape, large_size), "CFmid_total_point")
        xx = x + offset
        marker = COMPACT_MARKERS[shape]

        # Connect the two tested values
        pos = (cf_small > 0) & (cf_large > 0)
        ax.vlines(
            xx[pos],
            np.minimum(
                cf_small[pos],
                cf_large[pos]
            ),
            np.maximum(
                cf_small[pos],
                cf_large[pos]
            ),
            color="0.35",
            lw=0.9,
            zorder=2
        )

        # Large MaP: open marker
        pos = cf_large > 0
        ax.plot(
            xx[pos],
            cf_large[pos],
            marker=marker,
            ls="none",
            ms=5,
            markerfacecolor="white",
            markeredgecolor="black",
            markeredgewidth=0.8,
            zorder=3
        )

        # Small MaP: filled marker
        pos = cf_small > 0
        ax.plot(
            xx[pos],
            cf_small[pos],
            marker=marker,
            ls="none",
            ms=3.3,
            markerfacecolor="black",
            markeredgecolor="black",
            markeredgewidth=0.6,
            zorder=4
        )
        handles.append(
            Line2D(
                [0], [0],
                marker=marker,
                color="black",
                markerfacecolor="white",
                markeredgewidth=0.8,
                ms=4.5,
                lw=0.9,
                label=(
                    f"{shape.capitalize()} "
                    f"{small_size:g}–{large_size:g} mm"
                )
            )
        )

    # Same logarithmic scale as original figure
    format_cf_axis(ax, ylims)

    # ------------------------------------------------------
    # SIMPLIFIED LEGEND
    # ------------------------------------------------------
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(
            (LEFT + AX_W / 2) / W,
            1 - CF_LEGEND_Y / H
        ),
        fontsize=7.1,
        borderaxespad=0,
        columnspacing=1.0,
        handlelength=1.3,
        handletextpad=0.5
    )
    fig.text(
        (LEFT + AX_W / 2) / W,
        1 - 206 / H,
        "Static: 0.5%, 10%, 100% (bottom to top)  |  "
        "Dynamic: filled = smaller MaP, open = larger MaP",
        ha="center",
        va="center",
        fontsize=6.8
    )

# ==========================================================
# 9. ASSEMBLE COMPLETE FIGURE
# ==========================================================

def make_figure(df, horizon, ylims, params):
    fig = plt.figure(figsize=(W / 25.4, H / 25.4), facecolor="white")

    # Panel letters
    fig.text((LEFT - 10) / W, 1 - 6.0 / H, "a", fontsize=12, weight="bold", va="center")
    fig.text((LEFT - 10) / W, 1 - 105.0 / H, "b", fontsize=12, weight="bold", va="center")

    # Panel A: fate factors
    plot_fate(fig, df, horizon)

    # Panel B: compact CF comparison
    plot_cf(fig, df, horizon, ylims)

    # Parameter table
    plot_table(fig, params)
    return fig

# ==========================================================
# 10. MAIN
# ==========================================================

def main(show=None):
    configure_style()
    if show is None:
        show = SHOW_FIGURES
    df = load_results()
    params = parameters(df)
    ylims = cf_limits(df)
    OUT.mkdir(exist_ok=True, parents=True)
    print("\nPARAMETERS USED (SSDRs in um/yr)")
    print(params.to_string(float_format=lambda v: f"{v:.5g}"))
    for horizon, name in HORIZONS.items():
        fig = make_figure(df, horizon, ylims, params)
        for extension in EXPORT_FORMATS:
            path = OUT / f"{name}.{extension}"
            fig.savefig(path, facecolor="white", dpi=PNG_DPI)
            print("Saved:", path)
        if not show:
            plt.close(fig)
    if show:
        plt.show()

if __name__ == "__main__":
    main()
