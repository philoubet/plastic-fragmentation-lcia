# -*- coding: utf-8 -*-
"""
gsa.py

Global sensitivity and uncertainty analysis using model.py.

a, b: midpoint CF uncertainty
c, d: total-order Sobol indices

Seven sampled inputs.
fC is fixed at its nominal value.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import LogLocator, LogFormatterMathtext
from scipy.stats import qmc, t

from model import (
    HERE, save_csv,
    POLYMERS, HORIZONS, REF_MACRO, REF_MICRO,
    K_SED_BOUNDS, K_RESUS_BOUNDS, K_BURIAL_BOUNDS,
    load_literature, literature_parameters,
    nominal_inputs, evaluate
)

# ==========================================================
# 1. CONFIGURATION
# ==========================================================

RUN_GSA = True  # False: regenerate Figure 4 from existing CSVs
SHOW_FIGURE = False

N = 8192
REPLICATES = 8
SEED = 2026

CO2_FALLBACK_FACTOR = 10.0

RESULTS = HERE / "results"
FIGURES = HERE / "figures"

PARAMETERS = [
    "SSDR mass loss",
    "SSDR CO2",
    "MaP sedimentation",
    "MP2 sedimentation",
    "MaP resuspension",
    "MP2 resuspension",
    "Burial"
]

LABELS = [
    "SSDR\nmass loss",
    "SSDR\nCO₂",
    "MaP\nsed.",
    "MP₂\nsed.",
    "MaP\nresus.",
    "MP₂\nresus.",
    "Burial"
]

D = len(PARAMETERS)

# Positions in the eight-input shared fate engine.
# fC (index 2) is not sampled.

INPUT_COLS = [0, 1, 3, 4, 5, 6, 7]

OUTPUTS = [(h, indicator) for h in HORIZONS for indicator in ("midpoint", "endpoint")]

H_LABEL = {"short": "100 years", "infinite": "Infinite horizon"}

# ==========================================================
# 2. PARAMETER BOUNDS
# ==========================================================

def bounds_for(pol, literature, nominal):
    tab = literature[
        literature["Polymer type"] == pol
    ].groupby(
        "Phenomenon studied"
    )["SSDR (um/yr)"].agg(
        ["min", "max", "count"]
    )
    raw = np.array([
        tab.loc["fragmentation", ["min", "max"]],
        tab.loc["biodegradation", ["min", "max"]],
        K_SED_BOUNDS[pol],
        K_SED_BOUNDS[pol],
        K_RESUS_BOUNDS,
        K_RESUS_BOUNDS,
        K_BURIAL_BOUNDS
    ], dtype=float)
    if (not np.isfinite(raw).all() or (raw <= 0).any() or (raw[:, 0] > raw[:, 1]).any()):
        raise ValueError(f"{pol}: invalid bounds")
    B = raw.copy()
    source = (["literature min-max"] * 2 + ["transport bounds"] * 5)

    # ------------------------------------------------------
    # CO2: assumed uncertainty when no spread is observed
    # ------------------------------------------------------
    if B[1, 0] == B[1, 1]:
        B[1] = [nominal[1] / CO2_FALLBACK_FACTOR, nominal[1] * CO2_FALLBACK_FACTOR]
        source[1] = ("assumed factor range (no observed spread)")

    # ------------------------------------------------------
    # Physical compatibility between mass loss and CO2
    # ------------------------------------------------------
    if B[0, 1] < B[1, 0]:
        raise ValueError(f"{pol}: incompatible SSDRs")
    B[0, 0] = max(B[0, 0], B[1, 0])
    B[1, 1] = min(B[1, 1], B[0, 1])
    if (B[:, 0] > B[:, 1]).any():
        raise ValueError(f"{pol}: empty parameter range")

    # Audit: empirical and assumed bounds are distinguished
    audit = pd.DataFrame({
        "polymer": pol,
        "parameter": PARAMETERS,
        "source": source,
        "raw_min": raw[:, 0],
        "raw_max": raw[:, 1],
        "min": B[:, 0],
        "max": B[:, 1],
        "constant": B[:, 0] == B[:, 1],
        "n_literature": [
            tab.loc["fragmentation", "count"],
            tab.loc["biodegradation", "count"]
        ] + [np.nan] * 5,
        "fC_fixed": nominal[2]
    })
    return B, audit

# ==========================================================
# 3. SAMPLING
# ==========================================================

def sample(U, B, nominal):
    lo, hi = B.T

    # Log-uniform sampling
    Z = np.clip(np.exp(np.log(lo) + U * np.log(hi / lo)), lo, hi)

    # CO2 conditional on mass loss:
    # ensures SSDR_frag = SSDR_mass_loss - SSDR_CO2 >= 0
    upper = np.minimum(hi[1], Z[:, 0])
    Z[:, 1] = np.clip(np.exp(np.log(lo[1]) + U[:, 1] * np.log(upper / lo[1])), lo[1], upper)

    # Reconstruct the eight-input vector of the fate engine.
    # fC remains at its nominal polymer-specific value.
    X = np.tile(nominal, (len(U), 1))
    X[:, INPUT_COLS] = Z
    if (X[:, 1] > X[:, 0]).any():
        raise ValueError("Negative fragmentation SSDR")
    return X

# ==========================================================
# 4. SOBOL INDICES
# ==========================================================

def indices(A, B, AB, n):
    A, B = A[:n], B[:n]
    Y = np.concatenate([A, B])
    mean = Y.mean(axis=0)
    var = Y.var(axis=0, ddof=1)
    if np.any(var <= 0):
        raise ValueError("Constant CF output")
    diff = AB[:, :n, :] - A[None, :, :]

    # Centered Saltelli first-order estimator
    S1 = np.mean((B - mean)[None, :, :] * diff, axis=1) / var

    # Jansen total-order estimator
    ST = np.mean(diff**2, axis=1) / (2 * var)
    return S1, ST

def interval(values):
    # Numerical 95% confidence intervals across
    # independent scrambled Sobol replicates
    a = np.asarray(values)
    mean = a.mean(axis=0)
    half = (t.ppf(.975, len(a) - 1) * a.std(axis=0, ddof=1) / np.sqrt(len(a)))
    return mean, mean - half, mean + half

def percentiles(y, prefix=""):
    p = [5, 25, 50, 75, 95]
    return dict(zip([f"{prefix}P{i}" for i in p], np.percentile(y, p)))

# ==========================================================
# 5. GSA AND UNCERTAINTY PER POLYMER
# ==========================================================

def run_polymer(pol, nominal, bounds):
    print(f"  {pol}", flush=True)
    s1, st, half_st, draws = [], [], [], []
    fixed = bounds[:, 0] == bounds[:, 1]
    for rep in range(REPLICATES):
        # Independent scrambled Sobol designs
        U = qmc.Sobol(2 * D, scramble=True, seed=SEED + rep).random_base2(int(np.log2(N)))
        A, B = U[:, :D], U[:, D:]

        # Central fate engine:
        # dynamic and revised static CFs
        ya = evaluate(sample(A, bounds, nominal))
        yb = evaluate(sample(B, bounds, nominal))
        draws.extend([ya, yb])

        # Sobol indices for dynamic CFs only
        a = ya[:, :, 0]
        b = yb[:, :, 0]
        hybrids = []
        for i in range(D):
            if fixed[i]:
                hybrids.append(a)
            else:
                AB = A.copy()
                AB[:, i] = B[:, i]
                hybrids.append(evaluate(sample(AB, bounds, nominal))[:, :, 0])
        hybrids = np.asarray(hybrids)
        first, total = indices(a, b, hybrids, N)
        s1.append(first)
        st.append(total)

        # Convergence check: N versus N/2
        half_st.append(indices(a, b, hybrids, N // 2)[1])

    # ------------------------------------------------------
    # Uncertainty propagation using A and B only
    # ------------------------------------------------------
    Y = np.concatenate(draws)
    if (not np.isfinite(Y).all() or (Y < 0).any() or (Y[:, :, 1] <= 0).any()):
        raise ValueError(f"{pol}: invalid CFs")

    # Deterministic reference
    ref = evaluate(nominal[None, :])[0]
    S1, S1lo, S1hi = interval(s1)
    ST, STlo, SThi = interval(st)
    ST_half = np.mean(half_st, axis=0)
    sobol, uncertainty = [], []
    for j, (h, indicator) in enumerate(OUTPUTS):
        meta = dict(polymer=pol, scenario="baseline", horizon=h, indicator=indicator)
        for i, parameter in enumerate(PARAMETERS):
            sobol.append(dict(
                **meta,
                parameter=parameter,
                constant=fixed[i],
                S1=S1[i, j],
                S1_low=S1lo[i, j],
                S1_high=S1hi[i, j],
                ST=ST[i, j],
                ST_low=STlo[i, j],
                ST_high=SThi[i, j],
                ST_half_N=ST_half[i, j],
                ST_change=ST[i, j] - ST_half[i, j],
                ST_CI_width=SThi[i, j] - STlo[i, j]
            ))

        # Paired dynamic and static CFs
        dyn, sta = Y[:, j, :].T
        ratio = dyn / sta
        uncertainty.append(dict(
            **meta,
            n_samples=len(Y),
            CF_reference=ref[j, 0],
            static_reference=ref[j, 1],
            **percentiles(dyn),
            **percentiles(sta, "static_"),
            **percentiles(ratio, "dynamic_static_"),
            probability_dynamic_lower=np.mean(
                ratio < 1 - 1e-9
            ),
            probability_dynamic_higher=np.mean(
                ratio > 1 + 1e-9
            )
        ))
    return sobol, uncertainty

# 6. FIGURE 4

def plot_results(s, u):
    # ------------------------------------------------------
    # Common manuscript graphic style
    # ------------------------------------------------------
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "savefig.bbox": None
    })

    # Physical dimensions and positions (mm)
    W, H = 187., 210.
    left = 20.
    right = 4.
    gap = 13.
    width = (W - left - right - gap) / 2
    xs = [left, left + width + gap]
    fig = plt.figure(figsize=(W / 25.4, H / 25.4), facecolor="white")
    def axes_mm(x, y, w, h):
        return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    def title(x, y, letter, text):
        fig.text((x - 10) / W, 1 - y / H, letter, fontsize=12, weight="bold", va="center")
        fig.text(x / W, 1 - y / H, text, fontsize=9, va="center")

    # ======================================================
    # PANELS A AND B: CF UNCERTAINTY
    # ======================================================
    sub = u.query("indicator == 'midpoint'")
    cols = [
        prefix + p
        for prefix in ("", "static_")
        for p in ("P5", "P25", "P50", "P75", "P95")
    ] + ["CF_reference"]
    vals = sub[cols].to_numpy(dtype=float)
    if (not np.isfinite(vals).all() or (vals < 0).any()):
        raise ValueError("Invalid uncertainty values")
    positive = vals[vals > 0]
    if not positive.size:
        raise ValueError("No positive CFs")

    # Common logarithmic CF scale
    floor = positive.min() / 3
    xlims = (floor / 1.15, positive.max() * 1.4)
    dyn_color = "#247D98"
    sta_color = "#9B7860"
    zero_present = False
    for j, h in enumerate(HORIZONS):
        ax = axes_mm(xs[j], 13, width, 65)
        title(xs[j], 6, "ab"[j], f"CF uncertainty — {H_LABEL[h]}")
        z = sub.loc[sub.horizon == h].set_index("polymer").reindex(POLYMERS)
        if z[cols].isna().any().any():
            raise ValueError(f"Missing uncertainty results: {h}")
        for prefix, color, off in [("", dyn_color, -.17), ("static_", sta_color, .17)]:
            y = np.arange(len(POLYMERS)) + off
            lo, q1, med, q3, hi = [
                z[prefix + p].to_numpy()
                for p in ("P5", "P25", "P50", "P75", "P95")
            ]

            # P5–P95
            ax.hlines(y, np.maximum(lo, floor), np.maximum(hi, floor), color=color, lw=0.9)

            # P25–P75
            ax.hlines(y, np.maximum(q1, floor), np.maximum(q3, floor), color=color, lw=2.6)

            # Median
            ax.scatter(np.maximum(med, floor), y, color=color, s=12, zorder=3)

            # Zero lower percentile
            if (lo == 0).any():
                zero_present = True
                ax.scatter(
                    np.full((lo == 0).sum(), floor),
                    y[lo == 0],
                    color=color,
                    marker="<",
                    s=15,
                    zorder=4
                )

        # Deterministic dynamic reference
        ax.scatter(
            np.maximum(z.CF_reference, floor),
            np.arange(len(POLYMERS)) - .17,
            marker="D",
            s=17,
            facecolor="none",
            edgecolor="#172F40",
            lw=0.8,
            zorder=5
        )
        ax.set_xscale("log")
        ax.set_xlim(xlims)
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=8))
        ax.xaxis.set_major_formatter(LogFormatterMathtext())
        ax.set_yticks(range(len(POLYMERS)), POLYMERS)
        ax.set_ylim(len(POLYMERS) - .5, -.5)
        ax.tick_params(axis="y", length=0, labelleft=(j == 0))
        ax.tick_params(axis="x", length=2, labelsize=8, pad=2)
        ax.grid(axis="x", which="major", color=".9", lw=.5)

    # Common CF axis label
    fig.text(.5, 1 - 87 / H, r"CF (PAF·m$^3$·yr/kg MaP)", ha="center", va="center")

    # ------------------------------------------------------
    # Legend 1: modelling approaches
    # ------------------------------------------------------
    legend = [
        Line2D(
            [0], [0],
            color=dyn_color,
            marker="o",
            markersize=3.5,
            label="Dynamic"
        ),
        Line2D(
            [0], [0],
            color=sta_color,
            marker="o",
            markersize=3.5,
            label="Revised static (100% MP₂)"
        ),
        Line2D(
            [0], [0],
            color="#172F40",
            marker="D",
            markersize=4,
            markerfacecolor="none",
            ls="none",
            label="Dynamic reference"
        )
    ]
    if zero_present:
        legend.append(Line2D(
            [0], [0],
            color=".35",
            ls="none",
            marker="<",
            markersize=4,
            label="P5 = 0"
        ))
    fig.legend(
        handles=legend,
        loc="upper center",
        ncol=len(legend),
        frameon=False,
        bbox_to_anchor=(
            .5,
            1 - 91 / H
        ),
        borderaxespad=0,
        fontsize=7.6,
        columnspacing=1.1,
        handlelength=1.4,
        handletextpad=.45
    )

    # ------------------------------------------------------
    # Legend 2: percentile intervals and median
    # ------------------------------------------------------
    interval_legend = [
        Line2D(
            [0], [0],
            color="#353535",
            lw=0.9,
            label="P5–P95"
        ),
        Line2D(
            [0], [0],
            color="#353535",
            lw=2.6,
            label="P25–P75"
        ),
        Line2D(
            [0], [0],
            color="#353535",
            marker="o",
            markersize=3.5,
            ls="none",
            label="Median"
        )
    ]
    fig.legend(
        handles=interval_legend,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(
            .5,
            1 - 98 / H
        ),
        frameon=False,
        fontsize=7.6,
        handlelength=2.2,
        handletextpad=.5,
        columnspacing=2,
        borderaxespad=0
    )

    # ======================================================
    # PANELS C AND D: TOTAL-ORDER SOBOL INDICES
    # ======================================================

    # White to dark red:
    # consistent with the red tones of the scenario figure
    cmap = LinearSegmentedColormap.from_list(
        "Sobol_red",
        [
            "#FFFFFF",
            "#FDDBC7",
            "#EF8A62",
            "#B2182B",
            "#67001F"
        ]
    )
    cmap.set_bad("#E8E8E8")
    for j, h in enumerate(HORIZONS):
        ax = axes_mm(xs[j], 122, width, 63)
        title(xs[j], 109, "cd"[j], f"Sobol sensitivity — {H_LABEL[h]}")
        z = s.query("horizon == @h and indicator == 'midpoint'")
        st = z.pivot(
            index="polymer",
            columns="parameter",
            values="ST"
        ).reindex(
            index=POLYMERS,
            columns=PARAMETERS
        ).to_numpy()
        fixed = z.pivot(
            index="polymer",
            columns="parameter",
            values="constant"
        ).reindex(
            index=POLYMERS,
            columns=PARAMETERS
        )
        if (not np.isfinite(st).all() or fixed.isna().any().any()):
            raise ValueError(f"Missing Sobol results: {h}")
        fixed = fixed.to_numpy(dtype=bool)
        im = ax.imshow(np.ma.masked_where(fixed, st), cmap=cmap, vmin=0, vmax=1, aspect="auto")

        # Numerical annotations
        # Sobol values are not clipped, only the colour scale
        for r, c in np.ndindex(st.shape):
            val = st[r, c]
            rgb = cmap(np.clip(val, 0, 1))
            lum = np.dot(rgb[:3], [.2126, .7152, .0722])
            ax.text(
                c, r,
                "—" if fixed[r, c] else f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=7.2,
                color=(
                    "white"
                    if lum < .55 and not fixed[r, c]
                    else "#253746"
                )
            )

        # Parameter labels above the heatmaps
        ax.set_xticks(range(D), LABELS)
        ax.set_yticks(range(len(POLYMERS)), POLYMERS)
        ax.tick_params(
            axis="x",
            top=True,
            labeltop=True,
            bottom=False,
            labelbottom=False,
            length=0,
            pad=3,
            labelsize=7.3
        )
        ax.tick_params(axis="y", length=0, labelleft=(j == 0))

        # Discrete separation between cells
        ax.set_xticks(np.arange(-.5, D), minor=True)
        ax.set_yticks(np.arange(-.5, len(POLYMERS)), minor=True)
        ax.grid(which="minor", color="white", lw=.65)
        ax.tick_params(which="minor", top=False, bottom=False, left=False, right=False)
        for spine in ax.spines.values():
            spine.set_visible(False)

    # ------------------------------------------------------
    # Shared Sobol colour bar
    # ------------------------------------------------------
    cax = axes_mm(40, 191, 107, 3.5)
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks(np.linspace(0, 1, 6))
    cb.ax.tick_params(labelsize=8, length=2, pad=2)
    cb.set_label(r"Total-order Sobol index ($S_T$)", labelpad=3)
    return fig

# 7. MAIN

def main(run=None, show=None):
    if run is None:
        run = RUN_GSA
    if show is None:
        show = SHOW_FIGURE
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    if run:
        if N < 16 or N & (N - 1) or REPLICATES < 2:
            raise ValueError("N must be a power of two; at least two replicates.")
        if CO2_FALLBACK_FACTOR < 1:
            raise ValueError("CO2_FALLBACK_FACTOR must be >= 1")
        literature = load_literature()
        ssdr = literature_parameters(literature)
        sobol, uncertainty, audits = [], [], []
        print(f"MaP: {REF_MACRO}; MP2: {REF_MICRO}")
        print(f"{2 * N * REPLICATES:,} uncertainty draws per polymer")
        for pol in POLYMERS:
            nominal = nominal_inputs(pol, ssdr)
            bounds, audit = bounds_for(pol, literature, nominal)
            s, u = run_polymer(pol, nominal, bounds)
            sobol.extend(s)
            uncertainty.extend(u)
            audits.append(audit)
        s = pd.DataFrame(sobol)
        u = pd.DataFrame(uncertainty)
        save_csv(s, RESULTS / "gsa_sobol.csv")
        save_csv(u, RESULTS / "gsa_uncertainty.csv")
        save_csv(pd.concat(audits, ignore_index=True), RESULTS / "gsa_bounds.csv")
        save_csv(pd.DataFrame([dict(
            N=N, replicates=REPLICATES, seed=SEED,
            co2_fallback_factor=CO2_FALLBACK_FACTOR, fC_sampled=False,
            macro_shape=REF_MACRO[0], macro_size_mm=REF_MACRO[1],
            micro_shape=REF_MICRO[0], micro_size_mm=REF_MICRO[1]
        )]), RESULTS / "gsa_config.csv")
        mid = s.query("indicator == 'midpoint' and not constant")
        print("\nSOBOL CONVERGENCE")
        print(mid.assign(abs_change=mid.ST_change.abs()).groupby("horizon").agg(
            median_change=("abs_change", "median"),
            max_change=("abs_change", "max"),
            max_CI_width=("ST_CI_width", "max")
        ).round(4))
    else:
        s = pd.read_csv(RESULTS / "gsa_sobol.csv", float_precision="round_trip")
        u = pd.read_csv(RESULTS / "gsa_uncertainty.csv", float_precision="round_trip")
    fig = plot_results(s, u)
    for ext in ("svg", "pdf", "png"):
        fig.savefig(FIGURES / f"figure_4.{ext}", dpi=600, facecolor="white")
    if show:
        plt.show()
    else:
        plt.close(fig)
    print("GSA saved:", RESULTS)
    return s, u

if __name__ == "__main__":
    main()
