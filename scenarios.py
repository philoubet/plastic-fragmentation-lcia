# -*- coding: utf-8 -*-
"""
scenarios.py

Deterministic sensitivity scenarios using model.py.
All SSDRs are fixed at their literature geometric means.

A. Sediment fragmentation and mineralization
B. MP2 geometry and sedimentation
C. MaP transport
"""

from itertools import product

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.colors import TwoSlopeNorm

from model import (
    HERE, save_csv,
    POLYMERS, HORIZONS, REF_MACRO, REF_MICRO,
    K_SED_BOUNDS, K_RESUS_BOUNDS,
    load_literature, literature_parameters,
    nominal_inputs, run_model
)

# ==========================================================
# 1. CONFIGURATION
# ==========================================================

RUN_SCENARIOS = True  # False: regenerate Figure 5 from existing CSV
SHOW_FIGURE = False
RESULTS = HERE / "results"
FIGURES = HERE / "figures"

H_LABEL = {"short": "100 years", "infinite": "Infinite horizon"}

# Sediment/water rate multipliers:
# (fragmentation, mineralization)
# Mineralization applies to both MaP and MP2.

SEDIMENT = {
    "baseline":        (1.0, 1.0),
    "frag_sed_0.1":    (0.1, 1.0),
    "frag_sed_0.01":   (0.01, 1.0),
    "frag_sed_0":      (0.0, 1.0),
    "min_sed_0.1":     (1.0, 0.1),
    "min_sed_0.01":    (1.0, 0.01),
    "both_sed_0.1":    (0.1, 0.1)
}

# MP2 dimensions in mm

GEOMETRIES = {
    "sphere_10um":   ("sphere", 0.01),
    "sphere_100um":  REF_MICRO,
    "sphere_1mm":    ("sphere", 1.0),
    "film_10um":     ("film", 0.01),
    "film_50um":     ("film", 0.05)
}

LEVELS = ("low", "nominal", "high")

# Scenarios selected for the main paper figure

SED_PLOT = {
    "frag_sed_0.1":  "× 0.1",
    "frag_sed_0.01": "× 0.01",
    "min_sed_0.1":   "× 0.1",
    "min_sed_0.01":  "× 0.01"
}

GEO_PLOT = {
    "geo_sphere_10um_nominal": "Sphere\n10 µm diam.",
    "geo_sphere_1mm_nominal":  "Sphere\n1 mm diam.",
    "geo_film_10um_nominal":   "Film\n10 µm thick."
}

# ==========================================================
# 2. SCENARIO DEFINITIONS
# ==========================================================

def levels(bounds, nominal):
    return dict(zip(LEVELS, (bounds[0], nominal, bounds[1])))

def cases(pol, ssdr):
    x = nominal_inputs(pol, ssdr)
    sed = levels(K_SED_BOUNDS[pol], x[3])
    res = levels(K_RESUS_BOUNDS, x[5])
    mp2_sed = levels(K_SED_BOUNDS[pol], x[4])

    # ------------------------------------------------------
    # A. Sediment fragmentation and mineralization
    # ------------------------------------------------------
    for name, multipliers in SEDIMENT.items():
        yield (name, "sediment", REF_MICRO, multipliers, x.copy(), "baseline")

    # ------------------------------------------------------
    # B. MP2 geometry and sedimentation
    # ------------------------------------------------------
    for name, micro in GEOMETRIES.items():
        for level in LEVELS:
            z = x.copy()

            # Modify MP2 sedimentation only
            z[4] = mp2_sed[level]
            yield (f"geo_{name}_{level}", "geometry", micro, (1., 1.), z, f"geo_{name}_nominal")

    # ------------------------------------------------------
    # C. MaP transport under equal and reduced
    # sediment fragmentation
    # ------------------------------------------------------
    for frag in (1.0, 0.01):
        ref = ("baseline" if frag == 1 else "frag_sed_0.01")
        for s, r in product(LEVELS, repeat=2):
            z = x.copy()

            # Modify MaP transport only
            z[3], z[5] = sed[s], res[r]
            yield (f"map_f{frag:g}_{s}_{r}", "MaP_transport", REF_MICRO, (frag, 1.), z, ref)

# ==========================================================
# 3. CALCULATE CFs AND FATE FACTORS
# ==========================================================

def calculate(ssdr):
    rows = []
    for pol in POLYMERS:
        print(f"  {pol}", flush=True)
        for name, family, micro, scenario, x, local_ref in cases(pol, ssdr):
            for h, T in HORIZONS.items():
                # Common fate engine
                row = run_model(
                    pol,
                    ssdr,
                    "new_dynamic_revised",
                    h,
                    T,
                    micro=micro,
                    macro=REF_MACRO,
                    scenario=scenario,
                    inputs=x
                )
                row.update(
                    scenario=name,
                    family=family,
                    local_reference=local_ref,
                    frag_sed_water=scenario[0],
                    mineral_sed_water=scenario[1],
                    k_MaP_sed=x[3],
                    k_MP2_sed=x[4],
                    k_MaP_resus=x[5],
                    k_MP2_resus=x[6]
                )
                rows.append(row)
    df = pd.DataFrame(rows)
    keys = ["polymer", "horizon"]
    cf = ["CFmid_total_point", "CFend_total_point"]

    # ------------------------------------------------------
    # Common deterministic reference
    # ------------------------------------------------------
    ref = df.loc[df.scenario == "baseline", keys + cf].rename(columns={c: c + "_ref" for c in cf})
    df = df.merge(ref, on=keys, validate="many_to_one")

    # ------------------------------------------------------
    # Local references for isolating transport effects
    # ------------------------------------------------------
    local = df[
        keys + ["scenario"] + cf
    ].rename(columns={
        "scenario": "local_reference",
        **{c: c + "_local" for c in cf}
    })
    df = df.merge(local, on=keys + ["local_reference"], validate="many_to_one")

    # Calculate CF ratios
    for c, name in zip(cf, ("CFmid", "CFend")):
        values = df[[c, c + "_ref", c + "_local"]].to_numpy()
        if (not np.isfinite(values).all() or (values < 0).any()):
            raise ValueError(f"Invalid CFs: {c}")
        if (values[:, 1:] <= 0).any():
            raise ValueError(f"Undefined CF ratio: {c}")
        df[name + "_ratio"] = (df[c] / df[c + "_ref"])
        df[name + "_local_ratio"] = (df[c] / df[c + "_local"])

    # Check reference ratios
    np.testing.assert_allclose(df.loc[df.scenario == "baseline", ["CFmid_ratio", "CFend_ratio"]], 1)
    return df

# ==========================================================
# 4. SUMMARY TABLES
# ==========================================================

def transport_summary(df, family, groups, ratio):
    sub = df.loc[df.family == family]

    # Deterministic min/max, not probability intervals
    return sub.groupby(
        groups,
        sort=False
    ).agg(
        min_ratio=(ratio, "min"),
        max_ratio=(ratio, "max")
    ).reset_index()

def summary(df):
    ratio = "CFmid_ratio"
    local = ratio.replace("_ratio", "_local_ratio")

    # ------------------------------------------------------
    # MP2 geometry: combined geometry and sedimentation
    # ------------------------------------------------------
    geo_keys = ["polymer", "horizon", "micro_shape", "micro_size_mm"]
    geo = transport_summary(df, "geometry", geo_keys, ratio)
    nominal = df.loc[
        (df.family == "geometry")
        & (df.scenario == df.local_reference),
        geo_keys + [ratio]
    ].rename(columns={
        ratio: "nominal_ratio"
    })
    geo = geo.merge(nominal, on=geo_keys, validate="one_to_one")
    geo["indicator"] = "midpoint"
    save_csv(geo, RESULTS / "scenario_mp2_geometry_transport.csv")

    # ------------------------------------------------------
    # MaP transport: sensitivity relative to each
    # sediment fragmentation regime
    # ------------------------------------------------------
    tr = transport_summary(df, "MaP_transport", ["polymer", "horizon", "frag_sed_water"], local)
    tr["indicator"] = "midpoint"
    save_csv(tr, RESULTS / "scenario_map_transport.csv")
    print("\nMaP transport sensitivity (min/max CF ratio)")
    for h in HORIZONS:
        sub = tr.loc[tr.horizon == h].copy()
        sub["range"] = sub.apply(lambda r: f"{r.min_ratio:.3g}–{r.max_ratio:.3g}", axis=1)
        print("\n" + H_LABEL[h])
        print(
            sub.pivot(
                index="polymer",
                columns="frag_sed_water",
                values="range"
            ).reindex(POLYMERS).to_string()
        )
    print("\nMaximum mass balance error:", f"{(df.mass_closure_point - 1).abs().max():.2e}")

# ==========================================================
# 5. MAIN PAPER FIGURE
# ==========================================================

def plot_results(df):
    # ------------------------------------------------------
    # Graphic style: consistent with Figures 2 and 3
    # ------------------------------------------------------
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.linewidth": 0.65,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "savefig.bbox": None
    })
    ratio = "CFmid_ratio"

    # ------------------------------------------------------
    # Figure dimensions and positioning (mm)
    # ------------------------------------------------------
    W, H = 187., 175.
    left = 22.
    right = 5.
    gap = 15.
    w_sed = (W - left - right - gap) * 4 / 7
    w_geo = w_sed * 3 / 4
    x_geo = left + w_sed + gap
    tops = [25., 96.]
    height = 44.
    fig = plt.figure(figsize=(W / 25.4, H / 25.4), facecolor="white")
    def axes_mm(x, y, w, h):
        return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])

    # ------------------------------------------------------
    # Prepare the four matrices
    # ------------------------------------------------------
    panels = []
    for h in HORIZONS:
        for cols in (SED_PLOT, GEO_PLOT):
            mat = df.loc[
                df.horizon == h
            ].pivot(
                index="polymer",
                columns="scenario",
                values=ratio
            ).reindex(
                index=POLYMERS,
                columns=list(cols)
            ).to_numpy()
            if not np.isfinite(mat).all() or (mat < 0).any():
                raise ValueError("Invalid scenario ratios")
            panels.append(mat)

    # ------------------------------------------------------
    # Common logarithmic colour scale centred on 1
    # ------------------------------------------------------
    v = np.concatenate([m.ravel() for m in panels])
    positive = v[v > 0]
    lim = max(1, int(np.ceil(np.max(np.abs(np.log10(positive)))))) if positive.size else 1
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    cmap = plt.get_cmap("RdBu_r")

    # ------------------------------------------------------
    # Plot individual panels
    # ------------------------------------------------------
    for i, mat in enumerate(panels):
        row, col = divmod(i, 2)
        h = list(HORIZONS)[row]
        x = left if col == 0 else x_geo
        w = w_sed if col == 0 else w_geo
        y = tops[row]
        ax = axes_mm(x, y, w, height)
        cols = (SED_PLOT if col == 0 else GEO_PLOT)
        name = ("Sediment processes" if col == 0 else "MP₂ geometry")

        # Panel letters
        fig.text((x - 10) / W, 1 - (y - 17) / H, "abcd"[i], fontsize=12, weight="bold", va="center")

        # Panel titles
        fig.text(x / W, 1 - (y - 17) / H, f"{name} — {H_LABEL[h]}", fontsize=9, va="center")

        # Heatmap
        # A ratio of 1 is neutral
        # Zero ratios use the lowest colour
        z = np.full(mat.shape, -lim, dtype=float)
        np.log10(mat, out=z, where=mat > 0)
        im = ax.imshow(z, cmap=cmap, norm=norm, aspect="auto")

        # --------------------------------------------------
        # Numerical annotations
        # --------------------------------------------------
        for r, c in np.ndindex(mat.shape):
            val = mat[r, c]
            if val != 0 and (val < 0.001 or val >= 1000):
                m, e = f"{val:.1e}".split("e")
                label = (rf"${float(m):g}\times10^{{{int(e)}}}$")
            else:
                label = (f"{val:.0f}" if val >= 100 else f"{val:.2g}")
            rgb = cmap(norm(z[r, c]))
            lum = np.dot(rgb[:3], [0.2126, 0.7152, 0.0722])
            ax.text(
                c, r, label,
                ha="center",
                va="center",
                fontsize=8,
                color="black" if lum > 0.55 else "white"
            )

        # --------------------------------------------------
        # Group sediment processes
        # --------------------------------------------------
        if col == 0:
            for center, title in ((0.25, "Fragmentation"), (0.75, "Mineralization")):
                ax.text(
                    center,
                    1.17,
                    title,
                    transform=ax.transAxes,
                    ha="center",
                    va="bottom",
                    fontsize=8.5
                )

            # Separate the two transformation processes
            ax.axvline(1.5, color="white", lw=1.5)

        # --------------------------------------------------
        # Column labels at the top
        # --------------------------------------------------
        ax.set_xticks(range(len(cols)), list(cols.values()))
        ax.set_yticks(range(len(POLYMERS)), POLYMERS)
        ax.tick_params(
            axis="x",
            top=True,
            labeltop=True,
            bottom=False,
            labelbottom=False,
            length=0,
            pad=2
        )

        # Polymer labels only on left panels
        ax.tick_params(axis="y", length=0, pad=2, labelleft=(col == 0))

        # Discrete separation between cells
        ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(POLYMERS)), minor=True)
        ax.grid(which="minor", color="white", lw=0.65)
        ax.tick_params(which="minor", top=False, bottom=False, left=False, right=False)
        for spine in ax.spines.values():
            spine.set_visible(False)

    # ------------------------------------------------------
    # Shared colour bar
    # ------------------------------------------------------
    cax = axes_mm(40, 151.5, 107, 3.8)
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    ticks = (
        np.arange(-lim, lim + 1)
        if lim <= 3
        else np.unique(
            np.rint(
                np.linspace(-lim, lim, 5)
            ).astype(int)
        )
    )
    cb.set_ticks(ticks, labels=[f"{10.0**t:g}" if abs(t) <= 3 else rf"$10^{{{t}}}$" for t in ticks])
    cb.ax.tick_params(labelsize=8, length=2, pad=2)
    cb.set_label("CF ratio (scenario / reference)", labelpad=3)

    # ------------------------------------------------------
    # Reference case
    # Automatically obtained from the common fate engine
    # ------------------------------------------------------
    def geometry_text(geom):
        shape, size = geom
        dimension = (f"{size * 1000:g} µm" if size < 1 else f"{size:g} mm")
        detail = {"sphere": "diameter", "fiber": "diameter", "film": "thick"}
        return (f"{shape} " f"({dimension} {detail.get(shape, '')})")
    fig.text(
        0.5,
        1 - 171 / H,
        f"Reference: MaP {geometry_text(REF_MACRO)}; "
        f"MP₂ {geometry_text(REF_MICRO)}; "
        "equal water/sediment transformation rates.",
        ha="center",
        va="center",
        fontsize=7.6
    )
    return fig

# 6. MAIN

def main(run=None, show=None):
    if run is None:
        run = RUN_SCENARIOS
    if show is None:
        show = SHOW_FIGURE
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    file = RESULTS / "scenario_results.csv"
    if run:
        ssdr = literature_parameters(load_literature())
        df = calculate(ssdr)
        save_csv(df, file)
        summary(df)
        print(f"\n{len(df)} results saved to {file}")
    else:
        df = pd.read_csv(file, float_precision="round_trip")
    fig = plot_results(df)
    for ext in ("svg", "pdf", "png"):
        fig.savefig(FIGURES / f"figure_5.{ext}", dpi=600, facecolor="white")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return df

if __name__ == "__main__":
    main()
