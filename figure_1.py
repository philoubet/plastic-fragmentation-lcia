# -*- coding: utf-8 -*-
"""Complete Figure 1 (a–g) using the common model.py fate engine.

Run alongside model.py. Panels a and b are imported from
data/model_drawing.svg as editable vector graphics.
The page, panel positions and typography come from the original Inkscape SVG.
"""

from pathlib import Path
import shutil
import subprocess
import os
import re
import webbrowser
import xml.etree.ElementTree as ET
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, ScalarFormatter

from model import (
    HERE,
    load_literature, literature_parameters, nominal_inputs,
    kinetic_matrices, solve_fate, run_model, HORIZONS, REF_MICRO, REF_MACRO
)

# ==========================================================
# 1. CONFIGURATION
# ==========================================================

POLYMER = "PP"
MICRO = REF_MICRO
FILM = ("film", 0.1)       # thickness, mm (100 µm)
SPHERE = ("sphere", 10.0)   # diameter, mm

T_MAIN, T_INSET, DT = 500, 2500, 0.25

SHOW_FIGURE = False  # True: open complete SVG in the default browser

OUT = HERE / "figures" / "figure_1.svg"
MODEL_SVG = HERE / "data" / "model_drawing.svg"

# Exact physical size of the original Inkscape SVG (points).
W, H = 744.80499, 862.05499

# Coordinates from the original Inkscape SVG.
# Origin: upper left of page. All values in points.
TITLE_X = [37.3575, 276.71625, 516.075]
TITLE_Y = [21.56, 292.14455, 588.42041]

PROFILE_X = [54.21375, 293.5725, 532.93125]
PROFILE_Y, PROFILE_W, PROFILE_H = 310.62913, 168.5625, 202.18223

TABLE = (512.70375, 87.111357, 209.0175, 153.36)
CF_AX = (54.21375, 611.05863, 647.28, 202.18223)

INSET = [.53, .62, .38, .14]

# Original placement of the two combined model diagrams (points).
MODEL_X, MODEL_Y = 17.5878, 1.3293
MODEL_WIDTH = 165 * 72 / 25.4

# Exact colours of the original figure.
COLORS = ["#0B3C5D", "#B07D2C", "#3FA7D6", "#E3B23C"]
LABELS = ["MaP, water", "MaP, sediment", "MP₂, water", "MP₂, sediment"]

def configure_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "font.size": 11,
        "axes.labelsize": 11,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 7,
        "axes.linewidth": 1.1,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.grid": False,
        "svg.fonttype": "none",
        "svg.hashsalt": "Fig1_full",
        "savefig.bbox": None,
    })

def geometry_label(geometry):
    shape, mm = geometry
    size = f"{mm * 1000:g} µm" if mm < 1 else f"{mm:g} mm"
    return f"{shape} {size}"

CASES = [
    ("d", "new_static", None, "Static"),
    ("e", "new_dynamic_revised", FILM,
     "Dynamic\n" + geometry_label(FILM).capitalize()),
    ("f", "new_dynamic_revised", SPHERE,
     "Dynamic\n" + geometry_label(SPHERE).capitalize()),
]

def add_axes(fig, rectangle, name):
    """Convert SVG page coordinates into Matplotlib axes coordinates."""
    x, y, w, h = rectangle
    ax = fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    ax.set_gid(name)
    return ax

def panel_title(fig, letter, title, column, row):
    x, y = TITLE_X[column], TITLE_Y[row]
    fig.text(
        x / W,
        1 - y / H,
        letter + ".",
        fontsize=11,
        weight="bold",
        va="baseline",
        gid=f"title_{letter}_letter"
    )
    fig.text((x + 14) / W, 1 - y / H, title, fontsize=11, va="baseline", gid=f"title_{letter}_text")

# ==========================================================
# 2. FATE PROFILES (d, e, f)
# ==========================================================

def profile(ssdr, approach, macro):
    x = nominal_inputs(POLYMER, ssdr)[None, :]
    static = approach == "new_static"
    K, mineral, buried = kinetic_matrices(
        x,
        micro=MICRO,
        macro=REF_MACRO if static else macro,
        approach=approach
    )
    E, _ = solve_fate(K, mineral, buried, DT)
    n = int(round(T_INSET / DT))
    if not np.isclose(n * DT, T_INSET):
        raise ValueError("T_INSET must be a multiple of DT")
    time = np.arange(n + 1) * DT
    masses = np.zeros((n + 1, 4))
    source = 2 if static else 0
    masses[0, source] = 1.0
    for j in range(n):
        masses[j + 1] = E[0] @ masses[j]

    # Numerical checks
    E_end, _ = solve_fate(K, mineral, buried, T_INSET)
    np.testing.assert_allclose(masses[-1], E_end[0, :, source], atol=1e-8, rtol=1e-7)
    if not np.isfinite(masses).all() or (masses < -1e-9).any():
        raise ValueError("Invalid mass trajectory")
    if (masses.sum(axis=1) > 1 + 1e-8).any():
        raise ValueError("Mass balance error")
    return time, np.maximum(masses, 0)

def plot_profile(fig, time, masses, column, static):
    panel = CASES[column][0]
    ax = add_axes(fig, (PROFILE_X[column], PROFILE_Y, PROFILE_W, PROFILE_H), f"panel_{panel}")
    ids = [2, 3] if static else [0, 1, 2, 3]
    visible = time <= T_MAIN
    for i in ids:
        ax.plot(time[visible], masses[visible, i], color=COLORS[i], label=LABELS[i], lw=2.6)
    ax.set(
        xlim=(0, T_MAIN),
        ylim=(0, 1.02),
        xticks=np.arange(0, T_MAIN + 1, 200),
        yticks=np.linspace(0, 1, 6),
        xlabel="Time (years)"
    )
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    if static:
        ax.set_ylabel("Mass (kg kg⁻¹)")
    ax.legend(
        loc="upper right",
        frameon=False,
        handlelength=2.0,
        borderaxespad=.35,
        labelspacing=.24,
        handletextpad=.45
    )

    # Long-term inset
    ins = ax.inset_axes(INSET)
    ins.set_gid(f"inset_{panel}")
    for i in ids:
        ins.plot(time, masses[:, i], color=COLORS[i], lw=.85, alpha=.65)
    ins.set(xlim=(0, T_INSET), ylim=(0, 1.02), xticks=[0, T_INSET], yticks=[])
    ins.tick_params(axis="x", labelsize=8, length=2, pad=2)
    ins.spines["top"].set_visible(False)
    ins.spines["right"].set_visible(False)
    for spine in ins.spines.values():
        spine.set_linewidth(.8)

# ==========================================================
# 3. CHARACTERIZATION FACTORS (g)
# ==========================================================

def cf_values(ssdr):
    rows = {}
    for panel, approach, macro, label in CASES:
        for h in ("short", "infinite"):
            rows[panel, h] = run_model(
                POLYMER,
                ssdr,
                approach,
                h,
                HORIZONS[h],
                micro=MICRO,
                macro=macro
            )
    water = np.array([r["CFmid_water_point"] for r in rows.values()])
    sediment = np.array([r["CFmid_sed_point"] for r in rows.values()])
    np.testing.assert_allclose(
        water + sediment,
        [r["CFmid_total_point"] for r in rows.values()],
        rtol=1e-10
    )
    if (not np.isfinite(water + sediment).all() or min(water.min(), sediment.min()) < 0):
        raise ValueError("Invalid CFs")
    return water, sediment, rows

def plot_cf(fig, water, sediment):
    ax = add_axes(fig, CF_AX, "panel_g")
    x = np.array([0, 1, 2.7, 3.7, 5.4, 6.4])
    width = .66
    total = water + sediment
    ax.bar(x, water, width=width, color=COLORS[2], label="Water")
    ax.bar(x, sediment, bottom=water, width=width, color=COLORS[3], label="Sediment")

    # Static conversion fractions
    for i in (0, 1):
        for fraction in (.10, .005):
            y = fraction * total[i]
            ax.hlines(
                y,
                x[i] - width/2,
                x[i] + width/2,
                color="#263747",
                lw=.8,
                linestyles="--",
                zorder=4
            )
        ax.annotate(
            "100%",
            (x[i], total[i]),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10
        )
    for fraction, label in ((.10, "10%"), (.005, "0.5%")):
        ax.annotate(
            label,
            (x[1] + width/2, fraction * total[1]),
            xytext=(4, 3 if fraction == .10 else 1),
            textcoords="offset points",
            va="bottom",
            fontsize=10
        )

    # Separate the three approaches
    for xi in (1.85, 4.55):
        ax.axvline(xi, color=".4", lw=.9, ls=":")
    ax.set_xticks(x, ["Short", "Infinite"] * 3, fontsize=11)
    for i, (_, _, _, label) in enumerate(CASES):
        ax.text(
            x[2*i:2*i+2].mean(),
            -.10,
            label,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=11
        )
    ax.set(
        xlim=(-.65, 7.05),
        ylim=(0, 1.14 * max(total.max(), 1e-12)),
        ylabel="CF (PAF·m³·yr·kg⁻¹ MaP)"
    )
    fmt = ScalarFormatter(useMathText=True)
    fmt.set_powerlimits((0, 0))
    ax.yaxis.set_major_formatter(fmt)
    ax.yaxis.get_offset_text().set_fontsize(11)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles[::-1],
        labels[::-1],
        loc="upper right",
        frameon=False,
        fontsize=7,
        handlelength=1.6,
        labelspacing=.25,
        handletextpad=.45
    )

# ==========================================================
# 4. PARAMETER TABLE (c)
# ==========================================================

def scientific(value):
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:.2e}".split("e")
    return rf"${float(mantissa):g}\times10^{{{int(exponent)}}}$"

def parameter_table(fig, ssdr, rows):
    ax = add_axes(fig, TABLE, "panel_c")
    ax.axis("off")
    d, e, f = [rows[p, "short"] for p in ("d", "e", "f")]
    x = nominal_inputs(POLYMER, ssdr)

    # The reference figure assumes identical rates in water and sediment,
    # and identical transport rate constants for MaP and MP2.
    np.testing.assert_allclose(x[[3, 5]], x[[4, 6]], rtol=1e-10)
    film = geometry_label(FILM)
    sphere = geometry_label(SPHERE)
    data = [
        ["Polymer MaP", POLYMER],
        ["MP₂", f"{MICRO[1]:g} mm, {MICRO[0]}"],
        [
            r"$k_{\mathrm{biodeg}}$ (MP₂)",
            scientific(d["kbiodeg_w_point"])
        ],
        [
            rf"$k_{{\mathrm{{frag}}}}$ ({film})",
            scientific(e["kfrag_w_point"])
        ],
        [
            rf"$k_{{\mathrm{{frag}}}}$ ({sphere})",
            scientific(f["kfrag_w_point"])
        ],
        [
            rf"$k_{{\mathrm{{biodeg}}}}$ ({film})",
            scientific(e["kbiodeg_MaP_w_point"])
        ],
        [
            rf"$k_{{\mathrm{{biodeg}}}}$ ({sphere})",
            scientific(f["kbiodeg_MaP_w_point"])
        ],
        [r"$k_{\mathrm{sed}}$", scientific(x[3])],
        [r"$k_{\mathrm{res}}$", scientific(x[5])],
        [r"$k_{\mathrm{bur}}$", scientific(x[7])],
    ]
    table = ax.table(
        cellText=data,
        colLabels=["Parameter", "Value (k: yr⁻¹)"],
        colWidths=[.60, .40],
        cellLoc="left",
        colLoc="left",
        bbox=[0, 0, 1, 1]
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row, col), cell in table.get_celld().items():
        cell.PAD = .055
        cell.set_edgecolor("#B8B8B8")
        cell.set_linewidth(.35)
        cell.set_facecolor(
            "#F1F1F1" if row == 0 else "white"
        )
        cell.get_text().set_ha("left" if col == 0 else "right")
        if row == 0:
            cell.get_text().set_weight("bold")
    print("\nFIGURE 1 – PARAMETERS")
    for label, value in data:
        print(label.replace("$", ""), value.replace("$", ""))

# ==========================================================
# 5. INSERT EDITABLE MODEL DIAGRAMS (a, b)
# ==========================================================

def insert_models(output, drawing):
    """Insert the Inkscape drawing without rasterizing it."""
    ns = "http://www.w3.org/2000/svg"
    for prefix, uri in {
        "": ns,
        "xlink": "http://www.w3.org/1999/xlink",
        "inkscape": "http://www.inkscape.org/namespaces/inkscape",
        "sodipodi": "http://sodipodi.sourceforge.net/DTD/sodipodi-0.dtd",
        "dc": "http://purl.org/dc/elements/1.1/",
        "cc": "http://creativecommons.org/ns#",
        "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    }.items():
        ET.register_namespace(prefix, uri)

    # Read the Matplotlib figure and the model drawing
    tree = ET.parse(output)
    model = ET.parse(drawing).getroot()
    x, y, w, h = map(float, model.attrib["viewBox"].replace(",", " ").split())
    if w <= 0 or h <= 0:
        raise ValueError("Invalid model_drawing.svg viewBox")
    scale = MODEL_WIDTH / w

    # Insert both diagrams together at the original position
    group = ET.SubElement(
        tree.getroot(),
        f"{{{ns}}}g",
        {
            "id": "panels_ab",
            "transform": (
                f"translate({MODEL_X} {MODEL_Y}) "
                f"scale({scale}) "
                f"translate({-x} {-y})"
            )
        }
    )
    for child in model:
        if child.tag.split("}")[-1] not in {"namedview", "metadata", "title", "desc"}:
            group.append(child)

    # Rename imported SVG IDs to avoid conflicts with Matplotlib IDs
    elements = list(group.iter())[1:]
    ids = {e.attrib["id"]: "model_" + e.attrib["id"] for e in elements if "id" in e.attrib}
    url_pattern = re.compile(
        r"url\(\s*(['\"]?)#([^)'\"\s]+)\1\s*\)"
    )
    def replace_url(match):
        return "url(#" + ids.get(match.group(2), match.group(2)) + ")"
    for e in elements:
        for key, value in list(e.attrib.items()):
            if key == "id":
                e.set(key, ids[value])
            elif key.split("}")[-1] == "href" and value.startswith("#"):
                e.set(
                    key,
                    "#" + ids.get(value[1:], value[1:])
                )
            else:
                e.set(key, url_pattern.sub(replace_url, value))
        if e.tag == f"{{{ns}}}style" and e.text:
            e.text = url_pattern.sub(replace_url, e.text)

    # Save the complete vector figure
    tree.write(output, encoding="utf-8", xml_declaration=True)

# ==========================================================
# 6. ASSEMBLE FIGURE
# ==========================================================

def export_optional_formats(output):
    """Export the assembled SVG at 600 dpi, using Inkscape if installed."""
    exe = os.environ.get("INKSCAPE_EXE") or shutil.which("inkscape")
    if not exe:
        windows_path = Path("C:/Program Files/Inkscape/bin/inkscape.exe")
        if windows_path.is_file():
            exe = str(windows_path)
    if not exe:
        print("Inkscape not found: SVG saved; PDF and PNG export skipped.")
        return
    for ext in ("pdf", "png"):
        target = output.with_suffix("." + ext)
        command = [exe, str(output), f"--export-type={ext}", f"--export-filename={target}"]
        if ext == "png":
            command.append("--export-dpi=600")
        subprocess.run(command, check=True)

def main(ssdr=None, show=None):
    configure_style()
    if show is None:
        show = SHOW_FIGURE
    if not MODEL_SVG.is_file():
        raise FileNotFoundError(f"Place model_drawing.svg here: {MODEL_SVG.parent}")
    if ssdr is None:
        ssdr = literature_parameters(load_literature())
    fig = plt.figure(figsize=(W / 72, H / 72), facecolor="white")

    # Panel titles
    panel_title(fig, "a", "Model for the static frag.", 0, 0)
    panel_title(fig, "b", "Model for the dynamic frag.", 1, 0)
    panel_title(fig, "c", "Example parameters for the models", 2, 0)
    panel_title(fig, "d", "Fate, static frag. (MaP→MP₂ = 100%)", 0, 1)
    panel_title(fig, "e", f"Fate, dynamic frag. ({geometry_label(FILM)})", 1, 1)
    panel_title(fig, "f", f"Fate, dynamic frag. ({geometry_label(SPHERE)})", 2, 1)
    panel_title(
        fig, "g",
        "Characterization factors for MP₂-induced physical effects "
        "following emission of 1 kg of macroplastic to marine water",
        0, 2
    )

    # Characterization factors
    water, sediment, rows = cf_values(ssdr)

    # Parameter table
    parameter_table(fig, ssdr, rows)

    # Fate profiles
    for column, (panel, approach, macro, label) in enumerate(CASES):
        time, masses = profile(ssdr, approach, macro)
        plot_profile(fig, time, masses, column, approach == "new_static")

    # CF comparison
    plot_cf(fig, water, sediment)

    # Save the Matplotlib figure
    OUT.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(OUT, facecolor="white")

    # Integrate panels a and b
    insert_models(OUT, MODEL_SVG)
    export_optional_formats(OUT)

    # Numerical results
    print("\nFIGURE 1 – MIDPOINT CFs")
    for (panel, horizon), r in rows.items():
        print(f"{panel}  {horizon:8s}  " f"{r['CFmid_total_point']:.6g}")
    print("\nSaved:", OUT)

    # Display the complete SVG, including the model drawings
    if show:
        webbrowser.open(OUT.resolve().as_uri())
    plt.close(fig)
    return fig

if __name__ == "__main__":
    main()
