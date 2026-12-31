# -*- coding: utf-8 -*-
"""Coupled marine macroplastic–secondary microplastic fate model for LCIA.

State order: MaP water, MaP sediment, MP2 water, MP2 sediment.
Emission: 1 kg to water. Kinetic rates are in yr^-1 and dimensions in mm.
Literature SSDRs are in um/yr; literature_parameters returns m/yr.
The shared eight-input vector uses SSDRs in um/yr.
"""

from pathlib import Path
from itertools import product
from math import factorial
import argparse

import numpy as np
import pandas as pd


# 1. INPUT DATA AND STUDY CONFIGURATION
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
FILE_LITERATURE = DATA / "SSDR_literature.csv"
PARAMETERS_FILE = DATA / "parameters.csv"

HORIZONS = {"short": 100.0, "infinite": None}
REF_MACRO = ("film", 1.0)
REF_MICRO = ("sphere", 0.1)
SHAPES = ["sphere", "fiber", "film"]
MICRO_SIZES_MM = [0.001, 0.01, 0.1, 1.0]
MACRO_SIZES_MM = {
    "film": [0.05, 0.1, 0.5, 1.0, 10.0],
    "fiber": [0.05, 0.1, 0.5, 1.0, 10.0],
    "sphere": [10.0, 50.0, 100.0],
}
MACRO_GEOMETRIES = [(shape, d) for shape, sizes in MACRO_SIZES_MM.items()
                    for d in sizes]
APPROACHES = ("marilca_static", "new_static", "new_dynamic_revised")
STATIC_APPROACHES = APPROACHES[:2]


def geometric_mean(values):
    values = np.asarray(values, float)
    if not values.size or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Invalid values for geometric mean")
    return np.exp(np.log(values).mean())


def load_parameters(path):
    """Read the fixed parameters; blanks distinguish bounds from fixed values."""
    df = pd.read_csv(path, float_precision="round_trip")
    required = {"parameter", "scope", "value", "min", "max", "unit"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing parameter columns: {required - set(df.columns)}")
    if df[["parameter", "scope", "unit"]].isna().any().any():
        raise ValueError("Missing parameter identifier or unit")
    return df.set_index(["parameter", "scope"], verify_integrity=True)


PARAMETERS = load_parameters(PARAMETERS_FILE)
POLYMERS = list(PARAMETERS.loc["SSDR_MarILCA"].index)


def _parameter(parameter, scope, unit, bounds=False):
    row = PARAMETERS.loc[(parameter, scope)]
    if row["unit"] != unit:
        raise ValueError(f"Invalid unit for {parameter}, {scope}: {row['unit']}")
    if bounds:
        values = row[["min", "max"]].to_numpy(float)
        if (not pd.isna(row["value"]) or not np.isfinite(values).all()
                or not 0 < values[0] <= values[1]):
            raise ValueError(f"Invalid bounds for {parameter}, {scope}")
        return tuple(values)
    value = float(row["value"])
    if (not np.isfinite(value) or value <= 0 or
            not row[["min", "max"]].isna().all()):
        raise ValueError(f"Invalid fixed value for {parameter}, {scope}")
    return value


# Names retained for the GSA and scenario scripts.
SSDR_MAR_BOUNDS = {p: _parameter("SSDR_MarILCA", p, "um/yr", True) for p in POLYMERS}
FC_BOUNDS = {p: _parameter("fC", p, "1", True) for p in POLYMERS}
K_SED_BOUNDS = {p: _parameter("k_sed", p, "1/yr", True) for p in POLYMERS}
K_RESUS_BOUNDS = _parameter("k_resus", "all", "1/yr", True)
K_BURIAL_BOUNDS = _parameter("k_burial", "all", "1/yr", True)
SHAPE_FACTOR = {s: _parameter("geometry_factor", s, "1") for s in SHAPES}
COMPARTMENTS = ("water", "sediment")
EEF = np.array([_parameter("EEF", c, "PAF m3/kg") for c in COMPARTMENTS])
DEPTH = np.array([_parameter("depth", c, "m") for c in COMPARTMENTS])
SDF = np.array([_parameter("SDF", c, "1") for c in COMPARTMENTS])

SSDR_MAR = {p: geometric_mean(b) * 1e-6 for p, b in SSDR_MAR_BOUNDS.items()}
FC = {p: geometric_mean(b) for p, b in FC_BOUNDS.items()}
K_SED = {p: geometric_mean(b) for p, b in K_SED_BOUNDS.items()}
K_RESUS = geometric_mean(K_RESUS_BOUNDS)
K_BURIAL = geometric_mean(K_BURIAL_BOUNDS)
WEIGHTS = np.array([EEF, EEF / DEPTH * SDF])


# 2. SSDR LITERATURE DATA
def load_literature(path=None):
    """Read the CSV without changing the experimental SSDRs.

    Literature labels: fragmentation = mass loss;
    biodegradation = CO2-derived observations/proxies.
    """
    path = Path(FILE_LITERATURE if path is None else path)
    required = {"Polymer type", "Phenomenon studied", "Included/excluded",
                "SSDR (um/yr)"}
    df = pd.read_csv(
        path,
        encoding="cp1252",
        sep=";",
        decimal=",",
        float_precision="round_trip"
    )
    df.columns = [" ".join(str(c).split()) for c in df.columns]

    if not required.issubset(df.columns):
        raise ValueError(f"Missing literature columns: {required - set(df.columns)}")
    for col in ("Polymer type", "Phenomenon studied", "Included/excluded"):
        df[col] = df[col].astype(str).str.strip()
    df["Polymer type"] = df["Polymer type"].replace({"PUR": "PU"})
    df["Phenomenon studied"] = df["Phenomenon studied"].str.lower()
    df = df.loc[
        df["Included/excluded"].str.lower().eq("included")
        & df["Polymer type"].isin(POLYMERS)
        & df["Phenomenon studied"].isin(["fragmentation", "biodegradation"])
    ].copy()
    df["SSDR (um/yr)"] = pd.to_numeric(df["SSDR (um/yr)"], errors="raise")
    values = df["SSDR (um/yr)"].to_numpy()
    if not len(values) or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Invalid included literature SSDRs")
    return df


def literature_parameters(df, return_audit=False):
    """Geometric means; split mass loss into fragmentation and mineralization."""
    groups = df.groupby(["Polymer type", "Phenomenon studied"])["SSDR (um/yr)"]
    names = {"fragmentation": "mass_loss", "biodegradation": "co2"}
    ssdr = (groups.agg(geometric_mean).unstack().rename(columns=names)
            .reindex(index=POLYMERS, columns=["mass_loss", "co2"]))
    if ssdr.isna().any().any():
        raise ValueError(f"Missing literature SSDRs:\n{ssdr}")
    ssdr["frag"] = ssdr["mass_loss"] - ssdr["co2"]
    if (ssdr["frag"] < 0).any():
        raise ValueError(f"Negative fragmentation SSDR:\n{ssdr[ssdr.frag < 0]}")

    if not return_audit:
        return ssdr * 1e-6

    counts = groups.count().unstack().rename(
        columns={"fragmentation": "n_mass_loss", "biodegradation": "n_co2"})
    audit = ssdr.join(counts.reindex(POLYMERS))
    audit["MarILCA"] = pd.Series(SSDR_MAR) * 1e6
    audit["mineral_fraction"] = ssdr["co2"] / ssdr["mass_loss"]
    audit["fC"] = pd.Series(FC)
    audit["k_sed"] = pd.Series(K_SED)
    audit["k_resus"] = K_RESUS
    audit["k_burial"] = K_BURIAL
    return ssdr * 1e-6, audit


# 3. SHARED FATE MODEL
def nominal_inputs(pol, ssdr):
    """Order: loss, CO2 [um/yr], fC, MaP/MP2 sed., MaP/MP2 resus., burial."""
    return np.array([ssdr.loc[pol, "mass_loss"] * 1e6,
                     ssdr.loc[pol, "co2"] * 1e6, FC[pol],
                     K_SED[pol], K_SED[pol], K_RESUS, K_RESUS, K_BURIAL])


def geometry(shape_size, fc):
    """Historical geometry conversion coefficient in m^-1 (includes fC)."""
    shape, size_mm = shape_size
    if not np.isfinite(size_mm) or size_mm <= 0:
        raise ValueError("Invalid particle dimension")
    return SHAPE_FACTOR[shape] * fc / (size_mm / 2000.0)


def kinetic_matrices(X, scenario=(1.0, 1.0), micro=REF_MICRO, macro=REF_MACRO,
                     approach="new_dynamic_revised"):
    """Column-oriented 4x4 fate matrices and two terminal removal vectors.

    X is a batch of eight-input vectors. Scenario multipliers apply only
    to sediment fragmentation and mineralization (MaP and MP2).
    """
    X = np.asarray(X, float)
    if X.ndim != 2 or X.shape[1] != 8 or not np.isfinite(X).all() or (X <= 0).any():
        raise ValueError("Invalid kinetic inputs")
    if approach not in APPROACHES:
        raise ValueError(f"Unknown approach: {approach}")
    loss, co2, fc, sed_m, sed_p, res_m, res_p, burial = X.T
    if (co2 > loss + 1e-12).any():
        raise ValueError("CO2 exceeds mass loss")
    frag_sed, mineral_sed = scenario
    if not np.isfinite(scenario).all() or min(scenario) < 0:
        raise ValueError("Invalid sediment multipliers")

    gm, gp = geometry(macro, fc), geometry(micro, fc)
    fw = gm * np.maximum(loss - co2, 0.) * 1e-6
    mw = gm * co2 * 1e-6
    if approach in STATIC_APPROACHES:
        fw, mw = np.zeros(len(X)), np.zeros(len(X))
    dw = gp * co2 * 1e-6
    fs, ms, ds = frag_sed * fw, mineral_sed * mw, mineral_sed * dw

    K = np.zeros((len(X), 4, 4))
    K[:, 0, 0] = -(fw + mw + sed_m)
    K[:, 0, 1], K[:, 1, 0] = res_m, sed_m
    K[:, 1, 1] = -(fs + ms + res_m + burial)
    K[:, 2, 0], K[:, 3, 1] = fw, fs
    K[:, 2, 2] = -(dw + sed_p)
    K[:, 2, 3], K[:, 3, 2] = res_p, sed_p
    K[:, 3, 3] = -(ds + res_p + burial)
    mineral = np.column_stack([mw, ms, dw, ds])
    buried = np.column_stack([np.zeros(len(X)), burial, np.zeros(len(X)), burial])
    np.testing.assert_allclose(-K.sum(axis=1), mineral + buried, atol=1e-10)
    return K, mineral, buried


# Numerical constants for the [13/13] Padé approximation of exp(A).
# These are mathematical coefficients, not environmental model parameters.
PADE_ORDER = 13
PADE_THETA = 5.371920351148152
PADE_COEFF = np.array([
    factorial(2 * PADE_ORDER - j)
    // (factorial(PADE_ORDER - j) * factorial(j))
    for j in range(PADE_ORDER + 1)
], dtype=float)
PADE_COEFF /= PADE_COEFF[0]


def exp_and_integral(K, T):
    """Batched Padé(13) scaling and squaring for exp(KT) and its integral.

    Direct simultaneous calculation avoids cancellation for slow processes.
    Retains the original solver and arithmetic order.
    """
    I = np.broadcast_to(np.eye(K.shape[-1]), K.shape)
    norm = np.max(np.sum(np.abs(K), axis=1), axis=1) * T
    s = np.maximum(0, np.ceil(np.log2(np.maximum(
        norm / PADE_THETA, 1)))).astype(int)
    h = (T / np.exp2(s))[:, None, None]
    A = K * h
    A2 = A @ A
    A4 = A2 @ A2
    A6 = A4 @ A2

    b = PADE_COEFF
    P = (A6 @ (b[13] * A6 + b[11] * A4 + b[9] * A2)
         + b[7] * A6 + b[5] * A4 + b[3] * A2 + b[1] * I)
    V = (A6 @ (b[12] * A6 + b[10] * A4 + b[8] * A2)
         + b[6] * A6 + b[4] * A4 + b[2] * A2 + I)
    U = A @ P
    E = np.linalg.solve(V - U, V + U)
    F = np.linalg.solve(V - U, 2 * h * P)

    # F(2h) = F(h) + E(h)F(h); E(2h) = E(h)^2.
    for j in range(int(s.max())):
        mask = s > j
        F[mask] += E[mask] @ F[mask]
        E[mask] = E[mask] @ E[mask]
    return E, F


def solve_fate(K, mineral, buried, T):
    """Remaining mass E and integrated fate F for every initial model cell."""
    if T is None:
        E = np.zeros_like(K)
        F = np.linalg.solve(K, -np.broadcast_to(np.eye(4), K.shape))
    else:
        if not np.isfinite(T) or T <= 0:
            raise ValueError("Invalid time horizon")
        E, F = exp_and_integral(K, T)
    if not np.isfinite(E).all() or not np.isfinite(F).all():
        raise ValueError("Nonfinite fate results")
    if (E < -1e-8).any() or (F < -1e-8).any():
        raise ValueError("Negative remaining mass or fate factors")
    closure = E.sum(axis=1) + ((mineral + buried)[:, :, None] * F).sum(axis=1)
    np.testing.assert_allclose(closure, 1, atol=1e-7, rtol=0)
    return E, F


def fate(X, scenario=(1.0, 1.0), micro=REF_MICRO, macro=REF_MACRO):
    """Batched dynamic and revised static FFs (initial cells 0 and 2)."""
    K, mineral, buried = kinetic_matrices(X, scenario, micro, macro)
    _, short = solve_fate(K, mineral, buried, HORIZONS["short"])
    _, infinite = solve_fate(K, mineral, buried, None)
    if (short - infinite > 1e-7 * np.maximum(1, infinite)).any():
        raise ValueError("Finite-horizon FF exceeds infinite FF")
    return (np.maximum(short[:, :, [0, 2]], 0),
            np.maximum(infinite[:, :, [0, 2]], 0), mineral, buried)


def evaluate(X, scenario=(1.0, 1.0), micro=REF_MICRO, macro=REF_MACRO):
    """CFs [sample, output, approach].

    Output: short midpoint, short endpoint, infinite midpoint, infinite endpoint.
    Approach: dynamic MaP emission, revised static 100% MP2 emission.
    """
    short, infinite, _, _ = fate(X, scenario, micro, macro)
    return np.concatenate([WEIGHTS @ short[:, 2:, :],
                           WEIGHTS @ infinite[:, 2:, :]], axis=1)


def characterization_factors(ff):
    mid, end = WEIGHTS * ff[-2:]
    return {"CFmid_water_point": mid[0], "CFmid_sed_point": mid[1],
            "CFmid_total_point": mid.sum(), "CFend_water_point": end[0],
            "CFend_sed_point": end[1], "CFend_total_point": end.sum()}


# 4. DETERMINISTIC FF, CF AND MASS BUDGET
def run_model(pol, ssdr, approach, horizon, T, micro=REF_MICRO, macro=None,
              *, scenario=(1.0, 1.0), inputs=None):
    """One deterministic result; the column names match the original CSV."""
    if approach not in APPROACHES:
        raise ValueError(f"Unknown approach: {approach}")
    if horizon not in HORIZONS or T != HORIZONS[horizon]:
        raise ValueError("Horizon label and time horizon disagree")
    static = approach in STATIC_APPROACHES
    historical = approach == "marilca_static"
    if static != (macro is None):
        raise ValueError("Macro geometry required only for dynamic emissions")

    X = nominal_inputs(pol, ssdr) if inputs is None else np.asarray(inputs, float).copy()
    if X.shape != (8,):
        raise ValueError("Expected eight kinetic inputs")
    if historical:
        # Historical removal is not necessarily mineralization.
        X[:2] = SSDR_MAR[pol] * 1e6
    K, mineral, buried = kinetic_matrices(
        X[None, :], scenario, micro, REF_MACRO if static else macro, approach)
    E, F = solve_fate(K, mineral, buried, T)
    k, mineral, buried = K[0], mineral[0], buried[0]
    col = 2 if static else 0
    m0, ff, m = np.eye(4)[:, col], F[0, :, col], E[0, :, col]
    k_frag = np.array([k[2, 0], k[3, 1]])

    # Finite-horizon integrated removal time budgets (not removed mass).
    if T is None:
        FF_burial, FF_removal, budget = np.nan, np.nan, np.inf
    else:
        integrated = np.linalg.solve(k, ff - T * m0)
        FF_burial = float(buried @ integrated)
        FF_removal = float(mineral @ integrated)
        budget = ff.sum() + FF_burial + FF_removal
        np.testing.assert_allclose(budget, T, atol=1e-5, rtol=0)
        if min(FF_burial, FF_removal) < -1e-8:
            raise ValueError("Negative removed fate factor")

    M_burial, M_removal = float(buried @ ff), float(mineral @ ff)
    mass_closure = m.sum() + M_burial + M_removal
    np.testing.assert_allclose(mass_closure, 1, atol=1e-7, rtol=0)
    if min(M_burial, M_removal) < -1e-8:
        raise ValueError("Negative cumulative removal")

    # Cumulative transfers and separate MaP/MP2 mass balances.
    M_frag = 0.0 if static else float(k_frag @ ff[:2])
    M_co2_MaP = 0.0 if static else float(mineral[:2] @ ff[:2])
    M_co2_MP2 = float(mineral[2:] @ ff[-2:])
    M_burial_MaP = 0.0 if static else X[7] * ff[1]
    M_burial_MP2 = X[7] * ff[-1]
    if not static:
        np.testing.assert_allclose(
            m[:2].sum() + M_frag + M_co2_MaP + M_burial_MaP, 1, atol=1e-7, rtol=0)
        np.testing.assert_allclose(
            m[-2:].sum() + M_co2_MP2 + M_burial_MP2, M_frag, atol=1e-7, rtol=0)

    row = {
        "polymer": pol, "approach": approach, "horizon": horizon,
        "emission": "micro" if static else "MaP",
        "macro_shape": None if static else macro[0],
        "macro_size_mm": None if static else macro[1],
        "micro_shape": micro[0], "micro_size_mm": micro[1],
        "ksed_point": X[4] if static else X[3],
        "kfrag_w_point": k_frag[0], "kfrag_s_point": k_frag[1],
        "kbiodeg_MaP_w_point": mineral[0], "kbiodeg_MaP_s_point": mineral[1],
        "kbiodeg_w_point": np.nan if historical else mineral[2],
        "kbiodeg_s_point": np.nan if historical else mineral[3],
        "kdeg_w_point": mineral[2] if historical else np.nan,
        "kdeg_s_point": mineral[3] if historical else np.nan,
        "FF_MaP_w_point": np.nan if static else ff[0],
        "FF_MaP_s_point": np.nan if static else ff[1],
        "FF_MP_w_point": ff[2], "FF_MP_s_point": ff[3],
        "M_MaP_w_point": 0.0 if static else m[0],
        "M_MaP_s_point": 0.0 if static else m[1],
        "M_MP_w_point": m[2], "M_MP_s_point": m[3],
        "M_fragmented_point": M_frag, "M_co2_MaP_point": M_co2_MaP,
        "M_co2_MP2_point": np.nan if historical else M_co2_MP2,
        "M_burial_MaP_point": M_burial_MaP, "M_burial_MP2_point": M_burial_MP2,
        "FF_removed_burial_point": FF_burial,
        "FF_removed_co2_point": np.nan if historical else FF_removal,
        "M_burial_mass_point": M_burial,
        "M_co2_mass_point": np.nan if historical else M_removal,
        "M_remaining_point": m.sum(), "mass_closure_point": mass_closure,
        "budget_closure_point": budget,
        **characterization_factors(ff),
        "M_degraded_point": M_removal if historical else np.nan,
        "FF_removed_deg_point": FF_removal if historical else np.nan,
    }
    return row


def calculate_all(ssdr):
    """Full original geometry grid, restricted to the three published approaches."""
    rows = []
    for pol, (h, T), micro in product(POLYMERS, HORIZONS.items(),
                                       product(SHAPES, MICRO_SIZES_MM)):
        for approach in STATIC_APPROACHES:
            rows.append(run_model(pol, ssdr, approach, h, T, micro))
        for macro in MACRO_GEOMETRIES:
            rows.append(run_model(pol, ssdr, "new_dynamic_revised", h, T, micro, macro))
    df = pd.DataFrame(rows)
    if not np.isfinite(df[["CFmid_total_point", "CFend_total_point"]]).all().all():
        raise ValueError("Invalid CFs")
    return df


def save_csv(df, path, index=False):
    """Write validated output atomically, without rounding."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=index)
    tmp.replace(path)


def main(literature_path=None, output=None):
    literature = load_literature(literature_path)
    ssdr, audit = literature_parameters(literature, return_audit=True)
    results = calculate_all(ssdr)
    out = Path(output) if output is not None else HERE / "results"
    save_csv(results, out / "CF_all_summary.csv")
    # All SSDRs in this output are in um/yr; transport rates in yr^-1.
    save_csv(audit, out / "model_parameters.csv", index=True)
    print(audit.to_string(float_format=lambda x: f"{x:.6g}"))
    print(f"Saved {len(results)} deterministic cases in {out}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--literature", type=Path, default=FILE_LITERATURE)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    main(args.literature, args.output)
