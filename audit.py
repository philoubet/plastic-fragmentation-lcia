# -*- coding: utf-8 -*-
"""Numerical tests and optional regression against the published CF CSV.

python audit.py
python audit.py --reference path/to/CF_all_summary.csv
python audit.py --reference path/to/CF_all_summary.csv --literature path/to/SSDR_literature.csv

Without literature observations, the regression reconstructs nominal SSDRs
from the reference rate constants. This checks numerical equivalence, not
literature selection or the accuracy of the original evidence.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import expm

import model as M

KEY = ["polymer", "approach", "horizon", "macro_shape", "macro_size_mm",
       "micro_shape", "micro_size_mm"]
RTOL, ATOL = 1e-8, 1e-8


def numerical_tests():
    rng = np.random.default_rng(2026)
    lo = [0.001, 0.0001, 0.9, 1e-7, 1e-7, 0.01679, 0.01679, 0.0017282]
    hi = [1680., 1534., 60., 55.32, 55.32, 0.420, 0.420, 0.043]
    X = np.exp(rng.uniform(np.log(lo), np.log(hi), size=(64, 8)))
    X[:, 1] = np.minimum(X[:, 1], X[:, 0])
    max_E, max_F, max_mass, max_inf = 0., 0., 0., 0.
    # Include extreme geometries and reduced/no sediment fragmentation.
    designs = [(M.REF_MACRO, M.REF_MICRO, (1., 1.)),
               (("film", 0.05), ("sphere", 0.01), (0.01, 1.)),
               (("sphere", 100.), ("film", 0.01), (0., 0.01))]
    for macro, micro, scenario in designs:
        K, mineral, buried = M.kinetic_matrices(X, scenario, micro, macro)
        E, F = M.solve_fate(K, mineral, buried, 100.)
        _, Finf = M.solve_fate(K, mineral, buried, None)
        # Independent reference: block matrix exponential, not the shared solver.
        for i, k in enumerate(K):
            block = np.zeros((8, 8))
            block[:4, :4], block[:4, 4:] = k, np.eye(4)
            ref = expm(100. * block)
            np.testing.assert_allclose(E[i], ref[:4, :4], rtol=RTOL, atol=ATOL)
            np.testing.assert_allclose(F[i], ref[:4, 4:], rtol=RTOL, atol=ATOL)
            max_E = max(max_E, np.max(np.abs(E[i] - ref[:4, :4])))
            max_F = max(max_F, np.max(np.abs(F[i] - ref[:4, 4:])) /
                        max(1., np.max(np.abs(ref[:4, 4:]))))
        max_mass = max(max_mass, np.max(np.abs(
            E.sum(axis=1) + ((mineral + buried)[:, :, None] * F).sum(axis=1) - 1)))
        # Infinite-horizon fundamental matrix and ordering of horizons.
        residual = K @ Finf + np.eye(4)
        max_inf = max(max_inf, np.max(np.abs(residual)))
        np.testing.assert_allclose(residual, 0, atol=1e-7, rtol=0)
        if (F - Finf > 1e-7 * np.maximum(1, Finf)).any():
            raise AssertionError("Finite residence exceeds infinite residence")

    # Analytic independent first-order loss from four uncoupled cells.
    rates = np.array([0.001, 0.1, 1., 100.])
    K = -np.diag(rates)[None, :, :]
    E, F = M.solve_fate(K, rates[None, :], np.zeros((1, 4)), 100.)
    np.testing.assert_allclose(E[0], np.diag(np.exp(-rates * 100.)), atol=1e-10)
    np.testing.assert_allclose(F[0], np.diag(-np.expm1(-rates * 100.) / rates))

    # No non-mineralized mass loss implies no MaP -> MP2 transfer.
    x = np.array([[0.01, 0.01, 1., 0.018, 0.018, 0.084, 0.084, 0.00862]])
    cf = M.evaluate(x)
    np.testing.assert_allclose(cf[:, :, 0], 0, atol=1e-12)
    if not (cf[:, :, 1] > 0).all():
        raise AssertionError("Static MP2 CF must be positive")

    print(f"PASS: {len(X) * len(designs)} independent matrix-exponential comparisons")
    print(f"  Maximum absolute E error:        {max_E:.3e}")
    print(f"  Maximum normalized F error:      {max_F:.3e}")
    print(f"  Maximum mass closure error:      {max_mass:.3e}")
    print(f"  Maximum infinite matrix residual: {max_inf:.3e}")
    print("PASS: analytical uncoupled fate and zero-fragmentation cases")


def check_literature_snapshot(lit):
    """Regression checks for the manuscript's revised literature dataset."""
    expected = {"PHA": (5, 17), "PLA": (5, 2), "PA/Nylon": (2, 2),
                "PET": (4, 1), "PU": (2, 1), "PVC": (2, 1), "PP": (4, 2),
                "HDPE": (5, 1), "LDPE": (3, 8), "PS": (3, 1), "EPS": (2, 1)}
    counts = lit.groupby(["Polymer type", "Phenomenon studied"]).size()
    for pol, count in expected.items():
        got = tuple(int(counts.get((pol, c), 0))
                    for c in ("fragmentation", "biodegradation"))
        if got != count:
            raise AssertionError(f"{pol}: expected counts {count}; got {got}")
    for endpoint, values in {"fragmentation": [0.001, 320.256],
                             "biodegradation": [0.001, 45.600]}.items():
        got = np.sort(lit.loc[lit["Polymer type"].eq("PA/Nylon")
                             & lit["Phenomenon studied"].eq(endpoint), "SSDR (um/yr)"])
        np.testing.assert_allclose(got, values, rtol=0, atol=0.000501)
    print("PASS: revised literature counts and PA/Nylon snapshot")


def infer_reference_ssdr(reference):
    """Recover nominal SSDRs ONLY for regression, not as publication inputs."""
    r = reference.loc[
        reference.approach.eq("new_dynamic_revised")
        & reference.horizon.eq("short")
        & reference.macro_shape.eq(M.REF_MACRO[0])
        & reference.macro_size_mm.eq(M.REF_MACRO[1])
        & reference.micro_shape.eq(M.REF_MICRO[0])
        & reference.micro_size_mm.eq(M.REF_MICRO[1])
    ].set_index("polymer", verify_integrity=True).reindex(M.POLYMERS)
    frag, co2 = [], []
    for p, row in r.iterrows():
        frag.append(row.kfrag_w_point / M.geometry(M.REF_MACRO, M.FC[p]))
        co2.append(row.kbiodeg_w_point / M.geometry(M.REF_MICRO, M.FC[p]))
    ssdr = pd.DataFrame({"frag": frag, "co2": co2}, index=M.POLYMERS)
    ssdr["mass_loss"] = ssdr["frag"] + ssdr["co2"]
    if not np.isfinite(ssdr).all().all():
        raise ValueError("Reference CSV lacks the nominal geometry for some polymers")
    return ssdr


def compare_csv(reference, ssdr):
    """Compare every common result column, preserving missing and infinite values."""
    ref = reference.loc[reference.approach.isin(M.APPROACHES)].copy()
    new = M.calculate_all(ssdr)
    if set(ref.columns) != set(new.columns):
        raise AssertionError(f"CSV schema differs: {set(ref.columns) ^ set(new.columns)}")
    left = ref.set_index(KEY, verify_integrity=True).sort_index()
    right = new.set_index(KEY, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(left.index, right.index, check_names=True)
    right = right[left.columns]

    worst = 0.
    for col in left.columns:
        if pd.api.types.is_numeric_dtype(left[col]):
            a, b = left[col].to_numpy(float), right[col].to_numpy(float)
            np.testing.assert_allclose(a, b, rtol=RTOL, atol=ATOL,
                                       equal_nan=True, err_msg=col)
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.any():
                worst = max(worst, np.max(np.abs(a[ok] - b[ok]) /
                                         np.maximum(1., np.abs(a[ok]))))
        else:
            pd.testing.assert_series_equal(left[col], right[col], check_dtype=False)

    # GSA path must reproduce the deterministic static and dynamic references.
    X = np.array([M.nominal_inputs(p, ssdr) for p in M.POLYMERS])
    values = M.evaluate(X)
    for i, pol in enumerate(M.POLYMERS):
        for j, (h, T) in enumerate(M.HORIZONS.items()):
            for k, approach in enumerate(("new_dynamic_revised", "new_static")):
                macro = M.REF_MACRO if k == 0 else None
                r = M.run_model(pol, ssdr, approach, h, T, M.REF_MICRO, macro)
                np.testing.assert_allclose(
                    values[i, 2*j:2*j+2, k],
                    [r["CFmid_total_point"], r["CFend_total_point"]],
                    rtol=RTOL, atol=ATOL)
    mass_err = (new.mass_closure_point - 1).abs().max()
    budget_err = (new.loc[new.horizon.eq("short"), "budget_closure_point"] - 100).abs().max()
    print(f"PASS: {len(new)} published deterministic rows, {len(new.columns)} columns")
    print(f"  Maximum normalized CSV difference: {worst:.3e}")
    print(f"  Maximum mass closure error:        {mass_err:.3e}")
    print(f"  Maximum time-budget error (yr):    {budget_err:.3e}")
    print("PASS: GSA evaluation agrees with all nominal deterministic references")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--literature", type=Path)
    args = parser.parse_args()
    numerical_tests()
    ssdr = None
    if args.literature:
        lit = M.load_literature(args.literature)
        check_literature_snapshot(lit)
        ssdr = M.literature_parameters(lit)
    if args.reference:
        ref = pd.read_csv(args.reference, float_precision="round_trip")
        if ssdr is None:
            print("NOTE: nominal SSDRs inferred from reference rates; literature not validated.")
            ssdr = infer_reference_ssdr(ref)
        compare_csv(ref, ssdr)
    elif ssdr is None:
        print("NOTE: no publication dataset or reference CSV supplied; numerical tests only.")


if __name__ == "__main__":
    main()
