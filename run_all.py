# -*- coding: utf-8 -*-
"""Reproduce the deterministic results and all manuscript figures."""

import sys
import hashlib
from importlib.metadata import version

import numpy as np
import matplotlib.pyplot as plt

import model
import figure_1
import figures_2_3
import scenarios
import gsa


KEY = ["polymer", "horizon"]


def check_references(deterministic, scenario_results, uncertainty):
    """Check that the GSA and scenarios use the same nominal CFs."""
    micro = deterministic[
        (deterministic.micro_shape == model.REF_MICRO[0])
        & np.isclose(deterministic.micro_size_mm, model.REF_MICRO[1])
    ]
    dynamic = micro[
        (micro.approach == "new_dynamic_revised")
        & (micro.macro_shape == model.REF_MACRO[0])
        & np.isclose(micro.macro_size_mm, model.REF_MACRO[1])
    ].set_index(KEY, verify_integrity=True).sort_index()

    static = micro[micro.approach == "new_static"].set_index(
        KEY, verify_integrity=True
    ).sort_index()
    baseline = scenario_results[scenario_results.scenario == "baseline"].set_index(
        KEY, verify_integrity=True
    ).sort_index()

    for indicator, col in (
        ("midpoint", "CFmid_total_point"),
        ("endpoint", "CFend_total_point")
    ):
        u = uncertainty[uncertainty.indicator == indicator].set_index(
            KEY, verify_integrity=True
        ).sort_index()
        for other, actual, ref in (
            (baseline, col, dynamic),
            (u, "CF_reference", dynamic),
            (u, "static_reference", static),
        ):
            if not other.index.equals(ref.index):
                raise ValueError(f"Incomplete reference comparison: {actual}")
            np.testing.assert_allclose(other[actual], ref[col], rtol=1e-8, atol=1e-10)

    print("PASS: all GSA and scenario reference CFs match model.py")


def input_hashes():
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (model.FILE_LITERATURE, model.PARAMETERS_FILE)
    }


def main():
    hashes = input_hashes()
    deterministic = model.main()
    with plt.rc_context():
        figure_1.main(show=False)
    with plt.rc_context():
        figures_2_3.main(show=False)
    with plt.rc_context():
        scenario_results = scenarios.main(run=True, show=False)
    with plt.rc_context():
        _, uncertainty = gsa.main(run=True, show=False)

    check_references(deterministic, scenario_results, uncertainty)
    if hashes != input_hashes():
        raise RuntimeError("Input data changed during execution. Rerun all analyses.")

    info = [
        f"Python {sys.version.split()[0]}",
        *[f"{p} {version(p)}" for p in ("numpy", "pandas", "scipy", "matplotlib")],
        "",
        "Input SHA-256:",
        *[f"{name}: {digest}" for name, digest in hashes.items()],
    ]
    (model.HERE / "results" / "run_info.txt").write_text(
        "\n".join(info) + "\n", encoding="utf-8"
    )
    print("\nAll calculations and figures completed.")


if __name__ == "__main__":
    main()
