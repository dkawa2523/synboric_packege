"""Two formula-only examples for local scaling and signed sensitivity.

Run with ``python scripts/run_linux.py --profile core -- python
examples/evaluation_formula_details.py --run-dir results/formula-figures``.
The two calculations use explicitly declared inputs and coefficients.
"""

import argparse
from pathlib import Path

import numpy as np

from ml_platform_symbolic import analyze_formula, export_outputs
from ml_platform_symbolic.formula import read_formula_analysis


def formula_figures(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    scaled_pressure = np.geomspace(.01, 100, 49).tolist()
    saturation = analyze_formula({
        "id": "saturation_rate", "expression": "Rmax*bP/(1+bP)",
        "parameters": {"Rmax": {"role": "fixed", "unit": "nm/s", "value": 2}},
        "schema": {"variables": [{"id": "scaled_pressure", "column": "bP", "unit": "1", "domain": [0, 200]}],
                   "target": {"column": "R", "unit": "nm/s"}},
        "options": {"paths": [{"id": "dimensionless_pressure", "at": {"bP": 0}, "direction": {"bP": 1},
                               "steps": scaled_pressure, "path_unit": "1", "horizontal_scale": "log",
                               "analytic_orders": [1, 2], "local_exponent": {"input_origin": 0, "output_origin": 0},
                               "scope": "Declare bP as dimensionless pressure with fixed b > 0. Rmax is a/b for R(P) = aP/(1+bP)."}]}},
        run_dir=root / "saturation")
    [path] = read_formula_analysis(saturation)[1]["paths"]
    u = np.asarray(scaled_pressure)
    first, second = path["analytic_derivatives"]
    np.testing.assert_allclose(first["values"], 2 / (1 + u)**2)
    np.testing.assert_allclose(second["values"], -4 / (1 + u)**3)
    np.testing.assert_allclose(path["local_exponent"]["values"], 1 / (1 + u))
    exponential_output = export_outputs(saturation, output_dir=root / "saturation-output")

    grid_points = np.linspace(0, 1, 25).tolist()
    sensitivity = analyze_formula({
        "id": "signed_sensitivity", "expression": "2+P*P/2-P*T", "parameters": {},
        "schema": {"variables": [{"id": name, "column": name, "unit": "1"} for name in ("P", "T")],
                   "target": {"column": "R", "unit": "1"}},
        "options": {"surfaces": [{"id": "pressure_temperature", "at": {"P": 0, "T": 0},
                                  "axes": [{"column": name, "values": grid_points, "unit": "1"} for name in ("P", "T")],
                                  "derivatives": [["P"], ["P", "T"]],
                                  "scope": "P and T are normalized coordinates; the declared grid spans [0, 1] along each axis."}]}},
        run_dir=root / "sensitivity")
    [surface] = read_formula_analysis(sensitivity)[1]["surfaces"]
    P, T = np.asarray(surface["source_points"]).T
    local, mixed = surface["derivatives"]
    np.testing.assert_allclose(local["values"], P - T)
    np.testing.assert_allclose(mixed["values"], -1)
    sensitivity_output = export_outputs(sensitivity, output_dir=root / "sensitivity-output")
    return {"saturation": exponential_output / "report.html", "sensitivity": sensitivity_output / "report.html"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    for name, report in formula_figures(parser.parse_args().run_dir).items():
        print(f"{name} {report}")
