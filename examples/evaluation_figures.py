"""Compare observed fits and declared response, sensitivity and disagreement on one Study."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ml_platform_symbolic import compare_equations, create_study, evaluate_equations, export_outputs


def observed_figures(root):
    """Compare four frozen formulas on one constructed observation split and one declared sweep."""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(520)
    n_rows = 84
    pressure = np.concatenate([np.linspace(1, 2, 40), rng.uniform(1, 2, n_rows - 40)])
    temperature = rng.uniform(.8, 1.2, n_rows)
    rate = .70 + .62 * pressure + .14 * (temperature - 1) + .025 * rng.standard_normal(n_rows)
    frame = pd.DataFrame({"sample_id": [f"p{i:02d}" for i in range(n_rows)],
                          "P": pressure, "T": temperature, "R": rate})
    frame.to_csv(root / "observations.csv", index=False)
    frame[["sample_id"]].assign(partition=["train"] * 40 + ["selection"] * 24 + ["final"] * 20).to_csv(
        root / "split.csv", index=False)
    expressions = {
        "linear": "0.78*P+0.5",
        "saturation": "2.8*P/(1+0.85*P)",
        "power_law": "0.53*P**1.4+0.62",
        "thermal": "P**0.7*exp(-0.3/T)+0.8",
    }
    study = create_study({
        "problem": {"data": {"local_path": str(root / "observations.csv"), "feature_columns": ["P", "T"],
                              "target_column": "R", "units": {"P": "1", "T": "1", "R": "1"},
                              "domain": {"P": [0, 4], "T": [.6, 1.4]}},
                    "split": {"file": str(root / "split.csv")}, "search": {"engines": []},
                    "requirements": {"max_nodes": 50, "allowed_operators": ["add", "mul", "div", "exp", "pow"]}},
        "question": "Which frozen response shapes fit nearby observations and separate during a fixed-temperature pressure sweep?",
        "data_kind": "Constructed dimensionless pressure, temperature and response; illustration with a fixed split",
        "final_history": "known_exposed", "engineering_tolerance": {"metric": "rmse", "value": .25, "unit": "1"},
        "sources": [{"manual": {"id": name, "expression": formula}} for name, formula in expressions.items()],
    }, run_dir=root / "study")
    ids = [name + "@manual" for name in expressions]
    pattern_p, pattern_t = {"var": "P"}, {"var": "T"}
    patterns = [
        {"id": "pressure", "label": "Pressure P", "pattern": pattern_p},
        {"id": "temperature", "label": "Temperature T", "pattern": pattern_t},
        {"id": "power", "label": "Power of P", "pattern": {"op": "pow", "args": [pattern_p, {"coefficient": "n"}]}},
        {"id": "thermal", "label": "Exponential in reciprocal T", "pattern": {
            "op": "exp", "args": [{"op": "div", "args": [{"coefficient": "B"}, pattern_t]}]}},
        {"id": "saturation", "label": "Rational saturation in P", "pattern": {
            "op": "div", "args": [{"op": "mul", "args": [{"coefficient": "A"}, pattern_p]},
                                  {"op": "add", "args": [{"const": 1}, {
                                      "op": "mul", "args": [{"coefficient": "B"}, pattern_p]}]}]}},
        {"id": "offset", "label": "Additive offset", "where": "root", "pattern": {
            "op": "add", "args": [{"wildcard": "response"}, {"coefficient": "offset"}]}},
    ]
    def path(name, start, stop):
        return {"id": name, "at": {"P": 0, "T": 1}, "direction": {"P": 1, "T": 0},
                "steps": np.linspace(start, stop, 41).tolist(), "path_unit": "1", "analytic_orders": [1, 2]}

    unit_scale = {"value": 1, "unit": "1"}
    score_domains = [{"kind": "path", "id": name, "derivatives": [["P"], ["P", "P"]]}
                     for name in ("reference_pressure", "extrapolation_pressure")]
    grid = "pressure_temperature"
    request = {
        "kind": "interpretation", "ids": ids, "candidate_band": True, "structure_patterns": patterns,
        "paths": [path("full_pressure_sweep", .05, 4), path("reference_pressure", 1, 2), path("extrapolation_pressure", 2.1, 4)],
        "surfaces": [{"id": grid, "at": {"P": 0, "T": 1}, "axes": [
            {"column": "P", "values": np.linspace(.2, 4, 11).tolist(), "unit": "1"},
            {"column": "T", "values": np.linspace(.7, 1.3, 9).tolist(), "unit": "1"}],
            "derivatives": [["P"], ["T"], ["P", "T"]]}],
        "distance": {"structure": True, "domains": score_domains, "output_scale": unit_scale, "input_scales": {"P": unit_scale}},
        "sensitivity_fingerprint": {"domains": [{"kind": "surface", "id": grid, "derivatives": [["P"], ["T"], ["P", "T"]]}],
                                    "output_scale": unit_scale, "input_scales": {"P": unit_scale, "T": unit_scale}},
        "disagreement": {"surfaces": [grid]},
        "sobol": {"independent_uniform": {"P": {"bounds": [1, 2], "unit": "1"}, "T": {"bounds": [.8, 1.2], "unit": "1"}},
                  "base_size": 512, "seed": 19},
    }
    evaluation = evaluate_equations(study, request, run_dir=root / "evaluation")
    comparison = compare_equations(study, pair_ids=ids, evaluations=[evaluation], run_dir=root / "comparison")
    return export_outputs(comparison, output_dir=root / "output") / "report.html"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    print(observed_figures(parser.parse_args().run_dir))
