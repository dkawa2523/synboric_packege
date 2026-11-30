"""Read formulas, conditional planes and distinguish observed agreement from equality.

python scripts/run_linux.py --profile core -- python examples/formula.py --run-dir results/formula-example
"""

import argparse
from pathlib import Path

import pandas as pd
from ml_platform_symbolic import (
    analyze_formula,
    bind_formula,
    compare_equations,
    create_study,
    evaluate_equations,
    export_outputs,
    export_result,
    load_prediction,
    predict_csv,
)
from ml_platform_symbolic.data import read_json, write_json


def observed_comparison(root):
    """Same fixed observations do not establish equality between the observations."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    values = [-1., 0., 1.] * 4
    frame = pd.DataFrame({"sample_id": [f"r{i}" for i in range(12)], "group": [f"g{i}" for i in range(12)],
                          "x": values, "y": values})
    frame.to_csv(root / "observations.csv", index=False)
    frame[["sample_id"]].assign(partition=["train"]*6 + ["selection"]*3 + ["final"]*3).to_csv(root / "split.csv", index=False)
    config = {"data": {"local_path": str((root / "observations.csv").resolve()), "feature_columns": ["x"],
                       "target_column": "y", "units": {"x": "1", "y": "1"}, "domain": {"x": [-1, 1]}},
              "split": {"file": str((root / "split.csv").resolve()), "group_column": "group"},
              "search": {"engines": []}, "requirements": {"max_nodes": 30}}
    study = create_study({"problem": config,
        "question": "Do x and x^3 agreeing on x=-1,0,1 establish equality on [-1,1]?",
        "data_kind": "Deterministic synthetic observations at x=-1,0,1; constructed to demonstrate observed agreement, not independent validation",
        "final_history": "known_exposed", "sources": [
        {"manual": {"id": "cubic", "expression": "x*x*x"}},
        {"manual": {"id": "line", "expression": "x"}}]}, run_dir=root / "study")
    analysis = evaluate_equations(study, {"kind": "interpretation", "ids": ["line@manual"],
        "math": {"compare": [{"subject": "cubic@manual", "coefficients": "fixed"}]}}, run_dir=root / "mathematics")
    comparison = compare_equations(study, pair_ids=["line@manual", "cubic@manual"], evaluations=[analysis],
                                   run_dir=root / "comparison")
    export_outputs(comparison, output_dir=root / "output")
    write_json(root / "reading.json", {"observations": "Constructed observations at x=-1,0,1; known exposed",
        "final_accessed": False, "meaning": "x and x^3 agree at all supplied observations. They differ at x=1/2 by 3/8. This establishes neither unknown-point accuracy nor a physical mechanism.",
        "report": "output/report.html"})
    return {"study": study, "analysis": analysis, "comparison": comparison, "output": root / "output"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    root = args.run_dir
    root.mkdir(parents=True, exist_ok=False)
    schema = {"variables": [{"id": "x0", "column": "x", "unit": "1", "domain": [-2, 3]}],
              "target": {"column": "y", "unit": "1"}}
    # The analysis freezes both declarations; receiving the result must not
    # require this sender-local comparison file to remain available.
    comparison_schema = {**schema, "variables": [{**schema["variables"][0], "domain": [-2, "2.00000000000000001"]}]}
    comparison_formula = write_json(root / "comparison-line.json", {
        "id": "comparison_line", "schema": comparison_schema, "expression": "x+1", "parameters": {}})
    result = analyze_formula({"id": "removable_singularity", "schema": schema,
        "expression": "(x*x-1)/(x-1)", "parameters": {},
        "options": {"forms": ["cancel", "factor", "cse"],
                    "paths": [{"id": "vary_x", "at": {"x": 0}, "direction": {"x": 1},
                               "steps": [-2, -1, 0, .5, 1, 1.5, 2], "path_unit": "1", "derivative_step": .001}],
                    "reference": {"x": 0}, "stability": {"precision": 80},
                    "compare": [{"source": str(comparison_formula), "coefficients": "fixed", "domain": {"x": [-2, 2]}}],
                    "boundaries": [{"kind": "limit", "variable": "x0", "point": 1, "side": "+"}]}},
        run_dir=root / "formula")
    package = export_result(result, subjects={"original": "removable_singularity", "comparison": "comparison_line"},
                            run_dir=root / "outputs")
    new_input = root / "new-input.csv"
    pd.DataFrame({"sample_id": ["left", "hole", "right", "edge", "above"],
                  "x": ["0", "1", "2", "2.00000000000000001", "2.00000000000000002"]}).to_csv(new_input, index=False)
    for subject in ("original", "comparison"):
        predict_csv(package, new_input, subject=subject, units={"x": "1"},
                    run_dir=root / ("new-input-" + subject))
    symbolic = analyze_formula({"id": "unvalued_line", "schema": schema,
        "expression": "a*x+b", "parameters": {
            "a": {"role": "free", "unit": "1", "bounds": [0, 5]},
            "b": {"role": "fixed", "unit": "1", "bounds": [None, None]}},
        "options": {"forms": ["factor"]}}, run_dir=root / "symbolic")
    binding = bind_formula(symbolic / "formula.json", {"a": 2., "b": 1.}, run_dir=root / "bound")
    predictor = load_prediction(binding / "prediction.json")

    # A physical quantity is defined without inventing observations or noise.
    # The same definition is unbound here and becomes a numerical value after
    # explicit binding. Family properties retain the declared a,b bounds.
    quantities = {"initial_slope": {"definition": {"derivative_at": {
                      "column": "x", "point": {"x": 0.}, "side": "right"}}, "unit": "1",
                      "label": "Right derivative of the original response at zero"},
                  "saturation": {"definition": {"limit_at": {
                      "column": "x", "point": {"x": "inf"}, "side": "left"}}, "unit": "1",
                      "label": "Finite high-input limit under the declared applicability"},
                  "half_saturation": {"definition": {"expression": "b"}, "unit": "1"}}
    saturation = analyze_formula({"id": "saturation", "schema": {
        "variables": [{"id": "x", "column": "x", "unit": "1", "domain": [0, None]}],
        "target": {"column": "y", "unit": "1"}}, "expression": "a*x/(b+x)",
        "parameters": {"a": {"role": "free", "unit": "1", "bounds": [1, 3]},
                       "b": {"role": "free", "unit": "1", "bounds": [1, 2]}},
        "options": {"quantities": quantities, "properties": [
            {"id": "nonnegative", "kind": "sign", "relation": "nonnegative", "coefficients": "family", "domain": {"x": [0, 10]}},
            {"id": "increasing", "kind": "monotonicity", "variable": "x", "direction": "increasing", "coefficients": "family", "domain": {"x": [0, 10]}}]}},
        run_dir=root / "saturation")
    export_outputs(saturation, output_dir=root / "saturation-symbolic-output")
    saturation_bound = bind_formula(saturation, {"a": 2., "b": 1.}, run_dir=root / "saturation-bound")
    quantities_bound = analyze_formula({"source": str(saturation_bound), "options": {"quantities": quantities}},
                                      run_dir=root / "saturation-quantities")
    export_outputs(quantities_bound, output_dir=root / "saturation-bound-output")

    # This quantity is fixed by the declared coefficient sphere, without data.
    # The coefficients remain unbound; their observed identification is not
    # implied by the exact constant response slope.
    constrained = analyze_formula({"id": "declared_coefficient_circle", "schema": {
        "variables": [{"id": "x", "column": "x", "unit": "1", "domain": [0, 2]}],
        "target": {"column": "y", "unit": "1"}}, "expression": "(a*a+b*b)*x",
        "parameters": {name: {"role": "free", "unit": "1", "bounds": [-1, 1],
                              "normalization_group": "declared_circle", "normalization_norm": 1.}
                       for name in ("a", "b")},
        "options": {"quantities": {"slope": {"unit": "1", "definition": {"derivative_at": {
            "column": "x", "point": {"x": 0.}, "side": "right"}}}}}}, run_dir=root / "constraint-fixed")
    export_outputs(constrained, output_dir=root / "constraint-fixed-output")

    # A finite cross-difference isolates the bilinear part on this declared
    # plane. The two x paths have partial slopes 2 and 6 at z=0 and z=1.
    plane_schema = {"variables": [{"id": name, "column": name, "unit": "1", "domain": [-1, 1]}
                                   for name in ("x", "z")], "target": {"column": "y", "unit": "1"}}
    plane = analyze_formula({"id": "bilinear", "schema": plane_schema, "expression": "2*x+3*z+c*x*z",
        "parameters": {"c": {"role": "free", "value": 4., "unit": "1", "bounds": [0, 5]}},
        "options": {"reference": {"x": 0., "z": 0.},
            "surfaces": [{"id": "xz_plane", "axes": [
                {"column": name, "values": [-1, -.5, 0, .5, 1], "unit": "1"} for name in ("x", "z")],
                "at": {"x": 0., "z": 0.}, "reference": {"x": 0., "z": 0.}}],
            "paths": [{"id": f"x_at_z{z}", "at": {"x": 0., "z": z}, "direction": {"x": 1., "z": 0.},
                       "steps": [-.8, -.4, 0, .4, .8], "path_unit": "1", "derivative_step": .001,
                       "local_exponent": {"input_origin": 0., "output_origin": 3. * z}}
                      for z in (0, 1)],
            "stability": {"parameter_states": [{"id": "c_plus_half", "values": {"c": 4.5}}]}}},
        run_dir=root / "plane")
    plane_package = export_result(plane, subjects={"bilinear": "bilinear"}, run_dir=root / "plane-output")
    plane_input = root / "new-plane-input.csv"
    pd.DataFrame({"sample_id": ["p0", "p1", "p2"], "x": [-1., 0., 1.], "z": [0., 0., 1.]}).to_csv(plane_input, index=False)
    predict_csv(plane_package, plane_input, subject="bilinear", units={"x": "1", "z": "1"},
                run_dir=root / "new-input-plane")

    # At x=1 the stored binary64 expression returns zero, while the same binary
    # constants/inputs evaluated at 80 digits give one. Neither reference nor
    # the algebraic cancel view replaces the original Prediction or its masks.
    roundoff = analyze_formula({"id": "roundoff", "schema": {
        "variables": [{"id": "x", "column": "x", "unit": "1", "domain": [0, 8]}],
        "target": {"column": "y", "unit": "1"}}, "expression": "(1e16+x)-1e16", "parameters": {},
        "options": {"forms": ["cancel"], "paths": [{"id": "small_increments", "at": {"x": 0.},
                    "direction": {"x": 1.}, "steps": [1, 2, 4], "path_unit": "1"}],
                    "stability": {"precision": 80, "input_steps": {"x": {"value": 1., "unit": "1"}}}}},
        run_dir=root / "roundoff")
    export_outputs(roundoff, output_dir=root / "roundoff-output")
    evidence = read_json(roundoff / "result.json")
    observed_comparison(root / "observed-comparison")
    write_json(root / "example.json", {
        "observations": "Formula-only reports use no observations; observed-comparison uses separately labelled constructed observations",
        "reports": ["outputs/report.html", "plane-output/report.html", "roundoff-output/report.html",
                    "saturation-symbolic-output/report.html", "saturation-bound-output/report.html",
                    "constraint-fixed-output/report.html", "observed-comparison/output/report.html"],
        "quantity_reading": "Initial slope and saturation are derived from the original formula, preserving free coefficients and domain conditions. Explicit a=2,b=1 gives slope 2, saturation 2 and half-saturation location 1. No observation, fit or CI is fabricated",
        "comparison_domain_reading": "The two original declarations have different input ranges. On the explicit common D=[-2,2], the real expressions agree wherever both original guards hold. The hole at x=1 still refutes substitution over all D; neither original schema is rewritten",
        "constraint_reading": "For (a*a+b*b)*x with the explicitly declared a*a+b*b=1, the slope is exactly 1 on the nonempty coefficient family. Both coefficients remain unbound; the constant is declaration-imposed, not an observed estimate or identification claim",
        "plane_reading": "f(x,z)-f(0,z)-f(x,0)+f(0,0)=4*x*z; fixed-condition partial slopes are 2 and 6. The local exponent about the declared origins is 1 on the sampled positive increments. The two slopes and the exponent describe the stated fixed-input paths.",
        "roundoff_reading": "At x=1 binary64 gives 0; same binary inputs/coefficients at higher precision give 1. A finite-point diagnostic, not a worst-case bound",
        "saved_stability": evidence["stability"],
        "reusable_results": {"comparison": "outputs", "plane": "plane-output"},
        "new_input_results": ["new-input-original", "new-input-comparison", "new-input-plane"],
        "reuse_reading": "The named original and comparison formulas retain their own domains and original guards; the original remains invalid at x=1. New CSV execution is finite arithmetic, not a new equivalence proof or observation audit. Each new-input directory contains README, inputs, predictions and prediction_info.",
    })
    print({"report": str(root / "outputs/report.html"),
           "plane_report": str(root / "plane-output/report.html"),
           "roundoff_report": str(root / "roundoff-output/report.html"),
           "bound_prediction": predictor.predict(pd.DataFrame({"x": [0., 2.]})).tolist()})


if __name__ == "__main__":
    main()
