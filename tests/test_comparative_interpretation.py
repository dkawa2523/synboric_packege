import numpy as np
import pandas as pd
import pytest

from ml_platform_symbolic import create_study, evaluate_equations
from ml_platform_symbolic.equation_evaluation.api import read_evaluation_result
from ml_platform_symbolic.equation_evaluation.comparative import _tree_edit


def _study(tmp_path, expressions, inputs):
    sample_count = len(next(iter(inputs.values())))
    frame = pd.DataFrame({"sample_id": [f"r{i}" for i in range(sample_count)], **inputs, "y": np.ones(sample_count)})
    data, split = tmp_path / "observations.csv", tmp_path / "split.csv"
    frame.to_csv(data, index=False)
    frame[["sample_id"]].assign(partition=["train", "selection", "final"] * (sample_count // 3)).to_csv(split, index=False)
    problem = {"data": {"local_path": str(data), "feature_columns": list(inputs), "target_column": "y",
                        "units": dict.fromkeys((*inputs, "y"), "1")},
               "split": {"file": str(split)}, "search": {"engines": []},
               "requirements": {"allowed_operators": ["add", "sub", "mul", "div", "sqrt"]}}
    study = create_study({"problem": problem, "sources": [{"manual": {"id": name, "expression": expression}}
                           for name, expression in expressions.items()]}, run_dir=tmp_path / "study")
    return study, [name + "@manual" for name in expressions]


def _unit_scale(value):
    return {"unit": "1", "value": value}


def test_ordered_forest_edit_promotes_children_and_bounds_actual_pair_work():
    leaf = ([None, "x"], [0, 1], [1])
    negation = ([None, "x", "neg"], [0, 1, 1], [2])
    xy = ([None, "x", "y", "sub"], [0, 1, 2, 1], [2, 3])
    yx = ([None, "y", "x", "sub"], [0, 1, 2, 1], [2, 3])
    assert _tree_edit(negation, leaf) == (1, 2)
    assert _tree_edit(xy, yx) == (2, 16)
    long_chain = ([None, "x"] + ["neg"] * 1500, [0] + [1] * 1501, [1501])
    distinct_chain = ([None, "y", *long_chain[0][2:]], *long_chain[1:])
    assert _tree_edit(long_chain, leaf) == (1500, 1501)
    assert _tree_edit(long_chain, long_chain) == (0, 0)
    assert _tree_edit(long_chain, distinct_chain) == (None, 1501**2)


def test_pdf_equations_keep_structure_and_same_grid_distances_separate(tmp_path):
    study, ids = _study(tmp_path, {"A": "2*x/(1+x)", "B": "sqrt(x)", "C": ".5+.5*x", "D": "2-2/(1+x)"},
                        {"x": np.linspace(.8, 1.2, 24)})
    limits = {"interpolation": (.8, 1.2), "extrapolation": (2, 5)}
    paths = [{"id": name, "at": {"x": 0}, "direction": {"x": 1}, "steps": np.linspace(low, high, 101).tolist(),
              "path_unit": "1", "analytic_orders": [1, 2]} for name, (low, high) in limits.items()]
    options = {"kind": "interpretation", "ids": ids, "paths": paths,
               "distance": {"structure": True, "output_scale": _unit_scale(1), "input_scales": {"x": _unit_scale(1)},
                            "domains": [{"kind": "path", "id": name, "derivatives": [["x"], ["x", "x"]]} for name in limits]}}
    run = evaluate_equations(study, options, run_dir=tmp_path / "analysis")
    evidence = read_evaluation_result(run)
    rows = evidence["distance"]["rows"]
    assert all(s["n_total"] == s["n_used"] == 101 for s in evidence["distance"]["supports"]), [
        (s["domain_id"], s["valid_counts"], s["subject_reasons"]) for s in evidence["distance"]["supports"]]

    def row(metric, domain, left, right, columns=()):
        return next(r for r in rows if (r["metric"], r["domain_id"], r["left"], r["right"], tuple(r["derivative_columns"]))
                    == (metric, domain, left + "@manual", right + "@manual", columns))

    assert row("semantic", "interpolation", "A", "B")["value"] == pytest.approx(.002, abs=.001)
    assert row("semantic", "interpolation", "A", "C")["value"] == pytest.approx(.005, abs=.001)
    assert row("semantic", "extrapolation", "A", "B")["value"] == pytest.approx(.349, abs=.001)
    assert row("semantic", "extrapolation", "A", "C")["value"] == pytest.approx(.792, abs=.001)
    assert row("semantic", "extrapolation", "B", "C")["value"] == pytest.approx(.442, abs=.001)
    assert row("semantic", "extrapolation", "A", "D")["value"] == pytest.approx(0, abs=1e-15)
    assert row("structure", None, "A", "D")["value"] > 0
    x = np.asarray(paths[0]["steps"])
    assert row("derivative", "interpolation", "A", "C", ("x", "x"))["value"] == pytest.approx(np.sqrt(np.mean(16 / (1 + x)**6)))
    for owner in evidence["results"]:
        path = owner["paths"][0]
        assert path["prediction"][50] == pytest.approx(1)
        assert path["analytic_derivatives"][0]["values"][50] == pytest.approx(.5)
    assert not list(tmp_path.rglob("final_access.json"))


def test_study_fingerprint_disagreement_and_sobol_keep_same_frozen_subjects(tmp_path):
    study, ids = _study(tmp_path, {"product": "x*z", "double": "2*x*z", "pole": "z+0.25/(x-1)"},
                        {"x": np.linspace(.2, .9, 21), "z": np.tile([.3, .6, .9], 7)})
    grid = {"id": "grid", "at": {"x": 0, "z": 0}, "axes": [
        {"column": "x", "unit": "1", "values": [.5, 1, 1.5]},
        {"column": "z", "unit": "1", "values": [1, 2]}], "derivatives": [["x"], ["x", "z"]]}
    domain = {"kind": "surface", "id": "grid", "derivatives": grid["derivatives"]}
    sobol = {"independent_uniform": {column: {"unit": "1", "bounds": [0, .9]} for column in ("x", "z")},
             "base_size": 2048, "seed": 71}
    options = {"kind": "interpretation", "ids": ids, "surfaces": [grid], "sobol": sobol,
               "sensitivity_fingerprint": {"domains": [domain], "output_scale": _unit_scale(4),
                                           "input_scales": {"x": _unit_scale(2), "z": _unit_scale(3)}},
               "disagreement": {"surfaces": ["grid"], "weights": dict(zip(ids, [.25, .75, 0], strict=True))}}
    run = evaluate_equations(study, options, run_dir=tmp_path / "analysis")
    evidence = read_evaluation_result(run)
    fingerprint = evidence["sensitivity_fingerprint"]
    assert all(s["used_point_indices"] == [0, 2, 3, 5] for s in fingerprint["supports"])
    assert fingerprint["supports"][0]["valid_counts"] == dict(zip(ids, [6, 6, 4], strict=True))
    values = {(r["subject_id"], r["metric"]): r["value"] for r in fingerprint["rows"]}
    assert values[(ids[0], "sensitivity")] == pytest.approx(np.sqrt(2.5) / 2)
    assert values[(ids[0], "interaction")] == pytest.approx(1.5)
    assert values[(ids[1], "interaction")] == pytest.approx(3)
    assert values[(ids[2], "interaction")] == pytest.approx(0)
    [disagreement] = evidence["disagreement"]["grids"]
    assert disagreement["n_total"] == disagreement["n_used"] == 6
    first = disagreement["rows"][0]
    assert first["mean"] == pytest.approx(.875)
    assert first["spread"] == pytest.approx(np.sqrt(.25 * .75) * .5)
    hole = disagreement["rows"][1]
    assert hole["point"] == {"x": 1, "z": 1}
    assert hole["valid"] and hole["valid_subject_ids"] == ids[:2]
    assert hole["spread"] == pytest.approx(np.sqrt(.25 * .75))
    product = next(owner["sobol"] for owner in evidence["results"] if owner["id"] == ids[0])
    assert product["request"] == sobol
    for row in product["rows"]:
        assert row["first_order"] == pytest.approx(3 / 7, abs=.005)
        assert row["total_order"] == pytest.approx(4 / 7, abs=.005)

    positive_weights = {"kind": "interpretation", "ids": ids, "surfaces": [grid], "disagreement": {"surfaces": ["grid"]}}
    result = read_evaluation_result(evaluate_equations(study, positive_weights, run_dir=tmp_path / "equal"))
    [equal] = result["disagreement"]["grids"]
    hole = equal["rows"][1]
    assert equal["n_total"] == 6 and equal["n_used"] == 4
    assert not hole["valid"] and hole["spread"] is None and hole["valid_subject_ids"] == ids[:2]

    bad = {**options, "sensitivity_fingerprint": {**options["sensitivity_fingerprint"], "output_scale": _unit_scale(0)}}
    with pytest.raises(ValueError, match="positive output"):
        evaluate_equations(study, bad, run_dir=tmp_path / "bad")
    bad = {**options, "disagreement": {"surfaces": ["grid"], "weights": dict.fromkeys(ids, .5)}}
    with pytest.raises(ValueError, match="sum to one"):
        evaluate_equations(study, bad, run_dir=tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
