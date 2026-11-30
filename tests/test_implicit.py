"""A retained implicit result is useful without pretending it is a unique predictor."""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic import load_relation
from ml_platform_symbolic.implicit import ImplicitRelation
from ml_platform_symbolic.model import _frozen_units


def test_ambiguous_relation_roundtrip_uses_observed_target_only_for_residual(tmp_path):
    variables = [{"id": "x0", "column": "x", "unit": "1", "domain": [0, 4]}]
    residual = {
        "schema_version": 3,
        "parameters": {},
        "ast": {
            "op": "sub",
            "args": [
                {"op": "pow_int", "args": [{"var": "target"}, {"const": 2}]},
                {"var": "x0"},
            ],
        },
    }
    member = {
        "id": "manual/42/1",
        "kind": "implicit",
        "residual": residual,
        "predictor": None,
        "prediction_unavailable_reason": "Both target branches permitted",
    }
    path = ImplicitRelation.bind(member, {
        "variables": variables, "target": {"column": "y", "unit": "1"},
        "feature_ranges": [[0, 4]],
    }, {"profile": "no_retrieval"}).save(tmp_path / "relation.json")
    relation = load_relation(path, "manual/42/1")
    assert relation.metadata["profile"] == "no_retrieval"
    frame = pd.DataFrame({"y": [-1.0, 2.0], "unrelated": [8, 9], "x": [1.0, 4.0]})
    np.testing.assert_array_equal(relation.residual(frame), [0, 0])
    np.testing.assert_array_equal(relation.residual(frame, [0.0, 0.0]), [-1, -4])
    with pytest.raises(ValueError, match="Both target branches"):
        relation.predict(frame.drop(columns="y"))
    frame.loc[0, "x"] = -1
    with pytest.raises(ValueError, match="declared domain"):
        relation.residual(frame)


def test_loaded_residual_and_common_evidence_share_values_and_full_input_mask(tmp_path):
    from ml_platform_symbolic import create_study
    from ml_platform_symbolic.equation_evaluation import load_study
    from ml_platform_symbolic.expressions import parse_expression

    variables = [{"id": "x0", "column": "x", "unit": "1", "domain": [0., 2.]}]
    target = {"column": "y", "unit": "1", "domain": [-1., 1.]}
    equation = parse_expression("target-x0", [*variables, {"id": "target", **target}], trainable=False)
    relation = ImplicitRelation.bind({"id": "relation", "kind": "implicit", "residual": equation},
        {"variables": variables, "target": target,
         "execution_domain": {"kind": "box", "columns": ["x"], "bounds": [[.25, 1.25]]}})
    path = relation.save(tmp_path / "relation.json")
    loaded = load_relation(path)
    frame = pd.DataFrame({"sample_id": list("abcde"), "x": [.5, 1., 3., .1, .5], "y": [.25, -.5, 0., .1, 2.]})
    frame.to_csv(tmp_path / "data.csv", index=False)
    frame[["sample_id"]].assign(partition=["train"] * 3 + ["selection"] * 2).to_csv(tmp_path / "split.csv", index=False)
    problem = {"data": {"local_path": str(tmp_path / "data.csv"), "feature_columns": ["x"], "target_column": "y",
                        "units": {"x": "1", "y": "1"}},
               "split": {"file": str(tmp_path / "split.csv")}, "evaluation": {"mode": "exploratory"},
               "search": {"engines": ["mean"]}}
    study = create_study({"problem": problem, "sources": [{"relation": str(path), "candidate_id": "relation"}]},
                         run_dir=tmp_path / "study")
    _, _, [row], arrays = load_study(study)
    receiver = loaded.residual_rows(frame)
    np.testing.assert_array_equal(receiver.valid, [True, True, False, False, False])
    for partition, part in (("train", receiver.iloc[:3]), ("selection", receiver.iloc[3:])):
        valid = arrays[f"c0_{partition}_native_residual_valid"]
        np.testing.assert_array_equal(valid, part.valid)
        np.testing.assert_array_equal(arrays[f"c0_{partition}_native_residual"][valid], part.residual[part.valid])
        evidence = row["residual_evidence"][partition]
        assert (evidence["n_rows"], evidence["n_finite"], evidence["residual_rms"]) == (len(part), valid.sum(), None)
    np.testing.assert_array_equal(receiver.residual[:2], [-.25, -1.5])
    missing = loaded.residual_rows(pd.DataFrame({"x": [np.nan], "y": [0.]}))
    assert not missing.valid[0] and missing.invalid_reason[0]
    with pytest.raises(ValueError, match="domain"):
        loaded.residual(pd.DataFrame({"x": [1.], "y": [2.]}))
    with pytest.raises(ValueError, match="domain"):
        loaded.residual(pd.DataFrame({"x": [.1], "y": [.1]}))



def test_current_frozen_relation_reader_preserves_state_and_rejects_infeasible_coefficients(tmp_path):

    from ml_platform_symbolic.execution_views import bind_view
    from ml_platform_symbolic.expressions import parse_expression
    from ml_platform_symbolic.hypothesis_storage import write_hypotheses
    from ml_platform_symbolic.implicit import read_relation_evidence
    from ml_platform_symbolic.model import EQUATION_CHECK_POLICY

    variables = [{"id": "x", "column": "x", "unit": "1", "domain": [0., 2.]}]
    target = {"column": "y", "unit": "1"}
    residual = parse_expression("target-a*x", [*variables, {"id": "target", **target}], trainable=False,
        parameters={"a": {"value": 2., "trainable": True, "bounds": [0., 3.], "unit": "1"}})
    schema = _frozen_units({"variables": variables, "target": target,
                           "equation_check_policy": EQUATION_CHECK_POLICY}, residual)
    record = bind_view({"id": "law", "kind": "implicit", "residual": residual, "predictor": None,
        "variables": variables, "target": target, "applicable_schema": schema,
        "prediction_unavailable_reason": "No declared X-only branch"})
    record["origin"] = {"source": "Explicit supplied residual"}
    record["source_constraints"] = {"max_nodes": 30, "require_units": False}
    original = deepcopy(record)
    path = write_hypotheses(tmp_path / "relation.json", [record])
    loaded, frozen_schema, _ = read_relation_evidence(path, "law")
    assert loaded == original and record == original and frozen_schema == schema
    relation = load_relation(path, "law")
    restored = load_relation(relation.save(tmp_path / "resaved-relation.json"))
    for field in ("residual", "subject", "origin", "source_constraints", "applicable_schema"):
        assert restored.record[field] == original[field]
    np.testing.assert_array_equal(relation.residual(pd.DataFrame({"x": [.5, 1.], "y": [1., 2.]})), [0., 0.])
    with pytest.raises(ValueError, match="No declared X-only branch"):
        relation.predict(pd.DataFrame({"x": [1.]}))
    invalid = deepcopy(record)
    invalid["residual"]["parameters"]["a"]["value"] = 4.
    invalid = bind_view(invalid, invalid["execution_view"])
    path = write_hypotheses(tmp_path / "infeasible.json", [invalid])
    with pytest.raises(ValueError, match="bounds"):
        read_relation_evidence(path, "law")


@pytest.mark.parametrize("unit", ["m", "cm"])
@pytest.mark.parametrize("factor", [1, 2])
def test_residual_quantity_uses_original_equation_unit_and_preserves_raw_scale(tmp_path, unit, factor):

    from ml_platform_symbolic.data import value_digest
    from ml_platform_symbolic.expressions import parse_expression
    from ml_platform_symbolic.units import unit_spec

    variables = [{"id": "x0", "column": "x", "unit": unit}]
    target = {"column": "y", "unit": unit}
    equation = parse_expression(f"{factor}*(target**2-x0**2)", [*variables, {"id": "target", **target}], trainable=False)
    original = deepcopy(equation)
    schema = _frozen_units({"variables": variables, "target": target}, equation)
    original_schema = deepcopy(schema)
    path = ImplicitRelation.bind({"id": "law", "kind": "implicit", 'residual': equation, 'predictor': None}, schema, {}).save(tmp_path / "relation.json")
    relation = load_relation(path)
    quantity = relation.residual_quantity
    # The relation's raw numerical values are in length squared, independently
    # of the observed target's length unit and of an arbitrary factor in R.
    np.testing.assert_array_equal(relation.residual(pd.DataFrame({"x": [2., 3.], "y": [3., 5.]})),
                                  factor * np.array([5., 16.]))
    assert relation.equation == original and schema == original_schema
    assert quantity["equation_sha256"] == value_digest(original)
    assert quantity["unit_status"] == "known"
    assert quantity["unit_definition"]["dimensions"] == {"length": "2"}
    assert quantity["unit_definition"]["scale"] == pytest.approx(unit_spec(unit).scale**2)
    assert quantity["unit_definition"]["offset"] == 0.
    assert "without normalization" in quantity["scale_meaning"]
    if unit == "m":
        assert unit_spec(quantity["unit"]) == unit_spec("m^2") and quantity["unit_reason"] is None
    else:
        assert quantity["unit"] is None and quantity["unit_reason"]
    assert relation.schema["target"]["unit"] == unit


def test_residual_quantity_preserves_known_difference_role_and_unknown_unit_reason(tmp_path):
    from ml_platform_symbolic.expressions import parse_expression

    for known in (True, False):
        variables = [{"id": "x0", "column": "x", "unit": "K" if known else None,
                      "coordinate_role": "value" if known else None}]
        target = {"column": "y", "unit": "K", "coordinate_role": "value"}
        equation = parse_expression("target-x0", [*variables, {"id": "target", **target}], trainable=False)
        path = ImplicitRelation.bind({"id": "law", "kind": "implicit", 'residual': equation, 'predictor': None}, {"variables": variables, "target": target}, {}).save(tmp_path / f"relation-{known}.json")
        relation = load_relation(path)
        quantity = relation.residual_quantity
        np.testing.assert_array_equal(relation.residual(pd.DataFrame({"x": [290.], "y": [300.]})), [10.])
        if known:
            assert quantity["unit"] == "K" and quantity["coordinate_role"] == "difference"
            assert quantity["unit_definition"]["role"] == "difference"
        else:
            assert quantity["unit"] is None and quantity["unit_status"] == "unknown" and quantity["unit_reason"]
            assert quantity["coordinate_role"] is None and quantity["unit_definition"] is None
