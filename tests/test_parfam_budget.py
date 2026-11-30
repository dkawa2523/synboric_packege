from copy import deepcopy
from itertools import product
import pytest
from ml_platform_symbolic.engines.parfam_budget import bounded_monomials, lower_degree_families


def family(degree=2):
 return dict(degree_input_polynomials=0,degree_output_polynomials=degree,
             degree_input_denominator=0,degree_output_denominator=0,
             functions=[],function_names=[],width=1,maximal_potence=2,
             degree_output_polynomials_specific=None,enforce_function=False)


def test_missing_lower_degree_keeps_original_repeats_and_fixed_topology():
 original=[family(),family()]*2;before=deepcopy(original)
 result=lower_degree_families(original,'Complete',2)
 assert [x[0] for x in result[:4]]==original==before
 assert len(result)==6
 for p,origin in result[4:]:
  assert origin=='lower_degree_extension' and p['degree_output_polynomials']==1
  assert {k:v for k,v in p.items() if k!='degree_output_polynomials'}=={k:v for k,v in original[0].items() if k!='degree_output_polynomials'}
 assert lower_degree_families(original,'No',2)==[(p,'native') for p in original]


def test_existing_lower_family_not_duplicated_and_grid_stays_bounded():
 a=family();a.update(degree_input_polynomials=2,degree_input_denominator=1,degree_output_denominator=1,functions=['sin'],function_names=['sin'],degree_output_polynomials_specific=[2])
 result=lower_degree_families([a],'Max',1)
 assert len(result)==16
 assert all(p['functions']==['sin'] and p['degree_output_polynomials_specific']==[2] for p,_ in result)
 existing=[family(1),family(2)]*2
 assert lower_degree_families(existing,'Complete',2)==[(p,'native') for p in existing]


def test_invalid_repetition_layout_fails_closed():
 with pytest.raises(ValueError,match='repetition'):
  lower_degree_families([family(1),family(2)],'Complete',2)


def test_monomial_enumeration_preserves_product_order_with_individual_caps():
    from ml_platform_symbolic.engines.parfam_budget import dense_polynomial_cost, polynomial_cost

    for caps in product(range(4), repeat=4):
        for degree in range(5):
            expected = [powers for powers in product(*(range(cap + 1) for cap in caps)) if sum(powers) <= degree]
            assert bounded_monomials(len(caps), degree, caps) == expected
    powers = bounded_monomials(20, 2, [2] * 20)
    assert len(powers) == 231
    features = list(range(1, 21))
    assert dense_polynomial_cost(2, features) == polynomial_cost(powers, features)


def test_parfam_rejects_infeasible_global_operators_before_native_fit(tmp_path):
    import numpy as np
    from ml_platform_symbolic.engines.base import DiscoveryContext, DiscoveryRequest
    from ml_platform_symbolic.engines.parfam import validate_request

    X = np.arange(12.0)[:, None]
    request = DiscoveryRequest(
        X, 2 * X[:, 0], np.arange(len(X)), [{"id": "x", "column": "x", "unit": "1"}],
        {"column": "y", "unit": "1"}, ["add"], {"max_nodes": 14, "max_wall_seconds": 20},
        17, {"family": "polynomial", "degree": 1},
    )
    with pytest.raises(NotImplementedError, match="require add and mul"):
        validate_request(request, DiscoveryContext(tmp_path))


def test_family_search_preserves_defaults_and_rejects_unknown():
 from ml_platform_symbolic.engines.parfam import family_search
 assert family_search({},'polynomial')=='fixed'
 assert family_search({},'rational')=='up_to'
 assert family_search({'family_search':'up_to'},'polynomial')=='up_to'
 assert family_search({'family_search':'fixed'},'rational')=='fixed'
 for invalid in (None, [], 'auto'):
  with pytest.raises(ValueError,match='family_search'):family_search({'family_search':invalid},'polynomial')


def test_sparse_support_covers_all_quadratics_and_rejects_budget_overflow():
    from ml_platform_symbolic.engines.parfam_budget import sparse_polynomial_families, sparse_polynomial_options

    options = {"sparse_polynomial": {"max_nonlinear_terms": 2, "max_families": 21}}
    parent = [(family(), "native")]
    validated = sparse_polynomial_options(options, "up_to", 2, 3, False)
    supports = sparse_polynomial_families(parent, 2, 3, validated, 2)
    assert len(supports) == 42 and supports[:21] == supports[21:]
    affine = {(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)}
    nonlinear = {(2, 0, 0), (1, 1, 0), (1, 0, 1), (0, 2, 0), (0, 1, 1), (0, 0, 2)}
    for parameters, origin in supports:
        support = set(parameters["output_monomial_support"])
        assert origin == "sparse_polynomial_extension" and affine < support <= affine | nonlinear
    assert {frozenset(p["output_monomial_support"]) - affine for p, _ in supports[:6]} == {
        frozenset({term}) for term in nonlinear
    }
    assert all("output_monomial_support" not in parameters for parameters, _ in parent)
    options["sparse_polynomial"]["max_families"] = 20
    with pytest.raises(ValueError, match="exceeds max_families=20"):
        sparse_polynomial_options(options, "up_to", 2, 3, False)
    with pytest.raises(ValueError, match="no equation template"):
        sparse_polynomial_options(options, "up_to", 2, 3, True)


@pytest.mark.native
def test_sparse_polynomial_fits_with_native_support_and_saved_prediction(tmp_path):
    from dataclasses import replace

    import numpy as np
    import pandas as pd
    import parfam.parfamwrapper as wrapper
    import parfam.train as native
    from ml_platform_symbolic.engines.base import DiscoveryContext, DiscoveryRequest
    from ml_platform_symbolic.engines.parfam import discover
    from ml_platform_symbolic.expressions import evaluate, inspect_equation
    from ml_platform_symbolic.hypotheses import Prediction, load_prediction, save_prediction

    rng = np.random.default_rng(19)
    X = rng.uniform(-2, 2, (72, 3))
    y = 1.2 + 0.7 * X[:, 1] - 1.8 * X[:, 0] * X[:, 2]
    variables = [{"id": ident, "column": ident, "unit": "1"} for ident in ("a", "b", "c")]
    target = {"column": "y", "unit": "1"}
    options = {"family": "polynomial", "family_search": "up_to", "degree": 2, "maxiter": 5,
               "seconds": 40, "sparse_polynomial": {"max_nonlinear_terms": 1, "max_families": 6}}
    request = DiscoveryRequest(X, y, np.arange(len(X)), variables, target, ["add", "mul"],
                               {"max_nodes": 19, "max_wall_seconds": 80}, 17, options)
    setup = native.setup_model
    result = discover(request, DiscoveryContext(tmp_path / "native"))
    assert native.setup_model is wrapper.setup_model is setup
    assert result.status == "ok" and result.summary["native_fit_completed"]
    families = result.summary["source_complexity_budget"]["families"]
    dense = next(f for f in families if f["origin"] == "native" and f["degrees"]["degree_output_polynomials"] == 2)
    assert not dense["included"] and dense["fit_status"] == "excluded_before_fit"
    sparse = [f for f in families if f["origin"] == "sparse_polynomial_extension"]
    assert len(sparse) == 6 and all(f["nodes"] == 19 for f in sparse)
    assert result.summary["native_model_parameters"]["output_monomial_support"] == [
        (0, 0, 0), (0, 0, 1), (0, 1, 0), (1, 0, 0), (1, 0, 1)
    ]
    assert all(use["supplied_train_rows"] == len(X) and use["subsampled_out_rows"] == 0
               for use in result.summary["family_row_usage"])
    winner = next(c for c in result.candidates if result.summary["variants"][c.candidate_id] == "winner_full")
    assert winner.native_check["passed"] and inspect_equation(winner.equation, variables)["n_nodes"] == 19
    expected = evaluate(winner.equation, X, variables)
    assert np.sqrt(np.mean((expected - y) ** 2)) < 0.02
    schema = {"variables": variables, "target": target, "feature_ranges": [[-2, 2]] * 3}
    prediction = Prediction.bind({"id": "sparse_polynomial", "kind": "explicit", "equation": winner.equation}, schema, {})
    bundle = save_prediction(tmp_path / "prediction.json", prediction)
    np.testing.assert_array_equal(load_prediction(bundle).predict(pd.DataFrame(X, columns=["a", "b", "c"])), expected)

    # Fix a prefix of the same native work without changing source admission or family order.
    limited = discover(replace(request, options={**options, "max_family_fits": 1}),
                       DiscoveryContext(tmp_path / "prefix"))
    limited_budget = limited.summary["source_complexity_budget"]
    assert limited_budget["max_family_fits"] == limited.summary["native_completed_family_fits"] == 1
    work = limited.summary["native_work"]
    assert work["termination_reason"] == "scheduled_families_completed"
    assert work["scheduled_family_fits"] == work["started_family_fits"] == work["returned_family_fits"] == 1
    assert work["winner_considered_family_fits"] == 1
    first, *remainder = [row for row in limited_budget["families"] if row["included"]]
    original_first = next(row for row in families if row["included"])
    for field in ("parameters", "fit_status", "native_evaluations", "native_training_loss",
                  "native_internal_validation_loss"):
        assert first[field] == original_first[field]
    assert all(row["fit_status"] == "outside_family_fit_limit" for row in remainder)
    assert [row["parameters"]["output_monomial_support"] for row in remainder] == [
        row["parameters"]["output_monomial_support"] for row in sparse
    ]


@pytest.mark.native
def test_short_sparse_support_competes_with_all_source_columns_under_the_same_cap(tmp_path):
    import numpy as np
    import pytest
    from ml_platform_symbolic.engines.base import DiscoveryContext, DiscoveryRequest
    from ml_platform_symbolic.engines.parfam import discover
    from ml_platform_symbolic.expressions import evaluate, inspect_equation

    pytest.importorskip("parfam")
    rng = np.random.default_rng(211)
    X = rng.uniform(-2, 2, (80, 6))
    y = -1.75 * X[:, 0] * X[:, 4]
    variables = [{"id": f"x{i}", "column": f"x{i}", "unit": "1"} for i in range(X.shape[1])]
    options = {
        "family": "polynomial", "family_search": "up_to", "degree": 2,
        "objective": "mse", "maxiter": 5, "seconds": 40,
        "sparse_polynomial": {"max_nonlinear_terms": 1, "max_affine_terms": 0, "include_intercept": False, "max_families": 21},
    }
    request = DiscoveryRequest(
        X, y, np.arange(len(X)), variables, {"column": "y", "unit": "1"}, ["add", "mul"],
        {"max_nodes": 5, "max_wall_seconds": 45}, 17, options,
    )
    result = discover(request, DiscoveryContext(tmp_path))
    assert result.summary["native_input_columns"] == [v["column"] for v in variables]
    families = result.summary["source_complexity_budget"]["families"]
    sparse = [f for f in families if f["included"]]
    assert len(sparse) == 21 and all(f["nodes"] == 5 for f in sparse)
    assert 0 < result.summary["native_work"]["completed_family_fits"] <= len(sparse)
    winner = next(c for c in result.candidates if result.summary["variants"][c.candidate_id] == "winner_full")
    assert inspect_equation(winner.equation, variables)["n_nodes"] == 5
    held = rng.uniform(-2.5, 2.5, (40, 6))
    np.testing.assert_allclose(evaluate(winner.equation, held, variables), -1.75 * held[:, 0] * held[:, 4], atol=0.02, rtol=0)
