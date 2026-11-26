"""Raw pointwise parity and strict-real replay of native reciprocal compositions."""
import numpy as np
import pandas as pd
import pytest
from ml_platform_symbolic.engines.base import DiscoveryRequest, checked_candidate
from ml_platform_symbolic.expressions import evaluate, evaluate_native, parse_expression
from ml_platform_symbolic.hypotheses import Prediction, load_prediction, save_prediction

VARIABLES = [{"id": "x0", "column": "x", "unit": "1"}, {"id": "x1", "column": "u", "unit": "1"}]
TARGET = {"column": "y", "unit": "1"}
PROBES = np.array([[1., -0.], [1., 0.], [-0., 1.], [0., 1.], [0., -0.], [2., 3.]])
EXPECTED = np.array([-0., 0., -np.inf, np.inf, np.nan, 1.5])
FORMULA = "(1.0/x0)/(1.0/x1)"


def reciprocal_request():
    X = np.array([[1., 2.], [2., 1.], [3., 4.]])
    return DiscoveryRequest(
        X, X[:, 1] / X[:, 0], np.arange(len(X)), VARIABLES, TARGET, ["div"],
        {"probes": [dict(zip(["x", "u"], row, strict=True)) for row in PROBES]}, 17, {},
    )


def arithmetic(X):
    with np.errstate(all="ignore"):
        return (1 / X[:, 0]) / (1 / X[:, 1])


def assert_roundtrip(candidate, tmp_path):
    check = candidate.native_check
    assert check["passed"] and check["signed_zero_masks_match"]
    assert check["raw_reversed_batch_checked"] and check["raw_singleton_points"] > 1
    assert check["raw_finite_common_invalid_points"] >= 2
    schema = {"variables": VARIABLES, "target": TARGET, "feature_ranges": [[-1, 4], [-1, 4]]}
    bundle = save_prediction(tmp_path / "equation.json", Prediction.bind({"id": "scalar_fixture", "kind": "explicit", "equation": candidate.equation}, schema, check))
    saved = load_prediction(bundle)
    assert saved.equation == candidate.equation and saved.metadata == check
    assert saved.equation["arithmetic"] == "numpy_ieee"
    raw = evaluate_native(saved.equation, PROBES, VARIABLES)
    np.testing.assert_array_equal(raw, EXPECTED)
    np.testing.assert_array_equal(np.signbit(raw[:4]), [True, False, True, False])
    np.testing.assert_array_equal(evaluate(saved.equation, PROBES, VARIABLES), [np.nan] * 5 + [1.5])
    np.testing.assert_array_equal(saved.predict(pd.DataFrame(PROBES[-1:], columns=["x", "u"])), [1.5])
    with pytest.raises(ValueError, match="undefined"):
        saved.predict(pd.DataFrame(PROBES, columns=["x", "u"]))


def test_nested_reciprocal_rejects_unknown_arithmetic_and_batch_or_sign_mismatch():
    equation = parse_expression(FORMULA, VARIABLES, trainable=False)
    r = reciprocal_request()
    with pytest.raises(ValueError, match="Unsupported nested reciprocal"):
        checked_candidate("engine", 0, equation, r, arithmetic)

    mixed = parse_expression(FORMULA + " + sin(x0)", VARIABLES, trainable=False)
    with pytest.raises(ValueError, match="outside reviewed arithmetic"):
        checked_candidate("engine", 0, mixed, r, arithmetic, nested_ieee_predict=lambda X, *_: arithmetic(X))

    with pytest.raises(ValueError, match="signed-zero masks"):
        checked_candidate("engine", 0, equation, r, arithmetic,
                          nested_ieee_predict=lambda X, *_: arithmetic(X) + 0.)

    def batch_dependent(X, *_):
        if len(X) == 1 and np.isinf(arithmetic(X)[0]):
            return np.array([0.])
        return arithmetic(X)

    with pytest.raises(ValueError, match="IEEE boundaries"):
        checked_candidate("engine", 0, equation, r, arithmetic, nested_ieee_predict=batch_dependent)


@pytest.mark.native
def test_physo_actual_unprotected_program_replay(tmp_path):
    import torch
    from ml_platform_symbolic.engines.physo import _export, _has_reviewed_nested_arithmetic
    from physo.physym.library import Library
    from physo.physym.program import Program

    def program(protected):
        library = Library(args_make_tokens={
            "op_names": ["div"], "use_protected_ops": protected,
            "input_var_ids": {"x0": 0, "x1": 1}, "input_var_units": {"x0": [0.], "x1": [0.]},
            "constants": {"one": 1.}, "constants_units": {"one": [0.]},
        }, superparent_units=[0.])
        tokens = [library.lib_name_to_token[name] for name in ("div", "div", "one", "x0", "div", "one", "x1")]
        return Program(tokens, library)

    raw = program(False)
    assert _has_reviewed_nested_arithmetic(raw) and not _has_reviewed_nested_arithmetic(program(True))

    def predict(X):
        return raw(torch.tensor(X.T.copy(), dtype=torch.float64)).numpy()

    np.testing.assert_array_equal(predict(PROBES), EXPECTED)
    candidate = checked_candidate("physo", 0, _export(raw, VARIABLES, {}), reciprocal_request(), predict,
                                  nested_ieee_predict=lambda X, *_: predict(X))
    assert_roundtrip(candidate, tmp_path)


@pytest.mark.native
def test_pysr_julia_raw_context_and_default_valid_rows(tmp_path):
    from ml_platform_symbolic.engines.pysr import _nested_reciprocal_evaluator, export_expression
    from pysr import PySRRegressor
    from pysr.julia_helpers import jl_array
    from pysr.julia_import import jl

    expression = jl.seval("""
        let
            ops = SymbolicRegression.OperatorEnum(binary_operators=[/])
            c = SymbolicRegression.Node(val=1.0)
            x = SymbolicRegression.Node(feature=1)
            y = SymbolicRegression.Node(feature=2)
            left = SymbolicRegression.Node(op=1, l=c, r=x)
            right = SymbolicRegression.Node(op=1, l=c, r=y)
            tree = SymbolicRegression.Node(op=1, l=left, r=right)
            SymbolicRegression.Expression(tree; operators=ops)
        end
    """)
    _, complete = jl.SymbolicRegression.eval_tree_array(expression, jl_array(PROBES.T))
    assert not complete

    filename = tmp_path / "hall_of_fame.csv"
    filename.write_text(f"Complexity,Loss,Equation\n7,0.0,{FORMULA}\n")
    model = PySRRegressor.from_file(run_directory=tmp_path, binary_operators=["/"], unary_operators=[],
                                    n_features_in=2, feature_names_in=["x0", "x1"], precision=64)

    def predict(X):
        return model.predict(X, index=0)

    native = _nested_reciprocal_evaluator()
    equation = export_expression(FORMULA, VARIABLES)
    r = reciprocal_request()
    with pytest.raises(ValueError, match="PySR predict disagrees on common-valid probes"):
        checked_candidate("pysr", 0, equation, r, predict,
                          nested_ieee_predict=lambda X, valid, scale: native(
                              expression, X, valid, scale, lambda rows: predict(rows) + 1))
    candidate = checked_candidate("pysr", 0, equation, r, predict,
                                  nested_ieee_predict=lambda X, valid, scale: native(expression, X, valid, scale, predict))
    assert_roundtrip(candidate, tmp_path)
