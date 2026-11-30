from copy import deepcopy

import numpy as np
import pytest
from ml_platform_symbolic.equation_templates import (
    describe_template,
    instantiate_template,
    slot_schema,
    template_checks,
    validate_template,
    validate_template_binding,
)
from ml_platform_symbolic.expressions import evaluate
from ml_platform_symbolic.parameters import free_parameter_names, with_parameters

VARS = [{"id": "x", "column": "x", "unit": "1"}, {"id": "z", "column": "z", "unit": "1"}]
OPS = ["add", "sub", "mul", "div", "log"]


def op(name, *args):
    return {"op": name, "args": list(args)}


def fixture():
    template = {
        "coordinate_space": "working",
        "ast": op(
            "add",
            {"ref": "known"},
            op("add", {"slot": "h", "args": [{"var": "x"}]}, {"slot": "h", "args": [{"var": "z"}]}),
        ),
        "components": {"known": {"ast": op("mul", {"param": "b"}, {"var": "x"}), "description": "declared baseline"}},
        "parameters": {
            "a": {"value": 2.0, "trainable": True, "unit": "1"},
            "total": {"value": 5.0, "trainable": False, "unit": "1"},
            "b": {"derived_from": op("sub", {"param": "total"}, {"param": "a"}), "unit": "1"},
        },
        "slots": {
            "h": {"arguments": [{"name": "u", "unit": "1"}], "unit": "1", "allowed_operators": ["mul"], "max_nodes": 3}
        },
        "knowledge": {"kind": "hypothesis", "statement": "Known structure plus shared unknown response"},
    }
    slot = {
        "schema_version": 3,
        "ast": op("mul", {"param": "c0"}, {"var": "u"}),
        "parameters": {"c0": {"value": 4.0, "trainable": True, "unit": "1"}},
    }
    return validate_template(template, VARS, {"unit": "1"}, OPS, {}), {"h": slot}


def test_shared_slots_dependencies_and_refit_survive_export():
    template, slots = fixture()
    equation, evidence = instantiate_template(template, slots, variables=VARS, target={"unit": "1"})
    assert set(free_parameter_names(equation)) == {"a", "__slot_h_c0"}
    assert "b" not in equation["parameters"]
    np.testing.assert_allclose(evaluate(equation, np.array([[2.0, 3.0]]), VARS), [26.0])
    refit = with_parameters(equation, ["a", "__slot_h_c0"], [1.0, 2.0])
    assert all(c["status"] == "pass" for c in template_checks(refit, VARS, {"unit": "1"}, template))
    description = describe_template(refit, VARS)
    assert description["dependent_values"]["b"] == 4.0
    np.testing.assert_allclose(evaluate(description["components"]["known"], np.array([[2.0, 3.0]]), VARS), [8.0])
    assert slots["h"]["parameters"]["c0"]["value"] == 4.0
    assert "unique" in evidence["interpretation_limit"]


@pytest.mark.parametrize("unit", ["K", "m"])
def test_shared_function_quantity_signature_and_body_meanings_are_preserved(unit):
    variables = [{"id": name, "column": name, "unit": unit, "coordinate_role": "value"}
                 for name in ("x", "z")]
    target = {"unit": unit, "coordinate_role": "difference"}
    call = {"slot": "h", "args": [{"var": "x"}, {"var": "z"}]}
    declaration = {"coordinate_space": "working", "ast": op("add", call, deepcopy(call)), "parameters": {}, "components": {}, "guards": [],
                   "slots": {"h": {"arguments": [{"name": name, "unit": unit, "coordinate_role": "value"}
                                                  for name in ("u", "v")],
                                   **target, "allowed_operators": ["sub", "add"], "max_nodes": 3}},
                   "knowledge": {"kind": "hypothesis", "statement": "Shared response to two point quantities"}}
    template = validate_template(declaration, variables, target, ["add", "sub"], {})
    formal, output = slot_schema(template["slots"]["h"])
    assert [v["coordinate_role"] for v in formal] == ["value", "value"] and output == target
    body = {"schema_version": 3, "ast": op("sub", {"var": "u"}, {"var": "v"}), "parameters": {}}
    equation, evidence = instantiate_template(template, {"h": body}, variables=variables, target=target)
    assert all(c["status"] == "pass" for c in evidence["checks"])
    np.testing.assert_array_equal(evaluate(equation, np.array([[300., 290.], [290., 300.]]), variables), [20., -20.])
    validate_template_binding(equation, variables)
    assert equation["template"]["specification"] == template == declaration
    for wrong, expected in (({"var": "u"}, "fail"), (op("add", {"var": "u"}, {"var": "v"}), "unknown")):
        _, changed = instantiate_template(template, {"h": {**body, "ast": wrong}}, variables=variables, target=target)
        check = next(c for c in changed["checks"] if c["name"] == "template.slot.h.units")
        assert check["status"] == expected and check["required"]


def test_shared_slot_kind_is_checked_even_with_the_same_unit():
    inputs = [{"id": name, "column": name, "unit": "J", "quantity_kind": "energy"} for name in ("x", "z")]
    quantity = {"unit": "J", "quantity_kind": "energy"}
    declared = {
        "coordinate_space": "working",
        "knowledge": {"kind": "hypothesis", "statement": "A shared response to two energy observations"},
        "ast": op("add", *({"slot": "h", "args": [{"var": name}]} for name in ("x", "z"))),
        "slots": {"h": {**quantity, "arguments": [{"name": "u", **quantity}],
                        "allowed_operators": ["mul"], "max_nodes": 3}},
    }
    operators = ["add", "mul"]
    template = validate_template(declared, inputs, quantity, operators, {})
    body = {"schema_version": 3, "ast": op("mul", {"param": "gain"}, {"var": "u"}),
            "parameters": {"gain": {"value": 2., "trainable": True, "unit": "1"}}}
    equation, _ = instantiate_template(template, {"h": body}, variables=inputs, target=quantity)
    assert all(check["status"] == "pass" for check in template_checks(equation, inputs, quantity, template))
    np.testing.assert_allclose(evaluate(equation, np.array([[2., 3.]]), inputs), [10.])
    with pytest.raises(ValueError, match="Quantity kinds differ"):
        validate_template(declared, [inputs[0], {**inputs[1], "quantity_kind": "torque"}], quantity, operators, {})
    with pytest.raises(ValueError, match="cannot be established"):
        validate_template(declared, [inputs[0], {"id": "z", "column": "z", "unit": "J"}], quantity, operators, {})


@pytest.mark.parametrize("change", ["cycle", "arity", "unused", "noncanonical", "soft", "forbidden_argument_operator"])
def test_invalid_declarations_are_rejected(change):
    template, _ = fixture()
    if change == "cycle":
        template["parameters"]["b"]["derived_from"] = {"param": "b"}
    elif change == "arity":
        template["ast"]["args"][1]["args"][0]["args"] = []
    elif change == "unused":
        template["components"]["unused"] = {"ast": {"var": "x"}}
    elif change == "noncanonical":
        template["slots"]["h"]["unit"] = "cm"
    elif change == "soft":
        template["soft"] = True
    else:
        template["ast"]["args"][1]["args"][0]["args"] = [op("sin", {"var": "x"})]
    with pytest.raises(ValueError):
        validate_template(template, VARS, {"unit": "1"}, OPS, {})


def test_tampering_and_slot_requirements_fail_closed():
    template, slots = fixture()
    equation, _ = instantiate_template(template, slots, variables=VARS)
    for tamper in ("structure", "fixed", "metadata"):
        changed = deepcopy(equation)
        if tamper == "structure":
            changed["ast"] = {"const": 0.0}
        elif tamper == "fixed":
            changed["parameters"]["total"]["value"] = 6.0
        else:
            changed["parameters"]["a"]["trainable"] = False
        assert template_checks(changed, VARS, {"unit": "1"}, template)[0]["status"] == "fail"
        with pytest.raises(ValueError):
            validate_template_binding(changed, VARS)
    slots["h"]["ast"] = op("add", slots["h"]["ast"], {"const": 1.0})
    invalid, evidence = instantiate_template(template, slots, variables=VARS)
    assert sum(c["status"] == "fail" for c in evidence["checks"]) == 2
    assert any(c["status"] == "fail" for c in template_checks(invalid, VARS, {"unit": "1"}, template))


def test_unknown_units_are_not_dimensionless_and_invalid_rows_survive():
    template = {
        "coordinate_space": "working",
        "ast": op("log", {"slot": "h", "args": [{"var": "x"}]}),
        "components": {},
        "parameters": {},
        "slots": {
            "h": {"arguments": [{"name": "u", "unit": None}], "unit": None, "allowed_operators": [], "max_nodes": 1}
        },
        "knowledge": {"kind": "requirement", "statement": "Log of unknown function"},
    }
    unknown = [{"id": "x", "column": "x", "unit": None}]
    template = validate_template(template, unknown, {"unit": None}, OPS, {})
    equation, evidence = instantiate_template(
        template, {"h": {"schema_version": 3, "ast": {"var": "u"}, "parameters": {}}}, variables=unknown
    )
    assert any(c["status"] == "unknown" for c in evidence["checks"])
    values = evaluate(equation, np.array([[-1.0], [1.0]]), unknown)
    assert np.isnan(values[0]) and values[1] == 0.0


def test_global_constants_and_known_slot_units_are_explicit_requirements():
    template, slots = fixture()
    del template["parameters"]["total"]
    template = validate_template(
        template,
        VARS,
        {"unit": "1"},
        OPS,
        {"total": {"value": 5.0, "unit": "1"}, "unused": {"value": 7.0, "unit": "1"}},
    )
    assert template["parameters"]["total"]["trainable"] is False
    assert "unused" not in template["parameters"]
    temperature = {
        "coordinate_space": "working", "ast": {"param": "temperature"},
        "parameters": {"temperature": {"value": 300., "unit": "K", "trainable": False}},
        "components": {}, "slots": {},
        "knowledge": {"kind": "hypothesis", "statement": "Declared fixed reference temperature"},
    }
    constant = {"temperature": {"value": 300., "unit": "K", "coordinate_role": "value"}}
    resolved = validate_template(temperature, VARS, {"unit": "K", "coordinate_role": "value"}, OPS, constant)
    assert resolved["parameters"]["temperature"]["coordinate_role"] == "value"
    temperature["parameters"]["temperature"]["coordinate_role"] = "difference"
    with pytest.raises(ValueError, match="fixed constant's value/difference"):
        validate_template(temperature, VARS, {"unit": "K", "coordinate_role": "value"}, OPS, constant)
    slots["h"]["parameters"]["c0"]["unit"] = None
    equation, evidence = instantiate_template(template, slots, variables=VARS)
    check = next(c for c in evidence["checks"] if c["name"] == "template.slot.h.units")
    assert check["status"] == "unknown" and check["required"]
    validate_template_binding(equation, VARS)  # Preserve inadmissible candidates as evidence.
    template["knowledge"] = {"kind": "established", "statement": "Claim without source"}
    with pytest.raises(ValueError):
        validate_template(template, VARS, {"unit": "1"}, OPS, {})


def test_complete_template_guards_keep_the_original_family_and_saved_binding(tmp_path):
    from ml_platform_symbolic.data import read_json, write_json
    from ml_platform_symbolic.execution_views import bind_view
    from ml_platform_symbolic.hypotheses import Prediction, load_prediction, save_prediction

    variables = [{"id": "x", "column": "x", "unit": "1"}, {"id": "z", "column": "z", "unit": "s"}]
    target = {"column": "y", "unit": "m"}
    declaration = {
        "coordinate_space": "working", "ast": op("mul", {"param": "a"}, {"var": "x"}),
        "parameters": {
            "a": {"value": .5, "trainable": True, "unit": "m", "bounds": [-1, 1]},
            "b": {"value": .5, "trainable": True, "unit": "1", "bounds": [-1, 1]},
            "alias": {"derived_from": {"param": "b"}, "unit": "1"},
        },
        "components": {"guard_operand": {"ast": op("mul", {"param": "alias"}, {"param": "calibration"})}},
        "slots": {}, "knowledge": {"kind": "hypothesis", "statement": "Complete relation with original guards"},
        "guards": [
            {"expression": {"param": "a"}, "relation": "nonzero", "lower": 0.},
            {"expression": {"ref": "guard_operand"}, "relation": "nonzero", "lower": 0.},
            {"expression": {"var": "z"}, "relation": "open", "lower": 0., "upper": None},
            {"expression": op("log", {"var": "x"}), "relation": "finite"},
        ],
    }
    template = validate_template(declaration, variables, target, OPS, {"calibration": {"value": 2., "unit": "1"}})
    equation, _ = instantiate_template(template, {}, variables=variables, target=target)
    # Guard-only b/alias/fixed calibration and z remain part of the same definition.
    assert set(free_parameter_names(equation)) == {"a", "b"}
    assert equation["parameters"]["a"]["bounds"] == [-1, 1]
    assert equation["parameters"]["calibration"]["trainable"] is False
    for value in (-.5, .5):
        values = evaluate(with_parameters(equation, ["a"], [value]), np.array([[1., 1.]]), variables)
        assert values[0] == value
    assert np.isnan(evaluate(with_parameters(equation, ["a"], [0.]), np.array([[1., 1.]]), variables)).all()
    assert np.isnan(evaluate(with_parameters(equation, ["b"], [0.]), np.array([[1., 1.]]), variables)).all()
    prediction = Prediction.bind({"id": "guarded", "kind": "explicit", "equation": equation},
                                {"variables": variables, "target": target}, {})
    path = save_prediction(tmp_path / "guarded.json", prediction)
    loaded = load_prediction(path)
    values, valid = loaded.evaluate_working(np.array([[1., 1.], [1., -1.]]))
    assert values[0] == .5 and valid.tolist() == [True, False]
    assert not loaded.evaluate_working(np.array([[-1., 1.]]))[1].any()  # Body is finite; original log guard is not.
    stored = read_json(path)
    stored["record"]["equation"]["guards"].pop()
    stored["record"] = bind_view(stored["record"], stored["record"]["execution_view"])
    write_json(path, stored)
    with pytest.raises(ValueError, match="template structure"):
        load_prediction(path)
    invalid = deepcopy(declaration)
    invalid["guards"][2]["expression"] = {"var": "undeclared"}
    with pytest.raises(ValueError, match="Unknown variable"):
        validate_template(invalid, variables, target, OPS, {"calibration": {"value": 2., "unit": "1"}})
    invalid = deepcopy(declaration)
    invalid["guards"][2] = {"expression": {"var": "z"}, "relation": "quantity"}
    with pytest.raises(ValueError, match="unit mismatch"):
        validate_template(invalid, variables, target, OPS, {"calibration": {"value": 2., "unit": "1"}})


def test_template_guards_bind_formal_arguments_and_outputs_at_each_call():
    slot = {"arguments": [{"name": "u", "unit": "1"}], "unit": "1", "max_nodes": 1,
            "allowed_operators": [], "guards": [
                {"expression": {"var": "u"}, "relation": "closed", "lower": 0.},
                {"expression": {"output": True}, "relation": "closed", "upper": 3.},
            ]}
    declaration = {"coordinate_space": "working", "knowledge": {"kind": "requirement", "statement": "Shared response"},
                   "ast": op("add", {"slot": "h", "args": [{"var": "x"}]},
                             {"slot": "h", "args": [{"var": "z"}]}), "slots": {"h": slot},
                   "guards": [{"expression": {"var": "x"}, "relation": "closed", "lower": 1.}]}
    template = validate_template(declaration, VARS, {"unit": "1"}, OPS, {})
    equation, _ = instantiate_template(template, {"h": {"schema_version": 3, "ast": {"var": "u"}, "parameters": {}}},
                                       variables=VARS, target={"unit": "1"})
    values = evaluate(equation, np.array([[1., 2.], [1., 4.], [1., -.1], [.5, 1.]]), VARS)
    np.testing.assert_array_equal(values, [3., np.nan, np.nan, np.nan])
    declaration["slots"]["h"]["guards"].append({"expression": {"output": True}, "relation": "open", "lower": 3.})
    with pytest.raises(ValueError, match="empty intersection"):
        validate_template(declaration, VARS, {"unit": "1"}, OPS, {})


def test_unused_composed_argument_cannot_drop_domain_and_local_names_do_not_share():
    template, slots = fixture()
    slots["h"]["parameters"] = {"a": slots["h"]["parameters"]["c0"]}
    slots["h"]["ast"]["args"][0] = {"param": "a"}
    equation, _ = instantiate_template(template, slots, variables=VARS)
    assert equation["parameters"]["a"]["value"] == 2.0
    assert equation["parameters"]["__slot_h_a"]["value"] == 4.0
    assert template_checks(equation, VARS, {"unit": "1"}, template)[0]["status"] == "pass"
    # A finite value AST cannot erase the original slot's explicit domain.
    assert np.isfinite(evaluate(equation, np.array([[0., 1.]]), VARS)).all()
    guarded = deepcopy(slots)
    guarded["h"]["guards"] = [{"expression": {"var": "u"}, "relation": "nonzero", "lower": 0.,
                                "origin": "Explicit original slot domain"}]
    with pytest.raises(NotImplementedError, match="slot equations.*no guard may be discarded"):
        instantiate_template(template, guarded, variables=VARS)
    template["ast"]["args"][1]["args"][0]["args"] = [op("log", {"var": "x"})]
    slots["h"] = {"schema_version": 3, "ast": {"const": 2.0}, "parameters": {}}
    with pytest.raises(ValueError, match="discard"):
        instantiate_template(template, slots, variables=VARS)
    template["ast"]["args"][1]["args"][0]["args"] = [{"param": "a"}]
    equation, _ = instantiate_template(template, slots, variables=VARS)
    validate_template_binding(equation, VARS)
    assert equation["parameters"]["a"]["value"] == 2.0
