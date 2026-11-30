"""Frozen quantity definitions, optional inference requests and saved numerical answers.

A quantity needs no observation likelihood or confidence. Interval requests refer
to a quantity; evaluators retain their separate assumptions and numerical scope.
"""

import math
from copy import deepcopy
from fractions import Fraction

from .data import value_digest
from .units import (
    EVIDENCE_COORDINATE_POLICY, UnresolvedUnitConversion, _read_coefficient, apply_coordinate, apply_quantity_map, authored_calibration,
    dimension_record, freeze_quantity_map, frozen_coordinate, public_unit, quantity_coefficients, quantity_role,
    read_quantity_map, unit_policy, unit_spec,
)

QUESTION_SCHEMA_VERSION = 7
QUANTITY_SCHEMA_VERSION = 3
PROFILE_THRESHOLD_BASIS = "Chi-square(1) reference for the requested level, divided by two; descriptive likelihood difference"


def saved_answer(kind, item, request, identifier, subject, reference, evidence, reason):
    """Index one declared question by its frozen subject and actual result row."""
    identity = {"kind": kind, "request": request, "subject": subject, "subject_id": identifier, "request_item": item}
    status = "unavailable" if evidence is None else evidence.get("status") or evidence.get("outcome") or "recorded"
    return {**identity, "id": value_digest(identity), "status": status,
            "reason": evidence.get("reason") if evidence is not None else reason,
            "evidence_kind": kind, "evidence_ref": reference}


def answer_evidence(result, answer):
    reference = answer["evidence_ref"]
    if reference is None:
        return None
    for key in reference:
        result = result[key]
    return result


def evaluation_answers(result, targets):
    """Index quantity and interval results, including requests the worker could not execute."""
    request = result["request"]
    interval = request["kind"] == "interval"
    field, key = ("questions", "question_id") if interval else ("quantities", "quantity_id")
    kind = "conditional_interval" if interval else "quantity_point"
    owners, refused, subject_reasons = {}, {}, {}
    for owner_index, owner in enumerate(result["results"]):
        identifier = owner["id"]
        for index, row in enumerate(owner.get(field) or []):
            item = (identifier, row[key])
            if item in owners:
                raise ValueError("More than one saved result answers the same subject and question")
            owners[item] = (["results", owner_index, field, index], row)
        if reason := owner.get("reason"):
            if questions := owner.get("question_ids"):
                refused.update(((identifier, name), reason) for name in questions)
            else:
                subject_reasons[identifier] = reason
    answers = []
    for identifier, record in targets.items():
        for name, spec in request.get(field, {}).items():
            item = (identifier, name)
            reference, evidence = owners.get(item, (None, None))
            reason = (refused.get(item) or subject_reasons.get(identifier) or result.get("reason")
                      or "The requested result was not produced")
            answers.append(saved_answer(kind, f"{field}/{name}", spec, identifier, record.get("subject"),
                                        reference, evidence, reason))
    if requests := result.get("fit_requirement_requests"):
        from .equation_evaluation.backends.interpretation import fitted_answers

        answers.extend(fitted_answers(result, requests))
    return answers


def _scan_range(value):
    if (not isinstance(value, (tuple, list)) or len(value) != 2
            or not all(type(v) in (int, float) and math.isfinite(v) for v in value) or value[0] >= value[1]):
        raise ValueError("Quantity scan range must be finite and ordered")
    return list(value)


def _scope(value):
    value = {"extent": "full_parameter_domain"} if value is None else deepcopy(value)
    if not isinstance(value, dict) or set(value) != {"extent"} or value["extent"] not in {
        "full_parameter_domain", "local_numerical",
    }:
        raise ValueError("Interval scope declares full_parameter_domain or local_numerical extent")
    return value


def _canonical_sigma(value, unit):
    """A positive error width stays nonzero and finite in canonical coordinates."""
    if (unit is None or isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value <= 0):
        raise ValueError("Observation error needs positive finite sigma and a known unit")
    return apply_quantity_map(value, abs(unit.scale_exact), Fraction(0))


def conditional_request(quantity, *, confidence_level, observation_model, scope=None):
    """Frozen meaning of a conditional interval, independent of its library.

    Budgets/scan ranges are not quantity definitions. Known Gaussian sigma is
    canonicalized as a difference, never an absolute-coordinate value.
    """
    if not isinstance(quantity, str) or not quantity.strip() or not 0 < confidence_level < 1:
        raise ValueError("Interval request needs an explicit quantity ID and confidence in(0,1)")
    noise = deepcopy(observation_model)
    if not isinstance(noise, dict) or not noise.get("family"):
        raise ValueError("Interval request needs explicit observation/noise assumptions")
    if noise["family"] == "iid_gaussian_known_sigma":
        spec = unit_spec(noise.get("unit"))
        sigma = _canonical_sigma(noise.get("sigma"), spec)
        noise = {
            "family": noise["family"],
            "sigma_canonical": sigma,
            "dimensions": dimension_record(spec),
            "angle": str(spec.angle),
            "cycle": str(spec.cycle),
            "conditioning": "fixed_observed_X",
            "independent_unit": "row",
            "data_role": "train",
        }
    elif noise["family"] == "linear_deming_known_sigma":
        x_unit, y_unit = unit_spec(noise.get("input_unit")), unit_spec(noise.get("unit"))
        sx, sy = _canonical_sigma(noise.get("sigma_x"), x_unit), _canonical_sigma(noise.get("sigma_y"), y_unit)
        noise = {
            "family": noise["family"], "feature": noise["feature"],
            "slope": noise["slope"], "intercept": noise["intercept"],
            "sigma_x_canonical": sx,
            "sigma_y_canonical": sy,
            "input_dimensions": dimension_record(x_unit), "target_dimensions": dimension_record(y_unit),
            "input_angle": str(x_unit.angle), "input_cycle": str(x_unit.cycle),
            "target_angle": str(y_unit.angle), "target_cycle": str(y_unit.cycle),
            "conditioning": "fixed_latent_design_profiled", "independent_unit": "row", "data_role": "train",
        }
    elif noise["family"] == "gaussian_eiv":
        if "errors" in noise:
            errors = noise["errors"]
            if not isinstance(errors, dict) or errors.get("kind") != "gaussian_eiv":
                raise ValueError("EIV question errors must reference the declared gaussian_eiv measurement model")
            noise = {"family": "gaussian_eiv", "measurement_model_sha256": value_digest(errors),
                     "covariance_kind": errors["covariance"]["kind"], "conditioning": "fixed_latent_design_profiled",
                     "independent_unit": "row", "data_role": "train"}
        if (not isinstance(noise.get("measurement_model_sha256"), str)
                or len(noise["measurement_model_sha256"]) != 64 or noise.get("covariance_kind") not in {"known", "replicates"}):
            raise ValueError("EIV question must bind the complete declared measurement model")
    scope = _scope(scope)
    return {"quantity": quantity, "confidence_level": float(confidence_level),
            "observation_model": noise, "scope": scope}


def declared_quantities(quantities):
    """Validate quantity meanings independently of any estimator or observations."""
    if not isinstance(quantities, dict):
        raise ValueError("Study quantities map unique IDs to quantity definitions")
    result = deepcopy(quantities)
    for name, quantity in result.items():
        if (not isinstance(name, str) or not name.strip() or not isinstance(quantity, dict)
                or "unit" not in quantity or ("definition" in quantity) == ("definitions" in quantity)
                or quantity.keys() - {"unit", "definition", "definitions", "coordinate_role", "quantity_kind", "label"}):
            raise ValueError("Each quantity declares a definition or explicit subject definitions, unit and optional role, kind and label")
        definitions = quantity.get("definitions")
        if definitions is not None and (not isinstance(definitions, dict) or not definitions
                or any(not isinstance(key, str) or not key.strip() for key in definitions)):
            raise ValueError("Quantity definitions map explicit subject IDs to coefficient expressions or public points")
        for definition in definitions.values() if definitions is not None else [quantity["definition"]]:
            _validate_definition(definition)
        if quantity.get("coordinate_role") not in {None, "value", "difference"}:
            raise ValueError("Quantity coordinate_role is value/difference or unknown")
        if "quantity_kind" in quantity and (not isinstance(quantity["quantity_kind"], str)
                or not quantity["quantity_kind"].strip() or quantity["quantity_kind"] != quantity["quantity_kind"].strip()):
            raise ValueError("Quantity quantity_kind must be a nonempty label")
        if quantity["unit"] is not None and (not isinstance(quantity["unit"], str) or not quantity["unit"].strip()):
            raise ValueError("Quantity unit is an explicit label or null for unknown")
        if "label" in quantity and (not isinstance(quantity["label"], str) or not quantity["label"].strip()):
            raise ValueError("Quantity label must be nonempty text")
    return result


def _validate_definition(definition):
    """A coefficient function, public point, or explicit mathematical response Q."""
    kinds = {"expression", "prediction_at", "derivative_at", "limit_at"}
    if (not isinstance(definition, dict) or len(definition.keys() & kinds) != 1
            or definition.keys() - kinds - {"input_units"}):
        raise ValueError("Quantity definition selects expression, prediction_at, derivative_at or limit_at")
    if "expression" in definition and (not isinstance(definition["expression"], str)
            or not definition["expression"].strip() or "input_units" in definition):
        raise ValueError("Coefficient quantity needs an expression and no input coordinates")
    if "prediction_at" in definition and not isinstance(definition["prediction_at"], dict):
        raise ValueError("Quantity prediction_at maps every public input to a fixed value")
    for kind in ("derivative_at", "limit_at"):
        if kind in definition:
            request = definition[kind]
            sides = {"both", "right", "left"} if kind == "derivative_at" else {"right", "left"}
            if (not isinstance(request, dict) or set(request) != {"column", "point", "side"}
                    or not isinstance(request["column"], str) or not request["column"]
                    or not isinstance(request["point"], dict) or request["side"] not in sides):
                raise ValueError(f"Quantity {kind} declares column, complete public point and explicit side")


def prepare_quantities(quantities, schema):
    """Freeze public point coordinates equally for Studies and formula declarations."""
    from .coordinates import input_variables

    quantities = declared_quantities(quantities)
    variables = input_variables(schema)
    expected = {variable["column"]: public_unit(schema, variable) for variable in variables}
    for quantity in quantities.values():
        for definition in quantity.get("definitions", {"common": quantity.get("definition")}).values():
            kind = next((key for key in ("prediction_at", "derivative_at", "limit_at") if key in definition), None)
            if kind is None:
                continue
            request = definition[kind]
            point = request if kind == "prediction_at" else request["point"]
            if set(point) != set(expected):
                raise ValueError("Quantity point must name all public input columns")
            if kind != "prediction_at" and request["column"] not in expected:
                raise ValueError("Response quantity column must be a public input column")
            for column, value in point.items():
                infinite = kind == "limit_at" and column == request["column"] and value in ("inf", "-inf")
                if not infinite and (type(value) not in (int, float) or not math.isfinite(value)):
                    raise ValueError("Quantity points need finite public coordinates; limit column also permits inf/-inf")
                if infinite and request["side"] != ("left" if value == "inf" else "right"):
                    raise ValueError("The side does not approach the declared infinite endpoint")
            definition.setdefault("input_units", deepcopy(expected))
            _response_point(schema, definition, kind)
    return quantities


def declared_questions(questions, quantities):
    """Freeze inference conditions separately, referring to an existing quantity."""
    if not isinstance(questions, dict):
        raise ValueError("Study questions map IDs to inference requests")
    result = deepcopy(questions)
    for name, question in result.items():
        if (not isinstance(name, str) or not name.strip() or not isinstance(question, dict)
                or set(question) != {"quantity", "confidence_level", "observation_model", "scope"}
                or question.get("quantity") not in quantities
                or type(question.get("confidence_level")) not in (int, float)
                or not math.isfinite(question["confidence_level"]) or not 0 < question["confidence_level"] < 1):
            raise ValueError("Inference question refers to a declared quantity and freezes confidence/noise/scope")
        _scope(question["scope"])
        noise = question["observation_model"]
        fields = {"iid_gaussian_known_sigma": ("sigma_canonical",),
                  "linear_deming_known_sigma": ("sigma_x_canonical", "sigma_y_canonical"), "gaussian_eiv": ()}
        if (not isinstance(noise, dict) or noise.get("family") not in fields or any(
                type(noise.get(key)) not in (int, float) or not math.isfinite(noise[key]) or noise[key] <= 0
                for key in fields[noise["family"]])):
            raise ValueError("Inference question needs declared positive finite canonical error widths")
        if noise["family"] == "gaussian_eiv":
            conditional_request(question["quantity"], confidence_level=question["confidence_level"],
                                observation_model=noise, scope=question["scope"])
    return result


def quantity_signature(quantity):
    fields = ("definition", "definitions", "unit", "coordinate_role")
    return value_digest({key: quantity.get(key) for key in fields} | _kind_fields(quantity.get("quantity_kind")))


def get_quantity(context, name, *, subject_id=None):
    quantities = context.get("quantities", {})
    if name not in quantities:
        raise ValueError("Select a declared quantity ID")
    return _quantity_for_subject({"id": name, **quantities[name]}, subject_id)


def _quantity_for_subject(quantity, subject_id):
    quantity = deepcopy(quantity)
    if subject_id is not None and "definitions" in quantity:
        if subject_id not in quantity["definitions"]:
            raise ValueError(f"Quantity {quantity['id']} has no explicit definition for subject {subject_id}")
        quantity["definition"] = deepcopy(quantity["definitions"][subject_id])
        quantity["common_quantity_sha256"] = value_digest(quantity["definitions"])
    return quantity


def inference_request(context, name):
    question = context["questions"][name]
    quantity = get_quantity(context, question["quantity"])
    return {**deepcopy(question), "definition": deepcopy(quantity.get("definition", {"subjects": quantity.get("definitions")}))}


def precision_requirements(context):
    """Prior criteria freeze their complete quantity and inference definition."""
    result = {}
    for name, criterion in context.get("quantity_tolerances", {}).items():
        request = criterion["request"]
        quantity = deepcopy(criterion["quantity"])
        definition = deepcopy(quantity.get("definition", {"subjects": quantity.get("definitions")}))
        result[name] = {**quantity, "id": request["quantity"], "question_id": name,
                        "quantity": request["quantity"], "request": {**deepcopy(request), "definition": definition},
                        "max_width": criterion["max_width"], "unit": criterion["unit"],
                        **({"subject_bindings": deepcopy(criterion["subject_bindings"])} if "subject_bindings" in criterion else {})}
    return result


def resolve_questions(context, options, *, parameters=None, record=None):
    selected = options.get("questions", [])
    if not isinstance(selected, list) or not selected:
        raise ValueError("Select inference questions with questions=[{id, range}]")
    result, seen = [], set()
    for item in selected:
        if not isinstance(item, dict) or item.keys() - {"id", "range", "scan_tolerance", "step"}:
            raise ValueError("Inference options accept question id, range, scan_tolerance and optional curve step")
        name = item.get("id")
        if not isinstance(name, str) or name not in context.get("questions", {}) or name in seen:
            raise ValueError("Select unique declared inference question IDs")
        seen.add(name)
        request = inference_request(context, name)
        declared = get_quantity(context, request["quantity"], subject_id=record["id"] if record else None)
        if "definition" not in declared and record is not None:
            raise ValueError("Subject-specific inference quantities require the explicit subject record")
        quantity = {**declared, **deepcopy(declared.get("definition", {})), **deepcopy(item),
                    "quantity_id": request["quantity"], "question_id": name,
                    "scope": deepcopy(request["scope"]), "_required_request": request}
        quantity["range"] = _scan_range(item.get("range"))
        if "step" in item and (type(item["step"]) not in (int, float) or not math.isfinite(item["step"])
                               or not 0 < item["step"] <= quantity["range"][1] - quantity["range"][0]):
            raise ValueError("Curve step must be positive, finite and no larger than the scan range")
        parameter = quantity.get("expression")
        if parameters is not None and "step" in item:
            if parameter not in parameters or not parameters[parameter].get("trainable") or parameters[parameter].get("tied_to"):
                raise ValueError("Curve step needs one independent free coefficient; no functional substitution")
            quantity["_parameter_profile"] = parameter
        result.append(quantity)
    return result


def question_signature(question):
    request = question.get("request")
    if (not isinstance(request, dict)
            or set(request) != {"quantity", "definition", "confidence_level", "observation_model", "scope"}
            or not request["definition"] or not request["observation_model"]
            or not isinstance(request["quantity"], str) or not 0 < request["confidence_level"] < 1):
        return None
    try:
        _scope(request["scope"])
    except ValueError:
        return None
    fields = ("kind", "estimand", "unit", "coordinate_role")
    return value_digest({key: question.get(key) for key in fields} | _kind_fields(question.get("quantity_kind")) | {"request": request})


def same_question(left, right):
    # Precision thresholds are in the declared unit. External evidence without
    # bindings can only match the entire request in those exact coordinates.
    if left.get("quantity_binding") is None and right.get("quantity_binding") is None:
        signature = question_signature(left)
        return signature is not None and signature == question_signature(right)
    return (left.get("unit") == right.get("unit") and quantity_correspondence(left, right)[1] is None
            and same_interval_conditions(left, right))


def same_quantity_binding(left, right):
    """A common meaning requires the same structure or an explicit subject map."""
    def valid(binding):
        return (isinstance(binding, dict) and isinstance(binding.get("kind"), str) and bool(binding["kind"])
                and isinstance(binding.get("sha256"), str) and bool(binding["sha256"]))
    if not valid(left) or not valid(right):
        return False
    if left["kind"] == right["kind"] and left["sha256"] == right["sha256"]:
        return True
    common = left.get("common_quantity_sha256")
    return (isinstance(common, str) and bool(common)
            and all(binding.get("correspondence") == "explicit_subject_definitions"
                    and binding.get("common_quantity_sha256") == common for binding in (left, right)))


def quantity_correspondence(left, right, schema=None):
    """Return the right-to-left conversion or the reason no contrast is defined."""
    kinds = left.get("quantity_kind"), right.get("quantity_kind")
    if None not in kinds and kinds[0] != kinds[1]:
        return None, "Declared quantity kinds differ"
    if not same_quantity_binding(left.get("quantity_binding"), right.get("quantity_binding")):
        return None, "Quantity definitions differ or lack an explicit correspondence"
    role = left.get("coordinate_role")
    if role != right.get("coordinate_role"):
        return None, "Quantity value/difference roles differ"
    left_unit, right_unit = left.get("unit"), right.get("unit")
    if left_unit == right_unit:
        return (Fraction(1), Fraction(0)), None
    try:
        with unit_policy(schema or {}):
            return quantity_coefficients(right_unit, left_unit, role), None
    except ValueError as error:
        return None, str(error)


def same_interval_conditions(left, right):
    """Compare inference conditions apart from the independently matched quantity."""
    if question_signature(left) is None or question_signature(right) is None:
        return False

    def conditions(item):
        return (item.get("kind"), item.get("estimand"),
                {key: value for key, value in item["request"].items() if key != "definition"})

    return conditions(left) == conditions(right)


def _response_point(schema, definition, kind):
    """Resolve a public point without inferring equality from float rounding or a tolerance."""
    from .coordinates import input_variables

    request = definition[kind]
    point = request if kind == "prediction_at" else request["point"]
    variables = {variable["column"]: variable for variable in input_variables(schema)}
    input_units = definition.get("input_units")
    if "input_units" in definition and (not isinstance(input_units, dict) or set(input_units) != set(variables)):
        raise ValueError("Quantity input_units must name every public column")
    if set(point) != set(variables):
        raise ValueError("Quantity point must name all public input columns")
    coordinates = {}
    with unit_policy(schema):
        for column, variable in variables.items():
            value = point[column]
            unit = public_unit(schema, variable)
            supplied = input_units[column] if input_units is not None else unit
            if supplied is not None and not isinstance(supplied, str):
                raise ValueError("Quantity input_units values must be unit labels or null")
            role = quantity_role(variable)
            conversion = freeze_quantity_map(supplied, unit, role) if supplied != unit else freeze_quantity_map(None, None, role)
            scale, offset = read_quantity_map(conversion)
            identity = value if value in ("inf", "-inf") else str(Fraction(str(value)) * scale + offset)
            coordinates[column] = {"point": identity, "unit": unit, "role": role,
                                   "affine_map": frozen_coordinate(schema, variable)}
            if conversion["basis"] == "nominal":
                coordinates[column].update({"conversion": conversion, "declared_point": value, "declared_unit": supplied})
    return point, coordinates


def exact_response_point(location):
    if "conversion" in location:
        raise UnresolvedUnitConversion("The requested response point depends on an approximate reference scale")
    value = location["point"]
    return value if value in ("inf", "-inf") else _read_coefficient(value)


def quantity_binding(record, context, definition):
    """Bind a quantity independently of the coefficient values used to answer it."""
    from .coordinates import prediction_schema
    from .expression_graph import expanded_equation
    from .expressions import parse_formula_expression

    kind = next((key for key in ("prediction_at", "derivative_at", "limit_at") if key in definition), None)
    if kind is not None:
        schema = prediction_schema(record)
        _, point = _response_point(schema, definition, kind)
        target = schema["target"]
        with unit_policy(schema):
            measure = {"column": target.get("column"), "unit": target.get("unit"), "role": quantity_role(target),
                       "affine_map": frozen_coordinate(schema, target)}
        meaning = {"target": measure, "point": point}
        if kind != "prediction_at":
            request = definition[kind]
            meaning.update(column=request["column"], side=request["side"])
    else:
        equation = record["equation"]
        ast_node = definition.get("ast") or parse_formula_expression(
            definition["expression"], [], parameters=equation["parameters"])["ast"]
        specification = (equation.get("template") or {}).get("specification")
        if specification and _parameter_names(ast_node) <= set(specification["parameters"]):
            source, kind = {**specification}, "declared_template_parameter"
        else:
            source, kind = {key: value for key, value in expanded_equation(equation).items()
                            if key != "template"}, "structure_coefficient"
        source["parameters"] = {name: {key: value for key, value in item.items() if key not in {"origin", "description"}
            and not (key == "value" and (item.get("trainable") or item.get("tied_to")))}
            for name, item in source["parameters"].items()}
        meaning = {"source": source, "quantity_ast": ast_node, "variables": context["variables"],
                   "target": context["target"]}
    binding = {"kind": kind, "sha256": value_digest(meaning)}
    if definition.get("common_quantity_sha256"):
        binding.update(common_quantity_sha256=definition["common_quantity_sha256"],
                       correspondence="explicit_subject_definitions", subject_id=record["id"])
    return binding


def _quantity_role(record, context, definition, ast_node):
    from .parameters import expression_coordinate_role

    if "derivative_at" in definition:
        return "difference"
    if "prediction_at" in definition or "limit_at" in definition:
        return (quantity_role(context["target"]) or
                (expression_coordinate_role(record["equation"], context["variables"]) if "equation" in record else None))
    return expression_coordinate_role({"ast": ast_node, "parameters": record["equation"]["parameters"]}, [])


def _kind_fields(kind):
    return {"quantity_kind": kind} if kind is not None else {}


def _quantity_kind(record, definition, ast_node, declared):
    known = None
    if "prediction_at" in definition:
        from .coordinates import prediction_schema

        known = prediction_schema(record)["target"].get("quantity_kind")
    elif "expression" in definition and ast_node is not None and set(ast_node) == {"param"}:
        known = record["equation"]["parameters"][ast_node["param"]].get("quantity_kind")
    if declared is not None and known is not None and declared != known:
        raise ValueError("Functional quantity kind conflicts with the frozen target or coefficient declaration")
    return known if declared is None else declared


def validate_quantity_correspondence(context, records, names):
    """Check declared comparisons before fitting, retaining local calculation failures for the evaluator."""
    from .expressions import parse_formula_expression

    for name in names:
        operands = []
        for record in records:
            quantity = get_quantity(context, name, subject_id=record["id"])
            definition = quantity["definition"]
            try:
                ast_node = (parse_formula_expression(definition["expression"], [],
                    parameters=record.get("equation", {}).get("parameters", {}))["ast"]
                    if "expression" in definition else None)
                binding = quantity_binding(record, context, {**quantity, **definition, "ast": ast_node})
                inferred = _quantity_role(record, context, definition, ast_node)
                wanted = unit_spec(quantity["unit"])
                role = quantity.get("coordinate_role") or inferred or (wanted.role if wanted is not None else None)
            except (ValueError, KeyError):
                # An unavailable operand still has its own evaluator result and reason.
                continue
            kind = _quantity_kind(record, definition, ast_node, quantity.get("quantity_kind"))
            operands.append({"quantity_binding": binding, "unit": quantity["unit"], "coordinate_role": role,
                             **_kind_fields(kind)})
        for other in operands[1:]:
            _, reason = quantity_correspondence(operands[0], other, context)
            if reason is not None:
                raise ValueError(f"Quantity {name!r}: {reason}; declare explicit subject definitions where appropriate")


def compile_quantity(record, context, quantity, *, evaluation_scope="family"):
    """Compile one resolved quantity once in its declared coordinates."""
    import pandas as pd

    from .constraints import equation_unit
    from .coordinates import additional_execution_region, prediction_schema
    from .data import model_matrix
    from .expressions import parse_formula_expression
    from .hypotheses import _input_valid
    from .parameters import infer_quantity_unit

    if evaluation_scope not in {"family", "saved_point"}:
        raise ValueError("Quantity compilation scope is family or saved_point")
    quantity = _quantity_for_subject(quantity, record["id"])
    quantity.update(deepcopy(quantity["definition"]))
    parameters = record.get("equation", {}).get("parameters", {})
    prediction_quantity = "prediction_at" in quantity
    response_quantity = any(key in quantity for key in ("derivative_at", "limit_at"))
    response = None
    point_response = None
    if response_quantity:
        from .formula import compile_response_quantity

        point = []
        schema = prediction_schema(record)
        response_kind = next(key for key in ("derivative_at", "limit_at") if key in quantity["definition"])
        _, locations = _response_point(schema, quantity["definition"], response_kind)
        point_coordinates = {column: exact_response_point(location) for column, location in locations.items()}
        family_error = None
        try:
            ast_node, source_unit, response_role, response = compile_response_quantity(
                record, schema, quantity["definition"], point_coordinates)
        except ValueError as error:
            if evaluation_scope != "saved_point":
                raise
            family_error = error
        needs_point_function = family_error is not None
        if evaluation_scope == "saved_point" and family_error is None:
            import sympy as sp

            from .formula import _sympy_context
            from .symbolic_analysis import guard_relation, rational

            _, symbols, convert = _sympy_context({"ast": ast_node, "parameters": parameters}, [])
            saved_values = {symbols[name]: rational(parameter["value"]) for name, parameter in parameters.items()
                            if not parameter.get("tied_to") and "value" in parameter}
            needs_point_function = any(guard_relation(guard, convert(guard["expression"]).subs(saved_values)) is not sp.true
                                       for guard in response["conditions"])
        if evaluation_scope == "saved_point" and needs_point_function:
            try:
                _, point_unit, point_role, point_response = compile_response_quantity(
                    record, schema, quantity["definition"], point_coordinates, at_saved_point=True)
            except ValueError:
                if family_error is not None:
                    raise
            if family_error is not None:
                ast_node, source_unit, response_role = None, point_unit, point_role
                response = {"kind": next(key for key in ("derivative_at", "limit_at") if key in quantity["definition"]),
                    "family_defined": {"status": "unknown", "reason": str(family_error),
                                       "scope": "Complete declared coefficient family; no generic functional established"}}
    elif prediction_quantity:
        schema = prediction_schema(record)
        locations, _ = _response_point(schema, quantity["definition"], "prediction_at")
        working = model_matrix(pd.DataFrame([locations]), schema, units=quantity["definition"].get("input_units"))
        if not _input_valid(working, schema["variables"], additional_execution_region(schema))[0]:
            raise ValueError("Functional prediction point is outside the common/source input domain")
        point = working[0].tolist()
        ast_node = record.get("equation", {}).get("ast")
    else:
        if record.get("kind") != "explicit" and record.get("kind") != "formula_declaration":
            raise ValueError("A coefficient quantity requires one explicit scalar equation")
        point = []
        ast_node = ({"param": quantity["_parameter_profile"]} if quantity.get("_parameter_profile") else
                    parse_formula_expression(quantity["expression"], [], parameters=parameters)["ast"])
    inferred_unit, errors = equation_unit(
        {"schema_version": 3, "ast": ast_node, "parameters": parameters},
        context["variables"] if prediction_quantity else [],
    ) if not prediction_quantity and not response_quantity else (None, [])
    if not response_quantity:
        source_unit = inferred_unit
    unit_inference = None
    if source_unit is None and not errors and not prediction_quantity and not response_quantity:
        unit_inference = infer_quantity_unit(record["equation"], context["variables"], context["target"], ast_node)
        if unit_inference["status"] == "unique":
            source_unit = unit_spec(unit_inference["unit"])
    if prediction_quantity:
        # A prediction is in its declared saved target coordinates.
        # Arithmetic dimension inference is not a second quantity
        # authority (e.g. coherent angular factors need not infer
        # a unique physical output kind). Eligibility already owns
        # unit constraints; do not relabel an arbitrary functional AST.
        source_unit = unit_spec(context["target"].get("unit"))
    inferred_role = response_role if response_quantity else _quantity_role(record, context, quantity["definition"], ast_node)
    requested_role = quantity.get("coordinate_role")
    if requested_role is not None and requested_role not in {"value", "difference"}:
        raise ValueError("Functional coordinate_role must be value or difference")
    if requested_role is not None and inferred_role is not None and requested_role != inferred_role:
        raise ValueError("Functional role conflicts with known point/difference arithmetic")
    effective_role = requested_role if requested_role is not None else inferred_role
    effective_kind = _quantity_kind(record, quantity["definition"], ast_node, quantity.get("quantity_kind"))
    wanted = unit_spec(quantity.get("unit"))
    if effective_role is None and wanted is not None and wanted.role is not None:
        effective_role = wanted.role
    if errors:
        raise ValueError("Functional quantity has invalid unit coordinates: " + "; ".join(errors))
    status = "unknown" if source_unit is None or wanted is None else "pass"
    if status == "unknown":
        # No conversion can be established. Numerical result is explicitly untyped.
        if quantity.get("unit") is not None:
            raise ValueError("Functional quantity unit conversion is unknown; no relabeling allowed")
        conversion = freeze_quantity_map(None, None, effective_role)
    else:
        conversion = freeze_quantity_map(source_unit, wanted, effective_role)
    calibration = None
    if prediction_quantity:
        with unit_policy(schema):
            calibration = authored_calibration(schema, schema["target"], effective_role)
    definition = (
        {
            "id": quantity["id"],
            "ast": ast_node,
            "X": point,
            "unit": quantity.get("unit"),
            "unit_status": status,
            "unit_inference": unit_inference,
            "coordinate_role": effective_role,
            **_kind_fields(effective_kind),
            "coordinate_conversion": conversion,
            "definition": deepcopy(quantity["definition"]),
            "definition_sha256": quantity_signature(quantity),
            "label": quantity.get("label", quantity["id"]),
            "quantity_binding": quantity_binding(record, context, {**quantity, "ast": ast_node}),
        }
    )
    if calibration is not None:
        definition["output_calibration"] = {key: calibration[key] for key in ("scale", "offset")}
    if response is not None:
        definition["response_quantity"] = response
    if point_response is not None:
        definition["point_response"] = point_response
    parameter = ast_node.get("param") if ast_node is not None and set(ast_node) == {"param"} else None
    if parameter is not None:
        while parameters[parameter].get("tied_to"):
            parameter = parameters[parameter]["tied_to"]
        if not parameters[parameter].get("trainable"):
            parameter = None
    definition["parameter_name"] = parameter
    from .formula import analyze_coefficient_family

    definition["coefficient_family"] = analyze_coefficient_family(record, context, definition)
    if response is not None and definition["coefficient_family"]["definition_status"] == "proved":
        response["family_defined"] = {**response["family_defined"], "status": "proved", "reason": None,
                                      "additional_evidence": "Exact declared coefficient-family conditions and nonempty witness"}
        # A complete family function remains usable by its existing inference
        # callers. Point-only evidence is needed only when that function could
        # not be established on the declared family.
        definition.pop("point_response", None)
    if response is not None:
        definition["response_evaluation"] = "saved_point" if "point_response" in definition else "family_function"
    return definition

def compile_question(record, context, selected):
    """Attach scan settings and frozen inference meaning to a compiled quantity."""
    definition = compile_quantity(record, context, selected)
    require_inference_quantity(definition, record["equation"])
    low, high = selected["range"]
    tolerance = selected.get("scan_tolerance", (high - low) * 1e-10)
    if type(tolerance) not in (int, float) or not math.isfinite(tolerance) or not 0 < tolerance < high - low:
        raise ValueError("Functional scan_tolerance is positive in quantity units and smaller than its range")
    return {**definition, "question_id": selected["question_id"], "quantity_id": selected["quantity_id"],
            "request": deepcopy(selected["_required_request"]), "range": list(selected["range"]),
            "scan_tolerance": tolerance}


def require_inference_quantity(definition, equation):
    """Retain the quantity's whole family and distinguish fixed and unobserved coefficients."""
    if definition.get("point_response") is not None:
        raise ValueError("A saved-point quantity cannot be used for coefficient-family inference; compile the family definition")
    response = definition.get("response_quantity")
    if response is not None and response["family_defined"]["status"] != "proved":
        raise ValueError("Response quantity is not established on the complete coefficient family; "
                         "conditional-subset inference is unsupported: " + response["family_defined"]["reason"])
    if "prediction_at" in definition["definition"]:
        return

    from .parameters import _parameter_root, free_parameter_names

    quantity = coefficient_quantity_equation(equation, definition)
    names = _parameter_names(quantity["ast"])
    for condition in quantity["guards"]:
        if condition["relation"] != "quantity":
            names |= _parameter_names(condition["expression"])
    parameters = equation["parameters"]
    roots = {_parameter_root(parameters, name) for name in names}
    omitted = sorted({root for root in roots if parameters[root]["trainable"]} - set(free_parameter_names(equation)))
    if omitted:
        raise ValueError("Quantity references free coefficients outside the fitted model: " + ", ".join(omitted))


def coefficient_quantity_equation(equation, definition):
    """Use the original executable quantity tree and its response conditions."""
    point = definition.get("point_response")
    response = point if point is not None else definition.get("response_quantity", {})
    ast_node = point["ast"] if point is not None else definition["ast"]
    if calibration := definition.get("output_calibration"):
        centered = {"op": "sub", "args": [ast_node, {"const": calibration["offset"]}]}
        ast_node = {"op": "div", "args": [centered, {"const": calibration["scale"]}]}
    return {
        "schema_version": 3,
        "ast": ast_node,
        "parameters": equation["parameters"],
        "guards": response.get("conditions", []),
        "arithmetic": equation.get("arithmetic", "strict_real"),
    }


def quantity_coordinate_map(definition, *, require_exact=False):
    """Read the frozen unit map shared by evaluation and inference."""
    return read_quantity_map(definition["coordinate_conversion"], require_exact=require_exact)


def quantity_function(definition, context=None, *, real_reference=None):
    """Evaluate a compiled quantity through the frozen predictor or coefficient AST."""
    import numpy as np

    from .expressions import evaluate
    from .hypotheses import _prediction_evaluation

    scale, offset = quantity_coordinate_map(definition)
    calibration = definition.get("output_calibration")

    def value(record):
        if "prediction_at" in definition["definition"]:
            prediction, input_valid, view_valid, target_valid = _prediction_evaluation(
                record, np.asarray([definition["X"]]), original_domain_checked=True,
            )
            if not (input_valid & view_valid & target_valid).all():
                raise ValueError("Requested fixed-point prediction quantity is invalid")
            result = prediction[0]
            if calibration is not None:
                result = apply_coordinate(result, calibration["scale"], calibration["offset"], inverse=True)
        else:
            point_response = definition.get("point_response")
            if point_response is not None:
                from .coordinates import prediction_schema

                if value_digest({"equation": record["equation"], "schema": prediction_schema(record)}) != point_response["state_sha256"]:
                    raise ValueError("The saved-point response quantity belongs to a different coefficient or input state")
            quantity = coefficient_quantity_equation(record["equation"], definition)
            parameters = quantity["parameters"]
            needed = _parameter_names(quantity["ast"])
            for guard in quantity["guards"]:
                needed |= _parameter_names(guard["expression"])
            for name in list(needed):
                while parameters[name].get("tied_to"):
                    name = parameters[name]["tied_to"]
                    needed.add(name)
            from .expressions import with_parameters

            quantity["parameters"] = with_parameters(
                {"parameters": {name: deepcopy(parameters[name]) for name in needed}}, [], [],
            )["parameters"]
            result = evaluate(quantity, np.empty((1, 0)), [])[0]
        if not math.isfinite(result):
            if "response_quantity" in definition:
                raise ValueError("Response quantity is outside its compiled sufficient coefficient conditions, undefined or unrepresentable; no alternate branch substituted")
            raise ValueError("Quantity is undefined or unrepresentable; no invalid value substituted")
        if real_reference is not None:
            from .numerical_fidelity import compare_replay

            expected = real_reference(record["equation"])
            if (not math.isfinite(expected)
                    or not compare_replay([result], [expected], scale=abs(expected))["serialization_check_passed"]):
                raise ValueError("Quantity Float evaluation disagrees with the identified coefficient combination")
        return apply_quantity_map(result, scale, offset)

    return value


def _parameter_names(node):
    return ({node["param"]} if "param" in node else set()).union(
        *(_parameter_names(child) for child in node.get("args", [])))


def _missing_parameters(parameters, names):
    missing = set()
    for name in names:
        seen = set()
        while parameters[name].get("tied_to"):
            if name in seen:
                raise ValueError("Cyclic shared coefficient declaration")
            seen.add(name)
            name = parameters[name]["tied_to"]
        if "value" not in parameters[name]:
            missing.add(name)
    return sorted(missing)


def _quantity_row(record, context, quantity, *, prediction=None):
    """One saved answer shape for observed Studies and observation-free formulas."""
    row = {"quantity_id": quantity["id"], "subject_id": record["id"],
           "definition": deepcopy(quantity.get("definition", quantity.get("definitions", {}).get(record["id"]))),
           "unit": quantity["unit"], "coordinate_role": quantity.get("coordinate_role"),
           **_kind_fields(quantity.get("quantity_kind")),
           "label": quantity.get("label"), "value": None, "valid": False,
           "status": "unavailable", "reason": "Not evaluated", "missing_parameters": []}
    try:
        if record.get("kind") == "native_result":
            from .formula import mathematical_declaration

            declaration = mathematical_declaration(record, context)
            row["native_output_id"] = record.get("native_output_id")
            context = declaration["schema"]
            record = {**deepcopy(declaration), "id": record["id"], "applicable_schema": deepcopy(context)}
        source = record.get("source") or {}
        if source.get("formal_semantics") is not None:
            for field in ("native_admission", "numerical_availability", "native_state", "mathematical_state"):
                if source.get(field) is not None:
                    row[field] = deepcopy(source[field])
            if source.get("native_output_id") is not None:
                row.setdefault("native_output_id", source["native_output_id"])
            row["interpretation"] = "formal real interpretation; native numerical admission is unchanged"
        definition = compile_quantity(record, context, quantity, evaluation_scope="saved_point")
        row.update(compiled_definition=definition, quantity_binding=definition["quantity_binding"],
                   definition=definition["definition"], coordinate_role=definition["coordinate_role"],
                   definition_sha256=definition["definition_sha256"],
                   coefficient_family=definition["coefficient_family"],
                   **_kind_fields(definition.get("quantity_kind")))
        if definition.get("point_response") is not None:
            row["point_response"] = deepcopy(definition["point_response"])
        parameters = record.get("equation", {}).get("parameters", {})
        point_response = definition.get("point_response")
        needed = (set(parameters) if "prediction_at" in definition["definition"] else
                  _parameter_names(point_response["ast"] if point_response is not None else definition["ast"]))
        for guard in (point_response if point_response is not None else definition.get("response_quantity", {})).get("conditions", []):
            needed |= _parameter_names(guard["expression"])
        missing = _missing_parameters(parameters, needed)
        if missing:
            row.update(status="unbound", missing_parameters=missing,
                       reason="Missing coefficient values: " + ", ".join(missing))
        elif "prediction_at" in definition["definition"] and prediction is None and record.get("kind") == "formula_declaration":
            row["reason"] = "A fixed-point response requires the ordinary bound Prediction"
        else:
            subject = prediction.record if prediction is not None else record
            row.update(value=quantity_function(definition, context)(subject), valid=True, status="computed", reason=None)
    except (ValueError, KeyError, TypeError, OverflowError) as error:
        row["reason"] = str(error)
    return row


def analyze_quantities(declaration, quantities, *, prediction=None):
    """Compile/evaluate formula quantities without observations, fitting or dummy values.

    The formula owner supplies its validated declaration and, when bound, its
    ordinary Prediction. Unbound quantities retain their AST, units and reason.
    """
    context = declaration["schema"]
    quantities = prepare_quantities(quantities, context)
    record = {**deepcopy(declaration), "applicable_schema": deepcopy(context)}
    return [_quantity_row(record, context, {"id": name, **quantity}, prediction=prediction)
            for name, quantity in quantities.items()]


def scheduled_result(context, records, options):
    """Data-only table survives failure before a worker evaluates a quantity."""
    selected = options.get("quantity_ids", list(context.get("quantities", {})))
    if (not isinstance(selected, list) or not selected or len(set(selected)) != len(selected)
            or not set(selected) <= context.get("quantities", {}).keys()):
        raise ValueError("Select unique declared quantity IDs")
    subjects = {record["id"]: deepcopy(record) for record in records
                if not options.get("ids") or record["id"] in options["ids"]}
    results = []
    for identifier in subjects:
        quantities = []
        for name in selected:
            quantity = get_quantity(context, name)
            quantities.append({"quantity_id": name, "subject_id": identifier,
                "definition": quantity.get("definition", quantity.get("definitions", {}).get(identifier)),
                "unit": quantity["unit"], "coordinate_role": quantity.get("coordinate_role"),
                **_kind_fields(quantity.get("quantity_kind")),
                "label": quantity.get("label"), "value": None, "valid": False,
                "status": "not_started", "missing_parameters": [], "reason": "Not evaluated"})
        results.append({"id": identifier, "outcome": "unavailable", "quantities": quantities})
    return {"result_kind": "quantity.values/v1", "quantity_schema_version": QUANTITY_SCHEMA_VERSION,
            "subjects": subjects, "definitions": {name: deepcopy(context["quantities"][name]) for name in selected},
            "outcome": "unavailable", "results": results,
            "scope": "Values of named frozen quantities at saved coefficients; no fitting or inference"}


def run(context, records, rows, arrays, directory, options):
    """Explicit quantity point evaluation; no noise model, confidence or fitting."""
    result = scheduled_result(context, records, options)
    for item in result["results"]:
        record = result["subjects"][item["id"]]
        for index, quantity in enumerate(item["quantities"]):
            item["quantities"][index] = _quantity_row(record, context, get_quantity(context, quantity["quantity_id"]))
        item["outcome"] = "ok" if all(q["valid"] for q in item["quantities"]) else "unavailable"
    result["outcome"] = "ok" if result["results"] and all(r["outcome"] == "ok" for r in result["results"]) else "unavailable"
    return result


def read_quantity_result(path):
    """Read the current self-contained evaluation through its shared data-only boundary."""
    from .equation_evaluation.api import read_evaluation_result

    result = read_evaluation_result(path)
    if result.get("result_kind") != "quantity.values/v1":
        raise ValueError("Unexpected saved evaluation kind")
    return result


def _validate_point_response(quantity, record):
    """Check the saved point's ownership without deriving or evaluating Q."""
    compiled = quantity.get("compiled_definition") or {}
    point = quantity.get("point_response")
    if point is None and compiled.get("point_response") is None:
        if (quantity.get("valid") is True and compiled.get("response_quantity") is not None
                and (compiled.get("response_evaluation") != "family_function" or compiled.get("ast") is None)):
            raise ValueError("A computed response quantity without a family function requires its saved-point evidence")
        return
    if not isinstance(point, dict) or value_digest(point) != value_digest(compiled.get("point_response")):
        raise ValueError("Saved point response differs from its compiled quantity")
    subject = record.get("formal_declaration") if record.get("kind") == "native_result" else record
    equation = subject["equation"]
    schema = subject.get("applicable_schema") or subject.get("schema")
    kind = point.get("kind")
    if (compiled.get("response_evaluation") != "saved_point"
            or point.get("coefficient_scope") != "saved_point" or not isinstance(point.get("ast"), dict)
            or kind not in {"derivative_at", "limit_at"}
            or point.get("request") != (quantity.get("definition") or {}).get(kind)
            or point.get("state_sha256") != value_digest({"equation": equation, "schema": schema})
            or point.get("source_equation_sha256") != value_digest(equation)
            or point.get("source_schema_sha256") != value_digest(schema)
            or value_digest(point.get("coefficient_values")) != value_digest({
                name: parameter.get("value") for name, parameter in equation["parameters"].items()
                if not parameter.get("tied_to")})):
        raise ValueError("Saved point response belongs to a different coefficient or input state")


def _validate_quantity_result(result, job):
    """Keep the analysis owner's saved scientific evidence checks."""
    if result.get("result_kind") != "quantity.values/v1" or result.get("quantity_schema_version") != QUANTITY_SCHEMA_VERSION:
        raise ValueError("Unsupported saved quantity result")
    from .execution_views import verify_subject

    for record in result["subjects"].values():
        verify_subject(record)
    if declared_quantities(result["definitions"]) != job["declarations"]["quantities"]:
        raise ValueError("Saved quantity declarations differ from the frozen request")
    for item in result["results"]:
        if item["id"] not in result["subjects"]:
            raise ValueError("Saved quantity refers to an absent frozen equation")
        record = result["subjects"][item["id"]]
        seen = set()
        for quantity in item["quantities"]:
            _validate_point_response(quantity, record)
            name = quantity["quantity_id"]
            if name in seen or name not in result["definitions"] or type(quantity["valid"]) is not bool:
                raise ValueError("Invalid or duplicate saved quantity row")
            seen.add(name)
            declared = get_quantity({"quantities": result["definitions"]}, name)
            original = declared.get("definition", declared.get("definitions", {}).get(item["id"]))
            if quantity.get("definition") != original or quantity.get("unit") != declared["unit"]:
                raise ValueError("Saved quantity row differs from its declared definition or unit")
            compiled = quantity.get("compiled_definition")
            if compiled is not None:
                selected = get_quantity({"quantities": result["definitions"]}, name, subject_id=item["id"])
                subject, context = record, job["quantity_context"]
                if record.get("kind") == "native_result":
                    from .formula import mathematical_declaration

                    declaration = mathematical_declaration(record)
                    context = declaration["schema"]
                    subject = {**declaration, "id": record["id"], "applicable_schema": context}
                with unit_policy(subject["applicable_schema"]):
                    binding = quantity_binding(subject, context, {**selected, **original})
                    kind = _quantity_kind(subject, original, compiled.get("ast"), declared.get("quantity_kind"))
                if (quantity.get("quantity_binding") != binding or compiled.get("quantity_binding") != binding
                        or compiled.get("definition") != original or compiled.get("unit") != declared["unit"]
                        or compiled.get("coordinate_role") != quantity.get("coordinate_role")
                        or compiled.get("quantity_kind") != kind or quantity.get("quantity_kind") != kind):
                    raise ValueError("Saved quantity changed the correspondence of its compiled definition")
            elif quantity.get("quantity_kind") != declared.get("quantity_kind"):
                raise ValueError("An unevaluated quantity must retain its declared quantity kind")
            if quantity["valid"]:
                if "derivative_at" in (quantity.get("definition") or {}) and quantity.get("coordinate_role") != "difference":
                    raise ValueError("Derivative quantity coordinate role must remain difference")
                if (type(quantity["value"]) not in (int, float) or not math.isfinite(quantity["value"])
                        or compiled is None):
                    raise ValueError("A valid saved quantity requires a finite value and meaning binding")
            elif quantity["value"] is not None or not quantity.get("reason"):
                raise ValueError("Invalid quantity must retain its reason without an invented numerical value")
    return result


def eiv_baseline_refuted(profiles):
    from .eiv import BASELINE_IMPROVEMENT

    return any(type(delta) in (int, float) and delta < -BASELINE_IMPROVEMENT
               for profile in profiles for delta in profile.get("delta_nll", []))


def eiv_crossing_evidence(profile, endpoint):
    """Check sampled support from the named fit to one crossing."""
    if endpoint is None:
        return None, None
    low, high = sorted((profile["optimum_value"], endpoint))
    edge = profile["scan_tolerance"]
    validation = profile["endpoint_validation"]
    threshold = validation["threshold_increment"]
    tolerance = validation["objective_tolerance"]
    sampled = [low, high]
    for requested, quantity, delta in zip(profile["x"], profile["actual_x"], profile["delta_nll"], strict=True):
        if quantity is None and low + edge < requested < high - edge:
            return f"Saved local profile solve at quantity {requested!r} is unresolved before this crossing", None
        if type(quantity) not in (int, float) or not low < quantity < high:
            continue
        if low + edge < quantity < high - edge and delta - threshold > tolerance:
            return f"Saved local profile point at quantity {quantity!r} exceeds the likelihood threshold before this crossing", None
        sampled.append(quantity)
    sampled.sort()
    return None, max(right - left for left, right in zip(sampled, sampled[1:]))


def _validate_eiv_profile(profile, native, baseline_refuted):
    """Check saved acceptance evidence without solving or evaluating the equation."""
    sides = {"left", "right"}
    validation = profile.get("endpoint_validation", {})
    endpoints = profile.get("accepted_endpoints", {})
    if (set(endpoints) != sides or profile.get("native_endpoints") != endpoints
            or any(not isinstance(validation.get(key), dict) or set(validation[key]) != sides
                   for key in ("endpoint_kinds", "reasons", "delta_nll", "maximum_unprobed_gap"))
            or validation.get("independent_feasibility") is not True
            or validation.get("scope") != profile.get("numerical_scope")
            or (validation.get("scope") or {}).get("extent") != "local_numerical"
            or not isinstance(validation.get("validation_scope"), str) or not validation["validation_scope"].strip()):
        raise ValueError("Saved EIV profile lacks current endpoint acceptance meaning and validation scope")
    if (not isinstance(profile.get("real_problem_sha256"), str)
            or profile["real_problem_sha256"] != native.get("eiv", {}).get("real_problem_sha256")):
        raise ValueError("Saved EIV profile does not use the named real measurement problem")
    baseline, increment, tolerance = (native.get("objective_min"), validation.get("threshold_increment"),
                                      validation.get("objective_tolerance"))
    if (any(type(value) not in (int, float) or not math.isfinite(value) for value in (baseline, increment, tolerance))
            or increment <= 0 or tolerance <= 0 or increment != profile.get("threshold_increment")
            or baseline != native.get("eiv", {}).get("measurement_nll")):
        raise ValueError("Saved EIV endpoint objective baseline, threshold or tolerance is inconsistent")
    verified = all(value is not None for value in endpoints.values())
    if any(value is not None for value in endpoints.values()) and baseline_refuted:
        raise ValueError("A feasible EIV profile point refutes the baseline used to accept these endpoints")
    expected_status = ("verified threshold crossings; local likelihood-difference set" if verified else
                       "threshold crossing not verified in all directions; interval unavailable, native coordinates retained")
    if validation.get("all_verified") is not verified or profile.get("crossing_status") != expected_status:
        raise ValueError("Saved EIV crossing status disagrees with its accepted directions")
    x = profile.get("x", [])
    fields = ("valid", "actual_x", "invalid_reason", "objective", "delta_nll", "parameters", "latent_states")
    if (not isinstance(x, list) or any(type(value) not in (int, float) or not math.isfinite(value) for value in x)
            or len(x) != len(set(x))
            or any(not isinstance(profile.get(key), list) or len(profile[key]) != len(x) for key in fields)):
        raise ValueError("Saved EIV profile point states are misaligned")
    quantity_tolerance = profile.get("scan_tolerance")
    if type(quantity_tolerance) not in (int, float) or not math.isfinite(quantity_tolerance) or quantity_tolerance <= 0:
        raise ValueError("Saved EIV profile lost its physical scan tolerance")
    for index, valid in enumerate(profile["valid"]):
        if type(valid) is not bool or (valid and profile["invalid_reason"][index] is not None):
            raise ValueError("Saved EIV profile point validity is inconsistent")
        if valid:
            objective, delta = profile["objective"][index], profile["delta_nll"][index]
            if any(type(value) not in (int, float) or not math.isfinite(value) for value in (objective, delta)):
                raise ValueError("A feasible EIV profile point needs its absolute and baseline-relative objective")
            actual = profile["actual_x"][index]
            if type(actual) not in (int, float) or not math.isfinite(actual) or abs(actual - x[index]) > quantity_tolerance:
                raise ValueError("A feasible EIV profile point requires its checked quantity coordinate")
            roundoff = 64 * max(math.ulp(objective), math.ulp(baseline), math.ulp(delta))
            if abs(objective - (baseline + delta)) > roundoff:
                raise ValueError("EIV saved feasible point or objective is inconsistent in its floating-point representation")
        if not valid and (not profile["invalid_reason"][index]
                or any(profile[key][index] is not None for key in fields if key not in {"valid", "invalid_reason"})):
            raise ValueError("A failed EIV point must retain its reason without numerical state")
    names, optimum, center = native.get("parameter_names", []), native.get("optimum", []), profile.get("optimum_value")
    if (profile.get("parameter_names") != names or len(names) != len(optimum)
            or profile.get("fit_parameters") != dict(zip(names, optimum, strict=True))
            or type(center) not in (int, float) or not math.isfinite(center) or center not in x):
        raise ValueError("Saved EIV profile lost its named fit coefficients or quantity point")
    index = x.index(center)
    if (profile["valid"][index] is not True or profile["parameters"][index] != optimum
            or profile["objective"][index] != baseline or profile["delta_nll"][index] != 0):
        raise ValueError("Saved EIV optimum point differs from its named baseline fit")
    low, high = _scan_range(profile.get("curve_sampling", {}).get("range"))
    if not low <= center <= high:
        raise ValueError("Saved EIV optimum quantity is outside its requested scan range")
    for side, endpoint in endpoints.items():
        kind, reason = validation["endpoint_kinds"][side], validation["reasons"][side]
        delta, gap = validation["delta_nll"][side], validation["maximum_unprobed_gap"][side]
        if endpoint is None:
            if (kind != "unavailable" or not reason or delta is not None or gap is not None
                    or profile.get("retcodes", {}).get(side) != "Unavailable"):
                raise ValueError("Unavailable EIV direction must retain its reason without an accepted endpoint")
            continue
        if (type(endpoint) not in (int, float) or not math.isfinite(endpoint) or endpoint not in x
                or kind != "likelihood_threshold" or reason is not None
                or profile.get("retcodes", {}).get(side) != "ThresholdCrossing"):
            raise ValueError("An accepted EIV endpoint requires an explicit likelihood-threshold crossing")
        if not low <= endpoint <= high:
            raise ValueError("Accepted EIV endpoint is outside its requested scan range")
        if (side == "left" and endpoint > center) or (side == "right" and endpoint < center):
            raise ValueError("Accepted EIV endpoint is on the wrong side of its named optimum")
        index = x.index(endpoint)
        actual, objective = profile["actual_x"][index], profile["objective"][index]
        if (profile["valid"][index] is not True or profile["parameters"][index] is None or profile["latent_states"][index] is None
                or any(type(value) not in (int, float) or not math.isfinite(value) for value in (actual, objective, delta))
                or abs(actual - endpoint) > profile["scan_tolerance"]
                or delta != profile["delta_nll"][index] or abs(delta - increment) > tolerance):
            raise ValueError("Accepted EIV crossing disagrees with its saved feasible point or objective tolerance")
        conflict, sampled_gap = eiv_crossing_evidence(profile, endpoint)
        if conflict:
            raise ValueError(conflict)
        if gap != sampled_gap:
            raise ValueError("Saved EIV crossing sampling gap disagrees with the retained profile points")


def unavailable_interval(context, record, scan, reason, *, execution_status):
    """Keep the declared question even when its subject cannot provide a fit or interval."""
    request = inference_request(context, scan["id"])
    quantity = get_quantity(context, request["quantity"])
    definition = quantity.get("definition", quantity.get("definitions", {}).get(record["id"]))
    role = quantity.get("coordinate_role")
    if "derivative_at" in (definition or {}):
        role = "difference"
    return dict(kind="conditional_interval", estimand="latent_relation", question_id=scan["id"],
                quantity=request["quantity"], request=request, definition=definition, label=quantity.get("label"),
                unit=quantity["unit"], coordinate_role=role, confidence_level=request["confidence_level"],
                **_kind_fields(quantity.get("quantity_kind")),
                curve_sampling={"kind": "scan" if "step" in scan else "endpoints", "range": scan["range"], "step": scan.get("step")},
                status="unavailable", execution_status=execution_status, reason=reason, endpoints=None, numerical_endpoints=None,
                scope={"extent": "local_numerical"})


def _fixed_design_support(profile, native, fit_verified):
    """Read the affine Gaussian confidence enclosure and its verified witnesses."""
    proof = profile.get("affine_interval") or {}
    enclosure = proof.get("rounding_enclosure") or {}
    validation = proof.get("endpoint_validation") or {}
    if (fit_verified and profile.get("unit_status") == "pass"
            and enclosure.get("status") == "bounded_original_float"
            and validation.get("all_verified") is True
            and set(proof.get("retcodes", {}).values()) == {"Identifiable"}):
        from scipy.stats import chi2

        nominal = [proof["certified_endpoints"].get(side) for side in ("left", "right")]
        accepted = [proof["native_endpoints"].get(side) for side in ("left", "right")]
        confidence = profile["request"]["confidence_level"]
        rank, cutoff = enclosure.get("confidence_degrees_of_freedom"), enclosure.get("confidence_cutoff")
        if (type(rank) is not int or rank <= 0 or cutoff != float(chi2.ppf(confidence, rank))
                or any(type(value) not in (int, float) or not math.isfinite(value) for value in nominal + accepted)
                or not nominal[0] <= min(accepted) <= max(accepted) <= nominal[1]):
            raise ValueError("Saved fixed-design confidence enclosure lacks its Gaussian cutoff or feasible witnesses")
        return {
            "status": "established", "method": "known_variance_affine_joint_enclosure",
            "scope": {"extent": "full_parameter_domain"},
            "confidence_level": confidence, "degrees_of_freedom": rank, "cutoff": cutoff,
            "components": [nominal], "reason": None,
            "meaning": (
                "Fixed affine Gaussian mean, independent rows and known variance. "
                "A joint projection for the design rank is enclosed using the original Float error bounds "
                "and feasible witnesses. The reported quantity interval is a conservative outer bound."
            ),
        }
    return {"status": "unavailable", "reason": profile.get("affine_interval_unavailable")
            or native.get("affine_interval_unavailable") or "No verified Gaussian confidence enclosure for this quantity"}


def profile_questions(item, *, coordinate_policy):
    """Project verified native profiles into the shared conditional-interval questions."""
    native = item.get("native", {})
    if coordinate_policy != EVIDENCE_COORDINATE_POLICY or (item.get("outcome") != "ok" and "unavailable_profiles" not in native):
        return []
    if item.get("question_schema_version") != QUESTION_SCHEMA_VERSION:
        raise ValueError("Unsupported conditional question schema")
    questions = []
    baseline_refuted = eiv_baseline_refuted(
        profile for profile in native.get("profiles", [])
        if (profile.get("request") or {}).get("observation_model", {}).get("family") == "gaussian_eiv"
    )

    def verified_statistical_support(profile, family):
        from .equation_evaluation.backends.eiv_profiles import affine_slope_support, deming_slope_support

        record = item.get("prediction_record")
        definition, statistical = profile.get("compiled_definition"), profile.get("statistical_support")
        if definition is None:
            raise ValueError("Saved statistical support differs from the frozen affine measurement rows and quantity")
        if family == "gaussian_eiv":
            fit = native.get("eiv")
            if fit is None or record is None or profile.get("real_problem_sha256") != fit["real_problem_sha256"]:
                raise ValueError("Saved statistical support differs from the frozen affine measurement rows and quantity")
            expected = affine_slope_support(record, fit, definition)
        else:
            expected = deming_slope_support(record, item.get("fit_diagnostics"), definition)
        if statistical != expected:
            raise ValueError("Saved statistical support differs from the frozen affine measurement rows and quantity")
        return statistical

    fit_verified = (item.get("inference_validation", {}).get("status") == "verified"
                    and bool(item["inference_validation"].get("binding_sha256")))
    for profile in [*native.get("quantities", []), *[p for p in native.get("profiles", []) if p.get("request")]]:
        family = profile.get("request", {}).get("observation_model", {}).get("family")
        eiv = family == "gaussian_eiv"
        measurement_profile = eiv or family == "linear_deming_known_sigma"
        if eiv:
            _validate_eiv_profile(profile, native, baseline_refuted)
        endpoints = profile.get("accepted_endpoints", {})
        values = [endpoints.get(side) for side in ("left", "right")]
        reasons = [reason for reason in profile.get("endpoint_validation", {}).get("reasons", {}).values() if reason]
        statistical = (verified_statistical_support(profile, family) if measurement_profile
                       else _fixed_design_support(profile, native, fit_verified))
        interval = None if baseline_refuted or not fit_verified else _bounded_confidence_interval(statistical)
        if interval is None and statistical["reason"]:
            reasons.append(statistical["reason"])
        questions.append(
            {
                "kind": "conditional_interval",
                "estimand": item.get("estimand", "conditional_model"),
                "quantity": profile["quantity_id"],
                "question_id": profile["question_id"],
                "definition": profile["definition"],
                **{key: deepcopy(profile[key]) for key in ("response_quantity", "coefficient_family") if key in profile},
                "quantity_binding": profile.get("quantity_binding"),
                "label": profile.get("label"),
                "request": profile.get("request"),
                "unit": profile.get("unit"),
                "coordinate_role": profile.get("coordinate_role"),
                **_kind_fields(profile.get("quantity_kind", (profile.get("compiled_definition") or {}).get("quantity_kind"))),
                "status": "established" if interval is not None else "undetermined",
                **({"reason": ". ".join(dict.fromkeys(reasons))} if interval is None else {}),
                "endpoints": interval,
                "numerical_endpoints": values if all(v is not None for v in values) else None,
                "accepted_endpoints": deepcopy(endpoints),
                "optimum_value": profile.get("optimum_value"),
                "fit_parameters": deepcopy(profile.get("fit_parameters")),
                "curve_sampling": deepcopy(profile["curve_sampling"]),
                "endpoint_error_bounds": {side: certificate.get("quantity_error_bound") for side, certificate in
                    profile.get("affine_interval", {}).get("certificates", {}).items()},
                "confidence_level": profile["request"]["confidence_level"],
                "assumptions": item.get("meaning"),
                "fit_artifact": item.get("fit_artifact"),
                "fit_sha256": item.get("fit_sha256"),
                "inference_validation": item.get("inference_validation"),
                "endpoint_kinds": profile.get("endpoint_validation", {}).get("endpoint_kinds", {}),
                "endpoint_validation": deepcopy(profile.get("endpoint_validation")),
                "crossing_status": profile.get("crossing_status"),
                "scope": statistical.get("scope", profile["numerical_scope"]),
                "numerical_scope": deepcopy(profile["numerical_scope"]),
                "statistical_support": deepcopy(statistical),
                "threshold_basis": profile["threshold_basis"],
                **({"real_problem_sha256": profile["real_problem_sha256"]} if "real_problem_sha256" in profile else {}),
                "meaning": ("Conditional on the named structure, noise model, bounds and Train. Confidence coverage assumes "
                            "the structure and inference question were fixed independently of these observations."),
            }
        )
    if "question_ids" not in native:
        return questions
    for failure in native["unavailable_profiles"]:
        if (failure.get("status") != "unavailable" or failure.get("execution_status") not in
                {"not_started", "running", "interrupted", "failed", "blocked_by_fit"}
                or not isinstance(failure.get("reason"), str) or not failure["reason"].strip()
                or failure.get("endpoints") is not None or failure.get("numerical_endpoints") is not None):
            raise ValueError("Unavailable interval requires its execution state and reason without accepted endpoints")
        if "statistical_support" in failure:
            verified_statistical_support(failure, "gaussian_eiv")
        questions.append({**deepcopy(failure), "fit_artifact": item.get("fit_artifact"), "fit_sha256": item.get("fit_sha256"),
                          "inference_validation": item.get("inference_validation")})
    by_id = {question["question_id"]: question for question in questions}
    if len(by_id) != len(questions) or set(by_id) != set(native["question_ids"]) or len(by_id) != len(native["question_ids"]):
        raise ValueError("Saved EIV intervals must retain exactly one answer per question")
    return [by_id[name] for name in native["question_ids"]]


def _bounded_confidence_interval(support):
    if not isinstance(support, dict) or support.get("status") != "established" or support.get("reason") is not None:
        return None
    components = support.get("components")
    if not isinstance(components, list) or len(components) != 1:
        return None
    bounds = components[0]
    if (not isinstance(bounds, list) or len(bounds) != 2
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in bounds) or bounds[0] > bounds[1]):
        return None
    return bounds


def resolved_questions(result):
    """Read saved common results without reconstructing missing questions."""
    profile = result.get("result_kind") == "evidence.profile/v1"
    if profile and result.get("coordinate_policy") != EVIDENCE_COORDINATE_POLICY:
        raise ValueError("Unsupported conditional evidence coordinates")
    output = []
    for item in result.get("results", []):
        questions = item["questions"] if profile else item.get("questions", [])
        if profile and item["outcome"] == "ok" and item.get("question_schema_version") != QUESTION_SCHEMA_VERSION:
            raise ValueError("Unsupported conditional question schema")
        if profile:
            baseline_refuted = eiv_baseline_refuted(item.get("native", {}).get("profiles", []))
            for question in questions or []:
                family = question.get("request", {}).get("observation_model", {}).get("family")
                if question.get("status") == "unavailable":
                    continue
                validation = question.get("endpoint_validation") or {}
                statistical = question.get("statistical_support")
                bounded = None if family == "gaussian_eiv" and baseline_refuted else _bounded_confidence_interval(statistical)
                if family == "gaussian_eiv" and (set(question.get("accepted_endpoints", {})) != {"left", "right"}
                        or set(question.get("endpoint_kinds", {})) != {"left", "right"}
                        or question["endpoint_kinds"] != validation.get("endpoint_kinds")
                        or not question.get("crossing_status") or not validation.get("validation_scope")):
                    raise ValueError("Saved EIV question lacks current endpoint acceptance meaning")
                if (not isinstance(statistical, dict) or question.get("endpoints") != bounded
                        or question["status"] != ("established" if bounded is not None else "undetermined")
                        or (statistical.get("status") == "established" and
                            statistical.get("confidence_level") != question.get("confidence_level"))):
                    raise ValueError("Saved confidence interval differs from its verified statistical support")
        policy = ({"inference_policy_version": item["question_schema_version"]}
                  if "question_schema_version" in item else {})
        output.extend({"candidate_id": item["id"], **question, **policy} for question in questions or [])
    return output


def _matching_precision(result, candidate_id, requirements, estimand):
    # This evidence format verifies the actual fit and the method's confidence set on read.
    if result.get("result_kind") != "evidence.profile/v1":
        return []
    verified = {
        (item["id"], item["fit_sha256"], item["inference_validation"]["binding_sha256"])
        for item in result.get("results", [])
        if item.get("inference_validation", {}).get("status") == "verified"
        and item.get("inference_validation", {}).get("binding_sha256")
        and item.get("fit_sha256")
        and item.get("question_schema_version") == QUESTION_SCHEMA_VERSION
    }
    def bound_requirement(requirement):
        bindings = requirement.get("subject_bindings")
        if bindings is None:
            return requirement
        binding = bindings.get(candidate_id, {})
        if binding.get("status") != "compiled":
            return {**requirement, "request": None}
        return {**requirement, "coordinate_role": binding["coordinate_role"],
                **_kind_fields(binding.get("quantity_kind")),
                "quantity_binding": binding["quantity_binding"],
                "request": {**requirement["request"], "definition": binding["definition"]}}

    return [
        (q, requirement["max_width"]) for q in resolved_questions(result)
        for name, raw_requirement in requirements.items()
        for requirement in [bound_requirement(raw_requirement)]
        if (q["candidate_id"], q.get("fit_sha256"),
            (q.get("inference_validation") or {}).get("binding_sha256")) in verified
        and (
            q["candidate_id"] == candidate_id
            and q.get("kind") == "conditional_interval"
            and q.get("estimand") == estimand
            and q.get("status") in {"established", "undetermined"}
            and (q.get("statistical_support") or {}).get("status") == "established"
            and q["statistical_support"].get("confidence_level") == (q.get("request") or {}).get("confidence_level")
            and q.get("question_id") == name
            and same_question(
                q,
                {
                    "kind": "conditional_interval",
                    "estimand": estimand,
                    "unit": requirement["unit"],
                    "coordinate_role": requirement.get("coordinate_role"),
                    **_kind_fields(requirement.get("quantity_kind")),
                    "quantity_binding": requirement.get("quantity_binding"),
                    "request": requirement.get("request"),
                },
            )
        )
    ]


def _meets_width(question, maximum):
    endpoints = _bounded_confidence_interval(question.get("statistical_support"))
    return (question.get("status") == "established" and endpoints is not None
            and question.get("endpoints") == endpoints and endpoints[1] - endpoints[0] <= maximum)


def precision_questions(result, candidate_id, requirements, *, estimand="conditional_model"):
    """Return saved questions that meet the frozen precision criteria."""
    return [q for q, maximum in _matching_precision(result, candidate_id, requirements, estimand)
            if _meets_width(q, maximum)]


def missing_precision(analyses, candidate_id, requirements, *, estimand="conditional_model", fit_sha256=None):
    """Require concordant support for the specified quantity and saved fit conditions."""
    by_id = {name: [] for name in requirements}
    for analysis in analyses:
        for q, maximum in _matching_precision(analysis["result"], candidate_id, requirements, estimand):
            if fit_sha256 is None or q["fit_sha256"] == fit_sha256:
                by_id[q["question_id"]].append(_meets_width(q, maximum))
    missing = []
    for name, supports in by_id.items():
        if not any(supports):
            missing.append(f"Conditional precision/quantity definition/confidence/noise not established: {name}")
        elif not all(supports):
            missing.append(f"Matching statistical results disagree on the required maximum width: {name}")
    return missing
