"""Data-only formula declarations and explicit mathematical analyses.

Unvalued declarations are never executable Predictions. Every production
numerical value uses the ordinary frozen Prediction boundary.
"""

from copy import deepcopy
from fractions import Fraction
from functools import reduce
from pathlib import Path

import numpy as np

from .data import digest, input_variables, public_unit, read_json, validate_model_coordinates, value_digest, write_json
from .expression_graph import compact_equation, expanded_equation
from .expressions import (
    equation_text,
    evaluate,
    inspect_equation,
    inspect_formula,
    parse_formula_expression,
)
from .hypotheses import Prediction, load_prediction, read_prediction_evidence, save_prediction
from .hypothesis_storage import pack_hypotheses, unpack_hypotheses
from .model import _bound_schema, _frozen_units
from .operators import operand_guard
from .parameters import (
    coefficient_conditions,
    free_parameter_bounds,
    free_parameter_names,
    infer_coefficient_units,
    infer_quantity_unit,
    normalization_groups,
    parameter_coordinate_role,
    with_parameters,
)
from .units import apply_coordinate, frozen_coordinate, output_difference, quantity_conversion, unit_policy, unit_spec

_MAX_FORMULA_BYTES = 20_000_000


def _editable(value):
    """Make new formula state editable without mutating an immutable run context."""
    if isinstance(value, dict):
        return {key: _editable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_editable(item) for item in value]
    return value


def _clean(value):
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_clean(item) for item in value]
    return value


def _manifest(directory, kind):
    write_json(directory / "manifest.json", {
        "schema_version": 1, "kind": kind,
        "files": {path.relative_to(directory).as_posix(): digest(path)
                  for path in sorted(directory.rglob("*")) if path.is_file() and path.name != "manifest.json"},
    })


def _read_formula_data(path):
    """Verify a detached analysis without importing or executing its predictors."""
    directory = Path(path).resolve()
    manifest = read_json(directory / "manifest.json")
    if manifest.get("schema_version") != 1 or manifest.get("kind") not in {"formula_analysis", "formula_binding"}:
        raise ValueError("Unsupported formula analysis manifest")
    if not {"formula.json", "result.json"} <= manifest.get("files", {}).keys():
        raise ValueError("Formula analysis is missing its complete declaration/result")
    actual = {p.relative_to(directory).as_posix() for p in directory.rglob("*")
              if p.is_file() and p.name != "manifest.json"}
    if actual != set(manifest["files"]):
        raise ValueError("Formula analysis file inventory differs")
    for name, expected in manifest["files"].items():
        target = directory / name
        if target.is_symlink() or not target.resolve().is_relative_to(directory) or digest(target) != expected:
            raise ValueError(f"Formula analysis artifact changed: {name}")
    if (directory / "formula.json").stat().st_size > _MAX_FORMULA_BYTES:
        raise ValueError("Formula declaration exceeds its 20000000-byte read/write boundary")
    declaration, result = read_json(directory / "formula.json"), read_json(directory / "result.json")
    _validate_declaration(declaration)
    if result.get("formula_sha256") != digest(directory / "formula.json"):
        raise ValueError("Formula result belongs to a different declaration")
    expected_kind = "formula.analysis/v2" if manifest["kind"] == "formula_analysis" else "formula.binding/v1"
    if result.get("result_kind") != expected_kind:
        raise ValueError("Formula result kind differs from its manifest")
    request = None
    if expected_kind == "formula.analysis/v2":
        if "request.json" not in manifest["files"]:
            raise ValueError("Formula analysis is missing its frozen request")
        request = read_json(directory / "request.json")
        if result.get("coefficient_condition_rows") != coefficient_condition_metadata(declaration)["coefficient_condition_rows"]:
            raise ValueError("Formula coefficient conditions differ from their frozen declaration")
        _validate_comparison_formulas(declaration, result, request)
        _validate_comparison_predictions(directory, result, manifest["files"])
        from .equation_evaluation.numerical import validate_analytic_samples
        from .question_results import _validate_point_response

        validate_analytic_samples(result, request)
        for transformed in result.get("transformations", []):
            if "paths" in transformed or "surfaces" in transformed:
                validate_analytic_samples(transformed, request)
        for quantity in result.get("quantities", []):
            _validate_point_response(quantity, declaration)
        for answer in result.get("properties", []):
            _property_counterexample(answer, declaration, reading=True)
    return declaration, result, request


def read_formula_analysis(path):
    """Verify all frozen left/right declarations without executing predictors."""
    declaration, result, _ = _read_formula_data(path)
    return declaration, result


def read_formula_request(path):
    """Return verified public replay options using only packaged declarations."""
    _, result, request = _read_formula_data(path)
    if request is None:
        raise ValueError("A formula binding contains no mathematical analysis request")
    options = deepcopy(request)
    if "compare" in options:
        declarations = unpack_hypotheses(result["comparison_formulas"])
        options["compare"] = [{"source": deepcopy(declarations[entry["right_index"]]),
                               **{key: deepcopy(entry[key]) for key in ("tolerance", "domain") if key in entry}}
                              for entry in request["compare"]]
    return options


def _validate_comparison_formulas(declaration, result, request):
    if not isinstance(request, dict) or not isinstance(request.get("compare", []), list):
        raise ValueError("Frozen formula request must contain an explicit comparison list")
    declarations = unpack_hypotheses(result.get("comparison_formulas"))
    fingerprints = []
    for right in declarations:
        _validate_declaration(right)
        fingerprints.append(value_digest(right))
    if len(set(fingerprints)) != len(fingerprints):
        raise ValueError("Frozen comparison declarations contain duplicate states")
    entries = result.get("equivalence")
    if not isinstance(entries, list) or len(entries) != len(request.get("compare", [])):
        raise ValueError("Formula comparisons differ from the complete frozen request")
    used = set()
    for entry, reference in zip(entries, request.get("compare", []), strict=True):
        if (not isinstance(reference, dict) or set(reference) - {"right_index", "tolerance", "domain"}
                or type(reference.get("right_index")) is not int
                or not 0 <= reference["right_index"] < len(declarations)):
            raise ValueError("Formula comparison has an invalid frozen right index")
        if "tolerance" in reference:
            _validate_comparison_tolerance(reference["tolerance"])
        index = reference["right_index"]
        right = declarations[index]
        if "domain" in reference:
            _validate_comparison_domain(reference["domain"], declaration["schema"])
        if (not isinstance(entry, dict) or type(entry.get("right_index")) is not int or entry["right_index"] != index
                or entry.get("right") != right["id"] or entry.get("left_binding") != _formula_binding(declaration)
                or entry.get("right_binding") != _formula_binding(right)
                or entry.get("request") != reference
                or entry.get("coefficient_scope") != ("fixed" if not _missing(declaration["equation"]) and not _missing(right["equation"]) else "family")):
            raise ValueError("Formula comparison binding differs from its frozen left/right declaration")
        _comparison_counterexamples(entry, declaration, right, reading=True)
        used.add(index)
    if used != set(range(len(declarations))):
        raise ValueError("Unreferenced frozen comparison declaration")


def _validate_comparison_tolerance(value):
    if (not isinstance(value, dict) or set(value) != {"absolute", "relative", "unit"}
            or any(type(value[name]) not in (int, float) or not np.isfinite(value[name]) or value[name] < 0
                   for name in ("absolute", "relative"))):
        raise ValueError("Numerical comparison tolerance needs finite nonnegative absolute/relative values and a unit")


def _freeze_comparisons(requested):
    if not isinstance(requested, list):
        raise ValueError("Formula comparisons must be an explicit list")
    declarations, indices, paths, references = [], {}, {}, []
    for other in requested:
        settings = {}
        if isinstance(other, dict) and other.get("kind") == "formula_declaration":
            # ``source`` here is frozen provenance, not a settings wrapper.
            source = other
        elif isinstance(other, dict) and "source" in other:
            if set(other) - {"source", "tolerance", "domain"}:
                raise ValueError("Comparison settings are source, tolerance and an explicit public domain")
            settings = {key: deepcopy(other[key]) for key in ("tolerance", "domain") if key in other}
            if "tolerance" in settings:
                _validate_comparison_tolerance(settings["tolerance"])
            source = other["source"]
        else:
            source = other
        path = str(Path(source).resolve()) if isinstance(source, (str, Path)) else None
        if path is not None and path in paths:
            index = paths[path]
        else:
            right = _declaration(source)
            fingerprint = value_digest(right)
            index = indices.get(fingerprint)
            if index is None:
                index = len(declarations)
                indices[fingerprint] = index
                declarations.append(right)
            elif declarations[index] != right:
                raise ValueError("Conflicting frozen comparison declaration digest")
            if path is not None:
                paths[path] = index
        references.append({"right_index": index, **settings})
    return declarations, references


def _save_comparison_predictions(directory, declarations):
    """Freeze each executable right state once, without fitting or fake values."""
    output, predictions = [], {}
    for index, declaration in enumerate(declarations):
        item = {"right_index": index, "declaration_sha256": value_digest(declaration),
                "missing_parameters": _missing(declaration["equation"])}
        if item["missing_parameters"]:
            item.update(outcome="unavailable", reason="Missing coefficient values; the frozen right declaration is retained")
        else:
            try:
                with unit_policy(declaration["schema"]):
                    prediction = _prediction(declaration)
            except ValueError as error:
                item.update(outcome="unavailable", reason=str(error))
            else:
                path = directory / "comparisons" / f"{index:03d}" / "prediction.json"
                path.parent.mkdir(parents=True)
                save_prediction(path, prediction)
                item.update(outcome="ok", prediction=path.relative_to(directory).as_posix())
                predictions[index] = prediction
        output.append(item)
    return output, predictions


def _validate_comparison_predictions(directory, result, inventory):
    """Check executable right records against their data-only declarations."""
    declarations = unpack_hypotheses(result["comparison_formulas"])
    items = result.get("comparison_predictions")
    if not isinstance(items, list) or len(items) != len(declarations):
        raise ValueError("Frozen comparison predictions differ from the right declaration pool")
    for index, (item, right) in enumerate(zip(items, declarations, strict=True)):
        if (not isinstance(item, dict) or type(item.get("right_index")) is not int or item["right_index"] != index
                or item.get("declaration_sha256") != value_digest(right)
                or item.get("missing_parameters") != _missing(right["equation"])):
            raise ValueError("Comparison prediction binding differs from its right declaration")
        if item.get("outcome") == "unavailable":
            if "prediction" in item or not isinstance(item.get("reason"), str) or not item["reason"]:
                raise ValueError("Unavailable right prediction needs its reason and no executable reference")
            continue
        name = item.get("prediction")
        if (item.get("outcome") != "ok" or item["missing_parameters"] or not isinstance(name, str)
                or name not in inventory or not (directory / name).resolve().is_relative_to(directory)):
            raise ValueError("Invalid frozen right prediction reference")
        record, schema, metadata = read_prediction_evidence(directory / name)
        with unit_policy(right["schema"]):
            equation = with_parameters(right["equation"], [], [])
            expected_record, expected_metadata = _formula_prediction_record(right, equation)
            expected_schema = _bound_schema(expected_record, right["schema"], [equation],
                                            metadata=expected_metadata, reading=True)
        if (any(record.get(key) != value for key, value in expected_record.items())
                or schema != expected_schema or metadata != expected_metadata):
            raise ValueError("Frozen right prediction differs from its original declaration binding")


def _mathematical_state(declaration):
    source = declaration["source"]
    original = source["native_state"]
    current = {"equation_sha256": value_digest(declaration["equation"]),
               "coefficients_sha256": value_digest(declaration["equation"]["parameters"]),
               "schema_sha256": value_digest(declaration["schema"])}
    same = all(current[key] == original[key] for key in current)
    applies = same and current["equation_sha256"] == original["checked_equation_sha256"]
    return {**current, "same_as_original_formal_state": same,
            "native_check_applies_to_current_state": applies,
            "native_numeric_equivalence": "original_check_scope_only" if applies else "not_checked_for_this_state"}


def _mark_mathematical_state(declaration):
    if declaration.get("source", {}).get("native_output_id"):
        declaration["source"]["mathematical_state"] = _mathematical_state(declaration)
    return declaration


def _native_formal_source(output):
    admission = output["admission"]
    return {
        "native_admission": {key: deepcopy(admission[key]) for key in ("status", "stage", "reason") if key in admission},
        "numerical_availability": deepcopy(output.get("numerical_availability") or {
            "status": "unavailable", "stage": admission["stage"],
            "reason": admission.get("reason", "Native mathematical record has no supplied numerical execution subject")}),
        "formal_semantics": deepcopy(output["formal_semantics"]),
    }


def _validate_declaration(item):
    if set(item) - {"schema_version", "kind", "id", "schema", "equation", "coordinates", "source"}:
        raise ValueError("Unknown formula declaration setting")
    if item.get("kind") != "formula_declaration" or item.get("schema_version") != 1:
        raise ValueError("Unsupported formula declaration")
    schema, equation = item["schema"], item["equation"]
    validate_model_coordinates(schema)
    if not isinstance(item.get("id"), str) or not item["id"]:
        raise ValueError("Formula needs a nonempty id")
    if "unit" not in schema.get("target", {}):
        raise ValueError("Declare the output unit, using null when unknown")
    if any("unit" not in v for v in schema["variables"]):
        raise ValueError("Declare every input unit, using null when unknown")
    if set(equation["parameters"]) & {name for v in schema["variables"] for name in (v["id"], v["column"])}:
        raise ValueError("Formula coefficient and input names must have separate namespaces")
    source = item.get("source", {})
    if isinstance(source, dict) and any(key in source for key in (
        "native_output_id", "native_admission", "native_evidence", "native_state", "mathematical_state",
        "native_snapshot_sha256", "native_context_sha256", "numerical_availability", "formal_semantics",
    )):
        admission = source.get("native_admission")
        if (not isinstance(admission, dict) or admission.get("status") not in {"accepted", "rejected", "not_admitted"}
                or not isinstance(source.get("native_output_id"), str)
                or not isinstance(admission.get("stage"), str)
                or admission.get("status") != "accepted" and not isinstance(admission.get("reason"), str)):
            raise ValueError("Native formal declaration must retain its original numerical non-admission")
        if source.get("numerical_availability", {}).get("status") != "unavailable":
            raise ValueError("Native formal declaration must retain its separate numerical execution unavailability")
        state = source.get("native_state")
        if (not isinstance(state, dict) or not {"equation_sha256", "coefficients_sha256", "schema_sha256", "checked_equation_sha256"} <= state.keys()
                or source.get("mathematical_state") != _mathematical_state(item)):
            raise ValueError("Native mathematical state differs from its original/current state binding")
        if "native_evidence" in source:
            from .profile_evidence import native_output_evidence

            evidence = native_output_evidence({"native_output_id": source["native_output_id"],
                                    "native_evidence": source["native_evidence"], "formal_declaration": item})
            if any(source.get(key) != value for key, value in _native_formal_source(evidence["output"]).items()):
                raise ValueError("Native formal admission, availability or semantics differ from their original evidence")
            original = _declaration({"schema": evidence["formal_schema"],
                                     "equation": evidence["output"]["formal_equation"]}, reading=True)
            checked = evidence["output"]["admission"].get("checked_equation", original["equation"])
            expected = {"equation_sha256": value_digest(original["equation"]),
                        "coefficients_sha256": value_digest(original["equation"]["parameters"]),
                        "schema_sha256": value_digest(original["schema"]), "checked_equation_sha256": value_digest(checked)}
            if state != expected:
                raise ValueError("Original native mathematical state differs from its saved evidence")
    with unit_policy(schema):
        inspect_formula(equation, schema["variables"])
        _frozen_units(schema, equation, reading=True)
        if _bound_schema({}, schema, [equation], reading=True) != schema:
            raise ValueError("Formula declaration must retain its complete normalized execution schema")
    return item


def mathematical_declaration(record, schema=None):
    """Read an explicit mathematical subject without constructing a Prediction."""
    if record.get("kind") == "formula_declaration":
        return _validate_declaration(deepcopy(record))
    if record.get("kind") == "native_result":
        declaration = record.get("formal_declaration")
        if declaration is None:
            raise ValueError(record.get("formal_unavailable_reason", "Native output has no reviewed formal real interpretation"))
        declaration = deepcopy(declaration)
        from .profile_evidence import native_output_evidence

        declaration["source"]["native_evidence"] = {**native_output_evidence(record),
                                                     "formal_schema": deepcopy(declaration["schema"])}
        if record.get("subject") is not None:
            declaration["source"]["subject"] = deepcopy(record["subject"])
        metadata = coefficient_condition_metadata(record, {"constraint_application": deepcopy(schema["constraint_application"])}
            if isinstance(schema, dict) and "constraint_application" in schema else None)
        if metadata:
            declaration["source"]["metadata"] = coefficient_condition_metadata(declaration, metadata)
        return _validate_declaration(declaration)
    if record.get("kind") != "explicit":
        raise ValueError("Mathematical equation analysis requires an explicit scalar formula declaration")
    metadata = {"constraint_application": deepcopy(schema["constraint_application"])} if (
        isinstance(schema, dict) and "constraint_application" in schema) else None
    schema = record.get("applicable_schema") or record.get("source_schema") or schema
    if not isinstance(schema, dict):
        raise ValueError("Mathematical subject needs its frozen coordinate schema")
    equation = deepcopy(record["equation"])
    bound = _bound_schema(record, schema, [equation], reading=True)
    bound = _frozen_units(bound, equation, reading=True)
    declaration = {"schema_version": 1, "kind": "formula_declaration", "id": record["id"],
                   "schema": bound, "equation": equation,
                   "source": {"subject": deepcopy(record.get("subject")),
                              "metadata": coefficient_condition_metadata(record, metadata),
                              "source_constraints": deepcopy(record.get("source_constraints"))},
                   "coordinates": "working equation; public numerical inputs"}
    return _validate_declaration(declaration)


def native_declaration(output, schema, *, identifier, source_constraints=None, summary_sha256=None):
    """Declare the reviewed real reading of a numerically non-admitted native output."""
    if "formal_equation" not in output or "formal_semantics" not in output:
        raise ValueError(output.get("formal_unavailable_reason", "Native output has no reviewed formal real interpretation"))
    admission = output["admission"]
    declaration = _declaration({"id": identifier, "schema": deepcopy(schema),
                                "equation": deepcopy(output["formal_equation"])})
    declaration["source"] = {
        "native_output_id": output["native_output_id"], "summary_sha256": summary_sha256,
        "native_snapshot_sha256": output["native_snapshot_sha256"],
        "native_context_sha256": output.get("native_context_sha256"),
        **_native_formal_source(output),
        "source_constraints": deepcopy(source_constraints),
    }
    equation_hash = value_digest(declaration["equation"])
    declaration["source"]["native_state"] = {
        "equation_sha256": equation_hash,
        "coefficients_sha256": value_digest(declaration["equation"]["parameters"]),
        "schema_sha256": value_digest(declaration["schema"]),
        "checked_equation_sha256": value_digest(admission["checked_equation"]) if admission.get("checked_equation") is not None else equation_hash,
    }
    return _validate_declaration(_mark_mathematical_state(declaration))


def _declaration(source, *, reading=False):
    if isinstance(source, dict) and "source" in source and "schema" not in source and "kind" not in source:
        if set(source) - {"source", "options"}:
            raise ValueError("A saved-source plan contains source and options only")
        return _declaration(source["source"], reading=reading)
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.is_dir():
            declaration, saved = read_formula_analysis(path)
            declaration = deepcopy(declaration)
            if saved["result_kind"] == "formula.binding/v1":
                prediction = load_prediction(path / saved["prediction"])
                if prediction.equation != saved["bound_equation"]:
                    raise ValueError("Saved binding equation differs from its frozen Prediction")
                declaration["equation"] = prediction.equation
                declaration["source"] = {**declaration.get("source", {}),
                                         "binding_sha256": digest(path / "binding.json")}
                _validate_declaration(declaration)
            return declaration
        if path.stat().st_size > 100_000_000:
            raise ValueError("Saved formula/native source exceeds its 100000000-byte input boundary")
        payload = read_json(path)
        if payload.get("kind") == "evaluated_prediction":
            source = load_prediction(path)
        elif payload.get("kind") == "hypothesis_pool":
            from .hypothesis_storage import read_hypotheses

            records = read_hypotheses(path)
            if len(records) != 1 or records[0].get("kind") != "native_result":
                raise ValueError("Formula source needs one explicit native formal subject, not a whole hypothesis pool")
            from .profile_evidence import native_output_evidence

            native_output_evidence(records[0])
            return mathematical_declaration(records[0])
        else:
            if path.stat().st_size > _MAX_FORMULA_BYTES:
                raise ValueError("Formula declaration exceeds its 20000000-byte read/write boundary")
            source = payload
    if isinstance(source, Prediction):
        if source.record["kind"] != "explicit":
            raise ValueError("A formula declaration requires an explicit scalar equation")
        return {
            "schema_version": 1, "kind": "formula_declaration", "id": source.record["id"],
            "schema": deepcopy(source.schema), "equation": source.equation,
            "source": {"subject": deepcopy(source.record.get("subject")), "metadata": coefficient_condition_metadata(source.record, source.metadata),
                       "source_constraints": deepcopy(source.record.get("source_constraints"))},
            "coordinates": "working equation; public numerical inputs",
        }
    if not isinstance(source, dict):
        raise ValueError("Formula input must be a declaration, Prediction or saved data path")
    if source.get("kind") == "native_result":
        return mathematical_declaration(source)
    if source.get("kind") == "formula_declaration":
        declaration = deepcopy(source)
        declaration.pop("options", None)
        return _validate_declaration(declaration)
    allowed = {"id", "schema", "expression", "equation", "parameters", "options",
               "variables", "target", "public_units", "input_geometry"}
    if set(source) - allowed:
        raise ValueError("Unknown formula input setting; analysis requests belong under options")
    if "schema" in source and set(source) & {"variables", "target", "public_units", "input_geometry"}:
        raise ValueError("Formula coordinates must be declared once, under schema or as top-level coordinates")
    if ("expression" in source) == ("equation" in source):
        raise ValueError("Formula input needs exactly one expression or equation")
    schema = _editable(source.get("schema") or {
        key: source[key] for key in ("variables", "target", "public_units", "input_geometry") if key in source
    })
    if not {"variables", "target"} <= schema.keys():
        raise ValueError("Formula input needs variables and target quantity declarations")
    variables = schema["variables"]
    if len({v["id"] for v in variables}) != len(variables) or len({v["column"] for v in variables}) != len(variables):
        raise ValueError("Formula variable ids and columns must be unique")
    parameters = _editable(source.get("parameters", (source.get("equation") or {}).get("parameters", {})))
    for name, parameter in parameters.items():
        if not isinstance(parameter, dict):
            raise ValueError(f"Coefficient {name} needs role/unit/bounds declarations")
        role = parameter.pop("role", None)
        if role is not None:
            if role not in {"free", "fixed", "shared"}:
                raise ValueError("Coefficient role is free, fixed or shared")
            wanted = role == "free"
            if "trainable" in parameter and parameter["trainable"] != wanted:
                raise ValueError("Coefficient role and mutability disagree")
            parameter["trainable"] = wanted
            if role == "shared" and not parameter.get("tied_to"):
                raise ValueError("A shared coefficient needs tied_to")
        if not isinstance(parameter.get("trainable"), bool):
            raise ValueError(f"Coefficient {name} needs explicit fixed/free mutability")
        parameter.setdefault("unit", None)
        parameter.setdefault("bounds", [None, None])
        parameter.setdefault("origin", "user_formula_declaration")
    if "equation" in source:
        equation = {**_editable(source["equation"]), "parameters": parameters}
    else:
        public = [{**v, "id": v["column"]} for v in variables]
        equation = parse_formula_expression(source["expression"], public, parameters=parameters)
        ids = {v["column"]: v["id"] for v in variables}

        def rename(node):
            if "var" in node:
                return {"var": ids[node["var"]]}
            return {**node, "args": [rename(c) for c in node["args"]]} if "args" in node else node

        equation["ast"] = rename(equation["ast"])
    inspect_formula(equation, variables)
    if not reading:
        coordinates = schema.setdefault("unit_coordinates", {}).setdefault("columns", {})
        for definition in [*input_variables(schema), schema["target"]]:
            column = definition["column"]
            if column not in coordinates:
                public = schema.get("public_units", {}).get(column, definition.get("unit"))
                a, b = quantity_conversion(public, definition.get("unit"), definition.get("coordinate_role"))
                coordinates[column] = {"source_unit": public, "problem_unit": definition.get("unit"), "scale": a, "offset": b,
                                       "coordinate_role": definition.get("coordinate_role")}
    schema = _bound_schema({}, schema, [equation], reading=reading)
    result = {"schema_version": 1, "kind": "formula_declaration", "id": source.get("id", "formula"),
              "schema": schema, "equation": equation, "coordinates": "working equation; public numerical inputs"}
    return _validate_declaration(result)


def _missing(equation):
    parameters = equation["parameters"]

    def known(name, active=frozenset()):
        if name in active or name not in parameters:
            raise ValueError("Missing/cyclic shared coefficient declaration")
        p = parameters[name]
        return known(p["tied_to"], active | {name}) if p.get("tied_to") else "value" in p

    return [name for name in parameters if not known(name)]


def _prediction(declaration, values=None, *, equation=None):
    if declaration.get("source", {}).get("native_admission") is not None:
        raise ValueError("Native numerical execution is unavailable; formal analysis or coefficient binding does not create a Prediction")
    eq = deepcopy(equation or declaration["equation"])
    for name, value in (values or {}).items():
        if name not in eq["parameters"] or eq["parameters"][name].get("tied_to"):
            raise ValueError("Bind only declared independent coefficient names")
        parameter = eq["parameters"][name]
        if "value" in parameter and parameter["value"] != value:
            raise ValueError("A valued coefficient cannot be redeclared; create an explicit new declaration")
        parameter["value"] = value
    missing = _missing(eq)
    if missing:
        raise ValueError("Missing coefficient values: " + ", ".join(missing))
    eq = with_parameters(eq, [], [])
    inspect_equation(eq, declaration["schema"]["variables"])
    for group in normalization_groups(eq).values():
        norm = np.linalg.norm([eq["parameters"][name]["value"] for name in group["names"]])
        if not np.isclose(norm, group["norm"], rtol=1e-10, atol=0):
            raise ValueError("Bound coefficient values violate the saved native normalization feasible set")
    record, metadata = _formula_prediction_record(declaration, eq)
    return Prediction.bind(record, declaration["schema"], metadata=metadata)


def _formula_prediction_record(declaration, equation):
    """One source/condition projection for binding and saved-data validation."""
    record = {"id": declaration["id"], "kind": "explicit", "equation": equation,
              "variant": "declared_formula", "origin": {"knowledge": "Explicit formula declaration"}}
    supplied_source = declaration.get("source")
    source = supplied_source if isinstance(supplied_source, dict) else {}
    if isinstance(source.get("source_constraints"), dict):
        record["source_constraints"] = deepcopy(source["source_constraints"])
    elif (supplied_source is None or isinstance(supplied_source, dict)) and "source_constraints" not in source and source.get("subject") is None:
        # A direct formula declaration has no separate response requirements.
        # Unknown predictor provenance is never completed to an empty set.
        record["source_constraints"] = {}
    metadata = coefficient_condition_metadata(declaration, {"formula_declaration_sha256": value_digest(declaration)})
    return record, metadata


def bind_formula(source, values, *, run_dir):
    """Bind values strictly and save an ordinary portable Prediction, never fit."""
    declaration = _declaration(source)
    if not isinstance(values, dict):
        raise ValueError("Formula values must be a name-to-value mapping")
    prediction = _prediction(declaration, values)
    directory = Path(run_dir).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "formula.json", declaration, max_bytes=_MAX_FORMULA_BYTES)
    save_prediction(directory / "prediction.json", prediction)
    binding = {"formula_sha256": digest(directory / "formula.json"), "values": values,
               "prediction_sha256": digest(directory / "prediction.json"), "operation": "explicit values; no fitting"}
    write_json(directory / "binding.json", binding)
    write_json(directory / "result.json", {"result_kind": "formula.binding/v1", "outcome": "ok", **binding,
                                           "prediction": "prediction.json", "bound_equation": prediction.equation})
    _manifest(directory, "formula_binding")
    return directory


def _symbol_names(equation, variables):
    """One data-only binding for the exact owner's input/coefficient symbols."""
    names = {v["id"]: "v" + str(i) for i, v in enumerate(variables)}
    parameters = equation["parameters"]
    parameter_symbols = {name: "p" + str(i) for i, name in enumerate(parameters)}

    def symbol(name, active=frozenset()):
        if name in active or name not in parameters:
            raise ValueError("Missing/cyclic shared parameter")
        tied = parameters[name].get("tied_to")
        return symbol(tied, active | {name}) if tied else parameter_symbols[name]

    names.update({name: symbol(name) for name in parameters})
    return names


def _sympy_context(equation, variables):
    import sympy as sp

    names = {name: sp.Symbol(symbol, real=True) for name, symbol in _symbol_names(equation, variables).items()}

    def convert(node):
        if "var" in node:
            return names[node["var"]]
        if "param" in node:
            return names[node["param"]]
        if "const" in node:
            q = Fraction(node["const"])
            return sp.Rational(q.numerator, q.denominator)
        args = [convert(child) for child in node["args"]]
        op = node["op"]
        if op == "add":
            return args[0] + args[1]
        if op == "sub":
            return args[0] - args[1]
        if op == "mul":
            return args[0] * args[1]
        if op == "div":
            return args[0] / args[1]
        if op in {"pow", "pow_int"}:
            return args[0] ** args[1]
        if op == "rootn":
            return sp.real_root(*args)
        if op == "neg":
            return -args[0]
        return {"abs": sp.Abs, **{name: getattr(sp, name) for name in (
            "sqrt", "log", "exp", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh",
            "asinh", "acosh", "atanh")}}[op](*args)

    tree = expanded_equation(equation)
    return convert(tree["ast"]), names, convert


def _exact_coordinate_values(value, schema, definition, coordinates, *, difference=False):
    """Describe an exact witness through the frozen affine map, never Float it."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Exact counterexample values must retain their exact expression strings")
    result = {"working_exact": value if coordinates == "working" else None,
              "public_exact": value if coordinates == "public" else None,
              "working_unit": definition.get("unit"), "public_unit": public_unit(schema, definition),
              "coordinate_role": "difference" if difference else definition.get("coordinate_role"),
              "conversion_reason": None}
    try:
        record = frozen_coordinate(schema, definition)
        if record is None and result["working_unit"] != result["public_unit"]:
            raise ValueError("No frozen public-to-working coordinate map")
        scale = Fraction(record["scale"]) if record else Fraction(1)
        offset = Fraction(record["offset"]) if record and not difference else Fraction(0)
        if scale == 1 and offset == 0:
            result["public_exact" if coordinates == "working" else "working_exact"] = value
            return result
        try:
            exact = Fraction(value)
            converted = str((exact - offset) / scale if coordinates == "working" else exact * scale + offset)
        except ValueError:
            # The exact owner can return finite algebraic/transcendental real
            # expressions. Retain their affine image as an unevaluated exact
            # expression; the reader need not parse or execute that expression.
            converted = (f"(({value}) - ({offset})) / ({scale})" if coordinates == "working" else
                         f"(({value}) * ({scale})) + ({offset})")
        result["public_exact" if coordinates == "working" else "working_exact"] = converted
    except (ValueError, TypeError, ZeroDivisionError) as error:
        result["conversion_reason"] = "Frozen exact affine conversion unavailable; original exact value retained: " + str(error)
    return result


def _counterexample_bindings(witness, declaration, *, right=None, coordinates="working", coefficient_scope,
                             claim, admissibility, fixed_inputs=None, coefficient_symbols=None):
    """Attach names, exact coordinates and existing feasibility to one saved witness."""
    schema = declaration["schema"]
    variables = schema["variables"] if coordinates == "working" else input_variables(schema)
    names = _symbol_names(declaration["equation"], variables)
    ordered = "coordinates" not in witness and all(isinstance(witness.get(side), dict) for side in ("left", "right"))
    points = {side: witness[side] for side in ("left", "right")} if ordered else {"point": witness}
    declarations = {"left": declaration, **({"right": right} if right is not None else {})}
    inputs, coefficients = [], {side: [] for side in declarations}
    for point_name, point in points.items():
        values = dict(point.get("coordinates", {}))
        fixed = {"v" + str(index): str(Fraction(fixed_inputs[variable["column"]]))
                 for index, variable in enumerate(variables) if variable["column"] in (fixed_inputs or {})}
        if any(symbol in values and values[symbol] != value for symbol, value in fixed.items()):
            raise ValueError("Exact counterexample conflicts with a fixed requested input")
        values.update(fixed)
        known = ({"v" + str(index) for index in range(len(variables))} | set(names.values())
                 | set((coefficient_symbols or {}).values()))
        if set(values) - known:
            raise ValueError("Exact counterexample has an unbound input/coefficient symbol")
        for value in values.values():
            if not isinstance(value, str):
                raise ValueError("Exact counterexample coordinates must be rational strings")
            Fraction(value)
        for index, variable in enumerate(variables):
            symbol = "v" + str(index)
            if symbol not in values:
                raise ValueError("Exact counterexample lost a requested input coordinate")
            inputs.append({"point": point_name, "symbol": symbol, "variable_id": variable["id"],
                           "column": variable["column"],
                           **_exact_coordinate_values(values[symbol], schema, variable, coordinates)})
        for side, source in declarations.items():
            parameters = source["equation"]["parameters"]
            side_names = _symbol_names(source["equation"], source["schema"]["variables"])
            for name, parameter in parameters.items():
                independent = name
                while parameters[independent].get("tied_to"):
                    independent = parameters[independent]["tied_to"]
                root = parameters[independent]
                symbol = (coefficient_symbols or names)[independent] if coefficient_scope == "family" else side_names[name]
                exact = (values.get(symbol) if coefficient_scope == "family" and root.get("trainable")
                         else str(Fraction(root["value"])) if "value" in root else None)
                if exact is None:
                    raise ValueError("Exact counterexample lost a declared coefficient state")
                coefficients[side].append({"point": point_name, "symbol": symbol, "name": name,
                    "value_exact": exact, "unit": parameter.get("unit"),
                    "coordinate_role": parameter.get("coordinate_role"),
                    "role": "shared" if parameter.get("tied_to") else "free" if parameter.get("trainable") else "fixed",
                    "tied_to": parameter.get("tied_to")})
    values = {}
    for side in ("left", "right"):
        value = witness.get(side + "_exact") if right is not None else (
            witness[side].get("value_exact") if ordered else witness.get("value_exact") if side == "left" else None)
        if value is not None:
            source = declarations.get(side, declaration)
            values[side] = _exact_coordinate_values(value, source["schema"], source["schema"]["target"], coordinates)
    if "difference_exact" in witness:
        values["difference"] = _exact_coordinate_values(witness["difference_exact"], schema, schema["target"], coordinates,
                                                        difference=True)
    roles = ({"left": "left_formula", "right": "right_formula", "difference": "left_minus_right"} if right is not None else
             {"left": "first_point", "right": "second_point", "difference": "second_minus_first"} if ordered else
             {"left": "formula_value"})
    return {"coordinates": coordinates, "coefficient_coordinates": "Frozen working coefficient coordinates",
            "inputs": inputs, "coefficients": coefficients, "values": values,
            "values_role": {side: roles[side] for side in values},
            "difference_definition": roles.get("difference") if "difference" in values else None,
            "subject_bindings": {side: {key: value for key, value in _formula_binding(source).items()
                                        if key in {"equation_sha256", "schema_sha256"}}
                                 for side, source in declarations.items()},
            "feasibility": {"claim": claim, "requested_input_domain": "satisfied",
                "original_guards": {side: "violated" if witness.get("guards") else "satisfied" for side in declarations},
                "coefficient_admissibility": {side: item["status"] for side, item in admissibility.items()},
                "membership_scope": "Recorded requested-domain input/coefficient state(s); original-guard satisfaction or violation is stated separately. Not every outer-box state, Float execution or observational/physical support"},
            "arithmetic": "Exact real expressions and rational frozen affine maps; no Float approximation introduced"}


def _comparison_counterexamples(entry, declaration, right, *, reading=False):
    """Bind only the comparison owner's actual witnesses, never outer-box proxies."""
    owners = [(entry.get("equality_evidence", {}), declaration, right, "common_domain_equality",
               entry.get("coefficient_admissibility", {}))]
    whole = entry.get("whole_domain_definition", {})
    if not isinstance(whole, dict) or whole and set(whole) != {"left", "right"}:
        raise ValueError("Whole-domain counterexample binding lost its left/right definition claims")
    owners.extend((owner, declaration if side == "left" else right, None, "whole_comparison_domain_definition",
                   {"left": entry.get("coefficient_admissibility", {}).get(side, {})})
                  for side, owner in whole.items())
    for owner, left, other, claim, admissibility in owners:
        if not isinstance(owner, dict):
            raise ValueError("Exact counterexample binding needs its original owner evidence")
        witness = owner.get("counterexample")
        if witness is None:
            continue
        binding = _counterexample_bindings(witness, left, right=other, coefficient_scope=entry["coefficient_scope"],
            claim=claim, admissibility=admissibility,
            coefficient_symbols=_symbol_names(declaration["equation"], declaration["schema"]["variables"]))
        if reading:
            if witness.get("bindings") != binding:
                raise ValueError("Exact counterexample binding differs from its frozen subjects/coordinates")
        else:
            witness["bindings"] = binding


def _property_counterexample(answer, declaration, *, reading=False):
    witness = answer.get("counterexample")
    if witness is None:
        return
    binding = _counterexample_bindings(witness, declaration, coordinates="public",
        coefficient_scope=answer["coefficient_scope"], claim="requested_real_property",
        admissibility={"left": answer["coefficient_admissibility"]}, fixed_inputs=answer["request"].get("at"))
    if reading:
        if witness.get("bindings") != binding:
            raise ValueError("Exact property counterexample binding differs from its frozen subject/coordinates")
    else:
        witness["bindings"] = binding


def _from_sympy(expression, symbols, parameter_names):
    import sympy as sp

    reverse = {symbol: name for name, symbol in symbols.items()}
    if expression in reverse:
        name = reverse[expression]
        return {"param" if name in parameter_names else "var": name}
    if isinstance(expression, sp.Integer):
        return {"const": int(expression)}
    if isinstance(expression, sp.Rational):
        value = float(expression)
        if np.isfinite(value) and Fraction(value) == Fraction(int(expression.p), int(expression.q)):
            return {"const": value}
        return {"op": "div", "args": [{"const": int(expression.p)}, {"const": int(expression.q)}]}
    if isinstance(expression, (sp.Add, sp.Mul)):
        op = "add" if isinstance(expression, sp.Add) else "mul"
        return reduce(lambda a, b: {"op": op, "args": [a, b]},
                      [_from_sympy(v, symbols, parameter_names) for v in expression.args])
    if isinstance(expression, sp.Pow):
        base, exponent = expression.args
        if exponent == sp.Rational(1, 2):
            return {"op": "sqrt", "args": [_from_sympy(base, symbols, parameter_names)]}
        op = "pow_int" if exponent.is_Integer and abs(exponent) <= 8 else "pow"
        return {"op": op, "args": [_from_sympy(base, symbols, parameter_names),
                                      _from_sympy(exponent, symbols, parameter_names)]}
    unary = {getattr(sp, name): name for name in ("sqrt", "log", "exp", "sin", "cos", "tan", "asin", "acos", "atan",
                                                 "sinh", "cosh", "tanh", "asinh", "acosh", "atanh")}
    unary[sp.Abs] = "abs"
    if expression.func in unary and len(expression.args) == 1:
        return {"op": unary[expression.func], "args": [_from_sympy(expression.args[0], symbols, parameter_names)]}
    raise NotImplementedError(f"Transformed expression cannot use the portable real AST: {expression.func}")


def formula_guards(equation):
    """Capture original real operator conditions before any symbolic rewriting."""
    tree = expanded_equation(equation)
    guards = deepcopy(tree.get("guards", []))

    def visit(node, path):
        for i, child in enumerate(node.get("args", [])):
            visit(child, [*path, i])
        spec = operand_guard(node)
        if node.get("op") == "tan":
            guards.append({"expression": {"op": "cos", "args": deepcopy(node["args"])},
                           "relation": "nonzero", "lower": 0., "upper": None,
                           "origin": {"equation_sha256": value_digest(equation), "operator_path": path,
                                      "operator": "tan", "meaning": "Original real tangent domain; cos(argument) is nonzero"}})
        if spec is not None:
            index, relation, low, high = spec
            guards.append({"expression": deepcopy(node if index is None else node["args"][index]),
                           "relation": relation, "lower": low, "upper": high,
                           "origin": {"equation_sha256": value_digest(equation), "operator_path": path,
                                      "operator": node["op"]}})

    for index, guard in enumerate(list(guards)):
        if guard["relation"] != "quantity":
            visit(guard["expression"], ["guards", index])
    visit(tree["ast"], [])
    guards.append({"expression": deepcopy(tree["ast"]), "relation": "quantity",
                   "origin": {"equation_sha256": value_digest(equation), "meaning": "Original whole-expression quantity constraints only; never numerically executed"}})
    unique = {}
    for guard in guards:
        unique.setdefault(value_digest({k: v for k, v in guard.items() if k != "origin"}), guard)
    return list(unique.values())


def _parts(equation, variables, target=None):
    """Stable syntactic component descriptors shared with equation and term views."""
    tree, entries = expanded_equation(equation), []
    fingerprint = value_digest(equation)

    def flatten(node, path, sign=1):
        if node.get("op") in {"add", "sub"}:
            flatten(node["args"][0], [*path, 0], sign)
            flatten(node["args"][1], [*path, 1], sign * (-1 if node["op"] == "sub" else 1))
        else:
            entries.append((node, path, sign, "additive_term"))

    flatten(tree["ast"], [])
    if len(entries) == 1:
        if tree["ast"].get("op") == "div":
            entries = [(n, [i], 1, role) for i, (n, role) in enumerate(zip(tree["ast"]["args"],
                                                                                   ("numerator", "denominator"), strict=True))]
        else:
            entries = [(tree["ast"], [], 1, "whole")]
    result = []
    for index, (node, path, sign, role) in enumerate(entries):
        part = {"schema_version": 3, "ast": deepcopy(node if sign == 1 else {"op": "neg", "args": [node]}),
                "parameters": deepcopy(tree["parameters"]), "arithmetic": tree.get("arithmetic", "strict_real")}
        evidence = infer_quantity_unit(tree, variables, target, node) if target is not None else {}
        result.append({"id": "part-" + value_digest([fingerprint, path, role])[:16], "ast_path": path,
                       "sign": sign, "role": role, "working_equation_sha256": fingerprint,
                       "name": role if role in {"numerator", "denominator"} else f"term{index + 1}",
                       "equation": part, "formula": equation_text(part, variables, parameter_names=True),
                       "unit": evidence.get("unit"), "unit_evidence": evidence})
    return result


def _mapped_equation(declaration, request):
    """Executable definitions retain the original independent coefficient set."""
    equation, variables = declaration["equation"], declaration["schema"]["variables"]
    definitions = request.get("definitions")
    if (not isinstance(definitions, dict) or not definitions or "expression" not in request
            or request.keys() - {"definitions", "expression", "inverse"}):
        raise ValueError("Reparameterization needs definitions and expression; new independent coordinates need a separate feasible-set declaration")
    if set(definitions) & ({v["column"] for v in variables} | equation["parameters"].keys()):
        raise ValueError("Mapped names conflict with original coefficient/input identities")
    placeholders = {**deepcopy(equation["parameters"]), **{
        name: {"trainable": False, "unit": None, "bounds": [None, None]} for name in definitions}}
    parsed_variables = [{**v, "id": v["column"]} for v in variables]
    ids = {v["column"]: v["id"] for v in variables}

    def replace(node):
        if node.get("param") in definitions:
            return {"ref": node["param"]}
        if "var" in node:
            return {"var": ids[node["var"]]}
        return {**node, "args": [replace(c) for c in node["args"]]} if "args" in node else node

    def parse(text):
        return replace(parse_formula_expression(text, parsed_variables, parameters=placeholders)["ast"])

    new = {"schema_version": 3, "ast": parse(request["expression"]),
           "definitions": {name: parse(value) for name, value in definitions.items()},
           "parameters": deepcopy(equation["parameters"]), "guards": formula_guards(equation),
           "arithmetic": equation.get("arithmetic", "strict_real")}
    inspect_formula(new, variables)
    import sympy as sp

    before, _, _ = _sympy_context(equation, variables)
    after, _, _ = _sympy_context(new, variables)
    if sp.cancel(before - after) != 0:
        raise ValueError("Mapped definitions do not establish the same real-valued function")
    new["guards"] = formula_guards(new)
    return new


def _scaled_equation(declaration, request):
    """Internal nondimensional coordinates; external physical quantities stay fixed."""
    import sympy as sp

    equation, schema = declaration["equation"], declaration["schema"]
    if not isinstance(request, dict) or request.keys() - {"inputs", "target"}:
        raise ValueError("Scales contains inputs and optional target")
    supplied = request.get("inputs", {})
    columns = {v["column"]: v for v in schema["variables"]}
    if not isinstance(supplied, dict) or not set(supplied) <= columns.keys():
        raise ValueError("Reference scales must name existing working inputs")
    new = deepcopy(equation)
    definitions, refs, scale_names = {}, {}, {}
    declarations = {}

    def scale(name, spec, unit):
        if not isinstance(spec, dict) or set(spec) - {"value", "unit", "source"} or not {"value", "unit"} <= spec.keys():
            raise ValueError("Every reference scale needs value and unit")
        value = spec["value"]
        if unit is None or spec["unit"] is None:
            raise ValueError("Reference scales need established quantities/units")
        if type(value) not in {int, float} or not np.isfinite(value) or value == 0:
            raise ValueError("Reference scales must be finite and nonzero")
        a, _ = quantity_conversion(spec["unit"], unit, "difference")
        value = float(apply_coordinate(value, a))
        parameter = "scale_" + name
        if parameter in new["parameters"]:
            raise ValueError("Reference scale name conflicts with a saved coefficient")
        new["parameters"][parameter] = {"value": value, "unit": unit, "trainable": False,
                                         "bounds": [None, None], "origin": "explicit_reference_scale",
                                         "source": spec.get("source", "user declaration")}
        declarations[parameter] = deepcopy(new["parameters"][parameter])
        return parameter

    for column, spec in supplied.items():
        variable = columns[column]
        parameter = scale(variable["id"], spec, variable.get("unit"))
        name = "u_" + variable["id"]
        definitions[name] = {"op": "div", "args": [{"var": variable["id"]}, {"param": parameter}]}
        refs[name] = {"id": name, "column": name, "unit": "1"}
        scale_names[variable["id"]] = (name, parameter)
    target_parameter = scale("target", request["target"], schema["target"].get("unit")) if "target" in request else None
    expression, symbols, _ = _sympy_context(new, schema["variables"])
    u_symbols = {name: sp.Symbol("u" + str(i), real=True) for i, name in enumerate(refs)}
    transformed = expression.xreplace({symbols[key]: symbols[p] * u_symbols[u]
                                       for key, (u, p) in scale_names.items()})
    dimensionless = transformed / symbols[target_parameter] if target_parameter else transformed
    ast = _from_sympy(dimensionless, {**symbols, **u_symbols}, new["parameters"])

    def replace(node):
        if node.get("var") in refs:
            return {"ref": node["var"]}
        return {**node, "args": [replace(child) for child in node["args"]]} if "args" in node else node

    ast = replace(ast)
    if target_parameter:
        ast = {"op": "mul", "args": [{"param": target_parameter}, ast]}
    def references(node):
        return ({node["ref"]} if "ref" in node else set()) | set().union(*(references(c) for c in node.get("args", [])))
    definitions = {name: node for name, node in definitions.items() if name in references(ast)}
    new = {**new, "ast": ast, "definitions": definitions, "guards": formula_guards(equation)}
    for parameter in declarations:
        new["guards"].append({"expression": {"param": parameter}, "relation": "nonzero", "lower": 0,
                              "origin": "explicit nondimensional reference"})
    inspect_formula(new, schema["variables"])
    return new, {"expression": str(dimensionless), "reference_scales": declarations,
                 "definitions": definitions, "scope": "Internal coordinates only; original independent coefficients, public inputs, physical target and loss unchanged"}


def _reduced_equation(declaration, request):
    """A declared restriction is an independent candidate, never automatic pruning."""
    if not isinstance(request, dict) or set(request) - {"id", "remove_parts", "fix_parameters", "reason"}:
        raise ValueError("Reduction declares id, remove_parts and/or fix_parameters")
    if not isinstance(request.get("id"), str) or not request["id"].strip():
        raise ValueError("Reduction needs an explicit nonempty id")
    equation, schema = declaration["equation"], declaration["schema"]
    removed = request.get("remove_parts", [])
    fixed = request.get("fix_parameters", {})
    if not isinstance(removed, list) or len(set(removed)) != len(removed) or not isinstance(fixed, dict) or not (removed or fixed):
        raise ValueError("Reduction needs unique part IDs and/or independent coefficient fixes")
    parts = _parts(equation, schema["variables"], schema["target"])
    by_id = {p["id"]: p for p in parts}
    if not set(removed) <= by_id.keys() or any(by_id[key]["role"] not in {"additive_term", "whole"} for key in removed):
        raise ValueError("Only exact saved additive/whole part IDs can be removed; rational operands cannot be dropped")
    new = deepcopy(equation)
    if removed:
        nodes = [p["equation"]["ast"] for p in parts if p["id"] not in removed]
        new["ast"] = reduce(lambda a, b: {"op": "add", "args": [a, b]}, nodes) if nodes else {"const": 0}
        new.pop("definitions", None)
    independent = set(free_parameter_names(equation))
    for name, declaration_value in fixed.items():
        if name not in independent or new["parameters"][name].get("tied_to"):
            raise ValueError("Only independent free coefficients may be fixed by a reduction")
        parameter = new["parameters"][name]
        value = declaration_value
        if isinstance(value, dict):
            if set(value) != {"value", "unit"}:
                raise ValueError("Coefficient fix contains value and unit")
            scale, shift = quantity_conversion(value["unit"], parameter.get("unit"), parameter_coordinate_role(new["parameters"], name))
            value = float(apply_coordinate(value["value"], scale, shift))
        if type(value) not in (int, float) or not np.isfinite(value):
            raise ValueError("Fixed reduction coefficients must be finite")
        low, high = parameter.get("bounds", [None, None])
        if low is not None and value < low or high is not None and value > high:
            raise ValueError("Reduction coefficient fix is outside original bounds")
        parameter.update(value=value, trainable=False)
    new["guards"] = formula_guards(equation)
    for group in normalization_groups(new).values():
        locked = [new["parameters"][name] for name in group["names"]
                  if not new["parameters"][name].get("trainable") and not new["parameters"][name].get("tied_to")
                  and "value" in new["parameters"][name]]
        if np.linalg.norm([p["value"] for p in locked]) > group["norm"] * (1 + 1e-10):
            raise ValueError("Reduction has no feasible original normalization sphere")
    inspect_formula(new, schema["variables"])
    return new, {"removed_parts": deepcopy([by_id[key] for key in removed]), "fixed_parameters": deepcopy(fixed),
                 "parent_equation_sha256": value_digest(equation),
                 "scope": "Explicit restricted model; not algebraic equivalence or evidence of negligible terms. Original guards and coefficient feasible constraints retained; fit/Selection comparison are separate"}


def _path_inputs(schema, options):
    """Validate public input requests independently of coefficient values."""
    from .equation_evaluation.backends.interpretation import _paths
    from .equation_evaluation.numerical import public_points

    if not isinstance(options.get("paths", []), list):
        raise ValueError("Formula paths must be an explicit list")
    context = {**schema, "formula_context_sha256": value_digest(schema)}
    reference = None
    if options.get("reference") is not None:
        columns = [v["column"] for v in input_variables(schema)]
        if set(options["reference"]) != set(columns):
            raise ValueError("Reference must name every public input")
        reference, _ = public_points([[options["reference"][c] for c in columns]], schema)
    return context, reference, _paths(context, options, schema)


def _sample_paths(declaration, prediction, options):
    from .equation_evaluation.backends.interpretation import add_path_rates, sample_parts
    from .equation_evaluation.numerical import path_secants, public_prediction

    schema = prediction.schema
    context, reference, inputs = _path_inputs(schema, options)
    paths = []
    for index, (spec, X) in enumerate(inputs):
        public, valid, working, input_valid, whole = public_prediction(prediction.record, X, schema)
        unit = public_unit(schema, schema["target"])
        terms, scope, reconstruction = sample_parts(prediction.equation, prediction.record, context, X,
                                                     [f"query:{i}" for i in range(len(X))], schema, reference,
                                                     partition="explicit_path")
        path = {**spec, "outcome": "ok", "request_index": index, "request": deepcopy(options["paths"][index]),
                "prediction": _clean(public.tolist()), "valid": valid.tolist(), "unit": unit,
                "input_valid": input_valid.tolist(), "whole_prediction_valid": whole.tolist(),
                "working_prediction": _clean(working.tolist()), "working_valid": whole.tolist(),
                "working_unit": schema["target"].get("unit"), "coverage": float(valid.mean()),
                "working_coordinate_role": schema["target"].get("coordinate_role"),
                "output_schema_sha256": value_digest({key: schema.get(key) for key in ("target", "unit_coordinates", "public_units")}),
                "output_conversion": "Frozen target map applied once; signed differences omit the origin",
                "invalid_reason": [None if ok else spec["input_invalid_reason"][i] or (
                    "Outside candidate input domain" if not input_valid[i] else
                    "Prediction cannot be represented in public unit" if whole[i] else "Undefined or outside target domain")
                    for i, ok in enumerate(valid)],
                "terms": terms, "decomposition_scope": scope, "term_sum_check": reconstruction,
                "secants": path_secants(working, valid, spec["steps"], schema=schema,
                                         unit=f"{unit}/{spec['path_unit']}" if unit and spec["path_unit"] else None)}
        add_path_rates(prediction.record, X, spec, schema, path)
        paths.append(path)
    return paths


def _surface_inputs(schema, requested):
    """Validate and map grids without evaluating an unvalued formula."""
    from .equation_evaluation.numerical import public_points

    if not isinstance(requested, list):
        raise ValueError("Formula surfaces must be an explicit list")
    variables = input_variables(schema)
    columns = [v["column"] for v in variables]
    definitions = {v["column"]: v for v in variables}
    units = {v["column"]: public_unit(schema, v) for v in variables}
    output, identifiers = [], set()
    for request in requested:
        if not isinstance(request, dict) or set(request) - {"id", "axes", "at", "reference", "scope", "derivatives"}:
            raise ValueError("Surface contains id, two axes, at and optional reference, scope and derivatives")
        identifier = request.get("id")
        if not isinstance(identifier, str) or not identifier.strip() or identifier in identifiers:
            raise ValueError("Surface IDs must be unique nonempty strings")
        identifiers.add(identifier)
        if set(request.get("at", {})) != set(columns) or not np.isfinite(list(request["at"].values())).all():
            raise ValueError("Surface at explicitly fixes every public input")
        axes = []
        for axis in request.get("axes", []):
            if set(axis) != {"column", "values", "unit"} or axis["column"] not in columns:
                raise ValueError("Surface axis declares a public column, values and unit")
            values = np.asarray(axis["values"], dtype=float)
            if values.ndim != 1 or not 2 <= len(values) <= 101 or not np.isfinite(values).all() or not (np.diff(values) > 0).all():
                raise ValueError("Surface axes need2..101 increasing finite values")
            column = axis["column"]
            scale, shift = quantity_conversion(axis["unit"], units[column], definitions[column].get("coordinate_role"))
            values = apply_coordinate(values, scale, shift)
            axes.append({"column": column, "values": values.tolist(), "unit": units[column], "request": deepcopy(axis)})
        if len(axes) != 2 or axes[0]["column"] == axes[1]["column"]:
            raise ValueError("A surface needs two distinct explicit axes")
        axis_columns = {a["column"] for a in axes}
        derivatives = request.get("derivatives", [])
        if "derivatives" in request and (not isinstance(derivatives, list) or not derivatives or any(
                not isinstance(order, list) or len(order) not in (1, 2)
                or any(not isinstance(name, str) or name not in axis_columns for name in order) for order in derivatives)
                or len({tuple(order) for order in derivatives}) != len(derivatives)):
            raise ValueError("Surface derivatives list unique first- or second-order coordinate sequences of the two axes")
        points = np.asarray([[request["at"][c] for c in columns]
                             for _ in range(len(axes[0]["values"]) * len(axes[1]["values"]))], dtype=float)
        indices = [columns.index(a["column"]) for a in axes]
        first, second = np.meshgrid(axes[0]["values"], axes[1]["values"], indexing="xy")
        points[:, indices[0]], points[:, indices[1]] = first.ravel(), second.ravel()
        X, evidence = public_points(points, schema)
        if "reference" in request:
            reference = request["reference"]
            if not isinstance(reference, dict) or set(reference) != {a["column"] for a in axes} or not np.isfinite(list(reference.values())).all():
                raise ValueError("Interaction reference fixes both axes in their public units")
        identity = {"schema_sha256": value_digest(schema), "axes": [{k: v for k, v in a.items() if k != "request"} for a in axes], "at": request["at"],
                    "source_points": points.tolist(), "reference": request.get("reference")}
        surface = {"id": identifier, "axes": axes, "at": deepcopy(request["at"]), **evidence,
                   "surface_identity": value_digest(identity), "source_columns": columns, "source_points": points.tolist(),
                   "input_units": units, "grid_shape": [len(axes[1]["values"]), len(axes[0]["values"])],
                   "unit": public_unit(schema, schema["target"]), "working_unit": schema["target"].get("unit"),
                   "working_coordinate_role": schema["target"].get("coordinate_role"),
                   "output_schema_sha256": value_digest({key: schema.get(key) for key in ("target", "unit_coordinates", "public_units")}),
                   "scope": request.get("scope", "Explicit conditional input grid; domain checked, observational support and causal effects unverified")}
        output.append((surface, X, points, indices, request))
    return output


def _sample_surfaces(record, schema, prepared):
    """Frozen response, analytic derivatives and optional four-point contrasts on one grid."""
    from .equation_evaluation.numerical import analytic_partials, public_points, public_prediction

    output = []
    for index, (template, X, points, indices, request) in enumerate(prepared):
        surface = deepcopy(template)
        public, valid, working, input_valid, whole = public_prediction(record, X, schema)
        surface.update(outcome="ok", request_index=index, request=deepcopy(request),
                       prediction=_clean(public.tolist()), valid=valid.tolist(),
                       working_prediction=_clean(working.tolist()), working_valid=whole.tolist(),
                       input_valid=input_valid.tolist(), whole_prediction_valid=whole.tolist())
        if "derivatives" in request:
            surface["derivatives"] = analytic_partials(record, X, surface, request["derivatives"])
        if "reference" in request:
            reference, axes = request["reference"], surface["axes"]
            batches = [points.copy() for _ in range(3)]
            batches[0][:, indices[0]] = reference[axes[0]["column"]]
            batches[1][:, indices[1]] = reference[axes[1]["column"]]
            batches[2][:, indices[0]] = reference[axes[0]["column"]]
            batches[2][:, indices[1]] = reference[axes[1]["column"]]
            operands = [(public, valid, working, input_valid, whole)]
            for batch in batches:
                mapped, _ = public_points(batch, schema)
                operands.append(public_prediction(record, mapped, schema))
            keep = np.logical_and.reduce([v[1] for v in operands])
            with np.errstate(all="ignore"):
                difference = (operands[0][2] - operands[1][2]) - (operands[2][2] - operands[3][2])
            keep &= np.isfinite(difference)
            published = np.full(len(points), np.nan)
            for i in np.flatnonzero(keep):
                try:
                    published[i] = output_difference(difference[i], schema)
                except ValueError:
                    pass
            keep &= np.isfinite(published)
            surface["interaction"] = {
                "reference": deepcopy(reference), "values": _clean(published.tolist()), "valid": keep.tolist(),
                "working_values": _clean(difference.tolist()), "unit": surface["unit"],
                "operands": [{"label": label, "source_points": batch.tolist(),
                              "prediction": _clean(data[0].tolist()), "valid": data[1].tolist(),
                              "working_prediction": _clean(data[2].tolist()), "working_valid": data[4].tolist(),
                              "input_valid": data[3].tolist()}
                             for label, batch, data in zip(("f(x,z)", "f(x0,z)", "f(x,z0)", "f(x0,z0)"),
                                                           [points, *batches], operands, strict=True)],
                "meaning": "f(x,z)-f(x0,z)-f(x,z0)+f(x0,z0); finite conditional contrast, not a mixed derivative or causal interaction",
            }
        output.append(surface)
    return output


def coefficient_condition_metadata(record, metadata=None):
    """Carry only the existing flat coefficient conditions across input reuse.

    Bundle import stores its original metadata in record.origin.metadata. A
    new Study may supply its own application, so distinct inherited applications
    are retained explicitly instead of overwriting either source's conditions.
    No paths are opened and no arbitrary provenance history is traversed.
    """
    sources = []
    for key in ("origin", "source"):
        container = record.get(key)
        if isinstance(container, dict) and "metadata" in container:
            if not isinstance(container["metadata"], dict):
                raise ValueError("Frozen coefficient-condition metadata must be an object")
            sources.append(container["metadata"])
    if metadata is not None:
        if not isinstance(metadata, dict):
            raise ValueError("Coefficient-condition metadata must be an object")
        sources.append(metadata)
    result = {key: deepcopy(value) for key, value in (metadata or {}).items()}
    applications, seen = [], set()
    for item in sources:
        inherited = item.get("inherited_constraint_applications", [])
        if not isinstance(inherited, list):
            raise ValueError("Inherited coefficient applications must be an explicit list")
        candidates = [*inherited]
        if "constraint_application" in item:
            candidates.append(item["constraint_application"])
            result["constraint_application"] = deepcopy(item["constraint_application"])
        if "requirements" in item:
            result["requirements"] = deepcopy(item["requirements"])
            requirements = item["requirements"]
            if isinstance(requirements, dict) and "required_responses" in requirements:
                # Stored requirements are canonical, unlike a Study's raw
                # public ``additional`` declaration.
                candidates.append({"discovery_constraints": requirements["required_responses"]})
            elif not isinstance(requirements, dict):
                candidates.append(None)
        for application in candidates:
            if not isinstance(application, dict) and application is not None:
                raise ValueError("Frozen coefficient application must be an object or explicit unknown")
            fingerprint = value_digest(application)
            if fingerprint not in seen:
                seen.add(fingerprint)
                applications.append(deepcopy(application))
    current = value_digest(result["constraint_application"]) if "constraint_application" in result else None
    inherited = [application for application in applications if value_digest(application) != current]
    if inherited or any("inherited_constraint_applications" in item for item in sources):
        result["inherited_constraint_applications"] = inherited
    equation = record.get("equation")
    if isinstance(equation, dict):
        from .equation_output import condition_text

        rows = coefficient_conditions(equation)
        schema = record.get("applicable_schema") or record.get("schema") or {}
        variables = schema.get("variables", [])
        for guard in formula_guards(equation):
            if guard["relation"] == "quantity":
                continue
            inputs = _node_references(guard["expression"], "var")
            operand = equation_text({**expanded_equation(equation), "ast": guard["expression"]}, variables, parameter_names=True)
            rows.append({"kind": "input_guard" if inputs else "coefficient_guard",
                         "text": condition_text({**guard, "formula": operand}),
                         "scope": "original_real_execution" if inputs else "declared_family",
                         "coordinate_scope": "Frozen working input/coefficient coordinates" if inputs else "Frozen working coefficient coordinates",
                         "parameter_names": sorted(_node_references(guard["expression"], "param")),
                         "units": {name: parameter.get("unit") for name, parameter in equation["parameters"].items()
                                   if name in _node_references(guard["expression"], "param")},
                         "guard": deepcopy(guard)})
        result["coefficient_condition_rows"] = rows
    return result


def _additional_coefficient_conditions(record, schema, context=None, *, finite_values=False):
    """Retain unresolved original admissibility instead of replacing it by a box."""
    context = context or {}
    source = record.get("source") if isinstance(record.get("source"), dict) else {}
    declarations = [((context.get("requirements") or {}).get("required_responses", {}), False)]
    application = context.get("constraint_application") or {}
    declarations.extend([(application.get("discovery_constraints", {}), False), (application.get("additional", {}), True),
                         (record.get("source_constraints", {}), False), (source.get("source_constraints", {}), False)])
    metadata = coefficient_condition_metadata(record)
    applications = list(metadata.get("inherited_constraint_applications", []))
    if "constraint_application" in metadata:
        applications.append(metadata["constraint_application"])
    for application in applications:
        if isinstance(application, dict):
            declarations.extend([(application.get("discovery_constraints", {}), False), (application.get("additional", {}), True)])
        else:
            declarations.append((None, False))
    answer = {"status": "proved", "conditions": deepcopy([item for item, _ in declarations]),
              "target_support": deepcopy(schema["target"].get("domain")),
              "scope": "Original additional coefficient admissibility; no observation or Float fit certifies exact-real membership"}
    if source.get("subject") is not None and source.get("source_constraints") is None:
        return {**answer, "status": "unknown", "reason": "Saved predictor provenance does not establish its complete original coefficient admissibility conditions"}
    compiled = []
    for index, (condition, public) in enumerate(declarations):
        if not isinstance(condition, dict):
            return {**answer, "status": "unknown", "reason": "The source's complete additional coefficient conditions are not available as a frozen declaration"}
        enforcement = condition.get("enforcement", condition.get("response_enforcement", "hard"))
        bounds = condition.get("bounds", condition.get("response_bounds", [None, None])) or [None, None]
        checks = condition.get("checks", condition.get("response_checks", []))
        if enforcement != "soft" and (any(value is not None for value in bounds) or checks):
            points = condition.get("points", condition.get("probes", []))
            if not finite_values or checks or not points or enforcement not in {None, "hard", "post_filter"}:
                return {**answer, "status": "unknown", "reason": "Additional response conditions restrict the family; exact full-family membership/nonemptiness is not established"}
            compiled.append({"condition_index": index, "points": deepcopy(points), "bounds": deepcopy(bounds),
                             "public_coordinates": public})
        elif finite_values and enforcement != "soft" and condition.get("points", condition.get("probes", [])):
            compiled.append({"condition_index": index, "points": deepcopy(condition.get("points", condition.get("probes"))),
                             "bounds": deepcopy(bounds), "public_coordinates": public})
    if any(value is not None for value in (schema["target"].get("domain") or [])):
        return {**answer, "status": "unknown", "reason": "Target support may restrict the joint family; exact full-family membership/nonemptiness is not established"}
    return {**answer, **({"finite_value_conditions": compiled} if finite_values else {}),
            "reason": ("Finite value conditions retained for exact coefficient substitution; nonemptiness remains to be established"
                       if compiled else "No unresolved additional hard/filter response or target-support restriction")}


def _finite_value_coefficient_guards(original, schema, conditions, symbols, convert, variables):
    """Substitute only frozen finite value conditions, retaining every operand guard.

    Prepared requirements/source constraints use canonical pre-chart inputs;
    Study ``additional`` declarations use frozen public input/output maps.
    No numerical fit, derivative stencil, target-support quantifier or chart is
    interpreted as an exact coefficient constraint here.
    """
    from .symbolic_analysis import rational

    columns = {variable["column"]: variable for variable in variables}
    expression, _, _ = _sympy_context(original, schema["variables"])
    operands = []
    for condition in conditions:
        bounds = condition["bounds"]
        if (not isinstance(bounds, list) or len(bounds) != 2
                or any(value is not None and (type(value) not in (int, float) or not np.isfinite(value)) for value in bounds)):
            raise ValueError("Finite value conditions require finite declared response bounds")
        limits = [None if value is None else rational(value) for value in bounds]
        if condition["public_coordinates"]:
            target_map = frozen_coordinate(schema, schema["target"])
            a, b = (target_map["scale"], target_map["offset"]) if target_map else quantity_conversion(
                public_unit(schema, schema["target"]), schema["target"].get("unit"), schema["target"].get("coordinate_role"))
            limits = [None if value is None else rational(a) * value + rational(b) for value in limits]
            if a < 0:
                limits.reverse()
        for index, point in enumerate(condition["points"]):
            if (not isinstance(point, dict) or set(point) != set(columns)
                    or any(type(value) not in (int, float) or not np.isfinite(value) for value in point.values())):
                raise ValueError("Finite value conditions require every canonical/public input at each point")
            substituted = {}
            for column, variable in columns.items():
                value = rational(point[column])
                if condition["public_coordinates"]:
                    coordinate = frozen_coordinate(schema, variable)
                    a, b = (coordinate["scale"], coordinate["offset"]) if coordinate else quantity_conversion(
                        public_unit(schema, variable), variable.get("unit"), variable.get("coordinate_role"))
                    value = rational(a) * value + rational(b)
                low, high = variable.get("domain") or [None, None]
                if (low is not None and value < rational(low)) or (high is not None and value > rational(high)):
                    raise ValueError("Finite value condition is outside the original axis applicability")
                substituted[symbols[variable["id"]]] = value
            origin = {"condition_index": condition["condition_index"], "point_index": index,
                      "point_working_exact": {column: str(substituted[symbols[v["id"]]]) for column, v in columns.items()},
                      "meaning": "Exact finite value restriction; not a fit observation or a global response guarantee"}
            guards = [(guard, convert(guard["expression"]).subs(substituted)) for guard in formula_guards(original)
                      if guard["relation"] != "quantity"]
            value = expression.subs(substituted)
            guards.extend([({"relation": "finite"}, value),
                           ({"relation": "closed", "lower": None if limits[0] is None else str(limits[0]),
                             "upper": None if limits[1] is None else str(limits[1])}, value)])
            for guard, operand in guards:
                retained = {**deepcopy(guard), "expression": _from_sympy(operand, symbols, original["parameters"]),
                            "finite_value_origin": origin}
                operands.append((retained, operand))
    return operands


def _node_references(node, key):
    """Syntactic dependencies survive algebraic cancellation of an operand."""
    return ({node[key]} if key in node else set()).union(
        *(_node_references(child, key) for child in node.get("args", [])))


def _coefficient_admissibility(declaration, *, family):
    """A bounded exact check, shared by property and equivalence owners.

    A box proof can be sufficient on a constrained subset, but box witnesses
    cannot certify membership or nonemptiness of that subset. Unsupported
    restrictions remain explicit; this is not a feasibility solver.
    """
    import sympy as sp

    from .symbolic_analysis import exact_zero, guard_relation, rational

    original, schema = declaration["equation"], declaration["schema"]
    result = _additional_coefficient_conditions(declaration, schema)
    result = {**result, "coefficient_scope": "family" if family else "fixed", "nonempty_status": "unknown"}
    if result["status"] != "proved":
        return result
    names = [name for name, p in original["parameters"].items() if not p.get("tied_to")]
    free = [name for name in names if original["parameters"][name].get("trainable")]
    if any("value" not in original["parameters"][name] for name in names
           if not family or name not in free):
        return {**result, "status": "unknown", "reason": "A required fixed coefficient value is not declared"}
    try:
        limits = dict(zip(free, free_parameter_bounds(original, free), strict=True))
    except ValueError as error:
        return {**result, "status": "unknown", "reason": "Coefficient bounds could not be established: " + str(error),
                "declared_bounds": {name: {"bounds": deepcopy(parameter.get("bounds")),
                    "tied_to": parameter.get("tied_to"), "unit": parameter.get("unit")}
                    for name, parameter in original["parameters"].items()}}
    result = {**result, "coefficient_bounds": deepcopy(limits),
              "coefficient_units": {name: parameter.get("unit") for name, parameter in original["parameters"].items()}}
    _, symbols, convert = _sympy_context(original, schema["variables"])
    substitutions = {symbols[name]: rational(original["parameters"][name]["value"]) for name in names
                     if not family or name not in free}
    if not family:
        for name, parameter in original["parameters"].items():
            value = symbols[name].subs(substitutions)
            low, high = parameter.get("bounds") or [None, None]
            if ((low is not None and sp.Ge(value, rational(low)) is not sp.true)
                    or (high is not None and sp.Le(value, rational(high)) is not sp.true)):
                return {**result, "status": "refuted", "nonempty_status": "refuted", "reason": "Supplied coefficient state violates a declared independent/shared bound",
                        "declared_bounds": {name: {"bounds": deepcopy(parameter.get("bounds")),
                            "tied_to": parameter.get("tied_to"), "unit": parameter.get("unit")}}}
    for group_name, group in normalization_groups(original).items():
        if family:
            return {**result, "status": "unknown", "reason": "Normalized family membership/nonemptiness is not certified by its outer coefficient box",
                    "normalization_groups": {group_name: deepcopy(group)}}
        residual = sum(symbols[name].subs(substitutions) ** 2 for name in group["names"]) - rational(group["norm"]) ** 2
        if exact_zero(residual)[0] is not True:
            return {**result, "status": "unknown", "reason": "Stored coefficient state has no exact-real normalization certificate; numerical acceptance is separate",
                    "normalization_groups": {group_name: deepcopy(group)}}
    free_symbols = {symbols[name] for name in free}
    input_conditions = []
    for guard in formula_guards(original):
        if guard["relation"] == "quantity":
            continue
        parameters = _node_references(guard["expression"], "param")
        if not parameters:
            # A constant/input guard belongs to the function's real-domain
            # question, even when its operand simplifies to zero (x-x).
            continue
        if _node_references(guard["expression"], "var"):
            if family and any(symbols[name] in free_symbols for name in parameters):
                input_conditions.append(deepcopy(guard))
            continue
        operand = convert(guard["expression"]).subs(substitutions)
        coefficient_symbols = operand.free_symbols
        if family and coefficient_symbols:
            return {**result, "status": "unknown", "reason": "Coefficient-only original guards restrict the family; outer-box membership/nonemptiness is insufficient",
                    "coefficient_conditions": [deepcopy(guard)]}
        relation = guard_relation(guard, operand)
        if relation is sp.false:
            return {**result, "status": "refuted", "nonempty_status": "refuted", "reason": "Supplied coefficient state violates an original coefficient-only guard",
                    "coefficient_conditions": [deepcopy(guard)]}
        if relation is not sp.true:
            return {**result, "status": "unknown", "reason": "Exact membership of an original coefficient-only guard is unresolved",
                    "coefficient_conditions": [deepcopy(guard)]}
    # A nonempty independent interval product suffices here only because every
    # additional restriction and coefficient-dependent guard was checked above.
    if any(low is not None and high is not None and low > high for low, high in limits.values()):
        return {**result, "status": "refuted", "nonempty_status": "refuted", "reason": "Empty declared coefficient interval product"}
    if input_conditions:
        return {**result, "status": "unknown", "unresolved_input_existence_only": True,
                "input_guard_conditions": input_conditions,
                "reason": "Coefficient-dependent input guards require model-input existence; outer-box witnesses alone are insufficient"}
    return {**result, "nonempty_status": "proved", "reason": "Exact independent/shared bounds and coefficient conditions have no unresolved restriction"}


def _formula_binding(declaration):
    source = declaration.get("source") if isinstance(declaration.get("source"), dict) else {}
    return {"subject": deepcopy(source.get("subject")),
            "equation_sha256": value_digest(declaration["equation"]),
            "schema_sha256": value_digest(declaration["schema"]),
            "declaration_sha256": value_digest(declaration)}


def analyze_coefficient_family(record, context, definition):
    """Separate declaration-imposed quantity constancy from observed inference."""
    import sympy as sp

    from .coordinates import prediction_schema
    from .symbolic_analysis import coefficient_constancy, rational

    base = {"claim": "Quantity is defined and constant on the complete declared coefficient family",
            "status": "unknown", "definition_status": "unknown", "nonempty_status": "unknown",
            "unit": definition["unit"], "coordinate_role": definition["coordinate_role"],
            "model_real_input_existence": {"status": "unknown", "reason": "Not established"},
            "scope": "Exact-real coefficient declarations, not observed identification, a confidence interval or Float execution invariance"}
    if record.get("kind") not in {"explicit", "formula_declaration"}:
        return {**base, "reason": "A single explicit scalar coefficient family is required"}
    if definition.get("ast") is None:
        response = definition.get("response_quantity") or {}
        return {**base, "reason": (response.get("family_defined") or {}).get("reason") or
                "A quantity function on the declared coefficient family has not been established"}
    original = record["equation"]
    schema = prediction_schema(record)
    if any(not parameter.get("trainable") and not parameter.get("tied_to") and "value" not in parameter
           for parameter in original["parameters"].values()):
        return {**base, "reason": "A fixed coefficient has no declared value; the complete model family is not established"}
    conditions = _additional_coefficient_conditions(record, schema, context, finite_values=True)
    if conditions["status"] != "proved":
        return {**base, "reason": conditions["reason"], "coefficient_admissibility": conditions}
    geometry = schema.get("input_geometry") or {}
    if geometry.get("map") is not None:
        return {**base, "reason": "An exact model-input existence certificate for the saved chart is not established"}
    from .domains import domain_variables

    axes = []
    for region in (geometry.get("domain"), schema.get("execution_domain")):
        clauses = _axis_regions(region)
        if clauses is None:
            return {**base, "reason": "Joint model-input applicability has no exact nonempty-domain certificate"}
        axes.extend(clauses)
    try:
        inputs = domain_variables(schema["variables"], {"kind": "intersection", "regions": axes})
    except ValueError:
        return {**base, "reason": "The original axis applicability has no nonempty intersection"}
    finite_conditions = conditions["finite_value_conditions"]
    axis_point = {}
    for index, variable in enumerate(inputs):
        low, high = [None if value is None else rational(value) for value in (variable.get("domain") or [None, None])]
        value = (rational(definition["X"][index]) if "prediction_at" in definition["definition"] else
                 (low + high) / 2 if low is not None and high is not None else
                 max(sp.S.Zero, low) if low is not None else min(sp.S.Zero, high) if high is not None else sp.S.Zero)
        if (low is not None and value < low) or (high is not None and value > high):
            return {**base, "reason": "The response point has no exact membership in the declared axis applicability"}
        axis_point[variable["column"]] = str(value)
    variables = schema["variables"] if "prediction_at" in definition["definition"] else []
    quantity = {"schema_version": 3, "ast": definition["ast"], "parameters": original["parameters"],
                "arithmetic": original.get("arithmetic", "strict_real")}
    if variables:
        quantity = {**original, "ast": definition["ast"]}
    guards = [guard for guard in formula_guards(quantity) if guard["relation"] != "quantity"]
    guards.extend(definition.get("response_quantity", {}).get("conditions", []))
    try:
        expression, symbols, convert = _sympy_context(quantity, variables)
    except (KeyError, NotImplementedError) as error:
        return {**base, "reason": "Quantity has no supported exact-real symbolic interpretation: " + str(error)}
    substitutions = {symbols[variable["id"]]: rational(value)
                     for variable, value in zip(variables, definition["X"], strict=True)}
    for name, parameter in original["parameters"].items():
        if not parameter.get("trainable") and not parameter.get("tied_to") and "value" in parameter:
            substitutions[symbols[name]] = rational(parameter["value"])
    expression = expression.subs(substitutions)
    operands = [(guard, convert(guard["expression"]).subs(substitutions)) for guard in guards]
    _, original_symbols, original_convert = _sympy_context(original, schema["variables"])
    try:
        finite_guards = _finite_value_coefficient_guards(original, schema, finite_conditions, original_symbols, original_convert, inputs)
    except (ValueError, KeyError, NotImplementedError, TypeError) as error:
        return {**base, "coefficient_admissibility": conditions,
                "reason": "Exact finite value coefficient conditions are unresolved: " + str(error)}
    if "expression" in definition["definition"]:
        dependent = [guard for guard in formula_guards(original) if guard["relation"] != "quantity"
                     and _node_references(guard["expression"], "var")]
        if dependent and not finite_guards:
            return {**base, "reason": "Input-dependent original guards: model-input existence for every coefficient state is unproved",
                    "model_real_input_existence": {"status": "unknown", "conditions": dependent,
                        "reason": "No projection/existence solver is assumed; coefficient-box nonemptiness does not establish an admissible model input"}}
    family_guards = [(guard, original_convert(guard["expression"]).subs(substitutions))
                     for guard in formula_guards(original) if guard["relation"] != "quantity"
                     and not _node_references(guard["expression"], "var")]
    family_guards.extend((guard, operand.subs(substitutions)) for guard, operand in finite_guards)
    names = [name for name, parameter in original["parameters"].items()
             if parameter.get("trainable") and not parameter.get("tied_to")]
    bounds = free_parameter_bounds(original, names)
    box = {symbols[name]: tuple(None if value is None else rational(value) for value in limits)
           for name, limits in zip(names, bounds, strict=True)}
    groups = normalization_groups(original)
    equalities = [(sum(symbols[name] ** 2 for name in group["names"]) - rational(group["norm"]) ** 2).subs(substitutions)
                  for group in groups.values()]
    equalities.extend(operand - rational(guard["lower"]) for guard, operand in family_guards
                      if guard["relation"] == "closed" and guard.get("lower") is not None
                      and guard.get("lower") == guard.get("upper"))
    initial = ({symbols[name]: rational(original["parameters"][name]["value"]) for name in names}
               if all("value" in original["parameters"][name] for name in names) else None)
    answer = coefficient_constancy(expression, box=box, equalities=equalities, guards=operands,
                                  family_guards=family_guards, initial=initial)
    renamed = {symbols[name]: sp.Symbol(name, real=True) for name in names}
    def text(value):
        return str(value.xreplace(renamed))
    def point(values):
        return {name: str(values[symbols[name]]) for name in names}
    answer = {**base, **answer, "coefficient_admissibility": conditions, "normalization_groups": deepcopy(groups),
              "coefficient_bounds": dict(zip(names, bounds, strict=True)),
              "coefficient_units": {name: original["parameters"][name].get("unit") for name in names},
              "coefficient_conditions": [deepcopy(guard) for guard, _ in family_guards],
              "coefficient_coordinates": "Frozen working coefficient coordinates; normalization_target defines the saved family, native_norm is provenance only",
              "coordinate_conversion": deepcopy(definition["coordinate_conversion"]),
              "reduced_expression_coordinates": "Source coefficient quantity before requested-unit conversion",
              "equality_constraints": [text(value) + " = 0" for value in equalities]}
    existence = answer["nonempty_status"] == "proved" and answer["definition_status"] == "proved"
    answer["model_real_input_existence"] = {
        "status": "proved" if existence else "unknown",
        "basis": ("Retained finite value condition supplies an original-guard-valid model input at every feasible coefficient state"
                  if finite_guards and "expression" in definition["definition"] else
                  "Exact axis-only input point and no input-dependent original operator conditions" if "expression" in definition["definition"] else
                  "Fixed-point prediction guards" if "prediction_at" in definition["definition"] else
                  "Original point value and requested difference-quotient approach" if "derivative_at" in definition["definition"] else
                  "Requested original-function one-sided approach; neighborhood may depend on coefficients"),
        "scope": "Exact real applicability only; not Float validity, observed support or predictive accuracy",
        "point_working_exact": ((finite_guards[0][0]["finite_value_origin"]["point_working_exact"] if finite_guards else axis_point)
                                if "response_quantity" not in definition else None),
        "request": deepcopy(definition["definition"]),
        "reason": None if existence else "Complete coefficient-family nonemptiness and quantity-definition conditions are not both established"}
    certified_constant = answer.get("constant")
    for key in ("constant", "reduced_expression"):
        if key in answer:
            answer[key] = text(answer[key])
    if "feasible_witness" in answer:
        answer["feasible_witness"] = {"coefficients_exact": point(answer["feasible_witness"])}
    if "counterexample" in answer:
        conversion = definition["coordinate_conversion"]
        answer["counterexample"] = {side: {"coefficients_exact": point(value[0]), "quantity_source_exact": text(value[1]),
                                           "quantity_exact": text(rational(conversion["scale"]) * value[1] + rational(conversion["offset"]))}
                                    for side, value in answer["counterexample"].items()}
    answer["definition_checks"] = [{**check, "operand": text(check["operand"]),
                                    "reduced_operand": text(check["reduced_operand"])}
                                   for check in answer.get("definition_checks", [])]
    if answer["status"] == "proved":
        # Keep the certified mathematical value separate from the numerical Q
        # evaluated at a particular (possibly still unbound) coefficient state.
        conversion = definition["coordinate_conversion"]
        constant = rational(conversion["scale"]) * certified_constant + rational(conversion["offset"])
        answer["constant_expression"] = str(constant)
        answer["constant_value"] = None
        try:
            ast_node = _from_sympy(constant, {}, {})
            answer["constant_ast"] = ast_node
            value = float(evaluate({"schema_version": 3, "ast": ast_node, "parameters": {}}, np.empty((1, 0)), [])[0])
            if not np.isfinite(value):
                raise ValueError("The exact constant has no finite portable numerical value")
            answer["constant_value"] = value
            answer["constant_value_reason"] = None
        except (NotImplementedError, ValueError, OverflowError) as error:
            answer["constant_value_reason"] = str(error)
        answer.pop("constant")
    return answer


def compile_response_quantity(record, schema, definition, *, at_saved_point=False):
    """Derive a scalar coefficient functional from the frozen public relation.

    This is symbolic compilation only. The existing quantity executor owns
    numerical values, including every retained coefficient-domain condition.
    """
    import sympy as sp
    from sympy.core.function import PoleError

    from .coordinates import source_formula
    from .parameters import expression_coordinate_role
    from .symbolic_analysis import bounded_property, guard_relation, rational, response_functional
    from .units import Unit, public_unit, quantity_role

    kind = next(key for key in ("derivative_at", "limit_at") if key in definition)
    request = definition[kind]
    if record.get("kind") not in {"explicit", "formula_declaration"}:
        raise ValueError("A mathematical response quantity requires one explicit scalar equation")
    original = record["equation"]
    guarded = {**original, "guards": formula_guards(original)}
    equation, variables = source_formula(guarded, schema)
    expression, symbols, convert = _sympy_context(equation, variables)
    columns = {variable["column"]: variable for variable in variables}
    if set(request["point"]) != set(columns) or request["column"] not in columns:
        raise ValueError("A response quantity names one public column and a point fixing every public input")
    geometry = schema.get("input_geometry") or {}
    if geometry.get("map") is not None:
        raise ValueError("Response quantity on a saved input chart needs an exact full working-domain approach certificate")
    from .domains import domain_variables

    axes = []
    for region in (geometry.get("domain"), schema.get("execution_domain")):
        clauses = _axis_regions(region)
        if clauses is None:
            raise ValueError("A response quantity on joint input geometry needs an established admissible axis approach; no box substitution")
        axes.extend(clauses)
    working = domain_variables(schema["variables"], {"kind": "intersection", "regions": axes})
    source = domain_variables(input_variables(schema), {"kind": "box", "bounds": [v.get("domain") for v in working]})
    domains = _public_input_domains({**schema, "input_geometry": {**geometry, "source_variables": source, "domain": None}})
    variable = columns[request["column"]]
    symbol = symbols[variable["id"]]
    substitutions = {}
    for name, parameter in original["parameters"].items():
        if parameter.get("tied_to"):
            continue
        if at_saved_point or not parameter.get("trainable"):
            if "value" not in parameter:
                raise ValueError("Response quantity has an unbound " +
                                 ("saved-point" if at_saved_point else "fixed") + " coefficient: " + name)
            substitutions[symbols[name]] = rational(parameter["value"])
    for column, other in columns.items():
        if column == request["column"]:
            continue
        value = rational(request["point"][column])
        low, high = domains[column]
        if low is not None and value < low or high is not None and value > high:
            raise ValueError("A fixed public input is outside the declared applicability")
        substitutions[symbols[other["id"]]] = value
    expression = expression.subs(substitutions)
    guards = [(guard, convert(guard["expression"]).subs(substitutions))
              for guard in equation.get("guards", []) if guard["relation"] != "quantity"]
    location = request["point"][request["column"]]
    point = sp.oo if location == "inf" else -sp.oo if location == "-inf" else rational(location)
    low, high = domains[request["column"]]
    interval = sp.Interval(-sp.oo if low is None else low, sp.oo if high is None else high)
    if interval is sp.S.EmptySet or not isinstance(interval, sp.Interval):
        raise ValueError("Response quantity has no nontrivial declared approach interval")
    try:
        value, conditions = response_functional(expression, symbol, point, kind=kind,
            side=request["side"], guards=guards, interval=interval)
    except (NotImplementedError, PoleError) as error:
        raise ValueError("Response quantity approach/limit remains symbolically unresolved") from error
    free_inputs = {symbols[item["id"]] for item in variables}
    if value.free_symbols & free_inputs:
        raise ValueError("Response quantity did not reduce to a coefficient function")
    try:
        ast_node = _from_sympy(value, symbols, original["parameters"])
        numeric_guards = [{**guard, "expression": _from_sympy(operand, symbols, original["parameters"])}
                          for guard, operand in conditions]
    except NotImplementedError as error:
        raise ValueError("Response quantity has no exact portable coefficient expression: " + str(error)) from error
    quantity_equation = {"schema_version": 3, "ast": ast_node, "parameters": original["parameters"],
                         "arithmetic": original.get("arithmetic", "strict_real")}
    # Domain conditions introduced by the derived function itself remain part
    # of the quantity even when the original expression had no such operand.
    for guard in formula_guards(quantity_equation):
        if guard["relation"] != "quantity":
            numeric_guards.append({key: deepcopy(item) for key, item in guard.items() if key != "origin"})
    numeric_guards = list({value_digest(guard): guard for guard in numeric_guards}.values())
    _, _, coefficient_convert = _sympy_context(quantity_equation, [])
    roots = [name for name, parameter in original["parameters"].items()
             if parameter.get("trainable") and not parameter.get("tied_to")]
    bounds = dict(zip(roots, free_parameter_bounds(original, roots), strict=True))
    symbol_bounds = {symbols[name]: tuple(None if x is None else rational(x) for x in limits)
                     for name, limits in bounds.items()}
    checks = []
    for guard in numeric_guards:
        operand = coefficient_convert(guard["expression"]).subs(substitutions)
        relation = guard_relation(guard, operand)
        if relation is sp.true:
            check = {"status": "proved", "truth": True, "reason": "Exact coefficient condition"}
        else:
            box = {key: limits for key, limits in symbol_bounds.items() if key in operand.free_symbols}
            check = bounded_property(sp.S.Zero, box=box, guards=[(guard, operand)], kind="defined")
        checks.append({"condition": deepcopy(guard), **check})
    covered = all(check["status"] == "proved" for check in checks)
    family = {"status": "proved" if covered else "unknown", "conditions": checks,
              "scope": "Sufficient original-guard approach and finite-real quantity conditions on the complete declared coefficient family",
              "reason": None if covered else "Definition on the whole coefficient family is not established; no coefficient subset was silently removed"}
    target_unit = unit_spec(public_unit(schema, schema["target"]))
    role = quantity_role(schema["target"]) or expression_coordinate_role(original, schema["variables"])
    if kind == "derivative_at":
        input_unit = unit_spec(public_unit(schema, input_variables(schema)[list(columns).index(request["column"])]))
        source_unit = (Unit(target_unit.dimensions, scale=target_unit.scale, angle=target_unit.angle,
                            cycle=target_unit.cycle, role="difference", kind_known=target_unit.kind_known).product(
            Unit(input_unit.dimensions, scale=input_unit.scale, angle=input_unit.angle,
                 cycle=input_unit.cycle, role="difference", kind_known=input_unit.kind_known), -1)
            if target_unit is not None and input_unit is not None else None)
        role = "difference"
    else:
        source_unit = target_unit
    display_symbols = {symbols[variable["id"]]: sp.Symbol(variable["column"], real=True) for variable in variables}
    display_symbols.update({symbols[name]: sp.Symbol(name, real=True) for name, parameter in original["parameters"].items()
                            if not parameter.get("tied_to")})
    display_value = value.xreplace(display_symbols)
    mathematical = {"kind": kind, "request": deepcopy(request), "expression": str(value), "latex": sp.latex(value),
        "display_expression": str(display_value), "display_latex": sp.latex(display_value),
        "conditions": numeric_guards, "family_defined": family,
        "source_equation_sha256": value_digest(original), "source_schema_sha256": value_digest(schema),
        "symbol_bindings": {str(symbols[name]): name for name in original["parameters"]},
        "coordinates": "Frozen public inputs and output; original coefficient coordinates",
        "meaning": ("One/two-sided difference quotient of the original point value; not a numerical stencil" if kind == "derivative_at" else
                    "Finite one-sided exact-real limit; not the value at an excluded point or an extrapolation guarantee")}
    if at_saved_point:
        mathematical.pop("family_defined")
        mathematical.update(ast=deepcopy(ast_node), coefficient_scope="saved_point",
            state_sha256=value_digest({"equation": original, "schema": schema}),
            coefficient_values={name: deepcopy(parameter["value"]) for name, parameter in original["parameters"].items()
                                if not parameter.get("tied_to")},
            point_defined={**family, "scope": "Only the saved coefficient point; no family-wide definition claim"})
    return ast_node, source_unit, role, mathematical


def _effective_boundary_request(request):
    effective = deepcopy(request)
    kind = effective.setdefault("kind", "limit")
    defaults = {"limit": {"point": 0, "side": "+"}, "derivative": {"order": 1},
                "series": {"point": 0, "order": 3, "side": "+"}, "roots": {"value": 0},
                "integral": {"improper": False}}.get(kind, {})
    for key, value in defaults.items():
        effective.setdefault(key, value)
    return effective


def _boundary(expression, symbols, request, equation, *, schema, variables, display_symbols=None):
    import sympy as sp
    from sympy.calculus.util import continuous_domain

    from .symbolic_analysis import classical_derivative, real_domain, response_approach, root_cases

    display_symbols = display_symbols or {}

    def displayed(value):
        return str(value.xreplace(display_symbols))

    def expression_fields(value):
        named = value.xreplace(display_symbols)
        return {"expression": str(value), "latex": sp.latex(value),
                "display_expression": str(named), "display_latex": sp.latex(named)}

    def mathematical_values(value, *, named=False):
        if isinstance(value, sp.Basic):
            return displayed(value) if named else str(value)
        if isinstance(value, dict):
            return {key: (sp.pretty(item.xreplace(display_symbols), use_unicode=True)
                          if named and key == "condition" and isinstance(item, sp.Basic)
                          else mathematical_values(item, named=named)) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [mathematical_values(item, named=named) for item in value]
        return value

    def extrema_fields(locations, values, minimum, maximum):
        return {"locations": [str(point) for point in locations] if isinstance(locations, list) else str(locations),
                "values": [str(value) for value in values], "minimum": str(minimum), "maximum": str(maximum),
                "display_result": {"locations": [displayed(point) for point in locations] if isinstance(locations, list) else displayed(locations),
                    "values": [displayed(value) for value in values], "minimum": displayed(minimum), "maximum": displayed(maximum)}}

    original_request = request
    request = _effective_boundary_request(request)
    symbol = symbols[request["variable"]]
    kind = request["kind"]
    allowed = {"kind", "variable", "at"} | {
        "limit": {"point", "side"}, "derivative": {"order"}, "series": {"point", "side", "order"},
        "roots": {"interval", "value"}, "integral": {"interval", "improper"}, "extrema": {"interval"},
    }.get(kind, set())
    if set(request) - allowed:
        raise ValueError("Unknown option for this boundary question")
    if kind in {"derivative", "series"} and (type(request.get("order", 1)) is not int or not 1 <= request.get("order", 1) <= 32):
        raise ValueError("Symbolic derivative/series order must be1..32")
    if request["variable"] in request.get("at", {}):
        raise ValueError("The varying boundary input cannot also be fixed in at")
    if _working_axis_variables(schema) is None:
        raise ValueError("Boundary analysis on joint/chart applicability needs an exact admissible axis/approach certificate; no axis-box substitution")
    public_domains = _public_input_domains(schema)
    definitions = {variable["id"]: variable for variable in variables}
    if request["variable"] not in definitions or set(request.get("at", {})) - definitions.keys():
        raise ValueError("Boundary variable/at must name original public inputs")
    for name, value in request.get("at", {}).items():
        low, high = public_domains[definitions[name]["column"]]
        exact = sp.Rational(Fraction(value))
        if low is not None and exact < low or high is not None and exact > high:
            raise ValueError("A fixed boundary input is outside the original declared applicability")
    low, high = public_domains[definitions[request["variable"]]["column"]]
    applicability = sp.Interval(-sp.oo if low is None else low, sp.oo if high is None else high)
    substitutions = {symbols[k]: sp.Rational(Fraction(v)) for k, v in request.get("at", {}).items()}
    if not _missing(equation):
        substitutions.update({symbols[k]: sp.Rational(Fraction(p["value"]))
                              for k, p in with_parameters(equation, [], [])["parameters"].items()})
    else:
        substitutions.update({symbols[k]: sp.Rational(Fraction(p["value"]))
                              for k, p in equation["parameters"].items() if "value" in p})
    expr = expression.subs(substitutions)
    _, _, convert = _sympy_context(equation, variables)
    guards = [(guard, convert(guard["expression"]).subs(substitutions)) for guard in formula_guards(equation)
              if guard["relation"] != "quantity"]
    free_inputs = {symbols[v["id"]] for v in variables if symbols[v["id"]] != symbol}
    if expr.free_symbols & free_inputs or any(operand.free_symbols & free_inputs for _, operand in guards):
        raise ValueError("A one-input boundary query must explicitly fix every other input used by the formula or retained guards")
    domain = real_domain(expr, symbol, guards, applicability)
    applied_conditions = {"effective_request": request, "effective_domain": str(domain),
                          "display_effective_domain": displayed(domain),
                          "original_public_applicability": str(applicability),
                          "effective_domain_scope": "Original declared public applicability and retained real guards; explicit interval restrictions only, no extrapolation or silent clipping"}
    def endpoint(value):
        return sp.oo if value in ("inf", "+inf", "oo") else -sp.oo if value in ("-inf", "-oo") else sp.Rational(Fraction(value))
    point = endpoint(request["point"]) if kind in {"limit", "series"} else None
    approach_conditions = []
    derivative_unknown = False
    root_cases_complete = False
    if kind in {"roots", "integral", "extrema"}:
        if not isinstance(request.get("interval"), list) or len(request["interval"]) != 2:
            raise ValueError("A boundary interval needs two explicit endpoints in public coordinates")
        low, high = [endpoint(value) for value in request["interval"]]
        if kind == "roots" and low > high:
            raise ValueError("Root interval bounds must be ordered")
        requested_interval = sp.Interval(min(low, high), max(low, high))
        if kind == "extrema" and (low.is_finite is not True or high.is_finite is not True):
            return {"operation": kind, "request": original_request, **applied_conditions, "outcome": "unavailable",
                    "requested_interval": str(requested_interval),
                    "reason": "The extrema algorithm requires a finite closed interval; an infinite endpoint is not an attained argument or an established minimum/maximum",
                    "admissible_domain": str(domain), "display_admissible_domain": displayed(domain)}
        if requested_interval.is_subset(applicability) is not True:
            return {"operation": kind, "request": original_request, **applied_conditions, "outcome": "unavailable",
                    "requested_interval": str(requested_interval),
                    "reason": "The requested interval is not established within original declared applicability; no extrapolation or silent clipping",
                    "admissible_domain": str(domain), "display_admissible_domain": displayed(domain)}
    if kind in {"limit", "series"}:
        side = request["side"]
        if side not in {"+", "-", "+-"} or kind == "series" and side == "+-":
            raise ValueError("A limit side is +, - or +-; a series side is + or -")
        try:
            _, _, approach_conditions = response_approach(symbol, point,
                side={"+": "right", "-": "left", "+-": "both"}[side], guards=guards, interval=applicability)
        except (ValueError, NotImplementedError) as error:
            return {"operation": kind, "request": original_request, **applied_conditions, "outcome": "unavailable",
                    "admissible_domain": str(domain), "display_admissible_domain": displayed(domain),
                    "reason": "The requested side has no established real approach within original declared applicability and guards: " + str(error)}
        if approach_conditions:
            applied_conditions["approach_conditions"] = [{**guard, "expression": str(operand)} for guard, operand in approach_conditions]
            applied_conditions["display_approach_conditions"] = [{**guard, "expression": displayed(operand)} for guard, operand in approach_conditions]
    if kind == "limit":
        value = sp.limit(expr, symbol, point, dir=side)
    elif kind == "derivative":
        value = sp.diff(expr, symbol, request["order"])
        try:
            derivative = classical_derivative(expr, symbol, request["order"], domain=domain, guards=guards, interval=applicability)
        except (ValueError, TypeError, NotImplementedError) as error:
            derivative = {"order": request["order"], "requested_domain": domain, "domain": sp.S.EmptySet,
                          "excluded_domain": sp.S.EmptySet, "unknown_domain": domain, "reason": str(error)}
        derivative_unknown = derivative["unknown_domain"] is not sp.S.EmptySet
        applied_conditions.update(derivative=mathematical_values(derivative), display_derivative=mathematical_values(derivative, named=True))
    elif kind == "series":
        value = sp.series(expr, symbol, point, request["order"], dir=request["side"])
    elif kind == "roots":
        interval = [endpoint(v) for v in request["interval"]]
        effective_domain = sp.Interval(*interval) & domain
        applied_conditions.update(effective_domain=str(effective_domain), display_effective_domain=displayed(effective_domain))
        residual = expr - sp.Rational(Fraction(request["value"]))
        if residual.free_symbols - {symbol}:
            coefficient_box = {symbols[name]: tuple(None if bound is None else sp.Rational(Fraction(bound))
                for bound in parameter.get("bounds", [None, None])) for name, parameter in equation["parameters"].items()
                if not parameter.get("tied_to") and symbols[name] in residual.free_symbols}
            value, cases, root_cases_complete = root_cases(residual, symbol, effective_domain, coefficient_box)
            applied_conditions.update(coefficient_cases=mathematical_values(cases),
                display_coefficient_cases=mathematical_values(cases, named=True),
                coefficient_cases_complete=root_cases_complete,
                coefficient_case_scope="Cases are intersected with the original coefficient declarations and original admissible input domain; no generic nonzero coefficient assumption")
        else:
            try:
                value = sp.solveset(residual, symbol, domain=effective_domain)
            except (ValueError, TypeError, NotImplementedError):
                value = sp.ConditionSet(symbol, sp.Eq(residual, 0), effective_domain)
    elif kind in {"integral", "extrema"}:
        low, high = [endpoint(v) for v in request["interval"]]
        interval = sp.Interval(min(low, high), max(low, high))
        effective_domain = interval & domain
        applied_conditions.update(effective_domain=str(effective_domain), display_effective_domain=displayed(effective_domain))
        complete = interval.is_subset(domain)
        missing = interval - domain
        applied_conditions.update(missing_interval_set=str(missing), display_missing_interval_set=displayed(missing))
        if complete is not True and (kind == "extrema" or not request["improper"]):
            return {"operation": kind, "request": original_request, **applied_conditions, "outcome": "unavailable", "reason": "Original guards do not establish a continuous defined interval",
                    "admissible_domain": str(domain), "display_admissible_domain": displayed(domain), "scope": "No cancelled hole or principal value is silently filled"}
        if kind == "integral":
            if complete is not True and not isinstance(missing, (sp.FiniteSet, type(sp.S.EmptySet))):
                return {"operation": kind, "request": original_request, **applied_conditions, "outcome": "unavailable",
                        "reason": "Improper integration permits only established isolated missing points; the original relation has an excluded interval or unresolved missing set: " + displayed(missing),
                        "admissible_domain": str(domain), "display_admissible_domain": displayed(domain),
                        "scope": "No extension across an excluded interval or principal-value substitution"}
            value = sp.integrate(expr, (symbol, low, high))
            if value.has(sp.nan, sp.zoo, sp.oo, -sp.oo) or value.is_real is not True or value.is_finite is not True:
                return {"operation": kind, "request": original_request, **applied_conditions, "outcome": "unavailable", **expression_fields(value),
                        "reason": "A finite ordinary/improper integral is not established; no principal-value substitution",
                        "admissible_domain": str(domain), "display_admissible_domain": displayed(domain)}
        else:
            derivative = sp.diff(expr, symbol)
            if derivative == 0:
                return {"operation": kind, "request": original_request, **applied_conditions, "outcome": "ok", **extrema_fields(interval, [expr], expr, expr), "admissible_domain": str(domain), "display_admissible_domain": displayed(domain),
                        "scope": "The expression is constant on the established continuous interval; every point attains both extrema"}
            derivative_domain = continuous_domain(derivative, symbol, sp.S.Reals)
            exceptional = interval - derivative_domain
            if not isinstance(exceptional, (sp.FiniteSet, type(sp.S.EmptySet))):
                return {"operation": kind, "request": original_request, **applied_conditions, "outcome": "unavailable", "reason": "Nondifferentiable set is not fully isolated",
                        "exceptional_set": str(exceptional), "display_partial_result": {"微分不能集合": displayed(exceptional)}}
            critical = sp.solveset(derivative, symbol, domain=interval & derivative_domain)
            if not isinstance(critical, (sp.FiniteSet, type(sp.S.EmptySet))):
                return {"operation": kind, "request": original_request, **applied_conditions, "outcome": "unavailable", "reason": "All stationary points are not isolated/solved",
                        "critical_set": str(critical), "display_partial_result": {"停留点集合": displayed(critical)}, "scope": "No single local root is called the complete extrema set"}
            candidates = sorted(critical | exceptional | sp.FiniteSet(low, high), key=sp.default_sort_key)
            values = [expr.subs(symbol, x) for x in candidates]
            return {"operation": kind, "request": original_request, **applied_conditions, "outcome": "ok", **extrema_fields(candidates, values, sp.Min(*values), sp.Max(*values)),
                    "admissible_domain": str(domain), "display_admissible_domain": displayed(domain), "scope": "Continuous closed-interval candidates and all solved stationary points; exact real arithmetic"}
    else:
        raise ValueError("Boundary kind is limit, derivative, series, roots, extrema or integral")
    unresolved = (value.has(sp.Limit, sp.Derivative, sp.Integral)
                  or value.has(sp.ConditionSet) and not root_cases_complete)
    nonunique_limit = kind == "limit" and (value.has(sp.AccumBounds, sp.nan, sp.zoo) or value.is_extended_real is not True)
    unavailable = unresolved or nonunique_limit or bool(approach_conditions) or derivative_unknown
    reason = ("A unique real or extended-real limit is not established; raw symbolic result retained" if nonunique_limit else
              "The requested approach requires coefficient conditions not established over the saved state/family" if approach_conditions else
              "The formal derivative is saved, but part of its classical differentiability domain remains unproved" if derivative_unknown else
              "The symbolic answer remains unresolved" if unresolved else None)
    return {"operation": kind, "request": original_request, **applied_conditions, "outcome": "unavailable" if unavailable else "ok", "reason": reason, **expression_fields(value), "scope": "Exact-real mathematical analysis in the explicitly recorded input/output coordinates; original guards remain authoritative",
            "guards": formula_guards(equation), "admissible_domain": str(domain), "display_admissible_domain": displayed(domain),
            "conditional": bool(value.has(sp.Piecewise) or value.free_symbols - {symbol}),
            "meaning": ("Formal symbolic differentiation is separate from certified classical branches, exact point joins, excluded points and unresolved domains"
                        if kind == "derivative" else "A limit is not the value at an excluded point or a physical extrapolation guarantee")}


def _stability(prediction, paths, precision):
    """High precision is diagnostic evidence, never an alternative predictor."""
    import mpmath as mp

    if type(precision) is not int or not 30 <= precision <= 1000:
        raise ValueError("Reference precision must be30..1000 decimal digits")
    equation, schema = expanded_equation(prediction.equation), prediction.schema
    from .equation_evaluation.numerical import public_points

    def exact(value):
        fraction = Fraction(value)
        return mp.mpf(fraction.numerator) / fraction.denominator

    output = []
    with mp.workdps(precision):
        for path in paths:
            X, _ = public_points(path["source_points"], schema)
            floats, valid = prediction.evaluate_working(X)
            references, errors, reasons = [], [], []
            for point, value, ok in zip(X, floats, valid, strict=True):
                if not np.isfinite(point).all():
                    references.append(None)
                    errors.append(None)
                    reasons.append("Working input cannot be represented; reference unavailable")
                    continue
                inputs = {v["id"]: exact(x) for v, x in zip(schema["variables"], point, strict=True)}

                def visit(node, inputs=inputs):
                    if "var" in node:
                        return inputs[node["var"]]
                    if "param" in node:
                        return exact(equation["parameters"][node["param"]]["value"])
                    if "const" in node:
                        return exact(node["const"])
                    args = [visit(child) for child in node["args"]]
                    op = node["op"]
                    if any(not mp.isfinite(a) or mp.im(a) for a in args):
                        raise ValueError("Nonreal/nonfinite intermediate")
                    if op == "div" and args[1] == 0:
                        raise ValueError("Zero divisor")
                    operations = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b,
                                  "mul": lambda a, b: a * b, "div": lambda a, b: a / b,
                                  "pow_int": mp.power, "pow": mp.power, "neg": lambda a: -a, "abs": abs,
                                  "rootn": lambda a, n: mp.sign(a) * mp.power(abs(a), 1 / n) if int(n) % 2 else mp.power(a, 1 / n)}
                    return (operations[op] if op in operations else getattr(mp, op))(*args)

                try:
                    reference = visit(equation["ast"])
                    for guard in equation.get("guards", []):
                        if guard["relation"] == "quantity":
                            continue
                        operand = visit(guard["expression"])
                        relation, low, high = guard["relation"], guard.get("lower"), guard.get("upper")
                        if not mp.isfinite(operand) or mp.im(operand):
                            raise ValueError("Reference outside original finite guard")
                        if relation == "nonzero" and operand == 0:
                            raise ValueError("Reference outside original nonzero guard")
                        if relation in {"open", "closed"} and (
                            (low is not None and (operand <= exact(low) if relation == "open" else operand < exact(low)))
                            or (high is not None and (operand >= exact(high) if relation == "open" else operand > exact(high)))
                        ):
                            raise ValueError("Reference outside original interval guard")
                    if not mp.isfinite(reference) or mp.im(reference):
                        raise ValueError("Nonreal/nonfinite reference")
                    references.append(mp.nstr(reference, precision))
                    errors.append(mp.nstr(exact(float(value)) - reference, precision) if ok else None)
                    reasons.append(None if ok else "Frozen Prediction invalid; reference does not repair its mask")
                except (ValueError, ZeroDivisionError, OverflowError) as error:
                    references.append(None)
                    errors.append(None)
                    reasons.append(str(error))
            output.append({"path_id": path["id"], "working_float": _clean(floats.tolist()), "prediction_valid": valid.tolist(),
                           "reference": references, "reference_valid": [v is not None for v in references],
                           "signed_error": errors, "reason": reasons,
                           "precision_decimal_digits": precision, "unit": schema["target"].get("unit"),
                           "scope": "Same binary coefficients and same frozen working inputs; finite precision reference, not a worst-case bound"})
    return output


def _stability_components(declaration, options, paths):
    """Record each requested diagnostic even when no numerical state exists."""
    if not isinstance(options, dict) or set(options) - {"precision", "input_steps", "parameter_states"}:
        raise ValueError("Stability contains precision, input_steps and/or parameter_states")
    precision = options.get("precision", 80)
    if type(precision) is not int or not 30 <= precision <= 1000:
        raise ValueError("Reference precision must be30..1000 decimal digits")
    missing = _missing(declaration["equation"])
    reason = ("Native numerical execution is unavailable; formal analysis does not create a Prediction"
              if declaration.get("source", {}).get("native_admission") is not None else
              "Missing coefficient values; bind the declaration before numerical evaluation" if missing else
              "No explicit path points were requested for numerical evaluation" if not paths else None)
    common = {"outcome": "unavailable" if reason else "ok", "reason": reason, "missing_parameters": missing}
    components = [{"request_item": "stability/precision", "kind": "precision", "request": precision, **common}]
    schema = declaration["schema"]
    definitions = {v["column"]: v for v in input_variables(schema)}
    inputs = options.get("input_steps", {})
    if not isinstance(inputs, dict) or not inputs.keys() <= definitions.keys():
        raise ValueError("Stability input_steps names existing public inputs")
    for column, step in inputs.items():
        if not isinstance(step, dict) or set(step) != {"value", "unit"}:
            raise ValueError("Every stability input step needs value and unit")
        if type(step["value"]) not in (int, float) or not np.isfinite(step["value"]) or step["value"] <= 0:
            raise ValueError("Stability input steps must be positive and finite")
        scale, _ = quantity_conversion(step["unit"], public_unit(schema, definitions[column]), "difference")
        apply_coordinate(step["value"], scale)
        components.append({"request_item": "stability/input_steps/" + column, "kind": "input_finite_change",
                           "column": column, "request": deepcopy(step), **common})
    states = options.get("parameter_states", [])
    if not isinstance(states, list):
        raise ValueError("Stability parameter_states must be an explicit list")
    free = free_parameter_names(declaration["equation"])
    bounds = dict(zip(free, free_parameter_bounds(declaration["equation"], free), strict=True))
    identifiers = set()
    for index, state in enumerate(states):
        if not isinstance(state, dict) or set(state) != {"id", "values"} or not isinstance(state["values"], dict):
            raise ValueError("Stability parameter state contains id and explicit working-coordinate values")
        if not isinstance(state["id"], str) or not state["id"] or state["id"] in identifiers:
            raise ValueError("Parameter state IDs must be unique nonempty strings")
        identifiers.add(state["id"])
        if not state["values"].keys() <= bounds.keys():
            raise ValueError("Only independent free parameters may be changed")
        for name, value in state["values"].items():
            if type(value) not in (int, float) or not np.isfinite(value):
                raise ValueError("Parameter states need finite working-coordinate numerical values")
            low, high = bounds[name]
            if low is not None and value < low or high is not None and value > high:
                raise ValueError(f"Parameter outside declared bounds: {name}")
        components.append({"request_item": "stability/parameter_states/" + str(index),
                           "request_index": index, "kind": "coefficient_finite_change", "id": state["id"],
                           "request": deepcopy(state), **common})
    return components


def _perturbations(declaration, prediction, paths, options):
    """Declared finite changes; no fitted uncertainty or automatic importance."""
    from .equation_evaluation.numerical import public_points, public_prediction

    schema = prediction.schema
    variables = input_variables(schema)
    columns = [v["column"] for v in variables]
    definitions = {v["column"]: v for v in variables}
    results = []

    def contrast(base, changed):
        valid = base[1] & changed[1]
        with np.errstate(all="ignore"):
            working = changed[2] - base[2]
        published = np.full(len(working), np.nan)
        for i in np.flatnonzero(valid & np.isfinite(working)):
            try:
                published[i] = output_difference(working[i], schema)
            except ValueError:
                pass
        valid &= np.isfinite(published)
        return {"values": _clean(published.tolist()), "valid": valid.tolist(),
                "working_values": _clean(working.tolist()), "base_valid": base[1].tolist(),
                "perturbed_valid": changed[1].tolist(), "perturbed_prediction": _clean(changed[0].tolist()),
                "perturbed_working_prediction": _clean(changed[2].tolist()),
                "perturbed_working_valid": changed[4].tolist(), "perturbed_input_valid": changed[3].tolist(),
                "unit": public_unit(schema, schema["target"]), "meaning": "Perturbed prediction minus original; signed affine increment without target origin"}

    inputs = options.get("input_steps", {})
    for column, step in inputs.items():
        scale, _ = quantity_conversion(step["unit"], public_unit(schema, definitions[column]), "difference")
        width = abs(float(apply_coordinate(step["value"], scale)))
        for path in paths:
            points = np.asarray(path["source_points"], dtype=float)
            X, _ = public_points(points, schema)
            base = public_prediction(prediction.record, X, schema)
            item = {"kind": "input_finite_change", "column": column, "request": deepcopy(step), "path_id": path["id"],
                    "path_identity": path["path_identity"], "public_step": width,
                    "input_unit": public_unit(schema, definitions[column]), "changes": {}}
            for sign, label in ((-1, "minus"), (1, "plus")):
                changed_points = points.copy()
                with np.errstate(all="ignore"):
                    changed_points[:, columns.index(column)] += sign * width
                finite = np.isfinite(changed_points).all(axis=1)
                representable = finite & (changed_points[:, columns.index(column)] != points[:, columns.index(column)])
                mapped = np.full((len(points), len(schema["variables"])), np.nan)
                if finite.any():
                    mapped[finite], _ = public_points(changed_points[finite], schema)
                changed = public_prediction(prediction.record, mapped, schema)
                changed = (changed[0], changed[1] & representable, *changed[2:])
                item["changes"][label] = {"source_points": _clean(changed_points.tolist()), "step_representable": representable.tolist(), **contrast(base, changed)}
            item["meaning"] = "Explicit finite input perturbations at fixed other inputs; not a derivative, probability interval, global importance or causal effect"
            results.append(item)
    states = options.get("parameter_states", [])
    for state in states:
        changed_equation = with_parameters(prediction.equation, list(state["values"]), list(state["values"].values()))
        changed_declaration = {**deepcopy(declaration), "equation": changed_equation}
        changed_prediction = _prediction(changed_declaration)
        item = {"kind": "coefficient_finite_change", "request": deepcopy(state), "equation": changed_equation,
                "scope": "Only independent free coordinates may change, within original bounds/shared/native feasible constraints; no refit",
                "paths": []}
        for path in paths:
            X, _ = public_points(path["source_points"], schema)
            base = public_prediction(prediction.record, X, schema)
            changed = public_prediction(changed_prediction.record, X, schema)
            item["paths"].append({"path_id": path["id"], "path_identity": path["path_identity"], **contrast(base, changed)})
        results.append(item)
    for path in paths:
        terms = path["terms"]
        if len(terms) < 2 or any(t["role"] != "additive_term" for t in terms):
            continue
        values = np.asarray([[np.nan if v is None else v for v in t["values"]] for t in terms])
        whole = np.asarray([np.nan if v is None else v for v in path["working_prediction"]])
        valid = np.asarray(path["working_valid"]) & np.logical_and.reduce([t["operand_valid"] for t in terms])
        with np.errstate(all="ignore"):
            numerator = abs(values).sum(axis=0)
            ratio = numerator / abs(whole)
        valid &= (whole != 0) & np.isfinite(ratio)
        results.append({"kind": "syntactic_cancellation", "path_id": path["id"], "path_identity": path["path_identity"],
                        "component_ids": [t["component_id"] for t in terms], "values": _clean(np.where(valid, ratio, np.nan).tolist()),
                        "valid": valid.tolist(), "sum_absolute_terms": _clean(numerator.tolist()),
                        "working_prediction": path["working_prediction"], "unit": "1",
                        "meaning": "Sum of absolute working syntactic terms / absolute original working prediction; undefined at zero, representation dependent, not a numerical-error bound"})
    return results


def _math_box(variables, symbols):
    from .symbolic_analysis import rational

    return {symbols[v["id"]]: tuple(None if x is None else rational(x) for x in (v.get("domain") or [None, None]))
            for v in variables}


def _axis_regions(region):
    """Exact axis-only region clauses, never bounds of a joint projection.

    The existing membership owner treats ``observed`` as its stated bounds
    and optional affine rows, not as the finite set of observation locations.
    Only the row-free case can supply a continuous axis approach here.
    """
    if region is None:
        return []
    if region.get("kind") == "intersection":
        children = [_axis_regions(child) for child in region["regions"]]
        return None if any(child is None for child in children) else [item for child in children for item in child]
    if region.get("kind") not in {"box", "observed"} or region.get("equalities") or region.get("inequalities"):
        return None
    return [{**region, "kind": "box"}]


def _working_axis_variables(schema):
    """Exact independent-axis applicability in the saved equation coordinates.

    Without a chart, canonical source and working axes are the same. Public
    input calibration is deliberately not applied here. Coupled/chart regions
    are not replaced by their axis hints.
    """
    from .domains import domain_variables

    geometry = schema.get("input_geometry") or {}
    if geometry.get("map") is not None:
        return None
    axes = []
    for region in (geometry.get("domain"), schema.get("execution_domain")):
        clauses = _axis_regions(region)
        if clauses is None:
            return None
        axes.extend(clauses)
    source = geometry.get("source_variables")
    if source is not None:
        axes.append({"kind": "box", "bounds": [variable.get("domain") for variable in source]})
    return domain_variables(schema["variables"], {"kind": "intersection", "regions": axes})


def _validate_comparison_domain(domain, schema):
    columns = {variable["column"] for variable in input_variables(schema)}
    if not isinstance(domain, dict) or set(domain) != columns:
        raise ValueError("Comparison domain must explicitly bound every public input column")
    for bounds in domain.values():
        if (not isinstance(bounds, list) or len(bounds) != 2
                or any(value is not None and (type(value) not in (int, float) or not np.isfinite(value)) for value in bounds)
                or bounds[0] is not None and bounds[1] is not None and bounds[0] > bounds[1]):
            raise ValueError("Comparison domain needs ordered finite-or-null public-unit bounds")


def _comparison_axis_domain(left, right, domain):
    """An explicit restriction of two unchanged, equally coordinated subjects.

    Only independent source axes without an input chart are handled. Removing
    domain bounds for the structural comparison never removes a unit, role,
    numerical map, target condition or equation-check policy.
    """
    from .symbolic_analysis import rational

    _validate_comparison_domain(domain, left)
    _validate_comparison_domain(domain, right)

    def coordinates(schema):
        # Shared hypothesis contexts deliberately remain immutable under
        # deepcopy. Build only the comparison projection as ordinary mappings.
        projected = {key: value for key, value in schema.items() if key != "execution_domain"}
        projected["variables"] = [{key: value for key, value in variable.items() if key != "domain"}
                                  for variable in schema["variables"]]
        geometry = schema.get("input_geometry")
        if geometry:
            projected["input_geometry"] = {key: value for key, value in geometry.items() if key != "domain"}
            if "source_variables" in geometry:
                projected["input_geometry"]["source_variables"] = [
                    {key: value for key, value in variable.items() if key != "domain"}
                    for variable in geometry["source_variables"]]
        return projected

    if coordinates(left) != coordinates(right):
        return None, "Comparison domain cannot change units, roles, coordinate maps, target conditions or policy"
    axes = [_working_axis_variables(schema) for schema in (left, right)]
    if any(variables is None for variables in axes):
        return None, "Explicit comparison domain supports only chart-free independent axis applicability"
    variables = [dict(variable) for variable in axes[0]]
    working = {}
    for index, variable in enumerate(variables):
        low, high = [None if value is None else rational(value) for value in domain[variable["column"]]]
        coordinate = frozen_coordinate(left, variable)
        a, b = (coordinate["scale"], coordinate["offset"]) if coordinate else quantity_conversion(
            public_unit(left, variable), variable.get("unit"), variable.get("coordinate_role"))
        bounds = [None if value is None else rational(a) * value + rational(b) for value in (low, high)]
        if a < 0:
            bounds.reverse()
        for side in axes:
            declared = side[index].get("domain") or [None, None]
            if any(limit is not None and (value is None or (value < rational(limit) if edge == 0 else value > rational(limit)))
                   for edge, (value, limit) in enumerate(zip(bounds, declared, strict=True))):
                raise ValueError("Comparison domain exceeds one original input applicability; no silent intersection")
        variable["domain"] = bounds
        working[variable["column"]] = [None if value is None else str(value) for value in bounds]
    return variables, {"public_domain": deepcopy(domain), "working_domain_exact": working,
                       "input_units": {v["column"]: public_unit(left, v) for v in variables},
                       "scope": "Requested axis domain intersected with both original guards; original subjects and coefficient conditions unchanged"}


def _public_input_domains(schema):
    """Declared source-axis bounds through the exact frozen numerical map."""
    from .domains import domain_variables
    from .symbolic_analysis import rational

    source = _working_axis_variables(schema)
    if source is None:
        # Callers retain unknown for joint/chart proofs. Source bounds remain
        # useful for validating the declared public request without asserting
        # they describe the complete joint region.
        source = input_variables(schema)
        axes = _axis_regions((schema.get("input_geometry") or {}).get("domain"))
        if axes:
            source = domain_variables(source, {"kind": "intersection", "regions": axes})
    result = {}
    for definition in source:
        coordinate = frozen_coordinate(schema, definition)
        if coordinate is None:
            a, b = quantity_conversion(public_unit(schema, definition), definition.get("unit"), definition.get("coordinate_role"))
        else:
            a, b = coordinate["scale"], coordinate["offset"]
        bounds = [None if x is None else (rational(x) - rational(b)) / rational(a)
                  for x in (definition.get("domain") or [None, None])]
        result[definition["column"]] = bounds if a > 0 else bounds[::-1]
    return result


def _domain_conditions(guards):
    """Comparable sufficient real-domain conditions, after each state's binding."""
    import sympy as sp

    from .symbolic_analysis import guard_relation

    conditions = []
    for guard, operand in guards:
        relation = guard_relation(guard, operand)
        if relation is sp.true:
            continue
        conditions.append(sp.srepr(relation) if relation is not None else
                          repr((guard["relation"], sp.srepr(operand), guard.get("lower"), guard.get("upper"))))
    return sorted(set(conditions))


def _converted_guards(equation, variables, substitutions=None):
    _, _, convert = _sympy_context(equation, variables)
    return [(guard, convert(guard["expression"]).subs(substitutions or {}))
            for guard in formula_guards(equation) if guard["relation"] != "quantity"]


def _property(declaration, request):
    """Interpret a property in declared public coordinates, independently of data."""

    from .coordinates import source_formula
    from .symbolic_analysis import bounded_property, rational

    if not isinstance(request, dict):
        raise ValueError("Property request must be an object")
    kind = request.get("kind")
    if kind not in {"defined", "sign", "monotonicity", "range"}:
        raise ValueError("Property kind is defined, sign, monotonicity or range")
    allowed = {"id", "kind", "domain", "at", "coefficients", "domain_policy"} | {
        "defined": set(), "sign": {"relation"}, "monotonicity": {"variable", "direction"}, "range": {"bounds"},
    }[kind]
    if set(request) - allowed:
        raise ValueError("Unsupported setting for this property kind")
    domain_policy = request.get("domain_policy", "whole")
    if domain_policy not in {"whole", "admissible"} or (kind == "defined" and domain_policy != "whole"):
        raise ValueError("Property domain_policy is whole or admissible; defined requires whole")
    if kind == "sign" and request.get("relation") not in {"nonnegative", "positive", "nonpositive", "negative"}:
        raise ValueError("Sign relation is nonnegative, positive, nonpositive or negative")
    if kind == "monotonicity" and request.get("direction") not in {"nondecreasing", "increasing", "nonincreasing", "decreasing"}:
        raise ValueError("Monotonicity needs an explicit direction")
    if kind == "range" and (not isinstance(request.get("bounds"), list) or len(request["bounds"]) != 2
                            or request["bounds"] == [None, None]):
        raise ValueError("Range needs a nonempty lower/upper pair of value/unit quantities")
    if not isinstance(request.get("domain", {}), dict) or not isinstance(request.get("at", {}), dict):
        raise ValueError("Property domain and fixed inputs must be objects")
    coefficient_scope = request.get("coefficients", "fixed")
    if coefficient_scope not in {"fixed", "family"}:
        raise ValueError("Property coefficients are fixed or family")
    schema, original = declaration["schema"], declaration["equation"]
    equation, variables = source_formula(original, schema)
    expression, symbols, _ = _sympy_context(equation, variables)
    public_domains = _public_input_domains(schema)
    columns = {v["column"]: v for v in variables}
    if (set(request.get("domain", {})) | set(request.get("at", {}))) - columns.keys():
        raise ValueError("Property domain/at must use declared public input columns")
    if set(request.get("domain", {})) & set(request.get("at", {})):
        raise ValueError("A property input cannot be both fixed and varied")
    box, substitutions, declared = {}, {}, {}
    for column, variable in columns.items():
        limits = public_domains[column]
        declared[column] = [None if x is None else str(x) for x in limits]
        requested = request.get("domain", {}).get(column)
        if requested is not None:
            if (not isinstance(requested, list) or len(requested) != 2
                    or any(x is not None and (type(x) not in (int, float) or not np.isfinite(x)) for x in requested)):
                raise ValueError("Property domain is a public-unit lower/upper pair")
            requested = [None if x is None else rational(x) for x in requested]
            if any(old is not None and (new is None or (new < old if side == 0 else new > old))
                   for side, (old, new) in enumerate(zip(limits, requested, strict=True))):
                raise ValueError("Property domain exceeds the declared input applicability")
            limits = requested
        if limits[0] is not None and limits[1] is not None and limits[0] > limits[1]:
            raise ValueError("Property domain bounds must be ordered")
        symbol = symbols[variable["id"]]
        if column in request.get("at", {}):
            value = request["at"][column]
            if type(value) not in (int, float) or not np.isfinite(value):
                raise ValueError("Property fixed inputs must be finite public-unit numbers")
            value = rational(value)
            if (limits[0] is not None and value < limits[0]) or (limits[1] is not None and value > limits[1]):
                raise ValueError("Property fixed input is outside its declared applicability")
            substitutions[symbol] = value
        else:
            box[symbol] = tuple(limits)
    missing = _missing(original)
    base = {"id": request.get("id", kind), "kind": kind, "request": deepcopy(request),
            "coordinates": "public source inputs and public output; coefficient bounds in saved working units",
            "input_units": {k: v.get("unit") for k, v in columns.items()},
            "output_unit": public_unit(schema, schema["target"]), "coefficient_scope": coefficient_scope,
            "declared_input_domains": declared,
            "symbol_bindings": {str(symbols[v["id"]]): {"input": v["column"], "unit": v.get("unit")} for v in variables},
            "expression": equation_text(equation, variables, parameter_names=True),
            "domain_policy": domain_policy, "status": "unknown", "truth": None}
    if coefficient_scope == "fixed" and missing:
        return {**base, "reason": "Fixed-coefficient property requires explicit coefficient values: " + ", ".join(missing)}
    admissibility = _coefficient_admissibility(declaration, family=coefficient_scope == "family")
    base["coefficient_admissibility"] = admissibility
    free = [name for name, parameter in original["parameters"].items()
            if parameter.get("trainable") and not parameter.get("tied_to")]
    try:
        family_bounds = dict(zip(free, free_parameter_bounds(original, free), strict=True)) if coefficient_scope == "family" else {}
    except ValueError as error:
        return {**base, "reason": "Family bounds could not be established: " + str(error)}
    for name, parameter in original["parameters"].items():
        symbol = symbols[name]
        if coefficient_scope == "fixed" or not parameter.get("trainable"):
            if "value" not in parameter and not parameter.get("tied_to"):
                return {**base, "reason": "A fixed coefficient has no declared value: " + name}
            if not parameter.get("tied_to"):
                substitutions[symbol] = rational(parameter["value"])
        elif not parameter.get("tied_to"):
            box[symbol] = tuple(None if x is None else rational(x) for x in family_bounds[name])
            base["symbol_bindings"][str(symbol)] = {"parameter": name, "unit": parameter.get("unit")}
    expression = expression.subs(substitutions)
    guards = _converted_guards(equation, variables, substitutions)
    if _working_axis_variables(schema) is None:
        return {**base, "reason": "Joint input constraints require their own symbolic feasible domain; no bounding box replacement"}
    relation, derivative, lower, upper = request.get("relation"), None, None, None
    if kind == "sign" and relation not in {"nonnegative", "positive", "nonpositive", "negative"}:
        raise ValueError("Sign relation is nonnegative, positive, nonpositive or negative")
    if kind == "monotonicity":
        variable = request.get("variable")
        if variable not in columns or variable in request.get("at", {}):
            raise ValueError("Monotonicity needs one varied public input variable")
        directions = {"nondecreasing": "nonnegative", "increasing": "positive",
                      "nonincreasing": "nonpositive", "decreasing": "negative"}
        if request.get("direction") not in directions:
            raise ValueError("Monotonicity needs an explicit direction")
        derivative = symbols[columns[variable]["id"]]
        relation = directions[request["direction"]]
    if kind == "range":
        bounds = request.get("bounds")
        if not isinstance(bounds, list) or len(bounds) != 2 or bounds == [None, None]:
            raise ValueError("Range needs a nonempty lower/upper pair of value/unit quantities")
        converted = []
        for bound in bounds:
            if bound is None:
                converted.append(None)
                continue
            if (not isinstance(bound, dict) or set(bound) != {"value", "unit"}
                    or type(bound["value"]) not in (int, float) or not np.isfinite(bound["value"])):
                raise ValueError("A range endpoint needs a finite value and unit")
            a, b = quantity_conversion(bound["unit"], base["output_unit"], schema["target"].get("coordinate_role"))
            converted.append(rational(bound["value"]) * rational(a) + rational(b))
        lower, upper = converted
        if lower is not None and upper is not None and lower > upper:
            raise ValueError("Output range endpoints must be ordered")
    result = bounded_property(expression, box=box, guards=guards, kind=kind, relation=relation,
                              derivative=derivative, lower=lower, upper=upper, domain_policy=domain_policy)
    if (admissibility.get("unresolved_input_existence_only") and result["status"] == "proved"
            and result.get("declared_domain_defined") is True):
        admissibility = {**admissibility, "status": "proved", "nonempty_status": "proved",
                         "reason": "The property proof establishes every retained guard throughout the nonempty input/coefficient box; this supplies a common model-input existence certificate"}
        base["coefficient_admissibility"] = admissibility
    witness = result.get("counterexample", {})
    if (admissibility.get("unresolved_input_existence_only") and result["status"] == "refuted"
            and ("value_exact" in witness or {"left", "right"} <= witness.keys())):
        # These are the existing bounded_property owner's defined value/ordered
        # pair witnesses, not its undefined-guard or domain-violation probes.
        admissibility = {**admissibility, "status": "proved", "nonempty_status": "proved",
                         "membership_scope": "The counterexample coefficient state only; not every state in the outer box",
                         "reason": "The exact counterexample contains original-guard-valid model input(s) at the same bounded coefficient state"}
        base["coefficient_admissibility"] = admissibility
    if admissibility["status"] != "proved":
        # Preserve the actual proxy calculation, including a box witness, but
        # do not attach that witness to the claim about the original family.
        sufficient = result["status"] == "proved"
        result = {"status": "inapplicable" if admissibility["status"] == "refuted" else "unknown", "truth": None,
                  "reason": admissibility["reason"], "outer_box_evidence": result,
                  "conditional_sufficient_proof": sufficient,
                  "conditional_scope": "If the original coefficient family is nonempty and admissible, a proof on its outer box suffices; a box counterexample need not belong to that family"}
    answer = {**base, **result, "domain": {str(k): [None if x is None else str(x) for x in v] for k, v in box.items()}}
    _property_counterexample(answer, declaration)
    return answer


def _cse_display(replacements, reduced, equation, schema, symbols):
    """Serialize the saved CSE objects through the frozen public coordinates."""
    import sympy as sp
    from sympy.printing.str import StrPrinter

    from .coordinates import _source_expression_map
    from .equation_output import _text_name, latex_name
    from .symbolic_analysis import rational

    substitutions, variables, scale, offset = _source_expression_map(schema)
    # Reuse the ordinary symbolic converter for the existing coordinate ASTs;
    # this only composes the numerical maps used by equation presentation.
    _, public_symbols, convert = _sympy_context({**equation, "ast": {"const": 0}}, variables)
    text_names, latex_names = {}, {}

    def named(text, latex):
        symbol = sp.Dummy(real=True)
        text_names[symbol], latex_names[symbol] = text, latex
        return symbol

    class DisplayPrinter(StrPrinter):
        def _print_Dummy(self, expression):
            return text_names[expression]

    printer = DisplayPrinter()
    names = {public_symbols[variable["id"]]: named(_text_name(variable["column"]), latex_name(variable["column"])) for variable in variables}
    names.update({public_symbols[name]: named("coef[" + repr(name) + "]", r"\theta_{" + latex_name(name) + "}")
                  for name, parameter in equation["parameters"].items()
                  if not parameter.get("tied_to")})
    display = {symbols[name]: convert(tree).xreplace(names) for name, tree in substitutions.items()}
    display.update({symbols[name]: names[public_symbols[name]] for name, parameter in equation["parameters"].items()
                    if not parameter.get("tied_to")})
    bindings = [{"symbol": str(symbols[variable["id"]]), "kind": "input", "id": variable["id"],
                 "name": variable["column"], "public_expression": printer.doprint(display[symbols[variable["id"]]]),
                 "unit": variable.get("unit")} for variable in schema["variables"]]
    bindings.extend({"symbol": str(symbols[name]), "kind": "parameter", "name": name,
                     "display_name": text_names[names[public_symbols[name]]], "unit": parameter.get("unit")}
                    for name, parameter in equation["parameters"].items() if not parameter.get("tied_to"))
    bindings.extend({"kind": "public_input", "name": variable["column"], "display_name": _text_name(variable["column"]),
                     "unit": variable.get("unit")} for variable in variables)
    occupied = {variable["column"] for variable in variables} | set(equation["parameters"]) | {schema["target"]["column"]}
    definitions = []
    index = 1
    for alias, expression in replacements:
        while "t" + str(index) in occupied:
            index += 1
        name = "t" + str(index)
        occupied.add(name)
        index += 1
        display[alias] = named(name, "t_{" + name[1:] + "}")
        value = expression.xreplace(display)
        definitions.append({"symbol": name, "expression": printer.doprint(value), "latex": sp.latex(value, symbol_names=latex_names)})
        bindings.append({"symbol": str(alias), "kind": "display_alias", "name": name,
                         "meaning": "Common-subexpression display abbreviation, not an independent input or coefficient"})
    value = ((reduced - rational(offset)) / rational(scale)).xreplace(display)
    return {"display_definitions": definitions, "display_expression": printer.doprint(value), "display_latex": sp.latex(value, symbol_names=latex_names),
            "display_symbol_bindings": bindings,
            "display_coordinates": "public inputs and output; original coefficient meanings; CSE aliases abbreviate working intermediate values"}


def _analyze_formula(plan, *, run_dir):
    """Analyze declared real formulas without data preparation, scoring or fitting."""
    import sympy as sp

    options = deepcopy(plan.get("options", {})) if isinstance(plan, dict) else {}
    allowed = {"forms", "paths", "surfaces", "reference", "boundaries", "parameter_maps", "compare", "dimensionless", "stability",
               "reparameterize", "scales", "reductions", "max_wall_seconds", "properties", "quantities", "sobol"}
    if not isinstance(options, dict) or options.keys() - allowed:
        raise ValueError("Unknown formula analysis option")
    if not isinstance(options.get("properties", []), list):
        raise ValueError("Properties must be an explicit list of requests")
    declaration = _declaration(plan)
    equation, schema = declaration["equation"], declaration["schema"]
    if declaration.get("source", {}).get("native_output_id") and "native_evidence" not in declaration["source"]:
        raise ValueError("Standalone native mathematics needs its closed original native evidence; use the native record source")
    comparison_formulas, comparison_requests = _freeze_comparisons(options.get("compare", []))
    frozen_request = deepcopy(options)
    if "compare" in frozen_request:
        frozen_request["compare"] = comparison_requests
    directory = Path(run_dir).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "formula.json", declaration, max_bytes=_MAX_FORMULA_BYTES)
    write_json(directory / "request.json", frozen_request)
    expression, symbols, _ = _sympy_context(equation, schema["variables"])
    missing = _missing(equation)
    result = {"result_kind": "formula.analysis/v2", "outcome": "ok", "id": declaration["id"],
              "formula_sha256": digest(directory / "formula.json"), "schema_sha256": value_digest(schema),
              "missing_parameters": missing, "coordinates": declaration["coordinates"],
              "coefficient_condition_rows": coefficient_condition_metadata(declaration)["coefficient_condition_rows"],
              "structure": inspect_formula(equation, schema["variables"]), "conditions": formula_guards(equation),
              "parts": _parts(equation, schema["variables"], schema["target"]), "transformations": [],
              "boundaries": [], "parameter_maps": [], "dimensionless": [], "equivalence": [],
              "comparison_formulas": pack_hypotheses(comparison_formulas),
              "paths": [], "surfaces": [], "properties": [], "stability": [], "stability_components": [], "perturbations": []}
    # JSON cannot encode the sets used by structural inspection.
    result["structure"] = {key: sorted(value) if isinstance(value, set) else value for key, value in result["structure"].items()}
    with unit_policy(schema):
        result["coefficient_units"] = infer_coefficient_units(equation, schema["variables"], schema["target"])
        non_admitted = declaration.get("source", {}).get("native_admission") is not None
        prediction = None if missing or non_admitted else _prediction(declaration)
        if non_admitted:
            result["native_admission"] = deepcopy(declaration["source"]["native_admission"])
            result["native_output_id"] = declaration["source"]["native_output_id"]
            result["formal_semantics"] = deepcopy(declaration["source"]["formal_semantics"])
            result["numerical_availability"] = deepcopy(declaration["source"]["numerical_availability"])
            result["native_state"] = deepcopy(declaration["source"]["native_state"])
            result["mathematical_state"] = deepcopy(declaration["source"]["mathematical_state"])
            result["prediction_unavailable_reason"] = declaration["source"]["numerical_availability"]["reason"]
        result["comparison_predictions"], right_predictions = _save_comparison_predictions(directory, comparison_formulas)
        from .question_results import analyze_quantities

        result["quantities"] = analyze_quantities(declaration, options.get("quantities", {}), prediction=prediction)
        if "sobol" in options:
            from .equation_evaluation.sensitivity import sobol_indices

            result["sobol"] = sobol_indices(options["sobol"], prediction, schema)
        for request in options.get("properties", []):
            result["properties"].append(_property(declaration, request))
        if prediction is not None:
            save_prediction(directory / "prediction.json", prediction)
            result["prediction"] = "prediction.json"
            result["bound_equation"] = prediction.equation
            result["paths"] = _sample_paths(declaration, prediction, options)
            result["surfaces"] = _sample_surfaces(prediction.record, prediction.schema,
                                                  _surface_inputs(prediction.schema, options.get("surfaces", [])))
        else:
            # Input requests remain valid declarations without inventing a
            # numerical coefficient state, values or masks.
            _path_inputs(schema, options)
            _surface_inputs(schema, options.get("surfaces", []))
            for field in ("paths", "surfaces"):
                result[field] = [{"outcome": "unavailable", "request_index": index, "id": request["id"],
                                  "request": deepcopy(request), "missing_parameters": deepcopy(missing),
                                  "reason": result.get("prediction_unavailable_reason",
                                      "Missing coefficient values; bind the declaration before numerical evaluation")}
                                 for index, request in enumerate(options.get(field, []))]
        for index, request in enumerate(options.get("forms", [])):
            request = {"kind": request} if isinstance(request, str) else request
            kind = request["kind"]
            try:
                if kind == "cse":
                    replacements, reduced = sp.cse(expression, order="canonical")
                    item = {"kind": kind, "outcome": "ok", "definitions": [(str(a), str(b)) for a, b in replacements],
                            "expression": str(reduced[0]), "equation": compact_equation(equation),
                            **_cse_display(replacements, reduced[0], equation, schema, symbols)}
                else:
                    if kind not in {"factor", "expand", "cancel", "collect"}:
                        raise ValueError("Targeted form is factor, expand, cancel, collect or cse")
                    transformed = (sp.collect(expression, symbols[request["variable"]]) if kind == "collect" else
                                   getattr(sp, kind)(expression))
                    new = {"schema_version": 3, "ast": _from_sympy(transformed, symbols, equation["parameters"]),
                           "parameters": deepcopy(equation["parameters"]), "guards": formula_guards(equation),
                           "arithmetic": equation.get("arithmetic", "strict_real")}
                    if request.get("preserve_float_mask"):
                        new["guards"].append({"expression": expanded_equation(equation)["ast"], "relation": "finite",
                                              "origin": "original Float intermediate validity"})
                    inspect_formula(new, schema["variables"])
                    item = {"kind": kind, "outcome": "ok", "equation": new, "expression": str(transformed),
                            "equivalence_scope": "Exact real algebra on original guards; Float order may differ"}
                derived_declaration = {**deepcopy(declaration), "id": declaration["id"] + "/" + kind + f"-{index}",
                                       "equation": item["equation"], "source": {**deepcopy(declaration.get("source", {})),
                                           "formula_sha256": result["formula_sha256"], "operation": request}}
                _mark_mathematical_state(derived_declaration)
                path = directory / "derived" / f"{index:03d}" / "prediction.json"
                path.parent.mkdir(parents=True)
                write_json(path.with_name("formula.json"), derived_declaration, max_bytes=_MAX_FORMULA_BYTES)
                item["formula"] = path.with_name("formula.json").relative_to(directory).as_posix()
                if prediction is not None:
                    derived = _prediction(derived_declaration)
                    save_prediction(path, derived)
                    item["prediction"] = path.relative_to(directory).as_posix()
                    item["paths"] = _sample_paths(declaration, derived, options)
                    item["surfaces"] = _sample_surfaces(derived.record, derived.schema,
                                                        _surface_inputs(derived.schema, options.get("surfaces", [])))
                result["transformations"].append(item)
            except (ValueError, KeyError, NotImplementedError, OverflowError, TypeError) as error:
                result["transformations"].append({"kind": kind, "outcome": "unavailable", "reason": str(error)})
        for request in options.get("boundaries", []):
            public_request = deepcopy(request)
            try:
                from .coordinates import source_formula

                public_equation, public_variables = source_formula(equation, schema)
                public_expression, public_symbols, _ = _sympy_context(public_equation, public_variables)
                ids = {v["column"]: v["id"] for v in public_variables}
                working_ids = {v["id"]: v["column"] for v in schema["variables"]}
                request = deepcopy(request)
                request["variable"] = ids.get(request["variable"], ids.get(working_ids.get(request["variable"]), request["variable"]))
                request["at"] = {ids.get(k, ids.get(working_ids.get(k), k)): v for k, v in request.get("at", {}).items()}
                if isinstance(request.get("value"), dict):
                    value = request["value"]
                    if set(value) != {"value", "unit"}:
                        raise ValueError("A threshold value needs value and unit")
                    scale, shift = quantity_conversion(value["unit"], public_unit(schema, schema["target"]), schema["target"].get("coordinate_role"))
                    request["value"] = float(apply_coordinate(value["value"], scale, shift))
                display_symbols = {public_symbols[variable["id"]]: sp.Symbol(variable["column"], **public_symbols[variable["id"]].assumptions0)
                                   for variable in public_variables}
                display_symbols.update({public_symbols[name]: sp.Symbol(name, **public_symbols[name].assumptions0)
                                        for name, parameter in public_equation["parameters"].items() if not parameter.get("tied_to")})
                try:
                    entry = _boundary(public_expression, public_symbols, request, public_equation,
                        schema=schema, variables=public_variables, display_symbols=display_symbols)
                except (ValueError, KeyError, NotImplementedError, TypeError) as error:
                    entry = {"request": request, "effective_request": _effective_boundary_request(request),
                             "outcome": "unavailable", "reason": str(error)}
                entry["symbol_bindings"] = {str(public_symbols[variable["id"]]): {"kind": "input", "id": variable["id"],
                    "name": variable["column"], "unit": variable.get("unit")} for variable in public_variables}
                entry["symbol_bindings"].update({str(public_symbols[name]): {"kind": "parameter", "name": name,
                    "unit": parameter.get("unit")} for name, parameter in public_equation["parameters"].items() if not parameter.get("tied_to")})
                entry["coordinates"] = "public source inputs and public output"
                entry["input_units"] = {v["column"]: v.get("unit") for v in public_variables}
                entry["output_unit"] = public_unit(schema, schema["target"])
                entry["applicability_scope"] = "Original declared public applicability and retained real operator guards are both respected; no extrapolation or silent clipping"
                entry["declared_input_domains"] = {name: [None if x is None else str(x) for x in bounds]
                                                   for name, bounds in _public_input_domains(schema).items()}
                entry["declared_input_domain_coordinates"] = "Public source inputs through the saved numerical coordinate map"
                entry["declared_joint_domain"] = deepcopy((schema.get("input_geometry") or {}).get("domain"))
                entry["request_public"] = public_request
                result["boundaries"].append(entry)
            except (ValueError, KeyError, NotImplementedError, TypeError) as error:
                result["boundaries"].append({"request": request, "request_public": public_request,
                                             "effective_request": _effective_boundary_request(request),
                                             "outcome": "unavailable", "reason": str(error)})
        operations = [("reparameterize", options.get("reparameterize")), ("scales", options.get("scales"))]
        operations.extend(("reduction", request) for request in options.get("reductions", []))
        for kind, request in operations:
            if request is None:
                continue
            try:
                if kind == "reparameterize":
                    mapped, detail = _mapped_equation(declaration, request), {
                        "definitions": request["definitions"], "inverse": request.get("inverse"),
                        "scope": "Original independent coefficient coordinates/feasible set retained; no invented inverse"}
                elif kind == "scales":
                    mapped, detail = _scaled_equation(declaration, request)
                else:
                    mapped, detail = _reduced_equation(declaration, request)
                item = {"kind": kind, "outcome": "ok", "equation": mapped, **detail}
                target = directory / "derived" / f"{len(result['transformations']):03d}"
                target.mkdir(parents=True)
                derived_declaration = {**deepcopy(declaration), "equation": mapped,
                                       "id": declaration["id"] + "/" + kind,
                                       "source": {**deepcopy(declaration.get("source", {})),
                                                  "formula_sha256": result["formula_sha256"], "operation": kind, "request": request}}
                _mark_mathematical_state(derived_declaration)
                write_json(target / "formula.json", derived_declaration, max_bytes=_MAX_FORMULA_BYTES)
                item["formula"] = (target / "formula.json").relative_to(directory).as_posix()
                if prediction is not None:
                    derived = _prediction(derived_declaration)
                    save_prediction(target / "prediction.json", derived)
                    item["prediction"] = (target / "prediction.json").relative_to(directory).as_posix()
                    item["paths"] = _sample_paths(derived_declaration, derived, options)
                    item["surfaces"] = _sample_surfaces(derived.record, derived.schema,
                                                        _surface_inputs(derived.schema, options.get("surfaces", [])))
                result["transformations"].append(item)
            except (ValueError, KeyError, NotImplementedError, TypeError, OverflowError) as error:
                result["transformations"].append({"kind": kind, "outcome": "unavailable", "reason": str(error)})
        for index, request in enumerate(options.get("parameter_maps", [])):
            mapped = parse_formula_expression(request["expression"], [], parameters=equation["parameters"])
            evidence = infer_quantity_unit(equation, schema["variables"], schema["target"], mapped["ast"])
            item = {**deepcopy(request), "equation": mapped, "unit_evidence": evidence,
                    "guards": formula_guards(mapped), "inverse": request.get("inverse"),
                    "scope": "Derived quantity; original independent coefficients and feasible set unchanged"}
            [quantity] = analyze_quantities(declaration, {f"parameter_map_{index + 1}": {
                "definition": {"expression": request["expression"]},
                "unit": request.get("unit", evidence.get("unit") if evidence["status"] == "unique" else None)}},
                prediction=prediction)
            item.update(quantity=quantity, coefficient_family=quantity.get("coefficient_family"),
                        value=quantity["value"], valid=quantity["valid"])
            result["parameter_maps"].append(item)
        for reference in comparison_requests:
            tolerance = reference.get("tolerance")
            right = comparison_formulas[reference["right_index"]]
            complete = not missing and not _missing(right["equation"])
            bindings = {"left_binding": _formula_binding(declaration), "right_binding": _formula_binding(right),
                        "right_index": reference["right_index"], "request": deepcopy(reference),
                        "coefficient_scope": "fixed" if complete else "family"}
            comparison_axes, comparison_domain = None, None
            if "domain" in reference:
                comparison_axes, comparison_domain = _comparison_axis_domain(schema, right["schema"], reference["domain"])
                if comparison_axes is None:
                    result["equivalence"].append({"right": right["id"], **bindings, "outcome": "unavailable", "reason": comparison_domain})
                    continue
            elif right["schema"] != schema:
                result["equivalence"].append({"right": right["id"], **bindings, "outcome": "unavailable", "reason": "Coordinate/domain contexts differ"})
                continue
            rexpr, rnames, _ = _sympy_context(right["equation"], schema["variables"])
            rexpr = rexpr.xreplace({rnames[name]: symbols[name] for name in rnames if name in symbols})
            left_frozen, right_frozen = expression, rexpr
            if complete:
                # Freeze each parameter independently BEFORE aligning any names.
                right_frozen, rnames, _ = _sympy_context(right["equation"], schema["variables"])
                right_frozen = right_frozen.subs({rnames[k]: sp.Rational(Fraction(p["value"]))
                                                 for k, p in with_parameters(right["equation"], [], [])["parameters"].items()})
                left_frozen = left_frozen.subs({symbols[k]: sp.Rational(Fraction(p["value"]))
                                               for k, p in prediction.equation["parameters"].items()})
            declarations_equal = equation["parameters"] == right["equation"]["parameters"]
            from .symbolic_analysis import compare_real, exact_zero, rational

            evidence = {"mathematical_equality": None, "equality_status": "unknown",
                        "equality_evidence": {"reason": "Different unvalued coefficient declarations; no feasible-family map established"}}
            domain_conditions_match = None
            domain_evidence = {}
            admissibility = {"left": _coefficient_admissibility(declaration, family=not complete),
                             "right": _coefficient_admissibility(right, family=not complete)}
            if complete or declarations_equal:
                left_sub = ({symbols[k]: rational(p["value"]) for k, p in prediction.equation["parameters"].items()}
                            if complete else {})
                right_sub = ({rnames[k]: rational(p["value"]) for k, p in with_parameters(right["equation"], [], [])["parameters"].items()}
                             if complete else {})
                if not complete:
                    left_sub = {symbols[k]: rational(p["value"]) for k, p in equation["parameters"].items()
                                if not p.get("trainable") and not p.get("tied_to") and "value" in p}
                    right_sub = {rnames[k]: rational(p["value"]) for k, p in right["equation"]["parameters"].items()
                                 if not p.get("trainable") and not p.get("tied_to") and "value" in p}
                    left_frozen = expression.subs(left_sub)
                    right_frozen = rexpr.subs(left_sub)
                bounds_error = None
                try:
                    axis_variables = comparison_axes if comparison_domain is not None else _working_axis_variables(schema)
                except ValueError as error:
                    axis_variables = None
                    bounds_error = "Input applicability has no valid axis intersection: " + str(error)
                box_variables = schema["variables"] if axis_variables is None else axis_variables
                box = _math_box(box_variables, symbols)
                if not complete:
                    free = [name for name, p in equation["parameters"].items() if p.get("trainable") and not p.get("tied_to")]
                    try:
                        for name, bounds in zip(free, free_parameter_bounds(equation, free), strict=True):
                            box[symbols[name]] = tuple(None if x is None else rational(x) for x in bounds)
                    except ValueError as error:
                        bounds_error = bounds_error or str(error)
                right_guards = _converted_guards(right["equation"], schema["variables"], right_sub)
                if not complete:
                    right_guards = [(g, operand.xreplace({rnames[k]: symbols[k] for k in rnames if k in symbols}))
                                    for g, operand in right_guards]
                left_guards = _converted_guards(equation, schema["variables"], left_sub)
                domain_evidence = {"left_conditions": _domain_conditions(left_guards),
                                   "right_conditions": _domain_conditions(right_guards),
                                   "coefficient_scope": "Each state's independently bound values" if complete else "Identical declared coefficient coordinates"}
                domain_conditions_match = domain_evidence["left_conditions"] == domain_evidence["right_conditions"]
                if bounds_error is None:
                    evidence = compare_real(left_frozen, right_frozen, box=box,
                        left_guards=left_guards, right_guards=right_guards,
                        joint_domain=axis_variables is None)
                else:
                    evidence = {"mathematical_equality": None, "equality_status": "unknown",
                                "equality_evidence": {"reason": "Exact comparison bounds could not be established: " + bounds_error}}
            if evidence.get("equality_evidence", {}).get("common_domain_nonempty"):
                for side, item in admissibility.items():
                    if item.get("unresolved_input_existence_only"):
                        admissibility[side] = {**item, "status": "proved", "nonempty_status": "proved",
                            "membership_scope": "Nonempty original-guard-valid common domain; not every state in the outer coefficient box",
                            "reason": "The exact comparison establishes original-guard-valid common model input(s) and coefficient state"}
            if any(item["status"] != "proved" for item in admissibility.values()):
                reason = "; ".join(side + ": " + item["reason"] for side, item in admissibility.items() if item["status"] != "proved")
                evidence = {"mathematical_equality": None, "equality_status": "unknown",
                            "equality_evidence": {"reason": reason, "outer_box_evidence": evidence,
                                "conditional_sufficient_proof": evidence.get("mathematical_equality") is True,
                                "scope": "Equality on an outer domain is sufficient only conditional on a nonempty admissible original family; outer-box counterexamples do not certify membership"}}
            entry = {"right": right["id"], **bindings, "outcome": "ok", **evidence,
                     "coefficient_admissibility": admissibility,
                     "same_saved_state": equation == right["equation"],
                     "same_parameter_declarations": declarations_equal,
                     "family_equivalence": "not established",
                     "same_guard_descriptions": [{k: v for k, v in g.items() if k != "origin"} for g in formula_guards(equation) if g["relation"] != "quantity"] ==
                                                [{k: v for k, v in g.items() if k != "origin"} for g in formula_guards(right["equation"]) if g["relation"] != "quantity"],
                     "scope": "Equality on common real domain only; guards and Float behavior are separate. No approximate transitive groups"}
            entry["same_bound_domain_conditions"] = domain_conditions_match
            entry["domain_evidence"] = domain_evidence
            entry["domain_equivalence"] = (("Identical retained real-domain conditions on the explicit comparison domain"
                                            if comparison_domain is not None else
                                            "Identical original real-domain conditions after coefficient binding and input schema")
                                           if domain_conditions_match and all(item["status"] == "proved" for item in admissibility.values())
                                           else "Not established")
            if comparison_domain is not None:
                from .symbolic_analysis import bounded_property

                entry["comparison_domain"] = comparison_domain
                whole = {}
                for side in ("left", "right"):
                    if (not (complete or declarations_equal) or bounds_error is not None
                            or admissibility[side]["status"] != "proved" or admissibility[side].get("unresolved_input_existence_only")):
                        whole[side] = {"status": "unknown", "reason": "Complete admissible coefficient scope and exact whole-domain bounds are required"}
                    else:
                        value, guards = (left_frozen, left_guards) if side == "left" else (right_frozen, right_guards)
                        whole[side] = bounded_property(value, box=box, guards=guards, kind="defined")
                entry["whole_domain_definition"] = whole
                full = ("refuted" if any(item["status"] == "refuted" for item in whole.values()) or entry["equality_status"] == "refuted" else
                        "proved" if all(item["status"] == "proved" for item in whole.values()) and entry["equality_status"] == "proved_equal" else "unknown")
                entry["whole_domain_substitution"] = {"status": full,
                    "scope": "Both formulas defined and equal at every requested real input and applicable coefficient state; not Float equivalence or physical validity",
                    "reason": "Requires both whole-domain definition and common-domain equality; common-domain equality alone is insufficient"}
            family_admissibility = {"left": _coefficient_admissibility(declaration, family=True),
                                    "right": _coefficient_admissibility(right, family=True)}
            if not complete:
                family_admissibility = deepcopy(admissibility)
            entry["family_admissibility"] = family_admissibility
            if (declarations_equal and domain_conditions_match and exact_zero(expression - rexpr)[0] is True
                    and all(item["status"] == "proved" and item["nonempty_status"] == "proved"
                            for item in family_admissibility.values())
                    and evidence.get("equality_status") == "proved_equal"):
                entry["family_equivalence"] = "Identity coefficient map on identical declared feasible coordinates; symbolic real equality, not only the current values"
                if comparison_domain is not None:
                    entry["family_equivalence"] += "; restricted to the explicit comparison input domain"
            _comparison_counterexamples(entry, declaration, right)
            if complete and result["paths"]:
                other_prediction = right_predictions.get(reference["right_index"])
                if other_prediction is None:
                    entry["sampled_comparison_unavailable_reason"] = result["comparison_predictions"][reference["right_index"]]["reason"]
                    result["equivalence"].append(entry)
                    continue
                from .equation_evaluation.numerical import public_points, public_prediction

                entry["sampled_comparisons"] = []
                for path in result["paths"]:
                    X, _ = public_points(path["source_points"], schema)
                    a, av, aw, _, _ = public_prediction(prediction.record, X, schema)
                    b, bv, bw, _, _ = public_prediction(other_prediction.record, X, schema)
                    valid = av & bv
                    domain_valid = np.ones(len(X), dtype=bool)
                    if comparison_domain is not None:
                        for column, values in zip((v["column"] for v in input_variables(schema)), np.asarray(path["source_points"]).T, strict=True):
                            low, high = reference["domain"][column]
                            if low is not None:
                                domain_valid &= values >= low
                            if high is not None:
                                domain_valid &= values <= high
                        valid &= domain_valid
                    with np.errstate(all="ignore"):
                        working_delta = aw - bw
                    delta = np.full(len(X), np.nan)
                    for i in np.flatnonzero(valid & np.isfinite(working_delta)):
                        try:
                            delta[i] = output_difference(working_delta[i], schema)
                        except ValueError:
                            pass
                    valid &= np.isfinite(delta)
                    comparison = {"path_id": path["id"], "path_identity": path["path_identity"], "difference": _clean(delta.tolist()),
                                  "working_difference": _clean(working_delta.tolist()),
                                  "left": _clean(a.tolist()), "right": _clean(b.tolist()),
                                  "valid": valid.tolist(), "left_valid": av.tolist(), "right_valid": bv.tolist(),
                                  "unit": public_unit(schema, schema["target"]), "coordinates": "Public signed target difference; affine origin omitted"}
                    if comparison_domain is not None:
                        comparison["comparison_domain_valid"] = domain_valid.tolist()
                    if tolerance is not None:
                        if not isinstance(tolerance, dict) or set(tolerance) != {"absolute", "relative", "unit"}:
                            raise ValueError("Numerical comparison tolerance needs absolute, relative and unit")
                        absolute, relative = tolerance["absolute"], tolerance["relative"]
                        if any(type(v) not in (int, float) or not np.isfinite(v) or v < 0 for v in (absolute, relative)):
                            raise ValueError("Numerical tolerances must be finite and nonnegative")
                        scale, _ = quantity_conversion(tolerance["unit"], comparison["unit"], "difference")
                        absolute = abs(float(apply_coordinate(absolute, scale)))
                        with np.errstate(all="ignore"):
                            allowance = absolute + relative * np.maximum(abs(a), abs(b))
                        passes = valid & (abs(delta) <= allowance)
                        comparison["numerical_agreement"] = {
                            "request": deepcopy(tolerance), "within_tolerance": passes.tolist(),
                            "all_requested_points_agree": bool(passes.all()) if valid.all() else None,
                            "all_requested_points_valid": bool(valid.all()),
                            "meaning": "Finite requested points only; pairwise symmetric tolerance, no transitive clustering or family equivalence",
                        }
                    entry["sampled_comparisons"].append(comparison)
            result["equivalence"].append(entry)
        quantities = [*schema["variables"], {**schema["target"], "id": "output:" + schema["target"]["column"]},
                      *({**p, "id": "coefficient:" + name} for name, p in equation["parameters"].items())]
        if options.get("dimensionless"):
            specs = [unit_spec(q.get("unit")) for q in quantities]
            if any(s is None or s.offset or s.angle or s.cycle for s in specs):
                result["dimensionless"] = {"outcome": "unavailable", "reason": "Known multiplicative quantities without affine origins/angle/cycle required"}
            else:
                dimensions = sorted({name for s in specs for name, _ in s.dimensions})
                matrix = sp.Matrix([[sp.Rational(dict(s.dimensions).get(d, 0)) for s in specs] for d in dimensions])
                if not dimensions:
                    matrix = sp.zeros(0, len(specs))
                result["dimensionless"] = {"outcome": "ok", "quantities": [q["id"] for q in quantities],
                                           "powers": [[str(x) for x in vector] for vector in matrix.nullspace()],
                                           "meaning": "Nonunique dimensional basis; not a discovered law or physical scale"}
        if "stability" in options:
            stability_options = options["stability"]
            result["stability_components"] = _stability_components(declaration, stability_options, result["paths"])
            if prediction is not None:
                result["stability"] = _stability(prediction, result["paths"], stability_options.get("precision", 80))
                result["perturbations"] = _perturbations(declaration, prediction, result["paths"], stability_options)
    write_json(directory / "result.json", _clean(result))
    _manifest(directory, "formula_analysis")
    return directory


def _analysis_worker(connection, plan, run_dir):
    try:
        connection.send((True, str(_analyze_formula(plan, run_dir=run_dir))))
    except Exception as error:
        connection.send((False, type(error).__name__, str(error)))
    finally:
        connection.close()


def analyze_formula(plan, *, run_dir):
    """Save explicit formula analyses; an optional wall budget owns its worker."""
    options = plan.get("options", {}) if isinstance(plan, dict) else {}
    budget = options.get("max_wall_seconds") if isinstance(options, dict) else None
    if budget is None:
        return _analyze_formula(plan, run_dir=run_dir)
    if type(budget) not in (int, float) or not np.isfinite(budget) or budget <= 0:
        raise ValueError("max_wall_seconds must be positive and finite")
    import multiprocessing as mp

    context = mp.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    worker = context.Process(target=_analysis_worker, args=(child, plan, str(run_dir)))
    worker.start()
    child.close()
    try:
        if not parent.poll(budget):
            worker.terminate()
            worker.join()
            raise TimeoutError("Formula analysis exceeded its explicit wall budget; no complete result is declared")
        outcome = parent.recv()
        worker.join()
        if not outcome[0]:
            raise ValueError(f"Formula analysis {outcome[1]}: {outcome[2]}")
        return Path(outcome[1])
    finally:
        if worker.is_alive():
            worker.terminate()
            worker.join()
        parent.close()
