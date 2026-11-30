"""Faithful prediction views of explicit, ensemble and implicit native outputs.

No search, fitting, ranking or residual-to-target score conversion lives here.
"""

import hashlib
import warnings
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .coordinates import (
    input_membership,
    input_variables,
    observation_input_reasons,
    prediction_schema,
    target_observation_membership,
    target_prediction_membership,
)
from .data import decode_json, model_matrix, model_output, value_digest, write_json
from .domains import within_bounds
from .execution_views import execution_group, verify_subject
from .expressions import evaluate
from .metrics import weighted_rms
from .parameters import validate_coefficient_values

MAX_PREDICTION_BYTES = 20_000_000


def require_prediction_purpose(purpose):
    """A response/parameter analysis choice does not authorize target prediction."""
    if purpose != "local_prediction":
        raise ValueError("Predictive calibration/handoff requires a local_prediction-purpose choice")


def prediction_equations(record):
    if record.get("execution_view", {}).get("name") in {"residual", "native_only"}:
        return []
    if record["kind"] == "explicit":
        return [record["equation"]]
    if record["kind"] == "ensemble":
        return [member["equation"] for member in record["members"]]
    if record["kind"] == "implicit" and record.get("predictor") is not None:
        return [record["predictor"]]
    return []


def prediction_response_view(record):
    """The frozen composition to use when enclosing finite response arithmetic."""
    if record["kind"] != "ensemble":
        return {}
    view = record.get("execution_view", {})
    return {
        "weights": [member["weight"] for member in record["members"]],
        "probability": view.get("settings", {}).get("q") if view.get("name") == "weighted_quantile" else None,
        "member_domain": prediction_schema(record).get("member_target_domain"),
    }


def _group_valid(group, groups, length):
    if group is None:
        return None
    if groups is None or np.shape(groups) != (length,):
        raise ValueError(f"Prediction requires aligned literal experiment labels from column {group['column']}")
    return np.fromiter((isinstance(value, str) and value == group["value"] for value in groups), dtype=bool, count=length)


def ensemble_member_values(record, X, *, input_admitted):
    """Return every raw working member and mask; zero mass never hides invalidity."""
    verify_subject(record)
    schema = prediction_schema(record)
    variables = schema["variables"]
    _validate_ensemble_weights(record["members"])
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != len(variables):
        raise ValueError("Ensemble matrix must match its bound input order")
    from .units import unit_policy

    with unit_policy(schema):
        values = np.column_stack([evaluate(member["equation"], X, variables) for member in record["members"]])
    valid = np.isfinite(values) & within_bounds(values, schema["member_target_domain"])
    valid &= input_admitted[:, None]
    return values, valid


def _prediction_evaluation(record, X, *, groups=None, original_domain_checked=False, input_admitted=None):
    """Keep the actual execution stages separate from any scientific use decision."""
    verify_subject(record)
    schema = prediction_schema(record)
    variables = schema["variables"]
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != len(variables):
        raise ValueError("Prediction matrix must match its bound input order")
    if input_admitted is None:
        input_valid = input_membership(X, schema, original_domain_checked=original_domain_checked)
    else:
        input_valid = input_admitted
    group_valid = _group_valid(execution_group(record), groups, len(X))
    if group_valid is not None:
        input_valid = input_valid & group_valid
    equations = prediction_equations(record)
    if not equations:
        raise ValueError("No X-only prediction; an implicit residual is not a target predictor")
    if record["kind"] == "ensemble":
        members, valid = ensemble_member_values(record, X, input_admitted=input_valid)
        weights = np.asarray([member["weight"] for member in record["members"]], dtype=float)
        view = record["execution_view"]
        if view["name"] == "weighted_quantile":
            from .ensemble import weighted_formula_quantiles

            values = weighted_formula_quantiles(members, weights, [view["settings"]["q"]])[:, 0]
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                values = members @ weights
        view_valid = valid.all(axis=1) & np.isfinite(values)
    else:
        if group_valid is None:
            values = evaluate(equations[0], X, variables)
        else:
            values = np.full(len(X), np.nan)
            if group_valid.any():
                values[group_valid] = evaluate(equations[0], X[group_valid], variables)
        view_valid = np.isfinite(values)
    target_valid = target_prediction_membership(values, schema)
    return values, input_valid, view_valid, target_valid


def evaluate_prediction(record, X, *, groups=None):
    """Evaluate a bound record in its frozen working coordinates, retaining every row.

    The returned mask includes expression, ensemble, input and target domains.
    Callers must not reduce observations to valid rows when computing a score.
    """
    values, input_valid, view_valid, target_valid = _prediction_evaluation(record, X, groups=groups)
    return values, input_valid & view_valid & target_valid


def _observation_schema(schema, unit_definitions):
    if unit_definitions:
        coordinates = schema["unit_coordinates"]
        return {**schema, "unit_coordinates": {
            **coordinates, "unit_definitions": {**coordinates["unit_definitions"], **unit_definitions},
        }}
    return schema


def observed_input_valid(schema, X, source, readings, *, units=None, unit_definitions=None):
    """Admit saved rows in their original units and in any separately declared working region."""
    from .units import public_unit

    schema = _observation_schema(schema, unit_definitions)
    supplied = [public_unit(schema, variable) if units is None else units[variable["column"]]
                for variable in input_variables(schema)]
    reasons = observation_input_reasons(readings, source, schema, supplied)
    return np.equal(reasons, None) & input_membership(X, schema, original_domain_checked=True)


def evaluate_observed_prediction(record, X, source, readings, *, units=None, unit_definitions=None, groups=None):
    """Score saved observation rows using their original readings before chart roundoff."""
    admitted = observed_input_valid(
        prediction_schema(record), X, source, readings, units=units, unit_definitions=unit_definitions,
    )
    values, input_valid, view_valid, target_valid = _prediction_evaluation(
        record, X, groups=groups, input_admitted=admitted,
    )
    return values, input_valid & view_valid & target_valid


def _training_range_status(X, schema, input_valid):
    """Axis ranges are descriptive; they are not joint support or a use guarantee."""
    status = np.full(len(X), "not_recorded", dtype=object)
    if schema.get("feature_ranges") is not None:
        ranges = np.asarray(schema["feature_ranges"], dtype=float)
        outside = ((ranges[:, 0] > X) | (ranges[:, 1] < X)).any(axis=1)
        status[:] = np.where(outside, "outside_marginal_ranges", "inside_marginal_ranges")
    status[~input_valid] = "input_unavailable"
    return status


def observed_residual_evidence(record, X, y, *, source, readings, target_readings, columns,
                               unit_definitions=None, observation_valid=None):
    """Diagnose the saved relation on all rows using their original input and target readings."""
    from .implicit import residual_values

    values = residual_values(record, X, y)
    schema = _observation_schema(prediction_schema(record), unit_definitions)
    input_valid = observed_input_valid(schema, X, source, readings, units=columns["input_units"])
    if observation_valid is not None:
        if np.shape(observation_valid) != input_valid.shape:
            raise ValueError("Saved input observation validity differs from the residual rows")
        input_valid &= observation_valid
    finite = np.isfinite(y)
    inside, decided = target_observation_membership(target_readings[finite], schema, schema["target"], columns["target_unit"])
    target_valid = finite.copy()
    target_valid[finite] = inside & decided
    valid = input_valid & target_valid & np.isfinite(values)
    rms, rms_reason = None, None
    if len(values) and valid.all():
        try:
            rms = weighted_rms(values)
        except FloatingPointError as error:
            rms_reason = str(error)
    else:
        rms_reason = "Invalid residual coverage; all rows retained"
    _, prediction_reason = point_prediction(record)
    return (
        {
            "n_rows": len(values),
            "n_finite": int(valid.sum()),
            "residual_rms": rms,
            "residual_rms_reason": rms_reason,
            "meaning": "native residual coordinates; not target RMSE, likelihood or a cross-relation ranking",
            "prediction_available": prediction_reason is None,
            "prediction_unavailable_reason": prediction_reason,
        },
        values,
        valid,
    )


def _validate_ensemble_weights(members):
    weights = np.asarray([member["weight"] for member in members], dtype=float)
    if (not members or len(members) > 10000 or not np.isfinite(weights).all()
            or (weights < 0).any() or not np.isclose(weights.sum(), 1, atol=1e-10, rtol=0)):
        raise ValueError("Native ensemble weights invalid; never normalize scores or discard mass")


def ensemble_native_check(members):
    parity = [(member.get("native_check") or {}).get("passed") for member in members]
    checked = bool(parity) and all(value is True for value in parity)
    return {"passed": False if any(value is False for value in parity) else True if checked else None,
            "kind": "all saved member native checks" if checked else "imported ensemble native parity unverified"}


@dataclass(frozen=True)
class Prediction:
    record: dict
    metadata: dict

    def __post_init__(self):
        from .units import unit_policy

        schema = prediction_schema(self.record)
        equations = self._verify()
        if "schema_sha256" not in self.record.get("subject", {}):
            raise ValueError("Prediction needs a frozen schema subject; bind the declaration first")
        if self.record["kind"] == "ensemble":
            _validate_ensemble_weights(self.record["members"])
        if self.record["kind"] == "implicit":
            equations.append(self.record["residual"])
        with unit_policy(schema):
            for equation in equations:
                validate_coefficient_values(equation)
        object.__setattr__(self, "record", deepcopy(self.record))
        object.__setattr__(self, "metadata", deepcopy(self.metadata))

    @property
    def schema(self):
        return prediction_schema(self.record)

    @property
    def equation(self):
        if self.record["kind"] != "explicit":
            raise AttributeError("Only an explicit prediction has a scalar equation")
        return deepcopy(self.record["equation"])

    def input_matrix(self, frame, units=None):
        from .units import unit_policy

        self._verify()
        schema = self.schema
        with unit_policy(schema):
            return model_matrix(frame, schema, units)

    @classmethod
    def bind(cls, record, schema, metadata=None):
        """Resolve a declaration before freezing it; bound schemas cannot be redeclared."""
        from .execution_views import bind_view
        from .model import _bound_schema, validate_prediction

        if "applicable_schema" in record:
            if schema != record["applicable_schema"]:
                raise ValueError("A frozen prediction's applicable_schema cannot be redeclared")
            return cls(record, metadata or {})
        if not isinstance(record.get("id"), str) or not record["id"]:
            raise ValueError("A prediction declaration needs a nonempty id")
        verify_subject(record)
        resolved = _bound_schema(record, schema, prediction_equations(record), metadata=metadata)
        bound = deepcopy(record)
        bound["applicable_schema"] = resolved
        bound = bind_view(bound, record.get("execution_view"))
        validate_prediction(resolved, prediction_equations(bound), subject={"prediction": bound})
        return cls(bound, metadata or {})

    def _verify(self):
        verify_subject(self.record)
        equations, reason = point_prediction(self.record)
        if reason is not None:
            raise ValueError(reason)
        return equations

    def evaluate_working(self, X, *, groups=None):
        """Return values and validity for a matrix in the saved working coordinates."""
        from .units import unit_policy

        self._verify()
        with unit_policy(self.schema):
            return evaluate_prediction(self.record, X, groups=groups)

    def _groups(self, frame):
        group = execution_group(self.record)
        if group is None:
            return None
        column = group["column"]
        if column not in frame:
            raise ValueError(f"Prediction requires the literal experiment column {column}")
        return frame[column].to_numpy(dtype=object)

    def evaluate(self, frame, *, units=None, output_unit=None):
        """Return public-coordinate values and a mask without dropping invalid rows.

        Invalid physical points and undefined expressions remain rows with a false
        mask. Malformed columns or incompatible declared units are input errors.
        """
        result = self._evaluate_public(frame, units=units, output_unit=output_unit)
        return result["prediction"], result["valid"]

    def evaluate_rows(self, frame, *, units=None, output_unit=None):
        """Return every row with execution reasons and descriptive training ranges.

        ``valid`` means a finite value from the frozen execution, not evidence of
        accuracy, joint observation support, scientific validity or adopted use.
        Dependent stages not reached for an invalid input/view remain unknown.
        ``working_prediction`` retains the same execution before public mapping.
        """
        import pandas as pd

        result = pd.DataFrame(self._evaluate_public(frame, units=units, output_unit=output_unit, details=True))
        for name in ("prediction_view_valid", "target_domain_valid", "output_coordinate_valid"):
            result[name] = result[name].astype("boolean")
        return result

    def _evaluate_public(self, frame, *, units=None, output_unit=None, details=False):
        from .units import unit_policy

        self._verify()
        schema = self.schema
        with unit_policy(schema):
            X, coordinate_reasons = model_matrix(
                frame, schema, units, allow_invalid=True, allow_invalid_numeric=True, include_reasons=True,
            )
            groups = self._groups(frame)
            values, input_valid, view_valid, target_valid = _prediction_evaluation(
                self.record, X, groups=groups, original_domain_checked=True,
            )
            valid = input_valid & view_valid & target_valid
            # Validate the requested coordinate even if every prediction is invalid.
            model_output(np.empty(0), schema, output_unit)
            values = np.where(valid, values, np.nan)
            try:
                public = np.asarray(model_output(values, schema, output_unit))
            except ValueError:
                public = np.full(values.shape, np.nan)
                for i in np.flatnonzero(valid):
                    try:
                        public[i] = model_output(values[i], schema, output_unit)
                    except ValueError:
                        continue
            output_valid = np.isfinite(public)
            final_valid = valid & output_valid
            if not details:
                return {"prediction": public, "valid": final_valid}
            reasons = []
            group_valid = _group_valid(execution_group(self.record), groups, len(X))
            for i in range(len(X)):
                if group_valid is not None and not group_valid[i]:
                    reason = "outside_frozen_experiment_group"
                elif not input_valid[i]:
                    reason = coordinate_reasons[i] or "outside_declared_execution_input_domain"
                elif not view_valid[i]:
                    reason = "frozen_prediction_view_undefined_or_unrepresentable"
                elif not target_valid[i]:
                    reason = "outside_declared_target_domain"
                elif not output_valid[i]:
                    reason = "public_output_coordinate_unrepresentable"
                else:
                    reason = None
                reasons.append(reason)
            return {
                "prediction": public, "working_prediction": values,
                "valid": final_valid, "invalid_reason": reasons,
                "input_valid": input_valid,
                "prediction_view_valid": [bool(view_valid[i]) if input_valid[i] else None for i in range(len(X))],
                "target_domain_valid": [bool(target_valid[i]) if input_valid[i] and view_valid[i] else None
                                        for i in range(len(X))],
                "output_coordinate_valid": [bool(output_valid[i]) if valid[i] else None for i in range(len(X))],
                "training_range_status": _training_range_status(X, schema, input_valid),
            }

    def working_prediction(self, frame, *, units=None):
        """Validated values in the saved working coordinate, before public conversion."""
        self._verify()
        schema = self.schema
        X = self.input_matrix(frame, units)
        groups = self._groups(frame)
        group_valid = _group_valid(execution_group(self.record), groups, len(X))
        if group_valid is not None and not group_valid.all():
            raise ValueError("Input rows must carry this prediction's frozen experiment label")
        from .units import unit_policy

        with unit_policy(schema):
            values, input_valid, view_valid, target_valid = _prediction_evaluation(
                self.record, X, groups=groups, original_domain_checked=True,
            )
        outside = _training_range_status(X, schema, input_valid) == "outside_marginal_ranges"
        if outside.any():
            warnings.warn(f"{outside.sum()} rows outside training ranges; extrapolation is unverified",
                          UserWarning, stacklevel=2)
        valid = input_valid & view_valid & target_valid
        if not valid.all():
            raise ValueError("Prediction is undefined/outside domain; no rows or ensemble mass were removed")
        return values

    def predict(self, frame, *, units=None, output_unit=None):
        return model_output(self.working_prediction(frame, units=units), self.schema, output_unit)


def point_prediction(record):
    """Return the admitted X-only equations or the saved state's reason for their absence."""
    equations = prediction_equations(record)
    if not equations:
        reason = record.get("prediction_unavailable_reason") or record.get("unavailable_reason")
        if record["kind"] == "formula_declaration":
            reason = "Bind a formula to a frozen numerical state before X-only prediction"
        return [], reason or "Saved state has no X-only prediction"
    check = record.get("native_check")
    if check is None:
        check = {}
    elif not isinstance(check, dict):
        return [], "Native check must be a mapping or null"
    if check.get("passed") is False or (
        record["kind"] == "ensemble" and ensemble_native_check(record["members"])["passed"] is False
    ):
        return [], "Confirmed native fidelity failure cannot be used as a prediction"
    from_discovery = record.get("kind") == "explicit" and bool(record.get("origin", {}).get("attempt_id"))
    origin = record.get("discovery_origin")
    if (origin is not None or from_discovery) and (
        origin not in {"native", "constructed", "derived"} or check.get("passed") is not True
        or check.get("equation_sha256") != value_digest(record["equation"])
    ):
        return [], "Discovery prediction differs from its admitted equation state"
    return equations, None


def save_prediction(path, prediction):
    """Save the already bound prediction; there is no second execution schema."""
    from .model import _frozen_units, validate_prediction

    if not isinstance(prediction, Prediction):
        raise TypeError("save_prediction accepts one bound Prediction")
    prediction._verify()
    from .hypothesis_storage import execution_record

    record, schema, metadata = execution_record(prediction.record), prediction.schema, prediction.metadata
    equations, reason = point_prediction(record)
    if reason is not None:
        raise ValueError(reason)
    _frozen_units(schema, {"equations": equations}, reading=True)
    validate_prediction(schema, equations, subject={"prediction": record})
    payload = {"schema_version": 3, "kind": "evaluated_prediction", "record": record, "metadata": metadata}
    return write_json(path, payload, indent=None, max_bytes=MAX_PREDICTION_BYTES)


def read_prediction_evidence(path, *, expected_sha256=None):
    """Verify saved prediction data without constructing or executing a predictor."""
    with Path(path).open("rb") as stream:
        source = stream.read(MAX_PREDICTION_BYTES + 1)
    if len(source) > MAX_PREDICTION_BYTES:
        raise ValueError(f"Prediction artifact {Path(path).name} exceeds the reader limit of {MAX_PREDICTION_BYTES} bytes")
    if expected_sha256 is not None and hashlib.sha256(source).hexdigest() != expected_sha256:
        raise ValueError("The frozen coefficient inference source changed while preparing the Study")
    item = decode_json(source.decode("utf-8-sig"))
    if (item.get("kind") != "evaluated_prediction" or type(item.get("schema_version")) is not int
            or item["schema_version"] != 3):
        raise ValueError("Unsupported evaluated prediction format")
    from .model import _frozen_units, validate_prediction

    record = item["record"]
    if "schema" in item:
        raise ValueError("Current prediction cannot contain a second execution schema")
    schema = prediction_schema(record)
    equations, reason = point_prediction(record)
    if reason is not None:
        raise ValueError(reason)
    _frozen_units(schema, {"equations": equations}, reading=True)
    if record["kind"] == "ensemble":
        _validate_ensemble_weights(record["members"])
    verify_subject(record)
    validate_prediction(schema, equations, subject={"prediction": record}, reading=True)
    return record, schema, item["metadata"]


def load_prediction(path, *, expected_sha256=None):
    record, _, metadata = read_prediction_evidence(path, expected_sha256=expected_sha256)
    return Prediction(record, metadata)
