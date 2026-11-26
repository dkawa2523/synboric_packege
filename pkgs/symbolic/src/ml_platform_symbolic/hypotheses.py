"""Faithful prediction views of explicit, ensemble and implicit native outputs.

No search, fitting, ranking or residual-to-target score conversion lives here.
"""

import warnings
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .coordinates import prediction_schema
from .data import model_matrix, model_output, read_json, write_json
from .domains import region_mask, validate_input_domain, within_bounds
from .execution_views import verify_subject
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


def predict_working(record, X, variables):
    """Return prediction and validity, never drop ensemble mass or fill domain holes."""
    verify_subject(record)
    equations = prediction_equations(record)
    if not equations:
        raise ValueError("No X-only prediction; an implicit residual is not a target predictor")
    if record["kind"] == "ensemble":
        values, member_valid = ensemble_member_values(record, X, variables)
        weights = np.asarray([m["weight"] for m in record["members"]], dtype=float)
        valid = member_valid.all(axis=1)
        if record.get("execution_view", {}).get("name") == "weighted_quantile":
            from .ensemble import weighted_formula_quantiles

            return weighted_formula_quantiles(values, weights, [record["execution_view"]["settings"]["q"]])[:, 0], valid
        with np.errstate(over="ignore", invalid="ignore"):
            aggregate = values @ weights
        return aggregate, valid & np.isfinite(aggregate)
    values = evaluate(equations[0], X, variables)
    return values, np.isfinite(values)


def _input_valid(X, variables, domain=None):
    valid = np.isfinite(X).all(axis=1)
    for i, variable in enumerate(variables):
        valid &= within_bounds(X[:, i], variable.get("domain"))
    return valid & region_mask(X, domain)


def ensemble_member_values(record, X, variables):
    """Return every raw working member and mask; zero mass never hides invalidity."""
    verify_subject(record)
    _validate_ensemble_weights(record["members"])
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != len(variables):
        raise ValueError("Ensemble matrix must match its bound input order")
    execution = prediction_schema(record) if "applicable_schema" in record else record
    domain = (execution.get("member_target_domain") if "applicable_schema" in record
              else execution.get("target", {}).get("domain"))
    from .units import unit_policy

    with unit_policy(execution):
        values = np.column_stack([evaluate(member["equation"], X, variables) for member in record["members"]])
    valid = np.isfinite(values) & within_bounds(values, domain)
    valid &= _input_valid(X, variables, execution.get("execution_domain"))[:, None]
    return values, valid


def _prediction_evaluation(record, X):
    """Keep the actual execution stages separate from any scientific use decision."""
    schema = prediction_schema(record)
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != len(schema["variables"]):
        raise ValueError("Prediction matrix must match its bound input order")
    values, view_valid = predict_working(record, X, schema["variables"])
    input_valid = _input_valid(X, schema["variables"], schema["execution_domain"])
    target_valid = within_bounds(values, schema["target"].get("domain"))
    return values, input_valid, view_valid, target_valid


def evaluate_prediction(record, X):
    """Evaluate a bound record in its frozen working coordinates, retaining every row.

    The returned mask includes expression, ensemble, input and target domains.
    Callers must not reduce observations to valid rows when computing a score.
    """
    values, input_valid, view_valid, target_valid = _prediction_evaluation(record, X)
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


def residual_evidence(record, X, y, variables, target):
    """Within-relation diagnostic only: arbitrary residual scale precludes ranking."""
    execution = record
    if "applicable_schema" in record:
        verify_subject(record)
        execution = prediction_schema(record)
        variables, target = execution["variables"], execution["target"]
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    if X.ndim != 2 or X.shape[1] != len(variables) or y.ndim != 1 or len(y) != len(X):
        raise ValueError("Residual matrix and observed target must match the declared rows and input order")
    schema = [*variables, {"id": "target", **target}]
    matrix = np.column_stack([X, y])
    from .units import unit_policy

    with unit_policy(execution):
        values = evaluate(record["residual"], matrix, schema)
    valid = np.isfinite(values) & np.isfinite(y) & within_bounds(y, execution.get("target", target).get("domain"))
    valid &= _input_valid(X, execution.get("variables", variables), execution.get("execution_domain"))
    rms, rms_reason = None, None
    if len(values) and valid.all():
        try:
            rms = weighted_rms(values)
        except FloatingPointError as error:
            rms_reason = str(error)
    else:
        rms_reason = "Invalid residual coverage; all rows retained"
    return (
        {
            "n_rows": len(y),
            "n_finite": int(valid.sum()),
            "residual_rms": rms,
            "residual_rms_reason": rms_reason,
            "meaning": "native residual coordinates; not target RMSE, likelihood or a cross-relation ranking",
            "prediction_available": bool(record.get("predictor")),
            "prediction_unavailable_reason": record.get("prediction_unavailable_reason"),
        },
        values,
        valid,
    )


def ensemble_record(payload):
    """Retain the current native ensemble's particles, weights and metadata."""
    from .constraints import artifact_size_coordinate
    from .model import _frozen_units

    if (type(payload.get("schema_version")) is not int or payload["schema_version"] != 2
            or payload.get("kind") != "structural_point_ensemble"):
        raise ValueError("Expected a current structural_point_ensemble native artifact")
    schema = _frozen_units(payload["schema"], payload.get("members", []), reading=True)
    members = payload["members"]
    _validate_ensemble_weights(members)
    native_check = {
        "passed": False if any(m.get("native_check", {}).get("passed") is False for m in members)
        else True if all(m.get("native_check", {}).get("passed") is True for m in members) else None,
        "kind": "all saved member native checks" if all(m.get("native_check", {}).get("passed") is True for m in members)
        else "imported ensemble native parity unverified",
    }
    return {
        "source_size_coordinate": artifact_size_coordinate(payload),
        "variables": schema["variables"], "target": schema["target"], "source_schema": schema,
        "native_metadata": payload.get("metadata", {}), "source_constraints": payload.get("constraints"),
        "source_operators": payload.get("operators"), "native_check": native_check,
        "kind": "ensemble", "members": deepcopy(members),
        "prediction_view": "native-weighted mean conditional on fitted coefficients",
        "uncertainty_scope": payload["metadata"].get(
            "uncertainty_scope", "structural points conditional on fitted constants; not observation intervals"),
    }


def _validate_ensemble_weights(members):
    weights = np.asarray([member["weight"] for member in members], dtype=float)
    if (not members or len(members) > 10000 or not np.isfinite(weights).all()
            or (weights < 0).any() or not np.isclose(weights.sum(), 1, atol=1e-10, rtol=0)):
        raise ValueError("Native ensemble weights invalid; never normalize scores or discard mass")


@dataclass(frozen=True)
class Prediction:
    record: dict
    metadata: dict

    def __post_init__(self):
        from .units import unit_policy

        schema = prediction_schema(self.record)
        verify_subject(self.record)
        if "schema_sha256" not in self.record.get("subject", {}):
            raise ValueError("Prediction needs a frozen schema subject; bind the declaration first")
        if self.record["kind"] == "ensemble":
            _validate_ensemble_weights(self.record["members"])
        if self.record["kind"] == "explicit":
            equations = [self.record["equation"]]
        elif self.record["kind"] == "ensemble":
            equations = [member["equation"] for member in self.record["members"]]
        else:
            equations = [self.record["residual"]]
            if self.record.get("predictor") is not None:
                equations.append(self.record["predictor"])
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

    def evaluate_working(self, X):
        """Return values and validity for a matrix in the saved working coordinates."""
        from .units import unit_policy

        self._verify()
        with unit_policy(self.schema):
            return evaluate_prediction(self.record, X)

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
            X = model_matrix(frame, schema, units, allow_invalid=True, allow_invalid_numeric=True)
            values, input_valid, view_valid, target_valid = _prediction_evaluation(self.record, X)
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
            for i in range(len(X)):
                if not input_valid[i]:
                    reason = "input_outside_frozen_domain_or_coordinate_mapping_unavailable"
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
        validate_input_domain(X, schema["variables"])
        outside = _training_range_status(X, schema, _input_valid(
            X, schema["variables"], schema["execution_domain"])) == "outside_marginal_ranges"
        if outside.any():
            warnings.warn(f"{outside.sum()} rows outside training ranges; extrapolation is unverified",
                          UserWarning, stacklevel=2)
        values, valid = self.evaluate_working(X)
        if not valid.all():
            raise ValueError("Prediction is undefined/outside domain; no rows or ensemble mass were removed")
        return values

    def predict(self, frame, *, units=None, output_unit=None):
        return model_output(self.working_prediction(frame, units=units), self.schema, output_unit)


def save_prediction(path, prediction):
    """Save the already bound prediction; there is no second execution schema."""
    from .model import _frozen_units, validate_prediction

    if not isinstance(prediction, Prediction):
        raise TypeError("save_prediction accepts one bound Prediction")
    prediction._verify()
    from .hypothesis_storage import execution_record

    record, schema, metadata = execution_record(prediction.record), prediction.schema, prediction.metadata
    _frozen_units(schema, {"equations": prediction_equations(record)}, reading=True)
    if record.get("native_check", {}).get("passed") is False:
        raise ValueError("A confirmed native fidelity failure cannot be exported as a usable prediction")
    if not prediction_equations(record):
        raise ValueError("Residual-only native result cannot be exported as a point predictor")
    validate_prediction(schema, prediction_equations(record), subject={"prediction": record})
    payload = {"schema_version": 3, "kind": "evaluated_prediction", "record": record, "metadata": metadata}
    return write_json(path, payload, indent=None, max_bytes=MAX_PREDICTION_BYTES)


def read_prediction_evidence(path):
    """Verify saved prediction data without constructing or executing a predictor."""
    size = Path(path).stat().st_size
    if size > MAX_PREDICTION_BYTES:
        raise ValueError(f"Prediction artifact {Path(path).name} has {size} bytes; reader limit is {MAX_PREDICTION_BYTES} bytes")
    item = read_json(path)
    if (item.get("kind") != "evaluated_prediction" or type(item.get("schema_version")) is not int
            or item["schema_version"] != 3):
        raise ValueError("Unsupported evaluated prediction format")
    from .model import _frozen_units, validate_prediction

    record = item["record"]
    if record.get("native_check", {}).get("passed") is False:
        raise ValueError("Confirmed native fidelity failure cannot be loaded as a usable prediction")
    if "schema" in item:
        raise ValueError("Current prediction cannot contain a second execution schema")
    schema = prediction_schema(record)
    _frozen_units(schema, {"equations": prediction_equations(record)}, reading=True)
    if record["kind"] == "ensemble":
        _validate_ensemble_weights(record["members"])
    verify_subject(record)
    equations = prediction_equations(record)
    if not equations:
        raise ValueError("Saved output has no X-only prediction")
    validate_prediction(schema, equations, subject={"prediction": record}, reading=True)
    return record, schema, item["metadata"]


def load_prediction(path):
    record, _, metadata = read_prediction_evidence(path)
    return Prediction(record, metadata)
