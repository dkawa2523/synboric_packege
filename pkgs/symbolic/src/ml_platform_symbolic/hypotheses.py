"""Faithful prediction views of explicit, ensemble and implicit native outputs.

No search, fitting, ranking or residual-to-target score conversion lives here.
"""

import warnings
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .coordinates import prediction_schema, resolve_prediction_schema
from .data import model_matrix, model_output, read_json, write_json
from .domains import region_mask, validate_input_domain, within_bounds
from .execution_views import verify_subject
from .expressions import evaluate
from .metrics import weighted_rms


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
        values = np.column_stack([evaluate(eq, X, variables) for eq in equations])
        weights = np.asarray([m["weight"] for m in record["members"]], dtype=float)
        valid = np.isfinite(values).all(axis=1)
        domain = (record["applicable_schema"].get("member_target_domain") if "applicable_schema" in record
                  else record.get("target", {}).get("domain"))
        valid &= within_bounds(values, domain).all(axis=1)
        if record.get("execution_view", {}).get("name") == "weighted_quantile":
            from .ensemble import weighted_formula_quantiles

            return weighted_formula_quantiles(values, weights, [record["execution_view"]["settings"]["q"]])[:, 0], valid
        return values @ weights, valid
    values = evaluate(equations[0], X, variables)
    return values, np.isfinite(values)


def evaluate_prediction(record, X):
    """Evaluate a bound record in its frozen working coordinates, retaining every row.

    The returned mask includes expression, ensemble, input and target domains.
    Callers must not reduce observations to valid rows when computing a score.
    """
    schema = prediction_schema(record)
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != len(schema["variables"]):
        raise ValueError("Prediction matrix must match its bound input order")
    values, valid = predict_working(record, X, schema["variables"])
    valid &= np.isfinite(X).all(axis=1)
    valid &= within_bounds(values, schema["target"].get("domain"))
    for i, variable in enumerate(schema["variables"]):
        valid &= within_bounds(X[:, i], variable.get("domain"))
    valid &= region_mask(X, schema["execution_domain"])
    return values, valid


def residual_evidence(record, X, y, variables, target):
    """Within-relation diagnostic only: arbitrary residual scale precludes ranking."""
    execution = record
    if "applicable_schema" in record:
        verify_subject(record)
        execution = prediction_schema(record)
        variables, target = execution["variables"], execution["target"]
    schema = [*variables, {"id": "target", **target}]
    matrix = np.column_stack([X, y])
    values = evaluate(record["residual"], matrix, schema)
    valid = np.isfinite(values) & within_bounds(y, execution.get("target", target).get("domain"))
    valid &= region_mask(X, execution.get("execution_domain"))
    for i, variable in enumerate(execution.get("variables", variables)):
        valid &= within_bounds(X[:, i], variable.get("domain"))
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


def artifact_record(payload, *, candidate_id=None):
    """Retain native metadata and particle identities; make only declared prediction views."""
    from .constraints import artifact_size_coordinate
    from .model import _frozen_units

    if type(payload.get("schema_version")) is not int or payload["schema_version"] != 2:
        raise ValueError("Unsupported native artifact format")
    schema = _frozen_units(payload["schema"], payload.get("members", []), reading=True)
    common = {
        "source_size_coordinate": artifact_size_coordinate(payload),
        "variables": schema["variables"],
        "target": schema["target"],
        "source_schema": schema,
        "native_metadata": payload.get("metadata", {}),
        "source_constraints": payload.get("constraints"),
        "source_operators": payload.get("operators"),
        "native_check": {"passed": None, "kind": "imported native artifact; parity is retained per native member"},
    }
    if payload.get("kind") == "structural_point_ensemble":
        members = payload["members"]
        _validate_ensemble_weights(members)
        common["native_check"] = {
            "passed": False
            if any(m.get("native_check", {}).get("passed") is False for m in members)
            else True
            if all(m.get("native_check", {}).get("passed") is True for m in members)
            else None,
            "kind": "all saved member native checks"
            if all(m.get("native_check", {}).get("passed") is True for m in members)
            else "imported ensemble native parity unverified",
        }
        return {
            **common,
            "kind": "ensemble",
            "members": deepcopy(members),
            "prediction_view": "native-weighted mean conditional on fitted coefficients",
            "uncertainty_scope": payload["metadata"].get(
                "uncertainty_scope", "structural points conditional on fitted constants; not observation intervals"
            ),
        }
    if payload.get("kind") == "implicit_relations":
        members = [m for m in payload["members"] if m["candidate_id"] == candidate_id]
        if len(members) != 1:
            raise ValueError("Select exactly one native implicit candidate_id")
        member = members[0]
        return {
            **common,
            "kind": "implicit",
            "residual": deepcopy(member["residual"]),
            "predictor": deepcopy(member.get("predictor")),
            "prediction_unavailable_reason": member.get("prediction_unavailable_reason"),
            "prediction_view": "declared X-only projection" if member.get("predictor") else "residual only",
            "native_member": deepcopy(member),
        }
    raise ValueError("Expected structural_point_ensemble or implicit_relations native artifact")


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
        prediction_schema(self.record)
        verify_subject(self.record)
        if "schema_sha256" not in self.record.get("subject", {}):
            raise ValueError("Prediction needs a frozen schema subject; bind the declaration first")
        if self.record["kind"] == "ensemble":
            _validate_ensemble_weights(self.record["members"])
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
        from .model import EQUATION_CHECK_POLICY, _frozen_units, validate_prediction

        if "applicable_schema" in record:
            if schema != record["applicable_schema"]:
                raise ValueError("A frozen prediction's applicable_schema cannot be redeclared")
            return cls(record, metadata or {})
        if not isinstance(record.get("id"), str) or not record["id"]:
            raise ValueError("A prediction declaration needs a nonempty id")
        verify_subject(record)
        resolved = resolve_prediction_schema(record, schema)
        resolved = _frozen_units(resolved, {"equations": prediction_equations(record), "metadata": metadata or {}})
        resolved.setdefault("equation_check_policy", EQUATION_CHECK_POLICY)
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
        from .units import unit_policy

        self._verify()
        schema = self.schema
        with unit_policy(schema):
            X = model_matrix(frame, schema, units, allow_invalid=True)
            values, valid = self.evaluate_working(X)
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
            return public, valid & np.isfinite(public)

    def working_prediction(self, frame, *, units=None):
        """Validated values in the saved working coordinate, before public conversion."""
        self._verify()
        schema = self.schema
        X = self.input_matrix(frame, units)
        validate_input_domain(X, schema["variables"])
        if schema.get("feature_ranges") is not None:
            ranges = np.asarray(schema["feature_ranges"])
            outside = ((ranges[:, 0] > X) | (ranges[:, 1] < X)).any(axis=1)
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
    record, schema, metadata = prediction.record, prediction.schema, prediction.metadata
    _frozen_units(schema, {"equations": prediction_equations(record)}, reading=True)
    if record.get("native_check", {}).get("passed") is False:
        raise ValueError("A confirmed native fidelity failure cannot be exported as a usable prediction")
    if not prediction_equations(record):
        raise ValueError("Residual-only native result cannot be exported as a point predictor")
    validate_prediction(schema, prediction_equations(record), subject={"prediction": record})
    payload = {"schema_version": 3, "kind": "evaluated_prediction", "record": record, "metadata": metadata}
    return write_json(path, payload)


def read_prediction_evidence(path):
    """Verify saved prediction data without constructing or executing a predictor."""
    if Path(path).stat().st_size > 20_000_000:
        raise ValueError("Prediction artifact too large")
    item = read_json(path)
    if (item.get("kind") != "evaluated_prediction" or type(item.get("schema_version")) is not int
            or item["schema_version"] != 3):
        raise ValueError("Unsupported evaluated prediction format")
    from .model import _frozen_units, validate_prediction

    record = item["record"]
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
