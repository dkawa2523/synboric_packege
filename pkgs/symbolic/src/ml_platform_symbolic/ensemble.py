"""Portable weighted formula points, not coefficient/noise posterior draws."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .constraints import artifact_size_coordinate, check_constraints
from .data import model_output, read_json
from .hypotheses import _validate_ensemble_weights
from .model import _frozen_units
from .units import unit_policy


@dataclass
class FormulaEnsemble:
    schema: dict
    members: list[dict]
    metadata: dict

    @property
    def weights(self):
        return np.asarray([member["weight"] for member in self.members], dtype=float)

    def _prediction(self):
        from .hypotheses import Prediction

        return Prediction.bind(
            {"id": "formula_ensemble", "kind": "ensemble", "members": self.members,
             "target": self.schema["target"]}, self.schema, self.metadata,
        )

    def _working_members(self, frame, units):
        from .coordinates import additional_execution_region
        from .hypotheses import _input_valid, ensemble_member_values

        prediction = self._prediction()
        schema = prediction.schema
        X = prediction.input_matrix(frame, units)
        with unit_policy(schema):
            admitted = _input_valid(X, schema["variables"], additional_execution_region(schema))
            values, valid = ensemble_member_values(prediction.record, X, schema["variables"], input_admitted=admitted)
        if not valid.all():
            raise ValueError("Ensemble member undefined/outside declared domain; no rows or particles were removed")
        return values

    def predict_members(self, frame, *, units=None, output_unit=None):
        """Rows × original particles; duplicates and their native mass are retained."""
        return model_output(self._working_members(frame, units), self.schema, output_unit)

    def predict(self, frame, *, units=None, output_unit=None):
        """Native-weighted mean conditional on the saved fitted coefficients."""
        return self._prediction().predict(frame, units=units, output_unit=output_unit)

    def evaluate(self, frame, *, units=None, output_unit=None):
        """Evaluate the original weighted view without removing invalid members."""
        return self._prediction().evaluate(frame, units=units, output_unit=output_unit)

    def evaluate_rows(self, frame, *, units=None, output_unit=None):
        return self._prediction().evaluate_rows(frame, units=units, output_unit=output_unit)

    def structural_quantiles(self, frame, probabilities, *, units=None, output_unit=None):
        """Inverse CDF of public member values, not a transformed working-q view.

        Reversed coordinates reorder this distribution. Native working quantiles
        instead select their working value before the public coordinate map.
        Neither is an observation coverage interval.
        """
        probabilities = np.asarray(probabilities, dtype=float)
        if (
            probabilities.ndim != 1
            or not np.isfinite(probabilities).all()
            or ((probabilities < 0) | (probabilities > 1)).any()
        ):
            raise ValueError("Quantile probabilities must be a finite 1D sequence in [0,1]")
        return weighted_formula_quantiles(
            self.predict_members(frame, units=units, output_unit=output_unit), self.weights, probabilities
        )


def weighted_formula_quantiles(predictions, weights, probabilities):
    """One empirical inverse-CDF definition; stored weights are never modified.

    Zero-mass points do not define quantiles. The accepted sum tolerance is the
    loader's floating-roundoff tolerance; only the terminal CDF is set to one.
    Caller-owned member/domain validity is preserved separately.
    """
    predictions, weights, probabilities = (np.asarray(v, dtype=float) for v in (predictions, weights, probabilities))
    if predictions.ndim != 2 or weights.shape != (predictions.shape[1],) or probabilities.ndim != 1:
        raise ValueError("Quantiles expect rows-by-members, member weights and1D probabilities")
    if not np.isfinite(weights).all() or (weights < 0).any() or not np.isclose(weights.sum(), 1, rtol=0, atol=1e-10):
        raise ValueError("Invalid native weights; no normalization or score substitution")
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Probabilities must lie in [0,1]")
    positive = weights > 0
    values, mass = predictions[:, positive], weights[positive]
    order = np.argsort(values, axis=1, kind="stable")
    ordered = np.take_along_axis(values, order, axis=1)
    cumulative = np.cumsum(mass[order], axis=1)
    cumulative[:, -1] = 1.0
    indices = (cumulative[:, :, None] < probabilities).sum(axis=1)
    return np.take_along_axis(ordered, indices, axis=1)


def read_ensemble_evidence(path):
    """Read and validate the native ensemble's full frozen particle mass."""
    if Path(path).stat().st_size > 10_000_000:
        raise ValueError("Ensemble artifact is too large")
    payload = read_json(path)
    if (not isinstance(payload, dict) or type(payload.get("schema_version")) is not int or payload["schema_version"] != 2
            or payload.get("kind") != "structural_point_ensemble"):
        raise ValueError("Unsupported ensemble format")
    if not {"operators", "constraints"} <= payload.keys():
        raise ValueError("A native ensemble needs its saved operators and constraints")
    members = payload["members"]
    schema = _frozen_units(payload["schema"], {"members": members}, reading=True)
    ids, columns = [v["id"] for v in schema["variables"]], [v["column"] for v in schema["variables"]]
    if not ids or len(set(ids)) != len(ids) or len(set(columns)) != len(columns):
        raise ValueError("Invalid ensemble feature schema")
    _validate_ensemble_weights(members)
    size_coordinate = artifact_size_coordinate(payload)
    operators, constraints = payload["operators"], payload["constraints"]
    with unit_policy(schema):
        for member in members:
            checks = check_constraints(
                member["equation"], schema["variables"], schema["target"], operators, constraints, context=schema,
            )
            if any(check["required"] and check["status"] != "pass" for check in checks):
                raise ValueError("A native ensemble member violates/has unknown required constraints; no mass was filtered")
    metadata = dict(payload["metadata"])
    parity = [member.get("native_check", {}).get("passed") for member in members]
    checked = all(value is True for value in parity)
    return {
        "source_size_coordinate": size_coordinate,
        "variables": schema["variables"], "target": schema["target"], "source_schema": schema,
        "origin": {key: metadata[key] for key in ("engine", "seed") if metadata.get(key) is not None},
        "native_metadata": metadata, "source_constraints": constraints, "source_operators": operators,
        "native_check": {
            "passed": False if any(value is False for value in parity) else True if checked else None,
            "kind": "all saved member native checks" if checked else "imported ensemble native parity unverified",
        },
        "kind": "ensemble", "members": members,
        "uncertainty_scope": metadata.get(
            "uncertainty_scope", "structural points conditional on fitted constants; not observation intervals"),
    }


def load_ensemble(path):
    """Load safe formula data without PySIPS/Bingo/SMCPy or any search dependency."""
    record = read_ensemble_evidence(path)
    return FormulaEnsemble(record["source_schema"], record["members"], record["native_metadata"])
