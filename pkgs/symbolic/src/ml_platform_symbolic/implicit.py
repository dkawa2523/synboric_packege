"""Frozen implicit relations; residual evaluation is not target prediction."""

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .constraints import equation_unit
from .data import column_to_working, model_matrix, public_unit, read_json, value_digest
from .expressions import inspect_equation
from .model import _bound_schema, _frozen_units
from .units import _unit_record, coherent_unit_label, declared_unit_labels, unit_policy, unit_spec

MAX_RELATION_BYTES = 20_000_000


def relation_variables(schema):
    return [*schema["variables"], {"id": "target", **schema["target"]}]


@dataclass(frozen=True)
class ImplicitRelation:
    record: dict
    metadata: dict

    def __post_init__(self):
        from .execution_views import verify_subject

        if self.record.get("kind") != "implicit":
            raise ValueError("An implicit relation requires a residual record")
        verify_subject(self.record)
        if "schema_sha256" not in self.record.get("subject", {}):
            raise ValueError("An implicit relation needs a frozen schema subject; bind its declaration first")
        _validate_relation(self.record, self.schema)
        object.__setattr__(self, "record", deepcopy(self.record))
        object.__setattr__(self, "metadata", deepcopy(self.metadata))

    @classmethod
    def bind(cls, record, schema, metadata=None):
        """Freeze a declared residual and only its explicitly supplied X-only branch."""
        from .execution_views import bind_view, verify_subject

        if not isinstance(record.get("id"), str) or not record["id"] or record.get("kind") != "implicit":
            raise ValueError("An implicit declaration needs a nonempty id and kind=implicit")
        metadata = deepcopy(record.get("metadata", {}) if metadata is None else metadata)
        if "applicable_schema" in record:
            if schema != record["applicable_schema"]:
                raise ValueError("A frozen relation's applicable_schema cannot be redeclared")
            return cls(record, metadata)
        verify_subject(record)
        bound = deepcopy(record)
        bound.setdefault("predictor", None)
        if bound["predictor"] is None:
            bound.setdefault("prediction_unavailable_reason", "No declared X-only branch")
        equations = [bound["residual"], *([bound["predictor"]] if bound["predictor"] is not None else [])]
        bound["applicable_schema"] = _bound_schema(bound, schema, equations, metadata=metadata)
        return cls(bind_view(bound, bound.get("execution_view")), metadata)

    @property
    def schema(self):
        from .coordinates import prediction_schema

        return prediction_schema(self.record)

    @property
    def equation(self):
        return deepcopy(self.record["residual"])

    @property
    def predictor(self):
        return deepcopy(self.record.get("predictor"))

    @property
    def prediction_unavailable_reason(self):
        return self.record.get("prediction_unavailable_reason")

    def save(self, path):
        """Save one frozen relation through the current hypothesis-pool writer."""
        from .execution_views import verify_subject
        from .hypothesis_storage import write_hypotheses

        verify_subject(self.record)
        _validate_relation(self.record, self.schema)
        record = {**deepcopy(self.record), "metadata": deepcopy(self.metadata)}
        return write_hypotheses(path, [record], max_bytes=MAX_RELATION_BYTES)

    def _verify(self):
        from .execution_views import verify_subject

        verify_subject(self.record)

    def residual(self, frame, target_values=None, *, units=None, target_unit=None):
        """Evaluate R(X,y), preserving original scales and every supplied row."""
        self._verify()
        X = model_matrix(frame, self.schema, units)
        if target_values is None:
            target_values = frame[self.schema["target"]["column"]]
        target = self.schema["target"]
        source = target_unit if target_unit is not None else public_unit(self.schema, target)
        y = column_to_working(np.asarray(target_values, dtype=float), self.schema, target, source)
        if y.ndim != 1 or len(y) != len(X) or not np.isfinite(y).all():
            raise ValueError("Residual evaluation needs one finite observed target per row")
        from .hypotheses import residual_evidence

        _, values, valid = residual_evidence(self.record, X, y, self.schema["variables"], target)
        if not valid.all():
            raise ValueError("Implicit relation undefined/outside declared domain; no rows were dropped")
        return values

    @property
    def residual_quantity(self):
        """Describe the original residual's quantity without changing its values.

        The target declaration is one operand of R(X,y), never its output-unit
        authority. A known noncoherent compound unit keeps its numerical unit
        definition even when no lossless short label is available.
        """
        self._verify()
        with unit_policy(self.schema):
            quantity, errors = equation_unit(self.equation, relation_variables(self.schema))
            known = quantity is not None and quantity.kind_known and not errors
            label = coherent_unit_label(quantity) if known else None
            if known and label is None:
                for candidate in sorted(set(declared_unit_labels({"schema": self.schema, "equation": self.equation}))):
                    declared = unit_spec(candidate)
                    if declared is not None and declared.kind_known and all(
                            getattr(declared, field) == getattr(quantity, field)
                            for field in ("dimensions", "scale", "offset", "angle", "cycle")):
                        label = candidate
                        break
            reason = ("; ".join(errors) if errors else
                      "The residual quantity's unit or physical quantity kind is not established" if not known else
                      "Known numerical unit definition retained; no lossless short unit label is available" if label is None else None)
            definition = _unit_record(quantity) if quantity is not None and not errors else None
        return {
            "unit": label, "unit_status": "known" if known else "unknown", "unit_reason": reason,
            "coordinate_role": quantity.role if known else None, "unit_definition": definition,
            "equation_sha256": value_digest(self.equation), "schema_sha256": value_digest(self.schema),
            "coordinates": "Frozen working inputs and observed-target coordinates in the original residual AST",
            "scale_meaning": "Raw R(X,y) scale is retained without normalization or output conversion; R=0 and 2R=0 can describe the same relation with different residual values. Target units are not residual units, and residual RMS is not a cross-relation prediction-error score",
        }

    def _projection(self):
        self._verify()
        if self.predictor is None:
            raise ValueError(f"X-only prediction unavailable: {self.prediction_unavailable_reason}")
        from .execution_views import bind_view
        from .hypotheses import Prediction

        return Prediction(bind_view(self.record, {"name": "projection", "settings": {}}), self.metadata)

    def predict(self, frame, *, units=None, output_unit=None):
        """Use an explicitly available X-only projection, never observed-y brackets."""
        return self._projection().predict(frame, units=units, output_unit=output_unit)

    def evaluate(self, frame, *, units=None, output_unit=None):
        return self._projection().evaluate(frame, units=units, output_unit=output_unit)

    def evaluate_rows(self, frame, *, units=None, output_unit=None):
        return self._projection().evaluate_rows(frame, units=units, output_unit=output_unit)


def read_relation_evidence(path, candidate_id=None):
    """Read one current frozen implicit subject without evaluating it."""
    from .coordinates import prediction_schema
    from .execution_views import verify_subject
    from .hypotheses import read_prediction_evidence
    from .hypothesis_storage import read_hypotheses

    size = Path(path).stat().st_size
    if size > MAX_RELATION_BYTES:
        raise ValueError(f"Implicit relation {Path(path).name} has {size} bytes; reader limit is {MAX_RELATION_BYTES} bytes")
    payload = read_json(path)
    if payload.get("kind") == "evaluated_prediction":
        record, _, metadata = read_prediction_evidence(path)
        members = [record]
    elif payload.get("kind") == "hypothesis_pool":
        members, metadata = read_hypotheses(path), {}
    else:
        raise ValueError("Expected a current hypothesis_pool or evaluated_prediction relation")
    if candidate_id is not None:
        members = [item for item in members if item["id"] == candidate_id]
    if len(members) != 1 or members[0].get("kind") != "implicit":
        raise ValueError("Choose exactly one saved implicit relation")
    record = deepcopy(members[0])
    verify_subject(record)
    schema = prediction_schema(record)
    _validate_relation(record, schema)
    metadata = {**record.get("metadata", {}), **metadata, "candidate_id": record["id"],
                "source_subject": deepcopy(record["subject"]), "origin": deepcopy(record.get("origin", {}))}
    return record, schema, metadata


def _validate_relation(record, schema):
    from .constraints import dimensions
    from .data import validate_model_coordinates
    from .equation_templates import validate_template_binding
    from .model import EQUATION_CHECK_POLICY
    from .parameters import validate_coefficient_values

    if schema.get("equation_check_policy") != EQUATION_CHECK_POLICY:
        raise ValueError("Saved relation has no current frozen equation check policy")
    _frozen_units(schema, record, reading=True)
    with unit_policy(schema):
        validate_model_coordinates(schema)
        for equation, variables, target in [
                (record["residual"], relation_variables(schema), {"unit": None}),
                *([(record["predictor"], schema["variables"], schema["target"])] if record.get("predictor") is not None else [])]:
            inspect_equation(equation, variables)
            validate_coefficient_values(equation)
            validate_template_binding(equation, variables)
            status, reasons = dimensions(equation, variables, target)
            if status == "fail":
                raise ValueError("Implicit relation has a known unit-coordinate mismatch: " + "; ".join(reasons))


def load_relation(path, candidate_id=None):
    """Load the existing relation behavior after the common saved-evidence checks."""
    record, _, metadata = read_relation_evidence(path, candidate_id)
    return ImplicitRelation(record, metadata)
