"""Frozen implicit relations; residual evaluation is not target prediction."""

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .constraints import equation_unit
from .data import model_matrix, observed_target, public_unit, read_json, value_digest
from .expressions import evaluate, inspect_equation
from .model import _bound_schema, _frozen_units
from .units import _unit_record, coherent_unit_label, declared_unit_labels, unit_policy, unit_spec

MAX_RELATION_BYTES = 20_000_000


def relation_variables(schema):
    return [*schema["variables"], {"id": "target", **schema["target"]}]


def residual_values(record, X, y):
    """Evaluate R(X,y) in the working coordinates of the frozen relation."""
    from .coordinates import prediction_schema
    from .execution_views import verify_subject

    verify_subject(record)
    schema = prediction_schema(record)
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    if X.ndim != 2 or X.shape[1] != len(schema["variables"]) or y.ndim != 1 or len(y) != len(X):
        raise ValueError("Residual matrix and observed target must match the declared rows and input order")
    with unit_policy(schema):
        return evaluate(record["residual"], np.column_stack([X, y]), relation_variables(schema))


def residual_quantity(equation, schema):
    """Describe the original residual's scale in the frozen working coordinates."""
    with unit_policy(schema):
        quantity, errors = equation_unit(equation, relation_variables(schema))
        known = quantity is not None and quantity.kind_known and not errors
        label = coherent_unit_label(quantity) if known else None
        if known and label is None:
            for candidate in sorted(set(declared_unit_labels({"schema": schema, "equation": equation}))):
                declared = unit_spec(candidate)
                if declared is not None and declared.kind_known and all(
                        getattr(declared, field) == getattr(quantity, field)
                        for field in ("dimensions", "scale", "offset", "angle", "cycle")):
                    label = candidate
                    break
        reason = (". ".join(errors) if errors else
                  "The residual quantity's unit or physical quantity kind is not established" if not known else
                  "Known numerical unit definition retained without a lossless short unit label" if label is None else None)
        definition = _unit_record(quantity) if quantity is not None and not errors else None
    return {
        "unit": label, "unit_status": "known" if known else "unknown", "unit_reason": reason,
        "coordinate_role": quantity.role if known else None, "unit_definition": definition,
        "equation_sha256": value_digest(equation), "schema_sha256": value_digest(schema),
        "coordinates": "Frozen working inputs and observed-target coordinates in the original residual AST",
        "scale_meaning": "Raw R(X,y) is preserved without normalization or output conversion. Equivalent relations such as R=0 and 2R=0 can have different residual values. Read the RMS in the residual's own working unit and relate any interpretation to the specified expression.",
    }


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
        """Return finite R(X,y) in its original scale or reject the batch."""
        _, values, input_valid, target_finite, target_valid, view_valid, _, _ = self._evaluate_residual(
            frame, target_values, units=units, target_unit=target_unit,
        )
        if not (input_valid & target_finite & target_valid & view_valid).all():
            raise ValueError("Implicit relation undefined/outside declared domain; no rows were dropped")
        return values

    def _evaluate_residual(self, frame, target_values, *, units, target_unit):
        import pandas as pd

        from .coordinates import input_membership

        self._verify()
        schema = self.schema
        X, input_reasons = model_matrix(
            frame, schema, units, allow_invalid=True, allow_invalid_numeric=True, include_reasons=True,
        )
        target = schema["target"]
        if target_values is None:
            if target["column"] not in frame:
                raise ValueError("Relation residuals require the observed target column")
            target_values = frame[target["column"]].to_numpy(copy=False)
        source = target_unit if target_unit is not None else public_unit(schema, target)
        y, admitted, target_reasons = observed_target(
            pd.DataFrame({target["column"]: target_values}), schema, target, source,
            allow_invalid=True, include_reasons=True,
        )
        values = residual_values(self.record, X, y)
        input_valid = input_membership(X, schema, original_domain_checked=True)
        return X, values, input_valid, np.isfinite(y), admitted, np.isfinite(values), input_reasons, target_reasons

    def residual_rows(self, frame, *, units=None, target_unit=None):
        """Return R(X,y), retaining unexecutable rows and their first failing stage."""
        import pandas as pd

        from .hypotheses import _training_range_status

        X, values, input_valid, target_finite, target_valid, view_valid, input_reasons, target_reasons = self._evaluate_residual(
            frame, None, units=units, target_unit=target_unit,
        )
        operands_valid = input_valid & target_finite & target_valid
        valid = operands_valid & view_valid
        reasons = np.select([~input_valid, ~target_finite, ~target_valid, ~view_valid], [
            np.where(np.equal(input_reasons, None), "outside_declared_execution_input_domain", input_reasons),
            target_reasons,
            target_reasons,
            "frozen_residual_undefined_or_unrepresentable",
        ], default=None)
        return pd.DataFrame({"residual": np.where(valid, values, np.nan), "valid": valid, "invalid_reason": reasons,
            "input_valid": input_valid, "observed_target_coordinate_valid": target_finite,
            "target_domain_valid": pd.array(np.where(input_valid & target_finite, target_valid, None), dtype="boolean"),
            "residual_view_valid": pd.array(np.where(operands_valid, view_valid, None), dtype="boolean"),
            "training_range_status": _training_range_status(X, self.schema, input_valid)})

    @property
    def residual_quantity(self):
        """Describe the quantity of the saved relation's original residual."""
        self._verify()
        return residual_quantity(self.record["residual"], self.schema)

    def _projection(self):
        from .hypotheses import Prediction

        return Prediction(self.record, self.metadata)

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
    return record, schema, _relation_metadata(record, metadata)


def _relation_metadata(record, metadata):
    return {**record.get("metadata", {}), **metadata, "candidate_id": record["id"],
            "source_subject": deepcopy(record["subject"]), "origin": deepcopy(record.get("origin", {}))}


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
