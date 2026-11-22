"""Atomic, data-only model bundles. Inference never imports a search engine."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .constraints import dimensions
from .data import model_matrix, validate_model_coordinates
from .expressions import inspect_equation
from .units import (
    UNIT_RESOLVER,
    declared_unit_labels,
    freeze_unit_definitions,
    quantity_conversion,
    quantity_role,
    unit_policy,
)

EQUATION_CHECK_POLICY = "unit-relations-and-roles/v4"


def _frozen_units(schema, equation, *, reading=False):
    """Freeze saved coordinates and domain code; readers never add runtime bindings."""
    # Reading validates the frozen object without copying or changing shared
    # provenance. A new writer owns an editable, data-only schema projection.
    result = schema if reading else json.loads(json.dumps(schema, allow_nan=False))
    if not reading and result.get("input_geometry") is not None:
        from .domains import freeze_region

        result["input_geometry"]["domain"] = freeze_region(result["input_geometry"]["domain"])
        if result.get("execution_domain") is not None:
            result["execution_domain"] = freeze_region(result["execution_domain"])
    coordinates = result.get("unit_coordinates") or {}
    if not reading:
        result["unit_coordinates"] = coordinates
    labels = set(declared_unit_labels({"schema": schema, "equation": equation}))
    if reading:
        from .domains import check_region_definition

        pending = [(result.get("input_geometry") or {}).get("domain"), result.get("execution_domain")]
        while pending:
            region = pending.pop()
            if region is None:
                continue
            if region["kind"] == "extension":
                if "implementation" not in region:
                    raise ValueError("Saved extension domain requires frozen implementation fingerprints")
                check_region_definition(region, region["columns"])
            elif region["kind"] == "intersection":
                pending.extend(region["regions"])
            elif region["kind"] == "pullback":
                pending.append(region["source_domain"])
        if (coordinates.get("unit_resolver") != UNIT_RESOLVER
                or not isinstance(coordinates.get("unit_definitions"), dict)
                or labels - coordinates["unit_definitions"].keys()):
            raise ValueError("Saved quantities require the current frozen unit resolver and definitions")
        with unit_policy(result):
            pass
        return result
    coordinates.setdefault("unit_resolver", UNIT_RESOLVER)
    with unit_policy(result):
        coordinates["unit_definitions"] = {
            **coordinates.get("unit_definitions", {}), **freeze_unit_definitions(labels),
        }
    return result


def validate_prediction(schema, equations, *, subject=None, reading=False):
    """Validate frozen coordinates, quantity roles and every prediction equation."""
    from .equation_templates import validate_template_binding

    if not equations:
        raise ValueError("Saved output has no X-only prediction")
    if not isinstance(schema.get("target"), dict):
        raise ValueError("Prediction requires an explicit target quantity, with unknown unit declared as null")
    policy = schema.get("equation_check_policy")
    if not reading and policy is None:
        schema["equation_check_policy"] = policy = EQUATION_CHECK_POLICY
    if policy != EQUATION_CHECK_POLICY:
        raise ValueError(f"Unsupported saved equation check policy: {policy!r}")
    validate_model_coordinates(schema)
    record = subject.get("prediction", {}) if subject is not None else {}
    if record and schema != record.get("applicable_schema"):
        raise ValueError("Saved prediction schema differs from its frozen applicable_schema")
    with unit_policy(schema):
        for field in ("variables", "target"):
            if field not in record:
                continue
            original = record[field] if field == "variables" else [record[field]]
            execution = schema[field] if field == "variables" else [schema[field]]
            if (len(original) != len(execution) or any(
                a.get("column") != b.get("column") or (field == "variables" and a.get("id") != b.get("id"))
                for a, b in zip(original, execution, strict=True)
            )):
                raise ValueError("Saved prediction schema differs from its bound input/target order")
            for a, b in zip(original, execution, strict=True):
                role = quantity_role(a)
                if role != quantity_role(b):
                    raise ValueError("Saved prediction schema differs from its bound quantity roles")
                scale, offset = quantity_conversion(a.get("unit"), b.get("unit"), role)
                if not np.isclose(scale, 1., rtol=1e-14, atol=0) or offset != 0:
                    raise ValueError("Saved prediction schema differs from its bound unit coordinates")
    ids = [v["id"] for v in schema["variables"]]
    columns = [v["column"] for v in schema["variables"]]
    if len(set(ids)) != len(ids) or len(set(columns)) != len(columns):
        raise ValueError("Invalid model feature schema")
    with unit_policy(schema):
        for equation in equations:
            inspect_equation(equation, schema["variables"])
            validate_template_binding(equation, schema["variables"])
            status, reasons = dimensions(equation, schema["variables"], schema.get("target", {}))
            if status == "fail":
                prefix = "Stored model has a" if reading else "Cannot save a"
                raise ValueError(prefix + " known unit-coordinate mismatch: " + "; ".join(reasons))


@dataclass
class EquationModel:
    equation: dict
    schema: dict
    metadata: dict

    def input_matrix(self, frame, units=None):
        with unit_policy(self.schema):
            return model_matrix(frame, self.schema, units)

    def _prediction(self):
        from .hypotheses import Prediction

        return Prediction.bind(
            {"id": "scalar_model", "kind": "explicit", "equation": self.equation}, self.schema, self.metadata,
        )

    def evaluate(self, frame, *, units=None, output_unit=None):
        """Return values and validity using the same bound executor as a Study."""
        return self._prediction().evaluate(frame, units=units, output_unit=output_unit)

    def predict(self, frame, *, units=None, output_unit=None):
        """Strict public prediction; invalid rows are retained by evaluate instead."""
        return self._prediction().predict(frame, units=units, output_unit=output_unit)


def save_model(path, equation, schema, metadata):
    schema = _frozen_units(schema, {"equation": equation, "metadata": metadata})
    validate_prediction(schema, [equation])
    payloads = {
        name + ".json": json.dumps(value, indent=2, allow_nan=False).encode("utf-8")
        for name, value in {"equation": equation, "schema": schema, "metadata": metadata}.items()
    }
    manifest = {
        "schema_version": 2,
        "files": {k: hashlib.sha256(v).hexdigest() for k, v in payloads.items()},
    }
    payloads["manifest.json"] = json.dumps(manifest).encode()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, suffix=".zip")
    os.close(descriptor)
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            for name, value in payloads.items():
                bundle.writestr(name, value)
        os.replace(temporary, path)
    finally:
        if Path(temporary).exists():
            Path(temporary).unlink()
    return path


def load_model(path):
    expected = {"equation.json", "schema.json", "metadata.json", "manifest.json"}
    with zipfile.ZipFile(path) as bundle:
        if (
            set(bundle.namelist()) != expected
            or len(bundle.namelist()) != 4
            or any(i.file_size > 5_000_000 for i in bundle.infolist())
        ):
            raise ValueError("Invalid bundle members or size")
        payloads = {name: bundle.read(name) for name in expected}
    manifest = json.loads(payloads.pop("manifest.json"))
    if (type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 2
            or set(manifest.get("files", {})) != set(payloads)):
        raise ValueError("Unsupported bundle manifest")
    for name, value in payloads.items():
        if manifest["files"][name] != hashlib.sha256(value).hexdigest():
            raise ValueError(f"Bundle checksum mismatch: {name}")
    values = {name.removesuffix(".json"): json.loads(value) for name, value in payloads.items()}
    schema = _frozen_units(values["schema"], values["equation"], reading=True)
    values["schema"] = schema
    if len(schema["feature_ranges"]) != len(schema["variables"]):
        raise ValueError("Invalid model feature schema")
    validate_prediction(schema, [values["equation"]], reading=True)
    return EquationModel(**values)
