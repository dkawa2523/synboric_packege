"""Frozen equation/context inputs and common numerical evidence, without selection."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Mapping
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import _validate_constraints, resolve_config
from ..coordinates import resolve_prediction_schema, response_coordinates, source_input_values
from ..data import (
    column_to_working,
    digest,
    frozen_labels,
    input_variables,
    load_prepared,
    load_prepared_run,
    model_matrix,
    observation_index,
    prepare,
    public_unit,
    read_json,
    write_json,
)
from ..domains import region_mask, validate_bounds, validate_input_domain
from ..execution_views import bind_view
from ..expressions import inspect_equation, parse_expression
from ..hypotheses import (
    artifact_record,
    load_prediction,
    prediction_equations,
)
from ..hypothesis_storage import read_hypotheses, share_contexts, write_hypotheses
from ..model import EQUATION_CHECK_POLICY, _frozen_units, load_model
from ..problem import problem_config, problem_document, requirement_reference
from ..profile_evidence import profile_evidence
from ..question_results import declared_questions
from ..relation_origin import canonical_origin
from ..units import frozen_coordinate, quantity_conversion, unit_policy, unit_spec
from ..worker_process import stop_worker, worker_process
from .numerical import _numerical, default_derivative_step

EVALUATION_AXES = {
    "reggression": "structure",
    "effector": "behavior",
    "likelihood_profiler": "evidence",
    "interpretation": "interpretation",
}
METHODS = {name: f"{__package__}.backends.{axis}" for name, axis in EVALUATION_AXES.items()}
OPTIONS = {
    "interpretation": {"ids", "max_wall_seconds", "paths", "reference", "conditions_only", "rational_interval"},
    "reggression": {"ids", "max_wall_seconds", "patterns"},
    "effector": {"ids", "max_wall_seconds", "kind", "features", "bins", "centering", "grid_points"},
    "likelihood_profiler": {
        "ids",
        "max_wall_seconds",
        "quantities",
        "maxiters",
    },
}


def register_evaluator(name, *, axis, module, options):
    """Explicit installed evaluator hook; no artifact imports or plugin discovery."""
    if not name.isidentifier() or name in METHODS or not isinstance(axis, str) or not axis.isidentifier():
        raise ValueError("New evaluator needs a unique name and a declared analysis axis")
    if not isinstance(module, str) or not module or not all(part.isidentifier() for part in module.split(".")):
        raise ValueError("Evaluator module must be an explicitly installed Python module name")
    METHODS[name] = module
    EVALUATION_AXES[name] = axis
    OPTIONS[name] = set(options) | {"ids", "max_wall_seconds"}


def new_directory(path):
    path = Path(path).resolve()
    if path.exists() and any(path.iterdir()):
        raise ValueError(f"Output must be new/empty: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _manual(definition, variables):
    equation = deepcopy(definition.get("equation"))
    if equation is None:
        parameters = deepcopy(definition.get("parameters", {}))
        names = {v["column"] for v in variables}
        if names & parameters.keys():
            raise ValueError("Manual parameter names conflict with original feature columns")
        public = [{**v, "id": v["column"]} for v in variables]
        equation = parse_expression(definition["expression"], public, trainable=False, parameters=parameters)
        ids = {v["column"]: v["id"] for v in variables}

        def convert(node):
            if "var" in node:
                node["var"] = ids[node["var"]]
            for child in node.get("args", []):
                convert(child)

        convert(equation["ast"])
    for parameter in equation["parameters"].values():
        parameter.setdefault("origin", "user_declared")
    inspect_equation(equation, variables)
    return {
        "id": definition["id"] + "@manual",
        "candidate_id": definition["id"],
        "variant": "manual",
        "kind": "explicit",
        "equation": equation,
        "origin": {"engine": "manual", "knowledge": definition.get("knowledge", "user supplied hypothesis")},
        "native_check": {"kind": "manual declaration; no native engine execution", "passed": True},
    }


def _check_source_units(schema, equations, provenance):
    actual = _frozen_units(schema, {"equations": equations}, reading=True)["unit_coordinates"]["unit_definitions"]
    expected = _frozen_units(provenance, {}, reading=True)["unit_coordinates"]["unit_definitions"]
    if any(actual[label] != expected[label] for label in actual.keys() & expected.keys()):
        raise ValueError("Source unit meanings differ from the prepared study; explicit reinterpretation required")


def _collect(sources, base, refs, provenance):
    records, bindings = [], {}
    common_requirements = requirement_reference(provenance)
    common_config = problem_config(provenance)
    for source in sources:
        if set(source) == {"manual"}:
            records.append(_manual(source["manual"], provenance["variables"]))
            continue
        if set(source) in ({"discovery"}, {"discovery", "prepared_run"}):
            path = (base / source["discovery"]).resolve()
            summary = read_json(path)
            source_profile = profile_evidence(path)
            bindings[str(path)] = digest(path)
            source_run = (base / source["prepared_run"]).resolve() if "prepared_run" in source else Path(refs["run"])
            if summary.get("prepared_sha256") != digest(source_run):
                raise ValueError("Discovery prepared run identity mismatch")
            native_context = read_json(source_run)
            if any(
                native_context.get(key) != provenance.get(key)
                for key in ("data_sha256", "split_sha256", "variables", "target", "input_geometry")
            ):
                raise ValueError("Discovery data/split/units/domain/fixed information differs from this study")
            native_config = problem_config(native_context)
            if native_config["data"]["fixed_constants"] != common_config["data"]["fixed_constants"]:
                raise ValueError("Discovery fixed information differs from this study")
            if native_context["unit_coordinates"] != provenance["unit_coordinates"]:
                raise ValueError("Discovery public unit coordinates differ from this study")
            if native_context["partition_hashes"]["train"] != provenance["partition_hashes"]["train"]:
                raise ValueError("Discovery Train partition differs from this study")
            native_requirements = requirement_reference(native_context)
            response_mode = native_config["search"]["response_mode"]
            native_origin = {
                "summary": summary, "profile_evidence": source_profile, "prepared_run": str(source_run),
                "search_requirements_ref": native_requirements, "search_response_mode": response_mode,
                "search_conditions_match": native_requirements == common_requirements
                and response_mode == common_config["search"]["response_mode"],
            }
            if native_context.get("source_metadata", {}).get("final_history") == "known_exposed":
                native_origin["metadata"] = {"provenance": {
                    "data_sha256": native_context["data_sha256"],
                    "split_sha256": native_context["split_sha256"],
                    "source_metadata": {"final_history": "known_exposed"},
                }}
            bindings[str(source_run)] = digest(source_run)
            candidate_path = path.with_name("candidates.jsonl")
            if (
                summary["status"] not in {"ok", "partial"}
                or summary["portable_status"] != "candidates"
            ):
                records.append(
                    {
                        "id": f"{summary['engine']}/{summary['seed']}@native_result",
                        "kind": "native_result",
                        "origin": {**summary, **native_origin},
                        "native_payload": deepcopy(summary),
                        "unavailable_reason": summary.get("reason", "No portable point equation"),
                    }
                )
                continue
            if digest(candidate_path) != summary["candidates_sha256"]:
                raise ValueError("Discovery candidates checksum mismatch")
            bindings[str(candidate_path)] = digest(candidate_path)
            for line in candidate_path.read_text(encoding="utf-8").splitlines():
                item = json.loads(line)
                records.append(
                    {
                        "id": item["candidate_id"] + "@native",
                        "candidate_id": item["candidate_id"],
                        "variant": "native",
                        "kind": "explicit",
                        "equation": item["equation"],
                        "origin": {
                            "engine": item["engine"],
                            "seed": item["seed"],
                            **native_origin,
                        },
                        "native_check": item["native_check"],
                    }
                )
            continue
        if set(source) in ({"ensemble"}, {"relation", "candidate_id"}):
            key = "ensemble" if "ensemble" in source else "relation"
            path = (base / source[key]).resolve()
            if path.stat().st_size > 20_000_000:
                raise ValueError("Native artifact exceeds import size limit")
            record = artifact_record(read_json(path), candidate_id=source.get("candidate_id"))
            _check_source_units(record["source_schema"], prediction_equations(record), provenance)
            from ..units import quantity_role

            for actual, wanted in zip(record["variables"], provenance["variables"], strict=True):
                if (actual["id"], actual["column"], actual.get("unit"), quantity_role(actual)) != (
                    wanted["id"],
                    wanted["column"],
                    wanted.get("unit"),
                    quantity_role(wanted),
                ):
                    raise ValueError("Native artifact input coordinates/roles differ; no silent reinterpretation")
            if any(record["target"].get(k) != provenance["target"].get(k) for k in ("column", "unit")) or quantity_role(
                record["target"]
            ) != quantity_role(provenance["target"]):
                raise ValueError("Native artifact target coordinates/roles differ")
            bindings[str(path)] = digest(path)
            record.update(
                id=path.stem + "/" + (source.get("candidate_id") or digest(path)[:12]),
                origin={
                    "artifact": str(path),
                    "artifact_sha256": digest(path),
                    "engine": record["native_metadata"].get("engine", "imported_native"),
                    "seed": record["native_metadata"].get("seed"),
                },
            )
            for equation in prediction_equations(record):
                inspect_equation(equation, provenance["variables"])
            records.append(record)
            continue
        if set(source) == {"bundle"}:
            path = (base / source["bundle"]).resolve()
            model = load_model(path) if path.suffix == ".zip" else load_prediction(path)
            imported = deepcopy(model.record) if hasattr(model, "record") else {"kind": "explicit", "equation": model.equation}
            schema = model.schema
            _check_source_units(schema, prediction_equations(imported), provenance)
            wanted = [(v["column"], v["unit"]) for v in provenance["variables"]]
            if [(v["column"], v["unit"]) for v in schema["variables"]] != wanted:
                raise ValueError("Bundle feature order/units differ; explicit conversion required")
            from ..units import quantity_role

            if any(
                quantity_role(a) != quantity_role(b)
                for a, b in zip(schema["variables"], provenance["variables"], strict=True)
            ) or quantity_role(schema["target"]) != quantity_role(provenance["target"]):
                raise ValueError(
                    "Bundle quantity roles differ or are unverified; no silent point/difference reinterpretation"
                )
            if schema["target"]["unit"] != provenance["target"]["unit"]:
                raise ValueError("Bundle target units differ")
            bindings[str(path)] = digest(path)
            records.append(
                {
                    **imported,
                    "id": path.stem + "/" + digest(path)[:12] + "@bundle",
                    "candidate_id": path.stem,
                    "variant": "bundle",
                    "variables": schema["variables"],
                    "input_geometry": schema.get("input_geometry"),
                    "target": schema["target"],
                    "origin": {"bundle": str(path), "metadata": model.metadata},
                    "native_check": imported.get("native_check") or model.metadata.get("selected_native_check")
                    or {"passed": None, "kind": "native parity unverified; checksum is not numerical parity"},
                }
            )
            continue
        if set(source) == {"derived"}:
            from ..estimation import fit_binding, read_fit

            path = (base / source["derived"]).resolve()
            item = read_fit(
                path, binding=fit_binding({"prepared": refs}),
                data_sha256=provenance["data_sha256"], split_sha256=provenance["split_sha256"],
            )
            _check_source_units(item, [item["equation"]], provenance)
            inspect_equation(item["equation"], provenance["variables"])
            bindings[str(path)] = digest(path)
            records.append(
                {
                    "id": item["parent"]["id"] + "/" + item["variant"],
                    "candidate_id": item["parent"]["id"],
                    "variant": item["variant"],
                    "kind": "explicit",
                    "equation": deepcopy(item["equation"]),
                    "variables": item["variables"],
                    "input_geometry": item.get("input_geometry"),
                    "target": item["target"],
                    "origin": {"derived": str(path), "parent": item["parent"], "fit": item},
                    "native_check": {
                        "passed": None,
                        "kind": "named derived point fit; source native remains unchanged",
                    },
                }
            )
            continue
        raise ValueError("Each source is manual, discovery, bundle, derived, ensemble, or relation with candidate_id")
    for record in records:
        record["origin"] = canonical_origin(record.get("origin"), record.get("native_metadata"))
    ids = [item["id"] for item in records]
    if not records or len(ids) != len(set(ids)):
        raise ValueError("Equations require unique nonempty IDs; duplicate hypotheses are not votes")
    return share_contexts(records), bindings


def read_final_claim(path):
    """A pending claim counts as recorded even if its details are unreadable."""
    try:
        claim = read_json(path)
    except FileNotFoundError:
        return None
    except ValueError:
        return {}
    return claim if isinstance(claim, dict) else {}


def final_exposure(refs, provenance, records, *, history="unknown"):
    evidence = []
    if provenance.get("source_metadata", {}).get("final_history") == "known_exposed":
        evidence.append({
            "source": "frozen source metadata: known-exposed Final history",
            "data_sha256": provenance["data_sha256"],
            "split_sha256": provenance["split_sha256"],
        })
    task = Path(refs["run"]).parent.parent
    tasks = {task} | {
        Path(record["origin"]["prepared_run"]).parent.parent
        for record in records
        if record.get("origin", {}).get("prepared_run")
    }
    for source_task in tasks:
        path = source_task / "final_access.json"
        item = read_final_claim(path)
        if item is not None:
            evidence.append(
                {
                    "source": str(path),
                    "data_sha256": item.get("data_sha256") or provenance["data_sha256"],
                    "split_sha256": item.get("split_sha256"),
                }
            )
    for record in records:
        metadata = record.get("origin", {}).get("metadata", {})
        source = metadata.get("provenance", {})
        if (metadata.get("final_metrics") is not None
                or source.get("source_metadata", {}).get("final_history") == "known_exposed"):
            evidence.append(
                {
                    "source": record["origin"].get("bundle") or record["origin"].get("prepared_run"),
                    "data_sha256": source.get("data_sha256"),
                    "split_sha256": source.get("split_sha256"),
                }
            )
    if history == "known_exposed":
        evidence.append(
            {
                "source": "explicit known-exposed history declaration",
                "data_sha256": provenance["data_sha256"],
                "split_sha256": provenance["split_sha256"],
            }
        )
    exposed = any(item["data_sha256"] == provenance["data_sha256"] for item in evidence)
    return {
        "declared_history": history,
        "status": "known prior Final exposure on these data" if exposed else "prior exposure unknown",
        "same_data_exposed": exposed,
        "evidence": evidence,
    }


def validate_study_plan(plan):
    """Check the shape of a full or launcher-supplied partial study plan."""
    allowed = {
        "prepared_run",
        "problem",
        "sources",
        "question",
        "purpose",
        "engineering_tolerance",
        "prediction_comparison",
        "regions",
        "slices",
        "derivative_steps",
        "derivatives",
        "input_distance",
        "data",
        "required_analyses",
        "required_rational_interval",
        "final_history",
        "data_kind",
        "quantity_tolerances",
        "questions",
        "parameter_target",
        "additional_constraints",
        "hypothesis_groups",
        "strata_column",
        "execution_views",
        "response_validation",
        "parameter_evidence_ids",
    }
    if not isinstance(plan, Mapping):
        raise ValueError("Study plan must be an object")
    if set(plan) - allowed:
        raise ValueError(f"Unknown study settings: {set(plan) - allowed}")
    for name in ("data", "regions", "slices", "derivative_steps", "quantity_tolerances", "questions", "additional_constraints",
                 "hypothesis_groups", "execution_views", "prediction_comparison"):
        if name in plan and not isinstance(plan[name], Mapping):
            raise ValueError(f"Study {name} must be an object")
    for name in ("sources", "required_analyses", "parameter_evidence_ids"):
        if name in plan and not isinstance(plan[name], list):
            raise ValueError(f"Study {name} must be a list")
    if "purpose" in plan and plan["purpose"] not in ("local_prediction", "parameter_interpretation", "response_comparison"):
        raise ValueError("Study purpose is local_prediction, parameter_interpretation or response_comparison")
    if "final_history" in plan and plan["final_history"] not in ("unknown", "declared_unseen", "known_exposed"):
        raise ValueError("final_history is unknown, declared_unseen or known_exposed")
    if "derivatives" in plan and type(plan["derivatives"]) is not bool:
        raise ValueError("derivatives is an explicit boolean request")
    if "input_distance" in plan and type(plan["input_distance"]) is not bool:
        raise ValueError("input_distance is an explicit boolean request")
    if plan.get("response_validation") is not None and not isinstance(plan["response_validation"], Mapping):
        raise ValueError("response_validation must be an object")
    ids = plan.get("parameter_evidence_ids", [])
    if any(not isinstance(item, str) or not item.strip() for item in ids) or len(set(ids)) != len(ids):
        raise ValueError("parameter_evidence_ids must be a list of unique nonempty record IDs")


def _study_constraints(provenance, additional):
    config = problem_config(provenance)
    if not additional:
        return config, {"probes": [], "response_bounds": [None, None]}
    response = {"probes": [], "response_bounds": [None, None], "response_checks": []}
    if set(additional) - {"require_units", "max_nodes", "max_free_parameters", *response}:
        raise ValueError("Additional study constraints accept units, size and sampled response requirements only")
    original = config["constraints"]
    validated = {**original, **response, **deepcopy(additional)}
    validated.setdefault("unit_search", False)
    _validate_constraints(validated)
    if original["require_units"] and additional.get("require_units") is False:
        raise ValueError("Additional constraints cannot weaken a source requirement")
    if additional.get("max_nodes", original["max_nodes"]) > original["max_nodes"]:
        raise ValueError("Additional constraints cannot increase the source node cap")
    old_cap = original.get("max_free_parameters")
    if old_cap is not None and (additional.get("max_free_parameters", old_cap) is None
                                or additional.get("max_free_parameters", old_cap) > old_cap):
        raise ValueError("Additional constraints cannot increase the source parameter cap")
    variables = input_variables(provenance)
    columns = {v["column"] for v in variables}
    for point in [*validated["probes"], *[p for r in validated["response_checks"] for p in r["points"]]]:
        if not isinstance(point, dict) or set(point) != columns:
            raise ValueError("Study response points must contain exactly the public input columns")
        for value in point.values():
            validate_bounds([value, value])
            if value is None:
                raise ValueError("Study response points must be finite")
    for request in validated["response_checks"]:
        if ("feature" in request and request["feature"] not in columns
                or "direction" in request and (not isinstance(request["direction"], dict)
                    or set(request["direction"]) != columns or not any(request["direction"].values()))):
            raise ValueError("Study response feature/direction must name public input columns")
        if "direction" in request and unit_spec(request["path_unit"]) is None:
            raise ValueError("Response path parameter needs a known unit")
        for value in request.get("direction", {}).values():
            validate_bounds([value, value])
    transforms = {}
    for variable in [*variables, provenance["target"]]:
        frozen = frozen_coordinate(provenance, variable)
        transforms[variable["column"]] = ((frozen["scale"], frozen["offset"]) if frozen else quantity_conversion(
            public_unit(provenance, variable), variable.get("unit"), variable.get("coordinate_role")))
    validated = response_coordinates(validated, transforms, provenance["target"]["column"])
    if validated["probes"]:
        points = np.asarray([[p[v["column"]] for v in variables] for p in validated["probes"]])
        validate_input_domain(points, variables)
        if not region_mask(points, (provenance.get("input_geometry") or {}).get("domain")).all():
            raise ValueError("Study response points are outside the frozen input domain")
    from ..response_search import response_stencil
    for request in validated["response_checks"]:
        response_stencil(variables, request, domain=(provenance.get("input_geometry") or {}).get("domain"))
    additional_probes = {key: validated[key] for key in ("probes", "response_bounds")}
    # Each derivative is already its own condition. Value bounds stay with the
    # points they were declared for and cannot be expressed as a single range.
    for key in additional_probes:
        validated[key] = original[key]
    validated["response_checks"] = original["response_checks"] + validated["response_checks"]
    config["constraints"] = validated
    return config, additional_probes


def resolve_study_inputs(plan, refs, provenance):
    with unit_policy(provenance):
        return _resolve_study_inputs(plan, refs, provenance)


def _resolve_study_inputs(plan, refs, provenance):
    """Resolve candidate-independent study criteria and coordinates using Train/Selection only."""
    additional = plan.get("additional_constraints", {})
    evaluation_config, additional_probes = _study_constraints(provenance, additional)
    roles = {"evidence_fit": "train", "comparison": "selection", "behavior_reference": "train", **plan.get("data", {})}
    if set(roles) != {"evidence_fit", "comparison", "behavior_reference"} or roles["evidence_fit"] != "train":
        raise ValueError("Likelihood fitting uses Train only; data roles are explicit and unique")
    if roles["comparison"] != "selection" or roles["behavior_reference"] not in {"train", "selection"}:
        raise ValueError("Comparison uses Selection; Final is unavailable before an explicit frozen choice")
    arrays = {}
    geometry = provenance.get("input_geometry")
    mapped = bool(geometry and geometry.get("map"))
    for partition in ("train", "selection"):
        X, y, ids, *original = load_prepared(refs, provenance, partition, include_source=mapped)
        arrays.update(
            {partition + "_X": X, partition + "_y": y, partition + "_ids": ids, partition + "_weights": np.ones(len(y))}
        )
        if mapped:
            arrays[partition + "_source_X"] = original[0] if original[0] is not None else source_input_values(X, geometry)
    identities = observation_index(provenance)
    group_column = provenance["config"]["split"].get("group_column")
    if group_column:
        groups = dict(zip(identities["sample_id"], identities["group"], strict=True))
        for partition in ("train", "selection"):
            arrays[partition + "_groups"] = np.asarray([groups[key] for key in arrays[partition + "_ids"]], dtype=str)
    strata_column = plan.get("strata_column")
    if strata_column:
        if strata_column == provenance["target"]["column"]:
            raise ValueError("A stratum label cannot read held-out target values as metadata")
        labels = frozen_labels(provenance, strata_column)
        arrays["strata_ids"], arrays["frozen_strata"] = labels["sample_id"], labels["label"]
        lookup = dict(zip(labels["sample_id"], labels["label"], strict=True))
        for partition in ("train", "selection"):
            arrays[partition + "_strata"] = np.asarray([lookup[key] for key in arrays[partition + "_ids"]], dtype=str)
    variables = provenance["variables"]
    source_variables = input_variables(provenance)
    columns = {v["column"] for v in source_variables}
    source_by_column = {v["column"]: v for v in source_variables}
    regions = plan.get("regions", {"all": {}})
    region_bounds = {}
    for name, bounds in regions.items():
        if not isinstance(bounds, Mapping) or set(bounds) - columns:
            raise ValueError("Region names must be original feature columns")
        region_bounds[name] = {}
        for column, limits in bounds.items():
            validate_bounds(limits)
            variable = source_by_column[column]
            region_bounds[name][column] = [
                None if endpoint is None else float(column_to_working(endpoint, provenance, variable, public_unit(provenance, variable)))
                for endpoint in limits
            ]
    steps = plan.get("derivative_steps", {})
    if set(steps) - columns:
        raise ValueError("Derivative steps use original feature columns")
    source_train = arrays.get("train_source_X", arrays["train_X"])
    unit_coordinates = (provenance.get("unit_coordinates") or {}).get("columns", {})
    resolved_steps, source_deltas, automatic_steps = [], [], []
    for i, variable in enumerate(source_variables):
        column = variable["column"]
        scale = abs(unit_coordinates.get(column, {}).get("scale", 1.0))
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            automatic = column not in steps
            automatic_steps.append(automatic)
            default_delta = default_derivative_step(source_train[:, i], variable.get("domain")) if automatic else None
            step = steps[column] if not automatic else None if default_delta is None else default_delta / scale
            if automatic and (step is None or not np.isfinite(step * scale) or step * scale <= 0):
                resolved_steps.append(None)
                source_deltas.append(None)
                continue
            validate_bounds([step, step])
            if step is None or step <= 0 or not np.isfinite(step * scale) or step * scale <= 0:
                raise ValueError("Derivative steps must be positive representable public-coordinate increments")
            resolved_steps.append(float(step))
            source_deltas.append(float(step * scale))
    working_steps = source_deltas if "train_source_X" not in arrays else [
        default_derivative_step(column, variable.get("domain"))
        for column, variable in zip(arrays["train_X"].T, variables, strict=True)
    ]
    parameter_target = plan.get("parameter_target")
    if parameter_target not in {None, "conditional_model", "latent_relation"}:
        raise ValueError(
            "parameter_target is conditional_model or latent_relation, not inferred from coefficient names"
        )
    observation = provenance["config"].get("observation_model") or {}
    if (
        plan.get("purpose") == "parameter_interpretation"
        and (observation.get("errors") or {}).get("inputs")
        and parameter_target is None
    ):
        raise ValueError(
            "Known input error: explicitly choose parameter_target conditional_model or latent_relation; fixed-X intervals do not identify latent physical coefficients"
        )
    tolerance = plan.get("engineering_tolerance")
    if tolerance is not None:
        from ..units import convert_width

        if not isinstance(tolerance, dict) or set(tolerance) != {"value", "unit"} or type(tolerance["value"]) not in (int, float):
            raise ValueError("Engineering tolerance quantity needs value and unit")
        tolerance = float(convert_width(tolerance["value"], tolerance["unit"], provenance["target"].get("unit")))
    if tolerance is not None and (not np.isfinite(tolerance) or tolerance <= 0):
        raise ValueError(
            "Engineering tolerance must be a positive representable value/unit width"
        )
    prediction_comparison = None
    if "prediction_comparison" in plan:
        from ..units import convert_width

        request = plan["prediction_comparison"]
        if set(request) != {"reference", "region", "minimum_rmse_improvement"}:
            raise ValueError("Prediction comparison needs reference, region and minimum_rmse_improvement")
        reference = request["reference"]
        if (not isinstance(reference, Mapping) or set(reference) != {"engine", "seed"}
                or not isinstance(reference["engine"], str) or not reference["engine"].strip()
                or type(reference["seed"]) is not int):
            raise ValueError("Prediction comparison reference needs an engine and integer seed")
        region = request["region"]
        if not isinstance(region, str) or region not in regions:
            raise ValueError("Prediction comparison region must name a frozen study region")
        minimum = request["minimum_rmse_improvement"]
        if (not isinstance(minimum, Mapping) or set(minimum) != {"value", "unit"}
                or type(minimum["value"]) not in (int, float)
                or not isinstance(minimum["unit"], str) or not minimum["unit"].strip()):
            raise ValueError("Minimum RMSE improvement needs a numeric value and an explicit unit")
        unit = provenance["target"].get("unit")
        try:
            improvement = float(convert_width(minimum["value"], minimum["unit"], unit))
        except OverflowError as exc:
            raise ValueError("Minimum RMSE improvement must be positive and representable") from exc
        if not np.isfinite(improvement) or improvement <= 0:
            raise ValueError("Minimum RMSE improvement must be positive and representable")
        prediction_comparison = {
            "reference": dict(reference),
            "region": region,
            "bounds": regions[region],
            "bound_units": {column: public_unit(provenance, source_by_column[column]) for column in regions[region]},
            "minimum_rmse_improvement": {"value": improvement, "unit": unit},
        }
    response_validation = deepcopy(plan.get("response_validation"))
    if response_validation is not None:
        from ..units import convert_width

        if (
            set(response_validation) != {"pairs", "tolerance", "scope"}
            or not isinstance(response_validation["scope"], str)
            or not response_validation["scope"].strip()
        ):
            raise ValueError(
                "Response validation fixes ordered Selection ID pairs, tolerance quantity and interpretation scope"
            )
        pairs = response_validation["pairs"]
        ids = set(arrays["selection_ids"].tolist())
        if (
            not isinstance(pairs, list)
            or not pairs
            or any(
                not isinstance(pair, list)
                or len(pair) != 2
                or any(not isinstance(i, str) or i not in ids for i in pair)
                or pair[0] == pair[1]
                for pair in pairs
            )
        ):
            raise ValueError("Response pairs must name two distinct existing Selection IDs, never Final rows")
        if len({tuple(pair) for pair in pairs}) != len(pairs):
            raise ValueError("Duplicate response pairs are not repeated evidence")
        quantity = response_validation["tolerance"]
        if not isinstance(quantity, dict) or set(quantity) != {"value", "unit"}:
            raise ValueError("Response RMSE tolerance needs an explicit value/unit difference quantity")
        threshold = float(convert_width(quantity["value"], quantity["unit"], provenance["target"].get("unit")))
        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("Response tolerance must be positive and representable")
        response_validation.update(
            max_rmse=threshold,
            unit=provenance["target"].get("unit"),
            data_role="selection",
            direction="second observation minus first",
        )
    questions = declared_questions(plan.get("questions", {}))
    for question in questions.values():
        definition = question["request"]["definition"]
        if "prediction_at" in definition:
            point = definition["prediction_at"]
            if set(point) != columns:
                raise ValueError("Question prediction_at must name all public input columns")
            for value in point.values():
                validate_bounds([value, value])
                if value is None:
                    raise ValueError("Question prediction_at needs finite public coordinates")
            expected = {v["column"]: public_unit(provenance, v) for v in source_variables}
            if "input_units" in definition and definition["input_units"] != expected:
                raise ValueError("Question input_units must match the frozen public column units")
            definition["input_units"] = expected
    quantity_tolerances = deepcopy(plan.get("quantity_tolerances", {}))
    for name, requirement in quantity_tolerances.items():
        if (
            name not in questions
            or not isinstance(requirement, dict) or set(requirement) != {"max_width", "unit"}
            or not requirement["unit"]
            or type(requirement["max_width"]) not in (int, float)
            or not np.isfinite(requirement["max_width"])
            or requirement["max_width"] <= 0
        ):
            raise ValueError("Each quantity tolerance needs a declared question, positive max_width and explicit unit")
        from ..units import convert_width
        unit = questions[name]["unit"]
        requirement["max_width"] = float(convert_width(requirement["max_width"], requirement["unit"], unit))
        requirement["unit"] = unit
    if not set(plan.get("required_analyses", [])) <= METHODS.keys():
        raise ValueError("Unknown required evidence method")
    required_interval = None
    if "required_rational_interval" in plan:
        from .backends.interpretation import _rational_request

        required_interval = _rational_request({"rational_interval": plan["required_rational_interval"]}, provenance)
    slices = {}
    for name, definition in plan.get("slices", {}).items():
        if not name.isidentifier() or definition["feature"] not in columns:
            raise ValueError("Slice name must be an identifier and feature an original column")
        at = definition.get("at", {})
        if set(at) != columns - {definition["feature"]}:
            raise ValueError("Specify all other slice conditions explicitly; no hidden median recipe")
        inputs = [v["column"] for v in source_variables]
        points = [[x if c == definition["feature"] else at[c] for c in inputs] for x in definition["grid"]]
        if not points or not np.isfinite(points).all():
            raise ValueError("Slice needs finite points")
        X = model_matrix(pd.DataFrame(points, columns=inputs), provenance, allow_invalid=True)
        slices[name] = {
            **definition, "X": [row.tolist() if np.isfinite(row).all() else [None] * X.shape[1] for row in X],
            "input_coordinates": "source public units", "source_points": points,
            "input_units": {v["column"]: public_unit(provenance, v) for v in source_variables},
            "support": "user requested slice; joint support not established",
        }
    history = plan.get("final_history", "unknown")
    context = {
        "schema_version": 2 if response_validation is not None else 1,
        "prepared": refs,
        "prepared_sha256": digest(refs["run"]),
        "variables": variables,
        "target": provenance["target"],
        "unit_coordinates": provenance.get("unit_coordinates"),
        "display_units": provenance["config"]["data"].get("display_units", {}),
        "input_geometry": provenance.get("input_geometry"),
        "config": evaluation_config,
        "response_point_origin": {
            "additional_input_units": evaluation_config["data"]["units"],
            "additional_input_coordinates": "canonical problem coordinates after frozen public conversion, before input geometry",
            "discovery_probes": len(problem_config(provenance)["constraints"].get("probes", [])),
            "discovery_checks": len(problem_config(provenance)["constraints"].get("response_checks", [])),
            "additional_value_checks": additional_probes,
        },
        "constraint_application": {
            "kind": "postcheck only; no claim these additions were enforced in native search",
            "discovery_constraints": problem_config(provenance)["constraints"],
            "discovery_requirements_ref": requirement_reference(provenance),
            "additional": additional,
            "candidate_pool": "the immutable source pool, including its recorded export cap and truncation",
        },
        "data_sha256": provenance["data_sha256"],
        "split_sha256": provenance["split_sha256"],
        "data_roles": roles,
        **({"source_metadata": deepcopy(provenance["source_metadata"])} if "source_metadata" in provenance else {}),
        "partitions": provenance.get("partitions"),
        "observation_model": provenance["config"].get("observation_model"),
        "regions": regions,
        "region_bounds": region_bounds,
        "slices": slices,
        "derivative_steps": resolved_steps,
        "source_derivative_deltas": source_deltas,
        "working_derivative_steps": working_steps,
        "derivative_step_policy": "scale-aware-central/v1",
        "automatic_derivative_steps": automatic_steps,
        "automatic_working_derivative_steps": automatic_steps if "train_source_X" not in arrays else [True] * len(variables),
        "derivative_variables": [{**v, "unit": public_unit(provenance, v)} for v in source_variables],
        "compute_derivatives": bool(plan.get("derivatives", False)),
        **({"input_distance": True} if plan.get("input_distance") else {}),
        "group_column": group_column,
        "strata_column": strata_column,
        "derivative_method": (
            "central finite differences in public inputs; all stencil points valid; target in working units; not analytic. "
            "Automatic steps use Train/domain scale and representable spacing, compare h and h/2, "
            "and retain invalid, roundoff-dominated or disagreeing differences as NaN with jacobian_valid=false. "
            "Explicit public steps keep their declared finite-step meaning."
        ),
        "question": plan.get("question", "Compare equation hypotheses"),
        "purpose": plan.get("purpose", "local_prediction"),
        "parameter_target": parameter_target or "conditional_model",
        "engineering_tolerance": tolerance,
        **({"prediction_comparison": prediction_comparison} if prediction_comparison is not None else {}),
        "response_validation": response_validation,
        "parameter_evidence_ids": plan.get("parameter_evidence_ids", []),
        "required_analyses": plan.get("required_analyses", []),
        **({"required_rational_interval": required_interval} if required_interval is not None else {}),
        "questions": questions,
        "quantity_tolerances": quantity_tolerances,
        "data_kind": plan.get("data_kind", "unspecified; not asserted to be equipment measurements"),
        "final_history": history,
        "support": "marginal Train ranges only; not a joint-feasibility or safety guarantee",
        "feature_ranges": provenance["feature_ranges"],
    }
    return context, arrays


def create_study(plan, *, run_dir):
    """Resolve and evaluate equations on Train/Selection. Never load Final targets or select."""
    base = Path.cwd()
    if isinstance(plan, (str, Path)):
        base = Path(plan).resolve().parent
        plan = read_json(plan)
    validate_study_plan(plan)
    plan = deepcopy(plan)
    directory = new_directory(run_dir)
    if ("prepared_run" in plan) == ("problem" in plan):
        raise ValueError("Supply one prepared_run or one problem config (preparation only, no implicit search)")
    if "problem" in plan:
        cfg = resolve_config(plan["problem"])
        refs = prepare(cfg, directory / "prepare")
        refs, provenance = load_prepared_run(refs)
    else:
        path = (base / plan["prepared_run"]).resolve()
        refs, provenance = load_prepared_run(path)
    with unit_policy(provenance):
        context, arrays = resolve_study_inputs(plan, refs, provenance)
        records, bindings = _collect(plan["sources"], base, refs, provenance)
        from ..parameters import complete_coefficient_units

        for record in records:
            schema = resolve_prediction_schema(record, context)
            variables, target = schema["variables"], schema["target"]
            equations = prediction_equations(record)
            previous = record.get("component_coefficient_units")
            if previous is None and record["kind"] == "ensemble":
                previous = [member.get("native_check", {}).get("coefficient_unit_inference")
                            for member in record["members"]]
            elif previous is None and len(equations) == 1:
                previous = [record.get("coefficient_unit_inference", record.get("native_check", {}).get(
                    "coefficient_unit_inference"
                ))]
            completed = []
            for index, equation in enumerate(equations):
                typed, evidence = complete_coefficient_units(equation, variables, target)
                prior = previous[index] if previous is not None else None
                if prior and not evidence.get("applied_units") and evidence["status"] == prior.get("status"):
                    # Typed native exports already carry their original inference.
                    # Reinferring a fully typed equation must not erase that basis.
                    evidence = deepcopy(prior)
                equation.clear()
                equation.update(typed)
                completed.append(evidence)
            if len(completed) == 1:
                record["coefficient_unit_inference"] = completed[0]
            elif completed:
                record["component_coefficient_units"] = completed
    if set(context["parameter_evidence_ids"]) - {record["id"] for record in records}:
        raise ValueError("parameter_evidence_ids must refer to immutable record IDs in this study")
    equations = [equation for record in records for equation in prediction_equations(record)]
    context = _frozen_units(context, {"equations": equations})
    context["equation_check_policy"] = EQUATION_CHECK_POLICY
    for record in records:
        schema = resolve_prediction_schema(record, context)
        schema["equation_check_policy"] = EQUATION_CHECK_POLICY
        record["applicable_schema"] = schema
        record.pop("execution_domain", None)
    views = plan.get("execution_views", {})
    if set(views) - {r["id"] for r in records}:
        raise ValueError("Execution views refer to explicit immutable relation IDs")
    records = [bind_view(record, views.get(record["id"], record.get("execution_view"))) for record in records]
    groups = plan.get("hypothesis_groups", {})
    if not set(groups) <= {r["id"] for r in records}:
        raise ValueError("Hypothesis annotations use explicit record IDs")
    for group in groups.values():
        if set(group) != {"label", "rationale"} or not all(isinstance(v, str) and v.strip() for v in group.values()):
            raise ValueError("Each scientific hypothesis annotation needs label and rationale; syntax is not meaning")
    context.update({
        "hypothesis_groups": groups,
        "final_exposure": final_exposure(refs, provenance, records, history=context["final_history"]),
        "source_bindings": bindings,
        "runtime": {
            "python": platform.python_version(),
            "image": os.getenv("SYMBOLIC_CONTAINER_IMAGE_ID"),
            "common_source_sha256": {
                name: digest(Path(__file__).parents[1] / name)
                for name in (
                    "equation_evaluation/api.py",
                    "equation_evaluation/numerical.py",
                    "estimation.py",
                    "fitting.py",
                    "execution_views.py",
                    "question_results.py",
                    "metrics.py",
                    "operators.py",
                    "hypotheses.py",
                    "hypothesis_storage.py",
                    "selection.py",
                    "units.py",
                    "coordinates.py",
                    "numerical_fidelity.py",
                    "expressions.py",
                    "constraints.py",
                    "domains.py",
                    "parameters.py",
                )
            },
        },
    })
    with unit_policy(context):
        if context.get("input_distance"):
            from .numerical import save_input_distance

            context["selection_input_distance"] = save_input_distance(
                context, arrays, arrays, arrays["selection_X"], source=arrays.get("selection_source_X"), prefix="selection_",
            )
        rows = _numerical(context, records, arrays)
    write_json(directory / "request.json", plan)
    stored_context = _frozen_units(
        {**context, **problem_document(context["config"])}, {"equations": equations},
    )
    write_json(directory / "resolved.json", stored_context)
    write_hypotheses(directory / "hypotheses.json", records)
    write_json(directory / "numerical.json", rows)
    np.savez_compressed(directory / "numerical.npz", **arrays)
    write_json(
        directory / "study.json",
        {
            "schema_version": 6,
            "files": {
                name: digest(directory / name)
                for name in ("resolved.json", "hypotheses.json", "numerical.json", "numerical.npz")
            },
        },
    )
    return directory


@contextmanager
def open_study_evidence(directory):
    """Verify the complete study and open its numerical arrays for selective reading."""
    directory = Path(directory).resolve()
    manifest = read_json(directory / "study.json")
    if manifest.get("schema_version") != 6 or set(manifest["files"]) != {
        "resolved.json",
        "hypotheses.json",
        "numerical.json",
        "numerical.npz",
    }:
        raise ValueError("Unsupported study manifest")
    for name, expected in manifest["files"].items():
        if digest(directory / name) != expected:
            raise ValueError(f"Study evidence changed: {name}")
    context = read_json(directory / "resolved.json")
    if context.get("equation_check_policy") != EQUATION_CHECK_POLICY:
        raise ValueError("Unsupported study equation check policy")
    records = read_hypotheses(directory / "hypotheses.json")
    context = _frozen_units(context, {"equations": [
        equation for record in records for equation in prediction_equations(record)
    ]}, reading=True)
    context["config"] = problem_config(context)
    for record in records:
        from ..execution_views import verify_subject

        if "applicable_schema" not in record:
            raise ValueError("Current study lost its frozen applicable_schema")
        if record["applicable_schema"].get("equation_check_policy") != EQUATION_CHECK_POLICY:
            raise ValueError("Study prediction differs from the current equation check policy")
        verify_subject(record)
    rows = read_json(directory / "numerical.json")
    with unit_policy(context), np.load(directory / "numerical.npz", allow_pickle=False) as arrays:
        yield context, records, rows, arrays


def read_study_evidence(directory):
    with open_study_evidence(directory) as (context, records, rows, arrays):
        return context, records, rows, {key: arrays[key] for key in arrays.files}


def load_study(directory):
    context, records, rows, arrays = read_study_evidence(directory)
    if digest(context["prepared"]["run"]) != context["prepared_sha256"]:
        raise ValueError("Prepared context changed")
    for name, expected in context["source_bindings"].items():
        if digest(name) != expected:
            raise ValueError("Source equation artifacts changed")
    return context, records, rows, arrays


def evaluate_equations(study_dir, method, *, run_dir, options=None):
    """Explicit optional analysis; imports no search libraries and never chooses/refits source candidates."""
    context, records, _, _ = load_study(study_dir)
    if method not in METHODS:
        raise ValueError(f"Unknown evaluation method: {method}")
    options = deepcopy(options or {})
    if "ids" in options:
        ids = options["ids"]
        if (not isinstance(ids, list) or not ids or any(not isinstance(item, str) for item in ids)
                or not set(ids) <= {r["id"] for r in records}):
            raise ValueError("Evaluation IDs must be a nonempty list from the frozen hypothesis pool; omit ids for all")
    if set(options) - OPTIONS[method]:
        raise ValueError(f"Unknown {method} options: {set(options) - OPTIONS[method]}")
    if method == "likelihood_profiler":
        from ..question_results import resolve_quantities

        resolve_quantities(context, options)
    if method == "interpretation" and "conditions_only" in options:
        if type(options["conditions_only"]) is not bool:
            raise ValueError("conditions_only must be boolean")
        if options["conditions_only"] and {"paths", "reference"} & options.keys():
            raise ValueError("conditions_only uses frozen observation rows; omit paths and reference")
    seconds = options.get("max_wall_seconds", 120)
    if not isinstance(seconds, (int, float)) or not np.isfinite(seconds) or not 0 < seconds <= 3600:
        raise ValueError("Evaluation wall budget must be finite and in (0,3600]")
    directory = new_directory(run_dir)
    from ..domains import runtime_extensions

    job = write_json(
        directory / "job.json",
        {
            "runtime_extensions": runtime_extensions(),
            "study": str(Path(study_dir).resolve()),
            "method": method,
            "directory": str(directory),
            "options": options,
            "axis": EVALUATION_AXES[method],
            "backend_module": METHODS[method],
        },
    )
    with (directory / "worker.log").open("w", encoding="utf-8") as log:
        started = time.monotonic()
        with worker_process(
            [sys.executable, "-m", f"{__package__}.worker", str(job)],
            stdout=log,
            stderr=subprocess.STDOUT,
        ) as process:
            try:
                process.wait(timeout=seconds)
            except subprocess.TimeoutExpired:
                stop_worker(process)
                write_json(directory / "result.json", {"outcome": "failed", "reason": "worker timeout", "results": []})
    result = (
        read_json(directory / "result.json")
        if (directory / "result.json").is_file()
        else {"outcome": "failed", "reason": f"Worker exit {process.returncode}; see worker.log", "results": []}
    )
    result.update(
        {
            "schema_version": 1,
            "method": method,
            "study_sha256": digest(Path(study_dir) / "study.json"),
            "options": options,
            "runtime_image": os.getenv("SYMBOLIC_CONTAINER_IMAGE_ID"),
            "worker_exit_code": process.returncode,
            "wall_seconds": time.monotonic() - started,
        }
    )
    write_json(directory / "result.json", result)
    return directory
