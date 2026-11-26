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

from ..config import _validate_constraints, resolve_config
from ..coordinates import response_coordinates, source_input_values
from ..data import (
    column_to_working,
    digest,
    frozen_labels,
    input_variables,
    load_prepared,
    load_prepared_run,
    observation_index,
    prepare,
    public_unit,
    read_json,
    value_digest,
    verify_inventory,
    write_json,
)
from ..domains import region_mask, validate_bounds, validate_input_domain
from ..execution_views import bind_view, verify_subject
from ..expression_graph import validate_structure_patterns
from ..expressions import inspect_equation, parse_expression
from ..hypotheses import (
    ensemble_record,
    load_prediction,
    prediction_equations,
)
from ..hypothesis_storage import (
    bundle_subject_id,
    pack_hypotheses,
    read_hypotheses,
    relation_subject_id,
    share_contexts,
    unpack_hypotheses,
    write_hypotheses,
)
from ..metrics import comparison_weights
from ..model import EQUATION_CHECK_POLICY, _bound_schema, _frozen_units
from ..problem import problem_config, problem_document, requirement_reference
from ..profile_evidence import profile_evidence
from ..question_results import declared_questions, prepare_quantities
from ..relation_origin import canonical_origin
from ..units import frozen_coordinate, quantity_conversion, unit_policy, unit_spec
from ..worker_process import stop_worker, worker_process
from .numerical import _numerical, default_derivative_step, public_points

EVALUATION_AXES = {
    "reggression": "structure",
    "effector": "behavior",
    "likelihood_profiler": "evidence",
    "interpretation": "interpretation",
    "measurement_design": "measurement_design",
    "quantities": "quantities",
    "replicate_uncertainty": "evidence",
}
METHODS = {name: f"{__package__}.backends.{axis}" for name, axis in EVALUATION_AXES.items()}
METHODS["measurement_design"] = "ml_platform_symbolic.measurement_design"
METHODS["quantities"] = "ml_platform_symbolic.question_results"
METHODS["replicate_uncertainty"] = f"{__package__}.backends.replicate_uncertainty"
OPTIONS = {
    "interpretation": {"ids", "max_wall_seconds", "paths", "reference", "rational_interval", "math",
                       "structure_patterns", "candidate_band", "surfaces", "distance", "sensitivity_fingerprint",
                       "disagreement", "sobol"},
    "reggression": {"ids", "max_wall_seconds", "patterns"},
    "effector": {"ids", "max_wall_seconds", "kind", "features", "bins", "centering", "grid_points"},
    "likelihood_profiler": {
        "ids",
        "max_wall_seconds",
        "questions",
        "maxiters",
        "max_evaluations", "tolerance",
    },
    "quantities": {"ids", "quantity_ids", "max_wall_seconds"},
    "measurement_design": {"ids", "requests", "max_evaluations", "max_wall_seconds", "tolerance"},
    "replicate_uncertainty": {"ids", "questions", "draws", "seed", "max_evaluations", "max_wall_seconds", "tolerance"},
}


def register_evaluator(name, *, axis, module, options):
    """Explicit installed evaluator hook; no artifact imports or plugin discovery."""
    if (not name.isidentifier() or name in METHODS or name in {"quantity", "interval", "measurement", "effects", "structure"}
            or not isinstance(axis, str) or not axis.isidentifier()):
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
        "source_constraints": {},
        "origin": {"engine": "manual", "knowledge": definition.get("knowledge", "user supplied hypothesis")},
        "native_check": {"kind": "manual declaration; no native engine execution", "passed": True},
    }


def _check_source_units(schema, equations, provenance):
    from ..coordinates import check_source_coordinates

    actual = _frozen_units(schema, {"equations": equations}, reading=True)["unit_coordinates"]["unit_definitions"]
    expected = _frozen_units(provenance, {}, reading=True)["unit_coordinates"]["unit_definitions"]
    if any(actual[label] != expected[label] for label in actual.keys() & expected.keys()):
        raise ValueError("Source unit meanings differ from the prepared study; explicit reinterpretation required")
    check_source_coordinates(schema, provenance)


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
            outputs = summary.get("native_outputs", [])
            retained_native_ids = set()
            portable = summary["status"] in {"ok", "partial"} and summary["portable_status"] == "candidates"
            if not portable and not outputs:
                records.append({
                    "id": f"{summary['engine']}/{summary['seed']}@native_result", "kind": "native_result",
                    "origin": {**summary, **native_origin}, "native_payload": deepcopy(summary),
                    "unavailable_reason": summary.get("reason", "No portable point equation"),
                })
            if portable:
                if digest(candidate_path) != summary["candidates_sha256"]:
                    raise ValueError("Discovery candidates checksum mismatch")
                bindings[str(candidate_path)] = digest(candidate_path)
                for line in candidate_path.read_text(encoding="utf-8").splitlines():
                    item = json.loads(line)
                    retained_native_ids.add(item["candidate_id"])
                    records.append({
                        "id": item["candidate_id"] + "@native", "candidate_id": item["candidate_id"],
                        "variant": "native", "kind": "explicit", "equation": item["equation"],
                        "origin": {"engine": item["engine"], "seed": item["seed"], **native_origin},
                        "native_check": item["native_check"],
                    })
            from ..formula import native_declaration

            schema = {key: deepcopy(native_context[key]) for key in (
                "variables", "target", "unit_coordinates", "public_units", "input_geometry", "execution_domain", "unit_definitions"
            ) if key in native_context}
            seen_outputs = set()
            for output in outputs:
                output_id = output["native_output_id"]
                if output_id in seen_outputs:
                    raise ValueError("Duplicate returned native output identity")
                seen_outputs.add(output_id)
                if output["admission"]["status"] == "accepted" and output["candidate_id"] in retained_native_ids:
                    continue  # Existing numeric subject is the one returned formula.
                identifier = output_id + "@native_output"
                admission = output["admission"]
                availability = deepcopy(output.get("numerical_availability") or {
                    "status": "unavailable", "stage": admission["stage"],
                    "reason": admission.get("reason", "No numerical execution subject is supplied for this native output")})
                check = admission.get("check") or admission.get("details", {}).get("check", {})
                record = {"id": identifier, "kind": "native_result", "native_output_id": output_id,
                          "origin": {"engine": summary["engine"], "seed": summary["seed"], **native_origin},
                          "native_check": {"passed": check.get("passed"), "kind": "original native check; separate execution availability",
                                           "native_output_id": output_id, "stage": admission["stage"]},
                          "native_admission": {key: deepcopy(admission[key]) for key in ("status", "stage", "reason") if key in admission},
                          "numerical_availability": availability, "unavailable_reason": availability["reason"]}
                try:
                    record["formal_declaration"] = native_declaration(output, schema, identifier=identifier,
                        source_constraints=native_config["constraints"], summary_sha256=bindings[str(path)])
                except (ValueError, TypeError, KeyError) as error:
                    record["formal_unavailable_reason"] = str(error)
                records.append(record)
            continue
        if set(source) in ({"ensemble"}, {"relation", "candidate_id"}):
            key = "ensemble" if "ensemble" in source else "relation"
            path = (base / source[key]).resolve()
            if path.stat().st_size > 20_000_000:
                raise ValueError("Native artifact exceeds import size limit")
            if key == "relation":
                from ..implicit import read_relation_evidence

                record, schema, _ = read_relation_evidence(path, source["candidate_id"])
                record = deepcopy(record)
                record.update(source_schema=schema, variables=schema["variables"], target=schema["target"])
                if record.get("native_check") is not None and not isinstance(record["native_check"], dict):
                    raise ValueError("Saved relation native_check must be a mapping or null")
                if not record.get("native_check"):
                    record["native_check"] = {
                        "passed": None, "kind": "declared relation; no independent native comparison",
                    }
            else:
                record = ensemble_record(read_json(path))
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
            source_origin = canonical_origin(record.get("origin"), record.get("native_metadata"))
            record.update(
                id=relation_subject_id(path, source["candidate_id"]) if key == "relation" else path.stem + "/" + digest(path)[:12],
                origin={
                    **source_origin,
                    "artifact": str(path),
                    "artifact_sha256": digest(path),
                    "engine": source_origin.get("engine", "imported_relation" if key == "relation" else "imported_native"),
                    "seed": source_origin.get("seed"),
                },
            )
            for equation in prediction_equations(record):
                inspect_equation(equation, provenance["variables"])
            records.append(record)
            continue
        if set(source) == {"bundle"}:
            from ..formula import coefficient_condition_metadata

            path = (base / source["bundle"]).resolve()
            model = load_prediction(path)
            imported = deepcopy(model.record)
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
            source_origin = imported.get("origin", {})
            records.append(
                {
                    **imported,
                    "id": bundle_subject_id(path),
                    "candidate_id": path.stem,
                    "variant": "bundle",
                    "variables": schema["variables"],
                    "input_geometry": schema.get("input_geometry"),
                    "target": schema["target"],
                    # Frozen discovery identity belongs to the record; metadata describes this handoff.
                    "origin": {
                        **source_origin,
                        "bundle": str(path),
                        "metadata": coefficient_condition_metadata(
                            imported, {**source_origin.get("metadata", {}), **model.metadata}
                        ),
                    },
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
        "comparison_risk",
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
    for name in ("data", "regions", "slices", "derivative_steps", "quantity_tolerances", "additional_constraints", "comparison_risk",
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
    gaussian_eiv = ((provenance["config"].get("observation_model") or {}).get("errors") or {}).get("kind") == "gaussian_eiv"
    for partition in ("train", "selection"):
        X, y, ids, *original = load_prepared(refs, provenance, partition, include_source=True,
                                            include_observation_valid=gaussian_eiv)
        arrays.update(
            {partition + "_X": X, partition + "_y": y, partition + "_ids": ids, partition + "_weights": np.ones(len(y))}
        )
        arrays[partition + "_source_X"] = original[0] if original[0] is not None else source_input_values(X, geometry)
        if gaussian_eiv:
            arrays[partition + "_input_observation_valid"] = original[1].copy()
    identities = observation_index(provenance)
    group_column = provenance["config"]["split"].get("group_column")
    if group_column:
        groups = dict(zip(identities["sample_id"], identities["group"], strict=True))
        for partition in ("train", "selection"):
            arrays[partition + "_groups"] = np.asarray([groups[key] for key in arrays[partition + "_ids"]], dtype=str)
    error_model = (provenance["config"].get("observation_model") or {}).get("errors", {})
    covariance = error_model.get("covariance", {})
    if error_model.get("kind") == "gaussian_eiv":
        for field, array_name in (("replicate_site_column", "train_replicate_site"),
                                  ("error_group_column", "train_error_group")):
            if field not in covariance:
                continue
            labels = frozen_labels(provenance, covariance[field])
            lookup = dict(zip(labels["sample_id"], labels["label"], strict=True))
            arrays[array_name] = np.asarray([lookup[key] for key in arrays["train_ids"]], dtype=str)
    strata_column = plan.get("strata_column")
    if strata_column:
        if strata_column == provenance["target"]["column"]:
            raise ValueError("A stratum label cannot read held-out target values as metadata")
        labels = frozen_labels(provenance, strata_column)
        arrays["strata_ids"], arrays["frozen_strata"] = labels["sample_id"], labels["label"]
        lookup = dict(zip(labels["sample_id"], labels["label"], strict=True))
        for partition in ("train", "selection"):
            arrays[partition + "_strata"] = np.asarray([lookup[key] for key in arrays[partition + "_ids"]], dtype=str)
    risk = {"loss": "squared_error", "aggregation": "rows", **plan.get("comparison_risk", {})}
    if (set(risk) - {"loss", "aggregation", "group_column"} or risk["loss"] != "squared_error"
            or risk["aggregation"] not in {"rows", "equal_groups"}):
        raise ValueError("comparison_risk supports squared_error and rows/equal_groups only")
    if risk["aggregation"] == "equal_groups":
        column = risk.get("group_column")
        if not isinstance(column, str) or not column or column == provenance["target"]["column"]:
            raise ValueError("Equal-group comparison_risk needs an explicit target-free group_column")
        labels = frozen_labels(provenance, column)
        arrays["risk_label_ids"], arrays["frozen_risk_labels"] = labels["sample_id"], labels["label"]
        lookup = dict(zip(labels["sample_id"], labels["label"], strict=True))
        for partition in ("train", "selection"):
            arrays[partition + "_risk_groups"] = np.asarray([lookup[key] for key in arrays[partition + "_ids"]], dtype=str)
    elif "group_column" in risk:
        raise ValueError("Row comparison_risk does not use group_column; no setting is silently ignored")
    for partition in ("train", "selection"):
        arrays[partition + "_weights"] = comparison_weights(risk, arrays.get(partition + "_risk_groups"),
                                                            len(arrays[partition + "_y"]))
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
    quantity_tolerances = _precision_requirements(plan.get("quantity_tolerances", {}), provenance)
    if not set(plan.get("required_analyses", [])) <= {"quantity", "interval", "measurement", "interpretation", "effects", "structure", *(set(METHODS) - {"quantities", "likelihood_profiler", "replicate_uncertainty", "measurement_design", "effector", "reggression"})}:
        raise ValueError("Unknown required evidence method")
    required_interval = None
    if "required_rational_interval" in plan:
        from .backends.interpretation import _rational_request

        required_interval = _rational_request({"rational_interval": plan["required_rational_interval"]}, provenance)
    slices = {}
    for name, definition in plan.get("slices", {}).items():
        if not isinstance(definition, Mapping) or set(definition) - {"feature", "at", "grid", "derivative_step"}:
            raise ValueError("Slice declares feature, all other inputs in at, grid and optional derivative_step")
        if "derivative_step" in definition:
            h = definition["derivative_step"]
            if type(h) not in (int, float) or not np.isfinite(h) or h <= 0 or h / 2 == 0:
                raise ValueError("Slice derivative_step must be a positive finite representable public-coordinate increment")
        if not name.isidentifier() or definition["feature"] not in columns:
            raise ValueError("Slice name must be an identifier and feature an original column")
        at = definition.get("at", {})
        if set(at) != columns - {definition["feature"]}:
            raise ValueError("Specify all other slice conditions explicitly; no hidden median recipe")
        inputs = [v["column"] for v in source_variables]
        points = [[x if c == definition["feature"] else at[c] for c in inputs] for x in definition["grid"]]
        if not points or not np.isfinite(points).all():
            raise ValueError("Slice needs finite points")
        X, point_evidence = public_points(points, provenance)
        slices[name] = {
            **definition, **point_evidence,
            "X": [row.tolist() if np.isfinite(row).all() else [None] * X.shape[1] for row in X],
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
            "condition_coordinates": {
                "coordinates": "canonical problem source inputs before input geometry; response in canonical target units",
                "input_units": {variable["column"]: variable.get("unit") for variable in input_variables(provenance)},
                "response_unit": provenance["target"].get("unit"),
            },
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
        "comparison_risk": risk,
        **({"prediction_comparison": prediction_comparison} if prediction_comparison is not None else {}),
        "response_validation": response_validation,
        "parameter_evidence_ids": plan.get("parameter_evidence_ids", []),
        "required_analyses": plan.get("required_analyses", []),
        **({"required_rational_interval": required_interval} if required_interval is not None else {}),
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
        records, source_bindings = _collect(plan["sources"], base, refs, provenance)
        from ..parameters import complete_coefficient_units

        for record in records:
            equations = prediction_equations(record)
            schema = _bound_schema(record, context, equations)
            variables, target = schema["variables"], schema["target"]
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
    subject_ids = {record["id"] for record in records}
    for criterion in context["quantity_tolerances"].values():
        if set(criterion["quantity"].get("definitions", {})) - subject_ids:
            raise ValueError("Precision quantity definitions refer to immutable record IDs in this Study")
    equations = [equation for record in records for equation in prediction_equations(record)]
    context = _frozen_units(context, {"equations": equations})
    context["equation_check_policy"] = EQUATION_CHECK_POLICY
    for record in records:
        record["applicable_schema"] = _bound_schema(record, context, prediction_equations(record))
        record.pop("execution_domain", None)
    views = plan.get("execution_views", {})
    if set(views) - {r["id"] for r in records}:
        raise ValueError("Execution views refer to explicit immutable relation IDs")
    records = [bind_view(record, views.get(record["id"], record.get("execution_view"))) for record in records]
    # Prior criteria retain the exact per-subject quantity meaning before any later request.
    from ..question_results import compile_quantity, get_quantity
    with unit_policy(context):
        for criterion in context["quantity_tolerances"].values():
            quantity_id = criterion["request"]["quantity"]
            declarations = {"quantities": {quantity_id: criterion["quantity"]}}
            quantity_bindings = {}
            for record in records:
                try:
                    selected = get_quantity(declarations, quantity_id, subject_id=record["id"])
                    definition = compile_quantity(record, context, selected)
                    quantity_bindings[record["id"]] = {"status": "compiled", **{key: definition[key] for key in
                        ("definition", "quantity_binding", "coordinate_role")}}
                except (ValueError, KeyError, TypeError, OverflowError) as error:
                    quantity_bindings[record["id"]] = {"status": "unavailable", "reason": str(error)}
            criterion["subject_bindings"] = quantity_bindings
    groups = plan.get("hypothesis_groups", {})
    if not set(groups) <= {r["id"] for r in records}:
        raise ValueError("Hypothesis annotations use explicit record IDs")
    for group in groups.values():
        if set(group) != {"label", "rationale"} or not all(isinstance(v, str) and v.strip() for v in group.values()):
            raise ValueError("Each scientific hypothesis annotation needs label and rationale; syntax is not meaning")
    context.update({
        "hypothesis_groups": groups,
        "final_exposure": final_exposure(refs, provenance, records, history=context["final_history"]),
        "source_bindings": source_bindings,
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
            "schema_version": 8,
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
    if manifest.get("schema_version") != 8 or set(manifest["files"]) != {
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


def _precision_requirements(requirements, schema):
    """Freeze complete prior quantity/inference criteria, without analysis declarations."""
    if not isinstance(requirements, dict):
        raise ValueError("quantity_tolerances maps inference IDs to complete precision criteria")
    result = deepcopy(requirements)
    for name, criterion in result.items():
        if (not isinstance(name, str) or not name.strip() or not isinstance(criterion, dict)
                or set(criterion) != {"quantity", "request", "max_width", "unit"}
                or not isinstance(criterion["request"], dict)
                or type(criterion["max_width"]) not in (int, float)
                or not np.isfinite(criterion["max_width"]) or criterion["max_width"] <= 0):
            raise ValueError("Each precision criterion freezes quantity, request, positive max_width and unit")
        quantity_id = criterion["request"].get("quantity")
        quantities = prepare_quantities({quantity_id: criterion["quantity"]}, schema)
        questions = declared_questions({name: criterion["request"]}, quantities)
        from ..units import convert_width
        quantity = quantities[quantity_id]
        criterion.update(quantity=quantity, request=questions[name],
                         max_width=float(convert_width(criterion["max_width"], criterion["unit"], quantity["unit"])),
                         unit=quantity["unit"])
    return result


def resolve_evaluation_request(context, records, request):
    """Resolve each additional declaration using the Study's frozen unit definitions."""
    with unit_policy(context):
        return _resolve_evaluation_request(context, records, request)


def _resolve_evaluation_request(context, records, request):
    """Resolve one purpose-specific request against an unchanged frozen Study."""
    if not isinstance(request, dict):
        raise ValueError("Evaluation request must be an object with an explicit kind")
    request = deepcopy(request)
    kind = request.get("kind")
    builtins = {"quantity": "quantities", "measurement": "measurement_design",
                "interpretation": "interpretation", "effects": "effector", "structure": "reggression"}
    if kind == "interval":
        selected_method = request.get("method")
        method = {"profile": "likelihood_profiler", "bootstrap": "replicate_uncertainty"}.get(selected_method) if isinstance(selected_method, str) else None
        if method is None:
            raise ValueError("An interval request chooses method profile or bootstrap")
    elif kind in builtins:
        method = builtins[kind]
    elif (isinstance(kind, str) and kind in METHODS
          and kind not in {"quantities", "measurement_design", "effector", "reggression",
                           "likelihood_profiler", "replicate_uncertainty"}):
        method = kind
    else:
        raise ValueError("Unknown evaluation purpose; use quantity, interval, measurement, interpretation, effects or structure")
    options = {key: deepcopy(value) for key, value in request.items() if key != "kind"}
    declarations = {"quantities": {}, "questions": {}, "measurement_requests": {}}
    if kind in {"quantity", "interval", "measurement"}:
        declarations["quantities"] = prepare_quantities(options.pop("quantities", {}), context)
        known = {record["id"] for record in records}
        for quantity in declarations["quantities"].values():
            if set(quantity.get("definitions", {})) - known:
                raise ValueError("Quantity subject definitions must reference frozen Study IDs")
    if kind == "quantity":
        if "quantity_ids" in options:
            raise ValueError("Declare exactly the requested quantities; quantity_ids is not a request field")
        if not declarations["quantities"]:
            raise ValueError("A quantity request needs explicit quantity definitions")
        options["quantity_ids"] = list(declarations["quantities"])
    elif kind == "interval":
        options.pop("method")
        questions = options.pop("questions", None)
        if not isinstance(questions, dict) or not questions:
            raise ValueError("An interval request needs full named questions and finite scan settings")
        scans, definitions = [], {}
        for name, value in questions.items():
            if not isinstance(value, dict):
                raise ValueError("Each interval question freezes inference conditions and scan settings")
            scans.append({"id": name, **{key: deepcopy(value[key]) for key in ("range", "scan_tolerance", "step") if key in value}})
            definitions[name] = {key: deepcopy(value) for key, value in value.items() if key not in {"range", "scan_tolerance", "step"}}
        declarations["questions"] = declared_questions(definitions, declarations["quantities"])
        options["questions"] = scans
    elif kind == "measurement":
        from ..measurement_design import validate_measurement_requests
        declarations["measurement_requests"] = validate_measurement_requests(options.pop("requests", {}))
        options["requests"] = list(declarations["measurement_requests"])
    elif kind == "effects":
        options["kind"] = options.pop("method", "ale")
    if set(options) - OPTIONS[method]:
        raise ValueError(f"Unknown {kind} request fields: {set(options) - OPTIONS[method]}")
    if "ids" in options:
        ids = options["ids"]
        if (not isinstance(ids, list) or not ids or any(not isinstance(item, str) for item in ids)
                or len(set(ids)) != len(ids) or not set(ids) <= {r["id"] for r in records}):
            raise ValueError("Request IDs must be unique nonempty IDs from the frozen hypothesis pool")
    if kind == "interpretation":
        schema = {key: context[key] for key in ("variables", "target", "unit_coordinates", "input_geometry", "public_units")
                  if key in context}
        if "surfaces" in options:
            from ..formula import _surface_inputs

            _surface_inputs(schema, options["surfaces"])
        if {"distance", "sensitivity_fingerprint", "disagreement"} & options.keys():
            from .backends.interpretation import _paths
            from .comparative import validate_comparative_options

            validate_comparative_options(options, schema, _paths(context, options, schema), options.get("surfaces", []))
        if "sobol" in options:
            from .sensitivity import validate_sobol_request

            if not options.get("ids"):
                raise ValueError("Study Sobol requires explicit frozen subject IDs")
            validate_sobol_request(options["sobol"], schema)
        if "structure_patterns" in options:
            validate_structure_patterns(options["structure_patterns"], {v["column"] for v in input_variables(context)})
        if "candidate_band" in options and (
                type(options["candidate_band"]) is not bool or options["candidate_band"] and (
                    len(options.get("ids", [])) < 2 or not isinstance(options.get("paths"), list) or not options["paths"])):
            raise ValueError("candidate_band requires true or false; true needs at least two explicit IDs and a nonempty paths list")
    if kind == "interpretation" and "math" in options:
        mathematics = options["math"]
        if not isinstance(mathematics, dict):
            raise ValueError("Mathematical analysis options must be an object")
        references = mathematics.get("compare", [])
        known = {record["id"]: record for record in records}
        if not isinstance(references, list):
            raise ValueError("Study mathematical comparisons list explicit subject references")
        for reference in references:
            if (not isinstance(reference, dict) or set(reference) - {"subject", "tolerance", "domain"}
                    or not isinstance(reference.get("subject"), str) or reference["subject"] not in known):
                raise ValueError("Study math.compare needs {subject, tolerance?, domain?}; register external equations as Study sources first")
            from ..formula import mathematical_declaration
            mathematical_declaration(known[reference["subject"]], context)
            if "domain" in reference:
                from ..formula import _validate_comparison_domain

                _validate_comparison_domain(reference["domain"], mathematical_declaration(
                    known[reference["subject"]], context)["schema"])
            if "tolerance" in reference:
                tolerance = reference["tolerance"]
                if (not isinstance(tolerance, dict) or set(tolerance) != {"absolute", "relative", "unit"}
                        or any(type(tolerance[key]) not in (int, float) or not np.isfinite(tolerance[key]) or tolerance[key] < 0
                               for key in ("absolute", "relative"))):
                    raise ValueError("Numerical agreement tolerance needs finite nonnegative absolute/relative values and a unit")
    local = {**context, **declarations}
    if kind == "interval":
        from ..question_results import resolve_questions
        resolve_questions(local, options)
    # Canonical declarations are the saved request; backend selections are not a second public input.
    frozen = deepcopy(request)
    if kind in {"quantity", "interval", "measurement"} and declarations["quantities"]:
        frozen["quantities"] = declarations["quantities"]
    if kind == "interval":
        frozen["questions"] = {name: {**declarations["questions"][name], **{key: value for key, value in scan.items() if key != "id"}}
                               for name, scan in zip(declarations["questions"], options["questions"], strict=True)}
    elif kind == "measurement":
        frozen["requests"] = declarations["measurement_requests"]
    elif kind == "effects":
        frozen["method"] = options["kind"]
    return method, options, declarations, frozen



def _evaluation_targets(records, options, declarations, method):
    ids = options.get("ids")
    if ids is None and method == "measurement_design":
        ids = {identifier for request in declarations["measurement_requests"].values() for identifier in request["ids"]}
    if ids is not None and method == "interpretation":
        ids = set(ids) | {reference["subject"] for reference in options.get("math", {}).get("compare", [])}
    return [record for record in records if ids is None or record["id"] in ids]


_OBSERVATION_CONTEXT_FIELDS = ("data_kind", "source_metadata", "prepared_sha256", "data_sha256", "split_sha256",
                               "data_roles", "partitions", "group_column", "strata_column", "observation_model",
                               "comparison_risk", "final_history", "final_exposure")


def _observation_context(context, arrays):
    """Freeze available observation meaning once; each answer owns its used roles."""
    saved = {name: deepcopy(context.get(name)) for name in _OBSERVATION_CONTEXT_FIELDS}
    saved["split_definition"] = {key: deepcopy(value) for key, value in context["config"]["split"].items()
                                 if key != "file"}
    saved["available_rows"] = {
        partition: {name: arrays[partition + "_" + field].tolist() if partition + "_" + field in arrays else None
                    for name, field in (("sample_ids", "ids"), ("groups", "groups"),
                                        ("replicate_site", "replicate_site"), ("error_group", "error_group"))}
        for partition in ("train", "selection")}
    saved["scope"] = ("Frozen observations available to the source Study; actual use is specified by each "
                      "request/answer. No observation values or Final targets are included.")
    _validate_observation_context(saved)
    return saved


def _validate_observation_context(saved):
    """Check portable context consistency without reopening data or inferring independence."""
    if (not isinstance(saved, dict) or set(saved) != {*_OBSERVATION_CONTEXT_FIELDS, "split_definition", "available_rows", "scope"}
            or not isinstance(saved.get("data_kind"), str) or not isinstance(saved.get("scope"), str)):
        raise ValueError("Saved evaluation lost its observation context")
    for name in ("prepared_sha256", "data_sha256", "split_sha256"):
        value = saved.get(name)
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("Observation context lost its frozen data/split identity")
    roles, partitions, rows = saved.get("data_roles"), saved.get("partitions"), saved.get("available_rows")
    if (not isinstance(roles, dict) or set(roles) != {"evidence_fit", "comparison", "behavior_reference"}
            or roles["evidence_fit"] != "train" or roles["comparison"] != "selection"
            or roles["behavior_reference"] not in {"train", "selection"}
            or not isinstance(partitions, dict) or not isinstance(rows, dict) or set(rows) != {"train", "selection"}
            or not isinstance(saved.get("split_definition"), dict)):
        raise ValueError("Observation context has inconsistent frozen roles or partitions")
    all_ids = set()
    for partition, entry in rows.items():
        if not isinstance(entry, dict) or set(entry) != {"sample_ids", "groups", "replicate_site", "error_group"}:
            raise ValueError("Observation context lost its aligned row identities")
        ids = entry["sample_ids"]
        if (not isinstance(ids, list) or any(not isinstance(value, str) or not value for value in ids)
                or len(set(ids)) != len(ids) or all_ids.intersection(ids)
                or not isinstance(partitions.get(partition), dict)
                or partitions[partition].get("n_rows") != len(ids)):
            raise ValueError("Observation context rows disagree with the frozen partition")
        all_ids.update(ids)
        for name in ("groups", "replicate_site", "error_group"):
            labels = entry[name]
            if labels is not None and (not isinstance(labels, list) or len(labels) != len(ids)
                                       or any(not isinstance(value, str) for value in labels)):
                raise ValueError("Observation context labels are not aligned with sample IDs")
        if saved.get("group_column") is not None and (entry["groups"] is None
                or partitions[partition].get("n_groups") != len(set(entry["groups"]))):
            raise ValueError("Observation context groups disagree with the frozen partition")
    exposure = saved.get("final_exposure")
    if (saved.get("final_history") not in {"unknown", "declared_unseen", "known_exposed"}
            or not isinstance(exposure, dict) or exposure.get("declared_history") != saved["final_history"]):
        raise ValueError("Observation context lost its declared exposure history")


def _pack_evaluation(result, targets):
    """Store original targets and known fitted states once, without conflating them."""
    result = deepcopy(result)
    records, indices = [], {}

    def reference(record):
        key = value_digest(record)
        if key not in indices:
            indices[key] = len(records)
            records.append(record)
        elif records[indices[key]] != record:
            raise ValueError("Conflicting evaluation record digest")
        return indices[key]

    result["request_subjects"] = {record["id"]: reference(record) for record in targets}
    if "subjects" in result:
        result["subjects"] = {name: reference(record) for name, record in result["subjects"].items()}
    for row in result.get("results", []):
        if "prediction_record" in row:
            row["prediction_record"] = reference(row["prediction_record"])
    result["hypotheses"] = pack_hypotheses(records)
    return result


def _unpack_evaluation(result):
    """Expand only the ordinary, known record positions for owner validation."""
    result = deepcopy(result)
    records = unpack_hypotheses(result.pop("hypotheses", None))
    used = set()

    def record(index):
        if type(index) is not int or not 0 <= index < len(records):
            raise ValueError("Invalid evaluation subject reference")
        used.add(index)
        return records[index]

    for field in ("request_subjects", "subjects"):
        if field not in result:
            continue
        if not isinstance(result[field], dict):
            raise ValueError("Evaluation subjects must be named frozen records")
        result[field] = {name: record(index) for name, index in result[field].items()}
        if any(name != item["id"] for name, item in result[field].items()):
            raise ValueError("Evaluation subject ID differs from its frozen record")
    for row in result.get("results", []):
        if "prediction_record" in row:
            row["prediction_record"] = record(row["prediction_record"])
    if used != set(range(len(records))):
        raise ValueError("Unreferenced evaluation subject")
    return result, records


def _validate_evaluation_subject(record):
    """Inspect data-only subjects without creating a predictor or running a backend."""
    from ..constraints import dimensions
    from ..coordinates import prediction_schema
    from ..data import validate_model_coordinates
    from ..equation_templates import validate_template_binding
    from ..parameters import validate_coefficient_values

    verify_subject(record)
    schema = prediction_schema(record)
    if schema.get("equation_check_policy") != EQUATION_CHECK_POLICY:
        raise ValueError("Evaluation subject has no current frozen equation check policy")
    validate_model_coordinates(schema)
    equations = []
    if record["kind"] == "explicit":
        equations.append((record["equation"], schema["variables"], schema["target"]))
    elif record["kind"] == "ensemble":
        from ..hypotheses import _validate_ensemble_weights

        _validate_ensemble_weights(record["members"])
        equations.extend((member["equation"], schema["variables"], schema["target"]) for member in record["members"])
    elif record["kind"] == "implicit":
        equations.append((record["residual"], [*schema["variables"], {"id": "target", **schema["target"]}], {}))
        if record.get("predictor") is not None:
            equations.append((record["predictor"], schema["variables"], schema["target"]))
    _frozen_units(schema, {"equations": [equation for equation, _, _ in equations]}, reading=True)
    with unit_policy(schema):
        for equation, variables, target in equations:
            inspect_equation(equation, variables)
            validate_coefficient_values(equation)
            validate_template_binding(equation, variables)
            if dimensions(equation, variables, target)[0] == "fail":
                raise ValueError("Evaluation subject has a known unit-coordinate mismatch")



def _validate_inference_conditions(result, job):
    """Match saved I/Q meanings to the frozen job, never rerun an inference."""
    from ..coordinates import prediction_schema
    from ..question_results import (
        declared_quantities,
        get_quantity,
        inference_request,
        profile_questions,
        quantity_binding,
        quantity_signature,
    )
    from ..units import EVIDENCE_COORDINATE_POLICY

    if result.get("result_kind") not in {"evidence.profile/v1", "evidence.bootstrap/v1"}:
        return
    if result.get("coordinate_policy") != EVIDENCE_COORDINATE_POLICY:
        raise ValueError("Unsupported saved inference coordinates")
    declarations = job["declarations"]
    declared_questions(declarations["questions"], declared_quantities(declarations["quantities"]))
    if not isinstance(job.get("quantity_context"), dict) or set(job["quantity_context"]) != {"variables", "target"}:
        raise ValueError("Saved inference lost its quantity binding context")
    for item in result.get("results", []):
        if item["id"] not in result["request_subjects"]:
            raise ValueError("Inference answer has no frozen request subject")
        record = result["request_subjects"][item["id"]]
        profiles = [profile for profile in [*item.get("native", {}).get("profiles", []),
                    *item.get("native", {}).get("quantities", [])] if profile.get("request")]
        for answer in [*item.get("questions", []), *profiles]:
            qid = answer.get("question_id")
            if qid not in declarations["questions"]:
                raise ValueError("Inference answer refers to an undeclared question")
            expected = inference_request(declarations, qid)
            quantity = get_quantity(declarations, expected["quantity"], subject_id=item["id"])
            if "derivative_at" in quantity["definition"] and answer.get("coordinate_role") != "difference":
                raise ValueError("Derivative inference quantity coordinate role must remain difference")
            if (answer.get("request") != expected or answer.get("confidence_level") != expected["confidence_level"]
                    or answer.get("unit") != quantity["unit"] or answer.get("definition") != quantity["definition"]
                    or answer.get("quantity", answer.get("quantity_id")) != expected["quantity"]
                    or (quantity.get("coordinate_role") is not None
                        and answer.get("coordinate_role") != quantity["coordinate_role"])):
                raise ValueError("Saved inference question/request/confidence differs from its frozen definition")
            if result.get("result_kind") == "evidence.profile/v1":
                scan = next(value for value in job["options"]["questions"] if value["id"] == qid)
                expected_sampling = {"kind": "scan" if "step" in scan else "endpoints",
                                     "range": scan["range"], "step": scan.get("step")}
                if answer.get("curve_sampling") != expected_sampling:
                    raise ValueError("Saved profile sampling differs from its frozen scan request")
            compiled = answer.get("compiled_definition")
            if compiled is not None:
                if (compiled.get("request") != expected or compiled.get("definition") != quantity["definition"]
                        or compiled.get("unit") != quantity["unit"]
                        or compiled.get("definition_sha256") != quantity_signature(quantity)):
                    raise ValueError("Saved compiled inference quantity differs from the frozen request")
                schema = prediction_schema(record)
                with unit_policy(schema):
                    binding = quantity_binding(record, job["quantity_context"],
                        {**quantity, **quantity["definition"], "ast": compiled.get("ast")})
                if (answer.get("quantity_binding") != binding or compiled.get("quantity_binding") != binding
                        or answer.get("coordinate_role") != compiled.get("coordinate_role")):
                    raise ValueError("Saved inference quantity binding/role differs from its frozen subject")
            elif profiles or result.get("result_kind") == "evidence.bootstrap/v1":
                # Common question rows are checked against their enriched native
                # profile below; successful profile/replicate definitions own the AST.
                if answer in profiles or result.get("result_kind") == "evidence.bootstrap/v1":
                    raise ValueError("Saved inference is missing its compiled quantity binding")
        if result.get("result_kind") == "evidence.profile/v1":
            if item.get("questions", []) != profile_questions(item, coordinate_policy=EVIDENCE_COORDINATE_POLICY):
                raise ValueError("Saved inference answers differ from their native profile evidence")
        elif item.get("outcome") != "ok" and any(q.get("status") == "established" for q in item.get("questions", [])):
            raise ValueError("Incomplete bootstrap cannot claim an established inference interval")



def _validate_math_references(result, directory):
    """Bind saved formula answers to the requested original equation states."""
    from ..formula import mathematical_declaration, read_formula_analysis, read_formula_request

    request = result.get("request", {})
    if request.get("kind") != "interpretation" or "math" not in request:
        return
    mathematics, records = request["math"], result["request_subjects"]
    references = mathematics.get("compare", [])
    for item in result["results"]:
        if "math" not in item:
            continue
        if item["id"] not in records:
            raise ValueError("Saved mathematical answer has no frozen subject")
        if "math_artifacts" not in item:
            try:
                mathematical_declaration(records[item["id"]])
            except ValueError as error:
                if item["math"] != {"outcome": "unavailable", "reason": str(error)}:
                    raise ValueError("Unavailable mathematical answer differs from its frozen subject") from error
                continue
            raise ValueError("Mathematical answer lost its saved formula artifacts")
        root = (directory / item["math_artifacts"]).resolve()
        if not root.is_relative_to(directory.resolve()):
            raise ValueError("Saved mathematical artifacts leave their evaluation")
        declaration, answer = read_formula_analysis(root)
        child_request = read_formula_request(root)
        if (answer != item["math"] or answer.get("id") != item["id"]
                or {k: v for k, v in child_request.items() if k != "compare"} != {k: v for k, v in mathematics.items() if k != "compare"}
                or len(answer.get("equivalence", [])) != len(references)
                or len(child_request.get("compare", [])) != len(references)):
            raise ValueError("Saved mathematical answer differs from its frozen request")
        left = records[item["id"]]
        math_context = {"constraint_application": result["constraint_application"]}
        left_declaration = mathematical_declaration(left, math_context)
        if declaration != left_declaration:
            raise ValueError("Mathematical answer declaration differs from its frozen left state")
        for entry, reference, child in zip(answer["equivalence"], references, child_request["compare"], strict=True):
            if reference["subject"] not in records:
                raise ValueError("Mathematical reference lost its frozen right subject")
            right = records[reference["subject"]]
            right_declaration = mathematical_declaration(right, math_context)
            if entry.get("outcome") == "ok" and entry.get("coefficient_scope") != "fixed":
                raise ValueError("Bound Study mathematical comparison must retain its fixed coefficient scope")
            for binding, record, formula in ((entry.get("left_binding"), left, left_declaration),
                                             (entry.get("right_binding"), right, right_declaration)):
                if (not isinstance(binding, dict) or binding.get("subject") != record.get("subject")
                        or binding.get("equation_sha256") != value_digest(formula["equation"])
                        or binding.get("schema_sha256") != value_digest(formula["schema"])):
                    raise ValueError("Mathematical comparison binding differs from its frozen left/right subject state")
            if (entry.get("right") != right["id"] or not isinstance(child, dict) or not isinstance(child.get("source"), dict)
                    or child.get("tolerance") != reference.get("tolerance")
                    or child.get("domain") != reference.get("domain")
                    or child["source"] != right_declaration
                    or entry["left_binding"].get("declaration_sha256") != value_digest(declaration)
                    or entry["right_binding"].get("declaration_sha256") != value_digest(child["source"])):
                raise ValueError("Mathematical comparison declaration/request binding changed")



def _validate_fit_subjects(result, directory):
    """A reusable baseline is exactly the named fit, never a draw or a relabelled source."""
    from ..estimation import fit_prediction_record

    if result.get("result_kind") not in {"evidence.profile/v1", "evidence.bootstrap/v1"}:
        return
    for item in result["results"]:
        if result["result_kind"] == "evidence.profile/v1" and item.get("native", {}).get("eiv") is not None:
            if "prediction_record" not in item:
                raise ValueError("EIV profile lost its named baseline subject")
            reference = item.get("native_artifact")
            if not isinstance(reference, str):
                raise ValueError("EIV profile lost its explicit native artifact reference")
            native_path = directory / reference.replace("\\", "/").rsplit("/", 1)[-1]
            if (not native_path.is_file() or digest(native_path) != item.get("native_sha256")
                    or read_json(native_path) != item.get("native")):
                raise ValueError("EIV profile endpoint evidence differs from its saved native artifact")
        if "prediction_record" not in item:
            continue
        reference = item.get("fit_artifact")
        if not isinstance(reference, str):
            raise ValueError("Fitted analysis subject lost its named fit artifact")
        path = directory / reference.replace("\\", "/").rsplit("/", 1)[-1]
        if not path.is_file() or digest(path) != item.get("fit_sha256"):
            raise ValueError("Fitted analysis subject artifact changed or is unavailable")
        fit = read_json(path)
        if (fit.get("observation_context") != result["observation_context"]
                or any(fit.get(key) != result["observation_context"][key]
                       for key in ("data_sha256", "split_sha256", "prepared_sha256"))):
            raise ValueError("Fitted analysis observations differ from the frozen observation context")
        parent = result["request_subjects"][item["id"]]
        expected = fit_prediction_record(parent, path, artifact_reference=reference)
        if (item.get("parent_id") != parent["id"] or value_digest(expected) != value_digest(item["prediction_record"])
                or expected["origin"].get("metadata", {}).get("constraint_application") != result.get("constraint_application")):
            raise ValueError("Fitted analysis subject differs from its validated baseline/parent conditions")
        if result["result_kind"] != "evidence.profile/v1":
            continue
        if fit.get("variant") == "eiv_likelihood_fit":
            if item.get("native", {}).get("eiv") != fit.get("eiv"):
                raise ValueError("EIV profile measurements differ from their saved fit")
            native = item["native"]
            names = native.get("parameter_names", [])
            if (names != fit["eiv"].get("parameter_names")
                    or native.get("optimum") != [fit["equation"]["parameters"][name]["value"] for name in names]):
                raise ValueError("EIV profile optimum coefficients differ from their saved fit")
            continue
        if item.get("native", {}).get("eiv") is not None:
            raise ValueError("Ordinary profile cannot replace its same-fit observations with EIV evidence")
        _validate_fit_diagnostics(item, fit, result["observation_context"])


def _validate_fit_diagnostics(item, fit, observations):
    """Bind descriptive Train rows to their existing fit; execute no predictor."""
    from ..coordinates import prediction_schema

    evidence = item.get("fit_diagnostics")
    record = item["prediction_record"]
    schema = prediction_schema(record)
    train = observations["available_rows"]["train"]
    count = len(train["sample_ids"])
    if (not isinstance(evidence, dict) or evidence.get("status") not in {"computed", "unavailable"}
            or evidence.get("fit_subject_id") != record["id"] or evidence.get("fit_subject") != record["subject"]
            or evidence.get("inference_binding_sha256") != item.get("inference_validation", {}).get("binding_sha256")
            or evidence.get("data_role") != "train" or evidence.get("fit_role") != "train"
            or evidence.get("n_rows") != count or evidence.get("sample_ids") != train["sample_ids"]
            or evidence.get("groups") != train["groups"]
            or any(evidence.get(key) != observations[key] for key in ("data_sha256", "split_sha256"))
            or evidence.get("observation_model") != fit.get("likelihood")
            or evidence.get("nll") != item.get("native", {}).get("objective_min")
            or evidence.get("input_columns") != [variable["column"] for variable in schema["variables"]]
            or evidence.get("input_units") != {variable["column"]: variable.get("unit") for variable in schema["variables"]}
            or evidence.get("target_unit") != schema["target"].get("unit")
            or evidence.get("target_coordinate_role") != schema["target"].get("coordinate_role")
            or evidence.get("residual_coordinate_role") != "difference"):
        raise ValueError("Same-fit observation evidence differs from its Train/fit/quantity conditions")
    arrays = ("X", "observed_y", "prediction", "residual", "valid", "invalid_reason")
    if any(not isinstance(evidence.get(key), list) or len(evidence[key]) != count for key in arrays):
        raise ValueError("Same-fit observation evidence lost rows or validity reasons")

    def finite(value):
        return type(value) in (int, float) and bool(np.isfinite(value))

    if (not finite(evidence.get("nll")) or any(
            not isinstance(row, list) or len(row) != len(schema["variables"])
            or any(value is not None and not finite(value) for value in row) for row in evidence["X"])):
        raise ValueError("Same-fit observation evidence has invalid numeric coordinates")
    for inputs, observed, prediction, residual, valid, reason in zip(*(evidence[key] for key in arrays), strict=True):
        if (type(valid) is not bool or any(value is not None and not finite(value) for value in (observed, prediction, residual))
                or valid and (not all(finite(value) for value in inputs) or not all(finite(value) for value in (observed, prediction, residual))
                              or residual != observed - prediction or reason is not None)
                or not valid and (residual is not None or not isinstance(reason, str) or not reason)):
            raise ValueError("Same-fit residual rows disagree with their values or validity")
    if (evidence["status"] == "computed") != all(evidence["valid"]) or (
            evidence["status"] == "unavailable" and not evidence.get("reason")):
        raise ValueError("Same-fit observation evidence completion differs from its row masks")
    metrics = evidence.get("observed_prediction_metrics")
    if metrics is None:
        if evidence["status"] == "computed":
            raise ValueError("Same-fit observation evidence lost its descriptive metrics")
    elif (not isinstance(metrics, dict) or set(metrics) != {"rmse", "mae", "r2", "reason"}
            or any(value is not None and not finite(value) for key, value in metrics.items() if key != "reason")
            or any(metrics[key] is not None and metrics[key] < 0 for key in ("rmse", "mae"))
            or not all(evidence["valid"]) and any(metrics[key] is not None for key in ("rmse", "mae", "r2"))):
        raise ValueError("Same-fit descriptive metrics disagree with numeric validity")


def read_evaluation_result(path):
    """Verify saved answers and subjects without opening the source Study or native runtime."""
    source = Path(path)
    source = source / "result.json" if source.is_dir() else source
    if source.name != "result.json":
        raise ValueError("Choose an evaluation directory or its result.json")
    verify_inventory(source.parent, "equation_evaluation", required=("result.json", "job.json"))
    saved, job = read_json(source), read_json(source.parent / "job.json")
    request = saved.get("request")
    if (saved.get("schema_version") != 3 or job.get("schema_version") != 3 or not isinstance(request, dict)
            or value_digest(request) != saved.get("request_sha256") or request != job.get("request")
            or saved["request_sha256"] != job.get("request_sha256")
            or saved.get("job_sha256") != digest(source.parent / "job.json")
            or any(saved.get(key) != job.get(key) for key in ("study_sha256", "method", "options", "axis", "constraint_application", "observation_context"))):
        raise ValueError("Evaluation result differs from its frozen job/request")
    _validate_observation_context(job.get("observation_context"))
    declarations = job.get("declarations")
    if not isinstance(declarations, dict) or set(declarations) != {"quantities", "questions", "measurement_requests"}:
        raise ValueError("Saved evaluation lost its resolved request declarations")
    kind = request.get("kind")
    if kind in {"quantity", "interval", "measurement"}:
        if request.get("quantities", {}) != declarations["quantities"]:
            raise ValueError("Saved quantity declarations differ from the public request")
    if kind == "interval":
        questions = request.get("questions", {})
        if (not isinstance(questions, dict) or not questions or any(not isinstance(q, dict) for q in questions.values())
                or {name: {key: value for key, value in question.items() if key not in {"range", "scan_tolerance", "step"}}
                    for name, question in questions.items()} != declarations["questions"]):
            raise ValueError("Saved inference declarations differ from the public request")
    if kind == "measurement" and request.get("requests") != declarations["measurement_requests"]:
        raise ValueError("Saved measurement declarations differ from the public request")
    if not isinstance(saved.get("results"), list) or any(not isinstance(row, dict) for row in saved["results"]):
        raise ValueError("Saved evaluation answers must be a list of result rows")
    result, records = _unpack_evaluation(saved)
    targets = result.get("request_subjects")
    if (not isinstance(targets, dict) or not isinstance(job.get("subject_sha256s"), dict)
            or {name: value_digest(record) for name, record in targets.items()} != job["subject_sha256s"]):
        raise ValueError("Evaluation targets differ from the frozen request subjects")
    for record in records:
        _validate_evaluation_subject(record)
    _validate_inference_conditions(result, job)
    _validate_math_references(result, source.parent)
    _validate_fit_subjects(result, source.parent)
    kind = result.get("result_kind")
    if kind == "quantity.values/v1":
        from ..question_results import _validate_quantity_result

        _validate_quantity_result(result)
    elif kind == "measurement.design/v1":
        from ..measurement_design import _validate_measurement_result

        _validate_measurement_result(result)
    elif kind == "evidence.bootstrap/v1":
        from .backends.replicate_uncertainty import _validate_replicate_result

        _validate_replicate_result(result)
    elif kind == "interpretation.readout/v3":
        from ..expression_graph import validate_structure_pattern_evidence
        from .comparative import validate_comparative_evidence
        from .numerical import validate_analytic_samples

        validate_structure_pattern_evidence(result, job["request"].get("structure_patterns", []))
        validate_comparative_evidence(result, request)
        for subject in result["results"]:
            validate_analytic_samples(subject, request)
    return result


def evaluate_equations(study_dir, request, *, run_dir):
    """Explicit optional analysis; imports no search libraries and never chooses/refits source candidates."""
    context, records, _, arrays = load_study(study_dir)
    method, options, declarations, request = resolve_evaluation_request(context, records, request)
    context = {**context, **declarations}
    targets = _evaluation_targets(records, options, declarations, method)
    observations = _observation_context(context, arrays)
    seconds = options.get("max_wall_seconds", 120)
    if type(seconds) not in (int, float) or not np.isfinite(seconds) or not 0 < seconds <= 3600:
        raise ValueError("Evaluation wall budget must be finite and in (0,3600]")
    directory = new_directory(run_dir)
    if method == "replicate_uncertainty":
        from .backends.replicate_uncertainty import scheduled_result

        # Keep the full intended experiment even if the worker never starts.
        write_json(directory / "progress.json", scheduled_result(records, options))
    elif method == "measurement_design":
        from ..measurement_design import scheduled_result

        write_json(directory / "progress.json", scheduled_result(context, records, options))
    elif method == "quantities":
        from ..question_results import scheduled_result

        write_json(directory / "progress.json", scheduled_result(context, records, options))
    from ..domains import runtime_extensions

    job = write_json(
        directory / "job.json",
        {
            "schema_version": 3,
            "runtime_extensions": runtime_extensions(),
            "request_sha256": value_digest(request),
            "subject_sha256s": {record["id"]: value_digest(record) for record in targets},
            "quantity_context": {"variables": context["variables"], "target": context["target"]},
            "constraint_application": deepcopy(context["constraint_application"]),
            "observation_context": observations,
            "study": str(Path(study_dir).resolve()),
            "study_sha256": digest(Path(study_dir) / "study.json"),
            "request": request,
            "declarations": declarations,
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
                partial = read_json(directory / "progress.json") if (directory / "progress.json").is_file() else {}
                for item in partial.get("results", []):
                    item.update(outcome="unavailable", reason="worker timeout; incomplete planned work")
                    if item.get("status") == "running":
                        item["status"] = "interrupted"
                    for draw in item.get("draws", []):
                        if draw.get("status") == "running":
                            draw.update(status="interrupted", reason="worker timeout")
                    # A partial schedule is evidence of work, never a completed interval.
                    if "questions" in item:
                        item["questions"] = []
                write_json(directory / "result.json", {**partial, "outcome": "failed", "reason": "worker timeout",
                                                       "results": partial.get("results", [])})
    result = (
        read_json(directory / "result.json")
        if (directory / "result.json").is_file()
        else {"outcome": "failed", "reason": f"Worker exit {process.returncode}; see worker.log", "results": []}
    )
    if "result_kind" not in result and (directory / "progress.json").is_file():
        partial = read_json(directory / "progress.json")
        failure = result.get("reason", "Worker ended before completing its planned analysis")
        for item in partial.get("results", []):
            item.update(outcome="unavailable", reason=failure)
            if "questions" in item:
                item["questions"] = []
            if item.get("status") == "running":
                item["status"] = "interrupted"
            for draw in item.get("draws", []):
                if draw.get("status") == "running":
                    draw.update(status="interrupted", reason=failure)
        result = {**partial, "outcome": result.get("outcome", "failed"), "reason": failure}
    result.update(
        {
            "schema_version": 3,
            "method": method,
            "request": request,
            "request_sha256": value_digest(request),
            "job_sha256": digest(job),
            "axis": EVALUATION_AXES[method],
            "constraint_application": deepcopy(context["constraint_application"]),
            "observation_context": observations,
            "study_sha256": digest(Path(study_dir) / "study.json"),
            "options": options,
            "runtime_image": os.getenv("SYMBOLIC_CONTAINER_IMAGE_ID"),
            "worker_exit_code": process.returncode,
            "wall_seconds": time.monotonic() - started,
        }
    )
    write_json(directory / "result.json", _pack_evaluation(result, targets))
    write_json(directory / "manifest.json", {"schema_version": 1, "kind": "equation_evaluation",
        "files": {path.relative_to(directory).as_posix(): digest(path)
                  for path in sorted(directory.rglob("*")) if path.is_file()
                  and path.relative_to(directory).as_posix() != "manifest.json"}})
    return directory
