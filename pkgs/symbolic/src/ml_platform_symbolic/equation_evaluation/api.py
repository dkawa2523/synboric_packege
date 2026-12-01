"""Frozen equation/context inputs and common numerical evidence, without selection."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
import time
from collections.abc import Mapping
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..config import _validate_constraints, load_config, resolve_config
from ..coordinates import execution_constraints, request_coordinates
from ..data import (
    DECLARED_FINAL_EXPOSURE,
    declare_final_exposure,
    digest,
    frozen_labels,
    inherited_observation_use,
    input_variables,
    known_final_exposure,
    load_prepared,
    load_prepared_run,
    new_directory,
    observation_access,
    observation_cohort,
    observation_columns,
    observation_index,
    observation_text,
    prepare,
    prepared_cohorts,
    public_unit,
    read_json,
    relative_reference,
    replicate_site_column,
    study_label_columns,
    value_digest,
    verify_inventory,
    write_json,
    write_study_request,
)
from ..domains import extension_members, register_extension_member, validate_bounds
from ..ensemble import read_ensemble_evidence
from ..execution_views import bind_view, execution_group, verify_subject
from ..expression_graph import validate_structure_patterns
from ..expressions import inspect_equation, parse_expression
from ..hypotheses import load_prediction, prediction_equations
from ..hypothesis_storage import (
    bundle_subject_id,
    discovery_subject_id,
    pack_hypotheses,
    relation_subject_id,
    share_contexts,
    unpack_hypotheses,
)
from ..metrics import comparison_weights, resolve_metric, resolve_comparison_risk, resolve_scoring
from ..model import EQUATION_CHECK_POLICY, _bound_schema, _frozen_units
from ..problem import bind_problem, constraint_limits, problem_requirements, requirement_reference
from ..profile_evidence import native_admission, portable_search_evidence, profile_evidence, read_discovery_publication
from ..question_results import declared_questions, prepare_quantities
from ..units import declared_unit_labels, unit_policy, unit_spec
from ..worker_process import stop_worker, worker_process
from .numerical import _numerical, default_derivative_step, default_source_derivative_step, public_points, slice_readings, source_public
from .study_storage import open_study_archive, write_study_evidence

EVALUATION_SCHEMA = 8

EVALUATION_AXES = {
    "reggression": "structure",
    "effector": "behavior",
    "likelihood_profiler": "evidence",
    "interpretation": "interpretation",
    "measurement_design": "measurement_design",
    "quantities": "quantities",
    "replicate_uncertainty": "evidence",
    "paired_uncertainty": "evidence",
    "group_fit": "evidence",
}
METHODS = {name: f"{__package__}.backends.{axis}" for name, axis in EVALUATION_AXES.items()}
METHODS["measurement_design"] = "ml_platform_symbolic.measurement_design"
METHODS["quantities"] = "ml_platform_symbolic.question_results"
METHODS["replicate_uncertainty"] = f"{__package__}.backends.replicate_uncertainty"
METHODS["paired_uncertainty"] = f"{__package__}.backends.paired_uncertainty"
METHODS["group_fit"] = f"{__package__}.backends.group_fit"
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
    "paired_uncertainty": {"pair", "sampling_unit", "assumptions", "draws", "seed", "confidence_level", "max_evaluations", "max_wall_seconds"},
    "group_fit": {"id", "shared_parameters", "group_parameters", "max_evaluations", "max_wall_seconds"},
}


def register_evaluator(name, *, axis, module, options):
    """Explicit installed evaluator hook; no artifact imports or plugin discovery."""
    if (not isinstance(name, str) or not name.isidentifier() or name in METHODS
            or name in {"quantity", "quantity_difference", "interval", "measurement", "effects", "structure"}
            or not isinstance(axis, str) or not axis.isidentifier()):
        raise ValueError("New evaluator needs a unique name and a declared analysis axis")
    if not isinstance(module, str) or not module or not all(part.isidentifier() for part in module.split(".")):
        raise ValueError("Evaluator module must be an explicitly installed Python module name")
    fields = set(options) | {"ids", "max_wall_seconds"}
    if any(not isinstance(field, str) or not field.isidentifier() for field in fields):
        raise ValueError("Evaluator options must be named fields")
    register_extension_member("evaluator", name, (module, axis, fields),
                              duplicate="New evaluator needs a unique name and a declared analysis axis")


def evaluation_method(name):
    """Resolve an installed evaluator and the initializer that owns it."""
    if name in METHODS:
        return METHODS[name], EVALUATION_AXES[name], OPTIONS[name], None
    entry = extension_members("evaluator").get(name)
    if entry is None:
        raise ValueError("Evaluation method is not registered in this worker; initialize its runtime extension")
    (module, axis, options), owner = entry
    return module, axis, options, owner


def _manual(definition, variables):
    equation = deepcopy(definition.get("equation"))
    if equation is None:
        parameters = deepcopy(definition.get("parameters", {}))
        names = {v["column"] for v in variables}
        if names & parameters.keys():
            raise ValueError("Manual parameter names conflict with original feature columns")
        public = [{**v, "id": v["column"]} for v in variables]
        equation = parse_expression(definition["expression"], public, trainable=False, parameters=parameters, declared=True)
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
        "native_check": {},
    }


def _check_source_units(schema, equations, provenance):
    from ..coordinates import check_source_coordinates

    actual = _frozen_units(schema, {"equations": equations}, reading=True)["unit_coordinates"]["unit_definitions"]
    expected = _frozen_units(provenance, {}, reading=True)["unit_coordinates"]["unit_definitions"]
    if any(actual[label] != expected[label] for label in actual.keys() & expected.keys()):
        raise ValueError("Source unit meanings differ from the prepared study; explicit reinterpretation required")
    check_source_coordinates(schema, provenance)


def _collect(sources, base, refs, provenance, *, frozen_source=None, discovery_hashes=None):
    records, bindings = [], {}
    common_requirements = requirement_reference(provenance)
    common_config = provenance["config"]
    common_request = problem_requirements(provenance)
    common_responses = common_request["required_responses"]
    for source in sources:
        if set(source) == {"manual"}:
            record = _manual(source["manual"], provenance["variables"])
            if common_responses["mode"] == "search" and common_responses["enforcement"] == "hard":
                from ..coordinates import resolve_prediction_schema

                record["origin"]["metadata"] = {"declared_response_premise": {
                    **deepcopy(common_responses), "coordinates": "working", "requirements_ref": common_requirements,
                    "declaration": {**deepcopy(common_request["declaration"]["required_responses"]), "coordinates": "public"},
                    "schema": resolve_prediction_schema(record, provenance),
                }}
            records.append(record)
            continue
        if set(source) in ({"discovery"}, {"discovery", "prepared_run"}):
            path = (base / source["discovery"]).resolve()
            source_run = (base / source["prepared_run"]).resolve() if "prepared_run" in source else Path(refs["run"])
            source_digest = digest(source_run)
            publication = read_discovery_publication(
                path, expected={"prepared_sha256": source_digest},
                expected_summary_sha256=discovery_hashes[str(path)] if discovery_hashes is not None else None,
                load_candidates=True,
            )
            summary = publication["summary"]
            attempt_id = publication["summary_sha256"]
            bindings.update(publication["bindings"])
            bindings[str(source_run)] = source_digest
            native_context = provenance if source_run == Path(refs["run"]) else load_prepared_run(source_run)[1]
            job = publication["job"]
            if any(job.get(key) != native_context.get(key) for key in ("variables", "target", "input_geometry", "unit_coordinates")):
                raise ValueError("Discovery job coordinates differ from its frozen preparation")
            if any(
                native_context.get(key) != provenance.get(key)
                for key in ("data_sha256", "split_sha256", "variables", "target", "input_geometry")
            ):
                raise ValueError("Discovery data/split/units/domain/fixed information differs from this study")
            native_config = native_context["config"]
            native_request = problem_requirements(native_context)
            if native_request["fixed_constants"] != common_request["fixed_constants"]:
                raise ValueError("Discovery fixed information differs from this study")
            if native_context["unit_coordinates"] != provenance["unit_coordinates"]:
                raise ValueError("Discovery public unit coordinates differ from this study")
            if native_context["partition_hashes"]["train"] != provenance["partition_hashes"]["train"]:
                raise ValueError("Discovery Train partition differs from this study")
            native_requirements = requirement_reference(native_context)
            response_mode = native_request["required_responses"]["mode"]
            known_final = known_final_exposure(native_context)
            native_origin = {
                "engine": summary["engine"], "seed": summary["seed"],
                "summary": summary, "profile_evidence": profile_evidence(publication), "prepared_run": str(source_run),
                "attempt_id": attempt_id,
                "observation_use": prepared_cohorts(native_context, ("train",), include_declared_final=known_final),
                "search_requirements_ref": native_requirements, "search_response_mode": response_mode,
                "search_evidence": portable_search_evidence(job, summary),
                "search_conditions_match": (native_requirements == common_requirements
                                            and native_config.get("fit_risk") == common_config.get("fit_risk")),
            }
            outputs = summary.get("native_outputs", [])
            candidates = publication["candidates"]
            retained_native_ids = {item.candidate_id for item in candidates}
            if not candidates and not outputs:
                records.append({
                    "id": discovery_subject_id(summary, attempt_id, "native_result"),
                    "kind": "native_result",
                    "origin": native_origin,
                    "unavailable_reason": summary.get("reason", "No portable point equation"),
                })
            for item in candidates:
                records.append({
                    "id": discovery_subject_id(summary, attempt_id, item.origin, local_id=item.candidate_id),
                    "candidate_id": item.candidate_id,
                    "variant": item.origin, "discovery_origin": item.origin,
                    "kind": "explicit", "equation": item.equation,
                    "origin": native_origin,
                    "native_check": item.native_check, "discovery_parent": item.parent,
                    "discovery_fit": item.fit, "coefficient_unit_inference": item.coefficient_unit_inference,
                    "domain_certificate": item.domain_certificate, "discovery_details": item.details,
                })
            from ..formula import native_declaration

            schema = {key: deepcopy(native_context[key]) for key in (
                "variables", "target", "unit_coordinates", "public_units", "input_geometry", "execution_domain", "unit_definitions"
            ) if key in native_context}
            for output in outputs:
                output_id = output["native_output_id"]
                if output["admission"]["status"] == "accepted" and output["candidate_id"] in retained_native_ids:
                    continue  # Existing numeric subject is the one returned formula.
                identifier = discovery_subject_id(summary, attempt_id, "native_output", local_id=output_id)
                admission = output["admission"]
                availability = output.get("numerical_availability")
                if (not isinstance(availability, dict) or availability.get("status") != "unavailable"
                        or not all(isinstance(availability.get(key), str) for key in ("stage", "reason"))):
                    raise ValueError("Native output without an executable subject requires saved numerical availability")
                check = admission.get("check") or admission.get("details", {}).get("check", {})
                record = {"id": identifier, "kind": "native_result", "native_output_id": output_id,
                          "candidate_id": output["candidate_id"] if admission["status"] == "accepted" else None,
                          "origin": native_origin,
                          "native_check": {"passed": check.get("passed"), "kind": "original native check; separate execution availability",
                                           "native_output_id": output_id, "stage": admission["stage"]},
                          "native_admission": native_admission(output),
                          "numerical_availability": deepcopy(availability), "unavailable_reason": availability["reason"]}
                try:
                    record["formal_declaration"] = native_declaration(output, schema, identifier=identifier,
                        source_constraints={**constraint_limits(native_request), "response_mode": response_mode,
                                            "declaration": {**native_request["declaration"]["required_responses"],
                                                            "coordinates": "public"}},
                        summary_sha256=attempt_id)
                except (ValueError, TypeError, KeyError) as error:
                    record["formal_unavailable_reason"] = str(error)
                records.append(record)
            continue
        if set(source) in ({"ensemble"}, {"relation", "candidate_id"}):
            key = "ensemble" if "ensemble" in source else "relation"
            path = (base / source[key]).resolve()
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
                record = read_ensemble_evidence(path)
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
            source_origin = record.get("origin", {})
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
            expected = frozen_source[1] if frozen_source is not None and str(path) == frozen_source[0] else None
            model = load_prediction(path, expected_sha256=expected)
            imported = deepcopy(model.record)
            if execution_group(imported):
                raise ValueError("Group-bound Prediction requires its literal label at execution; it cannot be used as an ungrouped Study source")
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
            if imported.get("discovery_origin"):
                evidence = source_origin.get("search_evidence", {})
                source_origin["search_conditions_match"] = (
                    evidence.get("train_sha256") == provenance["partition_hashes"]["train"]
                    and evidence.get("fit_risk") == common_config.get("fit_risk", "rows")
                    and source_origin.get("search_requirements_ref") == common_requirements
                )
            records.append(
                {
                    **imported,
                    "id": bundle_subject_id(path),
                    "candidate_id": imported["candidate_id"] if imported.get("discovery_origin") else path.stem,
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
                    "native_check": imported.get("native_check")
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
            schema = {key: item[key] for key in (
                "variables", "target", "input_geometry", "execution_domain", "public_units", "unit_coordinates",
            )}
            _check_source_units(schema, [item["equation"]], provenance)
            inspect_equation(item["equation"], provenance["variables"])
            bindings[str(path)] = digest(path)
            records.append(
                {
                    "id": item["parent"]["id"] + "/" + item["variant"],
                    "candidate_id": item["parent"]["id"],
                    "variant": item["variant"],
                    "kind": "explicit",
                    "equation": deepcopy(item["equation"]),
                    **item["source_conditions"],
                    "variables": item["variables"],
                    "input_geometry": item.get("input_geometry"),
                    "target": item["target"],
                    "applicable_schema": schema,
                    "origin": {"derived": str(path), "parent": item["parent"], "fit": item, "fit_response": item["fit_response"],
                               "observation_use": item["observation_use"], "metadata": item["condition_metadata"]},
                    "native_check": {
                        "passed": None,
                        "kind": "named derived point fit; source native remains unchanged",
                    },
                }
            )
            continue
        raise ValueError("Each source is manual, discovery, bundle, derived, ensemble, or relation with candidate_id")
    for record in records:
        origin = dict(record.get("origin", {}))
        calibration = (origin.get("metadata", {}).get("decision") or {}).get("calibration_observation_use")
        if calibration is not None:
            origin["observation_use"] = [*origin.get("observation_use", []), calibration]
        record["origin"] = origin
    ids = [item["id"] for item in records]
    if not records or len(ids) != len(set(ids)):
        raise ValueError("Equations require unique nonempty IDs; duplicate hypotheses are not votes")
    return share_contexts(records), bindings


def final_exposure(provenance, records, *, history="unknown", reservation=None):
    cohort = observation_cohort(provenance, "final")
    if cohort is None:
        return {"declared_history": history, "status": "no Final observations", "same_data_exposed": False,
                "evidence": []}
    access = observation_access(cohort, reserve=reservation is not None, binding=reservation)
    return {**final_exposure_state(provenance, records, history, cohort, access["prior_use"]),
            "observation_history": access}


def final_exposure_state(provenance, records, history, cohort, prior_use):
    """Describe exposure from the declared and resolved cohort in the same vocabulary."""
    evidence = []
    if known_final_exposure(provenance):
        evidence.append({
            "source": "prepared observation source or Study plan: known-exposed Final history",
            "data_sha256": cohort["data_sha256"], "split_sha256": cohort["split_sha256"],
            "state": DECLARED_FINAL_EXPOSURE,
            **({"source_metadata": provenance["source_metadata_file"]} if "source_metadata_file" in provenance else {}),
        })
    if history == "known_exposed":
        evidence.append({
            "source": "explicit known-exposed history declaration",
            "data_sha256": cohort["data_sha256"], "split_sha256": cohort["split_sha256"],
            "state": DECLARED_FINAL_EXPOSURE,
        })
    evidence.extend({"source": "shared local observation history", **event} for event in prior_use)
    evidence.extend(inherited_observation_use(records, cohort))
    confirmed = any(item["state"] != "reserved" and item.get("same_observed_target", True)
                    and not item.get("measurement_history_unresolved")
                    and (not item.get("site_history_unresolved")
                         or any(item.get(key) for key in ("overlapping_rows", "overlapping_groups", "overlapping_sites")))
                    for item in evidence)
    possible = ("possible prior observation exposure; measurement history was not resolved"
                if any(item.get("measurement_history_unresolved") for item in evidence) else
                "possible prior observation exposure; use was reserved"
                if any(item["state"] == "reserved" for item in evidence) else
                "possible prior observation exposure; historical site identity was not resolved"
                if any(item.get("site_history_unresolved") for item in evidence) else
                "related observations were used for another target")
    return {
        "declared_history": history,
        "status": ("known prior observation use on these Final rows, groups or sites" if confirmed else
                   possible if evidence else "prior exposure unknown"),
        "same_data_exposed": confirmed,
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
        "scoring",
        "validation",
        "regions",
        "slices",
        "derivative_steps",
        "derivatives",
        "input_distance",
        "data",
        "required_answers",
        "final_history",
        "data_kind",
        "quantity_tolerances",
        "coefficient_inference",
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
    resolve_scoring(plan.get("scoring", {}))
    resolve_comparison_risk(plan.get("comparison_risk", {}))
    if "validation" in plan:
        from ..validation_plan import validation_options

        validation_options(plan["validation"])
    for name in ("sources", "required_answers", "parameter_evidence_ids"):
        if name in plan and not isinstance(plan[name], list):
            raise ValueError(f"Study {name} must be a list")
    if "purpose" in plan and plan["purpose"] not in ("local_prediction", "parameter_interpretation", "response_comparison"):
        raise ValueError("Study purpose is local_prediction, parameter_interpretation or response_comparison")
    if "coefficient_inference" in plan:
        inference = plan["coefficient_inference"]
        if (plan.get("purpose") != "parameter_interpretation" or not isinstance(inference, Mapping)
                or not {"basis", "reason"} <= inference.keys() or set(inference) - {"basis", "reason", "compatibility_level"}
                or inference["basis"] not in ("prespecified", "independent")
                or type(inference.get("compatibility_level", .95)) not in (int, float)
                or not 0 < inference.get("compatibility_level", .95) < 1
                or not isinstance(inference["reason"], str) or not inference["reason"].strip()):
            raise ValueError("Coefficient inference is a parameter interpretation design with a prespecified or independent basis and rationale")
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


def _study_constraints(provenance, additional, declared=None):
    requirements = problem_requirements(provenance)
    if not additional:
        return requirements, {}
    response = {"probes": [], "response_bounds": [None, None], "response_checks": []}
    if set(additional) - {"require_units", "max_nodes", "max_free_parameters", *response}:
        raise ValueError("Additional study constraints accept units, size and sampled response requirements only")
    original = constraint_limits(requirements)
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
    authored = {key: declared[key] for key in response if key in declared} if declared is not None else {}
    validated = execution_constraints({**validated, **authored}, provenance)
    # Keep postcheck-only response declarations separate from prepared search
    # and fit conditions. Each range belongs to its own points and scope.
    effective = {**requirements, **{key: additional[key] for key in additional if key not in response}}
    projected = (*response, "exact_probes", "exact_response_bounds", "exact_target_domain")
    return effective, {key: validated[key] for key in projected if key in validated}


def resolve_study_inputs(plan, refs, provenance, *, record_use=True, declared=None):
    with unit_policy(provenance):
        return _resolve_study_inputs(plan, refs, provenance, record_use=record_use, declared=declared or {})


def _resolve_study_inputs(plan, refs, provenance, *, record_use, declared):
    """Resolve candidate-independent study criteria and coordinates using Train/Selection only."""
    additional = plan.get("additional_constraints", {})
    declared_additional = declared.get("additional_constraints")
    evaluation_requirements, additional_responses = _study_constraints(provenance, additional, declared_additional)
    roles = {"evidence_fit": "train", "comparison": "selection", "behavior_reference": "train", **plan.get("data", {})}
    if set(roles) != {"evidence_fit", "comparison", "behavior_reference"} or roles["evidence_fit"] != "train":
        raise ValueError("Likelihood fitting uses Train only; data roles are explicit and unique")
    if roles["comparison"] != "selection" or roles["behavior_reference"] not in {"train", "selection"}:
        raise ValueError("Comparison uses Selection; Final is unavailable before an explicit frozen choice")
    arrays = {}
    gaussian_eiv = ((provenance["config"].get("observation_model") or {}).get("errors") or {}).get("kind") == "gaussian_eiv"
    for partition in ("train", "selection"):
        X, y, ids, source, *observation = load_prepared(
            refs, provenance, partition, include_source=True, include_observation_valid=gaussian_eiv,
            include_text=True, record_use=record_use,
        )
        arrays.update({
            partition + "_X": X, partition + "_source_X": source, partition + "_y": y,
            partition + "_ids": ids, partition + "_weights": np.ones(len(y)),
            **{partition + "_" + field: values for field, values in observation[-1].items()},
        })
        if gaussian_eiv:
            arrays[partition + "_input_observation_valid"] = observation[0]
    identities = observation_index(provenance)
    group_column = provenance["config"]["split"].get("group_column")
    if group_column:
        groups = dict(zip(identities["sample_id"], identities["group"], strict=True))
        for partition in ("train", "selection"):
            arrays[partition + "_groups"] = np.asarray([groups[key] for key in arrays[partition + "_ids"]], dtype=str)
    site = replicate_site_column(provenance["config"])
    if site:
        labels = frozen_labels(provenance, site, index=identities)
        lookup = dict(zip(labels["sample_id"], labels["label"], strict=True))
        for partition in ("train", "selection"):
            arrays[partition + "_replicate_site"] = np.asarray([lookup[key] for key in arrays[partition + "_ids"]], dtype=str)
    if gaussian_eiv:
        covariance = provenance["config"]["observation_model"]["errors"]["covariance"]
        if "error_group_column" in covariance:
            labels = frozen_labels(provenance, covariance["error_group_column"], index=identities)
            lookup = dict(zip(labels["sample_id"], labels["label"], strict=True))
            arrays["train_error_group"] = np.asarray([lookup[key] for key in arrays["train_ids"]], dtype=str)
    strata_column = plan.get("strata_column")
    if strata_column:
        if strata_column == provenance["target"]["column"]:
            raise ValueError("A stratum label cannot read held-out target values as metadata")
        labels = frozen_labels(provenance, strata_column, index=identities)
        arrays["strata_ids"], arrays["frozen_strata"] = labels["sample_id"], labels["label"]
        lookup = dict(zip(labels["sample_id"], labels["label"], strict=True))
        for partition in ("train", "selection"):
            arrays[partition + "_strata"] = np.asarray([lookup[key] for key in arrays[partition + "_ids"]], dtype=str)
    risk = resolve_comparison_risk(plan.get("comparison_risk", {}))
    if risk["aggregation"] == "equal_groups":
        column = risk.get("group_column")
        if column == provenance["target"]["column"]:
            raise ValueError("Equal-group comparison_risk needs an explicit target-free group_column")
        labels = frozen_labels(provenance, column, index=identities)
        arrays["risk_label_ids"], arrays["frozen_risk_labels"] = labels["sample_id"], labels["label"]
        lookup = dict(zip(labels["sample_id"], labels["label"], strict=True))
        for partition in ("train", "selection"):
            arrays[partition + "_risk_groups"] = np.asarray([lookup[key] for key in arrays[partition + "_ids"]], dtype=str)
    for partition in ("train", "selection"):
        arrays[partition + "_weights"] = comparison_weights(risk, arrays.get(partition + "_risk_groups"),
                                                            len(arrays[partition + "_y"]))
    variables = provenance["variables"]
    source_variables = input_variables(provenance)
    columns = {v["column"] for v in source_variables}
    source_by_column = {v["column"]: v for v in source_variables}
    regions = plan.get("regions", {"all": {}})
    for name, bounds in regions.items():
        if not isinstance(bounds, Mapping) or set(bounds) - columns:
            raise ValueError("Region names must be original feature columns")
        for limits in bounds.values():
            validate_bounds(limits)
    declared_regions = declared.get("regions")
    if declared_regions is not None:
        from ..domains import observation_bounds

        for bounds in declared_regions.values():
            for limits in bounds.values():
                observation_bounds(limits)
        regions = declared_regions
    steps = plan.get("derivative_steps", {})
    if set(steps) - columns:
        raise ValueError("Derivative steps use original feature columns")
    source_train = arrays["train_source_X"]
    unit_coordinates = (provenance.get("unit_coordinates") or {}).get("columns", {})
    resolved_steps, automatic_steps = [], []
    for i, variable in enumerate(source_variables):
        column = variable["column"]
        scale = abs(unit_coordinates.get(column, {}).get("scale", 1.0))
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            automatic = column not in steps
            automatic_steps.append(automatic)
            if automatic:
                step = default_source_derivative_step(arrays["train_input_text"][:, i]) if plan.get("derivatives") else None
                if step is None:
                    fallback = default_derivative_step(source_train[:, i], variable.get("domain"))
                    step = None if fallback is None else fallback / scale
            else:
                step = steps[column]
            if automatic and (step is None or not np.isfinite(step * scale) or step * scale <= 0):
                resolved_steps.append(None)
                continue
            validate_bounds([step, step])
            if step is None or step <= 0 or not np.isfinite(step * scale) or step * scale <= 0:
                raise ValueError("Derivative steps must be positive representable public-coordinate increments")
            resolved_steps.append(declared.get("derivative_steps", {}).get(column, float(step)))
    working_steps = [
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
    tolerance_metric = None
    if tolerance is not None:
        from ..units import convert_width

        if (not isinstance(tolerance, dict) or set(tolerance) != {"metric", "value", "unit"} or type(tolerance["value"]) not in (int, float)):
            raise ValueError("Engineering tolerance needs metric, value and unit")
        tolerance_metric = resolve_metric(tolerance["metric"], "threshold")
        tolerance = float(convert_width(tolerance["value"], tolerance["unit"], provenance["target"].get("unit")))
    if tolerance is not None and (not np.isfinite(tolerance) or tolerance <= 0):
        raise ValueError(
            "Engineering tolerance must be a positive representable value/unit width"
        )
    prediction_comparison = None
    if "prediction_comparison" in plan:
        from ..units import convert_width

        request = plan["prediction_comparison"]
        if set(request) != {"reference", "region", "metric", "minimum_improvement"}:
            raise ValueError("Prediction comparison needs reference, region, metric and minimum_improvement")
        metric = resolve_metric(request["metric"], "threshold")
        minimum = request["minimum_improvement"]
        reference = request["reference"]
        if (not isinstance(reference, Mapping) or not {"engine", "seed"} <= reference.keys()
                or set(reference) - {"engine", "seed", "attempt_id", "condition_sha256"}
                or not isinstance(reference["engine"], str) or not reference["engine"].strip()
                or type(reference["seed"]) is not int
                or any(not isinstance(reference[key], str) or len(reference[key]) != 64
                       or set(reference[key]) - set("0123456789abcdef")
                       for key in ("attempt_id", "condition_sha256") if key in reference)):
            raise ValueError("Prediction comparison reference needs an engine and integer seed; optional attempt and condition IDs must be SHA256")
        region = request["region"]
        if not isinstance(region, str) or region not in regions:
            raise ValueError("Prediction comparison region must name a frozen study region")
        if (not isinstance(minimum, Mapping) or set(minimum) != {"value", "unit"}
                or type(minimum["value"]) not in (int, float)
                or not isinstance(minimum["unit"], str) or not minimum["unit"].strip()):
            raise ValueError("Minimum prediction error improvement needs a numeric value and an explicit unit")
        unit = provenance["target"].get("unit")
        try:
            improvement = float(convert_width(minimum["value"], minimum["unit"], unit))
        except OverflowError as exc:
            raise ValueError("Minimum improvement must be positive and representable") from exc
        if not np.isfinite(improvement) or improvement <= 0:
            raise ValueError("Minimum improvement must be positive and representable")
        prediction_comparison = {
            "reference": dict(reference),
            "region": region,
            "bounds": regions[region],
            "bound_units": {column: public_unit(provenance, source_by_column[column]) for column in regions[region]},
            "metric": metric,
            "minimum_improvement": {"value": improvement, "unit": unit},
            "declared_minimum_improvement": dict(minimum),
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
    required_answers = []
    if plan.get("required_answers"):
        from .backends.interpretation import required_answers as resolve_required_answers

        required_answers = resolve_required_answers(plan["required_answers"], provenance, purpose=plan.get("purpose"))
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
        points = slice_readings(definition, inputs)
        if not points or not np.isfinite(points).all():
            raise ValueError("Slice needs finite points")
        definition = declared.get("slices", {}).get(name, definition)
        points = slice_readings(definition, inputs)
        _, point_evidence = public_points(points, provenance)
        slices[name] = {
            **definition, "at": definition.get("at", {}), **point_evidence,
            "support": "user requested slice; joint support not established",
        }
    history = plan.get("final_history", "unknown")
    context = {
        "prepared": refs,
        "prepared_sha256": digest(refs["run"]),
        "train_sha256": provenance["partition_hashes"]["train"],
        "variables": variables,
        "target": provenance["target"],
        "unit_coordinates": provenance.get("unit_coordinates"),
        "input_geometry": provenance.get("input_geometry"),
        **bind_problem(provenance["config"], evaluation_requirements),
        "constraint_application": {
            "kind": "postcheck only; no claim these additions were enforced in native search",
            "condition_coordinates": {
                "coordinates": "frozen working response points from the original public coordinates",
                "input_units": {variable["column"]: variable.get("unit") for variable in variables},
                "response_unit": provenance["target"].get("unit"),
            },
            "additional_condition_coordinates": {
                "coordinates": "declared public input and response units",
                "input_units": {variable["column"]: public_unit(provenance, variable)
                                for variable in input_variables(provenance)},
                "response_unit": public_unit(provenance, provenance["target"]),
            },
            "discovery_constraints": constraint_limits(problem_requirements(provenance)),
            "discovery_requirements_ref": requirement_reference(provenance),
            "additional": declared_additional or additional,
            "additional_response_constraints": additional_responses,
            "candidate_pool": "the immutable source pool, including its recorded export cap and truncation",
        },
        "data_sha256": provenance["data_sha256"],
        "split_sha256": provenance["split_sha256"],
        "observation_identity": provenance.get("observation_identity"),
        "data_roles": roles,
        **({"source_metadata": deepcopy(provenance["source_metadata"])} if "source_metadata" in provenance else {}),
        "partitions": provenance.get("partitions"),
        "observation_model": provenance["config"].get("observation_model"),
        "regions": regions,
        "slices": slices,
        "derivative_steps": resolved_steps,
        "working_derivative_steps": working_steps,
        "derivative_step_policy": "scale-aware-central/v1",
        "automatic_derivative_steps": automatic_steps,
        "automatic_working_derivative_steps": [True] * len(variables),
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
        "tolerance_metric": tolerance_metric,
        "comparison_risk": risk,
        "scoring": resolve_scoring(plan.get("scoring", {})),
        **({"prediction_comparison": prediction_comparison} if prediction_comparison is not None else {}),
        "response_validation": response_validation,
        "parameter_evidence_ids": plan.get("parameter_evidence_ids", []),
        "required_answers": required_answers,
        "quantity_tolerances": quantity_tolerances,
        "data_kind": plan.get("data_kind", "unspecified; not asserted to be equipment measurements"),
        "final_history": history,
        "support": "marginal Train ranges only; not a joint-feasibility or safety guarantee",
        "feature_ranges": provenance["feature_ranges"],
    }
    return context, arrays


def create_study(plan, *, run_dir, _discovery_hashes=None, _declared_fields=None):
    """Resolve and evaluate on Train/Selection, then publish the complete Study."""
    destination = Path(run_dir).absolute()
    if destination.exists() or destination.is_symlink():
        raise ValueError(f"Output must be a new directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".study-", dir=destination.parent) as temporary:
        directory = (Path(temporary) / "study").resolve()
        directory.mkdir()
        _write_study(plan, directory, destination.resolve(), discovery_hashes=_discovery_hashes, declared=_declared_fields)
        if destination.exists() or destination.is_symlink():
            raise ValueError(f"Output must be a new directory: {destination}")
        directory.rename(destination)
    return destination.resolve()


def _study_plan_file(path, *, section=()):
    """Read a document and retain the scientific declarations in its Study plan."""
    fields = ("regions", "slices", "additional_constraints", "derivative_steps")
    plan, problem_literals = load_config(path, problem_path=("problem",), literal_fields=fields,
                                        exact_fields=("required_answers",), section=section)
    declared = {key: problem_literals.pop(key) for key in fields if key in problem_literals}
    return plan, problem_literals, declared


def _write_study(plan, directory, owner, *, discovery_hashes, declared):
    base = Path.cwd()
    declared_literals = None
    if isinstance(plan, (str, Path)):
        base = Path(plan).resolve().parent
        plan, declared_literals, declared = _study_plan_file(plan)
    validate_study_plan(plan)
    plan = deepcopy(plan)
    if ("prepared_run" in plan) == ("problem" in plan):
        raise ValueError("Supply one prepared_run or one problem config (preparation only, no implicit search)")
    frozen_source = None
    if plan.get("coefficient_inference", {}).get("basis") == "independent":
        sources = plan.get("sources", [])
        if len(sources) == 1 and set(sources[0]) == {"bundle"}:
            path = (base / sources[0]["bundle"]).resolve()
            frozen_source = (str(path), digest(path))
    if "problem" in plan:
        cfg = resolve_config(plan["problem"], _declared_literals=declared_literals)
        refs = prepare(cfg, directory / "prepare", label_columns=study_label_columns(plan),
                       unit_labels=declared_unit_labels(plan))
        refs, provenance = load_prepared_run(refs)
    else:
        path = (base / plan["prepared_run"]).resolve()
        refs, provenance = load_prepared_run(path)
    with unit_policy(provenance):
        records, source_bindings = _collect(
            plan["sources"], base, refs, provenance, frozen_source=frozen_source, discovery_hashes=discovery_hashes,
        )
        if frozen_source is not None and source_bindings.get(frozen_source[0]) != frozen_source[1]:
            raise ValueError("The frozen inference source changed before the Study opened its observations")
        from ..estimation import coefficient_inference

        inference = coefficient_inference(plan, provenance, records, source_sha256=frozen_source[1] if frozen_source else None)
        context, arrays = resolve_study_inputs(plan, refs, provenance, declared=declared)
        context["coefficient_inference"] = inference
        known_final = context["final_history"] == "known_exposed" or known_final_exposure(provenance)
        if known_final:
            declare_final_exposure(provenance)
        exposure = final_exposure(provenance, records, history=context["final_history"])
        # Retain the observations used to evaluate this state and any inherited
        # observations from a received predictor. Only identities travel with it.
        cohorts = prepared_cohorts(provenance, ("train", "selection"), include_declared_final=known_final)
        origins = {}
        for record in records:
            origin = record["origin"]
            if id(origin) not in origins:
                receipts = {value_digest(item): item for item in [*origin.get("observation_use", []), *cohorts]}
                origins[id(origin)] = {**origin, "observation_use": list(receipts.values())}
            record["origin"] = origins[id(origin)]
        share_contexts(records)
        from ..parameters import complete_coefficient_units

        for record in records:
            equations = prediction_equations(record)
            schema = _bound_schema(record, context, equations)
            variables, target = schema["variables"], schema["target"]
            previous = record.get("component_coefficient_units")
            if previous is None and record["kind"] == "ensemble":
                previous = [member.get("coefficient_unit_inference")
                            for member in record["members"]]
            elif previous is None and len(equations) == 1:
                previous = [record.get("coefficient_unit_inference")]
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
        "final_exposure": exposure,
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
                context, arrays, arrays, arrays["selection_X"], source=arrays["selection_source_X"], prefix="selection_",
            )
        rows = _numerical(context, records, arrays)
    write_study_request(directory / "request.json", plan, declared)
    preparation = Path(refs["run"])
    if preparation.is_relative_to(directory):
        preparation = owner / preparation.relative_to(directory)
    stored_context = _frozen_units(
        {**context,
         "prepared": relative_reference(owner, preparation),
         "source_bindings": {relative_reference(owner, path): fingerprint
                             for path, fingerprint in source_bindings.items()}}, {"equations": equations},
    )
    write_json(directory / "resolved.json", stored_context)
    write_study_evidence(directory, records, rows, arrays)


@contextmanager
def open_study_evidence(directory, *, verify_sources=False):
    """Verify the complete Study and expose its named numerical arrays."""
    with _open_study(directory, verify_sources=verify_sources) as evidence:
        yield evidence[:4]


@contextmanager
def _open_study(directory, *, verify_sources=False, subjects=None, numerical_rows=True, complete=True):
    directory = Path(directory).resolve()
    with open_study_archive(directory, subjects=subjects, numerical_rows=numerical_rows, complete=complete) as evidence:
        context, records, rows, arrays, catalog, fingerprint = evidence
        prepared = (directory / context["prepared"]).resolve()
        context["prepared"] = load_prepared_run(prepared)[0] if verify_sources else {"run": str(prepared)}
        context["source_bindings"] = {
            str((directory / reference).resolve()): checksum
            for reference, checksum in context["source_bindings"].items()
        }
        if context.get("equation_check_policy") != EQUATION_CHECK_POLICY:
            raise ValueError("Unsupported study equation check policy")
        context = _frozen_units(context, {"equations": [
            equation for record in records for equation in prediction_equations(record)
        ]}, reading=True)
        problem_requirements(context)
        if verify_sources:
            if digest(context["prepared"]["run"]) != context["prepared_sha256"]:
                raise ValueError("Prepared context changed")
            for name, expected in context["source_bindings"].items():
                if digest(name) != expected:
                    raise ValueError("Source equation artifacts changed")
        for record in records:
            if record.get("applicable_schema", {}).get("equation_check_policy") != EQUATION_CHECK_POLICY:
                raise ValueError("Study prediction differs from the current equation check policy")
            verify_subject(record)
        if not {f"{part}_{field}" for part in ("train", "selection")
                for field in ("source_X", "input_text", "target_text")} <= arrays.keys():
            raise ValueError("Study requires original Train and Selection coordinates and readings")
        with unit_policy(context):
            yield context, records, rows, arrays, catalog, fingerprint


def load_study(directory):
    with open_study_evidence(directory, verify_sources=True) as (context, records, rows, arrays):
        return context, records, rows, dict(arrays)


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


def resolve_evaluation_request(context, records, request, *, catalog=None):
    """Resolve each additional declaration using the Study's frozen unit definitions."""
    with unit_policy(context):
        return _resolve_evaluation_request(context, records, request, catalog=catalog)


def rebind_quantity_subjects(quantities, subjects):
    """Move declared per-subject calculational expressions to receiving IDs."""
    from ..question_results import declared_quantities

    result = deepcopy(quantities)
    for declaration in result.values():
        if "definitions" in declaration:
            definitions = declaration["definitions"]
            if not isinstance(definitions, dict) or set(definitions) - subjects.keys():
                raise ValueError("Quantity definitions refer to subjects not included as reusable inputs")
            declaration["definitions"] = {subjects[source]: definition for source, definition in definitions.items()}
    declared_quantities(result)
    return result


def replay_evaluation_request(saved, subjects):
    """Bind the original saved request and its subjects to receiving IDs."""
    request = saved["request"]
    if saved.get("request_sha256") != value_digest(request):
        raise ValueError("Saved evaluation request differs from its frozen definition")
    result = deepcopy(request)
    kind = result["kind"]

    def subject(value):
        if not isinstance(value, str) or value not in subjects:
            raise ValueError("Request refers to subjects not included as reusable inputs")
        return subjects[value]

    def ids(values):
        if not values:
            raise ValueError("The complete original request target collection was not included as reusable inputs")
        return [subject(value) for value in values]

    if kind == "group_fit":
        result["id"] = subject(result["id"])
    elif kind == "quantity_difference":
        result["pair"] = ids(result["pair"])
    elif kind == "measurement":
        for measurement in result["requests"].values():
            measurement["ids"] = ids(measurement["ids"])
        if "ids" in result:
            result["ids"] = ids(result["ids"])
    else:
        result["ids"] = ids(result.get("ids", list(saved["request_subjects"])))
    if "quantities" in result:
        result["quantities"] = rebind_quantity_subjects(result["quantities"], subjects)
    if kind == "interpretation" and "math" in result:
        mathematics = result["math"]
        if "quantities" in mathematics:
            mathematics["quantities"] = rebind_quantity_subjects(mathematics["quantities"], subjects)
        for reference in mathematics.get("compare", []):
            reference["subject"] = subject(reference["subject"])
    if kind == "interpretation" and "weights" in result.get("disagreement", {}):
        weights = result["disagreement"]["weights"]
        result["disagreement"]["weights"] = {subject(name): value for name, value in weights.items()}
    return result


def _resolve_evaluation_request(context, records, request, *, catalog=None):
    """Resolve one purpose-specific request against an unchanged frozen Study."""
    if not isinstance(request, dict):
        raise ValueError("Evaluation request must be an object with an explicit kind")
    request = deepcopy(request)
    kind = request.get("kind")
    known_ids = set(catalog) if catalog is not None else {record["id"] for record in records}
    if not isinstance(kind, str):
        raise ValueError("Evaluation request must have an explicit kind")
    builtins = {"quantity": "quantities", "quantity_difference": "paired_uncertainty", "group_fit": "group_fit", "measurement": "measurement_design",
                "interpretation": "interpretation", "effects": "effector", "structure": "reggression"}
    if kind == "interval":
        selected_method = request.get("method")
        method = {"profile": "likelihood_profiler", "bootstrap": "replicate_uncertainty"}.get(selected_method) if isinstance(selected_method, str) else None
        if method is None:
            raise ValueError("An interval request chooses method profile or bootstrap")
    elif kind in builtins:
        method = builtins[kind]
    elif kind in extension_members("evaluator"):
        method = kind
    else:
        runtime = request.get("runtime_extension")
        if isinstance(runtime, dict) and isinstance(runtime.get("module"), str) and isinstance(runtime.get("version"), str):
            raise ValueError(f"Evaluation {kind!r} requires explicit trusted initialization of "
                             f"{runtime['module']!r} version {runtime['version']!r}")
        raise ValueError("Unknown evaluation purpose; use quantity, quantity_difference, group_fit, interval, measurement, interpretation, effects or structure")
    _, _, allowed_options, owner = evaluation_method(method)
    options = {key: deepcopy(value) for key, value in request.items() if key != "kind"}
    fit_risk = None
    if kind in {"group_fit", "quantity_difference"}:
        fit_risk = context["config"].get("fit_risk", "rows")
        requested_risk = options.pop("fit_risk", fit_risk)
        if requested_risk != fit_risk:
            raise ValueError(
                f"Request fit_risk={requested_risk!r} differs from Study fit_risk={fit_risk!r}. "
                "Use a Study with the requested fit risk, or explicitly edit the request to use the Study's fit risk."
            )
    if "runtime_extension" in options and (owner is None or options.pop("runtime_extension") != owner):
        raise ValueError("Installed evaluator differs from the saved runtime extension")
    declarations = {"quantities": {}, "questions": {}, "measurement_requests": {}}
    if kind in {"quantity", "quantity_difference", "interval", "measurement"}:
        declarations["quantities"] = prepare_quantities(options.pop("quantities", {}), context)
        for quantity in declarations["quantities"].values():
            if set(quantity.get("definitions", {})) - known_ids:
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
        from ..question_results import validate_quantity_correspondence

        declarations["measurement_requests"] = validate_measurement_requests(options.pop("requests", {}))
        options["requests"] = list(declarations["measurement_requests"])
        known = {record["id"]: record for record in records}
        for planned in declarations["measurement_requests"].values():
            if not set(planned["ids"]) <= known.keys():
                raise ValueError("Measurement request refers to unknown immutable candidate IDs")
            validate_quantity_correspondence({**context, **declarations},
                [known[identifier] for identifier in planned["ids"]], planned.get("quantity_ids", []))
    elif kind == "effects":
        options["kind"] = options.pop("method", "ale")
    if kind == "interpretation":
        from .backends.interpretation import study_paths

        if "coordinates" in options:
            coordinates = options.pop("coordinates")
            if coordinates is None:
                raise ValueError("An analysis needs its frozen public coordinate declaration")
        else:
            coordinates = request_coordinates(context)
            if paths := study_paths(context, options):
                options["paths"] = paths
        declarations["coordinates"] = coordinates
    if set(options) - allowed_options:
        raise ValueError(f"Unknown {kind} request fields: {set(options) - allowed_options}")
    if "ids" in options:
        ids = options["ids"]
        if (not isinstance(ids, list) or not ids or any(not isinstance(item, str) for item in ids)
                or len(set(ids)) != len(ids) or not set(ids) <= known_ids):
            raise ValueError("Request IDs must be unique nonempty IDs from the frozen hypothesis pool")
    if kind == "interpretation":
        from .backends.interpretation import interpretation_schema

        schema = interpretation_schema({**context, **declarations})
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
        from ..formula import _COMPARISON_SETTINGS, _validate_comparison_settings
        from .backends.interpretation import study_formula

        mathematics = options["math"]
        if not isinstance(mathematics, dict):
            raise ValueError("Mathematical analysis options must be an object")
        references = mathematics.get("compare", [])
        known = {record["id"]: record for record in records}
        if not isinstance(references, list):
            raise ValueError("Study mathematical comparisons list explicit subject references")
        for reference in references:
            if (not isinstance(reference, dict) or set(reference) - {"subject", *_COMPARISON_SETTINGS}
                    or not isinstance(reference.get("subject"), str) or reference["subject"] not in known):
                raise ValueError("Study math.compare needs a subject and optional tolerance, domain or coefficients; register external equations as Study sources first")
            declaration = study_formula(known[reference["subject"]], {**context, **declarations})
            _validate_comparison_settings(reference, declaration["schema"])
    local = {**context, **declarations}
    if kind == "interval":
        from ..question_results import resolve_questions
        resolve_questions(local, options)
    elif kind == "quantity_difference":
        from .backends.paired_uncertainty import validate_request

        validate_request(local, records, declarations["quantities"], options)
    elif kind == "group_fit":
        from .backends.group_fit import validate_request

        validate_request(local, records, options)
    # Canonical declarations are the saved request; backend selections are not a second public input.
    frozen = deepcopy(request)
    if fit_risk is not None:
        frozen["fit_risk"] = fit_risk
    if owner is not None:
        frozen["runtime_extension"] = owner.copy()
    if kind in {"quantity", "quantity_difference", "interval", "measurement"} and declarations["quantities"]:
        frozen["quantities"] = declarations["quantities"]
    if kind == "interval":
        frozen["questions"] = {name: {**declarations["questions"][name], **{key: value for key, value in scan.items() if key != "id"}}
                               for name, scan in zip(declarations["questions"], options["questions"], strict=True)}
    elif kind == "measurement":
        frozen["requests"] = declarations["measurement_requests"]
    elif kind == "effects":
        frozen["method"] = options["kind"]
    elif kind == "interpretation":
        frozen["coordinates"] = declarations["coordinates"]
        if "paths" in options:
            frozen["paths"] = options["paths"]
    return method, options, declarations, frozen



def _evaluation_targets(records, options, declarations, method):
    ids = options.get("pair") if method == "paired_uncertainty" else options.get("ids")
    if method == "group_fit":
        ids = [options["id"]]
    if ids is None and method == "measurement_design":
        ids = {identifier for request in declarations["measurement_requests"].values() for identifier in request["ids"]}
    if ids is not None and method == "interpretation":
        ids = set(ids) | {reference["subject"] for reference in options.get("math", {}).get("compare", [])}
    return [record for record in records if ids is None or record["id"] in ids]


_SCOPED_KINDS = ("quantity", "quantity_difference", "group_fit", "interval", "measurement",
                 "interpretation", "effects", "structure")


def _evaluation_subjects(request):
    """Find explicit dependencies before opening their records; normal validation follows."""
    kind = request["kind"]
    if kind == "quantity_difference":
        ids = request.get("pair")
    elif kind == "group_fit":
        ids = [request.get("id")]
    elif kind == "measurement":
        planned = request.get("requests")
        if not isinstance(planned, dict) or not planned or not all(
            isinstance(item, dict) and isinstance(item.get("ids"), list) for item in planned.values()
        ):
            return None
        ids = request.get("ids", [])
        if isinstance(ids, list):
            ids = [*ids, *(name for item in planned.values() for name in item["ids"])]
    else:
        ids = request.get("ids")
    if not isinstance(ids, list) or not ids or not all(isinstance(name, str) and name for name in ids):
        return None
    selected = set(ids)
    if kind == "interpretation":
        mathematics = request.get("math", {})
        references = mathematics.get("compare", []) if isinstance(mathematics, dict) else None
        if not isinstance(references, list) or not all(
                isinstance(item, dict) and isinstance(item.get("subject"), str) for item in references):
            return None
        selected.update(item["subject"] for item in references)
    return selected


@contextmanager
def open_evaluation_study(directory, request):
    """Read needed frozen subjects and arrays during an evaluation."""
    kind = request.get("kind") if isinstance(request, dict) else None
    built_in = kind in _SCOPED_KINDS
    with _open_study(
        directory, subjects=_evaluation_subjects(request) if built_in else None,
        numerical_rows=kind != "quantity", verify_sources=not built_in, complete=not built_in,
    ) as evidence:
        yield evidence


_OBSERVATION_CONTEXT_FIELDS = ("data_kind", "source_metadata", "prepared_sha256", "data_sha256", "split_sha256", "observation_identity",
                               "data_roles", "partitions", "group_column", "strata_column", "observation_model",
                               "comparison_risk", "scoring", "final_history", "final_exposure", "coefficient_inference")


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


def _fit_observations(context, arrays):
    """One set of observed Train rows for all fits in the same evaluation."""
    columns = observation_columns(context)
    ids = arrays["train_ids"]
    input_text, target_text = observation_text(arrays, len(ids), len(columns["input_columns"]), prefix="train_")
    points = source_public(arrays["train_X"], context, source=arrays["train_source_X"], allow_invalid=True)
    input_reasons = arrays.get("train_input_invalid_reason")
    return {
        **columns, "sample_ids": ids.tolist(),
        "input_text": input_text.tolist(), "target_text": target_text.tolist(),
        "public_inputs": [[float(value) if np.isfinite(value) else None for value in row] for row in points],
        **({"input_invalid_reason": [reason or None for reason in input_reasons.tolist()]} if input_reasons is not None else {}),
    }


def _validate_observation_context(saved):
    """Check portable context consistency without reopening data or inferring independence."""
    if (not isinstance(saved, dict) or set(saved) != {*_OBSERVATION_CONTEXT_FIELDS, "split_definition", "available_rows", "scope"}
            or not isinstance(saved.get("data_kind"), str) or not isinstance(saved.get("scope"), str)):
        raise ValueError("Saved evaluation lost its observation context")
    for name in ("prepared_sha256", "data_sha256", "split_sha256"):
        value = saved.get(name)
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("Observation context lost its frozen data/split identity")
    inference = saved["coefficient_inference"]
    if inference is not None:
        hashes = {"design_sha256", "train_cohort_sha256", "source_sha256"}
        if (not isinstance(inference, dict) or not {"basis", "status", "rationale", "reason", "compatibility_level"} <= inference.keys()
                or set(inference) - {"basis", "status", "rationale", "reason", "compatibility_level", *hashes}
                or type(inference["compatibility_level"]) not in (int, float) or not 0 < inference["compatibility_level"] < 1
                or inference["basis"] not in ("unspecified", "prespecified", "independent")
                or (inference["basis"] == "unspecified" and inference["rationale"] is not None)
                or (inference["basis"] != "unspecified" and
                    (not isinstance(inference["rationale"], str) or not inference["rationale"].strip()))
                or any(not isinstance(inference[key], str) or len(inference[key]) != 64 for key in hashes & inference.keys())
                or inference["status"] not in ("eligible", "unverified")
                or (inference["status"] == "eligible" and (inference["basis"] == "unspecified" or inference["reason"] is not None
                    or hashes - {"source_sha256"} - inference.keys()
                    or ("source_sha256" in inference) != (inference["basis"] == "independent")))
                or (inference["status"] == "unverified" and
                    (not isinstance(inference["reason"], str) or not inference["reason"]))):
            raise ValueError("Observation context lost the frozen coefficient inference design")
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
        native = item.get("native", {})
        if result.get("method_variant") == "latent_eiv_known_covariance" and (
                native.get("question_ids") != [scan["id"] for scan in job["options"]["questions"]]
                or [q.get("question_id") for q in item["questions"]] != native["question_ids"]):
            raise ValueError("EIV profile does not retain the full requested question inventory")
        if (result.get("result_kind") == "evidence.bootstrap/v1"
                and [q.get("question_id") for q in item["questions"]] != [scan["id"] for scan in job["options"]["questions"]]):
            raise ValueError("Bootstrap does not retain the full requested question inventory")
        profiles = [profile for profile in [*item.get("native", {}).get("profiles", []),
                    *item.get("native", {}).get("quantities", [])] if profile.get("request")]
        for answer in [*item.get("questions", []), *profiles]:
            qid = answer.get("question_id")
            if qid not in declarations["questions"]:
                raise ValueError("Inference answer refers to an undeclared question")
            expected = inference_request(declarations, qid)
            if answer.get("status") == "unavailable":
                quantity = get_quantity(declarations, expected["quantity"])
                quantity.setdefault("definition", quantity.get("definitions", {}).get(item["id"]))
            else:
                quantity = get_quantity(declarations, expected["quantity"], subject_id=item["id"])
            if "derivative_at" in (quantity["definition"] or {}) and answer.get("coordinate_role") != "difference":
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
                if answer in profiles or (result.get("result_kind") == "evidence.bootstrap/v1" and answer.get("status") != "unavailable"):
                    raise ValueError("Saved inference is missing its compiled quantity binding")
        if result.get("result_kind") == "evidence.profile/v1":
            if item.get("questions", []) != profile_questions(item, coordinate_policy=EVIDENCE_COORDINATE_POLICY):
                raise ValueError("Saved inference answers differ from their native profile evidence")



def _validate_math_references(result, directory):
    """Bind saved formula answers to the requested original equation states."""
    from ..formula import _COMPARISON_SETTINGS, read_formula_analysis, read_formula_request
    from .backends.interpretation import study_formula

    request = result.get("request", {})
    if request.get("kind") != "interpretation" or "math" not in request:
        return
    mathematics, records = request["math"], result["request_subjects"]
    references = mathematics.get("compare", [])
    math_context = {"constraint_application": result["constraint_application"], "coordinates": request["coordinates"]}
    for item in result["results"]:
        if "math" not in item:
            continue
        if item["id"] not in records:
            raise ValueError("Saved mathematical answer has no frozen subject")
        if "math_artifacts" not in item:
            try:
                study_formula(records[item["id"]], math_context)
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
        left_declaration = study_formula(left, math_context)
        if declaration != left_declaration:
            raise ValueError("Mathematical answer declaration differs from its frozen left state")
        for entry, reference, child in zip(answer["equivalence"], references, child_request["compare"], strict=True):
            if reference["subject"] not in records:
                raise ValueError("Mathematical reference lost its frozen right subject")
            right = records[reference["subject"]]
            right_declaration = study_formula(right, math_context)
            for binding, record, formula in ((entry.get("left_binding"), left, left_declaration),
                                             (entry.get("right_binding"), right, right_declaration)):
                if (not isinstance(binding, dict) or binding.get("subject") != record.get("subject")
                        or binding.get("equation_sha256") != value_digest(formula["equation"])
                        or binding.get("schema_sha256") != value_digest(formula["schema"])):
                    raise ValueError("Mathematical comparison binding differs from its frozen left/right subject state")
            if (entry.get("right") != right["id"] or not isinstance(child, dict) or not isinstance(child.get("source"), dict)
                    or any(child.get(key) != reference.get(key) for key in _COMPARISON_SETTINGS)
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
            if not isinstance(reference, str) or not reference or Path(reference).name != reference:
                raise ValueError("EIV profile lost its explicit native artifact reference")
            native_path = directory / reference
            if (not native_path.is_file() or digest(native_path) != item.get("native_sha256")
                    or read_json(native_path) != item.get("native")):
                raise ValueError("EIV profile endpoint evidence differs from its saved native artifact")
        if "prediction_record" not in item:
            continue
        reference = item.get("fit_artifact")
        if not isinstance(reference, str) or not reference or Path(reference).name != reference:
            raise ValueError("Fitted analysis subject lost its named fit artifact")
        path = directory / reference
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
        compatibility = item.get("observational_compatibility")
        level = (result["observation_context"].get("coefficient_inference") or {}).get("compatibility_level", .95)
        if (not isinstance(compatibility, dict) or compatibility != fit.get("observational_compatibility")
                or compatibility.get("level") != level or compatibility.get("status") not in ("compatible", "refuted", "unavailable")
                or (compatibility.get("status") == "compatible") != (compatibility.get("reason") is None)):
            raise ValueError("Observational compatibility differs from the named fit or frozen decision level")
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
    if (saved.get("schema_version") != EVALUATION_SCHEMA or job.get("schema_version") != EVALUATION_SCHEMA
            or not isinstance(request, dict)
            or value_digest(request) != saved.get("request_sha256") or request != job.get("request")
            or saved["request_sha256"] != job.get("request_sha256")
            or saved.get("job_sha256") != digest(source.parent / "job.json")
             or any(saved.get(key) != job.get(key) for key in (
                 "study_sha256", "method", "options", "axis", "evaluator", "constraint_application", "observation_context"))):
        raise ValueError("Evaluation result differs from its frozen job/request")
    evaluator = saved.get("evaluator")
    extensions = job.get("runtime_extensions")
    if (not isinstance(extensions, list)
            or not isinstance(evaluator, dict) or set(evaluator) != {"module", "extension"}
            or not isinstance(evaluator["module"], str) or not evaluator["module"]
            or request.get("runtime_extension") != evaluator["extension"]
            or evaluator["extension"] is not None and evaluator["extension"] not in extensions):
        raise ValueError("Evaluation lost its registered runtime owner")
    _validate_observation_context(job.get("observation_context"))
    declarations = job.get("declarations")
    kind = request.get("kind")
    fields = {"quantities", "questions", "measurement_requests"}
    if kind == "interpretation":
        fields.add("coordinates")
    if not isinstance(declarations, dict) or set(declarations) != fields:
        raise ValueError("Saved evaluation lost its resolved request declarations")
    if kind in {"group_fit", "quantity_difference"} and request.get("fit_risk") not in ("rows", "equal_groups"):
        raise ValueError("Saved evaluation lost its frozen fit risk")
    if kind == "interpretation" and (request.get("coordinates") != declarations["coordinates"]
            or not isinstance(request["coordinates"], dict)):
        raise ValueError("Saved interpretation lost its frozen public coordinate meaning")
    if kind in {"quantity", "quantity_difference", "interval", "measurement"}:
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
    fit_observations = result.get("fit_observations")
    has_profile_fit = job["method"] in {"likelihood_profiler", "replicate_uncertainty"} and any(
        row.get("fit_artifact") for row in result["results"]
    )
    if has_profile_fit:
        if (not isinstance(fit_observations, dict)
                or fit_observations.get("sample_ids") != job["observation_context"]["available_rows"]["train"]["sample_ids"]
                or value_digest(fit_observations) != job.get("fit_observations_sha256")):
            raise ValueError("Fit diagnostics lost their frozen original Train observations")
    elif fit_observations is not None:
        raise ValueError("Evaluation included Train readings without a saved profile fit")
    targets = result.get("request_subjects")
    if (not isinstance(targets, dict) or not isinstance(job.get("subject_sha256s"), dict)
            or {name: value_digest(record) for name, record in targets.items()} != job["subject_sha256s"]):
        raise ValueError("Evaluation targets differ from the frozen request subjects")
    for record in records:
        _validate_evaluation_subject(record)
    _validate_inference_conditions(result, job)
    _validate_math_references(result, source.parent)
    _validate_fit_subjects(result, source.parent)
    if request["kind"] in {"quantity", "interval"}:
        from ..question_results import evaluation_answers

        if result.get("fit_requirement_requests", []) != job.get("fit_requirement_requests", []):
            raise ValueError("Saved fitted-subject requirements differ from their frozen analysis job")
        if result.get("answers") != evaluation_answers(result, targets):
            raise ValueError("Saved answers differ from their frozen requests, subjects or evidence")
    if result["method"] == "interpretation":
        from .backends.interpretation import answer_targets, saved_answers

        if (not isinstance(job.get("answer_requests"), list)
                or result.get("answers") != saved_answers(result, job["answer_requests"], answer_targets(targets.values(), result["options"]))):
            raise ValueError("Saved interpretation answers differ from their frozen requests, subjects or evidence")
    kind = result.get("result_kind")
    if kind == "quantity.values/v1":
        from ..question_results import _validate_quantity_result

        _validate_quantity_result(result, job)
    elif kind == "measurement.design/v2":
        from ..measurement_design import _validate_measurement_result

        _validate_measurement_result(result)
    elif kind == "quantity.difference/v1":
        from .backends.paired_uncertainty import validate_saved

        validate_saved(result, job, source.parent)
    elif kind == "group.fit/v1":
        from .backends.group_fit import validate_saved

        validate_saved(result, job)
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


def _interrupted_evaluation(directory, reason, *, outcome="failed"):
    progress = directory / "progress.json"
    partial = read_json(progress) if progress.is_file() else {}
    if partial.get("method_variant") == "latent_eiv_known_covariance":
        from .backends.eiv_profiles import finish_progress

        return finish_progress(partial, directory, failure=reason)
    if partial.get("result_kind") == "evidence.bootstrap/v1":
        from .backends.replicate_uncertainty import finish_progress

        return finish_progress(partial, reason, outcome=outcome)
    if partial.get("result_kind") == "quantity.difference/v1":
        from .backends.paired_uncertainty import finish_progress

        return finish_progress(partial, read_json(directory / "job.json")["options"], failure=reason)
    if partial.get("result_kind") == "group.fit/v1":
        from .backends.group_fit import finish_progress

        return finish_progress(partial, reason)
    for item in partial.get("results", []):
        item.update(outcome="unavailable", reason=reason)
        if item.get("status") == "running":
            item["status"] = "interrupted"
        for draw in item.get("draws", []):
            if draw.get("status") == "running":
                draw.update(status="interrupted", reason=reason)
        if "questions" in item:
            item["questions"] = []
    return {**partial, "outcome": outcome, "reason": reason, "results": partial.get("results", [])}


def evaluate_equations(study_dir, request, *, run_dir):
    """Explicit optional analysis; imports no search libraries and never chooses/refits source candidates."""
    if isinstance(request, (str, Path)):
        from decimal import Decimal

        from ..formula import _decimal_data, formula_math_options

        loaded = read_json(request, parse_float=Decimal)
        if isinstance(loaded, dict) and loaded.get("kind") == "interpretation":
            request = formula_math_options(loaded)
            if "rational_interval" in loaded:
                request["rational_interval"] = _decimal_data(loaded["rational_interval"], exact=True)
            if "math" in loaded:
                request["math"] = formula_math_options(loaded["math"])
        else:
            request = _decimal_data(loaded)
    with open_evaluation_study(study_dir, request) as (context, records, _, arrays, catalog, study_fingerprint):
        method, options, declarations, request = resolve_evaluation_request(context, records, request, catalog=catalog)
        backend_module, axis, _, extension = evaluation_method(method)
        if context["config"].get("fit_risk") == "equal_groups" and method in {
            "likelihood_profiler", "replicate_uncertainty", "measurement_design",
        }:
            raise ValueError("This refitting analysis does not support the declared fit_risk=equal_groups")
        context = {**context, **declarations}
        targets = _evaluation_targets(records, options, declarations, method)
        observations = _observation_context(context, arrays)
        fit_observations = (_fit_observations(context, arrays)
                            if method in {"likelihood_profiler", "replicate_uncertainty"} else None)
        pending = {}
        if method == "interpretation":
            from .backends.interpretation import answer_requests

            with unit_policy(context):
                pending["answer_requests"] = answer_requests(context, options)
        elif method == "likelihood_profiler":
            from .backends.interpretation import fit_requirement_requests

            pending["fit_requirement_requests"] = fit_requirement_requests(context)
    seconds = options.get("max_wall_seconds", 120)
    if type(seconds) not in (int, float) or not np.isfinite(seconds) or not 0 < seconds <= 3600:
        raise ValueError("Evaluation wall budget must be finite and in (0,3600]")
    directory = new_directory(run_dir)
    if method == "replicate_uncertainty":
        from .backends.replicate_uncertainty import scheduled_result

        # Keep the full intended experiment even if the worker never starts.
        write_json(directory / "progress.json", scheduled_result(context, records, options))
    elif method == "measurement_design":
        from ..measurement_design import scheduled_result

        write_json(directory / "progress.json", scheduled_result(context, records, options))
    elif method == "quantities":
        from ..question_results import scheduled_result

        write_json(directory / "progress.json", scheduled_result(context, records, options))
    elif method == "likelihood_profiler" and ((context.get("observation_model") or {}).get("errors") or {}).get("kind") == "gaussian_eiv":
        from .backends.eiv_profiles import scheduled_result

        write_json(directory / "progress.json", scheduled_result(context, records, options))
    elif method == "paired_uncertainty":
        from .backends.paired_uncertainty import scheduled_result

        write_json(directory / "progress.json", scheduled_result({**context, "observation_context": observations}, options))
    elif method == "group_fit":
        from .backends.group_fit import scheduled_result

        write_json(directory / "progress.json", scheduled_result({**context, "observation_context": observations}, options))
    from ..domains import runtime_extensions

    job = write_json(
        directory / "job.json",
        {
            "schema_version": EVALUATION_SCHEMA,
            "runtime_extensions": runtime_extensions(),
            "request_sha256": value_digest(request),
            "subject_sha256s": {record["id"]: value_digest(record) for record in targets},
            "quantity_context": {"variables": context["variables"], "target": context["target"]},
            "constraint_application": deepcopy(context["constraint_application"]),
            "observation_context": observations,
            **({"fit_observations_sha256": value_digest(fit_observations)} if fit_observations is not None else {}),
            "study": str(Path(study_dir).resolve()),
            "study_sha256": study_fingerprint,
            "request": request,
            "declarations": declarations,
            "method": method,
            "directory": str(directory),
            "options": options,
            "axis": axis,
            "evaluator": {"module": backend_module, "extension": extension},
            **pending,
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
                write_json(directory / "result.json", _interrupted_evaluation(directory, "worker timeout"))
    result = (
        read_json(directory / "result.json")
        if (directory / "result.json").is_file()
        else {"outcome": "failed", "reason": f"Worker exit {process.returncode}; see worker.log", "results": []}
    )
    if "result_kind" not in result and (directory / "progress.json").is_file():
        failure = result.get("reason", "Worker ended before completing its planned analysis")
        result = _interrupted_evaluation(directory, failure, outcome=result.get("outcome", "failed"))
    result.update(
        {
            "schema_version": EVALUATION_SCHEMA,
            "method": method,
            "request": request,
            "request_sha256": value_digest(request),
            "job_sha256": digest(job),
            "axis": axis,
            "evaluator": {"module": backend_module, "extension": extension},
            "constraint_application": deepcopy(context["constraint_application"]),
            "observation_context": observations,
            "study_sha256": study_fingerprint,
            "options": options,
            "runtime_image": os.getenv("SYMBOLIC_CONTAINER_IMAGE_ID"),
            "worker_exit_code": process.returncode,
            "wall_seconds": time.monotonic() - started,
        }
    )
    if fit_observations is not None and any(row.get("fit_artifact") for row in result["results"]):
        result["fit_observations"] = fit_observations
    if "answer_requests" in pending and "answers" not in result:
        from .backends.interpretation import answer_targets, saved_answers

        result["answers"] = saved_answers(result, pending["answer_requests"], answer_targets(targets, options))
    if request["kind"] in {"quantity", "interval"}:
        from ..question_results import evaluation_answers

        if "fit_requirement_requests" in pending:
            result["fit_requirement_requests"] = pending["fit_requirement_requests"]
        result["answers"] = evaluation_answers(result, {record["id"]: record for record in targets})
    write_json(directory / "result.json", _pack_evaluation(result, targets))
    write_json(directory / "manifest.json", {"schema_version": 1, "kind": "equation_evaluation",
        "files": {path.relative_to(directory).as_posix(): digest(path)
                  for path in sorted(directory.rglob("*")) if path.is_file()
                  and path.relative_to(directory).as_posix() != "manifest.json"}})
    return directory
