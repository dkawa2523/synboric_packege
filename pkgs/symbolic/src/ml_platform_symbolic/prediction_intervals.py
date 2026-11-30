"""Split conformal observation intervals for one frozen prediction rule.

Independent rows or exchangeable independent groups only. This never refits a model,
estimates a posterior, or certifies coverage after distribution shift.
"""

import math
import os
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from .data import (
    _snapshot,
    column_to_working,
    confirmed_observation_overlap,
    digest,
    independent_group_column,
    inherited_observation_use,
    input_variables,
    load_prepared_run,
    model_output,
    new_directory,
    observation_access,
    observation_identity as resolve_observation_identity,
    observation_source_scope,
    observed_target,
    overlapping_observations,
    prepared_cohorts,
    public_unit,
    read_json,
    read_observations,
    record_observation_collection,
    replicate_site_column,
    table_cohort,
    validate_observation_cohort,
    validate_observation_labels,
    value_digest,
    write_json,
)
from .domains import observation_bounds, validate_bounds, within_bounds
from .equation_evaluation.api import open_study_evidence
from .execution_views import execution_group
from .hypotheses import MAX_PREDICTION_BYTES, Prediction, load_prediction, require_prediction_purpose, save_prediction
from .metrics import prediction_metrics
from .units import convert_quantity, convert_width, quantity_conversion, unit_policy, validate_unit_mapping

MAX_INTERVAL_METADATA_BYTES = 100_000_000
INTERVAL_SCHEMA = 7
COVERAGE_SCHEMA = 7
COVERAGE_OBSERVATIONS = "coverage_observations.json"


def _observation_units(schema, admission, units):
    inputs = input_variables(schema)
    target, coordinate = admission["target"], admission["coordinate"]
    validate_unit_mapping(units, [target["column"], *(variable["column"] for variable in inputs)])
    for variable in inputs:
        column = variable["column"]
        column_to_working(0.0, schema, variable, units.get(column, public_unit(schema, variable)))
    source_unit = units.get(target["column"], coordinate["source_unit"])
    if source_unit != coordinate["source_unit"]:
        with unit_policy(schema):
            quantity_conversion(source_unit, target.get("unit"), target.get("coordinate_role"))
    return {name: unit for name, unit in units.items() if name != target["column"]}, source_unit


def _observations(frame, schema, admission, units, **kwargs):
    target, coordinate = admission["target"], admission["coordinate"]
    column = target["column"]
    observations = {
        "unit_coordinates": {**schema.get("unit_coordinates", {}), "columns": {column: coordinate}},
        "declared_target_domains": admission["declared_target_domains"],
    }
    return observed_target(
        frame, observations, target, units.get(column, coordinate["source_unit"]),
        gaussian_eiv=admission["gaussian_eiv"], **kwargs,
    )


def _finite_values(values):
    return [float(value) if np.isfinite(value) else None for value in values]


def _interval_bounds(point, width, *, strict=True):
    with np.errstate(over="ignore", invalid="ignore"):
        lower, upper = point - width, point + width
    if strict and (not np.isfinite(lower).all() or not np.isfinite(upper).all()):
        raise ValueError("Prediction interval endpoints are nonfinite in the requested coordinate")
    return lower, upper


def _scores(errors, groups):
    unique, inverse = np.unique(groups, return_inverse=True)
    scores = np.full(len(unique), -np.inf)
    np.maximum.at(scores, inverse, errors)
    return unique, scores


def _calibration_quantile(scores, alpha):
    if (type(alpha) not in (float, int) or not 0 < alpha < 1 or scores.ndim != 1
            or not np.isfinite(scores).all() or (scores < 0).any()):
        raise ValueError("Invalid calibration scores or alpha")
    rank = math.ceil((len(scores) + 1) * (1 - Fraction(str(alpha))))
    return rank, float(np.partition(scores, rank - 1)[rank - 1]) if rank <= len(scores) else None


def _calibration_binding(decision_sha256, cohort, settings, units):
    return {"decision_sha256": decision_sha256, "calibration_sha256": value_digest({
        "table_sha256": cohort["data_sha256"], "identity": cohort["identity"], "settings": settings, "units": units,
    })}


def _calibration_support(record, cohort, access, binding, prepared_final=None):
    model_use = inherited_observation_use([record], cohort)
    if prepared_final is not None:
        overlap = overlapping_observations(cohort, prepared_final)
        if any(overlap.values()):
            model_use.append({"source": "prepared Final cohort", "partition": "final", **overlap})
    prior = _conflicting_use(access, binding)
    if any(confirmed_observation_overlap(item) for item in model_use):
        status, reason = "overlapping_model_observations", "Calibration observations overlap the frozen model or its study observations"
    elif any(item["state"] != "reserved" and confirmed_observation_overlap(item) for item in prior):
        status, reason = "prior_observation_use", "Calibration observations have prior use outside this frozen choice and calibration"
    elif model_use or prior:
        status, reason = "history_unresolved", "Calibration observation identity or prior use could not be resolved"
    elif access["status"] != "read" or not access["reservation"]:
        status, reason = "history_unavailable", "Calibration could not reserve a shared observation history record"
    else:
        status, reason = "supported_by_declaration", "Shared history and frozen model evidence found no conflicting use; scope depends on the declared exchangeability"
    return {"status": status, "reason": reason, "model_overlaps": model_use, "conflicting_prior_use": prior}


def _conflicting_use(access, binding):
    events = access["prior_use"]
    for index, event in enumerate(events):
        if event["partition"] == access["partition"] and event["state"] == "read" and event.get("binding") == binding:
            # An exact replay takes the evidence that preceded the original
            # receipt. Later decisions cannot rewrite that receipt's history.
            return events[:index]
    return events


def _coverage_scope(support, group_column):
    if support["status"] != "supported_by_declaration":
        return "descriptive calibration; independent coverage unestablished"
    return ("simultaneous observations in one new exchangeable independent group" if group_column
            else "marginal new observation")


def calibrate_prediction(
    study_dir,
    decision_dir,
    calibration_csv,
    *,
    run_dir,
    alpha=0.1,
    exchangeability,
    observation_model,
    group_column=None,
    units=None,
    observation_identity=None,
):
    """Atomically publish one complete calibrated point/interval pair."""
    destination = new_directory(run_dir)
    published = []
    try:
        with (ExitStack() as sources,
              tempfile.TemporaryDirectory(prefix="." + destination.name + "-", dir=destination.parent) as temporary):
            staged = Path(temporary) / "interval"
            failure = _calibrate_prediction(study_dir, decision_dir, calibration_csv, run_dir=staged,
                                           alpha=alpha, exchangeability=exchangeability,
                                           observation_model=observation_model, group_column=group_column, units=units,
                                           observation_identity=observation_identity, sources=sources)
            names = []
            if failure is None:
                read_interval_evidence(staged)
                names.extend(("prediction.json", COVERAGE_OBSERVATIONS))
            for name in (*names, "interval.json"):
                os.replace(staged / name, destination / name)
                published.append(destination / name)
    except BaseException:
        for path in reversed(published):
            path.unlink(missing_ok=True)
        if not any(destination.iterdir()):
            destination.rmdir()
        raise
    if failure is not None:
        raise ValueError(f"{failure} (saved in {destination / 'interval.json'})")
    return destination


def _calibrate_prediction(
    study_dir, decision_dir, calibration_csv, *, run_dir, alpha, exchangeability,
    observation_model, group_column, units, observation_identity, sources,
):
    """Use separate calibration observations AFTER a named point choice is frozen."""
    with open_study_evidence(study_dir, verify_sources=True) as (context, records, rows, _):
        pass
    decision_path = Path(decision_dir) / "decision.json"
    decision = read_json(decision_path)
    require_prediction_purpose(context["purpose"])
    require_prediction_purpose(decision.get("purpose"))
    if decision.get("interval_sha256"):
        raise ValueError("Calibration is already assessed; use the original frozen point choice for a new calibration")
    if decision["study_sha256"] != digest(Path(study_dir) / "study.json") or not decision.get("selected_id"):
        raise ValueError("Calibration requires an explicit frozen point choice for this study")
    if digest(decision_path.parent / decision["comparison_path"]) != decision["comparison_sha256"]:
        raise ValueError("Decision evidence changed")
    if (type(alpha) not in (float, int) or not 0 < alpha < 1
            or not isinstance(observation_model, str) or not observation_model.strip()):
        raise ValueError("Declare alpha and the observation/exchangeability assumptions")
    if exchangeability not in {"independent_rows", "exchangeable_groups"}:
        raise ValueError("Only independent rows or independent exchangeable groups are supported")
    validate_observation_labels(context["target"]["column"], group_column)
    _, prepared = load_prepared_run(context["prepared"])
    config = prepared["config"]
    if (config.get("observation_model") or {}).get("site_scope") == "existing_sites":
        raise ValueError("Existing-site evaluation is descriptive; calibration requires exchangeable new sites")
    independent_group = independent_group_column(config)
    site = replicate_site_column(config)
    if exchangeability == "independent_rows" and (group_column or independent_group):
        raise ValueError("Repeated/grouped observations require group calibration, not row exchangeability")
    if exchangeability == "exchangeable_groups" and not group_column:
        raise ValueError("Declare the independent group column")
    if independent_group and group_column != independent_group:
        raise ValueError("Calibration must preserve the prepared independent group column; rows cannot replace groups")
    settings = dict(alpha=alpha, exchangeability=exchangeability,
                    group_column=group_column, observation_model=observation_model)
    plan = decision.get("calibration_plan") or {}
    declaration = plan.get("observation_identity") if observation_identity is None else observation_identity
    declaration = resolve_observation_identity(declaration, context["target"]["column"], group_column, site)
    _calibration_settings(decision, {**settings, "observation_identity": declaration})
    identifiers = list(dict.fromkeys(name for name in ("sample_id", group_column, site) if name))
    required = [v["column"] for v in (*input_variables(prepared), prepared["target"])]
    units = {} if units is None else units
    validate_unit_mapping(units, required)
    snapshot = sources.enter_context(_snapshot(calibration_csv, name="Calibration observation source"))
    calibration_sha256 = snapshot[1]
    identity = read_observations(calibration_csv, identifiers=identifiers, columns=identifiers,
                                 required_columns=required, snapshot=snapshot)
    if not len(identity) or identity.sample_id.duplicated().any():
        raise ValueError("Calibration needs unique nonmissing sample_id")
    # IDs only: never open Final target values to validate calibration separation.
    target = prepared["target"]
    admission = {
        "target": target,
        "coordinate": prepared["unit_coordinates"]["columns"][target["column"]],
        "declared_target_domains": prepared["declared_target_domains"],
        "gaussian_eiv": ((prepared["config"].get("observation_model") or {}).get("errors") or {}).get("kind")
        == "gaussian_eiv",
    }
    cohort = table_cohort(calibration_csv, calibration_sha256, identity, target=context["target"]["column"],
                          partition="calibration", group_column=group_column, site_column=site, declaration=declaration,
                          source_scope=observation_source_scope(prepared, units))
    prepared_observations = prepared_cohorts(prepared)
    for prepared_cohort in prepared_observations:
        overlap = overlapping_observations(cohort, prepared_cohort, same_problem=True)
        if overlap["overlapping_rows"]:
            raise ValueError("Calibration overlaps discovery/Selection/Final sample IDs")
        if overlap["overlapping_groups"]:
            raise ValueError("Calibration groups overlap the prepared problem or have missing labels")
        if overlap["overlapping_sites"]:
            raise ValueError("Calibration sites overlap the prepared problem")
    index = next(i for i, r in enumerate(records) if r["id"] == decision["selected_id"])
    if not rows[index]["eligible"]:
        raise ValueError("Frozen prediction is not eligible")
    if execution_group(records[index]) is not None:
        raise ValueError("A group-bound point rule cannot be calibrated for a new independent row or group")
    directory = new_directory(run_dir)
    point = save_prediction(
        directory / "prediction.json",
        Prediction(records[index], {"decision": decision, "decision_sha256": digest(decision_path),
                                    "observation_admission_sha256": value_digest(admission)}),
    )
    model = load_prediction(point)
    _check_observation_admission(admission, model.schema)
    input_units, source_unit = _observation_units(model.schema, admission, units)
    binding = _calibration_binding(digest(decision_path), cohort, settings, units)
    access = observation_access(cohort, reserve=True, binding=binding,
                                scope_source=prepared["observation_source"])
    frame = read_observations(calibration_csv, identifiers=identifiers, columns=[*identifiers, *required],
                              literal_columns=required, expected=calibration_sha256, snapshot=snapshot)
    if not frame[list(identity.columns)].equals(identity):
        raise ValueError("Calibration observations changed after the point rule was frozen")
    record_observation_collection(
        access, cohort, frame, model.schema, {**input_units, target["column"]: source_unit})

    def unavailable(reason, **details):
        point.unlink()
        write_json(directory / "interval.json", {
            "kind": "split_conformal_observation_interval", "schema_version": INTERVAL_SCHEMA,
            "status": "unavailable", "reason": reason, **settings,
            "candidate_id": decision["selected_id"], "decision_sha256": digest(decision_path),
            "observation_admission": admission, "observation_cohort": cohort, "exposure": access,
            **details,
        }, max_bytes=MAX_INTERVAL_METADATA_BYTES)
        return reason

    groups = frame[group_column].astype(str).to_numpy() if group_column else frame.sample_id.astype(str).to_numpy()
    inputs = input_variables(model.schema)
    evaluated = model.evaluate_rows(frame, units=input_units, output_unit=target.get("unit"))
    prediction = evaluated.working_prediction.to_numpy(float)
    observation_error = None
    try:
        y, admitted, reasons = _observations(frame, model.schema, admission, units,
                                             scope="Calibration", include_reasons=True)
    except ValueError as exc:
        observation_error = str(exc)
        y, admitted, reasons = _observations(frame, model.schema, admission, units,
                                             allow_invalid=True, include_reasons=True)
    with np.errstate(over="ignore", invalid="ignore"):
        errors = abs(y - prediction)
    if not admitted.all() or not np.isfinite(errors).all():
        invalid_predictions = [{
            "sample_id": frame.sample_id.iloc[index], "group": groups[index],
            "inputs": {variable["column"]: frame[variable["column"]].iloc[index] for variable in inputs},
            "observed_source": frame[target["column"]].iloc[index],
            "working_prediction": float(prediction[index]) if np.isfinite(prediction[index]) else None,
            "reason": evaluated.invalid_reason.iloc[index] or "calibration_residual_unrepresentable",
        } for index in np.flatnonzero(~np.isfinite(prediction) | (admitted & ~np.isfinite(errors)))]
        invalid_observations = [{
            "sample_id": frame.sample_id.iloc[index], "source_value": frame[target["column"]].iloc[index],
            "working_value": float(y[index]) if np.isfinite(y[index]) else None, "reason": reasons[index],
        } for index in np.flatnonzero(~admitted)]
        return unavailable(
            observation_error or "Calibration contains invalid point predictions or unrepresentable residuals",
            n_rows=len(frame), n_calibration_units=len(set(groups)), invalid_observations=invalid_observations,
            invalid_predictions=invalid_predictions, observed_source_unit=source_unit,
            source_input_units={v["column"]: input_units.get(v["column"], public_unit(model.schema, v)) for v in inputs},
        )
    prepared_final = next((item for item in prepared_observations if item["partition"] == "final"), None)
    support = _calibration_support(model.record, cohort, access, binding, prepared_final)
    score_ids, scores = _scores(errors, groups)
    rank, quantile = _calibration_quantile(scores, alpha)
    score_evidence = {"calibration_unit_ids": score_ids.tolist(), "calibration_scores": scores.tolist(),
                      "rank": rank, "n_calibration_units": len(scores), "n_rows": len(frame)}
    if quantile is None:
        return unavailable(
            "Too few independent calibration units for a finite interval at requested alpha", **score_evidence,
        )
    interval_path = write_json(
        directory / "interval.json",
        {
            "schema_version": INTERVAL_SCHEMA,
            "kind": "split_conformal_observation_interval",
            **settings,
            "quantile": quantile,
            "unit": model.schema["target"].get("unit"),
            "calibration_csv": str(Path(calibration_csv).resolve()),
            "calibration_sha256": calibration_sha256,
            "observation_cohort": cohort,
            "input_units": units,
            "observation_admission": admission,
            "exposure": access,
            "calibration_support": support,
            "calibration_ids": frame.sample_id.astype(str).tolist(),
            # Train and Selection identities already travel with the point rule.
            "prepared_final": prepared_final,
            "calibration_groups": groups.tolist(),
            **({"calibration_sites": frame[site].tolist()} if site and site != group_column else {}),
            **score_evidence,
            "decision_sha256": digest(decision_path),
            "candidate_id": decision["selected_id"],
            "study_sha256": decision["study_sha256"],
            "prediction_sha256": digest(point),
            "selection_status": decision["status"],
            "coverage_scope": _coverage_scope(support, group_column),
            "limits": (
                "Requires exchangeability with calibration; coverage is marginal over calibration and future sampling. "
                "No nominal coverage guarantee conditional on acceptance by observed interval width. "
                "No OOD, conditional, coefficient/posterior, mechanism or full-search coverage guarantee"
            ),
        }, max_bytes=MAX_INTERVAL_METADATA_BYTES,
    )
    write_json(directory / COVERAGE_OBSERVATIONS, {"interval_sha256": digest(interval_path), "observations": []})
    return None


@dataclass
class PredictionInterval:
    model: object
    metadata: dict

    @property
    def working_width(self):
        with unit_policy(self.model.schema):
            return convert_width(self.metadata["quantile"], self.metadata["unit"], self.model.schema["target"].get("unit"))

    def predict(self, frame, *, units=None, output_unit=None):
        point = self.model.predict(frame, units=units, output_unit=output_unit)
        width = model_output(self.working_width, self.model.schema, output_unit, difference=True)
        lower, upper = _interval_bounds(point, width)
        return point, lower, upper

    def evaluate_rows(self, frame, *, units=None, output_unit=None):
        """Keep invalid point rows; finite bounds do not establish new-data coverage."""
        rows = self.model.evaluate_rows(frame, units=units, output_unit=output_unit)
        width = model_output(self.working_width, self.model.schema, output_unit, difference=True)
        lower, upper = _interval_bounds(rows.prediction.to_numpy(), width, strict=False)
        point_valid = rows.valid.to_numpy(bool)
        finite = np.isfinite(lower) & np.isfinite(upper)
        rows["lower"], rows["upper"] = lower, upper
        rows["interval_valid"] = pd.array([bool(finite[i]) if point_valid[i] else None
                                           for i in range(len(rows))], dtype="boolean")
        rows.loc[point_valid & ~finite, "invalid_reason"] = "interval_endpoints_unrepresentable"
        rows["valid"] = point_valid & finite
        return rows


def _calibration_settings(decision, metadata):
    plan = decision.get("calibration_plan")
    keys = ("alpha", "exchangeability", "group_column", "observation_model",
            *(["observation_identity"] if plan and "observation_identity" in plan else []))
    if plan is not None and any(metadata.get(key) != plan[key] for key in keys):
        raise ValueError("Calibration settings differ from the policy frozen before calibration")


def _coverage_conditions(schema, conditions):
    if not isinstance(conditions, dict) or set(conditions) - {"strata", "regions"}:
        raise ValueError("Coverage conditions are strata columns and public-coordinate regions")
    strata = conditions.get("strata", [])
    if (not isinstance(strata, list) or any(not isinstance(column, str) for column in strata)
            or len(set(strata)) != len(strata)):
        raise ValueError("Coverage strata must be unique column names")
    validate_observation_labels(schema["target"]["column"], *strata)
    regions = conditions.get("regions", {})
    inputs = {variable["column"] for variable in input_variables(schema)}
    if not isinstance(regions, dict):
        raise ValueError("Coverage regions must be named public input bounds")
    for name, bounds in regions.items():
        if not isinstance(name, str) or not name.strip() or not isinstance(bounds, dict) or set(bounds) - inputs:
            raise ValueError("Coverage regions use declared public input columns")
        for limits in bounds.values():
            observation_bounds(limits)
    return strata, regions


def _coverage_array(values, n_rows):
    if (not isinstance(values, list) or len(values) != n_rows
            or any(v is not None and (type(v) not in (float, int) or not math.isfinite(v)) for v in values)):
        raise ValueError("Coverage rows must contain aligned finite values or nulls")
    return np.asarray(values, dtype=float)


def _coverage_summary(rows, conditions, schema, admission, group_column, half_width):
    if type(half_width) not in (int, float) or not math.isfinite(half_width) or half_width < 0:
        raise ValueError("Coverage must use a finite calibrated working half-width")
    strata, regions = _coverage_conditions(schema, conditions)
    sample_ids, groups = rows["sample_id"], rows["group"]
    n_rows = len(sample_ids)
    if (not n_rows or not isinstance(rows["strata"], dict) or set(rows["strata"]) != set(strata)
            or any(not isinstance(labels, list) or len(labels) != n_rows
                   or any(type(label) is not str or not label.strip() for label in labels)
                   for labels in (sample_ids, groups, *rows["strata"].values()))
            or len(set(sample_ids)) != n_rows or not group_column and sample_ids != groups):
        raise ValueError("Coverage rows, declared groups and stratum labels must align")
    input_units = {v["column"]: public_unit(schema, v) for v in input_variables(schema)}
    if not isinstance(rows["inputs"], dict) or set(rows["inputs"]) != set(input_units) or rows["input_units"] != input_units:
        raise ValueError("Coverage rows must retain their public input coordinates")
    public_inputs = {name: _coverage_array(values, n_rows) for name, values in rows["inputs"].items()}
    original_inputs, original_units = rows["input_source"], rows["input_source_units"]
    if (not isinstance(original_inputs, dict) or set(original_inputs) != set(input_units)
            or not isinstance(original_units, dict) or set(original_units) != set(input_units)
            or any(not isinstance(values, list) or len(values) != n_rows
                   or any(type(value) is not str for value in values) for values in original_inputs.values())):
        raise ValueError("Coverage must preserve the original input readings and their units")
    validate_unit_mapping(original_units, input_units)
    with unit_policy(schema):
        for variable in input_variables(schema):
            name = variable["column"]
            converted = convert_quantity(original_inputs[name], original_units[name], input_units[name],
                                         variable.get("coordinate_role"), allow_invalid=True)
            if rows["inputs"][name] != _finite_values(converted):
                raise ValueError("Coverage public coordinates differ from the original input readings")
    target = admission["target"]
    source = rows["observed_source"]
    source_unit = rows["observed_source_unit"]
    validate_unit_mapping({target["column"]: source_unit}, [target["column"]])
    if (not isinstance(source, list) or len(source) != n_rows
            or any(type(value) is not str for value in source) or rows["unit"] != target.get("unit")
            or rows["coordinates"] != "working target; inputs in frozen public coordinates"):
        raise ValueError("Coverage observed source values and units differ from their saved coordinate")
    y, observed_valid, observed_reasons = _observations(
        pd.DataFrame({target["column"]: source}), schema, admission, {target["column"]: source_unit},
        allow_invalid=True, include_reasons=True,
    )
    point = _coverage_array(rows["prediction"], n_rows)
    if (np.isfinite(point) & ~within_bounds(point, schema["target"].get("domain"))).any():
        raise ValueError("Coverage prediction violates the frozen target domain")
    low, high = _interval_bounds(point, half_width, strict=False)
    point_valid = np.isfinite(point)
    interval_valid = np.isfinite(low) & np.isfinite(high)
    valid = observed_valid & point_valid & interval_valid
    covered = valid & (low <= y) & (y <= high)
    if (rows["observed"] != _finite_values(y) or rows["lower"] != _finite_values(low)
            or rows["upper"] != _finite_values(high)
            or rows["observation_valid"] != observed_valid.tolist()
            or rows["observation_invalid_reason"] != observed_reasons.tolist()
            or rows["valid"] != valid.tolist() or rows["covered"] != np.where(observed_valid, covered, None).tolist()
            or any(type(value) is not bool for value in (*rows["observation_valid"], *rows["valid"]))
            or any(value is not None and type(value) is not bool for value in rows["covered"])):
        raise ValueError("Coverage row masks, observed values or endpoints contradict their frozen evidence")
    reasons = rows["prediction_invalid_reason"]
    if (not isinstance(reasons, list) or len(reasons) != n_rows
            or any((reason != (None if interval else "interval_endpoints_unrepresentable")) if finite else
                   reason not in {
                       "outside_declared_input_domain", "outside_declared_execution_input_domain",
                       "input_domain_membership_unresolved", "input_coordinate_unrepresentable",
                       "input_chart_cannot_preserve_source",
                       "frozen_prediction_view_undefined_or_unrepresentable", "outside_declared_target_domain",
                   } for finite, interval, reason in zip(point_valid, interval_valid, reasons, strict=True))):
        raise ValueError("Coverage prediction invalidity contradicts the saved row masks")
    with np.errstate(over="ignore"):
        full_width = float(np.multiply(half_width, 2.0))
    sample_ids = np.asarray(sample_ids, dtype=str)
    _, group_codes = np.unique(groups, return_inverse=True)

    def rows_by_label(labels):
        positions = {}
        for position, label in enumerate(labels):
            positions.setdefault(label, []).append(position)
        return sorted(positions.items())

    def summarize(indices, *, kind, name, declaration=None):
        count = len(indices)
        units, inverse = np.unique(group_codes[indices], return_inverse=True)
        unit_coverage = np.ones(len(units), dtype=bool)
        covered_rows = covered[indices]
        np.logical_and.at(unit_coverage, inverse, covered_rows)
        invalid_observations = ~observed_valid[indices]
        valid_rows = valid[indices]
        applicable = count > 0 and not invalid_observations.any()
        return {"kind": kind, "name": name, "declaration": declaration, "n_rows": count,
                "n_independent_units": len(units), "n_valid": int(valid_rows.sum()),
                "row_coverage": float(covered_rows.mean()) if applicable else None,
                "unit_coverage": float(unit_coverage.mean()) if applicable else None,
                "mean_width": full_width if count and np.isfinite(full_width) else None,
                "sample_ids": sample_ids[indices].tolist(),
                "uncovered_ids": sample_ids[indices][~covered_rows & ~invalid_observations].tolist(),
                "invalid_ids": sample_ids[indices][~valid_rows].tolist(),
                "invalid_observation_ids": sample_ids[indices][invalid_observations].tolist(),
                "coverage_reason": (
                    "Some requested observations do not meet the frozen observation admission rule"
                    if invalid_observations.any() else None
                ),
                "meaning": "Descriptive audit within the declared subset; no conditional nominal-coverage guarantee"}

    subsets = []
    if group_column:
        subsets.extend(summarize(indices, kind="group", name=value) for value, indices in rows_by_label(groups))
    for column in strata:
        subsets.extend(summarize(indices, kind="stratum", name=f"{column}={value}",
                                 declaration={"column": column, "value": value})
                       for value, indices in rows_by_label(rows["strata"][column]))
    from .coordinates import observation_region_mask

    readings = np.empty((n_rows, 0), dtype=str) if not input_units else np.column_stack(
        [original_inputs[column] for column in input_units],
    )
    for name, bounds in regions.items():
        usable = np.ones(n_rows, dtype=bool)
        for column in bounds:
            usable &= np.isfinite(public_inputs[column])
        mask = usable.copy()
        mask[usable] = observation_region_mask(readings[usable], schema, bounds, supplied=original_units)
        subsets.append(summarize(np.flatnonzero(mask), kind="region", name=name, declaration={
            "bounds": bounds, "units": {column: input_units[column] for column in bounds},
        }))
    overall = summarize(np.arange(n_rows), kind="all", name="all")
    return {**{key: value for key, value in overall.items()
               if key not in {"kind", "name", "declaration", "sample_ids", "meaning"}},
            "subsets": subsets, "rmse": prediction_metrics(y, point, valid=valid)["rmse"],
            "width_reason": None if np.isfinite(full_width) else "Full interval width outside representable coordinate"}


def _audit_scope(summary, independence, calibration_scope):
    if summary["coverage_reason"]:
        return "coverage unavailable for the requested observations"
    return calibration_scope if independence else "descriptive audit; independent evaluation unestablished"


def coverage_observation_use(coverage, interval_sha256, *, calibration=None, schema=None):
    """Keep the labelled cohort already read by this one completed coverage audit."""
    if coverage.get("kind") != "heldout_interval_coverage" or coverage.get("schema_version") != COVERAGE_SCHEMA:
        raise ValueError("Unsupported interval coverage evidence; generate a current audit")
    if coverage.get("interval_sha256") != interval_sha256:
        raise ValueError("Coverage belongs to another calibration")
    cohort, exposure = coverage["observation_cohort"], coverage["exposure"]
    validate_observation_cohort(cohort)
    rows = coverage["rows"]
    sites = rows["group"] if cohort["site_column"] and cohort["site_column"] == cohort["group_column"] else rows.get("site", [])
    if (exposure.get("status") not in {"read", "read_only_or_missing"}
            or exposure.get("partition") != "interval_audit" or cohort.get("partition") != "interval_audit"
            or exposure.get("cohort_sha256") != value_digest(cohort)
            or cohort.get("data_sha256") != coverage["evaluation_sha256"]
            or cohort.get("sample_ids") != sorted(rows["sample_id"])
            or cohort.get("groups") != (sorted(set(rows["group"])) if cohort.get("group_column") else [])
            or cohort["sites"] != sorted(set(sites))):
        raise ValueError("Coverage labelled cohort differs from its saved observation read")
    saved_schema, admission = coverage["schema"], coverage["observation_admission"]
    if (schema is not None and saved_schema != schema
            or cohort["target"] != saved_schema["target"]["column"] or coverage["unit"] != rows["unit"]):
        raise ValueError("Coverage evidence differs from the frozen prediction schema")
    _check_observation_admission(admission, saved_schema)
    summary = _coverage_summary(rows, coverage["conditions"], saved_schema, admission,
                                cohort["group_column"], coverage["half_width"])
    if any(coverage.get(key) != expected for key, expected in summary.items()):
        raise ValueError("Coverage summary contradicts its saved observation rows")
    if calibration is not None:
        binding = {"interval_sha256": interval_sha256, "evaluation_sha256": coverage["evaluation_sha256"],
                   "request_sha256": value_digest({"units": coverage["source_units"], "conditions": coverage["conditions"],
                                                   "identity": cohort["identity"]})}
        prior = _conflicting_use(exposure, binding)
        independence = coverage["audit_independence"]
        all_prior = independence["conflicting_prior_use"]
        independent = exposure["status"] == "read" and not all_prior
        _, source_unit = _observation_units(saved_schema, admission, coverage["source_units"])
        if (calibration["quantile"] != coverage["half_width"] or calibration["group_column"] != cohort["group_column"]
                or calibration["observation_cohort"].get("site_column") != cohort.get("site_column")
                or calibration["observation_admission"] != admission or source_unit != rows["observed_source_unit"]
                or calibration["observation_model"] != coverage["observation_model"]
                or calibration["calibration_support"] != coverage["calibration_support"]
                or calibration["candidate_id"] != coverage["candidate_id"] or calibration["limits"] != coverage["limits"]
                or all_prior[:len(prior)] != prior
                or independence["status"] != ("supported_by_declaration" if independent else "unestablished")
                or coverage["coverage_scope"] != _audit_scope(summary, independent, calibration["coverage_scope"])):
            raise ValueError("Coverage scope or evidence differs from its frozen calibration and observation use")
    return {"observation_cohort": cohort, "cohort_sha256": exposure["cohort_sha256"]}


def read_coverage_observation_use(interval_dir, interval_sha256):
    path = Path(interval_dir) / COVERAGE_OBSERVATIONS
    if not path.is_file():
        raise ValueError("Prediction interval is missing required coverage observations")
    if path.is_symlink() or path.stat().st_size > MAX_INTERVAL_METADATA_BYTES:
        raise ValueError("Interval coverage observations exceed their owned data boundary")
    saved = read_json(path)
    if (not isinstance(saved, dict) or set(saved) != {"interval_sha256", "observations"}
            or saved["interval_sha256"] != interval_sha256
            or not isinstance(saved["observations"], list)):
        raise ValueError("Saved coverage observations differ from their frozen calibration or cohort")
    for item in saved["observations"]:
        if not isinstance(item, dict) or set(item) != {"observation_cohort", "cohort_sha256"}:
            raise ValueError("Saved coverage observations differ from their frozen calibration or cohort")
        cohort = item["observation_cohort"]
        try:
            validate_observation_cohort(cohort)
        except ValueError as exc:
            raise ValueError("Saved coverage observations differ from their frozen calibration or cohort") from exc
        if cohort["partition"] != "interval_audit" or value_digest(cohort) != item["cohort_sha256"]:
            raise ValueError("Saved coverage observations differ from their frozen calibration or cohort")
    if len({item["cohort_sha256"] for item in saved["observations"]}) != len(saved["observations"]):
        raise ValueError("Saved coverage observations repeat the same cohort")
    return saved["observations"]


def _check_calibration_scores(metadata):
    ids = metadata["calibration_ids"]
    groups = metadata["calibration_groups"]
    score_ids = metadata["calibration_unit_ids"]
    scores = metadata["calibration_scores"]
    grouped = metadata["group_column"] is not None
    if (any(not isinstance(seq, list) or any(type(item) is not str or not item for item in seq)
            for seq in (ids, groups, score_ids))
            or len(set(ids)) != len(ids) or len(ids) != len(groups)
            or (not grouped and ids != groups) or score_ids != sorted(set(groups))
            or not isinstance(scores, list) or any(type(score) not in (float, int) for score in scores)
            or len(score_ids) != len(scores) or type(metadata["n_calibration_units"]) is not int
            or metadata["n_calibration_units"] != len(scores)
            or type(metadata["n_rows"]) is not int or metadata["n_rows"] != len(ids)
            or metadata["exchangeability"] != ("exchangeable_groups" if grouped else "independent_rows")):
        raise ValueError("Calibration score units or counts differ from saved rows and groups")
    rank, quantile = _calibration_quantile(np.asarray(scores, dtype=float), metadata["alpha"])
    if quantile is None:
        raise ValueError("Too few independent calibration units for a finite interval at requested alpha")
    if type(metadata["rank"]) is not int or metadata["rank"] != rank or metadata["quantile"] != quantile:
        raise ValueError("Calibration rank or width differs from the saved order statistic")


def _check_observation_admission(admission, schema):
    target, coordinate = admission["target"], admission["coordinate"]
    if (type(admission["gaussian_eiv"]) is not bool
            or any(target.get(key) != schema["target"].get(key) for key in ("column", "unit", "coordinate_role"))
            or coordinate["problem_unit"] != target.get("unit")
            or coordinate.get("coordinate_role") != target.get("coordinate_role")):
        raise ValueError("Calibration observation target differs from its frozen working coordinate")
    if target.get("domain") is not None:
        validate_bounds(target["domain"])
    declarations = admission.get("declared_target_domains")
    if (not isinstance(declarations, list)
            or any(not isinstance(item, dict) or set(item) != {"unit", "bounds"}
                   or not isinstance(item["bounds"], list) or len(item["bounds"]) != 2
                   for item in declarations)):
        raise ValueError("Calibration must preserve its originally declared observation domain")
    with unit_policy(schema):
        scale, offset = quantity_conversion(coordinate["source_unit"], coordinate["problem_unit"],
                                            coordinate.get("coordinate_role"))
    saved = (schema.get("unit_coordinates") or {}).get("columns", {}).get(target["column"], {})
    uses_frozen_map = all(coordinate[key] == saved.get(key)
                          for key in ("source_unit", "problem_unit", "scale", "offset"))
    if not uses_frozen_map and (scale != coordinate["scale"] or offset != coordinate["offset"]):
        raise ValueError("Calibration observation target conversion differs from its declared units")


def read_interval_evidence(path, *, decision=None, decision_sha256=None, displayed=None):
    """Read/bind saved evidence without initializing a predictor or scoring a policy.

    The frozen point choice identifies the predictor. An assessed use decision
    additionally names ONE calibration artifact, including its data/assumptions.
    Same predictor (or same width) cannot substitute another calibration.
    """
    directory = Path(path)
    interval_path = directory / "interval.json"
    point_path = directory / "prediction.json"
    if interval_path.is_symlink() or not interval_path.is_file():
        raise ValueError("Prediction interval is missing a regular interval.json")
    size = interval_path.stat().st_size
    if size > MAX_INTERVAL_METADATA_BYTES:
        raise ValueError(f"Interval metadata interval.json has {size} bytes; reader limit is {MAX_INTERVAL_METADATA_BYTES} bytes")
    metadata = read_json(interval_path)
    if metadata.get("kind") != "split_conformal_observation_interval" or metadata.get("schema_version") != INTERVAL_SCHEMA:
        raise ValueError("Unsupported prediction interval")
    if metadata.get("status") == "unavailable":
        raise ValueError(f"Calibration is unavailable: {metadata['reason']}")
    if point_path.is_symlink() or not point_path.is_file():
        raise ValueError("Prediction interval is missing a regular prediction.json")
    size = point_path.stat().st_size
    if size > MAX_PREDICTION_BYTES:
        raise ValueError(f"Calibrated point prediction.json has {size} bytes; reader limit is {MAX_PREDICTION_BYTES} bytes")
    if digest(point_path) != metadata["prediction_sha256"]:
        raise ValueError("Calibrated point rule changed")
    from .hypotheses import read_prediction_evidence

    record, schema, embedded = read_prediction_evidence(point_path)
    if (
        embedded.get("decision_sha256") != metadata["decision_sha256"]
        or record.get("id") != metadata.get("candidate_id")
    ):
        raise ValueError("Interval candidate/decision identity differs")
    frozen_choice = embedded.get("decision")
    if not isinstance(frozen_choice, dict):
        raise ValueError("Calibrated prediction must retain its frozen choice")
    for bound_choice in (frozen_choice, *([decision] if decision is not None else [])):
        require_prediction_purpose(bound_choice.get("purpose"))
        if record["id"] != bound_choice.get("selected_id") or record.get("subject") != bound_choice.get("subject"):
            raise ValueError("Calibration belongs to different candidates/choices or frozen predictor/view")
        if record["kind"] == "explicit" and record["equation"] != bound_choice.get("equation"):
            raise ValueError("Calibrated equation differs from the frozen displayed equation")
        applicability = bound_choice.get("applicability_schema", {})
        if not isinstance(applicability, dict):
            raise ValueError("Calibrated choice applicability must be a frozen schema")
        for key, expected_value in applicability.items():
            if schema.get(key) != expected_value:
                raise ValueError("Calibrated prediction applicability differs from the frozen displayed decision")
    expected = {"observation_cohort", "exposure", "input_units", "exchangeability", "group_column", "observation_model",
                "calibration_support", "coverage_scope", "calibration_sha256", "calibration_ids", "calibration_groups",
                "prepared_final", "observation_admission", "calibration_unit_ids", "calibration_scores",
                "alpha", "unit", "quantile", "rank", "n_calibration_units", "n_rows"}
    if expected - metadata.keys():
        raise ValueError("Current interval must include its calibration observation scope and support")
    if type(metadata["quantile"]) not in (float, int) or metadata["unit"] != schema["target"].get("unit"):
        raise ValueError("Invalid calibrated interval width or working difference unit")
    _check_calibration_scores(metadata)
    admission = metadata["observation_admission"]
    if embedded.get("observation_admission_sha256") != value_digest(admission):
        raise ValueError("Calibration observation admission differs from the frozen point binding")
    _check_observation_admission(admission, schema)
    cohort, access = metadata["observation_cohort"], metadata["exposure"]
    validate_observation_cohort(cohort)
    if metadata["prepared_final"] is not None:
        validate_observation_cohort(metadata["prepared_final"])
    sites = (metadata["calibration_groups"]
             if cohort["site_column"] and cohort["site_column"] == cohort["group_column"]
             else metadata.get("calibration_sites"))
    if cohort.get("site_column"):
        if (not isinstance(sites, list) or len(sites) != metadata["n_rows"]
                or any(type(site) is not str or not site.strip() for site in sites)
                or sorted(set(sites)) != cohort["sites"]
                or len(set(zip(sites, metadata["calibration_groups"], strict=True))) != len(cohort["sites"])):
            raise ValueError("Calibration replicate sites differ from the saved observation cohort")
    elif sites is not None:
        raise ValueError("Calibration has undeclared replicate-site labels")
    declared_settings = {**metadata, "observation_identity": cohort["identity"]}
    _calibration_settings(frozen_choice, declared_settings)
    settings = {key: metadata[key] for key in ("alpha", "exchangeability", "group_column", "observation_model")}
    binding = _calibration_binding(metadata["decision_sha256"], cohort, settings, metadata["input_units"])
    support = _calibration_support(record, cohort, access, binding, metadata["prepared_final"])
    if (cohort["data_sha256"] != metadata["calibration_sha256"]
            or cohort["identity"] != access["observation_identity"]
            or cohort["partition"] != "calibration" or access["partition"] != cohort["partition"]
            or cohort["target"] != schema["target"]["column"] or cohort["group_column"] != metadata["group_column"]
            or cohort["sample_ids"] != sorted(metadata["calibration_ids"])
            or cohort["groups"] != (sorted(set(metadata["calibration_groups"])) if cohort["group_column"] else [])
            or access["cohort_sha256"] != value_digest(cohort)
            or support != metadata["calibration_support"]
            or metadata["coverage_scope"] != _coverage_scope(support, metadata["group_column"])):
        raise ValueError("Calibration observation scope or saved support differs from its evidence")
    fingerprint = digest(interval_path)
    coverage_observations = read_coverage_observation_use(directory, fingerprint)
    if decision is not None:
        choice = decision.get("frozen_choice_sha256", decision_sha256)
        if (
            not choice
            or metadata.get("study_sha256") != decision.get("study_sha256")
            or metadata.get("decision_sha256") != choice
        ):
            raise ValueError("Calibration belongs to different candidates/choices or frozen predictor/view")
        expected = decision.get("interval_sha256")
        if expected is not None and fingerprint != expected:
            raise ValueError("Prediction interval differs from the calibration artifact assessed by this use decision")
        if expected is not None and decision.get("calibration_observation_use") != cohort:
            raise ValueError("Use decision lost its assessed calibration observation identity")
        if decision.get("calibration_plan") and decision.get("status") != "frozen_prediction" and not expected:
            raise ValueError("Calibrated use decision is missing its assessed interval identity")
        _calibration_settings(decision, declared_settings)
    if displayed is not None:
        if displayed.get("artifact_sha256", fingerprint) != fingerprint or any(
            displayed.get(key) != value for key, value in metadata.items()
        ):
            raise ValueError("Displayed interval evidence differs from the packaged calibration")
        heldout = displayed.get("heldout")
        if heldout is not None:
            coverage_observation_use(heldout, fingerprint, calibration=metadata, schema=schema)
    return metadata, {"record": record, "schema": schema, "metadata": embedded,
                      "coverage_observations": coverage_observations}, fingerprint


def load_prediction_interval(path, *, decision=None, decision_sha256=None, displayed=None):
    metadata, point, _ = read_interval_evidence(
        path,
        decision=decision,
        decision_sha256=decision_sha256,
        displayed=displayed,
    )
    return PredictionInterval(Prediction(point["record"], point["metadata"]), metadata)


def audit_prediction_interval(interval_dir, evaluation_csv, *, run_dir, units=None, conditions=None,
                              observation_identity=None):
    """Explicit new-data audit after calibration; reporting consumes this saved result."""
    meta, frozen_point, interval_sha256 = read_interval_evidence(interval_dir)
    try:
        destination = new_directory(run_dir)
    except ValueError as exc:
        raise ValueError(f"Coverage audit run directory must be new: {run_dir}") from exc
    try:
        with ExitStack() as sources:
            return _audit_prediction_interval(
                frozen_point, meta, interval_sha256, evaluation_csv, destination,
                conditions={} if conditions is None else conditions, units={} if units is None else units,
                observation_identity=observation_identity, sources=sources,
            )
    except BaseException:
        if not any(destination.iterdir()):
            destination.rmdir()
        raise


def _audit_prediction_interval(
    frozen_point, meta, interval_sha256, evaluation_csv, destination, *, conditions, units, observation_identity, sources,
):
    model = Prediction(frozen_point["record"], frozen_point["metadata"])
    schema, target = model.schema, model.schema["target"]
    strata, regions = _coverage_conditions(schema, conditions)
    if "regions" in conditions:
        conditions = {**conditions, "regions": {
            name: {column: [str(bound) if isinstance(bound, Decimal) else bound for bound in limits]
                   for column, limits in bounds.items()}
            for name, bounds in regions.items()
        }}
    group, site = meta["group_column"], meta["observation_cohort"].get("site_column")
    inputs, admission = input_variables(schema), meta["observation_admission"]
    input_units, source_unit = _observation_units(schema, admission, units)
    identifiers = list(dict.fromkeys(name for name in ("sample_id", group, site, *strata) if name))
    required = [v["column"] for v in (*inputs, target)]
    snapshot = sources.enter_context(_snapshot(evaluation_csv, name="Coverage observation source"))
    evaluation_sha256 = snapshot[1]
    identity = read_observations(evaluation_csv, identifiers=identifiers, columns=identifiers,
                                 required_columns=required, snapshot=snapshot)
    if not len(identity) or identity.sample_id.duplicated().any():
        raise ValueError("Evaluation needs unique sample IDs")
    cohort = table_cohort(evaluation_csv, evaluation_sha256, identity, target=target["column"],
                          partition="interval_audit", group_column=group, site_column=site, declaration=observation_identity,
                          source_scope=observation_source_scope(schema, {**input_units, target["column"]: source_unit}))
    if confirmed_observation_overlap(overlapping_observations(cohort, meta["observation_cohort"], same_problem=True)):
        raise ValueError("Evaluation is not independent of calibration; sample, group or site IDs overlap")
    known = model.record.get("origin", {}).get("observation_use", [])
    if meta["prepared_final"] is not None:
        known = [*known, meta["prepared_final"]]
    if any(confirmed_observation_overlap(overlapping_observations(cohort, item, same_problem=True)) for item in known):
        raise ValueError("New-data coverage audit overlaps discovery/Selection/previous Final observations")
    binding = {"interval_sha256": interval_sha256, "evaluation_sha256": evaluation_sha256,
               "request_sha256": value_digest({"units": units, "conditions": conditions, "identity": cohort["identity"]})}
    # Sender directories are optional. Use the frozen cohorts and reserve this
    # labelled read in the receiver's shared history.
    access = observation_access(cohort, reserve=True, binding=binding)
    frame = read_observations(evaluation_csv, identifiers=identifiers, columns=[*identifiers, *required],
                              literal_columns=required, expected=evaluation_sha256, snapshot=snapshot)
    if not frame[list(identity.columns)].equals(identity):
        raise ValueError("Coverage observations changed after their audit cohort was frozen")
    record_observation_collection(
        access, cohort, frame, schema, {**input_units, target["column"]: source_unit})
    y, observed_valid, observed_reasons = _observations(frame, schema, admission, units,
                                                        allow_invalid=True, include_reasons=True)
    evaluated = model.evaluate_rows(frame, units=input_units, output_unit=target.get("unit"))
    point = evaluated.working_prediction.to_numpy(float)
    half_width = meta["quantile"]
    low, high = _interval_bounds(point, half_width, strict=False)
    input_labels = {v["column"]: public_unit(schema, v) for v in inputs}
    public_inputs = {}
    with unit_policy(schema):
        for variable in inputs:
            name = variable["column"]
            public = input_labels[name]
            public_inputs[name] = _finite_values(convert_quantity(
                frame[name].to_numpy(copy=False), units.get(name, public), public, variable.get("coordinate_role"), allow_invalid=True,
            ))
    prior = _conflicting_use(access, binding)
    lineage = [("frozen rule or calibration cohort", item) for item in [meta["observation_cohort"], *known]]
    lineage.extend(("packaged interval coverage observations", use["observation_cohort"])
                   for use in frozen_point["coverage_observations"])
    for source, previous in lineage:
        overlap = overlapping_observations(cohort, previous)
        if any(overlap.values()):
            prior = [*prior, {"source": source, "partition": previous["partition"],
                              "state": previous.get("state", "unopened" if previous is meta["prepared_final"] else "read"),
                              "data_sha256": previous["data_sha256"], "split_sha256": previous["split_sha256"],
                              **overlap}]
    independent = access["status"] == "read" and not prior
    point_valid = np.isfinite(point)
    interval_valid = np.isfinite(low) & np.isfinite(high)
    valid = observed_valid & point_valid & interval_valid
    covered = valid & (low <= y) & (y <= high)
    rows = {
        "sample_id": frame.sample_id.tolist(), "group": frame[group if group else "sample_id"].tolist(),
        **({"site": frame[site].tolist()} if site and site != group else {}),
        "strata": {column: frame[column].tolist() for column in strata},
        "inputs": public_inputs, "input_units": input_labels,
        "input_source": {name: frame[name].tolist() for name in input_labels},
        "input_source_units": {name: input_units.get(name, unit) for name, unit in input_labels.items()},
        "observed_source": frame[target["column"]].tolist(), "observed_source_unit": source_unit,
        "observed": _finite_values(y), "prediction": _finite_values(point),
        "lower": _finite_values(low), "upper": _finite_values(high), "observation_valid": observed_valid.tolist(),
        "observation_invalid_reason": observed_reasons.tolist(),
        "prediction_invalid_reason": np.where(
            point_valid, np.where(interval_valid, None, "interval_endpoints_unrepresentable"), evaluated.invalid_reason,
        ).tolist(),
        "valid": valid.tolist(), "covered": np.where(observed_valid, covered, None).tolist(),
        "unit": target.get("unit"), "coordinates": "working target; inputs in frozen public coordinates",
    }
    summary = _coverage_summary(rows, conditions, schema, admission, group, half_width)
    return write_json(destination / "coverage.json", {
        "schema_version": COVERAGE_SCHEMA, "kind": "heldout_interval_coverage",
        "schema": schema, "candidate_id": meta["candidate_id"], "observation_admission": admission,
        "conditions": conditions, "source_units": units, "half_width": half_width, "rows": rows,
        "interval_sha256": interval_sha256, "evaluation_sha256": evaluation_sha256,
        "observation_cohort": cohort, "exposure": access,
        "audit_independence": {"status": "supported_by_declaration" if independent else "unestablished",
                               "scope": "Frozen rule and calibration cohorts, supplied prior coverage use, and local history",
                               "conflicting_prior_use": prior},
        **summary, "unit": target.get("unit"),
        "coverage_scope": _audit_scope(summary, independent, meta["coverage_scope"]),
        "calibration_support": meta["calibration_support"], "limits": meta["limits"],
        "observation_model": meta["observation_model"],
    }, max_bytes=MAX_INTERVAL_METADATA_BYTES)
