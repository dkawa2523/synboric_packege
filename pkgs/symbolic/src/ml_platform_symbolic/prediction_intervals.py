"""Split conformal observation intervals for one frozen prediction rule.

Independent rows or exchangeable independent groups only. This never refits a model,
estimates a posterior, or certifies coverage after distribution shift.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .data import (
    column_to_working,
    digest,
    input_variables,
    model_matrix,
    model_output,
    observation_index,
    public_unit,
    read_json,
    read_observations,
    write_json,
)
from .equation_evaluation.api import load_study, new_directory
from .hypotheses import MAX_PREDICTION_BYTES, Prediction, load_prediction, require_prediction_purpose, save_prediction
from .metrics import prediction_metrics
from .units import convert_width, quantity_conversion, unit_policy

MAX_INTERVAL_METADATA_BYTES = 100_000_000


def _prediction_observations(model, frame, units):
    """Same saved public-coordinate default as inference; observations use that boundary too."""
    schema = model.schema
    variables, target = input_variables(schema), schema["target"]
    columns = {v["column"] for v in [*variables, target]}
    if units is not None and set(units) - columns:
        raise ValueError("Unknown observation-unit columns")
    input_units = None if not units else {k: v for k, v in units.items() if k != target["column"]}
    prediction = model.working_prediction(frame, units=input_units)
    target_unit = (units or {}).get(target["column"], public_unit(schema, target))
    y = column_to_working(frame[target["column"]].to_numpy(float), schema, target, target_unit)
    if not np.isfinite(y).all():
        raise ValueError("Observation values must be finite; no filtering")
    return prediction, y


def _interval_bounds(point, width, *, strict=True):
    with np.errstate(over="ignore", invalid="ignore"):
        lower, upper = point - width, point + width
    if strict and (not np.isfinite(lower).all() or not np.isfinite(upper).all()):
        raise ValueError("Prediction interval endpoints are nonfinite in the requested coordinate")
    return lower, upper


def _scores(errors, groups):
    return np.asarray([np.max(errors[groups == group]) for group in np.unique(groups)])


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
):
    """Atomically publish one complete calibrated point/interval pair."""
    import os
    import tempfile

    destination = Path(run_dir).resolve()
    requested = Path(run_dir)
    if requested.is_symlink() or destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ValueError(f"Output must be new/empty: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="." + destination.name + "-", dir=destination.parent) as temporary:
        staged = Path(temporary) / "interval"
        _calibrate_prediction(study_dir, decision_dir, calibration_csv, run_dir=staged,
                              alpha=alpha, exchangeability=exchangeability,
                              observation_model=observation_model, group_column=group_column, units=units)
        read_interval_evidence(staged)
        removed_empty = False
        if destination.exists():
            if destination.is_symlink() or not destination.is_dir() or any(destination.iterdir()):
                raise ValueError(f"Output changed during calibration: {destination}")
            destination.rmdir()
            removed_empty = True
        try:
            os.replace(staged, destination)
        except BaseException:
            if removed_empty and not destination.exists():
                destination.mkdir()
            raise
    return destination


def _calibrate_prediction(
    study_dir, decision_dir, calibration_csv, *, run_dir, alpha, exchangeability,
    observation_model, group_column=None, units=None,
):
    """Use separate calibration observations AFTER a named point choice is frozen."""
    context, records, rows, _ = load_study(study_dir)
    decision_path = Path(decision_dir) / "decision.json"
    decision = read_json(decision_path)
    require_prediction_purpose(context["purpose"])
    require_prediction_purpose(decision.get("purpose"))
    if decision.get("interval_sha256"):
        raise ValueError("Calibration is already assessed; use the original frozen point choice for a new calibration")
    if decision["study_sha256"] != digest(Path(study_dir) / "study.json") or not decision.get("selected_id"):
        raise ValueError("Calibration requires an explicit frozen point choice for this study")
    if digest(decision["comparison_path"]) != decision["comparison_sha256"]:
        raise ValueError("Decision evidence changed")
    if not 0 < alpha < 1 or not isinstance(observation_model, str) or not observation_model.strip():
        raise ValueError("Declare alpha and the observation/exchangeability assumptions")
    if exchangeability not in {"independent_rows", "exchangeable_groups"}:
        raise ValueError("Only independent rows or independent exchangeable groups are supported")
    if exchangeability == "independent_rows" and (group_column or context.get("group_column")):
        raise ValueError("Repeated/grouped observations require group calibration, not row exchangeability")
    if exchangeability == "exchangeable_groups" and not group_column:
        raise ValueError("Declare the independent group column")
    if context.get("group_column") and group_column != context["group_column"]:
        raise ValueError("Calibration must preserve the prepared independent group column; rows cannot replace groups")
    _calibration_settings(
        decision,
        dict(
            alpha=alpha,
            exchangeability=exchangeability,
            group_column=group_column,
            observation_model=observation_model,
        ),
    )
    calibration_sha256 = digest(calibration_csv)
    frame = read_observations(calibration_csv, identifiers=["sample_id", *([group_column] if group_column else [])])
    if "sample_id" not in frame or frame.sample_id.duplicated().any() or frame.sample_id.isna().any():
        raise ValueError("Calibration needs unique nonmissing sample_id")
    # IDs only: never open Final target values to validate calibration separation.
    prepared = read_json(context["prepared"]["run"])
    identities = observation_index(prepared)
    ids = identities["sample_id"]
    if set(ids) & set(frame.sample_id.astype(str)):
        raise ValueError("Calibration overlaps discovery/Selection/Final sample IDs")
    if group_column:
        known = identities["group"]
        if frame[group_column].isna().any() or set(known) & set(frame[group_column].astype(str)):
            raise ValueError("Calibration groups overlap the prepared problem or have missing labels")
    index = next(i for i, r in enumerate(records) if r["id"] == decision["selected_id"])
    if not rows[index]["eligible"]:
        raise ValueError("Frozen prediction is not eligible")
    directory = new_directory(run_dir)
    point = save_prediction(
        directory / "prediction.json",
        Prediction(records[index], {"decision": decision, "decision_sha256": digest(decision_path)}),
    )
    model = load_prediction(point)
    prediction, y = _prediction_observations(model, frame, units)
    groups = frame[group_column].astype(str).to_numpy() if group_column else frame.sample_id.astype(str).to_numpy()
    with np.errstate(over="ignore", invalid="ignore"):
        errors = abs(y - prediction)
    if not np.isfinite(errors).all():
        raise ValueError("Calibration errors exceed the representable working coordinate")
    scores = _scores(errors, groups)
    rank = int(np.ceil((len(scores) + 1) * (1 - alpha)))
    if rank > len(scores):
        raise ValueError("Too few independent calibration units for a finite interval at requested alpha")
    quantile = float(np.sort(scores)[rank - 1])
    write_json(
        directory / "interval.json",
        {
            "schema_version": 1,
            "kind": "split_conformal_observation_interval",
            "alpha": alpha,
            "quantile": quantile,
            "unit": model.schema["target"].get("unit"),
            "exchangeability": exchangeability,
            "observation_model": observation_model,
            "group_column": group_column,
            "calibration_csv": str(Path(calibration_csv).resolve()),
            "calibration_sha256": calibration_sha256,
            "calibration_ids": frame.sample_id.astype(str).tolist(),
            "prepared_problem_ids": ids.astype(str).tolist(),
            "prepared_problem_groups": known.astype(str).tolist() if group_column else [],
            "calibration_groups": groups.tolist(),
            "calibration_scores": scores.tolist(),
            "rank": rank,
            "n_calibration_units": len(scores),
            "decision_sha256": digest(decision_path),
            "candidate_id": decision["selected_id"],
            "study_sha256": decision["study_sha256"],
            "prediction_sha256": digest(point),
            "selection_status": decision["status"],
            "coverage_scope": "marginal new observation"
            if not group_column
            else "simultaneous observations in one new exchangeable independent group",
            "limits": (
                "Requires exchangeability with calibration; coverage is marginal over calibration and future sampling. "
                "No nominal coverage guarantee conditional on acceptance by observed interval width. "
                "No OOD, conditional, coefficient/posterior, mechanism or full-search coverage guarantee"
            ),
        }, max_bytes=MAX_INTERVAL_METADATA_BYTES,
    )
    pd.DataFrame({"sample_id": frame.sample_id, "group": groups, "absolute_error": errors}).to_csv(
        directory / "calibration_errors.csv", index=False
    )
    if digest(calibration_csv) != calibration_sha256:
        raise ValueError("Calibration observations changed during interval construction")
    return directory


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
    keys = ("alpha", "exchangeability", "group_column", "observation_model")
    if plan is not None and any(metadata.get(key) != plan[key] for key in keys):
        raise ValueError("Calibration settings differ from the policy frozen before calibration")


def read_interval_evidence(path, *, decision=None, decision_sha256=None, displayed=None):
    """Read/bind saved evidence without initializing a predictor or scoring a policy.

    The frozen point choice identifies the predictor. An assessed use decision
    additionally names ONE calibration artifact, including its data/assumptions.
    Same predictor (or same width) cannot substitute another calibration.
    """
    directory = Path(path)
    size = (directory / "interval.json").stat().st_size
    if size > MAX_INTERVAL_METADATA_BYTES:
        raise ValueError(f"Interval metadata interval.json has {size} bytes; reader limit is {MAX_INTERVAL_METADATA_BYTES} bytes")
    metadata = read_json(directory / "interval.json")
    if metadata.get("kind") != "split_conformal_observation_interval" or metadata.get("schema_version") != 1:
        raise ValueError("Unsupported prediction interval")
    point_path = directory / "prediction.json"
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
    if not np.isfinite(metadata["quantile"]) or metadata["quantile"] < 0 or not 0 < metadata["alpha"] < 1:
        raise ValueError("Invalid calibrated interval scale/alpha")
    with unit_policy(schema):
        width = convert_width(metadata["quantile"], metadata["unit"], schema["target"].get("unit"))
    if not np.isfinite(width):
        raise ValueError("Calibrated width conversion is nonfinite")
    fingerprint = digest(directory / "interval.json")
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
        if decision.get("calibration_plan") and decision.get("status") != "frozen_prediction" and not expected:
            raise ValueError("Calibrated use decision is missing its assessed interval identity")
        _calibration_settings(decision, metadata)
    if displayed is not None:
        if displayed.get("artifact_sha256", fingerprint) != fingerprint or any(
            displayed.get(key) != value for key, value in metadata.items()
        ):
            raise ValueError("Displayed interval evidence differs from the packaged calibration")
        heldout = displayed.get("heldout")
        if heldout is not None and (heldout.get("kind") != "heldout_interval_coverage"
                                    or heldout.get("schema_version") != 2):
            raise ValueError("Unsupported interval coverage evidence; generate a current audit")
        if heldout is not None and heldout.get("interval_sha256") != fingerprint:
            raise ValueError("Coverage belongs to another calibration")
    return metadata, {"record": record, "schema": schema, "metadata": embedded}, fingerprint


def load_prediction_interval(path, *, decision=None, decision_sha256=None, displayed=None):
    metadata, _, _ = read_interval_evidence(
        path,
        decision=decision,
        decision_sha256=decision_sha256,
        displayed=displayed,
    )
    return PredictionInterval(load_prediction(Path(path) / "prediction.json"), metadata)


def audit_prediction_interval(interval_dir, evaluation_csv, *, output, units=None, conditions=None):
    """Explicit new-data audit after calibration; reporting consumes this saved result."""
    model = load_prediction_interval(interval_dir)
    meta = model.metadata
    conditions = conditions or {}
    if not isinstance(conditions, dict) or set(conditions) - {"strata", "regions"}:
        raise ValueError("Coverage conditions are strata columns and public-coordinate regions")
    strata = conditions.get("strata", [])
    if (not isinstance(strata, list) or any(not isinstance(column, str) for column in strata)
            or len(set(strata)) != len(strata)):
        raise ValueError("Coverage strata must be unique column names")
    frame = read_observations(
        evaluation_csv, identifiers=list(dict.fromkeys(["sample_id", *strata,
                                                       *([meta["group_column"]] if meta["group_column"] else [])]))
    )
    if "sample_id" not in frame or frame.sample_id.isna().any() or frame.sample_id.duplicated().any():
        raise ValueError("Evaluation needs unique sample IDs")
    if set(frame.sample_id.astype(str)) & set(meta["calibration_ids"]):
        raise ValueError("Evaluation is not independent of calibration")
    if set(frame.sample_id.astype(str)) & set(meta["prepared_problem_ids"]):
        raise ValueError("New-data coverage audit overlaps discovery/Selection/previous Final observations")
    group = meta["group_column"]
    if group and (frame[group].isna().any() or set(frame[group].astype(str)) & set(meta["calibration_groups"])):
        raise ValueError("Evaluation groups overlap calibration")
    if group and set(frame[group].astype(str)) & set(meta["prepared_problem_groups"]):
        raise ValueError("New-data coverage audit overlaps prepared groups")
    schema, target = model.model.schema, model.model.schema["target"]
    inputs = input_variables(schema)
    units = units or {}
    if set(units) - {variable["column"] for variable in [*inputs, target]}:
        raise ValueError("Unknown observation-unit columns")
    with unit_policy(schema):
        X = model_matrix(frame, schema, {k: v for k, v in units.items() if k != target["column"]}, allow_invalid=True)
        point, prediction_valid = model.model.evaluate_working(X)
        y = np.asarray(column_to_working(frame[target["column"]].to_numpy(float), schema, target,
                                        units.get(target["column"], public_unit(schema, target))))
        public_inputs = {}
        for variable in inputs:
            name, public = variable["column"], public_unit(schema, variable)
            a, b = quantity_conversion(units.get(name, public), public, variable.get("coordinate_role"))
            public_inputs[name] = frame[name].to_numpy(float) * a + b
    with np.errstate(over="ignore", invalid="ignore"):
        low, high = point - model.working_width, point + model.working_width
        full_width = float(2 * model.working_width)
    valid = prediction_valid & np.isfinite(y) & np.isfinite(low) & np.isfinite(high)
    covered = valid & (low <= y) & (y <= high)
    groups = frame[group].astype(str).to_numpy() if group else frame.sample_id.astype(str).to_numpy()
    sample_ids = frame.sample_id.astype(str).to_numpy()

    def summarize(mask, *, kind, name, declaration=None):
        count = int(mask.sum())
        independent = np.unique(groups[mask])
        unit_coverage = [bool(covered[mask & (groups == value)].all()) for value in independent]
        return {"kind": kind, "name": name, "declaration": declaration, "n_rows": count,
                "n_independent_units": len(independent), "n_valid": int((valid & mask).sum()),
                "row_coverage": float(covered[mask].mean()) if count else None,
                "unit_coverage": float(np.mean(unit_coverage)) if len(independent) else None,
                "mean_width": full_width if count and np.isfinite(full_width) else None,
                "sample_ids": sample_ids[mask].tolist(), "uncovered_ids": sample_ids[mask & ~covered].tolist(),
                "invalid_ids": sample_ids[mask & ~valid].tolist(),
                "meaning": "Descriptive audit within the declared subset; no conditional nominal-coverage guarantee"}

    subsets = []
    if group:
        subsets.extend(summarize(groups == value, kind="group", name=str(value)) for value in np.unique(groups))
    for column in strata:
        if column not in frame or frame[column].isna().any():
            raise ValueError("Coverage strata require present, nonmissing labels")
        labels = frame[column].astype(str).to_numpy()
        subsets.extend(summarize(labels == value, kind="stratum", name=f"{column}={value}",
                                 declaration={"column": column, "value": str(value)}) for value in np.unique(labels))
    regions = conditions.get("regions", {})
    if not isinstance(regions, dict):
        raise ValueError("Coverage regions must be named public input bounds")
    from .domains import validate_bounds
    for name, bounds in regions.items():
        if not isinstance(name, str) or not isinstance(bounds, dict) or set(bounds) - public_inputs.keys():
            raise ValueError("Coverage regions use declared public input columns")
        mask = np.ones(len(frame), dtype=bool)
        for column, limits in bounds.items():
            validate_bounds(limits)
            values = public_inputs[column]
            mask &= np.isfinite(values)
            if limits[0] is not None:
                mask &= values >= limits[0]
            if limits[1] is not None:
                mask &= values <= limits[1]
        subsets.append(summarize(mask, kind="region", name=name, declaration={
            "bounds": bounds, "units": {v["column"]: public_unit(schema, v) for v in inputs if v["column"] in bounds}}))
    overall = summarize(np.ones(len(frame), dtype=bool), kind="all", name="all")

    def finite(values):
        return [float(value) if np.isfinite(value) else None for value in values]
    return write_json(
        output,
        {
            "schema_version": 2, "kind": "heldout_interval_coverage",
            "schema": schema, "candidate_id": meta.get("candidate_id"),
            "conditions": conditions, "subsets": subsets,
            "rows": {"sample_id": sample_ids.tolist(), "group": groups.tolist(),
                     "inputs": {name: finite(values) for name, values in public_inputs.items()},
                     "input_units": {v["column"]: public_unit(schema, v) for v in inputs},
                     "observed": finite(y), "prediction": finite(point), "lower": finite(low), "upper": finite(high),
                     "valid": valid.tolist(), "covered": covered.tolist(), "unit": target.get("unit"),
                     "coordinates": "working target; inputs in frozen public coordinates"},
            "interval_sha256": digest(Path(interval_dir) / "interval.json"),
            "evaluation_sha256": digest(evaluation_csv),
            "n_rows": len(y),
            "n_independent_units": overall["n_independent_units"], "n_valid": overall["n_valid"],
            "row_coverage": overall["row_coverage"], "unit_coverage": overall["unit_coverage"],
            "uncovered_ids": overall["uncovered_ids"], "invalid_ids": overall["invalid_ids"],
            "mean_width": full_width if np.isfinite(full_width) else None,
            "width_reason": None if np.isfinite(full_width) else "Full interval width outside representable coordinate",
            "rmse": prediction_metrics(y, point, valid=valid)["rmse"],
            "unit": target.get("unit"),
            "coverage_scope": meta["coverage_scope"],
            "limits": meta["limits"],
            "observation_model": meta["observation_model"],
        },
    )
