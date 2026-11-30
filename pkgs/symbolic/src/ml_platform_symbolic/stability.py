"""Explicit repeated experiments using the existing prepared/discovery stages.

Only Train is resampled. Each child keeps the original coordinates and the exact
Selection arrays. This module does not implement a second search or fit engine.
"""

from copy import deepcopy
from pathlib import Path

import numpy as np

from .data import (
    digest,
    frozen_labels,
    independent_group_column,
    load_prepared,
    load_prepared_run,
    new_directory,
    observation_index,
    read_json,
    relative_reference,
    replicate_site_column,
    save_study_plan,
    value_digest,
    write_json,
    write_study_request,
)


def _plan(value):
    value = deepcopy(value)
    allowed = {"mode", "unit", "resample_seeds", "search_seeds", "engines", "operation", "fit", "study_plan", "structure_patterns"}
    if not isinstance(value, dict) or set(value) - allowed:
        raise ValueError("Stability plan declares mode/unit/seeds/engines/operation/fit/study_plan/structure_patterns")
    if value.get("mode") not in {"resample", "search", "crossed"}:
        raise ValueError("Stability mode is resample, search or crossed")
    if value.get("unit") not in {"row", "group"}:
        raise ValueError("Declare the independent resampling unit: row or group")
    for key in ("resample_seeds", "search_seeds"):
        seeds = value.get(key)
        if (not isinstance(seeds, list) or not seeds or any(type(s) is not int or s < 0 for s in seeds)
                or len(set(seeds)) != len(seeds)):
            raise ValueError(f"{key} must be distinct explicit nonnegative integer seeds")
    if value["mode"] == "search" and len(value["resample_seeds"]) != 1:
        raise ValueError("Search-only stability has one unchanged Train draw")
    if value["mode"] == "resample" and len(value["search_seeds"]) != 1:
        raise ValueError("Resample-only stability fixes one search seed")
    value.setdefault("operation", "discover")
    if value["operation"] not in {"discover", "fit"}:
        raise ValueError("Stability operation is discover or fixed-structure fit")
    if value["operation"] == "fit" and not isinstance(value.get("fit"), dict):
        raise ValueError("Fixed-structure repetition needs fit.study, ids, estimator and options")
    if value["operation"] == "fit":
        fit = value["fit"]
        if set(fit) - {"study", "ids", "estimator", "options"}:
            raise ValueError("Stability fit declares only study, ids, estimator and options")
        if not isinstance(fit.get("study"), str) or not fit["study"]:
            raise ValueError("Stability fit needs its source study path")
        ids = fit.get("ids")
        if (not isinstance(ids, list) or not ids or any(not isinstance(i, str) or not i for i in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError("Stability fit ids must be distinct nonempty subject IDs")
        if fit.get("estimator", "least_squares") not in {"least_squares", "linear_deming", "eiv"}:
            raise ValueError("Unknown stability fit estimator")
        if "options" in fit and not isinstance(fit["options"], dict):
            raise ValueError("Stability fit options must be an object")
    elif "fit" in value:
        raise ValueError("Discovery stability does not use fit options")
    if "structure_patterns" in value and value["operation"] != "discover":
        raise ValueError("Method structure frequency requires a discovery stability plan")
    if "study_plan" in value and not isinstance(value["study_plan"], dict):
        raise ValueError("Stability study_plan must be an object")
    return value


def _draw(ids, groups, seed, unit, unchanged=False):
    if unchanged:
        return np.arange(len(ids)), np.arange(len(ids))
    rng = np.random.default_rng(seed)
    if unit == "row":
        return rng.integers(0, len(ids), len(ids)), np.arange(len(ids))
    keys = list(dict.fromkeys(groups.tolist()))
    draw = rng.integers(0, len(keys), len(keys))
    indices, occurrences = [], []
    for occurrence, position in enumerate(draw):
        selected = np.flatnonzero(groups == keys[position])
        indices.extend(selected.tolist())
        occurrences.extend([occurrence] * len(selected))
    return np.asarray(indices, dtype=int), np.asarray(occurrences, dtype=int)


def prepare_stability(prepared, plan, *, run_dir):
    """Freeze all scheduled draws; do not search, fit, load Final, or select."""
    from ._version import runtime_identity
    from .equation_evaluation.api import (
        _observation_context,
        _study_plan_file,
        final_exposure,
        open_study_evidence,
        resolve_study_inputs,
    )
    from .input_review import save_preparation_review
    declared = None
    if isinstance(plan, (str, Path)):
        plan, _, declared = _study_plan_file(plan, section=("study_plan",))
    request = _plan(plan)
    refs, provenance = load_prepared_run(prepared)
    parent_context, parent_arrays = resolve_study_inputs(request.get("study_plan", {}), refs, provenance,
                                                        declared=declared)
    parent_context["final_exposure"] = final_exposure(provenance, [], history=parent_context["final_history"])
    observation_context = _observation_context(parent_context, parent_arrays)
    fit_source = None
    if request["operation"] == "fit":
        source = Path(request["fit"]["study"]).resolve()
        source_sha256 = digest(source / "study.json")
        with open_study_evidence(source, verify_sources=True) as (_, records, _, _):
            by_id = {record["id"]: record for record in records}
        if digest(source / "study.json") != source_sha256:
            raise ValueError("Stability fixed-fit source Study changed during preparation")
        if set(request["fit"]["ids"]) - set(by_id):
            raise ValueError("Stability fit IDs must exist in the source study")
        fit_source = {"study_sha256": source_sha256,
                      "subjects": {identifier: value_digest(by_id[identifier]) for identifier in request["fit"]["ids"]}}
    cfg = provenance["config"]
    engines = request.get("engines", cfg["search"]["engines"])
    if (not isinstance(engines, list) or any(not isinstance(e, str) for e in engines)
            or (not engines and request["operation"] == "discover") or len(set(engines)) != len(engines)
            or set(engines) - set(cfg["search"]["engines"])):
        raise ValueError("Stability engines must be a prepared subset, nonempty for discovery")
    if "structure_patterns" in request:
        from .coordinates import input_variables
        from .expression_graph import validate_structure_patterns

        validate_structure_patterns(request["structure_patterns"], {v["column"] for v in input_variables(parent_context)})
        request["engines"] = engines
    identity = observation_index(provenance)
    group_column = cfg["split"].get("group_column")
    independent_column = independent_group_column(cfg)
    site_column = replicate_site_column(cfg)
    independence = identity.get("independence_group", identity["group"])
    group_lookup = dict(zip(identity["sample_id"], independence, strict=True))
    source_lookup = dict(zip(identity["sample_id"], identity.get("source_sample_id", identity["sample_id"]), strict=True))
    source_groups = dict(zip(identity["sample_id"], identity.get("source_group", independence), strict=True))
    errors = (cfg.get("observation_model") or {}).get("errors", {})
    train_validity = errors.get("kind") == "gaussian_eiv"
    repeated = request["mode"] != "search"
    train = load_prepared(refs, provenance, "train", include_source=True, include_observation_valid=train_validity,
                          include_text=repeated)
    selection = load_prepared(refs, provenance, "selection")
    ids = train[2]
    groups = np.asarray([group_lookup[i] for i in ids], dtype=str)
    if request["unit"] == "group" and not independent_column:
        raise ValueError("Group bootstrap needs the prepared independent group column")
    if request["mode"] != "search" and request["unit"] == "row" and len(set(groups)) < len(groups):
        raise ValueError("The prepared independent groups must be resampled together")
    metadata_columns = list(dict.fromkeys([*provenance["observation_index"]["labels"], *cfg["data"].get("id_columns", []),
        *([site_column] if site_column else []),
        *([errors["covariance"]["error_group_column"]] if "error_group_column" in errors.get("covariance", {}) else []),
        *([parent_context.get("strata_column")] if parent_context.get("strata_column") else []),
        *([parent_context["comparison_risk"].get("group_column")] if parent_context["comparison_risk"].get("group_column") else [])]))
    frozen = {}
    for column in metadata_columns:
        # These identities are generated per draw, even when also declared as
        # ordinary id/condition columns. Copying parent labels would collapse draws.
        if column in {"sample_id", group_column}:
            continue
        data = frozen_labels(provenance, column, index=identity)
        frozen[column] = dict(zip(data["sample_id"], data["label"], strict=True))
    stored_labels = {name: f"label_{i}" for i, name in enumerate(frozen) if name != site_column}
    directory = new_directory(run_dir)
    if fit_source is not None:
        request["fit"]["study"] = relative_reference(directory, source)
    parent_hash = digest(refs["run"])
    selection_hash = provenance["partition_hashes"]["selection"]
    selection_ids = selection[2]
    sel_groups = np.asarray([group_lookup[i] for i in selection_ids], dtype=str)
    prefix = "draw"
    if repeated:
        visible = identity["partition"] != "final"
        reserved = {
            label.partition(":")[0].rstrip("0123456789")
            for key in ("sample_id", "group", "independence_group", "site") if key in identity
            for label in identity[key][visible]
        }
        while prefix in reserved:
            prefix += "_"
    scheduled, draws = [], {}
    for draw_index, resample_seed in enumerate(request["resample_seeds"]):
        indices, occurrences = _draw(ids, groups, resample_seed, request["unit"], not repeated)
        draw = directory / "draws" / f"draw{draw_index:04d}"
        draw.mkdir(parents=True)
        child_ids = np.asarray([f"{prefix}{int(o)}:{ids[i]}" if repeated else ids[i]
                                for i, o in zip(indices, occurrences, strict=True)], dtype=str)
        child_groups = np.asarray([f"{prefix}{int(o)}:{groups[i]}" if repeated else groups[i]
                                   for i, o in zip(indices, occurrences, strict=True)], dtype=str)
        if repeated:
            train_path = draw / "train.npz"
            payload = {"X": train[0][indices], "y": train[1][indices], "row_ids": child_ids, "source_X": train[3][indices],
                       **{field: values[indices] for field, values in train[-1].items()}}
            if train_validity:
                payload["input_observation_valid"] = train[4][indices]
            np.savez_compressed(train_path, **payload)
            train_hash = digest(train_path)
        else:
            train_path, train_hash = Path(refs["train"]), provenance["partition_hashes"]["train"]
        partition_hashes = {"train": train_hash, "selection": selection_hash}
        row_ids = np.concatenate([child_ids, selection_ids])
        labels = np.asarray(["train"] * len(indices) + ["selection"] * len(selection_ids))
        source_ids = [*ids[indices], *selection_ids]
        group_values = np.concatenate([child_groups, sel_groups])
        index_groups = {"group": group_values}
        if independent_column and independent_column != group_column:
            index_groups = {"group": row_ids, "independence_group": group_values}
        if site_column and site_column != independent_column:
            sites_by_id = dict(zip(identity["sample_id"], identity["site"], strict=True))
            source_sites = dict(zip(identity["sample_id"], identity.get("source_site", identity["site"]), strict=True))
            sites = [f"{prefix}{int(o)}:{sites_by_id[ids[i]]}" if repeated else sites_by_id[ids[i]]
                     for i, o in zip(indices, occurrences, strict=True)]
            index_groups.update(site=np.asarray([*sites, *(sites_by_id[i] for i in selection_ids)], dtype=str),
                                source_site=np.asarray([source_sites[i] for i in source_ids], dtype=str))
        index_path = draw / "observation_index.npz"
        np.savez_compressed(index_path, sample_id=row_ids, partition=labels,
            source_sample_id=np.asarray([source_lookup[i] for i in source_ids], dtype=str),
            source_group=np.asarray([source_groups[i] for i in source_ids], dtype=str), **index_groups,
            **{key: np.asarray([frozen[name][i] for i in source_ids], dtype=str) for name, key in stored_labels.items()})
        index_hash = digest(index_path)
        draw_scope = {"source_sample_ids": ids[indices].tolist(), "occurrences": occurrences.tolist(),
                      "sample_ids": child_ids.tolist(), "groups": child_groups.tolist()}
        draws[str(resample_seed)] = draw_scope
        draw_hash = value_digest(draw_scope)
        for search_seed in request["search_seeds"]:
            run_id = f"draw{draw_index:04d}_seed{search_seed}"
            child = directory / "children" / run_id / "prepare"
            child.mkdir(parents=True)
            child_cfg = deepcopy(cfg)
            child_cfg["data"]["source_metadata"] = None
            child_cfg["split"].update(method="fixed", file=None, final_labels="present")
            child_cfg["evaluation"]["mode"] = "exploratory"
            child_cfg["search"]["engines"] = engines
            child_cfg["search"]["seeds"] = [search_seed]
            child_errors = (child_cfg.get("observation_model") or {}).get("errors", {})
            child_covariance = child_errors.get("covariance", {})
            if child_covariance.get("kind") == "known" and "by_sample" in child_covariance:
                original_covariance = child_covariance["by_sample"]
                if any(str(original_id) not in original_covariance for original_id in ids):
                    raise ValueError("Known row covariance must cover the parent Train observations")
                child_covariance["by_sample"] = {
                    str(new_id): deepcopy(original_covariance[str(original_id)])
                    for new_id, original_id in zip(row_ids, source_ids, strict=True)
                    if str(original_id) in original_covariance}
            for key in ("engine_options", "runtimes"):
                child_cfg["search"][key] = {k: v for k, v in child_cfg["search"][key].items() if k in engines}
            child_provenance = deepcopy(provenance)
            child_provenance["config"] = child_cfg
            child_provenance.pop("source_metadata", None)
            child_provenance.pop("source_metadata_file", None)
            measurement_partitions = child_provenance.get("observation_partitions", {})
            measurement_partitions.pop("final", None)
            if repeated:
                measurement_partitions.pop("train", None)
            child_provenance.update(partition_hashes=partition_hashes,
                partition_files={"train": relative_reference(child, train_path),
                                 "selection": relative_reference(child, refs["selection"])},
                partitions={"train": {"n_rows": len(indices),
                                      "n_groups": len(set(child_groups)) if group_column else len(indices)},
                            "selection": {"n_rows": len(selection_ids),
                                          "n_groups": len(set(sel_groups)) if group_column else len(selection_ids)}},
                data_sha256=value_digest({"source": provenance["data_sha256"], "partitions": partition_hashes}),
                split_sha256=index_hash,
                observation_index={"file": relative_reference(child, index_path), "sha256": index_hash, "labels": stored_labels},
                feature_ranges=np.column_stack((train[0][indices].min(0), train[0][indices].max(0))).tolist(),
                runtime_identity=runtime_identity(),
                stability_parent={"prepared_sha256": parent_hash, "resample_seed": resample_seed,
                                  "search_seed": search_seed, "draw_sha256": draw_hash, "selection_sha256": selection_hash,
                                  "final_copied": False})
            child_plan = {"final_history": "unknown", **request.get("study_plan", {})}
            child_provenance["preparation"] = save_study_plan(child, child_plan, declared)
            write_json(child / "run.json", child_provenance)
            save_preparation_review({"run": child / "run.json"})
            scheduled.append({"run_id": run_id, "resample_seed": resample_seed, "search_seed": search_seed,
                              "prepared": str((child / "run.json").relative_to(directory)),
                              "prepared_sha256": digest(child / "run.json"),
                              "task": str(Path("runs") / run_id), "operation": request["operation"]})
    manifest = {"schema_version": 3, "result_kind": "stability_experiment", "plan": request,
                "observation_context": observation_context,
                "parent": {"run": relative_reference(directory, refs["run"]), "prepared_sha256": parent_hash,
                           "selection_sha256": selection_hash},
                "draws": draws, "runs": scheduled, "final_accessed": False,
                "meaning": "Train draws and search seeds; not posterior probabilities or prediction intervals"}
    if fit_source is not None:
        manifest["fit_source"] = fit_source
    write_study_request(directory / "experiment.json", manifest, {"plan": {"study_plan": declared}} if declared else None)
    return directory


def _fixed_fit_source(directory, manifest):
    from .equation_evaluation.api import open_study_evidence

    options = manifest["plan"]["fit"]
    frozen = manifest["fit_source"]
    source_study = directory / options["study"]
    if digest(source_study / "study.json") != frozen["study_sha256"]:
        raise ValueError("Stability fixed-fit source Study changed after preparation")
    with open_study_evidence(source_study, verify_sources=True) as (context, records, _, _):
        wanted = options["ids"]
        chosen = [r for r in records if r["id"] in wanted]
    if ({record["id"]: value_digest(record) for record in chosen} != frozen["subjects"] or
            digest(source_study / "study.json") != frozen["study_sha256"]):
        raise ValueError("Stability fixed-fit source subject state changed after preparation")
    return context, chosen


def run_stability_fit(experiment, run_id, *, run_dir=None):
    """Execute a scheduled fixed-structure refit using existing fit and comparison."""
    from .equation_comparison import compare_equations
    from .equation_evaluation.api import _study_plan_file, create_study, open_study_evidence
    from .estimation import fit_hypotheses
    from .hypotheses import Prediction, save_prediction

    directory, manifest, _ = _experiment(experiment)
    run = next((r for r in manifest["runs"] if r["run_id"] == run_id), None)
    if run is None or run["operation"] != "fit":
        raise ValueError("Unknown scheduled fit run")
    options = manifest["plan"]["fit"]
    context, chosen = _fixed_fit_source(directory, manifest)
    task = directory / run["task"]
    if run_dir is not None and Path(run_dir).resolve() != task.resolve():
        raise ValueError("Fit output must match the scheduled experiment task directory")
    task.mkdir(parents=True, exist_ok=False)
    sources = []
    for i, record in enumerate(chosen):
        path = task / f"source_{i}.json"
        save_prediction(path, Prediction(record, context))
        sources.append({"bundle": str(path)})
    prepared = directory / run["prepared"]
    if digest(prepared) != run["prepared_sha256"]:
        raise ValueError("Stability child prepared changed")
    child_plan, _, declared = _study_plan_file(prepared.parent / "study_plan.json")
    study = create_study({**child_plan, "prepared_run": str(prepared), "sources": sources},
                         run_dir=task / "initial-study", _declared_fields=declared)
    with open_study_evidence(study, verify_sources=True) as (_, imported, _, _):
        imported_ids = [r["id"] for r in imported]
    fit = fit_hypotheses(study, run_dir=task / "fits", ids=imported_ids,
                         estimator=options.get("estimator", "least_squares"), options=options.get("options"))
    fitted = read_json(fit / "fits.json")["artifacts"]
    study = create_study({**child_plan, "prepared_run": str(prepared), "sources": [{"derived": p} for p in fitted]},
                         run_dir=task / "study", _declared_fields=declared)
    return compare_equations(study, run_dir=task / "comparison", by_method=True)


def _check_child_fits(task, context, records, sources, options):
    from .equation_evaluation.api import open_study_evidence
    from .estimation import fit_binding, fit_family_preserved, read_fit
    from .hypotheses import read_prediction_evidence
    from .hypothesis_storage import bundle_subject_id, execution_record

    initial = task / "initial-study"
    fit_dir = task / "fits"
    manifest = fit_dir / "fits.json"
    if not (initial / "study.json").is_file() or not manifest.is_file():
        raise ValueError("Stability fit child is missing its initial Study or fit evidence")
    with open_study_evidence(initial, verify_sources=True) as (parent_context, parents, _, _):
        pass
    source_paths = [task / f"source_{i}.json" for i in range(len(sources))]
    if (parent_context["prepared_sha256"] != context["prepared_sha256"] or len(parents) != len(sources)
            or set(parent_context["source_bindings"]) != {str(path.resolve()) for path in source_paths}):
        raise ValueError("Stability fit child initial Study differs from its scheduled sources or Train")
    for source, saved_source, parent in zip(sources, source_paths, parents, strict=True):
        portable, _, _ = read_prediction_evidence(saved_source)
        if (portable != execution_record(source) or parent["id"] != bundle_subject_id(saved_source)
                or parent["equation"] != portable["equation"] or parent["execution_view"] != portable["execution_view"]):
            raise ValueError("Stability fit child changed a scheduled parent equation or execution view")

    saved = read_json(manifest)
    estimator = options.get("estimator", "least_squares")
    artifacts = saved.get("artifacts") if isinstance(saved, dict) else None
    if (not isinstance(artifacts, list) or saved.get("estimator") != estimator
            or any(not isinstance(path, str) or not path.strip() for path in artifacts)):
        raise ValueError("Stability fit child lacks its named estimator and fitted subjects")
    # Names come from the fit manifest. The Study owns the actual paths and hashes.
    names = [Path(path.replace("\\", "/")).name for path in artifacts]
    paths = [(fit_dir / name).resolve() for name in names]
    bindings = context["source_bindings"]
    if (len(paths) != len(parents) or len(records) != len(parents)
            or len(set(paths)) != len(paths) or set(bindings) != {str(path) for path in paths}
            or any(not path.is_relative_to(fit_dir.resolve()) for path in paths)):
        raise ValueError("Stability fit child Study differs from its saved fitted subjects")
    initial_hash = digest(initial / "study.json")
    binding = fit_binding(parent_context)
    for record, parent, path in zip(records, parents, paths, strict=True):
        fit = read_fit(path, binding=binding, data_sha256=context["data_sha256"], split_sha256=context["split_sha256"],
                       sha256=bindings[str(path)], parent={"id": parent["id"], "subject": parent["subject"],
                           "study_sha256": initial_hash, "equation_sha256": value_digest(parent["equation"])})
        if (fit["prepared_sha256"] != context["prepared_sha256"] or fit["method"] != estimator
                or fit["options"] != options.get("options", {}) or record["origin"].get("fit") != fit
                or record["id"] != parent["id"] + "/" + fit["variant"] or record["equation"] != fit["equation"]
                or not fit_family_preserved(parent["equation"], fit["equation"])):
            raise ValueError("Stability fit child equation differs from the named Train fit")


def _experiment(source):
    from .equation_evaluation.api import _study_plan_file, _validate_observation_context

    directory = Path(source).resolve()
    path = directory / "experiment.json" if directory.is_dir() else directory
    manifest, _, declared = _study_plan_file(path, section=("plan", "study_plan"))
    if manifest.get("schema_version") != 3 or manifest.get("result_kind") != "stability_experiment":
        raise ValueError("Expected a current stability experiment")

    _validate_observation_context(manifest.get("observation_context"))
    if manifest["observation_context"]["prepared_sha256"] != manifest["parent"]["prepared_sha256"]:
        raise ValueError("Stability parent observation context differs from its preparation")
    _validate_fit_source(manifest, manifest["plan"])
    if digest(path.parent / manifest["parent"]["run"]) != manifest["parent"]["prepared_sha256"]:
        raise ValueError("Stability parent preparation changed")
    return path.parent, manifest, declared


def _validate_fit_source(saved, plan):
    """The fixed structure's preparation-time state is part of the experiment."""
    source = saved.get("fit_source")
    if plan["operation"] != "fit":
        if source is not None:
            raise ValueError("Discovery stability does not declare a fixed-fit source")
        return
    if (not isinstance(source, dict) or set(source) != {"study_sha256", "subjects"}
            or not isinstance(source["subjects"], dict) or set(source["subjects"]) != set(plan["fit"]["ids"])
            or any(not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value)
                   for value in [source["study_sha256"], *source["subjects"].values()])):
        raise ValueError("Stability fixed-fit source must freeze its Study and selected subject states")


def _run_patterns(run, methods, assessed):
    attempts = {attempt["engine"]: attempt for attempt in run["attempts"]}
    results = []
    for method in methods:
        if method in assessed:
            results.append({"method": method, **assessed[method]})
            continue
        attempt = attempts.get(method, {})
        attempt_status = attempt.get("status") or run["status"]
        if attempt and attempt_status == "not_run":
            status = "not_run"
        elif run["status"] == "failed":
            status = "failed"
        elif attempt_status in {"ok", "partial", "completed", "no_eligible_representative"}:
            status = "no_eligible_representative"
        else:
            status = "not_run" if attempt_status == "not_run" else "failed"
        reason = (attempt.get("reason") or run["reason"] or
                  {"not_run": "No saved discovery attempt", "failed": "Discovery failed",
                   "no_eligible_representative": "No eligible saved Selection representative"}[status])
        results.append({"method": method, "subject_id": None, "status": status, "reason": reason})
    return results


def _pattern_frequencies(plan, runs):
    methods = plan["engines"]
    patterns = plan["structure_patterns"]
    rows = []
    for i, method in enumerate(methods):
        attempts = [run["structure_patterns"][i] for run in runs]
        for j, spec in enumerate(patterns):
            present = sum(item["evidence"]["patterns"][j]["present"] is True for item in attempts if item["status"] == "assessed")
            absent = sum(item["evidence"]["patterns"][j]["present"] is False for item in attempts if item["status"] == "assessed")
            unknown = sum(item["status"] == "unknown" for item in attempts)
            failed = sum(item["status"] == "failed" for item in attempts)
            not_run = sum(item["status"] == "not_run" for item in attempts)
            no_representative = sum(item["status"] == "no_eligible_representative" for item in attempts)
            total = len(attempts)
            unavailable = failed + not_run + no_representative
            rows.append({"method": method, "pattern_id": spec["id"], "label": spec.get("label", spec["id"]),
                         "n_scheduled": total, "n_assessed": present + absent, "n_present": present, "n_absent": absent,
                         "n_unknown": unknown, "n_unavailable": unavailable, "n_failed": failed, "n_not_run": not_run,
                         "n_no_representative": no_representative,
                         "rate": present / total if not (unknown or unavailable) else None,
                         "rate_lower": present / total, "rate_upper": (present + unknown + unavailable) / total})
    return {"mode": plan["mode"], "methods": methods, "patterns": patterns, "rows": rows}


def compare_stability(experiment, *, run_dir):
    """Aggregate frozen child Selection evidence; preserve failures and parent fits."""
    from .equation_comparison import canonical
    from .equation_evaluation.api import open_study_evidence
    from .equation_evaluation.numerical import source_public
    from .equation_output import original_equation
    from .hypotheses import Prediction, prediction_equations, save_prediction
    from .selection import select_representatives
    from .data import model_output
    from .units import output_difference, output_width

    directory, manifest, declared = _experiment(experiment)
    plan = manifest["plan"]
    patterns = plan.get("structure_patterns")
    methods = plan["engines"] if patterns else []
    if methods:
        from .equation_evaluation.backends.interpretation import _public_structure
    refs, provenance = load_prepared_run(directory / manifest["parent"]["run"])
    _, y, ids, source_X = load_prepared(refs, provenance, "selection", include_source=True)
    output = new_directory(run_dir)
    results, families = [], {}
    columns = [v["column"] for v in (provenance.get("input_geometry") or {}).get("source_variables", provenance["variables"])]
    maps = provenance["unit_coordinates"]["columns"]
    target = provenance["target"]["column"]
    ymap = maps[target]
    observed = model_output(y, provenance)
    points = source_public(source_X, provenance, source=source_X)
    fit_sources = None
    for run in manifest["runs"]:
        item = {**run, "status": "not_run", "reason": None, "subjects": [], "attempts": []}
        draw = manifest["draws"][str(run["resample_seed"])]
        draw_hash = value_digest(draw)
        assessed = {}
        task = directory / run["task"]
        try:
            prepared = directory / run["prepared"]
            if not prepared.is_file() or digest(prepared) != run["prepared_sha256"]:
                raise ValueError("Child preparation is missing or changed")
            _, child_provenance = load_prepared_run(prepared)
            if child_provenance["stability_parent"]["draw_sha256"] != draw_hash:
                raise ValueError("Child preparation does not belong to the scheduled draw")
            if run["operation"] == "discover":
                search = child_provenance["config"]["search"]
                for engine in search["engines"]:
                    summary = task / "discover" / engine / str(run["search_seed"]) / "engine_summary.json"
                    item["attempts"].append({"engine": engine, "search_seed": run["search_seed"],
                        **(read_json(summary) if summary.is_file() else {"status": "not_run", "reason": "No saved discovery summary"})})
            with open_study_evidence(task / "study", verify_sources=True) as (context, records, rows, stored):
                names = ["selection_ids", "selection_y", "selection_source_X", "train_ids"]
                selected = select_representatives(records, rows)
                indices = {record["id"]: index for index, record in enumerate(records)}
                for record, _ in selected.values():
                    prefix = f"c{indices[record['id']]}_selection_"
                    names.extend(prefix + suffix for suffix in ("prediction", "valid", "residual"))
                arrays = {name: stored[name] for name in names if name in stored}
            if context["prepared_sha256"] != run["prepared_sha256"]:
                raise ValueError("Child Study does not belong to the scheduled preparation")
            if not np.array_equal(arrays["selection_ids"], ids) or not np.array_equal(arrays["selection_y"], y):
                raise ValueError("Child Selection differs from the fixed parent Selection")
            if not np.array_equal(arrays["selection_source_X"], source_X):
                raise ValueError("Child Selection input coordinates changed")
            if arrays["train_ids"].tolist() != draw["sample_ids"]:
                raise ValueError("Child Train does not match the scheduled frozen draw")
            if run["operation"] == "fit":
                if fit_sources is None:
                    _, fit_sources = _fixed_fit_source(directory, manifest)
                _check_child_fits(task, context, records, fit_sources, plan["fit"])
            item["data_use"] = {"prepared_sha256": context["prepared_sha256"], "data_sha256": context["data_sha256"],
                "split_sha256": context["split_sha256"], "train_draw_sha256": draw_hash,
                "selection_sha256": manifest["parent"]["selection_sha256"], "data_roles": deepcopy(context["data_roles"]),
                "data_kind": context["data_kind"], "final_history": context["final_history"], "comparison_risk": deepcopy(context["comparison_risk"]),
                "scope": "This child uses its scheduled Train draw and the fixed parent Selection; not independent validation"}
            for (method, seed, _, _), (record, row) in selected.items():
                index = indices[record["id"]]
                prediction = np.asarray(arrays[f"c{index}_selection_prediction"])
                valid = np.asarray(arrays[f"c{index}_selection_valid"], dtype=bool)
                public = model_output(prediction, provenance)
                public_valid = valid & np.isfinite(public)
                residual = output_difference(np.asarray(arrays[f"c{index}_selection_residual"]), context)
                working_metrics = row.get("metrics", {}).get("selection", {})
                public_metrics = deepcopy(working_metrics)
                for key in ("rmse", "mae"):
                    if public_metrics.get(key) is not None:
                        value = output_width(public_metrics[key], context)
                        public_metrics[key] = float(value) if np.isfinite(value) else None
                subject_id = f"{run['run_id']}/{record['id']}"
                predictor_path = output / "predictors" / (value_digest(subject_id)[:20] + ".json")
                save_prediction(predictor_path, Prediction(record, context))
                equation = record.get("equation")
                scaffold = canonical(equation, scaffold=True) if equation is not None else None
                if scaffold is not None:
                    key = value_digest(scaffold)
                    family = families.setdefault(key, {"scaffold": scaffold, "run_ids": [], "subject_ids": []})
                    family["run_ids"].append(run["run_id"])
                    family["subject_ids"].append(subject_id)
                item["subjects"].append({"id": subject_id, "source_id": record["id"],
                    "method": record.get("origin", {}).get("engine") or record.get("method", record.get("engine")),
                    "selection": public_metrics, "selection_coordinate": "public", "working_metrics": working_metrics,
                    "complexity": {"nodes": row["n_nodes"], "free": row["n_parameters"]},
                    "public_formula": original_equation(equation, context) if equation else record["kind"],
                    "prediction_path": str(predictor_path.relative_to(output)),
                    "prediction_sha256": digest(predictor_path),
                    "selection_prediction": [float(v) if ok else None for v, ok in zip(public, public_valid, strict=True)],
                    "selection_residual": [float(v) if ok and np.isfinite(v) else None
                                           for v, ok in zip(residual, public_valid, strict=True)],
                    "selection_valid": public_valid.tolist(), "working_prediction_valid": valid.tolist(), "source_run": str(task),
                    **({"fit_training_binding_preserved": True} if run["operation"] == "fit" else {})})
                if method in methods and seed == run["search_seed"]:
                    evidence = _public_structure(record, prediction_equations(record), patterns)
                    assessed[method] = {"subject_id": subject_id, "evidence": evidence,
                                        "status": "assessed" if evidence["status"] == "ok" else "unknown",
                                        "reason": evidence.get("reason")}
            item["status"] = ("partial" if any(a["status"] not in {"ok", "completed"} for a in item["attempts"])
                              else "completed") if item["subjects"] else "no_eligible_representative"
        except (OSError, ValueError, KeyError) as exc:
            item.update(status="failed" if isinstance(exc, ValueError) or task.exists() else "not_run",
                        reason=f"{type(exc).__name__}: {exc}")
        if patterns:
            item["structure_patterns"] = _run_patterns(item, methods, assessed)
        results.append(item)
    for family in families.values():
        family.update(n=len(set(family["run_ids"])), denominator=len(results),
                      meaning="Scaffold recurrence among scheduled runs; not mathematical equivalence or true-model probability")
    result = {"schema_version": 3, "result_kind": "stability",
        "observation_context": deepcopy(manifest["observation_context"]),
        "source": {"prepared_sha256": manifest["parent"]["prepared_sha256"],
                   "data_sha256": manifest["observation_context"]["data_sha256"],
                   "split_sha256": manifest["observation_context"]["split_sha256"],
                   "selection_sha256": manifest["parent"]["selection_sha256"],
                   "experiment_sha256": digest(directory / "experiment.json")},
        "question": "Dependence of structures and predictions on Train draws and search seeds",
        "purpose": "stability", "unit": ymap["source_unit"],
        "columns": [{"column": c, "public_unit": maps[c]["source_unit"]} for c in columns],
        "selection": {"sample_ids": ids.tolist(), "observed": observed.tolist(),
                      "source_points": points.tolist(), "unit": ymap["source_unit"]},
        "draws": manifest["draws"], "runs": results, "families": list(families.values()),
        "counts": {"scheduled": len(results), "completed": sum(r["status"] in {"completed", "partial"} for r in results),
                   "valid": sum(bool(r["subjects"]) for r in results),
                   "failed": sum(r["status"] not in {"completed", "partial"} for r in results)},
        "assumptions": {"plan": manifest["plan"], "selection_rule": "fixed per-run method representatives",
                        "uncertainty": "empirical experiment variation, not a calibrated prediction interval"},
        "final_accessed": False}
    if manifest.get("fit_source") is not None:
        result["fit_source"] = deepcopy(manifest["fit_source"])
    if patterns:
        result["structure_patterns"] = _pattern_frequencies(plan, results)
    _validate_stability_result(result)
    write_study_request(output / "result.json", result,
                        {"assumptions": {"plan": {"study_plan": declared}}} if declared else None)
    write_json(output / "manifest.json", {"schema_version": 1, "kind": "stability_result",
        "files": {p.relative_to(output).as_posix(): digest(p) for p in sorted(output.rglob("*")) if p.is_file()}})
    return output


def read_stability_result(source):
    """Read detached saved evidence, without accessing parent runs or predicting."""
    from decimal import Decimal

    from .data import verify_inventory
    from .formula import _decimal_data

    directory = Path(source).resolve()
    if directory.is_file():
        directory = directory.parent
    verify_inventory(directory, "stability_result", required=("result.json",))
    result = read_json(directory / "result.json", parse_float=lambda token: _decimal_data(Decimal(token), exact=True))
    _validate_stability_result(result)
    return result


def _validate_stability_result(result):
    """Check planned draws and actual child use against the single frozen parent."""
    from .equation_evaluation.api import _validate_observation_context

    if result.get("schema_version") != 3 or result.get("result_kind") != "stability":
        raise ValueError("Expected a current stability result")
    snapshot = result.get("observation_context")
    _validate_observation_context(snapshot)
    for key in ("prepared_sha256", "data_sha256", "split_sha256"):
        if result.get("source", {}).get(key) != snapshot[key]:
            raise ValueError("Stability source differs from its frozen parent observations")
    selection = result["selection"]
    parent = snapshot["available_rows"]
    if (selection["sample_ids"] != parent["selection"]["sample_ids"] or
            len(selection["observed"]) != len(selection["sample_ids"]) or
            len(selection["source_points"]) != len(selection["sample_ids"])):
        raise ValueError("Stability Selection differs from the frozen parent observations")
    plan = _plan(result["assumptions"]["plan"])
    _validate_fit_source(result, plan)
    scheduled = {(draw, seed) for draw in plan["resample_seeds"] for seed in plan["search_seeds"]}
    runs = result["runs"]
    if (len({run["run_id"] for run in runs}) != len(runs) or len(runs) != len(scheduled) or
            {(run["resample_seed"], run["search_seed"]) for run in runs} != scheduled):
        raise ValueError("Stability runs differ from the complete scheduled seeds")
    draws = result["draws"]
    if set(draws) != {str(seed) for seed in plan["resample_seeds"]}:
        raise ValueError("Stability draws differ from the scheduled resampling seeds")
    train_ids = set(parent["train"]["sample_ids"])
    existing_ids = train_ids | set(parent["selection"]["sample_ids"])
    for draw in draws.values():
        ids, originals, occurrences, groups = (draw[key] for key in ("sample_ids", "source_sample_ids", "occurrences", "groups"))
        if (not ids or not len(ids) == len(originals) == len(occurrences) == len(groups) or len(set(ids)) != len(ids)
                or any(source not in train_ids for source in originals)
                or any(type(value) is not int or value < 0 for value in occurrences)):
            raise ValueError("Stability draw does not identify frozen parent Train observations")
        if (plan["mode"] == "search" and (ids != originals or originals != parent["train"]["sample_ids"])
                or plan["mode"] != "search" and existing_ids.intersection(ids)):
            raise ValueError("Stability draw identity differs from its scheduled resampling operation")
    for run in runs:
        if run["operation"] != plan["operation"]:
            raise ValueError("Stability run differs from its scheduled operation")
        usage = run.get("data_use")
        if usage is not None:
            roles = usage.get("data_roles") or {}
            if (usage.get("prepared_sha256") != run["prepared_sha256"]
                    or usage.get("train_draw_sha256") != value_digest(draws[str(run["resample_seed"])])
                    or usage.get("selection_sha256") != result["source"]["selection_sha256"]
                    or roles.get("evidence_fit") != "train" or roles.get("comparison") != "selection"
                    or not isinstance(usage.get("data_kind"), str)):
                raise ValueError("Stability actual child use differs from its frozen scheduled draw")
    if "structure_patterns" in plan:
        _validate_pattern_frequencies(result, plan)
    elif "structure_patterns" in result or any("structure_patterns" in run for run in runs):
        raise ValueError("Stability has pattern evidence without a declared request")


def _validate_pattern_frequencies(result, plan):
    from .expression_graph import validate_structure_pattern_evidence, validate_structure_patterns

    patterns = plan["structure_patterns"]
    validate_structure_patterns(patterns, {variable["column"] for variable in result["columns"]})
    methods = plan.get("engines")
    if (not isinstance(methods, list) or not methods or any(not isinstance(method, str) for method in methods)
            or len(set(methods)) != len(methods)):
        raise ValueError("Stability structure frequencies require frozen scheduled methods")
    assessed = []
    for run in result["runs"]:
        subjects = {item["id"]: item["method"] for item in run["subjects"]}
        entries = run.get("structure_patterns")
        if (not isinstance(entries, list) or any(not isinstance(entry, dict) for entry in entries)
                or [entry.get("method") for entry in entries] != methods):
            raise ValueError("Stability structure evidence differs from the scheduled methods")
        for entry in entries:
            status, subject = entry["status"], entry["subject_id"]
            if status in {"assessed", "unknown"}:
                evidence = entry.get("evidence", {})
                if subjects.get(subject) != entry["method"] or evidence.get("status") != (
                        "ok" if status == "assessed" else "unavailable") or entry.get("reason") != evidence.get("reason"):
                    raise ValueError("Stability pattern evidence differs from its saved representative")
                assessed.append({"public_structure": evidence})
            elif (status not in {"failed", "not_run", "no_eligible_representative"} or subject is not None
                  or "evidence" in entry or not entry.get("reason")):
                raise ValueError("Invalid unavailable stability pattern evidence")
    validate_structure_pattern_evidence({"options": {"structure_patterns": patterns}, "results": assessed}, patterns)
    if result.get("structure_patterns") != _pattern_frequencies(plan, result["runs"]):
        raise ValueError("Stability structure frequencies differ from their saved run evidence")
