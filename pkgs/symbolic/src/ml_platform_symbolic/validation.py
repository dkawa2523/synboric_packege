"""Execute and collect prespecified validation procedures on frozen assignments."""

from pathlib import Path

import numpy as np
import pandas as pd

from .data import atomic_open, digest, directory_lock, load_prepared_run, new_directory, observation_index
from .data import read_json, relative_reference, value_digest, write_json
from .metrics import POINT_METRICS, resolve_comparison_risk, resolve_scoring
from .units import public_unit
from .validation_plan import parent_train, prepare_child, prepare_validation, read_schedule


def _fit_structures(child, refs, options):
    from .equation_evaluation.api import _study_plan_file, create_study, open_study_evidence
    from .estimation import fit_hypotheses

    plan, _, declared = _study_plan_file(refs["study_plan"])
    plan["prepared_run"] = refs["run"]
    initial = create_study({**plan, "sources": [{"manual": spec} for spec in options["structures"]]},
                           run_dir=child / "initial", _declared_fields=declared)
    with open_study_evidence(initial, verify_sources=True) as (_, records, _, _):
        ids = [record["id"] for record in records]
    fit = fit_hypotheses(initial, run_dir=child / "fits", ids=ids, estimator=options.get("estimator", "least_squares"),
                         options=options.get("fit_options"))
    paths = read_json(fit / "fits.json")["artifacts"]
    study = create_study({**plan, "sources": [{"derived": path} for path in paths]},
                         run_dir=child / "study", _declared_fields=declared)
    with open_study_evidence(study, verify_sources=True) as (_, records, _, _):
        selected = {record["candidate_id"]: record["id"] for record in records}
        if set(selected) != set(ids):
            raise ValueError("Fitted records differ from the prespecified structures")
        return study, selected


class DiscoveryRequired(Exception):
    """The host launcher must run this prepared task in its declared engine profiles."""

    def __init__(self, prepared, task):
        self.prepared = Path(prepared)
        self.task = Path(task)


def _discover(child, refs, external=False):
    from .engines.runner import prepare_discovery_task, read_discovery_task, run_task_discovery, summarize_discoveries
    from .equation_comparison import freeze_discovery_comparison
    from .selection import read_comparison

    task = child / "discovery"
    if external:
        execution_path = task / "container_execution.json"
        if not execution_path.is_file():
            raise DiscoveryRequired(refs["run"], task)
        execution = read_json(execution_path)
        if not execution.get("finished_at"):
            raise BlockingIOError(f"Discovery has no terminal execution record: {execution_path}")
        if execution["status"] != "discovery_finished":
            raise ValueError(f"Discovery did not finish: {execution_path}: {execution.get('error')}")
    elif not (task / "state.json").exists():
        state = prepare_discovery_task(refs, run_dir=task)
        for engine in state["search"]["engines"]:
            for seed in state["search"]["seeds"]:
                run_task_discovery(task, engine, seed)
        summarize_discoveries(task)
    read_discovery_task(task, expected_prepared_sha256=digest(refs["run"]))
    comparison = read_comparison(freeze_discovery_comparison(task) / "comparison.json")
    selected = {}
    groups = {}
    for group in comparison["method_groups"]:
        key = f"{group['method']}/{group['seed']}"
        groups.setdefault(key, []).append(group)
    for key, alternatives in groups.items():
        selected[key] = alternatives[0]["representative_id"] if len(alternatives) == 1 else None
        if len(alternatives) > 1:
            for group in alternatives:
                selected[f"{key}#{group['condition_sha256']}"] = group["representative_id"]
    return Path(comparison["study"]), selected


def _assess_fold(child, fingerprint, parent_refs, parent, assignment, study, selected, *, tuning=None, reference_study=None):
    from contextlib import ExitStack
    from .equation_evaluation.api import open_study_evidence
    from .hypotheses import Prediction, save_prediction
    from .metrics import score_prediction

    binding = {"schedule_sha256": fingerprint, "assignment_sha256": value_digest(assignment), "selected": selected}
    if study is not None:
        binding.update(study_sha256=digest(study / "study.json"), study=relative_reference(child, study))
    if tuning is not None:
        binding["tuning_sha256"] = digest(tuning)
    if reference_study is not None:
        binding.update(reference_study=relative_reference(child, reference_study),
                       reference_study_sha256=digest(reference_study / "study.json"))
    frozen = write_json(child / "frozen.json", binding)
    with ExitStack() as stack:
        plan = read_json(parent_refs["study_plan"])
        scoring = resolve_scoring(plan.get("scoring", {}))
        risk = resolve_comparison_risk(plan.get("comparison_risk", {}))
        sources = {}
        for source in (study, reference_study):
            if source is None:
                continue
            context, records, rows, _ = stack.enter_context(open_study_evidence(source, verify_sources=True))
            if context["scoring"] != scoring or context["comparison_risk"] != risk:
                raise ValueError("Outer assessment criteria differ from the frozen plan")
            sources[source] = context, {r["id"]: r for r in records}, {r["id"]: r for r in rows}
        assessment = parent_train(parent_refs, parent).loc[assignment["assessment"]]
        target = parent["config"]["data"]["target_column"]
        y = assessment[target].to_numpy(dtype=float)
        risk_labels = assessment[risk["group_column"]].to_numpy() if risk["aggregation"] == "equal_groups" else None
        observations = pd.DataFrame({"sample_id": assessment.index, "observed": y})
        if risk_labels is not None:
            observations["group"] = risk_labels
        observed_path = child / "observed.csv"
        with atomic_open(observed_path) as stream:
            observations.to_csv(stream, index=False)
        scores, artifacts, trials = {}, {}, {}
        for index, (procedure, subject) in enumerate(selected.items()):
            source = reference_study if procedure == "reference" and reference_study is not None else study
            if source is None:
                if procedure != "tuned" or subject is not None or tuning is None:
                    raise ValueError("Missing Study for a scheduled assessment")
                scores[procedure] = {"reason": "No setting has a complete finite inner validation score"}
                continue
            if subject is None:
                from .selection import read_comparison

                comparison = read_comparison(source.parent / "comparison" / "comparison.json")
                groups = comparison["method_groups"]
                # Nested settings have user-selected IDs and run one engine/seed per child.
                if len({(group["method"], group["seed"]) for group in groups}) > 1:
                    groups = [group for group in groups if procedure.partition("#")[0] == f"{group['method']}/{group['seed']}"]
                if "#" in procedure:
                    groups = [group for group in groups if group["condition_sha256"] == procedure.partition("#")[2]]
                trials[procedure] = {"groups": [{k: group[k] for k in ("method", "seed", "attempt_id", "condition_sha256",
                                                                        "execution_states")} for group in groups]}
                ambiguous = any(other.startswith(procedure + "#") for other in selected)
                scores[procedure] = {"reason": "Multiple applicability conditions; each representative is assessed separately"
                                     if ambiguous else "No eligible inner Selection representative"}
                continue
            context, by_id, eligibility = sources[source]
            row = eligibility[subject]
            predictor = Prediction(by_id[subject], context)
            origin = predictor.record.get("origin", {})
            native = origin.get("summary") or {}
            trials[procedure] = {"engine": origin.get("engine"), "seed": origin.get("seed"), "attempt_id": origin.get("attempt_id"),
                                 "applicable_schema": row.get("applicable_schema"), "requirement_status": row["requirements_eligible"],
                                 **{key: native[key] for key in ("status", "wall_seconds", "termination_reason", "reason") if key in native}}
            if row["requirements_eligible"] is not True:
                scores[procedure] = {"reason": row["reason"] or "Required conditions not established for this fitted subject"}
                continue
            package = child / f"prediction-{index}.json"
            save_prediction(package, predictor)
            values = predictor.evaluate_rows(assessment.drop(columns=target))
            predictions = values["prediction"].to_numpy(dtype=float)
            valid = values["valid"].to_numpy(dtype=bool)
            scores[procedure] = score_prediction(y, predictions, valid=valid, risk=risk, labels=risk_labels)
            table = child / f"assessment-{index}.csv"
            points = pd.DataFrame({"sample_id": assessment.index, "predicted": predictions,
                                     "valid": valid, "invalid_reason": values["invalid_reason"].to_numpy()})
            with atomic_open(table) as stream:
                points.to_csv(stream, index=False)
            artifacts[procedure] = {"prediction": package.name, "prediction_sha256": digest(package),
                                    "table": table.name, "table_sha256": digest(table)}
    return write_json(child / "assessment.json", {**binding, "repeat": assignment["repeat"], "fold": assignment["fold"], "risk": risk,
                      "scoring": scoring, "frozen_sha256": digest(frozen), "n_rows": len(assessment),
                      "scores": scores, "artifacts": artifacts, "trials": trials, "observed_sha256": digest(observed_path)})


def _verified_assessment(path, assignment, fingerprint):
    saved = read_json(path)
    frozen = path.with_name("frozen.json")
    binding = read_json(frozen)
    if (saved["schedule_sha256"] != fingerprint or saved["assignment_sha256"] != value_digest(assignment)
            or digest(frozen) != saved["frozen_sha256"] or any(saved.get(k) != v for k, v in binding.items())
            or digest(path.with_name("observed.csv")) != saved["observed_sha256"]
            or ("study" in binding and digest(path.parent / binding["study"] / "study.json") != binding["study_sha256"])
            or ("reference_study" in binding and digest(path.parent / binding["reference_study"] / "study.json") != binding["reference_study_sha256"])
            or ("tuning_sha256" in binding and digest(path.with_name("tuning.json")) != binding["tuning_sha256"])):
        raise ValueError("Assessment belongs to a different frozen fold or Study")
    if "tuning_sha256" in binding:
        choice = read_json(path.with_name("tuning.json"))
        for source in choice["evidence"]:
            inner_path = (path.parent / source["assessment"]).resolve()
            if not inner_path.is_relative_to(path.parent.resolve()) or digest(inner_path) != source["sha256"]:
                raise ValueError("Inner selection evidence changed")
            _verified_assessment(inner_path, assignment["inner"][source["fold"]], fingerprint)
    for files in saved["artifacts"].values():
        for field in ("prediction", "table"):
            if Path(files[field]).name != files[field] or digest(path.parent / files[field]) != files[field + "_sha256"]:
                raise ValueError("Fold assessment evidence changed")
    return saved


def _completed(child, assignment, fingerprint):
    reference = read_json(child / "completed.json")
    path = (child / reference["assessment"]).resolve()
    if not path.is_relative_to(child.resolve()) or digest(path) != reference["sha256"]:
        raise ValueError("Committed assessment changed")
    return path, _verified_assessment(path, assignment, fingerprint), reference["wall_seconds"]


def validation_observations(path):
    return pd.read_csv(path, dtype={"sample_id": str, "group": str}, keep_default_na=False, float_precision="round_trip")


def validation_points(observations, path):
    frame = validation_observations(path)
    if not frame["sample_id"].equals(observations["sample_id"]) or not frame["valid"].isin([True, False]).all():
        raise ValueError("Predictions do not match the planned assessment rows")
    return pd.concat([observations, frame.drop(columns="sample_id")], axis=1)


def _observation_rows(path, assignment):
    frame = validation_observations(path.with_name("observed.csv"))
    if frame["sample_id"].tolist() != assignment["assessment"]:
        raise ValueError("Observation IDs differ from the planned assessment")
    return frame


def _pooled_score(frames, risk):
    from .metrics import score_prediction

    combined = pd.concat(frames, ignore_index=True)
    if combined["sample_id"].duplicated().any():
        raise ValueError("Repeated row within one assessment")
    predictions = pd.to_numeric(combined.predicted.replace("", np.nan)).to_numpy()
    return score_prediction(combined.observed.to_numpy(), predictions, valid=combined.valid.to_numpy(),
                            risk=risk, labels=combined.get("group"))


def _tune(attempt, assignment, schedule, fingerprint, parent_refs, parent, external):
    """Choose a configuration on complete inner out-of-fold predictions, before the outer fit."""
    options = schedule["options"]
    discovery = options["target"] == "discovery"
    candidates = options["tuning"]["candidates"] if discovery else options["structures"]
    frames = {c["id"]: [] for c in candidates}
    evidence = []
    for inner in assignment["inner"]:
        root = attempt / f"inner-{inner['fold']}"
        # All prespecified structures may share one prepared Study and its coefficient-fit call.
        for index, candidate in enumerate(candidates if discovery else [None]):
            child = root / f"option-{index}"
            path = child / "assessment.json"
            if not path.exists():
                refs = prepare_child(child, parent_refs, parent, schedule, fingerprint, inner, candidate)
                if discovery:
                    study, selected = _discover(child, refs, external)
                    selected = {candidate["id"]: selected.get(f"{candidate['engine']}/{candidate['seed']}")}
                else:
                    study, selected = _fit_structures(child, refs, options)
                    selected = {c["id"]: selected[c["id"] + "@manual"] for c in candidates}
                _assess_fold(child, fingerprint, parent_refs, parent, inner, study, selected)
            assessed = _verified_assessment(path, inner, fingerprint)
            observed = _observation_rows(path, inner)
            for key, files in assessed["artifacts"].items():
                frames[key].append(validation_points(observed, path.parent / files["table"]))
            evidence.append({"fold": inner["fold"], "assessment": relative_reference(attempt, path),
                             "sha256": digest(path), "subjects": assessed["selected"]})
    expected = len(assignment["inner"])
    metric = assessed["scoring"]["primary"]
    scores = {key: _pooled_score(tables, assessed["risk"]) if len(tables) == expected else None
              for key, tables in frames.items()}
    eligible = [(POINT_METRICS[metric].rank(s[metric]), key) for key, s in scores.items() if s and s[metric] is not None and np.isfinite(s[metric])]
    winner = min(eligible)[1] if eligible else None
    receipt = write_json(attempt / "tuning.json", {"primary": metric, "risk": assessed["risk"], "scores": scores,
                         "winner": winner, "evidence": evidence, "tie_rule": "lowest score then configuration ID",
                         "schedule_sha256": fingerprint, "assignment_sha256": value_digest(assignment)})
    return next((c for c in candidates if c["id"] == winner), None), receipt


class FoldExecutionFailed(RuntimeError):
    """A scheduled fold failed before its assessment could be committed."""


def run_validation_fold(experiment, repeat, fold, *, external_discovery=False, invocation=None):
    """Execute or resume a scheduled fit and assess its frozen subjects on their held-out rows."""
    import time
    from tempfile import mkdtemp

    root, schedule, fingerprint, parent_refs, parent = read_schedule(experiment)
    assignment = next((item for item in schedule["folds"] if (item["repeat"], item["fold"]) == (repeat, fold)), None)
    if assignment is None:
        raise ValueError("Unknown validation repeat or fold")
    child = root / f"repeat-{repeat}" / f"fold-{fold}"
    child.mkdir(parents=True, exist_ok=True)
    lock = child / "fold.lock"
    lock.touch(exist_ok=True)
    with directory_lock(lock):
        completion = child / "completed.json"
        if completion.exists():
            return _completed(child, assignment, fingerprint)[0]
        start = time.time()
        pending = child / "active_attempt.json"
        if pending.exists():
            ref = read_json(pending)
            if ref["assignment_sha256"] != value_digest(assignment) or Path(ref["name"]).name != ref["name"]:
                raise ValueError("Active attempt belongs to another fold")
            attempt = child / ref["name"]
            start = ref["started_at"]
            if not external_discovery:
                raise ValueError("Resume this pending discovery with the host validation launcher")
        else:
            attempt = Path(mkdtemp(prefix="attempt-", dir=child))
            if external_discovery:
                write_json(pending, {"assignment_sha256": value_digest(assignment), "name": attempt.name, "started_at": start})
        try:
            options = schedule["options"]
            winner = receipt = None
            if "tuning" in options:
                winner, receipt = _tune(attempt, assignment, schedule, fingerprint, parent_refs, parent, external_discovery)
            def outer_study(directory, setting):
                if options["target"] == "fixed_structure_fit":
                    refs = prepare_child(child, parent_refs, parent, schedule, fingerprint, assignment)
                    return _fit_structures(directory, refs, {**options, "structures": [setting]} if setting else options)
                refs = prepare_child(directory if setting else child, parent_refs, parent, schedule, fingerprint, assignment, setting)
                return _discover(directory, refs, external_discovery)

            reference_study = None
            if receipt is not None and winner is None:
                study, selected = None, {"tuned": None}
            else:
                study, selected = outer_study(attempt, winner)
                if winner:
                    if len(selected) != 1:
                        raise ValueError("Outer execution must return exactly the setting selected by inner validation")
                    selected = {"tuned": next(iter(selected.values()))}
            if receipt is not None and "reference" in options:
                candidates = options["structures"] if options["target"] == "fixed_structure_fit" else options["tuning"]["candidates"]
                spec = next(c for c in candidates if c["id"] == options["reference"])
                reference_study, reference_subjects = outer_study(attempt / "reference", spec)
                if len(reference_subjects) != 1:
                    raise ValueError("Reference setting has multiple applicability conditions")
                selected["reference"] = next(iter(reference_subjects.values()))
            path = _assess_fold(attempt, fingerprint, parent_refs, parent, assignment, study, selected,
                                tuning=receipt, reference_study=reference_study)
        except (DiscoveryRequired, BlockingIOError):
            raise
        except (RuntimeError, ValueError, OSError) as exc:
            failure = {"type": type(exc).__name__, "reason": str(exc), "attempt": attempt.name,
                       "assignment_sha256": value_digest(assignment), "invocation": invocation,
                       "wall_seconds": time.time() - start}
            write_json(attempt / "failure.json", failure)
            write_json(child / "failure.json", failure)
            pending.unlink(missing_ok=True)
            raise FoldExecutionFailed(str(exc)) from exc
        write_json(completion, {"assessment": relative_reference(child, path), "sha256": digest(path),
                                "wall_seconds": time.time() - start})
        pending.unlink(missing_ok=True)
        return path


def compare_validation(experiment, *, run_dir):
    """Aggregate each repeat on its planned assessment population and keep every planned procedure."""
    from tempfile import TemporaryDirectory
    from .publication import publish_new

    destination = Path(run_dir).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise ValueError(f"Output must be a new directory: {destination}")
    with TemporaryDirectory(prefix=".validation-", dir=destination.parent) as stage:
        output = new_directory(Path(stage) / "result")
        _collect_validation(experiment, output, destination)
        publish_new(output, destination)
    return destination


def _collect_validation(experiment, output, destination):
    import shutil

    root, schedule, fingerprint, refs, parent = read_schedule(experiment)
    options = schedule["options"]
    plan = read_json(refs["study_plan"])
    scoring = resolve_scoring(plan.get("scoring", {}))
    risk = resolve_comparison_risk(plan.get("comparison_risk", {}))
    coverage_column = risk.get("group_column") or options.get("group_column")
    coverage_labels = schedule["assignment_attributes"].get(coverage_column, {})
    if "tuning" in options:
        procedures = ["tuned", "reference"] if "reference" in options else ["tuned"]
    elif options["target"] == "fixed_structure_fit":
        procedures = [s["id"] + "@manual" for s in options.get("structures", [])]
    else:
        search = parent["config"]["search"]
        procedures = [f"{engine}/{seed}" for engine in search["engines"] for seed in search["seeds"]]
    if not procedures:
        raise ValueError("Validation needs at least one planned procedure")
    runs, summaries, subjects, observation_sets = [], [], [], {}
    evidence = {}
    completed_folds = 0
    for assignment in schedule["folds"]:
        repeat, fold = assignment["repeat"], assignment["fold"]
        child = root / f"repeat-{repeat}" / f"fold-{fold}"
        completion = child / "completed.json"
        assessed = {}
        failure = None
        if completion.is_file():
            path, assessed, elapsed = _completed(child, assignment, fingerprint)
            completed_folds += 1
            observed = _observation_rows(path, assignment)
            set_id = f"repeat{repeat}-fold{fold}"
            shared = output / (set_id + "-observed.csv")
            shutil.copyfile(path.with_name("observed.csv"), shared)
            if digest(shared) != assessed["observed_sha256"]:
                raise ValueError("Validation observations changed during collection")
            observation_sets[set_id] = {"file": shared.name, "sha256": assessed["observed_sha256"]}
            additional = set(assessed["selected"]) - set(procedures)
            if (assessed["risk"] != risk or assessed["scoring"] != scoring or any(
                    not (options["target"] == "discovery" and key.partition("#")[0] in procedures
                         and key.partition("#")[1]) for key in additional)):
                raise ValueError("Unexpected validation procedure or scoring policy")
        elif (child / "failure.json").is_file():
            failure = read_json(child / "failure.json")
            if failure["assignment_sha256"] != value_digest(assignment):
                raise ValueError("Failure belongs to another validation fold")
        for index, key in enumerate([*procedures, *sorted(set(assessed.get("selected", {})) - set(procedures))]):
            files = assessed.get("artifacts", {}).get(key)
            score = assessed.get("scores", {}).get(key)
            row = {"procedure": key, "repeat": repeat, "fold": fold, "n_planned": len(assignment["assessment"]),
                   "scores": score, "subject_id": None, "n_valid": 0,
                   "reason": None if files else (score or failure or {}).get("reason", "No completed assessment"),
                   "fold_wall_seconds": elapsed if assessed else (failure or {}).get("wall_seconds"),
                   "trial": assessed.get("trials", {}).get(key)}
            if coverage_column:
                row.update(coverage_group_column=coverage_column, n_groups_valid=0,
                           n_groups_planned=len({coverage_labels[i] for i in assignment["assessment"]}))
            if assessed.get("tuning_sha256"):
                tuning = read_json(path.with_name("tuning.json"))
                row.update(chosen_setting=options["reference"] if key == "reference" else tuning["winner"], inner_scores=tuning["scores"],
                           tuning_sha256=assessed["tuning_sha256"])
            runs.append(row)
            if assessed:
                row.update(assessment=relative_reference(destination, path), assessment_sha256=digest(path))
            if files is None:
                continue
            # Keep lexical IDs such as "007" and the round-trip binary64 prediction.
            frame = validation_points(observed, path.parent / files["table"])
            public_id = f"repeat{repeat}-fold{fold}-subject{index}"
            row.update(subject_id=public_id, n_valid=int(frame["valid"].sum()))
            if coverage_column:
                row["n_groups_valid"] = int(frame["valid"].groupby(frame["sample_id"].map(coverage_labels)).all().sum())
            owned = {}
            for field in ("prediction", "table"):
                target = output / (public_id + ("-prediction.json" if field == "prediction" else "-points.csv"))
                shutil.copyfile(path.parent / files[field], target)
                if digest(target) != files[field + "_sha256"]:
                    raise ValueError("Validation evidence changed during collection")
                owned.update({field: target.name, field + "_sha256": files[field + "_sha256"]})
            subjects.append({"id": public_id, "procedure": key, "repeat": repeat, "fold": fold, "observations": set_id,
                             "record_id": assessed["selected"][key], "study_sha256": assessed[
                                 "reference_study_sha256" if key == "reference" and "reference_study_sha256" in assessed else "study_sha256"], **owned})
            evidence.setdefault((repeat, key), []).append(frame)
    for repeat in range(options.get("repeats", 1)):
        for key in procedures:
            members = [r for r in runs if r["repeat"] == repeat and r["procedure"] == key]
            frames = evidence.get((repeat, key), [])
            scores = None
            if len(frames) == len(members):
                scores = _pooled_score(frames, risk)
            reasons = {row["reason"] for row in members}
            reason = next(iter(reasons)) if not frames and len(reasons) == 1 else "Incomplete outer assessments"
            summaries.append({"procedure": key, "repeat": repeat, "n_folds": len(members), "n_assessed": len(frames),
                              "n_planned": sum(r["n_planned"] for r in members), "n_valid": sum(r["n_valid"] for r in members),
                              "scores": scores, "reason": scores.get("reason") if scores else reason})
            if coverage_column:
                planned = {i for fold in schedule["folds"] if fold["repeat"] == repeat for i in fold["assessment"]}
                valid_ids = {i for frame in frames for i in frame.loc[frame["valid"], "sample_id"]}
                groups = {coverage_labels[i] for i in planned}
                invalid_groups = {coverage_labels[i] for i in planned - valid_ids}
                summaries[-1].update(coverage_group_column=coverage_column, n_groups_planned=len(groups),
                                     n_groups_valid=len(groups - invalid_groups))
    contrasts = []
    if "reference" in options:
        reference = "reference" if "tuning" in options else options["reference"]
        for row in summaries:
            if row["procedure"] == reference:
                continue
            baseline = next(item for item in summaries if item["procedure"] == reference and item["repeat"] == row["repeat"])
            metric = scoring["primary"]
            left, right = ((item["scores"] or {}).get(metric) for item in (baseline, row))
            contrasts.append({"procedure": row["procedure"], "reference": reference, "repeat": row["repeat"],
                              "metric": metric, "reference_score": left, "candidate_score": right,
                              "improvement": POINT_METRICS[metric].improvement(left, right) if left is not None and right is not None else None,
                              "n_planned": row["n_planned"], "reason": None if left is not None and right is not None
                              else "Both procedures need complete predictions on the planned population"})
    result = {"schema_version": 5, "observation_sets": observation_sets,
              "schedule_sha256": fingerprint, "parent_sha256": schedule["parent_sha256"],
              "schedule": relative_reference(destination, root / "validation.json"),
              "contrasts": contrasts,
              "question": plan.get("question"), "options": options, "scoring": scoring, "risk": risk,
              "target": parent["config"]["data"]["target_column"],
              "unit": public_unit(parent, parent["target"]),
              "parent_train_count": int(np.count_nonzero(observation_index(parent)["partition"] == "train")),
              "folds": schedule["folds"], "summaries": summaries, "runs": runs, "subjects": subjects}
    result.update(planned_trials=schedule["planned_trials"], planned_outer_predictions=schedule["planned_outer_predictions"],
                  unassessed_train_ids=schedule["unassessed_train_ids"], final_history=plan.get("final_history", "unknown"),
                  parent_final_exposure=schedule["parent_final_exposure"], assignment_attributes=schedule["assignment_attributes"])
    planned_folds = len(schedule["folds"])
    result["execution"] = {"status": "validation_finished" if completed_folds == planned_folds else "validation_incomplete",
                           "planned_folds": planned_folds,
                           "completed_folds": completed_folds,
                           "scored_procedure_repeats": sum((row["scores"] or {}).get(scoring["primary"]) is not None for row in summaries),
                           "planned_procedure_repeats": len(summaries)}
    path = write_json(output / "result.json", result)
    write_json(output / "manifest.json", {"schema_version": 5, "kind": "validation_result", "result_sha256": digest(path)})


def read_validation_result(directory):
    directory = Path(directory).resolve()
    manifest = read_json(directory / "manifest.json")
    path = directory / "result.json"
    if (manifest.get("kind") != "validation_result" or manifest.get("schema_version") != 5
            or digest(path) != manifest["result_sha256"]):
        raise ValueError("Cross-validation result differs from its manifest")
    result = read_json(path)
    if result.get("schema_version") != 5:
        raise ValueError("Unsupported cross-validation result version")
    for source in result["observation_sets"].values():
        name = source["file"]
        if Path(name).name != name or digest(directory / name) != source["sha256"]:
            raise ValueError("Cross-validation observations changed")
    for subject in result["subjects"]:
        for field in ("prediction", "table"):
            name = subject[field]
            if Path(name).name != name or digest(directory / name) != subject[field + "_sha256"]:
                raise ValueError("Cross-validation subject evidence changed")
    return result


def run_validation(prepared, *, run_dir, external_discovery=False, invocation=None):
    """Run a declared experiment, reuse verified completed folds, and publish a new collection."""
    from tempfile import mkdtemp

    refs, _ = load_prepared_run(prepared)
    root = Path(run_dir).resolve()
    if not (root / "validation.json").exists():
        try:
            prepare_validation(prepared, run_dir=root)
        except FileExistsError:
            if not (root / "validation.json").is_file():
                raise
    _, schedule, _, _, _ = read_schedule(root)
    if schedule["parent_sha256"] != digest(refs["run"]):
        raise ValueError("Validation run belongs to a different preparation")
    for assignment in schedule["folds"]:
        repeat, fold = assignment["repeat"], assignment["fold"]
        child = root / f"repeat-{repeat}" / f"fold-{fold}"
        if invocation is not None and (child / "failure.json").is_file():
            if read_json(child / "failure.json").get("invocation") == invocation:
                continue
        try:
            run_validation_fold(root, repeat, fold, external_discovery=external_discovery, invocation=invocation)
        except FoldExecutionFailed:
            continue
    collection = Path(mkdtemp(prefix="collection-", dir=root))
    return compare_validation(root, run_dir=collection / "result")
