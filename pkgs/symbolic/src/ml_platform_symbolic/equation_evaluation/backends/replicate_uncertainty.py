"""Equal-tail parametric percentile intervals for contrast-estimated covariance.

Every scheduled raw-replicate draw is retained, including failure/not-started.
These are local plug-in bootstrap intervals, not finite-sample guarantees.
"""

import time
from copy import deepcopy
from pathlib import Path

import numpy as np

from ...data import digest, value_digest, write_json
from ...eiv import measurements, saved_fit, solve_eiv, trial_record, validate_saved_fit
from ...estimation import fit_prediction_record
from ...metrics import empirical_endpoints, empirical_tail_ranks
from ...parameters import free_parameter_names
from ...question_results import QUESTION_SCHEMA_VERSION, compile_question, quantity_function, resolve_questions, unavailable_interval
from ...units import EVIDENCE_COORDINATE_POLICY
from .eiv_profiles import fit_evidence


def scheduled_result(context, records, options):
    """Retain the full question and raw-replicate schedule before starting."""
    count, seed = options.get("draws"), options.get("seed")
    if type(count) is not int or count < 2 or type(seed) is not int or seed < 0:
        raise ValueError("Bootstrap requires explicit draws>=2 and a nonnegative integer seed")
    results = []
    for index, record in enumerate(records):
        if options.get("ids") and record["id"] not in options["ids"]:
            continue
        draws = [dict(index=i, seed_sequence=[seed, index, i], status="not_started") for i in range(count)]
        questions = [unavailable_interval(context, record, scan, "Not started", execution_status="not_started")
                     for scan in options["questions"]]
        item = dict(id=record["id"], outcome="unavailable", draws=draws, planned_draws=count,
                    question_schema_version=QUESTION_SCHEMA_VERSION, estimand="latent_relation", questions=questions)
        results.append(item)
    return dict(result_kind="evidence.bootstrap/v1", coordinate_policy=EVIDENCE_COORDINATE_POLICY,
                outcome="unavailable", results=results,
                method_variant="raw-replicate parametric equal-tail percentile bootstrap",
                assumptions="Independent Gaussian rows, fixed replicate sites/error groups, plug-in latent design; local, no finite-sample guarantee")


def finish_progress(result, reason, *, outcome):
    """Only completed question intervals can survive a stopped worker."""
    for item in result["results"]:
        for question in item["questions"]:
            if question.get("execution_status") == "running":
                question.update(execution_status="interrupted", reason=reason)
            elif question.get("execution_status") == "not_started":
                question["reason"] = reason + "; question not started"
        for draw in item["draws"]:
            if draw["status"] == "running":
                draw.update(status="interrupted", reason=reason)
        if item["outcome"] != "ok":
            item.setdefault("reason", reason)
    return {**result, "outcome": outcome, "reason": reason}


def _quantity_value(function, record):
    try:
        value = function(record)
        if not np.isfinite(value):
            raise ValueError("Quantity evaluator returned a nonfinite value")
        return value, None
    except (ValueError, TypeError, ArithmeticError, np.linalg.LinAlgError) as error:
        return None, str(error)


def run(context, records, rows, arrays, directory, options):
    started, directory = time.monotonic(), Path(directory)
    result = scheduled_result(context, records, options)
    results, count = result["results"], options["draws"]
    budget = {key: options[key] for key in ("max_wall_seconds", "max_evaluations", "tolerance") if key in options}
    known = {record["id"]: record for record in records}
    progress = directory / "progress.json"
    write_json(progress, result)
    for item in results:
        index, record = item["draws"][0]["seed_sequence"][1], known[item["id"]]
        draws = item["draws"]
        try:
            if time.monotonic() - started >= options.get("max_wall_seconds", 120):
                raise ValueError("Overall bootstrap wall budget exhausted before this candidate started")
            model = measurements(record, context, arrays)
            if model["covariance_kind"] != "replicates":
                raise ValueError("replicate_uncertainty requires declared within-site covariance estimation")
            fit = solve_eiv(record, context, arrays, model=model, options=budget, likelihood_only=True)
            base = fit["prediction_record"]
            path, validation, evidence, _ = fit_evidence(record, context, fit, directory, index)
            item.update(fit_artifact=path.name, fit_sha256=digest(path), inference_validation=validation, eiv=evidence,
                        prediction_record=fit_prediction_record(record, path, artifact_reference=path.name), parent_id=record["id"])
        except (ValueError, TypeError, np.linalg.LinAlgError) as error:
            reason = str(error)
            item["reason"] = reason
            for question in item["questions"]:
                question.update(execution_status="blocked_by_fit", reason=reason)
            write_json(progress, result)
            continue

        functions, ranks_by_question = {}, {}
        for question, scan in zip(item["questions"], options["questions"], strict=True):
            question.update(fit_artifact=path.name, fit_sha256=item["fit_sha256"], inference_validation=validation)
            try:
                [selected] = resolve_questions(context, {"questions": [scan]},
                                               parameters=fit["equation"]["parameters"], record=record)
                if "step" in selected:
                    raise ValueError("Percentile bootstrap does not fabricate a profile curve; omit curve step")
                noise = question["request"]["observation_model"]
                if noise.get("family") != "gaussian_eiv" or noise.get("measurement_model_sha256") != value_digest(model["errors"]):
                    raise ValueError("Bootstrap question differs from the frozen measurement model")
                ranks, tail_count = empirical_tail_ranks(count, question["confidence_level"])
                definition = compile_question(base, context, selected)
                function = quantity_function(definition, context)
                center, center_reason = _quantity_value(function, base)
                functions[question["question_id"]] = function
                ranks_by_question[question["question_id"]] = ranks
                question.update(execution_status="running", reason="Running scheduled raw-replicate refits",
                    **{key: deepcopy(definition[key]) for key in ("response_quantity", "coefficient_family") if key in definition},
                    compiled_definition=deepcopy(definition), quantity_binding=definition["quantity_binding"],
                    coordinate_role=definition["coordinate_role"], optimum_value=center, optimum_value_reason=center_reason,
                    scope={"extent": "local_numerical", "method": "parametric percentile bootstrap", "draws": count},
                    assumptions=result["assumptions"], percentile_method="inverted_cdf", planned_draws=count,
                    monte_carlo_resolution=1 / count, tail_expected_draws=tail_count,
                    meaning="Both tails from all scheduled raw-replicate refits; covariance re-estimated each time; no finite-sample or full-domain guarantee")
            except (ValueError, TypeError, ArithmeticError, np.linalg.LinAlgError) as error:
                question.update(execution_status="failed", reason=str(error))

        if not functions:
            item["reason"] = "No question could be evaluated"
            write_json(progress, result)
            continue
        latent_X, prediction = np.asarray(fit["latent_X"]), np.asarray(fit["prediction"])
        target = model["schema"]["target"]["column"]
        mean = np.column_stack([prediction if column == target else latent_X[:, model["columns"].index(column)]
                                for column in model["measurement_columns"]])
        for draw in draws:
            if time.monotonic() - started >= options.get("max_wall_seconds", 120):
                draw["reason"] = "Overall bootstrap wall budget exhausted"
                continue
            draw["status"] = "running"
            write_json(progress, result)
            try:
                random = np.random.default_rng(np.random.SeedSequence(draw["seed_sequence"]))
                measured = mean + np.einsum("nij,nj->ni", model["factors"], random.standard_normal(mean.shape))
                X, y = latent_X.copy(), prediction.copy()
                for j, column in enumerate(model["measurement_columns"]):
                    if column == target:
                        y = measured[:, j]
                    else:
                        X[:, model["columns"].index(column)] = measured[:, j]
                generated = measurements(base, context, arrays, replacement=dict(X=X, y=y))
                refit = solve_eiv(base, context, arrays, model=generated, options=budget, likelihood_only=True)
                quantities, failures = {}, {}
                for question_id, function in functions.items():
                    value, reason = _quantity_value(function, refit["prediction_record"])
                    if reason is None:
                        quantities[question_id] = value
                    else:
                        failures[question_id] = reason
                draw.update(status="ok", observed_X=X.tolist(), observed_y=y.tolist(), fit=saved_fit(refit),
                            parameters=refit["equation"]["parameters"], quantities=quantities, quantity_failures=failures)
            except (ValueError, TypeError, np.linalg.LinAlgError) as error:
                draw.update(status="failed", reason=str(error))
            write_json(progress, result)

        all_ok = all(draw["status"] == "ok" for draw in draws)
        item["outcome"] = "ok" if all_ok else "unavailable"
        item["reason"] = None if all_ok else "Not every planned replicate succeeded; percentile endpoints are unavailable"
        for question in item["questions"]:
            question_id = question["question_id"]
            if question_id not in functions:
                continue
            values = [draw["quantities"][question_id] for draw in draws
                      if draw["status"] == "ok" and question_id in draw["quantities"]]
            endpoints = None
            reason = "The bootstrap percentiles describe the simulated refits; statistical confidence support has not been established"
            if len(values) == count:
                endpoints = empirical_endpoints(values, ranks_by_question[question_id])
                if question["optimum_value"] is None:
                    reason = "The named baseline did not establish a finite value for this question"
            else:
                reason = "Not every planned refit gave a finite value for this question"
            question.update(status="undetermined", execution_status="completed", reason=reason, endpoints=None,
                            statistical_support={"status": "unavailable", "reason": reason},
                            numerical_endpoints=endpoints, successful_draws=len(values))
        result["outcome"] = "ok" if any(entry["outcome"] == "ok" for entry in results) else "unavailable"
        write_json(progress, result)
    return result


def read_replicate_result(path):
    """Read the current self-contained evaluation through its shared data-only boundary."""
    from ..api import read_evaluation_result

    result = read_evaluation_result(path)
    if result.get("result_kind") != "evidence.bootstrap/v1":
        raise ValueError("Unexpected saved evaluation kind")
    return result


def _validate_replicate_result(result):
    """Keep the analysis owner's saved scientific evidence checks."""
    if result.get("result_kind") != "evidence.bootstrap/v1" or result.get("coordinate_policy") != EVIDENCE_COORDINATE_POLICY:
        raise ValueError("Expected current raw-replicate bootstrap evidence")
    for item in result["results"]:
        count = item["planned_draws"]
        if type(count) is not int or count < 2 or len(item["draws"]) != count:
            raise ValueError("Bootstrap evidence must retain every scheduled draw")
        if [draw["index"] for draw in item["draws"]] != list(range(count)):
            raise ValueError("Bootstrap scheduled draw identities changed")
        if any(draw["status"] not in {"not_started", "running", "interrupted", "failed", "ok"} for draw in item["draws"]):
            raise ValueError("Unknown saved bootstrap draw status")
        expected_questions = {q["question_id"] for q in item["questions"] if q.get("compiled_definition") is not None}
        if "eiv" in item:
            validate_saved_fit(item["prediction_record"], item["eiv"])
            for draw in item["draws"]:
                if draw["status"] == "ok":
                    names = free_parameter_names(item["prediction_record"]["equation"])
                    candidate = trial_record(item["prediction_record"], names, [draw["parameters"][n]["value"] for n in names])
                    if candidate["equation"]["parameters"] != draw["parameters"]:
                        raise ValueError("Bootstrap draw changed fixed/shared coefficient declarations")
                    validate_saved_fit(candidate, draw["fit"])
                    values, failures = draw["quantities"], draw["quantity_failures"]
                    if (set(values) & set(failures) or (set(values) | set(failures)) != expected_questions
                            or any(not np.isfinite(v) for v in values.values())
                            or any(not isinstance(reason, str) or not reason for reason in failures.values())):
                        raise ValueError("A successful bootstrap refit must retain each quantity value or failure")
        all_ok = all(draw["status"] == "ok" for draw in item["draws"])
        for question in item["questions"]:
            name = question["question_id"]
            if question.get("status") == "unavailable" and (
                    not question.get("reason") or question.get("endpoints") is not None or question.get("numerical_endpoints") is not None):
                raise ValueError("Unavailable bootstrap question lacks its failure reason or carries an interval")
            values = [draw["quantities"][name] for draw in item["draws"] if draw["status"] == "ok" and name in draw["quantities"]]
            if question.get("execution_status") == "completed" and question.get("successful_draws") != len(values):
                raise ValueError("Bootstrap question count differs from its finite scheduled values")
            if (question.get("endpoints") is not None or question.get("status") == "established"
                    or question.get("execution_status") == "completed" and
                    question.get("statistical_support") != {"status": "unavailable", "reason": question.get("reason")}):
                raise ValueError("Bootstrap percentiles require explicitly unestablished statistical confidence support")
            if (question.get("endpoints") is not None or question.get("numerical_endpoints") is not None) and len(values) != count:
                raise ValueError("Formal bootstrap endpoints cannot use a successful subset")
            if all_ok and question.get("numerical_endpoints") is not None:
                ranks, tail_count = empirical_tail_ranks(count, question["confidence_level"])
                if question.get("percentile_method") != "inverted_cdf" or question.get("tail_expected_draws") != tail_count:
                    raise ValueError("Saved bootstrap tail resolution or quantile convention is invalid")
                if empirical_endpoints(values, ranks) != question["numerical_endpoints"]:
                    raise ValueError("Bootstrap endpoints disagree with its complete scheduled draws")
    return result
