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
from ...parameters import free_parameter_names
from ...question_results import QUESTION_SCHEMA_VERSION, compile_question, quantity_function, resolve_questions
from ...units import EVIDENCE_COORDINATE_POLICY
from .eiv_profiles import fit_evidence


def scheduled_result(records, options):
    """Data-only planned states, also written before a worker can start."""
    count, seed = options.get("draws"), options.get("seed")
    if type(count) is not int or count < 2 or type(seed) is not int or seed < 0:
        raise ValueError("Bootstrap requires explicit draws>=2 and a nonnegative integer seed")
    results = []
    for index, record in enumerate(records):
        if options.get("ids") and record["id"] not in options["ids"]:
            continue
        draws = [dict(index=i, seed_sequence=[seed, index, i], status="not_started") for i in range(count)]
        item = dict(id=record["id"], outcome="unavailable", draws=draws, planned_draws=count,
                    question_schema_version=QUESTION_SCHEMA_VERSION, estimand="latent_relation", questions=[])
        results.append(item)
    return dict(result_kind="evidence.bootstrap/v1", coordinate_policy=EVIDENCE_COORDINATE_POLICY,
                outcome="unavailable", results=results,
                method_variant="raw-replicate parametric equal-tail percentile bootstrap",
                assumptions="Independent Gaussian rows, fixed replicate sites/error groups, plug-in latent design; local, no finite-sample guarantee")


def run(context, records, rows, arrays, directory, options):

    started, directory = time.monotonic(), Path(directory)
    result = scheduled_result(records, options)
    results, count = result["results"], options["draws"]
    budget = {key: options[key] for key in ("max_wall_seconds", "max_evaluations", "tolerance") if key in options}
    known = {record["id"]: record for record in records}
    write_json(directory / "progress.json", result)
    for item in results:
        index, record = item["draws"][0]["seed_sequence"][1], known[item["id"]]
        draws = item["draws"]
        try:
            if time.monotonic() - started >= options.get("max_wall_seconds", 120):
                raise ValueError("Overall bootstrap wall budget exhausted before this candidate started")
            model = measurements(record, context, arrays)
            if model["covariance_kind"] != "replicates":
                raise ValueError("replicate_uncertainty requires declared within-site covariance estimation")
            fit = solve_eiv(record, context, arrays, model=model, options=budget)
            if fit["response_enforcement"] == "soft":
                raise ValueError("Soft response penalties do not define a statistical bootstrap interval")
            if not fit["response_feasible"]:
                raise ValueError("Named bootstrap fit fails the saved response checks")
            base = trial_record(record, fit["parameter_names"], [fit["equation"]["parameters"][n]["value"] for n in fit["parameter_names"]])
            definitions, functions = [], []
            for selected in resolve_questions(context, options, parameters=fit["equation"]["parameters"], record=record):
                if "step" in selected:
                    raise ValueError("Percentile bootstrap does not fabricate a profile curve; omit curve step")
                request = selected["_required_request"]
                noise = request["observation_model"]
                if noise.get("family") != "gaussian_eiv" or noise.get("measurement_model_sha256") != value_digest(model["errors"]):
                    raise ValueError("Bootstrap question differs from the frozen measurement model")
                confidence = request["confidence_level"]
                if count * (1 - confidence) / 2 < 1 - 1e-12:
                    raise ValueError("Insufficient planned draws to resolve both requested percentile tails")
                definition = compile_question(base, context, selected)
                definitions.append((selected, definition))
                functions.append(quantity_function(definition, context))
            path, validation = fit_evidence(record, context, fit, directory, index)
            item.update(fit_artifact=str(path), fit_sha256=digest(path), inference_validation=validation, eiv=saved_fit(fit))
            if validation["status"] == "verified" and validation.get("fit_feasible") is True:
                item["prediction_record"] = fit_prediction_record(record, path)
                item["parent_id"] = record["id"]
            centers = []
            for function in functions:
                value, reason = None, None
                if validation["status"] != "verified" or validation.get("fit_feasible") is not True:
                    reason = "Named bootstrap fit is not verified and feasible; no baseline quantity value certified"
                else:
                    try:
                        value = function(base)
                        if not np.isfinite(value):
                            raise ValueError("Baseline quantity evaluator returned a nonfinite value")
                    except (ValueError, TypeError, OverflowError, FloatingPointError) as error:
                        value, reason = None, str(error)
                centers.append((value, reason))
            latent_X, prediction = np.asarray(fit["latent_X"]), np.asarray(fit["prediction"])
            target = model["schema"]["target"]["column"]
            mean = np.column_stack([prediction if column == target else latent_X[:, model["columns"].index(column)]
                                    for column in model["measurement_columns"]])
            for draw in draws:
                if time.monotonic() - started >= options.get("max_wall_seconds", 120):
                    draw["reason"] = "Overall bootstrap wall budget exhausted"
                    continue
                draw["status"] = "running"
                write_json(directory / "progress.json", result)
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
                    refit = solve_eiv(base, context, arrays, model=generated, options=budget)
                    if not refit["response_feasible"]:
                        raise ValueError("Replicate refit failed saved response checks")
                    candidate = trial_record(base, refit["parameter_names"], [refit["equation"]["parameters"][n]["value"] for n in refit["parameter_names"]])
                    draw.update(status="ok", observed_X=X.tolist(), observed_y=y.tolist(),
                                fit=saved_fit(refit), parameters=refit["equation"]["parameters"],
                                quantities={selected["quantity_id"]: function(candidate)
                                            for (selected, _), function in zip(definitions, functions, strict=True)})
                except (ValueError, TypeError, np.linalg.LinAlgError) as error:
                    draw.update(status="failed", reason=str(error))
                write_json(directory / "progress.json", result)
            all_ok = all(draw["status"] == "ok" for draw in draws)
            item["outcome"] = "ok" if all_ok else "unavailable"
            item["reason"] = None if all_ok else "Not every planned replicate succeeded; formal percentile intervals are unavailable"
            for (selected, definition), (center, center_reason) in zip(definitions, centers, strict=True):
                confidence = selected["_required_request"]["confidence_level"]
                endpoints = None
                if all_ok:
                    tail = (1 - confidence) / 2
                    endpoints = np.quantile([draw["quantities"][selected["quantity_id"]] for draw in draws], [tail, 1 - tail], method="inverted_cdf").tolist()
                local = selected["scope"]["extent"] == "local_numerical"
                item["questions"].append(dict(
                    kind="conditional_interval", estimand="latent_relation", quantity=selected["quantity_id"], question_id=selected["question_id"],
                    **{key: deepcopy(definition[key]) for key in ("response_quantity", "coefficient_family") if key in definition},
                    compiled_definition=deepcopy(definition),
                    definition=definition["definition"], quantity_binding=definition["quantity_binding"],
                    request=definition["request"], unit=definition["unit"], coordinate_role=definition["coordinate_role"],
                    optimum_value=center, optimum_value_reason=center_reason,
                    confidence_level=confidence, status="established" if all_ok and local else "undetermined",
                    endpoints=endpoints if local else None, numerical_endpoints=endpoints,
                    scope={"extent": "local_numerical", "method": "parametric percentile bootstrap", "draws": count},
                    fit_artifact=str(path), fit_sha256=digest(path), inference_validation=validation,
                    assumptions=result["assumptions"], percentile_method="inverted_cdf", planned_draws=count,
                    successful_draws=sum(draw["status"] == "ok" for draw in draws),
                    monte_carlo_resolution=1 / count, tail_expected_draws=count * (1 - confidence) / 2,
                    meaning="Both tails from all scheduled raw-replicate refits; covariance re-estimated each time; no finite-sample or full-domain guarantee"))
        except (ValueError, TypeError, np.linalg.LinAlgError) as error:
            item["reason"] = str(error)
        result["outcome"] = "ok" if any(entry["outcome"] == "ok" for entry in results) else "unavailable"
        write_json(directory / "progress.json", result)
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
        if "eiv" in item:
            validate_saved_fit(item["prediction_record"], item["eiv"])
            for draw in item["draws"]:
                if draw["status"] == "ok":
                    names = free_parameter_names(item["prediction_record"]["equation"])
                    candidate = trial_record(item["prediction_record"], names, [draw["parameters"][n]["value"] for n in names])
                    if candidate["equation"]["parameters"] != draw["parameters"]:
                        raise ValueError("Bootstrap draw changed fixed/shared coefficient declarations")
                    validate_saved_fit(candidate, draw["fit"])
                    if any(not np.isfinite(v) for v in draw["quantities"].values()):
                        raise ValueError("A successful bootstrap draw has invalid saved quantities")
        all_ok = all(draw["status"] == "ok" for draw in item["draws"])
        for question in item["questions"]:
            if (question.get("endpoints") is not None or question.get("numerical_endpoints") is not None) and not all_ok:
                raise ValueError("Formal bootstrap endpoints cannot use a successful subset")
            if all_ok and question.get("numerical_endpoints") is not None:
                confidence = question["confidence_level"]
                if count * (1 - confidence) / 2 < 1 - 1e-12 or question.get("percentile_method") != "inverted_cdf":
                    raise ValueError("Saved bootstrap tail resolution or quantile convention is invalid")
                tail = (1 - confidence) / 2
                expected = np.quantile([draw["quantities"][question["quantity"]] for draw in item["draws"]],
                                       [tail, 1-tail], method="inverted_cdf")
                if not np.array_equal(expected, question["numerical_endpoints"]):
                    raise ValueError("Bootstrap endpoints disagree with its complete scheduled draws")
    return result
