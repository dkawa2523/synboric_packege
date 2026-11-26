"""Known-covariance EIV profiles, using the same explicit latent fit objective."""

from copy import deepcopy
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import chi2

from ...data import digest, value_digest, write_json
from ...eiv import measurements, saved_fit, solve_eiv, trial_record
from ...estimation import fit_binding, fit_prediction_record, write_fit
from ...question_results import (
    QUESTION_SCHEMA_VERSION,
    compile_question,
    profile_questions,
    quantity_function,
    resolve_questions,
)
from ...units import EVIDENCE_COORDINATE_POLICY


def fit_evidence(record, context, solution, directory, index):
    evidence = saved_fit(solution)
    binding = value_digest({"fit_binding": fit_binding(context), "measurement": evidence["observation_model_sha256"],
                            "source_equation": record["equation"]})
    validation = dict(status="verified", binding_sha256=binding, fit_feasible=True,
                      scope="Every latent row, frozen prediction guard, declared constraints and covariance factor checked")
    path = write_fit(Path(directory) / f"fit_{index}.json", record, context, solution["equation"],
                     variant="eiv_likelihood_fit", metadata={"method": "eiv", "eiv": evidence, "prediction_record": solution["prediction_record"],
                                                          "observation_model": evidence, "inference_validation": validation})
    return path, validation


def run(context, records, rows, arrays, directory, options):

    directory, results = Path(directory), []
    for index, record in enumerate(records):
        if options.get("ids") and record["id"] not in options["ids"]:
            continue
        try:
            model = measurements(record, context, arrays)
            if model["covariance_kind"] != "known":
                raise ValueError("Estimated covariance requires replicate_uncertainty; uncalibrated Wilks intervals are not emitted")
            budget = {key: options[key] for key in ("max_wall_seconds", "max_evaluations", "tolerance") if key in options}
            fit = solve_eiv(record, context, arrays, options=budget, model=model)
            if fit["response_enforcement"] == "soft":
                raise ValueError("Soft response penalties are not a likelihood; no EIV likelihood CI")
            base = trial_record(record, fit["parameter_names"], [fit["equation"]["parameters"][n]["value"] for n in fit["parameter_names"]])
            path, validation = fit_evidence(record, context, fit, directory, index)
            profiles = []
            for selected in resolve_questions(context, options, parameters=fit["equation"]["parameters"], record=record):
                request = selected["_required_request"]
                noise = request["observation_model"]
                if noise.get("family") != "gaussian_eiv" or noise.get("measurement_model_sha256") != value_digest(model["errors"]):
                    raise ValueError("EIV interval question differs from the frozen measurement model")
                confidence = request["confidence_level"]
                definition = compile_question(base, context, selected)
                definition["curve_sampling"] = {"kind": "scan" if "step" in selected else "endpoints",
                                                "range": list(selected["range"]), "step": selected.get("step")}
                quantity = quantity_function(definition, context)
                center, increment = quantity(base), float(chi2.ppf(confidence, 1) / 2)
                low, high = selected["range"]
                if not low <= center <= high:
                    raise ValueError("The declared EIV quantity scan must contain the named optimum")
                states, failures = {float(center): fit}, {}
                objective_tolerance = 1e-5 * max(1, increment)
                numerical_scope = {"extent": "local_numerical",
                                   "meaning": "Known-covariance Wilks approximation; no global or finite-sample coverage guarantee"}

                def point(value, states=states, fit=fit, center=center, base=base, model=model,
                          budget=budget, quantity=quantity, increment=increment, failures=failures,
                          quantity_scale=high-low, quantity_tolerance=definition["scan_tolerance"]):
                    value = float(value)
                    if value in failures:
                        raise ValueError(failures[value])
                    if value not in states:
                        try:
                            result = fit if value == center else solve_eiv(
                                base, context, arrays, model=model,
                                options={**budget, "initial_latent": fit["latent_sites"]},
                                quantity=quantity, quantity_value=value,
                                quantity_scale=quantity_scale, quantity_tolerance=quantity_tolerance,
                            )
                        except (ValueError, TypeError, np.linalg.LinAlgError) as error:
                            failures[value] = str(error)
                            raise ValueError(str(error)) from error
                        if result["measurement_nll"] < fit["measurement_nll"] - 1e-6:
                            failures[value] = "Profile point improves the named EIV baseline; no interval established"
                            raise ValueError(failures[value])
                        states[value] = result
                    return states[value]["measurement_nll"] - fit["measurement_nll"] - increment

                accepted, reasons = {}, {}
                for side, limit in (("left", low), ("right", high)):
                    try:
                        below, failed, trial = 0., 1., 1.
                        bracket = None
                        for _ in range(50):
                            scan = center + trial * (limit - center)
                            try:
                                excess = point(scan)
                            except ValueError as error:
                                if "improves the named EIV baseline" in str(error):
                                    raise
                                failed = trial
                            else:
                                if excess >= 0:
                                    bracket = scan
                                    break
                                if trial == 1:
                                    raise ValueError("Scan limit is reached below the likelihood threshold")
                                below = trial
                            trial = (below + failed) / 2
                            if abs((failed - below) * (limit - center)) <= definition["scan_tolerance"]:
                                break
                        if bracket is None:
                            raise ValueError("No verified likelihood-threshold bracket before the failed scan boundary; all attempted points retained")
                        endpoint, root = brentq(point, min(center, bracket), max(center, bracket),
                                                xtol=definition["scan_tolerance"], maxiter=50, full_output=True, disp=False)
                        if not root.converged:
                            raise ValueError(f"EIV likelihood-threshold root did not converge: {root.flag}")
                        endpoint = float(endpoint)
                        if abs(point(endpoint)) > objective_tolerance:
                            raise ValueError("EIV profile crossing fails the independent objective tolerance")
                        accepted[side], reasons[side] = endpoint, None
                    except ValueError as error:
                        accepted[side], reasons[side] = None, str(error)
                if "step" in selected:
                    for value in np.arange(low, high + selected["step"] / 2, selected["step"]):
                        if value <= high:
                            try:
                                point(value)
                            except ValueError:
                                continue
                ordered = sorted(states.keys() | failures.keys())
                profiles.append({**definition, "compiled_definition": deepcopy(definition),
                                 "name": selected.get("expression", selected["id"]),
                                 "quantity_id": selected["quantity_id"], "kind": "latent EIV profile; covariance known, local numerical solves",
                                 "confidence_level": confidence, "threshold_increment": increment,
                                 "optimum_value": center,
                                 "fit_parameters": {name: fit["equation"]["parameters"][name]["value"] for name in fit["parameter_names"]},
                                 "x": ordered, "valid": [v in states for v in ordered],
                                 "actual_x": [quantity(states[v]["prediction_record"]) if v in states else None for v in ordered],
                                 "invalid_reason": [failures.get(v) for v in ordered],
                                 "objective": [states[v]["measurement_nll"] if v in states else None for v in ordered],
                                 "delta_nll": [states[v]["measurement_nll"] - fit["measurement_nll"] if v in states else None for v in ordered],
                                 "parameters": [[states[v]["equation"]["parameters"][n]["value"] for n in fit["parameter_names"]] if v in states else None for v in ordered],
                                 "parameter_names": fit["parameter_names"], "latent_states": [states[v]["latent_sites"] if v in states else None for v in ordered],
                                 "accepted_endpoints": accepted, "native_endpoints": accepted,
                                 "retcodes": {side: "Identifiable" if endpoint is not None else "Unavailable" for side, endpoint in accepted.items()},
                                 "endpoint_validation": {"all_verified": all(v is not None for v in accepted.values()),
                                                         "independent_feasibility": True, "reasons": reasons,
                                                         "endpoint_kinds": {side: "likelihood_threshold" if endpoint is not None else "unavailable"
                                                                            for side, endpoint in accepted.items()},
                                                         "delta_nll": {side: states[endpoint]["measurement_nll"] - fit["measurement_nll"]
                                                                       if endpoint is not None else None for side, endpoint in accepted.items()},
                                                         "threshold_increment": increment, "objective_tolerance": objective_tolerance,
                                                         "scope": deepcopy(numerical_scope),
                                                         "validation_scope": "Accepted local latent solves: coefficient feasibility, latent input/guard/target conditions, declared solver constraints and quantity equality checked; measurement NLL recomputed and compared with the named baseline and threshold. No global profile optimum or physical-bound endpoint certification"},
                                 "crossing_status": "verified threshold crossings; conditional interval" if all(v is not None for v in accepted.values())
                                                    else "threshold crossing not verified in all directions; interval unavailable, native coordinates retained",
                                 "numerical_scope": numerical_scope})
            native = dict(profiles=profiles, quantities=[], optimum=[fit["equation"]["parameters"][n]["value"] for n in fit["parameter_names"]],
                          objective_min=fit["measurement_nll"], solver=fit["solver"], parameter_names=fit["parameter_names"],
                          eiv=saved_fit(fit))
            raw_path = write_json(directory / f"eiv_profile_{index}.json", native)
            item = dict(id=record["id"],
                        **({"parent_id": record["id"], "prediction_record": fit_prediction_record(record, path)}
                           if validation["status"] == "verified" and validation.get("fit_feasible") is True else {}),
                        outcome="ok", native=native, fit_artifact=str(path), fit_sha256=digest(path),
                        native_artifact=str(raw_path), native_sha256=digest(raw_path),
                        inference_validation=validation, question_schema_version=QUESTION_SCHEMA_VERSION, estimand="latent_relation",
                        confidence_level=confidence, meaning="Known measurement covariance; fixed structure, latent inputs profiled; local asymptotic interval")
            item["questions"] = profile_questions(item, coordinate_policy=EVIDENCE_COORDINATE_POLICY)
            results.append(item)
        except (ValueError, TypeError, np.linalg.LinAlgError) as error:
            results.append(dict(id=record["id"], outcome="unavailable", reason=str(error), questions=[]))
    return dict(result_kind="evidence.profile/v1", coordinate_policy=EVIDENCE_COORDINATE_POLICY, results=results,
                outcome="ok" if any(item["outcome"] == "ok" for item in results) else "unavailable",
                method_variant="latent_eiv_known_covariance", assumptions="Independent Gaussian measurement rows, fixed covariance and explicit equation")
