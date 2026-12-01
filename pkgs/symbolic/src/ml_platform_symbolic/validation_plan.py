"""Cross-validation assignments bound to the original, prepared Train observations."""

from pathlib import Path
from collections.abc import Callable
from decimal import Decimal, InvalidOperation
import re
from typing import NamedTuple

import numpy as np
import pandas as pd

from ._version import runtime_identity
from .data import atomic_open, digest, frozen_labels, independent_group_column, load_prepared, load_prepared_run
from .data import new_directory, observation_index, prepare, read_json, relative_reference, study_label_columns
from .data import value_digest, write_json


def _balanced(rows, units, count, rng, options):
    unique, inverse, sizes = np.unique(units[rows], return_inverse=True, return_counts=True)
    if count > len(unique):
        raise ValueError("Validation splits exceed independent units")
    order = rng.permutation(len(unique))
    order = order[np.argsort(-sizes[order], kind="stable")]
    totals = np.zeros(count, dtype=int)
    assignment = np.empty(len(unique), dtype=int)
    for group in order:
        fold = int(np.argmin(totals))
        assignment[group] = fold
        totals[fold] += sizes[group]
    for fold in range(count):
        test = assignment[inverse] == fold
        yield rows[~test], rows[test]


def _forward(rows, units, count, rng, options):
    times, inverse = np.unique(units[rows], return_inverse=True)
    if len(times) < count + 1:
        raise ValueError("Forward validation needs an initial training window and distinct evaluation times")
    for block in np.array_split(np.arange(len(times)), count + 1)[1:]:
        train = rows[inverse < block[0] - options["gap"]]
        if not len(train):
            raise ValueError("Forward gap exhausts the training window")
        yield train, rows[(inverse >= block[0]) & (inverse <= block[-1])]


def _rolling(rows, units, count, rng, options):
    times, inverse = np.unique(units[rows], return_inverse=True)
    width, horizon, gap = options["train_size"], options["test_size"], options["gap"]
    if len(times) < width + gap + horizon:
        raise ValueError("Rolling validation requires at least one complete training, gap and assessment window")
    for start in range(width + gap, len(times) - horizon + 1, horizon):
        end = start - gap
        train = rows[(inverse >= end - width) & (inverse < end)]
        yield train, rows[(inverse >= start) & (inverse < start + horizon)]


def _ordered_times(labels):
    """Rank frozen time readings once, preserving numeric order and ties across spellings."""
    tokens, inverse = np.unique(labels, return_inverse=True)
    try:
        times = [Decimal(str(token)) for token in tokens]
    except InvalidOperation:
        timestamps = pd.to_datetime(tokens, utc=True, errors="raise", format="ISO8601")
        if timestamps.hasnans:
            raise ValueError("Missing validation timestamp")
        # pandas normalizes offsets but truncates fractional seconds after nine places.
        # Retain those digits when ordering instants within the same UTC nanosecond.
        times = []
        for ns, token in zip(timestamps.asi8, tokens, strict=True):
            tail = re.search(r"[.,]\d{9}(\d+)", token)
            times.append((ns, tail[1].rstrip("0") if tail else ""))
    else:
        if not all(value.is_finite() for value in times):
            raise ValueError("Nonfinite validation time")
    ranks = {value: index for index, value in enumerate(sorted(set(times)))}
    return np.array([ranks[value] for value in times])[inverse]


# Window sizes and gaps count distinct timestamps. Inner selection in a time window
# always uses earlier observations to predict later ones, including in nested CV.
class SplitMethod(NamedTuple):
    column: str | None
    outer: Callable
    inner: Callable
    sizes: tuple
    time_ordered: bool = False


_SPLIT_METHODS = {
    "kfold": SplitMethod(None, _balanced, _balanced, ("n_splits",)),
    "group_kfold": SplitMethod("group_column", _balanced, _balanced, ("n_splits",)),
    "forward": SplitMethod("time_column", _forward, _forward, ("n_splits",), True),
    "rolling": SplitMethod("time_column", _rolling, _forward, ("train_size", "test_size"), True),
}


def validation_options(options):
    if not isinstance(options, dict):
        raise ValueError("validation must be an object")
    method = options.get("method")
    if not isinstance(method, str) or method not in _SPLIT_METHODS:
        raise ValueError(f"validation.method must be one of {tuple(_SPLIT_METHODS)}")
    rule = _SPLIT_METHODS[method]
    columns = {rule.column} if rule.column else set()
    target = options.get("target")
    if target not in ("fixed_structure_fit", "discovery"):
        raise ValueError("validation.target must specify fixed_structure_fit or discovery")
    fields = {"method", "target", "population", "tuning", "reference"} | columns | set(rule.sizes)
    fields.update({"gap"} if rule.time_ordered else {"seed", "repeats"})
    if target == "discovery":
        fields.add("inner_splits")
    else:
        fields.update(("structures", "estimator", "fit_options"))
    if set(options) - fields or columns - options.keys():
        raise ValueError(f"Invalid fields for {method} validation: expected {sorted(fields)}")
    for key in columns:
        if not isinstance(options[key], str) or not options[key].strip():
            raise ValueError(f"validation.{key} must name a column")
    result = {"population": "train", **options}
    if target == "fixed_structure_fit" and "structures" not in result:
        raise ValueError("fixed_structure_fit requires prespecified validation.structures")
    if "reference" in result and (not isinstance(result["reference"], str) or not result["reference"].strip()):
        raise ValueError("validation.reference must name a procedure")
    if "tuning" in result:
        tuning = result["tuning"]
        allowed = {"n_splits", "candidates"} if target == "discovery" else {"n_splits"}
        if not isinstance(tuning, dict) or set(tuning) != allowed:
            raise ValueError(f"validation.tuning requires {sorted(allowed)}")
        if type(tuning["n_splits"]) is not int or tuning["n_splits"] < 2:
            raise ValueError("Nested validation requires at least two inner folds")
        if target == "discovery":
            candidates = tuning["candidates"]
            if (not isinstance(candidates, list) or len(candidates) < 2 or any(
                    not isinstance(c, dict) or set(c) - {"id", "engine", "seed", "engine_options"}
                    or any(not isinstance(c.get(k), str) or not c[k].strip() for k in ("id", "engine"))
                    or type(c.get("seed")) is not int or not isinstance(c.get("engine_options", {}), dict)
                    for c in candidates) or len({c["id"] for c in candidates}) != len(candidates)):
                raise ValueError("Nested discovery requires distinct named engine/seed settings")
        elif not isinstance(result.get("structures"), list) or len(result["structures"]) < 2:
            raise ValueError("Nested fixed-structure validation requires at least two prespecified structures")
    if "structures" in result:
        sources = result["structures"]
        if not isinstance(sources, list) or not sources or any(
                not isinstance(source, dict) or not isinstance(source.get("id"), str) or not source["id"]
                for source in sources) or len({source["id"] for source in sources}) != len(sources):
            raise ValueError("Validation structures must declare distinct manual equation IDs")
    if "estimator" in result and result["estimator"] not in ("least_squares", "eiv", "linear_deming"):
        raise ValueError("Unknown validation coefficient estimator")
    if "fit_options" in result and not isinstance(result["fit_options"], dict):
        raise ValueError("Validation fit_options must be an object")
    if result["population"] != "train":
        raise ValueError("Cross-validation uses the parent Train population")
    integers = {}
    for size in rule.sizes:
        if size == "n_splits":
            integers[size] = (5, 2)
        elif size not in result:
            raise ValueError(f"validation.{size} is required for {method}")
        else:
            integers[size] = (result[size], 1)
    if rule.time_ordered:
        integers["gap"] = (0, 0)
    else:
        integers.update(seed=(42, 0), repeats=(1, 1))
    if target == "discovery":
        integers["inner_splits"] = (3, 2)
    for key, (default, minimum) in integers.items():
        number = result.setdefault(key, default)
        if type(number) is not int or number < minimum:
            raise ValueError(f"validation.{key} must be an integer >= {minimum}")
    return result


def validation_folds(provenance, options):
    """Generate assignments from target-free identity columns, including inner selection."""
    opts = validation_options(options)
    index = observation_index(provenance)
    parent = index["partition"] == "train"
    ids = np.asarray(index["sample_id"][parent], dtype=str)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Validation needs unique original Train IDs")

    def labels(column):
        if column == provenance["target"]["column"]:
            raise ValueError("A validation split cannot use the observed target as a grouping or time attribute")
        return np.asarray(frozen_labels(provenance, column, index=index)["label"])[parent]

    method = opts["method"]
    rule = _SPLIT_METHODS[method]
    units = labels(opts[rule.column]) if rule.column else ids
    if rule.time_ordered:
        units = _ordered_times(units)
    group = independent_group_column(provenance["config"])
    existing_sites = (provenance["config"].get("observation_model") or {}).get("site_scope") == "existing_sites"
    independent = labels(group) if group and (provenance["config"]["split"].get("group_column") or not existing_sites) else ids
    rows = np.arange(len(ids))
    def assignment(train, test, rng):
        selection = rows[:0]
        if opts["target"] == "discovery":
            inner = rule.inner(train, units, opts["inner_splits"], rng, opts)
            train, selection = list(inner)[-1]
        sets = [set(independent[part]) for part in (train, selection, test)]
        if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
            raise ValueError("An independent observation group crosses validation roles")
        return {"train": ids[train].tolist(), "selection": ids[selection].tolist(), "assessment": ids[test].tolist()}

    folds = []
    for repeat in range(opts.get("repeats", 1)):
        rng = np.random.default_rng(np.random.SeedSequence([opts.get("seed", 0), repeat]))
        for number, (train, test) in enumerate(rule.outer(rows, units, opts.get("n_splits"), rng, opts)):
            if set(independent[train]) & set(independent[test]):
                raise ValueError("An independent observation group crosses validation roles")
            item = {"repeat": repeat, "fold": number, **assignment(train, test, rng)}
            if "tuning" in opts:
                inner = rule.inner(train, units, opts["tuning"]["n_splits"], rng, opts)
                item["inner"] = [dict(repeat=repeat, fold=i, **assignment(fit, held, rng))
                                 for i, (fit, held) in enumerate(inner)]
            folds.append(item)
    return folds


def prepare_validation(prepared, *, run_dir):
    """Freeze the declared fold schedule without loading any observed responses."""
    from tempfile import TemporaryDirectory
    from .equation_evaluation.api import final_exposure
    from .publication import publish_new
    refs, provenance = load_prepared_run(prepared)
    study = read_json(refs["study_plan"])
    options = validation_options(study.get("validation"))
    folds = validation_folds(provenance, options)
    search = provenance["config"]["search"]
    tuning = options.get("tuning", {})
    if options["target"] == "fixed_structure_fit":
        count = len(options.get("structures", []))
        candidates = [s["id"] if tuning else s["id"] + "@manual" for s in options.get("structures", [])]
    elif tuning:
        count = len(tuning["candidates"])
        candidates = [c["id"] for c in tuning["candidates"]]
        if any(c["engine"] not in search["engines"] or c["seed"] not in search["seeds"] for c in tuning["candidates"]):
            raise ValueError("Nested discovery candidates must use an engine and seed declared in the Problem")
    else:
        count = len(search["engines"]) * len(search["seeds"])
        candidates = [f"{engine}/{seed}" for engine in search["engines"] for seed in search["seeds"]]
    if "reference" in options and options["reference"] not in candidates:
        raise ValueError("validation.reference must identify a planned structure or engine/seed setting")
    outer_procedures = 1 + int("reference" in options) if tuning else count
    directory = Path(run_dir).resolve()
    schedule = {"schema_version": 5, "implementation": runtime_identity(), "options": options, "folds": folds,
                "planned_trials": len(folds) * (count * tuning["n_splits"] + outer_procedures if tuning else count),
                "planned_outer_predictions": sum(len(f["assessment"]) for f in folds) * outer_procedures,
                "parent": relative_reference(directory, refs["run"]), "parent_sha256": digest(refs["run"])}
    index = observation_index(provenance)
    ids = index["sample_id"][index["partition"] == "train"].tolist()
    attributes = {}
    for column in dict.fromkeys((options.get("group_column"), options.get("time_column"),
                                 (study.get("comparison_risk") or {}).get("group_column"))):
        if column is not None:
            labels = frozen_labels(provenance, column, index=index)
            mapping = dict(zip(labels["sample_id"], labels["label"], strict=True))
            attributes[column] = {i: str(mapping[i]) for i in ids}
    schedule["assignment_attributes"] = attributes
    assessed = {row for item in folds for row in item["assessment"]}
    schedule["unassessed_train_ids"] = [row for row in ids if row not in assessed]
    schedule["parent_final_exposure"] = final_exposure(provenance, [], history=study.get("final_history", "unknown"))
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".schedule-", dir=directory.parent) as stage:
        output = new_directory(Path(stage) / "plan")
        write_json(output / "validation.json", {**schedule, "schedule_sha256": value_digest(schedule)})
        publish_new(output, directory)
    return directory


def read_schedule(directory):
    directory = Path(directory).resolve()
    schedule = read_json(directory / "validation.json")
    fingerprint = schedule.pop("schedule_sha256")
    if (schedule.get("schema_version") != 5 or value_digest(schedule) != fingerprint
            or schedule["implementation"] != runtime_identity()):
        raise ValueError("Validation schedule changed")
    refs, provenance = load_prepared_run(directory / schedule["parent"], expected_sha256=schedule["parent_sha256"])
    return directory, schedule, fingerprint, refs, provenance


def parent_train(refs, provenance):
    """Recover the authored cells and target-free attributes from the frozen training archive."""
    _, _, ids, readings = load_prepared(refs, provenance, "train", include_text=True)
    data = provenance["config"]["data"]
    frame = pd.DataFrame(readings["input_text"], columns=data["feature_columns"], index=ids)
    frame[data["target_column"]] = readings["target_text"]
    frame["sample_id"] = ids
    index = observation_index(provenance)
    columns = set(provenance["observation_index"]["labels"])
    columns.update(name for name in (provenance["config"]["split"].get("group_column"),
                                      independent_group_column(provenance["config"])) if name)
    from .data import replicate_site_column

    site = replicate_site_column(provenance["config"])
    if site:
        columns.add(site)
    for column in sorted(columns - set(frame.columns)):
        attribute = frozen_labels(provenance, column, index=index)
        frame[column] = pd.Series(attribute["label"], index=attribute["sample_id"]).loc[ids].to_numpy()
    return frame


def prepare_child(child, refs, provenance, schedule, fingerprint, assignment, candidate=None):
    from .config import load_config, resolve_config
    from .equation_evaluation.api import _study_plan_file
    from .input_review import save_preparation_review
    from .units import declared_unit_labels

    binding = {"schedule_sha256": fingerprint, "parent_sha256": schedule["parent_sha256"],
               "assignment_sha256": value_digest(assignment), "repeat": assignment["repeat"], "fold": assignment["fold"],
               "target": schedule["options"]["target"], "candidate": candidate}
    if (child / "prepare" / "run.json").is_file():
        child_refs, saved = load_prepared_run(child / "prepare")
        if saved.get("validation_fold") != binding:
            raise ValueError("Existing child belongs to a different validation fold")
        return child_refs
    recipe = Path(refs["run"]).with_name("validation_problem.json")
    if digest(recipe) != provenance["validation_problem_sha256"]:
        raise ValueError("Validation source Problem changed")
    config, literals = load_config(recipe, problem_path=())
    if candidate is not None:
        engine = candidate["engine"]
        search = config.setdefault("search", {})
        selected = {**search.get("engine_options", {}).get(engine, {}), **candidate.get("engine_options", {})}
        search.update(engines=[engine], seeds=[candidate["seed"]], engine_options={engine: selected},
                      runtimes={k: v for k, v in search.get("runtimes", {}).items() if k == engine})
        config["model_assets"] = {k: v for k, v in config.get("model_assets", {}).items() if k == engine}
    study, _, declared = _study_plan_file(refs["study_plan"])
    study.pop("validation")
    frame = parent_train(refs, provenance)
    ids = [*assignment["train"], *assignment["selection"]]
    labels = ["train"] * len(assignment["train"]) + ["selection"] * len(assignment["selection"])
    child.mkdir(parents=True, exist_ok=True)
    table, split = child / "observations.csv", child / "assignment.csv"
    with atomic_open(table) as stream:
        frame.loc[ids].to_csv(stream, index=False)
    with atomic_open(split) as stream:
        pd.DataFrame({"sample_id": ids, "partition": labels}).to_csv(stream, index=False)
    config["data"].update(local_path=str(table), source_metadata=None)
    config["split"] = {"method": "fixed", "file": str(split),
                       "group_column": provenance["config"]["split"].get("group_column")}
    config["evaluation"] = {**config.get("evaluation", {}), "mode": "exploratory"}
    cfg = resolve_config(config, _declared_literals=literals)
    return prepare(cfg, child / "prepare", study_plan=study, declared_study_fields=declared,
                   label_columns=study_label_columns(study), unit_labels=declared_unit_labels(study),
                   validation_fold=binding, finish=lambda child_refs, _: save_preparation_review(child_refs))
