"""Generate paired finite-response inputs; common stages own every model run."""
import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
from ml_platform_symbolic.data import digest, read_json, write_json

SETTINGS = Path(__file__).with_name("settings-main.json")
ARMS = {"none", "filter", "search"}


def response_conditions(points):
    return {"probes": [{"x": float(x)} for x in points], "response_bounds": [1.0, 3.0],
            "response_checks": [{"name": "increasing", "feature": "x", "order": 1,
                                 "sign": 1, "step": 1e-4, "tolerance": 1e-5,
                                 "points": [{"x": float(x)} for x in points],
                                 "knowledge": "User-supplied increasing bounded response assumption"}]}


def prepare_inputs(root, settings, *, engines=None, known_relation=False):
    methods = settings["methods"]
    engines = list(methods) if engines is None else engines
    if not engines or len(set(engines)) != len(engines) or set(engines) - methods.keys():
        raise ValueError("Select distinct engines configured in the response settings")
    arms = settings["arms"]
    if not arms or len(set(arms)) != len(arms) or set(arms) - ARMS:
        raise ValueError("Response settings require distinct none, filter or search arms")
    test_seed = settings["test_seed"]

    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(20261113)
    x = np.r_[rng.uniform(0.05, 0.65, 16), rng.uniform(0.05, 0.65, 24)]
    observed = pd.DataFrame({"sample_id": [f"row{i:03}" for i in range(len(x))], "x": x,
                             "y": 1 + 2*x/(1+x) + rng.normal(0, 0.05, len(x)),
                             "region": "observation"})
    final_rng = np.random.default_rng(test_seed)
    final_x = np.r_[final_rng.uniform(0.06, 0.64, 61), final_rng.uniform(0.75, 3.95, 81)]
    final = pd.DataFrame({"sample_id": [f"final{i:03}" for i in range(len(final_x))], "x": final_x,
                          "y": 1 + 2*final_x/(1+final_x),
                          "region": ["interpolation"]*61+["extrapolation"]*81})
    frame = pd.concat([observed, final], ignore_index=True)
    frame.to_csv(root / "data.csv", index=False)
    frame[["sample_id"]].assign(partition=["train"]*16+["selection"]*24+["final"]*142).to_csv(
        root / "split.csv", index=False)
    search_conditions = response_conditions(np.linspace(0.01, 3.99, 17))
    table_hash, split_hash = digest(root / "data.csv"), digest(root / "split.csv")
    write_json(root / "response-checks.json", {
        "source_table_sha256": table_hash, "source_split_sha256": split_hash,
        "conditions": response_conditions(final_rng.uniform(0.015, 3.985, 103)),
    })
    write_json(root / "metadata.json", {
        "source": "fixed disclosed synthetic response family; not independent law discovery",
        "generator_sha256": digest(__file__), "test_seed": test_seed, "final_history": "known_exposed",
        "table_sha256": table_hash, "split_sha256": split_hash,
        "counts": {"train": 16, "selection": 24, "final": 142},
        "truth_use": "The generator is scorer-only; discovery sees only the explicitly declared template, if enabled",
    })
    base = {
        "data": {"local_path": str(root / "data.csv"), "source_metadata": str(root / "metadata.json"),
                 "feature_columns": ["x"], "target_column": "y",
                 "units": {"x": "1", "y": "1"}, "domain": {"x": [0, 4]}},
        "split": {"file": str(root / "split.csv")},
        "search": {"engines": engines, "seeds": [settings["seed"]], "max_wall_seconds": settings["max_wall_seconds"],
                   "allow_partial_engines": True, "engine_options": {engine: methods[engine] for engine in engines}},
        "requirements": {"max_nodes": settings["max_nodes"], "allowed_operators": settings["operators"]},
        "evaluation": {"mode": "holdout"},
    }
    if "e2e" in engines:
        base["model_assets"] = {"e2e": {"manifest_file": "pretrained/e2e/manifest.json"}}
    if known_relation:
        base["requirements"]["equation_template"] = {
            "coordinate_space": "working",
            "ast": {"op": "add", "args": [{"const": 1.0}, {"slot": "h", "args": [{"var": "x0"}]}]},
            "parameters": {}, "components": {},
            "slots": {"h": {"arguments": [{"name": "x0", "unit": "1"}], "unit": "1",
                              "allowed_operators": base["requirements"]["allowed_operators"], "max_nodes": 7}},
            "knowledge": {"kind": "hypothesis", "statement": "Declared offset 1 plus unknown h(x); conditions act on the full output"},
        }
    configurations = {}
    for arm in arms:
        cfg = deepcopy(base)
        if arm != "none":
            cfg["search"]["response_mode"] = arm
            cfg["requirements"]["required_responses"] = {
                {"probes": "points", "response_bounds": "bounds", "response_checks": "checks"}[key]: value
                for key, value in search_conditions.items()}
            if arm == "search":
                cfg["requirements"]["required_responses"]["enforcement"] = settings["response_enforcement"]
        configurations[arm] = write_json(root / arm / "problem.json", cfg)
    write_json(root / "study-plan.json", {"purpose": "local_prediction", "final_history": "known_exposed",
        "strata_column": "region", "question": "Compare declared finite-response enforcement on a disclosed synthetic family"})
    return configurations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--engines", nargs="+", help="Select a subset of the methods in the settings")
    parser.add_argument("--settings", type=Path, default=SETTINGS, help="Model options and paired response intent")
    parser.add_argument("--known-relation", action="store_true")
    args = parser.parse_args()
    prepare_inputs(args.output, read_json(args.settings), engines=args.engines, known_relation=args.known_relation)


if __name__ == "__main__":
    main()
