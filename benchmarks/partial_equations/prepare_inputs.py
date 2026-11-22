"""Generate known-outer-form inputs; exploration and audit use the common entry points."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from ml_platform_symbolic.data import digest, read_json, write_json
from ml_platform_symbolic.domains import region_mask


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


HERE = Path(__file__).resolve().parent
definitions = module(HERE / "definitions.py", "partial_definitions")
CASES = ["multiplicative", "positive_domain", "wrong_prior", "zero_factor"]
CASE_STREAMS = {"multiplicative": 1, "positive_domain": 3, "wrong_prior": 4, "zero_factor": 5}


def prepare_inputs(root, cases, engines, seconds, structures):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    # Declared before data generation. Extrapolation is outside observation,
    # not outside the permissible prediction domain. No retrospective expansion.
    protocol = {"permitted_bounds": [[-1., 2.], [-1., 2.]], "train_selection_bounds": [-1., 1.],
                "test_regions": {"interpolation": [-1., 1.], "extrapolation": [1.2, 2.]},
                "search_seed": 17, "test_seed": 981173, "test_rows_per_region": 32,
                "final_history": "known_exposed", "scope": "Disclosed synthetic families/seeds; development regression, not independent law discovery"}
    write_json(root / "protocol.json", protocol)
    configurations = {}
    for case in cases:
        index = CASE_STREAMS[case]
        folder = root / case
        folder.mkdir()
        source = definitions.DATA / "synthetic" / case / "1729"
        split = pd.read_csv(source / "split.csv")
        split = split[split.partition.isin(["train", "selection"])].copy()
        frame = pd.read_csv(source / "table.csv")
        frame = frame[frame.sample_id.isin(split.sample_id)].copy()
        frame["region"] = "observation"
        final_rows = []
        for ri, (region, (low, high)) in enumerate(protocol["test_regions"].items()):
            rng = np.random.default_rng(np.random.SeedSequence([protocol["test_seed"], index, ri]))
            points = rng.uniform(low, high, (protocol["test_rows_per_region"], 2))
            final_rows.extend({"sample_id": f"test_{region}_{i}", "x": x, "z": z,
                               "y": definitions.REFERENCES[case](x, z), "region": region}
                              for i, (x, z) in enumerate(points))
        final = pd.DataFrame(final_rows)
        frame = pd.concat([frame, final], ignore_index=True)
        split = pd.concat([split, final[["sample_id"]].assign(partition="final")], ignore_index=True)
        domain = {"kind": "box", "columns": ["x", "z"], "bounds": protocol["permitted_bounds"]}
        assert region_mask(frame[["x", "z"]].to_numpy(), domain).all()
        assert (final.loc[final.region == "extrapolation", ["x", "z"]].to_numpy() > 1.).all()
        assert not frame.sample_id.duplicated().any()
        frame.to_csv(folder / "data.csv", index=False)
        split.to_csv(folder / "split.csv", index=False)
        template = definitions.template(case)
        for slot in template["slots"].values():
            slot["max_nodes"] = 7
        cfg = {"data": {"local_path": str(folder / "data.csv"), "feature_columns": ["x", "z"],
                        "target_column": "y", "units": {"x": "1", "z": "1", "y": "1"},
                        "domain": {"x": [-1., 2.], "z": [-1., 2.]}},
               "split": {"file": str(folder / "split.csv")},
               "search": {"engines": engines, "seeds": [17],
                          "max_wall_seconds": seconds, "allow_partial_engines": True,
                          "engine_options": {"template_enumeration": {"objective": "mse", "order": "balanced",
                              "max_structures": structures, "max_nfev": 50, "max_slot_nodes": 7, "starts": [1., -1.]},
                              "pysr": {"objective": "mse", "niterations": 5, "seconds": seconds * .5,
                                       "populations": 2, "population_size": 20, "ncycles_per_iteration": 10}}},
               "requirements": {"max_nodes": 45, "equation_template": template, "allowed_operators": definitions.OPERATORS},
               "evaluation": {"mode": "holdout"}}
        cfg["search"]["engine_options"] = {e: cfg["search"]["engine_options"][e] for e in engines}
        configurations[case] = write_json(folder / "problem.json", cfg)
        write_json(folder / "study-plan.json", {"purpose": "local_prediction", "question": protocol["scope"],
            "final_history": protocol["final_history"], "strata_column": "region"})
        write_json(folder / "metadata.json", {"source": protocol["scope"], "final_history": protocol["final_history"],
            "generator_sha256": digest(__file__), "protocol_sha256": digest(root / "protocol.json"),
            "table_sha256": digest(folder / "data.csv"), "split_sha256": digest(folder / "split.csv"),
            "counts": {"train": 120, "selection": 40, "final": 64}})
    return configurations



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=["multiplicative"])
    parser.add_argument("--engines", nargs="+", choices=["template_enumeration", "pysr"], default=["template_enumeration"])
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--structures", type=int, default=32)
    args = parser.parse_args()
    prepare_inputs(args.output, args.cases, args.engines, args.seconds, args.structures)


if __name__ == "__main__":
    main()
