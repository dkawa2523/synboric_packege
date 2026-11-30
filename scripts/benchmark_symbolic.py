"""Regenerate the two maintained synthetic raw inputs, without search or evaluation."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from ml_platform_symbolic.data import digest, write_json


def synthetic(root, case, *, data_seed=42):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    generators = {"nonlinear_noisy_ood": nonlinear_noisy_ood,
                  "dimensional_sparse": dimensional_sparse}
    if case not in generators:
        raise ValueError(f"Unsupported synthetic purpose: {case}")
    return generators[case](root, np.random.default_rng(data_seed), data_seed)


def _write_reference(root, table, split, clean, law, unit):
    return write_json(root / "scorer-reference.json", {
        "source": {"generator_sha256": digest(__file__), "law": law},
        "source_table_sha256": digest(table), "source_split_sha256": digest(split),
        "values": {"table": clean.name, "sha256": digest(clean), "column": "clean", "unit": unit,
                   "region_column": "region"},
        "scope": "Noise-free response on frozen Final rows after representative selection",
    })


def nonlinear_noisy_ood(root, rng, seed):
    """Fresh points/coefficients do not prove absence from pretraining corpora."""
    count = 360
    x, z = rng.uniform(0.1, 2.0, count), rng.uniform(-1, 1, count)
    labels = np.array(["train"] * 192 + ["selection"] * 48 + ["final"] * 120)
    regions = np.array(["id"] * 300 + ["ood"] * 60)
    x[300:] = rng.uniform(2, 3, 60)
    clean = (0.37 + 1.43 * np.exp(-0.81 * x)) / (1 + 0.62 * z * z) + 0.19 * x * z
    ids = [f"sample_{i:04}" for i in range(count)]
    table, split = root / "table.csv", root / "split.csv"
    pd.DataFrame({"sample_id": ids, "x": x, "z": z, "y": clean + rng.normal(0, 0.05, count)}).to_csv(table, index=False)
    pd.DataFrame({"sample_id": ids, "partition": labels}).to_csv(split, index=False)
    reference = root / "scorer_only.csv"
    pd.DataFrame({"sample_id": ids, "region": regions, "clean": clean}).to_csv(reference, index=False)
    _write_reference(root, table, split, reference, "(0.37+1.43*exp(-0.81*x))/(1+0.62*z*z)+0.19*x*z", "1")
    metadata = write_json(
        root / "metadata.json",
        {
            "source": "generated locally, no external dataset",
            "generator": "NumPy PCG64",
            "seed": seed,
            "generator_sha256": digest(__file__),
            "table_sha256": digest(table),
            "split_sha256": digest(split),
            "noise": "independent Gaussian sigma=0.05 in all partitions",
            "counts": {"train": 192, "selection": 48, "final_id": 60, "final_ood": 60},
            "scope": "Noisy observations and fixed partitions",
            "pretraining_overlap": "unknown; new coefficients/points do not imply structural novelty",
        },
    )
    return {
        "data": {
            "local_path": str(table),
            "source_metadata": str(metadata),
            "target_column": "y",
            "feature_columns": ["x", "z"],
            "units": {key: "1" for key in ("x", "z", "y")},
            "domain": {"x": [0.1, 3.0], "z": [-1.0, 1.0], "y": [-1.0, 3.0]},
        },
        "split": {"file": str(split)},
    }



def dimensional_sparse(root, rng, seed):
    """Dimensional interaction and three nuisance inputs with a fixed data seed."""
    columns = ["speed", "duration", "offset", "mass", "temperature", "nuisance_length"]
    noise = 0.02
    units = dict(zip(columns, ["m/s", "s", "m", "kg", "K", "m"], strict=True))
    X = rng.uniform(0.2, 2.0, (300, len(columns)))
    X[-60:, 0] = rng.uniform(2.0, 3.0, 60)
    clean = 0.37 + 1.43 * X[:, 0] * X[:, 1] - 0.81 * X[:, 2]
    frame = pd.DataFrame(X, columns=columns)
    frame["sample_id"] = [f"s{i}" for i in range(len(X))]
    frame["response"] = clean + rng.normal(0, noise, len(X))
    table, split = root / "table.csv", root / "split.csv"
    frame.to_csv(table, index=False)
    frame[["sample_id"]].assign(partition=["train"] * 120 + ["selection"] * 40 + ["final"] * 140).to_csv(
        split, index=False
    )
    reference = root / "scorer_only.csv"
    pd.DataFrame({"sample_id": frame.sample_id, "clean": clean, "region": ["id"] * 240 + ["ood"] * 60}).to_csv(
        reference, index=False)
    _write_reference(root, table, split, reference, ".37[m]+1.43*speed[m/s]*duration[s]-.81*offset[m]", "m")
    metadata = write_json(
        root / "metadata.json",
        {
            "source": "generated locally",
            "generator": "NumPy PCG64",
            "seed": seed,
            "generator_sha256": digest(__file__),
            "table_sha256": digest(table),
            "split_sha256": digest(split),
            "noise_sigma": noise,
            "counts": {"train": 120, "selection": 40, "final_id": 80, "final_ood": 60},
            "scope": "Noisy observations, all six input columns, and fixed partitions",
        },
    )
    return {
        "data": {
            "local_path": str(table),
            "source_metadata": str(metadata),
            "target_column": "response",
            "feature_columns": columns,
            "units": {**units, "response": "m"},
            "domain": {**{name: [0.2, 2.0] for name in columns}, columns[0]: [0.2, 3.0], "response": [-5, 12]},
        },
        "split": {"file": str(split)},
    }



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", choices=["nonlinear_noisy_ood", "dimensional_sparse"], required=True)
    parser.add_argument("--data-seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output must be new")
    data = synthetic(args.output, args.case, data_seed=args.data_seed)
    write_json(args.output / "input.json", data)


if __name__ == "__main__":
    main()
