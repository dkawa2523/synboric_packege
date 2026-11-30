"""Read one method's candidates or compare fixed representatives on the same holdout."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from ml_platform_symbolic import (
    freeze_discovery_comparison,
    prepare_discovery_task,
    prepare_problem,
    publish_discovery_comparison,
    run_task_discovery,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=Path("results/basic"), type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--interpretation", action="store_true", help="Also analyze the fixed Selection representatives")
    parser.add_argument("--engine", action="append", choices=("mean", "linear", "dictionary"),
                        help="Run the specified method. Repeat to compare methods; omit for all three examples.")
    args = parser.parse_args()
    engines = args.engine if args.engine is not None else ["mean", "linear", "dictionary"]
    if len(set(engines)) != len(engines):
        parser.error("--engine values must be distinct")
    root = args.output.resolve() / "calculation"
    root.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(17)
    x = rng.uniform(-1, 1, 100)
    frame = pd.DataFrame({"sample_id": [f"row{i}" for i in range(100)], "x": x,
                          "y": 0.5 + 2*x + rng.normal(0, 0.05, 100)})
    frame.to_csv(root / "data.csv", index=False)
    frame[["sample_id"]].assign(partition=["train"]*80 + ["selection"]*20).to_csv(root / "split.csv", index=False)
    cfg = {
        "data": {"local_path": str(root / "data.csv"), "feature_columns": ["x"],
                 "target_column": "y", "units": {"x": "1", "y": "1"}},
        "split": {"file": str(root / "split.csv")},
        "search": {"engines": engines, "seeds": [17], "max_wall_seconds": 30},
        "evaluation": {"mode": "exploratory"},
    }
    (root / "problem.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    if args.prepare_only:
        print(root / "problem.json")
        return
    refs = prepare_problem(cfg, run_dir=root / "prepare", study_plan={
        "purpose": "local_prediction",
        "data_kind": "Constructed linear response with Gaussian observation noise; fixed synthetic seed 17",
        "question": "Read method candidates and any fixed representative comparison on the same Selection rows.",
    })
    prepare_discovery_task(refs, run_dir=root)
    for engine in engines:
        run_task_discovery(root, engine, 17)
    freeze_discovery_comparison(root, interpretation=args.interpretation)
    output = publish_discovery_comparison(root, output_dir=args.output / "outputs")
    print(f"Report: {output / 'report.html'}")


if __name__ == "__main__":
    main()
