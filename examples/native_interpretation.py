"""Read a saved returned native formula without changing numerical admission.

Choose the actual subject ID from the result's subject catalog. Math options
use the same forms/properties/compare/quantities syntax as examples/formula.py.
"""

import argparse
from pathlib import Path

from ml_platform_symbolic import evaluate_equations, export_outputs
from ml_platform_symbolic.data import read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--subject", required=True, help="Actual saved subject ID; inclusion is not adoption")
    parser.add_argument("--math-options", type=Path, help="Explicit observation-free mathematical questions as JSON")
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    root = args.run_dir
    root.mkdir(parents=True, exist_ok=False)
    options = read_json(args.math_options) if args.math_options else {"forms": ["factor"]}
    analysis = evaluate_equations(args.study, {"kind": "interpretation", "ids": [args.subject], "math": options},
                                  run_dir=root / "analysis")
    export_outputs(analysis, output_dir=root / "output")
    print(root / "output/report.html")


if __name__ == "__main__":
    main()
