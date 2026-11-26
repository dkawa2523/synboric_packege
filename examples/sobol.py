"""Plot variance shares under explicitly uniform independent inputs (PDF figure 9)."""

import argparse
from pathlib import Path

from ml_platform_symbolic import analyze_formula, export_outputs


def sobol_figure(root):
    root = Path(root)
    columns = ("Pressure", "Temperature", "RF_power", "Gas_ratio")
    schema = {"variables": [{"id": column, "column": column, "unit": "1", "domain": [0, 1]}
                             for column in columns],
              "target": {"column": "Response", "unit": "1"}}
    analysis = analyze_formula({"id": "synthetic_sensitivity", "schema": schema,
        "expression": "Pressure + 0.7*Temperature + 1.2*Pressure*Temperature + 0.5*RF_power + 0.25*Gas_ratio",
        "parameters": {},
        "options": {"sobol": {"independent_uniform": {column: {"bounds": [0, 1], "unit": "1"} for column in columns},
                              "base_size": 4096, "seed": 58}}}, run_dir=root / "analysis")
    return export_outputs(analysis, output_dir=root / "output")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    print(sobol_figure(parser.parse_args().run_dir) / "report.html")
