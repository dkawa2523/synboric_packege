import argparse
import json
import sys
from pathlib import Path

from ._version import package_identity
from .config import load_config
from .data import read_json
from .engines.runner import run_discovery
from .equation_comparison import compare_equations
from .equation_evaluation import create_study, evaluate_equations
from .estimation import fit_hypotheses
from .reporting import render_report
from .selection import assess_prediction_use, audit_hypotheses, choose_hypothesis, finalize_hypothesis
from .stage import prepare_problem


def main():
    commands = {
        "study",
        "fit",
        "evaluate",
        "compare",
        "choose",
        "finalize",
        "report",
        "outputs",
        "prepare",
        "discover",
        "predict",
        "calibrate",
        "assess-use",
        "audit",
        "export",
        "validate",
        "engines",
        "formula", "bind-formula", "stability-prepare", "stability-fit", "stability-compare",
        "measurement-plan", "interval-audit",
    }
    parser = argparse.ArgumentParser(description="Scientific equation hypotheses: evaluate, compare, choose explicitly")
    parser.add_argument("--version", action="version", version=f"%(prog)s {package_identity()['version']}")
    if len(sys.argv) == 1 or sys.argv[1] in commands | {"--help", "-h", "--version"}:
        sub = parser.add_subparsers(dest="command", required=True)
        for name in sorted(commands):
            item = sub.add_parser(name)
            item.add_argument(
                "--runtime-extensions", help="Explicit trusted module/version JSON list; never read from a model"
            )
            if name == "engines":
                item.add_argument("input", nargs="?", help="Optional engine name; list all declarations if omitted")
            else:
                item.add_argument("input", help="Plan/config file or prior stage directory")
            if name == "validate":
                item.add_argument("--json", action="store_true", help="Complete input/coordinate/capability review")
            if name in {"report", "outputs"}:
                item.add_argument("--output", required=True)
                item.add_argument("--decision")
                item.add_argument("--audit", help="Finalized result or stored audit_support directory")
                item.add_argument("--supplement", help="Additional comparison bound to the unchanged frozen pool")
                item.add_argument("--show", action="append", help="Initial equation detail IDs; method candidate sets and saved comparison stay fixed")
                if name == "outputs":
                    item.add_argument("--no-html", action="store_true", help="Export without the default self-contained HTML")
                    item.add_argument("--no-figures", action="store_true", help="Omit separate PNG/SVG files; keep the enabled HTML report and tables")
                    item.add_argument("--interval", help="Stored observation interval, never computed by output")
                    item.add_argument("--coverage", help="Stored matching interval coverage evidence")
            elif name not in {"validate", "engines"}:
                item.add_argument("--run-dir", required=True)
            if name == "predict":
                item.add_argument("--data", required=True)
                item.add_argument("--units", help="JSON file mapping feature names to their actual input units")
                item.add_argument("--id-column", action="append", default=[],
                                  help="Additional required literal-string identifier column; repeat for multiple IDs")
                item.add_argument("--output-unit")
                item.add_argument("--pairs", help="JSON list of explicit sample-ID pairs; calculate second-minus-first point predictions")
                item.add_argument("--residual", action="store_true", help="Evaluate the declared relation residual, requiring observed target values")
                item.add_argument("--target-unit", help="Actual observed target unit for relation residuals")
                target = item.add_mutually_exclusive_group()
                target.add_argument("--subject", help="Named result subject to evaluate; including it is not adoption")
                target.add_argument("--interval", action="store_true", help="Use the result's explicitly packaged calibrated interval")
            if name == "discover":
                item.add_argument("--engine", required=True)
                item.add_argument("--seed", type=int, required=True)
            if name == "prepare":
                item.add_argument("--study-plan", help="Comparison conditions using this prepared problem")
            if name == "export":
                item.add_argument("--decision")
                item.add_argument("--audit")
                item.add_argument("--subjects", help="JSON receiving aliases mapped to frozen subject IDs or stable labels")
                item.add_argument("--no-figures", action="store_true", help="Keep HTML and full tables without separate figure files")
                item.add_argument("--interval", help="Saved SAME-subject observation interval directory")
                item.add_argument("--coverage", help="Stored matching interval coverage evidence")
            if name == "fit":
                item.add_argument("--id", action="append", required=True)
                item.add_argument("--estimator", choices=("least_squares", "linear_deming", "eiv"), default="least_squares")
                item.add_argument(
                    "--options", help="JSON estimator-specific mapping; observations/errors belong to the problem"
                )
            if name == "calibrate":
                item.add_argument("--decision", required=True)
                item.add_argument("--data", required=True)
                item.add_argument(
                    "--options",
                    required=True,
                    help="JSON alpha/exchangeability/group/observation assumptions/optional units",
                )
            if name == "assess-use":
                item.add_argument("--interval", required=True)
            if name == "evaluate":
                item.add_argument("--request", required=True, help="JSON question, quantities and conditions; no executable code")
            if name == "bind-formula":
                item.add_argument("--values", required=True, help="Explicit finite coefficient bindings JSON")
            if name == "stability-prepare":
                item.add_argument("--options", required=True, help="Explicit resampling/search plan JSON")
            if name == "stability-fit":
                item.add_argument("--id", required=True, help="Scheduled experiment run ID")
            if name == "measurement-plan":
                item.add_argument("--id", action="append", required=True, help="Selected measured candidate IDs")
                item.add_argument("--reason", required=True)
            if name == "interval-audit":
                item.add_argument("--data", required=True)
                item.add_argument("--options", help="JSON units and predeclared conditions; no recalibration")
            if name == "compare":
                item.add_argument("--evaluation", action="append", default=[])
                item.add_argument("--cross-method-pareto", action="store_true",
                                  help="Save an exploratory Pareto front across comparable discovery candidates")
                subjects = item.add_mutually_exclusive_group()
                subjects.add_argument("--by-method", action="store_true", help="Compare every fixed method/seed representative")
                subjects.add_argument("--individual-only", action="store_true", help="Read all individual subjects without computing pairs")
                subjects.add_argument(
                    "--pair-id",
                    action="append",
                    help="Explicit pair-comparison subjects; all candidate evaluations remain",
                )
            if name == "choose":
                item.add_argument("--id")
                item.add_argument("--retain", action="append", default=[])
                item.add_argument("--audit-id", action="append", help="Fix the hypothesis IDs for the observation audit")
                item.add_argument("--reason", required=True)
                item.add_argument(
                    "--calibration-plan",
                    help="JSON predeclared policy; freezes predictor rather than adopting before calibration",
                )
            if name in {"audit", "finalize"}:
                item.add_argument("--decision", required=True)
            if name == "audit":
                item.add_argument("--external", help="JSON declaration of external observations; omit to use Final")
        args = parser.parse_args()
        if args.runtime_extensions:
            from .domains import initialize_runtime_extensions

            initialize_runtime_extensions(read_json(args.runtime_extensions))
        if args.command in {"validate", "engines"}:
            from .input_review import engine_catalog, format_input_review, review_inputs

            try:
                if args.command == "engines":
                    print(
                        json.dumps(
                            {
                                "scope": "Declared capabilities only; not installation or native execution evidence",
                                "engines": engine_catalog(args.input),
                            },
                            indent=2,
                        )
                    )
                    return
                review = review_inputs(load_config(args.input))
            except (ValueError, OSError) as exc:
                parser.error(str(exc))
            print(json.dumps(review, indent=2) if args.json else format_input_review(review))
            if review["status"] == "blocked":
                raise SystemExit(2)
            return
        if args.command == "predict":
            from .model import predict_csv

            result = predict_csv(args.input, args.data, run_dir=args.run_dir, subject=args.subject,
                                 interval=args.interval, units=read_json(args.units) if args.units else None,
                                 output_unit=args.output_unit, pairs=read_json(args.pairs) if args.pairs else None,
                                 residual=args.residual, target_unit=args.target_unit, id_columns=args.id_column)
        elif args.command == "study":
            result = create_study(args.input, run_dir=args.run_dir)
            from .equation_evaluation import load_study

            context, records, rows, _ = load_study(result)
            print(json.dumps({
                "output": str(result),
                "subjects": [{"id": record["id"], "kind": record["kind"], "formula": row.get("formula"),
                              "eligible": row.get("eligible"), "reason": row.get("reason")}
                             for record, row in zip(records, rows, strict=True)],
                "coordinates": {"variables": context["variables"], "target": context["target"],
                                "unit_coordinates": context.get("unit_coordinates")},
                "next": f"symbolic compare {result} --individual-only --run-dir NEW_COMPARISON",
            }, ensure_ascii=False, indent=2))
            return
        elif args.command == "export":
            from .portable_results import export_result

            result = export_result(
                args.input,
                run_dir=args.run_dir,
                decision_dir=args.decision,
                audit_dir=args.audit,
                subjects=read_json(args.subjects) if args.subjects else None,
                prediction_interval=args.interval,
                coverage=args.coverage,
                figures=not args.no_figures,
            )
        elif args.command == "formula":
            from .formula import analyze_formula
            result = analyze_formula(read_json(args.input), run_dir=args.run_dir)
        elif args.command == "bind-formula":
            from .formula import bind_formula
            result = bind_formula(args.input, read_json(args.values), run_dir=args.run_dir)
        elif args.command == "stability-prepare":
            from .stability import prepare_stability
            result = prepare_stability(args.input, read_json(args.options), run_dir=args.run_dir)
        elif args.command == "stability-fit":
            from .stability import run_stability_fit
            result = run_stability_fit(args.input, args.id, run_dir=args.run_dir)
        elif args.command == "stability-compare":
            from .stability import compare_stability
            result = compare_stability(args.input, run_dir=args.run_dir)
        elif args.command == "measurement-plan":
            from .measurement_design import save_measurement_plan
            result = save_measurement_plan(args.input, args.id, reason=args.reason, run_dir=args.run_dir)
        elif args.command == "interval-audit":
            from .prediction_intervals import audit_prediction_interval
            result = audit_prediction_interval(args.input, args.data, output=args.run_dir,
                                              **(read_json(args.options) if args.options else {}))
        elif args.command == "fit":
            result = fit_hypotheses(
                args.input,
                run_dir=args.run_dir,
                ids=args.id,
                estimator=args.estimator,
                options=read_json(args.options) if args.options else None,
            )
        elif args.command == "evaluate":
            result = evaluate_equations(
                args.input, read_json(args.request), run_dir=args.run_dir
            )
        elif args.command == "compare":
            result = compare_equations(
                args.input, run_dir=args.run_dir, evaluations=args.evaluation,
                pair_ids=[] if args.individual_only else args.pair_id, by_method=args.by_method,
                cross_method_pareto=args.cross_method_pareto,
            )
        elif args.command == "choose":
            result = choose_hypothesis(
                args.input,
                run_dir=args.run_dir,
                candidate_id=args.id,
                reason=args.reason,
                retain=args.retain,
                audit_ids=args.audit_id,
                calibration_plan=read_json(args.calibration_plan) if args.calibration_plan else None,
            )
        elif args.command == "audit":
            result = audit_hypotheses(
                args.input, args.decision, run_dir=args.run_dir,
                external=args.external,
            )
        elif args.command == "calibrate":
            from .prediction_intervals import calibrate_prediction

            result = calibrate_prediction(
                args.input, args.decision, args.data, run_dir=args.run_dir, **read_json(args.options)
            )
        elif args.command == "assess-use":
            result = assess_prediction_use(args.input, args.interval, run_dir=args.run_dir)
        elif args.command == "finalize":
            result = finalize_hypothesis(args.input, args.decision, run_dir=args.run_dir)
        elif args.command == "outputs":
            from .reporting import export_outputs

            result = export_outputs(
                args.input,
                output_dir=args.output,
                figures=not args.no_figures,
                include_html=not args.no_html,
                decision_dir=args.decision,
                audit_dir=args.audit,
                supplemental_comparison=args.supplement,
                show_ids=args.show,
                prediction_interval=args.interval,
                coverage=args.coverage,
            )
        elif args.command == "report":
            result = render_report(
                args.input,
                output=args.output,
                decision_dir=args.decision,
                audit_dir=args.audit,
                supplemental_comparison=args.supplement,
                show_ids=args.show,
            )
        elif args.command == "discover":
            result = run_discovery(args.input, args.engine, args.seed, Path(args.run_dir))
        else:
            result = prepare_problem(args.input, run_dir=Path(args.run_dir), study_plan=args.study_plan)
    else:
        parser.error(
            "Use an explicit command; automatic selection/Final execution is not supported."
        )
    if isinstance(result, Path):
        print(json.dumps({"output": str(result)}, indent=2))
        return
    if isinstance(result, dict):
        print(json.dumps(result, indent=2))
        return
    print(
        json.dumps(
            {
                "run_dir": str(result.run_dir),
                "metrics": result.metrics,
                "artifacts": {k: str(v) for k, v in result.artifacts.items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
