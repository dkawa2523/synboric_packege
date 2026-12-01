import argparse
import json
from decimal import Decimal
from pathlib import Path

from ._version import package_identity
from .data import read_json
from .engines.runner import run_discovery
from .equation_comparison import compare_equations
from .equation_evaluation import create_study, evaluate_equations
from .estimation import fit_hypotheses
from .selection import (
    assess_prediction_use, audit_hypotheses, choose_hypothesis, finalize_hypothesis, score_representatives,
)
from .stage import prepare_problem


def _output_options(args):
    return {
        "decision_dir": args.decision,
        "audit_dir": args.audit,
        "supplemental_comparison": args.supplement,
        "show_ids": args.show,
        "prediction_interval": args.interval,
        "coverage": args.coverage,
        "figures": not args.no_figures,
    }


def main():
    commands = {
        "validate": ("PROBLEM", "Review CSV columns, units, split and engine capabilities."),
        "engines": ("ENGINE", "List registered engine capabilities or inspect one engine."),
        "prepare": ("PROBLEM", "Freeze observations, coordinates and the Study plan."),
        "discover": ("PREPARED", "Run one declared engine and seed on prepared Train observations."),
        "study": ("STUDY_PLAN", "Load discovered, supplied or fitted equations for evaluation."),
        "fit": ("STUDY", "Estimate free coefficients of named equations on Train."),
        "evaluate": ("STUDY", "Answer a declared analysis request for these equations."),
        "compare": ("STUDY", "Compare specified equations or freeze representatives by method."),
        "choose": ("COMPARISON", "Record a decision, its reason and the subjects to audit."),
        "audit": ("STUDY", "Score fixed subjects on Final or external observations."),
        "finalize": ("STUDY", "Finalize the equation named in a saved decision."),
        "calibrate": ("STUDY", "Calibrate a prediction interval using a decision and calibration CSV."),
        "interval-audit": ("INTERVAL", "Measure coverage of a frozen interval on evaluation observations."),
        "assess-use": ("DECISION", "Assess the intended use against a calibrated interval."),
        "validation-prepare": ("PREPARED", "Preview validation folds, training trials and held-out row counts."),
        "cross-validate": ("PREPARED", "Run or resume a validation plan and collect held-out predictions."),
        "validation-compare": ("EXPERIMENT", "Collect completed folds and identify missing assessments."),
        "stability-prepare": ("PREPARED", "Schedule repeated fits or searches under a resampling plan."),
        "stability-fit": ("EXPERIMENT", "Run the named fit from a stability experiment."),
        "stability-compare": ("EXPERIMENT", "Compare the saved repetitions of a stability experiment."),
        "formula": ("FORMULA_PLAN", "Analyze a formula, coefficient family or quantity without observations."),
        "bind-formula": ("FORMULA", "Bind declared coefficients to explicit values for prediction."),
        "measurement-plan": ("EVALUATION", "Save selected measurement candidates and the reason for selection."),
        "outputs": ("RESULT", "Publish saved comparison or analysis evidence as HTML, tables and figures."),
        "evidence": ("REPORT", "Read indexed answers, tables or figures from a published result."),
        "export": ("RESULT", "Package a report and named reusable subjects for a recipient."),
        "predict": ("MODEL", "Evaluate a frozen equation, relation, interval or packaged subject on a CSV."),
    }
    parser = argparse.ArgumentParser(description="Scientific equation hypotheses: evaluate, compare, choose explicitly")
    parser.add_argument("--version", action="version", version=f"%(prog)s {package_identity()['version']}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    for name, (source, purpose) in commands.items():
        item = sub.add_parser(name, help=purpose, description=purpose)
        item.add_argument(
            "--runtime-extensions", help="Explicit trusted module/version JSON list; never read from a model"
        )
        if name == "engines":
            item.add_argument("input", metavar=source, nargs="?", help="Optional engine name")
        else:
            item.add_argument("input", metavar=source)
        if name == "validate":
            item.add_argument("--json", action="store_true", help="Complete input/coordinate/capability review")
        if name == "outputs":
            item.add_argument("--output", required=True)
            item.add_argument("--no-html", action="store_true", help="Export without the default self-contained HTML")
        elif name not in {"validate", "engines", "evidence", "stability-fit"}:
            item.add_argument("--run-dir", required=True)
        if name == "evidence":
            from .report_storage import EVIDENCE_GROUPS

            for group in EVIDENCE_GROUPS:
                item.add_argument("--" + group[:-1], dest=group, action="append", default=[],
                                  help=f"Read a saved item from {group}. Repeat to select several.")
            item.add_argument("--output", help="Write complete figure CSV/TXT into a new directory")
            item.add_argument("--figures-for", metavar="SUBJECT_ID", help="List figures involving one saved subject")
            item.add_argument("--all-figures", action="store_true", help="Write each saved figure with --output")
            item.add_argument("--verify-all", action="store_true", help="Verify all indexed bytes without decoding full views")
        if name in {"outputs", "export"}:
            item.add_argument("--decision")
            item.add_argument("--audit", help="Completed observation audit or finalized result directory")
            item.add_argument("--supplement", help="Additional comparison bound to the unchanged frozen pool")
            item.add_argument("--show", action="append", help="Initial equation detail IDs; method candidate sets and saved comparison stay fixed")
            item.add_argument("--no-figures", action="store_true", help="Omit separate PNG/SVG files; keep the enabled HTML report and tables")
            item.add_argument("--interval", help="Stored observation interval bound to the same subject")
            item.add_argument("--coverage", help="Stored matching interval coverage evidence")
        if name == "predict":
            item.add_argument("--data", required=True)
            item.add_argument("--units", help="JSON file mapping feature names to their actual input units")
            item.add_argument("--unit-definitions", help="JSON list of additional unit definitions used for this calculation")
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
            item.add_argument("--subjects", help="JSON receiving aliases mapped to frozen subject IDs or stable labels")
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
                help="JSON alpha/exchangeability/group/observation assumptions and optional units/observation_identity",
            )
        if name == "assess-use":
            item.add_argument("--interval", required=True)
        if name == "evaluate":
            item.add_argument("--request", required=True, help="JSON question, quantities and conditions; no executable code")
        if name == "bind-formula":
            item.add_argument("--values", required=True, help="Explicit finite coefficient bindings JSON")
        if name == "stability-prepare":
            item.add_argument("--options", required=True, help="Resampling/search plan in JSON or YAML")
        if name == "stability-fit":
            item.add_argument("--id", required=True, help="Scheduled experiment run ID")
        if name == "measurement-plan":
            item.add_argument("--id", action="append", required=True, help="Selected measured candidate IDs")
            item.add_argument("--reason", required=True)
        if name == "interval-audit":
            item.add_argument("--data", required=True)
            item.add_argument("--options", help="JSON units, observation_identity and predeclared conditions; no recalibration")
        if name == "compare":
            item.add_argument("--evaluation", action="append", default=[])
            item.add_argument("--cross-method-pareto", action="store_true",
                              help="Save an exploratory Pareto front across comparable discovery candidates")
            subjects = item.add_mutually_exclusive_group()
            subjects.add_argument("--by-method", action="store_true", help="Compare fixed representatives of each discovery attempt and applicability group")
            subjects.add_argument("--individual-only", action="store_true", help="Read all individual subjects without computing pairs")
            subjects.add_argument("--pair", action="append", nargs=2, metavar=("LEFT", "RIGHT"),
                                  help="Compare this ordered pair only; repeat for more pairs")
            subjects.add_argument(
                "--pair-id",
                action="append",
                help="Compare all pairs within this subject set; all candidate evaluations remain",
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
        if name == "finalize":
            item.add_argument("--decision", required=True)
            item.add_argument("--final-labels", help="Released CSV for a prepared deferred Final partition")
        if name == "audit":
            subjects = item.add_mutually_exclusive_group(required=True)
            subjects.add_argument("--decision", help="Use the audit subjects fixed by this decision")
            subjects.add_argument("--comparison", help="Use the Selection representatives fixed by a by-method comparison")
            observations = item.add_mutually_exclusive_group()
            observations.add_argument("--external", help="JSON declaration of external observations; omit to use Final")
            observations.add_argument("--final-labels", help="Released CSV for a prepared deferred Final partition")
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
            review = review_inputs(args.input)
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
                             unit_definitions=read_json(args.unit_definitions, parse_float=Decimal) if args.unit_definitions else None,
                             output_unit=args.output_unit, pairs=read_json(args.pairs) if args.pairs else None,
                             residual=args.residual, target_unit=args.target_unit, id_columns=args.id_column)
    elif args.command == "study":
        result = create_study(args.input, run_dir=args.run_dir)
        from .equation_evaluation.study_storage import open_study_archive

        with open_study_archive(result, complete=False) as (context, records, rows, _, _, _):
            subjects = [{"id": record["id"], "kind": record["kind"], "formula": row.get("formula"),
                         "eligible": row.get("eligible"), "reason": row.get("reason")}
                        for record, row in zip(records, rows, strict=True)]
        print(json.dumps({
            "output": str(result),
            "subjects": subjects,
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
            subjects=read_json(args.subjects) if args.subjects else None,
            **_output_options(args),
        )
    elif args.command == "formula":
        from .formula import analyze_formula
        result = analyze_formula(args.input, run_dir=args.run_dir)
    elif args.command == "bind-formula":
        from .formula import bind_formula
        result = bind_formula(args.input, read_json(args.values), run_dir=args.run_dir)
    elif args.command == "validation-prepare":
        from .validation_plan import prepare_validation
        result = prepare_validation(args.input, run_dir=args.run_dir)
    elif args.command == "cross-validate":
        from .validation import run_validation
        result = run_validation(args.input, run_dir=args.run_dir)
        execution = read_json(result / "result.json")["execution"]
        print(json.dumps({"output": str(result), "execution": execution}, indent=2))
        if execution["status"] == "validation_incomplete":
            raise SystemExit(1)
        return
    elif args.command == "validation-compare":
        from .validation import compare_validation
        result = compare_validation(args.input, run_dir=args.run_dir)
    elif args.command == "stability-prepare":
        from .stability import prepare_stability
        result = prepare_stability(args.input, args.options, run_dir=args.run_dir)
    elif args.command == "stability-fit":
        from .stability import run_stability_fit
        result = run_stability_fit(args.input, args.id)
    elif args.command == "stability-compare":
        from .stability import compare_stability
        result = compare_stability(args.input, run_dir=args.run_dir)
    elif args.command == "measurement-plan":
        from .measurement_design import save_measurement_plan
        result = save_measurement_plan(args.input, args.id, reason=args.reason, run_dir=args.run_dir)
    elif args.command == "interval-audit":
        from .prediction_intervals import audit_prediction_interval
        result = audit_prediction_interval(args.input, args.data, run_dir=args.run_dir,
                                          **(read_json(args.options, parse_float=Decimal) if args.options else {}))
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
            args.input, args.request, run_dir=args.run_dir
        )
        saved = read_json(result / "result.json")
        outcome = saved["outcome"]
        failed = outcome == "failed" or saved["worker_exit_code"] != 0
        reason = saved.get("reason")
        if failed and not reason:
            reason = f"Evaluation worker exit {saved['worker_exit_code']}; see worker.log"
        status = {"output": str(result), "outcome": outcome}
        if reason:
            status["reason"] = reason
        print(json.dumps(status, ensure_ascii=False, indent=2))
        if failed:
            raise SystemExit(1)
        return
    elif args.command == "compare":
        result = compare_equations(
            args.input, run_dir=args.run_dir, evaluations=args.evaluation,
            pair_ids=[] if args.individual_only else args.pair_id, pairs=args.pair, by_method=args.by_method,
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
        audit_options = {"run_dir": args.run_dir, "external": args.external, "final_labels": args.final_labels}
        try:
            if args.comparison is not None:
                result = score_representatives(args.input, comparison_dir=args.comparison, **audit_options)
            else:
                result = audit_hypotheses(args.input, args.decision, **audit_options)
        except (ValueError, OSError) as exc:
            parser.exit(1, f"audit: {exc}\n")
    elif args.command == "calibrate":
        from .prediction_intervals import calibrate_prediction

        result = calibrate_prediction(
            args.input, args.decision, args.data, run_dir=args.run_dir, **read_json(args.options)
        )
    elif args.command == "assess-use":
        result = assess_prediction_use(args.input, args.interval, run_dir=args.run_dir)
    elif args.command == "finalize":
        result = finalize_hypothesis(args.input, args.decision, run_dir=args.run_dir, final_labels=args.final_labels)
    elif args.command == "outputs":
        from .reporting import export_outputs

        result = export_outputs(
            args.input,
            output_dir=args.output,
            include_html=not args.no_html,
            **_output_options(args),
        )
    elif args.command == "evidence":
        from .reporting import export_figure_evidence, list_subject_figures, read_report_evidence, verify_report
        from .report_storage import EVIDENCE_GROUPS

        selected = {group: getattr(args, group) for group in EVIDENCE_GROUPS}
        if args.figures_for is not None:
            if args.output or args.all_figures or args.verify_all or any(selected.values()):
                parser.error("--figures-for takes one subject and returns its figure catalog")
            print(json.dumps(list_subject_figures(args.input, args.figures_for), indent=2, ensure_ascii=False))
            return
        if args.output or args.all_figures:
            if (not args.output or args.verify_all or any(ids for key, ids in selected.items() if key != "figures")
                    or bool(args.figures) == bool(args.all_figures)):
                parser.error("--output requires --figure ID or --all-figures with no other selections")
            print(export_figure_evidence(args.input, output_dir=args.output, figures=args.figures, all_figures=args.all_figures))
            return
        if args.verify_all and any(selected.values()):
            parser.error("--verify-all cannot be combined with item selections")
        result = verify_report(args.input) if args.verify_all else read_report_evidence(args.input, **selected)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    elif args.command == "discover":
        result = run_discovery(args.input, args.engine, args.seed, Path(args.run_dir))
    elif args.command == "prepare":
        result = prepare_problem(args.input, run_dir=Path(args.run_dir), study_plan=args.study_plan)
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
