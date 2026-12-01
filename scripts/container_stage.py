"""Container transport for the same prepared problem and public package stages."""

import argparse
from pathlib import Path

from ml_platform_symbolic.data import read_json, relative_reference, write_json
from ml_platform_symbolic.domains import initialize_runtime_extensions
from ml_platform_symbolic.engines.runner import (
    prepare_discovery_task,
    read_discovery_task,
    recover_container_discovery,
    run_task_discovery,
    summarize_discoveries,
)
from ml_platform_symbolic.equation_comparison import freeze_discovery_comparison, publish_discovery_comparison
from ml_platform_symbolic.stage import prepare_problem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    commands = {name: stages.add_parser(name) for name in ("prepare", "discover", "recover", "summarize", "compare", "publish", "resume", "validation")}
    for command in commands.values():
        command.add_argument("--run-dir", required=True, type=Path)
        command.add_argument("--runtime-extensions", help="Explicit trusted installed module/version declarations")
    source = commands["prepare"].add_mutually_exclusive_group(required=True)
    source.add_argument("--config")
    source.add_argument("--prepared", help="Existing frozen preparation; no observation re-reading")
    commands["validation"].add_argument("--prepared", required=True)
    commands["validation"].add_argument("--receipt", required=True, type=Path)
    commands["prepare"].add_argument("--study-plan", help="Study settings bound to this prepared problem and discoveries")
    commands["compare"].add_argument("--interpretation", action="store_true")
    commands["resume"].add_argument("--interpretation", action="store_true")
    commands["resume"].add_argument("--output", type=Path, help="New readout directory if the usual destination is occupied")
    for name in ("discover", "recover"):
        commands[name].add_argument("--engine", required=True)
        commands[name].add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    root = args.run_dir.resolve()
    declarations = read_json(args.runtime_extensions) if args.runtime_extensions else []
    if args.stage == "validation":
        from ml_platform_symbolic.validation import DiscoveryRequired, run_validation

        initialize_runtime_extensions(declarations)
        try:
            result = run_validation(args.prepared, run_dir=root, external_discovery=True, invocation=args.receipt.parent.name)
        except DiscoveryRequired as pending:
            status = {"prepared": relative_reference(root, pending.prepared), "task": relative_reference(root, pending.task)}
        else:
            status = {"result": relative_reference(root, result), "execution": read_json(result / "result.json")["execution"]}
        write_json(args.receipt, status)
        return
    if args.stage == "prepare":
        if args.prepared and args.study_plan:
            parser.error("--prepared uses its frozen study plan")
        if root.exists() and any(p.name != "container_execution.json" for p in root.iterdir()):
            raise ValueError("Container run directory must be new/empty")
        initialize_runtime_extensions(declarations)
        if args.prepared:
            refs = args.prepared
        else:
            refs = prepare_problem(args.config, run_dir=root / "prepare", study_plan=args.study_plan)
        prepare_discovery_task(refs, run_dir=root, fresh_review=bool(args.prepared))
        return
    state, _ = read_discovery_task(root)
    initialize_runtime_extensions(declarations, frozen=state["runtime_extensions"])
    if args.stage == "discover":
        run_task_discovery(root, args.engine, args.seed)
    elif args.stage == "recover":
        failure = read_json(root / "container_execution.json")["attempt_failures"][f"{args.engine}/{args.seed}"]
        recover_container_discovery(root, args.engine, args.seed, failure)
    elif args.stage == "summarize":
        summarize_discoveries(root)
    elif args.stage in {"compare", "resume"}:
        if args.stage == "resume":
            execution_file = root / "container_execution.json"
            if execution_file.is_file() and not read_json(execution_file).get("finished_at"):
                raise ValueError("Wait until the original launcher has finished before resuming comparison")
        freeze_discovery_comparison(root, interpretation=args.interpretation)
        if args.stage == "resume":
            publish_discovery_comparison(root, output_dir=args.output)
    elif args.stage == "publish":
        publish_discovery_comparison(root)


if __name__ == "__main__":
    main()
