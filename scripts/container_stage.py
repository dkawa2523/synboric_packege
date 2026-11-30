"""Container transport for the same prepared problem and public package stages."""

import argparse
from pathlib import Path

from ml_platform_symbolic.data import digest, read_json, write_json
from ml_platform_symbolic.domains import initialize_runtime_extensions
from ml_platform_symbolic.engines.runner import (
    discovery_state,
    recover_container_discovery,
    run_discovery,
    summarize_discoveries,
)
from ml_platform_symbolic.equation_comparison import freeze_discovery_comparison, publish_discovery_comparison
from ml_platform_symbolic.stage import prepare_problem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    commands = {name: stages.add_parser(name) for name in ("prepare", "prepared", "discover", "recover", "summarize", "compare", "publish", "resume")}
    for command in commands.values():
        command.add_argument("--run-dir", required=True, type=Path)
        command.add_argument("--runtime-extensions", help="Explicit trusted installed module/version declarations")
    commands["prepare"].add_argument("--config", required=True)
    commands["prepare"].add_argument("--study-plan", help="Study settings bound to this prepared problem and discoveries")
    commands["prepared"].add_argument("--prepared", required=True, help="Existing frozen preparation; no observation re-reading")
    commands["compare"].add_argument("--interpretation", action="store_true")
    commands["resume"].add_argument("--interpretation", action="store_true")
    commands["resume"].add_argument("--output", type=Path, help="New readout directory if the usual destination is occupied")
    for name in ("discover", "recover"):
        commands[name].add_argument("--engine", required=True)
        commands[name].add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    root = args.run_dir.resolve()
    declarations = read_json(args.runtime_extensions) if args.runtime_extensions else []
    if args.stage in {"prepare", "prepared"}:
        if root.exists() and any(p.name != "container_execution.json" for p in root.iterdir()):
            raise ValueError("Container run directory must be new/empty")
        initialize_runtime_extensions(declarations)
        if args.stage == "prepared":
            from ml_platform_symbolic.data import load_prepared_run
            refs, _ = load_prepared_run(args.prepared)
        else:
            refs = prepare_problem(args.config, run_dir=root / "prepare", study_plan=args.study_plan)
        write_json(root / "state.json", discovery_state(refs, root=root))
        return
    state = read_json(root / "state.json")
    reference = state.get("prepare")
    if not isinstance(reference, str) or not reference:
        raise ValueError("Expected the current preparation reference in the task state")
    prepared = (root / reference).resolve()
    if not prepared.is_file() or digest(prepared) != state.get("prepared_sha256"):
        raise ValueError("Task preparation changed or is missing")
    initialize_runtime_extensions(declarations, frozen=state["runtime_extensions"])
    if args.stage == "discover":
        directory = root / "discover" / args.engine / str(args.seed)
        run_discovery(prepared, args.engine, args.seed, directory)
    elif args.stage == "recover":
        failure = read_json(root / "container_execution.json")["attempt_failures"][f"{args.engine}/{args.seed}"]
        directory = root / "discover" / args.engine / str(args.seed)
        recover_container_discovery(prepared, args.engine, args.seed, directory, failure)
    elif args.stage == "summarize":
        summarize_discoveries(prepared, root)
    elif args.stage in {"compare", "resume"}:
        if args.stage == "resume":
            execution_file = root / "container_execution.json"
            if execution_file.is_file() and not read_json(execution_file).get("finished_at"):
                raise ValueError("Wait until the original launcher has finished before resuming comparison")
        freeze_discovery_comparison(prepared, root, interpretation=args.interpretation)
        if args.stage == "resume":
            publish_discovery_comparison(root, output_dir=args.output)
    elif args.stage == "publish":
        publish_discovery_comparison(root)


if __name__ == "__main__":
    main()
