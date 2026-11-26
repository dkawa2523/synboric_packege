"""Container transport for the same prepared problem and public package stages."""

import argparse
from pathlib import Path

from ml_platform_symbolic.config import load_config
from ml_platform_symbolic.data import read_json, write_json
from ml_platform_symbolic.engines.runner import (
    discovery_state,
    recover_container_discovery,
    run_discovery,
    summarize_discoveries,
)
from ml_platform_symbolic.equation_comparison import compare_discoveries
from ml_platform_symbolic.stage import prepare_problem


def initialize_extensions(path, *, frozen=None):
    """Only an explicit caller declaration authorizes installed extension imports."""
    from ml_platform_symbolic.domains import initialize_runtime_extensions, runtime_extensions

    declarations = read_json(path) if path else []
    fields = {"module", "version", "sha256", "implementation_sha256"}
    if not isinstance(declarations, list) or any(
        not isinstance(item, dict) or not {"module", "version"} <= item.keys() or set(item) - fields
        for item in declarations
    ):
        raise ValueError("Runtime extensions must be an explicit module/version list with optional source fingerprints")
    if frozen is not None:
        if len(declarations) != len(frozen) or any(
            any(saved.get(key) != value for key, value in declared.items())
            for declared, saved in zip(declarations, frozen, strict=True)
        ):
            raise ValueError("Explicit runtime extensions differ from this prepared task")
        declarations = frozen
    initialize_runtime_extensions(declarations)
    resolved = runtime_extensions()
    if frozen is not None and resolved != frozen:
        raise ValueError("Runtime extension implementation differs from this prepared task")
    return resolved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    commands = {name: stages.add_parser(name) for name in ("prepare", "prepared", "discover", "recover", "summarize", "compare")}
    for command in commands.values():
        command.add_argument("--run-dir", required=True, type=Path)
        command.add_argument("--runtime-extensions", help="Explicit trusted installed module/version declarations")
    commands["prepare"].add_argument("--config", required=True)
    commands["prepare"].add_argument("--study-plan", help="Study settings bound to this prepared problem and discoveries")
    commands["prepared"].add_argument("--prepared", required=True, help="Existing frozen preparation; no observation re-reading")
    for name in ("discover", "recover"):
        commands[name].add_argument("--engine", required=True)
        commands[name].add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    root = args.run_dir.resolve()
    if args.stage in {"prepare", "prepared"}:
        if root.exists() and any(p.name != "container_execution.json" for p in root.iterdir()):
            raise ValueError("Container run directory must be new/empty")
        initialize_extensions(args.runtime_extensions)
        if args.stage == "prepared":
            from ml_platform_symbolic.data import load_prepared_run
            refs, _ = load_prepared_run(args.prepared)
        else:
            refs = prepare_problem(
                load_config(args.config), run_dir=root / "prepare",
                study_plan=read_json(args.study_plan) if args.study_plan else None,
            )
        write_json(root / "state.json", discovery_state(refs))
        return
    state = read_json(root / "state.json")
    initialize_extensions(args.runtime_extensions, frozen=state["runtime_extensions"])
    prepared = state["prepare"]
    if args.stage == "discover":
        directory = root / "discover" / args.engine / str(args.seed)
        refs = run_discovery(prepared, args.engine, args.seed, directory)
        write_json(directory / "refs.json", refs)
    elif args.stage == "recover":
        failure = read_json(root / "container_execution.json")["attempt_failures"][f"{args.engine}/{args.seed}"]
        directory = root / "discover" / args.engine / str(args.seed)
        refs = recover_container_discovery(prepared, args.engine, args.seed, directory, failure)
        if refs is not None:
            write_json(directory / "refs.json", refs)
    elif args.stage == "summarize":
        summarize_discoveries(prepared, root)
    elif args.stage == "compare":
        compare_discoveries(prepared, root)


if __name__ == "__main__":
    main()
