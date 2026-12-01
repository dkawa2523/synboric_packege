"""Prepare frozen data for discovery and equation studies."""

from pathlib import Path

from .config import load_config, resolve_config
from .data import digest, prepare, read_json, study_label_columns, write_json, write_study_request
from .units import declared_unit_labels


def prepare_problem(config, *, run_dir, study_plan=None):
    """Freeze one public problem and review its native requests without searching."""
    from .input_review import save_preparation_review

    config, literals = load_config(config, problem_path=()) if isinstance(config, (str, Path)) else (config, None)
    cfg = resolve_config(config, _declared_literals=literals)
    plan = declared = None
    if study_plan is not None:
        from .equation_evaluation.api import _study_plan_file, validate_study_plan

        if isinstance(study_plan, (str, Path)):
            plan, _, declared = _study_plan_file(study_plan)
        else:
            plan = dict(study_plan)
        validate_study_plan(plan)
        if {"prepared_run", "problem", "sources"} & set(plan):
            raise ValueError("The study plan uses this preparation and its discovery sources")
    def finish(refs, provenance):
        if plan is not None:
            from .equation_evaluation.api import resolve_study_inputs

            resolve_study_inputs(plan, refs, provenance, record_use=False, declared=declared)
            if "validation" in plan:
                run = Path(refs["run"])
                recipe = write_study_request(run.with_name("validation_problem.json"), config, literals)
                manifest = read_json(run)
                manifest["validation_problem_sha256"] = digest(recipe)
                write_json(run, manifest)
        save_preparation_review(refs)

    return prepare(cfg, run_dir, label_columns=study_label_columns(plan or {}),
                   unit_labels=declared_unit_labels(plan or {}), study_plan=plan, declared_study_fields=declared, finish=finish)
