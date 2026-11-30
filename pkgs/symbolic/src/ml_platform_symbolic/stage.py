"""Prepare frozen data for discovery and equation studies."""

from pathlib import Path

from .config import resolve_config
from .data import digest, prepare, study_label_columns, write_json
from .units import declared_unit_labels


def prepare_problem(config, *, run_dir, study_plan=None):
    """Freeze one public problem and review its native requests without searching."""
    from .input_review import review_prepared

    cfg = resolve_config(config)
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
        run = Path(refs["run"])
        if plan is not None:
            from .equation_evaluation.api import resolve_study_inputs

            resolve_study_inputs(plan, refs, provenance, record_use=False, declared=declared)
            plan_path = write_json(run.with_name("study_plan.json"), plan)
        review_path = write_json(run.with_name("input_review.json"), review_prepared(refs))
        provenance["preparation"] = {"review_sha256": digest(review_path)}
        if plan is not None:
            provenance["preparation"]["study_plan_sha256"] = digest(plan_path)
            if plan.get("final_history") == "known_exposed":
                provenance["preparation"]["final_history"] = "known_exposed"
        write_json(run, {**provenance, "observation_index": {
            **provenance["observation_index"], "file": Path(provenance["observation_index"]["file"]).name,
        }})

    return prepare(cfg, run_dir, label_columns=study_label_columns(plan or {}),
                   unit_labels=declared_unit_labels(plan or {}), finish=finish)
