"""Read-only input review using the same preparation and adapter boundaries as a run."""

from pathlib import Path
from tempfile import TemporaryDirectory

from ._version import runtime_identity
from .config import resolve_config
from .data import digest, load_prepared_run, prepare, write_json
from .engines.registry import engine_capabilities, engine_modules, get_engine
from .engines.runner import planned_job, review_attempt, review_reason
from .units import unit_policy


def engine_catalog(name=None):
    names = [name] if name is not None else sorted(engine_modules())
    return {engine: engine_capabilities(get_engine(engine)) for engine in names}


def review_inputs(config):
    """Validate data integrity, never fit/search/score or retain a prepared dataset."""
    cfg = resolve_config(config)
    data = cfg["data"]
    if not data["local_path"]:
        raise ValueError("data.local_path must point to the input CSV")
    # Reuse preparation without interpreting any Final labels.
    with TemporaryDirectory(prefix="symbolic-input-review-") as temporary:
        refs = prepare(cfg, Path(temporary) / "prepared", record_exposure=False)
        return review_prepared(refs)


def review_prepared(prepared_ref):
    """Use the same frozen Train request for the launcher and validate command."""
    refs, prepared = load_prepared_run(prepared_ref)
    with unit_policy(prepared):
        return _review_prepared(refs, prepared)


def save_preparation_review(refs):
    """Record a review of the completed preparation without changing its identity."""
    path = Path(refs["run"]).with_name("input_review.json")
    write_json(path, review_prepared(refs))


def _review_prepared(refs, prepared):
    cfg = prepared["config"]
    data, search = cfg["data"], cfg["search"]
    attempts = {}
    common = runtime_identity()
    cache = {}
    for engine in search["engines"]:
        for seed in search["seeds"]:
            job = planned_job(refs, prepared, engine, seed, common_identity=common)
            attempts[f"{engine}/{seed}"] = review_attempt(job, Path(refs["run"]).parent, cache=cache)
    columns = prepared["unit_coordinates"]["columns"]
    return {
        "prepared_sha256": digest(refs["run"]),
        "status": "blocked" if any(review_reason(item) for item in attempts.values()) else "inputs_valid",
        "prepared_package_identity": prepared["package_identity"],
        "review_runtime": common,
        "path_base": str(Path.cwd()),
        "data_file": str(Path(data["local_path"]).absolute()),
        "identity_column": "sample_id",
        "group_column": cfg["split"]["group_column"],
        "feature_columns": data["feature_columns"],
        "target_column": data["target_column"],
        "unit_coordinates": columns,
        "working_domains": data["domain"],
        "working_variables": prepared["variables"],
        "target": prepared["target"],
        "split": cfg["split"],
        "partitions": prepared["partitions"],
        "search_budget": {
            key: search[key]
            for key in (
                "seeds",
                "max_wall_seconds",
                "candidate_pool_policy",
                "max_export_candidates",
                "allow_partial_engines",
            )
        },
        "requirements": prepared["requirements"],
        "attempts": attempts,
        "not_checked": [
            "Only adapter-provided static input checks ran. An extension without validate_request is explicitly not_available.",
            "Native libraries, runtime startup, GPU availability and checkpoint deserialization were not tested; verified file hashes and input checks are not native readiness evidence.",
            "No search, fitting, predictions or scoring were performed. Final labels are interpreted only in an explicit audit.",
        ],
    }


def format_input_review(review):
    lines = [
        f"Input review: {review['status']}",
        f"CSV: {review['data_file']}",
        f"Relative path base: {review['path_base']}",
    ]
    lines.append(f"Identity: sample_id; group: {review['group_column'] or '(not declared)'}")
    lines.append("Columns (CSV unit -> working unit, working = scale * CSV + offset):")
    for column in [*review["feature_columns"], review["target_column"]]:
        item = review["unit_coordinates"][column]
        role = "target" if column == review["target_column"] else "input"
        lines.append(
            f"  {role} {column}: {item['source_unit'] or 'unknown'} -> {item['problem_unit'] or 'unknown'}; scale={item['scale']}, offset={item['offset']}; role={item['coordinate_role'] or 'unknown'}"
        )
        if column in review["working_domains"]:
            lines.append(
                f"    working domain: {review['working_domains'][column]} {item['problem_unit'] or '(unknown unit)'}"
            )
    lines.append("Execution variables: " + ", ".join(f"{v['id']}={v['column']}" for v in review["working_variables"]))
    lines.append(
        "Partitions: "
        + "; ".join(
            f"{name}: {item['n_rows']} rows / {item['n_groups']} groups" for name, item in review["partitions"].items()
        )
    )
    lines.append(f"Budget: {review['search_budget']}")
    requirements = review["requirements"]
    responses = requirements["required_responses"]
    lines.append(
        f"Requirements: max_nodes={requirements['max_nodes']}, require_units={requirements['require_units']}, unit_search={requirements.get('unit_search', False)}, template={'present' if requirements['equation_template'] else 'none'}, fixed_constants={list(requirements['fixed_constants'])}"
    )
    lines.append(
        f"Response conditions: {len(responses['points'])} probes, bounds={responses['bounds']} {review['target']['unit'] or '(unknown unit)'} (working target unit), {len(responses['checks'])} derivative checks (sampled, not global guarantees)"
    )
    lines.append("Selected engines (static input checks only; native readiness is not certified):")
    for name, item in review["attempts"].items():
        lines.append(
            f"  {name}: declared options={item['options'] or '(adapter defaults)'}; runtime={item['runtime'] or '(current Python, cpu)'}; assets={item['assets'] or '(none)'}"
        )
        lines.append(f"    resolved options: {item['resolved_options'] or '(adapter defaults)'}")
        for condition, application in item["constraint_application"].items():
            lines.append(f"    {condition}: {application}")
        lines.append(f"    response constraints: {item['response_mode']}; search support={item['capabilities'].get('search_constraints', [])}")
        lines.append(f"    effective allowed operators: {', '.join(item['effective_operator_subset'])}")
        if item["input_projection"]:
            lines.append(f"    declared native input columns: {', '.join(item['native_input_columns'])}")
        lines.append(
            f"    adapter input checks: {item['adapter_validation']}; asset integrity: {item['asset_verification']['status']}"
        )
        for issue in [*item["declared_input_issues"], *item["adapter_input_issues"], *item["asset_input_issues"]]:
            lines.append(f"    BLOCKED: {issue['reason']}")
    lines.extend(["Scope:", *(f"  {note}" for note in review["not_checked"])])
    lines.append("Use --json for the complete canonical requirements and capability declarations.")
    return "\n".join(lines)
