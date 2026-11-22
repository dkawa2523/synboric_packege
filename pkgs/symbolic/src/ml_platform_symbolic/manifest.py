"""Public declarations belong to the domain; SDK transport belongs to spdml."""

from ml_platform_core.contracts import PackageManifest, ParameterSpec, StageSpec

# Internal numerical projection. Public input has one requirements object and
# must select its engines; it does not expose task dispatch or frozen coordinates.
DEFAULTS = {
    "_sampling_provenance": [],
    "domain": None,
    "input_map": None,
    "observation_model": None,
    "data": {
        "local_path": None,
        "target_column": None,
        "feature_columns": [],
        "id_columns": ["sample_id"],
        "units": {},
        "source_units": {},
        "display_units": {},
        "coordinate_roles": {},
        "domain": {},
        "fixed_constants": {},
    },
    "split": {
        "method": "fixed",
        "file": None,
        "group_column": None,
        "seed": 42,
        "valid_size": 0.2,
        "selection_size": 0.2,
    },
    "search": {
        "engines": ["dictionary"],
        "operators": ["add", "sub", "mul", "div"],
        "seeds": [42],
        "max_wall_seconds": 300,
        "max_export_candidates": 100,
        "candidate_pool_policy": "all",
        "allow_partial_engines": False,
        "response_mode": "search",
        "engine_options": {},
        "runtimes": {},
    },
    "constraints": {
        "equation_template": None,
        "max_nodes": 30,
        "max_free_parameters": None,
        "require_units": False,
        "unit_search": False,
        "allowed_variables": None,
        "probes": [],
        "response_bounds": [None, None],
        "response_checks": [],
        "response_enforcement": None,
    },
    "evaluation": {"mode": "holdout"},
    "model_assets": {},
}
_VALUE_TYPES = {bool: "bool", int: "int", float: "float", str: "str", dict: "dict", list: "list", type(None): "str"}
PARAMETERS = (
    ParameterSpec("Requirements/common", "dict", ("requirements",),
                  "Operators, constants, source complexity, units, known structure and finite response requirements"),
    ParameterSpec("ModelAssets/manifests", "dict", ("model_assets",), "Fixed local per-engine asset manifests"),
    *tuple(
        ParameterSpec(
            f"{'Input' if section == 'data' else section.title()}/{key}",
            _VALUE_TYPES[type(value)],
            (section, key),
            ("Explicit response checks; each supports points and/or optional finite-box sampling"
             if section == "constraints" and key == "response_checks" else f"Symbolic {section}.{key}"),
        )
        for section, values in DEFAULTS.items()
        if isinstance(values, dict) and section not in {"constraints", "model_assets"}
        for key, value in values.items()
        if not (section == "data" and key in {"source_units", "fixed_constants"})
        and not (section == "search" and key == "operators")
    ),
)
ARTIFACTS = {
    "prepare": ("run", "train", "selection", "final"),
    "discover": ("candidates", "engine_summary"),
    "infer": ("predictions", "result_summary"),
}
SYMBOLIC_MANIFEST = PackageManifest(
    tasks=(),
    stages=tuple(StageSpec(k, PARAMETERS, v) for k, v in ARTIFACTS.items()),
)
