import math
from copy import deepcopy
from pathlib import Path

from ml_platform_core.config import deep_merge

from .coordinates import canonical_problem
from .domains import validate_bounds
from .expression_graph import MAX_STORED_NODES
from .expressions import ARITY
from .problem import unpack_requirements
from .response_sampling import materialize_response_sampling
from .units import require_canonical, unit_spec, validate_unit_mapping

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


def load_config(path):
    """Preserve JSON numbers (YAML 1.1 treats JSON 1e-6 as a string)."""
    path = Path(path)
    if path.suffix.lower() != ".json":
        import yaml

        class UniqueLoader(yaml.SafeLoader):
            def construct_mapping(self, node, deep=False):
                self.flatten_mapping(node)
                mapping = {}
                for key_node, value_node in node.value:
                    key = self.construct_object(key_node, deep=deep)
                    try:
                        duplicate = key in mapping
                    except TypeError as exc:
                        raise ValueError("YAML setting keys must be scalar values") from exc
                    if duplicate:
                        raise ValueError(f"Duplicate YAML setting: {key}; keep one explicit value")
                    mapping[key] = self.construct_object(value_node, deep=deep)
                return mapping

        try:
            return yaml.load(path.read_text(encoding="utf-8-sig"), Loader=UniqueLoader)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML configuration: {exc}") from exc

    from .data import read_json

    return read_json(path)


def _string_list(value, name, *, nonempty=True):
    if (
        not isinstance(value, list)
        or (nonempty and not value)
        or any(not isinstance(item, str) or not item.strip() for item in value)
        or len(set(value)) != len(value)
    ):
        raise ValueError(f"{name} must be a {'nonempty ' if nonempty else ''}list of distinct nonempty strings")


def _finite_number(value, name, *, minimum=0, strict=False):
    if type(value) not in {int, float} or not math.isfinite(value) or (value <= minimum if strict else value < minimum):
        raise ValueError(f"{name} must be a finite number {'>' if strict else '>='} {minimum}")


def _validate_columns(cfg):
    data = cfg["data"]
    _string_list(data["feature_columns"], "data.feature_columns")
    _string_list(data["id_columns"], "data.id_columns", nonempty=False)
    target = data["target_column"]
    if not isinstance(target, str) or not target.strip():
        raise ValueError("data.target_column must name one nonempty response column")
    group = cfg["split"]["group_column"]
    if group is not None and (not isinstance(group, str) or not group.strip()):
        raise ValueError("split.group_column must be a nonempty column name or null")
    if set(data["feature_columns"]) & {target, "sample_id", group, *data["id_columns"]}:
        raise ValueError("Features must be distinct and exclude target, IDs and group columns")
    if target in {"sample_id", group, *data["id_columns"]}:
        raise ValueError("data.target_column must exclude identity and group columns")


def _check_unknown(config):
    for section, values in config.items():
        if section not in DEFAULTS:
            raise ValueError(f"Unknown setting: {section}")
        if isinstance(DEFAULTS[section], dict):
            if not isinstance(values, dict):
                raise ValueError(f"{section} must be a mapping")
            if section != "model_assets":
                unknown = set(values) - set(DEFAULTS[section])
                if unknown:
                    raise ValueError(f"Unknown {section} settings: {sorted(unknown)}")


def _validate_split(cfg):
    if cfg["split"]["method"] not in {"fixed", "group"}:
        raise ValueError("split.method must be fixed or group")
    if cfg["split"]["method"] == "fixed" and not cfg["split"]["file"]:
        raise ValueError("Fixed split requires split.file")
    if cfg["split"]["method"] == "group" and not cfg["split"]["group_column"]:
        raise ValueError("Group split requires split.group_column")
    for key in ("valid_size", "selection_size"):
        value = cfg["split"][key]
        if type(value) not in {int, float} or not math.isfinite(value) or not 0 < value < 1:
            raise ValueError(f"split.{key} must be in (0,1)")
    if type(cfg["split"]["seed"]) is not int or cfg["split"]["seed"] < 0:
        raise ValueError("split.seed must be a nonnegative integer")


def _validate_search(search):
    if search["response_mode"] not in {"search", "filter"}:
        raise ValueError("search.response_mode must be search or explicit filter-only control")

    from .engines.registry import ENGINES

    _string_list(search["engines"], "search.engines", nonempty=False)
    unknown = set(search["engines"]) - set(ENGINES)
    if unknown:
        raise ValueError(f"Unsupported engines {sorted(unknown)}; available: {sorted(ENGINES)}")
    _string_list(search["operators"], "search.operators")
    if (
        not isinstance(search["seeds"], list)
        or not search["seeds"]
        or any(type(seed) is not int or seed < 0 for seed in search["seeds"])
        or len(set(search["seeds"])) != len(search["seeds"])
    ):
        raise ValueError("Engines and nonnegative integer seeds must be nonempty and unique")
    if set(search["operators"]) - set(ARITY) or not search["operators"]:
        raise ValueError("Unsupported/empty operators")
    if type(search["max_export_candidates"]) is not int or search["max_export_candidates"] < 1:
        raise ValueError("search.max_export_candidates must be a positive integer")
    _finite_number(search["max_wall_seconds"], "search.max_wall_seconds", strict=True)
    if type(search["allow_partial_engines"]) is not bool:
        raise ValueError("search.allow_partial_engines must be true or false")
    for key in ("engine_options", "runtimes"):
        if not isinstance(search[key], dict) or any(not isinstance(v, dict) for v in search[key].values()):
            raise ValueError(f"search.{key} must map selected engine names to settings objects")
    if search["candidate_pool_policy"] not in {"all", "pareto_diverse"}:
        raise ValueError("candidate_pool_policy must be all or pareto_diverse")
    if set(search["engine_options"]) - set(search["engines"]):
        raise ValueError("engine_options contains an unselected engine")
    if set(search["runtimes"]) - set(search["engines"]):
        raise ValueError("runtimes contains an unselected engine")
    for runtime in search["runtimes"].values():
        if not isinstance(runtime, dict) or set(runtime) - {"device", "profile"}:
            raise ValueError("Each search.runtimes entry accepts only device and profile; Python belongs to the calling environment")
        if "device" in runtime and not isinstance(runtime["device"], str):
            raise ValueError("Runtime device must be a string")
        if "profile" in runtime and (not isinstance(runtime["profile"], str) or not runtime["profile"].strip()):
            raise ValueError("Runtime profile must name an explicit nonempty Linux profile")


def _validate_constraints(constraints):
    enforcement = constraints.get("response_enforcement")
    if enforcement is not None and (not isinstance(enforcement, str) or enforcement not in {"hard", "soft"}):
        raise ValueError("Response enforcement must be null, hard or soft")

    if type(constraints["max_nodes"]) is not int or not 1 <= constraints["max_nodes"] <= MAX_STORED_NODES:
        raise ValueError("Invalid node limit")
    if type(constraints["require_units"]) is not bool:
        raise ValueError("constraints.require_units must be true or false")
    if type(constraints["unit_search"]) is not bool:
        raise ValueError("constraints.unit_search must be true or false")
    for key in ("probes", "response_checks"):
        if not isinstance(constraints[key], list):
            raise ValueError(f"constraints.{key} must be a list")
    validate_bounds(constraints["response_bounds"])
    if constraints["response_bounds"] != [None, None] and not constraints["probes"]:
        raise ValueError("response_bounds requires explicit probes")
    cap = constraints["max_free_parameters"]
    if cap is not None and (type(cap) is not int or cap < 0):
        raise ValueError("max_free_parameters must be a nonnegative integer or null")
    for request in constraints["response_checks"]:
        required = {"order", "sign", "step", "tolerance", "points"}
        if (
            not isinstance(request, dict)
            or not required <= request.keys()
            or request.keys() - required - {"name", "knowledge", "feature", "direction", "path_unit"}
            or (("feature" in request) == ("direction" in request))
            or ("direction" in request and "path_unit" not in request)
        ):
            raise ValueError(
                "Each response check needs feature OR explicit direction/path_unit plus order/sign/step/tolerance/points"
            )
        if type(request["order"]) is not int or request["order"] not in {1, 2} or request["sign"] not in {-1, 1}:
            raise ValueError("Response checks support order 1/2 and sign -1/+1")
        if not request["points"]:
            raise ValueError("Response checks require explicit nonempty condition points")
        for key in ("step", "tolerance"):
            value = request[key]
            validate_bounds([value, value])
            if value is None or value < 0 or (key == "step" and value == 0):
                raise ValueError("Response step must be positive and tolerance nonnegative")


def _validate_evaluation(evaluation):
    if evaluation["mode"] not in {"holdout", "exploratory"}:
        raise ValueError("Unsupported evaluation mode")


def resolve_config(config):
    """Resolve the sole public problem input; stored documents have their own reader."""
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a JSON/YAML object with data, split and search settings")
    if any(not isinstance(config.get(section, {}), dict) for section in ("data", "search")):
        raise ValueError("data and search must be mappings")
    if {"problem_schema_version", "_prepared_requirements_ref"} & config.keys():
        raise ValueError("Stored problems are read with load_problem; prepare accepts new public input only")
    if {"task", "run", "stage_inputs", "model", "_sampling_provenance"} & config.keys():
        raise ValueError("Problem input has no task/run/stage_inputs/model; use explicit prepare, discover or predict")
    if "source_units" in config.get("data", {}):
        raise ValueError("New input declares CSV coordinates in data.units; source_units belongs to stored problems")
    if "engines" not in config.get("search", {}):
        raise ValueError("Select search.engines explicitly; no method is chosen implicitly")
    allowed = config.get("requirements", {}).get("allowed_variables") if isinstance(config.get("requirements", {}), dict) else None
    if allowed is not None and any(name not in config.get("data", {}).get("feature_columns", []) for name in allowed):
        raise ValueError("allowed_variables uses original public column names only")
    return _resolve_config(materialize_response_sampling(unpack_requirements(config)))


def _resolve_config(config):
    """Validate an internal numerical projection; never a public compatibility entry point."""
    if not isinstance(config, dict):
        raise ValueError("Numerical configuration must be an object")
    _check_unknown(config)
    cfg = deep_merge(deepcopy(DEFAULTS), dict(config))
    observation = cfg.get("observation_model")
    _validate_columns(cfg)
    display = cfg["data"]["display_units"]
    columns = {*cfg["data"]["feature_columns"], cfg["data"]["target_column"]}
    if (not isinstance(display, dict) or set(display) - columns
            or any(not isinstance(label, str) or not label.strip() or "\n" in label
                   for label in display.values())):
        raise ValueError("data.display_units maps declared columns to nonempty single-line source labels; no conversion")
    if observation is not None:
        if not isinstance(observation, dict) or set(observation) - {"target_meaning", "errors", "assumptions"}:
            raise ValueError("observation_model declares target_meaning, optional errors and assumptions")
        if observation.get("target_meaning") not in {"observed_response", "latent_state", "latent_relation_response"}:
            raise ValueError(
                "Declare whether the target is an observed response, latent-state label or latent-relation response"
            )
        errors = observation.get("errors")
        if errors is not None:
            if isinstance(errors, dict) and errors.get("kind") == "gaussian_eiv":
                from .eiv import validate_errors

                validate_errors(errors, cfg["data"]["feature_columns"], cfg["data"]["target_column"])
                errors = None
        if errors is not None:
            if (
                not isinstance(errors, dict)
                or errors.get("kind") != "independent_additive_known_sigma"
                or set(errors) != {"kind", "inputs", "target"}
            ):
                raise ValueError(
                    "Supported declared error metadata is independent_additive_known_sigma; other likelihoods remain explicit evaluator settings"
                )
            if set(errors["inputs"]) - set(cfg["data"]["feature_columns"]):
                raise ValueError("Input-error metadata names original observed columns")
            from .units import convert_width

            for column, declaration in [*errors["inputs"].items(), (cfg["data"]["target_column"], errors["target"])]:
                if set(declaration) != {"value", "unit"} or declaration["value"] <= 0:
                    raise ValueError("Known standard deviations need positive values and explicit units")
                convert_width(declaration["value"], declaration["unit"], cfg["data"]["units"].get(column))
    _validate_split(cfg)
    columns = [*cfg["data"]["feature_columns"], cfg["data"]["target_column"]]
    for key in ("units", "source_units"):
        validate_unit_mapping(cfg["data"][key], columns)
    roles = cfg["data"]["coordinate_roles"]
    if (
        not isinstance(roles, dict)
        or set(roles) - set(columns)
        or any(role not in {None, "value", "difference"} for role in roles.values())
    ):
        raise ValueError("data.coordinate_roles uses declared columns and value/difference (or unknown null)")

    if not isinstance(cfg["data"]["domain"], dict) or not isinstance(cfg["data"]["fixed_constants"], dict):
        raise ValueError("data.domain and data.fixed_constants must be mappings")
    declared_columns = {*cfg["data"]["feature_columns"], cfg["data"]["target_column"]}
    for column, bounds in cfg["data"]["domain"].items():
        if column not in declared_columns:
            raise ValueError(f"Domain refers to an unknown feature/target: {column}")
        validate_bounds(bounds)
    for name, constant in cfg["data"]["fixed_constants"].items():
        if not isinstance(name, str) or not name.isidentifier() or name in declared_columns:
            raise ValueError("Fixed constant names must be identifiers distinct from columns")
        if (
            not isinstance(constant, dict)
            or not {"value", "unit"} <= set(constant)
            or set(constant) - {"value", "unit", "coordinate_role"}
        ):
            raise ValueError("Each fixed constant requires value and unit")
        validate_bounds([constant["value"], constant["value"]])
        if constant["value"] is None or not isinstance(constant["unit"], (str, type(None))):
            raise ValueError("Fixed constants require a finite value and a unit label or null")

    _validate_search(cfg["search"])
    if cfg["constraints"].get("response_enforcement") is not None and cfg["search"]["response_mode"] != "search":
        raise ValueError("response_enforcement requires response_mode=search; filter is post-check only")
    if set(cfg["model_assets"]) - set(cfg["search"]["engines"]):
        raise ValueError("model_assets contains an unselected engine")
    for asset in cfg["model_assets"].values():
        if (
            not isinstance(asset, dict)
            or set(asset) != {"manifest_file"}
            or not isinstance(asset["manifest_file"], str)
        ):
            raise ValueError("Each model_assets entry requires only manifest_file")
    if not isinstance(cfg["_sampling_provenance"], list):
        raise ValueError("Internal sampling provenance must be a list")
    _validate_constraints(cfg["constraints"])
    columns = cfg["data"]["feature_columns"]
    for point in cfg["constraints"]["probes"]:
        if not isinstance(point, dict) or set(point) != set(columns):
            raise ValueError("Constraint probes must contain exactly the original input columns")
        for value in point.values():
            validate_bounds([value, value])
            if value is None:
                raise ValueError("Constraint probe coordinates must be finite")
    for request in cfg["constraints"]["response_checks"]:
        if "feature" in request and request["feature"] not in columns:
            raise ValueError("Response feature must use an original input column")
        if "direction" in request:
            direction = request["direction"]
            if not isinstance(direction, dict) or set(direction) != set(columns):
                raise ValueError("Response direction names every original input column, including zeros")
            for value in direction.values():
                validate_bounds([value, value])
            if not any(direction.values()):
                raise ValueError("Response direction must be nonzero")
            if unit_spec(request["path_unit"]) is None:
                raise ValueError("Response path parameter needs a known unit")
        for point in request["points"]:
            if not isinstance(point, dict) or set(point) != set(columns):
                raise ValueError("Response points must contain exactly the original input columns")
            for column, value in point.items():
                validate_bounds([value, value])
                if value is None:
                    raise ValueError("Response point coordinates must be finite")
                direction = request.get("direction", {})
                delta = request["step"] * (direction[column] if direction else float(column == request["feature"]))
                bounds = cfg["data"]["domain"].get(column, [None, None])
                if (bounds[0] is not None and value - abs(delta) < bounds[0]) or (
                    bounds[1] is not None and value + abs(delta) > bounds[1]
                ):
                    raise ValueError("Response condition or finite step exceeds declared input domain")
    allowed = cfg["constraints"].get("allowed_variables")
    if allowed is not None:
        _string_list(allowed, "constraints.allowed_variables", nonempty=False)
        names = {column: f"x{i}" for i, column in enumerate(cfg["data"]["feature_columns"])}
        ids = set(names.values())
        if any(name not in names and name not in ids for name in allowed):
            raise ValueError("allowed_variables requires original feature columns (or unambiguous internal IDs)")
        if any(name in names and name in ids and names[name] != name for name in allowed):
            raise ValueError("Ambiguous original column/internal ID in allowed_variables")
        cfg["constraints"]["allowed_variables"] = [names.get(name, name) for name in allowed]
    _validate_evaluation(cfg["evaluation"])
    cfg = canonical_problem(cfg)
    for label in cfg["data"]["units"].values():
        require_canonical(label)
    for constant in cfg["data"]["fixed_constants"].values():
        require_canonical(constant["unit"])
    # Omit an inactive optional request from the resolved configuration.
    if not cfg["constraints"].get("unit_search", False):
        cfg["constraints"].pop("unit_search", None)
    return cfg
