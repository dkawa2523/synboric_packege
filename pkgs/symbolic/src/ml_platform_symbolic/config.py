import math
from copy import deepcopy
from pathlib import Path

from ml_platform_core.config import deep_merge

from .coordinates import canonical_problem, validate_quantity_kinds
from .domains import validate_bounds
from .expression_graph import MAX_STORED_NODES
from .expressions import ARITY
from .problem import unpack_requirements
from .response_sampling import materialize_response_sampling
from .units import require_canonical, unit_policy, unit_spec, validate_unit_mapping

DEFAULTS = {
    "_sampling_provenance": [],
    "domain": None,
    "input_map": None,
    "observation_model": None,
    "fit_risk": "rows",
    "data": {
        "local_path": None,
        "source_metadata": None,
        "target_column": None,
        "feature_columns": [],
        "id_columns": ["sample_id"],
        "units": {},
        "unit_definitions": [],
        "coordinate_roles": {},
        "quantity_kinds": {},
        "observation_identity": None,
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
        "final_labels": "present",
    },
    "search": {
        "engines": [],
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
        "search_target_domain": False,
        "allowed_variables": None,
        "probes": [],
        "response_bounds": [None, None],
        "response_checks": [],
        "response_enforcement": None,
    },
    "evaluation": {"mode": "holdout"},
    "model_assets": {},
}


def _project_decimals(value, cast):
    from decimal import Decimal

    if isinstance(value, Decimal):
        return cast(value)
    if isinstance(value, dict):
        return {key: _project_decimals(item, cast) for key, item in value.items()}
    if isinstance(value, list):
        return [_project_decimals(item, cast) for item in value]
    return value


def load_config(path, *, problem_path=None, literal_fields=(), exact_fields=(), section=()):
    """Read strict JSON or YAML, optionally retaining a Problem's authored numbers."""
    from decimal import Decimal, InvalidOperation

    from .data import read_json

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

        if problem_path is not None:
            def declare_decimal(loader, node):
                text = loader.construct_scalar(node).replace("_", "")
                try:
                    return Decimal(text)
                except InvalidOperation:
                    return loader.construct_yaml_float(node)

            UniqueLoader.add_constructor("tag:yaml.org,2002:float", declare_decimal)
        try:
            parsed = yaml.load(path.read_text(encoding="utf-8-sig"), Loader=UniqueLoader)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML configuration: {exc}") from exc
    else:
        parsed = read_json(path, parse_float=Decimal if problem_path is not None else float)
    if problem_path is None:
        return parsed

    def selected(document):
        for name in section:
            document = document.get(name) if isinstance(document, dict) else None
        return document

    settings = selected(parsed)
    owner = settings
    for key in problem_path:
        owner = owner.get(key) if isinstance(owner, dict) else None
    declared = {}
    if isinstance(owner, dict):
        declared = {key: owner[key] for key in ("domain", "input_map", "requirements") if owner.get(key) is not None}
        data = owner.get("data")
        if isinstance(data, dict):
            declared["data"] = {key: data[key] for key in ("domain", "unit_definitions") if data.get(key)}
    if literal_fields and isinstance(settings, dict):
        declared.update({key: settings[key] for key in literal_fields if key in settings})
    value = _project_decimals(parsed, float)
    if exact_fields and isinstance(settings, dict):
        from .formula import _decimal_data

        projected = selected(value)
        projected.update({key: _decimal_data(settings[key], exact=True) for key in exact_fields if key in settings})
    return value, _project_decimals(declared, str)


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


def _resolve_split(split, declared, mode):
    method = split["method"]
    if method not in {"fixed", "group"}:
        raise ValueError("split.method must be fixed or group")
    if method == "fixed" and not split["file"]:
        raise ValueError("Fixed split requires split.file")
    if method == "group":
        if not split["group_column"]:
            raise ValueError("Group split requires split.group_column")
        if split["file"] is not None:
            raise ValueError("split.file requires a fixed split")
        del split["file"]
    if split["final_labels"] not in ("present", "deferred"):
        raise ValueError("split.final_labels must be present or deferred")
    if split["final_labels"] == "deferred" and method != "fixed":
        raise ValueError("Deferred Final labels require a fixed split")
    for key in ("valid_size", "selection_size"):
        if method == "fixed" or (key == "valid_size" and mode != "holdout"):
            if key in declared:
                raise ValueError(f"split.{key} requires its partition to be generated by a group split")
            del split[key]
            continue
        value = split[key]
        if type(value) not in {int, float} or not math.isfinite(value) or not 0 < value < 1:
            raise ValueError(f"split.{key} must be in (0,1)")
    if type(split["seed"]) is not int or split["seed"] < 0:
        raise ValueError("split.seed must be a nonnegative integer")


def _validate_search(search):
    if search["response_mode"] not in {"search", "filter"}:
        raise ValueError("search.response_mode must be search or explicit filter-only control")

    from .engines.registry import engine_modules

    _string_list(search["engines"], "search.engines", nonempty=False)
    engines = engine_modules()
    unknown = set(search["engines"]) - engines.keys()
    if unknown:
        raise ValueError(f"Unsupported engines {sorted(unknown)}; available: {sorted(engines)}")
    _string_list(search["operators"], "search.operators")
    if (
        not isinstance(search["seeds"], list)
        or not search["seeds"]
        or any(type(seed) is not int or seed < 0 for seed in search["seeds"])
        or len(set(search["seeds"])) != len(search["seeds"])
    ):
        raise ValueError("search.seeds must be a nonempty list of distinct nonnegative integers")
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
    if type(constraints.get("search_target_domain", False)) is not bool:
        raise ValueError("requirements.search_target_domain must be true or false")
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


def resolve_config(config, *, _declared_literals=None):
    """Resolve the sole public problem input; stored documents have their own reader."""
    if isinstance(config, (str, Path)):
        config, _declared_literals = load_config(config, problem_path=())
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a JSON/YAML object with data, split and search settings")
    if any(not isinstance(config.get(section, {}), dict) for section in ("data", "search")):
        raise ValueError("data and search must be mappings")
    if {"problem_schema_version", "_prepared_requirements_ref"} & config.keys():
        raise ValueError("Stored problems are read with load_problem; prepare accepts new public input only")
    if "_sampling_provenance" in config:
        raise ValueError("Sampling provenance is generated during preparation")
    if "engines" not in config.get("search", {}):
        raise ValueError("Select search.engines explicitly; no method is chosen implicitly")
    normalized = unpack_requirements(config)
    declarations = (_declared_literals or {}).get("requirements") or {}
    config = materialize_response_sampling(normalized, source_responses=declarations.get("required_responses"))
    _check_unknown(config)
    cfg = deep_merge(deepcopy(DEFAULTS), dict(config))
    _validate_evaluation(cfg["evaluation"])
    _resolve_split(cfg["split"], config.get("split", {}), cfg["evaluation"]["mode"])
    if _declared_literals:
        cfg["_declared_literals"] = _declared_literals
    declarations = cfg["data"].pop("unit_definitions")
    literal_units = (_declared_literals or {}).get("data", {}).get("unit_definitions")
    if isinstance(declarations, list) and isinstance(literal_units, list):
        declarations = [{**unit, **{key: source[key] for key in ("multiplier", "offset") if key in source}}
                        if isinstance(unit, dict) else unit
                        for unit, source in zip(declarations, literal_units, strict=True)]
    if not isinstance(declarations, list) or declarations:
        from .units import resolve_unit_definitions

        definitions = resolve_unit_definitions(declarations)
        cfg["data"]["unit_definitions"] = definitions
        with unit_policy({"unit_coordinates": {"unit_definitions": definitions}}):
            return _resolve_config(cfg)
    return _resolve_config(cfg)


def _resolve_config(cfg):
    from .data import independent_group_column, observation_identity, replicate_site_column, validate_observation_labels

    observation = cfg.get("observation_model")
    _validate_columns(cfg)
    metadata = cfg["data"]["source_metadata"]
    if metadata is not None and (not isinstance(metadata, str) or not metadata.strip()):
        raise ValueError("data.source_metadata must name a JSON file")
    if observation is not None:
        if not isinstance(observation, dict) or set(observation) - {
            "target_meaning", "errors", "assumptions", "replicate_site_column", "site_scope",
        }:
            raise ValueError("observation_model declares target_meaning and optional errors, assumptions, replicate site and site scope")
        if observation.get("target_meaning") not in {"observed_response", "latent_state", "latent_relation_response"}:
            raise ValueError(
                "Declare whether the target is an observed response, latent-state label or latent-relation response"
            )
        site = observation.get("replicate_site_column")
        if "replicate_site_column" in observation:
            if site is None:
                raise ValueError("replicate_site_column must name a nonempty observation metadata column")
            validate_observation_labels(cfg["data"]["target_column"], site)
        errors = observation.get("errors")
        if errors is not None:
            if isinstance(errors, dict) and errors.get("kind") == "gaussian_eiv":
                from .eiv import validate_errors

                validate_errors(errors, cfg["data"]["feature_columns"], cfg["data"]["target_column"])
                eiv_site = errors["covariance"].get("replicate_site_column")
                if site is not None and eiv_site is not None:
                    if site != eiv_site:
                        raise ValueError("Observation and Gaussian EIV covariance declare different replicate site columns")
                    observation.pop("replicate_site_column")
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
        if replicate_site_column(cfg):
            scope = observation.setdefault("site_scope", "new_sites")
            if scope not in ("new_sites", "existing_sites"):
                raise ValueError("observation_model.site_scope must be new_sites or existing_sites")
            if scope == "existing_sites" and cfg["split"]["method"] != "fixed":
                raise ValueError("Existing-site evaluation requires a fixed split")
        elif "site_scope" in observation:
            raise ValueError("observation_model.site_scope requires a replicate_site_column")
    observation_identity(cfg["data"]["observation_identity"], cfg["data"]["target_column"],
                         independent_group_column(cfg), replicate_site_column(cfg))
    if cfg["fit_risk"] not in ("rows", "equal_groups"):
        raise ValueError("fit_risk must be rows or equal_groups")
    if cfg["fit_risk"] == "equal_groups" and not cfg["split"]["group_column"]:
        raise ValueError("fit_risk=equal_groups needs the declared split.group_column")
    columns = [*cfg["data"]["feature_columns"], cfg["data"]["target_column"]]
    validate_unit_mapping(cfg["data"]["units"], columns)
    validate_quantity_kinds(cfg["data"]["quantity_kinds"], columns, "data.quantity_kinds")
    if not cfg["data"]["quantity_kinds"]:
        cfg["data"].pop("quantity_kinds")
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
    if cfg["constraints"]["search_target_domain"]:
        target_bounds = cfg["data"]["domain"].get(cfg["data"]["target_column"])
        if not target_bounds or all(bound is None for bound in target_bounds):
            raise ValueError("search_target_domain requires at least one bound in data.domain for the target")
        if cfg["search"]["response_mode"] != "search":
            raise ValueError("search_target_domain requires a search-stage objective (response_mode=search)")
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
            for value in point.values():
                validate_bounds([value, value])
                if value is None:
                    raise ValueError("Response point coordinates must be finite")
    allowed = cfg["constraints"].get("allowed_variables")
    if allowed is not None:
        _string_list(allowed, "requirements.allowed_variables", nonempty=False)
        names = {column: f"x{i}" for i, column in enumerate(cfg["data"]["feature_columns"])}
        if set(allowed) - names.keys():
            raise ValueError("allowed_variables uses original public column names only")
        cfg["constraints"]["allowed_variables"] = [names[name] for name in allowed]
    cfg = canonical_problem(cfg)
    for label in cfg["data"]["units"].values():
        require_canonical(label)
    for constant in cfg["data"]["fixed_constants"].values():
        require_canonical(constant["unit"])
    # Omit an inactive optional request from the resolved configuration.
    if not cfg["constraints"].get("unit_search", False):
        cfg["constraints"].pop("unit_search", None)
    return cfg
