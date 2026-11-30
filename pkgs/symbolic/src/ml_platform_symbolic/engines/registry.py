from importlib import import_module
from inspect import getmodule
from pathlib import Path

from ..domains import extension_members, register_extension_member
from ..operators import ARITY

ENGINES = {
    "mean": ".dictionary",
    "linear": ".dictionary",
    "dictionary": ".dictionary",
    "known_form": ".known_form",
    "template_enumeration": ".template_enumeration",
    "pysr": ".pysr",
    "physo": ".physo",
    "torchsisso": ".torchsisso",
    "proged": ".proged",
    "parfam": ".parfam",
    "pse": ".pse",
    "flash_ansr": ".flash_ansr",
    "pysips": ".pysips",
    "rasr": ".rasr",
    "e2e": ".e2e",
}


def register_engine(name, module):
    """Explicit installed adapter registration; no artifact-driven imports."""
    if (
        not isinstance(name, str)
        or not name
        or name in ENGINES
        or not isinstance(module, str)
        or not module
        or module.startswith(".")
    ):
        raise ValueError("New engine needs a unique name and fully qualified installed module")
    native = import_module(module)
    engine_capabilities(native)
    modules = {native}
    for hook in ("capabilities", "validate_request", "discover", "can_recover", "recover"):
        if callable(function := getattr(native, hook, None)):
            implementation = getmodule(function) or getmodule(type(function))
            if implementation is None or not getattr(implementation, "__file__", None):
                raise ValueError(f"Engine adapter hook {hook} must belong to an identifiable implementation module")
            modules.add(implementation)
    files = set()
    common = Path(__file__).resolve().parents[1]
    for implementation in modules:
        entry = Path(implementation.__file__).resolve()
        helpers = {entry.parent / name for name in getattr(implementation, "__implementation_files__", ())}
        files.update(path.resolve() for path in {entry, *helpers} if not path.resolve().is_relative_to(common))
    register_extension_member("engine", name, module,
                              implementation_files=files,
                              duplicate="New engine needs a unique name and fully qualified installed module")


def engine_capabilities(module):
    """Read the adapter's lightweight declaration before it is used by any caller."""
    if not callable(getattr(module, "discover", None)) or not callable(getattr(module, "capabilities", None)):
        raise ValueError("Adapter must implement capabilities and discover")
    caps = module.capabilities()
    if not isinstance(caps, dict) or type(caps.get("requires_assets")) is not bool:
        raise ValueError("Adapter capabilities must declare boolean requires_assets")
    operators = caps.get("operators")
    if not isinstance(operators, list) or not operators or any(not isinstance(op, str) or op not in ARITY for op in operators):
        raise ValueError("Adapter capabilities must declare a nonempty list of supported common operators")
    for key in ("devices", "search_constraints", "fit_risks", "supported_options"):
        if key in caps and (not isinstance(caps[key], list) or any(not isinstance(v, str) or not v for v in caps[key])):
            raise ValueError(f"Adapter capabilities.{key} must list names")
    for key in ("input_projection", "equation_template"):
        if key in caps and type(caps[key]) is not bool:
            raise ValueError(f"Adapter capabilities.{key} must be boolean")
    if "fixed_constants" in caps and type(caps["fixed_constants"]) is not bool and caps["fixed_constants"] != "template_only":
        raise ValueError("Adapter capabilities.fixed_constants must be boolean or template_only")
    for key in ("constraints", "unit_search", "response_enforcement"):
        if key in caps and not isinstance(caps[key], dict):
            raise ValueError(f"Adapter capabilities.{key} must be an object")
    if "unit_search" in caps:
        support = caps["unit_search"]
        if (type(support.get("templates", False)) is not bool or not isinstance(support.get("defaults", {}), dict)
                or not isinstance(support.get("choices", {}), dict)
                or any(not isinstance(values, list) or not values for values in support.get("choices", {}).values())):
            raise ValueError("Adapter capabilities.unit_search needs a boolean templates flag, option defaults and lists of choices")
    if "response_enforcement" in caps:
        support = caps["response_enforcement"]
        modes = support.get("supported", [])
        if (not isinstance(modes, list) or any(mode not in ("hard", "soft") for mode in modes)
                or ("default" in support and support["default"] not in modes)
                or ("stage" in support and not isinstance(support["stage"], str))):
            raise ValueError("Adapter capabilities.response_enforcement needs supported modes, a compatible default and a named stage")
    return caps


def engine_implementation(name, common):
    module = get_engine(name).__name__
    owner = extension_members("engine").get(name)
    return {"module": module, "common": common, "extension": owner[1] if owner else None}


def engine_modules():
    return {**ENGINES, **{name: module for name, (module, _) in extension_members("engine").items()}}


def get_engine(name):
    engines = engine_modules()
    if name not in engines:
        raise ValueError(f"Unsupported engine {name}; available: {sorted(engines)}")
    return import_module(engines[name], __package__)
