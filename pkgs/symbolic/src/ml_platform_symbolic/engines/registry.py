from importlib import import_module

from ..domains import extension_members, register_extension_member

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
    if not callable(getattr(native, "discover", None)) or not callable(getattr(native, "capabilities", None)):
        raise ValueError("Adapter must implement capabilities and discover")
    register_extension_member("engine", name, module,
                              duplicate="New engine needs a unique name and fully qualified installed module")


def engine_modules():
    return {**ENGINES, **{name: module for name, (module, _) in extension_members("engine").items()}}


def get_engine(name):
    engines = engine_modules()
    if name not in engines:
        raise ValueError(f"Unsupported engine {name}; available: {sorted(engines)}")
    return import_module(engines[name], __package__)
