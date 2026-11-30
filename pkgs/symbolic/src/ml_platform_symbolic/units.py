"""Bounded unit grammar and explicit numerical coordinate conversions.

Dimensions alone never authorize relabeling numbers. Unknown labels remain
unknown. Search priors and learned standardization do not belong here.
"""

import ast
import math
import re
import unicodedata
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from decimal import Decimal
from fractions import Fraction

import numpy as np
from sympy import Expr, Rational, pi

DIMENSION_NAMES = ("length", "mass", "time", "temperature", "amount", "current", "luminous_intensity")
SI_BASE_UNITS = ("m", "kg", "s", "K", "mol", "A", "cd")
ZERO = ()
UNIT_RESOLVER = "astropy/7.2.3+unit-relations/v2"
_POLICY = ContextVar("unit_policy", default=None)
_PUBLIC_UNIT = object()
EVIDENCE_COORDINATE_POLICY = "model_output_coordinates_and_quantity_roles/v4"
_DECIMAL_TOKEN = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


class UnresolvedUnitConversion(ValueError):
    """A valid numerical conversion has an unresolved scale in a real-valued claim."""


def _exact_root(value, degree):
    if degree == 1 or value == 1:
        return value
    if degree == 2:
        root = math.isqrt(value)
        return root if root * root == value else None
    low, high = 1, 1 << ((value.bit_length() + degree - 1) // degree)
    while high - low > 1:
        middle = (low + high) // 2
        if middle ** degree <= value:
            low = middle
        else:
            high = middle
    return low if low ** degree == value else None


def _scale_power(scale, exponent):
    if isinstance(scale, Expr):
        return _coefficient(scale ** Rational(exponent.numerator, exponent.denominator))
    if exponent.denominator == 1:
        return scale ** exponent.numerator
    numerator = _exact_root(scale.numerator, exponent.denominator) if scale > 0 else None
    denominator = _exact_root(scale.denominator, exponent.denominator)
    if numerator and denominator:
        return Fraction(numerator, denominator) ** exponent.numerator
    return _coefficient(Rational(scale.numerator, scale.denominator) ** Rational(exponent.numerator, exponent.denominator))


def _coefficient(value):
    if isinstance(value, Rational):
        return Fraction(int(value.p), int(value.q))
    if isinstance(value, Expr):
        if value.is_real is not True or value.is_finite is not True:
            raise ValueError("Unit coordinate coefficients must be finite and real")
        return value
    return Fraction(str(value))


def _decimal_fraction(token):
    text = str(token).strip()
    if len(text) > 512 or _DECIMAL_TOKEN.fullmatch(text) is None:
        raise ValueError("Invalid decimal coordinate value")
    value = Decimal(text)
    if not value:
        return Fraction(0)
    if abs(value.adjusted()) > 1024:
        raise ValueError("Decimal coordinate exponent exceeds the supported range")
    return Fraction(value)


def _combine_references(left, right=(), power=1):
    references = dict(left)
    for key, exponent in right:
        references[key] = references.get(key, Fraction(0)) + power * exponent
    return tuple(sorted((key, exponent) for key, exponent in references.items() if exponent))


@dataclass(frozen=True)
class Unit:
    dimensions: tuple
    scale_exact: float | Fraction | Expr = 1.0
    offset_exact: float | Fraction | Expr = 0.0  # canonical = value * scale + offset
    angle: Fraction = Fraction(0)
    cycle: Fraction = Fraction(0)
    role: str | None = None
    kind_known: bool = True  # Numerical coordinates can be known without a quantity interpretation.
    scale_references: tuple = ()  # Approximate factors by frozen reference and power.
    definition_id: str | None = field(default=None, compare=False)
    source: str | None = field(default=None, compare=False)
    reference: str | None = field(default=None, compare=False)
    scale: float = field(init=False, compare=False, repr=False)
    offset: float = field(init=False, compare=False, repr=False)

    def __post_init__(self):
        dims = self.dimensions
        if isinstance(dims, Mapping):
            items = dims.items()
        elif len(dims) in {4, 7} and all(not isinstance(d, tuple) for d in dims):
            items = zip(DIMENSION_NAMES, dims, strict=False)
        else:
            items = dims
        powers = {}
        for name, power in items:
            if not isinstance(name, str) or not name:
                raise ValueError("Dimension names must be nonempty strings")
            powers[name] = powers.get(name, Fraction(0)) + Fraction(power)
        object.__setattr__(self, "dimensions", tuple(sorted((k, v) for k, v in powers.items() if v)))
        if self.role not in {None, "value", "difference"}:
            raise ValueError("Invalid unit dimensions/coordinate role")
        if not isinstance(self.scale_references, tuple) or any(
            not isinstance(key, str) or not key or not isinstance(power, Fraction)
            for key, power in self.scale_references
        ):
            raise ValueError("Invalid scale references")
        for name in ("scale", "offset"):
            exact_name = name + "_exact"
            value = _coefficient(getattr(self, exact_name))
            numeric = float(value)
            if not math.isfinite(numeric) or (name == "scale" and numeric == 0) or (value and numeric == 0):
                raise ValueError("Unit coordinate scale must be finite/nonzero and offset finite")
            object.__setattr__(self, exact_name, value)
            object.__setattr__(self, name, numeric)

    @property
    def scale_is_exact(self):
        return not self.scale_references

    def power(self, exponent):
        if self.offset:
            raise ValueError("Affine units cannot occur in products or powers; convert to K first")
        return Unit(
            {name: power * exponent for name, power in self.dimensions},
            _scale_power(self.scale_exact, exponent),
            angle=self.angle * exponent,
            cycle=self.cycle * exponent,
            role=self.role if exponent == 1 else None,
            kind_known=self.kind_known,
            scale_references=_combine_references((), self.scale_references, exponent),
        )

    def product(self, other, sign=1):
        if self.offset or other.offset:
            raise ValueError("Affine units cannot occur in products; convert to K first")
        powers = dict(self.dimensions)
        for name, power in other.dimensions:
            powers[name] = powers.get(name, Fraction(0)) + sign * power
        return Unit(
            powers,
            self.scale_exact * other.scale_exact ** sign,
            angle=self.angle + sign * other.angle,
            cycle=self.cycle + sign * other.cycle,
            role=self.role if other == ONE else other.role if sign == 1 and self == ONE else None,
            kind_known=self.kind_known and other.kind_known,
            scale_references=_combine_references(self.scale_references, other.scale_references, sign),
        )


ATOMS = {
    "m": Unit((1, 0, 0, 0)),
    "cm": Unit((1, 0, 0, 0), 0.01),
    "mm": Unit((1, 0, 0, 0), 0.001),
    "kg": Unit((0, 1, 0, 0)),
    "g": Unit((0, 1, 0, 0), 0.001),
    "mg": Unit((0, 1, 0, 0), 1e-6),
    "s": Unit((0, 0, 1, 0)),
    "ms": Unit((0, 0, 1, 0), 0.001),
    "min": Unit((0, 0, 1, 0), 60.0),
    "h": Unit((0, 0, 1, 0), 3600.0),
    "day": Unit((0, 0, 1, 0), 86400.0),
    "K": Unit((0, 0, 0, 1)),
    "degC": Unit((0, 0, 0, 1), offset_exact=273.15),
    "delta_K": Unit((0, 0, 0, 1), role="difference"),
    "delta_degC": Unit((0, 0, 0, 1), role="difference"),
    "Pa": Unit((-1, 1, -2, 0)),
    "kPa": Unit((-1, 1, -2, 0), 1e3),
    "MPa": Unit((-1, 1, -2, 0), 1e6),
    "N": Unit((1, 1, -2, 0)),
    "kN": Unit((1, 1, -2, 0), 1e3),
    "bar": Unit((-1, 1, -2, 0), 1e5),
    "mbar": Unit((-1, 1, -2, 0), 100.0),
    "W": Unit((2, 1, -3, 0)),
    "Wh": Unit((2, 1, -2, 0), 3600.0),
    "MWh": Unit((2, 1, -2, 0), 3.6e9),
    "pct": Unit(ZERO, 0.01),
    "rad": Unit(ZERO, angle=Fraction(1)),
    "deg": Unit(ZERO, pi / 180, angle=Fraction(1)),
    "arcmin": Unit(ZERO, pi / 10800, angle=Fraction(1)),
    "arcsec": Unit(ZERO, pi / 648000, angle=Fraction(1)),
    # Cycles and angular frequency are different quantities. No silent 2*pi conversion.
    "Hz": Unit((0, 0, -1, 0), cycle=Fraction(1)),
}
ONE = Unit(ZERO)
_CELSIUS = ATOMS["degC"]
_FAHRENHEIT = Unit({"temperature": 1}, Fraction(5, 9), Fraction("459.67") * Fraction(5, 9))
_FAHRENHEIT_DIFFERENCE = Unit({"temperature": 1}, Fraction(5, 9), role="difference")
ATOMS.update({"deg_C": _CELSIUS, "degF": _FAHRENHEIT, "deg_F": _FAHRENHEIT,
              "delta_degF": _FAHRENHEIT_DIFFERENCE, "delta_deg_F": _FAHRENHEIT_DIFFERENCE})

# SI brochure, table 8. Aliases and prefixes are resolved on the registered objects.
_STANDARD_SCALES = {"l": Fraction(1, 1000), "eV": Fraction("1.602176634e-19")}
_STANDARD_ATOMS = {
    **ATOMS,
    **{label: Unit({"length": 3}, _STANDARD_SCALES["l"]) for label in ("l", "L", "litre", "liter")},
    "eV": Unit({"length": 2, "mass": 1, "time": -2}, _STANDARD_SCALES["eV"]),
}
_STANDARD_IDS = {"bipm:litre": "L", "bipm:metre": "m", "bipm:second": "s", "bipm:kelvin": "K",
                 "bipm:radian": "rad", "bipm:degree": "deg", "bipm:arcminute": "arcmin", "bipm:arcsecond": "arcsec"}
_UNIT_SYMBOLS = {"Δ°C": "delta_degC", "Δ°F": "delta_degF", "°C": "degC", "°F": "degF",
                 "°": "deg", "′": "arcmin", "″": "arcsec"}
_MAX_UNIT_LENGTH = 128
_UNIT_ID = r"[\w.-]+:[\w.-]+"
_UNIT_SPELLINGS = {**_UNIT_SYMBOLS, "s2": "(s**2)", "m3": "(m**3)", "^": "**", "·": "*"}
_UNIT_TOKEN = re.compile(
    r"""(?P<label>'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")|\bs2\b|\bm3\b|"""
    + "|".join(re.escape(symbol) for symbol in (*_UNIT_SYMBOLS, "^", "·"))
    + rf"|Δ(?=\s*\()|(?P<name>{_UNIT_ID}|[^\W\d]\w*)"
)
_PREFIXES = {
    **{name: Fraction(10) ** power for name, power in zip(
        ("q", "r", "y", "z", "a", "f", "p", "n", "u", "µ", "μ", "m", "c", "d",
         "da", "h", "k", "M", "G", "T", "P", "E", "Z", "Y", "R", "Q"),
        (-30, -27, -24, -21, -18, -15, -12, -9, -6, -6, -6, -3, -2, -1,
         1, 2, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30), strict=True)},
    **{name + "i": Fraction(2) ** (power * 10) for power, name in enumerate("KMGTPEZY", 1)},
}


def _registered_prefix(unit, definition):
    if len(definition.bases) != 1 or tuple(definition.powers) != (1,):
        return None
    source, = definition.bases
    for name in unit.names:
        for suffix in getattr(source, "names", ()):
            if name.endswith(suffix):
                factor = _PREFIXES.get(name[:-len(suffix)])
                if factor is not None and float(factor) == definition.scale:
                    return factor
    return None


def _registered_scale(unit, registry):
    """Compose the registry's definitions without rounding at decomposition edges."""
    resolved = {}

    def walk(current):
        key = id(current)
        if key in resolved:
            if resolved[key] is None:
                raise ValueError("Cyclic unit definition")
            return resolved[key]
        resolved[key] = None
        name = next((label for label in getattr(current, "names", ())
                     if (label in _STANDARD_SCALES or label in ATOMS) and current is getattr(registry, label, None)), None)
        if name in _STANDARD_SCALES:
            answer = _STANDARD_SCALES[name], ()
        elif name in ATOMS:
            atom = ATOMS[name]
            answer = atom.scale_exact, atom.scale_references
        elif isinstance(current, registry.IrreducibleUnit):
            answer = Fraction(1), ()
        else:
            definition = current.represents if isinstance(current, registry.NamedUnit) else current
            known_prefix = _registered_prefix(current, definition) if isinstance(current, registry.PrefixUnit) else None
            scale = known_prefix if known_prefix is not None else Fraction(str(definition.scale))
            references = ()
            if known_prefix is None and scale != 1:
                name = getattr(current, "name", None) or str(current)
                references = ((f"astropy/7.2.3:{name}", Fraction(1)),)
            for base, exponent in zip(definition.bases, definition.powers, strict=True):
                power = _registry_power(exponent)
                base_scale, base_references = walk(base)
                scale *= _scale_power(base_scale, power)
                references = _combine_references(references, base_references, power)
            answer = scale, references
        resolved[key] = answer
        return answer

    return walk(unit)


def _registry_power(raw_power):
    power = Fraction(str(raw_power)).limit_denominator(16)
    if float(power) != float(raw_power):
        raise ValueError("Unit dimension is outside the exact rational grammar")
    return power


def unit_spec(label):
    """Products/division and exact bounded rational powers; no source eval."""
    if isinstance(label, Unit):
        return label
    if not isinstance(label, str) or len(label) > _MAX_UNIT_LENGTH:
        return None
    policy = _POLICY.get()
    frozen = policy[1] if policy is not None else {}
    if label in frozen:
        return frozen[label]
    label = _STANDARD_IDS.get(label, label)
    # Resolve ordinary unit spellings without rewriting a quoted registry ID.
    text = _UNIT_TOKEN.sub(lambda token: _UNIT_SPELLINGS.get(token[0], token[0]), label.strip())

    def exponent(node):
        if isinstance(node, ast.Constant) and type(node.value) in {int, float}:
            return Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return (-1 if isinstance(node.op, ast.USub) else 1) * exponent(node.operand)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            return exponent(node.left) / exponent(node.right)
        raise ValueError("Invalid unit exponent")

    def visit(node):
        if isinstance(node, ast.Attribute):
            # A dot between unit names is multiplication, never attribute access.
            return visit(node.value).product(visit(ast.Name(id=node.attr)))
        if isinstance(node, ast.Name):
            if node.id in frozen:
                if frozen[node.id] is None:
                    raise ValueError("Saved unit is unknown")
                return frozen[node.id]
            if node.id in ATOMS:
                return ATOMS[node.id]
            value = _astropy_atom(node.id)
            if value is not None:
                return value
        if isinstance(node, ast.Constant) and type(node.value) is int and node.value == 1:
            return ONE
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Δ"
                and len(node.args) == 1 and not node.keywords):
            item, = node.args
            spec = unit_spec(item.value) if isinstance(item, ast.Constant) and isinstance(item.value, str) else visit(item)
            if spec is not None:
                return replace(spec, offset_exact=0, role="difference")
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div)):
            return visit(node.left).product(visit(node.right), 1 if isinstance(node.op, ast.Mult) else -1)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            power = exponent(node.right)
            if abs(power) > 8 or power.denominator > 16:
                raise ValueError("Unit power exceeds bounded grammar")
            return visit(node.left).power(power)
        raise ValueError("Unknown unit expression")

    try:
        expression = ast.parse(text, mode="eval")
        if len(list(ast.walk(expression))) > 40:
            return None
        return visit(expression.body)
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError):
        return None


def unit_dimensions(label):
    """Project to the native SI basis; an extra independent dimension is unsupported."""
    spec = unit_spec(label)
    if spec is None or any(name not in DIMENSION_NAMES for name, _ in spec.dimensions):
        return None
    powers = dict(spec.dimensions)
    return tuple(powers.get(name, Fraction(0)) for name in DIMENSION_NAMES)


def _astropy_atom(label):
    """Resolve a single name with the pinned library, with no physical equivalencies."""
    from astropy import units as u
    from astropy.units import FunctionUnitBase

    try:
        native = u.Unit(label, parse_strict="raise")
        if isinstance(native, FunctionUnitBase) or native in (u.mag, u.dB, u.dex):
            return None  # Logarithmic coordinates are not an affine unit conversion.
        if native == u.deg_C:
            return _CELSIUS
        if native == u.imperial.deg_F:
            return _FAHRENHEIT
        decomposed = native.decompose()
        dimensions = {}
        angle = Fraction(0)
        bases = dict(zip(SI_BASE_UNITS, DIMENSION_NAMES, strict=True))
        for base, raw_power in zip(decomposed.bases, decomposed.powers, strict=True):
            if base in (u.mag, u.dB, u.dex):
                return None
            power = _registry_power(raw_power)
            if base == u.rad:
                angle += power
            else:
                name = bases.get(str(base), "astropy:" + str(base))
                dimensions[name] = dimensions.get(name, Fraction(0)) + power
        cycle = sum((Fraction(str(power)) for base, power in zip(native.bases, native.powers, strict=True)
                     if re.fullmatch(r"(?:[qryzafpnumcdhkMGTPEZYRQ]|da)?Hz", str(base))), Fraction(0))
        scale, references = _registered_scale(native, u)
        return Unit(dimensions, scale, angle=angle, cycle=cycle, scale_references=references)
    except (ValueError, TypeError, OverflowError, AttributeError):
        return None


def _unit_record(spec):
    if spec is None:
        return None
    record = {"dimensions": {k: str(v) for k, v in spec.dimensions}, "scale": spec.scale,
              "offset": spec.offset, "angle": str(spec.angle), "cycle": str(spec.cycle),
              "role": spec.role, "kind_known": spec.kind_known}
    for name in ("scale", "offset"):
        exact = getattr(spec, name + "_exact")
        if exact != Fraction(str(record[name])):
            record[name + "_exact"] = str(exact)
    if spec.scale_references:
        record["scale_references"] = {key: str(power) for key, power in spec.scale_references}
    if spec.definition_id is not None:
        record.update(definition_id=spec.definition_id, source=spec.source, reference=spec.reference)
    return record


def _read_coefficient(value):
    if not isinstance(value, str):
        return _coefficient(value)
    if len(value) > 1024:
        raise ValueError("Unit coefficient exceeds bounded grammar")
    if _DECIMAL_TOKEN.fullmatch(value.strip()) is not None:
        return _decimal_fraction(value)
    if re.fullmatch(r"[+-]?[0-9]+/[0-9]+", value):
        return Fraction(value)
    try:
        tree = ast.parse(value, mode="eval")
    except SyntaxError as error:
        raise ValueError("Invalid unit coefficient") from error
    if len(list(ast.walk(tree))) > 120:
        raise ValueError("Unit coefficient exceeds bounded grammar")

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return Fraction(node.value)
        if isinstance(node, ast.Name) and node.id == "pi":
            return pi
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return (-1 if isinstance(node.op, ast.USub) else 1) * visit(node.operand)
        if isinstance(node, ast.BinOp):
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if (isinstance(node.op, ast.Pow) and isinstance(right, Fraction)
                    and abs(right) <= 256 and right.denominator <= 256
                    and (not isinstance(left, Fraction) or max(left.numerator.bit_length(), left.denominator.bit_length()) <= 2048)):
                return _scale_power(left, right)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "sqrt"
                and len(node.args) == 1 and not node.keywords):
            return _scale_power(visit(node.args[0]), Fraction(1, 2))
        raise ValueError("Invalid unit coefficient")

    return _coefficient(visit(tree.body))


def _from_record(record):
    required = {"dimensions", "angle", "cycle", "role", "kind_known", "scale", "offset"}
    extension = {"definition_id", "source", "reference"}
    if (not isinstance(record, dict)
            or not required <= record.keys() <= required | extension | {"scale_exact", "offset_exact", "scale_references"}
            or type(record["kind_known"]) is not bool or not isinstance(record["dimensions"], dict)
            or not isinstance(record.get("scale_references", {}), dict)
            or type(record["scale"]) not in {int, float} or type(record["offset"]) not in {int, float}):
        raise ValueError("Invalid frozen unit definition")
    if extension & record.keys() and (not extension <= record.keys()
            or not isinstance(record["definition_id"], str) or not isinstance(record["source"], str)
            or not isinstance(record["reference"], (str, type(None)))):
        raise ValueError("Project unit definition needs its original id and source")
    scale, offset = (_read_coefficient(record[name + "_exact"]) if name + "_exact" in record else record[name]
                     for name in ("scale", "offset"))
    if float(scale) != record["scale"] or float(offset) != record["offset"]:
        raise ValueError("Saved exact coordinate coefficients differ from their numerical values")
    return Unit({k: Fraction(v) for k, v in record["dimensions"].items()}, scale, offset,
                Fraction(record["angle"]), Fraction(record["cycle"]), record["role"], record["kind_known"],
                tuple(sorted((key, Fraction(power)) for key, power in record.get("scale_references", {}).items())),
                record.get("definition_id"), record.get("source"), record.get("reference"))


def freeze_unit_definitions(labels):
    """Data-only definitions, including explicitly unknown labels, in the active policy."""
    labels = {label for label in labels if isinstance(label, str)}
    active = _POLICY.get()
    if active is not None:
        names = active[1]
        remaining = labels.copy()
        while remaining:
            used = {names[label].definition_id for label in remaining | set().union(*(_unit_names(v) for v in remaining))
                    if names.get(label) is not None and names[label].definition_id is not None}
            referred = {tag for label, unit in names.items() if unit is not None and unit.definition_id in used
                        for tag in (label, unit.reference) if tag is not None}
            remaining = referred - labels
            labels.update(remaining)
    return {label: _unit_record(unit_spec(label)) for label in sorted(labels)}


def _unit_names(expression):
    names = set()
    if len(expression) > _MAX_UNIT_LENGTH:
        return names
    for token in _UNIT_TOKEN.finditer(expression):
        label, name = token["label"], token["name"]
        if label is not None:
            try:
                quoted = ast.literal_eval(label)
            except (ValueError, SyntaxError) as error:
                raise ValueError("Invalid quoted unit label") from error
            names.update(_unit_names(quoted))
        elif name is not None:
            names.update((name, unicodedata.normalize("NFKC", name)))
    return names


def resolve_unit_definitions(declarations, existing=None):
    """Validate project declarations and return their resolved, data-only unit records."""
    if not isinstance(declarations, list):
        raise ValueError("unit_definitions must be a list of definitions")
    records = dict(existing or {})
    pending, owners = {}, {}
    for item in declarations:
        if not isinstance(item, dict) or set(item) - {"id", "symbols", "reference", "multiplier", "offset", "prefixes", "source"}:
            raise ValueError("Invalid unit definition fields")
        identifier, symbols, source = (item.get(key) for key in ("id", "symbols", "source"))
        if (not isinstance(identifier, str) or not re.fullmatch(_UNIT_ID, identifier)
                or not isinstance(symbols, list) or not symbols
                or any(not isinstance(symbol, str) or not symbol.isidentifier() for symbol in symbols)
                or not isinstance(source, str) or not source.strip()):
            raise ValueError("A unit definition needs a namespaced id, unit symbols, and a source")
        prefixes = item.get("prefixes", False)
        if type(prefixes) is not bool:
            raise ValueError("Unit prefixes must be true or false")
        names = {identifier: Fraction(1)}
        for symbol in symbols:
            names[symbol] = Fraction(1)
            if prefixes:
                for prefix, factor in _PREFIXES.items():
                    names[prefix + symbol] = factor
        for label, factor in names.items():
            normalized = unicodedata.normalize("NFKC", label)
            if (normalized in owners and owners[normalized] != (identifier, factor)
                    or label in records or normalized in records or normalized in _STANDARD_IDS
                    or unit_spec(label) is not None):
                raise ValueError(f"Unit label {label!r} conflicts with an existing definition")
            owners[normalized] = identifier, factor
        if identifier in pending:
            raise ValueError(f"Repeated unit id {identifier!r}")
        pending[identifier] = item, names

    visiting, resolved = set(), set()

    def resolve(identifier):
        if identifier in resolved:
            return
        if identifier in visiting:
            raise ValueError(f"Cyclic unit reference at {identifier!r}")
        visiting.add(identifier)
        item, labels = pending[identifier]
        reference = item.get("reference")
        if "reference" not in item:
            if {"offset", "multiplier"} & item.keys():
                raise ValueError("An independent unit cannot set a scale or origin without a reference")
            base = Unit({identifier: 1})
        else:
            if not isinstance(reference, str):
                raise ValueError("Unit reference must be a registered label or expression")
            for label in {reference} | _unit_names(reference):
                owner = owners.get(label)
                if owner is not None:
                    resolve(owner[0])
            with unit_policy({"unit_coordinates": {"unit_definitions": records}}):
                base = unit_spec(reference)
            if base is None:
                raise ValueError(f"Unknown unit reference {reference!r}")
        scale = _read_coefficient(item.get("multiplier", 1))
        offset = _read_coefficient(item.get("offset", 0))
        if scale <= 0 or (offset and (not base.scale_is_exact or base.role == "difference")):
            raise ValueError("Unit multiplier must be positive; origin requires a known point coordinate")
        origin = offset * base.scale_exact + base.offset_exact
        if origin and item.get("prefixes", False):
            raise ValueError("Affine point units cannot be prefixed")
        for label, factor in labels.items():
            spec = Unit(base.dimensions, scale * factor * base.scale_exact, origin,
                        base.angle, base.cycle, base.role, base.kind_known, base.scale_references,
                        identifier, item["source"], reference)
            records[label] = _unit_record(spec)
        visiting.remove(identifier)
        resolved.add(identifier)

    for identifier in pending:
        resolve(identifier)
    return records


def declared_unit_labels(value):
    """Read quantity declarations in config/schema/metadata without interpreting their values."""
    if isinstance(value, dict):
        for key, child in value.items():
            if isinstance(key, str) and isinstance(child, str) and (key == "unit" or key.endswith("_unit")):
                yield child
            elif isinstance(key, str) and isinstance(child, dict) and (key == "units" or key.endswith("_units")):
                yield from (label for label in child.values() if isinstance(label, str))
            yield from declared_unit_labels(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from declared_unit_labels(child)


def dimension_record(spec):
    """Named exact rational dimensions for quantity evidence."""
    return {name: str(power) for name, power in spec.dimensions}


@contextmanager
def unit_policy(schema, *, definitions=None):
    """Use the current resolver and the saved, data-only quantity definitions."""
    coordinates = schema.get("unit_coordinates", {}) or {}
    resolver = coordinates.get("unit_resolver", UNIT_RESOLVER)
    if resolver != UNIT_RESOLVER:
        raise ValueError(f"Unsupported saved unit resolver: {resolver!r}")
    frozen = coordinates.get("unit_definitions", {})
    if not isinstance(frozen, dict):
        raise ValueError("Saved unit definitions must be a mapping")
    active = _POLICY.get()
    if definitions is None and active is not None and (active[0] is frozen or (active[2] and active[0] == frozen)):
        yield
        return
    definitions = frozen if definitions is None else definitions
    aliases = dict(definitions)
    for label, record in definitions.items():
        normalized = unicodedata.normalize("NFKC", label)
        if normalized.isidentifier():
            if normalized in aliases and aliases[normalized] != record:
                raise ValueError("Saved unit aliases have conflicting meanings")
            aliases[normalized] = record
    names = {label: None if record is None else _from_record(record) for label, record in aliases.items()}
    for label, unit in names.items():
        standard = _STANDARD_ATOMS.get(_STANDARD_IDS.get(label, _UNIT_SYMBOLS.get(label, label)))
        if standard is not None and (unit != standard or unit.definition_id is not None):
            raise ValueError(f"Frozen definition for {label!r} conflicts with its standard unit")
    token = _POLICY.set((frozen, names, definitions is not frozen))
    try:
        yield
    finally:
        _POLICY.reset(token)


def same_coordinate(a, b, *, quantity=True):
    return (
        a.dimensions == b.dimensions
        and (not quantity or (a.angle == b.angle and a.cycle == b.cycle))
        and a.scale_exact == b.scale_exact
        and a.offset_exact == b.offset_exact
        and a.scale_references == b.scale_references
    )


def conversion(source, target, *, role="value"):
    """Return scale/offset for target-coordinate values; incompatible/unknown fail closed."""
    return _float_coefficients(*_conversion_coefficients(source, target, role=role))


def _conversion_coefficients(source, target, *, role, declared_quantity=False, require_exact=False):
    a, b = unit_spec(source), unit_spec(target)
    if declared_quantity and any(spec is not None and spec.role is not None and spec.role != role for spec in (a, b)):
        raise ValueError("Quantity meaning is unknown or conflicts with the explicit difference-unit role")
    if a is None or b is None:
        if source == target:
            return Fraction(1), Fraction(0)  # Explicitly identical unknown coordinates, not dimension assurance.
        raise ValueError(f"Cannot convert unknown units {source!r} -> {target!r}")
    return _coordinate_coefficients(a, b, role="value" if declared_quantity and role is None else role,
                                    require_exact=require_exact)


def coordinate_conversion(a, b, *, role="value"):
    return _float_coefficients(*_coordinate_coefficients(a, b, role=role))


def _coordinate_coefficients(a, b, *, role, require_exact=False):
    if role not in {"value", "difference"}:
        raise ValueError("Coordinate role must be value or difference; unknown meanings require declaration")
    if not a.kind_known or not b.kind_known:
        raise ValueError("Numerical unit coordinates are known but physical quantity meaning is undetermined")
    if a.dimensions != b.dimensions or a.angle != b.angle or a.cycle != b.cycle:
        raise ValueError("Incompatible unit/quantity coordinates")
    origin = a.offset_exact - b.offset_exact if role == "value" else Fraction(0)
    if require_exact and (a.scale_references != b.scale_references or (origin and b.scale_references)):
        raise UnresolvedUnitConversion("The conversion depends on an approximate reference scale")
    return _coefficient(a.scale_exact / b.scale_exact), _coefficient(origin / b.scale_exact)


def quantity_role(definition):
    role = definition.get("coordinate_role")
    if role is not None and role not in {"value", "difference"}:
        raise ValueError("coordinate_role must be value/difference or unknown")
    spec = unit_spec(definition.get("unit"))
    if spec is not None and spec.role is not None:
        if role is not None and role != spec.role:
            raise ValueError("Declared coordinate role conflicts with the explicit difference-unit definition")
        return spec.role
    return role


def operation_role(op, units, roles):
    """Propagate only established point/difference arithmetic.

    The caller has already visited the children. Scalar proofs use those same
    unit results, never another expression traversal or fitted coefficient value.
    """
    def scalar(index):
        unit = units[index]
        return (unit is not None and unit.kind_known and not unit.dimensions
                and not unit.angle and not unit.cycle and unit.scale == 1
                and unit.offset == 0 and roles[index] is None)

    if op == "sub":
        return {("value", "value"): "difference", ("value", "difference"): "value",
                ("difference", "difference"): "difference"}.get(tuple(roles))
    if op == "add":
        return {("value", "difference"): "value", ("difference", "value"): "value",
                ("difference", "difference"): "difference"}.get(tuple(roles))
    if op in {"neg", "abs"} and roles[0] == "difference":
        return "difference"
    if op in {"mul", "div"}:
        if roles[0] == "difference" and scalar(1):
            return "difference"
        if op == "mul" and roles[1] == "difference" and scalar(0):
            return "difference"
    return None


def quantity_conversion(source, target, role):
    """Float64 metadata for a declared unit transform."""
    return _float_coefficients(*quantity_coefficients(source, target, role))


def _float_coefficients(scale, offset):
    try:
        numerical_scale, numerical_offset = float(scale), float(offset)
    except OverflowError as error:
        raise ValueError("Coordinate conversion coefficients are nonfinite") from error
    if not math.isfinite(numerical_scale) or not math.isfinite(numerical_offset):
        raise ValueError("Coordinate conversion coefficients are nonfinite")
    if numerical_scale == 0 or (offset and numerical_offset == 0):
        raise ValueError("Coordinate conversion underflow: nonzero coefficient became zero")
    return numerical_scale, numerical_offset


def quantity_coefficients(source, target, role, *, require_exact=False):
    """Resolved physical map; proofs can require its approximate factors to cancel."""
    if role not in {None, "value", "difference"}:
        raise ValueError("Unknown coordinate_role")
    scale, offset = _conversion_coefficients(source, target, role=role, declared_quantity=True,
                                             require_exact=require_exact)
    if role is None and offset:
        raise ValueError("Affine-origin conversion needs explicit coordinate_role: value or difference")
    return scale, offset


def freeze_quantity_map(source, target, role):
    """Bind one physical conversion and the basis for its coefficients."""
    try:
        scale, offset = quantity_coefficients(source, target, role, require_exact=True)
    except UnresolvedUnitConversion:
        scale, offset = quantity_coefficients(source, target, role)
        references = sorted({name for label in (source, target)
                             for name, _ in unit_spec(label).scale_references})
        return {"scale": str(scale), "offset": str(offset), "basis": "nominal", "references": references}
    return {"scale": str(scale), "offset": str(offset), "basis": "exact"}


def read_quantity_map(record, *, require_exact=False):
    """Read the safe data-only coefficients without treating nominal values as proofs."""
    if not isinstance(record, dict) or record.get("basis") not in {"exact", "nominal"}:
        raise ValueError("A frozen quantity conversion needs its coefficient basis")
    nominal = record["basis"] == "nominal"
    fields = {"scale", "offset", "basis"}
    references = record.get("references")
    if (set(record) != (fields | {"references"} if nominal else fields)
            or nominal and (not isinstance(references, list) or not references
                            or any(not isinstance(ref, str) or not ref for ref in references))):
        raise ValueError("A frozen quantity conversion needs its coefficients and nominal reference names")
    if require_exact and nominal:
        raise UnresolvedUnitConversion("The conversion depends on an approximate reference scale")
    scale, offset = (_read_coefficient(record[name]) for name in ("scale", "offset"))
    if not scale:
        raise ValueError("A frozen quantity conversion needs a nonzero scale")
    return scale, offset


def physical_value_keys(values, unit, role):
    """Canonical physical values, relative to any unresolved shared scale factors."""
    spec = unit_spec(unit)
    if spec is None or not spec.kind_known:
        return None
    origin = spec.offset_exact if role == "value" else Fraction(0)
    if spec.offset_exact and role is None or origin and spec.scale_references:
        return None
    scale = spec.scale_exact
    projection = None
    if isinstance(scale, Expr) or isinstance(origin, Expr):
        from sympy import Add

        def terms(coefficient):
            if isinstance(coefficient, Fraction):
                return {"": coefficient}
            result = {}
            for term in Add.make_args(coefficient.expand()):
                factor, basis = term.as_coeff_Mul()
                name = "" if basis == 1 else str(basis)
                result[name] = result.get(name, Fraction(0)) + _coefficient(factor)
            return result

        slopes, offsets = terms(scale), terms(origin)
        projection = [(name, slopes.get(name, Fraction(0)), offsets.get(name, Fraction(0)))
                      for name in sorted(slopes.keys() | offsets.keys())]
    result = []
    for value in values:
        try:
            number = _decimal_fraction(value)
        except (ArithmeticError, TypeError, ValueError):
            result.append(None)
            continue
        if projection is None:
            result.append(str(number * scale + origin))
            continue
        # Expanded symbolic terms share a basis throughout the column.
        # Apply only exact rational arithmetic to each reading.
        components = []
        for basis, slope, offset in projection:
            coefficient = number * slope + offset
            if coefficient:
                components.append((basis, str(coefficient)))
        if not components:
            result.append("0")
        elif len(components) == 1 and not components[0][0]:
            result.append(components[0][1])
        else:
            result.append(repr(tuple(components)))
    return result


def convert_quantity(values, source, target, role=None, *, allow_invalid=False):
    """Convert published values using one rounding after the complete unit map."""
    return apply_quantity_map(values, *quantity_coefficients(source, target, role), allow_invalid=allow_invalid)


def apply_quantity_map(values, scale, offset, *, allow_invalid=False):
    """Round after the complete, resolved physical conversion."""
    values = np.asarray(values)
    if scale == 1 and not offset and values.dtype.kind in {"f", "i", "u", "b"}:
        return float(values) if values.ndim == 0 else np.asarray(values, dtype=float)
    if isinstance(scale, Expr) or isinstance(offset, Expr):
        return _apply_symbolic_map(values, scale, offset, allow_invalid)
    denominator = math.lcm(scale.denominator, offset.denominator)
    slope = scale.numerator * (denominator // scale.denominator)
    origin = offset.numerator * (denominator // offset.denominator)
    converted = np.empty(values.shape, dtype=float)
    for index, source in enumerate(_map_operands(values, allow_invalid)):
        if isinstance(source, float) and (not math.isfinite(source) or not origin):
            converted.flat[index] = -source if scale < 0 else source
            continue
        try:
            source = Fraction(0) if isinstance(source, float) else source
            physical_numerator = source.numerator * slope + source.denominator * origin
            rounded = physical_numerator / (source.denominator * denominator)
            if rounded == 0.0 and physical_numerator:
                raise ValueError("Coordinate conversion underflow: nonzero quantity became zero")
        except (ArithmeticError, ValueError) as error:
            if not allow_invalid:
                raise ValueError("Coordinate conversion is nonfinite" if isinstance(error, OverflowError) else str(error)) from error
            rounded = np.nan
        converted.flat[index] = rounded
    return float(converted) if converted.ndim == 0 else converted


def _map_operands(values, allow_invalid):
    """Treat text as a real decimal operand. Float inputs already have a numerical value."""
    for value in values.flat:
        try:
            if isinstance(value, (str, Decimal)) and (not isinstance(value, Decimal) or value.is_finite()):
                operand = _decimal_fraction(value)
                yield operand if operand else (-0.0 if str(value).lstrip().startswith("-") else 0.0)
            elif isinstance(value, Fraction):
                yield value if value else 0.0
            elif isinstance(value, (int, np.integer)):
                yield Fraction(int(value)) if value else 0.0
            else:
                numeric = float(value)
                yield Fraction(str(numeric)) if math.isfinite(numeric) and numeric else numeric
        except (ArithmeticError, ValueError, TypeError) as error:
            if not allow_invalid:
                raise ValueError("Expected numeric coordinate values") from error
            yield np.nan


def _affine_readings(values, coefficients, offset):
    columns = [(_map_operands(values[:, i], True), slope)
               for i, slope in enumerate(coefficients) if slope != 0]
    if not columns:
        yield from (offset for _ in range(len(values)))
        return
    for row in zip(*(column for column, _ in columns), strict=True):
        if any(isinstance(value, float) and not math.isfinite(value) for value in row):
            yield None
            continue
        yield _coefficient(offset + sum(
            (Fraction(value) * slope for value, (_, slope) in zip(row, columns, strict=True)), Fraction()
        ))


def project_affine_readings(values, coefficients, offset):
    """Project one composed affine coordinate, rounding the final real value."""
    active = [i for i, slope in enumerate(coefficients) if slope != 0]
    if len(active) == 1:
        i = active[0]
        return apply_quantity_map(values[:, i], coefficients[i], offset, allow_invalid=True)
    result = np.full(len(values), np.nan)
    for i, exact in enumerate(_affine_readings(values, coefficients, offset)):
        if exact is None:
            continue
        if isinstance(exact, Expr):
            result[i] = apply_quantity_map([1], exact, Fraction(), allow_invalid=True)[0]
            continue
        try:
            value = float(exact)
        except OverflowError:
            continue
        if value != 0 or not exact:
            result[i] = value
    return result


def affine_reading_signs(values, coefficients, offset, *, exact=True):
    """Decide signs on decimal readings; resolve ambiguous arithmetic before admitting a row."""
    signs = np.full(len(values), np.nan)
    active = [i for i, coefficient in enumerate(coefficients) if coefficient]
    try:
        slopes, bias = np.asarray([coefficients[i] for i in active], dtype=float), float(offset)
        matrix = np.asarray(values[:, active], dtype=float)
    except (OverflowError, TypeError, ValueError):
        pass  # Exact evaluation still accepts unrepresentable intermediate quantities.
    else:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            terms = matrix * slopes
            estimate = terms.sum(axis=1) + bias
            steps = 4 * (len(slopes) + 1)
            tiny = np.finfo(float).tiny
            bound = steps * (np.finfo(float).eps * (np.abs(terms).sum(axis=1) + abs(bias))
                             + np.nextafter(0.0, 1.0))
            underflow = (np.abs(matrix) < tiny).any(axis=1) | (np.abs(slopes) < tiny).any()
            certain = np.isfinite(estimate) & (np.abs(estimate) > bound) & ~underflow
            signs[certain] = np.sign(estimate[certain])
    if exact:
        unresolved = np.flatnonzero(~np.isfinite(signs))
        for i, value in zip(unresolved, _affine_readings(values[unresolved], coefficients, offset), strict=True):
            if value is None:
                continue
            if isinstance(value, Fraction):
                signs[i] = (value > 0) - (value < 0)
            elif value.is_positive is True:
                signs[i] = 1
            elif value.is_negative is True:
                signs[i] = -1
            elif value.is_zero is True:
                signs[i] = 0
    return signs


def _interval_bounds(value, context):
    if isinstance(value, (Fraction, Rational)):
        return context.mpf(int(value.numerator)) / int(value.denominator)
    if value == pi:
        return context.pi
    if value.is_Add:
        return context.fsum(_interval_bounds(term, context) for term in value.args)
    if value.is_Mul:
        result = context.mpf(1)
        for factor in value.args:
            result *= _interval_bounds(factor, context)
        return result
    if value.is_Pow:
        return context.power(*(_interval_bounds(part, context) for part in value.args))
    raise ValueError("Unsupported exact unit coefficient")


def _apply_symbolic_map(values, scale, offset, allow_invalid):
    from mpmath.ctx_iv import MPIntervalContext
    from mpmath.libmp import to_rational

    ctx = MPIntervalContext()
    bounds = {}

    def coefficients(precision):
        if precision not in bounds:
            ctx.prec = precision
            bounds[precision] = [tuple(Fraction(*to_rational(endpoint)) for endpoint in _interval_bounds(term, ctx)._mpi_)
                                 for term in (scale, offset)]
        return bounds[precision]

    converted = np.empty(values.shape, dtype=float)
    for index, source in enumerate(_map_operands(values, allow_invalid)):
        if isinstance(source, float) and (not math.isfinite(source) or not offset):
            converted.flat[index] = -source if scale < 0 else source
            continue
        rounded = None
        try:
            source = Fraction(0) if isinstance(source, float) else source
            for precision in (150, 300, 600, 1200):
                (s_lo, s_hi), (o_lo, o_hi) = coefficients(precision)
                if source < 0:
                    s_lo, s_hi = s_hi, s_lo
                lo, hi = s_lo * source + o_lo, s_hi * source + o_hi
                if lo == hi or lo * hi > 0:
                    lower, upper = float(lo), float(hi)
                    if lower == upper:
                        if lower == 0 and lo != 0:
                            raise ArithmeticError("Coordinate conversion underflow: nonzero quantity became zero")
                        rounded = lower
                        break
                if precision == 150:
                    exact = _coefficient(source * scale + offset)
                    if isinstance(exact, Fraction):
                        rounded = float(exact)
                        if rounded == 0 and exact:
                            raise ArithmeticError("Coordinate conversion underflow: nonzero quantity became zero")
                        break
            if rounded is None:
                raise ArithmeticError("Coordinate conversion could not determine a unique Float64 result")
        except (ArithmeticError, ValueError) as error:
            if not allow_invalid:
                raise ValueError(str(error)) from error
            rounded = np.nan
        converted.flat[index] = rounded
    return float(converted) if converted.ndim == 0 else converted


def apply_coordinate(values, scale, offset=0.0, *, inverse=False, allow_invalid=False):
    """Apply float64 coordinates, rejecting loss to zero but allowing cancellation.

    Representable subnormals and pre-existing invalid evidence retain their masks.
    Inversion subtracts the origin before division to preserve affine zeroes.
    """
    values = np.asarray(values, dtype=float)
    scale, offset = np.asarray(scale, dtype=float), np.asarray(offset, dtype=float)
    if np.any(~np.isfinite(scale) | (scale == 0)) or np.any(~np.isfinite(offset)):
        raise ValueError("Coordinate scale must be finite/nonzero and offset finite")
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        operand = values - offset if inverse else values
        scaled = operand / scale if inverse else operand * scale
        result = scaled if inverse else scaled + offset
    valid = np.isfinite(values)
    nonfinite = valid & ~np.isfinite(result)
    underflow = valid & (operand != 0) & (scaled == 0) & (result == 0)
    if allow_invalid:
        result = np.where(nonfinite | underflow, np.nan, result)
    elif np.any(nonfinite):
        raise ValueError("Coordinate conversion is nonfinite")
    elif np.any(underflow):
        raise ValueError("Coordinate conversion underflow: nonzero quantity became zero")
    return float(result) if result.ndim == 0 else result


def convert_width(values, source, target):
    """Widths/sigma/error magnitudes use absolute scale; never an offset."""
    scale, _ = _conversion_coefficients(source, target, role="difference")
    return apply_quantity_map(values, abs(scale), Fraction(0))


def _output_increment_scale(schema, output_unit):
    target = schema.get("target", {})
    wanted = output_unit if output_unit is not None else public_unit(schema, target)
    with unit_policy(schema):
        source = target.get("unit")
        calibration_scale = Fraction(1)
        calibration = authored_calibration(schema, target, quantity_role(target))
        if calibration is not None:
            source = calibration["source_unit"]
            calibration_scale = Fraction(calibration["scale"])
        scale, _ = _conversion_coefficients(source, wanted, role="difference")
        return scale / calibration_scale


def output_difference(values, schema, output_unit=None, *, squared=False):
    """Map signed working-target contrasts, never affine origins or widths.

    The square of the scale is combined before converting to Float64, and
    a reversed public coordinate reverses a signed difference, not a loss.
    """
    scale = _output_increment_scale(schema, output_unit)
    return apply_quantity_map(values, scale ** 2 if squared else scale, Fraction(0))


def output_width(values, schema, output_unit=None):
    """Map working-target error magnitudes with absolute scale and no origin."""
    return apply_quantity_map(values, abs(_output_increment_scale(schema, output_unit)), Fraction(0))


def public_unit(schema, definition):
    """Read the declared public coordinate and reject conflicting duplicates."""
    column = definition.get("column")
    frozen = (schema.get("unit_coordinates") or {}).get("columns", {}).get(column)
    public_units = schema.get("public_units", {})
    if frozen:
        public = frozen["source_unit"]
        if column in public_units:
            with unit_policy(schema):
                transform = quantity_coefficients(public_units[column], public, quantity_role(definition))
            if transform != (1, 0):
                raise ValueError("Saved public unit metadata conflicts with the frozen coordinate map")
        return public
    return public_units.get(column, definition.get("unit"))


def frozen_coordinate(schema, definition):
    """Read one saved affine record using the declared numerical coordinate.

    This checks the record, not whether it is a physical unit conversion or an
    explicitly authored calibration. That stronger writer policy stays in
    validate_model_coordinates.
    """
    column = definition.get("column")
    record = (schema.get("unit_coordinates") or {}).get("columns", {}).get(column)
    if record is None:
        return None
    if not isinstance(record, dict) or not {"source_unit", "problem_unit", "scale", "offset"} <= set(record):
        raise ValueError(f"Frozen unit coordinate is incomplete for {column!r}")
    scale, offset = record["scale"], record["offset"]
    if (not isinstance(scale, (int, float)) or isinstance(scale, bool)
            or not isinstance(offset, (int, float)) or isinstance(offset, bool)
            or not np.isfinite([scale, offset]).all() or scale == 0):
        raise ValueError(f"Frozen unit coordinate is nonfinite or has zero scale for {column!r}")
    with unit_policy(schema):
        try:
            equivalent = quantity_coefficients(record["problem_unit"], definition.get("unit"), quantity_role(definition),
                                               require_exact=True)
        except ValueError as error:
            raise ValueError(f"Frozen unit coordinate conflicts with the declared quantity for {column!r}: {error}") from error
    if equivalent != (1, 0):
        raise ValueError(f"Frozen unit coordinate problem unit conflicts for {column!r}")
    return record


def authored_calibration(schema, definition, role):
    """Read an explicitly authored nonidentity coordinate map in the same physical unit."""
    record = (schema.get("unit_coordinates") or {}).get("columns", {}).get(definition.get("column"))
    if record and record.get("origin") == "calibration":
        if quantity_coefficients(record["source_unit"], definition.get("unit"), role, require_exact=True) != (1, 0):
            raise ValueError("Explicit calibration needs the same physical coordinate")
        return frozen_coordinate(schema, definition)
    return None


def public_to_working_coefficients(schema, definition, *, source_unit=_PUBLIC_UNIT, difference=False, require_exact=False):
    """Resolved map into the working coordinate, including any explicit calibration."""
    with unit_policy(schema):
        role = quantity_role(definition)
        calibration = authored_calibration(schema, definition, role)
        source = public_unit(schema, definition) if source_unit is _PUBLIC_UNIT else source_unit
        effective_role = "difference" if difference else role
        if calibration is not None:
            scale, offset = quantity_coefficients(source, calibration["source_unit"], effective_role,
                                                   require_exact=require_exact)
            slope = Fraction(calibration["scale"])
            return _coefficient(scale * slope), _coefficient(offset * slope + (0 if difference else Fraction(calibration["offset"])))
        return quantity_coefficients(source, definition.get("unit"), effective_role, require_exact=require_exact)


def canonical_unit(label):
    spec = unit_spec(label)
    if spec is None:
        return label
    if spec.scale == 1 and spec.offset == 0:
        return label  # Preserve coherent public spellings; the parser owns aliases.
    coherent = Unit(spec.dimensions, angle=spec.angle, cycle=spec.cycle, kind_known=spec.kind_known)
    return coherent_unit_label(coherent) or label


def require_canonical(label):
    """Validate a coherent working unit."""
    spec = unit_spec(label)
    if spec is not None and (spec.scale != 1 or spec.offset != 0):
        raise ValueError(
            f"Working unit {label!r} is not canonical. Use a coherent unit such as Pa, K, rad or s. "
            "Declare CSV units in data.units."
        )


def validate_unit_mapping(mapping, columns):
    if not isinstance(mapping, dict) or set(mapping) - set(columns):
        raise ValueError("Unit keys must name declared input/target columns exactly")
    if any(not isinstance(label, (str, type(None))) or label == "" for label in mapping.values()):
        raise ValueError("Unit labels must be nonempty strings or null (unknown)")


def coherent_unit_label(spec):
    """Serialize known coherent dimensions; never drop scale or invent a quantity kind."""
    if spec is None or not spec.kind_known or spec.scale != 1 or spec.offset != 0:
        return None
    for symbol, reference in ATOMS.items():
        if (
            reference.scale == 1
            and reference.offset == 0
            and (spec.dimensions, spec.angle, spec.cycle) == (reference.dimensions, reference.angle, reference.cycle)
        ):
            return symbol
    powers = dict(spec.dimensions)
    powers["time"] = powers.get("time", Fraction(0)) + spec.cycle
    base_names = dict(zip(DIMENSION_NAMES, SI_BASE_UNITS, strict=True))
    active = _POLICY.get()
    if active is not None:
        for label, unit in active[1].items():
            if (label.isidentifier() and unit is not None and unit.definition_id is not None
                    and unit.scale_exact == 1 and not unit.offset and unit.dimensions == ((unit.definition_id, 1),)):
                base_names.setdefault(unit.definition_id, label)
    items = [(base_names.get(name, name.removeprefix("astropy:")), power) for name, power in sorted(powers.items())]
    items += [("rad", spec.angle), ("Hz", spec.cycle)]
    return "*".join(symbol if power == 1 else f"{symbol}^({power})" for symbol, power in items if power) or "1"
