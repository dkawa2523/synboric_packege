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
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

DIMENSION_NAMES = ("length", "mass", "time", "temperature", "amount", "current", "luminous_intensity")
SI_BASE_UNITS = ("m", "kg", "s", "K", "mol", "A", "cd")
ZERO = ()
UNIT_RESOLVER = "astropy/7.2.3+quantity-kinds/v1"
_POLICY = ContextVar("unit_policy", default=None)
EVIDENCE_COORDINATE_POLICY = "model_output_coordinates_and_quantity_roles/v3"


@dataclass(frozen=True)
class Unit:
    dimensions: tuple
    scale: float = 1.0
    offset: float = 0.0  # canonical = value * scale + offset
    angle: Fraction = Fraction(0)
    cycle: Fraction = Fraction(0)
    role: str | None = None
    kind_known: bool = True  # Numerical coordinates can be known without a quantity interpretation.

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
        if (
            not isinstance(self.scale, (int, float))
            or not isinstance(self.offset, (int, float))
            or not math.isfinite(self.scale)
            or not math.isfinite(self.offset)
            or self.scale == 0
        ):
            raise ValueError("Unit coordinate scale must be finite/nonzero and offset finite")

    def power(self, exponent):
        if self.offset:
            raise ValueError("Affine units cannot occur in products or powers; convert to K first")
        return Unit(
            {name: power * exponent for name, power in self.dimensions},
            self.scale ** float(exponent),
            angle=self.angle * exponent,
            cycle=self.cycle * exponent,
            role=self.role if exponent == 1 else None,
            kind_known=self.kind_known,
        )

    def product(self, other, sign=1):
        if self.offset or other.offset:
            raise ValueError("Affine units cannot occur in products; convert to K first")
        powers = dict(self.dimensions)
        for name, power in other.dimensions:
            powers[name] = powers.get(name, Fraction(0)) + sign * power
        return Unit(
            powers,
            self.scale * other.scale**sign,
            angle=self.angle + sign * other.angle,
            cycle=self.cycle + sign * other.cycle,
            role=self.role if other == ONE else other.role if sign == 1 and self == ONE else None,
            kind_known=self.kind_known and other.kind_known,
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
    "degC": Unit((0, 0, 0, 1), offset=273.15),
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
    "deg": Unit(ZERO, math.pi / 180, angle=Fraction(1)),
    # Cycles and angular frequency are different quantities. No silent 2*pi conversion.
    "Hz": Unit((0, 0, -1, 0), cycle=Fraction(1)),
}
ONE = Unit(ZERO)


def unit_spec(label):
    """Products/division and exact bounded rational powers; no source eval."""
    if isinstance(label, Unit):
        return label
    if not isinstance(label, str) or len(label) > 128:
        return None
    frozen = _POLICY.get() or {}
    if label in frozen:
        record = frozen[label]
        return None if record is None else _from_record(record)
    # Common unit shorthand composes identically at every nesting depth.
    text = re.sub(r"\bs2\b", "(s**2)", label)
    text = re.sub(r"\bm3\b", "(m**3)", text).replace("^", "**")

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
                record = frozen[node.id]
                if record is None:
                    raise ValueError("Saved unit is unknown")
                return _from_record(record)
            if node.id in ATOMS:
                return ATOMS[node.id]
            value = _astropy_atom(node.id)
            if value is not None:
                return value
        if isinstance(node, ast.Constant) and type(node.value) is int and node.value == 1:
            return ONE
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

    aliases = {"deg_C": u.deg_C, "degF": u.imperial.deg_F, "deg_F": u.imperial.deg_F, "mTorr": 0.001 * u.Torr,
               "millitorr": 0.001 * u.Torr, "ohm": u.Ohm}
    try:
        native = u.Unit(aliases.get(label, label), parse_strict="raise")
        if isinstance(native, FunctionUnitBase) or native in (u.mag, u.dB, u.dex):
            return None  # Logarithmic coordinates are not an affine unit conversion.
        if native == u.deg_C or native == u.imperial.deg_F:
            values = np.array([0., 1.]) * native
            target = values.to_value(u.K, equivalencies=u.temperature())
            return Unit({"temperature": 1}, float(target[1] - target[0]), float(target[0]))
        decomposed = native.decompose()
        dimensions = {}
        angle = Fraction(0)
        bases = dict(zip(SI_BASE_UNITS, DIMENSION_NAMES, strict=True))
        for base, raw_power in zip(decomposed.bases, decomposed.powers, strict=True):
            if base in (u.mag, u.dB, u.dex):
                return None
            power = Fraction(str(raw_power)).limit_denominator(16)
            if float(power) != float(raw_power):
                raise ValueError("Unit dimension is outside the exact rational grammar")
            if base == u.rad:
                angle += power
            else:
                name = bases.get(str(base), "astropy:" + str(base))
                dimensions[name] = dimensions.get(name, Fraction(0)) + power
        cycle = sum((Fraction(str(power)) for base, power in zip(native.bases, native.powers, strict=True)
                     if re.fullmatch(r"(?:[qryzafpnumcdhkMGTPEZYRQ]|da)?Hz", str(base))), Fraction(0))
        return Unit(dimensions, float(decomposed.scale), angle=angle, cycle=cycle)
    except (ValueError, TypeError, OverflowError, AttributeError):
        return None


def _unit_record(spec):
    if spec is None:
        return None
    return {"dimensions": {k: str(v) for k, v in spec.dimensions}, "scale": spec.scale,
            "offset": spec.offset, "angle": str(spec.angle), "cycle": str(spec.cycle),
            "role": spec.role, "kind_known": spec.kind_known}


def _from_record(record):
    return Unit({k: Fraction(v) for k, v in record["dimensions"].items()}, record["scale"], record["offset"],
                Fraction(record["angle"]), Fraction(record["cycle"]), record["role"], record["kind_known"])


def freeze_unit_definitions(labels):
    """Data-only definitions, including explicitly unknown labels, in the active policy."""
    return {label: _unit_record(unit_spec(label)) for label in sorted({v for v in labels if isinstance(v, str)})}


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
def unit_policy(schema):
    """Use the current resolver and the saved, data-only quantity definitions."""
    coordinates = schema.get("unit_coordinates", {}) or {}
    resolver = coordinates.get("unit_resolver", UNIT_RESOLVER)
    if resolver != UNIT_RESOLVER:
        raise ValueError(f"Unsupported saved unit resolver: {resolver!r}")
    frozen = coordinates.get("unit_definitions", {})
    if not isinstance(frozen, dict):
        raise ValueError("Saved unit definitions must be a mapping")
    for record in frozen.values():
        if record is not None:
            _from_record(record)
    names = dict(frozen)
    for label, record in frozen.items():
        normalized = unicodedata.normalize("NFKC", label)
        if normalized.isidentifier():
            if normalized in names and names[normalized] != record:
                raise ValueError("Saved unit aliases have conflicting meanings")
            names[normalized] = record
    token = _POLICY.set(names)
    try:
        yield
    finally:
        _POLICY.reset(token)


def same_coordinate(a, b, *, quantity=True):
    return (
        a.dimensions == b.dimensions
        and (not quantity or (a.angle == b.angle and a.cycle == b.cycle))
        and math.isclose(a.scale, b.scale, rel_tol=1e-14)
        and a.offset == b.offset
    )


def conversion(source, target, *, role="value"):
    """Return scale/offset for target-coordinate values; incompatible/unknown fail closed."""
    a, b = unit_spec(source), unit_spec(target)
    if a is None or b is None:
        if source == target:
            return 1.0, 0.0  # Explicitly identical unknown coordinates, not dimension assurance.
        raise ValueError(f"Cannot convert unknown units {source!r} -> {target!r}")
    return coordinate_conversion(a, b, role=role)


def coordinate_conversion(a, b, *, role="value"):
    if role not in {"value", "difference"}:
        raise ValueError("Coordinate role must be value or difference; unknown meanings require declaration")
    if not a.kind_known or not b.kind_known:
        raise ValueError("Numerical unit coordinates are known but physical quantity meaning is undetermined")
    if a.dimensions != b.dimensions or a.angle != b.angle or a.cycle != b.cycle:
        raise ValueError("Incompatible unit/quantity coordinates")
    return a.scale / b.scale, (a.offset - b.offset) / b.scale if role == "value" else 0.0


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
    source_spec, target_spec = unit_spec(source), unit_spec(target)
    for spec in (source_spec, target_spec):
        if spec is not None and spec.role is not None and role != spec.role:
            raise ValueError("Quantity meaning is unknown or conflicts with the explicit difference-unit role")
    a, b = conversion(source, target)
    if role is None and b != 0:
        raise ValueError("Affine-origin conversion needs explicit coordinate_role: value or difference")
    if role not in {None, "value", "difference"}:
        raise ValueError("Unknown coordinate_role")
    return a, 0.0 if role == "difference" else b


def apply_coordinate(values, scale, offset=0.0, *, inverse=False):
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
    if np.any(valid & ~np.isfinite(result)):
        raise ValueError("Coordinate conversion is nonfinite")
    if np.any(valid & (operand != 0) & (scaled == 0) & (result == 0)):
        raise ValueError("Coordinate conversion underflow: nonzero quantity became zero")
    return float(result) if result.ndim == 0 else result


def convert_width(values, source, target):
    """Widths/sigma/error magnitudes use absolute scale; never an offset."""
    scale, _ = conversion(source, target)
    return apply_coordinate(values, abs(scale))


def _output_increment(values, schema, output_unit, *, absolute):
    target = schema.get("target", {})
    wanted = output_unit if output_unit is not None else public_unit(schema, target)
    record = frozen_coordinate(schema, target)
    if record and wanted == record["source_unit"] and target.get("unit") == record["problem_unit"]:
        scale = abs(record["scale"]) if absolute else record["scale"]
        return apply_coordinate(values, scale, inverse=True)
    with unit_policy(schema):
        scale, _ = conversion(target.get("unit"), wanted, role="difference")
    return apply_coordinate(values, abs(scale) if absolute else scale)


def output_difference(values, schema, output_unit=None, *, squared=False):
    """Map signed working-target contrasts, never affine origins or widths.

    Squared-error contrasts use the scale twice without first squaring it: a
    finite contrast can remain representable when the scale squared is not.
    A reversed public coordinate reverses a signed difference, not a loss.
    """
    result = _output_increment(values, schema, output_unit, absolute=False)
    return _output_increment(result, schema, output_unit, absolute=False) if squared else result


def output_width(values, schema, output_unit=None):
    """Map working-target error magnitudes with absolute scale and no origin."""
    return _output_increment(values, schema, output_unit, absolute=True)


def convert_derivative(values, input_source, input_target, output_source, output_target, *, order=1):
    if order not in {1, 2}:
        raise ValueError("Only current first/second derivative questions are supported")
    x_scale, _ = conversion(input_source, input_target)
    y_scale, _ = conversion(output_source, output_target)
    return apply_coordinate(values, y_scale / x_scale**order)


def public_unit(schema, definition):
    """Read the declared public coordinate and reject conflicting duplicates."""
    column = definition.get("column")
    frozen = (schema.get("unit_coordinates") or {}).get("columns", {}).get(column)
    public_units = schema.get("public_units", {})
    if frozen:
        public = frozen["source_unit"]
        if column in public_units:
            with unit_policy(schema):
                scale, offset = quantity_conversion(public_units[column], public, definition.get("coordinate_role"))
            if not np.isclose(scale, 1.0, rtol=1e-14, atol=0) or offset != 0:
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
        role = definition.get("coordinate_role")
        role = role if role in {"value", "difference"} else None
        try:
            equivalent, origin = quantity_conversion(record["problem_unit"], definition.get("unit"), role)
        except ValueError as error:
            raise ValueError(f"Frozen unit coordinate conflicts with the declared quantity for {column!r}: {error}") from error
    if not np.isclose(equivalent, 1., rtol=1e-14, atol=0) or origin != 0:
        raise ValueError(f"Frozen unit coordinate problem unit conflicts for {column!r}")
    return record


def canonical_unit(label):
    spec = unit_spec(label)
    if spec is None:
        return label
    if spec.scale == 1 and spec.offset == 0:
        return label  # Preserve coherent public spellings; the parser owns aliases.
    coherent = Unit(spec.dimensions, angle=spec.angle, cycle=spec.cycle, kind_known=spec.kind_known)
    return coherent_unit_label(coherent) or label


def require_canonical(label):
    """Problem numbers/constraints use coherent coordinates; CSV source_units may differ."""
    spec = unit_spec(label)
    if spec is not None and (spec.scale != 1 or spec.offset != 0):
        raise ValueError(
            f"Problem unit {label!r} is not canonical; declare e.g. Pa/K/rad/s and put the CSV unit in data.source_units. Domains, constants and tolerances use problem coordinates."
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
    items = [(base_names.get(name, name.removeprefix("astropy:")), power) for name, power in sorted(powers.items())]
    items += [("rad", spec.angle), ("Hz", spec.cycle)]
    return "*".join(symbol if power == 1 else f"{symbol}^({power})" for symbol, power in items if power) or "1"
