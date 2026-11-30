"""Same-loss affine shared-slot reduction for pinned native TorchSISSO.

One descriptor bank and coefficient vector serve every call. The fit uses
the weighted sum on each original observation, including signed gains.
The original outer AST survives export.
"""
from copy import deepcopy
from fractions import Fraction
from itertools import cycle

import numpy as np

from ..coordinates import source_complexity
from ..equation_templates import instantiate_template, slot_schema
from ..expressions import evaluate, inspect_equation, parse_expression


def op(name, *args):
    return {"op": name, "args": list(args)}


class LinearSlot:
    def __init__(self, request, context):
        self.request, self.context = request, context
        self.template = deepcopy(request.equation_template)
        if not request.options.get("dimensional", False):
            raise NotImplementedError("TorchSISSO template requires dimensional=true; unknown coefficient units unsupported")
        if (context.provenance.get("input_geometry") or {}).get("map"):
            raise NotImplementedError("TorchSISSO template mapped inputs unsupported")
        if len(self.template["slots"]) != 1:
            raise NotImplementedError("TorchSISSO template requires one shared slot")
        if any(p.get("trainable") for p in self.template["parameters"].values()):
            raise NotImplementedError("TorchSISSO template outer free parameters unsupported")
        self.name, self.slot = next(iter(self.template["slots"].items()))
        self.variables, self.target = slot_schema(self.slot)
        from ..units import require_canonical, unit_dimensions
        for v in [*self.variables, self.target]:
            require_canonical(v["unit"])
            if unit_dimensions(v["unit"]) is None:
                raise NotImplementedError("TorchSISSO template requires known canonical slot units")
        self.calls = []

        def resolve(node):
            if "ref" in node:
                return resolve(self.template["components"][node["ref"]]["ast"])
            if "param" in node:
                p = self.template["parameters"][node["param"]]
                return resolve(p["derived_from"]) if "derived_from" in p else deepcopy(node)
            return {"op": node["op"], "args": [resolve(a) for a in node["args"]]} if "op" in node else deepcopy(node)

        def scalar(node):
            if any(k in node for k in ["var", "slot"]):
                raise NotImplementedError("TorchSISSO slot multiplier must be a fixed scalar, not input dependent")
            for child in node.get("args", []):
                scalar(child)
            value = self.values(node, np.empty((1, len(request.variables))))[0]
            if not np.isfinite(value):
                raise ValueError("Nonfinite TorchSISSO template scalar")
            return Fraction(float(value))

        def split(node):
            if "slot" in node:
                if node["slot"] != self.name or any(self.has_slot(a) for a in node["args"]):
                    raise NotImplementedError("TorchSISSO nested slots unsupported")
                args = [resolve(a) for a in node["args"]]
                self.calls.append(args)
                return {"const": 0.}, [Fraction(1)]
            if not self.has_slot(node):
                return node, []
            children = node.get("args", [])
            name = node.get("op")
            if name in {"add", "sub"}:
                b, left = split(children[0])
                d, right = split(children[1])
                sign = 1 if name == "add" else -1
                return op(name, b, d), [*left, *(sign*g for g in right)]
            if name == "neg":
                b, gains = split(children[0])
                return op("neg", b), [-g for g in gains]
            if name == "mul":
                i = 0 if self.has_slot(children[0]) else 1
                if self.has_slot(children[1-i]):
                    raise NotImplementedError("TorchSISSO nonlinear outer slot products unsupported")
                factor = scalar(children[1-i])
                b, gains = split(children[i])
                return op("mul", children[1-i], b), [factor*g for g in gains]
            if name == "div" and not self.has_slot(children[1]):
                factor = scalar(children[1])
                if factor == 0:
                    raise ValueError("TorchSISSO template division by zero")
                b, gains = split(children[0])
                return op("div", b, children[1]), [g/factor for g in gains]
            raise NotImplementedError("TorchSISSO supports only fixed affine outer slot structure")

        self.ast = resolve(self.template["ast"])
        self.offset, gains = split(self.ast)
        if not any(gains):
            raise NotImplementedError("TorchSISSO template has no nonzero shared-slot gain")
        total = sum(gains)
        self.fit_intercept = bool(total)
        reference = total if self.fit_intercept else max(map(abs, gains))
        try:
            self.scale = float(reference)
            self.gains = [float(gain) for gain in gains]
            self.design_weights = [float(gain / reference) for gain in gains]
        except OverflowError as error:
            raise ValueError("Shared-slot gains exceed representable TorchSISSO design coordinates") from error
        if self.scale == 0 or any(gain and (value == 0 or weight == 0) for gain, value, weight in
                                  zip(gains, self.gains, self.design_weights, strict=True)):
            raise ValueError("Shared-slot gains are below representable TorchSISSO design coordinates")
        self.arguments = self.calls[0]
        self.distinct_calls = any(args != self.arguments for args in self.calls[1:])
        if self.distinct_calls and (
            len(self.variables) != 1 or any(len(args) != 1 or set(args[0]) != {"var"} for args in self.calls)
        ):
            raise NotImplementedError("TorchSISSO distinct shared calls require unary variable arguments")
        if not self.fit_intercept and all(
            sum(gain for args, gain in zip(self.calls, gains, strict=True) if args == candidate) == 0
            for candidate in self.calls
        ):
            raise NotImplementedError("TorchSISSO shared-slot contributions cancel for every distinct argument")
        if len(self.arguments) > 1 and any(not set(a) <= {"var", "const", "param"} for a in self.arguments):
            raise NotImplementedError(
                "TorchSISSO multi-argument composed calls unsupported: unused argument domain is not monotone under subset pruning"
            )
        self.coordinate_context = {**context.provenance, "variables": request.variables,
                                   "target": {"column": "target", **request.target}}
        self.operators = self.slot["allowed_operators"]
        if not set(self.operators) <= set(request.operators):
            raise ValueError("TorchSISSO slot operators differ from common operators")
        # Preflight every Train/declared-domain validation point without dropping rows.
        from ..domains import region_points
        points = np.vstack([request.X, region_points(request.X, request.variables, request.seed, request.domain,
                                                     observed_train=True)])
        self.validation_points = points
        self.transform(points)
        if not np.isfinite(self.offset_values(points)).all():
            raise ValueError("Known TorchSISSO template offset undefined on required points")
        self.X = self.transform(request.X)
        self.train_offset = self.offset_values(request.X)
        departure = request.y - self.train_offset
        self.y = departure / self.scale
        if not np.isfinite(self.y).all():
            raise ValueError("TorchSISSO affine reduction overflows")
        from ..numerical_fidelity import compare_predictions, signal_scale
        self.loss_scale = signal_scale(self.y) if self.fit_intercept else float(np.max(abs(self.y)))
        self.output_signal_scale = signal_scale(request.y) if self.fit_intercept else float(np.max(abs(departure)))
        restored = self.train_offset + self.scale * self.y if self.distinct_calls else self.restore(self.y, request.X)
        self.reduction_check = compare_predictions(request.y, restored, scale=self.output_signal_scale,
                                                   relative_tolerance=1e-10)
        recovered = (restored - self.train_offset) / self.scale
        self.reduced_resolution_check = compare_predictions(self.y, recovered, scale=self.loss_scale,
                                                            relative_tolerance=1e-10)
        self.reduction_check["exact_observed_roundtrip"] = bool(np.array_equal(request.y, restored))
        self.reduced_resolution_check["exact_observed_roundtrip"] = bool(np.array_equal(self.y, recovered))
        if not all(check["passed"] or check["exact_observed_roundtrip"]
                   for check in [self.reduction_check, self.reduced_resolution_check]):
            raise ValueError("Float64 cannot resolve TorchSISSO affine loss reduction; change coordinates/known outer scale")
        if (self.fit_intercept and np.ptp(self.y) == 0) or np.any(np.ptp(self.X, axis=0) == 0):
            raise ValueError("TorchSISSO reduced target/inputs have zero Train variance")
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            scale_squared = self.loss_scale*self.loss_scale
            native_energy = np.sum((self.y-self.y.mean())**2) if self.fit_intercept else np.sum(self.y**2)
            input_std = np.std(self.X, axis=0)
        if not np.isfinite([scale_squared, native_energy]).all() or scale_squared <= 0 or native_energy <= 0:
            raise ValueError("TorchSISSO reduced target outside native Float64 quadratic range; change coordinates")
        if not np.isfinite(input_std).all() or np.any(input_std <= 0):
            raise ValueError("TorchSISSO reduced inputs outside native Float64 standardization range")

    @staticmethod
    def has_slot(node):
        return "slot" in node or any(LinearSlot.has_slot(a) for a in node.get("args", []))

    def values(self, ast, X):
        return evaluate(self.fixed_expression(ast), X, self.request.variables)

    def fixed_expression(self, ast):
        return {"schema_version": 3, "ast": ast, "parameters": {
            n: p for n, p in self.template["parameters"].items() if "derived_from" not in p
        }}

    def transform(self, X):
        arguments = self.calls if self.distinct_calls else [self.arguments]
        values = np.vstack([np.column_stack([self.values(a, X) for a in args]) for args in arguments])
        if not np.isfinite(values).all():
            raise ValueError("TorchSISSO template input transform undefined; no rows dropped")
        return values

    def design(self, values):
        if not self.distinct_calls:
            return values
        chunks = values.chunk(len(self.calls), dim=0)
        return sum(weight * rows for weight, rows in zip(self.design_weights, chunks, strict=True))

    def offset_values(self, X):
        return self.values(self.offset, X)

    def restore(self, prediction, X):
        # Preserve actual outer operation order, including repeated shared calls;
        # the reduced linear matrix is mathematical, not a floating-point rewrite.
        values = prediction if isinstance(prediction, tuple) else (prediction,)
        if len(values) not in {1, len(self.calls)}:
            raise ValueError("TorchSISSO shared-call predictions do not match the template")
        keys = []
        used = {v["id"] for v in self.request.variables}
        for _ in values:
            key = "__torchsisso_slot_value"
            while key in used:
                key += "_"
            used.add(key)
            keys.append(key)
        bindings = cycle(keys) if len(keys) == 1 else iter(keys)

        def bind(node):
            if "slot" in node:
                return {"var": next(bindings)}
            return {"op": node["op"], "args": [bind(a) for a in node["args"]]} if "op" in node else node
        parameters = {n: p for n, p in self.template["parameters"].items() if "derived_from" not in p}
        return evaluate({"schema_version": 3, "ast": bind(self.ast), "parameters": parameters},
                        np.column_stack([X, *values]), [*self.request.variables, *({"id": k, "column": k} for k in keys)])

    def export(self, equation):
        full, checks = instantiate_template(self.template, {self.name: equation},
                                             variables=self.request.variables, target=self.request.target)
        failed = [x for x in checks["checks"] if x["required"] and x["status"] != "pass"]
        if failed:
            raise ValueError("TorchSISSO template structure/units failed: " + str(failed))
        return full

    def validate_response(self, compiled):
        if compiled is not None:
            points = np.asarray(compiled["points"])
            self.validation_points = np.vstack([self.validation_points, points])
            self.transform(points)
            if not np.isfinite(self.offset_values(points)).all():
                raise ValueError("Known TorchSISSO offset undefined on response stencil")

    def response(self, compiled, device, iterations):
        from ..response_search import equation_response_steps, response_feasible, response_term
        from .torchsisso import _equation
        from .torchsisso_oracle import descriptor_values
        from .torchsisso_response import ResponseSearch
        if compiled is None:
            return ResponseSearch(None, None, iterations, fit_intercept=self.fit_intercept)
        self.validate_response(compiled)
        original_points = np.asarray(compiled["points"])
        fit = deepcopy(compiled)
        call_points = self.transform(original_points)
        if not self.distinct_calls:
            fit["points"] = call_points.tolist()
        variables = self.request.variables
        offset_equation = self.fixed_expression(self.offset)
        offset = evaluate(offset_equation, original_points, variables)
        offsets = equation_response_steps([offset_equation], variables, compiled)
        for index, term in enumerate(fit["terms"]):
            if "order" in term:
                shift = offsets[index]
                term["multiplier"] = self.scale
                factors = [self.scale]
            else:
                shift = float(response_term(offset, term))
                factors = term["coefficients"] = [self.scale * value for value in term["coefficients"]]
            for key in ["lower", "upper"]:
                if term[key] is not None:
                    term[key] -= shift
            if not np.isfinite(shift) or not np.isfinite(factors).all():
                raise ValueError("Unrepresentable TorchSISSO template response transformation")
            if any(term[key] is not None and not np.isfinite(term[key]) for key in ["lower", "upper"]):
                raise ValueError("Unrepresentable TorchSISSO template response bounds")
        def full_equation(names, intercept, coefficients):
            slot = _equation(names, coefficients, intercept,
                             self.variables, self.target["unit"], fit_intercept=self.fit_intercept)
            return self.export(slot)

        def descriptor_steps(name):
            full = full_equation([name], 0., [1.])
            return equation_response_steps([full, offset_equation], variables, compiled, weights=[1., -1.])

        def model_feasibility(names, intercept, coefficients):
            full = full_equation(names, intercept, coefficients)
            return response_feasible(
                evaluate(full, original_points, variables), compiled, equation=full, variables=variables,
            )

        return ResponseSearch(
            fit, lambda names: self.design(descriptor_values(names, call_points, self.variables, device=device)).detach().cpu().numpy(),
            iterations, fit_intercept=self.fit_intercept, descriptor_steps=descriptor_steps,
            model_feasibility=model_feasibility,
        )

    def budget(self):
        return TemplateBudget(self)


class TemplateBudget:
    """Native subset gate: slot affine size AND fully expanded original AST."""
    def __init__(self, template):
        self.template = template
        self.max_nodes = template.slot["max_nodes"]

    def costs(self, names):
        self.names = names
        points = self.template.transform(self.template.validation_points)
        equations = [parse_expression(n.replace("ln(", "log("), self.template.variables, trainable=False) for n in names]
        self.valid = [bool(np.isfinite(evaluate(eq, points, self.template.variables)).all()) for eq in equations]
        return [inspect_equation(eq, self.template.variables)["n_nodes"] for eq in equations]

    def select(self, indices):
        self.names = [self.names[i] for i in indices]
        self.valid = [self.valid[i] for i in indices]

    def admissible(self, indices, costs):
        from .torchsisso import _equation
        if not all(self.valid[int(i)] for i in indices):
            return False
        if 1+sum(costs[int(i)]+3 for i in indices) > self.max_nodes:
            return False
        limit = self.template.request.limits.get("max_free_parameters")
        if limit is not None and len(indices) + int(self.template.fit_intercept) > limit:
            return False
        try:
            slot = _equation([self.names[int(i)] for i in indices], [1.]*len(indices), 0.,
                             self.template.variables, self.template.target["unit"], fit_intercept=self.template.fit_intercept)
            full = self.template.export(slot)
            return source_complexity(full, self.template.coordinate_context) <= self.template.request.limits["max_nodes"]
        except ValueError:
            return False


def prepare(request, context):
    return LinearSlot(request, context) if request.equation_template is not None else None
