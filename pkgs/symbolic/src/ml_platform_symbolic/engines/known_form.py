"""Explicit user-supplied family reference; coefficient fitting, not discovery."""

from copy import deepcopy
from dataclasses import replace
from importlib.metadata import version

import numpy as np

from ..domains import region_mask, within_bounds
from ..expressions import ARITY, evaluate, inspect_equation
from ..fitting import fit_coefficients, fit_constraints
from ..response_search import (
    compile_response_constraints,
    requested_response_constraints,
    response_enforcement,
    response_feasible,
)
from ..units import quantity_conversion, quantity_role
from .base import DiscoveryResult, checked_candidate, validate_options

SUPPORTED_OPTIONS = {
    "equation",
}


def capabilities():
    return {
        "supported_options": sorted(SUPPORTED_OPTIONS),
        "operators": list(ARITY),
        "requires_assets": False,
        "fixed_constants": True,
        "equation_template": True,
        "search_constraints": ["probes", "response_bounds", "response_checks"],
        "response_enforcement": {"default": "hard", "supported": ["hard"], "stage": "coefficient optimization"},
        "constraints": {
            "operators": "user template; common post-filter",
            "units": "explicit template plus structural post-filter",
            "fixed_constants": "immutable authoritative values/units",
            "coefficient_bounds": "SciPy fit bounds",
            "target_domain": "finite Train/search-point SLSQP support",
            "probes": "finite-point SLSQP coefficient optimization",
            "response_bounds": "finite-point SLSQP coefficient optimization",
            "response_checks": "finite-point SLSQP coefficient optimization",
            "max_nodes": "common post-filter",
        },
    }


def _response(request):
    response_enforcement(request.limits, capabilities())
    if request.limits.get("response_mode", "search") != "search" or not requested_response_constraints(request.limits):
        return None
    compiled = compile_response_constraints(request)
    points = np.asarray(compiled["points"], dtype=float)
    if not len(points) or not region_mask(points, request.domain).all():
        raise ValueError("Known-form response fit needs finite points inside the declared input domain")
    return compiled


def validate_request(request, context):
    """Check prepared Train input without importing or running the native engine."""
    validate_options(request.options, SUPPORTED_OPTIONS)
    template = getattr(request, "equation_template", None)
    if template is not None:
        if "equation" in request.options:
            raise ValueError("Declare the known form once in requirements.equation_template, not also engine_options")
        if template.get("slots"):
            raise NotImplementedError(
                "known_form fits a complete supplied template; unknown functions require a template search adapter"
            )
        from ..equation_templates import instantiate_template

        equation, _ = instantiate_template(template, {}, variables=request.variables, target=request.target)
    else:
        if "equation" not in request.options:
            raise ValueError("known_form requires an equation or equation_template")
        equation = deepcopy(request.options["equation"])
    for parameter in equation["parameters"].values() if template is None else []:
        parameter.setdefault("origin", "user_declared_family")
    for name, definition in request.fixed_constants.items() if template is None else []:
        existing = equation["parameters"].get(name)
        if existing is not None:
            role = quantity_role(definition)
            existing_role = quantity_role(existing)
            if role is not None and existing_role is not None and role != existing_role:
                raise ValueError("Immutable constant point/difference meanings conflict")
            a, b = quantity_conversion(existing.get("unit"), definition["unit"], role)
            converted = existing["value"] * a + b
            if existing["trainable"] or not np.isclose(
                converted, definition["value"], rtol=4 * np.finfo(float).eps, atol=0
            ):
                raise ValueError(f"User template conflicts with declared immutable constant: {name}")
        value = definition["value"]
        equation["parameters"][name] = {
            "value": value,
            "unit": definition["unit"],
            "trainable": False,
            "origin": "declared_fixed_constant",
            **(
                {"coordinate_role": definition["coordinate_role"]}
                if definition.get("coordinate_role") is not None
                else {}
            ),
            "bounds": [value, value],
        }
    inspect_equation(equation, request.variables)
    return equation, template, _response(request)


def discover(request, context):
    equation, template, response = validate_request(request, context)
    fit_evidence = {}
    compiled = response
    support = request.target.get("domain") or [None, None]
    if support != [None, None]:
        if compiled is None:
            compiled = compile_response_constraints(replace(request, limits={}))
        points = np.asarray(compiled["points"]).reshape(-1, len(request.variables))
        compiled["target_support"] = {
            "points": [list(row) for row in dict.fromkeys(map(tuple, np.concatenate([request.X, points])))],
            "bounds": support,
        }
    fitted = fit_coefficients(
        equation, request.X, request.y, request.variables, diagnostics=fit_evidence,
        constraints=fit_constraints(compiled, "hard" if response is not None else "none", request.variables),
        data_scale=compiled["data_scale"] if compiled else None,
    )
    if response is not None and not response_feasible(
        evaluate(fitted, np.asarray(response["points"]), request.variables), response,
    ):
        raise ValueError("Known-form fit violates original response conditions; no tolerance relaxed")
    if support != [None, None] and not within_bounds(
        evaluate(fitted, np.asarray(compiled["target_support"]["points"]), request.variables), support,
    ).all():
        raise ValueError("Known-form fit violates original target support; no clipping")
    candidate = checked_candidate(
        "known_form", 0, fitted, request, lambda X: evaluate(fitted, X, request.variables), native_ieee=False
    )
    candidate.native_check["kind"] = "shared_evaluator_reference; no independent engine export oracle"
    if response is not None:
        candidate.native_check.update(finite_point_feasible=True, solver_converged=fit_evidence.get("success"))
    return DiscoveryResult(
        [candidate],
        "ok",
        {
            "method_kind": "user_supplied_family_reference",
            "native_candidates": 1,
            "scipy": version("scipy"),
            "fit_rows": len(request.X),
            **({"coefficient_fit": fit_evidence} if response is None else {}),
            "fit_provenance": "SciPy SLSQP on Train with finite-point conditions, marked free coefficients only"
            if compiled is not None else "shared SciPy least_squares on Train only, marked free coefficients only",
            **({"target_support_fit": {"bounds": support, "finite_point_feasible": True,
                                       "n_points": len(compiled["target_support"]["points"])}}
               if support != [None, None] else {}),
            **({"response_fit": {"stage": "coefficient_optimization", "constraint_points": len(response["points"]),
                                 "finite_point_feasible": True, "solver": fit_evidence}} if response is not None else {}),
            "structure_provenance": (
                "authoritative requirements.equation_template; complete structure, no unknown-function discovery"
                if template is not None
                else "explicit user template; additional prior knowledge, not supplied to discovery engines"
            ),
            "constraint_support": capabilities()["constraints"],
        },
    )
