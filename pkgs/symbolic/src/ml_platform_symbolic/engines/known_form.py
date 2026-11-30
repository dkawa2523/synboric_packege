"""Explicit user-supplied family reference; coefficient fitting, not discovery."""

from dataclasses import replace
from importlib.metadata import version

import numpy as np

from ..domains import within_bounds
from ..expressions import ARITY, evaluate, inspect_equation
from ..fitting import fit_coefficients, fit_constraints
from ..response_search import (
    compile_response_constraints,
    requested_response_constraints,
    response_enforcement,
    response_feasible,
)
from .base import DiscoveryResult, checked_candidate, constraint_activity, validate_options, validated_request

SUPPORTED_OPTIONS = set()


def capabilities():
    return {
        "fit_risks": ["rows", "equal_groups"],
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
    if not len(points):
        raise ValueError("Known-form response fit needs finite points inside the declared input domain")
    return compiled


def validate_request(request, context):
    """Check prepared Train input without importing or running the native engine."""
    validate_options(request.options, SUPPORTED_OPTIONS)
    template = getattr(request, "equation_template", None)
    if template is None:
        raise ValueError("known_form requires requirements.equation_template")
    if template.get("slots"):
        raise NotImplementedError(
            "known_form fits a complete supplied template; unknown functions require a template search adapter"
        )
    from ..equation_templates import instantiate_template, validate_template

    template = validate_template(template, request.variables, request.target, request.operators, request.fixed_constants)
    equation, _ = instantiate_template(template, {}, variables=request.variables, target=request.target)
    inspect_equation(equation, request.variables)
    return equation, _response(request)


def discover(request, context):
    equation, response = validated_request(request, context, validate_request)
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
    constraints = fit_constraints(compiled, "hard" if response is not None else "none", request.variables)
    response_calls = 0
    if response is not None and response["terms"] and constraints is not None:
        evaluate_constraints, lower, upper = constraints
        def counted_constraints(state):
            nonlocal response_calls
            response_calls += 1
            return evaluate_constraints(state)
        constraints = counted_constraints, lower, upper
    fitted = fit_coefficients(
        equation, request.X, request.y, request.variables, diagnostics=fit_evidence,
        weights=request.weights,
        constraints=constraints,
        data_scale=compiled["data_scale"] if compiled else None,
    )
    if response is not None and not response_feasible(
        evaluate(fitted, np.asarray(response["points"]), request.variables), response, equation=fitted, variables=request.variables,
    ):
        raise ValueError("Known-form fit violates original response conditions; no tolerance relaxed")
    if support != [None, None] and not within_bounds(
        evaluate(fitted, np.asarray(compiled["target_support"]["points"]), request.variables), support,
    ).all():
        raise ValueError("Known-form fit violates original target support; no clipping")
    candidate = checked_candidate(
        0, fitted, request, lambda X: evaluate(fitted, X, request.variables), native_ieee=False,
        origin="constructed", reference="Common evaluation of the fitted user-supplied equation template",
    )
    candidate.fit["solver_converged"] = fit_evidence.get("success")
    if response is not None:
        candidate.fit["finite_point_feasible"] = True
    activity = constraint_activity("direct", response_calls, unit="coefficient constraint callback evaluations",
        stage="coefficient_optimization", source="Counter in the fixed-template fit constraints callback")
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
                                 "finite_point_feasible": True, "solver": fit_evidence,
                                 "execution": activity},
                "constraint_activity": {"required_responses": activity}}
               if response is not None else {}),
            "structure_provenance": "authoritative requirements.equation_template; complete structure, no unknown-function discovery",
            "constraint_support": capabilities()["constraints"],
        },
    )
