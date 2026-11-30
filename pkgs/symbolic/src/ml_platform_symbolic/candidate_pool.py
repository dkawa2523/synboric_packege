"""Explicit Train-only allocation; archived candidates are never rewritten or deduplicated."""

import json
from collections import defaultdict

from .expression_graph import expanded_equation
from .response_search import requested_response_constraints


def _search_check(name, status, evidence, same_request, same_training_scope, *, required=True):
    if not same_training_scope:
        status = "not_established"
        reason = "Saved search evidence does not cover this Train cohort"
    elif not same_request:
        status = "not_established"
        reason = "Saved search used a different requirement or scope"
    else:
        reason = evidence.get("stage") if status == "pass" else evidence.get("reason")
        if not reason:
            reason = "No saved execution evidence for the required search stage"
    return {"name": name, "status": status, "required": required, "reason": reason, "stage": "search_evidence"}


def _guard_scope(constraints):
    if constraints.get("response_mode", "search") != "search":
        return (), (), (), ()
    return (
        constraints.get("probes") or (), constraints.get("exact_probes") or (), constraints.get("response_checks") or (),
        (constraints.get("domain_probes") or ()) if constraints.get("search_target_domain") else (),
    )


def search_activity_checks(fit, constraints, application, *, source_constraints=None, same_training_scope=True):
    """Use the published search evidence, separately from numerical constraint checks."""
    from .equation_templates import has_finite_template_guards

    source = constraints if source_constraints is None else source_constraints
    checks = []
    response = application.get("response_enforcement", {})
    required = (constraints.get("response_mode", "search") == "search"
                and bool(requested_response_constraints(constraints)))
    applied = fit.get("response_fit_applied")
    if "response_fit_applied" in fit and type(applied) is not bool:
        raise ValueError("Response-fit activity of this state requires a boolean")
    if required or applied is not None:
        effective = response.get("effective")
        confirmed = effective in {"hard", "soft"}
        status = "pass" if confirmed else "not_applied" if effective == "not_applied" else "not_established"
        name = "search_response_activity"
        evidence = response
        if applied is not None:
            name = "native_response_fit"
            if applied is False:
                status = "not_applied"
                evidence = {"reason": "Native predictor was saved before response-constrained coefficient fitting"}
        keys = ("probes", "exact_probes", "response_bounds", "exact_response_bounds",
                "response_checks", "response_enforcement", "exact_target_domain")
        matches = not required or all(constraints.get(key) == source.get(key) for key in keys)
        checks.append(_search_check(name, status, evidence, matches, same_training_scope, required=required))

    template = constraints.get("equation_template")
    for requirement, requested, matches in (
        ("search_target_domain", constraints.get("search_target_domain"),
         bool(source.get("search_target_domain")) and constraints.get("domain_probes") == source.get("domain_probes")
         and constraints.get("exact_target_domain") == source.get("exact_target_domain")),
        ("template_guards", template and template.get("slots") and has_finite_template_guards(template),
         template == source.get("equation_template") and _guard_scope(constraints) == _guard_scope(source)),
    ):
        if requested:
            evidence = application.get(requirement, {})
            activity = evidence.get("status", "not_established")
            checks.append(_search_check(requirement + "_activity", "pass" if activity == "observed" else activity,
                                        evidence, matches, same_training_scope))
    return checks


def structure_key(equation):
    """Syntactic scaffold, preserving fixed values and shared/tied parameter identity.

    This groups allocations only. It is not a claim of algebraic equivalence.
    """
    equation = expanded_equation(equation)
    names = {}

    def visit(node):
        if "param" in node:
            name = node["param"]
            parameter = equation["parameters"][name]
            seen = set()
            while parameter.get("tied_to"):
                if name in seen:
                    raise ValueError("Cyclic parameter alias")
                seen.add(name)
                name = parameter["tied_to"]
                parameter = equation["parameters"][name]
            if parameter["trainable"]:
                names.setdefault(name, len(names))
                return ["free", names[name], parameter.get("unit"), parameter.get("bounds")]
            return ["fixed", parameter["value"], parameter.get("unit")]
        if "op" in node:
            return [node["op"], *[visit(child) for child in node["args"]]]
        return node

    return json.dumps(visit(equation["ast"]), sort_keys=True, separators=(",", ":"))


def allocate_candidates(records, qualities, limit, policy):
    """Return references to unchanged records. Qualities contain Train evidence only."""
    if len({r["candidate_id"] for r in records}) != len(records):
        raise ValueError("Native candidate IDs must be unique within a discovery run")
    if policy == "all":
        return list(records)
    if policy != "pareto_diverse":
        raise ValueError(f"Unknown candidate pool policy: {policy}")

    def key(record):
        q = qualities[record["candidate_id"]]
        return q["train_rmse"], q["nodes"], q["free_parameters"], record["candidate_id"]

    ordered = []
    for eligible in (True, False):
        pending = [r for r in records if qualities[r["candidate_id"]]["train_checks_pass"] == eligible]
        while pending and len(ordered) < limit:
            front = []
            for record in pending:
                q = key(record)[:3]
                if not any(
                    all(a <= b for a, b in zip(key(other)[:3], q, strict=True))
                    and any(a < b for a, b in zip(key(other)[:3], q, strict=True))
                    for other in pending
                ):
                    front.append(record)
            groups = defaultdict(list)
            for record in sorted(front, key=key):
                groups[structure_key(record["equation"])].append(record)
            # Best-loss representative first, then one per scaffold before repeats.
            queues = sorted(groups.values(), key=lambda group: key(group[0]))
            while any(queues) and len(ordered) < limit:
                for group in queues:
                    if group and len(ordered) < limit:
                        ordered.append(group.pop(0))
            used = {r["candidate_id"] for r in front}
            pending = [r for r in pending if r["candidate_id"] not in used]
    return ordered[:limit]
