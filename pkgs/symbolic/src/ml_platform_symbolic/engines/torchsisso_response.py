"""Pinned constrained-SIS extension: finite hard response constraints *inside* SIS subset fitting.
No soft penalty, no unconstrained fallback. Native feature expansion/SIS retained.
"""

from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import LinearConstraint, linprog, minimize

from ..numerical_fidelity import signal_scale
from ..response_search import inward_response_bounds, response_bounds, response_feasible, response_term


@dataclass
class ResponseSearch:
    compiled: dict
    evaluate_descriptors: object  # names -> values at compiled working-coordinate points
    max_iterations: int = 200

    def __post_init__(self):
        self.counts = Counter()
        self.failure_examples = []
        self.models = []

    def prepare(self, reg):
        if type(self.max_iterations) is not int or self.max_iterations < 1:
            raise ValueError("max_iterations must be positive")
        if not self.compiled["terms"]:
            raise ValueError("Response search requires at least one compiled condition")
        self.reg = reg
        self.features = np.asarray(self.evaluate_descriptors(reg.names), dtype=float)
        if self.features.shape != (len(self.compiled["points"]), len(reg.names)):
            raise ValueError("Response feature shape mismatch after native column selection")
        self.counts = Counter()
        self.failure_examples = []
        self.models = []
        self.lower, self.upper = response_bounds(self.compiled)
        self.raw_x = reg.x.detach().cpu().numpy()
        self.z = reg.x_standardized.detach().cpu().numpy()
        self.y = reg.y.detach().cpu().numpy()
        self.xmean = reg.x_mean.detach().cpu().numpy()
        self.xstd = reg.x_std.detach().cpu().numpy()

    def feasible(self, pred):
        return response_feasible(pred, self.compiled)

    def solve(self, ids):
        result, event = self._solve(ids)
        self.counts[event["status"]] += 1
        if result is not None:
            result["solver"] = event
        elif len(self.failure_examples) < 5:
            self.failure_examples.append(event)
        return result

    def _solve(self, ids):
        ids = np.asarray(ids, dtype=int)
        event = {"indices": ids.tolist(), "status": "not_solved"}
        probe = self.features[:, ids]
        if not np.isfinite(probe).all():
            event["status"] = "nonfinite_response_features"
            return None, event
        # beta[0] is an independently optimized standardized-feature intercept.
        X = np.column_stack([np.ones(len(self.y)), self.z[:, ids]])
        P = np.column_stack([np.ones(len(probe)), (probe - self.xmean[ids]) / self.xstd[ids]])
        if not np.isfinite(X).all() or not np.isfinite(P).all():
            event["status"] = "nonfinite_design"
            return None, event
        # For derivative rows a constant cancels. Difference the raw descriptor
        # first so centering or multiplying two large values cannot erase it.
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            design = np.asarray(
                [
                    (
                        np.r_[0.0, response_term(probe, term) / self.xstd[ids]]
                        if "order" in term
                        else response_term(P, term)
                    )
                    for term in self.compiled["terms"]
                ]
            )
        if not np.isfinite(design).all():
            event["status"] = "nonfinite_constraint_design"
            return None, event
        # beta = [center, 0, ...] + scale * gamma. Solve in dimensionless
        # gamma, not tiny physical beta against inverse response-scale rows.
        # Compute the center without overflowing a sum of large observations.
        magnitude = float(np.max(np.abs(self.y)))
        center = magnitude * float(np.mean(self.y / magnitude)) if magnitude else 0.0
        raw_lower, raw_upper = response_bounds(self.compiled, normalized=False)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            centered = self.y - center
            shift = design[:, 0] * center
            lower, upper = raw_lower - shift, raw_upper - shift
        if (
            not np.isfinite(centered).all()
            or not np.isfinite(shift).all()
            or np.any(np.isfinite(raw_lower) & ~np.isfinite(lower))
            or np.any(np.isfinite(raw_upper) & ~np.isfinite(upper))
        ):
            event["status"] = "unrepresentable_coefficient_coordinates"
            return None, event
        scale = signal_scale(self.y)
        if scale == 0:
            # A zero/constant target still has a meaningful scale when a hard
            # condition requires a nonzero displacement from its center.
            row_norm = np.max(np.abs(design), axis=1)
            levels = np.maximum(
                np.where(np.isfinite(lower), abs(lower), 0), np.where(np.isfinite(upper), abs(upper), 0)
            )
            with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
                displacement = levels[row_norm > 0] / row_norm[row_norm > 0]
            scale = float(np.max(displacement, initial=0)) or magnitude or 1.0
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            A = design * scale
            target = centered / scale
        if (
            not np.isfinite(scale)
            or scale <= 0
            or not np.isfinite(A).all()
            or np.any((design != 0) & (A == 0))
            or not np.isfinite(target).all()
        ):
            event["status"] = "unrepresentable_coefficient_coordinates"
            return None, event
        # Positive row scaling changes neither feasible set nor original units.
        # Include finite bounds so both the LP and SLSQP receive finite rows.
        row_scale = np.maximum.reduce(
            [
                np.max(abs(A), axis=1),
                np.where(np.isfinite(lower), abs(lower), 0),
                np.where(np.isfinite(upper), abs(upper), 0),
            ]
        )
        row_scale[row_scale == 0] = 1.0

        def solver_bounds(lo, hi):
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                return (lo - shift) / row_scale, (hi - shift) / row_scale

        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            normalized_design = A / row_scale[:, None]
            normalized_lower, normalized_upper = lower / row_scale, upper / row_scale
        if (
            np.any((A != 0) & (normalized_design == 0))
            or np.any(np.isfinite(lower) & (lower != 0) & (normalized_lower == 0))
            or np.any(np.isfinite(upper) & (upper != 0) & (normalized_upper == 0))
        ):
            event["status"] = "unrepresentable_constraint_coordinates"
            return None, event
        A, lower, upper = normalized_design, normalized_lower, normalized_upper
        event["coefficient_coordinates"] = dict(
            center=center, scale=scale, meaning="reversible internal solver coordinates; original conditions rechecked"
        )

        def unpack(gamma):
            c = (scale * gamma[1:]) / self.xstd[ids]
            return float(center + scale * gamma[0] - self.xmean[ids] @ c), c

        def acceptable(gamma):
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                intercept, c = unpack(gamma)
                train = intercept + self.raw_x[:, ids] @ c
                finite = np.isfinite(train).all() and np.isfinite(np.mean((train - self.y) ** 2))
                return bool(
                    finite
                    and (
                        self.feasible_model(ids, intercept, c)
                        if hasattr(self, "feasible_model")
                        else self.feasible(intercept + probe @ c)
                    )
                )

        def objective(gamma):
            r = X @ gamma - target
            return float(r @ r / len(r))

        def jac(gamma):
            return 2 * X.T @ (X @ gamma - target) / len(self.y)

        initial = np.linalg.lstsq(X, target, rcond=None)[0]
        eq = raw_lower == raw_upper
        # Linear feasibility phase distinguishes an actually infeasible candidate
        # from solver failure; LP does not optimize prediction accuracy.
        U = []
        v = []
        for row, lo, hi, equal in zip(A, lower, upper, eq, strict=True):
            if equal:
                continue
            if np.isfinite(hi):
                U.append(row)
                v.append(hi)
            if np.isfinite(lo):
                U.append(-row)
                v.append(-lo)
        lp = linprog(
            np.zeros(X.shape[1]),
            A_ub=np.asarray(U) if U else None,
            b_ub=v if U else None,
            A_eq=A[eq] if eq.any() else None,
            b_eq=lower[eq] if eq.any() else None,
            bounds=[(None, None)] * X.shape[1],
            method="highs",
            options={"maxiter": self.max_iterations},
        )
        event["feasibility_solver_status"] = int(lp.status)
        if not lp.success:
            event["status"] = "infeasible" if lp.status == 2 else "feasibility_solver_failed"
            event["infeasibility_is_solver_report_not_exact_proof"] = True
            return None, event
        starts = [initial, lp.x]
        feasible = []
        solver = []
        optimized_feasible = False
        for start in starts:
            if acceptable(start):
                feasible.append((objective(start), start.copy(), False, "feasible_seed"))
            result = minimize(
                objective,
                start,
                jac=jac,
                method="SLSQP",
                constraints=[LinearConstraint(A, lower, upper)],
                options={"maxiter": self.max_iterations, "ftol": 1e-12},
            )
            accepted = acceptable(result.x)
            solver.append(
                {
                    "success": bool(result.success),
                    "status": int(result.status),
                    "iterations": int(result.nit),
                    "accepted_original_conditions": accepted,
                }
            )
            if accepted:
                feasible.append((objective(result.x), result.x.copy(), bool(result.success), "optimized"))
                optimized_feasible = True
        # If roundoff lands just outside an inequality, tighten only solver bounds.
        # Accept only original bounds. Equality-only boundary feasibility is not relaxed.
        # A feasible LP/initial seed is not an optimized solution. Retain it,
        # but do not let it suppress the one existing inward retry when every
        # optimizer return failed original-bound/full-AST acceptance.
        if not optimized_feasible:
            # Inward margins belong to original response coordinates, not the
            # internally rescaled LP rows. Preserve the compiler's scale policy.
            lo, hi = inward_response_bounds(self.lower, self.upper)
            term_scale = np.asarray([term["scale"] for term in self.compiled["terms"]])
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                lo, hi = solver_bounds(lo * term_scale, hi * term_scale)
            result = minimize(
                objective,
                lp.x,
                jac=jac,
                method="SLSQP",
                constraints=[LinearConstraint(A, lo, hi)],
                options={"maxiter": self.max_iterations, "ftol": 1e-12},
            )
            accepted = acceptable(result.x)
            solver.append(
                {
                    "success": bool(result.success),
                    "status": int(result.status),
                    "iterations": int(result.nit),
                    "inward_retry": True,
                    "accepted_original_conditions": accepted,
                }
            )
            if accepted:
                feasible.append((objective(result.x), result.x.copy(), bool(result.success), "inward_optimized"))
                optimized_feasible = True
        event.update(
            solver=solver,
            feasible_seed_count=sum(item[3] == "feasible_seed" for item in feasible),
            optimized_candidate_accepted=optimized_feasible,
        )
        if not feasible:
            event["status"] = "no_numerically_feasible_solution"
            return None, event
        _, gamma, converged, origin = min(feasible, key=lambda item: (item[0], not item[2]))
        intercept, c = unpack(gamma)
        residual = self.y - (intercept + self.raw_x[:, ids] @ c)
        mse = float(np.mean(residual**2))
        event.update(
            status="feasible",
            mse=mse,
            optimizer_converged=converged,
            solution_origin=origin,
            optimized_candidate_accepted=optimized_feasible,
        )
        return dict(
            indices=ids.tolist(),
            coefficients=c.tolist(),
            intercept=intercept,
            term_count=len(ids),
            mse=mse,
            optimizer_converged=converged,
            residual=residual,
            solution_origin=origin,
        ), event

    def choose(self, combinations):
        best = None
        for ids in combinations:
            result = self.solve(ids)
            if result is not None and (best is None or result["mse"] < best["mse"]):
                best = result
        if best is None:
            return None
        self.reg.residual = torch.as_tensor(best["residual"], dtype=self.reg.y.dtype, device=self.reg.device).reshape(
            1, -1
        )
        self.models.append({k: v for k, v in best.items() if k != "residual"})
        return best


def higher(reg, combinations):
    best = reg.response_search.choose(row for batch in combinations for row in batch.detach().cpu().tolist())
    if best is None:
        return None
    c = torch.tensor(best["coefficients"], dtype=reg.y.dtype, device=reg.device).reshape(1, -1)
    terms = [f"{coef:.17g}*{reg.names[i]}" for i, coef in zip(best["indices"], best["coefficients"], strict=True)]
    total = float(torch.sum(reg.y_centered**2))
    r2 = 1 - best["mse"] * len(reg.y) / total if total > 0 else float("nan")
    return best["mse"] ** 0.5, terms, best["intercept"], c, r2


def fit(reg):
    response = reg.response_search
    response.prepare(reg)
    # Explicit constrained-SIS extension: fit ALL 1-term SIS candidates, not just
    # unconstrained correlation winner. Native multivariate SIS screening follows.
    reg.sis_features = min(reg.sis_features, reg.x.shape[1])
    count = reg.dimension * reg.sis_features
    reg.indices = torch.arange(1, count + 1, device=reg.device).reshape(count, 1)
    scores = abs(reg.y_centered.reshape(1, -1) @ reg.x_standardized)
    scores[torch.isnan(scores)] = 0
    ids = torch.topk(scores, k=reg.sis_features).indices.T
    padded = torch.cat([ids, torch.full((count - len(ids), 1), float("nan"), device=reg.device)])
    reg.indices = torch.cat([reg.indices, padded], dim=1)
    # If first-order feasible set is empty, keep centered-y screening residual;
    # do not stop: two-term structures can be feasible when no one-term is.
    reg.residual = reg.y_centered.reshape(1, -1).clone()
    response.choose(ids.detach().cpu().tolist())
    for iteration in range(2, reg.dimension + 1):
        reg.higher_dimension(iteration)  # patched only at native LS selection site
    reg.portable_models_ = response.models
    reg.response_summary_ = {"subset_counts": dict(response.counts), "failure_examples": response.failure_examples}
    if not response.models:
        raise ValueError("No feasible model in explored SIS combinations")
    equations = [
        " + ".join(
            [f"{c:.17g}*{reg.names[i]}" for i, c in zip(m["indices"], m["coefficients"], strict=True)]
            + [f"{m['intercept']:.17g}"]
        )
        for m in response.models
    ]
    last = response.models[-1]
    total = float(torch.sum(reg.y_centered**2))
    r2 = 1 - last["mse"] * len(reg.y) / total if total > 0 else float("nan")
    return last["mse"] ** 0.5, equations[-1], r2, equations


def instrument(source):
    """Add two hooks after the pinned budget patch, preserving the default path."""
    replacements = [
        ("node_budget=None):", "node_budget=None,response_search=None):"),
        (
            "        self.node_budget = node_budget",
            "        self.response_search = response_search\n        self.node_budget = node_budget",
        ),
        (
            "    def regressor_fit(self):",
            "    def regressor_fit(self):\n        if self.response_search is not None:\n            from ml_platform_symbolic.engines.torchsisso_response import fit\n            return fit(self)",
        ),
    ]
    for before, after in replacements:
        if source.count(before) != 1:
            raise ValueError("Pinned constrained-SIS patch context differs")
        source = source.replace(before, after)
    marker = "        selected = least_squares_subset(self, combinations_generated)"
    if source.count(marker) != 1:
        raise ValueError("Pinned constrained-SIS solve boundary differs")
    pos = source.index(marker)
    source = (
        source[:pos]
        + "        if self.response_search is not None:\n            from ml_platform_symbolic.engines.torchsisso_response import higher\n            return higher(self, combinations_generated)\n\n"
        + source[pos:]
    )
    return source
