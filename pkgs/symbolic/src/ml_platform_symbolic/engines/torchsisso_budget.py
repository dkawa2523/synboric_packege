"""Pinned TorchSISSO source budgets and bounded-memory native subset solves."""

import hashlib
import itertools
import math
from dataclasses import dataclass
from pathlib import Path

# A resource target for simultaneous solve tensors, never a candidate budget.
# A single full-row solve can exceed it; LAPACK workspaces and the feature bank
# are separate allocations. All combinations retain their original order.
SOLVE_BATCH_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True)
class NodeBudget:
    max_nodes: int
    descriptor_cost: object

    def __post_init__(self):
        if type(self.max_nodes) is not int or self.max_nodes < 1:
            raise ValueError("max_nodes must be a positive integer")

    def costs(self, names):
        costs = [self.descriptor_cost(name) for name in names]
        if any(type(x) is not int or x < 1 for x in costs):
            raise ValueError("descriptor costs must be positive integers")
        return costs

    def admissible(self, indices, costs):
        return 1 + sum(costs[int(i)] + 3 for i in indices) <= self.max_nodes


def prepare(regressor):
    budget = regressor.node_budget
    if budget is None:
        return
    costs = budget.costs(regressor.names)
    keep = [i for i in range(len(costs)) if budget.admissible([i], costs)]
    if not keep:
        raise ValueError("No descriptor fits affine output node budget before fitting")
    regressor.x = regressor.x[:, keep]
    regressor.names = [regressor.names[i] for i in keep]
    regressor.node_costs = [costs[i] for i in keep]
    if hasattr(budget, "select"):
        budget.select(keep)
    regressor.dimension = min(regressor.dimension, (budget.max_nodes - 1) // (min(regressor.node_costs) + 3))
    regressor.node_budget_events = []


def combination_batches(regressor, indices, term_count):
    """Yield the exact torch.combinations order without its full meshgrid/tensor.

    Repeated values are intentional: native SIS can repeat descriptor indices.
    itertools chooses input positions, just as torch.combinations does.
    """
    import torch

    item_bytes = max(regressor.y.element_size(), regressor.x_standardized.element_size())
    per_candidate = max(1, len(regressor.y)) * item_bytes * (2 * term_count + 6)
    batch_size = max(1, min(256, SOLVE_BATCH_BYTES // per_candidate))
    combinations = itertools.combinations(indices.detach().cpu().tolist(), term_count)
    budget = regressor.node_budget
    event = {"proposed": 0, "feasible": 0}
    if budget is not None:
        regressor.node_budget_events.append(event)
    while rows := list(itertools.islice(combinations, batch_size)):
        event["proposed"] += len(rows)
        if budget is not None:
            rows = [row for row in rows if budget.admissible(row, regressor.node_costs)]
        event["feasible"] += len(rows)
        if rows:
            yield torch.tensor(rows, dtype=indices.dtype, device=indices.device)


def least_squares_subset(regressor, batches):
    """Run the pinned native batch LS arithmetic, retaining only its global min.

    No normal-equation approximation, row sampling or per-batch screening is
    introduced. Strict improvement preserves the first tie; a NaN follows
    torch.min's first-NaN rule rather than being silently discarded.
    """
    import torch

    best = None
    best_value = None
    for combinations in batches:
        y = regressor.y_centered.unsqueeze(1).repeat(len(combinations), 1, 1).to(regressor.device)
        columns = regressor.x_standardized.T[combinations.tolist(), :]
        design = columns.permute(0, 2, 1)
        solution, _, _, _ = torch.linalg.lstsq(design, y)
        predicted = torch.matmul(design, solution)
        residuals = y - predicted
        square = torch.square(residuals)
        mean = torch.mean(square, dim=1, keepdim=True)
        value, index = torch.min(mean, dim=0)
        current = float(value)
        if (
            best is None
            or (math.isnan(current) and not math.isnan(best_value))
            or (not math.isnan(best_value) and current < best_value)
        ):
            best_value = current
            best = (torch.squeeze(combinations[index]).clone(), torch.squeeze(solution[index]).unsqueeze(1).clone())
        # Do not retain a previous batch while allocating the following one.
        del y, columns, design, solution, predicted, residuals, square, mean
    return best


HASHES = {
    "Regressor.py": "a14560c8cea5d001914bf13986ba6f629a68ccb36f974db2f3d89d49992f7a63",
    "Regressor_dimension.py": "cc0ea1b83c11f250a74f9910e49f94e8ac86f586ab04a994500cacc5b73df07d",
}


def patch_source(data, filename):
    if hashlib.sha256(data).hexdigest() != HASHES[filename]:
        raise ValueError("Unreviewed TorchSISSO native source")
    s = data.decode()
    replacements = [
        (
            "class Regressor:",
            "class Regressor:\n    symbolic_handoff_budget_version = 1\n    symbolic_handoff_batches_version = 1",
        ),
        ("use_gpu=False):", "use_gpu=False,node_budget=None):"),
        ("        self.device = device", "        self.node_budget = node_budget\n        self.device = device"),
        (
            "        # Transform the features into standardized format",
            "        from ml_platform_symbolic.engines.torchsisso_budget import prepare\n        prepare(self)\n\n        # Transform the features into standardized format",
        ),
        (
            "                rmse,terms,intercept,coefs,r2 = self.higher_dimension(i)",
            "                result = self.higher_dimension(i)\n                if result is None:\n                    break\n                rmse,terms,intercept,coefs,r2 = result",
        ),
    ]
    for before, after in replacements:
        if s.count(before) != 1:
            raise ValueError("Pinned TorchSISSO budget patch context differs")
        s = s.replace(before, after)
    start = "        combinations_generated = torch.combinations(comb1,(int(self.indices.shape[1])-1))"
    end = "        indices_min  = torch.squeeze(combinations_generated[min_index])"
    if s.count(start) != 1 or s.count(end) != 1:
        raise ValueError("Pinned TorchSISSO batched solve context differs")
    first, last = s.index(start), s.index(end) + len(end)
    s = (
        s[:first]
        + (
            "        from ml_platform_symbolic.engines.torchsisso_budget import combination_batches, least_squares_subset\n"
            "        combinations_generated = combination_batches(self, comb1, int(self.indices.shape[1])-1)\n"
            "        selected = least_squares_subset(self, combinations_generated)\n"
            "        if selected is None:\n"
            "            return None\n"
            "        indices_min, coefs_min = selected"
        )
        + s[last:]
    )
    from .torchsisso_response import instrument as response_instrument

    s = response_instrument(s)
    if filename == "Regressor.py":
        from ml_platform_symbolic.engines.torchsisso_precision import instrument

        s = instrument(s)
    compile(s, filename, "exec")
    return s.encode()


def patch_package(directory):
    from ml_platform_symbolic.engines.torchsisso_precision import instrument

    plans = []
    for name in HASHES:
        path = Path(directory) / name
        current = path.read_bytes()
        original = current
        if hashlib.sha256(current).hexdigest() != HASHES[name]:
            saved = path.with_suffix(".py.original")
            if not saved.exists():
                raise ValueError("Unrecognized native source; original source unavailable")
            original = saved.read_bytes()
            expected = instrument(original.decode()).encode() if name == "Regressor.py" else original
            updated = patch_source(original, name)
            if current not in (expected, updated):
                raise ValueError("Native source differs from approved instrumentation")
        updated = patch_source(original, name)
        plans.append((path, original, updated))
    for path, original, updated in plans:
        saved = path.with_suffix(".py.original")
        if not saved.exists():
            saved.write_bytes(original)
        path.write_bytes(updated)
        print(path.name, hashlib.sha256(updated).hexdigest())


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--package-dir", required=True)
    args = p.parse_args()
    patch_package(args.package_dir)
