"""Pinned scalar-prefix grammar and source-expression completion budget.

No coefficient fitting, physical-unit validation, or response-condition guarantee.
"""
import math
import re


class PrefixMask:
    def __init__(
        self, env, max_nodes=None, *, local_max_nodes=None, variable_costs=None,
        output_cost=0, supported_operators=None,
    ):
        self.output_cost = output_cost
        self.max_nodes = max_nodes
        self.local_max_nodes = local_max_nodes
        self.variable_costs = variable_costs or {}
        self.tokens = env.equation_word2id
        self.reverse = {index: token for token, index in self.tokens.items()}
        if env.float_encoder.mantissa_len != 1:
            raise ValueError("Pinned equation decoder only supports one mantissa token")
        operators = env.equation_encoder.all_operators
        self.actions = {}
        for token, index in self.tokens.items():
            if operators.get(token, 0) > 0 and (supported_operators is None or token in supported_operators):
                cost = 2 if token in {"inv", "pow2", "pow3"} else 1
                self.actions[index] = ("expr", operators[token], cost, cost)
            elif re.fullmatch(r"x_\d+", token):
                if token in self.variable_costs:
                    self.actions[index] = ("expr", 0, 5, self.variable_costs[token])
                elif variable_costs is None:
                    self.actions[index] = ("expr", 0, 5, 5)
            elif token in {"+", "-"}:
                self.actions[index] = ("sign", 0, 1, 1)
            elif re.fullmatch(r"N\d+", token):
                self.actions[index] = ("mantissa", 0, 0, 0)
            elif re.fullmatch(r"E-?\d+", token):
                self.actions[index] = ("exponent", 0, 0, 0)
            else:
                try:
                    value = float(token)
                except ValueError:
                    continue
                if math.isfinite(value):
                    self.actions[index] = ("expr", 0, 1, 1)
        self.groups = {}
        for index, action in self.actions.items():
            self.groups.setdefault(action, []).append(index)
        self.rows = 0
        self.masked_choices = 0

    def step(self, state, index):
        pending, phase, local, source = state
        action = self.actions.get(index)
        if action is None:
            return None
        kind, arity, local_weight, source_weight = action
        if phase:
            if phase == 2 and kind == "mantissa":
                return pending, 1, local, source
            if phase == 1 and kind == "exponent":
                return pending, 0, local, source
            return None
        if pending == 0:
            return None
        if kind == "sign":
            return pending - 1, 2, local + local_weight, source + source_weight
        if kind == "expr":
            return pending - 1 + arity, 0, local + local_weight, source + source_weight
        return None

    def __call__(self, prefixes, logits, remaining):
        if prefixes is None or remaining is None:
            raise ValueError("Prefix-aware decoder hook required")
        result = logits.clone()
        prefixes = prefixes.tolist()
        eos = self.tokens["<EOS>"]
        for row, prefix in enumerate(prefixes):
            state = (1, 0, 0, self.output_cost)
            finished = False
            if not prefix or prefix[0] != eos:
                raise ValueError("Expected native BOS/EOS prefix")
            for index in prefix[1:]:
                if finished:
                    if self.reverse[index] != "<PAD>":
                        raise ValueError("Nonpadding token after EOS")
                    continue
                if index == eos:
                    if state[:2] != (0, 0):
                        raise ValueError("Premature EOS in native expression")
                    finished = True
                    continue
                state = self.step(state, index)
                if state is None:
                    raise ValueError("Invalid native scalar-prefix state")
            if finished or state[:2] == (0, 0):
                if not math.isfinite(float(logits[row, eos])):
                    raise ValueError("EOS unavailable")
                result[row, :] = -float("inf")
                result[row, eos] = logits[row, eos]
                continue
            allowed = []
            # Use only leaves still allowed by operator/variable masks.
            finite = logits[row].isfinite().tolist()
            available = {action: [i for i in indices if finite[i]] for action, indices in self.groups.items()}
            available = {action: indices for action, indices in available.items() if indices}
            # One-token literals cost (1, 1); every normalized variable
            # costs (5, >=5). The same minimum leaf fits both coordinates.
            leaves = [action[2:] for action in available if action[0] == "expr" and action[1] == 0]
            local_leaf, source_leaf = min(leaves, default=(0, 0))
            kinds = {action[0] for action in available}
            float_available = {"sign", "mantissa", "exponent"} <= kinds
            for indices in available.values():
                next_state = self.step(state, indices[0])
                if next_state is None:
                    continue
                pending, phase, local, source = next_state
                if phase == 2 and not {"mantissa", "exponent"} <= kinds:
                    continue
                if phase == 1 and "exponent" not in kinds:
                    continue
                for floats in range(pending + 1):
                    singles = pending - floats
                    if (floats and not float_available) or (singles and not leaves):
                        continue
                    needed_tokens = phase + 3 * floats + singles + 1
                    needed_local = local + floats + local_leaf * singles
                    needed_source = source + floats + source_leaf * singles
                    if (needed_tokens <= remaining - 1
                            and (self.max_nodes is None or needed_source <= self.max_nodes)
                            and (self.local_max_nodes is None or needed_local <= self.local_max_nodes)):
                        allowed.extend(indices)
                        break
            if not allowed:
                raise ValueError("No grammar completion fits remaining token/node budget")
            mask = result[row].new_full(result[row].shape, -float("inf"))
            mask[allowed] = result[row, allowed]
            result[row] = mask
        self.masked_choices += int((logits.isfinite() & ~result.isfinite()).sum().item())
        self.rows += len(prefixes)
        return result
