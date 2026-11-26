"""Data-only local subexpression references; no algebraic rewrite or fitted values."""

import json
from copy import deepcopy
from math import isfinite
from sys import float_info

# Parsing/execution safeguards, NOT the user's scientific complexity constraint.
MAX_STORED_NODES = 4096
MAX_EXPANDED_NODES = 65536
MAX_DEPTH = 128


def validate_structure_patterns(patterns, columns):
    """Check bounded ordered patterns against the original public column names."""
    from .operators import ARITY

    if not isinstance(patterns, list) or not 1 <= len(patterns) <= 64:
        raise ValueError("structure_patterns needs 1..64 named declarations")
    ids, labels = set(), set()
    for spec in patterns:
        if not isinstance(spec, dict) or not {"id", "pattern"} <= set(spec) <= {"id", "label", "where", "pattern"}:
            raise ValueError("A structure pattern needs id and pattern, with optional label and where")
        identifier, label, where = spec["id"], spec.get("label", spec["id"]), spec.get("where", "subtree")
        if not isinstance(identifier, str) or not identifier.isidentifier() or identifier in ids:
            raise ValueError("Structure pattern IDs must be unique identifiers")
        if not isinstance(label, str) or not label.strip() or len(label) > 100 or label in labels:
            raise ValueError("Structure pattern labels must be unique, nonempty and at most 100 characters")
        if where not in ("root", "subtree"):
            raise ValueError("Structure pattern where must be root or subtree")
        ids.add(identifier)
        labels.add(label)
        bindings, pending, count = {}, [(spec["pattern"], 1)], 0
        while pending:
            node, depth = pending.pop()
            count += 1
            if not isinstance(node, dict) or count > 256 or depth > 32:
                raise ValueError("Structure patterns support up to 256 nodes and depth 32")
            if set(node) == {"var"} and isinstance(node["var"], str) and node["var"] in columns:
                continue
            if set(node) == {"const"}:
                number = node["const"]
                if type(number) in (int, float) and abs(number) <= float_info.max and isfinite(number):
                    continue
            if set(node) in ({"wildcard"}, {"coefficient"}):
                kind, name = next(iter(node.items()))
                if not isinstance(name, str) or not name.isidentifier() or bindings.setdefault(name, kind) != kind:
                    raise ValueError("A structure wildcard name must be an identifier with one binding type")
                continue
            if (set(node) == {"op", "args"} and isinstance(node["op"], str) and node["op"] in ARITY
                    and isinstance(node["args"], list) and len(node["args"]) == ARITY[node["op"]]):
                pending.extend((child, depth + 1) for child in reversed(node["args"]))
                continue
            raise ValueError("Structure patterns use declared public variables, finite literals, coefficients, wildcards and known operators with their original arity")


def structure_pattern_results(patterns, components, reason=None):
    """Find the first exact value-tree witness in each available prediction component."""
    def children(node, path):
        yield node, path
        for index, child in enumerate(node.get("args", [])):
            yield from children(child, (*path, index))

    def match(pattern, node, names, path, bindings):
        if "op" in pattern:
            return pattern["op"] == node.get("op") and all(
                match(part, child, names, (*path, index), bindings)
                for index, (part, child) in enumerate(zip(pattern["args"], node["args"], strict=True)))
        if "var" in pattern:
            return "var" in node and names[node["var"]] == pattern["var"]
        if "const" in pattern:
            return "const" in node and node["const"] == pattern["const"]
        kind, name = next(iter(pattern.items()))
        if kind == "coefficient" and not ("param" in node or "const" in node):
            return False
        first, _ = bindings.setdefault(name, (node, path))
        return first == node

    results = []
    for spec in patterns:
        matches = []
        for index, (tree, names) in enumerate(components):
            nodes = children(tree, ()) if spec.get("where", "subtree") == "subtree" else [(tree, ())]
            for node, path in nodes:
                bindings = {}
                if match(spec["pattern"], node, names, path, bindings):
                    matches.append({"equation_index": index, "ast_path": list(path),
                                    "bindings": {name: list(location) for name, (_, location) in bindings.items()}})
                    break
        results.append({"pattern_id": spec["id"], "label": spec.get("label", spec["id"]),
                        "present": bool(matches) if reason is None else None, "matches": matches, "reason": reason})
    return results


def validate_structure_pattern_evidence(result, patterns):
    """Verify saved request correspondence, witness paths and the three cell states."""
    expected = [(spec["id"], spec.get("label", spec["id"])) for spec in patterns]
    if result.get("options", {}).get("structure_patterns", []) != patterns:
        raise ValueError("Saved structure declarations differ from the original request")

    def path(value):
        return isinstance(value, list) and all(type(index) is int and index >= 0 for index in value)

    for item in result["results"]:
        evidence = item.get("public_structure", {})
        if not isinstance(evidence, dict):
            raise ValueError("Saved public structure evidence must be an object")
        cells = evidence.get("patterns", [])
        if (not isinstance(cells, list) or any(not isinstance(cell, dict) for cell in cells)
                or [(cell.get("pattern_id"), cell.get("label")) for cell in cells] != expected):
            raise ValueError("Saved structure cells differ from the declared features")
        for cell in cells:
            present, matches = cell.get("present"), cell.get("matches")
            reason = cell.get("reason")
            if ("present" not in cell or not isinstance(matches, list)
                    or (present is None and (matches or not reason or evidence.get("status") != "unavailable"))
                    or (present is not None and (type(present) is not bool or present != bool(matches) or reason is not None
                                                or evidence.get("status") != "ok"))):
                raise ValueError("Invalid saved structure cell or status")
            component_count = len(evidence.get("components", ()))
            indices = set()
            for witness in matches:
                if not isinstance(witness, dict):
                    raise ValueError("Invalid saved structure witness location")
                index, root, bindings = (witness.get(key) for key in ("equation_index", "ast_path", "bindings"))
                if (type(index) is not int or not 0 <= index < component_count or index in indices or not path(root)
                        or not isinstance(bindings, dict)
                        or any(not path(location) or location[:len(root)] != root for location in bindings.values())):
                    raise ValueError("Invalid saved structure witness location")
                indices.add(index)


def polynomial_node(features, terms):
    """Sparse monomials over explicit feature expressions; coefficients retain AST identity."""
    used = sorted({index for term in terms for index, _ in term["powers"]})
    remap = {index: position for position, index in enumerate(used)}
    result = deepcopy(terms)
    for term in result:
        term["powers"] = [[remap[index], power] for index, power in term["powers"]]
    return {"poly": result, "args": [deepcopy(features[index]) for index in used]}


def polynomial_tree(node):
    """The scientific primitive-operator view, without factoring/cancellation."""
    if (
        set(node) != {"poly", "args"}
        or not isinstance(node["poly"], list)
        or not 1 <= len(node["poly"]) <= MAX_STORED_NODES
    ):
        raise ValueError("Invalid bounded sparse polynomial")
    features = node["args"]
    if not isinstance(features, list) or len(features) > MAX_STORED_NODES:
        raise ValueError("Invalid polynomial feature array")
    pieces = []
    all_used = set()
    for term in node["poly"]:
        if (
            not isinstance(term, dict)
            or set(term) != {"coefficient", "powers"}
            or not isinstance(term["coefficient"], dict)
            or set(term["coefficient"]) not in ({"const"}, {"param"})
        ):
            raise ValueError("Polynomial coefficients must be fixed literals or identified parameters")
        if not isinstance(term["powers"], list):
            raise ValueError("Invalid sparse monomial powers")
        seen = set()
        piece = dict(term["coefficient"])
        for pair in term["powers"]:
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or any(type(v) is not int for v in pair)
                or not 0 <= pair[0] < len(features)
                or pair[0] in seen
                or not 1 <= pair[1] <= 8
            ):
                raise ValueError("Sparse monomial needs distinct feature indices and fixed powers1..8")
            seen.add(pair[0])
            all_used.add(pair[0])
            for _ in range(pair[1]):
                piece = {"op": "mul", "args": [piece, features[pair[0]]]}
        pieces.append(piece)
    if all_used != set(range(len(features))):
        raise ValueError("Polynomial features must be used in its explicit monomials")
    root = pieces[0]
    for piece in pieces[1:]:
        root = {"op": "add", "args": [root, piece]}
    return root


def expanded_equation(equation):
    """Bounded tree view for analyses that do not execute a shared graph."""
    definitions = equation.get("definitions", {})
    if not isinstance(definitions, dict) or len(definitions) > MAX_STORED_NODES:
        raise ValueError("Invalid local expression definitions")
    count = 0
    used = set()

    def visit(node, active, depth):
        nonlocal count
        count += 1
        if count > MAX_EXPANDED_NODES or depth > MAX_DEPTH or not isinstance(node, dict):
            raise ValueError("Expression exceeds bounded expansion/depth resources")
        if "ref" in node:
            name = node["ref"]
            if set(node) != {"ref"} or not isinstance(name, str) or name not in definitions or name in active:
                raise ValueError("Unknown or cyclic local expression reference")
            used.add(name)
            return visit(definitions[name], active | {name}, depth + 1)
        if "poly" in node:
            return visit(polynomial_tree(node), active, depth)
        return (
            {**node, "args": [visit(child, active, depth + 1) for child in node["args"]]}
            if "args" in node
            else dict(node)
        )

    for name in definitions:
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError("Local expression names must be identifiers")
    ast = visit(equation["ast"], set(), 1)
    guards = [{**guard, "expression": visit(guard["expression"], set(), 1)}
              for guard in equation.get("guards", [])]
    if used != set(definitions):
        raise ValueError("Unused local expression definitions are not accepted")
    return {key: deepcopy(value) for key, value in equation.items() if key != "definitions"} | {
        "ast": ast, **({"guards": guards} if "guards" in equation else {}),
    }


def compact_equation(equation):
    """Share identical operator subtrees, preserving order/holes/parameter identity."""
    from collections import Counter

    expanded_equation(equation)  # Bounded validation before sharing; preserve basis blocks.
    if equation.get("definitions") or equation.get("guards"):
        return deepcopy(equation)
    source = deepcopy(equation)
    occurrences = Counter()

    def key(node):
        return json.dumps(node, sort_keys=True, separators=(",", ":"), allow_nan=False)

    def count(node):
        if "op" in node or "poly" in node:
            occurrences[key(node)] += 1
        for child in node.get("args", []):
            count(child)

    count(source["ast"])
    definitions, names = {}, {}

    def visit(node):
        identity = key(node)
        if ("op" in node or "poly" in node) and occurrences[identity] > 1:
            if identity not in names:
                value = {**node, "args": [visit(child) for child in node["args"]]}
                name = f"s{len(definitions)}"
                definitions[name] = value
                names[identity] = name
            return {"ref": names[identity]}
        return {**node, "args": [visit(child) for child in node["args"]]} if "args" in node else dict(node)

    ast = visit(source["ast"])
    return {**source, "schema_version": 3, "ast": ast, "definitions": definitions}
