"""Presentation of saved equations. No evaluation, simplification or refitting.

The AST and parameter table remain authoritative. Public-coordinate expressions
substitute only frozen affine maps; coefficients keep their working meanings.
"""

from copy import deepcopy

from .data import public_unit
from .expression_graph import expanded_equation
from .expressions import inspect_equation
from .operators import operand_guard
from .parameters import parameter_table
from .units import quantity_role


def latex_name(value):
    """Treat arbitrary labels as text, never as executable TeX commands."""
    escapes = {
        "\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "_": r"\_",
        "%": r"\%", "&": r"\&", "#": r"\#", "$": r"\$",
        "^": r"\textasciicircum{}", "~": r"\textasciitilde{}",
    }
    return r"\text{" + "".join(escapes.get(char, char) for char in str(value)) + "}"


def _number(value, format):
    text = repr(value)
    if format == "latex" and "e" in text.lower():
        mantissa, exponent = text.lower().split("e")
        return mantissa + r"\times 10^{" + str(int(exponent)) + "}"
    return text


def _text_name(value):
    return value if value.isidentifier() else "input[" + repr(value) + "]"


def condition_text(condition, *, source=False):
    """Render saved guard fields; no evaluation, proof or threshold conversion."""
    formula = condition.get("source_formula") if source else None
    formula = formula or condition.get("formula") or "operand"
    value = "(" + formula + ")"
    relation, lower, upper = (condition.get(key) for key in ("relation", "lower", "upper"))
    if relation == "finite":
        return "finite" + value
    if relation == "nonzero":
        return value + " != " + repr(lower)
    if relation in {"closed", "open"}:
        sign = " <= " if relation == "closed" else " < "
        return ((repr(lower) + sign) if lower is not None else "") + value + ((sign + repr(upper)) if upper is not None else "")
    return "Condition not recorded for " + value


def _domain_condition_rows(equation, variables, coordinates):
    """Typeset the original operator/explicit guards in one declared coordinate."""
    from .data import value_digest

    equation = expanded_equation(equation)
    fingerprint = value_digest(equation)
    rows, stack = [], [(equation["ast"], [])]
    while stack:
        node, path = stack.pop()
        args = node.get("args", [])
        stack.extend(reversed([(arg, [*path, index]) for index, arg in enumerate(args)]))
        guard = operand_guard(node)
        if guard is not None:
            index, relation, lower, upper = guard
            operand = node if index is None else args[index]
            rows.append({"kind": "operator_guard", "formula": _format_tree({**equation, "ast": operand}, variables, "display"),
                         "relation": relation, "lower": lower, "upper": upper, "coordinates": coordinates,
                         "operand_ast": deepcopy(operand), "ast_path": path if index is None else [*path, index],
                         "equation_sha256": fingerprint})
    for index, guard in enumerate(equation.get("guards", [])):
        if guard["relation"] != "quantity":
            rows.append({**deepcopy(guard), "kind": "declared_guard", "coordinates": coordinates,
                         "operand_ast": deepcopy(guard["expression"]), "ast_path": ["guards", index, "expression"],
                         "equation_sha256": fingerprint,
                         "formula": _format_tree({**equation, "ast": guard["expression"]}, variables, "display")})
    for row in rows:
        row["text"] = condition_text(row)
    return rows


def format_equation(equation, variables, *, format="text", parameter_names=True, variable_expressions=None):
    """Render a validated AST without algebraic changes; do not parse display text."""
    if format not in {"text", "latex", "display"}:
        raise ValueError("Equation format must be text, latex or display")
    inspect_equation(equation, variables)
    return _format_tree(expanded_equation(equation), variables, format, parameter_names, variable_expressions)


def _format_tree(equation, variables, format, parameter_names=True, variable_expressions=None):
    names = {v["id"]: _text_name(v["column"]) if format != "latex" else latex_name(v["column"]) for v in variables}
    names.update(variable_expressions or {})

    def display(node):
        # Minimal parentheses preserve the stored operation tree, including
        # right-nested operations. No cancellation or coefficient rounding.
        if "var" in node:
            return names[node["var"]], 100
        if "const" in node:
            return repr(node["const"]), 100 if node["const"] >= 0 else 25
        if "param" in node:
            if parameter_names:
                return "\u03b8[" + node["param"] + "]", 100
            value = equation["parameters"][node["param"]]["value"]
            return repr(value), 100 if value >= 0 else 25
        op = node["op"]
        args = [display(child) for child in node["args"]]
        signs = {"add": ("+", 10), "sub": ("-", 10), "mul": ("*", 20), "div": ("/", 20),
                 "pow_int": ("^", 30)}
        if op in signs:
            sign, precedence = signs[op]
            left, right = args
            a = "(" + left[0] + ")" if left[1] < precedence or (op == "pow_int" and left[1] == precedence) else left[0]
            b = "(" + right[0] + ")" if right[1] <= precedence else right[0]
            return f"{a} {sign} {b}", precedence
        if op == "neg":
            value, precedence = args[0]
            return "-" + ("(" + value + ")" if precedence <= 25 else value), 25
        return f"{op}({', '.join(arg[0] for arg in args)})", 100

    if format == "display":
        return display(equation["ast"])[0]

    def visit(node):
        if "var" in node:
            return names[node["var"]]
        if "const" in node:
            return _number(node["const"], format)
        if "param" in node:
            if not parameter_names:
                return _number(equation["parameters"][node["param"]]["value"], format)
            return ("coef[" + repr(node["param"]) + "]" if format == "text" else
                    r"\theta_{" + latex_name(node["param"]) + "}")
        args = [visit(child) for child in node["args"]]
        op = node["op"]
        if format == "text":
            if op == "pow_int":
                return f"(({args[0]}) ** ({args[1]}))"
            signs = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
            return (f"({args[0]} {signs[op]} {args[1]})" if op in signs else
                    f"{op}({', '.join(args)})")
        if op in {"add", "sub", "mul"}:
            sign = {"add": "+", "sub": "-", "mul": r"\cdot"}[op]
            return r"\left(" + args[0] + " " + sign + " " + args[1] + r"\right)"
        if op == "div":
            return r"\frac{" + args[0] + "}{" + args[1] + "}"
        if op == "pow_int":
            return r"\left(" + args[0] + r"\right)^{" + args[1] + "}"
        if op == "neg":
            return r"-\left(" + args[0] + r"\right)"
        if op == "abs":
            return r"\left|" + args[0] + r"\right|"
        if op == "sqrt":
            return r"\sqrt{" + args[0] + "}"
        # Keep pow/rootn explicit: a mathematical fractional-power glyph could
        # suggest a signed rational root which numpy.power does not implement.
        return r"\operatorname{" + op + r"}\left(" + ", ".join(args) + r"\right)"

    return visit(equation["ast"])


def original_equation(equation, context, *, residual=False, format="text", parameter_names=True):
    """Render the same frozen-coordinate AST used for numerical node accounting."""
    from .coordinates import source_equation

    if equation is None:
        return None
    public, variables = source_equation(equation, context, residual=residual)
    expression = format_equation(public, variables, format=format, parameter_names=parameter_names)
    return _label_source(expression, context, residual, format)


def _label_source(expression, context, residual, format):
    if residual:
        return expression + " = 0"
    target = context["target"]
    unit = public_unit(context, target) or "unknown"
    label = (f"{target['column']} [{unit}]" if format != "latex" else
             latex_name(target["column"]) + r"\;[" + latex_name(unit) + "]")
    return label + " = " + expression


def _fixed_normalizations(equation, variables):
    """Recognize saved Train-centering/scaling operands from AST and provenance."""
    parameters = equation["parameters"]
    variable_by_id = {v["id"]: v for v in variables}
    found = {}

    def visit(node):
        args = node.get("args", [])
        for child in args:
            visit(child)
        if node.get("op") != "div" or args[0].get("op") != "sub":
            return
        variable, center = args[0]["args"]
        names = (center.get("param"), args[1].get("param"))
        items = [parameters.get(name, {}) for name in names]
        if "var" not in variable or not all(
            p.get("origin") == "train_normalization" and not p["trainable"] and not p.get("tied_to")
            for p in items
        ):
            return
        definition = variable_by_id[variable["var"]]
        found[(variable["var"], *names)] = dict(
            working_input=definition["column"], center_parameter=names[0], center=items[0]["value"],
            center_role=quantity_role(definition), center_unit=items[0].get("unit"),
            scale_parameter=names[1], scale=items[1]["value"], scale_unit=items[1].get("unit"),
            formula=_format_tree({**equation, "ast": node}, variables, "display"),
        )

    visit(equation["ast"])
    return list(found.values())


def _readable_equation(equation, variables, context, *, coordinates, residual=False, output_symbol="y"):
    """Display aliases and bounded subexpression lines; never alter the saved AST."""
    symbols = []
    names = {}
    for variable in variables:
        target = variable["id"] in {"target", "source_target"}
        symbol = latex_name(variable["column"])
        names[variable["id"]] = symbol
        symbols.append(dict(symbol=variable["column"], symbol_latex=symbol,
                            kind="target" if target else "input", id=variable["id"],
                            name=variable["column"], unit=variable.get("unit")))
    if not residual and output_symbol == "y":
        target = context["target"]
        symbols.append(dict(symbol=target["column"], symbol_latex=latex_name(target["column"]), kind="target", id="target", name=target["column"],
                            unit=public_unit(context, target) if coordinates == "public" else target.get("unit")))
    parameters = parameter_table(equation)
    used_parameters = set()
    pending = [equation["ast"], *(guard["expression"] for guard in equation.get("guards", []) if guard["relation"] != "quantity")]
    while pending:
        node = pending.pop()
        if "param" in node:
            used_parameters.add(node["param"])
        pending.extend(node.get("args", []))
    numeric = all(equation["parameters"][name].get("value") is not None for name in used_parameters)
    aliases = {parameter["name"]: latex_name(parameter["name"]) for parameter in parameters}
    symbols.extend(dict(symbol=parameter["name"], symbol_latex=aliases[parameter["name"]],
                        kind="parameter", id=parameter["name"], **parameter)
                   for index, parameter in enumerate(parameters, 1))

    definitions, subexpressions = [], {}
    line_limit = 180
    argument_roles = {"div": ("numerator", "denominator"), "pow": ("base", "exponent"),
                      "pow_int": ("base", "exponent"), "rootn": ("radicand", "root index"),
                      **dict.fromkeys(("add", "sub", "mul"), ("left operand", "right operand"))}

    def number(value, approximate):
        shown = format(value, ".6g") if approximate else repr(value)
        if "e" in shown.lower():
            mantissa, exponent = shown.lower().split("e")
            return mantissa + r"\times 10^{" + str(int(exponent)) + "}"
        return shown

    precedence = {"add": 1, "sub": 1, "mul": 2, "neg": 3, "pow": 4, "pow_int": 4}

    def parenthesize(text):
        return r"\left(" + text + r"\right)"

    def operation(op, args, ranks):
        rank = precedence.get(op, 5)
        if op in {"add", "sub", "mul"}:
            sign = {"add": "+", "sub": "-", "mul": r"\cdot"}[op]
            left = parenthesize(args[0]) if ranks[0] < rank else args[0]
            # Retain right nesting at equal precedence. For example, a + (b + c)
            # is distinct from (a + b) + c in the frozen floating evaluation.
            right = parenthesize(args[1]) if ranks[1] <= rank or args[1].startswith("-") else args[1]
            return left + " " + sign + " " + right
        if op == "div":
            return r"\frac{" + args[0] + "}{" + args[1] + "}"
        if op in {"pow", "pow_int"}:
            base = parenthesize(args[0]) if ranks[0] <= rank or args[0].startswith(r"\frac{") else args[0]
            return base + "^{" + args[1] + "}"
        if op == "neg":
            return "-" + (parenthesize(args[0]) if ranks[0] <= rank else args[0])
        if op == "abs":
            return r"\left|" + args[0] + r"\right|"
        if op == "sqrt":
            return r"\sqrt{" + args[0] + "}"
        return r"\operatorname{" + op + r"}\left(" + ", ".join(args) + r"\right)"

    def atom(symbolic, approximate):
        def rank(text):
            if r"\times 10^{" in text:
                return 2
            return 3 if text.startswith("-") else 5

        return (symbolic, approximate), (rank(symbolic), rank(approximate))

    def define(texts, path, parent_operator):
        index = path[-1]
        position = len(definitions) + 1
        symbol = rf"s_{{{position}}}"
        roles = argument_roles.get(parent_operator)
        definitions.append(tuple(symbol + " = " + text for text in texts))
        subexpressions[path] = dict(symbol=f"s{position}", ast_path=list(path), parent_operator=parent_operator,
                                    argument_role=roles[index] if roles else f"argument {index + 1}")
        return atom(symbol, symbol)

    def render(op, children):
        return tuple(operation(op, [text[index] for text, _ in children], [rank[index] for _, rank in children])
                     for index in (0, 1))

    def visit(node, path=(), parent_operator=None):
        if "var" in node:
            name = names[node["var"]]
            return atom(name, name)
        if "const" in node:
            return atom(number(node["const"], False), number(node["const"], True))
        if "param" in node:
            name = aliases[node["param"]]
            value = equation["parameters"][node["param"]].get("value")
            return atom(name, number(value, True) if value is not None else name)
        op = node["op"]
        children = [visit(child, (*path, index), op) for index, child in enumerate(node["args"])]
        texts = render(op, children)
        # Both views use exactly the same display subtrees and names. No
        # repeated subtree is merged and no operation or domain hole cancels.
        if max(map(len, texts)) > line_limit:
            if path:
                return define(texts, path, parent_operator)
            # Keep the outer operation visible in the main equation. Move
            # its widest operands to definitions only as needed to fit.
            root_operands = (i for i in range(len(children)) if (i,) not in subexpressions)
            for index in sorted(root_operands, key=lambda i: max(map(len, children[i][0])), reverse=True):
                child_texts, _ = children[index]
                children[index] = define(child_texts, (index,), op)
                texts = render(op, children)
                if max(map(len, texts)) <= line_limit:
                    break
        rank = precedence.get(op, 5)
        return texts, (rank, rank)

    expressions, _ = visit(equation["ast"])
    symbolic, approximate = (
        [(expressions[index] + relation + "0") if residual else ((latex_name(context["target"]["column"]) if output_symbol == "y" else output_symbol) + relation + expressions[index]),
         *(definition[index] for definition in definitions)]
        for index, relation in ((0, " = "), (1, r" \simeq "))
    )
    return dict(coordinates=coordinates, symbolic_latex=symbolic[0], approximate_latex=approximate[0] if numeric else None,
                symbolic_lines=symbolic, approximate_lines=approximate if numeric else [], symbols=symbols, precision=6,
                subexpressions=list(subexpressions.values()),
                numeric_status="available" if numeric else "missing coefficient values",
                notes=["Display symbols map one-to-one to the saved names and units; tied coefficients remain tied.",
                       "Numeric view is rounded to six significant digits for reading only; never use it for prediction.",
                       "s_i names identify subexpressions in the displayed equation; their paths index its coordinate-expanded AST."])


def equation_outputs(equation, context, *, residual=False, n_nodes=None, declaration=False, include_parts=True):
    """Data-only renderings plus the original AST and coefficient identities."""
    from .coordinates import source_equation, source_formula
    from .expressions import inspect_formula

    inspect = inspect_formula if declaration else inspect_equation
    source = source_formula if declaration else source_equation
    if equation is None:
        return None
    variables = [{**v, "column": v["column"] + "_work"} for v in context["variables"]]
    if residual:
        variables.append({**context["target"], "id": "target", "column": context["target"]["column"] + "_work"})
    stats = inspect(equation, variables)
    working = expanded_equation(equation)
    public, public_variables = source(equation, context, residual=residual)
    public_stats = inspect(public, public_variables)
    public = expanded_equation(public)
    public_formats = {
        key: _label_source(_format_tree(public, public_variables, key), context, residual, key)
        for key in ("text", "latex", "display")
    }
    if n_nodes is None:
        n_nodes = public_stats["n_nodes"]
    active = [v["column"] for v in public_variables if v["id"] in public_stats["variables"]]
    readable = _readable_equation(public, public_variables, context, coordinates="public", residual=residual)
    working_conditions = _domain_condition_rows(working, variables, "working")
    public_conditions = _domain_condition_rows(public, public_variables, "public")
    parameters = parameter_table(equation)
    suffix = " = 0" if residual else ""
    notes = [
        "Display only; no simplification, fitting, coefficient conversion or model selection.",
        "Common real-domain validity requires every intermediate and result to be finite; domain holes remain.",
        "Coefficient values/units refer to the stored working equation; unknown units are not dimensionless.",
        "coef['name'] / theta_name denote coefficients, distinct from input and target column names.",
    ]
    if "rootn" in stats["operators"]:
        notes.append("rootn(x,n): sign(x)*abs(x)**(1/n) for odd integer n; x**(1/n) for even n. n is fixed and nonzero.")
    if stats["operators"] & {"pow", "pow_int"}:
        notes.append("pow uses real numpy.power; pow_int retains its fixed integer exponent. No cancellation of domain holes.")
    from .equation_evaluation.backends.interpretation import describe_parts

    parts = []
    for index, part in enumerate(describe_parts(equation, variables, context["target"]) if include_parts else (), 1):
        # Parts keep working-output quantities. Only their INPUT coordinates are
        # substituted; a public target origin must never be assigned per part.
        part_public, part_variables = source_formula(part["equation"], context, residual=True)
        plain_symbol = {"numerator": "N", "denominator": "D"}.get(part["role"], f"A{index}")
        symbol = plain_symbol if plain_symbol in {"N", "D"} else rf"A_{{{index}}}"
        used = inspect_formula(part_public, part_variables)["variables"]
        part_variables = [v for v in part_variables if v["id"] not in {"target", "source_target"} or v["id"] in used]
        display = _readable_equation(part_public, part_variables, context, coordinates="working", output_symbol=symbol)
        display["symbols"].append({"symbol": plain_symbol, "symbol_latex": symbol, "kind": "part_quantity",
                                   "id": part["id"], "name": "working part quantity", "unit": part.get("unit")})
        display["symbolic_lines"][0] = display["symbolic_lines"][0].replace("y = ", symbol + " = ", 1)
        if display["approximate_lines"]:
            display["approximate_lines"][0] = display["approximate_lines"][0].replace(r"y \simeq ", symbol + r" \simeq ", 1)
        display["exact_text"] = _format_tree(part_public, part_variables, "text")
        parts.append({**part, "symbol": plain_symbol, "symbol_latex": symbol,
                      "public_formula": _format_tree(part_public, part_variables, "display"),
                      "display_coordinates": "public inputs; working part quantity", "readable": display})
    readable["parts"] = parts
    if parts and all(part["role"] == "additive_term" for part in parts):
        readable["part_assembly_latex"] = r"F_{\mathrm{work}} = " + " + ".join(part["symbol_latex"] for part in parts)
    elif [part["role"] for part in parts] == ["numerator", "denominator"]:
        readable["part_assembly_latex"] = r"F_{\mathrm{work}} = \frac{N}{D}"
    return dict(
        equation=deepcopy(equation),
        n_nodes=n_nodes,
        working_n_nodes=stats["n_nodes"],
        complexity_scope="expanded source-coordinate AST",
        text=_format_tree(working, variables, "text") + suffix,
        latex=_format_tree(working, variables, "latex") + suffix,
        public_text=public_formats["text"],
        public_latex=public_formats["latex"],
        display_text=_format_tree(working, variables, "display") + suffix,
        public_display_text=public_formats["display"],
        parameters=parameters,
        fixed_normalizations=_fixed_normalizations(working, variables),
        active_inputs=active,
        domain_conditions=list(dict.fromkeys(row["text"] for row in working_conditions)),
        public_domain_conditions=list(dict.fromkeys(row["text"] for row in public_conditions)),
        domain_condition_rows=[*working_conditions, *public_conditions],
        arithmetic=stats["arithmetic"],
        operators=sorted(stats["operators"]),
        semantic_notes=notes,
        readable={**readable, "exact_text": public_formats["text"]},
    )


def equation_rows(view, *, report_reference=None):
    """All stored AST components, including zero-mass and residual views."""
    rows = []
    records = None
    conditions = [row for section in view.get("sections", []) for table in section.get("tables", [])
                  if table["id"] == "subject_conditions" for row in table["rows"]]

    def add(card, component, item, *, member=None, item_path=()):
        nonlocal records
        output = item.get("equation_output")
        row = dict(candidate_id=card["id"], method=card.get("method"), kind=card["kind"],
                   state_role=card.get("state_role"), prediction_available=card.get("prediction_available"),
                   component=component, member_index=member, member_id=item.get("id") if member is not None else None,
                   weight=item.get("weight") if member is not None else None,
                   coefficient_unit_inference=deepcopy(item.get("coefficient_unit_inference",
                                                                card.get("coefficient_unit_inference"))),
                   eligible=card.get("eligible"), reason=card.get("reason"), variant=card.get("variant"),
                   subject=deepcopy(card.get("subject")), execution_view=deepcopy(card.get("execution_view")),
                   uncertainty_scope=deepcopy(card.get("uncertainty_scope")),
                   subject_conditions=deepcopy([row for row in conditions
                       if row["subject_id"] == card["id"] or card["id"] in row.get("associated_subject_ids", [])]),
                   prediction_unavailable_reason=(card.get("residual") or {}).get("prediction_unavailable_reason"),
                   native_result=deepcopy(card.get("native_result")))
        for key in ("declared_domains", "native_admission", "numerical_availability", "native_state", "mathematical_state",
                    "native_fidelity", "discovery_origin", "discovery_parent", "discovery_parent_subject_id",
                    "discovery_fit", "domain_certificate"):
            if key in card:
                row[key] = deepcopy(card[key])
        if card.get("native_result") and view.get("hypotheses") is not None:
            from .hypothesis_storage import unpack_hypotheses
            from .profile_evidence import native_output_evidence

            if records is None:
                records = unpack_hypotheses(view["hypotheses"])
            index = card.get("record_index")
            if type(index) is not int or not 0 <= index < len(records):
                raise ValueError("Native equation output requires its saved hypothesis record")
            # A failed call can have a run record without any returned model.
            # Its retained payload is already projected above; only an actual
            # returned output has an individual original/check closure.
            if records[index].get("native_output_id"):
                evidence = native_output_evidence(records[index])
                if report_reference is None:
                    row["native_result"] = {**row["native_result"], **evidence}
                else:
                    from .data import value_digest

                    row["native_result"]["original_evidence_ref"] = {**report_reference,
                        "reader": "native_output_evidence(unpack_hypotheses(read_report_document(output, path=['hypotheses']))[record_index])",
                        "record_index": index, "record_sha256": view["hypotheses"]["records"][index]["sha256"],
                        "value_sha256": value_digest(evidence)}
                    if output is None:
                        # A record without a mathematical equation still needs
                        # its actual native formula/coefficients in plain text.
                        row["native_result"]["original_model"] = deepcopy(evidence["output"]["native"])
        if output is not None:
            row.update(deepcopy({key: value for key, value in output.items()
                                if report_reference is None or key != "readable"}), display_status="stored AST")
            if report_reference is not None and "readable" in output:
                from .data import value_digest

                row["readable_ref"] = {**report_reference, "reader": "load_report_view",
                    "view_path": ["subjects", card_positions[card["id"]], *item_path, "equation_output", "readable"],
                    "subject_id": card["id"], "value_sha256": value_digest(output["readable"])}
        else:
            if component in {"prediction", "ensemble_member", "implicit_residual"}:
                raise ValueError("Saved equation component is missing its AST output")
            row.update(text=None, public_text=None, latex=None,
                       public_latex=None, parameters=[], equation=None,
                       arithmetic=None, operators=None,
                       display_status="nonportable native execution record; no executable equation" if card["kind"] == "native_result" else "portable equation unavailable",
                       semantic_notes=["No portable equation is available for this native output view."])
        if card["kind"] == "ensemble":
            row["semantic_notes"].append(
                "Native ensemble members/weights retain the saved execution_view and uncertainty scope; "
                "weights are not inferred probabilities of physical mechanisms. No single formula is invented."
            )
        rows.append(row)

    card_positions = {card["id"]: index for index, card in enumerate(view["subjects"])}
    for card in view["subjects"]:
        if card["kind"] == "ensemble":
            for index, member in enumerate(card.get("members", [])):
                add(card, "ensemble_member", member, member=member.get("index", index), item_path=("members", index))
            if not card.get("members"):
                add(card, "ensemble", card)
        elif card["kind"] == "implicit":
            add(card, "implicit_residual", card.get("residual") or {}, item_path=("residual",))
            # Residual parameters do not describe the predictor's coefficients.
            add(card, "implicit_predictor", {**card, "parameters": []})
        else:
            add(card, "prediction" if card["kind"] == "explicit" else "native_result", card)
    return rows



def template_rows(template):
    """Named saved structure only; never infer physical terms or change coordinates."""
    if not template:
        return []
    common = {"coordinates": template.get("coordinates"), "status": template.get("status")}
    if template.get("status") != "computed":
        return [{**common, "section": "status", "reason": template.get("reason") or "not recorded"}]
    rows = [{**common, "section": "declared_outer", "name": "relation",
             "formula": template.get("declared_formula"), "knowledge": template.get("knowledge"),
             "description": template.get("interpretation_limit")}]
    for section, key in (("declared_component", "components"), ("fitted_slot", "slots"),
                         ("dependent_parameter", "dependent_parameters")):
        rows.extend({**common, **deepcopy(item), "section": section} for item in template.get(key, []))
    if template.get("sharing"):
        rows.append({**common, "section": "sharing", "name": "slot_calls", "description": template["sharing"]})
    return rows


def template_lines(template):
    """Readable full-precision structure for the equation text export."""
    rows = template_rows(template)
    if not rows:
        return []
    if template.get("status") != "computed":
        return ["Template readout: " + str(template.get("status") or "not recorded"),
                "Reason: " + str(template.get("reason") or "not recorded")]
    lines = ["Declared structure and fitted slots", "Coordinates: " + str(template.get("coordinates") or "not recorded")]
    for row in rows:
        label = row["section"].replace("_", " ") + ": " + str(row.get("name", ""))
        if row.get("arguments") is not None:
            label += "(" + ", ".join(f"{a['name']} [{a.get('unit') or 'unit unknown'}]" for a in row["arguments"]) + ")"
        lines.append(label + (" = " + str(row["formula"]) if row.get("formula") is not None else ""))
        if row.get("declared_formula"):
            lines.append("  Declared: " + row["declared_formula"])
        if row.get("unit") is not None:
            lines.append("  Unit: " + str(row["unit"]))
        if "value" in row:
            lines.append("  Saved value: " + repr(row["value"]))
        for parameter in row.get("parameters", []):
            lines.append(f"  {parameter['name']} = {parameter.get('value')!r}; role={parameter.get('role', 'not recorded')}; "
                         f"unit={parameter.get('unit') or 'unknown'}; tied_to={parameter.get('tied_to')}")
        if row.get("knowledge") is not None:
            lines.append("  Declared knowledge: " + str(row["knowledge"]))
        if row.get("description"):
            lines.append("  " + str(row["description"]))
    return lines
