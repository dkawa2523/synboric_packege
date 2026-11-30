"""Scoped exact-real comparisons and bounded properties, never Float predictions.

The inputs here are already resolved SymPy expressions with original operator
guards. Failure to prove a statement is an unknown result, not its negation.
"""

from fractions import Fraction
from itertools import chain, islice, product


def rational(value):
    import sympy as sp

    if isinstance(value, sp.Rational):
        return value
    return sp.Rational(Fraction(value))


def exact_zero(expression):
    """Targeted identities only. A nonzero returned form is not a refutation."""
    import sympy as sp
    from sympy.polys.polyerrors import PolynomialError

    operations = []
    for name in ("cancel", "trigsimp"):
        try:
            expression = getattr(sp, name)(expression)
            operations.append(name)
        except (ValueError, TypeError, NotImplementedError, PolynomialError):
            continue
        if expression == 0:
            return True, operations
    return None, operations


def guard_relation(guard, operand):
    import sympy as sp

    kind = guard["relation"]
    if kind == "quantity":
        return sp.true
    if kind == "nonzero":
        return sp.Ne(operand, 0)
    if kind == "finite":
        if (operand.is_real is False or operand.is_finite is False
                or operand in (sp.nan, sp.zoo, sp.oo, -sp.oo)):
            return sp.false
        return sp.true if operand.is_real is True and operand.is_finite is True else None
    if kind not in {"open", "closed"}:
        return None
    conditions = []
    for side in ("lower", "upper"):
        bound = guard.get(side)
        if bound is not None:
            difference = operand - rational(bound) if side == "lower" else rational(bound) - operand
            conditions.append(difference > 0 if kind == "open" else difference >= 0)
    return sp.And(*conditions)


def noninteger_powers(expression):
    """Power nodes needing positive-base evidence, unlike fixed integer powers."""
    import sympy as sp

    return [node for node in sp.preorder_traversal(expression)
            if isinstance(node, sp.Pow) and node.exp.is_Integer is not True]


def real_domain(expression, symbol, guards, interval):
    """Real operator domain, including powers before symbolic cancellation.

    The saved AST's ordinary ``pow`` has a different real domain from SymPy's
    rational-root convention. Its negative-base integer-exponent fibers must
    also survive even when they do not form a continuous interval. Continuity
    and differentiability are separate questions owned by their callers.
    """
    import sympy as sp
    from sympy.calculus.util import continuous_domain

    def region(condition):
        if condition is sp.true:
            return sp.S.Reals
        if condition is sp.false:
            return sp.S.EmptySet
        if condition.free_symbols - {symbol}:
            return sp.ConditionSet(symbol, condition, sp.S.Reals)
        if condition.func == sp.And:
            return sp.Intersection(*(region(child) for child in condition.args))
        if condition.func == sp.Or:
            return sp.Union(*(region(child) for child in condition.args))
        if condition.func == sp.Not:
            return sp.S.Reals - region(condition.args[0])
        if isinstance(condition, sp.Equality):
            return sp.solveset(condition.lhs-condition.rhs, symbol, domain=sp.S.Reals)
        if isinstance(condition, sp.Unequality):
            return sp.S.Reals - sp.solveset(condition.lhs-condition.rhs, symbol, domain=sp.S.Reals)
        if not getattr(condition, "is_Relational", False):
            return sp.ConditionSet(symbol, condition, sp.S.Reals)
        try:
            return sp.solve_univariate_inequality(condition, symbol, relational=False)
        except (ValueError, TypeError, NotImplementedError):
            return sp.ConditionSet(symbol, condition, sp.S.Reals)

    def power_domain(value):
        result = sp.S.Reals
        for power in sp.preorder_traversal(value):
            if not isinstance(power, sp.Pow):
                continue
            base, exponent = power.args
            if exponent.is_integer is True:
                condition = sp.Or(sp.Ne(base, 0), exponent >= 0)
                result &= region(condition)
            else:
                # Positive bases support every finite real exponent. Zero and
                # negative bases have different, explicitly retained fibers.
                positive = region(base > 0)
                zero = region(sp.Eq(base, 0)) & region(exponent >= 0)
                negative = (region(base < 0) & region(sp.Contains(exponent, sp.S.Integers))
                            if exponent.is_integer is not False else sp.S.EmptySet)
                result &= positive | zero | negative
        return result

    def defined(value):
        if not value.free_symbols:
            return sp.S.Reals if value.is_real is True and value.is_finite is True else sp.S.EmptySet
        if value.is_Symbol:
            return sp.S.Reals
        if isinstance(value, sp.Piecewise):
            preceding = sp.false
            branches = []
            for part, condition in value.args:
                branches.append(region(sp.And(sp.Not(preceding), condition)) & defined(part))
                preceding = sp.Or(preceding, condition)
            return sp.Union(*branches)
        children = sp.Intersection(*(defined(arg) for arg in value.args))
        if isinstance(value, sp.Pow):
            return children & power_domain(value)
        if value.func in {sp.Add, sp.Mul, sp.exp, sp.sin, sp.cos, sp.atan,
                          sp.sinh, sp.cosh, sp.tanh, sp.asinh, sp.Abs, sp.sign}:
            return children
        operand = value.args[0]
        if value.func == sp.log:
            return children & region(operand > 0)
        if value.func == sp.tan:
            return children & region(sp.Ne(sp.cos(operand), 0))
        if value.func in {sp.asin, sp.acos}:
            return children & region(sp.And(operand >= -1, operand <= 1))
        if value.func == sp.acosh:
            return children & region(operand >= 1)
        if value.func == sp.atanh:
            return children & region(sp.And(operand > -1, operand < 1))
        # Nonportable symbolic derivatives/functions are not silently treated
        # as everywhere defined. The established domain may remain unresolved.
        return children & continuous_domain(value, symbol, sp.S.Reals)

    domain = interval
    for guard, operand in guards:
        if guard["relation"] == "quantity":
            continue
        relation = guard_relation(guard, operand)
        if relation is sp.false:
            return sp.S.EmptySet
        if not operand.free_symbols and (operand.is_finite is not True or operand.is_real is not True):
            return sp.S.EmptySet
        domain &= defined(operand)
        if guard["relation"] == "nonzero":
            if operand.free_symbols - {symbol}:
                domain &= region(sp.Ne(operand, 0))
            else:
                domain -= sp.solveset(operand, symbol, domain=domain)
        elif guard["relation"] in {"closed", "open"}:
            domain &= region(relation)
    return domain & defined(expression)


def root_cases(expression, symbol, domain, coefficient_box):
    """Exact coefficient cases where generic polynomial roots lose degree.

    Linear/quadratic cases are constructed directly. A parameter-independent
    factor may use the ordinary solver. Other coefficient-dependent problems
    retain their original ConditionSet instead of claiming generic completeness.
    """
    import sympy as sp
    from sympy.core.relational import Relational
    from sympy.polys.polyerrors import PolynomialError

    def decided(condition):
        if condition in (sp.true, sp.false):
            return condition
        if condition.func in (sp.And, sp.Or):
            return condition.func(*(decided(child) for child in condition.args))
        if isinstance(condition, Relational):
            try:
                low, high = _enclosure(condition.lhs - condition.rhs, coefficient_box, [0])
                if condition.func == sp.Eq:
                    return sp.true if low == high == 0 else sp.false if high < 0 or low > 0 else condition
                if condition.func == sp.Ne:
                    return sp.false if low == high == 0 else sp.true if high < 0 or low > 0 else condition
            except _Unresolved:
                pass
        return condition

    cases = []
    def add(condition, roots):
        condition = decided(condition)
        if condition is not sp.false:
            cases.append({"condition": condition, "roots": roots})

    independent, dependent = sp.factor_terms(expression).as_independent(symbol, as_Add=False)
    if independent != 1 and not (dependent.free_symbols - {symbol}):
        add(sp.Eq(independent, 0), domain)
        add(sp.Ne(independent, 0), sp.solveset(dependent, symbol, domain=domain))
    else:
        try:
            polynomial = sp.Poly(expression, symbol)
        except PolynomialError:
            polynomial = None
        if polynomial is None or polynomial.degree() > 2:
            roots = sp.ConditionSet(symbol, sp.Eq(expression, 0), domain)
            return roots, [], False
        coefficients = polynomial.all_coeffs() if not polynomial.is_zero else []
        degree = len(coefficients) - 1
        previous = []
        for index, coefficient in enumerate(coefficients):
            current_degree = degree - index
            condition = sp.And(*previous, sp.Ne(coefficient, 0))
            if current_degree == 0:
                add(condition, sp.S.EmptySet)
            elif current_degree == 1:
                add(condition, sp.FiniteSet(-coefficients[-1] / coefficient) & domain)
            else:
                a, b, c = coefficients
                discriminant = b ** 2 - 4 * a * c
                add(sp.And(condition, discriminant >= 0),
                    sp.FiniteSet((-b-sp.sqrt(discriminant))/(2*a), (-b+sp.sqrt(discriminant))/(2*a)) & domain)
                add(sp.And(condition, discriminant < 0), sp.S.EmptySet)
            previous.append(sp.Eq(coefficient, 0))
        add(sp.And(*previous), domain)
    value = sp.Union(*(sp.ConditionSet(symbol, item["condition"], item["roots"]) for item in cases))
    complete = all(not item["roots"].has(sp.ConditionSet) for item in cases)
    return value, cases, complete


def response_approach(symbol, point, *, side, guards, interval, include_point=False):
    """Exact one/two-sided admissible paths shared by quantities and boundaries."""
    import sympy as sp
    from sympy.core.function import PoleError

    if side not in {"both", "right", "left"}:
        raise ValueError("A real approach needs an explicit side")
    if not isinstance(interval, sp.Interval):
        raise ValueError("The declared applicability has no nontrivial approach interval")
    epsilon = sp.Dummy("approach", positive=True, finite=True)
    conditions = []

    def add(guard, operand):
        relation = guard_relation(guard, operand)
        if relation is sp.false:
            raise ValueError("Response quantity violates an original/domain condition")
        if relation is not sp.true:
            conditions.append(({key: value for key, value in guard.items()
                                if key in {"relation", "lower", "upper"}}, operand))

    def leading(operand, relation):
        if operand == 0:
            if relation == "closed":
                return
            raise ValueError("Requested side has no admissible approach under original guards")
        try:
            term = operand.as_leading_term(epsilon, cdir=1)
            coefficient, power = term.as_coeff_exponent(epsilon)
        except (ValueError, TypeError, NotImplementedError, PoleError) as error:
            raise ValueError("The requested real approach cannot be established symbolically") from error
        if epsilon in coefficient.free_symbols or power.is_Rational is not True:
            raise ValueError("The requested real approach has an unresolved leading term")
        # epsilon is positive, so every real rational power is positive. For a
        # closed guard, a strictly positive leading coefficient is sufficient;
        # its zero fiber remains explicitly outside this compiled branch.
        add({"relation": "nonzero" if relation == "nonzero" else "open",
             "lower": 0., "upper": None}, coefficient)

    operand_guards = list(guards)
    if interval.start != -sp.oo:
        operand_guards.append(({"relation": "closed", "lower": 0., "upper": None}, symbol - interval.start))
    if interval.end != sp.oo:
        operand_guards.append(({"relation": "closed", "lower": 0., "upper": None}, interval.end - symbol))
    if include_point:
        for guard, operand in operand_guards:
            if guard["relation"] != "quantity":
                add(guard, operand.subs(symbol, point))

    locations = []
    for direction in (("right", "left") if side == "both" else (side,)):
        sign = 1 if direction == "right" else -1
        if point in (sp.oo, -sp.oo):
            if direction != ("left" if point == sp.oo else "right"):
                raise ValueError("The side does not approach the declared infinite endpoint")
            location = (1 if point == sp.oo else -1) / epsilon
        else:
            location = point + sign * epsilon
        for guard, operand in operand_guards:
            if guard["relation"] == "quantity":
                continue
            along = operand.subs(symbol, location)
            if guard["relation"] == "nonzero":
                leading(along, "nonzero")
            elif guard["relation"] in {"closed", "open"}:
                for bound, lower in ((guard.get("lower"), True), (guard.get("upper"), False)):
                    if bound is not None:
                        leading(along - rational(bound) if lower else rational(bound) - along, guard["relation"])
            elif guard["relation"] == "finite":
                # A real leading result is insufficient: a smaller complex
                # term can remain. Certify each original power's local base
                # before substitution can turn it into a complex expression.
                for power in noninteger_powers(operand):
                    leading(power.base.subs(symbol, location), "open")
                    if power.exp.subs(symbol, location).is_real is False:
                        raise ValueError("A real power exponent is not established on the requested approach")
                if along.is_real is False:
                    raise ValueError("Real finiteness on the requested approach is not established")
                if along.is_real is not True or along.is_finite is not True:
                    # A real leading coefficient also records the exceptional
                    # parameter fibers of otherwise portable real powers.
                    term = along.as_leading_term(epsilon, cdir=1)
                    coefficient, power = term.as_coeff_exponent(epsilon)
                    if epsilon in coefficient.free_symbols or power.is_Rational is not True:
                        raise ValueError("Real finiteness on the requested approach is unresolved")
                    add({"relation": "finite"}, coefficient)
        locations.append((direction, location))
    return epsilon, locations, conditions


def response_values(expression, symbol, point, *, kind, side, guards, interval):
    """Raw exact one-sided responses and sufficient coefficient conditions.

    Each side uses a positive infinitesimal. Retained operand guards are checked
    before cancellation; a generic symbolic limit is never asserted at an
    exceptional coefficient value where its leading coefficient vanishes.
    The caller owns coefficient-family coverage and ordinary numeric execution.
    """
    import sympy as sp

    if kind not in {"derivative_at", "limit_at"} or side not in {"both", "right", "left"}:
        raise ValueError("Response quantity needs an explicit derivative/limit and side")
    if kind == "limit_at" and side == "both":
        raise ValueError("A limit quantity is explicitly one-sided")
    if kind == "derivative_at" and not point.is_finite:
        raise ValueError("A point derivative needs a finite point")
    center = expression.subs(symbol, point) if kind == "derivative_at" else None
    if center is not None and center.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
        raise ValueError("A point derivative requires the original finite point value")
    epsilon, locations, conditions = response_approach(symbol, point, side=side, guards=guards,
        interval=interval, include_point=kind == "derivative_at")
    values = []
    for direction, location in locations:
        sign = 1 if direction == "right" else -1
        along = expression.subs(symbol, location)
        target = (along - center) / (sign * epsilon) if kind == "derivative_at" else along
        try:
            value = sp.limit(target, epsilon, 0, dir="+")
        except (ValueError, TypeError, NotImplementedError) as error:
            raise ValueError("Response quantity has an unresolved symbolic limit") from error
        values.append(value)
    return values, conditions


def response_functional(expression, symbol, point, *, kind, side, guards, interval):
    """A finite scalar quantity from the shared exact difference-quotient owner."""
    import sympy as sp

    values, conditions = response_values(expression, symbol, point, kind=kind, side=side, guards=guards, interval=interval)
    if any(value.has(sp.Limit, sp.Derivative, sp.AccumBounds, sp.nan, sp.zoo, sp.oo, -sp.oo) for value in values):
        raise ValueError("The requested response quantity is not an established unique finite value")
    if len(values) == 2 and exact_zero(values[0] - values[1])[0] is not True:
        raise ValueError("The two one-sided difference quotients do not establish the same derivative")
    return values[0], conditions


def classical_derivative(expression, symbol, order, *, domain, guards, interval, known_domain=None):
    """Differentiate finite elementary branches and verify their point joins.

    A formal/distributional derivative is not a differentiability certificate.
    Only open elementary smooth branches and exact finite difference quotients
    contribute to the classical domain. Unsupported decompositions stay unknown.
    """
    import sympy as sp

    analytic = {sp.exp, sp.log, sp.sin, sp.cos, sp.tan, sp.asin, sp.acos, sp.atan,
                sp.sinh, sp.cosh, sp.tanh, sp.asinh, sp.acosh, sp.atanh}
    known_domain = domain if known_domain is None else known_domain
    candidates, initial_issues = set(), []

    def intervals(region):
        if region is sp.S.EmptySet or isinstance(region, sp.FiniteSet):
            return []
        if isinstance(region, sp.Interval):
            return [region]
        if isinstance(region, sp.Union):
            return [part for child in region.args for part in intervals(child)]
        raise ValueError("The branch domain is not an established finite union of intervals")

    def boundaries(region):
        if isinstance(region, sp.Interval):
            candidates.update(point for point in (region.start, region.end) if point.is_finite is True)
        elif isinstance(region, sp.FiniteSet):
            candidates.update(region)
        elif isinstance(region, sp.Union):
            for child in region.args:
                boundaries(child)

    def smooth_parts(value, region):
        critical = []
        for node in sp.preorder_traversal(value):
            if isinstance(node, sp.Function) and node.func not in analytic:
                raise ValueError("An elementary analytic branch was not established: " + str(node.func))
            if isinstance(node, sp.Pow) and not (node.exp.is_Integer and node.exp >= 0):
                critical.append(node.base)
            if node.func in {sp.asin, sp.acos}:
                critical.extend((node.args[0] - 1, node.args[0] + 1))
            elif node.func == sp.acosh:
                critical.append(node.args[0] - 1)
        regular = real_domain(value, symbol, [], region).interior
        for power in noninteger_powers(value):
            positive = sp.solve_univariate_inequality(power.base > 0, symbol, relational=False)
            regular &= positive
        for operand in critical:
            exceptional = sp.solveset(operand, symbol, domain=regular)
            if not isinstance(exceptional, (sp.FiniteSet, type(sp.S.EmptySet))):
                raise ValueError("An analytic branch's exceptional set is not established finite")
            candidates.update(exceptional)
            regular -= exceptional
        derivative = sp.diff(value, symbol)
        regular = real_domain(derivative, symbol, [], regular).interior
        boundaries(region - regular)
        return [(derivative, part) for part in intervals(regular)]

    def function(branches, points):
        pieces = [(value, sp.Eq(symbol, point)) for point, value in sorted(points.items(), key=lambda item: sp.default_sort_key(item[0]))]
        pieces.extend((value, region.as_relational(symbol)) for value, region in branches)
        return sp.Piecewise(*pieces, (sp.nan, True)) if pieces else sp.nan

    powers = noninteger_powers(expression)
    if powers:
        # The operator domain already retains negative integer-exponent
        # fibers. Certify open positive-base branches and checked zero-base
        # points without expanding a domain by dropping original pow guards.
        possible = domain
        try:
            for power in powers:
                known_domain &= sp.solve_univariate_inequality(power.base > 0, symbol, relational=False)
                zeros = sp.solveset(power.base, symbol, domain=possible)
                if isinstance(zeros, sp.FiniteSet):
                    candidates.update(zeros)
                    for point in zeros:
                        if _defined_at(expression, guards, {symbol: point}):
                            known_domain |= sp.FiniteSet(point)
        except (ValueError, TypeError, NotImplementedError) as error:
            known_domain = sp.S.EmptySet
            initial_issues.append({"domain": possible, "reason": "Positive real power branches remain unresolved: " + str(error)})
        domain = possible
    boundaries(domain)
    try:
        folded = sp.piecewise_fold(expression.rewrite(sp.Piecewise))
        pairs = folded.as_expr_set_pairs(domain=known_domain) if isinstance(folded, sp.Piecewise) else [(folded, known_domain)]
        branches = []
        for value, region in pairs:
            boundaries(region)
            branches.extend((value, part) for part in intervals(region))
    except (ValueError, TypeError, NotImplementedError) as error:
        branches = []
        initial_issues.append({"domain": domain, "reason": str(error)})
    previous, previous_domain, previous_excluded = expression, known_domain, sp.S.EmptySet
    steps = []
    for degree in range(1, order + 1):
        next_branches, point_values, checks, issues = [], {}, [], list(initial_issues)
        for value, region in branches:
            boundaries(region)
            try:
                next_branches.extend(smooth_parts(value, region))
            except (ValueError, TypeError, NotImplementedError) as error:
                issues.append({"domain": region, "reason": str(error)})
        established = sp.Union(*(region for _, region in next_branches))
        excluded = previous_excluded
        for point in sorted(candidates, key=sp.default_sort_key):
            if domain.contains(point) is not sp.true or established.contains(point) is sp.true:
                continue
            check = {"point": point, "order": degree}
            try:
                # An unresolved coefficient fiber need not prevent checking a
                # proved local branch or an original applicability endpoint.
                interior = interval.interior.contains(point)
                if interior is not sp.false:
                    interior = known_domain.interior.contains(point)
                    if interior is not sp.true:
                        interior = domain.interior.contains(point)
            except (ValueError, TypeError, NotImplementedError):
                interior = None
            if interior is sp.false:
                check.update(outcome="excluded", reason="A two-sided classical derivative requires an interior point of the original domain")
                excluded |= sp.FiniteSet(point)
            elif interior is not sp.true:
                check.update(outcome="unknown", reason="A two-sided interior of the original domain is not established at this point")
            elif previous_excluded.contains(point) is sp.true:
                check.update(outcome="excluded", reason="The preceding classical derivative is proved undefined at this point")
            elif previous_domain.contains(point) is not sp.true:
                check.update(outcome="unknown", reason="The preceding classical derivative has not been established at this point")
            else:
                try:
                    right = next(((value, region) for value, region in branches
                                  if sp.And(region.start <= point, point < region.end) is sp.true), None)
                    left = next(((value, region) for value, region in branches
                                 if sp.And(region.start < point, point <= region.end) is sp.true), None)
                    if left is None or right is None:
                        raise ValueError("The preceding classical function has no established local branch on both sides")
                    # Only this proved local representative is used in a limit:
                    # each saved branch covers an actual one-sided neighborhood.
                    local = sp.Piecewise((previous.subs(symbol, point), sp.Eq(symbol, point)),
                                         (right[0], symbol > point), (left[0], True))
                    values, conditions = response_values(local, symbol, point, kind="derivative_at", side="both", guards=guards, interval=interval)
                    check["local_branches"] = [{"side": "left", "expression": left[0], "domain": left[1]},
                                               {"side": "right", "expression": right[0], "domain": right[1]}]
                    check.update(left=values[1], right=values[0], conditions=conditions)
                    if conditions or any(value.has(sp.Limit, sp.Derivative, sp.AccumBounds, sp.nan, sp.zoo) for value in values):
                        check.update(outcome="unknown", reason="The original-domain finite difference quotient is not established")
                    elif any(value in (sp.oo, -sp.oo) for value in values):
                        check.update(outcome="excluded", reason="An exact one-sided quotient is infinite; no finite classical derivative")
                        excluded |= sp.FiniteSet(point)
                    elif all(value.is_real is True and value.is_finite is True for value in values) and exact_zero(values[0] - values[1])[0] is True:
                        point_values[point] = values[0]
                        check.update(outcome="proved", value=values[0])
                        established |= sp.FiniteSet(point)
                    elif (values[0] - values[1]).is_zero is False:
                        check.update(outcome="excluded", reason="The exact finite one-sided quotients differ")
                        excluded |= sp.FiniteSet(point)
                    else:
                        check.update(outcome="unknown", reason="Equality of the one-sided finite quotients is unresolved")
                except (ValueError, TypeError, NotImplementedError) as error:
                    check.update(outcome="unknown", reason=str(error))
            checks.append(check)
        unknown = domain - established - excluded
        current = function(next_branches, point_values)
        steps.append({"order": degree, "expression": current, "domain": established, "excluded_domain": excluded,
                      "unknown_domain": unknown, "branches": [{"expression": value, "domain": region} for value, region in next_branches],
                      "point_checks": checks, "unresolved": issues})
        previous, previous_domain, previous_excluded = current, established, excluded
        branches = next_branches
    return {"order": order, "definition": "Finite two-sided classical derivatives on the original relation's interior; each higher order uses the preceding classical function and point values",
            "requested_domain": domain, "known_original_domain": known_domain, "input_realness_unproved": domain - known_domain,
            **steps[-1], "steps": steps,
            "basis": "Elementary analytic branches with positive-base evidence for noninteger powers and explicit critical sets; finite joins use exact one-sided difference quotients. Continuity alone is not a differentiability proof"}


def _points(box, limit=256):
    import sympy as sp

    values = []
    for low, high in box.values():
        candidates = [sp.S.Zero, sp.S.One, -sp.S.One]
        if low is not None and high is not None:
            candidates = [(low + high) / 2, low, high, *candidates]
        else:
            candidates = [*([] if low is None else [low, low + 1]),
                          *([] if high is None else [high, high - 1]), *candidates]
        values.append(list(dict.fromkeys(x for x in candidates
                                         if (low is None or x >= low) and (high is None or x <= high))))
    for point in islice(product(*values), limit):
        yield dict(zip(box, point, strict=True))


def _defined_at(expression, guards, point):
    import sympy as sp

    value = expression.subs(point)
    if value.is_real is not True or value.is_finite is not True:
        return False
    return all(guard["relation"] == "quantity"
               or guard_relation(guard, operand.subs(point)) is sp.true for guard, operand in guards)


def affine_substitutions(equalities, variables):
    """Solve exact affine equalities as a map from the original free coordinates."""
    import sympy as sp
    from sympy.solvers.solveset import NonlinearError

    if not equalities:
        return {}
    if not variables:
        return {} if all(exact_zero(value)[0] is True for value in equalities) else None
    if len(variables) > 24 or sum(sp.count_ops(value) for value in equalities) > 512:
        return None
    try:
        matrix, rhs = sp.linear_eq_to_matrix(equalities, variables)
        if any(value.is_Rational is not True for value in (*matrix, *rhs)):
            return None
        solutions = sp.linsolve((matrix, rhs), variables)
    except (NonlinearError, ValueError, TypeError, NotImplementedError):
        return None
    if not solutions:
        return None
    solution, = solutions
    return {symbol: value for symbol, value in zip(variables, solution, strict=True) if value != symbol}


def affine_property(expression, *, box, guards, premises, equalities, kind, relation, lower, upper, domain_policy):
    """Reduce a declared affine domain without forgetting its original feasible points."""
    import sympy as sp

    base = {"status": "unknown", "truth": None, "reason": "No exact affine domain certificate",
            "method": "Exact affine substitution and retained premise checks", "domain_policy": domain_policy}
    fixed = {symbol: lo for symbol, (lo, hi) in box.items() if lo is not None and lo == hi}
    axes = {symbol: limits for symbol, limits in box.items() if symbol not in fixed}
    equations = [row.xreplace(fixed) for row in equalities]
    if any(row.is_Rational and row != 0 for row in equations):
        return {**base, "status": "inapplicable", "reason": "The affine input domain is empty"}
    solved = affine_substitutions(equations, list(axes))
    if solved is None:
        return base
    substitutions = {**fixed, **solved}
    axes = {symbol: limits for symbol, limits in axes.items() if symbol not in solved}
    domain = [*premises, *(({"relation": "closed", "lower": lo, "upper": hi}, symbol)
                            for symbol, (lo, hi) in box.items() if symbol in solved and (lo is not None or hi is not None))]
    remaining = []
    for guard, operand in domain:
        reduced = sp.expand(operand.xreplace(substitutions))
        if not reduced.free_symbols:
            membership = guard_relation(guard, reduced)
            if membership is sp.false:
                return {**base, "status": "inapplicable", "reason": "The affine input domain is empty"}
            if membership is not sp.true:
                remaining.append((guard, reduced))
        elif len(reduced.free_symbols) == 1:
            symbol, = reduced.free_symbols
            intercept, slope = reduced.subs(symbol, 0), reduced.coeff(symbol)
            if slope.is_Rational is not True or slope == 0 or intercept.is_Rational is not True or reduced != slope * symbol + intercept:
                remaining.append((guard, reduced))
                continue
            limits = [(rational(value) - intercept) / slope if value is not None else None
                      for value in (guard.get("lower"), guard.get("upper"))]
            if slope < 0:
                limits.reverse()
            old_lo, old_hi = axes[symbol]
            lo = max((value for value in (old_lo, limits[0]) if value is not None), default=None)
            hi = min((value for value in (old_hi, limits[1]) if value is not None), default=None)
            if lo is not None and hi is not None and lo > hi:
                return {**base, "status": "inapplicable", "reason": "The affine input domain is empty"}
            axes[symbol] = (lo, hi)
        else:
            remaining.append((guard, reduced))

    def feasible(point):
        return all(guard_relation(guard, operand.subs(point)) is sp.true for guard, operand in remaining)

    def original_point(point):
        return {**point, **{symbol: value.subs(point) for symbol, value in substitutions.items()}}

    reduced_expression = expression.xreplace(substitutions)
    reduced_guards = [(guard, operand.xreplace(substitutions)) for guard, operand in guards]
    witness = next((point for point in _points(axes) if feasible(point) and
                    (domain_policy == "whole" or _defined_at(reduced_expression, reduced_guards, point))), None)
    result = bounded_property(reduced_expression, box=axes, guards=reduced_guards, kind=kind, relation=relation,
                              lower=lower, upper=upper, domain_policy=domain_policy)
    output = {**base, "reduced_expression_exact": str(reduced_expression),
              "reduced_input_box": {str(key): [str(value) if value is not None else None for value in limits]
                                    for key, limits in axes.items()},
              "affine_substitution": {str(key): str(value) for key, value in solved.items()}}
    if witness is not None:
        output["nonempty_witness"] = {str(key): str(value) for key, value in original_point(witness).items()}
    counterexample = result.get("counterexample")
    if counterexample is not None:
        candidate = {symbol: rational(counterexample["coordinates"][str(symbol)]) for symbol in axes}
        if feasible(candidate):
            witness = {str(key): str(value) for key, value in original_point(candidate).items()}
            return {**result, **output, "status": "refuted", "truth": False, "reason": result["reason"],
                    "counterexample": {**counterexample, "coordinates": witness}}
    if result["status"] == "proved" and witness is not None:
        return {**result, **output, "status": "proved", "truth": True, "reason": result["reason"]}
    if not remaining and result["status"] == "inapplicable":
        return {**result, **output, "status": "inapplicable", "reason": result["reason"]}
    return {**output, "reason": "No scoped proof or exact witness was established in the original affine domain"}


def coefficient_constancy(expression, *, box, equalities, guards, family_guards=(), initial=None):
    """A scoped exact-real claim on the declared coefficient family, without data.

    Polynomial equality reduction is sufficient evidence, not a general
    identifiability solver. Constancy also needs definition throughout the
    family and an exact feasible witness. Nonconstancy needs two exact feasible
    points with different values; a failed/local/rounded solve proves neither.
    """
    import sympy as sp
    from sympy.polys.polyerrors import CoercionFailed, PolynomialError

    variables = list(box)
    result = {"status": "unknown", "definition_status": "unknown", "nonempty_status": "unknown",
              "method": "Exact polynomial equality reduction and exact feasible coefficient witnesses",
              "scope": "Declared fixed/shared coefficients, bounds, coefficient-only source guards, exact finite-value restrictions and normalization equalities; exact real arithmetic. No observation, CI, global structural identification or Float guarantee"}
    if (expression.free_symbols | set().union(*(operand.free_symbols for _, operand in guards),
                                              *(operand.free_symbols for _, operand in family_guards),
                                              *(equality.free_symbols for equality in equalities))) - set(variables):
        return {**result, "reason": "A fixed coefficient has no declared value"}
    if (len(variables) > 24 or sp.count_ops(expression) > 512
            or sum(sp.count_ops(value) for value in [*equalities, *(operand for _, operand in guards),
                                                   *(operand for _, operand in family_guards)]) > 512):
        return {**result, "reason": "The declared family exceeds the bounded symbolic reduction scope"}
    try:
        basis = sp.groebner(equalities, *variables) if equalities and variables else None
    except (ValueError, PolynomialError, CoercionFailed):
        return {**result, "reason": "The coefficient equalities have no supported exact polynomial reduction"}
    if basis is not None and basis.polys and basis.polys[0].as_expr() == 1:
        return {**result, "nonempty_status": "refuted", "reason": "Inconsistent coefficient equalities; no vacuous constancy claim"}

    def reduce_polynomials(node):
        if node.args:
            node = node.func(*(reduce_polynomials(child) for child in node.args))
        if basis is not None and node.is_polynomial(*variables):
            try:
                return basis.reduce(node)[1]
            except (ValueError, PolynomialError, CoercionFailed):
                pass
        return node

    reduced = reduce_polynomials(expression)
    result["reduced_expression"] = reduced
    definition_checks = []
    for guard, operand in guards:
        target = reduce_polynomials(operand)
        relation = guard_relation(guard, target)
        proved = relation is sp.true
        method = "Exact reduction of the retained quantity condition"
        if not proved and guard["relation"] == "nonzero" and equalities and target.is_polynomial(*variables):
            try:
                excluded = sp.groebner([*equalities, target], *variables)
                proved = bool(excluded.polys and excluded.polys[0].as_expr() == 1)
                method = "Polynomial equalities exclude a zero of the retained operand"
            except (ValueError, PolynomialError, CoercionFailed):
                pass
        if not proved:
            proved = any(all(guard.get(key) == original.get(key) for key in ("relation", "lower", "upper"))
                         and exact_zero(target - reduce_polynomials(value))[0] is True
                         for original, value in family_guards)
            if proved:
                method = "Retained coefficient-only source condition defines the same feasible family"
        if not proved:
            local_box = {name: limits for name, limits in box.items() if name in target.free_symbols}
            check = bounded_property(sp.S.Zero, box=local_box, guards=[(guard, target)], kind="defined")
            proved = check["status"] == "proved"
            method = check.get("reason", method)
        definition_checks.append({"guard": guard, "operand": operand, "reduced_operand": target,
                                  "status": "proved" if proved else "unknown", "reason": method})
    all_defined = all(check["status"] == "proved" for check in definition_checks)
    result["definition_checks"] = definition_checks

    def feasible(point):
        if any((low is not None and sp.Le(low, point[name]) is not sp.true)
               or (high is not None and sp.Le(point[name], high) is not sp.true)
               or point[name].is_real is not True or point[name].is_finite is not True
               for name, (low, high) in box.items()):
            return False
        return (all(exact_zero(eq.subs(point))[0] is True for eq in equalities)
                and all(value.subs(point).is_real is True and value.subs(point).is_finite is True
                        and guard_relation(guard, value.subs(point)) is sp.true for guard, value in family_guards))

    # These candidates establish existence/nonconstancy only. Exhausting them
    # is never evidence of constancy or infeasibility.
    seeds = [dict(point) for point in _points(box, limit=64)]
    if initial is not None:
        seeds.insert(0, initial)
    center = {name: ((low + high) / 2 if low is not None and high is not None else
                     max(sp.S.Zero, low) if low is not None else min(sp.S.Zero, high) if high is not None else sp.S.Zero)
              for name, (low, high) in box.items()}
    seeds.insert(0, center)
    for name in variables:
        for value in (sp.S.Zero, sp.S.One, -sp.S.One):
            seeds.append({**center, name: value})
    nonempty, observed_values = None, []
    constant = (reduced if not reduced.free_symbols and reduced.is_real is True and reduced.is_finite is True else None)
    affine = affine_substitutions(equalities, variables)
    for seed in seeds[:128]:
        if affine is not None:
            candidates = [{**seed, **{name: value.subs(seed) for name, value in affine.items()}}]
        else:
            candidates = [seed]
            for equality in equalities:
                repaired = []
                for point in candidates:
                    if exact_zero(equality.subs(point))[0] is True:
                        repaired.append(point)
                        continue
                    for pivot in variables:
                        if pivot not in equality.free_symbols:
                            continue
                        trial = equality.subs({name: value for name, value in point.items() if name != pivot})
                        try:
                            polynomial = sp.Poly(trial, pivot)
                            if 0 < polynomial.degree() <= 2:
                                repaired.extend({**point, pivot: root} for root in sp.solve(trial, pivot))
                        except (ValueError, PolynomialError, CoercionFailed, NotImplementedError):
                            continue
                candidates = repaired[:64]
                if not candidates:
                    break
        for point in candidates:
            if not feasible(point):
                continue
            if nonempty is None:
                nonempty = point
                result.update(nonempty_status="proved", feasible_witness=point)
            if not _defined_at(expression, guards, point):
                continue
            value = expression.subs(point)
            if observed_values and exact_zero(value - observed_values[0][1])[0] is not True:
                difference = value - observed_values[0][1]
                if difference.is_zero is False:
                    return {**result, "status": "refuted",
                            "definition_status": "proved" if all_defined else "unknown",
                            "counterexample": {"left": observed_values[0], "right": (point, value)},
                            "reason": "Two exact feasible coefficient states give different quantity values"}
            observed_values.append((point, value))
            if constant is not None and all_defined:
                return {**result, "status": "proved", "definition_status": "proved", "constant": constant,
                        "reason": "Quantity defined throughout the nonempty declared family and equality-reduced to a constant; imposed by declaration, not estimated from observations"}
    return {**result, "definition_status": "proved" if all_defined and nonempty is not None else "unknown",
            "reason": ("No exact feasible coefficient witness was established" if nonempty is None else
                       "Quantity definition on the whole family is not established" if not all_defined else
                       "No constant equality reduction or two-state nonconstancy witness was established")}


def _rational_interior_points(difference, box):
    """Bounded witness candidates, never an identity/nonemptiness certificate."""
    import sympy as sp
    from sympy.polys.polyerrors import CoercionFailed, PolynomialError

    if len(box) != 1 or sp.count_ops(difference) > 512:
        return
    symbol, (low, high) = next(iter(box.items()))
    try:
        numerator, denominator = sp.cancel(difference).as_numer_denom()
        polynomial = sp.Poly(numerator, symbol, domain=sp.QQ)
        sp.Poly(denominator, symbol, domain=sp.QQ)
        if polynomial.is_zero or polynomial.degree() > 64:
            return
        count = max(3, int(polynomial.degree()) + 1)
    except (ValueError, TypeError, PolynomialError, CoercionFailed):
        return
    # Open-ended declared axes still get a finite exact segment within them.
    # Guards may exclude every candidate; that remains unknown, not infeasible.
    if low is None and high is None:
        low, high = -sp.S.One, sp.S.One
    elif low is None:
        high = sp.sympify(high)
        low = high - 1
    elif high is None:
        low = sp.sympify(low)
        high = low + 1
    else:
        low, high = sp.sympify(low), sp.sympify(high)
    if not low.is_Rational or not high.is_Rational or not low < high:
        return
    for index in range(1, count + 1):
        yield {symbol: low + (high - low) * sp.Rational(index, count + 1)}


def compare_real(left, right, *, box, left_guards=(), right_guards=(), joint_domain=False,
                 premises=(), equalities=()):
    """A proof, exact rational witness, or unknown on the declared common region."""
    import sympy as sp

    evidence = {"arithmetic": "exact real values of stored binary numbers",
                "domain_scope": "declared input and coefficient box intersected with both original guard sets",
                "not_certified": ["Float agreement", "physical validity", "coefficient-family reparameterization"]}
    unknown = {"mathematical_equality": None, "equality_status": "unknown", "equality_evidence": evidence}
    if joint_domain:
        evidence["reason"] = "A non-box joint domain requires its explicit symbolic geometry; no box witnesses substituted"
        return unknown
    if premises or equalities:
        evidence["domain_scope"] = "Declared input and coefficient bounds with retained exact premises and original guards"
        guards = [*left_guards, *right_guards, *premises, ({"relation": "finite"}, left), ({"relation": "finite"}, right)]
        conclusion = coefficient_constancy(left - right, box=box, equalities=equalities, guards=(), family_guards=guards)
        evidence.update(method=conclusion["method"], common_domain_nonempty=conclusion["nonempty_status"] == "proved",
                        equalities=[str(value) + " = 0" for value in equalities])
        if conclusion["nonempty_status"] == "refuted":
            evidence["reason"] = "Inconsistent exact premises; no usable equality asserted"
            return {**unknown, "equality_status": "inapplicable"}
        if conclusion.get("constant") == 0:
            return {"mathematical_equality": True, "equality_status": "proved_equal", "equality_evidence": evidence}
        witnesses = [conclusion.get("feasible_witness"), *[point for point, _ in conclusion.get("counterexample", {}).values()]]
        for point in witnesses:
            if point is None or not all(value.is_Rational for value in point.values()):
                continue
            a, b = left.subs(point), right.subs(point)
            difference = sp.cancel(a - b)
            if difference.is_Rational and difference != 0:
                evidence.update(method="exact_rational_counterexample", counterexample={
                    "coordinates": {str(k): str(v) for k, v in point.items()},
                    "left_exact": str(a), "right_exact": str(b), "difference_exact": str(difference)})
                return {"mathematical_equality": False, "equality_status": "refuted", "equality_evidence": evidence}
        evidence["reason"] = conclusion.get("reason", "No exact identity or rational counterexample on the retained premises")
        return unknown
    points = list(_points(box))
    common = [p for p in points if _defined_at(left, left_guards, p) and _defined_at(right, right_guards, p)]
    if not common and len(box) == 1:
        symbol, (low, high) = next(iter(box.items()))
        interval = sp.Interval(-sp.oo if low is None else low, sp.oo if high is None else high)
        try:
            domain = real_domain(left, symbol, left_guards, interval) & real_domain(right, symbol, right_guards, interval)
            evidence["common_domain"] = str(domain)
            if domain is sp.S.EmptySet:
                evidence["reason"] = "Empty common real domain; no usable equality asserted"
                return {**unknown, "equality_status": "inapplicable"}
            if domain.is_empty is False:
                evidence["common_domain_nonempty"] = True
        except (ValueError, TypeError, NotImplementedError):
            pass
    if common:
        evidence["common_domain_nonempty"] = True
    proof, operations = exact_zero(left - right)
    evidence["operations"] = operations
    if proof is True and evidence.get("common_domain_nonempty"):
        return {"mathematical_equality": True, "equality_status": "proved_equal", "equality_evidence": evidence}
    for point in chain(common, _rational_interior_points(left - right, box)):
        if not (_defined_at(left, left_guards, point) and _defined_at(right, right_guards, point)):
            continue
        evidence["common_domain_nonempty"] = True
        a, b = left.subs(point), right.subs(point)
        difference = sp.cancel(a - b)
        # A Float difference, including trig roundoff, cannot refute a real identity.
        if difference.is_Rational and difference != 0:
            evidence.update(method="exact_rational_counterexample", counterexample={
                "coordinates": {str(k): str(v) for k, v in point.items()},
                "left_exact": str(a), "right_exact": str(b), "difference_exact": str(difference)})
            return {"mathematical_equality": False, "equality_status": "refuted", "equality_evidence": evidence}
    evidence["reason"] = ("Identity proved conditionally, but a nonempty common domain was not established" if proof else
                          "No identity proof or exact real counterexample established; numerical absence is not a proof")
    return unknown


class _Unresolved(Exception):
    pass


def _enclosure(expression, box, count):
    """Exact rational interval enclosure. Dependency overestimation stays unknown."""
    import sympy as sp

    count[0] += 1
    if count[0] > 4096:
        raise _Unresolved("exact interval operation budget exceeded")
    if expression.is_Rational:
        return expression, expression
    if expression in box:
        low, high = box[expression]
        if low is None or high is None:
            raise _Unresolved("finite box bounds required for exact rational enclosure")
        return low, high
    if expression.is_Add:
        intervals = [_enclosure(x, box, count) for x in expression.args]
        return sum(x[0] for x in intervals), sum(x[1] for x in intervals)
    if expression.is_Mul:
        low = high = sp.S.One
        for item in expression.args:
            a, b = _enclosure(item, box, count)
            values = (low * a, low * b, high * a, high * b)
            low, high = min(values), max(values)
        return low, high
    if expression.is_Pow and expression.exp.is_Integer and abs(expression.exp) <= 32:
        low, high = _enclosure(expression.base, box, count)
        exponent = int(expression.exp)
        if exponent < 0:
            if low <= 0 <= high:
                raise _Unresolved("denominator enclosure contains zero")
            low, high = min(1 / low, 1 / high), max(1 / low, 1 / high)
            exponent = -exponent
        values = [low**exponent, high**exponent]
        if exponent % 2 == 0 and low <= 0 <= high:
            values.append(sp.S.Zero)
        return min(values), max(values)
    raise _Unresolved("unsupported exact enclosure operator or unresolved coefficient")


def _guard_enclosed(guard, operand, box):
    if guard["relation"] == "quantity":
        return True
    low, high = _enclosure(operand, box, [0])
    kind = guard["relation"]
    if kind == "finite":
        return True
    if kind == "nonzero":
        return high < 0 or low > 0
    if kind in {"closed", "open"}:
        return all(bound is None or ((low > rational(bound) if kind == "open" else low >= rational(bound))
                                    if side == "lower" else
                                    (high < rational(bound) if kind == "open" else high <= rational(bound)))
                   for side, bound in (("lower", guard.get("lower")), ("upper", guard.get("upper"))))
    return False


def guard_preservation(expression, source, derived, *, box, exact_box):
    """Check whether the original real domain implies the derived guards."""
    import sympy as sp
    from sympy.polys.polyerrors import PolynomialError

    def key(guard, operand):
        return guard["relation"], guard.get("lower"), guard.get("upper"), operand

    def factors(operand):
        try:
            numerator, denominator = sp.cancel(operand).as_numer_denom()
            parts = []
            for value in (numerator, denominator):
                # A nonzero integer power and its base have the same zero
                # condition where defined. Retain the actual operand otherwise.
                for term in sp.Mul.make_args(sp.factor(value)):
                    parts.append(term.base if term.is_Pow and term.exp.is_Integer and term.exp != 0 else term)
            return parts
        except (ValueError, TypeError, NotImplementedError, PolynomialError):
            return [operand]

    def enclosed(guard, operand):
        try:
            return guard_relation(guard, operand) is sp.true or _guard_enclosed(guard, operand, box)
        except (ValueError, TypeError, _Unresolved):
            return False

    def interval_implies(outer, inner):
        if outer["relation"] not in {"open", "closed"} or inner["relation"] not in {"open", "closed"}:
            return False
        for side, sign in (("lower", 1), ("upper", -1)):
            bound = inner.get(side)
            if bound is None:
                continue
            available = outer.get(side)
            if available is None or sign * (available - bound) < 0:
                return False
            if available == bound and inner["relation"] == "open" and outer["relation"] != "open":
                return False
        return True

    originals = {key(guard, operand) for guard, operand in source}
    nonzero = {part for guard, operand in source if guard["relation"] == "nonzero" for part in factors(operand)}
    unresolved = []
    for guard, operand in derived:
        if key(guard, operand) in originals or enclosed(guard, operand):
            continue
        if any(operand == required and interval_implies(original, guard) for original, required in source):
            continue
        if guard["relation"] == "nonzero" and all(part in nonzero or enclosed(guard, part) for part in factors(operand)):
            continue
        unresolved.append((guard, operand))
    if not unresolved:
        return {"status": "proved", "reason": "Retained guards, exact guard enclosures and nonzero factors imply all derived conditions"}
    if exact_box:
        for point in _points(box):
            if not _defined_at(expression, source, point):
                continue
            for guard, operand in unresolved:
                try:
                    violated = guard_relation(guard, operand.subs(point)) is sp.false
                except (ValueError, TypeError):
                    continue
                if violated:
                    return {"status": "refuted", "reason": "A derived guard excludes a valid original real state",
                            "counterexample": {"coordinates": {str(name): str(value) for name, value in point.items()},
                                               "value_exact": str(expression.subs(point)), "violated_guard": guard}}
    return {"status": "unknown", "reason": "The original domain has not been shown to imply the added guards",
            "unresolved_guards": [guard for guard, _ in unresolved]}


def _monotonicity_witness(expression, guards, box, symbol, relation):
    """An ordered pair in the same parameter/input fiber, not a slope surrogate."""
    import sympy as sp

    fibers = {}
    for point in _points(box):
        if not _defined_at(expression, guards, point):
            continue
        key = tuple((str(k), v) for k, v in point.items() if k != symbol)
        fibers.setdefault(key, []).append(point)
    for points in fibers.values():
        points.sort(key=lambda p: p[symbol])
        for i, left in enumerate(points):
            for right in points[i + 1:]:
                if not left[symbol] < right[symbol]:
                    continue
                a, b = expression.subs(left), expression.subs(right)
                difference = sp.cancel(b - a)
                if not difference.is_Rational:
                    continue
                fails = {"nonnegative": difference < 0, "positive": difference <= 0,
                         "nonpositive": difference > 0, "negative": difference >= 0}[relation]
                if fails:
                    return {"left": {"coordinates": {str(k): str(v) for k, v in left.items()}, "value_exact": str(a)},
                            "right": {"coordinates": {str(k): str(v) for k, v in right.items()}, "value_exact": str(b)},
                            "difference_exact": str(difference)}
    return None


def bounded_property(expression, *, box, guards, kind, relation=None, lower=None, upper=None, derivative=None,
                     domain_policy="whole"):
    """Prove a requested real property or save an exact witness; never repair data."""
    import sympy as sp

    result = {"status": "unknown", "truth": None, "method": "exact rational enclosure / scoped univariate symbolic sets",
              "domain_policy": domain_policy, "declared_domain_defined": None,
              "scope": ("All declared real points; definition throughout is required" if domain_policy == "whole" else
                        "All admissible real points after original guards; the requested box is not asserted entirely defined")
                       + "; not IEEE finiteness or physical truth"}
    if any(low is not None and high is not None and low > high for low, high in box.values()):
        return {**result, "status": "inapplicable", "reason": "Empty property domain"}
    points = list(_points(box))
    common = False
    for point in points:
        defined = _defined_at(expression, guards, point)
        if not defined and (kind == "defined" or domain_policy == "whole"):
            failed = [guard for guard, operand in guards
                      if guard_relation(guard, operand.subs(point)) is sp.false]
            if failed:
                return {**result, "status": "refuted", "truth": False, "reason": "Exact original guard violation",
                        "declared_domain_defined": False,
                        "counterexample": {"coordinates": {str(k): str(v) for k, v in point.items()}, "guards": failed}}
        common |= defined
    if not expression.free_symbols and (expression.is_real is False or expression.is_finite is False
                                        or expression in (sp.nan, sp.zoo, sp.oo, -sp.oo)):
        if domain_policy == "whole":
            return {**result, "status": "refuted", "truth": False, "declared_domain_defined": False,
                    "reason": "Original expression is nowhere a finite real value on the nonempty declared box"}
        return {**result, "status": "inapplicable", "reason": "No admissible real points"}
    try:
        target = sp.cancel(sp.diff(expression, derivative)) if derivative is not None else expression
        if kind == "defined":
            predicate = sp.true
        elif kind in {"sign", "monotonicity"}:
            predicate = {"nonnegative": target >= 0, "positive": target > 0,
                         "nonpositive": target <= 0, "negative": target < 0}[relation]
        else:
            predicate = sp.And(*([target >= lower] if lower is not None else []),
                               *([target <= upper] if upper is not None else []))
    except (ValueError, TypeError, NotImplementedError):
        return {**result, "reason": "A real-valued property predicate could not be established symbolically"}
    if derivative is not None:
        result["derivative_check"] = {"expression": str(target), "relation": relation,
                                      "meaning": "A sufficient derivative test needs continuous interval fibers; failure is not a monotonicity refutation"}
        low, high = box[derivative]
        if low is not None and high is not None and low == high:
            return {**result, "status": "inapplicable", "reason": "No distinct ordered inputs in the requested variation interval"}
        witness = _monotonicity_witness(expression, guards, box, derivative, relation)
        if witness is not None:
            return {**result, "status": "refuted", "truth": False, "reason": "Exact ordered-pair monotonicity violation",
                    "counterexample": witness}
    for point in points:
        defined = _defined_at(expression, guards, point)
        if not defined:
            continue
        test = predicate.subs(point) if derivative is None else None
        if derivative is None and test is sp.false:
            value = target.subs(point)
            if value.is_Rational:
                return {**result, "status": "refuted", "truth": False, "reason": "Exact rational property violation",
                        "counterexample": {"coordinates": {str(k): str(v) for k, v in point.items()}, "value_exact": str(value)}}
    try:
        all_defined = all(_guard_enclosed(g, op, box) for g, op in guards)
        _enclosure(expression, box, [0])
        if all_defined:
            result["declared_domain_defined"] = True
        if kind == "defined" and all_defined:
            return {**result, "status": "proved", "truth": True, "reason": "All original guards and real operands enclosed"}
        if all_defined and common:
            low, high = _enclosure(target, box, [0])
            good = ({"nonnegative": low >= 0, "positive": low > 0,
                     "nonpositive": high <= 0, "negative": high < 0}[relation]
                    if kind in {"sign", "monotonicity"} else
                    (lower is None or low >= lower) and (upper is None or high <= upper))
            if good:
                return {**result, "status": "proved", "truth": True, "enclosure": [str(low), str(high)],
                        "reason": "Exact rational enclosure satisfies the complete requested bound"}
            # For a nonconstant rational function on one continuous interval,
            # a weak derivative sign is sufficient for strict monotonicity:
            # its nonzero derivative has only finitely many zeros there.
            if (derivative is not None and len(box) == 1 and relation in {"positive", "negative"}
                    and expression.is_rational_function(derivative) and target != 0
                    and (low >= 0 if relation == "positive" else high <= 0)):
                return {**result, "status": "proved", "truth": True, "enclosure": [str(low), str(high)],
                        "reason": "Weak derivative sign and nonconstant rational function on a continuous interval"}
    except _Unresolved as error:
        result["reason"] = str(error)
    if len(box) == 1:
        symbol, (low, high) = next(iter(box.items()))
        interval = sp.Interval(-sp.oo if low is None else low, sp.oo if high is None else high)
        try:
            domain = real_domain(expression, symbol, guards, interval)
            full_domain = interval.is_subset(domain)
            result["declared_domain_defined"] = full_domain if type(full_domain) is bool else None
            result["admissible_real_domain"] = str(domain)
            if domain is sp.S.EmptySet:
                return {**result, "status": "inapplicable", "reason": "No admissible real points"}
            if domain_policy == "whole" and full_domain is False:
                return {**result, "status": "refuted", "truth": False,
                        "reason": "Requested property requires definition throughout the declared domain",
                        "domain_violation_set": str(interval - domain)}
            if kind == "defined":
                good = full_domain
            else:
                requested = sp.solve_univariate_inequality(predicate, symbol, relational=False)
                good = domain.is_subset(requested) if domain.is_empty is False else None
                if derivative is not None:
                    # Derivative sign on a disconnected domain cannot establish
                    # the order of values across its components.
                    connected = isinstance(domain, sp.Interval)
                    if not connected:
                        good = None
                    else:
                        good = domain.interior.is_subset(requested)
                    if connected and good is not True and relation in {"positive", "negative"}:
                        weak = target >= 0 if relation == "positive" else target <= 0
                        weak_domain = sp.solve_univariate_inequality(weak, symbol, relational=False)
                        if (domain.interior.is_subset(weak_domain) is True and expression.is_rational_function(symbol)
                                and target != 0):
                            good = True
                            result["derivative_check"]["strictness_evidence"] = "Nonconstant rational function; no constant interval"
            if good is True:
                return {**result, "status": "proved", "truth": True, "domain": str(domain),
                        "reason": "Scoped symbolic real-set inclusion"}
            if domain is sp.S.EmptySet:
                return {**result, "status": "inapplicable", "reason": "No admissible real points"}
        except (ValueError, TypeError, NotImplementedError, AttributeError):
            pass
    return {**result, "reason": result.get("reason", "No proof or exact real counterexample established")}
