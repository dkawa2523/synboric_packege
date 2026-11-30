    # Candidate predicate in the actual native loss. Float inputs and native
    # coefficients start as exact singleton intervals. Operations widen
    # their endpoints before the declared finite difference is formed.
    probe_round(a, b) = (prevfloat(a), nextfloat(b))
    function probe_operator(native)
        name = nameof(native)
        return name === :safe_pow ? :^ : name === :safe_log ? :log : name === :safe_sqrt ? :sqrt : name
    end
    function probe_apply(op, left::Tuple{S,S}, right=nothing) where {S}
        a, b = left
        if op === :neg || (op === :- && right === nothing)
            return (-b, -a)
        elseif op === :abs
            return a <= 0 <= b ? (zero(S), max(-a, b)) : minmax(abs(a), abs(b))
        elseif op === :square
            high = max(a*a, b*b)
            return a <= 0 <= b ? (zero(S), nextfloat(high)) : probe_round(min(a*a, b*b), high)
        elseif op === :cube
            return probe_apply(:*, probe_apply(:square, left), left)
        elseif op === :sqrt
            a < 0 && return nothing
            return (a == 0 ? zero(S) : prevfloat(sqrt(a)), nextfloat(sqrt(b)))
        elseif op in (:sin, :cos, :log, :exp, :sinh, :cosh, :tanh)
            S === BigFloat || return nothing  # MPFR bounds the transcendental evaluations.
            if op === :sin || op === :cos
                value = op === :sin ? sin(a) : cos(a)
                width = nextfloat(b - a)
                return (max(-one(S), prevfloat(prevfloat(value) - width)),
                        min(one(S), nextfloat(nextfloat(value) + width)))
            elseif op === :log
                a <= 0 && return nothing
                return probe_round(log(a), log(b))
            elseif op === :exp
                return probe_round(exp(a), exp(b))
            elseif op === :sinh
                return probe_round(sinh(a), sinh(b))
            elseif op === :cosh
                low = a <= 0 <= b ? one(S) : prevfloat(cosh(min(abs(a), abs(b))))
                return (low, nextfloat(cosh(max(abs(a), abs(b)))))
            end
            return probe_round(tanh(a), tanh(b))
        end
        right === nothing && return nothing
        c, d = right
        if op === :+
            return probe_round(a+c, b+d)
        elseif op === :-
            return probe_round(a-d, b-c)
        elseif op === :*
            return probe_round(extrema((a*c, a*d, b*c, b*d))...)
        elseif op === :/
            c <= 0 <= d && return nothing
            return probe_round(extrema((a/c, a/d, b/c, b/d))...)
        elseif op === :^
            if c == d == 0
                return (one(S), one(S))
            elseif c == d == 1
                return left
            elseif c == d == 2
                return probe_apply(:square, left)
            elseif c == d == 3
                return probe_apply(:cube, left)
            end
            log_bound = probe_apply(:log, left)
            log_bound === nothing && return nothing
            return probe_apply(:exp, probe_apply(:*, log_bound, right))
        end
        return nothing
    end
    function probe_interval(node, points, sample, ::Type{S}) where {S}
        if node.degree == 0
            return node.constant ? (S(node.val), S(node.val)) : points[Int(node.feature), sample]
        end
        left = probe_interval(node.l, points, sample, S)
        left === nothing && return nothing
        if node.degree == 1
            return probe_apply(probe_operator(options.operators.unaops[Int(node.op)]), left)
        end
        right = probe_interval(node.r, points, sample, S)
        right === nothing && return nothing
        return probe_apply(probe_operator(options.operators.binops[Int(node.op)]), left, right)
    end
    function probe_rational(node, points, sample)
        if node.degree == 0
            node.constant && return Rational{BigInt}(node.val)
            low, high = points[Int(node.feature), sample]
            return low == high ? low : nothing
        end
        a = probe_rational(node.l, points, sample)
        a === nothing && return nothing
        if node.degree == 1
            op = probe_operator(options.operators.unaops[Int(node.op)])
            ndigits(numerator(a), base=2) + ndigits(denominator(a), base=2) > 8192 && return nothing
            if op === :sqrt && a >= 0
                p, q = isqrt(numerator(a)), isqrt(denominator(a))
                return p*p == numerator(a) && q*q == denominator(a) ? p//q : nothing
            end
            a == 0 && op in (:sin, :sinh, :tanh) && return zero(a)
            a == 0 && op in (:cos, :cosh, :exp) && return one(a)
            a == 1 && op === :log && return zero(a)
            return op in (:neg, :-) ? -a : op === :abs ? abs(a) :
                   op === :square ? a^2 : op === :cube ? a^3 : nothing
        end
        b = probe_rational(node.r, points, sample)
        b === nothing && return nothing
        # Bound the resources for exact fallback even with repeated powers.
        (ndigits(numerator(a), base=2) + ndigits(denominator(a), base=2) +
         ndigits(numerator(b), base=2) + ndigits(denominator(b), base=2) > 8192) && return nothing
        op = probe_operator(options.operators.binops[Int(node.op)])
        return op === :+ ? a+b : op === :- ? a-b : op === :* ? a*b :
               op === :/ && b != 0 ? a/b :
               op === :^ && denominator(b) == 1 && abs(b) <= 8 && (a != 0 || b >= 0) ? a^Int(b) : nothing
    end
    function probe_decision(low, high, (lower, upper))
        if (lower !== nothing && high < lower[1]) || (upper !== nothing && low > upper[2])
            return false
        elseif (lower === nothing || low >= lower[2]) && (upper === nothing || high <= upper[1])
            return true
        end
        return nothing
    end
    function probe_excess(value, (lower, upper))
        return max(zero(value), lower === nothing ? zero(value) : lower[1]/2 + lower[2]/2 - value,
                   upper === nothing ? zero(value) : value - (upper[1]/2 + upper[2]/2))
    end
    function probe_stencil(node, indices, order, term)
        charts = ((Float64, float_X, float_widths, float_limits), (BigFloat, big_X, big_widths, big_limits))
        for (number_type, points, widths, limits) in charts
            operands = map(i -> probe_interval(node, points, i, number_type), indices)
            any(isnothing, operands) && continue
            if order == 0
                response = first(operands)
            else
                a, c, b = operands
                delta = order == 1 ? probe_apply(:-, b, a) :
                        probe_apply(:-, probe_apply(:-, b, c), probe_apply(:-, c, a))
                width = widths[term]
                divisor = order == 1 ? (2*width[1], 2*width[2]) : probe_apply(:square, width)
                response = probe_apply(:/, delta, divisor)
            end
            if response !== nothing && all(isfinite, response)
                low, high = response
                if order != 0 && low < 0 < high && !any(leaf -> leaf.degree == 0 && !leaf.constant &&
                        any(i -> begin
                            a, b = precise_X[Int(leaf.feature), i]
                            c, d = precise_X[Int(leaf.feature), indices[1]]
                            a != b || c != d || a != c
                        end, indices), node)
                    low = high = zero(low)
                end
                verdict = probe_decision(low, high, limits[term])
                verdict === nothing || return (verdict, verdict ? zero(low) : probe_excess(low/2 + high/2, limits[term]))
            end
        end
        operands = map(i -> probe_rational(node, precise_X, i), indices)
        any(isnothing, operands) && return (false, nothing)
        if order == 0
            response = first(operands)
        else
            a, c, b = operands
            width, upper_width = precise_widths[term]
            width == upper_width || return (false, nothing)
            response = order == 1 ? (b-a)/(2width) : ((b-c)-(c-a))/width^2
        end
        verdict = probe_decision(response, response, precise_limits[term])
        return verdict === nothing ? (false, nothing) :
               (verdict, verdict ? zero(response) : probe_excess(response, precise_limits[term]))
    end
