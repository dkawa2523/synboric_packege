module SymbolicHandoffBox

import SymbolicRegression as SR
using LinearAlgebra: PosDefException
using Random: AbstractRNG, default_rng

const CO = SR.ConstantOptimizationModule
const Optim = CO.Optim

struct BoundedCombiner{F,B} <: Function
    combine::F
    bounds::B
end
(c::BoundedCombiner)(args...) = c.combine(args...)

const BoundedStructure = SR.TemplateStructure{K,Kp,F} where {K,Kp,F<:BoundedCombiner}
const BoundedExpression = SR.TemplateExpression{T,F} where {T,F<:BoundedStructure}

function specification(structure::SR.TemplateStructure{K,Kp}, initializer, bounds) where {K,Kp}
    bounded = SR.TemplateStructure{K,Kp}(
        BoundedCombiner(structure.combine, bounds);
        structure.num_features, structure.num_parameters,
    )
    return SR.TemplateExpressionSpec(; structure=bounded, parameter_initializer=initializer)
end

function SR.mutate!(
    tree::N, parent::P, mutation::SR.ConstantMutation, options::SR.AbstractOptions; kwargs...
) where {N<:BoundedExpression,P<:SR.AbstractPopMember}
    result = invoke(
        SR.mutate!,
        Tuple{SR.AbstractExpression,SR.AbstractPopMember,SR.ConstantMutation,SR.AbstractOptions},
        tree, parent, mutation, options; kwargs...,
    )
    meta = SR.get_metadata(result.tree)
    original = SR.get_metadata(parent.tree).parameters
    for (name, (low, high)) in pairs(meta.structure.combine.bounds)
        proposed = meta.parameters[name]._data
        if !(isfinite(only(proposed)) && low <= only(proposed) <= high)
            # Reject this coefficient proposal before the engine evaluates its child.
            proposed[1] = only(original[name])
        end
    end
    return result
end

function box_limits(tree, x, refs)
    meta = SR.get_metadata(tree)
    lower, upper = fill(-Inf, length(x)), fill(Inf, length(x))
    index = sum(r.n for r in refs.scalar_refs; init=0)
    bounds = meta.structure.combine.bounds
    for (name, parameter) in pairs(meta.parameters)
        index += 1
        @assert length(parameter) == 1 && isequal(x[index], only(parameter))
        lower[index], upper[index] = get(bounds, name, (-Inf, Inf))
    end
    @assert index == length(x)
    return lower, upper
end

in_box(x, lower, upper) =
    all(i -> isfinite(x[i]) && lower[i] <= x[i] <= upper[i], eachindex(x))

function box_gradient!(gradient, x, f, work, lower, upper)
    fx = f(x)
    isfinite(fx) || return fill!(gradient, NaN)
    copyto!(work, x)
    for i in eachindex(x)
        value = x[i]
        # Shrink for a narrow interval, with at least one representable step.
        step = cbrt(eps(Float64)) * min(max(1.0, abs(value)), upper[i] - lower[i])
        left = max(lower[i], min(value - step, prevfloat(value)))
        right = min(upper[i], max(value + step, nextfloat(value)))
        work[i] = left
        fl = isfinite(left) && left < value ? f(work) : Inf
        work[i] = right
        fr = isfinite(right) && value < right ? f(work) : Inf
        work[i] = value
        if isfinite(fl) && isfinite(fr)
            fraction = (right - value) / (right - left)
            gradient[i] = fraction * ((fx - fl) / (value - left)) +
                (1 - fraction) * ((fr - fx) / (right - value))
        elseif isfinite(fl)
            gradient[i] = (fx - fl) / (value - left)
        elseif isfinite(fr)
            gradient[i] = (fr - fx) / (right - value)
        else
            gradient[i] = 0.0
        end
    end
    return gradient
end

struct ObjectiveBudget <: Exception end

function SR.optimize_constants(
    dataset::SR.Dataset{T,L}, member::P, options::SR.AbstractOptions;
    rng::AbstractRNG=default_rng(),
)::Tuple{P,Float64} where {
    T<:SR.DATA_TYPE,L<:SR.LOSS_TYPE,N<:BoundedExpression,P<:SR.AbstractPopMember{T,L,N},
}
    tree = member.tree
    x0, refs = SR.get_optimizable_parameters(tree, options)
    lower, upper = box_limits(tree, x0, refs)
    in_box(x0, lower, upper) || return member, 0.0
    native_options = CO.specialized_options(options)
    ctx = CO.EvaluatorContext(dataset, native_options, CO.create_eval_context(dataset, native_options, 0))
    evaluate = CO.Evaluator(tree, refs, ctx)
    # Absolute gradient tolerance in the coefficient's units can be wider than the box.
    # Let exact projected stationarity, loss/step tolerances and the native budget stop it.
    settings = Optim.Options(options.optimizer_options; g_abstol=0.0)
    calls = 0
    call_limit = typemax(Int)
    best = copy(x0)
    best_loss = Inf
    function f(x)
        # The solver can propose nonfinite coordinates after a nonfinite derivative.
        # Do not write these into the candidate or evaluate the scientific objective.
        in_box(x, lower, upper) || return Inf
        calls < call_limit || throw(ObjectiveBudget())
        calls += 1
        loss = evaluate(x)
        if isfinite(loss) && loss < best_loss
            copyto!(best, x)
            best_loss = loss
        end
        return loss
    end
    baseline = f(x0)
    work = similar(x0)
    g!(g, x) = box_gradient!(g, x, f, work, lower, upper)
    for attempt in 0:options.optimizer_nrestarts
        start = x0
        if attempt > 0
            noise = randn(rng, T, length(x0))
            start = @. ifelse(iszero(x0), noise, x0 * (1 + 0.5 * noise))
            for i in eachindex(start)
                proposed = clamp(start[i], lower[i], upper[i])
                start[i] = isfinite(proposed) ? proposed : x0[i]
            end
        end
        if settings.f_calls_limit > 0
            call_limit = calls + settings.f_calls_limit
        end
        try
            Optim.optimize(f, g!, lower, upper, start, Optim.LBFGSB(), settings)
        catch err
            # A collapsed curvature update must preserve the best evaluated point.
            err isa Union{ObjectiveBudget,PosDefException} || rethrow()
        end
    end
    if isfinite(best_loss) && (!isfinite(baseline) || best_loss < baseline)
        member.loss = evaluate(best; regularization=true)
        member.cost = CO.loss_to_cost(
            member.loss, dataset.use_baseline, dataset.baseline_loss, member, native_options,
        )
        member.birth = CO.get_birth_order(; deterministic=options.deterministic)
        calls += 1
    else
        SR.set_optimizable_parameters!(tree, x0, refs)
    end
    return member, calls * CO.dataset_fraction(dataset)
end

end
