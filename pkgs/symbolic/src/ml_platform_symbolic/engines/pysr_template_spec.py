"""Connect declared initial values and bounds to the pinned Julia template."""

from dataclasses import dataclass
from functools import cache
from hashlib import sha256
from pathlib import Path

from pysr import TemplateExpressionSpec
from pysr.julia_helpers import jl_array, jl_named_tuple
from pysr.julia_import import jl


@cache
def bounded_runtime():
    sr = jl.SymbolicRegression
    versions = {
        "SymbolicRegression": str(jl.Base.pkgversion(sr)),
        "Optim": str(jl.Base.pkgversion(sr.ConstantOptimizationModule.Optim)),
    }
    if versions != {"SymbolicRegression": "2.7.2", "Optim": "2.2.2"}:
        raise NotImplementedError(f"PySR bounded templates require SymbolicRegression 2.7.2 and Optim 2.2.2; found {versions}")
    path = Path(__file__).with_name("pysr_template_bounds.jl")
    source = path.read_bytes()
    jl.Base.include_string(jl, source.decode("utf-8"), str(path))
    return {**versions, "extension_sha256": sha256(source).hexdigest()}


@dataclass(kw_only=True)
class DeclaredTemplateExpressionSpec(TemplateExpressionSpec):
    initial_values: dict[str, float]
    parameter_bounds: dict[str, tuple[float | None, float | None]] | None = None

    def julia_expression_spec(self):
        spec = super().julia_expression_spec()
        values = jl_named_tuple({name: jl_array([value]) for name, value in self.initial_values.items()})
        initializer = jl.Base.Returns(values)
        if self.parameter_bounds:
            bounded_runtime()
            bounds = jl_named_tuple({
                name: jl.tuple(
                    float("-inf") if low is None else float(low),
                    float("inf") if high is None else float(high),
                )
                for name, (low, high) in self.parameter_bounds.items()
            })
            return jl.SymbolicHandoffBox.specification(spec.structure, initializer, bounds)
        return jl.SymbolicRegression.TemplateExpressionSpec(
            structure=spec.structure, parameter_initializer=initializer
        )
