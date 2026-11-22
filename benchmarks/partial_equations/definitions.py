"""Fixed structural hypotheses and scorer-only references; no model execution."""
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "partial_equations"
OPERATORS = ["add", "sub", "mul", "log"]
REFERENCES = {
    "multiplicative": lambda x, z: x * (0.7 + z*z),
    "positive_domain": lambda x, z: math.log(1 + z*z) + x,
    "wrong_prior": lambda x, z: 3*x + 0.7 + z*z,
    "zero_factor": lambda x, z: x * (0.7 + z*z),
}

def op(name, *args):
    return {"op": name, "args": list(args)}

def var(index):
    return {"var": f"x{index}"}

def slot(name, *args):
    return {"slot": name, "args": list(args)}

def template(case):
    x, z = var(0), var(1)
    definitions = {}
    parameters = {}
    arities = {"h": 1}
    if case == "wrong_prior":
        definitions = {
            "base": {"ast": op("mul", {"param": "fixed_slope"}, x), "description": "Declared fixed linear term"}
        }
        parameters = {
            "fixed_slope": {
                "value": 2.0,
                "trainable": False,
                "unit": "1",
                "bounds": [2.0, 2.0],
                "origin": "user_declared",
            }
        }
        ast = op("add", {"ref": "base"}, slot("h", z))
    elif case in ("multiplicative", "zero_factor"):
        ast = op("mul", x, slot("h", z))
    elif case == "positive_domain":
        ast = op("add", op("log", slot("h", z)), x)
    else:
        raise ValueError(case)
    return {
        "coordinate_space": "working",
        "ast": ast,
        "components": definitions,
        "parameters": parameters,
        "slots": {
            name: {
                "arguments": [{"name": f"u{i}", "unit": "1"} for i in range(arity)],
                "unit": "1",
                "allowed_operators": OPERATORS,
                "max_nodes": 18,
                "description": "Unknown function; arguments enforce dependency scope",
            }
            for name, arity in arities.items()
        },
        "knowledge": {
            "kind": "hypothesis",
            "statement": f"Frozen {case} structural hypothesis; predictive performance does not prove mechanistic truth",
        },
    }
