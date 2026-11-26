"""One task-owned evaluator process. Import/dependency failures are never successful evidence."""

import platform
import sys
import traceback
from importlib import import_module
from pathlib import Path

from ..data import digest, read_json, write_json
from ..domains import initialize_runtime_extensions
from ..units import unit_policy
from .api import METHODS, _observation_context, load_study, register_evaluator, resolve_evaluation_request


def main():
    job = read_json(sys.argv[1])
    try:
        initialize_runtime_extensions(job.get("runtime_extensions", []))
        context, records, rows, arrays = load_study(job["study"])
        context["study_sha256"] = digest(Path(job["study"]) / "study.json")
        if context["study_sha256"] != job["study_sha256"]:
            raise ValueError("Frozen Study changed after the evaluation request was saved")
        if job.get("schema_version") != 3 or _observation_context(context, arrays) != job.get("observation_context"):
            raise ValueError("Saved observation context differs from the frozen Study inputs")
        if job["method"] not in METHODS:
            register_evaluator(job["method"], axis=job["axis"], module=job["backend_module"], options=job["options"])
        method, options, declarations, request = resolve_evaluation_request(context, records, job["request"])
        if (method != job["method"] or options != job["options"] or declarations != job["declarations"]
                or request != job["request"]):
            raise ValueError("Saved evaluation request differs from its resolved backend inputs")
        context.update(declarations)
        context["observation_context"] = job["observation_context"]
        backend = import_module(
            job.get("backend_module", METHODS.get(job["method"], f"{__package__}.backends.unavailable"))
        )
        with unit_policy(context):
            result = backend.run(context, records, rows, arrays, job["directory"], job["options"])
        result["axis"] = job.get("axis")
        result["backend_source_sha256"] = digest(backend.__file__)
        result["python"] = platform.python_version()
    except ImportError as exc:
        result = {"outcome": "unavailable", "reason": str(exc), "results": []}
    except Exception as exc:
        traceback.print_exc()
        result = {"outcome": "failed", "reason": f"{type(exc).__name__}: {exc}", "results": []}
    write_json(job["directory"] + "/result.json", result)


if __name__ == "__main__":
    main()
