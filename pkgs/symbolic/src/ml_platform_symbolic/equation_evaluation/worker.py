"""One task-owned evaluator process. Import/dependency failures are never successful evidence."""

import platform
import sys
import traceback
from importlib import import_module

from ..data import digest, read_json, value_digest, write_json
from ..domains import initialize_runtime_extensions
from ..units import unit_policy
from .api import (
    EVALUATION_SCHEMA, _evaluation_targets, _observation_context, evaluation_method, open_evaluation_study,
    resolve_evaluation_request,
)


def main():
    job = read_json(sys.argv[1])
    exit_code = 0
    try:
        initialize_runtime_extensions(job["runtime_extensions"])
        module, axis, _, extension = evaluation_method(job["method"])
        if job.get("evaluator") != {"module": module, "extension": extension}:
            raise ValueError("Installed evaluator differs from the frozen job")
        with open_evaluation_study(job["study"], job["request"]) as (context, records, rows, arrays, catalog, fingerprint):
            if fingerprint != job["study_sha256"]:
                raise ValueError("Frozen Study changed after the evaluation request was saved")
            context["study_sha256"] = fingerprint
            if (job.get("schema_version") != EVALUATION_SCHEMA
                    or _observation_context(context, arrays) != job.get("observation_context")):
                raise ValueError("Saved observation context differs from the frozen Study inputs")
            method, options, declarations, request = resolve_evaluation_request(
                context, records, job["request"], catalog=catalog,
            )
            if (method != job["method"] or options != job["options"] or declarations != job["declarations"]
                    or request != job["request"] or axis != job["axis"]):
                raise ValueError("Saved evaluation request differs from its resolved backend inputs")
            subjects = _evaluation_targets(records, options, declarations, method)
            if {record["id"]: value_digest(record) for record in subjects} != job["subject_sha256s"]:
                raise ValueError("Resolved evaluation subjects differ from the frozen job")
            context.update(declarations)
            context["observation_context"] = job["observation_context"]
            if "answer_requests" in job:
                context["answer_requests"] = job["answer_requests"]
            backend = import_module(module)
            with unit_policy(context):
                result = backend.run(context, records, rows, arrays, job["directory"], job["options"])
        result["axis"] = axis
        result["backend_source_sha256"] = digest(backend.__file__)
        result["python"] = platform.python_version()
    except ImportError as exc:
        result = {"outcome": "unavailable", "reason": str(exc), "results": []}
        exit_code = 1
    except Exception as exc:
        traceback.print_exc()
        result = {"outcome": "failed", "reason": f"{type(exc).__name__}: {exc}", "results": []}
        exit_code = 1
    write_json(job["directory"] + "/result.json", result)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
