"""Lossless study storage: candidate state is separate from shared source context.

Only whole, explicit context fields are shared. Equations, coefficients, member
weights, candidate IDs, failure reasons and order are never deduplicated. The
single file is the existing study checksum/atomic-write boundary, with no paths
to chase or external context dependencies. Readers share immutable source
context; equations, fitted coefficients and candidate state remain independent.
"""

import hashlib
import json
from pathlib import Path

from .data import digest, read_json, write_json

MAX_HYPOTHESIS_BYTES = 100_000_000


def discovery_subject_id(summary, attempt_id, kind, *, local_id=None):
    """Qualify a trial-local candidate or output with the published run identity."""
    name = f"{summary['engine']}/{summary['seed']}"
    if local_id is not None:
        name += f"/{local_id}"
    return f"{name}~{attempt_id[:16]}@{kind}"


def bundle_subject_id(path):
    """Name the receiving Study subject without losing its saved source identity."""
    path = Path(path)
    return path.stem + "/" + digest(path)[:12] + "@bundle"


def relation_subject_id(path, candidate_id):
    """Name the selected frozen relation consistently at its receiving location."""
    path = Path(path)
    return path.stem + "/" + (candidate_id or digest(path)[:12])

_CONTEXT_FIELDS = frozenset(
    {
        "origin",
        "variables",
        "target",
        "source_schema",
        "native_metadata",
        "source_constraints",
        "source_operators",
        "input_geometry",
        "execution_domain",
        "applicable_schema",
    }
)


def _encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _checksum(value):
    return hashlib.sha256(_encoded(value).encode("utf-8")).hexdigest()


def record_state_digest(record, *, context_sha256=None):
    """Bind independent state to context content, never to a local pool index.

    This is byte identity, not mathematical equivalence or scientific identity.
    In a pool the context digest is computed once and passed by its owner.
    """
    context = {key: value for key, value in record.items() if key in _CONTEXT_FIELDS}
    private = {key: value for key, value in record.items() if key not in _CONTEXT_FIELDS}
    return _checksum({"context_sha256": context_sha256 or _checksum(context), "record": private})


def execution_record(record, *, evidence_digests=None):
    """Keep the executable closure; reference unrelated search/run history.

    This only removes named historical origin fields. All equation/member state,
    guards, coefficient conditions, frozen coordinates and inherited bindings
    remain in the record. The full origin stays in the report hypothesis pool.
    """
    from copy import deepcopy

    result = deepcopy(record)
    if result.get("discovery_origin"):
        check = result["native_check"]
        for field in ("reference_predictions", "real_valid"):
            if field in check:
                check.pop(field)
    if record.get("kind") == "native_result" and record.get("native_output_id"):
        from .profile_evidence import native_output_evidence

        result["native_evidence"] = native_output_evidence(record)
    origin = record.get("origin")
    if not isinstance(origin, dict):
        return result
    historical = {"profile_evidence"}
    if record.get("kind") != "native_result" or record.get("native_output_id"):
        historical.add("summary")
    retained = {key: value for key, value in origin.items() if key not in historical}
    omitted = {}
    evidence_digests = {} if evidence_digests is None else evidence_digests
    for key in historical & origin.keys():
        value = origin[key]
        if id(value) not in evidence_digests:
            evidence_digests[id(value)] = _checksum(value)
        omitted[key] = evidence_digests[id(value)]
    if omitted:
        retained["omitted_run_evidence"] = {"sha256s": omitted,
            "scope": "Historical search/run evidence remains in the source report; not required to execute this frozen subject"}
    result["origin"] = retained
    return result


def _immutable(*args, **kwargs):
    raise TypeError("Shared hypothesis context is immutable; create a new declaration instead")


class _SharedDict(dict):
    """JSON-compatible source evidence that is safe to share and deepcopy."""

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = __ior__ = _immutable

    def __deepcopy__(self, memo):
        return self


class _SharedList(list):
    __setitem__ = __delitem__ = append = clear = extend = insert = pop = remove = reverse = sort = _immutable
    __iadd__ = __imul__ = _immutable

    def __deepcopy__(self, memo):
        return self


def _shared(value, memo):
    if isinstance(value, (_SharedDict, _SharedList)):
        return value
    if isinstance(value, (dict, list)):
        if id(value) not in memo:
            memo[id(value)] = (
                _SharedDict({key: _shared(item, memo) for key, item in value.items()})
                if isinstance(value, dict) else _SharedList(_shared(item, memo) for item in value)
            )
        return memo[id(value)]
    return value


def share_contexts(records):
    """Freeze source declarations before candidate copies or evaluation begin."""
    memo = {}
    for record in records:
        for key in _CONTEXT_FIELDS & record.keys():
            record[key] = _shared(record[key], memo)
    return records


def _check_records(records, *, unique):
    if not isinstance(records, list):
        raise ValueError("Hypothesis records must be a list")
    ids = set()
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("id"), str) or not record["id"]:
            raise ValueError("Each hypothesis needs a nonempty string id")
        if unique and record["id"] in ids:
            raise ValueError("Duplicate hypothesis id")
        ids.add(record["id"])


def pack_hypotheses(records):
    """Represent every record, factoring identical source context once.

    Index by canonical JSON bytes, not Python equality (which conflates True,
    1 and 1.0). Check the bytes too, so a digest collision cannot merge context.
    No candidate is dropped or changed, including rejected/native-only output.
    """
    _check_records(records, unique=False)
    contexts, context_digests, entries, index, identities = [], [], [], {}, {}
    for record in records:
        context = {key: value for key, value in record.items() if key in _CONTEXT_FIELDS}
        # Contexts read from a pool share immutable objects. Reuse that exact
        # context within this call; distinct objects still compare typed bytes.
        identity = tuple((key, id(value)) for key, value in sorted(context.items()))
        reference = identities.get(identity)
        if reference is None:
            encoded = _encoded(context)
            checksum = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
            matches = index.setdefault(checksum, [])
            reference = next((i for i, prior in matches if prior == encoded), None)
            if reference is None:
                reference = len(contexts)
                contexts.append(context)
                context_digests.append(checksum)
                matches.append((reference, encoded))
            identities[identity] = reference
        entries.append(
            {
                "context": reference,
                "record": {key: value for key, value in record.items() if key not in _CONTEXT_FIELDS},
                "sha256": record_state_digest(record, context_sha256=context_digests[reference]),
            }
        )
    return {"schema_version": 2, "kind": "hypothesis_pool", "contexts": contexts,
            "context_sha256s": context_digests, "records": entries}


def checked_context_digest(context, expected):
    if not isinstance(context, dict) or set(context) - _CONTEXT_FIELDS:
        raise ValueError("Invalid shared hypothesis context")
    actual = _checksum(context)
    if actual != expected:
        raise ValueError("Shared hypothesis context checksum differs")
    return actual


def resolve_hypothesis_entry(entry, context):
    """Resolve a private state using its already verified shared context."""
    if not isinstance(entry, dict) or set(entry) != {"context", "record", "sha256"}:
        raise ValueError("Invalid hypothesis entry")
    reference, candidate = entry["context"], entry["record"]
    if type(reference) is not int or reference < 0:
        raise ValueError("Invalid hypothesis context reference")
    if not isinstance(candidate, dict) or set(candidate) & _CONTEXT_FIELDS:
        raise ValueError("Candidate cannot override shared context")
    shared, context_sha256 = context(reference)
    record = {**shared, **candidate}
    checksum = record_state_digest(record, context_sha256=context_sha256)
    if entry["sha256"] != checksum:
        raise ValueError("Independent hypothesis state checksum differs")
    return record, checksum


def unpack_hypotheses(payload, *, with_digests=False):
    """Read each immutable context once and keep candidate state separate.

    Copying a candidate copies its own equation and coefficients, while source
    ledgers and frozen schemas retain their identity. Storage remains data-only;
    no context registry, cache or separate lifecycle is needed.
    """
    if (
        not isinstance(payload, dict)
        or set(payload) != {"schema_version", "kind", "contexts", "context_sha256s", "records"}
        or type(payload["schema_version"]) is not int
        or payload["schema_version"] != 2
        or payload["kind"] != "hypothesis_pool"
        or not isinstance(payload["contexts"], list)
        or not isinstance(payload["context_sha256s"], list)
        or not isinstance(payload["records"], list)
    ):
        raise ValueError("Unsupported hypothesis storage format")
    contexts = payload["contexts"]
    if len(contexts) != len(payload["context_sha256s"]):
        raise ValueError("Shared hypothesis context checksum differs")
    context_digests = [checked_context_digest(context, expected)
                       for context, expected in zip(contexts, payload["context_sha256s"], strict=True)]
    memo = {}
    contexts = [_shared(context, memo) for context in contexts]
    records, digests, used = [], [], set()

    def context(reference):
        if reference >= len(contexts):
            raise ValueError("Invalid hypothesis context reference")
        return contexts[reference], context_digests[reference]

    for entry in payload["records"]:
        record, checksum = resolve_hypothesis_entry(entry, context)
        records.append(record)
        digests.append(checksum)
        used.add(entry["context"])
    if used != set(range(len(contexts))):
        raise ValueError("Unreferenced hypothesis context")
    _check_records(records, unique=False)
    return (records, digests) if with_digests else records


def write_hypotheses(path, records, *, max_bytes=MAX_HYPOTHESIS_BYTES):
    """Use the same data-only context representation at the atomic file boundary."""
    _check_records(records, unique=True)
    if type(max_bytes) is not int or not 0 < max_bytes <= MAX_HYPOTHESIS_BYTES:
        raise ValueError(f"Hypothesis write budget must be within its {MAX_HYPOTHESIS_BYTES} byte reader limit")
    return write_json(path, pack_hypotheses(records), indent=None, max_bytes=max_bytes)


def read_hypotheses(path):
    size = Path(path).stat().st_size
    if size > MAX_HYPOTHESIS_BYTES:
        raise ValueError(f"Hypothesis artifact {Path(path).name} has {size} bytes; reader limit is {MAX_HYPOTHESIS_BYTES} bytes")
    records = unpack_hypotheses(read_json(path))
    _check_records(records, unique=True)
    for record in records:
        validate_hypothesis(record)
    return records


def validate_hypothesis(record):
    if record.get("kind") == "native_result" and record.get("native_output_id"):
        from .profile_evidence import native_output_evidence

        native_output_evidence(record)
    if record.get("kind") == "native_result" and record.get("formal_declaration") is not None:
        from .formula import _validate_declaration

        _validate_declaration(record["formal_declaration"])
