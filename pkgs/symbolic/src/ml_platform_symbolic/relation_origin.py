"""Resolve source provenance once; model checksums never imply native parity."""


def canonical_origin(origin, native_metadata=None):
    result = dict(origin or {})
    metadata = result.get("metadata", {})
    native = native_metadata or {}
    candidates = [
        result,
        metadata.get("origin", {}),
        metadata,
        native,
    ]
    for key in ("engine", "seed", "summary", "profile_evidence", "prepared_run"):
        for candidate in candidates:
            if isinstance(candidate, dict) and candidate.get(key) is not None:
                result[key] = candidate[key]
                break
    return result
