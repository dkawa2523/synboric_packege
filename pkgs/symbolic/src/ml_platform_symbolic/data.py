"""Freeze row identity and partitions before exposing training arrays to engines."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import sqlite3
import tempfile
from contextlib import ExitStack, closing, contextmanager, suppress
from copy import deepcopy
from importlib.metadata import PackageNotFoundError, version
from itertools import chain
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from ._version import package_identity, runtime_identity
from .coordinates import (
    execution_constraints,
    freeze_input_geometry,
    input_variables,
    observation_coordinates,
    target_observation_membership,
    validate_input_geometry,
)
from .domains import validate_bounds
from .problem import problem_document
from .units import (
    UNIT_RESOLVER,
    apply_coordinate,
    apply_quantity_map,
    authored_calibration,
    convert_quantity,
    declared_unit_labels,
    dimension_record,
    freeze_unit_definitions,
    frozen_coordinate,
    physical_value_keys,
    public_unit,
    public_to_working_coefficients,
    quantity_conversion,
    quantity_role,
    resolve_unit_definitions,
    unit_policy,
    unit_spec,
)


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


@contextmanager
def _snapshot(path, expected=None, *, name=None):
    """Read, hash and use the same bytes even if the source pathname changes."""
    checksum = hashlib.sha256()
    with tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024) as snapshot:
        with Path(path).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(chunk)
                snapshot.write(chunk)
        identity = checksum.hexdigest()
        if expected is not None and identity != expected:
            raise ValueError(f"{name or Path(path).name} checksum mismatch")
        snapshot.seek(0)
        yield snapshot, identity


@contextmanager
def directory_lock(path):
    with path.open("r+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise BlockingIOError(f"Another process owns {path}") from error
        yield


def new_directory(path):
    """Assign a new output directory to exactly one run."""
    path = Path(path).absolute()
    try:
        path.mkdir(parents=True)
    except FileExistsError as error:
        raise ValueError(f"Output must be a new directory: {path}") from error
    return path.resolve()


def relative_reference(directory, path):
    """Record the location from its owning artifact directory."""
    path = Path(path).resolve()
    try:
        return Path(os.path.relpath(path, directory)).as_posix()
    except ValueError:  # Separate Windows drives have no relative path.
        return str(path)


@contextmanager
def atomic_open(path, *, mode="w", encoding="utf-8"):
    """Publish a complete local file, keeping the old target on write/replace failure."""
    if mode not in {"w", "wb"}:
        raise ValueError("Atomic publication supports only w or wb mode")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    failure = None
    try:
        with tempfile.NamedTemporaryFile(
            mode=mode, encoding=None if mode == "wb" else encoding, newline=None if mode == "wb" else "",
            dir=path.parent, prefix=f".{path.name[:32]}.", suffix=".pending", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException as exc:
        failure = exc
        raise
    finally:
        if temporary is not None:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass
            except OSError as cleanup_error:
                if failure is None:
                    raise
                failure.add_note(
                    f"Temporary file cleanup failed for {temporary}: "
                    f"{type(cleanup_error).__name__}: {cleanup_error}"
                )


def write_json(path, value, *, indent=2, max_bytes=None):
    """Publish JSON atomically, enforcing an optional UTF-8 budget while writing.

    The limit covers the actual file, not an estimate of Python object size.
    Oversize output leaves the old destination untouched and removes staging.
    """
    if max_bytes is not None and (type(max_bytes) is not int or max_bytes <= 0):
        raise ValueError("JSON byte budget must be a positive integer")
    with atomic_open(path) as stream:
        encoder = json.JSONEncoder(indent=indent, allow_nan=False,
            separators=(",", ":") if indent is None else None)
        size = 0
        for chunk in encoder.iterencode(value):
            size += len(chunk.encode("utf-8"))
            if max_bytes is not None and size > max_bytes:
                raise ValueError(f"JSON artifact {Path(path).name} exceeds {max_bytes} bytes while writing (at least {size} bytes)")
            stream.write(chunk)
    return Path(path)


def write_jsonl(path, records):
    """Stream every record without assembling a second full serialized pool."""
    with atomic_open(path) as stream:
        for record in records:
            json.dump(record, stream, allow_nan=False)
            stream.write("\n")
    return Path(path)


def read_json(path, *, parse_float=float):
    """One strict boundary for configurations, plans, options and saved artifacts."""
    return decode_json(Path(path).read_text(encoding="utf-8-sig"), parse_float=parse_float)


def decode_json(source, *, parse_float=float):
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON setting: {key}; keep one explicit value")
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError(f"Nonfinite JSON number: {value}")

    def finite_float(value):
        number = float(value)
        if not math.isfinite(number):
            invalid_constant(value)
        return number if parse_float is float else parse_float(value)

    return json.loads(
        source, object_pairs_hook=unique_object,
        parse_constant=invalid_constant, parse_float=finite_float,
    )


def verify_inventory(directory, kind, *, required=()):
    """Verify a saved result's current manifest before consuming its evidence."""
    directory = Path(directory).resolve()
    manifest_path = directory / "manifest.json"
    manifest = read_json(manifest_path)
    if manifest.get("schema_version") != 1 or manifest.get("kind") != kind:
        raise ValueError(f"Expected a current saved {kind} result")
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError("Saved result lacks its file inventory")
    actual = {p.relative_to(directory).as_posix() for p in directory.rglob("*")
              if p.is_file() and p != manifest_path}
    if actual != set(files) or not set(required).issubset(actual):
        raise ValueError("Saved result inventory changed")
    for name, expected in files.items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory) or digest(path) != expected:
            raise ValueError("Saved result checksum changed")
    return manifest


def read_observations(path, *, identifiers=("sample_id",), optional_identifiers=(), columns=None, optional_columns=(),
                      literal_columns=(), required_columns=(), checksum=False, expected=None, snapshot=None):
    """Validate every CSV record before projecting or interpreting the selected values."""
    identifiers = tuple(dict.fromkeys(identifiers))
    literals = dict.fromkeys((*identifiers, *optional_identifiers, *literal_columns), str)
    with ExitStack() as contexts:
        location, compression = path, "infer"
        if snapshot is not None:
            location, identity = snapshot
            if expected is not None and identity != expected:
                raise ValueError("Observation source checksum mismatch")
            location.seek(0)
            compression = pd.io.common.infer_compression(str(path), "infer")
        elif checksum or expected is not None:
            location, identity = contexts.enter_context(_snapshot(path, expected, name="Observation source"))
            compression = pd.io.common.infer_compression(str(path), "infer")
        source = contexts.enter_context(pd.io.common.get_handle(location, "r", encoding="utf-8-sig", compression=compression))
        selected = contexts.enter_context(tempfile.SpooledTemporaryFile(
            max_size=1_048_576, mode="w+t", encoding="utf-8", newline=""))
        stream = iter(source.handle)
        starting_line, first = next(((number, line) for number, line in enumerate(stream, 1) if line.strip()), (1, ""))
        reader = csv.reader(chain((first,), stream), strict=True)
        try:
            header = next(reader, [])
        except csv.Error as exc:
            raise ValueError(f"Malformed CSV header: {exc}") from exc
        if not header or any(not name.strip() or "\x00" in name for name in header):
            raise ValueError("CSV header names must be nonempty and contain no NUL")
        if len(set(header)) != len(header):
            raise ValueError("Duplicate CSV header names")
        if set(identifiers) - set(header):
            raise ValueError("Missing declared identity/group column")
        missing = (set(columns or ()) | set(required_columns)) - set(header)
        if missing:
            raise ValueError(f"Missing CSV columns: {sorted(missing)}")
        selected_columns = set(columns or ()) | set(optional_columns) | set(optional_identifiers)
        positions = [i for i, name in enumerate(header) if columns is None or name in selected_columns]
        names = [header[i] for i in positions]
        literal_only = all(name in literals for name in names)
        rows = []
        writer = csv.writer(selected)
        if not literal_only:
            writer.writerow(names)
        try:
            for row in reader:
                if not row:
                    continue
                line_number = starting_line + reader.line_num - 1
                if len(row) != len(header):
                    raise ValueError(f"Malformed CSV rows: fields must match the header width at line {line_number}")
                if any("\x00" in cell for cell in row):
                    raise ValueError(f"Malformed CSV rows: NUL at line {line_number}")
                values = [row[i] for i in positions]
                if literal_only:
                    rows.append(values)
                else:
                    writer.writerow(values)
        except csv.Error as exc:
            raise ValueError(f"Malformed CSV rows at line {starting_line + reader.line_num - 1}: {exc}") from exc
        if literal_only:
            frame = pd.DataFrame(rows, columns=names, dtype=str)
        else:
            selected.seek(0)
            frame = pd.read_csv(selected, dtype=literals, keep_default_na=False, float_precision="round_trip")
    for name in dict.fromkeys((*identifiers, *(name for name in optional_identifiers if name in frame))):
        if frame[name].isna().any() or frame[name].str.strip().eq("").any():
            raise ValueError(f"Missing/empty identifier: {name}")
    return (frame, identity) if checksum else frame


def observation_index(provenance):
    """Read the frozen target-free identities without reopening the observations."""
    saved = provenance["observation_index"]
    with _snapshot(saved["file"], saved["sha256"], name="Frozen observation identities") as (stream, _), \
            np.load(stream, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def observation_identity(declaration, target, group_column, site_column=None):
    """Resolve optional stable identities independently of the table's labels."""
    if declaration is None:
        return None
    if (not isinstance(declaration, dict) or "namespace" not in declaration
            or set(declaration) - {"namespace", "target", "group", "site"}
            or any(not isinstance(v, str) or not v.strip() for v in declaration.values())
            or "group" in declaration and group_column is None
            or "site" in declaration and site_column is None):
        raise ValueError("observation_identity needs a namespace; stable target, group and site names need corresponding columns")
    return {"namespace": declaration["namespace"], "target": declaration.get("target", target),
            **({"group": declaration.get("group", group_column)} if group_column else {}),
            **({"site": declaration.get("site", site_column)} if site_column else {})}


def validate_observation_labels(target, *columns):
    if any(column is not None and (not isinstance(column, str) or not column.strip()) for column in columns):
        raise ValueError("Observation metadata columns must have nonempty names")
    if target in columns:
        raise ValueError("The target cannot act as an identity, group, site or stratum label")


def replicate_site_column(config):
    observation = config.get("observation_model") or {}
    errors = observation.get("errors") or {}
    if "replicate_site_column" in observation:
        return observation["replicate_site_column"]
    return errors.get("covariance", {}).get("replicate_site_column") if errors.get("kind") == "gaussian_eiv" else None


def independent_group_column(config):
    """Use the declared split group or, for repeated observations, the site."""
    return config["split"].get("group_column") or replicate_site_column(config)


def _check_site_group(frame, site, group):
    if site and group and site != group and (frame.groupby(site)[group].nunique() > 1).any():
        raise ValueError("Each replicate site must belong to one independent split group")


def observation_cohort(provenance, partition, *, index=None):
    """Select label identities using the frozen index, without reading measurements."""
    if partition not in provenance["partitions"]:
        return None
    index = observation_index(provenance) if index is None else index
    selected = index["partition"] == partition
    group = independent_group_column(provenance["config"])
    site = replicate_site_column(provenance["config"])
    groups = (sorted(set(index.get("source_group", index.get("independence_group", index["group"]))[
        selected].tolist())) if group else [])
    sites = (sorted(set(index.get("source_site", index["site"])[selected].tolist()))
             if site and site != group else groups if site else [])
    measurement = provenance.get("observation_partitions", {}).get(partition, {})
    return {
        "source": provenance["observation_source"],
        "data_sha256": provenance["data_sha256"], "split_sha256": provenance["split_sha256"],
        "source_collection_sha256": provenance["observation_collection_sha256"],
        "source_scope_sha256": provenance["observation_source_scope_sha256"],
        "collection_sha256": measurement.get("collection_sha256"),
        **({"collection_scope_sha256": measurement["collection_scope_sha256"]}
           if "collection_scope_sha256" in measurement else {}),
        "identity": provenance.get("observation_identity"),
        "target": provenance["target"]["column"], "partition": partition,
        "sample_ids": sorted(set(index.get("source_sample_id", index["sample_id"])[selected].tolist())),
        "group_column": group, "groups": groups,
        "site_column": site, "sites": sites,
    }


DECLARED_FINAL_EXPOSURE = "declared_known_exposed"


def validate_observation_cohort(cohort):
    """Check a serialized labelled-use cohort without the source observations."""
    required = {"source", "data_sha256", "split_sha256", "collection_sha256", "identity",
                "target", "partition", "sample_ids", "group_column", "groups", "site_column", "sites"}
    if not isinstance(cohort, dict) or not required <= cohort.keys():
        raise ValueError("Observation cohort lost its source or identity")
    site = cohort.get("site_column")
    group = cohort["group_column"]
    validate_observation_labels(cohort["target"], group, site)
    optional_digests = {"source_collection_sha256", "source_scope_sha256", "collection_scope_sha256"}
    if (set(cohort) - {"state", *optional_digests} != required
            or any(type(cohort[key]) is not str or len(cohort[key]) != 64 for key in optional_digests & cohort.keys())
            or site is not None and group is None
            or any(type(cohort[name]) is not str or not cohort[name]
                   for name in ("source", "data_sha256", "target", "partition"))
            or any(not isinstance(cohort[name], list) or any(type(v) is not str or not v.strip() for v in cohort[name])
                   or cohort[name] != sorted(set(cohort[name])) for name in ("sample_ids", "groups", "sites"))
            or group is None and cohort["groups"]
            or site is None and cohort["sites"]
            or site is not None and site == group and cohort["sites"] != cohort["groups"]
            or ("state" in cohort and (cohort["partition"] != "final" or cohort["state"] != DECLARED_FINAL_EXPOSURE))
            or observation_identity(cohort["identity"], cohort["target"], group, site) != cohort["identity"]):
        raise ValueError("Observation cohort has inconsistent source, row, group or site labels")


def prepared_cohorts(provenance, partitions=("train", "selection", "final"), *, include_declared_final=False):
    index = observation_index(provenance)
    cohorts = [observation_cohort(provenance, partition, index=index)
               for partition in partitions if partition in provenance["partitions"]]
    if include_declared_final and "final" in provenance["partitions"]:
        cohorts.append({**observation_cohort(provenance, "final", index=index), "state": DECLARED_FINAL_EXPOSURE})
    return cohorts


def table_cohort(table, checksum, identity, *, target, partition, group_column=None, site_column=None, declaration=None,
                 source_scope=None):
    """Build a labelled-use cohort for a new table without carrying its measurements."""
    _check_site_group(identity, site_column, group_column)
    return {
        "source": str(Path(table).resolve()), "data_sha256": checksum, "split_sha256": None,
        **({"source_scope_sha256": source_scope} if source_scope is not None else {}),
        "collection_sha256": None, "target": target, "partition": partition,
        "identity": observation_identity(declaration, target, group_column, site_column),
        "sample_ids": sorted(identity["sample_id"].tolist()),
        "group_column": group_column, "groups": sorted(set(identity[group_column].tolist())) if group_column else [],
        "site_column": site_column, "sites": sorted(set(identity[site_column].tolist())) if site_column else [],
    }


def _history_path(source):
    project_store = os.getenv("SYMBOLIC_OBSERVATION_HISTORY")
    roots = os.getenv("SYMBOLIC_OBSERVATION_ROOTS")
    path = Path(source).resolve()
    if project_store and (not roots or any(path.is_relative_to(root) for root in roots.split(os.pathsep))):
        return Path(project_store).resolve()
    return path.parent / ".symbolic-observation-history.sqlite3"


def overlapping_observations(cohort, previous, *, same_problem=False):
    """Find overlaps for physical rows, independent groups and replicate sites by role."""
    current_identity, previous_identity = cohort.get("identity"), previous.get("identity")
    undeclared = current_identity is None or previous_identity is None
    same_namespace = not undeclared and current_identity["namespace"] == previous_identity["namespace"]
    distinct_namespaces = not undeclared and not same_namespace
    same_ids = bool(cohort["sample_ids"]) and cohort["sample_ids"] == previous["sample_ids"]
    target_matches = (current_identity["target"] == previous_identity["target"] if same_namespace
                      else cohort["target"] == previous["target"])
    source_related = cohort["data_sha256"] == previous["data_sha256"] or (
        cohort.get("source_collection_sha256") is not None
        and cohort["source_collection_sha256"] == previous.get("source_collection_sha256"))
    source_scope = cohort.get("source_scope_sha256")
    source_matches = source_related and source_scope is not None and source_scope == previous.get("source_scope_sha256")
    current_measurement, old_measurement = cohort.get("collection_sha256"), previous.get("collection_sha256")
    current_scope, old_scope = cohort.get("collection_scope_sha256"), previous.get("collection_scope_sha256")
    comparable = same_ids and current_scope is not None and current_scope == old_scope
    comparable &= current_measurement is not None and old_measurement is not None
    measurement_matches = comparable and current_measurement == old_measurement
    source_conflict = source_related and (distinct_namespaces or not source_matches
                                          or comparable and not measurement_matches)
    overlap = {"overlapping_rows": 0, "overlapping_groups": 0, "overlapping_sites": 0}
    if same_namespace:
        basis = "declared observation namespace"
    elif not distinct_namespaces and measurement_matches:
        basis = "matching physical measurements"
    elif source_matches and not source_conflict:
        basis = "matching source bytes or rows and declared coordinates"
    elif same_problem and undeclared and not source_conflict:
        basis = "same problem observation IDs"
    else:
        relevant_ids = (
            set(cohort["sample_ids"]).intersection(previous["sample_ids"])
            or any(cohort.get(role + "_column") is not None
                   and cohort.get(role + "_column") == previous.get(role + "_column")
                   and set(cohort[key]).intersection(previous.get(key, ()))
                   for role, key in (("group", "groups"), ("site", "sites"))))
        if ((source_conflict and relevant_ids) or (undeclared and same_ids and target_matches
                and current_scope is not None and not comparable)):
            overlap["measurement_history_unresolved"] = True
        return overlap
    overlap["overlapping_rows"] = len(set(cohort["sample_ids"]).intersection(previous["sample_ids"]))
    for role in ("group", "site"):
        column = role + "_column"
        current_name = (current_identity.get(role) if same_namespace else None) or cohort.get(column)
        previous_name = (previous_identity.get(role) if same_namespace else None) or previous.get(column)
        if current_name is not None and current_name == previous_name:
            key = "groups" if role == "group" else "sites"
            overlap["overlapping_" + key] = len(set(cohort[key]).intersection(previous.get(key, ())))
    if (same_namespace and cohort.get("site_column") and previous_identity.get("site") is None
            and (previous.get("site_column") or "site_column" not in previous and previous.get("group_column"))
            and current_identity.get("site") != previous.get("site_column")):
        # Historical ledger entries could omit the site role or store only its local spelling.
        overlap["site_history_unresolved"] = True
    if any(overlap.values()):
        overlap.update(same_observed_target=target_matches, overlap_basis=basis)
    return overlap


def confirmed_observation_overlap(evidence):
    return any(evidence.get(key) for key in ("overlapping_rows", "overlapping_groups", "overlapping_sites"))


def inherited_observation_use(records, cohort):
    """Compare with the cohorts that travelled with frozen subjects."""
    overlaps, seen = [], set()
    if cohort is not None:
        for record in records:
            for previous in record.get("origin", {}).get("observation_use", []):
                if id(previous) in seen:
                    continue
                seen.add(id(previous))
                overlap = overlapping_observations(cohort, previous)
                if any(overlap.values()):
                    overlaps.append({"source": "frozen subject observation lineage", "subject_id": record["id"],
                                     "partition": previous["partition"], "state": previous.get("state", "read"),
                                     "data_sha256": previous["data_sha256"], "split_sha256": previous["split_sha256"],
                                     **overlap})
    return overlaps


def _prior_observation_use(connection, cohort, exclude):
    identity = cohort.get("identity") or {}
    # Index a short row anchor and confirm the complete ID set in Python.
    anchor = next(iter(cohort["sample_ids"]), None) if cohort.get("collection_scope_sha256") else None
    rows = connection.execute(
        "SELECT id, state, cohort FROM observation_use WHERE data_sha256 = ? "
        "OR (target = ? AND collection_sha256 = ?) "
        "OR (target = ? AND json_extract(cohort, '$.source_collection_sha256') = ?) "
        "OR (target = ? AND json_extract(cohort, '$.sample_ids[0]') = ?) "
        "OR json_extract(cohort, '$.identity.namespace') = ? ORDER BY rowid",
        (cohort["data_sha256"], cohort["target"], cohort["collection_sha256"],
         cohort["target"], cohort.get("source_collection_sha256"), cohort["target"], anchor,
         identity.get("namespace")),
    )
    evidence = []
    for identifier, state, saved in rows:
        if identifier in exclude:
            continue
        previous = json.loads(saved)
        overlap = overlapping_observations(cohort, previous)
        if any(overlap.values()):
            evidence.append({"access_id": identifier, "partition": previous["partition"], "state": state,
                             "data_sha256": previous["data_sha256"], "split_sha256": previous["split_sha256"],
                             "binding": previous.get("binding"),
                             **overlap})
    return evidence


def observation_access(cohort, *, reserve=False, binding=None, scope_source=None, exclude=(), inspect_prior=False):
    """Read local history or atomically check and reserve a cohort before using its labels."""
    if cohort is None:
        return None
    path = _history_path(scope_source or cohort["source"])
    writable = os.access(path.parent, os.W_OK) and (not path.exists() or os.access(path, os.W_OK))
    access = {"store": str(path), "cohort_sha256": value_digest(cohort), "partition": cohort["partition"],
              "observation_identity": cohort.get("identity"),
              "reservation": None, "prior_use": [], "status": "available" if writable else "read_only_or_missing"}
    write = reserve and writable
    if not write and not path.is_file():
        return access
    filename = path if write else path.as_uri() + "?mode=ro"
    with closing(sqlite3.connect(filename, uri=not write)) as connection, connection:
        if write:
            # Readers opening a just-created store wait for its schema transaction.
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("CREATE TABLE IF NOT EXISTS observation_use ("
                               "id TEXT PRIMARY KEY, state TEXT NOT NULL, source TEXT NOT NULL, data_sha256 TEXT NOT NULL, "
                               "collection_sha256 TEXT, target TEXT NOT NULL, cohort TEXT NOT NULL)")
            connection.execute("CREATE INDEX IF NOT EXISTS observation_table ON observation_use(data_sha256)")
            connection.execute("CREATE INDEX IF NOT EXISTS observation_namespace ON observation_use("
                               "json_extract(cohort, '$.identity.namespace'), json_extract(cohort, '$.identity.target'))")
            connection.execute("CREATE INDEX IF NOT EXISTS observation_collection ON observation_use("
                               "target, collection_sha256)")
            connection.execute("CREATE INDEX IF NOT EXISTS observation_source_collection ON observation_use("
                               "target, json_extract(cohort, '$.source_collection_sha256'))")
            connection.execute("CREATE INDEX IF NOT EXISTS observation_rows ON observation_use("
                               "target, json_extract(cohort, '$.sample_ids[0]'))")
        elif not connection.execute("SELECT 1 FROM sqlite_master WHERE name = 'observation_use'").fetchone():
            return access
        partition = cohort["partition"]
        if inspect_prior or partition not in {"train", "selection"}:
            access["prior_use"] = _prior_observation_use(connection, cohort, exclude)
        if write:
            declaration = cohort.get("state") == DECLARED_FINAL_EXPOSURE
            identifier = value_digest(cohort) if declaration or partition in {"train", "selection"} else uuid4().hex
            status = DECLARED_FINAL_EXPOSURE if declaration else "reserved"
            event = {**cohort, **({"binding": binding} if binding else {})}
            connection.execute(
                "INSERT OR IGNORE INTO observation_use VALUES (?, ?, ?, ?, ?, ?, ?)",
                (identifier, status, cohort["source"], cohort["data_sha256"], cohort["collection_sha256"],
                 cohort["target"], json.dumps(event, ensure_ascii=False, allow_nan=False)),
            )
            access["reservation"] = identifier
            access["status"] = status
    return access


def known_final_exposure(provenance):
    """Known exposure supplied by the bound observation source or the preparation plan."""
    return (provenance.get("source_metadata", {}).get("final_history") == "known_exposed"
            or provenance.get("preparation", {}).get("final_history") == "known_exposed")


def declare_final_exposure(provenance, *, binding=None):
    """Retain a declared fact about Final independently of its later audit."""
    cohort = observation_cohort(provenance, "final")
    if cohort is not None:
        observation_access({**cohort, "state": DECLARED_FINAL_EXPOSURE}, reserve=True, binding=binding)


def record_observation_read(access, *, cohort=None, exclude=()):
    if access is None:
        return
    identifier = access["reservation"]
    if cohort is not None:
        access["cohort_sha256"] = value_digest(cohort)
    if identifier is None:
        path = Path(access["store"])
        if cohort is not None and path.is_file():
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as connection:
                if connection.execute("SELECT 1 FROM sqlite_master WHERE name = 'observation_use'").fetchone():
                    access["prior_use"] = _prior_observation_use(connection, cohort, exclude)
        return
    with closing(sqlite3.connect(access["store"])) as connection, connection:
        if cohort is not None:
            # Check aliases first identifiable from normalized labels in the same write transaction.
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("SELECT cohort FROM observation_use WHERE id = ?", (identifier,)).fetchone()
            if row is None:
                raise ValueError("Observation use reservation disappeared before recording the read")
            original = json.loads(row[0])
            access["prior_use"] = _prior_observation_use(connection, cohort, (*exclude, identifier))
            connection.execute("UPDATE observation_use SET collection_sha256 = ?, cohort = ? WHERE id = ?",
                (cohort["collection_sha256"], json.dumps({**original, **cohort}, ensure_ascii=False, allow_nan=False), identifier))
        if connection.execute("UPDATE observation_use SET state = 'read' WHERE id = ?", (identifier,)).rowcount != 1:
            raise ValueError("Observation use reservation disappeared before recording the read")
    access["status"] = "read"


def _source_collection_digest(frame, columns, source_scope):
    """Match source tables independently of row order, keeping unopened target text opaque."""
    observations = frame[["sample_id", *sorted(columns)]].sort_values("sample_id")
    identity = hashlib.sha256(source_scope.encode("ascii"))
    identity.update(b"[")
    for start in range(0, len(observations), 8192):
        rows = observations.iloc[start:start + 8192].to_numpy(copy=False).tolist()
        if start:
            identity.update(b",")
        identity.update(json.dumps(rows, separators=(",", ":"), allow_nan=False)[1:-1].encode("ascii"))
    identity.update(b"]")
    return identity.hexdigest()


def observation_source_scope(schema, units=None, *, target_only=False):
    """Bind a raw source fingerprint to the published meanings of its columns."""
    units = {} if units is None else units
    target = schema["target"]
    definitions = (target,) if target_only else (*input_variables(schema), target)
    with unit_policy(schema):
        declarations = [(item["column"], units.get(item["column"], public_unit(schema, item)),
                         quantity_role(item), item.get("quantity_kind")) for item in definitions]
        labels = {unit for _, unit, _, _ in declarations if unit is not None}
        frozen = freeze_unit_definitions(labels)
    return value_digest({"columns": sorted(declarations),
                         "definitions": {label: frozen[label] for label in labels}})


def _measurement_digest(ids, values, schema, definitions, units):
    """Identify the literal readings before numerical conversion, calibration or charting."""
    ids = np.asarray(ids, dtype=str)
    order = np.argsort(ids)
    columns = sorted(range(len(definitions)), key=lambda index: definitions[index]["column"])
    coordinates = []
    encoding = "physical-decimal/v1"
    identity = hashlib.sha256(value_digest({"measurement_ids": ids[order].tolist(), "format": encoding}).encode("ascii"))
    valid = True
    with unit_policy(schema):
        for column in columns:
            definition = definitions[column]
            name = definition["column"]
            unit = units[name] if name in units else public_unit(schema, definition)
            specification = unit_spec(unit)
            role = quantity_role(definition)
            kind = definition.get("quantity_kind")
            if specification is None or not specification.kind_known or (specification.offset and role is None):
                coordinate = [name, role, kind, ["published", unit]]
                # The readings match only within the same unresolved published coordinate.
                key_unit, key_role = "1", None
            else:
                references = [[reference, str(power)] for reference, power in specification.scale_references]
                coordinate = [name, role, kind, ["physical", dimension_record(specification),
                              str(specification.angle), str(specification.cycle), references]]
                key_unit, key_role = specification, role
            coordinates.append(coordinate)
            if not valid:
                continue
            identity.update(b"[")
            identity.update(json.dumps(coordinate, separators=(",", ":"), allow_nan=False).encode("ascii"))
            identity.update(b",[")
            for start in range(0, len(order), 8192):
                keys = physical_value_keys(values[order[start:start + 8192], column], key_unit, key_role)
                if keys is None or any(key is None for key in keys):
                    valid = False
                    break
                if start:
                    identity.update(b",")
                # Feed one logical JSON array regardless of the working batch size.
                identity.update(json.dumps(keys, separators=(",", ":"), allow_nan=False)[1:-1].encode("ascii"))
            identity.update(b"]]")
    return {"sha256": identity.hexdigest() if valid else None,
            "scope_sha256": value_digest({"format": encoding, "coordinates": coordinates})}


def measured_collection_digest(inputs, target):
    """Join the saved input and newly read target evidence."""
    measured = {"inputs": inputs["sha256"], "target": target["sha256"]}
    return {
        "collection_sha256": None if None in measured.values() else value_digest(measured),
        "collection_scope_sha256": value_digest([inputs["scope_sha256"], target["scope_sha256"]]),
    }


def record_observation_collection(access, cohort, frame, schema, units):
    """Record target use, then compare the published physical measurements."""
    record_observation_read(access)
    inputs, target = input_variables(schema), schema["target"]
    definitions = (*inputs, target)
    columns = [definition["column"] for definition in definitions]
    published = frame.loc[:, columns].to_numpy(copy=False)
    cohort["source_scope_sha256"] = observation_source_scope(schema, units)
    cohort.update(measured_collection_digest(
        _measurement_digest(frame.sample_id, published[:, :-1], schema, inputs, units),
        _measurement_digest(frame.sample_id, published[:, -1:], schema, (target,), units),
    ))
    record_observation_read(access, cohort=cohort)


def frozen_labels(provenance, column, *, index=None):
    """Get an observation attribute from the same frozen index as the rows."""
    validate_observation_labels(provenance["target"]["column"], column)
    index = observation_index(provenance) if index is None else index
    config = provenance["config"]
    site = replicate_site_column(config)
    group = config["split"].get("group_column")
    if column == "sample_id":
        return {"sample_id": index["sample_id"], "label": index["sample_id"]}
    if group and column == group:
        return {"sample_id": index["sample_id"], "label": index["group"]}
    if site and column == site:
        return {"sample_id": index["sample_id"], "label": index["site" if group else "independence_group"]}
    stored = provenance["observation_index"]["labels"].get(column)
    if stored is None:
        raise ValueError(f"Observation attribute {column!r} was not frozen; declare it in data.id_columns or the preparation Study plan")
    return {"sample_id": index["sample_id"], "label": index[stored]}


def external_observation_identity(plan_path, provenance, strata_column, *, sources, comparison_group_column=None):
    """Resolve a separate table with its input values and observation identities."""
    from .units import validate_unit_mapping

    plan = read_json(plan_path)
    if not isinstance(plan, dict) or not {"table", "units", "source"} <= plan.keys() or set(plan) - {
        "table", "units", "source", "history", "observation_identity", "unit_definitions",
    }:
        raise ValueError("External observations require table, units, source and optional history, observation_identity or unit_definitions")
    if any(not isinstance(plan[key], str) or not plan[key].strip() for key in ("table", "source")):
        raise ValueError("External table and source must be nonempty strings")
    history = plan.get("history", "unknown")
    if history not in ("unknown", "known_exposed", "declared_unseen"):
        raise ValueError("External history is unknown, known_exposed or declared_unseen")
    definitions = [*input_variables(provenance), provenance["target"]]
    columns = [definition["column"] for definition in definitions]
    units = plan["units"]
    validate_unit_mapping(units, columns)
    if set(units) != set(columns):
        raise ValueError("External units must declare every saved input and target column")
    coordinates = provenance["unit_coordinates"]
    definitions_for_request = resolve_unit_definitions(plan.get("unit_definitions", []),
                                                       existing=coordinates["unit_definitions"])
    scoped = {**provenance, "unit_coordinates": {**coordinates, "unit_definitions": definitions_for_request}}
    with unit_policy(scoped):
        unit_definitions = freeze_unit_definitions(units.values())
    for definition in definitions:
        column_to_working(0.0, scoped, definition, units[definition["column"]])

    source = (Path(plan_path).resolve().parent / plan["table"]).resolve()
    config = provenance["config"]
    group = config["split"].get("group_column")
    independent_group = independent_group_column(config)
    site = replicate_site_column(config)
    identity_columns = list(dict.fromkeys(name for name in (
        "sample_id", group, independent_group, site, strata_column, comparison_group_column) if name))
    validate_observation_labels(provenance["target"]["column"], *identity_columns)
    snapshot = sources.enter_context(_snapshot(source, name="External observation source"))
    identity = read_observations(source, identifiers=identity_columns,
                                 columns=list(dict.fromkeys([*identity_columns, *columns[:-1]])),
                                 literal_columns=columns[:-1], required_columns=columns, snapshot=snapshot)
    checksum = snapshot[1]
    if not len(identity) or identity.sample_id.duplicated().any():
        raise ValueError("External sample IDs must be nonempty and unique")
    cohort = table_cohort(source, checksum, identity, target=provenance["target"]["column"],
                          partition="external", group_column=independent_group, site_column=site,
                          declaration=plan.get("observation_identity"),
                          source_scope=observation_source_scope(scoped, units))
    existing_sites = (config.get("observation_model") or {}).get("site_scope") == "existing_sites"
    overlaps_prepared_sites = False
    for original in prepared_cohorts(provenance):
        overlap = overlapping_observations(cohort, original, same_problem=True)
        if overlap["overlapping_rows"]:
            raise ValueError("External sample IDs overlap the prepared observations")
        if overlap["overlapping_groups"] and (group or not existing_sites):
            raise ValueError("External group IDs overlap the prepared observations")
        if overlap["overlapping_sites"] and not existing_sites:
            raise ValueError("External replicate site IDs overlap the prepared observations")
        overlaps_prepared_sites |= bool(overlap["overlapping_sites"])
    return {
        "table": str(source), "table_sha256": checksum, "source": plan["source"], "units": units, "history": history,
        "unit_definitions": unit_definitions,
        "observation_identity": cohort["identity"],
        "group_column": group, "independence_group_column": independent_group, "replicate_site_column": site,
        **({"site_scope": "existing_sites" if existing_sites else "new_sites",
            "overlaps_prepared_sites": overlaps_prepared_sites} if site else {}),
        "strata_column": strata_column, "comparison_group_column": comparison_group_column,
        "n_rows": len(identity), "n_groups": int(identity[group].nunique()) if group else len(identity),
    }, identity, cohort, snapshot


def _external_schema(external, provenance):
    coordinates = provenance["unit_coordinates"]
    return {**provenance, "unit_coordinates": {
        **coordinates, "unit_definitions": {**coordinates["unit_definitions"], **external["unit_definitions"]},
    }}


def external_audit_inputs(external, frame, provenance, *, gaussian_eiv):
    units = external["units"]
    inputs = {name: unit for name, unit in units.items() if name != provenance["target"]["column"]}
    X, source_X, reasons = model_matrix(
        frame, _external_schema(external, provenance), inputs,
        allow_invalid=True, include_source=True, measurement=gaussian_eiv, include_reasons=True,
    )
    observation_valid = np.equal(reasons, None) if gaussian_eiv else None
    return X, source_X, observation_valid, reasons


def read_external_targets(external, frame, provenance, cohort, access, *, gaussian_eiv, snapshot):
    """Open targets on the same verified bytes used for the frozen external inputs."""
    target = provenance["target"]
    column = target["column"]
    targets = read_observations(external["table"], columns=("sample_id", column), literal_columns=(column,),
                                expected=external["table_sha256"], snapshot=snapshot)
    if not frame.sample_id.equals(targets.sample_id):
        raise ValueError("External observations changed after the audit was frozen")
    frame[column] = targets[column]
    units = external["units"]
    schema = _external_schema(external, provenance)
    record_observation_collection(access, cohort, frame, schema, units)
    values, _ = observed_target(targets, schema, target, units[column], gaussian_eiv=gaussian_eiv,
                                scope="External")
    return values


def observation_columns(schema, units=None):
    """Name the original columns and the units actually used to read them."""
    units = {} if units is None else units
    inputs, target = input_variables(schema), schema["target"]
    return {
        "input_columns": [variable["column"] for variable in inputs],
        "input_units": {variable["column"]: units.get(variable["column"], public_unit(schema, variable))
                        for variable in inputs},
        "target_column": target["column"],
        "target_unit": units.get(target["column"], public_unit(schema, target)),
    }


def _check_numeric_columns(frame, columns):
    missing = [c for c in columns if c not in frame.columns]
    if missing or len(set(frame.columns)) != len(frame.columns):
        raise ValueError(f"Missing or duplicate columns: {missing}")


def numeric_matrix(frame, columns, *, allow_invalid=False):
    _check_numeric_columns(frame, columns)
    source = frame.loc[:, columns].to_numpy(copy=True)
    try:
        values = np.asarray(source, dtype=np.float64)
    except (ValueError, TypeError, OverflowError) as exc:
        if not allow_invalid:
            raise ValueError(f"Expected numeric columns {columns}: {exc}") from exc
        values = np.full(source.shape, np.nan)
        for index in np.ndindex(source.shape):
            with suppress(ValueError, TypeError, OverflowError):
                values[index] = float(source[index])
    if not allow_invalid:
        invalid = np.argwhere(~np.isfinite(values))
        if len(invalid):
            row, col = invalid[0]
            raise ValueError(f"Nonfinite input at row {row}, column {columns[col]}")
    return values


def column_to_working(values, schema, definition, source, *, allow_invalid=False):
    with unit_policy(schema):
        coefficients = public_to_working_coefficients(schema, definition, source_unit=source)
        return apply_quantity_map(values, *coefficients, allow_invalid=allow_invalid)


def observed_target(frame, schema, target, source_unit, *, gaussian_eiv=False, allow_invalid=False, scope="",
                    include_reasons=False):
    """Read observed labels in their declared working coordinate, with row-aligned admission."""
    column = target["column"]
    source = frame[column].to_numpy(copy=False)
    values = column_to_working(source, schema, target, source_unit, allow_invalid=True)
    finite = np.isfinite(values)
    admitted = finite.copy()
    undecided = np.zeros(len(values), dtype=bool)
    if not gaussian_eiv and finite.any():
        inside, known = target_observation_membership(source[finite], schema, target, source_unit)
        admitted[finite] = inside & known
        undecided[finite] = ~known & inside
    if not allow_invalid and not admitted.all():
        failed = ~admitted
        if not finite.all():
            reason = "nonnumeric, nonfinite, or unrepresentable after conversion (overflow/underflow)"
        elif undecided.any():
            reason = "has unresolved membership in the originally declared domain"
        else:
            reason = f"outside declared domain {target.get('domain')}"
        ids = frame["sample_id"] if "sample_id" in frame else frame.index
        raise ValueError(
            f"{scope + ' ' if scope else ''}observed target {column!r} {reason} "
            f"[{target.get('unit') or 'unit unknown'}] in working coordinates. "
            f"Sample IDs: {list(ids[failed])!r}; source values: {frame[column][failed].tolist()!r} "
            f"[{source_unit or 'unit unknown'}]"
        )
    if include_reasons:
        reasons = np.select([~finite, undecided, ~admitted], [
            "observed_target_coordinate_unavailable", "target_domain_membership_unresolved",
            "outside_declared_target_domain",
        ], default=None)
        return values, admitted, reasons
    return values, admitted


def model_output(values, schema, output_unit=None, *, difference=False):
    """Map working values or nonnegative widths to the saved/requested coordinate."""
    if difference:
        from .units import output_width

        return output_width(values, schema, output_unit)
    target = schema.get("target", {})
    public = public_unit(schema, target)
    wanted = output_unit if output_unit is not None else public
    with unit_policy(schema):
        role = quantity_role(target)
        source = target.get("unit")
        calibration = authored_calibration(schema, target, role)
        if calibration is not None:
            source = calibration["source_unit"]
            values = apply_coordinate(values, calibration["scale"], calibration["offset"], inverse=True)
        return convert_quantity(values, source, wanted, role)


def validate_model_coordinates(schema):
    """Check new model unit maps without changing frozen coordinates or labels.

    A geometry's source variables own public conversion; chart targets do not.
    Explicit affine calibrations require the same physical coordinate.
    Unit maps must match the coefficients resolved from their frozen definitions.
    """
    with unit_policy(schema):
        validate_input_geometry(schema.get("input_geometry"), schema["variables"])
        for definition in [*input_variables(schema), schema.get("target", {})]:
            column = definition.get("column")
            record = frozen_coordinate(schema, definition)
            if record is None:
                continue
            origin = record.get("origin")
            if origin not in {"unit", "calibration"}:
                raise ValueError(f"Frozen unit coordinate needs an explicit origin for {column!r}")
            scale, offset = record["scale"], record["offset"]
            role = quantity_role(definition)
            stored_role = record.get("coordinate_role")
            if stored_role not in {None, "value", "difference"}:
                raise ValueError(f"Frozen unit coordinate has an unknown quantity role for {column!r}")
            if stored_role is not None and role is not None and stored_role != role:
                raise ValueError(f"Frozen unit coordinate quantity role conflicts for {column!r}")
            try:
                expected_scale, expected_offset = quantity_conversion(record["source_unit"], definition.get("unit"), role)
                public_unit(schema, definition)
                if origin == "calibration":
                    authored_calibration(schema, definition, role)
            except ValueError as error:
                raise ValueError(f"Frozen unit coordinate conflicts with the declared quantity for {column!r}: {error}") from error
            if role == "difference" and offset != 0:
                raise ValueError(f"Frozen unit coordinate difference has a nonzero origin for {column!r}")
            if origin == "unit" and (scale, offset) != (expected_scale, expected_offset):
                raise ValueError(f"Frozen unit coordinate scale/offset conflicts for {column!r}")
        if "declared_target_domains" in schema:
            from .domains import intersect_bounds

            target = schema["target"]
            domains = schema["declared_target_domains"]
            if not isinstance(domains, list):
                raise ValueError("Frozen target applicability needs its source declarations")
            bounds = [None, None]
            for declaration in domains:
                if (not isinstance(declaration, dict) or set(declaration) != {"unit", "bounds"}
                        or not isinstance(declaration["bounds"], list) or len(declaration["bounds"]) != 2):
                    raise ValueError("Frozen target applicability needs a unit and two declared endpoints")
                role = quantity_role(target)
                scale, _ = quantity_conversion(declaration["unit"], target.get("unit"), role)
                projected = [None if value is None else convert_quantity(value, declaration["unit"], target.get("unit"), role)
                             for value in declaration["bounds"]]
                if scale < 0:
                    projected.reverse()
                validate_bounds(projected)
                bounds = intersect_bounds(bounds, projected)
            if bounds != list(target.get("domain") or [None, None]):
                raise ValueError("Frozen target bounds differ from their source declarations")


def model_matrix(frame, schema, units=None, *, allow_invalid=False, allow_invalid_numeric=False,
                 include_source=False, measurement=False, include_reasons=False):
    """Shared coordinates; row evaluation can retain cells without finite numerics.

    Geometry membership and numeric observation validation remain independent.
    """
    from .units import validate_unit_mapping

    variables = input_variables(schema)
    columns = [v["column"] for v in variables]
    supplied = {v["column"]: public_unit(schema, v) for v in variables}
    if units is not None:
        validate_unit_mapping(units, columns)
        supplied.update(units)
    _check_numeric_columns(frame, columns)
    working, source, reasons = observation_coordinates(
        frame.loc[:, columns].to_numpy(copy=False), schema, list(supplied.values()),
        allow_invalid_numeric=allow_invalid_numeric,
    )
    if not allow_invalid_numeric and not np.isfinite(source).all():
        row, col = np.argwhere(~np.isfinite(source))[0]
        raise ValueError(f"Nonfinite input at row {row}, column {columns[col]} after unit conversion")
    if measurement and not np.isfinite(working).all():
        raise ValueError("Measurement coordinate projection is not representable")
    if not measurement:
        invalid = np.flatnonzero([reason is not None for reason in reasons])
        if len(invalid):
            if not allow_invalid:
                ids = frame.sample_id if "sample_id" in frame else frame.index
                reason = reasons[invalid[0]]
                explanation = {
                    "outside_declared_input_domain": "Input is outside declared domain in the original-coordinate declaration",
                    "input_domain_membership_unresolved": "Input membership in the original domain is unresolved",
                    "input_chart_cannot_preserve_source": "Input chart cannot preserve these original-coordinate observations",
                    "input_coordinate_unrepresentable": "Input coordinate conversion is not representable",
                }[reason]
                raise ValueError(f"{explanation}. Sample IDs: {list(np.asarray(ids)[invalid])!r}")
            working = working.copy()
            working[invalid] = np.nan
    result = (working, source) if include_source else (working,)
    return (*result, reasons) if include_reasons else result if include_source else working


def _partitions(frame, cfg, *, train_only=False):
    split = cfg["split"]
    if (
        "sample_id" not in frame
        or frame.sample_id.isna().any()
        or frame.sample_id.astype(str).str.strip().eq("").any()
        or frame.sample_id.duplicated().any()
    ):
        raise ValueError("sample_id must be unique, nonempty and present")
    group = split.get("group_column")
    site = replicate_site_column(cfg)
    _check_site_group(frame, site, group)
    new_sites = (cfg.get("observation_model") or {}).get("site_scope") != "existing_sites"
    split_key = group or (site if new_sites else None)
    groups = frame[split_key] if split_key else frame.sample_id
    if groups.isna().any():
        raise ValueError("Missing split group")
    if split["method"] == "fixed":
        source, checksum = read_observations(split["file"], identifiers=("sample_id", "partition"), checksum=True)
        if list(source.columns) != ["sample_id", "partition"] or source.sample_id.duplicated().any():
            raise ValueError("split.csv requires unique sample_id,partition columns")
        if set(source.sample_id) != set(frame.sample_id.astype(str)):
            raise ValueError("Split IDs must cover input IDs exactly, without unknown/missing IDs")
        labels = source.set_index("sample_id").partition.loc[frame.sample_id.astype(str)].to_numpy()
    else:
        order = sorted(groups.astype(str).unique())
        np.random.default_rng(split["seed"]).shuffle(order)
        n_final = int(np.ceil(len(order) * split["valid_size"])) if cfg["evaluation"]["mode"] == "holdout" else 0
        n_selection = int(np.ceil((len(order) - n_final) * split["selection_size"]))
        assignments = {
            g: "final" if i < n_final else "selection" if i < n_final + n_selection else "train"
            for i, g in enumerate(order)
        }
        labels = groups.astype(str).map(assignments).to_numpy()
        checksum = value_digest(list(zip(frame.sample_id, labels, strict=True)))
    expected = {"train", "selection", "final"} if cfg["evaluation"]["mode"] == "holdout" else {"train", "selection"}
    if train_only:
        expected = {"train"}
    if set(labels) != expected:
        raise ValueError(f"Expected nonempty partitions {sorted(expected)}, got {set(labels)}")
    check = pd.DataFrame({"group": groups.astype(str), "partition": labels})
    if (check.groupby("group").partition.nunique() > 1).any():
        raise ValueError(f"A {'group' if group else 'replicate site'} crosses partitions")
    return labels, frame[group] if group else frame.sample_id, checksum


def study_label_columns(plan):
    """The observation attributes needed by a Study, beyond the Problem's identities."""
    risk = plan.get("comparison_risk") or {}
    columns = [plan.get("strata_column"), risk.get("group_column") if risk.get("aggregation") == "equal_groups" else None]
    validation = plan.get("validation") or {}
    columns.extend(validation.get(name) for name in ("group_column", "time_column"))
    return tuple(dict.fromkeys(column for column in columns if column is not None))


def write_study_request(path, request, declared):
    """Write the authored decimal tokens alongside the rest of this JSON request."""
    from decimal import Decimal

    if not declared:
        return write_json(path, request)

    def emit(stream, value, tokens):
        if isinstance(value, dict) and isinstance(tokens, dict):
            stream.write("{")
            for index, (key, item) in enumerate(value.items()):
                if index:
                    stream.write(", ")
                stream.write(json.dumps(key) + ": ")
                emit(stream, item, tokens.get(key))
            stream.write("}")
        elif isinstance(value, list) and isinstance(tokens, list):
            stream.write("[")
            for index, (item, token) in enumerate(zip(value, tokens, strict=True)):
                if index:
                    stream.write(", ")
                emit(stream, item, token)
            stream.write("]")
        elif isinstance(value, float) and isinstance(tokens, str):
            number = Decimal(tokens)
            if not number.is_finite() or float(number) != value:
                raise ValueError("Authored Study number differs from its numerical projection")
            stream.write(str(number))
        else:
            json.dump(value, stream, allow_nan=False)

    with atomic_open(path) as stream:
        emit(stream, request, declared)
        stream.write("\n")
    return Path(path)


def save_study_plan(directory, plan, declared=None):
    """Bind the task's effective comparison policy to its preparation."""
    plan = {"purpose": "local_prediction", "question": "Compare equations on fixed Selection rows.", **(plan or {})}
    preparation = {"study_plan_sha256": digest(write_study_request(Path(directory) / "study_plan.json", plan, declared))}
    if plan.get("final_history") == "known_exposed":
        preparation["final_history"] = "known_exposed"
    return preparation


def prepare(cfg, directory, *, label_columns=(), unit_labels=(), study_plan=None, declared_study_fields=None,
            finish=None, record_exposure=True, validation_fold=None):
    """Stage the preparation and publish its run manifest only when complete."""
    directory = Path(directory).absolute()
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists():
        raise ValueError(f"Preparation run_dir must be new: {directory}")
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=directory.parent) as temporary:
        staged = Path(temporary)
        with unit_policy({"unit_coordinates": {"unit_definitions": cfg["data"].get("unit_definitions", {})}}):
            _prepare(cfg, staged, label_columns, unit_labels, study_plan, declared_study_fields, validation_fold)
        refs, provenance = load_prepared_run(staged)
        if finish is not None:
            finish(refs, provenance)
        if record_exposure and known_final_exposure(provenance):
            binding = {key: value for key, value in (
                ("source_metadata", provenance.get("source_metadata_file")),
                ("study_plan_sha256", provenance.get("preparation", {}).get("study_plan_sha256")),
            ) if value is not None}
            declare_final_exposure(provenance, binding=binding)
        destination = new_directory(directory)
        published = []
        try:
            for artifact in sorted(staged.iterdir(), key=lambda path: path.name == "run.json"):
                target = destination / artifact.name
                os.replace(artifact, target)
                published.append(target)
        except BaseException as failure:
            try:
                for path in reversed(published):
                    path.unlink()
                destination.rmdir()
            except OSError as cleanup_error:
                failure.add_note(f"Could not clean incomplete preparation {destination}: {cleanup_error}")
            raise
    return load_prepared_run(destination)[0]


def _prepare(cfg, directory, label_columns, unit_labels, study_plan, declared_study_fields, validation_fold):
    data = cfg["data"]
    group_column = cfg["split"].get("group_column")
    independence_column = independent_group_column(cfg)
    site = replicate_site_column(cfg)
    errors = (cfg.get("observation_model") or {}).get("errors") or {}
    error_group = errors.get("covariance", {}).get("error_group_column") if errors.get("kind") == "gaussian_eiv" else None
    target_column = data["target_column"]
    if target_column in label_columns:
        raise ValueError("A stratum or comparison group cannot read held-out target values as metadata")
    metadata = [name for name in (
        "sample_id", group_column, site, error_group, *data["id_columns"], *label_columns,
    ) if name is not None]
    validate_observation_labels(target_column, *metadata)
    metadata = list(dict.fromkeys(metadata))
    observation_source = Path(data["local_path"]).resolve()
    features = data["feature_columns"]
    frame, data_sha256 = read_observations(
        observation_source, identifiers=metadata, literal_columns=(*features, target_column),
        columns=list(dict.fromkeys([*metadata, *features, target_column])), checksum=True,
    )
    excluded = {target_column, "sample_id", cfg["split"].get("group_column"), *data["id_columns"]}
    if not features or len(set(features)) != len(features) or set(features) & excluded:
        raise ValueError("Features must be distinct and exclude target, IDs and group columns")
    train_only = validation_fold is not None and validation_fold["target"] == "fixed_structure_fit"
    labels, groups, split_sha256 = _partitions(frame, cfg, train_only=train_only)
    deferred = cfg["split"].get("final_labels") == "deferred"
    final = labels == "final"
    if deferred and not final.any():
        raise ValueError("Deferred Final labels require Final rows in the fixed split")
    known_target = ~final
    if deferred and frame.loc[final, target_column].ne("").any():
        raise ValueError("Deferred Final target cells must be empty in the preparation table")
    y = np.full(len(frame), np.nan)
    transforms = {}
    kinds = data.get("quantity_kinds", {})
    declared_domains = data.get("source_domain", {})
    declared_target = cfg.get("_declared_literals", {}).get("data", {}).get("domain", {}).get(
        target_column, declared_domains.get(target_column))
    target = {
        "column": data["target_column"],
        "unit": data["units"].get(data["target_column"]),
        "domain": data["domain"].get(data["target_column"]),
        "coordinate_role": data["coordinate_roles"].get(data["target_column"]),
        **({"quantity_kind": kinds[target_column]} if kinds.get(target_column) is not None else {}),
    }
    for column in [*features, target["column"]]:
        unit = data["units"].get(column)
        source = data["source_units"].get(column, unit)
        role = data["coordinate_roles"].get(column)
        scale, offset = quantity_conversion(source, unit, role)
        transforms[column] = {
            "origin": "unit",
            "coordinate_role": role,
            "source_unit": source,
            "problem_unit": unit,
            "scale": scale,
            "offset": offset,
            "dimension_status": "known" if unit_spec(unit) is not None else "unknown",
        }
    gaussian_eiv = ((cfg.get("observation_model") or {}).get("errors") or {}).get("kind") == "gaussian_eiv"
    variables = [
        {
            "id": f"x{i}",
            "column": c,
            "unit": data["units"].get(c),
            "domain": data["domain"].get(c),
            "coordinate_role": data["coordinate_roles"].get(c),
            **({"quantity_kind": kinds[c]} if kinds.get(c) is not None else {}),
        }
        for i, c in enumerate(features)
    ]
    geometry, variables = freeze_input_geometry(cfg, variables)
    if cfg["constraints"].get("equation_template") is not None:
        from .equation_templates import validate_template

        cfg = deepcopy(cfg)
        data = cfg["data"]
        cfg["constraints"]["equation_template"] = validate_template(
            cfg["constraints"]["equation_template"], variables, target,
            cfg["search"]["operators"], data["fixed_constants"],
        )
    frozen_labels = set(unit_labels) | set(declared_unit_labels({"config": cfg, "geometry": geometry, "variables": variables}))
    unit_coordinates = {
        "policy": "canonical problem; explicit CSV conversion; all domains/constraints/tolerances in problem units",
        "unit_resolver": UNIT_RESOLVER,
        "unit_definitions": freeze_unit_definitions(frozen_labels),
        "columns": transforms,
    }
    target_domains = ([{"unit": transforms[target_column]["source_unit"], "bounds": deepcopy(declared_target)}]
                      if declared_target is not None else [])
    observation_schema = {"variables": variables, "target": target, "input_geometry": geometry,
                          "unit_coordinates": unit_coordinates, "declared_target_domains": target_domains}
    authored = cfg["_declared_requirements"]["required_responses"]
    cfg = {**cfg, "constraints": execution_constraints({
        **cfg["constraints"], "probes": authored["points"], "response_bounds": authored["bounds"],
        "response_checks": authored["checks"],
    }, observation_schema, train=frame.loc[labels == "train", features].to_numpy(copy=False))}
    X, source_X, reasons = model_matrix(
        frame, observation_schema, include_source=True, measurement=gaussian_eiv, include_reasons=True,
    )
    y[known_target], _ = observed_target(
        frame.loc[known_target], observation_schema, target, transforms[target_column]["source_unit"],
        gaussian_eiv=gaussian_eiv,
    )
    observation_valid = None
    if gaussian_eiv:
        from .eiv import validate_eiv_observations

        validate_eiv_observations(source_X[known_target], y[known_target], geometry["source_variables"], target, cfg)
        observation_valid = np.equal(reasons, None)
    identity_file = directory / "observation_index.npz"
    standard_columns = {"sample_id", group_column, site}
    stored_labels = {name: f"label_{i}" for i, name in enumerate(metadata) if name not in standard_columns}
    np.savez_compressed(
        identity_file,
        sample_id=frame.sample_id.to_numpy(dtype=str),
        group=groups.to_numpy(dtype=str),
        partition=np.asarray(labels, dtype=str),
        **({"independence_group": frame[independence_column].to_numpy(dtype=str)}
           if independence_column and independence_column != group_column else {}),
        **({"site": frame[site].to_numpy(dtype=str)} if site and site != independence_column else {}),
        **{key: frame[name].to_numpy(dtype=str) for name, key in stored_labels.items()},
    )
    paths, counts, observation_partitions = {}, {}, {}
    source_definitions = input_variables(observation_schema)
    for partition in sorted(set(labels) | {"selection"}):
        mask = labels == partition
        path = directory / f"{partition}.npz"
        published = frame.loc[mask]
        payload = {"X": X[mask], "source_X": source_X[mask],
                   "row_ids": published.sample_id.to_numpy(dtype=str),
                   "input_text": published.loc[:, features].to_numpy(dtype=str)}
        inputs_digest = _measurement_digest(payload["row_ids"], payload["input_text"],
                                            observation_schema, source_definitions, {})
        observation_partitions[partition] = {"inputs": inputs_digest}
        if partition != "final":
            payload["y"] = y[mask]
            payload["target_text"] = published[target_column].to_numpy(dtype=str)
            target_digest = _measurement_digest(payload["row_ids"], payload["target_text"][:, None],
                                                observation_schema, (target,), {})
            observation_partitions[partition].update(measured_collection_digest(inputs_digest, target_digest))
        elif not deferred:
            payload["target_text"] = published[target_column].to_numpy(dtype=str)
        if observation_valid is not None:
            payload["input_observation_valid"] = observation_valid[mask]
            payload["input_invalid_reason"] = np.where(observation_valid[mask], "", reasons[mask]).astype(str)
        np.savez_compressed(path, **payload)
        paths[partition] = str(path.resolve())
        counts[partition] = {"n_rows": int(mask.sum()), "n_groups": int(groups[mask].nunique())}
    versions = {"python": platform.python_version()}
    for package in ["ml-platform-symbolic", "ml-platform-core", "numpy", "pandas", "scipy", "astropy", "pyerfa",
                    "astropy-iers-data", *cfg["search"]["engines"]]:
        with suppress(PackageNotFoundError):
            versions[package] = version(package)
    identity = package_identity()
    versions["ml-platform-symbolic"] = identity["version"]
    source_scope = observation_source_scope(observation_schema)
    provenance = {
        "prepared_schema_version": 6,
        **({"validation_fold": validation_fold} if validation_fold is not None else {}),
        "preparation": save_study_plan(directory, study_plan, declared_study_fields),
        "config": cfg,
        "observation_index": {"file": identity_file.name, "sha256": digest(identity_file), "labels": stored_labels},
        "unit_coordinates": unit_coordinates,
        "variables": variables,
        "input_geometry": geometry,
        "target": target,
        "declared_target_domains": ([{"unit": transforms[target_column]["source_unit"], "bounds": deepcopy(declared_target)}]
                                    if declared_target is not None else []),
        "fixed_constants": data["fixed_constants"],
        "partitions": counts,
        "partition_hashes": {k: digest(v) for k, v in paths.items()},
        "observation_source": str(observation_source),
        "observation_identity": observation_identity(data.get("observation_identity"), target_column, independence_column, site),
        "data_sha256": data_sha256,
        "split_sha256": split_sha256,
        "observation_source_scope_sha256": source_scope,
        "observation_collection_sha256": _source_collection_digest(frame, transforms, source_scope),
        "observation_partitions": observation_partitions,
        "versions": versions,
        "package_identity": identity,
        "runtime_identity": runtime_identity(),
        "feature_ranges": [
            [float(a), float(b)]
            for a, b in zip(X[labels == "train"].min(axis=0), X[labels == "train"].max(axis=0), strict=True)
        ],
    }
    if data.get("source_metadata") is not None:
        metadata_path = Path(data["source_metadata"]).resolve()
        with _snapshot(metadata_path) as (stream, metadata_sha256):
            source_metadata = decode_json(stream.read().decode("utf-8-sig"))
        if (not isinstance(source_metadata, dict) or source_metadata.get("table_sha256") != data_sha256
                or ("split_sha256" in source_metadata and source_metadata["split_sha256"] != split_sha256)
                or (source_metadata.get("final_history") == "known_exposed"
                    and (source_metadata.get("split_sha256") != split_sha256 or not final.any()))):
            raise ValueError("Explicit source metadata must match the observation table and identified Final split")
        provenance.update(source_metadata=source_metadata, source_metadata_file={
            "path": str(metadata_path), "sha256": metadata_sha256,
        })
    provenance.pop("fixed_constants", None)
    cfg = {**cfg, "data": {key: value for key, value in cfg["data"].items()
                           if key not in {"unit_definitions", "source_domain"}}}
    provenance.update(problem_document(cfg))
    write_json(directory / "run.json", provenance)


def observation_text(arrays, n_rows, n_inputs, *, prefix=""):
    """Read row-aligned original cell spellings from an observation archive."""
    names = prefix + "input_text", prefix + "target_text"
    shapes = (n_rows, n_inputs), (n_rows,)
    readings = []
    for name, shape in zip(names, shapes, strict=True):
        if name not in arrays:
            raise ValueError("Observation evidence lost its original input or target readings")
        values = arrays[name]
        if values.dtype.kind != "U" or values.shape != shape:
            raise ValueError("Original observation readings differ from the saved rows or columns")
        readings.append(values)
    return tuple(readings)


def load_partition(path, *, include_source=False, include_observation_valid=False, include_text=False):
    with np.load(path, allow_pickle=False) as data:
        result = data["X"], data["y"], data["row_ids"]
        if include_source:
            result = *result, data["source_X"]
        if include_observation_valid:
            if "input_observation_valid" not in data:
                raise ValueError("EIV preparation requires saved source-observation validity")
            valid = data["input_observation_valid"]
            if valid.dtype.kind != "b" or valid.shape != (len(result[1]),):
                raise ValueError("EIV preparation requires aligned source-observation validity")
            result = *result, valid
        if include_text:
            input_text, target_text = observation_text(data, len(result[1]), data["source_X"].shape[1])
            original = {"input_text": input_text, "target_text": target_text}
            if include_observation_valid:
                reasons = data["input_invalid_reason"]
                if reasons.dtype.kind != "U" or reasons.shape != valid.shape or not np.array_equal(reasons == "", valid):
                    raise ValueError("EIV preparation requires aligned source-observation validity reasons")
                original["input_invalid_reason"] = reasons
            result = *result, original
        return result


def final_label_request(provenance, path):
    """Declare the pending labels without opening their file."""
    deferred = provenance["config"]["split"].get("final_labels") == "deferred"
    if deferred and path is None:
        raise ValueError("This prepared Final requires a separate --final-labels CSV")
    if path is not None and not deferred:
        raise ValueError("A separate Final label CSV requires split.final_labels=deferred")
    if path is None:
        return None
    table = Path(path).resolve()
    if not table.is_file():
        raise FileNotFoundError("Released Final label CSV is missing: " + str(table))
    target = provenance["target"]["column"]
    return {"table": str(table), "id_column": "sample_id", "target_column": target,
            "source_unit": provenance["unit_coordinates"]["columns"][target]["source_unit"]}


def read_final_release(label_request, sample_ids):
    """Identify a release and its rows before interpreting any target values."""
    path, target = label_request["table"], label_request["target_column"]
    frame, checksum = read_observations(path, identifiers=("sample_id",), literal_columns=(target,), checksum=True)
    if set(frame.columns) != {"sample_id", target}:
        raise ValueError("Final label CSV requires only sample_id and the declared target column")
    keyed = frame.set_index("sample_id", verify_integrity=True)
    if set(keyed.index) != set(sample_ids):
        raise ValueError("Final label IDs must match the frozen Final rows exactly")
    return keyed, checksum


@contextmanager
def open_final_partition(refs, provenance):
    """Keep input preflight and Final target read on the same verified snapshot."""
    with (_snapshot(refs["final"], provenance["partition_hashes"]["final"], name="Prepared final partition") as (stream, _),
          np.load(stream, allow_pickle=False) as arrays):
        yield arrays


def read_final_targets(arrays, provenance, ids, release=None, *, gaussian_eiv, accesses=()):
    definition = provenance["target"]
    target = definition["column"]
    if "y" in arrays.files or ("target_text" in arrays.files) != (release is None):
        raise ValueError("Final target labels do not match the frozen source declaration")
    for access in accesses:
        record_observation_read(access)
    labels = pd.DataFrame({target: arrays["target_text"]}, index=ids) if release is None else release.loc[ids]
    values, _ = observed_target(
        labels, provenance, definition, provenance["unit_coordinates"]["columns"][target]["source_unit"],
        gaussian_eiv=gaussian_eiv, scope="Released Final" if release is not None else "Final",
    )
    text = labels[target].to_numpy(dtype=str)
    target_digest = _measurement_digest(ids, text[:, None], provenance, (definition,), {})
    return values, target_digest, text


def load_prepared(refs, provenance, partition, *, include_source=False, include_observation_valid=False,
                  include_text=False, record_use=True):
    if partition == "final":
        raise ValueError("Final labels are available only through an explicit observation audit")
    with _snapshot(refs[partition], provenance["partition_hashes"][partition], name=f"Prepared {partition} partition") as (stream, _):
        access = (observation_access(observation_cohort(provenance, partition), reserve=True)
                  if record_use and partition in {"train", "selection"} else None)
        result = load_partition(stream, include_source=include_source, include_observation_valid=include_observation_valid,
                                include_text=include_text)
    record_observation_read(access)
    return result


def load_prepared_run(prepared, *, expected_sha256=None):
    """Read one frozen run and resolve its owned or shared evidence."""
    path = Path(prepared["run"] if isinstance(prepared, dict) else prepared).resolve()
    if path.is_dir():
        path = path / "run.json"
    if expected_sha256 is None:
        provenance = read_json(path)
    else:
        with _snapshot(path, expected_sha256, name="Task preparation") as (stream, _):
            provenance = decode_json(stream.read())
    if type(provenance.get("prepared_schema_version")) is not int or provenance["prepared_schema_version"] != 6:
        raise ValueError("Unsupported prepared run format; prepare a new run from the original input")
    index = provenance["observation_index"]
    if (not isinstance(index.get("file"), str) or not index["file"] or Path(index["file"]).is_absolute()
            or not isinstance(index.get("labels"), dict)):
        raise ValueError("Expected the current prepared observation index")
    index["file"] = str((path.parent / index["file"]).resolve())
    from .model import _frozen_units
    from .problem import problem_requirements

    requirements = problem_requirements(provenance)
    config = provenance["config"]
    _frozen_units({key: provenance[key] for key in (
        "variables", "target", "unit_coordinates", "input_geometry",
    )}, {"config": config, "requirements": requirements}, reading=True)
    if not {"train"} <= provenance["partition_hashes"].keys() <= {"train", "selection", "final"}:
        raise ValueError("Prepared run must contain only named train/selection/final partitions")
    source = provenance.get("observation_source")
    if (not isinstance(source, str) or not Path(source).is_absolute()
            or any(type(provenance.get(key)) is not str or len(provenance[key]) != 64
                   for key in ("observation_collection_sha256", "observation_source_scope_sha256"))):
        raise ValueError("Prepared run lacks a current observation source identity; prepare a new run")
    if provenance["observation_source_scope_sha256"] != observation_source_scope(provenance):
        raise ValueError("Prepared observation source scope differs from its frozen coordinates")
    if provenance.get("observation_identity") != observation_identity(
            config["data"].get("observation_identity"), provenance["target"]["column"],
            independent_group_column(config), replicate_site_column(config)):
        raise ValueError("Prepared observation identity differs from its declared source, target or group")
    partitions = provenance["partition_hashes"]
    measurements = provenance.get("observation_partitions", {})
    if (not isinstance(measurements, dict) or not measurements.keys() <= partitions.keys()
            or any(not isinstance(item, dict)
                   or item.keys() != ({"inputs"} if role == "final" else
                                      {"inputs", "collection_sha256", "collection_scope_sha256"})
                   or not isinstance(item["inputs"], dict) or item["inputs"].keys() != {"sha256", "scope_sha256"}
                   or any(value is not None and (not isinstance(value, str) or len(value) != 64)
                          for value in [*item["inputs"].values(), item.get("collection_sha256"),
                                        item.get("collection_scope_sha256")])
                   for role, item in measurements.items())):
        raise ValueError("Prepared measurement identities differ from the frozen partition scope")
    files = provenance.get("partition_files", {role: f"{role}.npz" for role in partitions})
    if (not isinstance(files, dict) or files.keys() != partitions.keys()
            or any(not isinstance(name, str) or not name for name in files.values())):
        raise ValueError("Prepared run partition files differ from its frozen partition scope")
    refs = {"run": str(path), **{role: str((path.parent / name).resolve()) for role, name in files.items()}}
    artifact = path.with_name("study_plan.json")
    if not artifact.is_file() or digest(artifact) != provenance.get("preparation", {}).get("study_plan_sha256"):
        raise ValueError("Prepared study_plan checksum mismatch")
    refs["study_plan"] = str(artifact)
    review = path.with_name("input_review.json")
    if review.is_file():
        refs["review"] = str(review)
    return refs, provenance


def value_digest(value):
    """Stable existing JSON identity; no model execution or semantic simplification."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
