"""Freeze row identity and partitions before exposing training arrays to engines."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import tempfile
import warnings
from contextlib import contextmanager, suppress
from copy import deepcopy
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd

from ._version import package_identity, runtime_identity
from .coordinates import freeze_input_geometry, input_variables, map_input_values, validate_input_geometry
from .domains import validate_input_domain, within_bounds
from .problem import problem_document
from .units import (
    UNIT_RESOLVER,
    apply_coordinate,
    declared_unit_labels,
    freeze_unit_definitions,
    frozen_coordinate,
    public_unit,
    quantity_conversion,
    quantity_role,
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


def read_json(path):
    """One strict boundary for configurations, plans, options and saved artifacts."""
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
        return number

    return json.loads(
        Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=unique_object,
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


def read_observations(path, *, identifiers=("sample_id",), optional_identifiers=(), columns=None):
    """IDs are literal strings, including leading zeroes; never infer them from numbers."""
    # Read the header as data, before pandas can rename ambiguous columns.
    # Let pandas own compression, encoding and source handling for both reads.
    # Its Python parser preserves NULs and rejects malformed header quoting.
    try:
        rows = pd.read_csv(path, header=None, nrows=1, dtype=str, keep_default_na=False, engine="python")
        header = rows.iloc[0].tolist() if len(rows) else []
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError(f"Malformed CSV header: {exc}") from exc
    if not header or any(not name.strip() or "\x00" in name for name in header):
        raise ValueError("CSV header names must be nonempty")
    if len(set(header)) != len(header):
        raise ValueError("Duplicate CSV header names")
    identifiers = tuple(dict.fromkeys(identifiers))
    try:
        with warnings.catch_warnings():
            # pandas otherwise infers an index or drops extra fields, silently
            # shifting IDs/features/targets when data rows exceed header width.
            warnings.simplefilter("error", pd.errors.ParserWarning)
            frame = pd.read_csv(
                path, dtype=dict.fromkeys((*identifiers, *optional_identifiers), str),
                keep_default_na=False, index_col=False, usecols=columns, float_precision="round_trip",
            )
    except (pd.errors.ParserError, pd.errors.ParserWarning) as exc:
        raise ValueError(f"Malformed CSV rows: fields must match the header width: {exc}") from exc
    if any(name not in frame for name in identifiers):
        raise ValueError("Missing declared identity/group column")
    for name in dict.fromkeys((*identifiers, *(name for name in optional_identifiers if name in frame))):
        if frame[name].isna().any() or frame[name].str.strip().eq("").any():
            raise ValueError(f"Missing/empty identifier: {name}")
    return frame


def observation_index(provenance):
    """Read the frozen target-free identities without reopening the observations."""
    saved = provenance["observation_index"]
    if digest(saved["file"]) != saved["sha256"]:
        raise ValueError("Frozen observation identities changed")
    with np.load(saved["file"], allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def frozen_labels(provenance, column):
    """Freeze labels selected by a study; never use a mutable CSV during Final."""
    source = provenance["config"]["data"]["local_path"]
    if digest(source) != provenance["data_sha256"]:
        raise ValueError("Source label metadata changed")
    columns = list(dict.fromkeys(["sample_id", column]))
    frame = read_observations(source, identifiers=columns, columns=columns)
    ids = observation_index(provenance)["sample_id"]
    values = frame.set_index("sample_id", drop=False)[column]
    return {"sample_id": ids, "label": values.loc[ids].to_numpy(dtype=str)}


def external_observation_identity(plan_path, provenance, strata_column, *, comparison_group_column=None):
    """Resolve a separate table and verify its identity without parsing target values."""
    from .units import validate_unit_mapping

    plan = read_json(plan_path)
    if not isinstance(plan, dict) or not {"table", "units", "source"} <= plan.keys() or set(plan) - {
        "table", "units", "source", "history",
    }:
        raise ValueError("External observations require table, units, source and optional history")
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
    for definition in definitions:
        column_to_working(0.0, provenance, definition, units[definition["column"]])

    source = (Path(plan_path).resolve().parent / plan["table"]).resolve()
    checksum = digest(source)
    if checksum == provenance["data_sha256"]:
        raise ValueError("External observations must differ from the prepared source table")
    group = provenance["config"]["split"].get("group_column")
    identity_columns = list(dict.fromkeys(name for name in ("sample_id", group, strata_column, comparison_group_column) if name))
    if provenance["target"]["column"] in identity_columns:
        raise ValueError("External target cannot act as an identity, group or stratum label")
    identity = read_observations(source, identifiers=identity_columns, columns=identity_columns)
    if not len(identity) or identity.sample_id.duplicated().any():
        raise ValueError("External sample IDs must be nonempty and unique")
    original = observation_index(provenance)
    if set(identity.sample_id) & set(original["sample_id"]):
        raise ValueError("External sample IDs overlap the prepared observations")
    if group and set(identity[group]) & set(original["group"]):
        raise ValueError("External group IDs overlap the prepared observations")
    return {
        "table": str(source), "table_sha256": checksum, "source": plan["source"], "units": units, "history": history,
        "group_column": group, "strata_column": strata_column, "comparison_group_column": comparison_group_column,
        "n_rows": len(identity), "n_groups": int(identity[group].nunique()) if group else len(identity),
    }, identity


def load_external_observations(external, identity, provenance, *, include_source=False, include_observation_valid=False):
    """After subject freeze, read external measurements in the saved working coordinates."""
    source = external["table"]
    frame = read_observations(source, identifiers=tuple(identity.columns))
    if digest(source) != external["table_sha256"] or not frame[list(identity.columns)].equals(identity):
        raise ValueError("External observations changed after the audit was frozen")
    units = external["units"]
    target = provenance["target"]
    column = target["column"]
    gaussian_eiv = ((provenance["config"].get("observation_model") or {}).get("errors") or {}).get("kind") == "gaussian_eiv"
    matrix = model_matrix(frame, provenance, {name: unit for name, unit in units.items() if name != column},
                          allow_invalid=True, include_source=include_source or gaussian_eiv)
    observation_valid = None
    if gaussian_eiv:
        from .coordinates import measurement_projection

        _, source_X = matrix
        X, observation_valid = measurement_projection(source_X, provenance.get("input_geometry"))
        matrix = (X, source_X) if include_source else X
    elif include_observation_valid:
        raise ValueError("Source-observation validity is requested only for declared Gaussian EIV measurements")
    y = column_to_working(numeric_matrix(frame, [column])[:, 0], provenance, target, units[column])
    ids = frame.sample_id.to_numpy(dtype=str)
    bounds = target.get("domain")
    outside = ~within_bounds(y, bounds)
    if outside.any() and not gaussian_eiv:
        raise ValueError(
            f"External observed target {column!r} outside declared domain {bounds} "
            f"[{target.get('unit') or 'unit unknown'}] in working coordinates. "
            f"Sample IDs: {ids[outside].tolist()!r}"
        )
    strata = frame[external["strata_column"]].to_numpy(dtype=str) if external["strata_column"] else None
    if include_source:
        X, source_X = matrix
        result = X, y, ids, strata, source_X
    else:
        result = matrix, y, ids, strata
    return (*result, observation_valid) if include_observation_valid else result


def numeric_matrix(frame, columns, *, allow_invalid=False):
    missing = [c for c in columns if c not in frame.columns]
    if missing or len(set(frame.columns)) != len(frame.columns):
        raise ValueError(f"Missing or duplicate columns: {missing}")
    try:
        values = frame.loc[:, columns].to_numpy(copy=True)
        if allow_invalid and values.dtype.kind in "OUS":
            values = values.astype(object)
            for index in np.ndindex(values.shape):
                if isinstance(values[index], str) and not values[index].strip():
                    values[index] = np.nan
        values = np.asarray(values, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Expected numeric columns {columns}: {exc}") from exc
    invalid = np.argwhere(~np.isfinite(values))
    if len(invalid) and not allow_invalid:
        row, col = invalid[0]
        raise ValueError(f"Nonfinite input at row {row}, column {columns[col]}")
    return values


def column_to_working(values, schema, definition, source):
    with unit_policy(schema):
        record = (schema.get("unit_coordinates") or {}).get("columns", {}).get(definition["column"], {})
        if record and source == record["source_unit"] and definition.get("unit") == record["problem_unit"]:
            return apply_coordinate(values, record["scale"], record["offset"])
        a, b = quantity_conversion(source, definition.get("unit"), definition.get("coordinate_role"))
        return apply_coordinate(values, a, b)


def model_output(values, schema, output_unit=None, *, difference=False):
    """Map working values or nonnegative widths to the saved/requested coordinate."""
    if difference:
        from .units import output_width

        return output_width(values, schema, output_unit)
    target = schema.get("target", {})
    public = public_unit(schema, target)
    wanted = output_unit if output_unit is not None else public
    record = (schema.get("unit_coordinates") or {}).get("columns", {}).get(target.get("column"), {})
    values = np.asarray(values, dtype=float)
    if record and wanted == record["source_unit"] and target.get("unit") == record["problem_unit"]:
        return apply_coordinate(
            values,
            abs(record["scale"]) if difference else record["scale"],
            0.0 if difference else record["offset"],
            inverse=True,
        )
    with unit_policy(schema):
        a, b = quantity_conversion(target.get("unit"), wanted, target.get("coordinate_role"))
    return apply_coordinate(values, abs(a) if difference else a, 0.0 if difference else b)


def validate_model_coordinates(schema):
    """Check new model unit maps without changing frozen coordinates or labels.

    A geometry's source variables own public conversion; chart targets do not.
    Bare maps between the same numerical unit coordinate can be explicitly
    authored affine calibrations. Preserve those, while prepared quantity maps
    and changes between unit coordinates must match their declared conversion.
    """
    with unit_policy(schema):
        validate_input_geometry(schema.get("input_geometry"), schema["variables"])
        for definition in [*input_variables(schema), schema.get("target", {})]:
            column = definition.get("column")
            record = frozen_coordinate(schema, definition)
            if record is None:
                continue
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
            except ValueError as error:
                raise ValueError(f"Frozen unit coordinate conflicts with the declared quantity for {column!r}: {error}") from error
            if role == "difference" and offset != 0:
                raise ValueError(f"Frozen unit coordinate difference has a nonzero origin for {column!r}")
            prepared_quantity = "dimension_status" in record or "coordinate_role" in record
            same_numeric_coordinate = np.isclose(expected_scale, 1., rtol=1e-14, atol=0) and expected_offset == 0
            if ((prepared_quantity or not same_numeric_coordinate)
                    and (not np.isclose(scale, expected_scale, rtol=1e-14, atol=0)
                         or not np.isclose(offset, expected_offset, rtol=1e-14, atol=0))):
                raise ValueError(f"Frozen unit coordinate scale/offset conflicts for {column!r}")


def model_matrix(frame, schema, units=None, *, allow_invalid=False, allow_invalid_numeric=False, include_source=False):
    """Shared coordinates; only row evaluation opts into missing/nonfinite numerics.

    Geometry membership and numeric observation validation remain independent.
    """
    from .units import validate_unit_mapping

    variables = input_variables(schema)
    columns = [v["column"] for v in variables]
    supplied = {v["column"]: public_unit(schema, v) for v in variables}
    if units is not None:
        validate_unit_mapping(units, columns)
        supplied.update(units)
    X = numeric_matrix(frame, columns, allow_invalid=allow_invalid_numeric)
    for i, v in enumerate(variables):
        source = supplied[v["column"]]
        # Incompatible declared units remain errors even if every row is invalid.
        column_to_working(np.empty(0), schema, v, source)
        try:
            X[:, i] = column_to_working(X[:, i], schema, v, source)
        except ValueError:
            if not allow_invalid_numeric:
                raise
            for row in range(len(X)):
                try:
                    X[row, i] = column_to_working(X[row, i], schema, v, source)
                except ValueError:
                    X[row, i] = np.nan
    if not allow_invalid_numeric and not np.isfinite(X).all():
        raise ValueError("Unit conversion produced nonfinite input")
    geometry = schema.get("input_geometry")
    working = map_input_values(X, geometry, allow_invalid=allow_invalid) if geometry else X
    return (working, X) if include_source else working


def _partitions(frame, cfg):
    split = cfg["split"]
    if (
        "sample_id" not in frame
        or frame.sample_id.isna().any()
        or frame.sample_id.astype(str).str.strip().eq("").any()
        or frame.sample_id.duplicated().any()
    ):
        raise ValueError("sample_id must be unique, nonempty and present")
    groups = frame[split["group_column"]] if split.get("group_column") else frame.sample_id
    if groups.isna().any():
        raise ValueError("Missing split group")
    if split["method"] == "fixed":
        source = read_observations(split["file"], identifiers=("sample_id", "partition"))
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
    expected = {"train", "selection", "final"} if cfg["evaluation"]["mode"] == "holdout" else {"train", "selection"}
    if set(labels) != expected:
        raise ValueError(f"Expected nonempty partitions {sorted(expected)}, got {set(labels)}")
    check = pd.DataFrame({"group": groups.astype(str), "partition": labels})
    if (check.groupby("group").partition.nunique() > 1).any():
        raise ValueError("A group crosses partitions")
    return labels, groups


def prepare(cfg, directory):
    directory = Path(directory)
    directory.mkdir(parents=True)
    data = cfg["data"]
    group_column = cfg["split"].get("group_column")
    frame = read_observations(data["local_path"], identifiers=["sample_id", *([group_column] if group_column else [])])
    features = data["feature_columns"]
    excluded = {data["target_column"], "sample_id", cfg["split"].get("group_column"), *data["id_columns"]}
    if not features or len(set(features)) != len(features) or set(features) & excluded:
        raise ValueError("Features must be distinct and exclude target, IDs and group columns")
    X = numeric_matrix(frame, features)
    y = numeric_matrix(frame, [data["target_column"]])[:, 0]
    transforms = {}
    for index, column in enumerate([*features, data["target_column"]]):
        unit = data["units"].get(column)
        source = data["source_units"].get(column, unit)
        role = data["coordinate_roles"].get(column)
        scale, offset = quantity_conversion(source, unit, role)
        transforms[column] = {
            "coordinate_role": role,
            "source_unit": source,
            "problem_unit": unit,
            "scale": scale,
            "offset": offset,
            "dimension_status": "known" if unit_spec(unit) is not None else "unknown",
        }
        if index < len(features):
            X[:, index] = apply_coordinate(X[:, index], scale, offset)
        else:
            y = apply_coordinate(y, scale, offset)
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Unit conversion produced nonfinite data")
    variables = [
        {
            "id": f"x{i}",
            "column": c,
            "unit": data["units"].get(c),
            "domain": data["domain"].get(c),
            "coordinate_role": data["coordinate_roles"].get(c),
        }
        for i, c in enumerate(features)
    ]
    measurement_errors = (cfg.get("observation_model") or {}).get("errors", {})
    if measurement_errors.get("kind") == "gaussian_eiv":
        from .eiv import validate_eiv_observations
        validate_eiv_observations(X, y, variables,
            {"column": data["target_column"], "domain": data["domain"].get(data["target_column"])}, cfg)
    else:
        validate_input_domain(X, variables)
        if not within_bounds(y, data["domain"].get(data["target_column"])).all():
            raise ValueError("Observed target outside declared domain")
    if cfg["constraints"]["probes"]:
        validate_input_domain(np.asarray([[p[c] for c in features] for p in cfg["constraints"]["probes"]]), variables)
    source_X = X.copy()
    geometry, variables = freeze_input_geometry(cfg, variables)
    if cfg["constraints"].get("equation_template") is not None:
        from .equation_templates import validate_template

        cfg = deepcopy(cfg)
        data = cfg["data"]
        cfg["constraints"]["equation_template"] = validate_template(
            cfg["constraints"]["equation_template"], variables,
            {"column": data["target_column"], "unit": data["units"].get(data["target_column"]),
             "coordinate_role": data["coordinate_roles"].get(data["target_column"])},
            cfg["search"]["operators"], data["fixed_constants"],
        )
    unit_labels = declared_unit_labels({"config": cfg, "geometry": geometry, "variables": variables})
    observation_valid = None
    if measurement_errors.get("kind") == "gaussian_eiv":
        from .coordinates import measurement_projection
        X, observation_valid = measurement_projection(X, geometry)
    else:
        X = map_input_values(X, geometry)
    labels, groups = _partitions(frame, cfg)
    identity_file = directory / "observation_index.npz"
    np.savez_compressed(
        identity_file,
        sample_id=frame.sample_id.to_numpy(dtype=str),
        group=groups.to_numpy(dtype=str),
        partition=np.asarray(labels, dtype=str),
    )
    paths, counts = {}, {}
    for partition in sorted(set(labels)):
        mask = labels == partition
        path = directory / f"{partition}.npz"
        payload = {"X": X[mask], "source_X": source_X[mask], "y": y[mask], "row_ids": frame.sample_id.to_numpy(dtype=str)[mask]}
        if observation_valid is not None:
            payload["input_observation_valid"] = observation_valid[mask]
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
    provenance = {
        "config": cfg,
        "observation_index": {"file": str(identity_file.resolve()), "sha256": digest(identity_file)},
        "unit_coordinates": {
            "policy": "canonical problem; explicit CSV conversion; all domains/constraints/tolerances in problem units",
            "unit_resolver": UNIT_RESOLVER,
            "unit_definitions": freeze_unit_definitions(unit_labels),
            "columns": transforms,
        },
        "variables": variables,
        "input_geometry": geometry,
        "target": {
            "coordinate_role": data["coordinate_roles"].get(data["target_column"]),
            "column": data["target_column"],
            "unit": data["units"].get(data["target_column"]),
            "domain": data["domain"].get(data["target_column"]),
        },
        "fixed_constants": data["fixed_constants"],
        "partitions": counts,
        "partition_hashes": {k: digest(v) for k, v in paths.items()},
        "data_sha256": digest(data["local_path"]),
        "versions": versions,
        "package_identity": identity,
        "runtime_identity": runtime_identity(),
        "feature_ranges": [
            [float(a), float(b)]
            for a, b in zip(X[labels == "train"].min(axis=0), X[labels == "train"].max(axis=0), strict=True)
        ],
    }
    if cfg["split"]["method"] == "fixed":
        provenance["split_sha256"] = digest(cfg["split"]["file"])
    else:
        provenance["split_sha256"] = hashlib.sha256(
            json.dumps(list(zip(frame.sample_id, labels, strict=True))).encode()
        ).hexdigest()
    metadata_path = Path(data["local_path"]).with_name("metadata.json")
    if metadata_path.is_file():
        provenance["source_metadata"] = read_json(metadata_path)
    provenance.pop("fixed_constants", None)
    provenance.update(problem_document(cfg))
    run = write_json(directory / "run.json", provenance)
    return {"run": str(run.resolve()), **paths}


def load_partition(path, *, include_source=False, include_observation_valid=False):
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
        return result


def load_prepared(refs, provenance, partition, *, include_source=False, include_observation_valid=False):
    if digest(refs[partition]) != provenance["partition_hashes"][partition]:
        raise ValueError(f"Prepared {partition} partition checksum mismatch")
    return load_partition(refs[partition], include_source=include_source, include_observation_valid=include_observation_valid)


def load_prepared_run(prepared):
    """Read one frozen run; partition locations are derived from its directory."""
    path = Path(prepared["run"] if isinstance(prepared, dict) else prepared).resolve()
    if path.is_dir():
        path = path / "run.json"
    provenance = read_json(path)
    from .model import _frozen_units
    from .problem import problem_config

    config = problem_config(provenance)
    _frozen_units({key: provenance[key] for key in (
        "variables", "target", "unit_coordinates", "input_geometry",
    )}, config, reading=True)
    if not {"train"} <= provenance["partition_hashes"].keys() <= {"train", "selection", "final"}:
        raise ValueError("Prepared run must contain only named train/selection/final partitions")
    refs = {"run": str(path), **{role: str(path.with_name(role + ".npz"))
                               for role in provenance["partition_hashes"]}}
    for role, filename in (("review", "input_review.json"), ("study_plan", "study_plan.json")):
        expected = provenance.get("preparation", {}).get(role + "_sha256")
        if expected is not None:
            artifact = path.with_name(filename)
            if digest(artifact) != expected:
                raise ValueError(f"Prepared {role} checksum mismatch")
            refs[role] = str(artifact)
    return refs, provenance


def value_digest(value):
    """Stable existing JSON identity; no model execution or semantic simplification."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
