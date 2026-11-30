#!/usr/bin/env python3
"""Download Yacht and freeze its numeric table and hull-group split.

Python 3.11+; standard library only. No search engine or ClearML.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import random
import zipfile
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

SOURCE_URL = "https://archive.ics.uci.edu/static/public/243/yacht+hydrodynamics.zip"
SOURCE_MEMBER = "yacht_hydrodynamics.data"
FIXED_SOURCE_SHA256 = "aa52b68f88c4bb552187a53ef4c5753fa178f6a36035a3771c5bc04e078487ac"
COLUMNS = [
    "buoyancy_position",
    "prismatic_coefficient",
    "length_displacement_ratio",
    "beam_draught_ratio",
    "length_beam_ratio",
    "froude",
    "resistance",
]
GROUP_COLUMNS = COLUMNS[:5]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def write_csv(path: Path, columns: list[str], rows: list[list[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def fetch_archive(folder: Path, offline: bool) -> bytes:
    archive = folder / "source.zip"
    checksum = folder / "source.sha256"
    if archive.exists():
        data = archive.read_bytes()
        if not checksum.exists() or checksum.read_text().strip() != sha256(data):
            raise ValueError(f"Cached source checksum mismatch: {archive}")
        return data
    if offline:
        raise FileNotFoundError(f"Offline source is missing: {archive}")
    with urlopen(SOURCE_URL, timeout=45) as response:
        data = response.read(10_000_001)
    if len(data) > 10_000_000:
        raise ValueError("Unexpected archive size")
    # Check before keeping bytes. Never extract the archive to arbitrary paths.
    with zipfile.ZipFile(io.BytesIO(data)):
        pass
    archive.write_bytes(data)
    checksum.write_text(sha256(data) + "\n", encoding="ascii")
    return data


def read_rows(archive: bytes) -> list[list[float]]:
    with zipfile.ZipFile(io.BytesIO(archive)) as zipped:
        matches = [p for p in zipped.namelist() if Path(p).name == SOURCE_MEMBER]
        if len(matches) != 1:
            raise ValueError(f"Expected one {SOURCE_MEMBER}, got {matches}")
        raw = zipped.read(matches[0])
    rows = [[float(v) for v in line.split()] for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    if len(rows) != 308:
        raise ValueError(f"Unexpected Yacht row count: {len(rows)}")
    if any(len(row) != len(COLUMNS) or not all(math.isfinite(v) for v in row) for row in rows):
        raise ValueError("Invalid Yacht numeric table")
    return rows


def group_id(row: list[float]) -> str:
    # Keep source numeric precision; do not round near-but-distinct designs together.
    key = json.dumps(row[:len(GROUP_COLUMNS)], separators=(",", ":"))
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def prepare(root: Path, seed: int, offline: bool) -> dict:
    folder = root / "yacht"
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("table.csv", "split.csv", "metadata.json"):
        path = folder / name
        if path.exists():
            raise FileExistsError(f"Use a new Yacht preparation output: {path}")
    archive = fetch_archive(folder, offline)
    rows = read_rows(archive)
    groups = [group_id(row) for row in rows]
    unique = sorted(set(groups))
    random.Random(seed).shuffle(unique)
    final_n = max(1, math.ceil(0.2 * len(unique)))
    selection_n = max(1, math.ceil(0.2 * (len(unique) - final_n)))
    if final_n + selection_n >= len(unique):
        raise ValueError("Not enough groups for three partitions")
    membership = {
        g: ("final" if i < final_n else "selection" if i < final_n + selection_n else "train")
        for i, g in enumerate(unique)
    }
    split_rows = []
    table = []
    for index, (row, group) in enumerate(zip(rows, groups, strict=True)):
        sample = f"yacht-{index:05d}"
        split = membership[group]
        table.append([sample, group, *row])
        split_rows.append([sample, split])
    write_csv(folder / "table.csv", ["sample_id", "group_id", *COLUMNS], table)
    write_csv(folder / "split.csv", ["sample_id", "partition"], split_rows)
    row_counts = Counter(partition for _, partition in split_rows)
    group_counts = Counter(membership.values())
    partitions = {name: {"n_rows": row_counts[name], "n_groups": group_counts[name]}
                  for name in ("train", "selection", "final")}
    archive_sha256 = sha256(archive)
    meta = {
        "dataset": "yacht",
        "uci_id": 243,
        "doi": "10.24432/C5XG7R",
        "license": "CC-BY-4.0",
        "source_url": SOURCE_URL,
        "source_sha256": archive_sha256,
        "table_sha256": sha256((folder / "table.csv").read_bytes()),
        "split_sha256": sha256((folder / "split.csv").read_bytes()),
        "seed": seed,
        "target": COLUMNS[-1],
        "features": COLUMNS[:-1],
        "units": dict.fromkeys(COLUMNS, "1"),
        "group_features": GROUP_COLUMNS,
        "group_definition": "Derived exact feature tuple; not an original experiment identifier",
        "rows": len(rows),
        "groups": len(unique),
        "exact_duplicate_rows": len(rows) - len(set(tuple(row) for row in rows)),
        "split_rule": "Group shuffle seed; ceil(0.2*G) final, ceil(0.2*remaining_G) selection",
        "partitions": partitions,
        "truth_formula": None,
        "pretraining_overlap": "unknown; public dataset is not guaranteed unseen",
        "final_history": "known_exposed" if archive_sha256 == FIXED_SOURCE_SHA256 else "unknown",
    }
    write_json(folder / "metadata.json", meta)
    return {"dataset": "yacht", "rows": len(rows), "groups": len(unique), "partitions": partitions}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New output root for the Yacht table and split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    print(json.dumps(prepare(args.out, args.seed, args.offline), ensure_ascii=False))


if __name__ == "__main__":
    main()
