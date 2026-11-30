"""Convert the pinned AI-Descartes Langmuir table without changing its values."""

import csv
import json
from collections import Counter
from decimal import Decimal
from hashlib import sha256
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REVISION = "88bda466c605aaff235c160b5bcb7fc61efd1cf0"
BASE_URL = f"https://raw.githubusercontent.com/IBM/AI-Descartes/{REVISION}"
SOURCES = {
    "langmuir_sun_et_al.dat": "data/langmuir/langmuir_sun_et_al.dat",
    "README.md": "README.md",
    "data-README.md": "data/README.md",
    "LICENSE": "LICENSE",
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    paths = {name: ROOT / "original" / name for name in SOURCES}
    header, *records = paths["langmuir_sun_et_al.dat"].read_text(encoding="ascii").splitlines()
    if header.split() != ["#", "p", "q"] or len(records) != 17:
        raise ValueError("Unexpected source header or row count")
    table, split, previous = [], [], Decimal("-Infinity")
    for i, row in enumerate(records):
        pressure, loading = row.split()
        p, q = Decimal(pressure), Decimal(loading)
        if not p.is_finite() or not q.is_finite() or p <= previous:
            raise ValueError(f"Expected finite values and strictly increasing pressure at source row {i}")
        previous = p
        sample_id = f"sun_{i:02d}"
        table.append((sample_id, pressure, loading))
        partition = "train"
        if i % 5 == 1 and i < 16:
            partition = "selection"
        elif i % 5 == 3:
            partition = "final"
        split.append((sample_id, partition))
    counts = dict(Counter(partition for _, partition in split))
    if counts != {"train": 11, "selection": 3, "final": 3}:
        raise ValueError("The fixed partition must contain 11 Train, 3 Selection and 3 Final observations")

    for name, header, rows in (
        ("table.csv", ["sample_id", "pressure", "loading"], table),
        ("split.csv", ["sample_id", "partition"], split),
    ):
        with (ROOT / name).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)

    metadata = {
        "source": "AI-Descartes copy of Sun et al. (1998), Table 1",
        "source_revision": REVISION,
        "original_publication": (
            "Sun, M. S., Shah, D. B., Xu, H. H. & Talu, O. Adsorption equilibria of C1 to C4 "
            "alkanes, CO2, and SF6 on silicalite. J. Phys. Chem. 102, 1466–1473 (1998)."
        ),
        "benchmark_publication": "https://doi.org/10.1038/s41467-023-37236-y",
        "measurement": "Isobutane adsorption on silicalite at 277 K, AI-Descartes Fig. 5b",
        "upstream_repository_license": "MIT; see original/LICENSE",
        "originals": {
            f"original/{name}": {"url": f"{BASE_URL}/{upstream}", "sha256": digest(paths[name])}
            for name, upstream in SOURCES.items()
        },
        "source_units": {"pressure": "kPa", "loading": "mol/kg"},
        "partition": {
            "rule": "Zero-based source row i. Selection if i % 5 == 1 and i < 16; Final if i % 5 == 3; Train otherwise.",
            "counts": counts,
            "purpose": "Interpolation on the published pressure curve; both pressure endpoints remain in Train.",
        },
        "final_history": "known_exposed",
        "table_sha256": digest(ROOT / "table.csv"),
        "split_sha256": digest(ROOT / "split.csv"),
        "prepare_sha256": digest(__file__),
    }
    with (ROOT / "metadata.json").open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
