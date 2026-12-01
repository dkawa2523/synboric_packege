"""Maintained raw preparation preserves observations and split definitions."""
import csv
import hashlib
import json
from pathlib import Path

import pytest

from scripts import prepare_validation_data as yacht
from scripts.benchmark_symbolic import synthetic


def test_retained_benchmark_inputs_match_the_published_inventory():
    project = Path(__file__).resolve().parents[1]
    inventory = json.loads((project / "data/manifest.json").read_bytes())
    for entry in inventory["files"]:
        path = project / entry["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], entry["path"]


@pytest.mark.parametrize("case", ["nonlinear_noisy_ood", "dimensional_sparse"])
def test_fixed_raw_data_reproduce_for_the_same_data_seed(case, tmp_path):
    configs = [synthetic(tmp_path / name, case, data_seed=940117) for name in ("first", "second")]
    for name in ("table.csv", "split.csv", "scorer_only.csv"):
        assert (tmp_path / "first" / name).read_bytes() == (tmp_path / "second" / name).read_bytes()
    assert configs[0]["data"]["domain"] == configs[1]["data"]["domain"]


def test_yacht_offline_acquisition_reproduces_fixed_group_split(tmp_path, monkeypatch, capsys):
    source = Path(__file__).resolve().parents[1] / "data/yacht"
    output = tmp_path / "yacht"
    output.mkdir()
    for name in ("source.zip", "source.sha256"):
        (output / name).write_bytes((source / name).read_bytes())
    monkeypatch.setattr("sys.argv", ["prepare_validation_data.py", "--offline", "--out", str(tmp_path)])
    yacht.main()
    summary = json.loads(capsys.readouterr().out)
    expected = json.loads((source / "metadata.json").read_bytes())
    assert summary["partitions"] == expected["partitions"]
    for name in ("table.csv", "split.csv", "metadata.json"):
        assert (output / name).read_bytes() == (source / name).read_bytes()
    with pytest.raises(FileExistsError, match="new Yacht preparation output"):
        yacht.main()


def test_fixed_partial_equation_sources_preserve_observations_and_controls():
    source = Path(__file__).resolve().parents[1] / "data/partial_equations"
    cases = ("multiplicative", "positive_domain", "wrong_prior", "zero_factor")
    files = ("table.csv", "split.csv", "oracle_scoring_only.csv")
    expected = json.loads((source / "files_sha256.json").read_bytes())
    assert set(expected) == {f"synthetic/{case}/1729/{name}" for case in cases for name in files}
    for name, checksum in expected.items():
        assert hashlib.sha256((source / name).read_bytes()).hexdigest() == checksum

    def rows(file):
        with file.open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    for case in cases:
        folder = source / "synthetic" / case / "1729"
        data = rows(folder / "table.csv")
        split = {row["sample_id"]: row["partition"] for row in rows(folder / "split.csv")}
        assert len(data) == len(split) == 400
        assert set(split) == {row["sample_id"] for row in data}
        assert set(split) == {row["sample_id"] for row in rows(folder / "oracle_scoring_only.csv")}
        train = [row for row in data if split[row["sample_id"]] == "train"]
        selection = [row for row in data if split[row["sample_id"]] == "selection"]
        assert len(train) == 120 and len(selection) == 40
        assert all(abs(float(row["z"])) <= 1 for row in train + selection)
        if case == "zero_factor":
            assert all(float(row["x"]) == 0 for row in train + selection)
        if case == "multiplicative":
            zero = {float(row["x"]) == 0 for row in train}
            assert zero == {False, True}
