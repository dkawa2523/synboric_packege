"""Offline integrity and negative-control checks for maintained mechanism inputs."""

import csv
import hashlib
import json
import unittest
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data" / "partial_equations"
CASES = ("multiplicative", "positive_domain", "wrong_prior", "zero_factor")


def read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class DataIntegrity(unittest.TestCase):
    def test_frozen_observations_and_partitions(self):
        expected = json.loads((DATA / "files_sha256.json").read_text(encoding="utf-8"))
        names = {f"synthetic/{case}/1729/{name}" for case in CASES
                 for name in ("table.csv", "split.csv", "oracle_scoring_only.csv")}
        self.assertEqual(set(expected), names)
        for name, checksum in expected.items():
            self.assertEqual(hashlib.sha256((DATA / name).read_bytes()).hexdigest(), checksum)
        for case in CASES:
            folder = DATA / "synthetic" / case / "1729"
            rows = read(folder / "table.csv")
            split = {row["sample_id"]: row["partition"] for row in read(folder / "split.csv")}
            self.assertEqual(len(rows), 400)
            self.assertEqual(set(split), {row["sample_id"] for row in rows})
            self.assertEqual(set(split), {row["sample_id"] for row in read(folder / "oracle_scoring_only.csv")})
            train = [row for row in rows if split[row["sample_id"]] == "train"]
            selection = [row for row in rows if split[row["sample_id"]] == "selection"]
            self.assertEqual(len(train), 120)
            self.assertEqual(len(selection), 40)
            self.assertTrue(all(abs(float(row["z"])) <= 1 for row in train + selection))
            if case == "zero_factor":
                self.assertTrue(all(float(row["x"]) == 0 for row in train + selection))
            if case == "multiplicative":
                self.assertTrue(any(float(row["x"]) == 0 for row in train))
                self.assertTrue(any(float(row["x"]) != 0 for row in train))


if __name__ == "__main__":
    unittest.main(verbosity=2)
