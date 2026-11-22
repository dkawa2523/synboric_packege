"""Maintained raw generators preserve fixed inputs without model-dependent choices."""
import pytest
from scripts.benchmark_symbolic import synthetic


@pytest.mark.parametrize("case", ["nonlinear_noisy_ood", "dimensional_sparse"])
def test_fixed_raw_data_reproduce_for_the_same_data_seed(case, tmp_path):
    configs = [synthetic(tmp_path / name, case, data_seed=940117) for name in ("first", "second")]
    for name in ("table.csv", "split.csv", "scorer_only.csv"):
        assert (tmp_path / "first" / name).read_bytes() == (tmp_path / "second" / name).read_bytes()
    assert configs[0]["data"]["domain"] == configs[1]["data"]["domain"]
