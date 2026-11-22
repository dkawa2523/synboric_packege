"""Default acquisition stays within the maintained representative dataset."""
import pytest

from scripts import prepare_validation_data as acquisition


@pytest.mark.parametrize("options,expected", [
    ([], ["yacht"]),
    (["--dataset", "yacht"], ["yacht"]),
])
def test_yacht_acquisition_preserves_seed_and_offline_request(options, expected, tmp_path, monkeypatch, capsys):
    calls = []

    def prepare(name, output, seed, offline):
        assert output == tmp_path and offline is True
        calls.append((name, seed))
        return {"dataset": name}

    monkeypatch.setattr(acquisition, "prepare", prepare)
    monkeypatch.setattr("sys.argv", ["prepare_validation_data.py", "--offline", "--out", str(tmp_path), *options])
    acquisition.main()
    assert [name for name, _ in calls] == expected
    assert all(seed == 42 for _, seed in calls)
    assert len(capsys.readouterr().out.splitlines()) == len(expected)
