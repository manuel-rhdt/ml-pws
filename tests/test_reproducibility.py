"""Results reproduce from the published data.

These checks need the files from the data bucket (`make pull-data`, which the tests
fetch on demand), so they are deselected by default; CI runs them with `-m repro`.

  * a generated dataset regenerates from its seed, to floating-point accuracy, so the
    bucket copy is the dataset the code produces;
  * the published checkpoints reproduce the recorded DoE estimates (deterministic: no
    training, no sampling), which are the DoE column of the mixed-factor figure;
  * the published per-epoch rate CSVs rebuild the committed models.duckdb;
  * the data-study figure builds from a clone plus the published rate CSVs.

Particle-filter estimates are Monte Carlo averages and are not compared here.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fsspec")
h5py = pytest.importorskip("h5py")

from ml_pws.data.remote import ensure_local  # noqa: E402

pytestmark = pytest.mark.repro

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "mixed_factor" / "clip5"
# d = 20 covers every rank of the figure; d = 50 one rank (its dataset is 132 MB).
DOE_CASES = [f"d20_rank{r}" for r in (0, 1, 2, 4, 5, 8)] + ["d50_rank5"]


def _datasets(group):
    for key, item in group.items():
        if isinstance(item, h5py.Group):
            yield from ((f"{key}/{k}", v) for k, v in _datasets(item))
        else:
            yield key, item


def test_separable_dataset_regenerates(tmp_path):
    """Same command as the Makefile rule for data/mixed_factor/separable_d20.h5."""
    out = tmp_path / "separable_d20.h5"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/generate_mixed_factor_dataset.py"), "-o", str(out),
         "--d", "20", "--n-train", "8", "--stim-variances", "1", "1", "1", "1", "1"],
        cwd=ROOT, check=True, capture_output=True,
    )
    published = ensure_local("data/mixed_factor/separable_d20.h5", ROOT)
    with h5py.File(published) as a, h5py.File(out) as b:
        a_items, b_items = dict(_datasets(a)), dict(_datasets(b))
        assert sorted(a_items) == sorted(b_items)
        for key, ds in a_items.items():
            np.testing.assert_allclose(b_items[key][()], ds[()], rtol=1e-4, atol=1e-4, err_msg=key)


def test_doe_estimates_reproduce_from_checkpoints():
    results = [f"experiments/mixed_factor/clip5/{case}.json" for case in DOE_CASES]
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts/check_reproduction.py"), *results],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_models_database_rebuilds_from_published_rates(tmp_path):
    """The per-epoch rate CSVs in the bucket rebuild the committed models.duckdb.

    The archive is unpacked over a copy of the tracked training logs, the ingest runs,
    and every table the figures read must equal the committed database.
    """
    import shutil
    import tarfile

    duckdb = pytest.importorskip("duckdb")
    pytest.importorskip("polars")

    archive = ensure_local("data/neuron_rates.tar.xz", ROOT)
    tracked = subprocess.run(
        ["git", "ls-files", "-z", "experiments/neurons"], cwd=ROOT, check=True,
        capture_output=True, text=True,
    ).stdout.split("\0")
    for rel in filter(None, tracked):
        dest = tmp_path / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dest)
    with tarfile.open(archive) as tar:
        tar.extractall(tmp_path, filter="data")

    db = tmp_path / "models.duckdb"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/neurons/ingest_models.py"),
         "--scan-dir", "experiments/neurons", "--db", str(db)],
        cwd=tmp_path, check=True, capture_output=True, env={**os.environ, "PYTHONPATH": str(ROOT)},
    )
    con = duckdb.connect(str(ROOT / "models.duckdb"), read_only=True)
    con.execute(f"ATTACH '{db}' AS rebuilt (READ_ONLY)")
    for table, columns in [
        ("models", "*"), ("metrics", "*"), ("rates", "*"),
        ("correlations", "model_id, epoch, neuron, round(correlation, 6)"),
    ]:
        n_committed = con.execute(f"SELECT count(*) FROM main.{table}").fetchone()[0]
        n_rebuilt = con.execute(f"SELECT count(*) FROM rebuilt.{table}").fetchone()[0]
        assert n_committed == n_rebuilt, f"{table}: {n_rebuilt} rows rebuilt, {n_committed} committed"
        differing = con.execute(
            f"SELECT count(*) FROM (SELECT {columns} FROM main.{table} "
            f"EXCEPT SELECT {columns} FROM rebuilt.{table})"
        ).fetchone()[0]
        assert differing == 0, f"{table}: {differing} committed rows differ from the rebuilt database"


def test_data_study_figure_builds_from_published_rates(tmp_path):
    """The data-study figure rebuilds from a clone plus the published rate CSVs.

    data_study_figure.py fails on any run without its inputs, so a successful exit means
    all 100 runs were plotted. Without the archive it must fail and name `make data-study-rates`.
    """
    import shutil
    import tarfile

    tracked = subprocess.run(
        ["git", "ls-files", "-z", "experiments/neurons_data_study"], cwd=ROOT, check=True,
        capture_output=True, text=True,
    ).stdout.split("\0")
    for rel in filter(None, tracked):
        dest = tmp_path / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dest)
    (tmp_path / "data").mkdir()
    shutil.copy2(ROOT / "data/barmovie0113extended.data", tmp_path / "data")

    def run():
        return subprocess.run(
            [sys.executable, str(ROOT / "scripts/neurons/data_study_figure.py"),
             "--out", str(tmp_path / "data_study.pdf")],
            cwd=tmp_path, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(ROOT)},
        )

    without = run()
    assert without.returncode != 0 and "make data-study-rates" in without.stderr

    archive = ensure_local("data/data_study_rates.tar.xz", ROOT)
    with tarfile.open(archive) as tar:
        tar.extractall(tmp_path, filter="data")
    result = run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "data_study.pdf").stat().st_size > 10_000
