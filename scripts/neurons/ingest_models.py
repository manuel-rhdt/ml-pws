"""
Ingest ModelSpec training results into a DuckDB database.

Usage:
    python scripts/neurons/ingest_models.py [--scan-dir experiments/neurons] [--db models.duckdb]

Model discovery
---------------
Models are found by walking the experiment tree for
``<name>/version_<n>/run_metadata.json``, not by reading a training config.

Driving the ingest from a config was silently lossy: the joint model reported in
the paper (``joint_neurons`` version 22) is defined in
``dropout40_sweep_config.json``, while the Makefile ingested ``config.json``
alone -- so the documented rebuild command produced a database missing the very
model Figure 2 is built from, and nothing reported an error. The run directories
are the ground truth for what was actually trained, and each already carries a
``run_metadata.json`` recording its neuron indices and hyperparameters.

Rates retention
---------------
``rates`` holds the per-timestep experiment/prediction curves and dominates the
file size: retaining every epoch of every run gives a database far above GitHub's
100 MiB per-file limit, so it could not be distributed with the paper at all.

By default only what is actually read is stored: **the last logged epoch of each
single-neuron model**. That is the sole consumer -- ``figure2.py`` panel A plots
the PSTH of the best single-neuron model. Joint models are 50 channels wide, so
they account for most of the volume while nothing queries their rates.

Nothing downstream loses information, because ``correlations`` -- the aggregate the
other figures and the paper table read, including for the joint models -- is
computed across *every* epoch of *every* run before ``rates`` is written.

Pass ``--keep-all-rates`` for a full-fidelity local database.
"""

import argparse
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import polars as pl

from ml_pws.run_metadata import RUN_METADATA_FILENAME, git_provenance


@dataclass
class ModelSpec:
    name: str
    version: int
    neurons: list[int]
    output_dir: Path
    hidden_size: int
    num_layers: int
    kernel_size: int
    _metrics: pl.DataFrame | None = field(default=None, repr=False)

    @classmethod
    def from_run_metadata(cls, version_dir: Path) -> "ModelSpec":
        """Build a spec from a run's ``run_metadata.json``.

        ``output_dir`` is taken from the directory we found rather than from the
        recorded value, so a run tree that has been moved or copied still ingests.
        """
        meta = json.loads((version_dir / RUN_METADATA_FILENAME).read_text())
        model = meta["model"]
        return cls(
            name=meta["name"],
            version=int(meta["version"]),
            neurons=meta["neurons"],
            output_dir=version_dir.parent,
            hidden_size=model["hidden_size"],
            num_layers=model["num_layers"],
            kernel_size=model["kernel_size"],
        )

    @property
    def primary_key(self) -> str:
        return f"{self.name}/{self.version}"

    @property
    def log_dir(self) -> Path:
        return self.output_dir / f"version_{self.version}"

    def metrics(self):
        if self._metrics is None:
            self._metrics = pl.read_csv(
                self.log_dir / "metrics.csv", schema_overrides={"corr": pl.Float64}
            )
        return self._metrics

    def epoch_val_loss(self):
        metrics = self.metrics().filter(pl.col("val_loss").is_not_null())
        return metrics.select(pl.col("epoch"), pl.col("val_loss"))

    def logged_epochs(self) -> list[int]:
        """Validation epochs that actually have a rates CSV on disk."""
        rates_dir = self.log_dir / "rates"
        return [
            epoch
            for (epoch, _) in self.epoch_val_loss().rows()
            if (rates_dir / f"epoch={epoch}.csv").is_file()
        ]

    def rates(self, epoch) -> pl.DataFrame:
        """Per-timestep experiment/predicted rates for one epoch.

        The CSV columns are channel-indexed (``experiment_rate_0`` ...). ``neuron``
        is the matching entry of ``self.neurons``, so a joint model's channels carry
        their real neuron indices rather than 0..N-1 -- getting this wrong is silent
        and yields confidently mislabelled per-neuron correlations.
        """
        path = self.log_dir / "rates" / f"epoch={epoch}.csv"
        channel_to_neuron = pl.DataFrame({
            "channel": pl.Series(range(len(self.neurons)), dtype=pl.Int32),
            "neuron": pl.Series(self.neurons, dtype=pl.Int32),
        })
        return (
            pl.read_csv(path)
            .with_row_index("t")
            .unpivot(index="t", variable_name="variable", value_name="value")
            .with_columns(
                [
                    pl.col("variable")
                    .str.extract(r"(experiment|predicted)_rate_(\d+)", 1)
                    .alias("group"),
                    pl.col("variable")
                    .str.extract(r"(experiment|predicted)_rate_(\d+)", 2)
                    .cast(pl.Int32)
                    .alias("channel"),
                ]
            )
            .drop("variable")
            .pivot(on="group", index=["t", "channel"], values="value")
            .join(channel_to_neuron, on="channel")
            .drop("channel")
        )

    def correlations(self) -> pl.DataFrame:
        """Per-neuron experiment/prediction correlation at every logged epoch."""
        val_loss_by_epoch = dict(self.epoch_val_loss().rows())
        frames = [
            self.rates(epoch)
            .sql("SELECT neuron, CORR(experiment, predicted) AS correlation FROM self GROUP BY neuron")
            .with_columns(epoch=epoch, val_loss=val_loss_by_epoch[epoch])
            for epoch in self.logged_epochs()
        ]
        return pl.concat(frames) if frames else pl.DataFrame()


def create_schema(con: duckdb.DuckDBPyConnection):
    con.execute("CREATE SEQUENCE IF NOT EXISTS model_id_seq")
    con.execute("""
        CREATE TABLE IF NOT EXISTS models (
            model_id    INTEGER PRIMARY KEY DEFAULT nextval('model_id_seq'),
            name        VARCHAR NOT NULL,
            version     INTEGER NOT NULL,
            hidden_size INTEGER NOT NULL,
            num_layers  INTEGER NOT NULL,
            kernel_size INTEGER NOT NULL,
            neurons     INTEGER[] NOT NULL,
            UNIQUE (name, version)
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS metrics (
            model_id        INTEGER NOT NULL REFERENCES models(model_id),
            epoch           INTEGER,
            step            INTEGER,
            train_loss      FLOAT,
            val_loss        FLOAT,
            corr            FLOAT,
            experiment_rate FLOAT,
            predicted_rate  FLOAT,
            lr_adam         FLOAT
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS rates (
            model_id    INTEGER NOT NULL REFERENCES models(model_id),
            epoch       INTEGER NOT NULL,
            t           INTEGER NOT NULL,
            neuron      INTEGER NOT NULL,
            experiment  FLOAT NOT NULL,
            predicted   FLOAT NOT NULL
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS correlations (
            model_id    INTEGER NOT NULL REFERENCES models(model_id),
            epoch       INTEGER NOT NULL,
            neuron      INTEGER NOT NULL,
            correlation FLOAT NOT NULL
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS pws_estimates (
            model_id        INTEGER NOT NULL REFERENCES models(model_id),
            checkpoint_path VARCHAR NOT NULL,
            N               INTEGER NOT NULL,
            M               INTEGER NOT NULL,
            pws_cutoff      FLOAT   NOT NULL,
            dt              FLOAT   NOT NULL,
            duration        FLOAT   NOT NULL
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS pws_timeseries (
            model_id             INTEGER NOT NULL REFERENCES models(model_id),
            t                    FLOAT   NOT NULL,
            log_conditional      FLOAT,
            log_conditional_std  FLOAT,
            log_marginal         FLOAT,
            log_marginal_std     FLOAT,
            mutual_information   FLOAT,
            mutual_information_std FLOAT
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS pws_resamples (
            model_id   INTEGER NOT NULL REFERENCES models(model_id),
            idx        INTEGER NOT NULL,
            resamples  FLOAT,
            weight_cv  FLOAT
        )
    """)
    # Single row describing how this file was built. Without it a reader cannot tell
    # whether `rates` is complete or trimmed, and the two look identical from a query.
    con.execute("""
        CREATE TABLE IF NOT EXISTS provenance (
            ingested_at   VARCHAR NOT NULL,
            git_commit    VARCHAR,
            git_dirty     BOOLEAN,
            config_path   VARCHAR NOT NULL,
            rates_trimmed BOOLEAN NOT NULL
        )
    """)


def _delete(con: duckdb.DuckDBPyConnection, table: str, model_id: int):
    con.execute(f"DELETE FROM {table} WHERE model_id = ?", [model_id])


def ingest_model(con: duckdb.DuckDBPyConnection, spec: ModelSpec, keep_all_rates: bool = False):
    name, version = spec.name, spec.version

    if not spec.log_dir.exists():
        print(f"  Skipping {spec.primary_key}: log dir not found ({spec.log_dir})")
        return

    # models — upsert and retrieve model_id
    model_id = con.execute("""
        INSERT INTO models (name, version, hidden_size, num_layers, kernel_size, neurons)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT (name, version) DO UPDATE SET
            hidden_size = EXCLUDED.hidden_size,
            num_layers  = EXCLUDED.num_layers,
            kernel_size = EXCLUDED.kernel_size,
            neurons     = EXCLUDED.neurons
        RETURNING model_id
    """, [name, version, spec.hidden_size, spec.num_layers, spec.kernel_size, spec.neurons]).fetchone()[0]

    # metrics — read CSV directly in DuckDB, rename lr-Adam column
    metrics_path = str(spec.log_dir / "metrics.csv")
    _delete(con, "metrics", model_id)
    con.execute("""
        INSERT INTO metrics
        SELECT ?, epoch, step, train_loss, val_loss, corr,
               experiment_rate, predicted_rate, "lr-Adam"
        FROM read_csv(?, types={'corr': 'FLOAT'})
    """, [model_id, metrics_path])

    # correlations — aggregated from the per-epoch rate CSVs in memory, over *every*
    # logged epoch, before anything is written to `rates`. Computing them in DuckDB
    # instead would require inserting all the epochs first, and DuckDB does not
    # reclaim space on DELETE, so trimming afterwards left the file as large as if
    # nothing had been trimmed.
    _delete(con, "correlations", model_id)
    corr = spec.correlations()
    if corr.height:
        # Via numpy rather than polars.to_pandas(), which needs pyarrow -- an extra
        # heavy dependency for a handful of columns.
        corr_df = pd.DataFrame({
            "model_id":    model_id,
            "epoch":       corr["epoch"].to_numpy().astype(np.int32),
            "neuron":      corr["neuron"].to_numpy().astype(np.int32),
            "correlation": corr["correlation"].to_numpy().astype(np.float32),
        })
        con.execute("INSERT INTO correlations SELECT * FROM corr_df")

    # rates — only what is actually plotted. See the module docstring.
    _delete(con, "rates", model_id)
    epochs = spec.logged_epochs()
    if not keep_all_rates:
        # Multi-neuron models are 50 channels wide and nothing reads their rates.
        epochs = [max(epochs)] if epochs and len(spec.neurons) == 1 else []
    rates_dir = spec.log_dir / "rates"
    for epoch in epochs:
        df = pd.read_csv(rates_dir / f"epoch={epoch}.csv")
        N = len(spec.neurons)
        T = len(df)
        exp_cols  = [f"experiment_rate_{i}" for i in range(N)]
        pred_cols = [f"predicted_rate_{i}"  for i in range(N)]
        rates_df = pd.DataFrame({
            "model_id":   model_id,
            "epoch":      epoch,
            "t":          np.repeat(np.arange(T, dtype=np.int32), N),
            "neuron":     np.tile(np.array(spec.neurons, dtype=np.int32), T),
            "experiment": df[exp_cols].to_numpy().ravel().astype(np.float32),
            "predicted":  df[pred_cols].to_numpy().ravel().astype(np.float32),
        })
        con.execute("INSERT INTO rates SELECT * FROM rates_df")

    # pws estimate — optional
    pws_path = spec.log_dir / "pws_estimate.json"
    if pws_path.exists():
        ingest_pws(con, model_id, pws_path)


def ingest_pws(con: duckdb.DuckDBPyConnection, model_id: int, path: Path):
    data = json.loads(path.read_text())
    result = data["pws_result"]

    _delete(con, "pws_estimates", model_id)
    con.execute(
        "INSERT INTO pws_estimates VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            model_id,
            data["checkpoint_path"],
            data["N"],
            data["M"],
            data["pws_cutoff"],
            data["Time discretization dt (s)"],
            data["Duration (s)"],
        ],
    )

    _delete(con, "pws_timeseries", model_id)
    ts = pd.DataFrame({
        "model_id":              model_id,
        "t":                     np.array(result["t"],                    dtype=np.float32),
        "log_conditional":       np.array(result["log_conditional"],      dtype=np.float32),
        "log_conditional_std":   np.array(result["log_conditional_std"],  dtype=np.float32),
        "log_marginal":          np.array(result["log_marginal"],         dtype=np.float32),
        "log_marginal_std":      np.array(result["log_marginal_std"],     dtype=np.float32),
        "mutual_information":    np.array(result["mutual_information"],   dtype=np.float32),
        "mutual_information_std":np.array(result["mutual_information_std"],dtype=np.float32),
    })
    con.execute("INSERT INTO pws_timeseries SELECT * FROM ts")

    _delete(con, "pws_resamples", model_id)
    rs = pd.DataFrame({
        "model_id":  model_id,
        "idx":       np.arange(len(result["resamples"]), dtype=np.int32),
        "resamples": np.array(result["resamples"],  dtype=np.float32),
        "weight_cv": np.array(result["weight_cv"],  dtype=np.float32),
    })
    con.execute("INSERT INTO pws_resamples SELECT * FROM rs")


def discover_specs(scan_dirs: list[Path]) -> list[ModelSpec]:
    """Find every trained run under ``scan_dirs``.

    A run is any ``<name>/version_<n>/`` directory holding both a
    ``run_metadata.json`` and a ``metrics.csv``. Directories missing the metadata
    sidecar are reported rather than skipped silently -- that is the failure mode
    that let the paper's joint model go missing from the database unnoticed.
    """
    specs: list[ModelSpec] = []
    incomplete: list[Path] = []
    for scan_dir in scan_dirs:
        for version_dir in sorted(scan_dir.glob("*/version_*")):
            if not version_dir.is_dir() or not (version_dir / "metrics.csv").is_file():
                continue
            if not (version_dir / RUN_METADATA_FILENAME).is_file():
                incomplete.append(version_dir)
                continue
            specs.append(ModelSpec.from_run_metadata(version_dir))

    if incomplete:
        print(
            f"WARNING: {len(incomplete)} run(s) have metrics.csv but no "
            f"{RUN_METADATA_FILENAME} and were skipped. Backfill them with "
            f"scripts/neurons/backfill_run_metadata.py:"
        )
        for path in incomplete:
            print(f"  {path}")

    specs.sort(key=lambda s: (s.name, s.version))
    return specs


def ingest_all(
    specs: list[ModelSpec],
    db_path: str,
    scan_dirs: list[Path],
    keep_all_rates: bool = False,
):
    con = duckdb.connect(db_path)
    create_schema(con)
    failed = []
    for spec in specs:
        print(f"Ingesting {spec.primary_key}...")
        try:
            ingest_model(con, spec, keep_all_rates=keep_all_rates)
        except Exception as e:
            print(f"  ERROR: {e}")
            failed.append((spec.primary_key, e))

    con.execute("DELETE FROM provenance")
    con.execute(
        "INSERT INTO provenance VALUES (?, ?, ?, ?, ?)",
        [
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
            *(git_provenance().get(k) for k in ("git_commit", "git_dirty")),
            ",".join(str(d) for d in scan_dirs),
            not keep_all_rates,
        ],
    )

    n_models, n_rates = con.execute(
        "SELECT (SELECT COUNT(*) FROM models), (SELECT COUNT(*) FROM rates)"
    ).fetchone()
    con.close()
    print(f"Done. Written to {db_path} ({n_models} models, {n_rates:,} rates rows)")
    if failed:
        print(f"WARNING: {len(failed)} model(s) failed to ingest:")
        for key, err in failed:
            print(f"  {key}: {err}")


def main():
    parser = argparse.ArgumentParser(description="Ingest ModelSpec results into DuckDB")
    parser.add_argument(
        "--scan-dir",
        type=Path,
        nargs="+",
        default=[Path("experiments/neurons")],
        help="Directories to search for <name>/version_<n>/ runs "
             "(default: experiments/neurons)",
    )
    parser.add_argument(
        "--db",
        default="models.duckdb",
        help="Output DuckDB file path (default: models.duckdb)",
    )
    parser.add_argument(
        "--keep-all-rates",
        action="store_true",
        help="Keep rates for every logged epoch instead of only the last. Produces a "
             "much larger file (~10x) that cannot be distributed via GitHub; use for "
             "local exploratory work only.",
    )
    args = parser.parse_args()

    specs = discover_specs(args.scan_dir)
    if not specs:
        raise SystemExit(
            f"No runs found under {', '.join(str(d) for d in args.scan_dir)}. "
            f"Expected <name>/version_<n>/ directories containing metrics.csv "
            f"and {RUN_METADATA_FILENAME}."
        )
    print(f"Discovered {len(specs)} runs under "
          f"{', '.join(str(d) for d in args.scan_dir)}")
    ingest_all(specs, args.db, args.scan_dir, keep_all_rates=args.keep_all_rates)


if __name__ == "__main__":
    main()
