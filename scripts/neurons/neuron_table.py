"""Per-neuron LaTeX summary table for the main neuron experiment.

One row per neuron, ordered by decreasing firing rate, with the single-neuron and
the collective (joint) model side by side. The two model-dependent quantities get
a two-level header, each spanning a single/collective pair::

                             |      r_dm        |   bits per spike
    neuron | rate | r_dd     | single | collect | single | collect

  * firing rate  -- mean spike rate on the validation (stimulus-repeat) trials.
  * r_dd         -- split-half data-data correlation, the noise ceiling for r_dm.
                    Computed as in ``figure2.py`` / ``data_study_figure.py``.
  * r_dm         -- model-data correlation, read from the ``correlations`` table
                    of the DuckDB (computed as in ``neuron_figures.py``: Pearson
                    r between the experimental PSTH and the model's sampled PSTH).
  * bits/spike   -- validation log-likelihood gain of the model over a constant-
                    rate Poisson process, per spike, in bits. Same definition and
                    formula as ``data_study_figure.py``; positive means the model
                    beats the constant-rate baseline.

Why this script re-runs the models instead of reading ``val_loss`` from the DB:
``data_study_figure.py`` gets bits/spike from the *scalar* ``val_loss`` logged in
metrics.csv, which is the Poisson NLL averaged over batch x neurons x time. For a
single-neuron model that scalar already is the per-neuron NLL, but for the joint
model it is one number covering all 50 neurons, so it cannot give a per-neuron
bits/spike. The per-neuron NLLs are therefore recomputed with one teacher-forced
forward pass per checkpoint. This reproduces the logged ``val_loss`` exactly (the
per-neuron NLLs average back to it), so the split is exact rather than an
approximation.

Note that the ``predicted`` column of the ``rates`` table cannot be used as a
shortcut: it is ``net.sample()``, a free-running autoregressive Poisson rollout,
not the teacher-forced conditional intensity that ``val_loss`` scores.

Epoch selection: bits/spike can only be evaluated where model weights exist, i.e.
at the saved checkpoint (``save_top_k=1`` on ``val_loss``, so the best-val_loss
epoch). By default the correlations are read at that same epoch, so every column
in a row describes the same weights -- and the same weights the PWS estimates use.
Pass ``--corr-epoch last`` to instead take correlations at the final epoch, as
``figure2.py`` does; the two can differ noticeably, since val_loss and corr peak
at different epochs.

Usage:
    python scripts/neurons/neuron_table.py \\
        [--config experiments/neurons/config.json] \\
        [--db models.duckdb] \\
        [--corr-epoch best|last] \\
        [--joint-version N] \\
        [--out reports/tables/neuron_table.tex]
"""

import argparse
import json
import math
import re
from pathlib import Path

import duckdb
import numpy as np
import scipy.io
import torch

from ml_pws.data.neuron_dataset import (
    BIN_WIDTH,
    SECONDS_PER_UNIT,
    NeuronDataSet,
    collate_time_series,
)
from ml_pws.models.neuron_models import SpikeModel, shift_right

BIN_SECONDS = BIN_WIDTH * SECONDS_PER_UNIT  # 10 ms
MISSING = "{---}"


# ── Metrics ───────────────────────────────────────────────────────────────────

def _pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b)))


def bits_per_spike(val_loss, lambda0: np.ndarray):
    """Model log-likelihood gain over a constant-rate Poisson model, in bits/spike.

    Verbatim from ``data_study_figure.py``. ``val_loss`` is the mean Poisson NLL
    per bin (``PoissonNLLLoss(log_input=True)``, i.e. ``lambda - x*log(lambda)``,
    averaged over batch x neurons x time); ``lambda0`` is the per-neuron mean rate
    (the MLE constant model). Called here with a single neuron at a time.
    """
    lambda0 = np.asarray(lambda0, dtype=float)
    n_neurons = lambda0.size
    pos = lambda0 > 0
    ll_const = float(np.sum(lambda0[pos] * (np.log(lambda0[pos]) - 1.0)))
    total_rate = float(lambda0.sum())
    return (-np.asarray(val_loss) * n_neurons - ll_const) / (math.log(2) * total_rate)


def split_half_rdd(x: torch.Tensor) -> np.ndarray:
    """Split-half data-data correlation per neuron from the collated spike counts.

    ``x`` is (trial, neuron, time) over the stimulus-repeat trials. The trials are
    split into two halves and r_dd is the Pearson correlation between the two
    half-PSTHs -- the noise ceiling for r_dm. Mirrors ``split_half_rdd`` in
    ``data_study_figure.py``, reusing the already-binned counts.
    """
    counts = x.numpy().astype(np.float64)
    half = counts.shape[0] // 2
    psth1 = counts[:half].mean(0)
    psth2 = counts[half:].mean(0)
    return np.array([_pearson_r(psth1[i], psth2[i]) for i in range(counts.shape[1])])


# ── Model evaluation ──────────────────────────────────────────────────────────

def find_checkpoint(spec: dict) -> Path | None:
    ckpt_dir = Path(spec["output_dir"]) / f"version_{spec['version']}" / "checkpoints"
    ckpts = sorted(ckpt_dir.glob("*.ckpt"))
    return ckpts[0] if ckpts else None


def checkpoint_epoch(ckpt_path: Path) -> int:
    """Epoch encoded in the ModelCheckpoint filename (``{epoch}-{val_loss}-{corr}``)."""
    match = re.search(r"epoch=(\d+)", ckpt_path.name)
    if match is None:
        raise ValueError(f"cannot parse epoch from checkpoint name {ckpt_path.name}")
    return int(match.group(1))


def per_neuron_nll(ckpt_path: Path, s: torch.Tensor, x: torch.Tensor,
                   device: torch.device) -> np.ndarray:
    """Teacher-forced Poisson NLL per bin, per neuron, on the validation trials.

    Averaging the result over neurons recovers the ``val_loss`` logged at this
    checkpoint's epoch.
    """
    model = SpikeModel.load_from_checkpoint(ckpt_path, map_location=device)
    model.eval()
    with torch.no_grad():
        log_intensity, _ = model.net(s.to(device), shift_right(x.to(device)))
        # PoissonNLLLoss(log_input=True) == exp(input) - target*input, meaned.
        nll = (log_intensity.exp() - x.to(device).float() * log_intensity).mean(dim=(0, 2))
    return nll.cpu().numpy().astype(np.float64)


# ── Table assembly ────────────────────────────────────────────────────────────

def fmt(value: float | None, precision: int) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return MISSING
    return f"{value:.{precision}f}"


def column_mean(values) -> float | None:
    present = [v for v in values if v is not None and not math.isnan(v)]
    return sum(present) / len(present) if present else None


COLUMN_FORMAT = "S" * 7

CAPTION = (
    "Validation metrics per neuron, ordered by the neurons' firing rates. The "
    "firing rate and the split-half data-data correlation $r_\\text{dd}$ are "
    "properties of the validation data; $r_\\text{dm}$ is the model-data "
    "correlation and bits per spike the validation log-likelihood gain over a "
    "constant-rate Poisson process, each given for the single-neuron and the "
    "collective model. The correlations $r_\\text{dd}$ and $r_\\text{dm}$ are "
    "the raw Pearson correlations; the normalized metric $r_\\text{dm}/r_\\text{dd}$ "
    "plotted in \\cref{fig:data_study} is their ratio."
)
SHORT_CAPTION = "Validation metrics per neuron"

# Two-row header: the grouped quantities span a single/collective pair, with a
# \cmidrule under each group. siunitx S columns need braced header cells; the
# spanning cells escape S via \multicolumn.
def _header(index_label: str, joint_label: str) -> str:
    return "\n".join([
        rf"{{{index_label}}} & {{firing rate}} & {{$r_\text{{dd}}$}} & "
        r"\multicolumn{2}{c}{$r_\text{dm}$} & \multicolumn{2}{c}{bits per spike} \\",
        r"\cmidrule(lr){4-5} \cmidrule(lr){6-7}",
        rf"{{}} & {{(spikes/s)}} & {{}} & {{single}} & {{{joint_label}}} & "
        rf"{{single}} & {{{joint_label}}} \\",
    ])


HEADER = _header("neuron index", "collective")
HEADER_CONT = _header("neuron", "collective")


def render_latex(body: list[str], summary: str, longtable: bool) -> str:
    """Assemble a booktabs table with a two-level header and a trailing mean row.

    pandas' ``to_latex`` cannot emit \\cmidrule groups next to siunitx S columns,
    so the wrapper is written out directly.
    """
    rows = "\n".join([*body, r"\midrule", summary])
    if not longtable:
        return "\n".join([
            r"\begin{table}", r"\centering",
            rf"\caption{{{CAPTION}}}", r"\label{tab:neurons}",
            rf"\begin{{tabular}}{{{COLUMN_FORMAT}}}",
            r"\toprule", HEADER, r"\midrule",
            rows,
            r"\bottomrule", r"\end{tabular}", r"\end{table}",
        ])
    return "\n".join([
        rf"\begin{{longtable}}{{{COLUMN_FORMAT}}}",
        rf"\caption{{{CAPTION}}} \label{{tab:neurons}} \\",
        r"\toprule", HEADER, r"\midrule",
        r"\endfirsthead",
        rf"\caption[]{{{SHORT_CAPTION}}} \\",
        r"\toprule", HEADER_CONT, r"\midrule",
        r"\endhead",
        r"\midrule",
        r"\multicolumn{7}{r}{Continued on next page} \\",
        r"\midrule",
        r"\endfoot",
        r"\bottomrule",
        r"\endlastfoot",
        rows,
        r"\end{longtable}",
    ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path,
                        default=Path("experiments/neurons/config.json"))
    parser.add_argument("--db", type=Path, default=Path("models.duckdb"))
    parser.add_argument("--out", type=Path, default=None,
                        help="Write the LaTeX table here (default: stdout only)")
    parser.add_argument("--corr-epoch", choices=["best", "last"], default="best",
                        help="Epoch for the correlation columns: the checkpoint's "
                             "(best val_loss) epoch, or the final epoch (as figure2.py)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-longtable", dest="longtable", action="store_false",
                        help="Emit a plain tabular instead of a longtable")
    parser.add_argument("--joint-version", type=int, default=None,
                        help="Override the joint model's version from --config "
                             "(default: use config.json's \"version\" field)")
    args = parser.parse_args()

    device = torch.device(args.device)

    with open(args.config) as f:
        config = json.load(f)

    singles = {spec["neurons"][0]: spec
               for spec in config["models"] if len(spec["neurons"]) == 1}
    joint = next((spec for spec in config["models"] if len(spec["neurons"]) > 1), None)
    if joint is None:
        raise SystemExit("No joint (multi-neuron) model in the config.")
    if args.joint_version is not None:
        joint["version"] = args.joint_version

    neurons = sorted(set(joint["neurons"]) | set(singles))
    index_of = {n: i for i, n in enumerate(neurons)}

    # One pass over the raw data: the validation set is always the stimulus-repeat
    # intervals, independent of pws_cutoff / train_fraction, so it can be built once
    # for all neurons and sliced per model (the stimulus does not depend on neurons).
    print(f"Loading {config['dataset_path']} ...")
    data = scipy.io.loadmat(config["dataset_path"], squeeze_me=True, appendmat=False)
    val_intervals = np.column_stack((data["rep_begin_time"], data["rep_end_time"]))
    val_set = NeuronDataSet(data, neurons, val_intervals)
    _, s, x_all = collate_time_series([v for v in val_set])
    print(f"Validation trials: {x_all.shape[0]}, neurons: {x_all.shape[1]}, "
          f"bins: {x_all.shape[2]}")

    # lambda0: per-neuron MLE constant Poisson rate (mean spikes per bin). This is
    # the time-mean of the experiment PSTH, i.e. what constant_rates() reads from
    # the saved rates CSV.
    lambda0 = x_all.float().mean(dim=(0, 2)).numpy().astype(np.float64)
    firing_rate = lambda0 / BIN_SECONDS  # spikes/s
    rdd = split_half_rdd(x_all)

    # Evaluate every checkpoint once: per-neuron NLL -> per-neuron bits/spike.
    target_epoch: dict[str, int] = {}
    bits: dict[str, dict[int, float]] = {}
    for spec in [*singles.values(), joint]:
        ckpt = find_checkpoint(spec)
        if ckpt is None:
            print(f"WARNING: no checkpoint for {spec['name']}, skipping")
            continue
        target_epoch[spec["name"]] = checkpoint_epoch(ckpt)
        cols = [index_of[n] for n in spec["neurons"]]
        nll = per_neuron_nll(ckpt, s, x_all[:, cols, :], device)
        bits[spec["name"]] = {
            n: float(bits_per_spike(nll[i], lambda0[[index_of[n]]]))
            for i, n in enumerate(spec["neurons"])
        }
        print(f"  {spec['name']:<16} epoch {target_epoch[spec['name']]:>2}  "
              f"val_loss {nll.mean():.4f}")

    con = duckdb.connect(str(args.db), read_only=True)

    def correlations(name: str, version: int) -> dict[int, float]:
        """neuron -> r_dm at the requested epoch for one model."""
        epochs = [row[0] for row in con.execute(
            """
            SELECT DISTINCT c.epoch
            FROM correlations c JOIN models m ON m.model_id = c.model_id
            WHERE m.name = ? AND m.version = ?
            """, [name, version]).fetchall()]
        if not epochs:
            return {}
        epoch = max(epochs) if args.corr_epoch == "last" else target_epoch[name]
        if epoch not in epochs:
            raise SystemExit(
                f"{name} v{version}: no correlations logged at epoch {epoch} "
                f"(available: {sorted(epochs)})"
            )
        rows = con.execute(
            """
            SELECT c.neuron, c.correlation
            FROM correlations c JOIN models m ON m.model_id = c.model_id
            WHERE m.name = ? AND m.version = ? AND c.epoch = ?
            """, [name, version, epoch]).fetchall()
        return {int(n): float(r) for n, r in rows}

    r_dm_joint = correlations(joint["name"], joint["version"])
    r_dm_single: dict[int, float] = {}
    for neuron, spec in singles.items():
        if spec["name"] not in target_epoch:
            continue
        rows = correlations(spec["name"], spec["version"])
        if neuron in rows:
            r_dm_single[neuron] = rows[neuron]
    con.close()

    if args.corr_epoch == "best":
        last_epoch = max(target_epoch.values())
        if target_epoch[joint["name"]] != last_epoch:
            print(f"\nNote: the joint model's best-val_loss checkpoint is epoch "
                  f"{target_epoch[joint['name']]}, not the final epoch. Its r_dm here "
                  f"therefore differs from figure2.py, which uses the final epoch. "
                  f"Pass --corr-epoch last to match figure2.py.")

    # Rows ordered by decreasing firing rate.
    ordered = sorted(neurons, key=lambda n: firing_rate[index_of[n]], reverse=True)

    columns = [
        (float(firing_rate[index_of[n]]),
         float(rdd[index_of[n]]),
         r_dm_single.get(n),
         r_dm_joint.get(n),
         bits.get(singles[n]["name"], {}).get(n) if n in singles else None,
         bits.get(joint["name"], {}).get(n))
        for n in ordered
    ]
    precision = (2, 3, 3, 3, 3, 3)

    body = [
        " & ".join([str(n), *(fmt(v, p) for v, p in zip(values, precision))]) + r" \\"
        for n, values in zip(ordered, columns)
    ]

    # Trailing mean row, over the neurons that have a value in each column.
    means = [column_mean(column) for column in zip(*columns)]
    summary = " & ".join(
        ["{mean}", *(fmt(v, p) for v, p in zip(means, precision))]
    ) + r" \\"

    latex = render_latex(body, summary, longtable=args.longtable)
    print()
    print(latex)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(latex)
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
