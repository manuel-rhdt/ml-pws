"""Figure 1 of the manuscript: method diagram plus three benchmark panels.

    a  ML-PWS schematic (exported from scripts/ml-pws-diagram.drawio)
    b  MI vs. alpha  (signal-to-noise) on the nonlinear model
    c  MI vs. beta   (nonlinearity)    on the nonlinear model
    d  MI vs. amount of training data  on the latent-factor model

Inputs are the committed result JSONs under experiments/; nothing is recomputed.

Held-out test values are plotted whenever the result JSON has them ("mi_test" for
DoE / PWS / ML-PWS, "test_mi" for MINE / SMILE / InfoNCE).  These are evaluated on a
test split that played no role in training, early stopping or checkpoint selection.
Older results without a test split fall back to the validation values (for the
contrastive estimators: the maximum of the validation curve), which are selected on
and therefore optimistically biased.  The Gaussian estimator has no test evaluation
and always uses its own (validation-fitted) estimate.

Seeds: if <experiments-dir>/seeds/ holds repeated trainings, every trained
estimator (ML-PWS, DoE, MINE, SMILE, InfoNCE) is plotted as the median of its test
MI over N_SEEDS training seeds on the same dataset.  Ground truth (PWS) and
Gaussian involve no network training.

A missing input is a hard error -- silently dropping it would produce a figure with
curves quietly absent, which is indistinguishable from a real result.

Usage:
    python scripts/figure1.py [--experiments-dir experiments] [--out-dir reports/figures]
"""

import argparse
import json
import warnings
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.image as mpimg
import numpy as np
import polars as pl
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

ESTIMATOR_STYLES = {
    # black, solid, no marker, slightly thicker
    "PWS": dict(
        color="black",
        linestyle="-",
        marker="None",
        linewidth=2.0,
        label="ground truth",
        zorder=10,
    ),
    # prominent color, solid, marked
    "ML-PWS": dict(
        color="#EE7733", linestyle="-", marker="o", linewidth=1.5, label="ML-PWS"
    ),
    # neutral, dashed
    "Gaussian": dict(
        color="#666666", linestyle="--", marker="None", linewidth=1.5, label="Gaussian"
    ),
    # distinct color, solid
    "DoE": dict(color="#009988", linestyle="-", marker="D", linewidth=1.5, label="DoE"),
    # Contrastive group — same color, varied markers
    "InfoNCE": dict(
        color="#33BBEE", linestyle="-", marker="^", linewidth=1.0, label="InfoNCE"
    ),
    "MINE": dict(
        color="#33BBEE", linestyle="-", marker="v", linewidth=1.0, label="MINE"
    ),
    "SMILE": dict(
        color="#33BBEE", linestyle="-", marker="<", linewidth=1.0, label="SMILE"
    ),
}


N_SEEDS = 10


def _seed_test_mi(f):
    """Per-estimator median test MI over the seed runs matching result ``f``.

    Looks in <experiments>/seeds/<group>/seed*/<name>.json.  Returns {} if that
    group has no seed runs; an incomplete or non-finite set is a hard error.
    """
    group = f.parent.parent / "seeds" / f.parent.name
    if not group.is_dir():
        return {}
    runs = []
    for k in range(N_SEEDS):
        with open(group / f"seed{k}" / f.name) as fo:
            runs.append(json.load(fo)["mi_test"])
    out = {}
    for estimator in runs[0]:
        v = np.array([r[estimator] for r in runs])
        if not np.isfinite(v).all():
            raise SystemExit(f"non-finite {estimator} seed result for {f}")
        out[estimator] = np.median(v, axis=0)
    return out


def load_mi_result(f):
    with open(f) as fo:
        jo = json.load(fo)
        data = {}
        # Held-out test MI replaces the validation MI wherever it exists.
        mi = {**jo["mi"], **jo.get("mi_test", {})}
        seeds = _seed_test_mi(f)
        for estimator, result in mi.items():
            result = seeds.get(estimator, result)
            new_item = {
                "T": 1 + np.arange(len(result)),
                "MI (nats)": np.asarray(result, dtype=float),
            }
            data[estimator] = new_item
        for estimator, result in jo["conditional_entropy"].items():
            data[estimator]["conditional_entropy"] = result
        for estimator, result in jo["marginal_entropy"].items():
            data[estimator]["marginal_entropy"] = result
        dfs = []
        for est, d in data.items():
            dfs.append(pl.DataFrame(d).with_columns(pl.lit(est).alias("Estimator")))
        return pl.concat(dfs).with_columns(
            pl.lit(v).alias(k) for k, v in jo["dataset_attrs"].items()
        )


def load_mi_result_contrastive(f):
    seed_file = f.parent.parent / "seeds" / f.parent.name / f.name
    use_seeds = seed_file.parent.is_dir()
    with open(seed_file if use_seeds else f) as fo:
        jo = json.load(fo)
        rows = []
        for estimator, result in jo["mi"].items():
            if "test_mi" in result:
                # val-selected checkpoint evaluated on the held-out test split
                v = np.array(result["test_mi"])
                if use_seeds and (len(v) != N_SEEDS or not np.isfinite(v).all()):
                    raise SystemExit(f"bad {estimator} seed results in {seed_file}: {v}")
                value = float(np.median(v))
            else:
                value = float(np.nanmax(np.array(result["curves"])))
            rows.append({"Estimator": estimator, "MI (nats)": value})
        return pl.DataFrame(rows)


LATENT_FACTOR_N = [20, 50, 100, 200, 500, 1000, 2000, 5000]
NONLINEAR_ALPHA = [0.1] + [x * 0.5 for x in range(1, 21)]
NONLINEAR_BETA = [0.1] + list(range(1, 21))


def load_latent_factor_data(experiments_dir: Path, missing: list[Path]):
    variants = ["contrastive", "rank0", "rank1"]
    results = []
    results_contrastive = []
    for N in LATENT_FACTOR_N:
        for v in variants:
            path = experiments_dir / f"latent_factor_{v}" / f"latent_factor_N{N}.json"
            if not path.is_file():
                missing.append(path)
                continue
            if v != "contrastive":
                rank = 1 if v == "rank1" else 0
                results.append(load_mi_result(path).with_columns(rank=rank))
            else:
                results_contrastive.append(
                    load_mi_result_contrastive(path).with_columns(n_train=N)
                )
    if missing:
        return None, None
    return pl.concat(results), pl.concat(results_contrastive)


def _load_nonlinear_sweep(experiments_dir: Path, missing: list[Path], param: str, values):
    """Load the nonlinear-model sweep over ``param`` (``alpha`` or ``beta``)."""
    df = pl.DataFrame()
    df_contrastive = pl.DataFrame()
    for value in values:
        name = f"nonlinear_{param}{float(value):.1f}.json"
        f1 = experiments_dir / "nonlinear_model" / name
        f2 = experiments_dir / "nonlinear_model_contrastive" / name
        for path in (f1, f2):
            if not path.is_file():
                missing.append(path)
        if missing:
            continue
        df = pl.concat((df, load_mi_result(f1)))
        df_contrastive = pl.concat((
            df_contrastive,
            load_mi_result_contrastive(f2).with_columns(**{param: float(value)}),
        ))
    if missing:
        return None, None
    return df, df_contrastive


def load_alpha_data(experiments_dir: Path, missing: list[Path]):
    return _load_nonlinear_sweep(experiments_dir, missing, "alpha", NONLINEAR_ALPHA)


def load_beta_data(experiments_dir: Path, missing: list[Path]):
    return _load_nonlinear_sweep(experiments_dir, missing, "beta", NONLINEAR_BETA)


def _plot(ax, x, group, style):
    """Line plot of MI in bits."""
    ax.plot(x, group["MI (nats)"] / np.log(2), **style)


def plot_equations(ax):
    ax.axis("off")
    lines = [
        # Nonlinear model (panels b, c)
        (r"Nonlinear model (b, c):", "header"),
        (r"$X(t) = \alpha f_\beta(S(t)) + \rho X(t-1) + \vartheta \eta(t)$", "eq"),
        # Latent factor model (panel d)
        (r"Latent factor model (d):", "header"),
        (r"$Z(t+1) = e^{-1/\tau_z} Z(t) + \sqrt{1-e^{-2/\tau_z}}\,\eta_z(t)$", "eq"),
        (
            r"$X_i(t) = \beta S(t) + \ell\,e^{\alpha S(t)} Z(t) + \sigma\varepsilon_i(t)$",
            "eq",
        ),
    ]
    y = 0.95
    for text, kind in lines:
        if kind == "header":
            ax.text(
                0.05,
                y,
                text,
                transform=ax.transAxes,
                fontsize=8,
                va="top",
                ha="left",
                style="italic",
            )
            y -= 0.08
        else:
            ax.text(
                0.5, y, text, transform=ax.transAxes, fontsize=8, va="top", ha="center"
            )
            y -= 0.15
        if kind == "eq":
            y -= 0.02  # extra gap between equation blocks


FIGURE_FONT = "Noto Sans"


def setup_plot_style():
    """Configure the plot style.

    The published figure uses Noto Sans. Matplotlib substitutes silently when a font
    is missing, so the absence is reported here -- otherwise the figure simply comes
    out in a different typeface with no indication that it differs from the paper.
    """
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    if FIGURE_FONT not in available:
        warnings.warn(
            f"font {FIGURE_FONT!r} is not installed; matplotlib will substitute a "
            f"default and the figure will not match the published typeface. "
            f"Install it (Debian/Ubuntu: fonts-noto; conda: conda install -c conda-forge "
            f"font-ttf-noto) to reproduce the paper exactly.",
            stacklevel=2,
        )

    plt.style.use("seaborn-v0_8-paper")
    plt.rcParams.update(
        {
            "font.family": FIGURE_FONT,
            "mathtext.fontset": "stixsans",
            "font.size": 8,
            "lines.markersize": 4,
            "lines.markeredgewidth": 0.0,
            "legend.handlelength": 2.0,
            "legend.handletextpad": 0.5,
        }
    )
    return 510 / 72, 250 / 72  # width, height


def plot_alpha(ax, df, df_contrastive):
    for (est,), group in df.filter(pl.col("T") == 30).group_by(
        "Estimator", maintain_order=True
    ):
        _plot(ax, group["alpha"], group, ESTIMATOR_STYLES[est])

    for (est,), group in df_contrastive.group_by("Estimator", maintain_order=True):
        _plot(ax, group["alpha"], group, ESTIMATOR_STYLES[est])

    ax.set_ylim(0, None)
    ax.set_xlabel("$\\alpha$ (signal-to-noise ratio)")
    ax.set_ylabel("MI (bit)")
    ax.grid()


def plot_beta(ax, df, df_contrastive):
    # maintain_order: without it polars returns groups in a nondeterministic order, so
    # the estimator curves are drawn in a different z-order on each run and the figure
    # is not byte-reproducible. The other two panels already pass it.
    for (est, _), group in df.filter((pl.col("T") == 30)).group_by(
        ["Estimator", "T"], maintain_order=True
    ):
        g = group.sort("beta")
        _plot(ax, g["beta"], g, ESTIMATOR_STYLES[est])

    for (est,), group in df_contrastive.group_by(["Estimator"], maintain_order=True):
        g = group.sort("beta")
        _plot(ax, g["beta"], g, ESTIMATOR_STYLES[est])

    ax.set_ylim(0, None)

    ax.set_xlabel("$\\beta$ (nonlinearity)")
    ax.set_ylabel("MI (bit)")
    ax.grid()


def plot_latent_factor(ax, df, df_contrastive):
    for (est, rank), group in df.filter(pl.col("T") == 100).group_by(
        ["Estimator", "rank"], maintain_order=True
    ):
        if est not in ESTIMATOR_STYLES or est == "Gaussian":
            continue
        g = group.sort("n_train")
        style = dict(ESTIMATOR_STYLES[est])
        if est == "PWS":
            if rank == 0:
                continue
        else:
            if rank == 0:
                style["linestyle"] = "--"
                style["label"] = str(style["label"]) + " - mean field"
        _plot(ax, g["n_train"], g, style)

    for (est,), group in df_contrastive.group_by(["Estimator"], maintain_order=True):
        g = group.sort("n_train")
        _plot(ax, g["n_train"], g, ESTIMATOR_STYLES[est])

    ax.set_ylim(0, None)
    ax.set_xscale("log")
    ax.set_xlabel("training data")
    ax.set_ylabel("MI (bit)")
    ax.grid()
    # The dashed curves are the misspecified mean-field variants of ML-PWS and DoE.
    # Colour already identifies the estimator (both appear in the figure legend), so
    # this only has to explain the linestyle -- hence a single neutral proxy handle.
    ax.legend(
        handles=[Line2D([], [], color="0.4", linestyle="--", linewidth=1.5)],
        labels=["mean-field model"],
        loc="best",
        fontsize=7,
        frameon=False,
    )


def main(argv=None):
    """Build Figure 1 from the committed result JSONs."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--experiments-dir", type=Path, default=Path("experiments"),
        help="Directory holding the result JSONs (default: experiments)",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=Path("reports/figures"),
        help="Directory to write ml_pws_fig_1.{pdf,png} into (default: reports/figures)",
    )
    parser.add_argument(
        "--diagram", type=Path, default=Path("reports/figures/ml-pws-diagram.png"),
        help="Panel (a) image, exported from scripts/ml-pws-diagram.drawio "
             "(default: reports/figures/ml-pws-diagram.png)",
    )
    args = parser.parse_args(argv)
    diagram = args.diagram

    # Collect every missing input before failing, so one run tells the user
    # everything they need to regenerate rather than one file at a time.
    missing: list[Path] = []
    df_alpha, df_alpha_contrastive = load_alpha_data(args.experiments_dir, missing)
    df_beta, df_beta_contrastive = load_beta_data(args.experiments_dir, missing)
    df_latent, df_latent_contrastive = load_latent_factor_data(args.experiments_dir, missing)
    if not diagram.is_file():
        missing.append(diagram)
    if missing:
        listing = "\n".join(f"  {p}" for p in missing)
        raise SystemExit(
            f"Cannot build Figure 1: {len(missing)} input(s) missing.\n{listing}\n\n"
            f"Regenerate them with `make nonlinear-mi latent-factor-mi` (cluster job), "
            f"or check that --experiments-dir points at the result tree."
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Setup plot
    width, height = setup_plot_style()
    fig = plt.figure(figsize=(width, height), layout="constrained")
    gs = gridspec.GridSpec(2, 3, figure=fig, width_ratios=[1.3, 1, 1])

    ax_eq = fig.add_subplot(gs[:, 0])
    ax_alpha = fig.add_subplot(gs[0, 1])
    ax_beta = fig.add_subplot(gs[1, 1])
    ax_latent = fig.add_subplot(gs[:, 2])

    ax_eq.imshow(mpimg.imread(diagram))
    ax_eq.axis("off")
    plot_alpha(ax_alpha, df_alpha, df_alpha_contrastive)
    plot_beta(ax_beta, df_beta, df_beta_contrastive)
    plot_latent_factor(ax_latent, df_latent, df_latent_contrastive)

    # Figure-level legend: collect all unique handles, sort by ESTIMATOR_STYLES order
    label_order = {
        style["label"]: i for i, style in enumerate(ESTIMATOR_STYLES.values())
    }
    seen = {}
    for ax in [ax_alpha, ax_beta, ax_latent]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in seen and l in label_order:
                seen[l] = h
    sorted_pairs = sorted(seen.items(), key=lambda x: label_order[x[0]])
    fig.legend(
        [h for _, h in sorted_pairs],
        [l for l, _ in sorted_pairs],
        ncols=4,
        loc="outside upper center",
    )

    for ax, label in zip([ax_eq, ax_alpha, ax_beta, ax_latent], ["a", "b", "c", "d"]):
        ax.text(
            0.0,
            1.01,
            label,
            transform=ax.transAxes,
            fontsize=10,
            va="bottom",
            ha="left",
            fontfamily=FIGURE_FONT,
            weight="bold",
        )

    # dpi applies to the raster panel (a) inside the PDF; the PNG keeps the figure
    # default, as in the published version.
    for suffix, kwargs in (("pdf", {"dpi": 300}), ("png", {})):
        path = args.out_dir / f"ml_pws_fig_1.{suffix}"
        fig.savefig(path, **kwargs)
        print(f"wrote {path}")
    return fig


if __name__ == "__main__":
    main()
