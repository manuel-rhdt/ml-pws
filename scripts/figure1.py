"""Figure 1 of the manuscript: method diagram plus three benchmark panels.

    a  ML-PWS schematic (exported from scripts/ml-pws-diagram.svg)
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

Seeds: if <experiments-dir>/seeds/ holds repeated trainings, ML-PWS and DoE are
plotted as the median of their test MI over N_SEEDS training seeds on the same
dataset.  Ground truth (PWS) and Gaussian involve no network training.

MINE, SMILE and InfoNCE (feed-forward critic) are medians over N_SEEDS runs from
<experiments-dir>/feedforward_critic_b256/ (scripts/recurrent_critic.py --critic
feedforward: batch size 256, SMILE checkpoint selected on the validation
Jensen-Shannon loss).  A run whose training diverged counts as the lowest value.

Panel (d) mimics a limited amount of data: ML-PWS and DoE come from
<experiments-dir>/budget/ and, as for the contrastive estimators, validation and test sets have the same size N as the
training set and every seed has its own freshly drawn dataset.  The ground truth
there still comes from <experiments-dir>/latent_factor_rank1/.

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
        linewidth=1.5,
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


def _seed_test_mi(f, root="seeds", name=None):
    """Per-estimator median test MI over the seed runs matching result ``f``.

    Looks in <experiments>/<root>/<group>/seed*/<name>.json.  Returns {} if that
    group has no seed runs (only allowed for root="seeds"); an incomplete or
    non-finite set is a hard error.
    """
    group = f.parent.parent / root / f.parent.name
    if root == "seeds" and not group.is_dir():
        return {}
    runs = []
    for k in range(N_SEEDS):
        with open(group / f"seed{k}" / (name or f.name)) as fo:
            runs.append(json.load(fo)["mi_test"])
    out = {}
    for estimator in runs[0]:
        v = np.array([r[estimator] for r in runs])
        if not np.isfinite(v).all():
            raise SystemExit(f"non-finite {estimator} seed result for {f}")
        out[estimator] = np.median(v, axis=0)
    return out


def load_mi_result(f, seed_root="seeds", seed_name=None):
    with open(f) as fo:
        jo = json.load(fo)
        data = {}
        # Held-out test MI replaces the validation MI wherever it exists.
        mi = {**jo["mi"], **jo.get("mi_test", {})}
        seeds = _seed_test_mi(f, seed_root, seed_name)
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


CONTRASTIVE_ESTIMATORS = ["InfoNCE", "MINE", "SMILE"]


def contrastive_files(experiments_dir: Path, group: str, name: str) -> dict[str, list[Path]]:
    """The N_SEEDS result files of each contrastive estimator for one dataset."""
    root = experiments_dir / "feedforward_critic_b256" / group
    return {e: [root / e / f"seed{k}" / name for k in range(N_SEEDS)] for e in CONTRASTIVE_ESTIMATORS}


def load_contrastive(experiments_dir: Path, group: str, name: str):
    """Median held-out test MI over the seeds, for each contrastive estimator."""
    rows = []
    for estimator, files in contrastive_files(experiments_dir, group, name).items():
        key = "test_mi_js_selected" if estimator == "SMILE" else "test_mi"
        values = []
        for path in files:
            with open(path) as fo:
                values.append(json.load(fo)["mi"][estimator][key][0])
        v = np.where(np.isfinite(values), values, -np.inf)  # diverged runs rank lowest
        median = float(np.median(v))
        if not np.isfinite(median):
            raise SystemExit(f"most {estimator} runs diverged for {name}: {values}")
        rows.append({"Estimator": estimator, "MI (nats)": median})
    return pl.DataFrame(rows)


LATENT_FACTOR_N = [100, 200, 500, 1000, 2000, 5000, 10000]
# The ground truth does not depend on the amount of training data; sizes without
# their own reference run take it from the largest one that has it.
LARGEST_REFERENCE_N = 5000
NONLINEAR_ALPHA = [0.1] + [x * 0.5 for x in range(1, 21)]
NONLINEAR_BETA = [0.1] + list(range(1, 21))


def load_latent_factor_data(experiments_dir: Path, missing: list[Path]):
    results = []
    results_contrastive = []
    for N in LATENT_FACTOR_N:
        name = f"latent_factor_N{N}.json"
        reference = f"latent_factor_N{min(N, LARGEST_REFERENCE_N)}.json"
        truth = [experiments_dir / f"latent_factor_rank{r}" / reference for r in (0, 1)]
        runs = [
            experiments_dir / "budget" / f"latent_factor_{v}" / f"seed{k}" / name
            for v in ("rank0", "rank1")
            for k in range(N_SEEDS)
        ]
        runs += [p for files in contrastive_files(experiments_dir, "latent", name).values() for p in files]
        absent = [path for path in truth + runs if not path.is_file()]
        if absent:
            missing.extend(absent)
            continue
        for rank, path in enumerate(truth):
            results.append(
                load_mi_result(path, "budget", name).with_columns(rank=rank, n_train=pl.lit(N))
            )
        results_contrastive.append(
            load_contrastive(experiments_dir, "latent", name).with_columns(n_train=N)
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
        contrastive = contrastive_files(experiments_dir, "nonlinear", name)
        for path in [f1] + [p for files in contrastive.values() for p in files]:
            if not path.is_file():
                missing.append(path)
        if missing:
            continue
        df = pl.concat((df, load_mi_result(f1)))
        df_contrastive = pl.concat((
            df_contrastive,
            load_contrastive(experiments_dir, "nonlinear", name).with_columns(**{param: float(value)}),
        ))
    if missing:
        return None, None
    return df, df_contrastive


# Upper bound of the InfoNCE estimate, ln N for N candidate pairs per comparison,
# drawn in panels (b-d).  The plotted values are evaluated on the whole held-out test
# split at once, so N is its size, not the training batch size.  It is fixed in panels
# (b, c); in panel (d) the test set has the same size as the training set.
CONTRASTIVE_EVAL_N = 1000
CEILING_STYLE = dict(color="0.25", linestyle=":", linewidth=1.2, label="ln $N$ ceiling")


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
# Width of panel (a) relative to (b) and (d): wide enough that the diagram's labels print
# at >= 7 pt when the figure is set at its native 510 pt width.
PANEL_A_RATIO = 1.1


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
        help="Panel (a) image, exported from scripts/ml-pws-diagram.svg "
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
    # Panel (a) takes the full figure height; the legend sits above (b-d) only, so the
    # diagram can be printed large enough for its labels to stay >= 7 pt.
    subfig_eq, subfig_plots = fig.subfigures(1, 2, width_ratios=[PANEL_A_RATIO, 2])
    ax_eq = subfig_eq.add_subplot()
    gs = gridspec.GridSpec(2, 2, figure=subfig_plots)
    ax_alpha = subfig_plots.add_subplot(gs[0, 0])
    ax_beta = subfig_plots.add_subplot(gs[1, 0])
    ax_latent = subfig_plots.add_subplot(gs[:, 1])

    ax_eq.imshow(mpimg.imread(diagram))
    ax_eq.axis("off")
    plot_alpha(ax_alpha, df_alpha, df_alpha_contrastive)
    plot_beta(ax_beta, df_beta, df_beta_contrastive)
    for ax in (ax_alpha, ax_beta):
        ax.axhline(np.log2(CONTRASTIVE_EVAL_N), zorder=1, **CEILING_STYLE)
    ax_latent.plot(
        LATENT_FACTOR_N, np.log2(LATENT_FACTOR_N), zorder=1,
        **{**CEILING_STYLE, "label": "_ceiling"},
    )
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
    sorted_pairs.append((CEILING_STYLE["label"], Line2D([], [], **CEILING_STYLE)))
    subfig_plots.legend(
        [h for _, h in sorted_pairs],
        [l for l, _ in sorted_pairs],
        ncols=4,
        loc="outside lower center",
        frameon=False,
    )

    for ax, label in zip([ax_alpha, ax_beta, ax_latent], ["b", "c", "d"]):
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

    # Panel label (a) on the same baseline as (b) and (d), at the left edge of the diagram.
    fig.canvas.draw()
    to_fig = fig.transFigure.inverted()
    img_box = to_fig.transform_bbox(ax_eq.get_images()[0].get_window_extent())
    alpha_box = to_fig.transform_bbox(ax_alpha.get_window_extent())
    label_y = alpha_box.y1 + 0.01 * alpha_box.height
    fig.text(
        img_box.x0, label_y, "a", fontsize=10, va="bottom", ha="left",
        fontfamily=FIGURE_FONT, weight="bold",
    )

    # The PDF gets panel (a) as vector graphics when the diagram's PDF export exists
    # (reports/figures/ml-pws-diagram.pdf, printed from the SVG) and pypdf is installed;
    # otherwise it embeds the raster PNG at 300 dpi. The PNG keeps the figure default.
    fig.canvas.draw()
    image = ax_eq.get_images()[0]
    diagram_pdf = diagram.with_suffix(".pdf")
    vector = diagram_pdf.is_file() and _have_pypdf()
    if not vector:
        warnings.warn(
            f"panel (a) of the PDF is raster: needs {diagram_pdf} and pypdf", stacklevel=1
        )
    pdf_path = args.out_dir / "ml_pws_fig_1.pdf"
    if vector:
        bbox = image.get_window_extent()
        extent_pt = [v * 72 / fig.dpi for v in (bbox.x0, bbox.y0, bbox.width, bbox.height)]
        image.set_visible(False)
        fig.savefig(pdf_path)
        image.set_visible(True)
        _overlay_pdf(pdf_path, diagram_pdf, extent_pt)
    else:
        fig.savefig(pdf_path, dpi=300)
    print(f"wrote {pdf_path}")
    path = args.out_dir / "ml_pws_fig_1.png"
    fig.savefig(path)
    print(f"wrote {path}")
    return fig


def _have_pypdf() -> bool:
    try:
        import pypdf  # noqa: F401
    except ImportError:
        return False
    return True


def _overlay_pdf(fig_pdf: Path, diagram_pdf: Path, extent_pt) -> None:
    """Draw the one-page diagram_pdf into the box extent_pt = (x0, y0, w, h) of fig_pdf."""
    from pypdf import PdfReader, PdfWriter, Transformation

    writer = PdfWriter(clone_from=PdfReader(fig_pdf))
    page = writer.pages[0]
    diagram_page = PdfReader(diagram_pdf).pages[0]
    x0, y0, w, h = extent_pt
    sx = w / float(diagram_page.mediabox.width)
    sy = h / float(diagram_page.mediabox.height)
    page.merge_transformed_page(diagram_page, Transformation().scale(sx, sy).translate(x0, y0))
    with open(fig_pdf, "wb") as f:
        writer.write(f)


if __name__ == "__main__":
    main()
