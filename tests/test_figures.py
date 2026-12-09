"""The paper's figures rebuild from the committed results.

This is the claim the repository exists to support, so it is worth a test: a reader
clones, installs, runs `make figures`, and gets the published figures back. These tests
exercise the same code paths that target uses, into a temporary directory.

They also pin two behaviours that were previously broken and are easy to regress:

  * a missing input must fail loudly, not yield a figure with curves silently absent;
  * repeated runs must produce identical output (polars group ordering used to leak
    nondeterminism into panel (c) of Figure 1).
"""

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
FIGURE1 = REPO_ROOT / "scripts" / "figure1.py"
EXPERIMENTS = REPO_ROOT / "experiments"
DIAGRAM = REPO_ROOT / "reports" / "figures" / "ml-pws-diagram.png"


def run_figure1(*args, expect_success=True):
    proc = subprocess.run(
        [sys.executable, str(FIGURE1), *map(str, args)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    if expect_success and proc.returncode != 0:
        pytest.fail(f"figure1.py failed:\n{proc.stdout}\n{proc.stderr}")
    return proc


@pytest.fixture(scope="module")
def figure1_output(tmp_path_factory):
    out = tmp_path_factory.mktemp("fig1")
    run_figure1("--experiments-dir", EXPERIMENTS, "--out-dir", out)
    return out


def test_figure1_builds_from_committed_results(figure1_output):
    for name in ("ml_pws_fig_1.pdf", "ml_pws_fig_1.png"):
        path = figure1_output / name
        assert path.is_file(), f"{name} was not produced"
        # A blank or truncated figure is still a file; require something substantial.
        assert path.stat().st_size > 20_000, f"{name} is implausibly small"


def test_figure1_is_deterministic(tmp_path):
    """Two runs must be byte-identical."""
    first, second = tmp_path / "a", tmp_path / "b"
    for out in (first, second):
        run_figure1("--experiments-dir", EXPERIMENTS, "--out-dir", out)
    assert (first / "ml_pws_fig_1.png").read_bytes() == (
        second / "ml_pws_fig_1.png"
    ).read_bytes(), "figure1.py is not reproducible across runs"


def test_figure1_fails_loudly_on_missing_input(tmp_path):
    """A missing result must abort and name the file, not degrade silently."""
    proc = run_figure1(
        "--experiments-dir", tmp_path / "does-not-exist",
        "--out-dir", tmp_path / "out",
        expect_success=False,
    )
    assert proc.returncode != 0, "figure1.py exited 0 despite missing every input"
    combined = proc.stdout + proc.stderr
    assert "missing" in combined.lower()
    assert "nonlinear_alpha" in combined, "the error does not name the missing files"
    assert not (tmp_path / "out" / "ml_pws_fig_1.png").exists(), (
        "a figure was written despite missing inputs"
    )


@pytest.mark.skipif(
    not (REPO_ROOT / "models.duckdb").is_file(),
    reason="models.duckdb not present",
)
def test_figure2_builds_from_committed_database(tmp_path):
    out = tmp_path / "figure2.png"
    proc = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "scripts" / "neurons" / "figure2.py"),
            "--db", str(REPO_ROOT / "models.duckdb"),
            "--data", str(REPO_ROOT / "data" / "barmovie0113extended.data"),
            "--cc-grid-dir", str(
                EXPERIMENTS / "neurons/joint_neurons/version_22/channel_capacity_grid"
            ),
            "--pws-convergence", str(
                EXPERIMENTS / "neurons/joint_neurons/version_22/pws_convergence.json"
            ),
            "--joint-version", "22",
            "--out", str(out),
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    if proc.returncode != 0:
        pytest.fail(f"figure2.py failed:\n{proc.stdout}\n{proc.stderr}")
    assert out.is_file() and out.stat().st_size > 20_000


def test_generative_convergence_figure_builds(tmp_path):
    """The flags `make neurons-pws-convergence-generative-figure` passes are accepted.

    The Makefile once passed --label and --min-duration, which the script did not
    define, so the target failed from a clean clone and nothing noticed.
    """
    out = tmp_path / "generative.pdf"
    proc = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "scripts" / "neurons" / "pws_convergence_figure.py"),
            "--results", str(EXPERIMENTS / "neurons" / "joint_neurons" / "version_22"
                            / "pws_generative_convergence_expstim.json"),
            "--label", "generative estimate (experimental stimulus)",
            "--min-duration", "0.0", "--max-duration", "1.0", "--fit-step", "0.2",
            "--out", str(out),
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert out.stat().st_size > 10_000
