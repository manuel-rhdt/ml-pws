"""Train recurrent-critic runs on Modal GPUs, keeping everything each run produces.

    modal run --detach scripts/modal_recurrent_critic.py --sizes 2000,5000,10000 --estimators SMILE
    modal volume get ml-pws-recurrent-critic runs <local dir>

Run from the repository root.  Training data is downloaded inside the container from the
public data bucket and checked against data-manifest.json.  Each run's whole directory
(result JSON, all checkpoints, training logs) is written to the Modal volume; a DONE file
marks a complete copy, and runs that have one are skipped, so the command can be repeated.
Settings come from scripts/recurrent_critic.py.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import modal

ROOT = "/root/ml-pws"
OUT = "/results"
REPO = Path(__file__).resolve().parents[1] if modal.is_local() else Path(ROOT)

# the versions the cluster runs used
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.10.0", "lightning==2.5.5", "numpy==2.3.3", "h5py==3.15.1", "zuko==1.5.0",
                 "torchsde==0.2.6", "fsspec==2025.9.0", "s3fs==2025.9.0", "pyyaml==6.0.3",
                 "pandas==2.3.1", "polars==1.34.0", "duckdb==1.5.0", "scipy==1.16.2",
                 "matplotlib", "tqdm")
    .add_local_dir(REPO / "ml_pws", f"{ROOT}/ml_pws", ignore=["**/__pycache__"])
    .add_local_file(REPO / "scripts/estimate_contrastive_mi.py", f"{ROOT}/scripts/estimate_contrastive_mi.py")
    .add_local_file(REPO / "scripts/recurrent_critic.py", f"{ROOT}/scripts/recurrent_critic.py")
    .add_local_file(REPO / "data-manifest.json", f"{ROOT}/data-manifest.json")
)

app = modal.App("ml-pws-recurrent-critic", image=image)
volume = modal.Volume.from_name("ml-pws-recurrent-critic", create_if_missing=True)


@app.function(gpu="L40S", cpu=4, memory=24576, timeout=3600, retries=1, max_containers=10,
              volumes={OUT: volume})
def run(n: int, estimator: str, seed: int) -> str:
    import os

    os.chdir(ROOT)
    sys.path[:0] = [ROOT, f"{ROOT}/scripts"]
    import recurrent_critic as rc
    from ml_pws.data.remote import ensure_local

    dataset = f"latent_factor_N{n}"
    name = f"N={n} {estimator} seed{seed}"
    target = Path(OUT) / "runs" / "latent" / estimator / f"seed{seed}" / dataset
    volume.reload()
    if (target / "DONE").exists():
        return f"skip {name}"
    ensure_local(rc.data_path("latent", dataset, seed), Path(ROOT))  # sha256-checked download
    work = Path("/tmp/work")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    p = subprocess.run(rc.train_command("latent", dataset, estimator, seed, work / f"{dataset}.json"),
                       env={**os.environ, "PYTHONPATH": ROOT}, capture_output=True, text=True)
    (work / "train.log").write_text(p.stdout + p.stderr)
    if p.returncode:
        raise RuntimeError(f"{name}: {p.stderr[-3000:]}")
    assert "GPU available: True" in p.stdout + p.stderr, "did not train on the GPU"
    # fails here, loudly, if the checkpoint we need was not written
    rc.collect(work, "latent", dataset, estimator, seed, out=Path("/tmp/collected"))
    shutil.rmtree(target, ignore_errors=True)
    shutil.copytree(work, target)
    (target / "DONE").touch()
    volume.commit()
    return f"done {name}: {len(list(target.rglob('*.ckpt')))} checkpoints saved"


@app.function(timeout=6 * 3600)
def driver(sizes: list[int], estimators: list[str], seeds: list[int]):
    cases = [(n, e, k) for n in sizes for k in seeds for e in estimators]
    print(len(cases), "runs", flush=True)
    failed = 0
    for r in run.starmap(cases, order_outputs=False, return_exceptions=True):
        failed += isinstance(r, Exception)
        print(("FAILED " + str(r)[-1500:]) if isinstance(r, Exception) else r, flush=True)
    print("finished; failed:", failed)
    assert not failed


@app.local_entrypoint()
def main(sizes: str = "2000,5000,10000", estimators: str = "SMILE", seeds: str = "0,1,2,3,4,5,6,7,8,9"):
    driver.remote([int(n) for n in sizes.split(",")], estimators.split(","), [int(k) for k in seeds.split(",")])
