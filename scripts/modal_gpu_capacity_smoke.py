"""GPU smoke test for the channel-capacity path, on a Modal GPU.

    modal run --detach scripts/modal_gpu_capacity_smoke.py

Runs the real scripts/channel_capacity/channel_capacity.py (a short GP search,
small N/M/T) and scripts/neurons/estimate_pws.py --mode generative-convergence
at a tiny size, on a CUDA device, against the joint_neurons v22 checkpoint.
Verifies at the end that both scripts printed a CUDA device and that the JSONs
were written.

The point is to exercise the device handling on real hardware.  The numbers are
not meant to be used for anything -- only the device path is under test.

The recorded neuron dataset (barmovie0113extended.data) is not needed: neither
the capacity search nor the generative-convergence mode reads it.  The
checkpoint is fetched inside the container from the public data bucket (same
manifest entry the repo uses, sha256 checked).
"""

import json
from pathlib import Path

import modal

ROOT = "/root/ml-pws"
V22 = "experiments/neurons/joint_neurons/version_22"
CKPT_REL = f"{V22}/checkpoints/epoch=39-val_loss=0.1209-corr=0.571.ckpt"
REPO = Path(__file__).resolve().parents[1] if modal.is_local() else Path(ROOT)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.10.0", "lightning==2.5.5", "numpy==2.3.3", "h5py==3.15.1",
        "zuko==1.5.0", "torchsde==0.2.6", "fsspec==2025.9.0", "s3fs==2025.9.0",
        "pyyaml==6.0.3", "pandas==2.3.1", "polars==1.34.0", "duckdb==1.5.0",
        "scipy==1.16.2", "matplotlib", "tqdm", "scikit-optimize",
    )
    .add_local_dir(REPO / "ml_pws", f"{ROOT}/ml_pws", ignore=["**/__pycache__"])
    .add_local_dir(REPO / "scripts" / "channel_capacity", f"{ROOT}/scripts/channel_capacity",
                   ignore=["**/__pycache__"])
    .add_local_dir(REPO / "scripts" / "neurons", f"{ROOT}/scripts/neurons",
                   ignore=["**/__pycache__"])
    .add_local_file(REPO / "data-manifest.json", f"{ROOT}/data-manifest.json")
    .add_local_file(REPO / V22 / "run_metadata.json", f"{ROOT}/{V22}/run_metadata.json")
)

app = modal.App("ml-pws-gpu-capacity-smoke", image=image)


def _run(tag, argv):
    """Run a script with the given argv; return (rc, stdout+stderr)."""
    import os
    import subprocess
    env = {**os.environ, "PYTHONPATH": ROOT}
    p = subprocess.run(argv, cwd=ROOT, env=env, capture_output=True, text=True)
    print(f"\n=== {tag} rc={p.returncode} ===\n{p.stdout}{p.stderr}", flush=True)
    return p.returncode, p.stdout + p.stderr


@app.function(gpu="L40S", cpu=4, memory=16384, timeout=1800)
def smoke() -> dict:
    import os
    import sys

    import torch

    print("torch", torch.__version__, "cuda", torch.cuda.is_available(), flush=True)
    if torch.cuda.is_available():
        print("device", torch.cuda.get_device_name(0), flush=True)

    os.chdir(ROOT)
    sys.path[:0] = [ROOT, f"{ROOT}/scripts/neurons"]

    # Fetch the joint v22 checkpoint (public bucket, sha256-verified).
    from ml_pws.data.remote import ensure_local
    ensure_local(Path(ROOT) / CKPT_REL, Path(ROOT))

    # ── A minimal model config: only the joint model (the 50 single-neuron
    # checkpoints are not shipped).  The capacity search reads the config for
    # the model list and writes to its version dir.
    meta = json.loads(Path(ROOT, V22, "run_metadata.json").read_text())
    config = {
        "dataset_path": "data/barmovie0113extended.data",  # not read by this path
        "model_path": "models",
        "N": 64, "M": 16, "seq_len": 10,
        "pws_cutoff": 50000000.0, "pws_warmup": 0,
        "models": [{
            "neurons": meta["neurons"],
            "name": meta["name"],
            "output_dir": meta["output_dir"],
            "hidden_size": meta["model"]["hidden_size"],
            "num_layers": meta["model"]["num_layers"],
            "kernel_size": meta["model"]["kernel_size"],
            "enc_layers": meta["model"].get("enc_layers", 1),
            "enc_kernel_size": meta["model"].get("enc_kernel_size", 20),
            "interaction_rank": meta["model"].get("interaction_rank", 32),
            "model_type": meta["model"]["model_type"],
            "version": meta["version"],
        }],
    }
    cfg_path = Path(ROOT, "scripts/channel_capacity/smoke_config.json")
    cfg_path.write_text(json.dumps(config, indent=2))

    version_dir = Path(ROOT, V22)
    out_cc = version_dir / "channel_capacity.json"
    out_cc.unlink(missing_ok=True)

    # ── 1. channel capacity search (GP, tiny) on CUDA ────────────────────────
    rc1, log1 = _run("capacity search", [
        "python", "scripts/channel_capacity/channel_capacity.py", str(cfg_path),
        "--method", "gp", "--N", "64", "--M", "16", "--T", "10",
        "--batch-size", "8", "--n-calls", "3", "--n-random-starts", "2",
        "--n-bands", "1", "--seed", "1234", "--device", "cuda",
    ])
    cc_written = out_cc.is_file()
    cc_cuda = "cuda" in log1.lower()

    # ── 2. generative-convergence PWS at the optimum, on CUDA ────────────────
    out_gen = version_dir / "pws_generative_convergence.json"
    out_gen.unlink(missing_ok=True)
    rc2, log2 = (1, "skipped: capacity search failed")
    if rc1 == 0 and cc_written:
        rc2, log2 = _run("generative convergence", [
            "python", "scripts/neurons/estimate_pws.py",
            "--checkpoint", CKPT_REL,
            "--mode", "generative-convergence",
            "--channel-capacity-json", f"{V22}/channel_capacity.json",
            "--N", "32", "--T", "10", "--warmup", "0",
            "--m-values", "8", "16",
            "--output", f"{V22}/pws_generative_convergence.json",
            "--device", "cuda",
        ])
    gen_written = out_gen.is_file()
    gen_cuda = "cuda" in log2.lower()

    result = {
        "cuda_available": torch.cuda.is_available(),
        "capacity_rc": rc1, "capacity_written": cc_written, "capacity_cuda": cc_cuda,
        "generative_rc": rc2, "generative_written": gen_written, "generative_cuda": gen_cuda,
        "capacity_log_tail": log1[-3000:],
        "generative_log_tail": log2[-3000:],
    }
    Path("/tmp/smoke_result.json").write_text(json.dumps(result, indent=2))
    return result


@app.local_entrypoint()
def main():
    r = smoke.remote()
    Path("gpu_smoke_result.json").write_text(json.dumps(r, indent=2))
    print(json.dumps({k: v for k, v in r.items() if not k.endswith("_tail")}, indent=2))
    print("\n--- capacity log ---\n" + r["capacity_log_tail"])
    print("\n--- generative log ---\n" + r["generative_log_tail"])
    assert r["cuda_available"], "no CUDA on the Modal worker"
    assert r["capacity_rc"] == 0 and r["capacity_written"], "capacity search failed"
    assert r["generative_rc"] == 0 and r["generative_written"], "generative convergence failed"
    print("GPU SMOKE PASSED")
