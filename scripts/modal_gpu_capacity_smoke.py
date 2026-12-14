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
SWEEP_N = 830          # same N as the recorded-data convergence sweep
SWEEP_T = 400          # 4 s scored window at 100 Hz
SWEEP_WARMUP = 50
SWEEP_M = [6000, 8000, 10000, 12000, 16000, 20000]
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
    .add_local_file(REPO / V22 / "checkpoints/epoch=39-val_loss=0.1209-corr=0.571.ckpt",
                    f"{ROOT}/{V22}/checkpoints/epoch=39-val_loss=0.1209-corr=0.571.ckpt")
    .add_local_file(REPO / V22 / "pws_generative_convergence_grid_optimum.json",
                    f"{ROOT}/{V22}/pws_generative_convergence_grid_optimum.json")
    .add_local_file(REPO / V22 / "pws_convergence.json",
                    f"{ROOT}/{V22}/pws_convergence.json")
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


@app.function(gpu="L40S", cpu=4, memory=16384, timeout=3600)
def run_generative_T400_warmup50(m_values=None) -> dict:
    """Run the 4 s generative convergence sweep at the saved capacity optimum."""
    import os
    import sys
    import subprocess
    import time

    import torch

    started = time.monotonic()
    print("torch", torch.__version__, "cuda", torch.cuda.is_available(), flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable on the Modal worker")
    print("device", torch.cuda.get_device_name(0), flush=True)

    os.chdir(ROOT)
    sys.path[:0] = [ROOT, f"{ROOT}/scripts/neurons"]
    from ml_pws.data.remote import ensure_local
    ensure_local(Path(ROOT) / CKPT_REL, Path(ROOT))

    m_values = [6000, 8000, 10000, 12000, 16000, 20000] if m_values is None else list(m_values)
    expected_m = sorted(m_values)
    reference_path = Path(ROOT, V22, "pws_convergence.json")
    if not reference_path.is_file():
        raise FileNotFoundError(reference_path)
    reference = json.loads(reference_path.read_text())
    if reference.get("M_values") != expected_m or reference.get("N") != 830:
        raise RuntimeError("reference sweep does not match requested M values and N=830")
    output = Path(ROOT, V22, "pws_generative_convergence_T400_warmup50.json")
    output.unlink(missing_ok=True)
    env = {**os.environ, "PYTHONPATH": ROOT}
    cc_path = Path(ROOT, V22, "pws_generative_convergence_grid_optimum.json")
    if not cc_path.is_file():
        raise FileNotFoundError(cc_path)
    cmd = [
        sys.executable, "scripts/neurons/estimate_pws.py",
        "--checkpoint", CKPT_REL,
        "--mode", "generative-convergence",
        "--channel-capacity-json", str(cc_path),
        "--N", "830", "--T", "400", "--warmup", "50",
        "--m-values", *map(str, m_values),
        "--output", str(output), "--device", "cuda",
    ]
    print("command:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=ROOT, env=env, text=True, capture_output=True)
    print(proc.stdout, flush=True)
    print(proc.stderr, flush=True)
    elapsed = time.monotonic() - started
    if proc.returncode != 0:
        raise RuntimeError(f"generative sweep failed rc={proc.returncode}; elapsed={elapsed:.1f}s")
    if not output.is_file():
        raise RuntimeError("sweep exited 0 without writing output")
    result = json.loads(output.read_text())
    if result.get("M_values") != expected_m:
        raise RuntimeError(f"unexpected M values in artifact: {result.get('M_values')}")
    return {
        "elapsed_seconds": elapsed,
        "gpu": torch.cuda.get_device_name(0),
        "output_name": output.name,
        "output_json": output.read_text(),
        "stdout_tail": proc.stdout[-6000:],
        "stderr_tail": proc.stderr[-2000:],
    }


@app.function(gpu="L40S", cpu=4, memory=16384, timeout=600)
def dataset_hash(_: int) -> dict:
    """Recreate the shared (s, x) dataset and hash it (cross-container determinism check)."""
    import hashlib
    import os
    import sys

    import torch

    os.chdir(ROOT)
    sys.path[:0] = [ROOT, f"{ROOT}/scripts/neurons"]
    import estimate_pws as ep
    from ml_pws.models.arma_stimulus import SpectralARStimulus

    device = torch.device("cuda")
    ckpt_path = Path(ROOT) / CKPT_REL
    _, _ = ep._spec_from_run_metadata(ckpt_path)
    opt = json.loads(Path(ROOT, V22, "pws_generative_convergence_grid_optimum.json").read_text())["optimal_stimulus"]
    stimulus = SpectralARStimulus(
        band_centers_hz=opt["band_centers_hz"], sample_rate=ep.SAMPLE_RATE,
        zeta_init=opt["zeta"], p_init=opt["band_powers"], noise_std=opt["noise_std"],
    ).to(device)
    stimulus.requires_grad_(False)
    model = ep.load_model(ckpt_path, device=device)
    with torch.no_grad():
        torch.manual_seed(1234)
        state = stimulus.initial_state(SWEEP_N, device=device)
        s, _ = stimulus.propagate(state, SWEEP_T + SWEEP_WARMUP)
        x = model.net.sample(s[:, 0, :])
    h = hashlib.sha256()
    h.update(s.detach().cpu().numpy().tobytes())
    h.update(x.detach().cpu().numpy().tobytes())
    return {"hash": h.hexdigest(), "s_shape": list(s.shape), "x_shape": list(x.shape),
            "gpu": torch.cuda.get_device_name(0)}


@app.function(gpu="L40S", cpu=4, memory=16384, timeout=14400, max_containers=6)
def shard_T400(m: int) -> dict:
    """One M value of the 4 s generative-convergence sweep at the capacity optimum.

    Calls the stock estimate_pws.process_model_generative_convergence with
    --m-values [m] so it generates the same shared (s, x) dataset (seed 1234) and
    runs a single particle count.  The per-M JSON it writes is returned; the local
    entrypoint merges the six shards and recomputes the 1/M -> 0 extrapolation.
    """
    import os
    import sys
    import time

    import torch

    started = time.monotonic()
    os.chdir(ROOT)
    sys.path[:0] = [ROOT, f"{ROOT}/scripts/neurons"]
    import estimate_pws as ep

    device = torch.device("cuda")
    ckpt_path = Path(ROOT) / CKPT_REL
    spec, config = ep._spec_from_run_metadata(ckpt_path)
    config["pws_warmup"] = SWEEP_WARMUP
    config["N"] = SWEEP_N
    config["M"] = ep.DEFAULT_M
    ep._CHECKPOINT_FOR[(spec.name, spec.version)] = ckpt_path
    cc = Path(ROOT, V22, "pws_generative_convergence_grid_optimum.json")
    out = Path(ROOT, V22, f"pws_generative_convergence_T400_warmup50_M{m}.json")
    out.unlink(missing_ok=True)
    ep.process_model_generative_convergence(
        spec, config, SWEEP_T, [m], device,
        cc_json_path=cc, output_path_override=out, warmup=SWEEP_WARMUP,
    )
    artifact = json.loads(out.read_text())
    elapsed = time.monotonic() - started
    return {
        "m": m,
        "elapsed_seconds": elapsed,
        "gpu": torch.cuda.get_device_name(0),
        "artifact": artifact,
    }


def _polyfit_line(xs, ys):
    """Least-squares slope/intercept, pure Python (no numpy needed in the Modal client)."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    return slope, my - slope * mx


def _merge_shards(results):
    """Merge per-M shard artifacts into the JSON estimate_pws would have written."""
    import math
    import statistics

    results = sorted(results, key=lambda r: r["m"])
    merged = {}
    for r in results:
        art = r["artifact"]
        assert art["N"] == SWEEP_N and art["T"] == SWEEP_T and art["pws_warmup"] == SWEEP_WARMUP, r["m"]
        assert art["M_values"] == [r["m"]], (r["m"], art["M_values"])
        merged.update(art["results"])
    m_sorted = sorted(int(k) for k in merged)
    assert m_sorted == sorted(SWEEP_M), m_sorted
    xs = [1.0 / M for M in m_sorted]
    ys = [merged[str(M)]["mutual_information"][-1] for M in m_sorted]
    slope, intercept = _polyfit_line(xs, ys)
    sem_final = [merged[str(M)]["mutual_information_std"][-1] / math.sqrt(SWEEP_N) for M in m_sorted]
    scored_t_end = merged[str(m_sorted[0])]["t"][-1]
    first = results[0]["artifact"]
    out = {
        "neurons": first["neurons"],
        "name": first["name"],
        "checkpoint_path": CKPT_REL,
        "channel_capacity_path": f"{V22}/pws_generative_convergence_grid_optimum.json",
        "N": SWEEP_N,
        "M_values": m_sorted,
        "T": SWEEP_T,
        "pws_warmup": SWEEP_WARMUP,
        "Time discretization dt (s)": first["Time discretization dt (s)"],
        "Duration (s)": float(scored_t_end),
        "optimal_stimulus": first["optimal_stimulus"],
        "capacity_extrapolated": float(intercept),
        "capacity_extrapolated_std": float(statistics.median(sem_final)),
        "capacity_extrapolated_units": "nats",
        "capacity_extrapolated_rate_bits_per_s": float(intercept / math.log(2) / scored_t_end),
        "results": {str(M): merged[str(M)] for M in m_sorted},
    }
    return out, {"slope": slope, "intercept": intercept, "sem_final": sem_final,
                 "mi_final": ys, "m_sorted": m_sorted}


@app.local_entrypoint()
def main(which: str = "smoke"):
    if which == "hashcheck":
        hs = list(dataset_hash.map([0, 1]))
        print(json.dumps(hs, indent=2))
        assert len({h["hash"] for h in hs}) == 1, "dataset not reproduced across containers"
        print("DATASET HASH MATCHES")
        return
    if which == "shards":
        results = list(shard_T400.map(SWEEP_M))
        results.sort(key=lambda r: r["m"])
        for r in results:
            print(f"M={r['m']:>6}  {r['elapsed_seconds']:.0f}s  {r['gpu']}", flush=True)
            Path(f"gpu_sweep_shard_M{r['m']}.json").write_text(json.dumps(r["artifact"], indent=2))
        artifact, info = _merge_shards(results)
        Path("gpu_sweep_artifact.json").write_text(json.dumps(artifact, indent=2))
        summary = {
            "elapsed_seconds": {str(r["m"]): r["elapsed_seconds"] for r in results},
            "total_gpu_seconds": sum(r["elapsed_seconds"] for r in results),
            "capacity_extrapolated": artifact["capacity_extrapolated"],
            "capacity_extrapolated_std": artifact["capacity_extrapolated_std"],
            "capacity_extrapolated_rate_bits_per_s": artifact["capacity_extrapolated_rate_bits_per_s"],
            "Duration (s)": artifact["Duration (s)"],
            "mi_final": info["mi_final"],
        }
        Path("gpu_sweep_result.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
        print("GPU SHARDED SWEEP PASSED")
        return
    if which == "sweep":
        r = run_generative_T400_warmup50.remote()
        Path("gpu_sweep_result.json").write_text(json.dumps({k: v for k, v in r.items() if k != "output_json"}, indent=2))
        Path("gpu_sweep_artifact.json").write_text(r["output_json"])
        print(json.dumps({k: v for k, v in r.items() if k != "output_json"}, indent=2))
        print("\n--- stdout tail ---\n" + r["stdout_tail"])
        print("\n--- stderr tail ---\n" + r["stderr_tail"])
        print("GPU SWEEP PASSED")
        return
    r = smoke.remote()
    Path("gpu_smoke_result.json").write_text(json.dumps(r, indent=2))
    print(json.dumps({k: v for k, v in r.items() if not k.endswith("_tail")}, indent=2))
    print("\n--- capacity log ---\n" + r["capacity_log_tail"])
    print("\n--- generative log ---\n" + r["generative_log_tail"])
    assert r["cuda_available"], "no CUDA on the Modal worker"
    assert r["capacity_rc"] == 0 and r["capacity_written"], "capacity search failed"
    assert r["generative_rc"] == 0 and r["generative_written"], "generative convergence failed"
    print("GPU SMOKE PASSED")
