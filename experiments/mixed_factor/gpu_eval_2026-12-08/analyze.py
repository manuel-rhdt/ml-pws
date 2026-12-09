"""Combine headline values (M=8192, 1000 trials) with 1/M fits of the sweeps.

MI is in nats at the last time step. The bias at M=8192 is slope/8192 from a
straight-line fit of MI against 1/M over M >= 1024 (256 trials, mean over repeats).
Usage: python3 analyze.py   (run from this directory; writes summary.json)
"""

import json
from pathlib import Path

base = Path(__file__).parent.parent


def fit(points):
    """Least-squares line through (x, y); returns intercept, slope, rms residual."""
    n = len(points)
    mx = sum(x for x, _ in points) / n
    my = sum(y for _, y in points) / n
    slope = sum((x - mx) * (y - my) for x, y in points) / sum((x - mx) ** 2 for x, _ in points)
    intercept = my - slope * mx
    rms = (sum((y - intercept - slope * x) ** 2 for x, y in points) / n) ** 0.5
    return intercept, slope, rms


rows = []
for d in (20, 50):
    for rank in (0, 1, 2, 4, 5, 8):
        name = f"d{d}_rank{rank}"
        head = json.loads((base / f"M8192/clip5/{name}.json").read_text())["runs"]
        sweep = json.loads((base / f"convergence/clip5/{name}.json").read_text())["runs"]
        for estimator in ("PWS", "ML-PWS"):
            value = next(r for r in head if r["estimator"] == estimator)["mi"][-1]
            by_m = {}
            for r in sweep:
                if r["estimator"] == estimator:
                    by_m.setdefault(r["M"], []).append(r["mi"][-1])
            mean = {m: sum(v) / len(v) for m, v in by_m.items()}
            _, slope, rms = fit([(1 / m, y) for m, y in mean.items() if m >= 1024])
            rows.append({
                "d": d, "rank": rank, "estimator": estimator, "mi_M8192": value,
                "bias_8192": slope / 8192, "corrected": value - slope / 8192,
                "fit_rms": rms, "step_8192_to_16384": mean[16384] - mean[8192],
                "sweep": mean,
            })

(Path(__file__).parent / "summary.json").write_text(json.dumps(rows, indent=1))
print("d  rank estimator  M8192    bias   corrected  rms   16384-8192")
for r in rows:
    print(f"{r['d']:2d} {r['rank']:4d} {r['estimator']:8s} {r['mi_M8192']:8.3f} {r['bias_8192']:6.3f} "
          f"{r['corrected']:8.3f} {r['fit_rms']:5.3f} {r['step_8192_to_16384']:+.3f}")
