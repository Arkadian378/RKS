"""Aggregate a sweep: IQM over seeds with 95% bootstrap confidence intervals (Agarwal et al., NeurIPS 2021).

    python scripts/analyze.py runs/grid [--threshold 0.7] [--out runs/grid/summary.md]

For every config directory (<root>/<config>/s<seed>/):
  success      final evaluation success rate (final_eval.json)
  peak_force   final evaluation peak internal force (N)
  steps_to_X   first environment step at which the periodic evaluation reaches success >= X (inf if never)
  xi errors    rotation (deg) and translation (mm) error of the learned residual vs the true calibration error
IQM = mean of the middle 50% of the seeds (trim 25% on each side); CI = percentile bootstrap over seeds.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os

import numpy as np


def iqm(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    k = int(math.floor(0.25 * n))
    core = x[k:n - k] if n - 2 * k > 0 else x
    return float(np.mean(core))


def bootstrap_ci(x, stat=iqm, reps=2000, alpha=0.05, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2 or not np.all(np.isfinite(x)):
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    b = [stat(rng.choice(x, len(x), replace=True)) for _ in range(reps)]
    return float(np.quantile(b, alpha / 2)), float(np.quantile(b, 1 - alpha / 2))


def steps_to(progress_csv, thr):
    with open(progress_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            v = r.get("eval_success", "")
            if v not in ("", None) and float(v) >= thr:
                return float(r["env_steps"])
    return float("inf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rows = []
    for cfg_dir in sorted(glob.glob(os.path.join(a.root, "*"))):
        runs = sorted(glob.glob(os.path.join(cfg_dir, "s*", "final_eval.json")))
        if not runs:
            continue
        vals = {k: [] for k in ("success", "peak_force", "steps", "xi_rot", "xi_mm")}
        for fj in runs:
            d = json.load(open(fj, encoding="utf-8"))
            vals["success"].append(d.get("success", 0.0))
            vals["peak_force"].append(d.get("peak_force", float("nan")))
            vals["steps"].append(steps_to(os.path.join(os.path.dirname(fj), "progress.csv"), a.threshold))
            if "xi_rot_err_deg_0" in d:
                vals["xi_rot"].append(np.mean([d[k] for k in d if k.startswith("xi_rot_err_deg_")]))
                vals["xi_mm"].append(np.mean([d[k] for k in d if k.startswith("xi_trans_err_mm_")]))
        row = dict(config=os.path.basename(cfg_dir), seeds=len(runs))
        for k, v in vals.items():
            if not v:
                continue
            row[k] = iqm(v)
            lo, hi = bootstrap_ci(v)
            row[f"{k}_lo"], row[f"{k}_hi"] = lo, hi
            if k == "steps":
                row["reached"] = int(np.sum(np.isfinite(v)))
        rows.append(row)

    def fmt(r, k, scale=1.0, nd=2):
        if k not in r:
            return "-"
        m, lo, hi = r[k] * scale, r[f"{k}_lo"] * scale, r[f"{k}_hi"] * scale
        if not math.isfinite(m):
            return "never"
        ci = f" [{lo:.{nd}f}, {hi:.{nd}f}]" if math.isfinite(lo) else ""
        return f"{m:.{nd}f}{ci}"

    head = (f"| Config | Seeds | Success (IQM [95% CI]) | Peak force N | Steps to {a.threshold:.0%} (M) "
            f"| Reached | xi err deg | xi err mm |\n|---|---|---|---|---|---|---|---|")
    lines = [head]
    for r in rows:
        lines.append(f"| {r['config']} | {r['seeds']} | {fmt(r, 'success')} | {fmt(r, 'peak_force', nd=1)} | "
                     f"{fmt(r, 'steps', 1e-6, 1)} | {r.get('reached', '-')}/{r['seeds']} | {fmt(r, 'xi_rot')} | "
                     f"{fmt(r, 'xi_mm', nd=1)} |")
    txt = "\n".join(lines)
    print(txt)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(txt + "\n")
        with open(os.path.splitext(a.out)[0] + ".csv", "w", newline="", encoding="utf-8") as f:
            keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "config", k))
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
