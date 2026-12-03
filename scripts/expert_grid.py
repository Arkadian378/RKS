"""Hand-designed controllers on the 2x2 grid (frames x calibration): checks that the environment produces the
phenomena the RL experiments rely on, before any learning.

    python scripts/expert_grid.py --envs 512 --seeds 3 --out results/expert_grid.md
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rks.control.oracle import CentralizedOracle, DecentralizedExpert, rollout  # noqa: E402
from rks.envs.quasistatic import EnvConfig, TwoArmTransport  # noqa: E402

CONTROLLERS = [
    ("centralized oracle", lambda env: CentralizedOracle(env)),
    ("no communication", lambda env: DecentralizedExpert(env, comm="none")),
    ("sheaf, nominal maps, K=1 (normalized)", lambda env: DecentralizedExpert(env, comm="sheaf")),
    ("sheaf, true maps, K=1 (normalized)", lambda env: DecentralizedExpert(env, comm="sheaf", map_source="true")),
    ("sheaf, nominal maps, K=2 (Euclidean)", lambda env: DecentralizedExpert(env, comm="sheaf_euclid", rounds=2)),
    ("sheaf, nominal maps, K=8 (Euclidean)", lambda env: DecentralizedExpert(env, comm="sheaf_euclid", rounds=8)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=512)
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--calib-rot", type=float, default=5.0)
    ap.add_argument("--calib-trans", type=float, default=0.01)
    ap.add_argument("--out", type=str, default="")
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 1)
    lines = ["| Frames | Calibration | Controller | Success | Peak force (N) | Mean force (N) |",
             "|---|---|---|---|---|---|"]
    t0 = time.time()
    for frames in ("shared", "random"):
        for calib in ((0.0, 0.0), (a.calib_rot, a.calib_trans)):
            for name, make in CONTROLLERS:
                rows = []
                for seed in range(a.seeds):
                    env = TwoArmTransport(EnvConfig(n_envs=a.envs, frames=frames, calib_rot_deg=calib[0],
                                                    calib_trans=calib[1], seed=seed))
                    s = rollout(env, make(env), a.steps)
                    rows.append((s["success"], s["peak_force"], s["mean_force"]))
                m = np.mean(rows, 0)
                sd = np.std(rows, 0)
                cal = "exact" if calib[0] == 0 else f"{calib[0]:g} deg, {100 * calib[1]:g} cm"
                line = (f"| {frames} | {cal} | {name} | {m[0]:.3f} ± {sd[0]:.3f} | {m[1]:.1f} ± {sd[1]:.1f} "
                        f"| {m[2]:.2f} ± {sd[2]:.2f} |")
                print(line, flush=True)
                lines.append(line)
    footer = (f"\n{a.seeds} seeds x {a.envs} parallel envs x {a.steps} steps per cell; mean ± std over seeds. "
              f"Force limit {EnvConfig.f_max:g} N. Wall time {time.time() - t0:.0f} s.")
    print(footer)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n" + footer + "\n")


if __name__ == "__main__":
    main()
