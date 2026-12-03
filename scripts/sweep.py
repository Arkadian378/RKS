"""Launch the planned experiment sweeps (or just print the commands).

    python scripts/sweep.py --plan grid   --seeds 5 --steps 20000000 --jobs 4          # 2x2 main comparison
    python scripts/sweep.py --plan screen --seeds 3 --steps 10000000 --jobs 4          # D1-D8 screening
    python scripts/sweep.py --plan grid --dry-run > cmds.txt                           # commands only

Runs go to <root>/<plan>/<config>/s<seed>/. A run whose final_eval.json exists is skipped, so a sweep can be
interrupted and resumed. Then: python scripts/analyze.py <root>/<plan>
"""
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))

# ------------------------------------------------------------------ methods (equal bandwidth: 6 numbers / round)
METHODS = {
    "nocomm": "--comm none",
    "commnet": "--comm commnet",
    "gat": "--comm gat",
    "mpnn": "--comm mpnn",
    "sheaf_prior": "--comm sheaf --maps prior --residual none",          # A2: prior only
    "sheaf_res": "--comm sheaf --maps prior --residual const",           # full method (minimal version)
    "sheaf_learned": "--comm sheaf --maps learned",                      # A1: fully learned maps
}

# 2x2 cells: frames x calibration (H1, H2 and the learned-residual effect)
CELLS = {
    "shared_exact": "--frames shared",
    "shared_calib": "--frames shared --calib-rot-deg 5 --calib-trans 0.01",
    "random_exact": "--frames random",
    "random_calib": "--frames random --calib-rot-deg 5 --calib-trans 0.01",
}

# one-at-a-time screening around a reference configuration (not a decision: only a starting point)
REFERENCE = "--comm sheaf --maps prior --residual const --frames random --calib-rot-deg 5 --calib-trans 0.01"
SCREEN = {
    "ref": "",
    # D1 granularity
    "D1_body": "--comm sheaf_body",
    "D1_body_joints": "--comm sheaf_body --learn-joints true",
    # D2 what is learned
    "D2_none": "--residual none",
    "D2_mlp": "--residual mlp",
    "D2_learned": "--maps learned",
    "D2_orthogonal": "--maps orthogonal",
    # D4 use of the messages
    "D4_K1": "--rounds 1",
    "D4_K4": "--rounds 4",
    "D4_K8": "--rounds 8",
    "D4_euclid": "--diffusion euclid",
    "D4_drop30": "--drop 0.3 --eval-drop 0.3",
    # D5 extra training signals
    "D5_energy": "--lambda-energy 0.01",
    "D5_noxipen": "--lambda-xi 0",
    # D7 parameter sharing
    "D7_shared": "--sharing shared",
    # actor (identifiability of xi)
    "actor_mlp": "--actor mlp",
}


def plan(name: str) -> dict[str, str]:
    if name == "grid":
        return {f"{c}__{m}": f"{cell} {meth}" for c, cell in CELLS.items() for m, meth in METHODS.items()}
    if name == "screen":
        return {k: f"{REFERENCE} {v}".strip() for k, v in SCREEN.items()}
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", choices=["grid", "screen"], required=True)
    ap.add_argument("--root", default="runs")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=20_000_000)
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--threads", type=int, default=0, help="torch threads per run (0: cores // jobs)")
    ap.add_argument("--extra", default="", help="extra arguments appended to every run")
    ap.add_argument("--only", default="", help="comma-separated substrings: run only matching configs")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    threads = a.threads or max(1, (os.cpu_count() or 1) // a.jobs)
    cmds = []
    for name, args in plan(a.plan).items():
        if a.only and not any(s in name for s in a.only.split(",")):
            continue
        for seed in range(a.seeds):
            out = os.path.join(a.root, a.plan, name, f"s{seed}")
            if os.path.exists(os.path.join(out, "final_eval.json")):
                continue
            cmd = [sys.executable, os.path.join(HERE, "train.py"), *args.split(), "--seed", str(seed),
                   "--steps", str(a.steps), "--envs", str(a.envs), "--threads", str(threads), "--out", out,
                   *a.extra.split()]
            cmds.append((out, cmd))
    if a.dry_run:
        print("\n".join(subprocess.list2cmdline(c) if os.name == "nt" else shlex.join(c) for _, c in cmds))
        return
    print(f"{len(cmds)} runs, {a.jobs} in parallel, {threads} threads each", flush=True)

    def run(item):
        out, cmd = item
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "stdout.log"), "w", encoding="utf-8") as f:
            r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
        print(f"[{'ok' if r.returncode == 0 else 'FAIL'}] {out}", flush=True)

    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(run, cmds))


if __name__ == "__main__":
    main()
