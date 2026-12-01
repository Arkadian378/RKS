"""Train one configuration with MAPPO.

    python scripts/train.py --comm sheaf --residual const --frames local --calib-rot 5 --calib-trans 0.01 \
        --steps 20000000 --seed 0 --out runs/sheaf_res_local_calib/s0

Every EnvConfig / PolicyConfig / TrainConfig field can be set from the command line (see --help).
Outputs in --out: config.json, progress.csv (one row per iteration), final_eval.json, policy.pt.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rks.envs.quasistatic import EnvConfig  # noqa: E402
from rks.marl.mappo import TrainConfig, train  # noqa: E402
from rks.marl.policy import PolicyConfig  # noqa: E402

ALIASES = {  # short names for the most used options
    "steps": ("train", "total_steps"), "envs": ("env", "n_envs"), "out": ("train", "out_dir"),
    "calib-rot": ("env", "calib_rot_deg"), "K": ("policy", "rounds"),
}


def _parse_bool(s):
    return str(s).lower() in ("1", "true", "yes", "y")


def main(argv=None):
    groups = {"env": EnvConfig, "policy": PolicyConfig, "train": TrainConfig}
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    owner = {}
    for g, cls in groups.items():
        grp = ap.add_argument_group(g)
        for f in dataclasses.fields(cls):
            name = f.name.replace("_", "-")
            if name in owner:  # same field name in two configs (seed, device): prefix the second
                name = f"{g}-{name}"
            owner[name] = (g, f.name)
            default = f.default
            if default is None:
                ann = str(f.type)
                typ = float if "float" in ann else int if "int" in ann else str
            else:
                typ = type(default)
            if typ is bool:
                typ = _parse_bool
            grp.add_argument(f"--{name}", type=typ, default=None, help=f"default: {default}")
    for a, (g, f) in ALIASES.items():
        ap.add_argument(f"--{a}", dest=f"alias_{a}", default=None)
    args = vars(ap.parse_args(argv))
    vals = {g: {} for g in groups}
    for name, (g, f) in owner.items():
        v = args.get(name.replace("-", "_"))
        if v is not None:
            vals[g][f] = v
    for a, (g, f) in ALIASES.items():
        v = args.get(f"alias_{a}")
        if v is not None:
            default = {fl.name: fl.default for fl in dataclasses.fields(groups[g])}[f]
            vals[g][f] = type(default)(float(v)) if isinstance(default, (int, float)) else v
    # --seed seeds both the environment and the training (torch) unless --train-seed is given
    if "seed" in vals["env"] and "seed" not in vals["train"]:
        vals["train"]["seed"] = vals["env"]["seed"]
    env_cfg, pol_cfg, tr_cfg = EnvConfig(**vals["env"]), PolicyConfig(**vals["policy"]), TrainConfig(**vals["train"])
    print(json.dumps(dict(env=vals["env"], policy=vals["policy"], train=vals["train"])), flush=True)
    final = train(env_cfg, pol_cfg, tr_cfg)
    print("final:", json.dumps(final), flush=True)


if __name__ == "__main__":
    main()
