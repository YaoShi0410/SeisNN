#!/usr/bin/env python3
"""Step 3 - Newtonian noise: bulk and dipole forces on the native GLL points (affine near field).

Reads output/<run>/mesh/mesh.h5 and output/<run>/sim/salvus/{volume_output.h5, meta.json};
writes output/<run>/nn/results.h5 (never overwritten; it holds a copy of config.yaml).

    python 03_nn.py [--check]
"""

import argparse
import json
import sys
from pathlib import Path

import yaml

import seisnn

HERE = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="show what would be integrated; no wavefield is read")
    args = parser.parse_args()
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    run = HERE / "output" / cfg["run"]
    output = run / "nn" / "results.h5"
    if output.exists() and not args.check:
        print(f"{output} exists; nothing to do (choose a new run name for new settings)")
        return 0
    domain, roi = cfg["domain"], cfg["simulation"]["volume_output"]["roi"]
    nn = dict(cfg["nn"])
    nn["near_field"] = seisnn.near_field(**nn["near_field"], domain_bounds=(domain["lower"], domain["upper"]),
                                         roi=(roi["center"], roi["radius"]))
    masses = cfg["test_masses"]
    salvus = run / "sim" / "salvus"
    with seisnn.open_volume(salvus / cfg["simulation"]["volume_output"]["filename"], run / "mesh" / "mesh.h5",
                            salvus / "meta.json") as vol:
        print(vol)
        if args.check:
            report = seisnn.nn_check(vol, positions=masses["positions"], directions=masses["directions"],
                                     outer_radius=nn["outer_radius"], near_field=nn["near_field"])
            print(json.dumps(report, indent=2))
            return 0
        forces = seisnn.nn_forces(vol, **masses, **nn)
    seisnn.save_forces(output, forces, config=cfg)
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
