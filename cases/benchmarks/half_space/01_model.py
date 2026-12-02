#!/usr/bin/env python3
"""Step 1 - model: Gmsh all-hex box -> Exodus -> Salvus mesh, and the observation-system figure.

Writes output/<run>/mesh/ (mesh.msh, mesh.e, mesh.h5, mesh_properties.json, a copy
of config.yaml) and figures/observation_system.{pdf,png}. An existing mesh is
never overwritten.

    python 01_model.py [--figure-only]
"""

import argparse
import shutil
import sys
from pathlib import Path

import yaml

from seisnn import meshing
from seisnn.plotting import plot_observation

HERE = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--figure-only", action="store_true", help="only draw the observation-system figure")
    args = parser.parse_args()
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    mesh_dir = HERE / "output" / cfg["run"] / "mesh"
    sim = cfg["simulation"]

    if not args.figure_only:
        if (mesh_dir / "mesh.h5").exists():
            print(f"{mesh_dir / 'mesh.h5'} exists; nothing to do (choose a new run name for a new mesh)")
        else:
            size = meshing.element_size(vs=min(m["vs"] for m in cfg["materials"]), **{
                k: cfg["mesh"][k] for k in ("frequency", "elements_per_wavelength")})
            summary = meshing.box_mesh(lower=cfg["domain"]["lower"], upper=cfg["domain"]["upper"],
                                       element_size=size, algorithm_3d=cfg["mesh"]["algorithm_3d"],
                                       directory=mesh_dir)
            salvus = meshing.salvus_mesh(exodus_file=mesh_dir / "mesh.e", salvus_file=mesh_dir / "mesh.h5",
                                         materials=cfg["materials"], attenuation=sim["attenuation"])
            shutil.copy(HERE / "config.yaml", mesh_dir / "config.yaml")
            print(f"Mesh {mesh_dir}: {summary['hexahedra']} hexahedra of {size:.1f} m, "
                  f"side sets {salvus['side_sets']}")

    written = plot_observation(
        lower=cfg["domain"]["lower"], upper=cfg["domain"]["upper"], absorbing_width=sim["absorbing"]["width"],
        sources=[sim["source"]["position"]],
        test_masses=cfg["test_masses"]["positions"], nn_radius=cfg["nn"]["outer_radius"],
        output_base=HERE / "figures" / "observation_system")
    for path in written:
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
