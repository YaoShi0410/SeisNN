#!/usr/bin/env python3
"""Step 1 - model: all-hex Cubit mesh around the spherical cavity, near-field check, figures.

Structured grid (2 elements per S wavelength at 10 Hz) with an O-grid around the cavity, refined to
2.6 m at the cavity wall; built by Coreform Cubit on the host named in the cubit section of
config.yaml (writes there). Writes output/<run>/mesh/ (cubit_mesh.e, mesh.e, mesh.h5,
mesh_properties.json, near_field.json, a copy of config.yaml), figures/observation_system.{pdf,png}
and figures/mesh_sections.{pdf,png}. An existing mesh is never overwritten.

    python 01_model.py [--figure-only]
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
import yaml

import seisnn
from seisnn import meshing
from seisnn.plotting import plot_observation
from seisnn.plotting.sphere import sphere_mesh_figure

HERE = Path(__file__).resolve().parent


def build_mesh(cfg: dict, mesh_dir: Path) -> None:
    mesh, host = cfg["mesh"], cfg["cubit"]
    sphere = seisnn.cavity(**cfg["cavity"])
    base = meshing.element_size(vs=cfg["materials"][-1]["vs"], frequency=mesh["frequency"],
                                elements_per_wavelength=mesh["elements_per_wavelength"])
    summary = meshing.cubit_sphere_mesh(
        lower=cfg["domain"]["lower"], upper=cfg["domain"]["upper"], sphere=sphere, base_size=base,
        inner_half_width=mesh["inner_half_width"], inner_intervals=mesh["inner_intervals"],
        radial_intervals=mesh["radial_intervals"], radial_bias=mesh["radial_bias"],
        cavity_refinements=mesh["cavity_refinements"], refine_top_slab=mesh["refine_top_slab"],
        interfaces_z=[m["top_z"] for m in cfg["materials"][1:]], block_names=[m["name"] for m in cfg["materials"]],
        host=host["host"], executable=host["executable"],
        remote_dir=f"{host['work_dir'].rstrip('/')}/{cfg['name']}/{cfg['run']}", directory=mesh_dir)
    salvus = meshing.salvus_mesh(exodus_file=mesh_dir / "mesh.e", salvus_file=mesh_dir / "mesh.h5",
                                 materials=cfg["materials"], sphere=sphere,
                                 attenuation=cfg["simulation"]["attenuation"])
    shutil.copy(HERE / "config.yaml", mesh_dir / "config.yaml")
    print(f"Mesh {mesh_dir}: {summary['hexahedra']} hexahedra, min scaled Jacobian "
          f"{summary['min_scaled_jacobian']:.3g}, min edge {summary['min_edge_m']:.2f} m, cavity wall "
          f"{summary['cavity_wall']}, side sets {salvus['side_sets']}, layers {salvus['layer_elements']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--figure-only", action="store_true", help="only draw the figures")
    args = parser.parse_args()
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    mesh_dir = HERE / "output" / cfg["run"] / "mesh"
    if not args.figure_only:
        if (mesh_dir / "mesh.h5").exists():
            print(f"{mesh_dir / 'mesh.h5'} exists; nothing to do (choose a new run name for a new mesh)")
        else:
            build_mesh(cfg, mesh_dir)
        if not (mesh_dir / "near_field.json").exists():   # GLL vs refined rule near the test mass (mesh only)
            near_field = seisnn.near_field(**cfg["nn"]["near_field"])
            reports = seisnn.near_field_check(mesh_dir / "mesh.h5", positions=cfg["test_masses"]["positions"],
                                              near_field=near_field)
            (mesh_dir / "near_field.json").write_text(json.dumps(reports, indent=2))
            for report in reports:
                print(f"near field: nearest rock {report['nearest_rock_point_m']:.2f} m, GLL error "
                      f"{report['gll_error']:.1e}, refined-rule error {report['refined_error']:.1e}")

    sim = cfg["simulation"]
    written = plot_observation(
        lower=cfg["domain"]["lower"], upper=cfg["domain"]["upper"], absorbing_width=sim["absorbing"]["width"],
        sources=[sim["source"]["position"]],
        test_masses=cfg["test_masses"]["positions"], nn_radius=cfg["nn"]["outer_radius"],
        cavity=seisnn.cavity(**cfg["cavity"]), output_base=HERE / "figures" / "observation_system")
    with h5py.File(mesh_dir / "mesh.h5", "r") as handle:
        corners = np.asarray(handle["MODEL/coordinates"], dtype=np.float64)
    written += sphere_mesh_figure(corners, center=cfg["cavity"]["center"], radius=cfg["cavity"]["radius"],
                                  materials=cfg["materials"], lower=cfg["domain"]["lower"],
                                  upper=cfg["domain"]["upper"], absorbing_width=sim["absorbing"]["width"],
                                  nn_radius=cfg["nn"]["outer_radius"], output_base=HERE / "figures" / "mesh_sections")
    for path in written:
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
