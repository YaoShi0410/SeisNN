# SeisNN

**Seismic Newtonian noise from spectral-element wavefields.** SeisNN computes the fluctuating gravitational force on a test mass (Newtonian noise, NN) caused by a seismic wavefield. The integration runs directly on the native Gauss–Lobatto–Legendre (GLL) points of a 3-D spectral-element simulation (Salvus), with no regridding.

## What it computes

For a test mass of mass *M* at **r**₀ with sensing direction **d**, SeisNN integrates over the material within a sphere around the test mass:

- **dipole (total NN):** *F* = *GM* ∫ ρ/*R*³ [**d**·**ξ** − 3(**ξ**·**e**)(**d**·**e**)] d*V*. This is the full Lagrangian form, including free-surface, cavity-wall and interface contributions.
- **bulk (compression only):** *F* = *GM* ∫ (−ρ∇·**ξ**)(**d**·**e**)/*R*² d*V*.

Here **ξ** is the displacement, **R** = **r** − **r**₀, and **e** = **R**/*R*. Integrals use the native GLL quadrature weights and Jacobians of the volume output. Three near-field treatments are available:

| Treatment | Use |
|---|---|
| `seisnn.Affine` | No cavity: an inner exclusion plus subtraction of the local affine field inside a complete sphere |
| `seisnn.Shell` | Spherical cavity around the test mass |
| `seisnn.Gated` | Test mass in a meshed cavity, with a near-field quadrature check (and, for force vectors, a subdivided rule near the test mass) |

## Install

Requires Python ≥ 3.11 with numpy, scipy, h5py and pyyaml; matplotlib for figures; gmsh, meshio and netCDF4 for meshing. Salvus is needed only to *build meshes and run simulations*: the NN evaluation reads Salvus output files with h5py.

```bash
conda env create -f environment.yml      # or use an existing environment with the packages above
pip install -e . --no-build-isolation
python -m pytest -q
```

## The kernel

```python
import seisnn

with seisnn.open_volume("volume_output.h5", "mesh.h5", "meta.json") as vol:   # a Salvus volume output
    forces = seisnn.nn_forces(vol, positions=[[10000, 10000, -2000]], directions=[[1, 0, 0]], mass=211.0,
                              outer_radius=2000.0, near_field=seisnn.Affine(inner_radius=10.0))
seisnn.save_forces("results.h5", forces)       # forces.dipole (total), forces.bulk, forces.time
```

| Function | Purpose |
|---|---|
| `open_volume`, `Volume.from_arrays` | a wavefield on its GLL points (Salvus file, or arrays) |
| `nn_forces` | force along each test-mass direction (`Affine`, `Shell` or `Gated`) |
| `nn_force_vectors` | all three components, with cavity-wall, free-surface and interface terms (`Cuboid`, `Sphere` cavities) |
| `nn_check`, `near_field_check` | what would be integrated, and the near-field quadrature check, without reading the wavefield |
| `roi_mask` | the volume-output region of a simulation, checked to cover every NN sphere |
| `save_forces`, `load_forces` | `results.h5` with the config, git commit and input-file records |

Optional toolboxes: `seisnn.meshing` (Gmsh, Cubit and Salvus meshes), `seisnn.cluster` (Slurm jobs over ssh, resumable downloads), `seisnn.plotting`, `seisnn.analysis` (plane-wave predictions, vector-result helpers).

### Try it without Salvus

A plane P wave (5 Hz) in a homogeneous cube; the NN at its centre against the plane-wave predictions:

```python
import numpy as np
import seisnn
from seisnn.analysis.analytic import plane_wave_predictions
from seisnn.examples import plane_wave_volume

vol = plane_wave_volume(frequency=5.0, times=np.arange(-0.6, 0.6001, 0.01))
forces = seisnn.nn_forces(vol, positions=[[0, 0, 0]], directions=[[1, 0, 0]], mass=211.0,
                          outer_radius=900.0, near_field=seisnn.Affine(inner_radius=10.0))
predicted = plane_wave_predictions(forces.extra["local_displacement"][0], 6.674e-11 * 2700.0 * 211.0)
# bulk ~ predicted["bulk"] (4 pi G rho M xi, 4.5 %), dipole ~ predicted["bulk+cavern"] (8 pi / 3, 2.8 %)
```

## Cases

Each case folder has one `config.yaml` (every setting, SI units, keys named as the function arguments) and numbered scripts: `01_model.py`, `02_simulate.py`, `03_nn.py`, `04_figures.py`. The scripts are the workflow; they call `seisnn` and Salvus directly. Results go to `output/<run>/{mesh,sim,nn}/`, where `run` is named in `config.yaml`; nothing is overwritten.

| Case | What |
|---|---|
| [`cases/benchmarks/half_space`](cases/benchmarks/half_space/README.md) | homogeneous half space, test mass 2 km deep (start here) |
| [`cases/applications/sphere_cavity_half_space`](cases/applications/sphere_cavity_half_space/README.md) | 20 m spherical cavity 250 m deep: NN force vector with its bulk, cavity-wall and free-surface terms |
| [`cases/applications/sphere_cavity_layered`](cases/applications/sphere_cavity_layered/README.md) | the same with a 50 m surface layer |

## Layout

```text
src/seisnn/
  volume.py, options.py, compute.py   the kernel: Volume, near-field and cavity classes, NN forces and checks
  io/         Salvus volume/mesh/meta readers (h5py, no Salvus import), results.h5
  nn/         GLL quadrature, geometry, gradients, density, kernels, force loops (internal)
  meshing.py, mesh/, salvus_adapter/  mesh builders
  cluster.py  Slurm jobs over ssh, downloads
  analysis/, plotting/, examples.py
cases/        one folder per case: config.yaml + numbered scripts
tests/        unit and workflow tests
```
