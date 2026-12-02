# Application: spherical cavity in a homogeneous half space

NN at a test mass in a 20 m spherical cavity, 250 m below the free surface of a homogeneous viscoelastic half space. A vertical 1 N force acts on the free surface 2 km horizontally from the point above the test mass. The NN is computed as three force components, with the bulk, cavity-wall and free-surface terms.

![Observation system](figures/observation_system.png)

![Mesh sections](figures/mesh_sections.png)

Mesh sections through the cavity centre (`01_model.py`): (a, b) close-ups, (c) the size grading over ±600 m, (d) the physical domain (the absorbing layers outside it are not shown) with the NN sphere (dotted).

| Item | Value |
|---|---|
| Physical domain | x, y ∈ [−3, 3] km, z ∈ [−3, 0] km; free surface z = 0 |
| Mesh domain | x, y ∈ [−6, 6] km, z ∈ [−6, 0] km: 3 km absorbing layers (taper 5) outside the physical domain on the five non-surface faces |
| Medium | Vp 5000 m/s, Vs 3000 m/s, ρ 2700 kg/m³, Qp 300, Qs 150 (velocities and Q at 5 Hz; 5 linear solids) |
| Source | vertical 1 N point force at (−2000, 0, 0) m, Ricker 5 Hz, 0.5 s shift |
| Cavity, test mass | sphere r = 20 m at (0, 0, −250) m; 211 kg test mass at its centre |
| Mesh | Coreform Cubit (`seisnn.meshing.cubit_sphere_mesh`): structured grid at 2 elements per S wavelength at 10 Hz (150 m); an O-grid between the cavity and the box \|x\|, \|y\| ≤ 250 m, −500 m ≤ z ≤ 0, refined once (factor 3): 2.5 m elements at the cavity wall |
| Solver | Salvus, order 4, dt = 1/40400 s = 2.4752e-5 s (0.4 % below the CFL estimate of 2.4848e-5 s), 0–5 s; displacement output at exactly 100 Hz (every 404 steps, 501 snapshots) in a 3.2 km sphere |
| NN | all rock between the cavity wall and a 2.75 km sphere (the largest inside the physical domain), native GLL points, dipole kernel (`seisnn.nn_force_vectors`); bulk, cavity-wall and free-surface terms |

## Runs

| Run | Mesh | Displacement output |
|---|---|---|
| `cubit_100hz` (in `config.yaml`) | Cubit | 100 Hz, 501 snapshots, 33.0 GB |
| `cubit_50hz` | Cubit (same mesh) | 50 Hz |
| `gmsh_50hz` | Gmsh (tetrahedra → 4 hexahedra each; 5 m at the cavity wall, growing by 1.3 per element) | 50 Hz |

## Result

![NN time series](figures/nn_time_series.png)

NN force F and gravity perturbation δg = F/M at the test mass for the 1 N vertical surface force (run `cubit_100hz`): (a) x, (b) z. Total NN (dipole) with the bulk (compression only), cavity-wall and free-surface terms.

Output rate, 50 Hz (`cubit_50hz`) against 100 Hz (`cubit_100hz`):

| | 50 Hz | 100 Hz | change |
|---|---|---|---|
| peak \|F_x\| (total NN, dipole) | 1.94e-19 N at 1.22 s | 2.05e-19 N at 1.21 s | +5.4 % |
| peak \|F_z\| (total NN, dipole) | 5.43e-19 N at 1.24 s | 5.72e-19 N at 1.25 s | +5.2 % |
| spectrum, 1–10 Hz, direct DFT | | | relative L2 difference 0.05 % (x and z) |

|F| of the 100 Hz run above 25 Hz is below 5e-5 of its spectral peak. The 50 Hz peaks are lower because the samples fell beside the crests, while the 1–10 Hz spectra hardly change. Peak values should be taken from the 100 Hz run.

## Meshes: Gmsh and Cubit

Both meshes have the same domain and the same element size rule (150 m away from the cavity). Numbers from the meshes and the Salvus dry run (CFL time step); cost = elements × time steps.

| | Gmsh (`gmsh_50hz`) | Cubit (`cubit_100hz`) |
|---|---|---|
| hexahedra | 459,416 | 280,360 |
| scaled Jacobian, min (within 100 m of the cavity) | 0.108 (0.108) | 0.233 (0.509) |
| elements with scaled Jacobian < 0.5 | 89,620 | 962 |
| minimum edge (sets the time step) | 0.39 m | 2.05 m |
| element edges away from the cavity (> 1 km) | median 236 m, up to 364 m | 151 m |
| cavity wall | 1440 facets, median edge 1.84 m, area −0.26 % | 864 facets, median edge 2.47 m, area −0.37 % |
| near-field check (GLL vs refined rule) | 1.6e-7 | 9.2e-11 |
| time step | 3.58e-6 s, 1.40 M steps for 5 s | 2.48e-5 s, 0.20 M steps |
| cost | 6.4e11 | 5.6e10 (11 × lower) |
| volume output at 50 Hz | 44,409 elements, 252 snapshots, 17.3 GB | 42,476 elements, 251 snapshots, 16.5 GB |

The 100 Hz run uses 202,000 time steps of 2.4752e-5 s, chosen so that 404 steps are exactly 0.01 s (the output interval is a whole number of steps, and the CFL time step would give 100.11 Hz). With Gmsh, the precursor factor 1.0 at the wall was needed: with 2.0 one hex at the curved wall is inverted.

## Running

```bash
python 01_model.py              # Cubit mesh, near-field check, observation and mesh figures
python 02_simulate.py --dry-run # build and validate the Salvus input
python 02_simulate.py --yes     # submit to the Salvus site in config.yaml
python 02_simulate.py --fetch   # wait; copies meta.json and progress.json (the volume stays on the cluster)
python 03_nn.py --submit --yes  # NN as a Slurm job of 03_nn.py next to the volume
python 03_nn.py --fetch         # wait; copies the NN results back
python 04_figures.py            # figures/nn_time_series
```

Results go to `output/<run>/{mesh,sim,nn}/` for the `run` named in `config.yaml`; nothing is overwritten, so a new physical setting needs a new run name. The Cubit host and folders are in the `cubit:` section of `config.yaml`; the remote copy of `mesh.e` is deleted after the download. The NN job runs this folder's `03_nn.py` and `config.yaml` with the seisnn installed in `remote.python`.
