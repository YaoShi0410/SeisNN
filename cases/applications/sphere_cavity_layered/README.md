# Application: spherical cavity below a 50 m surface layer

The model of [`sphere_cavity_half_space`](../sphere_cavity_half_space/README.md) with a horizontal surface layer 50 m thick. The output is the NN (gravity) time series at the test mass, 250 m deep at the centre of a 20 m spherical cavity, for a vertical 1 N surface force 2 km away.

![Observation system](figures/observation_system.png)

![Mesh sections](figures/mesh_sections.png)

Mesh sections through the cavity centre (`01_model.py`): (a, b) close-ups, (c) the size grading over ±600 m, (d) the physical domain (the absorbing layers outside it are not shown) with the NN sphere (dotted).

| Item | Value |
|---|---|
| Layer, 0 to −50 m | Vp 2000 m/s, Vs 1000 m/s, ρ 2500 kg/m³, Qp 100, Qs 50 |
| Half space below | Vp 5000 m/s, Vs 3000 m/s, ρ 2700 kg/m³, Qp 300, Qs 150 |
| Q, velocities | at 5 Hz (linear-solid reference frequency 0.5 × 10 Hz) |
| Mesh | Coreform Cubit (`seisnn.meshing.cubit_sphere_mesh`): structured grid at 2 elements per S wavelength at 10 Hz in the crust (150 m); an O-grid between the cavity and the box \|x\|, \|y\| ≤ 200 m, −450 m ≤ z ≤ −50 m. The full-width slab 0 > z > −450 m (layer, upper crust and O-grid) is refined once (factor 3): 50 m in the layer (3 elements across it), 2.5 m at the cavity wall; the transition elements lie only on the flat slab bottom. |
| Solver | Salvus, order 4, dt = 1/40400 s = 2.4752e-5 s (0.19 % below the CFL estimate of 2.4799e-5 s), 0–8 s (waves guided by the layer are slow); displacement output at exactly 100 Hz (every 404 steps, 801 snapshots, no interpolation) in a 3.2 km sphere |
| NN | as in the half-space case, plus the layer-interface term (both sides of z = −50 m, i.e. the density jump times **u**·**n**) |

Everything else is identical to the half-space case: domain, absorbing layers, source, cavity, NN sphere (2.75 km) and test mass.

## Runs

| Run | Mesh | Displacement output |
|---|---|---|
| `cubit_100hz` (in `config.yaml`) | Cubit | 100 Hz, 801 snapshots, 373.6 GB |
| `cubit_25hz` | Cubit (same mesh) | 25 Hz |

A run on a Gmsh mesh (tet → hex; 25 m in the layer, 5 m at the cavity wall) became unstable near the cavity at t = 1.67 s, and Salvus stopped with NaNs. The worst Gmsh element (scaled Jacobian 0.063) lies on the cavity wall.

## Meshes: Gmsh and Cubit

Numbers from the meshes and the Salvus dry run (CFL time step); cost = elements × time steps.

| | Gmsh (unstable) | Cubit (`cubit_100hz`) |
|---|---|---|
| hexahedra (layer; crust) | 3,281,364 (1,630,796; 1,650,568) | 1,423,272 (181,548; 1,241,724) |
| layer elements | about 35 m, 2 across the layer | 50 m wide, 16.7 m tall (3 across) |
| scaled Jacobian, min (within 100 m of the cavity) | 0.063 (0.087) | 0.178 (0.553) |
| elements with scaled Jacobian < 0.5 | 1,725,128 | 38,314 (72 below 0.3), in the slab-bottom transitions |
| minimum edge (sets the time step) | 0.41 m | 1.83 m |
| cavity wall | 1440 facets, median edge 1.84 m, area −0.26 % | 864 facets, median edge 2.47 m, area −0.37 % |
| near-field check (GLL vs refined rule) | 2.5e-7 | 5.5e-11 |
| time step | 3.74e-6 s, 2.14 M steps for 8 s | 2.48e-5 s, 0.32 M steps |
| cost | 7.0e12 | 4.6e11 (15 × lower) |
| volume output (25 Hz, 3.2 km sphere) | 654,762 elements, 205 GB | 301,892 elements, 94 GB |

The volume-output row is for the 25 Hz setting. The 100 Hz run has 801 snapshots and 373.6 GB, with 323,200 time steps of 2.4752e-5 s, chosen so that 404 steps are exactly 0.01 s (the output interval is a whole number of steps, and the CFL time step would give 100.06 Hz).

The Cubit slab spends about 1 M elements on 50 m cells in the upper crust, where 150 m would do; they keep the transition elements away from the cavity. The Gmsh mesh needed 13 h for 4.0 s on 4 GPU nodes; the Cubit mesh took 51 min for 8 s on 4 nodes.

## NN result (100 Hz output)

![NN time series](figures/nn_time_series.png)

NN force F and gravity perturbation δg = F/M at the test mass for the 1 N vertical surface force: (a) x, (b) z. Total NN (dipole) with the bulk (compression only), cavity-wall, free-surface and layer-interface terms. Peaks from `output/cubit_100hz/nn/results.h5`, with the half-space case (its run `cubit_100hz`, same mesh rules, same 100 Hz output) for comparison:

| | layered, x | layered, z | half space, x | half space, z |
|---|---|---|---|---|
| total NN (dipole), peak | 3.85e-19 N at 1.55 s | 4.48e-19 N at 1.50 s | 2.05e-19 N at 1.21 s | 5.72e-19 N at 1.25 s |
| bulk (compression only) | 3.68e-19 N | 2.00e-19 N | 1.79e-19 N | 1.03e-19 N |
| cavity wall | 0.84e-19 N | 2.72e-19 N | 1.24e-19 N | 5.70e-19 N |
| free surface | 0.87e-19 N | 0.71e-19 N | 1.00e-19 N | 1.02e-19 N |
| layer interface (z = −50 m) | 0.07e-19 N | 0.07e-19 N | – | – |

The term peaks occur at different times, so they do not add up to the total. The end of the record is 1.2e-4 of the peak. The y component is 1.3e-6 of z, as expected from the mesh's symmetry about y = 0.

Results:

- With the layer, the peak |F_x| is 1.88 × the half-space value and the peak |F_z| 0.78 ×. The main peaks are 0.25–0.34 s later.
- From 3 to 5.5 s the force carries a decaying 8.1 Hz coda, 2.5 % (x) and 2.6 % (z) of the peak.
- The interface term is below 2 % of the total.
- Output rate, 25 Hz (`cubit_25hz`) against 100 Hz (`cubit_100hz`): peak |F_x| 3.78e-19 → 3.85e-19 N (+2.0 %), peak |F_z| 4.18e-19 → 4.48e-19 N (+7.3 %). The 1–10 Hz spectra (direct DFT) differ by 0.11 % (x) and 0.10 % (z) in relative L2; the largest amplitude difference is 1.3 % at 10 Hz (x).

Interpretation:

- The 8 Hz coda fits a wave guided by the 50 m layer. That it is the layer's Airy phase (the group-velocity minimum of its surface waves) is a guess and has not been checked against a dispersion curve. It is not the S quarter-wavelength resonance of the layer (Vs/4H = 5 Hz).
- The larger F_x comes with a larger bulk x term (2.1 × the half space), and the smaller F_z with a smaller cavity-wall z term (0.48 ×). At 100 Hz |F| between 12.5 and 25 Hz is at most 1.1 % (x) and 0.4 % (z) of its spectral peak, and below 5e-6 above 25 Hz, so the output is free of aliasing for practical purposes.
- The 25 Hz peaks are lower because the samples fell beside the crests. Peak values should be taken from the 100 Hz run when comparing with other codes.

## Running

As in the half-space case (`01_model.py` … `03_nn.py`: Cubit mesh on the cubit host, simulation and NN on the cluster, only light outputs fetched). `04_figures.py` draws `nn_time_series`: the force and δg = F/M at the test mass (x, z), total (dipole) with the bulk, cavity-wall, free-surface and interface terms.

Results go to `output/<run>/` for the `run` named in `config.yaml`; nothing is overwritten.
