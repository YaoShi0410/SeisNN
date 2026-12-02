# Benchmark: homogeneous half space

Newtonian noise (NN) at a test mass 2 km below the free surface of a homogeneous elastic half space. The wavefield is excited by a vertical point force at the surface.

![Observation system](figures/observation_system.png)

| Item | Value |
|---|---|
| Domain | x, y ∈ [−4, 16] km, z ∈ [−8, 0] km; free surface z = 0; 3 km absorbing layers (grey) on the other five faces |
| Medium | Vp 3000 m/s, Vs 1700 m/s, ρ 2700 kg/m³, Qp 300, Qs 150 (attenuation on) |
| Source | vertical 1 N point force at (1000, 1000, 0) m, Ricker 2 Hz, 1 s time shift |
| Mesh / solver | Gmsh tet→hex, 1.5 elements per S wavelength at 5 Hz; Salvus, polynomial order 4; output at about 30 Hz for 0–12 s |
| Test mass | 211 kg at (10000, 10000, −2000) m, force along +x |
| NN integration | native GLL points within 2 km of the test mass (dashed), outside a 10 m inner exclusion; affine-regularized dipole kernel |

## This folder

| File | Purpose |
|---|---|
| `config.yaml` | every setting of the benchmark (SI units; keys named as the arguments of the `seisnn` functions) |
| `01_model.py` … `04_figures.py` | one script per step; each calls `seisnn` (and Salvus) directly |
| `output/` | results (generated, not versioned) |
| `figures/` | figures |

`run: reference` in `config.yaml` names the run: its results go to `output/reference/{mesh,sim,nn}/`. Nothing is overwritten: a step whose output exists does nothing. For a changed physical setting, give the run a new name.

## Steps

```bash
python 01_model.py                 # mesh + material model -> output/<run>/mesh/; observation figure
python 02_simulate.py --dry-run    # build and validate the Salvus input (dt, steps, ROI, output size)
python 02_simulate.py --yes        # submit the simulation -> output/<run>/sim/
python 02_simulate.py --fetch      # wait for the job and download the volume output
python 03_nn.py                    # NN forces -> output/<run>/nn/results.h5
python 04_figures.py               # figures/NN_forces.{pdf,png}
```

All scripts read `config.yaml` in this folder; each result folder keeps a copy of it.

## Where the simulation runs

`simulation.site` in `config.yaml` is `jupiter_2026_5`: an HPC Salvus site with 32 ranks. Set it to your own Salvus site (and `remote.host` to its ssh alias). The simulation has about 494 k elements, about 20 k time steps and a 4.8 GB volume output.

Remote submission is a deliberate act:

- submit with `python 02_simulate.py --yes`;
- then `python 02_simulate.py --fetch` waits for the job and downloads the volume output by resumable rsync.

A run from scratch took about 12 minutes:

| Step | Time |
|---|---|
| `01_model.py` (local) | 26 s |
| `02_simulate.py --dry-run` | 26 s |
| `02_simulate.py --yes` (including the 380 MB mesh upload) | 55 s |
| `02_simulate.py --fetch` (queue 3.5 min, Salvus 39 s on 32 GPU ranks, 4.8 GB download about 5.5 min) | 9.5 min |
| `03_nn.py` | 56 s |
| `04_figures.py` | 10 s |

The queue and download times depend on the cluster's load and the network. About 5.3 GB of local disk is needed.

## Result (full benchmark)

![NN forces](figures/NN_forces.png)

A second run of all steps from scratch reproduced the NN within 3e-6 of its peak (GPU simulations are not bitwise repeatable).

- **bulk NN** (red): compression only. It omits the free-surface contribution.
- **dipole NN** (black): the **total** NN inside the 2 km sphere.
- **Plane-wave predictions** from the test-mass displacement ξ along +x, drawn because the medium is homogeneous:
  - 4π GρMξ: P wave, bulk term;
  - 8π/3 GρMξ: bulk + cavity;
  - −4π/3 GρMξ: the cavity term.

  They are valid only within the direct-P window.
- **Time window:** from 1 s before the direct P arrival to the end of the record.


