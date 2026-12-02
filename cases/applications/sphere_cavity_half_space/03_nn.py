#!/usr/bin/env python3
"""Step 3 - Newtonian noise: vector force on the test mass (dipole = total), bulk and surface terms.

The volume output stays on the cluster (remote.download_volume: false), so the NN
runs there as a Slurm job of this same script next to the volume:
--submit --yes uploads this script and config.yaml and submits it (writes on the
cluster); --fetch copies results.h5 back once the job is done.
With a local volume (output/<run>/sim/salvus/volume_output.h5) it runs here.
Writes output/<run>/nn/results.h5 (channels TM_x, TM_y, TM_z; extra arrays
surface_<term> for each nn.surface_terms entry); never overwritten.

    python 03_nn.py --submit --yes [--memory-gb 64]    # remote: submit
    python 03_nn.py --fetch                            # remote: results back
    python 03_nn.py [--check]                          # local volume
    python 03_nn.py --volume V --mesh M --meta J --output results.h5   # explicit files (the cluster job)
"""

import argparse
import json
import sys
from pathlib import Path, PurePosixPath

import yaml

import seisnn
from seisnn import cluster

HERE = Path(__file__).resolve().parent


def nn_options(cfg: dict) -> dict:
    """Keyword arguments of seisnn.nn_force_vectors (besides the volume) from config.yaml."""
    nn = cfg["nn"]
    return dict(positions=cfg["test_masses"]["positions"], names=cfg["test_masses"]["names"],
                mass=cfg["test_masses"]["mass"], outer_radius=nn["outer_radius"],
                near_field=seisnn.near_field(**nn["near_field"]), cavity=seisnn.cavity(**cfg["cavity"]),
                surface_terms=nn["surface_terms"], free_surface_z=cfg["domain"]["upper"][2],
                interfaces_z=[m["top_z"] for m in cfg["materials"][1:]], time_chunk_size=nn["time_chunk_size"])


def compute(cfg: dict, *, volume, mesh, meta, output: Path, memory_gb: float, check: bool = False) -> None:
    output = Path(output)
    with seisnn.open_volume(volume, mesh, meta) as vol:
        print(vol, flush=True)
        if check:
            print(json.dumps(seisnn.nn_check(vol, **{k: v for k, v in nn_options(cfg).items()
                                                     if k not in ("names", "mass", "time_chunk_size")}), indent=1))
            return
        output.parent.mkdir(parents=True, exist_ok=True)   # also the scratch folder of batched runs
        forces = seisnn.nn_force_vectors(vol, **nn_options(cfg), memory_gb=memory_gb, cache_dir=output.parent)
    seisnn.save_forces(output, forces, config=cfg)
    print(f"Wrote {output}")


def submit(cfg: dict, run: Path, memory_gb: float, yes: bool) -> None:
    remote, nn_dir = cfg["remote"], run / "nn"
    if (nn_dir / "job.json").exists():
        raise SystemExit(f"{nn_dir / 'job.json'} exists: this run's NN was submitted already")
    if not yes:
        raise SystemExit(f"Submitting the NN on {remote['host']!r} needs --yes")
    info = json.loads((run / "sim" / "job_info.json").read_text())
    remote_dir = f"{remote['work_dir'].rstrip('/')}/{cfg['run']}"
    args = ["--volume", info["remote_volume_path"],
            "--mesh", str(PurePosixPath(info["remote_working_dir"]) / "input" / "mesh.h5"),
            "--meta", str(PurePosixPath(info["remote_output_dir"]) / "meta.json"),
            "--output", "results.h5", "--memory-gb", str(memory_gb)]
    job_id = cluster.submit_script(Path(__file__), args=args, files=[HERE / "config.yaml"], host=remote["host"],
                                   remote_dir=remote_dir, python=remote["python"], slurm=remote["slurm"],
                                   modules=remote.get("modules", ()), job_name=f"seisnn-{cfg['name']}-{cfg['run']}")
    nn_dir.mkdir(parents=True, exist_ok=True)
    (nn_dir / "job.json").write_text(json.dumps({"host": remote["host"], "remote_dir": remote_dir,
                                                 "slurm_job": job_id}, indent=2))
    print(f"Submitted Slurm job {job_id} on {remote['host']} ({remote_dir})")


def fetch(run: Path) -> None:
    nn_dir = run / "nn"
    job = json.loads((nn_dir / "job.json").read_text())
    state = cluster.job_state(job["host"], job["slurm_job"])
    print(f"Slurm job {job['slurm_job']}: {state}")
    if state == "COMPLETED":
        for name in ("results.h5", "job.log"):
            cluster.download(job["host"], f"{job['remote_dir']}/{name}", nn_dir / name)
        print(f"Wrote {nn_dir / 'results.h5'}")
    elif state in cluster.FINAL_STATES:
        raise SystemExit(f"The NN job ended with {state}; see {job['remote_dir']}/job.log on {job['host']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--submit", action="store_true", help="remote: submit the NN job next to the volume")
    parser.add_argument("--yes", action="store_true", help="confirm the submission on the cluster")
    parser.add_argument("--fetch", action="store_true", help="remote: check the job and copy results.h5 back")
    parser.add_argument("--check", action="store_true", help="local: what would be integrated (no wavefield read)")
    parser.add_argument("--memory-gb", type=float, default=4.0, help="operator memory per batch of positions")
    for name in ("volume", "mesh", "meta", "output"):
        parser.add_argument(f"--{name}", type=Path, help="explicit file (used by the cluster job)")
    args = parser.parse_args()
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    run = HERE / "output" / cfg["run"]
    if args.volume:  # explicit files: the cluster job (or any volume)
        compute(cfg, volume=args.volume, mesh=args.mesh, meta=args.meta, output=args.output,
                memory_gb=args.memory_gb, check=args.check)
    elif args.submit:
        submit(cfg, run, args.memory_gb, args.yes)
    elif args.fetch:
        fetch(run)
    else:
        salvus = run / "sim" / "salvus"
        output = run / "nn" / "results.h5"
        if output.exists() and not args.check:
            print(f"{output} exists; nothing to do (choose a new run name for new settings)")
            return 0
        compute(cfg, volume=salvus / cfg["simulation"]["volume_output"]["filename"], mesh=run / "mesh" / "mesh.h5",
                meta=salvus / "meta.json", output=output, memory_gb=args.memory_gb, check=args.check)
    return 0


if __name__ == "__main__":
    sys.exit(main())
