#!/usr/bin/env python3
"""Step 2 - simulation: Salvus elastic wavefield with displacement volume output.

On a local Salvus site the run completes here. On a remote site the job is
submitted only with --yes; `02_simulate.py --fetch` then waits for it and
downloads the outputs (resumable). Writes output/<run>/sim/ (obs.json,
dry_run.json, job_info.json, salvus/{meta.json, volume_output.h5}).

    python 02_simulate.py --dry-run        # build and validate the Salvus input only
    python 02_simulate.py --yes            # run (local site) or submit (remote site)
    python 02_simulate.py --fetch          # remote: wait and download
    python 02_simulate.py --cancel --yes   # cancel the submitted remote job
"""

import argparse
import json
import shutil
import sys
from pathlib import Path, PurePosixPath

import numpy as np
import yaml

import seisnn
from seisnn import cluster

HERE = Path(__file__).resolve().parent


def case_runs(cfg: dict) -> dict:
    """The runs of this case: ``{run name: settings}`` (one run, named in config.yaml)."""
    return {cfg["run"]: cfg}


def simulation_input(cfg: dict, mesh_file: Path):
    """``(waveform, summary, observations)``: the validated Salvus input (nothing is run)."""
    import salvus.namespace as sn

    sim = cfg["simulation"]
    mesh = sn.UnstructuredMesh.from_h5(str(mesh_file))
    required = {"VP", "VS", "RHO", "fluid"} | ({"QKAPPA", "QMU"} if sim["attenuation"] else set())
    if required - set(mesh.elemental_fields):
        raise ValueError(f"the Salvus mesh is missing {sorted(required - set(mesh.elemental_fields))}")
    output = sim["volume_output"]
    roi = output.get("roi")
    if roi:  # output only the region of interest; it must cover every NN sphere
        mask = seisnn.roi_mask(mesh.get_element_nodes(), center=roi["center"], radius=roi["radius"],
                               nn_positions=cfg["test_masses"]["positions"], nn_radius=cfg["nn"]["outer_radius"])
        mesh.attach_field("region_of_interest", mask)

    source = sim["source"]
    stf = sn.simple_config.stf.Ricker(center_frequency=float(sim["wavelet"]["frequency"]),
                                      time_shift_in_seconds=float(sim["wavelet"]["time_shift"]))
    fx, fy, fz = map(float, source["force"])
    surface_z = float(cfg["domain"]["upper"][2])
    if np.isclose(source["position"][2], surface_z):
        salvus_source = sn.simple_config.source.cartesian.SideSetVectorPoint3D(
            point=tuple(map(float, source["position"])), direction=(0.0, 0.0, 1.0), side_set_name="z1",
            fx=fx, fy=fy, fz=fz, offset=0.0, source_time_function=stf)
    else:
        x, y, z = map(float, source["position"])
        salvus_source = sn.simple_config.source.cartesian.VectorPoint3D(
            x=x, y=y, z=z, fx=fx, fy=fy, fz=fz, source_time_function=stf)
    observations = {"sources": {"src.0": dict(zip("xyz", map(float, source["position"])))}}

    waveform = sn.simple_config.simulation.Waveform(
        mesh=mesh, sources=salvus_source, receivers=[],
        start_time_in_seconds=float(sim["start_time"]), end_time_in_seconds=float(sim["end_time"]))
    order = int(sim["polynomial_order"])
    waveform.domain.polynomial_order = order  # Salvus uses order 4 unless told otherwise
    dt = sim["time_step"]
    if dt is None:  # CFL estimate of the mesh
        vp = np.asarray(mesh.elemental_fields["VP"], dtype=float)
        vp = vp if vp.ndim == 1 else np.max(vp, axis=tuple(range(1, vp.ndim)))
        dt = float(mesh.compute_time_step(max_velocity=vp, simulation_order=order)[0])
    waveform.physics.wave_equation.time_step_in_seconds = float(dt)
    waveform.physics.wave_equation.attenuation = bool(sim["attenuation"])
    absorbing = sim["absorbing"]
    waveform.physics.wave_equation.boundaries = [sn.simple_config.boundary.Absorbing(
        width_in_meters=float(absorbing["width"]), side_sets=list(absorbing["side_sets"]),
        taper_amplitude=float(absorbing["taper_amplitude"]))]
    steps = max(1, int(round(1.0 / (float(output["sampling_frequency"]) * dt))))
    waveform.output.volume_data.filename = str(output["filename"])
    waveform.output.volume_data.format = "hdf5"
    waveform.output.volume_data.fields = ["displacement"]
    waveform.output.volume_data.sampling_interval_in_time_steps = steps
    waveform.validate()

    time_steps = int(np.ceil((float(sim["end_time"]) - float(sim["start_time"])) / dt))
    snapshots = int(np.ceil(time_steps / steps)) + 1  # Salvus writes step 0 and every `steps` after it
    summary = {"site": sim["site"], "elements": int(mesh.nelem), "dt_s": float(dt),
               "time_steps": time_steps, "volume_output_interval_steps": steps,
               "volume_output_frequency_hz": 1.0 / (steps * dt), "volume_output_snapshots": snapshots,
               "polynomial_order": order}
    if roi:
        # Salvus pads the (order + 1)^3 points to a multiple of 8 and stores float32 displacement
        # plus float64 coordinates.
        points = (order + 1) ** 3
        storage = int(np.ceil(points / 8.0)) * 8
        selected = int(mask.sum())
        summary.update(roi_elements=selected,
                       estimated_volume_output_bytes=selected * (storage * 3 * 4 * snapshots + points * 3 * 8))
    return waveform, summary, observations


def is_remote(site: str) -> bool:
    site = site.strip().lower()
    return site != "local" and not site.startswith("local_")


def run_or_submit(cfg: dict, sim_dir: Path, yes: bool) -> None:
    import salvus.namespace as sn

    sim = cfg["simulation"]
    if (sim_dir / "job_info.json").exists() or (sim_dir / "salvus").exists():
        raise SystemExit(f"{sim_dir} already holds a simulation; choose a new run name")
    waveform, summary, observations = simulation_input(cfg, sim_dir.parent / "mesh" / "mesh.h5")
    remote = is_remote(sim["site"])
    if remote and not yes:
        raise SystemExit(f"Submitting to the remote site {sim['site']!r} needs --yes")
    sim_dir.mkdir(parents=True, exist_ok=True)
    (sim_dir / "obs.json").write_text(json.dumps(observations, indent=2))
    (sim_dir / "dry_run.json").write_text(json.dumps(summary, indent=2))
    shutil.copy(HERE / "config.yaml", sim_dir / "config.yaml")
    if not remote:
        sn.api.run(input_file=waveform, site_name=sim["site"], output_folder=str(sim_dir / "salvus"),
                   overwrite=False, delete_remote_files=False, wall_time_in_seconds=int(sim["wall_time"]),
                   ranks=int(sim["ranks"]), get_all=True)
        print(f"Simulation complete: {sim_dir / 'salvus'}")
        return
    job = sn.api.run_async(input_file=waveform, site_name=sim["site"], wall_time_in_seconds=int(sim["wall_time"]),
                           ranks=int(sim["ranks"]))
    info = {"job_name": str(job.job_name), "site_name": sim["site"], "ranks": int(sim["ranks"]),
            "remote_working_dir": str(job.working_dir),
            "remote_output_dir": str(PurePosixPath(str(job.working_dir)) / "output"),
            "remote_tmp_dir": str(job.tmp_path),
            "volume_output_filename": Path(sim["volume_output"]["filename"]).name, "status": "submitted"}
    (sim_dir / "job_info.json").write_text(json.dumps(info, indent=2))
    print(f"Submitted Salvus job {info['job_name']} on {sim['site']}; then run 02_simulate.py --fetch")


def remote_volume_path(job, info: dict) -> str:
    """Salvus' path of the remote volume output (large outputs may live in the tmp folder)."""
    name = info["volume_output_filename"]
    try:
        files, _ = job.get_output_files(get_all=True)
    except Exception:
        files = {}
    matches = [str(path) for path in files.values() if PurePosixPath(str(path)).name == name]
    if len(matches) > 1:
        raise RuntimeError(f"Salvus reported several outputs named {name}: {matches}")
    return matches[0] if matches else str(PurePosixPath(info["remote_tmp_dir"]) / name)


def fetch(cfg: dict, sim_dir: Path) -> None:
    """Wait for the remote job; download the light outputs and (``remote.download_volume``) the volume output."""
    import salvus.namespace as sn

    info_file = sim_dir / "job_info.json"
    info = json.loads(info_file.read_text())
    job = sn.api.get_job(site_name=info["site_name"], job_name=info["job_name"])
    status = cluster.wait_salvus(job, poll_interval=float(cfg["remote"]["poll_interval"]))
    if status != "finished":
        info["status"] = status
        info_file.write_text(json.dumps(info, indent=2))
        raise SystemExit(f"Remote job ended with status {status}.\n{job.get_diagnosis_string()}")
    host, name = cfg["remote"]["host"], info["volume_output_filename"]
    volume = bool(cfg["remote"].get("download_volume", True))
    info["remote_volume_path"] = remote_volume_path(job, info)
    cluster.download(host, info["remote_output_dir"] + "/", sim_dir / "salvus", exclude=[name])
    if volume:
        cluster.download(host, info["remote_volume_path"], sim_dir / "salvus" / name)
    info["status"] = "downloaded" if volume else "finished_remote"
    info_file.write_text(json.dumps(info, indent=2))
    print(f"Simulation outputs in {sim_dir / 'salvus'}" + ("" if volume else " (volume stays on the cluster)"))


def cancel(sim_dir: Path, yes: bool) -> None:
    """Cancel the submitted remote job (scancel through Salvus); the folder stays, marked cancelled."""
    import salvus.namespace as sn

    if not yes:
        raise SystemExit("Cancelling a job on the cluster needs --yes")
    info_file = sim_dir / "job_info.json"
    info = json.loads(info_file.read_text())
    sn.api.get_job(site_name=info["site_name"], job_name=info["job_name"]).cancel()
    info["status"] = "cancelled"
    info_file.write_text(json.dumps(info, indent=2))
    print(f"Cancelled {info['job_name']}; delete {sim_dir} before submitting this run again")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true", help="build and validate the Salvus input only")
    action.add_argument("--fetch", action="store_true", help="wait for the remote job and download its outputs")
    action.add_argument("--cancel", action="store_true", help="cancel the submitted remote job (with --yes)")
    parser.add_argument("--yes", action="store_true", help="confirm a submission to (or cancel on) a remote site")
    runs = case_runs(yaml.safe_load((HERE / "config.yaml").read_text()))
    parser.add_argument("--run", choices=sorted(runs), action="append", help="only this run (default: all)")
    args = parser.parse_args()
    for name in args.run or runs:
        cfg, sim_dir = runs[name], HERE / "output" / name / "sim"
        print(f"run {name}:")
        if args.dry_run:
            _, summary, _ = simulation_input(cfg, sim_dir.parent / "mesh" / "mesh.h5")
            for key, value in summary.items():
                print(f"  {key}: {value}")
        elif args.fetch:
            fetch(cfg, sim_dir)
        elif args.cancel:
            cancel(sim_dir, args.yes)
        else:
            run_or_submit(cfg, sim_dir, args.yes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
