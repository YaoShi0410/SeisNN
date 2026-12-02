"""Cluster helpers (optional toolbox): Slurm jobs over ssh, resumable downloads, waiting for Salvus jobs.

Every function here that writes on the cluster (:func:`submit_script`) is a
deliberate act: call it only after the run has been approved.
"""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
import time
from pathlib import Path

#: Slurm states after which a job will not change any more.
FINAL_STATES = ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL", "PREEMPTED")


def _ssh(host: str, command: str) -> str:
    result = subprocess.run(["ssh", host, command], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ssh {host} {command!r} failed ({result.returncode}): {result.stderr.strip()}")
    return result.stdout.strip()


def batch_script(script: str, *, args=(), remote_dir: str, python: str, slurm: dict, modules=(),
                 job_name: str = "seisnn") -> str:
    """Text of a Slurm batch file that runs ``python script args...`` in ``remote_dir`` (log: ``job.log``)."""
    lines = ["#!/bin/bash", f"#SBATCH --job-name={job_name}", f"#SBATCH --output={remote_dir}/job.log"]
    lines += [f"#SBATCH --{key}={value}" for key, value in slurm.items()]
    if modules:  # module scripts may use unset variables: load them before set -u
        lines.append("module load " + " ".join(shlex.quote(m) for m in modules))
    lines += [
        "set -euo pipefail",
        'export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"',
        f"cd {shlex.quote(remote_dir)}",
        " ".join(shlex.quote(str(part)) for part in (python, Path(script).name, *args)),
        "",
    ]
    return "\n".join(lines)


def submit_script(script, *, args=(), host: str, remote_dir: str, python: str, slurm: dict, modules=(),
                  files=(), job_name: str = "seisnn") -> str:
    """Copy ``script`` and ``files`` to ``remote_dir`` on ``host`` and submit ``python script args...`` with sbatch.

    ``slurm``: sbatch options without the dashes (``{"partition": "booster",
    "time": "01:00:00"}``); ``modules``: environment modules loaded first. The
    batch file is ``remote_dir/job.sh``, the log ``remote_dir/job.log``. Returns
    the Slurm job id. Writes on the cluster.
    """
    batch = batch_script(str(script), args=args, remote_dir=remote_dir, python=python, slurm=dict(slurm),
                         modules=modules, job_name=job_name)
    local = [Path(script), *map(Path, files)]
    for path in local:
        if not path.is_file():
            raise FileNotFoundError(path)
    _ssh(host, f"mkdir -p {shlex.quote(remote_dir)}")
    subprocess.run(["rsync", "-a", *map(str, local), f"{host}:{remote_dir}/"], check=True)
    subprocess.run(["ssh", host, f"cat > {shlex.quote(remote_dir + '/job.sh')}"], input=batch, text=True, check=True)
    output = _ssh(host, f"sbatch --parsable {shlex.quote(remote_dir + '/job.sh')}")
    job_id = output.split(";")[0].strip()
    if not job_id.isdigit():
        raise RuntimeError(f"Unexpected sbatch output: {output!r}")
    return job_id


def job_state(host: str, job_id: str) -> str:
    """Slurm state of ``job_id`` (PENDING, RUNNING, COMPLETED, FAILED, ...), or UNKNOWN. Read-only."""
    output = _ssh(host, f"sacct -j {shlex.quote(str(job_id))} -X -n -P -o State")
    states = [line.split()[0] for line in output.splitlines() if line.strip()]
    return states[0] if states else "UNKNOWN"


def _resume_option() -> str:
    text = subprocess.run(["rsync", "--help"], check=True, capture_output=True, text=True).stdout
    return "--append-verify" if "--append-verify" in text else "--append"


def download(host: str, remote_path: str, local_path, *, exclude=()) -> Path:
    """Copy ``remote_path`` from ``host`` to ``local_path`` with rsync.

    A folder (``remote_path`` ending in ``/``) is synchronised, without the
    names in ``exclude``. A file is downloaded resumably through
    ``<local_path>.part``: an interrupted call continues where it stopped, the
    final size is checked against the remote one, and an existing complete file
    is kept. HDF5 files are opened once to check them. Never deletes local files.
    """
    local_path = Path(local_path)
    if remote_path.endswith("/"):
        local_path.mkdir(parents=True, exist_ok=True)
        options = [item for name in exclude for item in ("--exclude", name)]
        subprocess.run(["rsync", "-a", "--partial", *options, f"{host}:{remote_path}", f"{local_path}/"], check=True)
        return local_path
    size = int(_ssh(host, f"stat -c %s {shlex.quote(remote_path)}"))
    if size <= 0:
        raise RuntimeError(f"Remote file is empty: {remote_path}")
    local_path.parent.mkdir(parents=True, exist_ok=True)
    if local_path.is_file():
        if local_path.stat().st_size == size:
            _check_hdf5(local_path)
            return local_path
        raise RuntimeError(f"{local_path} exists with a different size than {host}:{remote_path}; move it aside")
    partial = local_path.with_name(local_path.name + ".part")
    marker = local_path.with_name(local_path.name + ".part.json")
    record = {"host": host, "remote_path": remote_path, "remote_size": size}
    if marker.is_file() and json.loads(marker.read_text(encoding="utf-8")) != record:
        raise RuntimeError(f"The partial download {partial} belongs to another file (see {marker})")
    if partial.exists() and not marker.is_file():
        raise RuntimeError(f"Untracked partial download found: {partial}")
    remaining = size - (partial.stat().st_size if partial.is_file() else 0)
    if shutil.disk_usage(local_path.parent).free < remaining + 1024**3:
        raise OSError(f"Not enough local disk space: {remaining / 1024**3:.2f} GiB still to download")
    marker.write_text(json.dumps(record), encoding="utf-8")
    print(f"Downloading {size / 1024**3:.2f} GiB from {host}:{remote_path}", flush=True)
    subprocess.run(["rsync", "-a", "--partial", _resume_option(), "--progress", f"{host}:{remote_path}",
                    str(partial)], check=True)
    if partial.stat().st_size != size:
        raise RuntimeError(f"Downloaded {partial.stat().st_size} bytes, expected {size}: {partial}")
    _check_hdf5(partial)
    partial.replace(local_path)
    marker.unlink()
    return local_path


def _check_hdf5(path: Path) -> None:
    if not path.name.removesuffix(".part").endswith((".h5", ".hdf5")):
        return
    import h5py

    try:
        with h5py.File(path, "r") as handle:
            if not list(handle.keys()):
                raise RuntimeError(f"HDF5 file has no root objects: {path}")
    except OSError as exc:
        raise RuntimeError(f"HDF5 file is incomplete: {path}") from exc


def wait_salvus(job, *, poll_interval: float = 30.0, retries: int = 3) -> str:
    """Wait for a Salvus job (``sn.api.get_job(...)``); returns ``finished``, ``failed`` or ``cancelled``.

    ``job.wait()`` first; if Salvus cannot report the state, the status is
    refreshed every ``poll_interval`` seconds, giving up after ``retries``
    unknown answers in a row.
    """
    def name(status) -> str:
        return str(getattr(status, "name", status)).lower()

    try:
        status = name(job.wait())
    except Exception as error:  # Salvus raises various errors when the site is unreachable
        print(f"Salvus could not wait for the job ({type(error).__name__}: {error}); polling instead", flush=True)
        status = "unknown"
    unknown = 0
    while status not in ("finished", "failed", "cancelled"):
        if status == "unknown":
            unknown += 1
            if unknown > retries:
                raise RuntimeError(f"The Salvus job state stayed unknown after {retries} refreshes")
        else:
            unknown = 0
        time.sleep(poll_interval)
        try:
            status = name(job.update_status(force_update=True))
        except Exception as error:
            print(f"Status refresh failed ({type(error).__name__}: {error})", flush=True)
            status = "unknown"
    return status
