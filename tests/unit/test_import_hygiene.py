"""No seisnn module imports salvus at import time; the Salvus builders import it when called."""

import importlib
import importlib.util
import subprocess
import sys

import pytest

SALVUS_FREE = [
    "seisnn",
    "seisnn.volume",
    "seisnn.options",
    "seisnn.compute",
    "seisnn.examples",
    "seisnn.meshing",
    "seisnn.cluster",
    "seisnn.constants",
    "seisnn.utils",
    "seisnn.io.jsonio",
    "seisnn.io.volume",
    "seisnn.io.salvus_mesh",
    "seisnn.io.meta",
    "seisnn.io.results",
    "seisnn.io.provenance",
    "seisnn.geometry.locate",
    "seisnn.nn",
    "seisnn.nn.gll",
    "seisnn.nn.geometry",
    "seisnn.nn.gradient",
    "seisnn.nn.density",
    "seisnn.nn.kernels",
    "seisnn.nn.forces",
    "seisnn.nn.nearfield.affine",
    "seisnn.nn.nearfield.gated",
    "seisnn.nn.quadrature",
    "seisnn.nn.vector",
    "seisnn.analysis",
    "seisnn.analysis.analytic",
    "seisnn.analysis.coupling",
    "seisnn.analysis.cuboid",
    "seisnn.analysis.vectors",
    "seisnn.mesh",
    "seisnn.mesh.materials",
    "seisnn.mesh.exodus",
    "seisnn.mesh.gmsh_box",
    "seisnn.mesh.quality",
    "seisnn.mesh.cubit_remote",
    "seisnn.salvus_adapter.mesh",
    "seisnn.salvus_adapter.hex_mesh",
    "seisnn.plotting",
    "seisnn.plotting.style",
    "seisnn.plotting.nn",
    "seisnn.plotting.observation",
    "seisnn.plotting.cuboid",
    "seisnn.plotting.sphere",
]


@pytest.mark.parametrize("module", SALVUS_FREE)
def test_module_does_not_import_salvus(module):
    if importlib.util.find_spec(module) is None:
        pytest.skip(f"{module} is not part of this tree")
    # A fresh interpreter, so modules imported by other tests cannot mask the check.
    code = (
        f"import importlib, sys; importlib.import_module({module!r}); "
        "sys.exit(1 if any(m == 'salvus' or m.startswith('salvus.') for m in sys.modules) else 0)"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_version_is_exposed():
    seisnn = importlib.import_module("seisnn")
    assert isinstance(seisnn.__version__, str) and seisnn.__version__
