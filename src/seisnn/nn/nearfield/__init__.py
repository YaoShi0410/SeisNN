"""Near-field treatments of the singular NN kernels.

* ``shell`` (spherical cavities): no special treatment; the cavity is the inner boundary.
* ``affine`` (full and half space): :mod:`seisnn.nn.nearfield.affine`.
* ``gated`` (test mass in a meshed cavity): :mod:`seisnn.nn.nearfield.gated`.
"""

STRATEGIES = ("shell", "affine", "gated")
