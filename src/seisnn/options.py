"""Near-field treatments (:class:`Affine`, :class:`Shell`, :class:`Gated`) and cavities (:class:`Cuboid`, :class:`Sphere`).

The NN kernels are singular at the test mass; each treatment handles the material
close to it differently:

* :class:`Affine`: no cavity (full and half space). An inner exclusion sphere, plus
  subtraction of the local affine field inside a complete regularization sphere.
* :class:`Shell`: a spherical cavity around the test mass; the integral starts at
  ``inner_radius``.
* :class:`Gated`: the test mass in a meshed void. All material is integrated; a
  mesh-only gate checks the GLL quadrature near the test mass first.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Affine:
    """No cavity: exclusion within ``inner_radius`` [m] and local affine subtraction.

    ``regularization_radius``: ``"auto"`` (the largest complete sphere inside
    ``domain_bounds`` and the output ``roi``, times ``safety_factor``), a number [m]
    or one number per test mass. ``domain_bounds`` = (lower, upper) of the physical
    box [m]; ``roi`` = (centre [m], radius [m]) of the volume-output region.
    """

    inner_radius: float
    regularization_radius: float | str | list = "auto"
    safety_factor: float = 0.9
    domain_bounds: tuple | None = None
    roi: tuple | None = None

    kind = "affine"


@dataclass(frozen=True)
class Shell:
    """Spherical cavity: integrate from ``inner_radius`` [m] (the cavity wall) outwards."""

    inner_radius: float

    kind = "shell"


@dataclass(frozen=True)
class Gated:
    """Test mass in a meshed void: all material is integrated.

    ``radius`` [m]: elements this close to the test mass are checked (scalar
    forces) or integrated with a subdivided Gauss rule (vector forces,
    ``subdivisions`` per direction). The gate fails if the GLL error exceeds
    ``tolerance``. ``restrict_to_sphere`` integrates only the output elements that
    reach the NN sphere (scalar forces; the vector engine always does).
    """

    radius: float = 10.0
    subdivisions: int = 4
    tolerance: float = 0.01
    restrict_to_sphere: bool = True

    kind = "gated"


_KINDS = {"affine": Affine, "shell": Shell, "gated": Gated}


def near_field(kind: str, **options):
    """The near-field treatment ``kind`` ("affine", "shell" or "gated") with ``options``.

    For configs: ``near_field(**cfg["nn"]["near_field"])`` with
    ``near_field: {kind: affine, inner_radius: 10.0}``. Unknown options raise TypeError.
    """
    if kind not in _KINDS:
        raise ValueError(f"unknown near-field kind {kind!r}; expected one of {sorted(_KINDS)}")
    return _KINDS[kind](**options)


@dataclass(frozen=True)
class Cuboid:
    """Box-shaped cavity: ``center`` [m], ``size`` (x, y, z) [m]; ``fill`` "void" or "crust" (filled with rock)."""

    center: tuple
    size: tuple
    fill: str = "void"

    def __post_init__(self):
        if self.fill not in ("void", "crust"):
            raise ValueError(f"fill must be 'void' or 'crust', got {self.fill!r}")
        if np.any(np.asarray(self.size, dtype=float) <= 0):
            raise ValueError("cuboid sizes must be positive")

    @property
    def lower(self) -> np.ndarray:
        return np.asarray(self.center, dtype=np.float64) - 0.5 * np.asarray(self.size, dtype=np.float64)

    @property
    def upper(self) -> np.ndarray:
        return np.asarray(self.center, dtype=np.float64) + 0.5 * np.asarray(self.size, dtype=np.float64)

    def contains(self, points, tolerance: float = 0.0) -> np.ndarray:
        """True for points inside (``tolerance`` > 0 widens, < 0 shrinks the box)."""
        points = np.atleast_2d(np.asarray(points, dtype=float))
        return np.all((points >= self.lower - tolerance) & (points <= self.upper + tolerance), axis=1)


@dataclass(frozen=True)
class Sphere:
    """Spherical cavity: ``center`` [m], ``radius`` [m]."""

    center: tuple
    radius: float

    def __post_init__(self):
        if float(self.radius) <= 0:
            raise ValueError("the sphere radius must be positive")


def cavity(kind: str, **options):
    """``Cuboid(**options)`` or ``Sphere(**options)`` for ``kind`` "cuboid" or "sphere" (configs)."""
    classes = {"cuboid": Cuboid, "sphere": Sphere}
    if kind not in classes:
        raise ValueError(f"unknown cavity kind {kind!r}; expected 'cuboid' or 'sphere'")
    return classes[kind](**options)
