"""Streamed time-chunk reduction of the NN kernels against the stored wavefield.

The per-test-mass dipole term is the plain Lagrangian form (shell and gated
strategies) or the affine-regularized form (affine strategy, recognized by the
``local_element`` entry its kernels carry).
"""

from __future__ import annotations

import h5py
import numpy as np

from seisnn.nn.gradient import displacement_gradient_from_gll
from seisnn.utils import chunk_slices


def calculate_forces(
    *,
    displacement_dataset: h5py.Dataset,
    points_per_element: int,
    derivative: np.ndarray,
    inverse_jacobian: np.ndarray,
    density: np.ndarray,
    kernels: list[dict[str, np.ndarray | float | int]],
    directions: np.ndarray,
    time_chunk_size: int,
    element_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Return ``(bulk, dipole, local_displacements)`` [N, N, m], each (n_masses, n_times).

    ``element_indices`` restricts the stored output elements to those that reach
    the integration sphere. ``local_displacements`` is
    ``None`` unless the kernels come from the affine strategy.
    """
    affine = bool(kernels) and "local_element" in kernels[0]
    number_of_elements = (
        displacement_dataset.shape[1] if element_indices is None else element_indices.size
    )
    if density.shape != (
        number_of_elements,
        points_per_element,
    ):
        raise ValueError("Density does not match the volume wavefield layout")
    number_of_times = int(displacement_dataset.shape[0])
    bulk_forces = np.empty((len(kernels), number_of_times), dtype=np.float64)
    dipole_forces = np.empty_like(bulk_forces)
    local_displacements = np.empty_like(bulk_forces) if affine else None

    for time_slice in chunk_slices(number_of_times, time_chunk_size):
        if element_indices is None:
            displacement = np.asarray(
                displacement_dataset[time_slice, :, :, :points_per_element],
                dtype=np.float64,
            )
        else:
            # The volume output also holds elements outside the NN sphere (e.g.
            # an animation box); keep only those that reach it before
            # converting to float64.
            displacement = np.asarray(
                displacement_dataset[time_slice, :, :, :points_per_element]
            )[:, element_indices].astype(np.float64)
        if not np.all(np.isfinite(displacement)):
            raise ValueError(f"Non-finite displacement in time slice {time_slice}")
        gradient = displacement_gradient_from_gll(
            displacement=displacement,
            derivative=derivative,
            inverse_jacobian=inverse_jacobian,
        )
        for index, (kernel, direction) in enumerate(
            zip(kernels, directions, strict=True)
        ):
            if affine:
                dipole_forces[index, time_slice] = _affine_dipole(
                    displacement=displacement,
                    gradient=gradient,
                    density=density,
                    kernel=kernel,
                    direction=direction,
                    points_per_element=points_per_element,
                    local_out=local_displacements[index],
                    time_slice=time_slice,
                    index=index,
                )
            else:
                dipole_forces[index, time_slice] = _plain_dipole(
                    displacement=displacement,
                    density=density,
                    kernel=kernel,
                    direction=direction,
                )
        divergence = gradient[:, :, 0, :] + gradient[:, :, 4, :] + gradient[:, :, 8, :]
        for index, kernel in enumerate(kernels):
            bulk_forces[index, time_slice] = np.einsum(
                "tep,ep->t", -divergence, np.asarray(kernel["bulk"])
            )
        del displacement, gradient, divergence
        print(
            f"Processed raw time samples {time_slice.start + 1}-"
            f"{time_slice.stop}/{number_of_times}",
            flush=True,
        )

    results = [("bulk forces", bulk_forces), ("dipole forces", dipole_forces)]
    if affine:
        results.append(("local displacements", local_displacements))
    for name, result in results:
        if not np.all(np.isfinite(result)):
            raise ValueError(f"Calculated {name} are not finite")
    return bulk_forces, dipole_forces, local_displacements


def _plain_dipole(
    *, displacement: np.ndarray, density: np.ndarray, kernel: dict, direction: np.ndarray
) -> np.ndarray:
    """Lagrangian dipole term (shell and gated strategies)."""
    radial_direction = np.asarray(kernel["radial_direction"])
    direction_dot_radial = np.asarray(kernel["direction_dot_radial"])
    displacement_dot_direction = np.einsum(
        "tecp,c->tep", displacement, direction
    )
    displacement_dot_radial = np.einsum(
        "tecp,epc->tep", displacement, radial_direction
    )
    # Integrate directly over the material shell or sphere. The empty cavern is
    # the finite inner boundary, so no local principal-value affine subtraction
    # is appropriate at the material-free centre.
    dipole_term = density[None, ...] * (
        displacement_dot_direction
        - 3.0
        * displacement_dot_radial
        * direction_dot_radial[None, ...]
    )
    return np.einsum("tep,ep->t", dipole_term, np.asarray(kernel["dipole"]))


def _affine_dipole(
    *,
    displacement: np.ndarray,
    gradient: np.ndarray,
    density: np.ndarray,
    kernel: dict,
    direction: np.ndarray,
    points_per_element: int,
    local_out: np.ndarray,
    time_slice: slice,
    index: int,
) -> np.ndarray:
    """Affine-regularized dipole term (affine strategy); also fills ``local_out``."""
    offset = np.asarray(kernel["offset"])
    radial_direction = np.asarray(kernel["radial_direction"])
    direction_dot_radial = np.asarray(kernel["direction_dot_radial"])
    regularization_mask = np.asarray(
        kernel["regularization_mask"], dtype=np.float64
    )[None, ...]
    local_weights = np.asarray(kernel["local_weights"])
    local_element = int(kernel["local_element"])
    local_displacement = np.einsum(
        "tcp,p->tc",
        displacement[:, local_element, :, :points_per_element],
        local_weights,
    )
    local_gradient = np.einsum(
        "tip,p->ti",
        gradient[:, local_element, :, :points_per_element],
        local_weights,
    ).reshape(-1, 3, 3)
    if not np.all(np.isfinite(local_gradient)):
        raise ValueError(
            f"Test mass {index} has a non-finite local displacement gradient"
        )
    local_out[time_slice] = np.einsum(
        "tc,c->t", local_displacement, direction
    )
    local_density = float(kernel["local_density"])
    displacement_dot_direction = np.einsum(
        "tecp,c->tep", displacement, direction
    )
    displacement_dot_radial = np.einsum(
        "tecp,epc->tep", displacement, radial_direction
    )
    # The principal-value kernel integrates constant and linear fields to zero
    # only over complete centred shells. Subtract the local affine field solely
    # inside the validated complete neighborhood; outside it, retain the
    # original field so physical and output boundaries are not removed.
    affine_dot_direction = np.einsum(
        "tcj,c,epj->tep",
        local_gradient,
        direction,
        offset,
        optimize=True,
    )
    affine_dot_radial = np.einsum(
        "tcj,epj,epc->tep",
        local_gradient,
        offset,
        radial_direction,
        optimize=True,
    )
    relative_dot_direction = (
        density[None, ...] * displacement_dot_direction
        - local_density
        * regularization_mask
        * (
            local_out[time_slice, None, None]
            + affine_dot_direction
        )
    )
    relative_dot_radial = (
        density[None, ...] * displacement_dot_radial
        - local_density
        * regularization_mask
        * (
            np.einsum(
                "tc,epc->tep", local_displacement, radial_direction
            )
            + affine_dot_radial
        )
    )
    dipole_term = relative_dot_direction - (
        3.0
        * relative_dot_radial
        * direction_dot_radial[None, ...]
    )
    return np.einsum("tep,ep->t", dipole_term, np.asarray(kernel["dipole"]))
