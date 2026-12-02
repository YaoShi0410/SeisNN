"""Shared property and quality reporting for first-order Gmsh hex meshes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


# Gmsh/meshio Hex8 corner order.
_REFERENCE_CORNERS = np.asarray(
    [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ],
    dtype=np.float64,
)
_CUBIT_SAMPLE_POINTS = np.vstack(
    (_REFERENCE_CORNERS, np.zeros((1, 3), dtype=np.float64))
)
_GAUSS_COORDINATE = 1.0 / np.sqrt(3.0)
_VOLUME_SAMPLE_POINTS = np.asarray(
    [
        [xi, eta, zeta]
        for zeta in (-_GAUSS_COORDINATE, _GAUSS_COORDINATE)
        for eta in (-_GAUSS_COORDINATE, _GAUSS_COORDINATE)
        for xi in (-_GAUSS_COORDINATE, _GAUSS_COORDINATE)
    ],
    dtype=np.float64,
)
_EDGES = np.asarray(
    [
        [0, 1], [1, 2], [2, 3], [3, 0],
        [4, 5], [5, 6], [6, 7], [7, 4],
        [0, 4], [1, 5], [2, 6], [3, 7],
    ],
    dtype=np.int64,
)
_SPACE_DIAGONALS = np.asarray(
    [[0, 6], [1, 7], [2, 4], [3, 5]], dtype=np.int64
)
_CORNER_NEIGHBOURS = (
    (1, 3, 4),
    (0, 2, 5),
    (1, 3, 6),
    (0, 2, 7),
    (0, 5, 7),
    (1, 4, 6),
    (2, 5, 7),
    (3, 4, 6),
)


def _shape_derivatives(sample_points: np.ndarray) -> np.ndarray:
    """Return trilinear Hex8 derivatives at reference sample points."""
    sample_points = np.asarray(sample_points, dtype=np.float64)
    derivatives = np.empty((sample_points.shape[0], 8, 3), dtype=np.float64)
    xi = sample_points[:, 0, None]
    eta = sample_points[:, 1, None]
    zeta = sample_points[:, 2, None]
    corner_xi = _REFERENCE_CORNERS[:, 0][None, :]
    corner_eta = _REFERENCE_CORNERS[:, 1][None, :]
    corner_zeta = _REFERENCE_CORNERS[:, 2][None, :]
    derivatives[:, :, 0] = (
        corner_xi * (1.0 + eta * corner_eta) * (1.0 + zeta * corner_zeta)
        / 8.0
    )
    derivatives[:, :, 1] = (
        corner_eta * (1.0 + xi * corner_xi) * (1.0 + zeta * corner_zeta)
        / 8.0
    )
    derivatives[:, :, 2] = (
        corner_zeta * (1.0 + xi * corner_xi) * (1.0 + eta * corner_eta)
        / 8.0
    )
    return derivatives


_CUBIT_DERIVATIVES = _shape_derivatives(_CUBIT_SAMPLE_POINTS)
_VOLUME_DERIVATIVES = _shape_derivatives(_VOLUME_SAMPLE_POINTS)


def calculate_hex8_metrics(coordinates: np.ndarray) -> dict[str, np.ndarray]:
    """Calculate element-wise quality metrics for Hex8 coordinates.

    ``coordinates`` must have shape ``(element, 8, 3)`` and use the standard
    Gmsh Hex8 corner order. Jacobian metrics follow Cubit's linear-hexahedron
    convention. Skewness follows SPECFEM3D's normalized angular convention:
    zero is orthogonal and one is degenerate.
    """
    coordinates = np.asarray(coordinates, dtype=np.float64)
    if coordinates.ndim != 3 or coordinates.shape[1:] != (8, 3):
        raise ValueError("Hex8 coordinates must have shape (element, 8, 3)")

    jacobian = np.einsum(
        "qia,eib->eqab", _CUBIT_DERIVATIVES, coordinates, optimize=True
    )
    determinant = np.linalg.det(jacobian)
    # Cubit/Verdict uses the local corner-vector volume. The natural-coordinate
    # Hex8 Jacobian is smaller by 2^3, while the scaling cancels in the
    # dimensionless scaled Jacobian.
    cubit_jacobian = np.min(8.0 * determinant, axis=1)
    jacobian_axis_lengths = np.linalg.norm(jacobian[:, :8, :, :], axis=3)
    denominator = np.prod(jacobian_axis_lengths, axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled_at_corners = determinant[:, :8] / denominator
    cubit_scaled_jacobian = np.min(scaled_at_corners, axis=1)

    volume_jacobian = np.einsum(
        "qia,eib->eqab", _VOLUME_DERIVATIVES, coordinates, optimize=True
    )
    element_volume = np.sum(np.linalg.det(volume_jacobian), axis=1)

    edge_vectors = (
        coordinates[:, _EDGES[:, 1], :] - coordinates[:, _EDGES[:, 0], :]
    )
    edge_lengths = np.linalg.norm(edge_vectors, axis=2)
    minimum_edge = np.min(edge_lengths, axis=1)
    maximum_edge = np.max(edge_lengths, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        edge_aspect_ratio = maximum_edge / minimum_edge
    diagonal_vectors = (
        coordinates[:, _SPACE_DIAGONALS[:, 1], :]
        - coordinates[:, _SPACE_DIAGONALS[:, 0], :]
    )
    diagonal_lengths = np.linalg.norm(diagonal_vectors, axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        diagonal_aspect_ratio = (
            np.max(diagonal_lengths, axis=1) / np.min(diagonal_lengths, axis=1)
        )

    skewness = np.zeros(coordinates.shape[0], dtype=np.float64)
    for corner, neighbours in enumerate(_CORNER_NEIGHBOURS):
        vectors = coordinates[:, neighbours, :] - coordinates[:, corner, None, :]
        lengths = np.linalg.norm(vectors, axis=2)
        for first, second in ((0, 1), (0, 2), (1, 2)):
            divisor = lengths[:, first] * lengths[:, second]
            with np.errstate(divide="ignore", invalid="ignore"):
                cosine = np.einsum(
                    "ei,ei->e", vectors[:, first, :], vectors[:, second, :]
                ) / divisor
            angle = np.arccos(np.clip(cosine, -1.0, 1.0))
            angular_skewness = np.abs(angle - np.pi / 2.0) / (np.pi / 2.0)
            angular_skewness[~np.isfinite(angular_skewness)] = 1.0
            skewness = np.maximum(skewness, angular_skewness)

    return {
        "cubit_jacobian_m3": cubit_jacobian,
        "cubit_scaled_jacobian": cubit_scaled_jacobian,
        "specfem3d_skewness": skewness,
        "element_volume_m3": element_volume,
        "minimum_edge_length_m": minimum_edge,
        "maximum_edge_length_m": maximum_edge,
        "edge_aspect_ratio": edge_aspect_ratio,
        "diagonal_aspect_ratio": diagonal_aspect_ratio,
    }


def _statistics(values: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {"finite_count": 0, "non_finite_count": int(values.size)}
    quantiles = np.quantile(finite, [0.01, 0.05, 0.5, 0.95, 0.99])
    return {
        "finite_count": int(finite.size),
        "non_finite_count": int(values.size - finite.size),
        "min": float(np.min(finite)),
        "p01": float(quantiles[0]),
        "p05": float(quantiles[1]),
        "median": float(quantiles[2]),
        "mean": float(np.mean(finite)),
        "p95": float(quantiles[3]),
        "p99": float(quantiles[4]),
        "max": float(np.max(finite)),
    }


def _worst_element(
    *,
    values: np.ndarray,
    element_tags: np.ndarray,
    element_nodes: np.ndarray,
    sorted_node_tags: np.ndarray,
    sorted_coordinates: np.ndarray,
    low_is_bad: bool,
) -> dict[str, object]:
    finite = np.isfinite(values)
    if not finite.any():
        return {"element_tag": None, "centroid_m": None, "value": None}
    candidates = np.flatnonzero(finite)
    local_index = (
        np.argmin(values[finite]) if low_is_bad else np.argmax(values[finite])
    )
    index = int(candidates[local_index])
    node_indices = np.searchsorted(sorted_node_tags, element_nodes[index])
    centroid = np.mean(sorted_coordinates[node_indices], axis=0)
    return {
        "element_tag": int(element_tags[index]),
        "centroid_m": [float(value) for value in centroid],
        "value": float(values[index]),
    }


#: Gmsh Hex8 corner order taken from Salvus' tensor order (n = i + 2 j + 4 k, x fastest).
TENSOR_TO_GMSH = np.array([0, 1, 3, 2, 4, 5, 7, 6])

#: Metrics where a low value is bad (the others: a high value is bad).
LOW_IS_BAD = {
    "cubit_jacobian_m3": True,
    "cubit_scaled_jacobian": True,
    "specfem3d_skewness": False,
    "element_volume_m3": True,
    "minimum_edge_length_m": True,
    "maximum_edge_length_m": False,
    "edge_aspect_ratio": False,
    "diagonal_aspect_ratio": False,
}


def hex8_quality_report(corners: np.ndarray, *, chunk_size: int = 50_000) -> dict[str, object]:
    """Quality statistics of Hex8 elements given as corners (element, 8, 3) in Gmsh order.

    Same metrics and validation counts as the Gmsh report; the worst element
    is identified by its index and centroid.
    """
    corners = np.asarray(corners, dtype=np.float64)
    metrics: dict[str, np.ndarray] = {}
    for start in range(0, corners.shape[0], chunk_size):
        chunk = calculate_hex8_metrics(corners[start:start + chunk_size])
        for name, values in chunk.items():
            metrics.setdefault(name, np.empty(corners.shape[0]))[start:start + chunk_size] = values
    centroids = corners.mean(axis=1)
    quality = {}
    for name, values in metrics.items():
        finite = np.flatnonzero(np.isfinite(values))
        worst = int(finite[np.argmin(values[finite])] if LOW_IS_BAD[name] else finite[np.argmax(values[finite])])
        quality[name] = {
            "statistics": _statistics(values),
            "worst_element": {"index": worst, "centroid_m": centroids[worst].tolist(), "value": float(values[worst])},
        }
    validation = {
        "non_positive_jacobian_count": int(np.sum(metrics["cubit_jacobian_m3"] <= 0.0)),
        "non_positive_volume_count": int(np.sum(metrics["element_volume_m3"] <= 0.0)),
        "scaled_jacobian_below_0_5_count": int(np.sum(metrics["cubit_scaled_jacobian"] < 0.5)),
        "skewness_above_0_75_count": int(np.sum(metrics["specfem3d_skewness"] > 0.75)),
        "skewness_above_0_80_count": int(np.sum(metrics["specfem3d_skewness"] > 0.80)),
    }
    return {
        "mesh": {
            "element_count": int(corners.shape[0]),
            "element_type": "hexahedron8",
            "bounds_m": {axis: [float(corners[..., i].min()), float(corners[..., i].max())]
                         for i, axis in enumerate("xyz")},
        },
        "quality": quality,
        "validation": validation,
    }


def _physical_volume_counts(gmsh) -> dict[str, int]:
    counts: dict[str, int] = {}
    for dimension, physical_tag in gmsh.model.getPhysicalGroups(3):
        name = gmsh.model.getPhysicalName(dimension, physical_tag)
        if not name:
            name = f"physical_{physical_tag}"
        tags: list[np.ndarray] = []
        for entity_tag in gmsh.model.getEntitiesForPhysicalGroup(
            dimension, physical_tag
        ):
            _, entity_element_tags, _ = gmsh.model.mesh.getElements(
                dimension, int(entity_tag)
            )
            tags.extend(np.asarray(value, dtype=np.int64) for value in entity_element_tags)
        counts[name] = int(np.unique(np.concatenate(tags)).size) if tags else 0
    return dict(sorted(counts.items()))


def _skewness_histogram(values: np.ndarray) -> list[dict[str, float | int]]:
    finite = np.clip(values[np.isfinite(values)], 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, 21)
    counts, _ = np.histogram(finite, bins=edges)
    total = int(finite.size)
    return [
        {
            "lower": float(edges[index]),
            "upper": float(edges[index + 1]),
            "count": int(count),
            "percent": 100.0 * int(count) / total if total else 0.0,
        }
        for index, count in enumerate(counts)
    ]


def _write_json_atomic(path: Path, data: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def write_gmsh_mesh_properties(
    *,
    gmsh,
    mesh_file: Path,
    properties_file: Path,
    chunk_size: int = 50_000,
) -> dict[str, object]:
    """Inspect the current Gmsh model and atomically write its JSON report."""
    node_tags, node_coordinates, _ = gmsh.model.mesh.getNodes()
    node_tags = np.asarray(node_tags, dtype=np.int64)
    node_coordinates = np.asarray(node_coordinates, dtype=np.float64).reshape(-1, 3)
    node_order = np.argsort(node_tags)
    sorted_node_tags = node_tags[node_order]
    sorted_coordinates = node_coordinates[node_order]

    element_tag_blocks: list[np.ndarray] = []
    element_node_blocks: list[np.ndarray] = []
    element_types, element_tags, element_nodes = gmsh.model.mesh.getElements(3)
    for element_type, tags, nodes in zip(
        element_types, element_tags, element_nodes
    ):
        name, dimension, order, number_of_nodes, *_ = (
            gmsh.model.mesh.getElementProperties(element_type)
        )
        if dimension != 3 or order != 1 or number_of_nodes != 8:
            raise ValueError(
                "Mesh-property reporting supports only first-order Hex8 volume "
                f"elements; found {name!r} (order={order}, nodes={number_of_nodes})"
            )
        element_tag_blocks.append(np.asarray(tags, dtype=np.int64))
        element_node_blocks.append(
            np.asarray(nodes, dtype=np.int64).reshape(-1, number_of_nodes)
        )
    if not element_tag_blocks:
        raise ValueError("No three-dimensional Hex8 elements found")
    element_tags_array = np.concatenate(element_tag_blocks)
    element_nodes_array = np.vstack(element_node_blocks)

    metrics = {
        name: np.empty(element_tags_array.size, dtype=np.float64)
        for name in (
            "cubit_jacobian_m3",
            "cubit_scaled_jacobian",
            "specfem3d_skewness",
            "element_volume_m3",
            "minimum_edge_length_m",
            "maximum_edge_length_m",
            "edge_aspect_ratio",
            "diagonal_aspect_ratio",
        )
    }
    for start in range(0, element_tags_array.size, chunk_size):
        stop = min(start + chunk_size, element_tags_array.size)
        chunk_node_tags = element_nodes_array[start:stop]
        node_indices = np.searchsorted(sorted_node_tags, chunk_node_tags)
        if np.any(node_indices >= sorted_node_tags.size) or not np.array_equal(
            sorted_node_tags[node_indices], chunk_node_tags
        ):
            raise ValueError("Hex8 connectivity references an unknown node tag")
        chunk_metrics = calculate_hex8_metrics(sorted_coordinates[node_indices])
        for name, values in chunk_metrics.items():
            metrics[name][start:stop] = values

    low_is_bad = {
        "cubit_jacobian_m3": True,
        "cubit_scaled_jacobian": True,
        "specfem3d_skewness": False,
        "element_volume_m3": True,
        "minimum_edge_length_m": True,
        "maximum_edge_length_m": False,
        "edge_aspect_ratio": False,
        "diagonal_aspect_ratio": False,
    }
    definitions = {
        "cubit_jacobian_m3": (
            "Cubit/Verdict linear-hex minimum pointwise local-map volume at "
            "the eight corners and element center"
        ),
        "cubit_scaled_jacobian": (
            "Cubit/Verdict minimum corner Jacobian divided by the product of "
            "the three local-axis lengths; ideal=1, invalid<=0"
        ),
        "specfem3d_skewness": (
            "SPECFEM3D-style maximum normalized deviation of the 24 Hex8 "
            "corner angles from 90 degrees; ideal=0, degenerate=1"
        ),
        "element_volume_m3": "Signed Hex8 volume from 2x2x2 Gauss integration",
        "minimum_edge_length_m": "Minimum of the 12 Hex8 edge lengths",
        "maximum_edge_length_m": "Maximum of the 12 Hex8 edge lengths",
        "edge_aspect_ratio": "Maximum edge length divided by minimum edge length",
        "diagonal_aspect_ratio": (
            "SPECFEM3D maximum body-diagonal length divided by minimum "
            "body-diagonal length"
        ),
    }
    references = {
        "cubit_jacobian_m3": (
            "https://cubit.sandia.gov/files/cubit/15.8/help_manual/WebHelp/"
            "mesh_generation/mesh_quality_assessment/hexahedral_metrics.htm"
        ),
        "cubit_scaled_jacobian": (
            "https://cubit.sandia.gov/files/cubit/15.8/help_manual/WebHelp/"
            "mesh_generation/mesh_quality_assessment/hexahedral_metrics.htm"
        ),
        "specfem3d_skewness": (
            "https://github.com/SPECFEM/specfem3d/blob/master/src/meshfem3D/"
            "check_mesh_quality.f90"
        ),
        "diagonal_aspect_ratio": (
            "https://github.com/SPECFEM/specfem3d/blob/master/src/meshfem3D/"
            "check_mesh_quality.f90"
        ),
    }
    quality: dict[str, object] = {}
    for name, values in metrics.items():
        quality[name] = {
            "definition": definitions[name],
            "statistics": _statistics(values),
            "worst_element": _worst_element(
                values=values,
                element_tags=element_tags_array,
                element_nodes=element_nodes_array,
                sorted_node_tags=sorted_node_tags,
                sorted_coordinates=sorted_coordinates,
                low_is_bad=low_is_bad[name],
            ),
        }
        if name in references:
            quality[name]["reference"] = references[name]
    quality["specfem3d_skewness"]["histogram_20_bins"] = (
        _skewness_histogram(metrics["specfem3d_skewness"])
    )

    non_positive_jacobian = int(
        np.count_nonzero(
            ~np.isfinite(metrics["cubit_jacobian_m3"])
            | (metrics["cubit_jacobian_m3"] <= 0.0)
        )
    )
    non_positive_volume = int(
        np.count_nonzero(
            ~np.isfinite(metrics["element_volume_m3"])
            | (metrics["element_volume_m3"] <= 0.0)
        )
    )
    scaled_below_limit = int(
        np.count_nonzero(
            ~np.isfinite(metrics["cubit_scaled_jacobian"])
            | (metrics["cubit_scaled_jacobian"] < 0.5)
        )
    )
    skewness_above_warning = int(
        np.count_nonzero(metrics["specfem3d_skewness"] > 0.75)
    )
    skewness_above_critical = int(
        np.count_nonzero(metrics["specfem3d_skewness"] > 0.80)
    )
    warnings = []
    if scaled_below_limit:
        warnings.append(
            f"{scaled_below_limit} elements have Cubit scaled Jacobian below 0.5"
        )
    if skewness_above_warning:
        warnings.append(
            f"{skewness_above_warning} elements have SPECFEM3D skewness above 0.75"
        )
    if skewness_above_critical:
        warnings.append(
            f"{skewness_above_critical} elements have SPECFEM3D skewness above 0.80"
        )

    report: dict[str, object] = {
        "schema_version": 1,
        "mesh": {
            "source_file": mesh_file.name,
            "dimension": 3,
            "node_count": int(node_tags.size),
            "element_count": int(element_tags_array.size),
            "element_type": "hexahedron8",
            "nodes_per_element": 8,
            "shape_order": 1,
            "bounds_m": {
                "x": [
                    float(np.min(node_coordinates[:, 0])),
                    float(np.max(node_coordinates[:, 0])),
                ],
                "y": [
                    float(np.min(node_coordinates[:, 1])),
                    float(np.max(node_coordinates[:, 1])),
                ],
                "z": [
                    float(np.min(node_coordinates[:, 2])),
                    float(np.max(node_coordinates[:, 2])),
                ],
            },
            "physical_volume_element_counts": _physical_volume_counts(gmsh),
        },
        "quality": quality,
        "validation": {
            "non_positive_jacobian_count": non_positive_jacobian,
            "non_positive_volume_count": non_positive_volume,
            "scaled_jacobian_below_0_5_count": scaled_below_limit,
            "skewness_above_0_75_count": skewness_above_warning,
            "skewness_above_0_80_count": skewness_above_critical,
            "warnings": warnings,
        },
    }
    _write_json_atomic(properties_file, report)
    if non_positive_jacobian or non_positive_volume:
        raise ValueError(
            "Invalid Hex8 mesh: "
            f"non-positive Jacobian elements={non_positive_jacobian}, "
            f"non-positive volume elements={non_positive_volume}; "
            f"details written to {properties_file}"
        )
    return report


def write_gmsh_mesh_properties_from_file(
    *, mesh_file: Path, properties_file: Path
) -> dict[str, object]:
    """Open an existing Gmsh file and write the same mesh-property report."""
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(str(mesh_file))
        return write_gmsh_mesh_properties(
            gmsh=gmsh,
            mesh_file=mesh_file,
            properties_file=properties_file,
        )
    finally:
        gmsh.finalize()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Write a JSON property and quality report for a Gmsh Hex8 mesh."
    )
    parser.add_argument("mesh_file", type=Path)
    parser.add_argument("properties_file", type=Path)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    report = write_gmsh_mesh_properties_from_file(
        mesh_file=args.mesh_file.resolve(),
        properties_file=args.properties_file.resolve(),
    )
    print(
        f"Wrote {args.properties_file}: "
        f"{report['mesh']['element_count']} Hex8 elements; "
        f"warnings={len(report['validation']['warnings'])}"
    )


if __name__ == "__main__":
    main()
