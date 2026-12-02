"""Inspection and checks of an imported all-hex Exodus mesh.

No Salvus import: the Salvus conversion is in :mod:`seisnn.salvus_adapter.exodus_mesh`.
Checks: HEX8 blocks; the expected counts (``expected``: ``nodes``, ``elements``,
``element_blocks``, ``side_set_faces``; each optional); a name for every Exodus side
set; X/Y/Z coordinates; a bounding box equal to the domain.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _char_names(variable) -> list[str]:
    import netCDF4

    return [str(name).strip() for name in netCDF4.chartostring(variable[:])]


def inspect_exodus(exodus_file: Path) -> dict:
    """Coordinates, element blocks (id, type, count), connectivity and side sets of an Exodus file."""
    import netCDF4

    with netCDF4.Dataset(exodus_file, "r") as dataset:
        coordinates = np.column_stack([dataset.variables[name][:] for name in ("coordx", "coordy", "coordz")])
        block_ids = [int(value) for value in dataset.variables["eb_prop1"][:]]
        blocks, connectivity = [], []
        for index, block_id in enumerate(block_ids, start=1):
            variable = dataset.variables[f"connect{index}"]
            data = np.asarray(variable[:], dtype=np.int64) - 1
            blocks.append({"id": block_id, "element_type": str(variable.getncattr("elem_type")),
                           "elements": int(data.shape[0]), "nodes_per_element": int(data.shape[1])})
            connectivity.append(data)
        side_sets = {}
        if "ss_prop1" in dataset.variables:
            for index, set_id in enumerate(dataset.variables["ss_prop1"][:], start=1):
                side_sets[int(set_id)] = int(dataset.variables[f"elem_ss{index}"].shape[0])
        coordinate_names = _char_names(dataset.variables["coor_names"]) if "coor_names" in dataset.variables \
            else ["X", "Y", "Z"]
        data_model = dataset.data_model
    return {
        "coordinates": np.asarray(coordinates, dtype=np.float64),
        "coordinate_names": coordinate_names,
        "blocks": blocks,
        "connectivity": np.vstack(connectivity),
        "side_sets": side_sets,
        "data_model": data_model,
    }


def check_inspection(raw: dict, *, expected: dict, side_set_ids: dict[int, str], lower, upper,
                     tolerance: float, fill_block: int | None) -> tuple[dict, list[str]]:
    """Report and failed checks of the raw Exodus content against the configuration."""
    failures: list[str] = []

    def require(condition: bool, message: str) -> None:
        if not condition:
            failures.append(message)

    coordinates = raw["coordinates"]
    box_lower, box_upper = coordinates.min(axis=0), coordinates.max(axis=0)
    blocks = {block["id"]: block["elements"] for block in raw["blocks"]}
    report = {
        "file_data_model": raw["data_model"],
        "nodes": int(coordinates.shape[0]),
        "elements": int(raw["connectivity"].shape[0]),
        "element_blocks": raw["blocks"],
        "side_set_faces": {str(key): value for key, value in raw["side_sets"].items()},
        "bounding_box_m": {"min": box_lower.tolist(), "max": box_upper.tolist()},
    }
    require(all(block["element_type"].upper().startswith("HEX") and block["nodes_per_element"] == 8
                for block in raw["blocks"]), "all element blocks are HEX8")
    if "nodes" in expected:
        require(report["nodes"] == int(expected["nodes"]), f"node count {report['nodes']} != {expected['nodes']}")
    if "elements" in expected:
        require(report["elements"] == int(expected["elements"]),
                f"element count {report['elements']} != {expected['elements']}")
    if "element_blocks" in expected:
        wanted = {int(key): int(value) for key, value in expected["element_blocks"].items()}
        require(blocks == wanted, f"element blocks {blocks} != {wanted}")
    if "side_set_faces" in expected:
        wanted = {int(key): int(value) for key, value in expected["side_set_faces"].items()}
        require(raw["side_sets"] == wanted, f"side-set faces {raw['side_sets']} != {wanted}")
    require(set(raw["side_sets"]) <= set(side_set_ids),
            f"Exodus side sets without a configured name: {sorted(set(raw['side_sets']) - set(side_set_ids))}")
    require([name.upper() for name in raw["coordinate_names"]] == ["X", "Y", "Z"], "coordinate axes are X, Y, Z")
    require(np.allclose(box_lower, lower, atol=tolerance, rtol=0.0)
            and np.allclose(box_upper, upper, atol=tolerance, rtol=0.0),
            f"bounding box {box_lower.tolist()}..{box_upper.tolist()} != the configured domain")
    if fill_block is not None:
        require(fill_block in blocks, f"fill_block {fill_block} is not an element block of the file ({sorted(blocks)})")
        require(len(blocks) >= 2, "a fill_block needs at least one other (rock) element block")
    return report, failures


def write_netcdf4_copy(source: Path, target: Path) -> None:
    """Copy every dimension, attribute and variable into a NetCDF-4 file (the Salvus reader needs HDF5)."""
    import netCDF4

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    with netCDF4.Dataset(source, "r") as src, netCDF4.Dataset(temporary, "w", format="NETCDF4") as dst:
        src.set_auto_maskandscale(False)
        dst.setncatts({name: src.getncattr(name) for name in src.ncattrs()})
        for name, dimension in src.dimensions.items():
            dst.createDimension(name, None if dimension.isunlimited() else len(dimension))
        for name, variable in src.variables.items():
            copy = dst.createVariable(name, variable.dtype, variable.dimensions)
            copy.setncatts({attr: variable.getncattr(attr) for attr in variable.ncattrs()})
            copy.set_auto_maskandscale(False)
            if variable.size:
                copy[:] = variable[:]
    temporary.replace(target)
