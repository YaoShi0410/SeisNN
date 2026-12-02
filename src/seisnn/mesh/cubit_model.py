"""All-hex Coreform Cubit mesh of a box domain with a spherical cavity and horizontal layers.

Runs inside Cubit (imports only ``cubit`` and the standard library; Cubit plays
a Python file line by line, so the driver runs it with ``exec``). Reads
``params.json`` from the working directory (written by
:func:`seisnn.mesh.cubit_remote.cubit_parameters`) and writes ``mesh.e``
(Exodus, Cubit's own format) and ``build.json``.

Construction:

1. The box minus the sphere is webcut by the planes through the sphere centre,
   by the faces of an inner box (centre +- ``inner_half_width``) and by the
   layer interfaces: a grid of boxes, eight of them around the cavity.
2. Each of these eight is split by the diagonal planes through the centre into
   three blocks (an O-grid): a four-sided sphere patch swept to a quarter face
   of the inner box. Edges on the inner box and the sphere get
   ``inner_intervals``; the radial edges ``radial_intervals`` with the
   geometric ``radial_bias`` away from the sphere. All other boxes are mapped
   at ``base_size``.
3. ``cavity_refinements`` conformal 3-refinements (every edge split in three)
   of the O-grid region, or with ``refine_region_bottom`` of the whole
   full-width slab from the top down to that depth (it then holds the upper
   layers and the O-grid, and the transition elements lie only on its flat
   bottom).
"""

import json
import math
import statistics
import time

import cubit

P = json.load(open("params.json"))
START = time.perf_counter()
LOWER, UPPER = P["lower"], P["upper"]
CX, CY, CZ = P["center"]
A = P["inner_half_width"]


def cmd(text):
    print("Cubit> " + text, flush=True)
    errors = cubit.get_error_count()
    if cubit.cmd(text) is False or cubit.get_error_count() > errors:
        raise RuntimeError("Cubit command failed: " + text)


def ids(values):
    return " ".join(str(v) for v in sorted(set(values)))


def z_range(volume):
    box = cubit.get_bounding_box("volume", volume)
    return box[6], box[7]


def surfaces_of(volume):
    return [int(s) for s in cubit.parse_cubit_list("surface", f"in volume {volume}")]


def sphere_surface_ids():
    return [int(s) for s in cubit.get_entities("surface")
            if "sphere" in str(cubit.get_surface_type(int(s))).lower()]


def cavity_volume_ids():
    spheres = set(sphere_surface_ids())
    return [int(v) for v in cubit.get_entities("volume") if set(surfaces_of(int(v))) & spheres]


def distance(point):
    return math.dist(point, (CX, CY, CZ))


def volumes_between(top, bottom):
    return [int(v) for v in cubit.get_entities("volume")
            if z_range(int(v))[0] >= bottom - 1e-6 and z_range(int(v))[1] <= top + 1e-6]


def stats(values):
    finite = [v for v in values if math.isfinite(v)]
    return {"min": min(finite), "mean": statistics.fmean(finite), "max": max(finite)}


def build():
    cmd("reset")
    cmd("set duplicate block elements off")
    cmd(f"create brick x {UPPER[0] - LOWER[0]} y {UPPER[1] - LOWER[1]} z {UPPER[2] - LOWER[2]}")
    cmd(f"volume 1 move x {(LOWER[0] + UPPER[0]) / 2} y {(LOWER[1] + UPPER[1]) / 2} z {(LOWER[2] + UPPER[2]) / 2}")
    cmd(f"create sphere radius {P['radius']}")
    cmd(f"volume 2 move x {CX} y {CY} z {CZ}")
    cmd("subtract volume 2 from volume 1")

    planes = {("x", CX), ("x", CX - A), ("x", CX + A), ("y", CY), ("y", CY - A), ("y", CY + A),
              ("z", CZ), ("z", CZ - A), ("z", CZ + A)} | {("z", z) for z in P["interfaces"]}
    for axis, value in sorted(planes):
        k = "xyz".index(axis)
        if LOWER[k] < value < UPPER[k]:                     # planes on the domain boundary cut nothing
            cmd(f"webcut volume all with plane {axis}plane offset {value}")

    # O-grid: the six diagonal planes give six pieces per octant (one per ordering of
    # |x|, |y|, |z|); the two pieces with the same dominant axis are united again.
    offsets = {"x": CX, "y": CY, "z": CZ}
    for plane, axis in (("x", "z"), ("x", "y"), ("y", "x")):
        for angle in (45, -45):
            cubit.cmd(f"webcut volume {ids(cavity_volume_ids())} with plane {plane}plane offset {offsets[plane]} "
                      f"rotate {angle} about {axis} center {CX} {CY} {CZ}")
    groups = {}
    for v in cavity_volume_ids():
        box = cubit.get_bounding_box("volume", v)
        d = [(box[3 * i] + box[3 * i + 1]) / 2 - (CX, CY, CZ)[i] for i in range(3)]
        k = max(range(3), key=lambda i: abs(d[i]))
        groups.setdefault((k,) + tuple(1 if x > 0 else -1 for x in d), []).append(v)
    for members in groups.values():
        if len(members) > 1:
            cmd(f"unite volume {ids(members)}")
    cmd(f"regularize volume {ids(cavity_volume_ids())}")
    cmd("imprint all")
    cmd("merge all")

    volumes = [int(v) for v in cubit.get_entities("volume")]
    spheres = sphere_surface_ids()
    cavity = cavity_volume_ids()
    if len(cavity) != 24:
        raise RuntimeError(f"O-grid decomposition gave {len(cavity)} cavity blocks, expected 24")
    boxes = [v for v in volumes if v not in cavity]
    arcs = {int(c) for s in spheres for c in cubit.parse_cubit_list("curve", f"in surface {s}")}

    cmd(f"volume all size {P['base_size']}")
    targets = []
    for v in cavity:
        source = next(s for s in surfaces_of(v) if s in spheres)
        target = max(surfaces_of(v), key=lambda s: distance(cubit.surface(s).center_point()))
        targets.append(target)
        cmd(f"volume {v} scheme sweep source surface {source} target surface {target}")
    faces = {int(c) for t in targets for c in cubit.parse_cubit_list("curve", f"in surface {t}")}
    radial = sorted({int(c) for v in cavity for c in cubit.parse_cubit_list("curve", f"in volume {v}")}
                    - arcs - faces)
    cmd(f"curve {ids(faces | arcs)} interval {P['inner_intervals']}")
    for c in radial:
        start = min((int(x) for x in cubit.parse_cubit_list("vertex", f"in curve {c}")),
                    key=lambda x: distance(cubit.vertex(x).coordinates()))
        cmd(f"curve {c} interval {P['radial_intervals']}")
        cmd(f"curve {c} scheme bias factor {P['radial_bias']} start vertex {start}")
    cmd(f"volume {ids(boxes)} scheme map")
    cmd(f"mesh volume {ids(cavity)}")
    cmd(f"mesh volume {ids(boxes)}")
    unmeshed = [v for v in volumes if not cubit.is_meshed("volume", v)]
    if unmeshed:
        raise RuntimeError(f"volumes not meshed: {unmeshed}")
    counts = {"base": len(cubit.get_entities("hex"))}

    region = list(cavity)
    if P.get("refine_region_bottom") is not None:
        region = sorted(set(region) | set(volumes_between(UPPER[2], P["refine_region_bottom"])))
    for _ in range(P["cavity_refinements"]):
        cmd(f"refine hex in volume {ids(region)} numsplit 1 depth 1 smooth")
    counts["refined"] = len(cubit.get_entities("hex"))

    bounds = [UPPER[2], *P["interfaces"], LOWER[2]]
    for k, name in enumerate(P["block_names"]):
        cmd(f"block {k + 1} add volume {ids(volumes_between(bounds[k], bounds[k + 1]))}")
        cmd(f'block {k + 1} name "{name}"')
    cmd(f"sideset 1 add surface {ids(spheres)}")
    cmd('sideset 1 name "cavern"')

    hexes = [int(h) for h in cubit.get_entities("hex")]
    quality = {m: stats([float(q) for q in cubit.get_quality_values("hex", hexes, m)])
               for m in ("scaled jacobian", "skew", "aspect ratio")}
    cmd('export mesh "mesh.e" overwrite')
    json.dump({"params": P, "counts": counts, "elements": len(hexes), "nodes": len(cubit.get_entities("node")),
               "cubit_quality": quality, "elapsed_s": time.perf_counter() - START,
               "cubit_version": str(cubit.get_version())}, open("build.json", "w"), indent=2)
    print(f"DONE {len(hexes)} hexahedra", flush=True)


build()
