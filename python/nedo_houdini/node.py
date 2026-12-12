"""Cook and callbacks of the NeDO Solver SOP."""

import hashlib
import os
import threading

import numpy as np

import hou

from . import client

# the solver's parameters, named as upstream; read at the start frame and fixed for the run
PARMS = (
    "substeps",
    "poisson_ratio",
)
PARMS += (
    "gravity",
    "damping_rate",
    "friction",
    "friction_eps",
    "body_contact_radius",
    "body_contact_stiffness",
)
PARMS += ("cloth_contact_radius", "cloth_contact_stiffness", "dat_gamma", "query_radius", "filter_rings")
PARMS += ("rest_exclusion_radius", "iterations", "edge_eps")
PARMS += ("initialization",)  # a menu, its token goes to the solver
PARMS += (
    "checkpoint",
)  # a file name in upstream's checkpoints folder or a path; empty is the service's default
PARMS += (
    "backend",
)  # a menu: nedo is upstream's solver, newton its solver in Newton, which has rigid bodies
TOGGLES = ("lame_shift", "dat", "reuse_contacts", "prescribe_pins", "cuda_graph")
TOGGLES += ("compute_energy", "deterministic")
OPTIONAL = ("cloth_friction", "vt_buffer_size", "ee_buffer_size", "grid_row_reserve", "graph_pair_reserve")
# what cloth and solids are made of is set before the Solver, by NeDO Cloth and NeDO Solid, as attributes. These
# are upstream's own values, for what came without: the attributes are read against them
MATERIAL = {"density": 0.2, "tet_density": 1000.0, "young_modulus": 1.0e5}
KINDS = ("nedo_pin", "nedo_attach", "nedo_stitch", "nedo_distance", "nedo_pressure")  # all the Solver reads
SESSIONS = {}  # asset node sessionId() -> its session on the service
GRABS = {}  # asset node sessionId() -> the points the NeDO Brush holds: ids, targets, stiffness
_service = []


def checkpoint_menu():
    """the Checkpoint parameter's menu: the .pt files upstream ships, newest first"""
    folder = os.path.join(client.root(), ".deps", "nedo", "checkpoints")
    names = (
        sorted((f for f in os.listdir(folder) if f.endswith(".pt")), reverse=True)
        if os.path.isdir(folder)
        else []
    )
    return [x for name in names for x in (name, name)]


def service():
    if not _service:
        _service.append(client.Client())
    return _service[0]


def points(geo):
    return np.frombuffer(geo.pointFloatAttribValuesAsString("P"), np.float32).reshape(-1, 3)


def triangles(geo, what):
    """(F, 3) point numbers, every polygon split into triangles"""
    if geo.countPrimType(hou.primType.Polygon) != geo.primCount():
        raise hou.NodeError(f"The {what} has primitives that are not polygons. Convert it to polygons first.")
    verbs = hou.sopNodeTypeCategory()
    tri = hou.Geometry()
    verbs.nodeVerb("divide").execute(tri, [geo])  # at its defaults: triangles
    if tri.vertexCount() != 3 * tri.primCount():
        raise hou.NodeError(
            f"The {what} has open curves or polygons with fewer than 3 points. Remove them first."
        )
    tri.addAttrib(hou.attribType.Point, "__pt", 0)
    tri.setPointIntAttribValuesFromString("__pt", np.arange(tri.pointCount(), dtype=np.int32).tobytes())
    promote = verbs.nodeVerb("attribpromote")
    # point to primitive as an array, in each triangle's own vertex order. vertex attributes come in the order
    # the vertices are stored, which Reverse leaves as it was
    promote.setParms({"inname": "__pt", "inclass": 2, "outclass": 1, "method": 10})
    out = hou.Geometry()
    promote.execute(out, [tri])
    return np.array(out.primIntListAttribValues("__pt"), np.int32).reshape(-1, 3)


def tetrahedra(geo):
    """(T, 4) point numbers, wound the way the solver wants them"""
    tagged = hou.Geometry(geo)
    tagged.addAttrib(hou.attribType.Point, "__pt", 0)
    tagged.setPointIntAttribValuesFromString("__pt", np.arange(geo.pointCount(), dtype=np.int32).tobytes())
    tagged.addAttrib(hou.attribType.Prim, "__tet", 0)
    tagged.setPrimIntAttribValuesFromString("__tet", np.arange(geo.primCount(), dtype=np.int32).tobytes())
    promote = hou.sopNodeTypeCategory().nodeVerb("attribpromote")
    for name, inclass in (("__pt", 2), ("__tet", 1)):  # point and primitive, both to vertex
        promote.setParms({"inname": name, "inclass": inclass, "outclass": 3})
        out = hou.Geometry()
        promote.execute(out, [tagged])
        tagged = out
    pt, tet = (np.frombuffer(tagged.vertexIntAttribValuesAsString(n), np.int32) for n in ("__pt", "__tet"))
    tets = pt[np.argsort(tet, kind="stable")].reshape(-1, 4)  # vertices are not always stored tet by tet
    a, b, c, d = points(geo)[tets.T]
    inverted = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) < 0
    tets[inverted] = tets[inverted][:, [0, 2, 1, 3]]
    return tets


def split(geo):
    """the polygons and the tetrahedra of geo as two geometries on all of its points, and which primitives are
    tetrahedra"""
    is_tet = np.zeros(geo.primCount(), bool)
    is_tet[[p.number() for p in geo.globPrims("@intrinsic:typename==Tetrahedron")]] = True
    cloth, solids = hou.Geometry(geo), hou.Geometry(geo)
    cloth.deletePrims(cloth.globPrims("@intrinsic:typename==Tetrahedron"), keep_points=True)
    solids.deletePrims(solids.globPrims("@intrinsic:typename!=Tetrahedron"), keep_points=True)
    return cloth, solids, is_tet


def scale_groups(count, tris, tets, tet_scale, tet_density):
    """a number per point: the points the network scales together. The cloth is one group. Solids of about the
    same stiffness and density share one: a stiff solid and a soft one, or a solid and the cloth, each need
    their own scale. None when there is one group, which is upstream's way"""
    piece = pieces(tets, count)  # per tetrahedron
    ones = np.ones(len(tets), np.float32)
    log = np.log10(
        np.stack([ones if a is None else np.maximum(a, 1e-30) for a in (tet_scale, tet_density)], 1)
    )
    ids, inverse = np.unique(piece, return_inverse=True)
    mean = np.stack([np.bincount(inverse, log[:, i]) / np.bincount(inverse) for i in (0, 1)], 1)
    kinds = np.unique(np.round(mean * 2), axis=0, return_inverse=True)[1].reshape(-1)  # half decades
    groups = np.zeros(count, np.int64)
    groups[tets] = (kinds[inverse] + (1 if len(tris) else 0))[:, None]
    return groups if groups.max() else None


def closed(tris):
    """every edge shared by exactly two triangles"""
    e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1).astype(np.int64)
    _, counts = np.unique(e[:, 0] * (int(tris.max()) + 1) + e[:, 1], return_counts=True)
    return bool((counts == 2).all())


def wound(tris, count):
    """closed and wound one way: every directed edge once, and its reverse once"""
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]).astype(np.int64)
    ahead, back = e[:, 0] * count + e[:, 1], e[:, 1] * count + e[:, 0]
    return len(np.unique(ahead)) == len(ahead) and bool(np.isin(back, ahead).all())


def volume(pos, tris):
    """signed volume the triangles enclose, float64, positive when they are wound outward"""
    a, b, c = pos[tris.T].astype(np.float64)
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6


def pieces(tris, count):
    """a number per triangle, the same for the triangles of a piece: those connected by shared points"""
    root = np.arange(count)
    # each triangle's first point with its others; tetrahedra do as well
    a, b = tris[:, 0].repeat(tris.shape[1] - 1), tris[:, 1:].ravel()
    while (root[a] != root[b]).any():
        ra, rb = root[a], root[b]
        np.minimum.at(root, np.maximum(ra, rb), np.minimum(ra, rb))  # the larger root goes under the smaller
        while (root[root] != root).any():
            root = root[root]  # every point straight to its root
    return root[tris[:, 0]]


def rigid_points(geo):
    """which points a NeDO Rigid marked: an int point attribute nedo_rigid above 0"""
    a = geo.findPointAttrib("nedo_rigid")
    if a is None or a.dataType() != hou.attribData.Int or a.size() != 1:
        return np.zeros(geo.pointCount(), bool)
    return np.frombuffer(geo.pointIntAttribValuesAsString("nedo_rigid"), np.int32) > 0


def rigid_bodies(marked, tris, tets, values):
    """the triangles left as cloth, and what the service takes of the rigid pieces: each point's body or -1, the
    bodies' triangles, and per body the mean of each of values, per point, over its points"""
    marked = marked.copy()
    marked[tets] = False  # a tetrahedron's points are a solid's
    on = marked[tris]
    faces = tris[on.all(1)]
    piece = np.unique(pieces(faces, len(marked)), return_inverse=True)[1].reshape(-1)
    body = np.full(len(marked), -1, np.int64)
    body[faces] = piece[:, None]
    pts, count = body >= 0, int(piece.max()) + 1 if len(piece) else 0
    fields = {"rigid": body, "rigid_faces": faces}
    for name, a in values.items():
        total = np.bincount(body[pts], a[pts], count)
        fields[name] = (total / np.maximum(np.bincount(body[pts], minlength=count), 1)).astype(np.float32)
    return tris[~on.any(1)], fields


def attrib(geo, kind, name, size):
    """an attribute's values, or None when there is no float attribute of that name and size"""
    a = geo.findPointAttrib(name) if kind == "point" else geo.findPrimAttrib(name)
    if a is None or a.dataType() != hou.attribData.Float or a.size() != size:
        return None
    raw = (
        geo.pointFloatAttribValuesAsString(name)
        if kind == "point"
        else geo.primFloatAttribValuesAsString(name)
    )
    return np.frombuffer(raw, np.float32).reshape(-1, size) if size > 1 else np.frombuffer(raw, np.float32)


def needed(geo, ids, kind):
    """the stiffness attribute on the primitives ids, an error when one of them has none above 0"""
    k = attrib(geo, "prim", "stiffness", 1)
    k = np.zeros(len(ids), np.float32) if k is None else k[ids]
    if (k <= 0).any():
        raise hou.NodeError(f"The {kind} primitives need a stiffness above 0, a float primitive attribute.")
    return k.astype(np.float32)


def stitches(geo, count):
    """nedo_stitch lines: (S, 3) point rows, ratios and stiffnesses, as upstream: point i tied to (1 - r) * j + r * k,
    and how many were left out"""
    prims = typed(geo, "nedo_stitch")
    lines = [
        p
        for p in prims
        if p.type() == hou.primType.Polygon and not p.isClosed() and p.numVertices() in (2, 3)
    ]
    ratio = geo.findPrimAttrib("stitch_ratio")
    rows, ratios = [], []
    for prim in lines:
        pts = [v.point().number() for v in prim.vertices()]
        rows.append(pts if len(pts) == 3 else pts + pts[1:])
        ratios.append(prim.attribValue(ratio) if ratio is not None and len(pts) == 3 else 0.0)
    rows = np.array(rows, np.int64).reshape(-1, 3)
    if len(rows) and rows.max() >= count:
        raise hou.NodeError("The nedo_stitch lines use point numbers the cloth does not have.")
    k = needed(geo, [p.number() for p in lines], "nedo_stitch")
    return rows, np.array(ratios, np.float32), k, len(prims) - len(lines)


def foreign(geo):
    """an error for every primitive that is not one of KINDS, counted by its type"""
    a = geo.findPrimAttrib("type")
    kinds = (
        geo.primStringAttribValues("type") if a is not None and a.dataType() == hou.attribData.String else ()
    )
    kinds = kinds or [""] * geo.primCount()
    others = {}
    for t in kinds:
        if t not in KINDS:
            others[t] = others.get(t, 0) + 1
    if others:
        what = ", ".join(f"{n} {f'of type {t}' if t else 'without a type'}" for t, n in others.items())
        raise hou.NodeError(
            f"The Constraints input has {sum(others.values())} primitives that are not NeDO constraints: {what}. "
            "Make constraints with a NeDO Constraints node."
        )


def typed(geo, kind):
    """the primitives a string type attribute marks as kind, none without one"""
    a = geo.findPrimAttrib("type")
    if a is None or a.dataType() != hou.attribData.String:
        return []
    return [geo.prim(i) for i, t in enumerate(geo.primStringAttribValues("type")) if t == kind]


def distances(geo, rest):
    """nedo_distance lines: (D, 2) point pairs, their rest lengths and stiffnesses, and how many were left out"""
    prims = typed(geo, "nedo_distance")
    lines = [
        p for p in prims if p.type() == hou.primType.Polygon and not p.isClosed() and p.numVertices() == 2
    ]
    pairs = np.array([[v.point().number() for v in p.vertices()] for p in lines], np.int64).reshape(-1, 2)
    if len(pairs) and pairs.max() >= len(rest):
        raise hou.NodeError("The nedo_distance lines use point numbers the cloth does not have.")
    ids = [p.number() for p in lines]
    length = attrib(geo, "prim", "restlength", 1)
    at_rest = np.linalg.norm(rest[pairs[:, 0]] - rest[pairs[:, 1]], axis=1)  # how far apart they are at rest
    return pairs, given(length, ids, at_rest), needed(geo, ids, "nedo_distance"), len(prims) - len(lines)


def given(values, ids, default):
    """an attribute's values on the primitives ids, default where there is none or it is 0 or less"""
    # 0 or less is not set: an attribute set on some primitives holds 0 on all the others
    values = np.zeros(len(ids), np.float32) if values is None else values[ids]
    return np.where(values > 0, values, default).astype(np.float32)


def pressures(geo, tris, rest):
    """nedo_pressure surfaces: outward triangles, their group, per group stiffness and scale, how many left out"""
    rows, group, kept, skipped = [np.empty((0, 3), np.int64)], [np.empty(0, np.int64)], [], 0
    for prim in typed(geo, "nedo_pressure"):
        pts = np.array([v.point().number() for v in prim.vertices()], np.int64)
        if len(pts) and pts.max() >= len(rest):
            raise hou.NodeError("The nedo_pressure primitives use point numbers the cloth does not have.")
        inside = np.zeros(len(rest), bool)
        inside[pts] = True
        surface = tris[inside[tris].all(1)].astype(np.int64)
        a, b, c = rest[surface.T].astype(np.float64)
        piece = pieces(surface, len(rest))
        v = np.bincount(piece, weights=np.einsum("ij,ij->i", a, np.cross(b, c)) / 6)  # each piece's volume
        if np.abs(v).sum() < 1e-9 or not wound(surface, len(rest)):
            skipped += 1
            continue
        flip = v[piece] < 0  # each closed piece turned outward by its own volume
        surface[flip] = surface[flip][:, [0, 2, 1]]
        rows.append(surface)
        group.append(np.full(len(surface), len(kept), np.int64))
        kept.append(prim.number())
    ks = needed(geo, kept, "nedo_pressure")
    scales = given(attrib(geo, "prim", "restscale", 1), kept, 1.0)  # without one, the volume at rest
    return np.concatenate(rows), np.concatenate(group), ks, scales, skipped


def one_point(geo, kind, count):
    """the primitives of a kind with exactly 1 point, their points, and how many have another count"""
    prims = typed(geo, kind)
    ones = [p for p in prims if p.numVertices() == 1]
    pts = np.array([p.vertices()[0].point().number() for p in ones], np.int64)
    if len(pts) and pts.max() >= count:
        raise hou.NodeError(f"The {kind} primitives use point numbers the cloth does not have.")
    return ones, pts, len(prims) - len(ones)


def left_out(kind, counts):
    return [f"{n} {kind} primitives {why} and were left out." for why, n in counts.items() if n]


def unattached(pts, taken):
    """the indices of pts on a point not in taken and not before them: the first attachment on a point stays"""
    seen, first = set(np.asarray(taken).tolist()), []
    for i, p in enumerate(np.asarray(pts).tolist()):
        if p not in seen:
            seen.add(p)
            first.append(i)
    return np.array(first, np.int64)


def pinned(geo, count):
    """the hard nedo_pin points; the soft ones, a stiffness above 0, attached to their points on the cloth input,
    and their stiffnesses; and a warning for those left out"""
    ones, pts, skipped = one_point(geo, "nedo_pin", count)
    k = given(attrib(geo, "prim", "stiffness", 1), [p.number() for p in ones], 0.0)
    soft = np.flatnonzero(k > 0)
    soft = soft[unattached(pts[soft], [])]
    counts = {"do not have exactly 1 point": skipped}
    counts["are on points already attached"] = int((k > 0).sum()) - len(soft)
    hard = np.unique(pts[k <= 0]).astype(np.int64)
    return hard, pts[soft].astype(np.int64), k[soft], left_out("nedo_pin", counts)


def axes(body, tri):
    """(A, 3, 3) rows: each triangle's first edge, normal and their cross, unit, zero for a triangle without area"""
    a, b, c = body[tri.T].astype(np.float64)
    e, n = b - a, np.cross(b - a, c - a)
    flat = np.linalg.norm(n, axis=1, keepdims=True) < 1e-12
    e, n = (
        np.where(flat, 0, v / np.where(flat, 1, np.linalg.norm(v, axis=1, keepdims=True))) for v in (e, n)
    )
    return np.stack([e, n, np.cross(e, n)], 1)


def surface(body, tri, weights):
    """the weighted sums of the collider's triangle points, float64"""
    return np.einsum("ai,aij->aj", weights, body[tri].astype(np.float64))


def targets(body, tri, weights, offsets):
    """the attachment targets on the collider's points body: surface points plus offsets in the triangles' frames"""
    return (surface(body, tri, weights) + np.einsum("aij,ai->aj", axes(body, tri), offsets)).astype(
        np.float32
    )


def target(path, frame):
    """the points of the SOP at path, an attach target, at a frame"""
    sop = hou.node(path) if path else None
    if not isinstance(sop, hou.SopNode):
        raise hou.NodeError(f"The nedo_attach target_path '{path}' is not a SOP.")
    try:
        geo = sop.geometryAtFrame(frame)
    except hou.OperationFailed:
        geo = None
    if geo is None:
        raise hou.NodeError(f"The attach target {path} does not cook at frame {frame}.")
    return points(geo)


def bodies(sources, frame):
    """the points of every attach target (path, point count) at a frame, one after another"""
    found = [np.empty((0, 3), np.float32)]
    for path, count in sources:
        found.append(target(path, frame))
        if len(found[-1]) != count:
            raise hou.NodeError(
                f"The point count of the attach target {path} changes at frame {frame}. "
                "It has to stay the same over time."
            )
    return np.concatenate(found)


def attached(geo, pos, taken, frame):
    """nedo_attach points and their stiffnesses, their targets as (path, point count), the targets' points at
    frame with triangles into them, weights and offsets, as targets() takes them, and a warning per case left out"""
    ones, pts, skipped = one_point(geo, "nedo_attach", len(pos))
    counts = {"do not have exactly 1 point": skipped}
    a = geo.findPrimAttrib("target_path")
    paths = [
        p.attribValue(a) if a is not None and a.dataType() == hou.attribData.String else "" for p in ones
    ]
    if "" in paths:
        raise hou.NodeError(
            "The nedo_attach primitives need a target_path, a string primitive attribute: "
            "the path of the geometry they attach to."
        )
    a = geo.findPrimAttrib("target_pts")
    weights = attrib(geo, "prim", "target_weights", 3)
    readable = (
        a is not None and a.dataType() == hou.attribData.Int and a.isArrayType() and weights is not None
    )
    rows = [p.attribValue(a) if readable else () for p in ones]
    keep = [i for i, t in enumerate(rows) if len(t) == 3]
    counts["do not have three target_pts and target_weights"] = len(ones) - len(keep)
    first = unattached(pts[keep], taken)
    counts["are on points already attached"] = len(keep) - len(first)
    keep = [keep[j] for j in first]
    ids = [ones[i].number() for i in keep]
    k = needed(geo, ids, "nedo_attach")
    # every target read once, in the order they come; the triangles' point numbers into all of them in a row
    sources, found, base = {}, [np.empty((0, 3), np.float32)], 0
    for path in dict.fromkeys(paths[i] for i in keep):
        found.append(target(path, frame))
        sources[path] = (base, len(found[-1]))
        base += len(found[-1])
    tri = np.array([rows[i] for i in keep], np.int64).reshape(-1, 3)
    for path, (start, count) in sources.items():
        on = [j for j, i in enumerate(keep) if paths[i] == path]
        if (tri[on] >= count).any() or (tri[on] < 0).any():
            raise hou.NodeError(
                f"The nedo_attach primitives' target_pts use point numbers the target {path} does not have."
            )
        tri[on] += start
    body = np.concatenate(found)
    pts = pts[keep].astype(np.int64)
    w = weights[ids].astype(np.float64) if ids else np.empty((0, 3))
    length = given(attrib(geo, "prim", "restlength", 1), ids, 0.0)
    # the offset from the surface point in the triangle's frame, restlength long: none on the surface
    gap = pos[pts].astype(np.float64) - surface(body, tri, w)
    far = np.linalg.norm(gap, axis=1)
    scale = np.where(far > 1e-9, length / np.where(far > 1e-9, far, 1), 0)
    offsets = np.einsum("aij,aj->ai", axes(body, tri), gap) * scale[:, None]
    sources = [(path, count) for path, (_, count) in sources.items()]
    return pts, k, sources, (body, tri, w, offsets), left_out("nedo_attach", counts)


def constraints(geo, tris, rest, solid):
    """distance and pressure as the service takes them, the kinds there are, and a warning per kind left out"""
    fields, warnings = {}, []
    pairs, length, k, skipped = distances(geo, rest)
    if len(pairs):
        fields.update(distance_pairs=pairs, distance_rest=length, distance_stiffness=k)
    if skipped:
        warnings.append(
            f"{skipped} nedo_distance primitives are not open lines of 2 points and were left out."
        )
    if solid:  # tetrahedra have no surface of the cloth's own for a pressure
        skipped, why = len(typed(geo, "nedo_pressure")), "are on tetrahedra, not cloth,"
    else:
        surface, group, k, scale, skipped = pressures(geo, tris, rest)
        if len(k):
            fields.update(
                pressure_triangles=surface, pressure_group=group, pressure_stiffness=k, pressure_scale=scale
            )
        why = "are not over a closed, consistently wound part of the cloth enclosing a volume"
    if skipped:
        warnings.append(f"{skipped} nedo_pressure primitives {why} and were left out.")
    return fields, warnings


def wind_at(asset, frame):
    """the wind's velocity: Built-in Wind times its speed"""
    speed = asset.parm("windspeed").evalAtFrame(frame)
    return tuple(speed * v for v in asset.parmTuple("wind").evalAtFrame(frame))


def settings_at(asset, start):
    s = {name: asset.parm(name).evalAtFrame(start) for name in PARMS}
    s.update({name: bool(asset.parm(name).evalAtFrame(start)) for name in TOGGLES})
    for name in OPTIONAL:
        on = asset.parm("use_" + name).evalAtFrame(start)
        s[name] = asset.parmTuple(name).evalAtFrame(start) if on else None
        s[name] = s[name][0] if s[name] is not None and len(s[name]) == 1 else s[name]
    s["body_motion"] = None
    # in Newton the ground is its own plane, not part of the collider, and bodies take Body Motion's place
    newton = s["backend"] == "newton"
    on_ground = newton and asset.parm("useground").evalAtFrame(start)
    s["ground"] = asset.parm("groundposy").evalAtFrame(start) if on_ground else None
    if asset.parm("body_motion").evalAtFrame(start) and not newton:
        refresh = asset.parm("refresh_interval").evalAtFrame(start)
        radius = asset.parm("pair_contact_radius").evalAtFrame(start)
        s["body_motion"] = {
            "refresh_interval": refresh if asset.parm("use_refresh_interval").evalAtFrame(start) else None,
            "self_contact": bool(asset.parm("self_contact").evalAtFrame(start)),
            "pair_contact_stiffness": asset.parm("pair_contact_stiffness").evalAtFrame(start),
            "pair_contact_radius": radius
            if asset.parm("use_pair_contact_radius").evalAtFrame(start)
            else None,
        }
    s.update(MATERIAL)
    s["wind"], s["wind_drag"] = wind_at(asset, start), asset.parm("winddrag").evalAtFrame(start)
    # Time Scale: the solver takes its time step from the frame rate
    s["fps"] = hou.fps() / asset.parm("timescale").evalAtFrame(start)
    return s


def cook(sop):
    asset = sop.parent()
    frame = int(round(hou.frame()))
    start = asset.evalParm("startframe")
    if frame <= start:
        return
    try:
        for attempt in (0, 1):
            sess = session(sop, asset, start)
            if collider_changed(sop, sess, frame - start, start):
                close(asset)
                sess = session(sop, asset, start)
            k = frame - start
            stopped = sess.get("stopped") == frame  # Esc was pressed here: wait for play or another frame
            if stopped:
                k = sess["last"]
            else:
                sess.pop("stopped", None)
            try:
                reply = advance(sop, asset, sess, k, start, hand=not stopped)
                break
            except hou.OperationInterrupted:  # Esc: the frame stops, the cook ends on the last whole one
                sess["stopped"] = frame
                if hou.isUIAvailable():
                    hou.playbar.stop()
                reply = advance(sop, asset, sess, sess["last"], start, hand=False)
                break
            except (client.SessionLost, client.ServiceGone):  # the service was restarted
                SESSIONS.pop(asset.sessionId(), None)
                if attempt:
                    raise
    except hou.OperationInterrupted:  # Esc while the service starts or a session opens
        if hou.isUIAvailable():
            hou.playbar.stop()
        sop.addWarning("Interrupted before the simulation started. Play or go to another frame to start it.")
        return
    except client.ServiceError as e:
        raise hou.NodeError(str(e)) from None
    if sess.get("stopped") == frame:
        sop.addWarning(
            f"Interrupted. This is frame {start + sess['last']}. Play or go to another frame to simulate on."
        )
    for text in sess["warnings"]:
        sop.addWarning(text)
    pos, geo = reply["positions"], sop.geometry()
    if geo.pointCount() != len(pos):
        raise hou.NodeError(
            f"The cloth has {geo.pointCount()} points here and {len(pos)} at the start frame."
        )
    geo.setPointFloatAttribValuesFromString("P", pos.astype(np.float32).tobytes())
    values = {f"energy_{k}": v for k, v in reply.get("energy", {}).items()}
    for name, value in {**values, **reply.get("metrics", {})}.items():
        geo.addAttrib(hou.attribType.Global, name, type(value)(0))
        geo.setGlobalAttribValue(name, value)


def cook_collider(sop):
    """the collider as the solver moved it, for Body Motion"""
    asset = sop.parent()
    frame = int(round(hou.frame()))
    start = asset.evalParm("startframe")
    sess = SESSIONS.get(asset.sessionId())
    if frame <= start or sess is None or "body" not in sess:
        return
    k, body = sess["body"]
    now = sess["last"] if sess.get("stopped") == frame else frame - start
    if k != now:
        msg = {"session": sess["session"], "frame": now}
        try:
            body = service().post("/sessions/advance", msg)["body"]
        except client.ServiceError as e:
            raise hou.NodeError(str(e)) from None
    own = sop.geometry().intrinsicValue("pointcount")  # the ground's points come after the collider's
    sop.geometry().setPointFloatAttribValuesFromString("P", body[:own].astype(np.float32).tobytes())


def digest(a):
    return hashlib.blake2b(a.tobytes(), digest_size=16).digest()


def collider_changed(sop, sess, k, start):
    """frame k is simulated, and the collider or an attach target there is no longer what it was simulated with"""
    if k > sess["last"] or not (sess["body_count"] or sess["sources"]):
        return False
    body = np.empty((0, 3), np.float32)
    if sess["body_count"]:
        collider = sop.inputGeometryAtFrame(start + k, 1)
        if collider is None:
            return True
        body = points(collider)
    return digest(np.concatenate([body, bodies(sess["sources"], start + k)])) != sess["sent"][k]


def session(sop, asset, start):
    """the node's session, opened again when the start-frame inputs, the exclude group or a parameter changed"""
    cloth0 = sop.inputs()[2].geometry()  # the asset's Time Shift: the cloth at the start frame
    exclude = asset.evalParm("excludegroup").strip()
    settings = settings_at(asset, start)
    pos0 = points(cloth0)
    tet_count = cloth0.countPrimType(hou.primType.Tetrahedron)
    solid = tet_count > 0  # tetrahedra are solids, polygons cloth; both may come in one geometry
    mixed = solid and tet_count != cloth0.primCount()
    extra = {n: attrib(cloth0, "point", n, 3) for n in ("rest", "v")}
    if solid:
        names = ("tet_density", "tet_stiffness_scale", "young_modulus")
        extra.update({n: attrib(cloth0, "prim", n, 1) for n in names})
    if mixed or not solid:  # per point of the cloth; 0 is not set, as a merge leaves it, and takes upstream's
        unset = {"cloth_density": settings["density"], "cloth_stiffness_scale": 1.0, "cloth_bend_scale": 1.0}
        for name, value in unset.items():
            a = attrib(cloth0, "point", name, 1)
            extra[name] = None if a is None else np.where(a > 0, a, value).astype(np.float32)
    marked = rigid_points(cloth0)
    if marked.any():
        if settings["backend"] != "newton":
            raise hou.NodeError(
                "The first input has NeDO Rigid pieces. Set the Solver's Backend to NeDO in Newton to simulate them."
            )
        unset = {"rigid_density": 1000.0, "rigid_friction": settings["friction"]}
        for name, value in unset.items():  # per point; 0 is not set, as for the cloth's
            a = attrib(cloth0, "point", name, 1)
            extra[name] = np.full(len(pos0), value, np.float32) if a is None else np.where(a > 0, a, value)
        extra["nedo_rigid"] = marked
    cons0 = sop.inputs()[3].geometry() if asset.input(1) is not None else None  # also a Time Shift
    cons_ids = None
    if cons0 is not None:
        cons_ids = (cons0.primCount(), cons0.vertexCount(), repr(cons0.topologyDataId()))
        cons_ids += tuple(
            repr(a.dataId())
            for a in cons0.primAttribs()
            if a.name()
            in (
                "type",
                "stitch_ratio",
                "stiffness",
                "restlength",
                "restscale",
                "target_pts",
                "target_weights",
            )
        )
    collider0 = sop.inputGeometryAtFrame(start, 1)
    if collider0 is not None and not collider0.pointCount():
        collider0 = None
    body0 = points(collider0) if collider0 is not None else np.empty((0, 3), np.float32)
    data = [pos0, body0] + [a for a in extra.values() if a is not None]
    sig = hashlib.blake2b(b"".join(a.tobytes() for a in data) + repr(list(extra)).encode(), digest_size=16)
    counts = (cloth0.pointCount(), cloth0.primCount(), cloth0.vertexCount())
    if collider0 is not None:
        counts += (len(body0), collider0.primCount(), repr(collider0.topologyDataId()))
    quick = (sig.hexdigest(), counts, repr(cloth0.topologyDataId()), cons_ids, exclude, start)
    quick += (tuple(sorted(settings.items())),)
    sess = SESSIONS.get(asset.sessionId())
    # the attach targets are read by path, not as an input: their points at the start frame are looked at too
    if (
        sess is not None
        and sess["quick"] == quick
        and digest(bodies(sess["sources"], start)) == sess["targets"]
    ):
        return sess
    # topology ids also change when the input just cooked again, so look at the triangles themselves
    tets = np.empty((0, 4), np.int32)
    if mixed:
        cloth_part, solid_part, is_tet = split(cloth0)
        tris, tets = triangles(cloth_part, "first input, apart from its tetrahedra,"), tetrahedra(solid_part)
    elif solid:
        tris, tets = np.empty((0, 3), np.int32), tetrahedra(cloth0)
    else:
        tris = triangles(cloth0, "cloth")
    rigid = {}
    if marked.any():
        values = {n: extra.pop(n) for n in ("rigid_density", "rigid_friction")}
        marked = extra.pop("nedo_rigid")
        tris, rigid = rigid_bodies(marked, tris, tets, values)
    if solid:
        per_tet = {n: extra.pop(n) for n in ("tet_density", "tet_stiffness_scale", "young_modulus")}
        if mixed:
            per_tet = {n: None if a is None else a[is_tet] for n, a in per_tet.items()}
        # 0 is what a merge gives the pieces that came without the attribute: those take upstream's value
        unset = {"tet_density": settings["tet_density"], "tet_stiffness_scale": 1.0}
        unset["young_modulus"] = settings["young_modulus"]
        per_tet = {n: None if a is None else np.where(a > 0, a, unset[n]) for n, a in per_tet.items()}
        if per_tet["young_modulus"] is not None:  # Young's modulus per tetrahedron, in Pa: over upstream's
            ratio = per_tet["young_modulus"] / settings["young_modulus"]
            scale = per_tet["tet_stiffness_scale"]
            per_tet["tet_stiffness_scale"] = ratio if scale is None else ratio * scale
        per_tet = {n: None if a is None else a.astype(np.float32) for n, a in per_tet.items()}
        extra.update({n: per_tet[n] for n in ("tet_density", "tet_stiffness_scale")})
        groups = scale_groups(len(pos0), tris, tets, extra["tet_stiffness_scale"], extra["tet_density"])
        if groups is not None:
            extra["groups"] = groups
    seams, ratios, skipped = np.empty((0, 3), np.int64), np.empty(0, np.float32), 0
    seam_k = np.empty(0, np.float32)
    penalties, omitted, pins = {}, [], np.empty(0, np.int64)
    soft, soft_k, glued_pts, glued_k, sources = np.empty(0, np.int64), np.empty(0, np.float32), [], [], []
    glue = (np.empty((0, 3), np.float32), np.empty((0, 3), np.int64), np.empty((0, 3)), np.empty((0, 3)))
    if cons0 is not None:
        foreign(cons0)
        seams, ratios, seam_k, skipped = stitches(cons0, len(pos0))
        rest = pos0 if extra["rest"] is None else extra["rest"]
        penalties, omitted = constraints(cons0, tris, rest, solid and not mixed)
        pins, soft, soft_k, more = pinned(cons0, len(pos0))
        glued_pts, glued_k, sources, glue, also = attached(cons0, pos0, soft, start)
        omitted += more + also
    # attachments: the soft pins follow the cloth input, then the nedo_attach ones
    att_ids = np.concatenate([soft, glued_pts]).astype(np.int64)
    att_k = np.concatenate([soft_k, glued_k]).astype(np.float32)
    warnings = []
    if skipped:
        warnings.append(
            f"{skipped} nedo_stitch primitives are not open lines of 2 or 3 points and were left out."
        )
    warnings += omitted
    held = int((rigid["rigid"][np.concatenate([pins, att_ids])] >= 0).sum()) if rigid else 0
    if held:
        warnings.append(
            f"{held} pins or attachments are on rigid pieces and were left out: they cannot be held yet."
        )
    body_faces = np.empty((0, 3), np.int32)
    if collider0 is not None:
        body_faces = triangles(collider0, "collider")
        if not closed(body_faces):
            warnings.append(
                "The collider is not closed. Telling inside from outside may go wrong near its holes."
            )
        if exclude:
            try:
                prims = collider0.globPrims(exclude)
            except hou.OperationFailed:
                prims = ()
            if not prims:
                raise hou.NodeError(f"The exclude group '{exclude}' is not on the collider, or it is empty.")
            kept = hou.Geometry(collider0)
            kept.deletePrims([kept.prim(p.number()) for p in prims], keep_points=True)
            body_faces = triangles(kept, "collider")
    key = repr(quick[:1] + quick[4:] + (sources,)).encode() + tris.tobytes() + tets.tobytes() + pins.tobytes()
    key += b"".join(a.tobytes() for a in [*penalties.values(), *glue, att_ids, att_k])
    key = hashlib.blake2b(key + seams.tobytes() + ratios.tobytes() + seam_k.tobytes() + body_faces.tobytes())
    if sess is not None and sess["key"] == key.hexdigest():
        sess["quick"], sess["targets"] = quick, digest(glue[0])
        sess["warnings"] = warnings  # what is left out adds nothing to the key, so they may be new
        return sess
    if settings["body_motion"] is not None and not len(body0):
        raise hou.NodeError("Body Motion needs a collider.")
    close(asset)
    c = service()
    with hou.InterruptableOperation(
        "NeDO", long_operation_name="Starting the NeDO service", open_interrupt_dialog=True
    ) as op:
        c.ensure_running(
            on_wait=lambda health: op.updateLongProgress(
                -1.0, "Loading the NeDO solver (minutes on the very first run)"
            )
        )
    msg = {
        "client": client.CLIENT_ID,
        "settings": settings,
        "positions": pos0,
        **({"tets": tets} if solid else {}),
        **({"triangles": tris} if len(tris) or not solid else {}),
        "pin_ids": pins,
        "pins": pos0[pins],
        "attachment_ids": att_ids,
        "attachments": np.concatenate([pos0[soft], targets(*glue)]),
        "attachment_stiffness": att_k,
        "stitches": seams,
        "stitch_ratios": ratios,
        "stitch_stiffness": seam_k,
        "body_faces": body_faces,
        "body": body0,
    }
    if extra["v"] is not None:
        msg["velocity"] = extra["v"]
    msg.update({n: a for n, a in extra.items() if a is not None and n != "v"})
    msg.update(penalties)
    msg.update(rigid)
    reply = c.post("/sessions/open", msg)
    sess = {"session": reply["session"], "quick": quick, "key": key.hexdigest(), "last": 0}
    sess.update(pins=pins, att=soft, glued=glue[1:], warnings=warnings, body_count=len(body0), solve=0.0)
    sess.update(sources=sources, targets=digest(glue[0]))
    sess["sent"] = {}  # frame -> digest of the collider and the attach targets it was simulated with
    SESSIONS[asset.sessionId()] = sess
    return sess


def advance(sop, asset, sess, k, start, hand=True):
    """frame k after the start: stored ones as they are, new ones simulated frame by frame. With a hand on it,
    the brush's, a stored frame is simulated again; not after Esc, which asks for the stored frame"""
    c = service()
    sess["solve"] = 0.0
    held = hand and asset.sessionId() in GRABS and 0 < k <= sess["last"]
    stay = held and sess.get("at") == k  # cooked again at the same frame: the simulation goes on in place
    sess["at"] = k
    if held:
        sess["last"] = (
            k - 1
        )  # a hand is on it: this frame is simulated again, from the one before or from itself
    if k <= sess["last"]:
        reply = c.post("/sessions/advance", {"session": sess["session"], "frame": k})
    else:
        reply = simulate(sop, asset, sess, k, start, stay)
    if "body" in reply:
        sess["body"] = (k, reply["body"])
    return reply


def simulate(sop, asset, sess, k, start, stay=False):
    c, first = service(), sess["last"] + 1
    stiffness = {n: asset.parm(n + "_contact_stiffness") for n in ("body", "cloth")}
    with hou.InterruptableOperation(
        "NeDO", long_operation_name="Simulating NeDO cloth", open_interrupt_dialog=True
    ) as op:
        for j in range(first, k + 1):
            progress = (j - first) / (k - first + 1), f"Simulating frame {start + j} of {start + k}"
            op.updateLongProgress(*progress)
            msg = {"session": sess["session"], "frame": j, "body": np.empty((0, 3), np.float32)}
            if sess["body_count"]:
                collider = sop.inputGeometryAtFrame(start + j, 1)
                if collider is None or collider.pointCount() != sess["body_count"]:
                    raise hou.NodeError(
                        f"The collider's point count changes at frame {start + j}. It has to stay the same over time."
                    )
                msg["body"] = points(collider)
            body = bodies(sess["sources"], start + j)
            sess["sent"][j] = digest(np.concatenate([msg["body"], body]))
            if len(sess["pins"]) or len(sess["att"]) or len(sess["glued"][0]):
                cloth = points(sop.inputGeometryAtFrame(start + j, 0))
                # the soft pins' targets from the cloth input, the nedo_attach ones on theirs
                on = targets(body, *sess["glued"])
                msg["pins"], msg["attachments"] = (
                    cloth[sess["pins"]],
                    np.concatenate([cloth[sess["att"]], on]),
                )
            if asset.sessionId() in GRABS:
                msg["grab"] = GRABS[asset.sessionId()]
            if stay:
                msg["from"] = j
            msg["wind"] = np.float32(wind_at(asset, start + j))  # may be keyframed too
            for name, parm in stiffness.items():  # the contact stiffnesses may be keyframed
                value = parm.evalAtFrame(start + j)
                if value != parm.evalAtFrame(start):
                    msg[name + "_stiffness"] = value
            reply = post_frame(c, op, msg, progress)
            sess["last"] = j
            sess["solve"] += reply["solve"]
    return reply


def post_frame(c, op, msg, progress):
    """a frame simulated on a thread, so Esc is seen while it runs and the service told to stop"""
    box = {}

    def run():
        try:
            box["reply"] = c.post("/sessions/advance", msg)
        except Exception as e:
            box["error"] = e

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        while thread.is_alive():
            thread.join(0.05)
            op.updateLongProgress(*progress)
    except hou.OperationInterrupted:
        while thread.is_alive():  # again and again: the first one may get there before the frame does
            c.cancel(msg["session"])
            thread.join(0.2)
        raise
    if "error" in box:
        raise box["error"]
    return box["reply"]


def close(asset):
    sess = SESSIONS.pop(asset.sessionId(), None)
    if sess is not None:
        try:
            service().post("/sessions/close", {"session": sess["session"]})
        except client.ServiceError:
            pass


def reset(asset):
    close(asset)
    try:
        asset.node("solve").cook(force=True)
    except hou.OperationFailed:
        pass  # the node shows its own error


def sync_version(asset, old):
    """a node saved before 1.1 had the collider on input 2 and the stitches on 3, they swap. One saved before 1.2
    has its wires from the collider output, then the second, leave the third. A dot's wire is not yet in the
    asset's output connections as a hip loads, the dot has it"""
    old = tuple(int(n) for n in (old or "1.0").split("."))
    if old < (1, 1):
        wired = {c.inputIndex(): (c.inputItem(), c.outputIndex()) for c in asset.inputConnections()}
        for i, j in ((1, 2), (2, 1)):
            asset.setInput(i, *wired.get(j, (None, 0)))
    if old < (1, 2):
        for c in asset.outputConnections():
            if c.outputIndex() == 1:
                c.outputItem().setInput(c.inputIndex(), asset, 2)
        for dot in asset.parent().networkDots():
            c = dot.inputConnections()
            if c and c[0].inputItem() == asset and c[0].outputIndex() == 1:
                dot.setInput(asset, 2)


def hide_old_type():
    """a hip from before 1.1.2 brings the old type name back as it loads; OPcustomize has the alias"""
    hou.hscript("ophide Sop Lei::nedo_houdini::1.0")
