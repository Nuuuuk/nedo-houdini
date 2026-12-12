"""Cook, guide and buttons of NeDO Joint: a joint per entry of its list or per point of its fourth input, each
naming its two pieces and where it is."""

import colorsys

import numpy as np

import hou

from . import node
from .wire import JOINT_FIELDS, JOINT_ROW, JOINT_TYPES, JOINT_UNITS

NEEDED = ("jointtype", "piecea")  # what a joint point has to have; P is its anchor
A, B, GRAY = (0.2, 0.5, 1.0), (1.0, 0.5, 0.1), (0.45, 0.45, 0.45)  # the guide's Piece A, Piece B, the rest


def label(name, index):
    return f"Joint {index}" + (f" ({name})" if name else "")


def entries(asset):
    """the list's joints as dicts of the fields, each with its label"""
    found = []
    for i in range(1, asset.evalParm("joints") + 1):
        e = {}
        for name, (default, _) in JOINT_FIELDS.items():
            value = asset.evalParmTuple(f"{name}{i}")
            e[name] = value if isinstance(default, tuple) else value[0]
        e["label"] = label(e["name"], i)
        found.append(e)
    return found


def wanted(default):
    if isinstance(default, str):
        return "a string"
    return f"{len(default)} numbers" if isinstance(default, tuple) else "a number"


def described(a):
    kind = {hou.attribData.Int: "integer", hou.attribData.Float: "float", hou.attribData.String: "string"}
    kind = kind.get(a.dataType(), a.dataType().name().lower())
    return f"{a.size()} {kind}" + ("s" if a.size() > 1 else "")


def from_points(geo):
    """the joint points' joints as entries, P their anchor, and a warning for each attribute that is not as
    its field has it: the joints take its default; without jointtype and piecea there are none. A point
    attribute named as no field is not read"""
    if geo is None or not geo.pointCount():
        return [], []
    count, values, warnings, absent = geo.pointCount(), {}, [], []
    numbers = (hou.attribData.Int, hou.attribData.Float)
    for name, (default, _) in JOINT_FIELDS.items():
        a = geo.findPointAttrib(name) if name != "anchor" else None
        size = len(default) if isinstance(default, tuple) else 1
        text = isinstance(default, str)
        kinds = (hou.attribData.String,) if text else numbers
        if a is not None and (a.size() != size or a.dataType() not in kinds):
            said = f"The joint points' '{name}' attribute is {described(a)}, it has to be {wanted(default)}: "
            warnings.append(said + ("they made no joints." if name in NEEDED else "they take its default."))
            a = None
        if a is None:
            absent += [name] if name in NEEDED and geo.findPointAttrib(name) is None else []
            values[name] = [default] * count
        elif text:
            values[name] = list(geo.pointStringAttribValues(name))
        else:
            floats = a.dataType() == hou.attribData.Float
            raw = geo.pointFloatAttribValues(name) if floats else geo.pointIntAttribValues(name)
            raw = np.array(raw).reshape(-1, size)
            values[name] = [tuple(r) if size > 1 else r[0] for r in raw.tolist()]
    if absent:
        what = " and ".join(f"'{n}'" for n in absent)
        warnings.append(f"The joint points have no {what} point attribute: they made no joints.")
    if any(w.endswith("they made no joints.") for w in warnings):
        return [], warnings
    values["anchor"] = [tuple(p) for p in node.points(geo).tolist()]
    found, ends = [], geo.findPointAttrib("anchorb") is not None
    for pt in range(count):
        e = {name: values[name][pt] for name in JOINT_FIELDS}
        e["label"] = f"Joint point {pt}" + (f" ({e['name']})" if e["name"] else "")
        if e["jointtype"] == "distance" and not ends:
            said = "a Distance needs an anchorb point attribute, its other end. No joint."
            warnings.append(f"{e['label']}: {said}")
        else:
            found.append(e)
    return found, warnings


def bodies(geo):
    """each point's rigid piece, numbered as the Solver numbers them, or -1"""
    marked = node.rigid_points(geo)
    if not marked.any():
        return np.full(geo.pointCount(), -1, np.int64)
    tets = np.empty((0, 4), np.int32)
    if geo.countPrimType(hou.primType.Tetrahedron):
        cloth, solids, _ = node.split(geo)
        tris, tets = node.triangles(cloth, "first input, apart from its tetrahedra,"), node.tetrahedra(solids)
    else:
        tris = node.triangles(geo, "first input")
    return node.rigid_bodies(marked, tris, tets, {}, node.piece_names(geo))[1]["rigid"]


def prim_points(geo):
    """each primitive's point numbers, read at once"""
    tagged = hou.Geometry(geo)
    tagged.addAttrib(hou.attribType.Point, "__pt", 0)
    tagged.setPointIntAttribValuesFromString("__pt", np.arange(geo.pointCount(), dtype=np.int32).tobytes())
    promote, out = hou.sopNodeTypeCategory().nodeVerb("attribpromote"), hou.Geometry()
    promote.setParms({"inname": "__pt", "inclass": 2, "outclass": 1, "method": 10})  # to a primitive array
    promote.execute(out, [tagged])
    return out.primIntListAttribValues("__pt")


def elements(geo, on, pattern):
    """the points of the primitives, or of the points, a group field names; on is each primitive's points"""
    try:
        prims = geo.globPrims(pattern)
    except hou.OperationFailed:
        prims = ()
    if prims:
        return sorted({q for p in prims for q in on[p.number()]})
    try:
        return sorted(p.number() for p in geo.globPoints(pattern))
    except hou.OperationFailed:
        return []


def piece(where, pattern, which):
    """the one rigid piece a field names and a point of it, or a warning"""
    geo, body, on = where
    pattern = pattern.strip()
    if not pattern:
        return None, None, f"{which} is empty."
    pts = elements(geo, on, pattern)
    if not pts:
        return None, None, f"{which} '{pattern}' is not on the first input, or it is empty."
    found = np.unique(body[pts])
    if (found < 0).any():
        return None, None, f"{which} '{pattern}' has points on no rigid piece."
    if len(found) > 1:
        return None, None, f"{which} '{pattern}' is on {len(found)} rigid pieces. Name one."
    return int(found[0]), pts[0], None


def resolve(where, entry):
    """an entry as a row: Piece A's piece and point, Piece B's or -1, its values as the row has them; or None
    and why"""
    kind = entry["jointtype"]
    if kind not in JOINT_TYPES:
        return None, f"its jointtype '{kind}' is not one of {', '.join(JOINT_TYPES)}."
    a, pa, why = piece(where, entry["piecea"], "Piece A")
    if why:
        return None, why
    b, pb = -1, -1
    if entry["pieceb"].strip():
        b, pb, why = piece(where, entry["pieceb"], "Piece B")
        if why:
            return None, why
    if a == b:
        return None, "Piece A and Piece B are one rigid piece."
    axis = np.asarray(entry["axis"], np.float64)
    moves = kind in ("hinge", "slider")
    if moves and np.linalg.norm(axis) < 1e-9:
        return None, "its Axis is zero."
    unit = JOINT_UNITS.get(kind)
    lo, hi = entry[unit + "limit"] if unit else (0.0, 0.0)
    limit = bool(entry["uselimit"]) and unit is not None
    note, start = None, float(entry["start" + unit]) if moves else 0.0
    if limit and lo > hi:
        limit, note = False, "the limit's Min is above its Max: it has no limit."
    elif limit:  # where it starts: its start value, a Distance where its anchors are
        at = start if moves else float(np.linalg.norm(np.subtract(entry["anchor"], entry["anchorb"])))
        what = f"Start {unit.capitalize()} {at:g}" if moves else f"length at the start, {at:.3g},"
        if not lo <= at <= hi:
            note = f"its {what} is outside its limits {lo:g} to {hi:g}: it starts by snapping to them."
    row = {
        "a": a,
        "b": b,
        "points": [pa] if pb < 0 else [pa, pb],
        "joint_type": kind,
        "name": entry["name"],
        "anchor": tuple(entry["anchor"]),
        "anchor2": tuple(entry["anchorb"]),
        "axis": tuple(axis / np.linalg.norm(axis)) if moves else tuple(entry["axis"]),
        "limit": int(limit),
        "limit_lower": float(lo),
        "limit_upper": float(hi),
        "start": start,
        "drive": int(bool(entry["drive"]) and moves),
        "drive_target": float(entry["target" + unit]) if moves else 0.0,
        "drive_stiffness": float(entry["drivestiffness"]),
        "drive_damping": float(entry["drivedamping"]),
        "collide": int(bool(entry["collide"]) and b >= 0),
        "enabled": int(bool(entry["enable"])),
    }
    return row, note


def rows(sop):
    """every joint of the list and of the joint points, resolved on the first input, and the warnings"""
    geo = sop.inputGeometry(1)
    body = bodies(geo)
    given, warnings = from_points(sop.inputGeometry(2))
    listed = entries(sop.parent()) + given
    where = (geo, body, prim_points(geo) if listed else ())
    made = []
    for entry in listed:
        row, why = resolve(where, entry)
        if why:
            warnings.append(f"{entry['label']}: {why}" + ("" if row else " No joint."))
        made.append(row)
    return geo, body, made, warnings


def append(geo, name, values):
    """a primitive attribute's values on the primitives at the end, set at once with those before"""
    a, n = geo.findPrimAttrib(name), len(values)
    if a.dataType() == hou.attribData.String:
        old = geo.primStringAttribValues(name)[: geo.primCount() - n]
        geo.setPrimStringAttribValues(name, old + tuple(values))
        return
    ints = a.dataType() == hou.attribData.Int
    read = geo.primIntAttribValuesAsString if ints else geo.primFloatAttribValuesAsString
    old = np.frombuffer(read(name), np.int32 if ints else np.float32).reshape(-1, a.size())
    new = np.concatenate([old[: len(old) - n], np.reshape(values, (n, a.size()))])
    write = geo.setPrimIntAttribValuesFromString if ints else geo.setPrimFloatAttribValuesFromString
    write(name, new.astype(np.int32 if ints else np.float32).tobytes())


def cook(sop):
    geo = sop.geometry()  # the constraints that came in, or the first input's points
    mesh, body, made, warnings = rows(sop)
    if geo.pointCount() != mesh.pointCount():
        raise hou.NodeError(
            f"The Constraints input has {geo.pointCount()} points and the first input {mesh.pointCount()}. "
            "It has to have the first input's points."
        )
    found = [row for row in made if row is not None]
    for name, default in {"type": "", **JOINT_ROW}.items():
        if geo.findPrimAttrib(name) is None:
            geo.addAttrib(hou.attribType.Prim, name, default)
    if found:
        pts = geo.points()
        for row in found:  # createPolygons makes 3 points or more only
            p = geo.createPolygon(is_closed=False)
            for q in row["points"]:
                p.addVertex(pts[q])
        append(geo, "type", ["nedo_joint"] * len(found))
        for name in JOINT_ROW:
            append(geo, name, [row[name] for row in found])
    sop.setCachedUserData("joints", (body, made))  # for the guide
    for text in warnings:
        sop.addWarning(text)


def color(i):
    return colorsys.hsv_to_rgb((i * 0.618034) % 1.0, 0.55, 0.9)


def guide(sop):
    """the pieces, colored by piece, or Piece A and B of the current joint and the rest gray; and each joint
    at its anchor: a cross, its axis, a Hinge's limits as an arc and a Slider's as a segment, a Distance's
    line between its anchors, and lines to the centers of its pieces. The current joint bright, the others
    dim, the disabled ones fainter"""
    asset, geo = sop.parent(), sop.geometry()
    found = sop.inputs()[0].cachedUserData("joints")
    geo.clear()
    mesh = sop.inputGeometry(1)
    if found is None or not mesh.pointCount():
        return
    body, made = found
    current = asset.evalParm("current") - 1
    picked = made[current] if 0 <= current < len(made) else None
    pos = node.points(mesh).astype(np.float64)
    size = 0.05 * float(np.max(pos.max(0) - pos.min(0)))
    center = {b: pos[body == b].mean(0) for b in np.unique(body[body >= 0]).tolist()}
    geo.merge(mesh)
    geo.addAttrib(hou.attribType.Prim, "Cd", (1.0, 1.0, 1.0))
    keep, colors = [], []
    for p in geo.prims():
        pts = [v.point().number() for v in p.vertices()]
        b = int(body[pts[0]]) if pts else -1
        if b < 0:
            continue
        keep.append(p.number())
        if picked is None:
            colors.append(color(b))
        else:
            colors.append(A if b == picked["a"] else B if b == picked["b"] else GRAY)
    gone = sorted(set(range(geo.primCount())) - set(keep))
    geo.deletePrims([geo.prim(i) for i in gone], keep_points=False)
    geo.setPrimFloatAttribValuesFromString("Cd", np.array(colors, np.float32).tobytes())

    def line(points, rgb):
        p = geo.createPolygon(is_closed=False)
        for q in points:
            pt = geo.createPoint()
            pt.setPosition(tuple(q))
            p.addVertex(pt)
        p.setAttribValue("Cd", tuple(rgb))

    for i, row in enumerate(made):
        if row is None:
            continue
        shade = 1.0 if i == current else 0.45
        shade *= 1.0 if row["enabled"] else 0.4
        bright = [shade * c for c in (1.0, 1.0, 0.3)]
        kind = row["joint_type"]
        at = np.asarray(center[row["a"]] if kind == "weld" else row["anchor"], np.float64)
        for d in np.eye(3) * size * 0.5:  # a cross
            line((at - d, at + d), bright)
        line((at, center[row["a"]]), [shade * c for c in A])
        if row["b"] >= 0:
            line((at, center[row["b"]]), [shade * c for c in B])
        axis = np.asarray(row["axis"], np.float64)
        if kind in ("hinge", "slider"):
            line((at - axis * size * 2, at + axis * size * 2), bright)
        if kind == "hinge" and row["limit"]:  # from the zero, the start pose turned back by the start value
            arm = center[row["a"]] - at
            arm -= axis * (arm @ axis)
            arm = arm / np.linalg.norm(arm) * size * 1.5 if np.linalg.norm(arm) > 1e-9 else np.zeros(3)
            lo, hi = np.radians([row["limit_lower"], row["limit_upper"]]) - np.radians(row["start"])
            angles = np.linspace(lo, hi, 25)
            line([at + turned(arm, axis, a) for a in angles], bright)
            for a in (lo, hi):
                line((at, at + turned(arm, axis, a)), bright)
        if kind == "slider" and row["limit"]:
            lo, hi = row["limit_lower"] - row["start"], row["limit_upper"] - row["start"]
            line((at + axis * lo, at + axis * hi), bright)
        if kind == "distance":
            line((at, row["anchor2"]), bright)


def turned(v, axis, angle):
    """v turned by angle about the unit axis"""
    return v * np.cos(angle) + np.cross(axis, v) * np.sin(angle) + axis * (axis @ v) * (1 - np.cos(angle))


def title(parm):
    """the header of an entry: its type and its pieces, read through the parameter being evaluated, so it
    follows the entry when entries move"""
    n, i = parm.node(), parm.name()[len("title") :]
    kind = n.parm("jointtype" + i).evalAsString().capitalize()
    a, b = n.evalParm("piecea" + i).strip() or "?", n.evalParm("pieceb" + i).strip() or "World"
    name = n.evalParm("name" + i)
    return f"{kind}: {a} - {b}" + (f"  ({name})" if name else "")


def select(kwargs):
    """an entry's Select button: it becomes the current joint, bright in the guide"""
    kwargs["node"].parm("current").set(int(kwargs["parm_name"][len("select") :]))


def pick_piece(kwargs):
    """Piece A's and Piece B's arrow: Houdini's own selection of primitives on the first input"""
    import soputils

    kwargs["geometrytype"] = hou.geometryType.Primitives
    kwargs["inputindex"] = 0
    soputils.selectGroupParm(kwargs)


def pick_anchor(kwargs):
    """the Anchor's button: a click in the viewport, with its snapping"""
    import toolutils

    viewer = toolutils.sceneViewer()
    if viewer is None:
        return
    try:
        found = viewer.selectPositions("Click where the joint is. Esc keeps the anchor as it is.")
    except hou.OperationInterrupted:
        return
    if found:
        kwargs["parmtuple"].set(tuple(found[0]))


def fill(asset):
    """the joint points' joints as entries of the list, after those there are; the input is disconnected,
    so they are not made twice"""
    source = asset.node("joint_points")
    given, warnings = from_points(source.geometry() if source else None)
    if warnings:
        raise hou.Error(warnings[0])
    if not given:
        return 0
    count = asset.evalParm("joints")
    values = {}
    for k, e in enumerate(given, count + 1):
        for name in JOINT_FIELDS:
            v = e[name]
            if isinstance(v, tuple):
                for c, x in zip("xyz" if len(v) == 3 else "xy", v):
                    values[f"{name}{k}{c}"] = x
            else:
                values[f"{name}{k}"] = v
    with hou.undos.group("NeDO Joint: Fill from Input"):
        asset.parm("joints").set(count + len(given))
        asset.setParms(values)
        asset.setInput(3, None)
    return len(given)
