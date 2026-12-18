"""Cook, guide and buttons of NeDO Joint: a joint per entry of its list or per point of its fourth input, each
naming its two pieces and where it is."""

import colorsys
import re

import numpy as np

import hou

from . import node
from .wire import JOINT_FIELDS, JOINT_ROW, JOINT_TYPES, JOINT_UNITS

NEEDED = ("jointtype", "piecea")  # what a joint point has to have; P is its anchor
# One color rule, for the guide and the NeDO Joint state, on every type of joint:
# - A, purple: Piece A and all that is about it: its fill and outline, the line from the anchor to its
#   center, a zero line or needle that is its arm, a range that shows where Piece A may go, as a Distance's
#   band, which shows where Anchor, on Piece A, may be from Anchor B;
# - B, orange: the same for Piece B;
# - GIZMO, cyan: the joint's own shape, of neither piece: a Hinge's axis and ring, a Slider's rail and
#   carriage, a Ball's circles, a Weld's lines, a Distance's line, the marker;
# - WARN, pink: a start outside the limits and its arrow to where it is pulled; RED: a joint that is not made;
#   white: what is under the mouse. The joints that are not current: the same colors, dimmed.
A, B, GRAY = (0.72, 0.4, 1.0), (1.0, 0.5, 0.1), (0.45, 0.45, 0.45)  # Piece A, Piece B, the other pieces
RED = (1.0, 0.1, 0.1)
GIZMO = (0.35, 0.85, 0.9)
WARN = (1.0, 0.2, 0.55)
PARTS = {"body": GIZMO, "a": A, "b": B, "warn": WARN}  # each part of a gizmo's color
PICKED = "@nedo_piece="  # a Piece field a click in the viewport fills: the piece NeDO Rigid named
WHEEL_ANGLE = 5.0  # degrees a notch of the wheel moves a Hinge's Max, or with Shift its Min and Max
WHEEL_SCALE = 0.05  # how much a notch of the wheel moves a Distance's Min or Max Length Scale
# a Hinge's arm, from its anchor toward a piece's center, shorter than this part of the piece's size counts as
# missing: the anchor at its center, as a wheel's, where the arm's direction is not stable
ARM = 0.1


def label(name, index):
    return name or f"Joint {index}"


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
    """each point's rigid piece, by the id NeDO Rigid gave it, or -1; and the ids"""
    names = node.piece_names(geo)
    body = node.piece_numbers(node.rigid_points(geo), names)
    ids = np.unique(names[body >= 0]).tolist()
    return body, ids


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
    geo, body, on = where[:3]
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


def start(kind):
    """where a Slider or a Distance starts in its limit's units: a Slider's start pose is 0, a Distance's
    Length Scale 1. A Hinge's is its reading at the start, from hinge()"""
    return 1.0 if kind == "distance" else 0.0


def arms(at, axis, a, b):
    """a Hinge's two arms: unit directions from its anchor at toward Piece A's and Piece B's centers, square
    to the unit axis, a and b each (center, size) of its piece, b None for the world. An arm shorter than ARM
    times its piece's size is missing and lies along the other; with both missing along square(axis); the
    world's along Piece A's. And whether one is missing: then the reading is 0 at the start pose"""

    def arm(piece):
        if piece is None:
            return None
        v = np.asarray(piece[0], np.float64) - at
        v -= axis * (v @ axis)
        return v / np.linalg.norm(v) if np.linalg.norm(v) > ARM * piece[1] else None

    ua, ub = arm(a), arm(b)
    missing = ua is None or ub is None
    ua = ua if ua is not None else ub if ub is not None else square(axis)
    return ua, (ub if ub is not None else ua), missing


def hinge(at, axis, a, b, lo, hi, middle):
    """a Hinge's reading at the start, its arms and whether one is missing, as arms() has them. The reading is
    Piece B's arm's angle from Piece A's, right-handed about the axis, in degrees; to the world Piece A's turn
    from where it starts, 0. It is the same modulo 360: of those the one nearest middle, of Min and Max; with
    an arm missing, or to the world, 0, the limits counting from the start pose as they are"""
    ua, ub, missing = arms(at, axis, a, b)
    if missing:
        return 0.0, (ua, ub), missing
    turn = np.degrees(np.arctan2(axis @ np.cross(ua, ub), ua @ ub))
    return float(turn + 360.0 * np.round((middle - turn) / 360.0)), (ua, ub), missing


def solver(lo, hi, target, start, world):
    """a Hinge's limits and drive target as read, in degrees, as upstream's joint angle: Piece A's turn
    relative to Piece B from the start pose, right-handed about the axis. Piece A turning by q turns Piece B's
    arm the other way from Piece A's: the reading is start - q. To the world the reading is q"""
    if world:
        return lo, hi, target
    return start - hi, start - lo, start - target


def resolve(where, entry):
    """an entry as a row: Piece A's piece and point, Piece B's or -1, its values as the row has them, a
    Hinge's as solver() turns them; or None and why. A Hinge's row has its reading at the start, its arms
    and whether one is missing too, which the gizmo draws"""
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
    target = float(entry["target" + unit]) if moves else 0.0
    at, unit_axis = np.asarray(entry["anchor"], np.float64), axis / max(np.linalg.norm(axis), 1e-12)
    begins, extra = start(kind), {}
    if kind == "hinge":  # without a limit the reading nearest the target: the drive turns the short way
        middle = (lo + hi) / 2 if limit else target
        boxes = where[3]
        begins, ends, missing = hinge(at, unit_axis, boxes[a], boxes.get(b), lo, hi, middle)
        extra = {"start": begins, "arms": ends, "missing": missing}
    note = None
    length = float(np.linalg.norm(np.subtract(entry["anchor"], entry["anchorb"])))
    if limit and lo > hi:
        limit, note = False, "the limit's Min is above its Max: it has no limit."
    elif limit and kind == "distance" and length < 1e-9:
        limit, note = False, "Anchor and Anchor B are one point: its Length Scale scales nothing, no limit."
    elif limit and not lo <= begins <= hi:  # a Hinge's reading, a Slider's start pose 0, a Distance's 1
        near = lo if begins < lo else hi
        note = f"it starts at {begins:g}, outside its limits {lo:g} to {hi:g}, and is pulled to {near:g}, "
        note += "the nearest; it may swing past it for a moment."
    if kind == "distance":  # its limits as lengths: multiples of the length it starts at
        lo, hi = lo * length, hi * length
    if kind == "hinge":
        lo, hi, target = solver(lo, hi, target, begins, b < 0)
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
        "drive": int(bool(entry["drive"]) and moves),
        "drive_target": float(target),
        "drive_stiffness": float(entry["drivestiffness"]),
        "drive_damping": float(entry["drivedamping"]),
        "collide": int(bool(entry["collide"]) and b >= 0),
        "enabled": int(bool(entry["enable"])),
        **extra,  # not in JOINT_ROW: not on the row's primitive
    }
    return row, note


def rows(sop):
    """every joint of the list and of the joint points, resolved on the first input, and the warnings"""
    geo = sop.inputGeometry(1)
    body, ids = bodies(geo)
    given, warnings = from_points(sop.inputGeometry(2))
    listed = entries(sop.parent()) + given
    where = (geo, body, prim_points(geo) if listed else (), boxes(geo, body) if listed else {})
    made, said = [], []
    for entry in listed:
        row, why = resolve(where, entry)
        if why:
            warnings.append(f"{entry['label']}: {why}" + ("" if row else " No joint."))
        made.append(row)
        said.append(why)
    joints = {"body": body, "ids": ids, "made": made, "listed": listed, "said": said}
    return geo, joints, warnings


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
    mesh, joints, warnings = rows(sop)
    made = joints["made"]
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
    sop.setCachedUserData("joints", joints)  # for the guide and the state
    for text in warnings:
        sop.addWarning(text)


def color(i):
    return colorsys.hsv_to_rgb((i * 0.618034) % 1.0, 0.55, 0.9)


def per_prim(geo, name, default):
    """a primitive attribute of this name alone: one the geometry came with, on any class, would stop it
    being made or be drawn over it"""
    for find in (geo.findVertexAttrib, geo.findPointAttrib, geo.findPrimAttrib):
        if find(name):
            find(name).destroy()
    geo.addAttrib(hou.attribType.Prim, name, default)


def colored(mesh, body, colors):
    """the rigid pieces' primitives of mesh alone, each with the Cd of its piece, colors[piece]"""
    geo = hou.Geometry(mesh)
    first = np.array([p[0] if p else -1 for p in prim_points(geo)], np.int64)
    piece = np.where(first >= 0, body[np.maximum(first, 0)], -1)
    geo.deletePrims([geo.prim(i) for i in np.flatnonzero(piece < 0).tolist()], keep_points=False)
    per_prim(geo, "Cd", (1.0, 1.0, 1.0))
    cd = np.asarray(colors, np.float32).reshape(-1, 3)[piece[piece >= 0]]
    geo.setPrimFloatAttribValuesFromString("Cd", cd.tobytes())
    return geo


def chosen(asset):
    """the entry that is the current joint, from 0, or -1"""
    for i in range(asset.evalParm("joints")):
        if asset.evalParm(f"current{i + 1}"):
            return i
    return -1


def badge(asset):
    """what the node says beside its name, as NeDO Constraints says its type: its joint's type, Multi with
    more than one, nothing with none. The joints of the Joint Points input are not counted"""
    count = asset.evalParm("joints")
    return asset.evalParm("jointtype1").capitalize() if count == 1 else "Multi" * (count > 1)


def flipped(asset):
    """each entry's Zero at Piece B, the hidden toggle F in the NeDO Joint state switches: a Hinge's range
    drawn from Piece B's arm, a Slider's as Piece B's travel. It changes the drawing alone"""
    return [bool(asset.evalParm(f"zerob{i}")) for i in range(1, asset.evalParm("joints") + 1)]


def choose(asset, index):
    """makes entry index, from 1, the current joint, the others not; 0 none"""
    for i in range(1, asset.evalParm("joints") + 1):
        parm = asset.parm(f"current{i}")
        if parm.eval() != (i == index):
            parm.set(i == index)


def boxes(mesh, body):
    """each piece's center, the middle of its bounding box, and its size, the box's longest side"""
    pos, found = node.points(mesh).astype(np.float64), {}
    for b in np.unique(body[body >= 0]).tolist():
        on = pos[body == b]
        found[b] = ((on.min(0) + on.max(0)) / 2, float(np.max(on.max(0) - on.min(0))))
    return found


def centers(mesh, body):
    """each piece's center: the middle of its bounding box"""
    return {b: c for b, (c, _) in boxes(mesh, body).items()}


def scale(mesh):
    pos = node.points(mesh)
    return 0.05 * float(np.max(pos.max(0) - pos.min(0))) if len(pos) else 0.05


def editing(asset):
    """whether the NeDO Joint state is open on asset: it draws the guide itself then, over the pieces"""
    from . import joint_state

    return any(live.node == asset for live in joint_state.LIVE.values())


def guide(sop):
    """the pieces, colored by piece, or Piece A and B of the current joint and the rest gray; and each joint
    as gizmo() draws it, a cross at its marker and lines to the centers of its pieces. The current joint
    bright, the others dim, the disabled ones fainter; a joint that is not made red, with lines to the pieces
    its fields name. Nothing while the NeDO Joint state is open on the node: the state draws the same"""
    asset, geo = sop.parent(), sop.geometry()
    found = sop.inputs()[0].cachedUserData("joints")
    geo.clear()
    mesh = sop.inputGeometry(1)
    if found is None or not mesh.pointCount() or editing(asset):
        return
    current = chosen(asset)
    geo.merge(colored(mesh, found["body"], paint(mesh, found, current)))
    markers(geo, mesh, found, current, flips=flipped(asset))


def paint(mesh, found, current):
    """each piece's color: its own; the current joint's Piece A and B and the rest gray; for a current joint
    that is not made the pieces its fields name red"""
    made, count = found["made"], len(found["ids"])
    picked = made[current] if 0 <= current < len(made) else None
    if picked is not None:
        return [A if b == picked["a"] else B if b == picked["b"] else GRAY for b in range(count)]
    if not 0 <= current < len(made):
        return [color(b) for b in range(count)]
    colors, on = [GRAY] * count, prim_points(mesh)
    for pattern in (found["listed"][current]["piecea"], found["listed"][current]["pieceb"]):
        named = elements(mesh, on, pattern) if pattern.strip() else []
        for b in np.unique(found["body"][named]).tolist() if named else []:
            if b >= 0:
                colors[b] = RED
    return colors


def turned(v, axis, angle):
    """v turned by angle about the unit axis"""
    return v * np.cos(angle) + np.cross(axis, v) * np.sin(angle) + axis * (axis @ v) * (1 - np.cos(angle))


def square(axis):
    """a unit vector square to the unit axis"""
    v = np.cross(axis, np.eye(3)[int(np.argmin(np.abs(axis)))])
    return v / np.linalg.norm(v)


def arc(at, axis, arm, radius, lo=0.0, hi=2 * np.pi):
    """points on a circle about at, square to the unit axis, from arm turned by lo to arm turned by hi"""
    count = max(2, int(np.ceil(48 * abs(hi - lo) / (2 * np.pi))) + 1)
    return [at + turned(arm, axis, a) * radius for a in np.linspace(lo, hi, count)]


def ruled(at, direction, lo, hi, size, near=None, far=None, part="a"):
    """a range along a unit direction from at, lo to hi, with a ring at each end, square to it: a limit, in
    the color of part, the piece it shows the range of; the line on from near to lo and from hi to far, where
    they are outside it, the joint's body"""
    ends = [at + direction * lo, at + direction * hi]
    lines = [(ends, part)] + [(arc(e, direction, square(direction), 0.4 * size), part) for e in ends]
    if near is not None and near < lo:
        lines.append(([at + direction * near, ends[0]], "body"))
    if far is not None and far > hi:
        lines.append(([ends[1], at + direction * far], "body"))
    return lines


def gaps(sectors):
    """the angles of a circle, 0 to 2 pi, outside the sectors, each (lo, hi) in radians: (lo, hi) each"""
    pieces = []
    for lo, hi in sectors:
        if hi - lo >= 2 * np.pi:
            return []
        lo, hi = lo % (2 * np.pi), lo % (2 * np.pi) + (hi - lo)  # from within 0 to 2 pi
        pieces += [(lo, min(hi, 2 * np.pi))] + ([(0.0, hi - 2 * np.pi)] if hi > 2 * np.pi else [])
    out, at = [], 0.0
    for lo, hi in sorted(pieces):
        if lo > at:
            out.append((at, lo))
        at = max(at, hi)
    if at < 2 * np.pi:
        out.append((at, 2 * np.pi))
    return out


def head(tip, along, side, size):
    """an arrow's head at tip, pointing along the unit direction along, its barbs toward the unit side"""
    return [tip - along * 0.3 * size + side * 0.15 * size, tip, tip - along * 0.3 * size - side * 0.15 * size]


def outside(lo, hi, at):
    """where a joint that starts at at outside lo to hi is pulled to, the nearest of them; None inside"""
    return None if lo <= at <= hi else lo if at < lo else hi


def swing(at, axis, zero, needle, lo, hi, size, part, held, limit=True):
    """a Hinge's one range, in part's color, on a ring about the axis: its zero line toward the unit
    direction zero, the arm of the piece held, in held's color, the sector from lo to hi radians from it, a
    band with its edges sticking across it, the rest of the ring the joint's body; the needle, where part's
    arm is at the start pose, needle radians from zero, in part's color, or in 'warn' when it is outside lo
    to hi, with an arrow inside the band to the edge it is pulled to. Without limit the whole ring is the
    body's"""
    radius = 1.5
    lines = [([at, at + zero * (radius + 1.2) * size], held)]
    sectors = [(lo, hi)] if limit else []
    lines += [(arc(at, axis, zero, radius * size, *ends), "body") for ends in gaps(sectors)]
    if limit:
        lines += [(arc(at, axis, zero, (radius + d) * size, lo, hi), part) for d in (-0.06, 0.06)]  # a band
        for e in (lo, hi):
            edge = turned(zero, axis, e)
            lines.append(([at + edge * r * size for r in (radius - 0.3, radius + 0.3)], part))
    near = outside(lo, hi, needle) if limit else None
    arm = turned(zero, axis, needle)
    tip, shown = at + arm * (radius + 0.8) * size, part if near is None else "warn"
    lines += [([at, tip], shown), (head(tip, arm, np.cross(axis, arm), 0.8 * size), shown)]
    if near is not None:
        path = arc(at, axis, zero, (radius - 0.3) * size, needle, near)
        out = turned(zero, axis, near)
        ahead = np.cross(axis, out) * np.sign(near - needle)
        lines += [(path, "warn"), (head(path[-1], ahead, out, size), "warn")]
    return lines


def gizmo(row, center, size, flip=False):
    """a made joint's shape: polylines, each its 'body', 'a' or 'b', what is about Piece A or Piece B, or
    'warn', as the color rule at the top has them, the limits where they are at the start frame, and the point
    its marker is at. One description of each type, which the guide draws as lines and the NeDO Joint state
    draws the same, over the pieces. Ball: a sphere. Hinge: its axis and a ring about it, and swing() of its
    reading: Piece A's arm the zero line, Piece B's the needle, with Limit the range where Piece B's arm may
    be; with flip, Piece B's arm the zero line and the range where Piece A's may be, the same turned the other
    way. To the world Piece A's arm at the start pose is the zero line and the range Piece A's; an arm missing
    lies along the other, so the zero line is where both are at the start pose. Slider: a rail along its axis
    and a carriage at the anchor; with Limit the range on the rail, a ring at each end, where Piece A may
    travel from where it starts with Piece B held, or with flip and a Piece B where Piece B may travel, the
    other way. Weld: three lines from Piece A's center to Piece B's, or down to a bar, the world, the edges of
    a prism. Distance: a line from Anchor B to Anchor; with Limit the range from Min to Max Length along it
    from Anchor B, a ring at each end, where Anchor, on Piece A, may be. A start outside a range in 'warn',
    with an arrow to the end it is pulled to"""
    kind, lines = row["joint_type"], []
    at, axis = np.asarray(row["anchor"], np.float64), np.asarray(row["axis"], np.float64)
    lo, hi = row["limit_lower"], row["limit_upper"]
    flip = flip and row["b"] >= 0  # the world has no range of its own
    if kind == "ball":
        lines += [(arc(at, d, square(d), size), "body") for d in np.eye(3)]
    elif kind == "hinge":
        lines.append(([at - axis * 3 * size, at + axis * 3 * size], "body"))
        (ua, ub), begins = row["arms"], row["start"]
        if row["b"] < 0:  # the reading is Piece A's turn: as solver(), the other way round
            zero, needle, ends, part, held = ua, 0.0, (lo, hi), "a", "a"  # where Piece A starts
        elif flip:  # Piece A's arm from Piece B's: minus the reading
            zero, needle, ends, part, held = ub, -begins, (lo - begins, hi - begins), "a", "b"
        else:
            zero, needle, ends, part, held = ua, begins, (begins - hi, begins - lo), "b", "a"
        lines += swing(at, axis, zero, *np.radians([needle, *ends]), size, part, held, bool(row["limit"]))
    elif kind == "slider":
        u = square(axis)
        w = np.cross(axis, u)
        if flip:  # Piece B's travel, Piece A held: the other way
            lo, hi = -hi, -lo
        near = outside(lo, hi, 0.0) if row["limit"] else None
        if row["limit"]:
            lines += ruled(at, axis, lo, hi, size, -4 * size, 4 * size, part="b" if flip else "a")
        else:
            lines.append(([at - axis * 4 * size, at + axis * 4 * size], "body"))
        corners = [u + w, u - w, -u - w, -u + w]
        box = "warn" if near is not None else "body"
        for s in (-0.4, 0.4):  # the carriage: a short box about the rail
            lines.append(([at + axis * s * size + c * 0.25 * size for c in corners + corners[:1]], box))
        lines += [([at + (axis * s + c * 0.25) * size for s in (-0.4, 0.4)], box) for c in corners]
        if near is not None:  # an arrow beside the rail from the carriage to the end it is pulled to
            off = at + u * 0.6 * size
            lines.append(([off, off + axis * near], "warn"))
            lines.append((head(off + axis * near, axis * np.sign(near), u, size), "warn"))
    elif kind == "weld":
        a = center[row["a"]]
        b = center[row["b"]] if row["b"] >= 0 else a - np.array([0.0, 3 * size, 0.0])
        along = b - a if np.linalg.norm(b - a) > 1e-9 else np.array([0.0, 1.0, 0.0])
        along = along / np.linalg.norm(along)
        u = square(along)
        w = np.cross(along, u)
        for k in range(3):  # a triangle about the line between them, seen along it
            turn = np.radians(90.0 + 120.0 * k)
            off = (u * np.cos(turn) + w * np.sin(turn)) * 0.25 * size
            lines.append(([a + off, b + off], "body"))
        if row["b"] < 0:  # the world: a bar under them
            lines.append(([b - u * 0.6 * size, b + u * 0.6 * size], "body"))
        at = (a + b) / 2
    elif kind == "distance":
        end = np.asarray(row["anchor2"], np.float64)
        length = float(np.linalg.norm(at - end))
        lo, hi = row["limit_lower"], row["limit_upper"]
        if row["limit"] and length > 1e-9:
            along = (at - end) / length
            lines += ruled(end, along, lo, hi, size, 0.0, length)
            near = outside(lo, hi, length)
            if near is not None:  # Anchor in warn, an arrow beside the line to the end it is pulled to
                u = square(along)
                lines.append((arc(at, along, u, 0.25 * size), "warn"))
                off = end + u * 0.6 * size
                ahead = along * np.sign(near - length)
                lines += [([off + along * length, off + along * near], "warn")]
                lines.append((head(off + along * near, ahead, u, size), "warn"))
        else:
            lines.append(([end, at], "body"))
    return lines, at


def markers(geo, mesh, found, current, dim=0.45, cross=True, only=None, drawn=None, flips=()):
    """each joint as the guide draws it, into geo: its gizmo, with flip from flips, an entry's each, lines to
    its pieces' centers and, with cross, a cross at its marker; only, one entry from 0 alone. A disabled one
    not at all. Each joint's marker point, None for one not drawn; into drawn, a list, each one's polylines"""
    body, made = found["body"], found["made"]
    size, center = scale(mesh), centers(mesh, body)
    if geo.findPrimAttrib("Cd") is None:
        geo.addAttrib(hou.attribType.Prim, "Cd", (1.0, 1.0, 1.0))

    on, at = None, [None] * len(made)
    if drawn is not None:
        drawn[:] = [[] for _ in made]

    def line(points, rgb):
        p = geo.createPolygon(is_closed=False)
        for q in points:
            pt = geo.createPoint()
            pt.setPosition(tuple(float(x) for x in q))
            p.addVertex(pt)
        p.setAttribValue("Cd", tuple(float(c) for c in rgb))
        if drawn is not None:
            drawn[i].append(np.asarray(points, np.float64))

    for i, row in enumerate(made):
        if only is not None and i != only:
            continue
        if not (row["enabled"] if row is not None else found["listed"][i]["enable"]):
            continue  # off: nothing of it, as if it were not there
        if row is None:  # not made: red where it would be, to the pieces its fields name
            if on is None:
                on = prim_points(mesh)
            entry = found["listed"][i]
            named = elements(mesh, on, entry["piecea"]) if entry["piecea"].strip() else []
            ends = [center[b] for b in np.unique(body[named]).tolist() if b >= 0]
            at[i] = np.asarray(entry["anchor"], np.float64)
            if entry["jointtype"] == "weld" and named:
                at[i] = np.mean(ends, 0) if ends else at[i]
            red = [(1.0 if i == current else 0.7) * c for c in RED]
            for d in np.eye(3) * size * 0.5:
                line((at[i] - d, at[i] + d), red)
            for end in ends:
                line((at[i], end), red)
            continue
        shade = 1.0 if i == current else dim
        bright = [shade * c for c in GIZMO]
        lines, at[i] = gizmo(row, center, size, i < len(flips) and flips[i])
        if row["joint_type"] != "weld":  # a Weld's lines run between its pieces already; under the gizmo
            line((at[i], center[row["a"]]), [shade * c for c in A])
            if row["b"] >= 0:
                line((at[i], center[row["b"]]), [shade * c for c in B])
        for points, part in lines:
            line(points, [shade * c for c in PARTS.get(part, GIZMO)])
        if cross:
            for d in np.eye(3) * size * 0.3:
                line((at[i] - d, at[i] + d), bright)
    return at


def shown(pattern):
    """a Piece field as the header shows it: a piece NeDO Rigid named by its id alone"""
    pattern = pattern.strip()
    return pattern[len(PICKED) :] if pattern.startswith(PICKED) and " " not in pattern else pattern


def title(parm):
    """the header of an entry: its type and its pieces, read through the parameter being evaluated, so it
    follows the entry when entries move"""
    n, i = parm.node(), parm.name()[len("title") :]
    kind = n.parm("jointtype" + i).evalAsString().capitalize()
    a, b = shown(n.evalParm("piecea" + i)) or "?", shown(n.evalParm("pieceb" + i)) or "World"
    name = n.evalParm("name" + i)
    return f"{kind}: {a} - {b}" + (f"  ({name})" if name else "")


def make_current(kwargs):
    """an entry's Current: on, it is the current joint and no other is"""
    asset, i = kwargs["node"], int(kwargs["parm_name"][len("current") :])
    if asset.evalParm(f"current{i}"):
        choose(asset, i)


def mesh_of(asset):
    """the first input's geometry, as the joints are made on it"""
    return asset.node("joints").inputGeometry(1)


def piece_center(mesh, pattern, which="Piece A"):
    """the center of the bounding box of the one piece a Piece field names, or None and why"""
    body, _ = bodies(mesh)
    b, _, why = piece((mesh, body, prim_points(mesh)), pattern, which)
    if why:
        return None, why
    pos = node.points(mesh)[body == b]
    return tuple(float(x) for x in (pos.min(0) + pos.max(0)) / 2), None


def centered(asset, i):
    """where C in the NeDO Joint state and the Anchor's button put entry i's anchors: Anchor in the middle of
    Piece A's bounding box, or with a Piece B halfway between the middles of the two pieces' boxes; a
    Distance's Anchor in Piece A's middle and Anchor B in Piece B's, as its ends are on them. A parameter
    tuple's name to its value each, or None and why"""
    kind, mesh = asset.evalParm(f"jointtype{i}"), mesh_of(asset)
    if kind == "weld":
        return None, "a Weld has no anchor: it holds its pieces where they are."
    a, why = piece_center(mesh, asset.evalParm(f"piecea{i}"))
    b, other = None, asset.evalParm(f"pieceb{i}")
    if not why and other.strip():
        b, why = piece_center(mesh, other, "Piece B")
    if why:
        return None, why
    if kind == "distance":
        return {f"anchor{i}": a, **({f"anchorb{i}": b} if b else {})}, None
    return {f"anchor{i}": a if b is None else tuple((np.add(a, b) / 2).tolist())}, None


def put_center(asset, i):
    """entry i's anchors where centered() puts them, as one undo step; or why not"""
    at, why = centered(asset, i)
    if why:
        return why
    with hou.undos.group("NeDO Joint: anchor to the pieces' center"):
        left = [name for name, value in at.items() if not write_tuple(asset.parmTuple(name), value)]
    return f"{', '.join(left)} has an expression: left as it is." if left else None


def center_anchor(kwargs):
    """the Anchor's button: as C in the NeDO Joint state"""
    asset, i = kwargs["node"], kwargs["parmtuple"].name()[len("anchor") :]
    why = put_center(asset, i)
    if why:
        raise hou.Error(why)


def keyed(parm):
    """whether a parameter's keyframes are keys alone, each its own value between them, as bezier(); False for
    one without keyframes, None for an expression"""
    keys = parm.keyframes()
    if not keys:
        return False
    plain = all(not k.isExpressionSet() or re.fullmatch(r"\w+\(\)", k.expression().strip()) for k in keys)
    return True if plain else None


def write(parm, value):
    """value into parm as a handle of Houdini's writes it: through a channel reference into the parameter it
    names; on a keyframed one a key at this frame with Auto Key on, else a pending change; an expression is
    left as it is. False when it is left"""
    parm = parm.getReferencedParm()
    if abs(parm.eval() - value) < 1e-12:
        return True
    kind = keyed(parm)
    if kind is None:
        return False
    if kind and hou.isUIAvailable() and not hou.ui.isAutoKey():
        parm.setPending(value)
    else:
        parm.set(value)
    return True


def write_tuple(parms, values):
    """values into a parameter tuple, each as write() does; False when one is left"""
    return all([write(p, float(v)) for p, v in zip(parms, values)])


def wheel_step(asset, kind):
    """how far a notch of the wheel moves an end of a limit: WHEEL_ANGLE degrees for a Hinge, WHEEL_SCALE for
    a Distance's Length Scale; for a Slider a 200th of the pieces' size, rounded down to 1, 2 or 5 times a
    power of ten"""
    if kind == "hinge":
        return WHEEL_ANGLE
    if kind == "distance":
        return WHEEL_SCALE
    size = 0.1 * scale(mesh_of(asset))
    ten = 10 ** np.floor(np.log10(size))
    return float(max(m for m in (1, 2, 5) if m * ten <= size * (1 + 1e-9)) * ten)


def widen(asset, i, notches, shift=False):
    """the wheel on entry i, with Limit on, the same on a Hinge, a Slider and a Distance: each notch up moves
    Max up by wheel_step(), down down, not below Min, which scales the range; with shift Min and Max move
    together, which offsets it, a Distance's Min not below 0. None without a limit, else False when a limit
    has an expression and is left"""
    kind = asset.evalParm(f"jointtype{i}")
    unit = JOINT_UNITS.get(kind)
    if unit is None or not asset.evalParm(f"uselimit{i}"):
        return None
    parms = asset.parmTuple(f"{unit}limit{i}")
    lo, hi = parms.eval()
    step = notches * wheel_step(asset, kind)
    if not shift:
        return write(parms[1], round(max(hi + step, lo), 9))
    if kind == "distance":
        step = max(step, -lo)
    return write_tuple(parms, [round(lo + step, 9), round(hi + step, 9)])


def starts_at(asset, i):
    """where entry i starts in its limit's units: a Hinge's reading, as hinge() takes it, a Slider's 0; None
    for one that is not made or has no such limit"""
    kind = asset.evalParm(f"jointtype{i}")
    if kind == "slider":
        return 0.0
    if kind != "hinge":
        return None
    sop = asset.node("joints")
    sop.cook()
    found = sop.cachedUserData("joints")
    row = found["made"][i - 1] if found and i <= len(found["made"]) else None
    return None if row is None else row["start"]


def limit_on(kwargs):
    """Limit's callback: turned on, a Hinge's or a Slider's range that does not hold where the joint starts is
    centered there, its width kept, so -45 to 45 on a Hinge that reads 180 becomes 135 to 225; one undo step
    with the toggle. Values typed afterwards are left as they are"""
    asset, i = kwargs["node"], kwargs["parm_name"][len("uselimit") :]
    if not asset.evalParm(f"uselimit{i}"):
        return
    begins = starts_at(asset, int(i))
    unit = JOINT_UNITS.get(asset.evalParm(f"jointtype{i}"))
    if begins is None or unit is None:
        return
    parms = asset.parmTuple(f"{unit}limit{i}")
    lo, hi = parms.eval()
    if lo <= begins <= hi or lo > hi:
        return
    half = (hi - lo) / 2
    write_tuple(parms, [round(begins - half, 9), round(begins + half, 9)])


def piece_menu(kwargs):
    """Piece A's and Piece B's menu: the first input's rigid pieces by their ids, then its groups"""
    try:
        mesh = mesh_of(kwargs["node"])
    except hou.Error:
        return []
    if mesh is None:
        return []
    items = []
    for i in bodies(mesh)[1]:
        items += [PICKED + i, i]
    groups = sorted({g.name() for g in (*mesh.primGroups(), *mesh.pointGroups())})
    if items and groups:
        items += ["_separator_", ""]
    for g in groups:
        items += [g, g]
    return items


def pick_piece(kwargs):
    """Piece A's and Piece B's arrow: the NeDO Joint state, where a click on a piece fills this field"""
    import toolutils

    from . import joint_state

    asset, name = kwargs["node"], kwargs["parmtuple"].name()
    viewer = toolutils.sceneViewer()
    if viewer is None:
        return
    choose(asset, int(name[len("piecea") :]))
    joint_state.PENDING[asset.sessionId()] = name
    asset.setCurrent(True, clear_all_selected=True)
    if viewer.currentState() == joint_state.STATE:
        joint_state.refresh(viewer)
    else:
        viewer.setCurrentState(joint_state.STATE)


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
