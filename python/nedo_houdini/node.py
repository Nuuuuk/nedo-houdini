"""Cook and callbacks of the NeDO Solver SOP."""

import hashlib
import threading

import numpy as np

import hou

from . import client

# the solver's parameters, named as upstream; read at the start frame and fixed for the run
PARMS = (
    "substeps",
    "density",
    "tri_ke",
    "tri_ka",
    "edge_ke",
    "tet_density",
    "young_modulus",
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
PARMS += ("rest_exclusion_radius", "stitch_stiffness", "attachment_stiffness", "iterations", "edge_eps")
PARMS += ("initialization",)  # a menu, its token goes to the solver
TOGGLES = ("lame_shift", "dat", "reuse_contacts", "prescribe_pins", "cuda_graph")
TOGGLES += ("compute_energy", "deterministic")
OPTIONAL = ("cloth_friction", "vt_buffer_size", "ee_buffer_size", "grid_row_reserve", "graph_pair_reserve")
SESSIONS = {}  # asset node sessionId() -> its session on the service
_service = []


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


def closed(tris):
    """every edge shared by exactly two triangles"""
    e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1).astype(np.int64)
    _, counts = np.unique(e[:, 0] * (int(tris.max()) + 1) + e[:, 1], return_counts=True)
    return bool((counts == 2).all())


def group_ids(geo, group, what):
    if not group:
        return np.empty(0, np.int64)
    try:
        pts = geo.globPoints(group)
    except hou.OperationFailed:
        pts = ()
    if not pts:
        raise hou.NodeError(f"The {what} group '{group}' is not on the cloth, or it is empty.")
    return np.unique([p.number() for p in pts]).astype(np.int64)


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


def stitches(geo, count):
    """(S, 3) point rows and ratios, as upstream: point i tied to (1 - r) * j + r * k"""
    rows, ratios, skipped = [], [], 0
    kind = geo.findPrimAttrib("type")  # Vellum Constraints writes every kind of constraint it makes in there
    vellum = kind is not None and kind.dataType() == hou.attribData.String
    ratio = geo.findPrimAttrib("stitch_ratio")
    for prim in geo.prims():
        # ptprim: a stitch to the closest polygon, 5-point lines upstream has no form for, so they get counted
        if vellum and prim.attribValue("type") not in ("stitch", "ptprim"):
            continue
        pts = [v.point().number() for v in prim.vertices()]
        if prim.type() != hou.primType.Polygon or prim.isClosed() or len(pts) not in (2, 3):
            skipped += 1
            continue
        rows.append(pts if len(pts) == 3 else pts + pts[1:])
        ratios.append(prim.attribValue(ratio) if ratio is not None and len(pts) == 3 else 0.0)
    rows = np.array(rows, np.int64).reshape(-1, 3)
    if len(rows) and rows.max() >= count:
        raise hou.NodeError("The stitches use point numbers the cloth does not have.")
    return rows, np.array(ratios, np.float32), skipped


def settings_at(asset, start):
    s = {name: asset.parm(name).evalAtFrame(start) for name in PARMS}
    s.update({name: bool(asset.parm(name).evalAtFrame(start)) for name in TOGGLES})
    for name in OPTIONAL:
        on = asset.parm("use_" + name).evalAtFrame(start)
        s[name] = asset.parmTuple(name).evalAtFrame(start) if on else None
        s[name] = s[name][0] if s[name] is not None and len(s[name]) == 1 else s[name]
    s["body_motion"] = None
    if asset.parm("body_motion").evalAtFrame(start):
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
    s["fps"] = hou.fps()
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
            if sess.get("stopped") == frame:  # Esc was pressed here: wait for play or another frame
                k = sess["last"]
            else:
                sess.pop("stopped", None)
            try:
                reply = advance(sop, asset, sess, k, start)
                break
            except hou.OperationInterrupted:  # Esc: the frame stops, the cook ends on the last whole one
                sess["stopped"] = frame
                if hou.isUIAvailable():
                    hou.playbar.stop()
                reply = advance(sop, asset, sess, sess["last"], start)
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
    sop.geometry().setPointFloatAttribValuesFromString("P", body.astype(np.float32).tobytes())


def digest(a):
    return hashlib.blake2b(a.tobytes(), digest_size=16).digest()


def collider_changed(sop, sess, k, start):
    """frame k is simulated, and the collider there is no longer the one it was simulated with"""
    if k > sess["last"] or not sess["body_count"]:
        return False
    collider = sop.inputGeometryAtFrame(start + k, 1)
    return collider is None or digest(points(collider)) != sess["sent"][k]


def session(sop, asset, start):
    """the node's session, opened again when the start-frame inputs, a group or a parameter changed"""
    cloth0 = sop.inputs()[2].geometry()  # the asset's Time Shift: the cloth at the start frame
    groups = tuple(asset.evalParm(n).strip() for n in ("pingroup", "attachgroup", "excludegroup"))
    settings = settings_at(asset, start)
    pos0 = points(cloth0)
    solid = cloth0.primCount() and cloth0.countPrimType(hou.primType.Tetrahedron) == cloth0.primCount()
    extra = {n: attrib(cloth0, "point", n, 3) for n in ("rest", "v")}
    if solid:
        extra.update({n: attrib(cloth0, "prim", n, 1) for n in ("tet_density", "tet_stiffness_scale")})
    stitch0 = sop.inputs()[3].geometry() if asset.input(1) is not None else None  # also a Time Shift
    stitch_ids = None
    if stitch0 is not None:
        stitch_ids = (stitch0.primCount(), stitch0.vertexCount(), repr(stitch0.topologyDataId()))
        stitch_ids += tuple(
            repr(a.dataId()) for a in stitch0.primAttribs() if a.name() in ("type", "stitch_ratio")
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
    quick = (sig.hexdigest(), counts, repr(cloth0.topologyDataId()), stitch_ids, groups, start)
    quick += (tuple(sorted(settings.items())),)
    sess = SESSIONS.get(asset.sessionId())
    if sess is not None and sess["quick"] == quick:
        return sess
    # topology ids also change when the input just cooked again, so look at the triangles themselves
    tris = tetrahedra(cloth0) if solid else triangles(cloth0, "cloth")
    pins, att = group_ids(cloth0, groups[0], "pin"), group_ids(cloth0, groups[1], "attach")
    seams, ratios, skipped = np.empty((0, 3), np.int64), np.empty(0, np.float32), 0
    if stitch0 is not None:
        seams, ratios, skipped = stitches(stitch0, len(pos0))
    warnings = []
    if skipped:
        warnings.append(f"{skipped} stitch primitives are not open lines of 2 or 3 points and were left out.")
    body_faces = np.empty((0, 3), np.int32)
    if collider0 is not None:
        body_faces = triangles(collider0, "collider")
        if not closed(body_faces):
            warnings.append(
                "The collider is not closed. Telling inside from outside may go wrong near its holes."
            )
        if groups[2]:
            try:
                prims = collider0.globPrims(groups[2])
            except hou.OperationFailed:
                prims = ()
            if not prims:
                raise hou.NodeError(
                    f"The exclude group '{groups[2]}' is not on the collider, or it is empty."
                )
            kept = hou.Geometry(collider0)
            kept.deletePrims([kept.prim(p.number()) for p in prims], keep_points=True)
            body_faces = triangles(kept, "collider")
    key = repr(quick[:1] + quick[4:]).encode() + tris.tobytes() + pins.tobytes() + att.tobytes()
    key = hashlib.blake2b(key + seams.tobytes() + ratios.tobytes() + body_faces.tobytes())
    if sess is not None and sess["key"] == key.hexdigest():
        sess["quick"] = quick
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
        "tets" if solid else "triangles": tris,
        "pin_ids": pins,
        "pins": pos0[pins],
        "attachment_ids": att,
        "attachments": pos0[att],
        "stitches": seams,
        "stitch_ratios": ratios,
        "body_faces": body_faces,
        "body": body0,
    }
    if extra["v"] is not None:
        msg["velocity"] = extra["v"]
    msg.update({n: a for n, a in extra.items() if a is not None and n != "v"})
    reply = c.post("/sessions/open", msg)
    sess = {"session": reply["session"], "quick": quick, "key": key.hexdigest(), "last": 0}
    sess.update(pins=pins, att=att, warnings=warnings, body_count=len(body0), solve=0.0)
    sess["sent"] = {}  # frame -> digest of the collider it was simulated with
    SESSIONS[asset.sessionId()] = sess
    return sess


def advance(sop, asset, sess, k, start):
    """frame k after the start: stored ones as they are, new ones simulated frame by frame"""
    c = service()
    sess["solve"] = 0.0
    if k <= sess["last"]:
        reply = c.post("/sessions/advance", {"session": sess["session"], "frame": k})
    else:
        reply = simulate(sop, asset, sess, k, start)
    if "body" in reply:
        sess["body"] = (k, reply["body"])
    return reply


def simulate(sop, asset, sess, k, start):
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
                sess["sent"][j] = digest(msg["body"])
            if len(sess["pins"]) or len(sess["att"]):
                cloth = points(sop.inputGeometryAtFrame(start + j, 0))
                msg["pins"], msg["attachments"] = cloth[sess["pins"]], cloth[sess["att"]]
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
    """a node saved before 1.1 had the collider on input 2 and the stitches on 3, they swap"""
    if tuple(int(n) for n in (old or "1.0").split(".")) < (1, 1):
        wired = {c.inputIndex(): (c.inputItem(), c.outputIndex()) for c in asset.inputConnections()}
        for i, j in ((1, 2), (2, 1)):
            asset.setInput(i, *wired.get(j, (None, 0)))


def hide_old_type():
    """a hip from before 1.1.2 brings the old type name back as it loads; OPcustomize has the alias"""
    hou.hscript("ophide Sop Lei::nedo_houdini::1.0")
