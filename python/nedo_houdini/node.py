"""Cook and callbacks of the NeDO Solver SOP."""

import hashlib

import numpy as np

import hou

from . import client

PARMS = ("density", "stretch", "bend", "friction", "thickness", "substeps", "iterations")
PARMS += ("soliddensity", "youngs", "poisson")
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
    promote.setParms({"inname": "__pt", "inclass": 2, "outclass": 3})  # point to vertex
    out = hou.Geometry()
    promote.execute(out, [tri])
    return np.frombuffer(out.vertexIntAttribValuesAsString("__pt"), np.int32).reshape(-1, 3)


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


def pin_ids(geo, group):
    if not group:
        return np.empty(0, np.int64)
    try:
        pts = geo.globPoints(group)
    except hou.OperationFailed:
        pts = ()
    if not pts:
        raise hou.NodeError(f"The pin group '{group}' is not on the cloth, or it is empty.")
    return np.unique([p.number() for p in pts]).astype(np.int64)


def cook(sop):
    asset = sop.parent()
    frame = int(round(hou.frame()))
    start = asset.evalParm("startframe")
    if frame <= start:
        return
    try:
        for attempt in (0, 1):
            sess = session(sop, asset, start)
            try:
                pos = advance(sop, sess, frame - start, start)
                break
            except (client.SessionLost, client.ServiceGone):  # the service was restarted
                SESSIONS.pop(asset.sessionId(), None)
                if attempt:
                    raise
    except client.Diverged as e:
        raise hou.NodeError(
            f"The solve blew up at frame {start + e.frame}. Check that the cloth does not intersect the collider "
            "at the start frame, then press Reset."
        ) from None
    except client.ServiceError as e:
        raise hou.NodeError(str(e)) from None
    geo = sop.geometry()
    if geo.pointCount() != len(pos):
        raise hou.NodeError(
            f"The cloth has {geo.pointCount()} points here and {len(pos)} at the start frame."
        )
    geo.setPointFloatAttribValuesFromString("P", pos.astype(np.float32).tobytes())


def session(sop, asset, start):
    """the node's session, opened again when the start-frame cloth, the pin group or a parameter changed"""
    cloth0 = sop.inputs()[2].geometry()  # the asset's Time Shift: the cloth at the start frame
    group = asset.evalParm("pingroup").strip()
    settings = {name: asset.evalParm(name) for name in PARMS}
    settings["fps"] = hou.fps()
    pos0 = points(cloth0)
    sig = hashlib.blake2b(pos0.tobytes(), digest_size=16).hexdigest()
    counts = (cloth0.pointCount(), cloth0.primCount(), cloth0.vertexCount())
    quick = (sig, counts, repr(cloth0.topologyDataId()), group, start, tuple(sorted(settings.items())))
    sess = SESSIONS.get(asset.sessionId())
    if sess is not None and sess["quick"] == quick:
        return sess
    # topology ids also change when the input just cooked again, so look at the triangles themselves
    solid = cloth0.primCount() and cloth0.countPrimType(hou.primType.Tetrahedron) == cloth0.primCount()
    tris, pins = tetrahedra(cloth0) if solid else triangles(cloth0, "cloth"), pin_ids(cloth0, group)
    key = hashlib.blake2b(repr(quick[:1] + quick[3:]).encode() + tris.tobytes() + pins.tobytes()).hexdigest()
    if sess is not None and sess["key"] == key:
        sess["quick"] = quick
        return sess
    body_faces, body0 = np.empty((0, 3), np.int32), np.empty((0, 3), np.float32)
    collider0 = sop.inputGeometryAtFrame(start, 1)
    if collider0 is not None and collider0.pointCount():
        body_faces, body0 = triangles(collider0, "collider"), points(collider0)
        if not closed(body_faces):
            raise hou.NodeError(
                "The collider is not closed: every edge has to be shared by exactly two triangles. Close its holes, "
                "or give it some thickness (PolyExtrude) if it is a sheet."
            )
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
    reply = c.post(
        "/sessions/open",
        {
            "client": client.CLIENT_ID,
            "settings": settings,
            "positions": pos0,
            "tets" if solid else "triangles": tris,
            "pin_ids": pins,
            "pins": pos0[pins],
            "body_faces": body_faces,
            "body": body0,
        },
    )
    sess = {"session": reply["session"], "quick": quick, "key": key, "last": 0, "failed": None, "pins": pins}
    sess["body_count"], sess["solve"] = len(body0), 0.0
    SESSIONS[asset.sessionId()] = sess
    return sess


def advance(sop, sess, k, start):
    """positions at frame k after the start: stored ones as they are, new ones simulated frame by frame"""
    c = service()
    sess["solve"] = 0.0
    if sess["failed"] is not None and k >= sess["failed"]:
        raise client.Diverged(sess["failed"])
    if k <= sess["last"]:
        return c.post("/sessions/advance", {"session": sess["session"], "frame": k})["positions"]
    first = sess["last"] + 1
    with hou.InterruptableOperation(
        "NeDO", long_operation_name="Simulating NeDO cloth", open_interrupt_dialog=True
    ) as op:
        for j in range(first, k + 1):
            op.updateLongProgress(
                (j - first) / (k - first + 1), f"Simulating frame {start + j} of {start + k}"
            )
            msg = {"session": sess["session"], "frame": j, "body": np.empty((0, 3), np.float32)}
            if sess["body_count"]:
                collider = sop.inputGeometryAtFrame(start + j, 1)
                if collider is None or collider.pointCount() != sess["body_count"]:
                    raise hou.NodeError(
                        f"The collider's point count changes at frame {start + j}. It has to stay the same over time."
                    )
                msg["body"] = points(collider)
            if len(sess["pins"]):
                msg["pins"] = points(sop.inputGeometryAtFrame(start + j, 0))[sess["pins"]]
            try:
                reply = c.post("/sessions/advance", msg)
            except client.Diverged as e:
                sess["failed"] = e.frame
                raise
            sess["last"] = j
            sess["solve"] += reply["solve"]
    return reply["positions"]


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
