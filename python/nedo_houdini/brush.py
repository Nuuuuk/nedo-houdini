"""NeDO Brush: grab what the Solver simulates and drag it while the timeline plays. The state hands the Solver the
points it holds and where they should be; the Solver sends them along with each frame it simulates. At the end of
the timeline the playback stops and the state cooks the Solver itself, which then simulates on in place."""

import numpy as np

import hou

from . import node as solver

STATE = "nedo_brush"
# the viewport's shading without and with the wireframe over it, which W goes between
WIRE = {
    hou.glShadingType.Smooth: hou.glShadingType.SmoothWire,
    hou.glShadingType.Flat: hou.glShadingType.FlatWire,
}
PLAIN = {wire: plain for plain, wire in WIRE.items()}
# what is filled: under the pointer, and held; and the line from where it is held to the pointer
OVER, HELD, LINE = (1.0, 0.6, 0.1, 0.3), (1.0, 0.6, 0.1, 0.6), (0.35, 0.65, 1.0, 1.0)
HUD = {
    "title": "NeDO Brush",
    "desc": "Grab what the solver simulates and drag it. The timeline plays while you hold on, to its end.",
    "icon": "SOP_vellumbrush",
    "rows": [
        {"id": "grab", "label": "Grab and drag", "key": "LMB"},
        {"id": "strength", "label": "Strength", "key": "mousewheel", "value": ""},
        {"id": "over", "label": "Highlight under the pointer", "key": "H", "value": ""},
    ],
}


def surface(geo):
    """the triangles a ray can meet, (T, 3) points: a polygon's as a fan, and of the tetrahedra the faces only one
    of them has; and per point the number of the piece of surface the triangles join it to"""
    tagged = hou.Geometry(geo)
    tagged.addAttrib(hou.attribType.Point, "__pt", 0)
    tagged.setPointIntAttribValuesFromString("__pt", np.arange(geo.pointCount(), dtype=np.int32).tobytes())
    tagged.addAttrib(hou.attribType.Prim, "__prim", 0)
    tagged.setPrimIntAttribValuesFromString("__prim", np.arange(geo.primCount(), dtype=np.int32).tobytes())
    promote = hou.sopNodeTypeCategory().nodeVerb("attribpromote")
    for name, inclass in (("__pt", 2), ("__prim", 1)):  # point and primitive, both to vertex
        promote.setParms({"inname": name, "inclass": inclass, "outclass": 3})
        out = hou.Geometry()
        promote.execute(out, [tagged])
        tagged = out
    pt, prim = (np.frombuffer(tagged.vertexIntAttribValuesAsString(n), np.int32) for n in ("__pt", "__prim"))
    order = np.argsort(prim, kind="stable")  # vertices are not always stored primitive by primitive
    pts, n = pt[order].astype(np.int64), np.bincount(prim, minlength=geo.primCount())
    start = np.cumsum(n) - n
    solid = np.fromiter(
        (p.type() == hou.primType.Tetrahedron for p in geo.iterPrims()), bool, geo.primCount()
    )
    fans = [
        pts[start[(n == size) & ~solid][:, None] + (0, i, i + 1)]
        for size in np.unique(n[~solid])
        for i in range(1, size - 1)
    ]
    if solid.any():
        faces = pts[start[solid][:, None, None] + np.array([(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)])]
        faces = faces.reshape(-1, 3)
        _, first, count = np.unique(np.sort(faces, 1), axis=0, return_index=True, return_counts=True)
        fans.append(faces[first[count == 1]])
    tris = np.concatenate(fans).reshape(-1, 3) if fans else np.zeros((0, 3), np.int64)
    piece = np.arange(geo.pointCount())
    while True:  # each point takes the lowest number its triangles have, until none changes
        low = piece[tris].min(1)
        before = piece.copy()
        np.minimum.at(piece, tris, low[:, None])
        piece = piece[piece]
        if (piece == before).all():
            return tris, piece


def meet(pos, tris, origin, direction):
    """the first triangle the ray meets: its number, the weights of its three points there, and the place. Or
    None"""
    a, b, c = (pos[tris[:, i]].astype(float) for i in range(3))
    e1, e2 = b - a, c - a
    h = np.cross(direction, e2)
    det = (e1 * h).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = origin - a
        u = (s * h).sum(1) / det
        q = np.cross(s, e1)
        v = (q @ direction) / det
        t = (e2 * q).sum(1) / det
        t[~((np.abs(det) > 1e-20) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0))] = np.inf
    k = t.argmin()
    if not np.isfinite(t[k]):
        return None
    return k, np.array([1 - u[k] - v[k], u[k], v[k]]), origin + t[k] * direction


def on_plane(origin, direction, point, normal):
    """where the ray crosses the plane through point"""
    return origin + direction * (((point - origin) @ normal) / (direction @ normal))


class Brush:
    def __init__(self, state_name, scene_viewer):
        self.state_name, self.viewer = state_name, scene_viewer
        self.node = self.held = self.found = None
        # the piece under the pointer or held, filled where it is now, and a line from where it is held to the
        # pointer. over: which piece, its points, and the frame it was last drawn at
        self.part, self.pull, self.over = hou.Geometry(), hou.Geometry(), None
        self.faces = hou.GeometryDrawable(scene_viewer, hou.drawableGeometryType.Face, "nedo_brush_held")
        self.faces.setParams({"color1": HELD})
        self.line = hou.GeometryDrawable(scene_viewer, hou.drawableGeometryType.Line, "nedo_brush_line")
        self.line.setParams({"color1": LINE, "line_width": 2.0})
        self.strength = 1000.0
        self.lit = True  # the piece under the pointer filled before a click, which H switches
        self.guides = {}

    def shading(self, viewport):
        return viewport.settings().displaySet(hou.displaySetType.DisplayModel)

    def wired(self):
        return self.shading(self.viewer.curViewport()).shadedMode() in WIRE.values()

    def onEnter(self, kwargs):
        self.node = kwargs["node"]
        # with the display flag on a later node Houdini draws the Solver's output, the current node's, as a
        # wireframe over what is displayed. Not while the brush is on: W is the wireframe here
        for viewport in self.viewer.viewports():
            settings = viewport.settings()
            self.guides[viewport.name()] = settings.guideEnabled(hou.viewportGuide.CurrentGeometry)
            settings.enableGuide(hou.viewportGuide.CurrentGeometry, False)
        self.parms(kwargs)
        self.viewer.hudInfo(template=HUD)
        self.hud()
        hou.ui.addEventLoopCallback(self.tick)

    def onResume(self, kwargs):
        self.hud()

    def onInterrupt(self, kwargs):
        self.release()

    def onExit(self, kwargs):
        self.release()
        hou.ui.removeEventLoopCallback(self.tick)
        for viewport in self.viewer.viewports():  # as it was
            viewport.settings().enableGuide(
                hou.viewportGuide.CurrentGeometry, self.guides.get(viewport.name(), True)
            )

    def onKeyEvent(self, kwargs):
        key = kwargs["ui_event"].device().keyString().lower()
        if key == "h":
            self.lit = not self.lit
            self.show()
            self.hud()
            return True
        if key != "w":
            return False
        on = not self.wired()
        for viewport in self.viewer.viewports():
            mode = self.shading(viewport).shadedMode()
            plain = PLAIN.get(mode, mode if mode in WIRE else hou.glShadingType.Smooth)
            self.shading(viewport).setShadedMode(WIRE[plain] if on else plain)
        self.hud()
        return True

    def onParmChangeEvent(self, kwargs):
        self.parms(kwargs)
        self.hud()

    def parms(self, kwargs):
        self.strength = kwargs["state_parms"]["strength"]["value"]

    def hud(self):
        self.viewer.hudInfo(values={"strength": f"{self.strength:.4g}", "over": "on" if self.lit else "off"})

    def onMouseWheelEvent(self, kwargs):
        """each notch a tenth more or less Strength, held or not: what is held is pulled as hard at once"""
        value = kwargs["state_parms"]["strength"]["value"] * 1.1 ** np.sign(
            kwargs["ui_event"].device().mouseWheel()
        )
        kwargs["state_parms"]["strength"]["value"] = value
        self.parms(kwargs)
        self.hud()
        return True

    def ray(self, ui_event):
        """the mouse ray in the Solver's own space"""
        origin, direction = ui_event.ray()
        inverse = self.node.creator().worldTransform().inverted()
        origin, direction = origin * inverse, direction.multiplyAsDir(inverse).normalized()
        return np.array(origin), np.array(direction)

    def under(self, origin, direction):
        """where the ray meets the surface: that triangle's three points, how much of the place is each one's, and
        the place; or None. And what is filled from now on: the rigid piece, or what the surface joins the place
        to"""
        geo = self.node.geometry()
        if geo is None or not geo.pointCount():
            self.over = None
            return None
        shape = (geo.pointCount(), geo.primCount())
        if self.found is None or self.found[0] != shape:  # the same for the whole simulation
            named = geo.findPointAttrib("nedo_piece") is not None
            names = np.array(geo.pointStringAttribValues("nedo_piece")) if named else None
            self.found, self.over = (shape, *surface(geo), names), None
        _, tris, piece, names = self.found
        pos = solver.points(geo)
        met = meet(pos, tris, origin, direction) if len(tris) else None
        if met is None:
            self.over = None
            return None
        k, weights, at = met
        ids = tris[k]
        key = names[ids[0]] if names is not None and names[ids[0]] else piece[ids[0]]
        if self.over is None or self.over["key"] != key:
            whole = names == key if isinstance(key, str) else piece == key
            points, mine = np.unique(tris[whole[tris].all(1)], return_inverse=True)
            self.part.clear()
            self.part.createPoints(pos[points].tolist())
            self.part.createPolygons(mine.reshape(-1, 3).tolist())
            self.over = {"key": key, "points": points}
        return ids.astype(np.int32), weights, at, pos[ids].copy()

    def onMouseEvent(self, kwargs):
        ui_event = kwargs["ui_event"]
        reason, left = ui_event.reason(), ui_event.device().isLeftButton()
        origin, direction = self.ray(ui_event)
        if self.held is None:
            met = self.under(origin, direction)
            if met is None or not left or reason not in (hou.uiEventReason.Start, hou.uiEventReason.Picked):
                self.show()  # what a click here would take hold of
                return False
            ids, weights, at, pos = met
            self.held = {
                "center": at,
                "normal": direction,
                "ids": ids,
                "weights": weights,
                "pos": pos,
                "to": at,
            }
            if not hou.playbar.isPlaying() and not self.at_end():
                hou.playbar.play()
        if reason in (hou.uiEventReason.Changed, hou.uiEventReason.Picked) or not left:
            self.release()
            return True
        held = self.held
        moved = on_plane(origin, direction, held["center"], held["normal"]) - held["center"]
        held["to"] = held["center"] + moved
        solver.GRABS[self.node.sessionId()] = {
            "ids": held["ids"],
            "targets": (held["pos"] + moved).astype(np.float32),
            # the nearest of the three by the whole Strength: on a rigid piece the hand's is the most of them
            "stiffness": (held["weights"] / held["weights"].max() * self.strength).astype(np.float32),
        }
        self.show()
        return True

    def at_end(self):
        return hou.frame() >= hou.playbar.playbackRange()[1] - 1

    def tick(self):
        """what is filled goes with its piece as the frames go by. And while holding on: at the end of the
        timeline, stop there instead of looping to the start, and cook the Solver again and again, which simulates
        on in place"""
        if self.held is not None and not hou.playbar.isPlaying():
            try:
                self.node.node("solve").cook(force=True)
            except hou.OperationFailed:  # the error is on the node; let go rather than fail on every tick
                self.release()
                return
            self.show()
        elif self.held is not None and self.at_end():
            hou.playbar.stop()
        elif self.over is not None and self.over.get("frame") != hou.frame():
            self.show()

    def release(self):
        self.held = None
        if self.node is not None:
            solver.GRABS.pop(self.node.sessionId(), None)
        self.show()

    def show(self):
        self.place()
        self.viewer.curViewport().draw()

    def place(self):
        """the piece under the pointer or held, filled where it is now, and held, the line from where it is held to
        the pointer; or nothing"""
        held, over, geo = self.held, self.over, self.node.geometry() if self.node is not None else None
        on = over is not None and geo is not None and geo.pointCount() == self.found[0][0]
        on = on and (held is not None or self.lit)  # H hides it before a click, not what is held
        if on:
            pos = solver.points(geo)
            now = hou.Geometry(
                self.part
            )  # a new one each time: the drawable does not see one change in place
            now.setPointFloatAttribValuesFromString("P", pos[over["points"]].astype(np.float32).tobytes())
            self.faces.setGeometry(now)
            self.faces.setParams({"color1": OVER if held is None else HELD})
            over["frame"] = hou.frame()
        if on and held is not None:
            self.pull = hou.Geometry()
            ends = self.pull.createPoints(
                [(held["weights"] @ pos[held["ids"]]).tolist(), held["to"].tolist()]
            )
            line = self.pull.createPolygon(is_closed=False)
            for point in ends:
                line.addVertex(point)
            self.line.setGeometry(self.pull)
        self.faces.show(on)
        self.line.show(on and held is not None)

    def onDraw(self, kwargs):
        if self.over is not None and self.over.get("frame") != hou.frame():
            self.place()  # here, or it is drawn where the piece was a frame or two ago
        self.faces.draw(kwargs["draw_handle"])
        self.line.draw(kwargs["draw_handle"])


def template():
    t = hou.ViewerStateTemplate(STATE, "NeDO Brush", hou.sopNodeTypeCategory())
    t.bindFactory(Brush)
    t.bindIcon("SOP_vellumbrush")
    t.bindParameter(
        hou.parmTemplateType.Float,
        name="strength",
        label="Strength",
        help="How hard the brush pulls. On a rigid piece it is the pull for what the piece carries or drives: "
        "more holds a heavy load closer to the pointer, less is gentler on what is stuck.",
        min_limit=1.0,
        max_limit=10000.0,
        default_value=1000.0,
    )
    return t
