"""NeDO Brush: grab what the Solver simulates and drag it while the timeline plays. The state hands the Solver the
points it holds and where they should be; the Solver sends them along with each frame it simulates. At the end of
the timeline the playback stops and the state cooks the Solver itself, which then simulates on in place."""

import numpy as np

import hou

from . import node as solver
from .wire import GRAB_SLOTS

STATE = "nedo_brush"
# the viewport's shading without and with the wireframe over it, which W goes between
WIRE = {
    hou.glShadingType.Smooth: hou.glShadingType.SmoothWire,
    hou.glShadingType.Flat: hou.glShadingType.FlatWire,
}
PLAIN = {wire: plain for plain, wire in WIRE.items()}
HUD = {
    "title": "NeDO Brush",
    "desc": "Grab what the solver simulates and drag it. The timeline plays while you hold on, to its end.",
    "icon": "SOP_vellumbrush",
    "rows": [
        {"id": "grab", "label": "Grab and drag", "key": "LMB"},
        {"id": "radius", "label": "Radius", "key": "mousewheel", "value": ""},
        {"id": "strength", "label": "Strength", "key": "Shift mousewheel", "value": ""},
        {"id": "wire", "label": "Wireframe", "key": "W", "value": ""},
    ],
}


def edges(geo):
    """(E, 2) points that follow each other around a primitive, polygon or tetrahedron"""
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
    start, i = np.repeat(np.cumsum(n) - n, n), np.arange(len(pts))
    return np.stack([pts, pts[np.where(i + 1 < start + np.repeat(n, n), i + 1, start)]], 1)


def pick(pos, origin, direction, radius, edges):
    """the point of pos the ray sees first, and the points within radius of it that the mesh joins to it without
    leaving the radius, with a weight that falls to 0 at the radius: not what lies under it, another piece or a
    fold of the same one, the GRAB_SLOTS nearest; and how many more there were. None when the ray passes everything
    by more than the radius"""
    rel = pos - origin
    along = rel @ direction
    off = np.linalg.norm(rel - along[:, None] * direction, axis=1)
    for reach in (0.3 * radius, radius):
        near = np.flatnonzero((off < reach) & (along > 0))
        if len(near):
            break
    else:
        return None
    first = near[along[near].argmin()]
    center = pos[first]
    d2 = ((pos - center) ** 2).sum(1)
    inside = d2 < radius * radius
    joined = edges[inside[edges].all(1)]
    reached = np.zeros(len(pos), bool)
    reached[first] = True
    while True:
        count = reached.sum()
        reached[joined[reached[joined].any(1)]] = True
        if reached.sum() == count:
            break
    ids = np.flatnonzero(reached)
    left = max(len(ids) - GRAB_SLOTS, 0)
    ids = ids[np.argsort(d2[ids])[:GRAB_SLOTS]]
    weights = (1 - d2[ids] / (radius * radius)) ** 2
    return center, ids.astype(np.int32), weights.astype(np.float32), left


def on_plane(origin, direction, point, normal):
    """where the ray crosses the plane through point"""
    return origin + direction * (((point - origin) @ normal) / (direction @ normal))


class Brush:
    def __init__(self, state_name, scene_viewer):
        self.state_name, self.viewer = state_name, scene_viewer
        self.node = self.held = self.edges = None
        self.shown = hou.Geometry()
        self.points = hou.GeometryDrawable(scene_viewer, hou.drawableGeometryType.Point, "nedo_brush_points")
        self.points.setParams({"style": hou.drawableGeometryPointStyle.SmoothCircle, "radius": 5})
        self.radius, self.strength = 0.1, 1000.0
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

    def onResume(self, kwargs):
        self.hud()

    def onInterrupt(self, kwargs):
        self.release()

    def onExit(self, kwargs):
        self.release()
        for viewport in self.viewer.viewports():  # as it was
            viewport.settings().enableGuide(
                hou.viewportGuide.CurrentGeometry, self.guides.get(viewport.name(), True)
            )

    def onKeyEvent(self, kwargs):
        if kwargs["ui_event"].device().keyString().lower() != "w":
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
        self.radius = kwargs["state_parms"]["radius"]["value"]
        self.strength = kwargs["state_parms"]["strength"]["value"]

    def hud(self):
        self.viewer.hudInfo(
            values={
                "radius": f"{self.radius:.3g}",
                "strength": f"{self.strength:.4g}",
                "wire": "on" if self.wired() else "off",
            }
        )

    def onMouseWheelEvent(self, kwargs):
        device = kwargs["ui_event"].device()
        name = "strength" if device.isShiftKey() else "radius"
        value = kwargs["state_parms"][name]["value"] * 1.1 ** np.sign(device.mouseWheel())
        kwargs["state_parms"][name]["value"] = value
        self.parms(kwargs)
        self.hud()
        return True

    def ray(self, ui_event):
        """the mouse ray in the Solver's own space"""
        origin, direction = ui_event.ray()
        inverse = self.node.creator().worldTransform().inverted()
        origin, direction = origin * inverse, direction.multiplyAsDir(inverse).normalized()
        return np.array(origin), np.array(direction)

    def onMouseEvent(self, kwargs):
        ui_event = kwargs["ui_event"]
        reason, left = ui_event.reason(), ui_event.device().isLeftButton()
        origin, direction = self.ray(ui_event)
        if self.held is None:
            geo = self.node.geometry()
            found = None
            if geo is not None and geo.pointCount():
                shape = (geo.pointCount(), geo.primCount())
                if self.edges is None or self.edges[0] != shape:  # the same for the whole simulation
                    self.edges = (shape, edges(geo))
                found = pick(solver.points(geo), origin, direction, self.radius, self.edges[1])
            if found is None:
                self.show(None)
                return False
            center, ids, weights, more = found  # more: points in the radius past GRAB_SLOTS, not held
            pos = solver.points(geo)[ids]
            if not left or reason not in (hou.uiEventReason.Start, hou.uiEventReason.Picked):
                self.show(pos, (0.2, 0.8, 1.0, 1.0))  # what a click here would take hold of
                return False
            self.held = {
                "center": center,
                "normal": direction,
                "ids": ids,
                "weights": weights,
                "pos": pos.copy(),
            }
            self.held["left"] = more
            hou.ui.addEventLoopCallback(self.tick)
            if not hou.playbar.isPlaying() and not self.at_end():
                hou.playbar.play()
        if reason in (hou.uiEventReason.Changed, hou.uiEventReason.Picked) or not left:
            self.release()
            return True
        held = self.held
        moved = on_plane(origin, direction, held["center"], held["normal"]) - held["center"]
        targets = (held["pos"] + moved).astype(np.float32)
        solver.GRABS[self.node.sessionId()] = {
            "ids": held["ids"],
            "targets": targets,
            "stiffness": held["weights"] * np.float32(self.strength),
            "left": held["left"],  # not held: more points than GRAB_SLOTS in the radius
        }
        self.show(targets, (1.0, 0.6, 0.1, 1.0))
        return True

    def at_end(self):
        return hou.frame() >= hou.playbar.playbackRange()[1] - 1

    def tick(self):
        """while holding on: at the end of the timeline, stop there instead of looping to the start, and cook
        the Solver again and again, which simulates on in place"""
        if hou.playbar.isPlaying():
            if self.at_end():
                hou.playbar.stop()
        else:
            try:
                self.node.node("solve").cook(force=True)
            except hou.OperationFailed:  # the error is on the node; let go rather than fail on every tick
                self.release()

    def release(self):
        if self.held is not None:
            hou.ui.removeEventLoopCallback(self.tick)
        self.held = None
        if self.node is not None:
            solver.GRABS.pop(self.node.sessionId(), None)
        self.show(None)

    def show(self, pos, color=None):
        self.shown.clear()
        if pos is not None:
            self.shown.createPoints(pos.tolist())
            self.points.setParams({"color1": color})
        self.points.setGeometry(self.shown)
        self.points.show(pos is not None)
        self.viewer.curViewport().draw()

    def onDraw(self, kwargs):
        self.points.draw(kwargs["draw_handle"])


def template():
    t = hou.ViewerStateTemplate(STATE, "NeDO Brush", hou.sopNodeTypeCategory())
    t.bindFactory(Brush)
    t.bindIcon("SOP_vellumbrush")
    t.bindParameter(
        hou.parmTemplateType.Float,
        name="radius",
        label="Radius",
        min_limit=0.001,
        max_limit=1.0,
        default_value=0.1,
    )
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
