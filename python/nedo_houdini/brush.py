"""NeDO Brush: grab what the Solver simulates and drag it while the timeline plays. The state hands the Solver the
points it holds and where they should be; the Solver sends them along with each frame it simulates. At the end of
the timeline the playback stops and the state cooks the Solver itself, which then simulates on in place."""

import numpy as np

import hou

from . import node as solver

STATE = "nedo_brush"
SLOTS = 256  # the most points a grab holds, as the service's
HUD = {
    "title": "NeDO Brush",
    "desc": "Grab what the solver simulates and drag it. The timeline plays while you hold on, to its end.",
    "icon": "SOP_vellumbrush",
    "rows": [
        {"id": "grab", "label": "Grab and drag", "key": "LMB"},
        {"id": "radius", "label": "Radius", "key": "mousewheel", "value": ""},
        {"id": "strength", "label": "Strength", "key": "Shift mousewheel", "value": ""},
    ],
}


def pick(pos, origin, direction, radius):
    """the point of pos the ray sees first, and the points within radius of it with a weight that falls to 0 at
    the radius; None when the ray passes everything by more than the radius"""
    rel = pos - origin
    along = rel @ direction
    off = np.linalg.norm(rel - along[:, None] * direction, axis=1)
    for reach in (0.3 * radius, radius):
        near = np.flatnonzero((off < reach) & (along > 0))
        if len(near):
            break
    else:
        return None
    center = pos[near[along[near].argmin()]]
    d2 = ((pos - center) ** 2).sum(1)
    ids = np.flatnonzero(d2 < radius * radius)
    ids = ids[np.argsort(d2[ids])[:SLOTS]]
    weights = (1 - d2[ids] / (radius * radius)) ** 2
    return center, ids.astype(np.int32), weights.astype(np.float32)


def on_plane(origin, direction, point, normal):
    """where the ray crosses the plane through point"""
    return origin + direction * (((point - origin) @ normal) / (direction @ normal))


class Brush:
    def __init__(self, state_name, scene_viewer):
        self.state_name, self.viewer = state_name, scene_viewer
        self.node = self.held = None
        self.shown = hou.Geometry()
        self.points = hou.GeometryDrawable(scene_viewer, hou.drawableGeometryType.Point, "nedo_brush_points")
        self.points.setParams({"style": hou.drawableGeometryPointStyle.SmoothCircle, "radius": 5})
        self.radius, self.strength = 0.1, 1000.0

    def onEnter(self, kwargs):
        self.node = kwargs["node"]
        self.parms(kwargs)
        self.viewer.hudInfo(template=HUD)
        self.hud()

    def onResume(self, kwargs):
        self.hud()

    def onInterrupt(self, kwargs):
        self.release()

    def onExit(self, kwargs):
        self.release()

    def onParmChangeEvent(self, kwargs):
        self.parms(kwargs)
        self.hud()

    def parms(self, kwargs):
        self.radius = kwargs["state_parms"]["radius"]["value"]
        self.strength = kwargs["state_parms"]["strength"]["value"]

    def hud(self):
        self.viewer.hudInfo(values={"radius": f"{self.radius:.3g}", "strength": f"{self.strength:.4g}"})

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
            found = (
                None
                if geo is None or not geo.pointCount()
                else pick(solver.points(geo), origin, direction, self.radius)
            )
            if found is None:
                self.show(None)
                return False
            center, ids, weights = found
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
        min_limit=1.0,
        max_limit=10000.0,
        default_value=1000.0,
    )
    return t
