"""NeDO Joint in the viewport: the node's geometry ghosted and the pieces filled in the guide's colors over
it, the current joint's outlined, each joint's gizmo drawn over them with its name on a tag; a click on a
piece names it in the current joint, a click on a joint's gizmo, marker or tag makes it the current one;
a handle for its anchor, which on a Hinge or a Slider is its axis's handle and turns the axis too, one for
the other end of a Distance, L for its limit and the wheel for its range."""

import math

import numpy as np

import hou

from . import joint

STATE = "nedo_joint"
PENDING = {}  # per node, the Piece field its arrow asked a click for
LIVE = {}  # the state open in each viewer, which the arrow refreshes
NEAR = 8  # pixels: how near a joint's lines or marker the mouse picks it
HUD = {
    "title": "NeDO Joint",
    "desc": "tool",
    "icon": "SOP_rbdconstraintproperties",
    "rows": [  # what is shown, the mouse's work on it, then the keys
        {"id": "current", "label": "Current Joint", "key": "LMB", "value": ""},
        {"id": "piecea", "label": "Piece A", "key": "LMB", "value": ""},
        {"id": "pieceb", "label": "Piece B", "key": "Shift + LMB", "value": ""},
        {"id": "limits", "type": "group", "rows": [  # a page each: limit on, off, or a type without one
            {"id": "on", "type": "group", "rows": [
                {"id": "limit", "label": "Limit Min/Max", "key": "L", "value": ""},
                {"label": "Scale Limit Range", "key": "mousewheel"},
                {"label": "Offset Limit Range", "key": "Shift + mousewheel"},
            ]},
            {"id": "off", "type": "group", "rows": [{"label": "Limit Min/Max", "key": "L", "value": "off"}]},
            {"id": "none", "type": "group", "rows": []},
        ]},
        {"type": "divider"},
        {"id": "new", "label": "New Joint", "key": "N"},
        {"id": "center", "label": "Centralize Anchor", "key": "C"},
        {"id": "moving", "label": "Show Range Of", "key": "F", "value": ""},
        {"id": "fill", "label": "Piece Colors", "key": "H", "value": ""},
    ],
}  # fmt: skip
# a move handle as Houdini's: it snaps only with the viewer's snapping on, and then to the pieces too, which
# are the node's own geometry: without snap_to_selection a handle never snaps to that. The handle moves no
# piece, so there is no loop of a handle snapping to what it moves
MOVE = "translate(1) rotate(0) scale(0) snap_to_selection(1)"
# handles of the current joint, as its type has them, and the settings of each. A Hinge or a Slider has one
# handle, Houdini's vector handle at its anchor: its arrows move Anchor, its arcs turn Axis, its twist turns
# a Hinge's range. A move handle there too would take its picks
HANDLES = {
    "anchor": ("xform", ("ball", "distance"), MOVE),
    "axis": ("vector", ("hinge", "slider"), ""),
    "anchorb": ("xform", ("distance",), MOVE),
}
ALPHA = 0.2  # the pieces' fill, over their ghosted shading
# the fill and the outlines on every face, also one whose normal points inward: a face drawable culls back
# faces when the viewport's Remove Backfaces is on
FILL = {"backface_culling": False}
LINES = {"line_width": 2.0, "use_cd": True, "fade_factor": 1.0}  # gizmos: as strong where pieces hide them
LIT = (1.0, 1.0, 1.0)  # the marker, gizmo and tag under the mouse
GHOSTED = (hou.displaySetType.DisplayModel, hou.displaySetType.CurrentModel)
# a joint's tag: its name on a dark half transparent box, beside its marker, as Kimodo's pose labels
TAG_BOX = (0.0, 0.0, 0.0, 0.55)
TAG_PAD = (6, 3)  # pixels between the text and the box's edge, across and up
TAG_AT = (12, 10)  # pixels from the marker to the box's lower left corner
TAG_TEXT = (0.6, 0.6, 0.6)  # the others' text; the current one's white on a darker box, one not made red
TAG_LIT = (0.35, 0.35, 0.35, 0.85)  # the box of the tag under the mouse, lighter, its text white


def refresh(viewer):
    live = LIVE.get(viewer.name())
    if live is not None:
        live.refresh()


class JointState:
    def __init__(self, state_name, scene_viewer):
        self.viewer = scene_viewer
        self.node = None
        self.mesh = None  # the first input, its pieces, their first points; while it is the same geometry
        self.hover = None  # the piece under the mouse
        self.near = 0  # the entry whose gizmo or tag is under the mouse, from 1
        self.at = []  # each entry's marker point, None for one not drawn
        self.drawn = []  # each entry's polylines, as drawn
        self.tags = []  # each tag drawn: its entry from 1 and its box on the screen, x0, y0, x1, y1
        self.drag = None  # a handle being dragged: its name and the limits it started from
        self.undo = False  # whether a handle's undo block is open: begun, and not ended yet
        self.stale = False  # whether a refresh waits for the call that changes parameters to end
        self.ghosted = []
        self.filled = True  # the pieces filled and Piece A and B glowing in their colors, which H switches
        face, line = hou.drawableGeometryType.Face, hou.drawableGeometryType.Line
        point = hou.drawableGeometryType.Point
        self.fill = hou.GeometryDrawable(scene_viewer, face, "nedo_joint_fill")
        self.fill.setParams({"use_cd": True, "color1": (1.0, 1.0, 1.0, ALPHA), **FILL})
        self.glows = {}
        for name, rgb in (("a", joint.A), ("b", joint.B), ("hover", (1.0, 1.0, 1.0))):
            glow = hou.GeometryDrawable(scene_viewer, face, "nedo_joint_" + name)
            mode = hou.drawableHighlightMode.GlowMinusMatte
            glow.setParams({"highlight_mode": mode, "color2": (*rgb, 1.0), "glow_width": 6, **FILL})
            self.glows[name] = glow
        self.lines = hou.GeometryDrawable(scene_viewer, line, "nedo_joint_gizmos", params=LINES)
        lit = {**LINES, "use_cd": False, "color1": (*LIT, 1.0), "line_width": 3.0}
        lit.update(highlight_mode=hou.drawableHighlightMode.MatteOverGlow, color2=(*LIT, 0.5), glow_width=4)
        self.lit = hou.GeometryDrawable(scene_viewer, line, "nedo_joint_lit", params=lit)
        self.dots = hou.GeometryDrawable(scene_viewer, point, "nedo_joint_markers")
        self.dots.setParams({"use_cd": True, "radius": 6.0, "fade_factor": 1.0})
        self.dot = hou.GeometryDrawable(scene_viewer, point, "nedo_joint_marker_lit")
        self.dot.setParams({"color1": (*LIT, 1.0), "radius": 10.0, "fade_factor": 1.0})
        self.text = hou.TextDrawable(scene_viewer, "nedo_joint_tags")
        self.boxes = hou.GeometryDrawable(scene_viewer, face, "nedo_joint_tag_boxes")
        self.boxes.setParams({"use_cd": True, "fade_factor": 1.0})

    def onEnter(self, kwargs):
        self.node = kwargs["node"]
        LIVE[self.viewer.name()] = self
        self.node.addEventCallback((hou.nodeEventType.ParmTupleChanged,), self.changed)
        self.viewer.hudInfo(template=HUD)
        for name, (_, _, settings) in HANDLES.items():
            if settings:
                hou.Handle(self.viewer, name).applySettings(settings)
        self.text.show(True)
        self.boxes.show(True)
        self.ghost(True)
        self.guide()
        self.refresh()

    def onResume(self, kwargs):
        self.refresh()

    def onInterrupt(self, kwargs):
        if not self.drag:  # a drag's block stays until its end
            self.end()

    def onExit(self, kwargs):
        self.end()
        self.drag = None
        LIVE.pop(self.viewer.name(), None)
        try:
            PENDING.pop(self.node.sessionId(), None)
            self.node.removeEventCallback((hou.nodeEventType.ParmTupleChanged,), self.changed)
        except (
            hou.OperationFailed,
            hou.ObjectWasDeleted,
            AttributeError,
        ):  # the last: entered without a node
            pass
        self.ghost(False)
        self.guide()
        self.viewer.clearPromptMessage()

    def begin(self, label):
        """a handle's undo block begun; one left open by a drag that did not end is ended first"""
        self.end()
        try:
            self.viewer.beginStateUndo(label)
            self.undo = True
        except hou.OperationFailed:
            pass  # no block: each change of the drag is a step of its own

    def end(self):
        """the handle's undo block ended, if one is open"""
        if self.undo:
            self.undo = False
            try:
                self.viewer.endStateUndo()
            except hou.OperationFailed:
                pass

    def ghost(self, on):
        """the node's own geometry ghosted, as Houdini ghosts what is not edited, so the gizmos inside the
        pieces show; as it was on leaving"""
        if on:
            for viewport in self.viewer.viewports():
                for kind in GHOSTED:
                    shown = viewport.settings().displaySet(kind)
                    self.ghosted.append((shown, shown.isUsingGhostedLook()))
                    shown.useGhostedLook(True)
            return
        for shown, was in reversed(self.ghosted):
            try:
                shown.useGhostedLook(was)
            except hou.ObjectWasDeleted:
                pass
        self.ghosted = []

    def guide(self):
        """the node's guide, which is empty while the state draws it, cooked again; the viewport fetches it
        only when what is downstream changes, so Show Guide Geometry goes off and on, outside the undo
        history, unless it is keyed or an expression"""
        try:
            self.node.node("guide").cook(force=True)
            shown = self.node.parm("showguide")
        except (hou.OperationFailed, hou.ObjectWasDeleted, AttributeError):
            return
        if shown.eval() and not shown.keyframes():
            with hou.undos.disabler():
                shown.set(0)
                shown.set(1)

    def changed(self, **kwargs):
        """one refresh for all the parameters a call changes, once it ended: Fill from Input sets a
        thousand, and while the list grows its new entries are not there yet"""
        import hdefereval  # Houdini has it with a UI alone

        if not self.stale:
            self.stale = True
            hdefereval.executeDeferred(self.fresh)

    def fresh(self):
        self.stale = False
        if LIVE.get(self.viewer.name()) is self:
            self.refresh()

    def current(self):
        return joint.chosen(self.node) + 1

    def joints(self):
        """what the node made: its pieces, rows, entries and why a joint is not made"""
        sop = self.node.node("joints")
        try:
            sop.cook()
        except hou.OperationFailed:
            return None
        return sop.cachedUserData("joints")

    def pieces(self):
        """the first input, each point's piece and the pieces' ids, each primitive's piece; once per
        geometry"""
        mesh = joint.mesh_of(self.node)
        named = [mesh.findPointAttrib(n) for n in ("P", "nedo_piece", "nedo_rigid")]
        key = (
            mesh.pointCount(),
            repr(mesh.topologyDataId()),
            *(repr(a.dataId()) if a else "" for a in named),
        )
        if self.mesh is None or self.mesh[0] != key:
            body, ids = joint.bodies(mesh)
            first = np.array([p[0] if p else -1 for p in joint.prim_points(mesh)], np.int64)
            prim = np.where(first >= 0, body[np.maximum(first, 0)], -1)
            shown = joint.colored(mesh, body, np.ones((len(ids), 3)))
            joint.per_prim(shown, "Alpha", ALPHA)
            self.mesh = (key, mesh, body, ids, prim[prim >= 0], shown)
            self.edges = {}  # each outlined piece's own faces
        return self.mesh[1:]

    def refresh(self):
        """the drawables, the handles and the HUD as the node is now"""
        if self.node is None:
            return
        mesh, body, ids, prim, shown = self.pieces()
        found = self.joints()
        i = self.current()
        made = found["made"] if found else []
        row = made[i - 1] if 0 < i <= len(made) else None
        if found:  # as the guide colors them
            colors = np.array(joint.paint(mesh, found, i - 1), np.float32).reshape(-1, 3)
            cd = colors[prim] if len(prim) else np.empty((0, 3), np.float32)
            shown.setPrimFloatAttribValuesFromString("Cd", cd.tobytes())
            shown.incrementAllDataIds()  # else the drawable keeps the colors it had
            self.fill.setGeometry(shown)
        self.fill.show(bool(found) and self.filled)
        self.gizmos(mesh, found, i)
        a, b = (row["a"], row["b"]) if row else (-1, -1)
        for name, piece in (("a", a), ("b", b), ("hover", None if self.near else self.hover)):
            self.outline(name, piece)
        self.handles(i)
        self.hud(i, found)
        self.viewer.curViewport().draw()

    def gizmos(self, mesh, found, i):
        """each joint's gizmo as the guide has it, and a marker at each, the current one's larger"""
        count = self.node.evalParm("joints")
        geo = hou.Geometry()
        drawn = []
        flips = joint.flipped(self.node)
        at = joint.markers(geo, mesh, found, i - 1, cross=False, drawn=drawn, flips=flips) if found else []
        self.at = at[:count]
        self.drawn = drawn[:count]
        self.lines.setGeometry(by_point(geo))
        self.lines.show(bool(found))
        dots = hou.Geometry()
        dots.addAttrib(hou.attribType.Point, "Cd", (1.0, 1.0, 1.0))
        for k, at in enumerate(self.at):
            if at is None:
                continue
            p = dots.createPoint()
            p.setPosition(tuple(float(x) for x in at))
            made = found["made"][k] is not None
            rgb = joint.GIZMO if made else joint.RED
            p.setAttribValue("Cd", tuple(c * (1.0 if k == i - 1 else 0.6) for c in rgb))
        self.dots.setGeometry(dots)
        self.dots.show(any(at is not None for at in self.at))
        self.light(mesh, found)

    def light(self, mesh=None, found=None):
        """the gizmo and the marker under the mouse, lit"""
        k = self.near - 1
        on = 0 <= k < len(self.at) and self.at[k] is not None
        if on:
            if found is None:
                mesh, found = self.pieces()[0], self.joints()
            geo = hou.Geometry()
            joint.markers(geo, mesh, found, -1, cross=False, only=k, flips=joint.flipped(self.node))
            self.lit.setGeometry(geo)
            dot = hou.Geometry()
            dot.createPoint().setPosition(tuple(float(x) for x in self.at[k]))
            self.dot.setGeometry(dot)
        self.lit.show(on)
        self.dot.show(on)

    def outline(self, name, b):
        """a piece's glow: Piece A's and Piece B's color them, so H hides them with the fill; the one under
        the mouse stays"""
        glow = self.glows[name]
        on = b is not None and b >= 0 and (self.filled or name == "hover")
        if on:
            glow.setGeometry(self.edge(b))
        glow.show(on)

    def edge(self, b):
        """piece b's faces alone: a drawable's indices are lost when the fill's colors change"""
        if b not in self.edges:
            prim, shown = self.pieces()[3:]
            geo = hou.Geometry()
            geo.merge(shown)
            geo.deletePrims([geo.prim(int(p)) for p in np.flatnonzero(prim != b)])
            self.edges[b] = geo
        return self.edges[b]

    def handles(self, i):
        """the current joint's handles, as its type has them; none for a joint that is off"""
        if self.drag:  # the handle being dragged is where the mouse puts it
            return
        kind = self.node.evalParm(f"jointtype{i}") if i and self.node.evalParm(f"enable{i}") else None
        for name, (_, kinds, _) in HANDLES.items():
            handle = hou.Handle(self.viewer, name)
            handle.show(kind in kinds)
            if kind in kinds:
                handle.update()

    def hud(self, i, found):
        page = "none"
        if not i:
            values = {"current": "none: N makes one", "piecea": "", "pieceb": "", "moving": ""}
        else:
            name = self.node.evalParm(f"name{i}")
            kind = self.node.evalParm(f"jointtype{i}")
            off = "" if self.node.evalParm(f"enable{i}") else ", off"
            values = {"current": (name or f"Joint {i}") + f", {kind.capitalize()}{off}"}
            for field, empty in (("piecea", "?"), ("pieceb", "World")):
                values[field] = joint.shown(self.node.evalParm(f"{field}{i}")) or empty
            unit = joint.JOINT_UNITS.get(kind)
            limited = unit and self.node.evalParm(f"uselimit{i}")
            lo, hi = self.node.evalParmTuple(f"{unit}limit{i}") if unit else (0.0, 0.0)
            if limited:
                page = "on"
                values["limit"] = f"{lo:g} to {hi:g}" + ("°" if kind == "hinge" else "")
            elif unit:
                page = "off"
            values["moving"] = self.moving(i, kind, found)
        values["limits"] = {"current": page}
        values["fill"] = "shown" if self.filled else "hidden"
        self.viewer.hudInfo(values=values)
        self.viewer.clearPromptMessage()
        asked = PENDING.get(self.node.sessionId())
        why = found["said"][i - 1] if found and 0 < i <= len(found["said"]) else None
        if asked:
            which = "Piece A" if asked.startswith("piecea") else "Piece B"
            self.viewer.setPromptMessage(f"Click a piece: {which} of Joint {asked[6:]}.")
        elif why:
            said = f"Joint {i}: {why}" + ("" if found["made"][i - 1] is not None else " No joint.")
            said += " C puts each end at its piece's center." if self.one_point(i) else ""
            self.viewer.setPromptMessage(said, hou.promptMessageType.Warning)
        elif i and self.one_point(i):
            said = "Anchor B is on Anchor, its handle on the other. C puts each end at its piece's center."
            self.warn(f"Joint {i}: {said}")
        else:
            said = "Click a piece: Piece A. Shift-click: Piece B. Click a joint or its tag: the current one."
            self.viewer.setPromptMessage(said)

    def moving(self, i, kind, found):
        """which piece's range the current joint's gizmo shows, as joint.gizmo() draws it, which F turns"""
        if kind not in ("hinge", "slider"):
            return "only a Hinge or Slider"
        verb = "swings" if kind == "hinge" else "slides"
        row = found["made"][i - 1] if found and 0 < i <= len(found["made"]) else None
        flip = self.node.evalParm(f"zerob{i}")
        if row is not None and row["b"] < 0:
            return f"Piece A {verb} (no Piece B)"
        if row is not None and kind == "hinge" and row["missing"]:
            return f"Piece A {verb}, from where it starts (an anchor at a piece's center)"
        return f"Piece B {verb}, A held" if (flip == (kind == "slider")) else f"Piece A {verb}, B held"

    def one_point(self, i):
        """whether entry i is a Distance whose Anchor B is on its Anchor, as both start, their handles one on
        the other"""
        if self.node.evalParm(f"jointtype{i}") != "distance":
            return False
        return np.allclose(self.node.evalParmTuple(f"anchor{i}"), self.node.evalParmTuple(f"anchorb{i}"))

    def warn(self, text):
        self.viewer.setPromptMessage(text, hou.promptMessageType.Warning)

    def ray(self, ui_event):
        """the mouse ray in the node's own space"""
        origin, direction = ui_event.ray()
        inverse = self.node.creator().worldTransform().inverted()
        return origin * inverse, direction.multiplyAsDir(inverse).normalized()

    def under(self, ui_event):
        """the piece under the mouse, or None"""
        mesh, body, _, _, _ = self.pieces()
        origin, direction = self.ray(ui_event)
        hit, n, uvw = hou.Vector3(), hou.Vector3(), hou.Vector3()
        prim = mesh.intersect(origin, direction, hit, n, uvw)
        if prim < 0:
            return None
        pts = [v.point().number() for v in mesh.prim(prim).vertices()]
        b = int(body[pts[0]]) if pts else -1
        return b if b >= 0 else None

    def screen(self, points):
        """points of the node's space on the viewport, in its pixels, as mapToScreen puts them; nan behind
        the camera"""
        viewport = self.viewer.curViewport()
        to = self.node.creator().worldTransform() * viewport.viewTransform().inverted()
        to = to * viewport.ndcToCameraTransform().inverted() * viewport.viewportToNDCTransform().inverted()
        m = np.array(to.asTupleOfTuples(), np.float64)
        p = np.c_[np.asarray(points, np.float64).reshape(-1, 3), np.ones(len(points))] @ m
        w = np.where(p[:, 3] > 1e-9, p[:, 3], np.nan)
        return p[:, :2] / w[:, None]

    def pick(self, ui_event):
        """the entry whose tag is under the mouse, or whose lines or marker are nearest it, within NEAR
        pixels, from 1; or 0"""
        device = ui_event.device()
        mouse = np.array([device.mouseX(), device.mouseY()], np.float64)
        for k, x0, y0, x1, y1 in reversed(self.tags):  # the last drawn on top
            if x0 <= mouse[0] <= x1 and y0 <= mouse[1] <= y1:
                return k
        best, near = 0, NEAR
        for k, (at, lines) in enumerate(zip(self.at, self.drawn), 1):
            if at is None:
                continue
            for points in [np.asarray([at])] + lines:
                s = self.screen(points)
                a, b = (s[:-1], s[1:]) if len(s) > 1 else (s, s)
                ab = b - a
                t = np.clip(((mouse - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0.0, 1.0)
                d = np.linalg.norm(a + ab * t[:, None] - mouse, axis=1)
                d = d[np.isfinite(d)]
                if len(d) and d.min() < near:
                    best, near = k, float(d.min())
        return best

    def onMouseEvent(self, kwargs):
        ui_event = kwargs["ui_event"]
        reason = ui_event.reason()
        if reason == hou.uiEventReason.Located:
            k = self.pick(ui_event)
            b = None if k else self.under(ui_event)
            if (k, b) != (self.near, self.hover):
                self.near, self.hover = k, b
                self.outline("hover", b)
                self.light()
                self.viewer.curViewport().draw()
            return False
        if reason != hou.uiEventReason.Picked or not ui_event.device().isLeftButton():
            return False
        self.end()
        k = self.pick(ui_event)
        if k:
            with hou.undos.group("NeDO Joint: current joint"):
                joint.choose(self.node, k)
                unfold(self.node, k)
            return True
        b, i = self.under(ui_event), self.current()
        asked = PENDING.pop(self.node.sessionId(), None)
        field = asked or ("pieceb" if ui_event.device().isShiftKey() else "piecea")
        if b is None:
            if field.startswith("pieceb") and (asked or i):  # on nothing: the world
                self.node.parm(field if asked else f"pieceb{i}").set("")
            self.refresh()
            return True
        _, _, ids, _, _ = self.pieces()
        with hou.undos.group("NeDO Joint: " + ("Piece A" if field.startswith("piecea") else "Piece B")):
            if not asked:
                field += str(i or self.add())  # no current joint: a new one
            name(self.node, field, ids[b])
        return True

    def add(self):
        count = self.node.evalParm("joints") + 1
        self.node.parm("joints").set(count)
        joint.choose(self.node, count)
        unfold(self.node, count)
        return count

    def onKeyEvent(self, kwargs):
        key = kwargs["ui_event"].device().keyString().lower()
        i = self.current()
        if key == "n":
            self.end()
            with hou.undos.group("NeDO Joint: new joint"):
                self.add()
            return True
        if key == "c" and i:
            self.end()
            why = joint.put_center(self.node, i)
            if why:
                self.warn(f"Joint {i}: {why}")
            return True
        if key == "l" and i:
            self.end()
            self.limit(i)
            return True
        if key == "h":
            self.filled = not self.filled
            self.refresh()
            return True
        if key == "f" and i and self.node.evalParm(f"jointtype{i}") in ("hinge", "slider"):
            self.end()
            if not self.node.evalParm(f"pieceb{i}").strip():
                self.warn(f"Joint {i}: to the world only Piece A moves.")
                return True
            flip = self.node.parm(f"zerob{i}")
            with hou.undos.group("NeDO Joint: show range of"):
                flip.set(not flip.eval())
            return True
        return False

    def limit(self, i):
        """the current joint's Limit switched, as a click on its toggle does, its callback with it: one undo
        step"""
        kind = self.node.evalParm(f"jointtype{i}")
        if kind not in joint.JOINT_UNITS:
            self.warn(f"Joint {i}: a {kind.capitalize()} has no limit.")
            return
        parm = self.node.parm(f"uselimit{i}")
        with hou.undos.group("NeDO Joint: limit"):
            if not joint.write(parm, 0 if parm.eval() else 1):
                self.warn(f"Joint {i}: its Limit has an expression: L leaves it.")
                return
            joint.limit_on({"node": self.node, "parm_name": parm.name()})

    def onMouseWheelEvent(self, kwargs):
        """the current joint's limits, as joint.widen(), each notch an undo step of its own, as Houdini's own
        states do with the wheel. Without a limit, or during a drag, the wheel is the view's"""
        i = self.current()
        kind = self.node.evalParm(f"jointtype{i}") if i else None
        if self.drag or kind not in joint.JOINT_UNITS or not self.node.evalParm(f"uselimit{i}"):
            return False
        self.end()
        device = kwargs["ui_event"].device()
        with hou.undos.group("NeDO Joint: limit"):
            written = joint.widen(self.node, i, device.mouseWheel(), device.isShiftKey())
        if written is False:
            self.warn(f"Joint {i}: its limit has an expression: the wheel leaves it.")
        return True

    def onStateToHandle(self, kwargs):
        i, name, parms = self.current(), kwargs["handle"], kwargs["parms"]
        if not i:
            return
        source = "anchor" if name == "axis" else name
        for c, v in zip("xyz", self.node.evalParmTuple(f"{source}{i}")):
            parms["t" + c] = v
        if name == "axis":
            for c, v in zip("xyz", self.node.evalParmTuple(f"axis{i}")):
                parms["v" + c] = v
            parms["twist"] = 0.0  # a turn about the axis moves a Hinge's limits, from where they are

    def onBeginHandleToState(self, kwargs):
        i = self.current()
        limits = self.node.evalParmTuple(f"anglelimit{i}") if i else None
        self.drag = {"handle": kwargs["handle"], "limits": limits}
        self.begin("NeDO Joint: " + {"axis": "anchor and axis"}.get(kwargs["handle"], kwargs["handle"]))

    def onHandleToState(self, kwargs):
        """the handle into the current joint's parameters. Nothing raised from here: Houdini would end the
        drag without its end, and its undo block would stay open"""
        try:
            self.moved(kwargs)
        except Exception as e:
            self.warn(f"The handle could not write its parameters: {e}")

    def moved(self, kwargs):
        i, name, parms = self.current(), kwargs["handle"], kwargs["parms"]
        if not i:
            return
        source = "anchor" if name == "axis" else name
        to = [parms["t" + c] for c in "xyz"]
        written = True
        if not np.allclose(to, self.node.evalParmTuple(f"{source}{i}")):  # the arrows moved it
            written = joint.write_tuple(self.node.parmTuple(f"{source}{i}"), to)
        if name == "axis":
            v = np.array([parms["vx"], parms["vy"], parms["vz"]], np.float64)
            if np.linalg.norm(v) > 1e-9:
                written = (
                    joint.write_tuple(self.node.parmTuple(f"axis{i}"), v / np.linalg.norm(v)) and written
                )
            turn = float(parms.get("twist", 0.0))
            hinge = self.node.evalParm(f"jointtype{i}") == "hinge" and self.node.evalParm(f"uselimit{i}")
            if (
                hinge and self.drag and abs(turn) > 1e-9
            ):  # the sector turns with the twist, Min and Max as one
                if self.node.evalParm(f"zerob{i}") and self.node.evalParm(f"pieceb{i}").strip():
                    turn = -turn  # the other piece's range is drawn, which turns the other way
                ends = [e + turn for e in self.drag["limits"]]
                written = joint.write_tuple(self.node.parmTuple(f"anglelimit{i}"), ends) and written
        if not written:
            self.warn(f"Joint {i}: a parameter has an expression: the handle leaves it.")

    def onEndHandleToState(self, kwargs):
        self.end()
        self.drag = None
        self.refresh()

    def onDraw(self, kwargs):
        """the gizmos first, the one under the mouse lit, which the fill then tints and does not hide, the
        pieces filled and outlined over them; the markers, then the tags, on top of all"""
        handle = kwargs["draw_handle"]
        for drawn in (self.lines, self.lit, self.fill, *self.glows.values(), self.dots, self.dot):
            if drawn.visible():
                drawn.draw(handle)
        try:
            self.label(handle)
        except (hou.Error, ValueError, IndexError):
            pass  # a tag that cannot be drawn must not stop the viewer from drawing

    def label(self, handle):
        """each joint's tag, its Name or Joint N, beside its marker: on a box in the scene, on a plane facing
        the camera just past its near clip, so no piece hides it, as large as the text is on the screen;
        made again each draw, as where it is depends on the camera. The current one's text white on a darker
        box, the others' gray, the one under the mouse white on a lighter box"""
        self.tags = []
        if self.node is None or not any(at is not None for at in self.at):
            return
        viewport = self.viewer.curViewport()
        world = self.node.creator().worldTransform()
        boxes = hou.Geometry()
        boxes.addAttrib(hou.attribType.Prim, "Cd", (0.0, 0.0, 0.0))
        boxes.addAttrib(hou.attribType.Prim, "Alpha", TAG_BOX[3])
        texts, i = [], self.current()
        near = 20 * viewport.defaultCamera().clipPlanes()[0]
        found = self.joints() or {"made": []}
        for k, at in enumerate(self.at, 1):
            if at is None:
                continue
            point = hou.Vector3(tuple(float(x) for x in at)) * world
            if (point * viewport.viewTransform().inverted())[2] >= 0.0:
                continue  # behind the camera
            text = self.node.evalParm(f"name{k}") or f"Joint {k}"
            mark = viewport.mapToScreen(point)
            width, height = self.text.size(text)
            w, h = width + 2 * TAG_PAD[0], height + 2 * TAG_PAD[1]
            x0, y0 = mark[0] + TAG_AT[0], mark[1] + TAG_AT[1]
            self.tags.append((k, x0, y0, x0 + w, y0 + h))
            toward, eye = viewport.mapToWorld(mark[0], mark[1])
            plane = eye + toward * near

            def on_plane(x, y):
                direction, origin = viewport.mapToWorld(x, y)
                return origin + direction * ((plane - origin).dot(toward) / direction.dot(toward))

            r = h * 0.3
            corners = (
                (x0 + w - r, y0 + h - r, 0),
                (x0 + r, y0 + h - r, 90),
                (x0 + r, y0 + r, 180),
                (x0 + w - r, y0 + r, 270),
            )
            turns = [(cx, cy, math.radians(a + s)) for cx, cy, a in corners for s in (0, 30, 60, 90)]
            outline = [on_plane(cx + r * math.cos(t), cy + r * math.sin(t)) for cx, cy, t in turns]
            inverse = world.inverted()
            box = boxes.createPolygons([tuple(boxes.createPoints([p * inverse for p in outline]))])[0]
            lit = k == self.near
            box.setAttribValue("Cd", TAG_LIT[:3] if lit else TAG_BOX[:3])
            box.setAttribValue("Alpha", TAG_LIT[3] if lit else 0.8 if k == i else TAG_BOX[3])
            made = k - 1 < len(found["made"]) and found["made"][k - 1] is not None
            rgb = TAG_TEXT if made and not (lit or k == i) else LIT if made else joint.RED
            texts.append(
                {
                    "text": text,
                    "color1": hou.Color(rgb),
                    "origin": hou.drawableTextOrigin.BottomLeft,
                    "translate": hou.Vector3(x0 + TAG_PAD[0], y0 + TAG_PAD[1] - height * 0.1, 0.0),
                }
            )
        self.boxes.setGeometry(boxes)
        self.boxes.draw(handle)
        for params in texts:  # over the boxes
            self.text.draw(handle, params)


def by_point(geo):
    """geo with its primitives' Cd on their points, as a line drawable reads it"""
    out = hou.Geometry()
    promote = hou.sopNodeTypeCategory().nodeVerb("attribpromote")
    promote.setParms({"inname": "Cd", "inclass": 1, "outclass": 2})  # primitive to point
    promote.execute(out, [geo])
    return out


def name(asset, field, piece):
    """a Piece field set to one piece; its anchors stay where they are: C puts them at the pieces' center"""
    asset.parm(field).set(joint.PICKED + piece)


def unfold(asset, i):
    """the entry's folder open in the parameter pane"""
    parm = asset.parm(f"joint{i}")
    if parm is not None and not parm.eval():
        parm.set(1)


def template():
    t = hou.ViewerStateTemplate(STATE, "NeDO Joint", hou.sopNodeTypeCategory())
    t.bindFactory(JointState)
    t.bindIcon("SOP_rbdconstraintproperties")
    for name, (kind, _, settings) in HANDLES.items():
        t.bindHandle(kind, name, settings=settings)
    return t
