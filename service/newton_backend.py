"""The NeDO solver of Newton as a second backend: rigid bodies, cloth and solids in one solve.

newton_neural's SolverNeDO is used as it is. Two things are added in a subclass, without touching its files:
a particle's contact with a shape is damped by the particles' own damping, not by the mean of that and the
shape's, and our penalties (extra.py) are added to its forces before the network sees them.
"""

import contextlib
import re
import threading
import warnings
from collections import Counter

import newton
import numpy as np
import warp as wp
from newton_neural.nedo import SolverNeDO
from nedo_houdini.wire import GRAB_SLOTS, JOINT_TYPES

import extra

wp.set_module_options({"enable_backward": False})

INITIALIZATION = {
    "inertial": "inertia-velocity-only",
    "adaptive": "inertia-adaptive",
    "gravity": "inertia-full",
}
# Self Contact Detector tokens upstream has renamed, as scenes saved before still hold them
OLD_DETECTORS = {"spatial_hashing": "hash_grid"}
# the cloth NeDO trained with: stretch and area stiffness in N/m, bend stiffness. The scales multiply them
TRI_KE, TRI_KA, EDGE_KE = 10.0, 20.0, 1.0e-3
# a held body's spring. Newton's Picking defaults: stiffness for the body's own mass [1/s^2], and damping
# [1/s], taken as the part of the stiffness it is. Our own: HAND times the Brush's Strength [N/m] on top, for
# what the body carries or drives, the pull of that many of the Brush's points on cloth. And the most speed
# of the hand's target [m/s], as upstream's rigid demo page has it: a jump of the pointer throws nothing
PICK_STIFFNESS, PICK_DAMPING, HAND, PULL_SPEED = 500.0, 45.0, 10.0, 5.0
# the most a hand pulls. Newton's Picking speeds its body up by 5 g at most; ours pulls what the body
# carries or drives too, so the most is that for every piece together [m/s^2]: pulled further, a hand
# pulls no harder, and what is stuck stays whole. Our own way to it, a spring softer the longer it is
PICK_MOST = 5.0 * 9.81
# the solver keeps a drive's stiffness as it is built and lets the one of a later step be no more: a hand's is
# built with this, more than any hand's [N/m]
HAND_MOST = 1.0e12
# Newton's warnings the node shows in plain words, by what they say, {} the first number in it; the others as
# they are, but those it does not show at all. Two joints on one pair of pieces, or from one piece to the world,
# are a door on two hinges: the solver adds them up, measured to hold
PLAIN = {
    "Inertia validation corrected": "Newton corrected the mass or inertia of {} rigid pieces it found "
    "invalid, as it does for an open, a very small or a thin one.",
}
QUIET = ("another joint already connects these bodies",)
# float32 keeps 24 bits: a coordinate is off by up to 2^-24 of its size, and each of Houdini's transforms (a
# matrix product and a translation) adds a few such steps. Our own constant: 1e-5, some 80 of them, takes
# several transforms with room and is a micrometre on a piece 10 cm from the origin. A point within that part
# of the largest coordinate of a point or a line is on it
ON = 1e-5


@wp.kernel
def _place(ids: wp.array[wp.int32], targets: wp.array[wp.vec3], q: wp.array[wp.vec3], qd: wp.array[wp.vec3]):
    """pinned particles at their targets, at rest: they are moved, not solved"""
    row = wp.tid()
    q[ids[row]] = targets[row]
    qd[ids[row]] = wp.vec3(0.0)


@wp.kernel
def _carry(ids: wp.array[wp.int32], poses: wp.array[wp.transform], body_q: wp.array[wp.transform]):
    """the anchors where their pins take them: kinematic bodies, which the solver does not move"""
    i = wp.tid()
    body_q[ids[i]] = poses[i]


@wp.kernel
def _most(rigid: wp.array[wp.int32], soft: wp.array[wp.int32], most: wp.array[wp.int32]):
    """the most contacts a step of the frame found, between shapes and of particles on shapes"""
    most[0] = wp.max(most[0], rigid[0])
    most[1] = wp.max(most[1], soft[0])


@wp.kernel
def _subtract(gradient: wp.array[wp.vec3], forces: wp.array[wp.vec3]):
    i = wp.tid()
    forces[i] = forces[i] - gradient[i]


@wp.kernel
def _wind(
    wind: wp.array[wp.vec3],
    pull: float,
    dt: float,
    gravity: wp.array[wp.vec3],
    mass: wp.array[float],
    qd: wp.array[wp.vec3],
    f: wp.array[wp.vec3],
):
    """extra.py's _wind as the external force upstream puts in the step's inertial target: over the step a
    particle's velocity, gravity's change in it, goes the part pull of its way to the wind's"""
    i = wp.tid()
    if wp.length_sq(wind[0]) > 0.0:
        f[i] = f[i] + mass[i] * pull * (wind[0] - qd[i] - gravity[0] * dt) / dt


class Solver(SolverNeDO):
    extra = None  # called with the solver and the iterate, adds to particle_forces
    particle_shape = None  # per shape, the stiffness and damping a particle meets on it

    def _soft_contact_inputs(self, state_in, state_out, contacts, dt):
        # upstream takes the mean of the particles' and the shape's own, which are right between bodies: a heavy
        # body's stiffness and damping tear cloth
        own = (self.model.shape_material_ke, self.model.shape_material_kd)
        inputs = super()._soft_contact_inputs(state_in, state_out, contacts, dt)
        return [next((b for a, b in zip(own, self.particle_shape) if x is a), x) for x in inputs]

    def _evaluate_contact_forces(self, state_in, state_out, contacts, dt):
        super()._evaluate_contact_forces(state_in, state_out, contacts, dt)
        if self.extra is not None:
            self.extra(self, state_in)


class Extra:
    """extra.py's penalties on Newton's arrays. Its kernels write gradients; the solver wants forces"""

    def __init__(self, model, stitches, attachments, pressure, grab):
        self.count = model.particle_count
        self.gradient = wp.zeros(self.count, dtype=wp.vec3)
        self.values = wp.empty(0, dtype=float)
        self.stitches, self.attachments, self.pressure = stitches, attachments, pressure
        self.grab = grab
        if pressure is not None:
            self.volume = wp.zeros(len(pressure[2]), dtype=float)

    def __call__(self, solver, state):
        x, g, v = state.particle_q, self.gradient, self.values
        g.zero_()
        (rows, ratios, k), (ids, targets, att_k) = self.stitches, self.attachments
        if len(rows) or len(ids):
            wp.launch(
                extra._stitch_rows, max(len(rows), len(ids)), [x, rows, ratios, k, ids, targets, att_k, v, g]
            )
        if self.pressure is not None:
            tris, group, target, k = self.pressure
            self.volume.zero_()
            wp.launch(extra._volume, len(tris), [x, tris, group, self.volume])
            wp.launch(extra._pressure, len(tris), [x, tris, group, self.volume, target, k, v, g])
        ids, targets, k = self.grab
        wp.launch(extra._grab, len(ids), [x, ids, targets, k, v, g])
        wp.launch(_subtract, self.count, [g, solver.particle_forces])


def rotate(q, p):
    """p turned by the quaternions q (x, y, z, w), row by row"""
    u, w = q[:, :3], q[:, 3:]
    t = 2.0 * np.cross(u, p)
    return p + w * t + np.cross(u, t)


def joint_kind(sides, size):
    """the joint the pins of a piece make, as their points and their targets lie: ("ball", None) at one
    point, ("revolute", axis) about one line, ("fixed", None) otherwise; the side that holds more wins, as
    points fanning out on either side hold more. Within ON times size, the largest coordinate of the piece and
    the targets, of a point or a line is on it"""
    found = []
    for p in sides:
        off = np.asarray(p, np.float64) - np.mean(p, 0)
        axis = np.linalg.svd(off)[2][0]
        if np.linalg.norm(off, axis=1).max() <= ON * size:
            found.append((0, "ball", None))
        elif np.linalg.norm(off - np.outer(off @ axis, axis), axis=1).max() <= ON * size:
            found.append((1, "revolute", axis))
        else:
            found.append((2, "fixed", None))
    return max(found, key=lambda f: f[0])[1:]


def rigid_motion(p, v, w, com):
    """a piece's start motion from its points p and their velocities v: its velocity at its center of mass com
    and its spin, and whether v is off a rigid motion by more than 1% of its size. With w
    the spin, as an RBD piece carries it, the mean of v is the velocity at the points' mean, whether v has the
    spin in it, as on an unpacked piece, or not; without, both are the least squares fit to v, which a rigid
    motion meets exactly"""
    p, v = np.asarray(p, np.float64), np.asarray(v, np.float64)
    r, at = p - p.mean(0), v.mean(0)  # the velocity at the points' mean, as w x r sums to 0 over them
    size, off = np.sqrt((v * v).sum(1).mean()), False  # still points are a rigid motion: 0 is not above 0
    if w is None:  # v - at = w x r for every point, linear in w: its columns are the axes crossed with r
        turns = np.stack([np.cross(axis, r) for axis in np.eye(3)], -1)
        w = np.linalg.lstsq(turns.reshape(-1, 3), (v - at).ravel(), rcond=None)[0]
        off = np.sqrt(((v - at - np.cross(w, r)) ** 2).sum(1).mean()) > 0.01 * size  # our own measure
    w = np.asarray(w, np.float64)
    return (at + np.cross(w, np.asarray(com, np.float64) - p.mean(0)), w), bool(off)


@contextlib.contextmanager
def noted(lines):
    """the Python warnings of the block, Newton's among them, to the log, and those for the user (UserWarning)
    to lines: one line each, with a count when it came more than once"""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        yield
    for w in caught:
        print(f"{w.category.__name__}: {w.message}", flush=True)
    found = Counter(
        next(
            (plain.format(*re.findall(r"\d+", t)) for said, plain in PLAIN.items() if said in t),
            f"Newton: {t}",
        )
        for t in (str(w.message).splitlines()[0] for w in caught if issubclass(w.category, UserWarning))
        if not any(q in t for q in QUIET)
    )
    for t, n in found.items():
        lines.append(t + (f" ({n} times)" if n > 1 else ""))


def material(ke, kd, mu, density, margin):
    """a shape's contact stiffness, damping and friction, its density, and the margin it keeps"""
    cfg = newton.ModelBuilder.ShapeConfig()
    cfg.ke, cfg.kd, cfg.mu, cfg.density, cfg.margin = float(ke), float(kd), float(mu), float(density), margin
    return cfg


def at(p):
    """a frame at the point p, in the world's axes"""
    return wp.transform(wp.vec3(*p.tolist()), wp.quat_identity())


def per_tet(m, name, count, default):
    return np.asarray(m[name], np.float64) if name in m else np.full(count, default)


class Session:
    """one node's simulation; frame k is k frames after the start frame"""

    def __init__(self, m, Canceled):
        self.cancel, self.Canceled = threading.Event(), Canceled
        self.deterministic, self.joint_config = False, None
        self.notes = []  # what Newton warned of as the session was made, shown with every frame
        with noted(self.notes):
            self.build(m)

    def build(self, m):
        """the model stage by stage, in the order Newton numbers its particles, bodies and joints: particles,
        rigid pieces and their anchors, joints, constraint rows, ground and collider; then the solver, the
        penalties and the recorded step"""
        s = m["settings"]
        self.substeps = int(s["substeps"])
        self.dt = 1.0 / (s["fps"] * self.substeps)
        self.pos0 = np.asarray(m["positions"], np.float32)
        # a point's body, or -1
        self.rigid = np.asarray(m.get("rigid", np.full(len(self.pos0), -1)), np.int64)
        rest = np.asarray(m.get("rest", self.pos0), np.float32)
        radius = float(s["body_contact_radius"])
        builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, -float(s["gravity"]), 0.0))
        # shapes look for each other within the Query Radius, as particles do: Newton's 0.1 m pairs up
        # every piece of a small mechanism
        builder.rigid_gap = float(s["query_radius"])
        self.particle = self.add_particles(builder, m, s, rest, radius)
        # a point in no face and no tetrahedron is not simulated: pins and rows on one are left out
        stray = (self.particle < 0) & (self.rigid < 0)
        pins, att_ids = np.asarray(m["pin_ids"], np.int64), np.asarray(m["attachment_ids"], np.int64)
        self.pins, self.pin_rows = pins, np.flatnonzero(self.particle[pins] >= 0)
        self.pin_ids = self.particle[pins[self.pin_rows]]
        for i in self.pin_ids.tolist():  # moved, not solved
            builder.particle_flags[i] = int(builder.particle_flags[i]) & ~int(newton.ParticleFlags.ACTIVE)
        joined = self.joint_rows(m)
        # the points that hold pieces to their anchors: the hard pins on pieces, then the attachments on them,
        # which on a piece hold as hard pins, to their own targets
        self.ball_rows = np.flatnonzero(self.rigid[pins] >= 0)
        self.held_rows = np.flatnonzero(self.rigid[att_ids] >= 0)
        held = np.concatenate([pins[self.ball_rows], att_ids[self.held_rows]])
        balls0 = self.anchored(m["pins"], m["attachments"], np.empty((len(held), 3), np.float32))
        if len(self.held_rows):
            self.notes.append(
                f"{len(self.held_rows)} soft pins or attachments are on rigid pieces: there they hold hard, as "
                "pins, and their Stiffness is not used. Joint Stiffness holds them."
            )
        self.body_count = self.add_pieces(builder, m, radius)
        self.anchors, anchor_ids = self.add_anchors(builder, held, balls0)
        drives = self.add_joints(builder, m, joined)
        hands = np.array([self.add_hand(builder, b) for b in range(self.body_count)], np.int64)
        lengths, astray = self.add_rows(builder, m, stray)
        astray += int(stray[pins].sum()) + int(stray[att_ids].sum())
        if astray:
            self.notes.append(
                f"{astray} pins or constraint rows are on points in no face or tetrahedron and were left "
                "out: only the points of faces and tetrahedra are simulated."
            )
        body0 = self.add_static(builder, m, s, radius)
        builder.color()
        self.model = model = builder.finalize()
        if lengths:  # add_spring takes the length the two points start at, a row has its own
            model.spring_rest_length.assign(np.asarray(lengths, np.float32))
        self.com = model.body_com.numpy()  # in the body's frame
        self.solver = self.make_solver(model, s)
        self.state, self.other, self.control = model.state(), model.state(), model.control()
        # the box Newton looks for contact with a shape in: the collider's is moved along with its points
        self.bounds = [
            (a, a.numpy()) for a in (model.shape_collision_aabb_lower, model.shape_collision_aabb_upper)
        ]
        self.pin_targets = wp.zeros(len(self.pin_ids), dtype=wp.vec3)
        self.pin_ids_wp = wp.array(self.pin_ids, dtype=wp.int32)
        self.anchor_ids = wp.array(anchor_ids, dtype=wp.int32)
        self.anchor_q = wp.array(model.body_q.numpy()[anchor_ids], dtype=wp.transform)
        # the driven rows, as (their place among the frame's targets, their joint), and where their targets
        # are among the joints' coordinates, set each frame as upstream's grasp does
        self.drives = drives
        if drives or len(hands):
            self.target_q = self.control.joint_target_q.numpy()
        if drives:
            self.drive_q = model.joint_target_q_start.numpy()[[j for _, j in drives]]
        self.enabled = model.joint_enabled.numpy() if model.joint_count else None
        # the hands: each piece's joint, where its three targets and its three gains are among the joints',
        # the joints' frames on the pieces, the gains, which pieces are held and where their targets are
        self.hands = hands
        self.hand_q = model.joint_target_q_start.numpy()[hands][:, None] + np.arange(3)
        self.hand_dof = model.joint_qd_start.numpy()[hands][:, None] + np.arange(3)
        self.hand_at = model.joint_X_c.numpy() if len(hands) else None
        self.hand_gains = [a.numpy() for a in (model.joint_target_ke, model.joint_target_kd)]
        if len(hands):
            self.hand_gains[0][self.hand_dof] = 0.0
            model.joint_target_ke.assign(self.hand_gains[0])
        self.handed, self.hand_to = np.zeros(len(hands), bool), np.zeros((len(hands), 3), np.float32)
        self.mass = model.body_mass.numpy()[: len(hands)] if len(hands) else None
        # the points a hand holds: slots written in place, which the recorded step reads
        self.grab = tuple(wp.zeros(GRAB_SLOTS, dtype=t) for t in (wp.int64, wp.vec3, float))
        stitches, (self.att_rows, attachments), pressure = self.penalties(m, rest)
        self.att_targets = attachments[1]
        # the wind, written in place, and how much of its way to it a point goes in a step; without particles
        # there is nothing it moves
        self.wind = wp.zeros(1, dtype=wp.vec3)
        self.pull = extra.wind_pull(s.get("wind_drag", 0.0), self.dt) if model.particle_count else 0.0
        if model.particle_count:
            self.solver.extra = Extra(model, stitches, attachments, pressure, self.grab)
        self.frames = {}
        pins0 = np.asarray(m["pins"], np.float32)[self.pin_rows]
        att0 = np.asarray(m["attachments"], np.float32).reshape(-1, 3)[self.att_rows]
        self.keep(0, body=body0, pins=pins0, att=att0, balls=balls0)
        self.pin_targets.assign(pins0)
        if len(self.att_rows):
            self.att_targets.assign(att0)
        self.record()
        self.restore(0)

    def add_particles(self, builder, m, s, rest, radius):
        """the points the solver moves as particles, and each point's particle or -1: the cloth's, then the
        solids', group by group. A group is the solids of about one stiffness and density (node.scale_groups),
        each an object of its own, which upstream scales on its own (NeDODeformable's scale_by "object")"""
        count, zero, turn = len(self.pos0), wp.vec3(0.0), wp.quat_identity()
        tris = np.asarray(m.get("triangles", ()), np.int64).reshape(-1, 3)
        tets = np.asarray(m.get("tets", ()), np.int64).reshape(-1, 4)
        particle = np.full(count, -1, np.int64)
        group = np.asarray(m.get("groups", np.zeros(count)), np.int64)
        cloth_pts, solid_pts = np.unique(tris), np.unique(tets)
        solid_pts = solid_pts[np.argsort(group[solid_pts], kind="stable")]
        particle[cloth_pts] = np.arange(len(cloth_pts))
        particle[solid_pts] = len(cloth_pts) + np.arange(len(solid_pts))
        if len(cloth_pts):
            builder.add_cloth_mesh(
                pos=zero,
                rot=turn,
                scale=1.0,
                vel=zero,
                vertices=rest[cloth_pts],
                indices=particle[tris].ravel(),
                density=float(s["density"]),
                tri_ke=TRI_KE,
                tri_ka=TRI_KA,
                tri_kd=0.0,
                edge_ke=EDGE_KE,
                edge_kd=0.0,
                particle_radius=radius,
            )
            self.vary_cloth(builder, m, rest, tris, cloth_pts, particle[tris])
        if len(solid_pts):
            young = float(s["young_modulus"]) * per_tet(m, "tet_stiffness_scale", len(tets), 1.0)
            nu = float(s["poisson_ratio"])
            mu, lam = young / (2 * (1 + nu)), young * nu / ((1 + nu) * (1 - 2 * nu))
            lam = lam + mu if s["lame_shift"] else lam
            first = len(builder.particle_q)
            for g in np.unique(group[solid_pts]).tolist():
                pts, own = solid_pts[group[solid_pts] == g], group[tets[:, 0]] == g
                builder.add_soft_mesh(
                    pos=zero,
                    rot=turn,
                    scale=1.0,
                    vel=zero,
                    vertices=rest[pts],
                    indices=(particle[tets[own]] - particle[pts[0]]).ravel(),
                    density=1.0,
                    k_mu=mu[own],
                    k_lambda=lam[own],
                    k_damp=0.0,
                    particle_radius=radius,
                )
            a, b, c, d = rest[tets.T].astype(np.float64)
            volume = np.abs(np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a)) / 6
            density = per_tet(m, "tet_density", len(tets), float(s["tet_density"]))
            mass = np.bincount((particle[tets] - len(cloth_pts)).ravel(), np.repeat(volume * density / 4, 4))
            builder.particle_mass[first:] = mass.tolist()
        moved = np.flatnonzero(particle >= 0)
        vel0 = np.asarray(m.get("velocity", np.zeros_like(self.pos0)), np.float32)
        # built at rest, started where it is
        for name, values in (("particle_q", self.pos0), ("particle_qd", vel0)):
            getattr(builder, name)[:] = [
                tuple(v) for v in values[moved][np.argsort(particle[moved])].tolist()
            ]
        return particle

    def add_pieces(self, builder, m, radius):
        """a body per rigid piece, its frame the world's at the start, its shape the piece's own mesh, and its
        start motion; how many. Each is a link: its joint to the world is its hand's (add_hand), in place of
        add_body's free joint, which would be a second one"""
        pos0, rigid, dt = self.pos0, self.rigid, self.dt
        vel0 = np.asarray(m.get("velocity", np.zeros_like(pos0)), np.float32)
        faces = np.asarray(m.get("rigid_faces", ()), np.int64).reshape(-1, 3)
        body_count = int(rigid.max()) + 1 if len(rigid) else 0
        local = np.full(len(rigid), -1, np.int64)
        spin0 = np.asarray(m["angular_velocity"], np.float64) if "angular_velocity" in m else None
        not_rigid = 0  # pieces whose points' v is not a rigid motion
        for b in range(body_count):
            pts = np.flatnonzero(rigid == b)
            local[pts] = np.arange(len(pts))
            mesh = newton.Mesh(pos0[pts], local[faces[rigid[faces[:, 0]] == b]].ravel().astype(np.int32))
            body = builder.add_link(xform=at(np.zeros(3)))
            cfg = material(0.0, 0.0, m["rigid_friction"][b], m["rigid_density"][b], radius)
            shape = builder.add_shape_mesh(body, mesh=mesh, cfg=cfg)
            # 2 m/dt^2: upstream's mean with the ground's small ke is about m/dt^2 a contact point, the mass
            # on a spring of period 2 pi dt; two bodies meet the mean of their two. Undamped, as upstream's
            mass = builder.body_mass[body]
            builder.shape_material_ke[shape] = 2.0 * mass / (dt * dt)
            spin = None if spin0 is None else spin0[pts].mean(0)
            (v, w), off = rigid_motion(pos0[pts], vel0[pts], spin, builder.body_com[body])
            builder.body_qd[body] = (*v.tolist(), *w.tolist())
            not_rigid += off
        if not_rigid:
            self.notes.append(
                f"The v of {not_rigid} rigid pieces' points is not the motion of a rigid piece: each starts "
                "with the motion closest to it."
            )
        return body_count

    def add_anchors(self, builder, held, balls0):
        """an anchor per piece the points held are on, after the pieces: a kinematic body, which the solver
        does not move, put where the targets of those points take it step by step (balls0 at the start). Its
        frame is the world's at the start. The points of a piece are one joint to its anchor, the parent a
        kinematic body has to be, of the kind where they lie (joint_kind), its frames at the means of the
        targets and of the points. The anchor's free joint and the piece's joint are an articulation, as
        add_body's. Per anchor: its rows among held and whether its pins turn it, not at one point; and the
        anchors' bodies"""
        on, anchors, ids = self.rigid[held], [], []
        for b in sorted(set(on.tolist())):
            a = builder.add_link(xform=at(np.zeros(3)), is_kinematic=True)
            p, c = balls0[on == b].astype(np.float64), self.pos0[held[on == b]].astype(np.float64)
            kind, axis = joint_kind((c, p), np.abs(np.concatenate([p, c, self.pos0[self.rigid == b]])).max())
            ends = {"parent_xform": at(p.mean(0)), "child_xform": at(c.mean(0))}
            free = builder.add_joint_free(a)
            if kind == "ball":
                builder.add_joint_ball(a, b, **ends)
            elif kind == "revolute":
                builder.add_joint_revolute(a, b, axis=wp.vec3(*axis.tolist()), **ends)
            else:
                builder.add_joint_fixed(a, b, **ends)
            builder.add_articulation([free, free + 1])
            anchors.append((np.flatnonzero(on == b), kind != "ball"))
            ids.append(a)
        return anchors, np.asarray(ids, np.int64)

    def add_rows(self, builder, m, stray):
        """the constraint rows on the bodies, a point at its place in the body's frame: a stitch from a
        particle to a body is an attachment to the body's point, which has no length upstream, and a distance
        row (Glue, Struts) holds the particle where it starts; between two particles a distance row is
        upstream's spring. Stitch, glue and strut rows between two pieces or on one are left out, with a
        warning: pieces are joined by Joint rows and do not deform. The springs' lengths, and how many rows
        were on points not simulated"""
        pos0, rigid, particle = self.pos0, self.rigid, self.particle

        def attach(p, body, point, ke):
            builder.add_attachment_particle_body(
                int(particle[p]), int(body), body_point=wp.vec3(*point.tolist()), stiffness=float(ke)
            )

        # stitch, glue and strut rows between two pieces, on one, on no point; stitches to a place not of one
        between = same = astray = loose = 0
        rows = np.asarray(m.get("stitches", ()), np.int64).reshape(-1, 3)
        for (i, j, k), r, ke in zip(rows.tolist(), m.get("stitch_ratios", ()), m.get("stitch_stiffness", ())):
            on = pos0[j] + r * (pos0[k] - pos0[j])  # the place i is stitched to
            a, b = rigid[i], rigid[j] if r == 0 or rigid[j] == rigid[k] else -1
            if stray[i] or stray[j] or (r != 0 and stray[k]):
                astray += 1
            elif a >= 0 and b >= 0:
                between += a != b
                same += a == b
            elif b >= 0 and particle[i] >= 0:
                attach(i, b, on, ke)
            elif a >= 0 and r == 0 and particle[j] >= 0:
                attach(j, a, pos0[i], ke)
            elif a >= 0 or rigid[j] >= 0 or rigid[k] >= 0:  # a place between a piece and another point
                loose += 1
        pairs = np.asarray(m.get("distance_pairs", ()), np.int64).reshape(-1, 2)
        glued, lengths = (
            Counter(),
            [],
        )  # per particle and body, the stiffness of its rows; the springs' lengths
        given = zip(pairs.tolist(), m.get("distance_stiffness", ()), m.get("distance_rest", ()))
        for (i, j), ke, length in given:
            a, b = rigid[i], rigid[j]
            if stray[i] or stray[j]:
                astray += 1
            elif a >= 0 and b >= 0:
                between += a != b
                same += a == b
            elif max(a, b) >= 0:
                p, q = (i, j) if b >= 0 else (j, i)  # the particle, the body's point
                glued[int(p), int(rigid[q])] += ke
            else:  # between two particles: upstream's spring, undamped as extra.py's distance row
                builder.add_spring(int(particle[i]), int(particle[j]), float(ke), 0.0, 0.0)
                lengths.append(length)
        if between:
            self.notes.append(
                f"{between} Stitch, Glue or Struts rows between two rigid pieces were left out. "
                "Join rigid pieces with NeDO Joint."
            )
        if same:
            self.notes.append(
                f"{same} Stitch, Glue or Struts rows have both ends on one rigid piece and were left out: "
                "a rigid piece does not deform."
            )
        if loose:
            self.notes.append(
                f"{loose} nedo_stitch primitives with a rigid piece among their points tie to a place "
                "between two points not of one rigid piece, and were left out."
            )
        # a distance row from a particle to a body holds the particle where it starts in the body's frame, its
        # length not used: one attachment per particle and body, the stiffnesses of its rows added, as springs
        # side by side
        for (p, b), ke in glued.items():
            attach(p, b, pos0[p], ke)
        return lengths, astray

    def add_static(self, builder, m, s, radius):
        """what does not move by itself: the ground, and the collider, whose points are set step by step; the
        collider's points at the start"""
        static = material(s["body_contact_stiffness"], 0.0, s["friction"], 1000.0, radius)
        if s.get("ground") is not None:
            builder.add_ground_plane(height=float(s["ground"]), cfg=static)
        body0 = np.asarray(m["body"], np.float32).reshape(-1, 3)
        self.collider = None
        if len(body0):
            self.collider = newton.Mesh(body0, np.asarray(m["body_faces"], np.int32).ravel())
            self.collider_shape = builder.add_shape_mesh(-1, mesh=self.collider, cfg=static)
        return body0

    def make_solver(self, model, s):
        """SolverNeDO on the model, with its collision pipeline and the contact a particle meets on a shape"""
        model.soft_contact_ke, model.soft_contact_kd = float(s["body_contact_stiffness"]), 0.0
        model.soft_contact_mu = float(s["friction"])
        # the truncation lets nothing move further in a time step than a part of how far contact is looked for,
        # so that is the Query Radius, as it is for the other backend, and not the contact distance
        margin, reach = float(s["cloth_contact_radius"]), float(s["query_radius"])
        # Full Surface Contact: cloth and solids meet shapes with their edges and faces too, not their points
        # alone, or a box's edge comes through between the points of a coarse cloth; and the truncation that
        # keeps them outside. Off as in upstream's examples: against a mesh it takes most of a step
        whole = bool(s["full_surface"]) and model.particle_count > 0 and model.shape_count > 0
        pipeline = None
        self.most = wp.zeros(2, dtype=wp.int32)  # the most contacts a step of the frame found (left_out)
        if model.shape_count:
            pipeline = newton.CollisionPipeline(
                model,
                soft_contact_gap=reach,
                enable_rigid_soft_full_surface_contact=whole,
            )
        solver = Solver(
            model,
            iterations=int(s["iterations"]),
            initialization=INITIALIZATION[s["initialization"]],
            friction_epsilon=float(s["friction_eps"]),
            dat_conservative_bound_relaxation=float(s["dat_gamma"]),
            particle_enable_self_contact=model.particle_count > 0,
            # Self Contact Detector: upstream's grid reads the triangles, so solids alone keep the BVH
            particle_self_contact_detector=OLD_DETECTORS.get(
                s["self_contact_detector"], s["self_contact_detector"]
            )
            if model.tri_count
            else "bvh",
            particle_self_contact_margin=margin,
            particle_self_contact_gap=max(reach - margin, margin),
            particle_topological_contact_filter_threshold=int(s["filter_rings"]),
            particle_rest_shape_contact_exclusion_radius=float(s["rest_exclusion_radius"]),
            particle_edge_parallel_epsilon=float(s["edge_eps"]),
            rigid_soft_enable_dat=whole,
            collision_pipeline=pipeline,
            # Joint Stiffness, of every joint's position and of its turn alike, as upstream's defaults are
            rigid_joint_linear_ke=float(s["joint_stiffness"]),
            rigid_joint_angular_ke=float(s["joint_stiffness"]),
            # Joint Damping, both alike as well: upstream's 0 by default, N s/m and N m s per radian
            rigid_joint_linear_kd=float(s["joint_damping"]),
            rigid_joint_angular_kd=float(s["joint_damping"]),
            # the networks in IEEE float32, which upstream checks them against on the first step: its TF32
            # default fails that on pins and penalties (0.0506 against 2e-2); it costs a twentieth to an
            # eighth more a frame here.
            # Compile Network: compiled, as upstream runs it, a fifth less of a frame, seconds more a start
            precision="fp32",
            compile=bool(s["compile_network"]),
        )
        # a particle on a shape: the Collider Stiffness, on a body as on the collider, and undamped. One that
        # grows with the body's mass throws cloth off a heavy body; the truncation keeps the two apart
        ke = np.full(max(model.shape_count, 1), model.soft_contact_ke, np.float32)
        solver.particle_shape = (wp.array(ke, dtype=float), wp.zeros(len(ke), dtype=float))
        return solver

    def record(self):
        """a step from Python is some two hundred GPU calls: recorded once as a CUDA graph and played back, as
        upstream's examples do. The step before it compiles and allocates, which a recording cannot"""
        self.step()
        with wp.ScopedCapture() as capture:
            self.step()
        self.graph = capture.graph

    def step(self):
        """one time step, from the pin targets, the anchors' poses, the attachment targets and the collider's
        points as they are"""
        if len(self.pin_ids):
            inputs = [self.pin_ids_wp, self.pin_targets, self.state.particle_q, self.state.particle_qd]
            wp.launch(_place, len(self.pin_ids), inputs)
        if len(self.anchors):
            wp.launch(_carry, len(self.anchors), [self.anchor_ids, self.anchor_q, self.state.body_q])
        if self.collider is not None:
            self.collider.mesh.refit()
        self.state.clear_forces()
        if self.pull:
            m, st = self.model, self.state
            inputs = [self.wind, self.pull, self.dt, m.gravity, m.particle_mass, st.particle_qd]
            wp.launch(_wind, m.particle_count, [*inputs, st.particle_f])
        self.solver.step(self.state, self.other, self.control, None, self.dt)
        if self.solver.contacts is not None:
            found = self.solver.contacts
            wp.launch(_most, 1, [found.rigid_contact_count, found.soft_contact_count, self.most])
        self.state.assign(self.other)  # back into the arrays the recording reads

    def joint_rows(self, m):
        """the Joint rows that can be made, as (row, child, parent): the piece of the row's first point, Piece
        A, and that of its second, Piece B, or the world (-1) where it has none. The others are left out, with
        a warning"""
        rigid = self.rigid
        a = np.asarray(m.get("joint_points", ()), np.int64)
        b = np.asarray(m.get("joint_target", ()), np.int64)
        kind = np.asarray(m.get("joint_type", ()), np.int64)
        axis = np.asarray(m.get("joint_axis", ()), np.float64).reshape(-1, 3)
        joined, loose, same, flat = [], 0, 0, 0
        for row, (p, q) in enumerate(zip(a.tolist(), b.tolist())):
            child, parent = int(rigid[p]), int(rigid[q]) if q >= 0 else -1
            if child < 0 or (q >= 0 and parent < 0):
                loose += 1
            elif child == parent:
                same += 1
            elif JOINT_TYPES[kind[row]] in ("hinge", "slider") and np.linalg.norm(axis[row]) < 1e-9:
                flat += 1
            else:
                joined.append((row, child, parent))
        if loose:
            self.notes.append(f"{loose} Joint rows have a point not on a rigid piece and were left out.")
        if same:
            self.notes.append(
                f"{same} Joint rows have Piece A and Piece B on one rigid piece and were left out. "
                "The points of one nedo_piece id are one piece wherever they lie: "
                "copies made after a NeDO Rigid share it."
            )
        if flat:
            self.notes.append(f"{flat} Hinge or Slider Joint rows have no axis and were left out.")
        return joined

    def add_joints(self, builder, m, joined):
        """a joint per Joint row, the parent Piece B or the world, the child Piece A. The bodies' frames are
        the world's at the start, so a joint's frames are its anchor in both: Ball, Hinge and Slider at the
        row's anchor, a Weld at the child's center of mass, a Distance from the anchor on A to anchor2 on B or
        in the world, as long as they are apart at the start or between the limits. The start pose is Newton's
        0, from which the row's limits and drive target count as they are. A joint to the world keeps the
        ground and the collider: it filters nothing, whatever Collide is. It is an articulation of its own, as
        add_body's free joint is, so that joints between pieces may have its piece as a child. The driven
        rows, as (their place among the frame's targets, their joint)"""
        kind = np.asarray(m.get("joint_type", ()), np.int64)
        axis = np.asarray(m.get("joint_axis", ()), np.float64).reshape(-1, 3)
        limited, limits = np.asarray(m.get("joint_limit", ()), bool), np.asarray(m.get("joint_limits", ()))
        driven, gains = np.asarray(m.get("joint_drive", ()), bool), np.asarray(m.get("joint_gains", ()))
        collide = np.asarray(m.get("joint_collide", ()), bool)
        enabled = np.asarray(m.get("joint_enabled", np.ones(len(kind))), bool)
        anchor = np.asarray(m.get("joint_anchor", ()), np.float64).reshape(-1, 3)
        anchor2 = np.asarray(m.get("joint_anchor2", np.zeros((len(kind), 3))), np.float64).reshape(-1, 3)
        stop = float(m["settings"]["joint_stiffness"])  # a limit's stop, as hard as the joint itself
        slot = np.cumsum(driven) - 1  # a driven row's place among the frame's targets
        drives, made, unused = [], [], 0
        for row, child, parent in joined:
            name = JOINT_TYPES[kind[row]]
            ends = {"parent_xform": at(anchor[row]), "child_xform": at(anchor[row])}
            ends.update(collision_filter_parent=parent >= 0 and not collide[row], enabled=bool(enabled[row]))
            extra, moves = {}, name in ("hinge", "slider")
            if limited[row] and moves:
                lo, hi = limits[row]
                extra.update(limit_lower=float(lo), limit_upper=float(hi), limit_ke=stop)
            if driven[row] and moves:
                extra.update(target_ke=float(gains[row, 0]), target_kd=float(gains[row, 1]))
            unused += bool(limited[row] and name in ("ball", "weld")) + bool(driven[row] and not moves)
            if moves:
                add = builder.add_joint_revolute if name == "hinge" else builder.add_joint_prismatic
                unit = axis[row] / np.linalg.norm(axis[row])
                j = add(parent, child, axis=wp.vec3(*unit.tolist()), **ends, **extra)
                if driven[row]:
                    drives.append((int(slot[row]), j))
            elif name == "ball":
                j = builder.add_joint_ball(parent, child, **ends)
            elif name == "weld":
                center = np.array([*builder.body_com[child]], np.float64)
                ends.update(parent_xform=at(center), child_xform=at(center))
                j = builder.add_joint_fixed(parent, child, **ends)
            else:
                d = float(np.linalg.norm(anchor[row] - anchor2[row]))
                lo, hi = (float(limits[row, 0]), float(limits[row, 1])) if limited[row] else (d, d)
                ends["parent_xform"] = at(anchor2[row])
                j = builder.add_joint_distance(parent, child, **ends, min_distance=lo, max_distance=hi)
            made.append((row, j))
            if parent < 0:
                builder.add_articulation([j])
        self.joint_of = np.array(made, np.int64).reshape(-1, 2)  # each made row's joint, to enable it
        if unused:  # only rows a wrangle set get here: the node sets neither on them
            self.notes.append(
                f"{unused} limits or drives were not used: a Ball or a Weld joint takes neither, a Distance "
                "joint no drive."
            )
        return drives

    def add_hand(self, builder, b):
        """the joint a hand holds piece b by, from the world, off until a hand takes it: free all six ways,
        the three along the axes with a drive, which hold() sets. As upstream's grasp drives its fingers, the
        solver takes the drive's target and gains as they are at each step. An articulation of its own, as a
        joint to the world is. Its joint"""
        dof, axes = newton.ModelBuilder.JointDofConfig, (newton.Axis.X, newton.Axis.Y, newton.Axis.Z)
        along = [dof(axis=a, target_ke=HAND_MOST, target_kd=0.0) for a in axes]
        about = [dof(axis=a) for a in axes]
        j = builder.add_joint_d6(-1, b, linear_axes=along, angular_axes=about, enabled=False)
        builder.add_articulation([j])
        return j

    def vary_cloth(self, builder, m, rest, tris, pts, ids):
        """the cloth's density, stiffness and bend per point, where they came along; ids its triangles'
        particles"""
        a, b, c = rest[tris.T].astype(np.float64)
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
        if "cloth_density" in m:
            density = np.asarray(m["cloth_density"], np.float64)[pts]
            builder.particle_mass[:] = (density * np.bincount(ids.ravel(), np.repeat(area / 3, 3))).tolist()
        if "cloth_stiffness_scale" in m:
            scale = np.asarray(m["cloth_stiffness_scale"], np.float64)[tris].mean(1)
            builder.tri_materials[:] = [
                (TRI_KE * k, TRI_KA * k, *old[2:]) for k, old in zip(scale.tolist(), builder.tri_materials)
            ]
        if "cloth_bend_scale" in m:
            scale = np.asarray(m["cloth_bend_scale"], np.float64)[pts]
            edges = np.asarray(builder.edge_indices, np.int64)[:, 2:]  # the two points of the edge itself
            builder.edge_bending_properties[:] = [
                (EDGE_KE * k, old[1])
                for k, old in zip(scale[edges].mean(1).tolist(), builder.edge_bending_properties)
            ]

    def penalties(self, m, rest):
        """what extra.py adds, on the particles, rows on anything else left out: the stitches; the rows of
        attachment_ids with a stiffness, as upstream takes them, and their attachments; the pressure or
        None"""
        particle = self.particle

        def rows(name, width):
            """the rows of point numbers under a name as particles, and which rows are whole"""
            a = particle[np.asarray(m.get(name, ()), np.int64).reshape(-1, width)]
            keep = np.flatnonzero((a >= 0).all(1))
            return a[keep], keep

        def f(name, keep):
            return wp.array(np.asarray(m[name], np.float32)[keep], dtype=float)

        seams, keep = rows("stitches", 3)
        stitches = (wp.array(seams, dtype=wp.int64), f("stitch_ratios", keep), f("stitch_stiffness", keep))
        att, keep = rows("attachment_ids", 1)
        k = np.asarray(m["attachment_stiffness"], np.float32)[keep]
        att_rows = keep[k > 0]
        attachments = (
            wp.array(att[k > 0, 0], dtype=wp.int64),
            wp.zeros(len(att_rows), dtype=wp.vec3),  # the targets, set step by step
            wp.array(k[k > 0], dtype=float),
        )
        pressure = None
        surface, keep = rows("pressure_triangles", 3)
        if len(surface):
            group = wp.array(np.asarray(m["pressure_group"], np.int64)[keep], dtype=wp.int64)
            scale = np.asarray(m["pressure_scale"], np.float32)
            at_rest = np.zeros((self.model.particle_count, 3), np.float32)
            at_rest[particle[particle >= 0]] = rest[particle >= 0]
            volume = wp.zeros(len(scale), dtype=float)
            triangles = wp.array(surface, dtype=wp.int64)
            wp.launch(
                extra._volume, len(surface), [wp.array(at_rest, dtype=wp.vec3), triangles, group, volume]
            )
            target = wp.array(volume.numpy() * scale, dtype=float)
            pressure = (triangles, group, target, f("pressure_stiffness", slice(None)))
        return stitches, (att_rows, attachments), pressure

    def keep(self, k, **f):
        st = self.state
        for name in ("particle_q", "particle_qd", "body_q", "body_qd"):
            a = getattr(st, name)
            f[name] = None if a is None else a.numpy().copy()
        self.frames[k] = {"info": {}, **f}

    def restore(self, k):
        f = self.frames[k]
        for name in ("particle_q", "particle_qd", "body_q", "body_qd"):
            if f[name] is not None:
                getattr(self.state, name).assign(f[name])
        # the network's memory of its last steps starts over; without flags=0 the state would go to the model's
        self.solver.reset(self.state, flags=0)
        self.live = k

    def positions(self, k):
        """every point at frame k: the particles, and the bodies' points turned and moved with their bodies"""
        f, pos = self.frames[k], self.pos0.copy()
        moved, solid = self.particle >= 0, self.rigid >= 0
        if moved.any():
            pos[moved] = f["particle_q"][self.particle[moved]]
        if solid.any():  # a body's frame is the world's at the start, so its points there are its own
            q = f["body_q"][self.rigid[solid]]
            pos[solid] = rotate(q[:, 3:], pos[solid]) + q[:, :3]
        return pos

    def velocities(self, k):
        """every point's velocity at frame k: the particles' own, a pinned one its target's over the frame,
        and a body's point that of its body there, v + w x r about its center of mass"""
        f, v = self.frames[k], np.zeros_like(self.pos0)
        moved, solid = self.particle >= 0, self.rigid >= 0
        if moved.any():
            v[moved] = f["particle_qd"][self.particle[moved]]
        if len(self.pin_rows) and k > 0:  # moved, not solved: at rest in the state
            v[self.pins[self.pin_rows]] = (f["pins"] - self.frames[k - 1]["pins"]) / (self.dt * self.substeps)
        if solid.any():
            q, qd = f["body_q"][self.rigid[solid]], f["body_qd"][self.rigid[solid]]
            r = rotate(q[:, 3:], self.pos0[solid] - self.com[self.rigid[solid]])  # from the center of mass
            v[solid] = qd[:, :3] + np.cross(qd[:, 3:], r)
        return v

    def spins(self, k):
        """each rigid piece's angular velocity at frame k, radians per second"""
        return self.frames[k]["body_qd"][: self.body_count, 3:].copy()

    def hold(self, m, q):
        """the points a hand holds this frame: m["grab"] has ids, targets and stiffness, or is not there"""
        ids, targets, k = (
            np.zeros(GRAB_SLOTS, np.int64),
            np.zeros((GRAB_SLOTS, 3), np.float32),
            np.zeros(GRAB_SLOTS, np.float32),
        )
        local, to = (np.zeros((self.body_count, 3), np.float32) for _ in range(2))
        held, on, stiffness = np.empty(0, np.int64), np.empty(0, bool), np.empty(0, np.float32)
        grab = m.get("grab")
        if grab is not None and len(grab["ids"]):
            held = np.asarray(grab["ids"], np.int64)[:GRAB_SLOTS]
            n = len(held)
            if held.min() < 0 or held.max() >= len(self.particle):
                raise ValueError("a held point is not a point of the simulation")
            ids[:n] = np.maximum(self.particle[held], 0)
            targets[:n] = np.asarray(grab["targets"], np.float32).reshape(-1, 3)[:n]
            stiffness = np.asarray(grab["stiffness"], np.float32)[:n]
            k[:n] = np.where(self.particle[held] >= 0, stiffness, 0.0)
            # a held piece: one spring, from the mean of its held points to the mean of their targets, each
            # point by its stiffness: a place on a face is its corners by how much of it each has
            on = (self.rigid[held] >= 0) & (stiffness > 0)
            # a body's frame is the world's at the start
            np.add.at(local, self.rigid[held[on]], self.pos0[held[on]] * stiffness[on, None])
            np.add.at(to, self.rigid[held[on]], targets[:n][on] * stiffness[on, None])
        if self.solver.extra is not None:
            for a, values in zip(self.grab, (ids, targets, k)):
                a.assign(values)
        count = np.bincount(self.rigid[held[on]], stiffness[on], self.body_count)
        b = np.flatnonzero(count)
        if not len(b) and not self.handed.any():
            return
        at_, goal = local[b] / count[b, None], to[b] / count[b, None]
        # the target goes to where the hand is at PULL_SPEED at most, from where it was or, new, at once
        way = goal - np.where(self.handed[b, None], self.hand_to[b], goal)
        far = np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
        goal -= way * np.maximum(1.0 - PULL_SPEED * self.dt * self.substeps / far, 0.0)
        strength = np.zeros(self.body_count, np.float32)
        np.maximum.at(strength, self.rigid[held[on]], stiffness[on])
        (ke, kd), stiff = self.hand_gains, PICK_STIFFNESS * self.mass[b] + HAND * strength[b]
        # longer than its most pull makes it, the spring is as much softer, its damping with it
        long = np.linalg.norm(goal - (rotate(q[b, 3:], at_) + q[b, :3]), axis=1)
        stiff = np.minimum(stiff, PICK_MOST * self.mass.sum() / np.maximum(long, 1e-9))
        self.handed[:] = False
        self.handed[b], self.hand_to[b] = True, goal
        ke[self.hand_dof], kd[self.hand_dof] = 0.0, 0.0
        ke[self.hand_dof[b]] = stiff[:, None]
        kd[self.hand_dof[b]] = stiff[:, None] * (PICK_DAMPING / PICK_STIFFNESS)
        # the drive's coordinate is where the joint's frame on the piece is in the world
        self.hand_at[self.hands[b], :3] = at_
        self.target_q[self.hand_q[b]] = goal
        self.enabled[self.hands] = self.handed
        self.control.joint_target_q.assign(self.target_q)
        values = {"X_c": self.hand_at, "target_ke": ke, "target_kd": kd, "enabled": self.enabled}
        for name, value in values.items():
            getattr(self.model, "joint_" + name).assign(value)

    def anchored(self, pins, att, prev):
        """the targets of the points that hold pieces to their anchors: the hard pins on pieces, then the
        attachments on them; prev where pins or att did not come"""
        n, out = len(self.ball_rows), prev.copy()
        if pins is not None:
            out[:n] = np.asarray(pins, np.float32).reshape(-1, 3)[self.ball_rows]
        if att is not None:
            out[n:] = np.asarray(att, np.float32).reshape(-1, 3)[self.held_rows]
        return out

    def follow(self, to):
        """the anchors where their pins' targets to take them: the rigid motion that carries the targets at
        the start best onto them (Kabsch), or a move alone for pins at one point; and for how many anchors
        that motion misses the targets: by more than 1% of their spread about their mean at the start, the
        measure rigid_motion takes, and ON times their size, a float32 tolerance for pins at one point"""
        start, poses, off = self.frames[0]["balls"], [], 0
        for rows, turns in self.anchors:
            a, c = start[rows], to[rows]
            turn = np.eye(3)
            if turns:
                u, _, vt = np.linalg.svd((a - a.mean(0)).T @ (c - c.mean(0)))
                turn = vt.T @ np.diag((1.0, 1.0, np.linalg.det(vt.T @ u.T))) @ u.T
            q = tuple(wp.quat_from_matrix(wp.mat33(*turn.ravel().tolist())))
            poses.append((*(c.mean(0) - turn @ a.mean(0)), *q))
            r, d = (a - a.mean(0)).astype(np.float64), (c - c.mean(0)).astype(np.float64)
            miss, spread = (np.sqrt((x * x).sum(1).mean()) for x in (d - r @ turn.T, r))
            off += miss > 0.01 * spread + ON * np.abs(np.concatenate([a, c])).max()
        self.anchor_q.assign(np.array(poses, np.float32))
        return int(off)

    def advance(self, m):
        """as step_to, and what Newton warned of on the way kept with the frame"""
        notes = []
        with noted(notes):
            stepped = self.step_to(m, notes)
        if stepped:
            self.frames[int(m["frame"])]["info"]["warnings"] = self.notes + notes + self.left_out()
        return stepped

    def left_out(self):
        """a warning for the contacts of the frame that found no room in Newton's buffers and were dropped.
        Newton prints it from a kernel, which Python cannot catch; a step's count goes on past the room it has"""
        found = self.solver.contacts
        if found is None:
            return []
        (rigid, soft), lines = self.most.numpy(), []
        if rigid > found.rigid_contact_max:
            lines.append("Some contacts between rigid pieces found no room in Newton and were left out.")
        if soft > found.soft_contact_max:
            lines.append("Some contacts of cloth or soft bodies found no room in Newton and were left out.")
        return lines

    def step_to(self, m, notes):
        """frame k from frame k-1 and the inputs at k, or the stored frame k when no inputs come along. With "from"
        the frame to go on from is named: k itself, while a brush holds on at a frame that does not move. A
        warning of the frame's to notes"""
        k = int(m["frame"])
        if "body" not in m:
            if k not in self.frames:
                raise ValueError(f"frame {k} is not simulated")
            return 0
        base = int(m.get("from", k - 1))
        if base not in self.frames:
            raise ValueError(f"frame {base} is not simulated")
        if self.live != base:
            self.restore(base)
        prev = {n: self.frames[base][n] for n in ("body", "pins", "att", "balls")}
        for j in [j for j in self.frames if j >= k]:
            del self.frames[j]
        body = np.asarray(m["body"], np.float32).reshape(-1, 3)
        pins = np.asarray(m["pins"], np.float32)[self.pin_rows] if "pins" in m else prev["pins"]
        balls = self.anchored(m.get("pins"), m.get("attachments"), prev["balls"])
        att = prev["att"]
        if "attachments" in m:
            att = np.asarray(m["attachments"], np.float32).reshape(-1, 3)[self.att_rows]
        self.live = None  # until the frame is whole
        if self.collider is not None:
            both = np.concatenate([prev["body"], body])
            for (a, values), edge in zip(self.bounds, (both.min(0), both.max(0))):
                values[self.collider_shape] = edge
                a.assign(values)
            # what rests on a moving collider is carried by friction, which needs its velocity
            self.collider.mesh.velocities.assign((body - prev["body"]) / (self.dt * self.substeps))
        self.hold(m, self.frames[base]["body_q"])
        if self.drives and "joint_targets" in m:
            given = np.asarray(m["joint_targets"], np.float32)
            self.target_q[self.drive_q] = given[[i for i, _ in self.drives]]
            self.control.joint_target_q.assign(self.target_q)
        if len(self.joint_of) and "joint_enabled" in m:  # read live by the recorded step
            on = np.asarray(m["joint_enabled"], bool)[self.joint_of[:, 0]]
            if (on != self.enabled[self.joint_of[:, 1]]).any():
                self.enabled[self.joint_of[:, 1]] = on
                self.model.joint_enabled.assign(self.enabled)
        if self.solver.extra is not None:
            self.wind.assign(np.asarray(m.get("wind", (0.0, 0.0, 0.0)), np.float32).reshape(1, 3))
        self.most.zero_()
        off = 0  # pieces whose pins the frame's targets do not carry as one
        for i in range(1, self.substeps + 1):
            if self.cancel.is_set():
                raise self.Canceled(f"frame {k} was interrupted")
            w = i / self.substeps  # collider, pins and attachment targets linear in time between frames
            if self.collider is not None:
                self.collider.mesh.points.assign(prev["body"] + w * (body - prev["body"]))
            if len(self.pin_ids):
                self.pin_targets.assign(prev["pins"] + w * (pins - prev["pins"]))
            if len(self.anchors):  # a pinned piece's anchor goes with its pins
                off = self.follow(prev["balls"] + w * (balls - prev["balls"]))
            if len(self.att_rows):
                self.att_targets.assign(prev["att"] + w * (att - prev["att"]))
            wp.capture_launch(self.graph)
        if off:
            notes.append(
                f"The Pin and Attach targets of {off} rigid pieces do not move as a rigid piece: each "
                "follows the rigid motion closest to them."
            )
        self.keep(k, body=body, pins=pins, att=att, balls=balls)
        self.live = k
        return 1
