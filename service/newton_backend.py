"""The NeDO solver of Newton as a second backend: rigid bodies, cloth and solids in one solve.

newton_neural's SolverNeDO is used as it is. Two things are added in a subclass, without touching its files:
a particle's contact with a shape is damped by the particles' own damping, not by the mean of that and the
shape's, and our penalties (extra.py) are added to its forces before the network sees them.
"""

import math
import threading

import newton
import numpy as np
import warp as wp
from newton_neural.nedo import SolverNeDO

import extra

wp.set_module_options({"enable_backward": False})

GRAB_SLOTS = 256  # the most points a grab holds
INITIALIZATION = {
    "inertial": "inertia-velocity-only",
    "adaptive": "inertia-adaptive",
    "gravity": "inertia-full",
}
# the cloth NeDO trained with: stretch and area stiffness in N/m, bend stiffness. The scales multiply them
TRI_KE, TRI_KA, EDGE_KE = 10.0, 20.0, 1.0e-3
DAMPING = 0.5  # of a rigid body's contact, as a part of critical


@wp.kernel
def _place(ids: wp.array[wp.int32], targets: wp.array[wp.vec3], q: wp.array[wp.vec3], qd: wp.array[wp.vec3]):
    """pinned particles at their targets, at rest: they are moved, not solved"""
    row = wp.tid()
    q[ids[row]] = targets[row]
    qd[ids[row]] = wp.vec3(0.0)


@wp.kernel
def _subtract(gradient: wp.array[wp.vec3], forces: wp.array[wp.vec3]):
    i = wp.tid()
    forces[i] = forces[i] - gradient[i]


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

    def __init__(self, model, dt, stitches, attachments, distance, pressure, grab, wind):
        self.count = model.particle_count
        self.gradient = wp.zeros(self.count, dtype=wp.vec3)
        self.values = wp.empty(0, dtype=float)
        self.stitches, self.attachments, self.distance, self.pressure = (
            stitches,
            attachments,
            distance,
            pressure,
        )
        self.grab, self.wind, self.dt, self.mass = grab, wind, dt, model.particle_mass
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
        if self.distance is not None:
            pairs, rest, k = self.distance
            wp.launch(extra._distance, len(pairs), [x, pairs, rest, k, v, g])
        if self.pressure is not None:
            tris, group, target, k = self.pressure
            self.volume.zero_()
            wp.launch(extra._volume, len(tris), [x, tris, group, self.volume])
            wp.launch(extra._pressure, len(tris), [x, tris, group, self.volume, target, k, v, g])
        ids, targets, k = self.grab
        wp.launch(extra._grab, len(ids), [x, ids, targets, k, v, g])
        if self.wind is not None:
            velocity, pull = self.wind
            inputs = [x, solver.inertia, solver.particle_q_prev, self.mass, velocity, self.dt, pull, v, g]
            wp.launch(extra._wind, self.count, inputs)
        wp.launch(_subtract, self.count, [g, solver.particle_forces])


def rotate(q, p):
    """p turned by the quaternions q (x, y, z, w), row by row"""
    u, w = q[:, :3], q[:, 3:]
    t = 2.0 * np.cross(u, p)
    return p + w * t + np.cross(u, t)


class Session:
    """one node's simulation; frame k is k frames after the start frame"""

    def __init__(self, m, Canceled):
        s = m["settings"]
        self.cancel, self.Canceled = threading.Event(), Canceled
        self.deterministic, self.joint_config = False, None
        self.substeps = int(s["substeps"])
        self.dt = dt = 1.0 / (s["fps"] * self.substeps)
        self.pos0 = pos0 = np.asarray(m["positions"], np.float32)
        count = len(pos0)
        rest = np.asarray(m.get("rest", pos0), np.float32)
        vel0 = np.asarray(m.get("velocity", np.zeros_like(pos0)), np.float32)
        tris = np.asarray(m.get("triangles", ()), np.int64).reshape(-1, 3)
        tets = np.asarray(m.get("tets", ()), np.int64).reshape(-1, 4)
        self.rigid = rigid = np.asarray(m.get("rigid", np.full(count, -1)), np.int64)  # a point's body, or -1
        radius = float(s["body_contact_radius"])
        builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, -float(s["gravity"]), 0.0))
        zero, turn = wp.vec3(0.0), wp.quat_identity()

        def material(ke, kd, mu, density=1000.0):
            cfg = newton.ModelBuilder.ShapeConfig()
            cfg.ke, cfg.kd, cfg.mu, cfg.density, cfg.margin = (
                float(ke),
                float(kd),
                float(mu),
                float(density),
                radius,
            )
            return cfg

        # the points the solver moves as particles: the cloth's, then the solids'
        self.particle = particle = np.full(count, -1, np.int64)
        cloth_pts, solid_pts = np.unique(tris), np.unique(tets)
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
            self.vary_cloth(builder, m, rest, tris, cloth_pts, s)
        if len(solid_pts):
            young = float(s["young_modulus"]) * self.per_tet(m, "tet_stiffness_scale", len(tets), 1.0)
            nu = float(s["poisson_ratio"])
            mu, lam = young / (2 * (1 + nu)), young * nu / ((1 + nu) * (1 - 2 * nu))
            first = len(builder.particle_q)
            builder.add_soft_mesh(
                pos=zero,
                rot=turn,
                scale=1.0,
                vel=zero,
                vertices=rest[solid_pts],
                indices=(particle[tets] - len(cloth_pts)).ravel(),
                density=1.0,
                k_mu=mu,
                k_lambda=lam + mu if s["lame_shift"] else lam,
                k_damp=0.0,
                particle_radius=radius,
            )
            a, b, c, d = rest[tets.T].astype(np.float64)
            volume = np.abs(np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a)) / 6
            density = self.per_tet(m, "tet_density", len(tets), float(s["tet_density"]))
            mass = np.bincount((particle[tets] - len(cloth_pts)).ravel(), np.repeat(volume * density / 4, 4))
            builder.particle_mass[first:] = mass.tolist()
        moved = np.flatnonzero(particle >= 0)
        for name, values in (
            ("particle_q", pos0),
            ("particle_qd", vel0),
        ):  # built at rest, started where it is
            getattr(builder, name)[:] = [
                tuple(v) for v in values[moved][np.argsort(particle[moved])].tolist()
            ]
        pins = np.asarray(m["pin_ids"], np.int64)
        self.pin_rows = np.flatnonzero(particle[pins] >= 0)  # pins on anything else are left out
        self.pin_ids = particle[pins[self.pin_rows]]
        for i in self.pin_ids.tolist():
            builder.particle_flags[i] = int(builder.particle_flags[i]) & ~int(newton.ParticleFlags.ACTIVE)
        # rigid bodies: a body per piece, its frame the world's at the start, its shape the piece's own mesh
        faces = np.asarray(m.get("rigid_faces", ()), np.int64).reshape(-1, 3)
        body_count = int(rigid.max()) + 1 if count else 0
        local = np.full(count, -1, np.int64)
        for b in range(body_count):
            pts = np.flatnonzero(rigid == b)
            local[pts] = np.arange(len(pts))
            mesh = newton.Mesh(pos0[pts], local[faces[rigid[faces[:, 0]] == b]].ravel().astype(np.int32))
            body = builder.add_body(xform=wp.transform(zero, turn))
            shape = builder.add_shape_mesh(
                body, mesh=mesh, cfg=material(0.0, 0.0, m["rigid_friction"][b], m["rigid_density"][b])
            )
            # a contact as stiff as a step resolves, whatever the body weighs: its mass on a spring of period
            # 2 pi dt against the ground, damped at DAMPING of critical. A fixed stiffness lets a heavy body sink
            # and throws a light one off
            mass = builder.body_mass[body]
            builder.shape_material_ke[shape] = 2.0 * mass / (dt * dt)
            builder.shape_material_kd[shape] = 4.0 * DAMPING * mass / dt
            builder.body_qd[body] = (*vel0[pts].mean(0).tolist(), 0.0, 0.0, 0.0)
        # what does not move by itself: the ground, and the collider, whose points are set step by step
        static = material(s["body_contact_stiffness"], 0.0, s["friction"])
        if s.get("ground") is not None:
            builder.add_ground_plane(height=float(s["ground"]), cfg=static)
        body0 = np.asarray(m["body"], np.float32).reshape(-1, 3)
        self.collider = None
        if len(body0):
            self.collider = newton.Mesh(body0, np.asarray(m["body_faces"], np.int32).ravel())
            self.collider_shape = builder.add_shape_mesh(-1, mesh=self.collider, cfg=static)
        builder.color()
        self.model = model = builder.finalize()
        model.soft_contact_ke, model.soft_contact_kd = float(s["body_contact_stiffness"]), 0.0
        model.soft_contact_mu = float(s["friction"])
        # the truncation lets nothing move further in a time step than a part of how far contact is looked for,
        # so that is the Query Radius, as it is for the other backend, and not the contact distance
        margin, reach = float(s["cloth_contact_radius"]), float(s["query_radius"])
        # cloth and solids against shapes: their edges and faces too, not their points alone, or a box's edge
        # comes through between the points of a coarse cloth; and the truncation that keeps them outside
        pipeline, whole = None, model.particle_count > 0 and model.shape_count > 0
        if model.shape_count:
            pipeline = newton.CollisionPipeline(
                model,
                soft_contact_gap=reach,
                enable_rigid_soft_full_surface_contact=whole,
            )
        self.solver = Solver(
            model,
            iterations=int(s["iterations"]),
            initialization=INITIALIZATION[s["initialization"]],
            friction_epsilon=float(s["friction_eps"]),
            dat_conservative_bound_relaxation=float(s["dat_gamma"]),
            particle_enable_self_contact=model.particle_count > 0,
            particle_self_contact_margin=margin,
            particle_self_contact_gap=max(reach - margin, margin),
            particle_topological_contact_filter_threshold=int(s["filter_rings"]),
            particle_rest_shape_contact_exclusion_radius=float(s["rest_exclusion_radius"]),
            particle_edge_parallel_epsilon=float(s["edge_eps"]),
            rigid_soft_enable_dat=whole,
            collision_pipeline=pipeline,
            compile=False,
        )
        # a particle on a shape: the Collider Stiffness, on a body as on the collider, and undamped. One that
        # grows with the body's mass throws cloth off a heavy body; the truncation keeps the two apart
        ke = np.full(max(model.shape_count, 1), model.soft_contact_ke, np.float32)
        self.solver.particle_shape = (wp.array(ke, dtype=float), wp.zeros(len(ke), dtype=float))
        self.state, self.other, self.control = model.state(), model.state(), model.control()
        # the box Newton looks for contact with a shape in: the collider's is moved along with its points
        self.bounds = [
            (a, a.numpy()) for a in (model.shape_collision_aabb_lower, model.shape_collision_aabb_upper)
        ]
        self.pin_targets = wp.zeros(len(self.pin_ids), dtype=wp.vec3)
        self.pin_ids_wp = wp.array(self.pin_ids, dtype=wp.int32)
        if model.particle_count:
            self.solver.extra = self.penalties(m, s, rest)
        self.frames = {}
        pins0 = np.asarray(m["pins"], np.float32)[self.pin_rows]
        att0 = np.asarray(m["attachments"], np.float32).reshape(-1, 3)[self.att_rows]
        self.keep(0, body=body0, pins=pins0, att=att0)
        self.pin_targets.assign(pins0)
        if len(self.att_rows):
            self.att_targets.assign(att0)
        # a step from Python is some two hundred GPU calls: recorded once as a CUDA graph and played back, as
        # upstream's examples do. The step before it compiles and allocates, which a recording cannot
        self.step()
        with wp.ScopedCapture() as capture:
            self.step()
        self.graph = capture.graph
        self.restore(0)

    def step(self):
        """one time step, from the pin targets, the attachment targets and the collider's points as they are"""
        if len(self.pin_ids):
            inputs = [self.pin_ids_wp, self.pin_targets, self.state.particle_q, self.state.particle_qd]
            wp.launch(_place, len(self.pin_ids), inputs)
        if self.collider is not None:
            self.collider.mesh.refit()
        self.state.clear_forces()
        self.solver.step(self.state, self.other, self.control, None, self.dt)
        self.state.assign(self.other)  # back into the arrays the recording reads

    @staticmethod
    def per_tet(m, name, count, default):
        return np.asarray(m[name], np.float64) if name in m else np.full(count, default)

    def vary_cloth(self, builder, m, rest, tris, pts, s):
        """the cloth's density, stiffness and bend per point, where they came along"""
        a, b, c = rest[tris.T].astype(np.float64)
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
        ids = self.particle[tris]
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

    def penalties(self, m, s, rest):
        """what extra.py adds, on the particles: rows on anything else are left out"""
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
        self.att_rows = keep[k > 0]  # as upstream: attachments only with a stiffness
        self.att_targets = wp.zeros(len(self.att_rows), dtype=wp.vec3)
        attachments = (
            wp.array(att[k > 0, 0], dtype=wp.int64),
            self.att_targets,
            wp.array(k[k > 0], dtype=float),
        )
        distance = pressure = None
        pairs, keep = rows("distance_pairs", 2)
        if len(pairs):
            distance = (
                wp.array(pairs, dtype=wp.int64),
                f("distance_rest", keep),
                f("distance_stiffness", keep),
            )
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
        self.grab = (
            wp.zeros(GRAB_SLOTS, dtype=wp.int64),
            wp.zeros(GRAB_SLOTS, dtype=wp.vec3),
            wp.zeros(GRAB_SLOTS, dtype=float),
        )
        # Wind Drag, per second: the part of its way to the wind's velocity a point's velocity goes in a step
        pull = 1.0 - math.exp(-s.get("wind_drag", 0.0) * self.dt)
        self.wind = wp.zeros(1, dtype=wp.vec3)
        wind = (self.wind, pull) if pull else None
        return Extra(self.model, self.dt, stitches, attachments, distance, pressure, self.grab, wind)

    att_rows = np.empty(0, np.int64)  # without particles there is nothing to attach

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

    def hold(self, m):
        """the points a hand holds this frame: m["grab"] has ids, targets and stiffness, or is not there"""
        ids, targets, k = (
            np.zeros(GRAB_SLOTS, np.int64),
            np.zeros((GRAB_SLOTS, 3), np.float32),
            np.zeros(GRAB_SLOTS, np.float32),
        )
        grab = m.get("grab")
        if grab is not None and len(grab["ids"]):
            held = np.asarray(grab["ids"], np.int64)[:GRAB_SLOTS]
            n = len(held)
            if held.min() < 0 or held.max() >= len(self.particle):
                raise ValueError("a held point is not a point of the simulation")
            ids[:n] = np.maximum(self.particle[held], 0)
            targets[:n] = np.asarray(grab["targets"], np.float32).reshape(-1, 3)[:n]
            # a rigid body cannot be held yet: its points are no particles
            k[:n] = np.where(self.particle[held] >= 0, np.asarray(grab["stiffness"], np.float32)[:n], 0.0)
        for a, values in zip(self.grab, (ids, targets, k)):
            a.assign(values)

    def advance(self, m):
        """frame k from frame k-1 and the inputs at k, or the stored frame k when no inputs come along. With "from"
        the frame to go on from is named: k itself, while a brush holds on at a frame that does not move"""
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
        prev = {n: self.frames[base][n] for n in ("body", "pins", "att")}
        for j in [j for j in self.frames if j >= k]:
            del self.frames[j]
        body = np.asarray(m["body"], np.float32).reshape(-1, 3)
        pins = np.asarray(m["pins"], np.float32)[self.pin_rows] if "pins" in m else prev["pins"]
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
        if self.solver.extra is not None:
            self.hold(m)
            self.wind.assign(np.asarray(m.get("wind", (0.0, 0.0, 0.0)), np.float32).reshape(1, 3))
        for i in range(1, self.substeps + 1):
            if self.cancel.is_set():
                raise self.Canceled(f"frame {k} was interrupted")
            w = i / self.substeps  # collider, pins and attachment targets linear in time between frames
            if self.collider is not None:
                self.collider.mesh.points.assign(prev["body"] + w * (body - prev["body"]))
            if len(self.pin_ids):
                self.pin_targets.assign(prev["pins"] + w * (pins - prev["pins"]))
            if len(self.att_rows):
                self.att_targets.assign(prev["att"] + w * (att - prev["att"]))
            wp.capture_launch(self.graph)
        self.keep(k, body=body, pins=pins, att=att)
        self.live = k
        return 1
