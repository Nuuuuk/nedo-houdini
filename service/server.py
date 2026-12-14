"""NeDO solver service for the Houdini node. Listens on 127.0.0.1 only."""

import argparse
import itertools
import json
import os
import queue
import sys
import threading
import time
import traceback
from dataclasses import fields, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NEDO = os.path.join(ROOT, ".deps", "nedo")
sys.path.insert(0, os.path.join(ROOT, "python"))
from nedo_houdini import wire  # noqa: E402

# cuBLAS reads it when torch first uses it; deterministic sessions need it
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
# Triton, which compiles NeDO in Newton's network, warns while it is unset; 1 is what its 3.9 does unset
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

SERVICE_NAME = "nedo_houdini"
DEFAULT_CHECKPOINT = "2026-12-05.pt"  # in upstream's checkpoints folder
# NeDO's Warp modules that stay out of deterministic mode
NOT_DETERMINISTIC = (
    "nedo.collision.body",  # only min/max atomics, Warp's deterministic launch fails on its array of structs
    "nedo.energy.kernels",  # only the Compute Energy readout, Warp won't compile its write plus atomic add
)


def pid_alive(pid):
    if sys.platform != "win32":
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            pass
        return True
    import ctypes

    k32 = ctypes.windll.kernel32
    handle = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    code = ctypes.c_ulong()
    k32.GetExitCodeProcess(handle, ctypes.byref(code))
    k32.CloseHandle(handle)
    return code.value == 259  # STILL_ACTIVE


def pick(cls, s, **extra):
    """the settings named like the fields of an upstream config class"""
    return {**{f.name: s[f.name] for f in fields(cls) if f.name in s}, **extra}


class Canceled(Exception):
    pass


class Session:
    """one node's simulation; frame k is k frames after the start frame"""

    def __init__(self, nedo, m):
        torch = self.torch = nedo["torch"]
        self.cancel = threading.Event()  # set from outside the GPU thread, looked at between substeps
        dev = torch.device("cuda")

        def t(a, dtype=torch.float32):
            return torch.as_tensor(a, dtype=dtype, device=dev)

        self.t = t
        s, base = m["settings"], nedo["config"]
        self.State, self.Control, self.History = nedo["State"], nedo["Control"], nedo["History"]
        self.net = nedo["network"](s.get("checkpoint") or "")
        self.substeps, self.compute_energy = int(s["substeps"]), bool(s["compute_energy"])
        self.deterministic = bool(s["deterministic"])
        solid = "tets" in m  # tetrahedra: a soft solid
        mixed = solid and len(
            m.get("triangles", ())
        )  # with cloth triangles on other points of the same solve
        if solid:
            TetMaterial = nedo["TetMaterial"]
            material = TetMaterial(**pick(TetMaterial, s, density=s["tet_density"]))
        else:
            material = replace(base.material, **pick(type(base.material), s))
        physics = replace(base.physics, **pick(type(base.physics), s, dt=1.0 / (s["fps"] * self.substeps)))
        solver = replace(base.solver, **pick(type(base.solver), s))
        pos0, cells = t(m["positions"]), t(m["tets" if solid else "triangles"], torch.long)
        tris = t(m["triangles"], torch.long).reshape(-1, 3) if mixed else None
        rest = t(m["rest"]) if "rest" in m else pos0
        vel0 = t(m["velocity"]) if "velocity" in m else torch.zeros_like(pos0)
        stitches, ratios = t(m["stitches"], torch.long), t(m["stitch_ratios"])
        att_ids = t(m["attachment_ids"], torch.long)
        stitch_k, att_k = t(m["stitch_stiffness"]), t(m["attachment_stiffness"])  # one per row
        # penalties upstream doesn't have: distance pairs and closed volumes with a pressure
        dist = t(m.get("distance_pairs", []), torch.long).reshape(-1, 2)
        ptris = t(m.get("pressure_triangles", []), torch.long).reshape(-1, 3)
        tet_density = t(m["tet_density"]) if "tet_density" in m else None
        tet_scale = t(m["tet_stiffness_scale"]) if "tet_stiffness_scale" in m else None
        # per point of the cloth: density, and what multiplies its stiffness and its bend
        names = {"cloth_density": "density", "cloth_stiffness_scale": "stiffness_scale"}
        names["cloth_bend_scale"] = "bend_scale"
        cloth_values = {arg: t(m[name]) for name, arg in names.items() if name in m}
        pin_ids = m["pin_ids"]  # ascending, the order the solver wants pin targets in
        # groups of points the network scales on their own, see mixed.Grouped; one group is upstream's way
        groups = t(m["groups"], torch.long) if "groups" in m else None
        if groups is not None:
            groups = groups.unique(return_inverse=True)[1]
            groups = groups if int(groups.max()) else None
        pinned = self.inv_perm = self.pin_order = None
        if len(pin_ids) and groups is None:
            pinned = torch.zeros(len(pos0), dtype=torch.bool, device=dev)
            pinned[t(pin_ids, torch.long)] = True
        else:  # as upstream's reorder_scene: Morton order unless pinned
            perm, inv, order = nedo["morton"](rest, cells)
            if groups is not None:  # each group a range of points, Morton order inside it
                perm = torch.argsort(groups * len(rest) + inv)
                inv = torch.empty_like(perm)
                inv[perm] = torch.arange(len(perm), device=dev)
                order = torch.argsort(inv[cells].amin(1))
                groups = groups[perm]
                if len(pin_ids):  # pin targets come in the order of pin_ids, the solver wants its own
                    moved = inv[t(pin_ids, torch.long)]
                    pinned = torch.zeros(len(pos0), dtype=torch.bool, device=dev)
                    pinned[moved] = True
                    self.pin_order = torch.argsort(moved)
            rest, pos0, vel0 = rest[perm].contiguous(), pos0[perm].contiguous(), vel0[perm].contiguous()
            cells = inv[cells][order].contiguous()
            if mixed:
                tris = inv[tris]
                tris = tris[torch.argsort(tris.amin(1))].contiguous()
            tet_density = None if tet_density is None else tet_density[order].contiguous()
            tet_scale = None if tet_scale is None else tet_scale[order].contiguous()
            cloth_values = {arg: a[perm].contiguous() for arg, a in cloth_values.items()}
            stitches, att_ids = inv[stitches].contiguous(), inv[att_ids].contiguous()
            dist, ptris = inv[dist].contiguous(), inv[ptris].contiguous()
            self.inv_perm = inv.cpu()
        if mixed:
            self.model = nedo["mixed"].build(
                rest,
                tris,
                cells,
                pinned=pinned,
                stitches=(stitches, ratios),
                material=replace(base.material, **pick(type(base.material), s)),
                tet_material=material,
                config=physics,
                filter_rings=solver.filter_rings,
                tet_density=tet_density,
                tet_stiffness_scale=tet_scale,
                cloth_values=cloth_values,
            )
        else:
            if solid:
                builder = nedo["TetModelBuilder"](
                    rest, cells, pinned=pinned, tet_density=tet_density, tet_stiffness_scale=tet_scale
                )
            else:
                builder = nedo["ModelBuilder"](rest, cells, pinned=pinned, stitches=(stitches, ratios))
            self.model = builder.build(material, physics, filter_rings=solver.filter_rings)
            if not solid:
                self.model = nedo["mixed"].varied(self.model, **cloth_values)
        self.body_faces = t(m["body_faces"], torch.long)
        self.solver = nedo["Solver"](
            self.model, self.net, self.body_faces, config=solver, prescribe_pins=bool(s["prescribe_pins"])
        )
        if mixed:
            nedo["mixed"].enable_cloth(self.solver.energy)
        self.grouped = None
        if groups is not None:
            ends = torch.bincount(groups).cumsum(0).tolist()
            edges = self.model.edges if self.model.graph_edges is None else self.model.graph_edges
            self.grouped = grouped = nedo["mixed"].Grouped(self.net, edges, list(zip([0, *ends], ends)))
            self.solver.inference_network = lambda: grouped
        distance = pressure = None
        if len(dist):
            distance = (dist, t(m["distance_rest"]), t(m["distance_stiffness"]))
        if len(ptris):
            pgroup, pk = t(m["pressure_group"], torch.long), t(m["pressure_stiffness"])
            target = nedo["volumes"](rest, ptris, pgroup, len(pk)) * t(m["pressure_scale"])
            pressure = (ptris, pgroup, target, pk)
        # slots a hand can hold points by while the simulation runs; empty ones cost next to nothing
        slots = wire.GRAB_SLOTS
        self.grab = (
            pos0.new_zeros(slots, dtype=torch.long),
            pos0.new_zeros((slots, 3)),
            pos0.new_zeros(slots),
        )
        pull = nedo["wind_pull"](s.get("wind_drag", 0.0), physics.dt)
        self.wind = pos0.new_zeros((1, 3))  # this frame's wind, written in place as the slots are
        wind = (self.model.vertex_mass.contiguous(), self.wind, physics.dt, pull) if pull else None
        # inside the stitches, which the solver looks for
        self.solver.energy = nedo["ExtraEnergy"](self.solver.energy, distance, pressure, self.grab, wind)
        if len(att_k) != len(att_ids):
            raise ValueError(f"{len(att_k)} attachment stiffnesses for {len(att_ids)} attachments")
        # as upstream's with_scene_constraints, row by row: attachments only with a stiffness
        self.att_rows = (att_k > 0).nonzero().squeeze(1)
        att_ids, att_k = att_ids[self.att_rows], att_k[self.att_rows]
        if len(stitches) or len(att_ids):
            self.solver.energy = nedo["StitchRows"](
                self.solver.energy, stitches, ratios, stitch_k, att_ids, att_k
            )
        body0 = t(m["body"])
        pins0 = self.pins(m) if pinned is not None else None
        att0 = t(m["attachments"])[self.att_rows] if len(att_ids) else None
        self.body0, self.targets, self.joint = body0, att0, None
        self.joint_config, self.JointBody = None, nedo["JointBody"]
        if s["body_motion"] is not None:
            self.joint_config = nedo["JointBodyConfig"](**s["body_motion"])
        # frame -> what it starts the next frame from, in RAM: on the GPU they would fill it frame by frame
        self.frames = {}
        self.keep(0, pos=pos0, vel=vel0, hist=None, body=body0, pins=pins0, att=att0, solved=body0, info={})
        if self.joint_config is None:
            # capture the CUDA graph now on a throwaway state, so the first frame isn't a second slower
            warm = self.State(pos0.clone(), vel0.clone(), history=self.start_history(pos0))
            self.solver.step_many(warm, [self.Control(body0, body0, pins0, att0)] * 2)
        self.restore(0)

    def keep(self, k, **f):
        for name, v in f.items():
            if name == "hist" and v is not None:
                f[name] = tuple(a.cpu() for a in (v.last_gradient, v.last_update, v.log_scale))
            elif self.torch.is_tensor(v):
                f[name] = v.cpu()
        self.frames[k] = f

    def restore(self, k):
        f, t = self.frames[k], self.t
        hist, prev = f["hist"], f.get("prev")  # none at the start frame, as in a new State
        # a new State: edits to a state that lives in the CUDA graph are ignored
        self.state = self.State(
            t(f["pos"]),
            t(f["vel"]),
            previous_velocity=None if prev is None else t(prev),
            history=self.start_history(t(f["pos"])) if hist is None else self.History(*(t(a) for a in hist)),
            frame=k * self.substeps,
        )
        if self.joint_config is not None:
            # built on the start frame's collider like the first one, then moved to the stored solved one
            targets = None if self.frames[0]["att"] is None else self.joint_targets
            self.joint = self.JointBody(self.solver, self.body0, self.body_faces, self.joint_config, targets)
            self.joint.positions = t(f["solved"])
        self.live = k

    def pins(self, m):
        pins = self.t(m["pins"])
        return pins if self.pin_order is None else pins[self.pin_order]

    def start_history(self, positions):
        """none: the solver makes upstream's. With groups, one step scale each"""
        return None if self.grouped is None else self.grouped.history(self.net, positions)

    def joint_targets(self, body):
        return self.targets

    def hold(self, m):
        """the points a hand holds this frame: m["grab"] has ids, targets and stiffness, or is not there"""
        ids, targets, k = self.grab
        k.zero_()
        grab = m.get("grab")
        if grab is None or not len(grab["ids"]):
            return
        held = self.t(grab["ids"], self.torch.long)[: len(ids)]
        n = len(held)
        if held.min() < 0 or held.max() >= len(self.model.rest):
            raise ValueError("a held point is not a point of the simulation")
        ids[:n] = held if self.inv_perm is None else self.inv_perm.to(held.device)[held]
        targets[:n] = self.t(grab["targets"]).reshape(-1, 3)[:n]
        k[:n] = self.t(grab["stiffness"])[:n]

    def positions(self, k):
        pos = self.frames[k]["pos"]
        return (pos if self.inv_perm is None else pos[self.inv_perm]).cpu().numpy()

    def velocities(self, k):
        vel = self.frames[k]["vel"]
        return (vel if self.inv_perm is None else vel[self.inv_perm]).cpu().numpy()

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
        torch = self.torch
        prev = {n: self.frames[base][n] for n in ("body", "pins", "att")}
        for j in [j for j in self.frames if j >= k]:
            del self.frames[j]
        prev = {n: None if v is None else self.t(v) for n, v in prev.items()}
        body = self.t(m["body"])
        pins = self.pins(m) if prev["pins"] is not None else None
        att = self.t(m["attachments"])[self.att_rows] if prev["att"] is not None else None

        def lerp(a, b, w):
            return None if a is None else torch.lerp(a, b, w)

        # collider, pins and attachment targets linear in time between frames
        controls, b0 = [], prev["body"]
        for s in range(1, self.substeps + 1):
            w = s / self.substeps
            b1 = torch.lerp(prev["body"], body, w)
            controls.append(self.Control(b0, b1, lerp(prev["pins"], pins, w), lerp(prev["att"], att, w)))
            b0 = b1
        info, st = {}, self.state
        self.wind[0] = self.t(m["wind"]) if "wind" in m else 0.0
        self.live = None  # until the frame is whole
        self.hold(m)
        if self.joint is None:
            stiffness = {n: m[n] for n in ("body_stiffness", "cloth_stiffness") if n in m}
            # two substeps a call, the rest with the last: a call of one would not run in the CUDA graph
            cuts = [*range(0, len(controls) - 1, 2), len(controls)]
            for a, b in zip(cuts, cuts[1:]):
                self.check_cancel(k)
                energy = self.compute_energy and b == len(controls)
                terms = self.solver.step_many(st, controls[a:b], compute_last_energy=energy, **stiffness)
        else:  # one step per call, the attachment targets come from joint_targets
            for i, c in enumerate(controls):
                self.check_cancel(k)
                self.targets = c.attachment_targets
                last = self.compute_energy and i == len(controls) - 1
                terms = self.joint.step(st, c, compute_energy=last)
            info["metrics"] = dict(self.joint.metrics)
        if self.compute_energy:
            info["energy"] = terms
        solved = body if self.joint is None else self.joint.positions.clone()
        # Body Motion's CUDA graph keeps velocity and history in its own state and leaves ours as it began
        src = getattr(self.joint, "_graph", None)
        src = st if src is None else src.state
        self.keep(k, pos=st.positions, vel=src.velocity, hist=src.history, body=body, pins=pins, att=att)
        self.frames[k].update(prev=src.previous_velocity.cpu(), solved=solved.cpu(), info=info)
        self.live = k
        return 1

    def check_cancel(self, k):
        if self.cancel.is_set():
            raise Canceled(f"frame {k} was interrupted")


class Service:
    def __init__(self):
        self.status, self.error = "loading", None
        self.nedo = None
        self.jobs = queue.Queue()
        self.sessions, self.ids = {}, itertools.count(1)
        self.clients, self.had_clients = {}, False
        self.started = time.monotonic()
        self.lock = threading.Lock()
        self.deterministic = False

    def load(self):
        t0 = time.perf_counter()
        sys.path.insert(0, NEDO)
        # the solver imports it only on its first step, its kernels are looked for below
        import nedo.solver.graph  # noqa: F401
        import torch
        import warp as wp
        from nedo.collision.joint import JointBodyConfig
        from nedo.collision.topology import morton_mesh_permutation
        from nedo.config import TetMaterial, inference_weights, load_checkpoint, load_config
        from nedo.model import ModelBuilder, TetModelBuilder
        from nedo.nn.network import LearnedOptimizer
        from nedo.solver.joint_body import JointBody
        from nedo.solver.solver import Solver
        from nedo.state import Control, History, State

        import extra
        import mixed

        # the CUDA graph rebuilds the stitch energy by this name: ours, with its stiffness per row
        nedo.solver.graph.StitchEnergy = extra.StitchRows
        nedo.solver.joint_body.StitchEnergy = extra.StitchRows  # and Body Motion's own graph
        # every Warp module with a NeDO kernel in it; module="unique" kernels each have their own
        found = [mod for name, mod in list(sys.modules.items()) if name.startswith("nedo.")] + [extra]
        kernels = [v for mod in found for v in vars(mod).values() if isinstance(v, wp.Kernel)]
        nets = {}

        def network(name=""):
            """the network of a checkpoint: a file name in upstream's checkpoints folder, or a full path"""
            path = os.path.join(NEDO, "checkpoints", name or DEFAULT_CHECKPOINT)
            if not os.path.isfile(path):
                raise ValueError(f"no checkpoint at {path}")
            key = (os.path.normcase(os.path.abspath(path)), os.path.getmtime(path))
            if key not in nets:
                weights = inference_weights(load_checkpoint(path))
                net = LearnedOptimizer(**weights["config"]["network"]).to("cuda").eval()
                net.load_state_dict(weights["network"])
                nets[key] = net
            return nets[key]

        network()
        self.nedo = {
            "torch": torch,
            "wp": wp,
            "warp_modules": {k.module for k in kernels if k.module.name not in NOT_DETERMINISTIC},
            "config": load_config(os.path.join(NEDO, "config.yaml")),
            "network": network,
            "morton": morton_mesh_permutation,
            "ModelBuilder": ModelBuilder,
            "TetModelBuilder": TetModelBuilder,
            "TetMaterial": TetMaterial,
            "StitchRows": extra.StitchRows,
            "ExtraEnergy": extra.ExtraEnergy,
            "mixed": mixed,
            "volumes": extra.volumes,
            "wind_pull": extra.wind_pull,
            "JointBody": JointBody,
            "JointBodyConfig": JointBodyConfig,
            "Solver": Solver,
            "State": State,
            "Control": Control,
            "History": History,
        }
        print(f"NeDO loaded in {time.perf_counter() - t0:.1f} s", flush=True)

    def gpu_thread(self):
        """everything that touches the GPU runs here, one job at a time"""
        try:
            self.load()
            self.status = "ready"
        except Exception as e:
            traceback.print_exc()
            self.status, self.error = "error", f"{type(e).__name__}: {e}"
        while True:
            fn, args, box, done = self.jobs.get()
            try:
                if self.status != "ready":
                    raise RuntimeError(f"the service failed to load: {self.error}")
                box["result"] = fn(*args)
            except Exception as e:
                box["error"] = e
            done.set()

    def run(self, fn, *args):
        box, done = {}, threading.Event()
        self.jobs.put((fn, args, box, done))
        done.wait()
        if "error" in box:
            raise box["error"]
        return box["result"]

    def use_deterministic(self, on):
        """Warp and torch in the mode of the session whose GPU work comes next"""
        if on == self.deterministic:
            return
        wp = self.nedo["wp"]
        mode = wp.DeterministicMode.RUN_TO_RUN if on else wp.DeterministicMode.NOT_GUARANTEED
        for module in self.nedo["warp_modules"]:
            wp.set_module_options({"deterministic": mode}, module=module)  # reloads at its next launch
        self.nedo["torch"].use_deterministic_algorithms(on)
        self.deterministic = on

    def open(self, m):
        if m["settings"].get("backend") == "newton":
            self.use_deterministic(False)
            import newton_backend  # on its first session: Newton takes a few seconds to import

            session = newton_backend.Session(m, Canceled)
        else:
            self.use_deterministic(bool(m["settings"]["deterministic"]))
            session = Session(self.nedo, m)
        with self.lock:
            sid = next(self.ids)
            self.sessions[sid] = (m["client"], session)
        print(f"session {sid} opened: {len(m['positions'])} points, {len(self.sessions)} open", flush=True)
        return {"session": sid}

    def session(self, sid):
        if sid not in self.sessions:
            raise LookupError(f"no session {sid}")
        return self.sessions[sid][1]

    def advance(self, m):
        session = self.session(m["session"])
        self.use_deterministic(session.deterministic)
        t0 = time.perf_counter()
        stepped = session.advance(m)
        self.nedo["torch"].cuda.synchronize()
        solve = time.perf_counter() - t0
        k = int(m["frame"])
        reply = {
            "positions": session.positions(k),
            "velocities": session.velocities(k),  # float32, as the positions
            "stepped": stepped,
            "solve": solve,
            **session.frames[k]["info"],
        }
        if session.joint_config is not None:
            reply["body"] = session.frames[k]["solved"].numpy()
        if getattr(session, "body_count", 0):  # rigid pieces, which turn: per piece, radians per second
            reply["spins"] = session.spins(k)
        return reply

    def request_advance(self, m):
        """on the request's own thread: a cancel counts from here until the frame is done"""
        self.session(m["session"]).cancel.clear()
        return self.run(self.advance, m)

    def cancel(self, sid):
        """not through the GPU thread, which is busy with the frame to stop"""
        self.session(sid).cancel.set()

    def close(self, sids):
        with self.lock:
            for sid in sids:
                self.sessions.pop(sid, None)
        if self.nedo:
            self.nedo["torch"].cuda.empty_cache()
        return {"sessions": len(self.sessions)}

    def register(self, client_id, pid):
        with self.lock:
            self.clients[client_id] = int(pid)
            self.had_clients = True
        print(f"client registered: {client_id} (pid {pid}), {len(self.clients)} active", flush=True)

    def drop_sessions(self, client_id):
        sids = [sid for sid, (c, _) in list(self.sessions.items()) if c == client_id]
        if sids:
            self.run(self.close, sids)

    def unregister(self, client_id):
        with self.lock:
            self.clients.pop(client_id, None)
        if self.clients:  # with none left the service exits, no need to wait for the GPU to get free
            self.drop_sessions(client_id)
        print(f"client unregistered: {client_id}, {len(self.clients)} active", flush=True)

    def check_lifetime(self):
        """drops the sessions of clients that are gone; returns a reason to shut down, or None"""
        with self.lock:
            gone = [cid for cid, pid in self.clients.items() if not pid_alive(pid)]
            for cid in gone:
                print(f"client {cid} (pid {self.clients.pop(cid)}) is gone", flush=True)
        if self.had_clients and not self.clients:
            return "the last Houdini session using the service has exited"
        for cid in gone:
            self.drop_sessions(cid)
        if not self.had_clients and time.monotonic() - self.started > 600:
            return "no Houdini session registered within 10 min"
        return None

    def monitor(self):
        while True:
            time.sleep(1.0)
            reason = self.check_lifetime()
            if reason:
                print(f"Shutting down: {reason}", flush=True)
                os._exit(0)  # at once: a frame still on the GPU would hold its memory until it is done

    def health(self):
        return {
            "service": SERVICE_NAME,
            "version": wire.SERVICE_VERSION,
            "status": self.status,
            "error": self.error,
            "pid": os.getpid(),
            "clients": len(self.clients),
            "sessions": len(self.sessions),
            "vram_mb": round(self.nedo["torch"].cuda.memory_allocated() / 2**20, 1) if self.nedo else 0.0,
        }


class Server(ThreadingHTTPServer):
    # on Windows SO_REUSEADDR would let a second process bind a port that is already taken
    allow_reuse_address = sys.platform != "win32"
    daemon_threads = True


def make_handler(service, server_ref):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def log_message(self, fmt, *args):
            pass

        def send(self, code, raw, kind="application/octet-stream"):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                return self.send(200, json.dumps(service.health()).encode("utf-8"), "application/json")
            self.send(
                404, json.dumps({"error": f"unknown path {self.path}"}).encode("utf-8"), "application/json"
            )

        def do_POST(self):
            m = wire.decode(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
            try:
                if self.path == "/sessions/open":
                    reply = service.run(service.open, m)
                elif self.path == "/sessions/advance":
                    reply = service.request_advance(m)
                elif self.path == "/sessions/cancel":
                    service.cancel(m["session"])
                    reply = {}
                elif self.path == "/sessions/close":
                    reply = service.run(service.close, [m["session"]])
                elif self.path == "/clients/register":
                    service.register(str(m["id"]), int(m["pid"]))
                    reply = {"clients": len(service.clients)}
                elif self.path == "/clients/unregister":
                    service.unregister(str(m["id"]))
                    reply = {"clients": len(service.clients)}
                elif self.path == "/shutdown":
                    threading.Thread(target=server_ref[0].shutdown, daemon=True).start()
                    reply = {}
                else:
                    return self.send(404, wire.encode({"error": f"unknown path {self.path}"}))
            except LookupError as e:
                return self.send(404, wire.encode({"error": str(e)}))
            except Canceled as e:
                return self.send(409, wire.encode({"error": str(e)}))
            except Exception as e:
                traceback.print_exc()
                return self.send(500, wire.encode({"error": f"{type(e).__name__}: {e}"}))
            self.send(200, wire.encode(reply))

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=int(os.environ.get("NEDO_HOUDINI_SERVICE_PORT") or 47560))
    args = ap.parse_args()
    service = Service()
    server_ref = []
    server = Server(("127.0.0.1", args.port), make_handler(service, server_ref))
    server_ref.append(server)
    threading.Thread(target=service.gpu_thread, daemon=True).start()
    threading.Thread(target=service.monitor, daemon=True).start()
    print(f"NeDO service listening on http://127.0.0.1:{args.port} (pid {os.getpid()})", flush=True)
    server.serve_forever()
    server.server_close()
    os._exit(0)  # not waiting for the GPU thread


if __name__ == "__main__":
    main()
