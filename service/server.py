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
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NEDO = os.path.join(ROOT, ".deps", "nedo")
sys.path.insert(0, os.path.join(ROOT, "python"))
from nedo_houdini import wire  # noqa: E402

SERVICE_NAME = "nedo_houdini"
SERVICE_VERSION = 2
MAX_STRETCH = 10.0  # an edge longer than this times its start length means the solve blew up


class Diverged(Exception):
    def __init__(self, frame):
        super().__init__(f"diverged at frame {frame}")
        self.frame = frame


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


class Session:
    """one node's simulation; frame k is k frames after the start frame"""

    def __init__(self, nedo, m):
        torch = self.torch = nedo["torch"]
        dev = torch.device("cuda")

        def t(a, dtype=torch.float32):
            return torch.as_tensor(a, dtype=dtype, device=dev)

        self.t = t
        f, base = {k: float(v) for k, v in m["settings"].items()}, nedo["config"]
        self.substeps = int(f["substeps"])
        solid = "tets" in m  # tetrahedra instead of triangles: a soft solid
        if solid:
            material = nedo["TetMaterial"](
                density=f["soliddensity"], young_modulus=f["youngs"], poisson_ratio=f["poisson"]
            )
        else:
            material = replace(
                base.material, density=f["density"], tri_ke=f["stretch"], tri_ka=2 * f["stretch"]
            )
            material = replace(material, edge_ke=f["bend"])
        material = replace(material, friction=f["friction"], cloth_friction=f["friction"])
        physics = replace(
            base.physics, body_contact_radius=f["thickness"], cloth_contact_radius=f["thickness"]
        )
        physics = replace(physics, dt=1.0 / (f["fps"] * self.substeps))
        solver = replace(base.solver, iterations=int(f["iterations"]), dat=True, reuse_contacts=True)
        solver = replace(solver, cuda_graph=True, predictor_gravity=True)
        pos0, cells = t(m["positions"]), t(m["tets" if solid else "triangles"], torch.long)
        pin_ids = m["pin_ids"]  # ascending, the order the solver wants pin targets in
        pinned = self.inv_perm = None
        if len(pin_ids):
            pinned = torch.zeros(len(pos0), dtype=torch.bool, device=dev)
            pinned[t(pin_ids, torch.long)] = True
        else:  # as upstream's infer.py: Morton order unless pinned
            perm, self.inv_perm, order = nedo["morton"](pos0, cells)
            pos0 = pos0[perm].contiguous()
            cells = self.inv_perm[cells][order].contiguous()
        builder = nedo["TetModelBuilder" if solid else "ModelBuilder"]
        self.model = builder(pos0, cells, pinned=pinned).build(
            material, physics, filter_rings=solver.filter_rings
        )
        self.solver = nedo["Solver"](
            self.model,
            nedo["net"],
            t(m["body_faces"], torch.long),
            config=solver,
            prescribe_pins=pinned is not None,
        )
        self.State, self.Control = nedo["State"], nedo["Control"]
        body0, pins0 = t(m["body"]), t(m["pins"]) if pinned is not None else None
        # frame -> (positions, velocity, history, body, pins), all on the GPU
        self.frames = {0: (pos0, torch.zeros_like(pos0), None, body0, pins0)}
        self.failed = None
        # capture the CUDA graph now on a throwaway state, so the first frame isn't a second slower
        warm = self.State(pos0.clone(), torch.zeros_like(pos0))
        self.solver.step_many(warm, [self.Control(body0, body0, pins0, None)] * 2)
        self.restore(0)

    def restore(self, k):
        pos, vel, hist, _, _ = self.frames[k]
        # a new State: edits to a state that lives in the CUDA graph are ignored
        self.state = self.State(
            pos.clone(), vel.clone(), history=None if hist is None else hist.clone(), frame=k * self.substeps
        )
        self.live = k

    def positions(self, k):
        pos = self.frames[k][0]
        return (pos if self.inv_perm is None else pos[self.inv_perm]).cpu().numpy()

    def advance(self, m):
        """frame k from frame k-1 and the inputs at k, or the stored frame k when no inputs come along"""
        k = int(m["frame"])
        if self.failed is not None and k >= self.failed:
            raise Diverged(self.failed)
        if "body" not in m:
            if k not in self.frames:
                raise ValueError(f"frame {k} is not simulated")
            return 0
        if k - 1 not in self.frames:
            raise ValueError(f"frame {k - 1} is not simulated")
        if self.live != k - 1:
            self.restore(k - 1)
        for j in [j for j in self.frames if j >= k]:
            del self.frames[j]
        torch = self.torch
        _, _, _, body_prev, pins_prev = self.frames[k - 1]
        body, pins = self.t(m["body"]), self.t(m["pins"]) if pins_prev is not None else None
        controls, b0 = [], body_prev
        for s in range(1, self.substeps + 1):  # collider and pins linear in time between frames
            a = s / self.substeps
            b1 = torch.lerp(body_prev, body, a)
            controls.append(
                self.Control(b0, b1, None if pins is None else torch.lerp(pins_prev, pins, a), None)
            )
            b0 = b1
        self.solver.step_many(self.state, controls, compute_last_energy=False)
        st, e = self.state, self.model.edges
        stretch = (st.positions[e[:, 1]] - st.positions[e[:, 0]]).norm(dim=-1) / self.model.rest_edge_length
        if not bool((stretch <= MAX_STRETCH).all()):  # also false for nan and inf
            self.failed, self.live = k, None
            raise Diverged(k)
        self.frames[k] = (st.positions.clone(), st.velocity.clone(), st.history.clone(), body, pins)
        self.live = k
        return 1


class Service:
    def __init__(self):
        self.status, self.error = "loading", None
        self.nedo = None
        self.jobs = queue.Queue()
        self.sessions, self.ids = {}, itertools.count(1)
        self.clients, self.had_clients = {}, False
        self.started = time.monotonic()
        self.lock = threading.Lock()

    def load(self):
        t0 = time.perf_counter()
        sys.path.insert(0, NEDO)
        import torch
        from nedo.collision.topology import morton_mesh_permutation
        from nedo.config import TetMaterial, inference_weights, load_checkpoint, load_config
        from nedo.model import ModelBuilder, TetModelBuilder
        from nedo.nn.network import LearnedOptimizer
        from nedo.solver.solver import Solver
        from nedo.state import Control, State

        weights = inference_weights(load_checkpoint(os.path.join(NEDO, "checkpoints", "2026-12-05.pt")))
        net = LearnedOptimizer(**weights["config"]["network"]).to("cuda").eval()
        net.load_state_dict(weights["network"])
        self.nedo = {
            "torch": torch,
            "config": load_config(os.path.join(NEDO, "config.yaml")),
            "net": net,
            "morton": morton_mesh_permutation,
            "ModelBuilder": ModelBuilder,
            "TetModelBuilder": TetModelBuilder,
            "TetMaterial": TetMaterial,
            "Solver": Solver,
            "State": State,
            "Control": Control,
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

    def open(self, m):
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
        t0 = time.perf_counter()
        stepped = session.advance(m)
        self.nedo["torch"].cuda.synchronize()
        solve = time.perf_counter() - t0
        return {"positions": session.positions(int(m["frame"])), "stepped": stepped, "solve": solve}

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
        self.drop_sessions(client_id)
        print(f"client unregistered: {client_id}, {len(self.clients)} active", flush=True)

    def check_lifetime(self):
        """drops the sessions of clients that are gone; returns a reason to shut down, or None"""
        with self.lock:
            gone = [cid for cid, pid in self.clients.items() if not pid_alive(pid)]
            for cid in gone:
                print(f"client {cid} (pid {self.clients.pop(cid)}) is gone", flush=True)
        for cid in gone:
            self.drop_sessions(cid)
        if self.had_clients and not self.clients:
            return "the last Houdini session using the service has exited"
        if not self.had_clients and time.monotonic() - self.started > 600:
            return "no Houdini session registered within 10 min"
        return None

    def monitor(self, stop):
        while True:
            time.sleep(1.0)
            reason = self.check_lifetime()
            if reason:
                print(f"Shutting down: {reason}", flush=True)
                stop()
                return

    def health(self):
        return {
            "service": SERVICE_NAME,
            "version": SERVICE_VERSION,
            "status": self.status,
            "error": self.error,
            "pid": os.getpid(),
            "clients": len(self.clients),
            "sessions": len(self.sessions),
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
                    reply = service.run(service.advance, m)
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
            except Diverged as e:
                return self.send(409, wire.encode({"error": str(e), "frame": e.frame}))
            except LookupError as e:
                return self.send(404, wire.encode({"error": str(e)}))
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
    threading.Thread(target=service.monitor, args=(server.shutdown,), daemon=True).start()
    print(f"NeDO service listening on http://127.0.0.1:{args.port} (pid {os.getpid()})", flush=True)
    server.serve_forever()
    server.server_close()


if __name__ == "__main__":
    main()
