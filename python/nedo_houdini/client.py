"""Talks to the NeDO service over http on 127.0.0.1, stdlib and numpy only."""

import atexit
import http.client
import json
import os
import subprocess
import sys
import time
import uuid

from . import wire

HOST = "127.0.0.1"
PORT = 47560
SERVICE_NAME = "nedo_houdini"
SERVICE_VERSION = 12
CLIENT_ID = uuid.uuid4().hex
MAX_LOG_BYTES = 4_000_000


class ServiceError(RuntimeError):
    pass


class PortInUseError(ServiceError):
    pass


class ServiceGone(ServiceError):
    pass


class SessionLost(ServiceError):
    pass


def service_port():
    value = os.environ.get("NEDO_HOUDINI_SERVICE_PORT", "").strip()
    if not value:
        return PORT
    if not value.isdigit() or not 0 < int(value) < 65536:
        raise ServiceError(f"NEDO_HOUDINI_SERVICE_PORT must be a port number (1-65535), got {value!r}")
    return int(value)


def root():
    return os.environ.get("NEDO_HOUDINI") or os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )


def log_path():
    return os.path.join(root(), "service.log")


def service_command():
    python = os.path.join(root(), ".venv", "Scripts" if sys.platform == "win32" else "bin", "python")
    if sys.platform == "win32":
        python += ".exe"
    if not os.path.isfile(python):
        raise ServiceError(f"The NeDO service is not installed (no {python}). Run Install.bat.")
    return [python, os.path.join(root(), "service", "server.py"), "--port", str(service_port())]


def start_service():
    """starts the service detached, no window, output to service.log"""
    cmd = service_command()
    # houdini sets PYTHONHOME and friends for its own python, the venv must not see them
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("PYTHON")}
    path = log_path()
    log = open(path, "wb" if os.path.isfile(path) and os.path.getsize(path) > MAX_LOG_BYTES else "ab")
    kwargs = {"stdin": subprocess.DEVNULL, "stdout": log, "stderr": subprocess.STDOUT, "env": env}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    try:
        return subprocess.Popen(cmd, **kwargs)
    finally:
        log.close()


class Client:
    def __init__(self, port=None, timeout=600.0):
        self.port = port or service_port()
        self.timeout = timeout
        self.conn = None
        self.registered = None

    def health(self):
        in_use = PortInUseError(
            f"Port {self.port} is used by another program. Close it, or set NEDO_HOUDINI_SERVICE_PORT "
            "to a free port."
        )
        conn = http.client.HTTPConnection(HOST, self.port, timeout=5.0)
        try:
            conn.request("GET", "/health")
            health = json.loads(conn.getresponse().read())
        except (http.client.HTTPException, ValueError):
            raise in_use from None
        except OSError:
            return None
        finally:
            conn.close()
        if not isinstance(health, dict) or health.get("service") != SERVICE_NAME:
            raise in_use
        if health.get("version") != SERVICE_VERSION:
            raise ServiceError(
                f"A NeDO service of another version (v{health.get('version')}, this one needs v{SERVICE_VERSION}) "
                f"is running on port {self.port}. Close the Houdini sessions that use it, then cook again."
            )
        return health

    def post(self, path, body):
        data = wire.encode(body)
        for attempt in (0, 1):
            if self.conn is None:
                self.conn = http.client.HTTPConnection(HOST, self.port, timeout=self.timeout)
            try:
                self.conn.request("POST", path, data, {"Content-Type": "application/octet-stream"})
                resp = self.conn.getresponse()
                raw = resp.read()
                break
            except (OSError, http.client.HTTPException):
                self.conn.close()
                self.conn = None
                if attempt:
                    raise ServiceGone("The NeDO service is not running.") from None
        reply = wire.decode(raw)
        if resp.status == 404:
            raise SessionLost(reply.get("error"))
        if resp.status != 200:
            raise ServiceError(f"NeDO service: {reply.get('error')}")
        return reply

    def cancel(self, session):
        """stops the frame the service is on; on a connection of its own, the usual one waits for that frame"""
        other = Client(self.port, timeout=5.0)
        try:
            other.post("/sessions/cancel", {"session": session})
        except ServiceError:
            pass
        if other.conn is not None:
            other.conn.close()

    def register(self, health):
        if self.registered == health.get("pid"):
            return
        self.post("/clients/register", {"id": CLIENT_ID, "pid": os.getpid()})
        if self.registered is None:
            atexit.register(self._unregister_quietly)
        self.registered = health.get("pid")

    def _unregister_quietly(self):
        try:
            self.timeout = 2.0
            self.conn = None
            self.post("/clients/unregister", {"id": CLIENT_ID})
        except Exception:
            pass

    def ensure_running(self, timeout=900.0, on_wait=None):
        """starts the service if needed and waits until it's ready"""
        health = self.health()
        proc = start_service() if health is None else None
        deadline = time.monotonic() + timeout
        while health is None or health.get("status") != "ready":
            if health is not None:
                self.register(health)
                if health.get("status") == "error":
                    raise ServiceError(
                        f"The NeDO service failed to load: {health.get('error')}. See {log_path()}"
                    )
            if proc is not None and proc.poll() is not None:
                code, proc, health = proc.returncode, None, self.health()
                if health is None:  # not just another Houdini's service starting at the same time
                    raise ServiceError(f"The NeDO service exited with code {code}. See {log_path()}")
                continue
            if time.monotonic() > deadline:
                raise ServiceError(
                    f"The NeDO service did not get ready within {timeout:.0f} s. See {log_path()}"
                )
            if on_wait:
                on_wait(health)
            time.sleep(0.25)
            health = self.health()
        self.register(health)
        return health
