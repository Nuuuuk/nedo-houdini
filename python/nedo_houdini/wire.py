"""Messages between Houdini and the service: a JSON header, then the raw bytes of every array in it. And what
the two sides agree on: the service imports this file from the same checkout."""

import json
import struct

import numpy as np

SERVICE_VERSION = 29  # the node takes a service of this version only
GRAB_SLOTS = 256  # the most points a grab holds: fixed slots, which the service's recorded steps read

# NeDO Joint's joint types, in the order the service numbers them, and what a type's limit, start and target
# measure
JOINT_TYPES = ("ball", "hinge", "slider", "weld", "distance")
JOINT_UNITS = {"hinge": "angle", "slider": "position", "distance": "length"}
# a joint's fields as an entry's parameters and a joint point's attributes are named: its default, which gives
# its kind and size, and the types that show it, None all of them
JOINT_FIELDS = {
    "enable": (1, None),
    "name": ("", None),
    "jointtype": ("ball", None),
    "piecea": ("", None),
    "pieceb": ("", None),
    "anchor": ((0.0, 0.0, 0.0), ("ball", "hinge", "slider", "distance")),
    "anchorb": ((0.0, 0.0, 0.0), ("distance",)),
    "axis": ((0.0, 0.0, 1.0), ("hinge", "slider")),
    "uselimit": (0, ("hinge", "slider", "distance")),
    "anglelimit": ((-45.0, 45.0), ("hinge",)),
    "positionlimit": ((-0.1, 0.1), ("slider",)),
    "lengthlimit": ((0.0, 1.0), ("distance",)),
    "startangle": (0.0, ("hinge",)),
    "startposition": (0.0, ("slider",)),
    "drive": (0, ("hinge", "slider")),
    "targetangle": (0.0, ("hinge",)),
    "targetposition": (0.0, ("slider",)),
    "drivestiffness": (3000.0, ("hinge", "slider")),
    "drivedamping": (30.0, ("hinge", "slider")),
    "collide": (0, None),
}
# a nedo_joint row's primitive attributes, with what a row without one takes
JOINT_ROW = {"joint_type": "", "name": "", "anchor": (0.0, 0.0, 0.0), "anchor2": (0.0, 0.0, 0.0)}
JOINT_ROW.update(axis=(0.0, 0.0, 1.0), limit=0, limit_lower=0.0, limit_upper=0.0, start=0.0, drive=0)
JOINT_ROW.update(drive_target=0.0, drive_stiffness=0.0, drive_damping=0.0, collide=0, enabled=1)


def encode(obj):
    blobs = []

    def pack(o):
        if isinstance(o, np.ndarray):
            a = np.ascontiguousarray(o)
            blobs.append(a.tobytes())
            return {"__array__": len(blobs) - 1, "dtype": a.dtype.str, "shape": list(a.shape)}
        if isinstance(o, dict):
            return {k: pack(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [pack(v) for v in o]
        if isinstance(o, np.generic):
            return o.item()
        return o

    header = json.dumps({"body": pack(obj), "sizes": [len(b) for b in blobs]}).encode("utf-8")
    return b"".join([struct.pack("<I", len(header)), header, *blobs])


def decode(data):
    (n,) = struct.unpack_from("<I", data)
    header = json.loads(data[4 : 4 + n])
    offsets = np.cumsum([4 + n] + header["sizes"]).tolist()

    def unpack(o):
        if isinstance(o, dict) and "__array__" in o:
            i, dtype = o["__array__"], np.dtype(o["dtype"])
            a = np.frombuffer(
                data, dtype, count=(offsets[i + 1] - offsets[i]) // dtype.itemsize, offset=offsets[i]
            )
            return a.reshape(o["shape"]).copy()
        if isinstance(o, dict):
            return {k: unpack(v) for k, v in o.items()}
        if isinstance(o, list):
            return [unpack(v) for v in o]
        return o

    return unpack(header["body"])
