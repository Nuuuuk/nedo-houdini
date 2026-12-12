"""Messages between Houdini and the service: a JSON header, then the raw bytes of every array in it. And what
the two sides agree on: the service imports this file from the same checkout."""

import json
import struct

import numpy as np

SERVICE_VERSION = 28  # the node takes a service of this version only
GRAB_SLOTS = 256  # the most points a grab holds: fixed slots, which the service's recorded steps read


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
