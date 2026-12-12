"""Penalties upstream doesn't have, added to its energy the way its StitchEnergy is: wrap the energy,
add our values and gradients to its own. The network only sees the summed gradient."""

import math

import torch
import warp as wp
from nedo.energy import StitchEnergy
from nedo.warp_utils import KernelLauncher, from_torch, warp_stream

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _stitch_rows(
    x: wp.array[wp.vec3],
    indices: wp.array2d[wp.int64],
    ratios: wp.array[float],
    stiffness: wp.array[float],
    ids: wp.array[wp.int64],
    targets: wp.array[wp.vec3],
    attachment_stiffness: wp.array[float],
    values: wp.array[float],
    gradient: wp.array[wp.vec3],
):
    """upstream's _stitch_constraints with a stiffness per row"""
    row = wp.tid()
    if row < indices.shape[0]:
        i, j, k = indices[row, 0], indices[row, 1], indices[row, 2]
        r = ratios[row]
        gap = (x[i] - x[j]) - r * (x[k] - x[j])
        if values.shape[0] > 0:
            wp.atomic_add(values, 0, 0.5 * stiffness[row] * wp.dot(gap, gap))
        if gradient.shape[0] > 0:
            force = stiffness[row] * gap
            wp.atomic_add(gradient, i, force)
            wp.atomic_add(gradient, j, -(1.0 - r) * force)
            wp.atomic_add(gradient, k, -r * force)
    if row < ids.shape[0]:
        gap = x[ids[row]] - targets[row]
        if values.shape[0] > 0:
            wp.atomic_add(values, 1, 0.5 * attachment_stiffness[row] * wp.dot(gap, gap))
        if gradient.shape[0] > 0:
            wp.atomic_add(gradient, ids[row], attachment_stiffness[row] * gap)


class StitchRows(StitchEnergy):
    """upstream's StitchEnergy with stiffness (n,) per stitch and attachment_stiffness (m,) per attachment.
    The service points the name upstream's CUDA graph rebuilds it by at this class."""

    def __init__(self, base, indices, ratios, stiffness, attachment_ids, attachment_stiffness):
        super().__init__(
            base, indices, ratios, stiffness.contiguous(), attachment_ids, attachment_stiffness.contiguous()
        )
        if len(self.stiffness) != len(self.indices):
            raise ValueError(f"{len(self.stiffness)} stitch stiffnesses for {len(self.indices)} stitches")
        if len(self.attachment_stiffness) != len(self.attachment_ids):
            raise ValueError(
                f"{len(self.attachment_stiffness)} attachment stiffnesses for {len(self.attachment_ids)} attachments"
            )
        self._stiffness_wp = from_torch(self.stiffness)
        self._attachment_stiffness_wp = from_torch(self.attachment_stiffness)

    def _constraints(self, candidate, values, gradient):
        if len(self.attachment_ids) and self.targets is None:
            raise ValueError("body attachment targets must be set before evaluation")
        count = max(len(self.indices), len(self.attachment_ids))
        if count:
            targets = self._empty_targets_wp if self.targets is None else (self.targets, wp.vec3)
            with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
                self.launcher.launch(
                    _stitch_rows,
                    count,
                    inputs=[
                        (candidate, wp.vec3),
                        self._indices_wp,
                        self._ratios_wp,
                        self._stiffness_wp,
                        self._ids_wp,
                        targets,
                        self._attachment_stiffness_wp,
                        values,
                        (gradient, wp.vec3),
                    ],
                )


@wp.kernel
def _distance(
    x: wp.array[wp.vec3],
    pairs: wp.array2d[wp.int64],
    rest: wp.array[float],
    k: wp.array[float],
    values: wp.array[float],
    gradient: wp.array[wp.vec3],
):
    """0.5 k (|xi - xj| - rest)^2 per pair"""
    row = wp.tid()
    i, j = pairs[row, 0], pairs[row, 1]
    d = x[i] - x[j]
    length = wp.length(d)
    gap = length - rest[row]
    if values.shape[0] > 0:
        wp.atomic_add(values, 0, 0.5 * k[row] * gap * gap)
    if gradient.shape[0] > 0 and length > 1.0e-12:
        g = k[row] * gap / length * d
        wp.atomic_add(gradient, i, g)
        wp.atomic_add(gradient, j, -g)


@wp.kernel
def _zero(a: wp.array[float]):
    a[wp.tid()] = 0.0


@wp.kernel
def _volume(
    x: wp.array[wp.vec3], tris: wp.array2d[wp.int64], group: wp.array[wp.int64], volume: wp.array[float]
):
    """signed volume of each closed group, its outward triangles' tetrahedra to the origin"""
    row = wp.tid()
    a, b, c = x[tris[row, 0]], x[tris[row, 1]], x[tris[row, 2]]
    wp.atomic_add(volume, int(group[row]), wp.dot(a, wp.cross(b, c)) / 6.0)


@wp.kernel
def _pressure(
    x: wp.array[wp.vec3],
    tris: wp.array2d[wp.int64],
    group: wp.array[wp.int64],
    volume: wp.array[float],
    target: wp.array[float],
    k: wp.array[float],
    values: wp.array[float],
    gradient: wp.array[wp.vec3],
):
    """0.5 k V0 (V / V0 - 1)^2 per group: k is a bulk modulus in Pa, the gradient k (V / V0 - 1) dV/dx"""
    row = wp.tid()
    g = int(group[row])
    strain = volume[g] / target[g] - 1.0
    if values.shape[0] > 0 and row == 0:
        for n in range(target.shape[0]):
            s = volume[n] / target[n] - 1.0
            wp.atomic_add(values, 1, 0.5 * k[n] * target[n] * s * s)
    if gradient.shape[0] > 0:
        ia, ib, ic = tris[row, 0], tris[row, 1], tris[row, 2]
        a, b, c = x[ia], x[ib], x[ic]
        p = k[g] * strain / 6.0
        wp.atomic_add(gradient, ia, p * wp.cross(b, c))
        wp.atomic_add(gradient, ib, p * wp.cross(c, a))
        wp.atomic_add(gradient, ic, p * wp.cross(a, b))


@wp.kernel
def _grab(
    x: wp.array[wp.vec3],
    ids: wp.array[wp.int64],
    targets: wp.array[wp.vec3],
    k: wp.array[float],
    values: wp.array[float],
    gradient: wp.array[wp.vec3],
):
    """0.5 k |x - target|^2 per slot; a slot with k 0 holds nothing"""
    row = wp.tid()
    if k[row] > 0.0:
        gap = x[ids[row]] - targets[row]
        if values.shape[0] > 0:
            wp.atomic_add(values, 2, 0.5 * k[row] * wp.dot(gap, gap))
        if gradient.shape[0] > 0:
            wp.atomic_add(gradient, ids[row], k[row] * gap)


@wp.kernel
def _wind(
    x: wp.array[wp.vec3],
    inertial: wp.array[wp.vec3],
    current: wp.array[wp.vec3],
    mass: wp.array[float],
    wind: wp.array[wp.vec3],
    dt: float,
    pull: float,
    values: wp.array[float],
    gradient: wp.array[wp.vec3],
):
    """a POP Wind's air resistance: over the step each point's velocity goes the part pull of its way to the
    wind's. inertial - current is the velocity times dt, so this is the force that moves the inertia term's
    target by that much; no wind, no force"""
    i = wp.tid()
    if wp.length_sq(wind[0]) > 0.0:
        force = mass[i] * pull * (wind[0] * dt - (inertial[i] - current[i])) / (dt * dt)
        if values.shape[0] > 0:
            wp.atomic_add(values, 3, -wp.dot(force, x[i]))
        if gradient.shape[0] > 0:
            gradient[i] = gradient[i] - force


def wind_pull(drag, dt):
    """Wind Drag, per second, as the part of its way to the wind's velocity a point's velocity goes in a step dt"""
    return 1.0 - math.exp(-drag * dt)


def volumes(x, tris, group, count):
    """the volume of each group, for the target volumes at rest"""
    out = x.new_zeros(count)
    wp.launch(
        _volume,
        len(tris),
        inputs=[from_torch(x, dtype=wp.vec3), from_torch(tris), from_torch(group), from_torch(out)],
        device=str(x.device),
    )
    return out


class ExtraEnergy:
    """distance: pairs (n, 2), rest (n,), stiffness (n,), N/m.
    pressure: triangles (m, 3) wound outward, group (m,), per group target volume and stiffness, Pa.
    grab: ids (s,), targets (s, 3), stiffness (s,), N/m: slots a hand holds points by, written in place between
    steps, so the CUDA graph that read them once keeps reading what is there now.
    wind: point masses (n,), the wind's velocity (1, 3), written in place too, the time step and the part of
    the way to the wind's velocity a step takes."""

    def __init__(self, base, distance=None, pressure=None, grab=None, wind=None):
        wp.init()
        self.base = base
        self.launcher = KernelLauncher()
        like = next(t for t in (*(distance or ()), *(pressure or ()), *(grab or ())) if torch.is_tensor(t))
        self.empty_values = like.new_empty(0, dtype=torch.float32)
        self.empty_vectors = like.new_empty((0, 3), dtype=torch.float32)
        self.distance = None
        if distance is not None:
            pairs, rest, k = distance
            self.distance = tuple(t.contiguous() for t in (pairs, rest, k))
        self.pressure = None
        if pressure is not None:
            tris, group, target, k = pressure
            self.pressure = tuple(t.contiguous() for t in (tris, group, target, k))
            self.volume = target.new_zeros(len(target))
        self.grab, self.wind = grab, wind

    def _add(self, candidate, inertial, current, values, gradient):
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            if self.distance is not None:
                pairs, rest, k = self.distance
                self.launcher.launch(
                    _distance, len(pairs), [(candidate, wp.vec3), pairs, rest, k, values, (gradient, wp.vec3)]
                )
            if self.pressure is not None:
                tris, group, target, k = self.pressure
                self.launcher.launch(_zero, len(self.volume), [self.volume])
                self.launcher.launch(_volume, len(tris), [(candidate, wp.vec3), tris, group, self.volume])
                self.launcher.launch(
                    _pressure,
                    len(tris),
                    [(candidate, wp.vec3), tris, group, self.volume, target, k, values, (gradient, wp.vec3)],
                )
            if self.grab is not None:
                ids, targets, k = self.grab
                self.launcher.launch(
                    _grab,
                    len(ids),
                    [(candidate, wp.vec3), ids, (targets, wp.vec3), k, values, (gradient, wp.vec3)],
                )
            if self.wind is not None:
                mass, velocity, dt, pull = self.wind
                self.launcher.launch(
                    _wind,
                    len(mass),
                    [
                        (candidate, wp.vec3),
                        (inertial, wp.vec3),
                        (current, wp.vec3),
                        mass,
                        (velocity, wp.vec3),
                        dt,
                        pull,
                        values,
                        (gradient, wp.vec3),
                    ],
                )

    @torch.no_grad()
    def evaluate(self, candidate, inertial, current, *args, **kwargs):
        value, terms = self.base.evaluate(candidate, inertial, current, *args, **kwargs)
        values = candidate.new_zeros(4)
        self._add(candidate, inertial, current, values, self.empty_vectors)
        if self.distance is not None:
            terms["distance"] = values[0]
        if self.pressure is not None:
            terms["pressure"] = values[1]
        return value + values.sum(), terms

    @torch.no_grad()
    def gradient(self, candidate, inertial, current, *args, **kwargs):
        gradient = self.base.gradient(candidate, inertial, current, *args, **kwargs)
        self._add(candidate, inertial, current, self.empty_values, gradient)
        return gradient
