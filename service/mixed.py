"""Cloth triangles and tetrahedra in one upstream Model.

Upstream builds one or the other. Its solid model is already a cloth model: the solid's surface is there as faces
of no area, for contact, and the tetrahedra come on top. So the two fit in one Model: the cloth's faces with their
area, the solid's surface without, the tetrahedra, the masses added. The network sees the summed gradient of each
point, whatever it came from.
"""

from dataclasses import fields, replace

import torch
from nedo.collision.topology import contact_filter_keys, stitch_contact_filter_keys
from nedo.model import ModelBuilder, TetModelBuilder


def build(
    rest,
    faces,
    tets,
    *,
    pinned,
    stitches,
    material,
    tet_material,
    config,
    filter_rings,
    tet_density=None,
    tet_stiffness_scale=None,
):
    """rest (N, 3), faces (F, 3) of the cloth, tets (T, 4) of the solids, all on the same points"""
    n = len(rest)
    cloth = ModelBuilder(rest, faces, pinned=pinned).build(material, config, filter_rings=filter_rings)
    # the solids on their own points: upstream wants every point in a tetrahedron
    ids = tets.unique()
    local = torch.full((n,), -1, dtype=torch.long, device=rest.device)
    local[ids] = torch.arange(len(ids), device=rest.device)
    solid = TetModelBuilder(
        rest[ids].contiguous(), local[tets], tet_density=tet_density, tet_stiffness_scale=tet_stiffness_scale
    ).build(tet_material, config, filter_rings=filter_rings)
    if (cloth.vertex_mass[ids] > 0).any():
        raise ValueError("a point is in both a cloth triangle and a tetrahedron")

    surface, surface_edges = ids[solid.faces], ids[solid.edges]
    all_faces = torch.cat((cloth.faces, surface))
    all_edges = torch.cat((cloth.edges, surface_edges))
    mass = cloth.vertex_mass.clone()
    mass[ids] += solid.vertex_mass
    if (mass <= 0).any():
        raise ValueError("a point is in no triangle and no tetrahedron")
    if stitches is not None and stitches[0].numel():
        keys = stitch_contact_filter_keys(all_faces, all_edges, n, filter_rings, *stitches)
    else:
        keys = contact_filter_keys(all_faces, all_edges, n, filter_rings)
    merged = dict(
        faces=all_faces,
        edges=all_edges,
        dm_inverse=torch.cat((cloth.dm_inverse, solid.dm_inverse)),
        face_area=torch.cat((cloth.face_area, solid.face_area)),  # none on a solid's surface: no cloth force
        rest_edge_length=torch.cat((cloth.rest_edge_length, solid.rest_edge_length)),
        vertex_mass=mass,
        vertex_triangle_filter=keys[0],
        edge_edge_filter=keys[1],
        tets=ids[solid.tets],
        tet_dm_inverse=solid.tet_dm_inverse,
        tet_volume=solid.tet_volume,
        tet_stiffness_scale=solid.tet_stiffness_scale,
        tet_material=solid.tet_material,
        face_tet_ids=torch.cat((torch.full((len(cloth.faces),), -1, device=rest.device), solid.face_tet_ids)),
        graph_edges=torch.cat((cloth.edges, ids[solid.graph_edges])),
    )
    assert set(merged) <= {f.name for f in fields(cloth)}
    return replace(cloth, **merged)


def enable_cloth(energy):
    """upstream leaves the cloth's own force out when a model has tetrahedra; a mixed model needs it"""
    while not hasattr(energy, "has_cloth_elasticity"):
        energy = energy.base
    energy.has_cloth_elasticity = True


class Grouped:
    """The network run once per group of points instead of once over all of them.

    Upstream's inference scales every point's gradient by one RMS and steps every point by one learned scale.
    That is right for one object and wrong for objects of very different stiffness in one solve: the stiff one sets
    the scale of the soft one. The network trained on batches where each scene has its own two scales, so here
    each group is one such scene: its own RMS, its own step scale, its own fused kernels. A group is a range of
    points; no mesh edge may cross between groups.
    """

    def __init__(self, network, edges, ranges):
        from nedo.nn.fused import FusedOptimizer
        from nedo.nn.network import MeshGraph
        from nedo.state import History

        self.History, self.parts = History, []
        group = torch.zeros(int(ranges[-1][1]), dtype=torch.long, device=edges.device)
        for g, (a, b) in enumerate(ranges):
            group[a:b] = g
        if (group[edges[:, 0]] != group[edges[:, 1]]).any():
            raise ValueError("a mesh edge joins two groups: a group must hold whole pieces")
        for g, (a, b) in enumerate(ranges):
            e = edges[group[edges[:, 0]] == g] - a
            loops = torch.arange(b - a, device=edges.device).expand(2, -1)
            graph = MeshGraph.build(torch.cat((e.T, e.T.flip(0), loops), dim=1), b - a)
            # the fused kernels are for upstream's network size; another one runs as it is
            fused = FusedOptimizer(network, graph, b - a) if FusedOptimizer.supports(network) else network
            self.parts.append((a, b, fused, graph))

    def history(self, network, positions):
        """the start history, one step scale per group"""
        h = network.initial_history(positions[None])
        return self.History(h.last_gradient, h.last_update, h.log_scale.repeat(1, len(self.parts), 1))

    def __call__(self, *, gradient, history, pinned, graph):
        updates, raws, scales = [], [], []
        for g, (a, b, fused, part) in enumerate(self.parts):
            h = self.History(
                history.last_gradient[:, a:b], history.last_update[:, a:b], history.log_scale[:, g : g + 1]
            )
            update, out = fused(gradient=gradient[:, a:b], history=h, pinned=pinned[a:b], graph=part)
            updates.append(update)
            raws.append(out.last_gradient)
            scales.append(out.log_scale)
        update = torch.cat(updates, dim=1)
        return update, self.History(torch.cat(raws, dim=1), update, torch.cat(scales, dim=1))
