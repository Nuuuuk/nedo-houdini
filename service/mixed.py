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


def varied(cloth, density=None, stiffness_scale=None, bend_scale=None):
    """a cloth model with values per point, each (N,): density in kg/m2, and what multiplies the stretch and area
    stiffness and the bend stiffness. Upstream keeps mass per point, area per face and a bend weight per hinge,
    which the energy reads as they are: a face takes the mean of its points, a hinge of its four."""
    out = {}
    if density is not None:
        out["vertex_mass"] = cloth.vertex_mass / cloth.material.density * density
    if stiffness_scale is not None:
        out["face_area"] = cloth.face_area * stiffness_scale[cloth.faces].mean(1)
    if bend_scale is not None and len(cloth.bending_weight):
        out["bending_weight"] = cloth.bending_weight * bend_scale[cloth.bending_indices.long()].mean(1)
    return replace(cloth, **out) if out else cloth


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
    cloth_values=None,
):
    """rest (N, 3), faces (F, 3) of the cloth, tets (T, 4) of the solids, all on the same points"""
    n = len(rest)
    cloth = ModelBuilder(rest, faces, pinned=pinned).build(material, config, filter_rings=filter_rings)
    cloth = varied(cloth, **(cloth_values or {}))
    # the solids on their own points: upstream wants every point in a tetrahedron
    ids = tets.unique()
    local = torch.full((n,), -1, dtype=torch.long, device=rest.device)
    local[ids] = torch.arange(len(ids), device=rest.device)
    solid = TetModelBuilder(
        rest[ids].contiguous(), local[tets], tet_density=tet_density, tet_stiffness_scale=tet_stiffness_scale
    ).build(tet_material, config, filter_rings=filter_rings)
    if (cloth.vertex_mass[ids] > 0).any():
        raise ValueError(
            "a point is used by both a polygon and a tetrahedron. Cloth and soft bodies have to be separate "
            "pieces: to join them, stitch or glue them with NeDO Constraints"
        )

    surface, surface_edges = ids[solid.faces], ids[solid.edges]
    all_faces = torch.cat((cloth.faces, surface))
    all_edges = torch.cat((cloth.edges, surface_edges))
    mass = cloth.vertex_mass.clone()
    mass[ids] += solid.vertex_mass
    if (mass <= 0).any():
        raise ValueError("a point is used by no polygon and no tetrahedron. Remove unused points first")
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
    """The network with a scale per group of points instead of one over all of them.

    Upstream's inference scales every point's gradient by one RMS and steps every point by one learned scale.
    That is right for one object and wrong for objects of very different stiffness in one solve: the stiff one sets
    the scale of the soft one. The network trained on batches where each scene has its own two scales, so here
    each group is one such scene: its own RMS and its own step scale. A group is a range of points; no mesh edge
    may cross between groups. It is one call whatever the number of groups: upstream's fused kernels with a group
    per block (packed.Fused), or, for a network they are not made for, upstream's own packed path.
    """

    def __init__(self, network, edges, ranges):
        from nedo.nn.fused import FusedOptimizer
        from nedo.state import History

        self.network, self.History = network, History
        self.lengths = torch.tensor([b - a for a, b in ranges], device=edges.device)
        self.group = torch.repeat_interleave(torch.arange(len(ranges), device=edges.device), self.lengths)
        if (self.group[edges[:, 0]] != self.group[edges[:, 1]]).any():
            raise ValueError("a mesh edge joins two groups: a group must hold whole pieces")
        self.fused = None
        if FusedOptimizer.supports(network):
            import packed

            self.fused = packed.Fused(network, edges, ranges)

    def history(self, network, positions):
        """the start history, one step scale per group"""
        h = network.initial_history(positions[None])
        return self.History(h.last_gradient, h.last_update, h.log_scale.repeat(1, len(self.lengths), 1))

    def __call__(self, *, gradient, history, pinned, graph):
        if self.fused is not None:
            return self.fused(gradient=gradient, history=history, pinned=pinned, graph=graph)
        from nedo.nn.network import packed_node_features

        h = self.History(history.last_gradient[0], history.last_update[0], history.log_scale[0][:, None])
        features, raw = packed_node_features(
            gradient=gradient[0], history=h, pinned=pinned, lengths=self.lengths, node_ids=self.group
        )
        update, log_scale = self.network.forward_packed(
            features, graph, h.log_scale, self.lengths, self.group
        )
        update = update.to(gradient.dtype)[None]
        return update, self.History(raw[None], update, log_scale.squeeze(1)[None].to(history.log_scale.dtype))
