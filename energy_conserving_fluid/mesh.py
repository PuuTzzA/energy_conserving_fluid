"""3D Simplicial (Tetrahedral) Mesh and Voronoi Dual Construction.

Implements the primal tetrahedral mesh T and Voronoi circumcentric dual V
from Mullen et al. (2009), Section 2.3, Figure 3, and Appendix A:
- Primal elements: vertices V, canonical edges E (a < b), canonical faces F
  (a < b < c), and positively oriented tetrahedra T.
- Dual elements: tet circumcenters c_i, dual edges h_ij (between adjacent tet
  circumcenters, or tet circumcenter to face circumcenter on boundary faces),
  dual faces s_e around each edge e, and quad intersections w_{e,j} = s_e cap T_j.
- Supports strictly well-centered Body-Centered Cubic (BCC) tetrahedral lattices
  (periodic 3-torus or bounded / SDF-carved domains) and arbitrary 3D Delaunay
  tetrahedral meshes with optional local barycentric fallback (Sec. 4).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from .tensor_utils import TorchMeshCache


@dataclass
class SimplicialMesh3D:
    """Primal 3D tetrahedral mesh with precomputed Voronoi dual and advection table."""

    # Primal topology & coordinates
    vertices: np.ndarray            # (N_v, 3) float64
    edges: np.ndarray               # (N_e, 2) int32, canonical a < b
    faces: np.ndarray               # (N_f, 3) int32, canonical a < b < c
    tets: np.ndarray                # (N_t, 4) int32, positively oriented

    # Connectivity
    face_tets: np.ndarray           # (N_f, 2) int32; slot 1 is -1 on boundary faces
    tet_faces: np.ndarray           # (N_t, 4) int32; 4 face indices per tet
    tet_face_signs: np.ndarray      # (N_t, 4) int8; +1 if face normal points OUT of tet
    face_edges: np.ndarray          # (N_f, 3) int32; 3 edge indices per face
    face_edge_signs: np.ndarray     # (N_f, 3) int8; +1 if canonical edge agrees with +RH boundary
    is_boundary_face: np.ndarray    # (N_f,) bool
    is_boundary_edge: np.ndarray    # (N_e,) bool

    # Primal geometry
    edge_lengths: np.ndarray        # (N_e,) float64 |e|
    edge_midpoints: np.ndarray      # (N_e, 3) float64 c_e
    edge_tangents: np.ndarray       # (N_e, 3) float64 unit tangent e_hat
    face_areas: np.ndarray          # (N_f,) float64 |f_ij|
    face_normals: np.ndarray        # (N_f, 3) float64 unit normal n_f
    face_circumcenters: np.ndarray  # (N_f, 3) float64 c_ij
    tet_volumes: np.ndarray         # (N_t,) float64 |T_i|
    tet_circumcenters: np.ndarray   # (N_t, 3) float64 c_i

    # Dual Voronoi geometry
    dual_edge_lengths: np.ndarray   # (N_f,) float64 |h_ij|
    dual_face_areas: np.ndarray     # (N_e,) float64 |s_e|

    # Precomputed per-(edge, tet) advection interaction table (6 entries per tet)
    adv_edge: np.ndarray            # (N_p,) int32 edge index e
    adv_tet: np.ndarray             # (N_p,) int32 tet index j
    adv_fa: np.ndarray              # (N_p,) int32 first consecutive face f_ij in +RH around e_hat
    adv_fb: np.ndarray              # (N_p,) int32 second consecutive face f_jk in +RH around e_hat
    adv_sa: np.ndarray              # (N_p,) float64 d1[f_a, e] in {+1, -1}
    adv_sb: np.ndarray              # (N_p,) float64 d1[f_b, e] in {+1, -1}
    adv_weight: np.ndarray          # (N_p,) float64 (2/3) * |w_{e,j}| / (|s_e| * |T_j|)
    adv_quad_area: np.ndarray       # (N_p,) float64 |w_{e,j}|

    # Precomputed linear velocity reconstruction matrix per tet: U_t = R_t @ F[tet_faces[t]]
    vel_recon_matrix: np.ndarray    # (N_t, 3, 4) float64

    # Domain metadata
    periodic_box: Optional[np.ndarray] = None
    num_barycentric_fallbacks: int = 0

    # Lazy internal caches (excluded from repr)
    _bary_lookup_cache: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = field(
        default=None, init=False, repr=False
    )
    _torch_cache: Dict[Tuple[torch.device, torch.dtype], TorchMeshCache] = field(
        default_factory=dict, init=False, repr=False
    )

    @property
    def n_vertices(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def n_edges(self) -> int:
        return int(self.edges.shape[0])

    @property
    def n_faces(self) -> int:
        return int(self.faces.shape[0])

    @property
    def n_tets(self) -> int:
        return int(self.tets.shape[0])


def wrap_minimum_image(
    displacement: np.ndarray,
    periodic_box: Optional[np.ndarray],
) -> np.ndarray:
    """Wrap displacement vectors via minimum-image convention on periodic boxes."""
    if periodic_box is None:
        return displacement
    return displacement - periodic_box * np.round(displacement / periodic_box)


def _orient_tetrahedra(
    vertices: np.ndarray,
    tets: np.ndarray,
    periodic_box: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Orient all tetrahedra positively and discard zero-volume coplanar slivers.

    Returns (tets, p0, e1, e2, e3, tet_volumes).
    """
    tets_oriented = np.asarray(tets, dtype=np.int32).copy()

    p0 = vertices[tets_oriented[:, 0]]
    e1 = wrap_minimum_image(vertices[tets_oriented[:, 1]] - p0, periodic_box)
    e2 = wrap_minimum_image(vertices[tets_oriented[:, 2]] - p0, periodic_box)
    e3 = wrap_minimum_image(vertices[tets_oriented[:, 3]] - p0, periodic_box)

    signed_vol6 = np.sum(e1 * np.cross(e2, e3), axis=1)
    is_negative = signed_vol6 < 0.0
    if np.any(is_negative):
        # Swap local vertices 2 and 3 to flip tet orientation sign
        v2_old = tets_oriented[is_negative, 2].copy()
        v3_old = tets_oriented[is_negative, 3].copy()
        tets_oriented[is_negative, 2] = v3_old
        tets_oriented[is_negative, 3] = v2_old

        e2 = wrap_minimum_image(vertices[tets_oriented[:, 2]] - p0, periodic_box)
        e3 = wrap_minimum_image(vertices[tets_oriented[:, 3]] - p0, periodic_box)
        signed_vol6 = np.sum(e1 * np.cross(e2, e3), axis=1)

    is_nondegenerate = signed_vol6 > 1e-15
    if not np.all(is_nondegenerate):
        if not np.any(is_nondegenerate):
            raise ValueError("All tetrahedra are degenerate (zero volume).")
        tets_oriented = tets_oriented[is_nondegenerate]
        p0 = p0[is_nondegenerate]
        e1 = e1[is_nondegenerate]
        e2 = e2[is_nondegenerate]
        e3 = e3[is_nondegenerate]
        signed_vol6 = signed_vol6[is_nondegenerate]

    tet_volumes = signed_vol6 / 6.0
    return tets_oriented, p0, e1, e2, e3, tet_volumes


def _compute_tet_circumcenters(
    p0: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    e3: np.ndarray,
    fallback_barycentric: bool,
) -> Tuple[np.ndarray, int]:
    """Compute tet circumcenters with optional local barycentric fallback (Sec. 4).

    For each tet with anchor p0 and edge vectors (e1, e2, e3), the circumcenter
    offset delta = c - p0 satisfies:
        2 * [e1; e2; e3] @ delta = [|e1|^2; |e2|^2; |e3|^2].
    """
    system_matrix = 2.0 * np.stack([e1, e2, e3], axis=1)
    rhs = np.stack(
        [
            np.sum(e1 * e1, axis=1),
            np.sum(e2 * e2, axis=1),
            np.sum(e3 * e3, axis=1),
        ],
        axis=1,
    )
    delta = np.linalg.solve(system_matrix, rhs[..., None]).squeeze(-1)
    circumcenters = p0 + delta

    num_fallbacks = 0
    if fallback_barycentric:
        # Express delta in the edge basis [e1, e2, e3] to inspect barycentric coords
        edge_basis = np.stack([e1, e2, e3], axis=2)
        lam123 = np.linalg.solve(edge_basis, delta[..., None]).squeeze(-1)
        lam0 = 1.0 - np.sum(lam123, axis=1)

        is_outside = (lam0 <= 1e-9) | np.any(lam123 <= 1e-9, axis=1)
        num_fallbacks = int(np.sum(is_outside))
        if num_fallbacks > 0:
            bary_offset = 0.25 * (e1[is_outside] + e2[is_outside] + e3[is_outside])
            circumcenters[is_outside] = p0[is_outside] + bary_offset

    return circumcenters, num_fallbacks


def _compute_triangle_circumcenters(
    p0: np.ndarray,
    ab: np.ndarray,
    ac: np.ndarray,
    fallback_barycentric: bool,
) -> np.ndarray:
    """Compute 3D triangle circumcenters with optional barycentric fallback."""
    cross_vec = np.cross(ab, ac)
    cross_sq = np.sum(cross_vec * cross_vec, axis=1, keepdims=True)
    ab_sq = np.sum(ab * ab, axis=1, keepdims=True)
    ac_sq = np.sum(ac * ac, axis=1, keepdims=True)

    numerator = np.cross(cross_vec, ab) * ac_sq + np.cross(ac, cross_vec) * ab_sq
    delta = numerator / (2.0 * cross_sq)
    face_centers = p0 + delta

    if fallback_barycentric:
        d00 = np.sum(ab * ab, axis=1)
        d01 = np.sum(ab * ac, axis=1)
        d11 = np.sum(ac * ac, axis=1)
        d20 = np.sum(delta * ab, axis=1)
        d21 = np.sum(delta * ac, axis=1)
        denom = d00 * d11 - d01 * d01

        bary_v = (d11 * d20 - d01 * d21) / denom
        bary_w = (d00 * d21 - d01 * d20) / denom
        bary_u = 1.0 - bary_v - bary_w

        is_outside = (bary_u <= 1e-9) | (bary_v <= 1e-9) | (bary_w <= 1e-9)
        if np.any(is_outside):
            face_centers[is_outside] = (
                p0[is_outside] + (ab[is_outside] + ac[is_outside]) / 3.0
            )

    return face_centers


def _extract_faces_and_geometry(
    vertices: np.ndarray,
    tets: np.ndarray,
    periodic_box: Optional[np.ndarray],
    fallback_barycentric: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract unique canonical faces (a < b < c) and compute face geometry.

    Returns (faces, tet_faces, face_areas, face_normals, face_circumcenters, face_centroids).
    """
    n_tets = tets.shape[0]
    local_face_vertices = np.array(
        [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]],
        dtype=np.int32,
    )
    all_tet_faces = tets[:, local_face_vertices].reshape(-1, 3)
    sorted_faces = np.sort(all_tet_faces, axis=1)

    faces, inverse_indices = np.unique(sorted_faces, axis=0, return_inverse=True)
    faces = faces.astype(np.int32)
    tet_faces = inverse_indices.reshape(n_tets, 4).astype(np.int32)

    fp0 = vertices[faces[:, 0]]
    fab = wrap_minimum_image(vertices[faces[:, 1]] - fp0, periodic_box)
    fac = wrap_minimum_image(vertices[faces[:, 2]] - fp0, periodic_box)

    face_cross = np.cross(fab, fac)
    face_cross_norm = np.linalg.norm(face_cross, axis=1)
    if np.any(face_cross_norm <= 1e-15):
        raise ValueError("Degenerate triangular face encountered.")

    face_areas = 0.5 * face_cross_norm
    face_normals = face_cross / face_cross_norm[:, None]
    face_circumcenters = _compute_triangle_circumcenters(
        fp0, fab, fac, fallback_barycentric=fallback_barycentric
    )
    face_centroids = fp0 + (fab + fac) / 3.0

    return faces, tet_faces, face_areas, face_normals, face_circumcenters, face_centroids


def _compute_face_tet_connectivity(
    n_faces: int,
    tet_faces: np.ndarray,
    tet_centroids: np.ndarray,
    face_centroids: np.ndarray,
    face_normals: np.ndarray,
    periodic_box: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute outward face signs per tet and the two incident tets per face.

    Convention:
    - `tet_face_signs[t, k]` is +1 if `face_normals[f]` points OUT of tet `t`, else -1.
    - `face_tets[f, 0]` is the tet where `face_normals[f]` points OUT (+1).
    - `face_tets[f, 1]` is the tet where `face_normals[f]` points IN (-1), or -1 on
      boundary faces (where the single incident tet is always placed in slot 0).
    """
    n_tets = tet_faces.shape[0]
    tet_ids = np.repeat(np.arange(n_tets, dtype=np.int32), 4)
    face_ids = tet_faces.ravel()

    outward_vec = wrap_minimum_image(
        face_centroids[face_ids] - tet_centroids[tet_ids],
        periodic_box,
    )
    dot_products = np.sum(face_normals[face_ids] * outward_vec, axis=1)
    signs_flat = np.where(dot_products >= 0.0, 1, -1).astype(np.int8)
    tet_face_signs = signs_flat.reshape(n_tets, 4)

    face_tets = np.full((n_faces, 2), -1, dtype=np.int32)
    is_outward = signs_flat > 0
    is_inward = ~is_outward

    face_tets[face_ids[is_outward], 0] = tet_ids[is_outward]
    face_tets[face_ids[is_inward], 1] = tet_ids[is_inward]

    # Boundary faces always store their single incident tet in slot 0
    only_slot_one = (face_tets[:, 0] == -1) & (face_tets[:, 1] != -1)
    if np.any(only_slot_one):
        face_tets[only_slot_one, 0] = face_tets[only_slot_one, 1]
        face_tets[only_slot_one, 1] = -1

    is_boundary_face = face_tets[:, 1] == -1
    return face_tets, tet_face_signs, is_boundary_face


def _compute_dual_edge_lengths(
    face_tets: np.ndarray,
    is_boundary_face: np.ndarray,
    tet_circumcenters: np.ndarray,
    face_circumcenters: np.ndarray,
    face_normals: np.ndarray,
    periodic_box: Optional[np.ndarray],
) -> np.ndarray:
    """Compute dual edge lengths |h_ij| for interior and boundary faces.

    - Interior face: signed normal projection (c_j - c_i) . n_f. Equals |c_j - c_i|
      when circumcentric and preserves exact volume sum_f |f| h_f / 3 == Vol(Omega)
      even under local barycentric fallback.
    - Boundary face: perpendicular distance |(c_f - c_i) . n_f|.
    """
    n_faces = face_tets.shape[0]
    dual_edge_lengths = np.zeros(n_faces, dtype=np.float64)

    is_interior = ~is_boundary_face
    if np.any(is_interior):
        tet_out = face_tets[is_interior, 0]
        tet_in = face_tets[is_interior, 1]
        diff = wrap_minimum_image(
            tet_circumcenters[tet_in] - tet_circumcenters[tet_out],
            periodic_box,
        )
        dual_edge_lengths[is_interior] = np.sum(
            diff * face_normals[is_interior], axis=1
        )

    if np.any(is_boundary_face):
        tet_owner = face_tets[is_boundary_face, 0]
        diff = wrap_minimum_image(
            face_circumcenters[is_boundary_face] - tet_circumcenters[tet_owner],
            periodic_box,
        )
        dual_edge_lengths[is_boundary_face] = np.abs(
            np.sum(diff * face_normals[is_boundary_face], axis=1)
        )

    if np.any(dual_edge_lengths <= 1e-14):
        raise ValueError(
            "Non-positive dual edge length encountered (co-spherical or inverted "
            "adjacent tets). Use a well-centered BCC mesh, enable "
            "fallback_barycentric=True, or perturb Delaunay points."
        )

    return dual_edge_lengths


def _extract_edges_and_geometry(
    vertices: np.ndarray,
    faces: np.ndarray,
    is_boundary_face: np.ndarray,
    periodic_box: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract unique canonical edges (a < b), d1 incidence, and edge geometry.

    For canonical face (a, b, c) with a < b < c and normal (b - a) x (c - a):
      - edge (a -> b) agrees with +RH boundary  => sign +1
      - edge (b -> c) agrees with +RH boundary  => sign +1
      - edge (c -> a) opposes canonical (a -> c) => sign -1.
    """
    n_faces = faces.shape[0]
    e01 = faces[:, [0, 1]]
    e12 = faces[:, [1, 2]]
    e02 = faces[:, [0, 2]]
    all_face_edges = np.stack([e01, e12, e02], axis=1).reshape(-1, 2)

    edges, inverse_indices = np.unique(all_face_edges, axis=0, return_inverse=True)
    edges = edges.astype(np.int32)
    n_edges = edges.shape[0]

    face_edges = inverse_indices.reshape(n_faces, 3).astype(np.int32)
    base_signs = np.array([1, 1, -1], dtype=np.int8)
    face_edge_signs = np.tile(base_signs, (n_faces, 1))

    ep0 = vertices[edges[:, 0]]
    edge_vectors = wrap_minimum_image(vertices[edges[:, 1]] - ep0, periodic_box)
    edge_lengths = np.linalg.norm(edge_vectors, axis=1)
    edge_tangents = edge_vectors / edge_lengths[:, None]
    edge_midpoints = ep0 + 0.5 * edge_vectors

    is_boundary_edge = np.zeros(n_edges, dtype=bool)
    if np.any(is_boundary_face):
        boundary_edge_ids = face_edges[is_boundary_face].ravel()
        is_boundary_edge[boundary_edge_ids] = True

    return (
        edges,
        face_edges,
        face_edge_signs,
        edge_lengths,
        edge_midpoints,
        edge_tangents,
        is_boundary_edge,
    )


def _build_advection_table(
    vertices: np.ndarray,
    edges: np.ndarray,
    tets: np.ndarray,
    tet_faces: np.ndarray,
    face_edges: np.ndarray,
    face_edge_signs: np.ndarray,
    edge_midpoints: np.ndarray,
    edge_tangents: np.ndarray,
    face_circumcenters: np.ndarray,
    tet_circumcenters: np.ndarray,
    tet_volumes: np.ndarray,
    periodic_box: Optional[np.ndarray],
    advection_coeff: float,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Precompute the per-(edge, tet) advection table (Mullen et al. 2009, Sec. 3.2 & App. A).

    Each tetrahedron has 6 edges, and each edge is shared by exactly 2 faces of that tet.
    For each (edge e, tet T_j) pair we record:
      - consecutive faces (f_a, f_b) ordered in the +RH sense around e_hat
      - d1 incidence signs (s_a, s_b) in {+1, -1}
      - projected dual quad area |w_{e,j}| = area(c_e, c_{f_a}, c_j, c_{f_b})
      - weight W_{e,j} = (2/3) * |w_{e,j}| / (|s_e| * |T_j|).
    """
    n_tets = tets.shape[0]
    n_edges = edges.shape[0]

    # Local faces are f0=(0,1,2), f1=(0,1,3), f2=(0,2,3), f3=(1,2,3).
    # Each tuple gives (local_face_1, local_face_2, va, vb, opp_v_in_f1, opp_v_in_f2).
    tet_edge_pairs = [
        (0, 1, 0, 1, 2, 3),
        (0, 2, 0, 2, 1, 3),
        (0, 3, 1, 2, 0, 3),
        (1, 2, 0, 3, 1, 2),
        (1, 3, 1, 3, 0, 2),
        (2, 3, 2, 3, 0, 1),
    ]

    # Sorted 1D key lookup mapping canonical vertex pair (lo, hi) -> edge index
    vertex_stride = int(vertices.shape[0]) + 1
    edge_keys = edges[:, 0].astype(np.int64) * vertex_stride + edges[:, 1].astype(np.int64)
    edge_sort_order = np.argsort(edge_keys)
    sorted_edge_keys = edge_keys[edge_sort_order]

    def lookup_edge_indices(va: np.ndarray, vb: np.ndarray) -> np.ndarray:
        lo = np.minimum(va, vb).astype(np.int64)
        hi = np.maximum(va, vb).astype(np.int64)
        query_keys = lo * vertex_stride + hi
        positions = np.searchsorted(sorted_edge_keys, query_keys)
        return edge_sort_order[positions].astype(np.int32)

    n_pairs = 6 * n_tets
    adv_edge = np.empty(n_pairs, dtype=np.int32)
    adv_tet = np.empty(n_pairs, dtype=np.int32)
    adv_fa = np.empty(n_pairs, dtype=np.int32)
    adv_fb = np.empty(n_pairs, dtype=np.int32)
    adv_sa = np.empty(n_pairs, dtype=np.float64)
    adv_sb = np.empty(n_pairs, dtype=np.float64)
    adv_quad_area = np.empty(n_pairs, dtype=np.float64)

    all_tet_indices = np.arange(n_tets, dtype=np.int32)

    for pair_idx, (lf1, lf2, lva, lvb, lopp1, lopp2) in enumerate(tet_edge_pairs):
        out_slice = slice(pair_idx * n_tets, (pair_idx + 1) * n_tets)

        face_1 = tet_faces[:, lf1]
        face_2 = tet_faces[:, lf2]
        edge_idx = lookup_edge_indices(tets[:, lva], tets[:, lvb])

        ce = edge_midpoints[edge_idx]
        ehat = edge_tangents[edge_idx]

        # Determine +RH face ordering around e_hat using opposite vertices of face_1 and face_2
        opp1_rel = wrap_minimum_image(vertices[tets[:, lopp1]] - ce, periodic_box)
        opp2_rel = wrap_minimum_image(vertices[tets[:, lopp2]] - ce, periodic_box)
        dir1_perp = opp1_rel - np.sum(opp1_rel * ehat, axis=1, keepdims=True) * ehat
        dir2_perp = opp2_rel - np.sum(opp2_rel * ehat, axis=1, keepdims=True) * ehat

        rh_orient = np.sum(np.cross(dir1_perp, dir2_perp) * ehat, axis=1)
        needs_swap = rh_orient < 0.0

        face_a = np.where(needs_swap, face_2, face_1)
        face_b = np.where(needs_swap, face_1, face_2)

        match_a = face_edges[face_a] == edge_idx[:, None]
        match_b = face_edges[face_b] == edge_idx[:, None]
        sign_a = np.sum(match_a * face_edge_signs[face_a], axis=1).astype(np.float64)
        sign_b = np.sum(match_b * face_edge_signs[face_b], axis=1).astype(np.float64)

        # Projected dual quad area |w_{e,j}| onto the plane orthogonal to e_hat.
        # Equals 3D area when circumcentric and preserves sum_{e in T_j} (1/3)|e||w_{e,j}| == |T_j|
        # identically even when local barycentric fallback is active.
        vec_fa = wrap_minimum_image(face_circumcenters[face_a] - ce, periodic_box)
        vec_fb = wrap_minimum_image(face_circumcenters[face_b] - ce, periodic_box)
        vec_ct = wrap_minimum_image(tet_circumcenters - ce, periodic_box)

        tri1_area = 0.5 * np.sum(np.cross(vec_fa, vec_ct) * ehat, axis=1)
        tri2_area = 0.5 * np.sum(np.cross(vec_ct, vec_fb) * ehat, axis=1)
        quad_area = tri1_area + tri2_area

        adv_edge[out_slice] = edge_idx
        adv_tet[out_slice] = all_tet_indices
        adv_fa[out_slice] = face_a
        adv_fb[out_slice] = face_b
        adv_sa[out_slice] = sign_a
        adv_sb[out_slice] = sign_b
        adv_quad_area[out_slice] = quad_area

    dual_face_areas = np.bincount(
        adv_edge,
        weights=adv_quad_area,
        minlength=n_edges,
    ).astype(np.float64)
    if np.any(dual_face_areas <= 1e-15):
        raise ValueError("Zero dual face area encountered.")

    adv_weight = (
        advection_coeff
        * adv_quad_area
        / (dual_face_areas[adv_edge] * tet_volumes[adv_tet])
    )

    return (
        dual_face_areas,
        adv_edge,
        adv_tet,
        adv_fa,
        adv_fb,
        adv_sa,
        adv_sb,
        adv_weight,
        adv_quad_area,
    )


def _build_velocity_reconstruction_matrices(
    face_normals: np.ndarray,
    face_areas: np.ndarray,
    tet_faces: np.ndarray,
    tet_face_signs: np.ndarray,
) -> np.ndarray:
    """Precompute per-tet 3x4 linear velocity reconstruction matrices R_t.

    Solves (N_out^T N_out) U_t = N_out^T v_n for each tet T_t, where
    v_{n, k} = (s_{t, k} / |f_{t, k}|) F_{f_{t, k}}, giving U_t = R_t @ F[tet_faces[t]].
    """
    signs = tet_face_signs.astype(np.float64)
    normals_out = face_normals[tet_faces] * signs[:, :, None]  # (N_t, 4, 3)
    normals_out_T = np.transpose(normals_out, (0, 2, 1))       # (N_t, 3, 4)

    gram = np.matmul(normals_out_T, normals_out)               # (N_t, 3, 3)
    flux_to_vn_scale = signs / face_areas[tet_faces]           # (N_t, 4)
    rhs_matrix = normals_out_T * flux_to_vn_scale[:, None, :]  # (N_t, 3, 4)

    return np.linalg.solve(gram, rhs_matrix)


def from_tets(
    vertices: np.ndarray,
    tets: np.ndarray,
    periodic_box: Optional[Tuple[float, float, float]] = None,
    fallback_barycentric: bool = True,
    advection_coeff: float = 2.0 / 3.0,
) -> SimplicialMesh3D:
    """Build a complete SimplicialMesh3D from vertex coordinates and tet indices.

    Parameters
    ----------
    vertices : (N_v, 3) array
        Vertex coordinates.
    tets : (N_t, 4) int array
        Tetrahedron vertex indices.
    periodic_box : optional (Lx, Ly, Lz) tuple
        If provided, all geometric vectors use minimum-image wrapping.
    fallback_barycentric : bool
        If True, non-well-centered tets and obtuse faces fall back locally to
        their barycenter (Mullen et al. 2009, Sec. 4).
    advection_coeff : float
        Simplicial 3D advection factor (exact value 2/3 from Appendix A).
    """
    verts = np.asarray(vertices, dtype=np.float64)
    period = None if periodic_box is None else np.asarray(periodic_box, dtype=np.float64)

    tets_arr, p0, e1, e2, e3, tet_volumes = _orient_tetrahedra(verts, tets, period)
    tet_cc, num_fallbacks = _compute_tet_circumcenters(
        p0, e1, e2, e3, fallback_barycentric=fallback_barycentric
    )
    tet_centroids = p0 + 0.25 * (e1 + e2 + e3)

    (
        faces,
        tet_faces,
        face_areas,
        face_normals,
        face_cc,
        face_centroids,
    ) = _extract_faces_and_geometry(
        verts, tets_arr, period, fallback_barycentric=fallback_barycentric
    )

    face_tets, tet_face_signs, is_boundary_face = _compute_face_tet_connectivity(
        n_faces=faces.shape[0],
        tet_faces=tet_faces,
        tet_centroids=tet_centroids,
        face_centroids=face_centroids,
        face_normals=face_normals,
        periodic_box=period,
    )

    dual_edge_lengths = _compute_dual_edge_lengths(
        face_tets=face_tets,
        is_boundary_face=is_boundary_face,
        tet_circumcenters=tet_cc,
        face_circumcenters=face_cc,
        face_normals=face_normals,
        periodic_box=period,
    )

    (
        edges,
        face_edges,
        face_edge_signs,
        edge_lengths,
        edge_midpoints,
        edge_tangents,
        is_boundary_edge,
    ) = _extract_edges_and_geometry(
        vertices=verts,
        faces=faces,
        is_boundary_face=is_boundary_face,
        periodic_box=period,
    )

    (
        dual_face_areas,
        adv_edge,
        adv_tet,
        adv_fa,
        adv_fb,
        adv_sa,
        adv_sb,
        adv_weight,
        adv_quad_area,
    ) = _build_advection_table(
        vertices=verts,
        edges=edges,
        tets=tets_arr,
        tet_faces=tet_faces,
        face_edges=face_edges,
        face_edge_signs=face_edge_signs,
        edge_midpoints=edge_midpoints,
        edge_tangents=edge_tangents,
        face_circumcenters=face_cc,
        tet_circumcenters=tet_cc,
        tet_volumes=tet_volumes,
        periodic_box=period,
        advection_coeff=advection_coeff,
    )

    vel_recon_matrix = _build_velocity_reconstruction_matrices(
        face_normals=face_normals,
        face_areas=face_areas,
        tet_faces=tet_faces,
        tet_face_signs=tet_face_signs,
    )

    return SimplicialMesh3D(
        vertices=verts,
        edges=edges,
        faces=faces,
        tets=tets_arr,
        face_tets=face_tets,
        tet_faces=tet_faces,
        tet_face_signs=tet_face_signs,
        face_edges=face_edges,
        face_edge_signs=face_edge_signs,
        is_boundary_face=is_boundary_face,
        is_boundary_edge=is_boundary_edge,
        edge_lengths=edge_lengths,
        edge_midpoints=edge_midpoints,
        edge_tangents=edge_tangents,
        face_areas=face_areas,
        face_normals=face_normals,
        face_circumcenters=face_cc,
        tet_volumes=tet_volumes,
        tet_circumcenters=tet_cc,
        dual_edge_lengths=dual_edge_lengths,
        dual_face_areas=dual_face_areas,
        adv_edge=adv_edge,
        adv_tet=adv_tet,
        adv_fa=adv_fa,
        adv_fb=adv_fb,
        adv_sa=adv_sa,
        adv_sb=adv_sb,
        adv_weight=adv_weight,
        adv_quad_area=adv_quad_area,
        vel_recon_matrix=vel_recon_matrix,
        periodic_box=period,
        num_barycentric_fallbacks=num_fallbacks,
    )


def _append_bcc_face_tets(
    tets_list: List[np.ndarray],
    center_a: np.ndarray,
    center_b: np.ndarray,
    v00: np.ndarray,
    v10: np.ndarray,
    v11: np.ndarray,
    v01: np.ndarray,
) -> None:
    """Append the 4 BCC tetrahedra sharing dual edge (center_a, center_b) across a square face."""
    square_edges = [(v00, v10), (v10, v11), (v11, v01), (v01, v00)]
    for corner_u, corner_v in square_edges:
        tet_batch = np.stack([center_a, center_b, corner_u, corner_v], axis=1)
        tets_list.append(tet_batch)


def _build_periodic_bcc_mesh(
    nx: int,
    ny: int,
    nz: int,
    bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
    advection_coeff: float,
) -> SimplicialMesh3D:
    """Build a strictly well-centered periodic 3-torus BCC tetrahedral mesh."""
    if nx < 3 or ny < 3 or nz < 3:
        raise ValueError(
            f"Periodic BCC mesh requires nx, ny, nz >= 3 to avoid minimum-image "
            f"half-period ambiguity (got nx={nx}, ny={ny}, nz={nz})."
        )

    (x0, x1), (y0, y1), (z0, z1) = bounds
    dx = (x1 - x0) / nx
    dy = (y1 - y0) / ny
    dz = (z1 - z0) / nz

    ci, cj, ck = np.meshgrid(
        np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"
    )
    corners = np.stack(
        [x0 + ci * dx, y0 + cj * dy, z0 + ck * dz], axis=-1
    ).reshape(-1, 3)
    centers = np.stack(
        [x0 + (ci + 0.5) * dx, y0 + (cj + 0.5) * dy, z0 + (ck + 0.5) * dz], axis=-1
    ).reshape(-1, 3)
    vertices = np.vstack([corners, centers])
    n_corners = nx * ny * nz

    def corner_id(i: np.ndarray, j: np.ndarray, k: np.ndarray) -> np.ndarray:
        return ((i % nx) * ny + (j % ny)) * nz + (k % nz)

    def center_id(i: np.ndarray, j: np.ndarray, k: np.ndarray) -> np.ndarray:
        return n_corners + (((i % nx) * ny + (j % ny)) * nz + (k % nz))

    ii = ci.ravel()
    jj = cj.ravel()
    kk = ck.ravel()
    tets_list: List[np.ndarray] = []

    # X-oriented cube faces
    _append_bcc_face_tets(
        tets_list,
        center_id(ii - 1, jj, kk),
        center_id(ii, jj, kk),
        corner_id(ii, jj, kk),
        corner_id(ii, jj + 1, kk),
        corner_id(ii, jj + 1, kk + 1),
        corner_id(ii, jj, kk + 1),
    )

    # Y-oriented cube faces
    _append_bcc_face_tets(
        tets_list,
        center_id(ii, jj - 1, kk),
        center_id(ii, jj, kk),
        corner_id(ii, jj, kk),
        corner_id(ii + 1, jj, kk),
        corner_id(ii + 1, jj, kk + 1),
        corner_id(ii, jj, kk + 1),
    )

    # Z-oriented cube faces
    _append_bcc_face_tets(
        tets_list,
        center_id(ii, jj, kk - 1),
        center_id(ii, jj, kk),
        corner_id(ii, jj, kk),
        corner_id(ii + 1, jj, kk),
        corner_id(ii + 1, jj + 1, kk),
        corner_id(ii, jj + 1, kk),
    )

    all_tets = np.vstack(tets_list).astype(np.int32)
    return from_tets(
        vertices=vertices,
        tets=all_tets,
        periodic_box=(x1 - x0, y1 - y0, z1 - z0),
        fallback_barycentric=True,
        advection_coeff=advection_coeff,
    )


def _build_bounded_bcc_mesh(
    nx: int,
    ny: int,
    nz: int,
    bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
    domain_mask_fn: Optional[Callable[[np.ndarray], np.ndarray]],
    advection_coeff: float,
) -> SimplicialMesh3D:
    """Build a bounded BCC tetrahedral mesh, optionally carved by `domain_mask_fn`."""
    (x0, x1), (y0, y1), (z0, z1) = bounds
    dx = (x1 - x0) / nx
    dy = (y1 - y0) / ny
    dz = (z1 - z0) / nz

    # Pad by 1 cube layer on all sides so every retained tet is pure BCC
    px = nx + 2
    py = ny + 2
    pz = nz + 2
    ox = x0 - dx
    oy = y0 - dy
    oz = z0 - dz

    ci, cj, ck = np.meshgrid(
        np.arange(px + 1), np.arange(py + 1), np.arange(pz + 1), indexing="ij"
    )
    corners = np.stack(
        [ox + ci * dx, oy + cj * dy, oz + ck * dz], axis=-1
    ).reshape(-1, 3)

    mi, mj, mk = np.meshgrid(
        np.arange(px), np.arange(py), np.arange(pz), indexing="ij"
    )
    centers = np.stack(
        [ox + (mi + 0.5) * dx, oy + (mj + 0.5) * dy, oz + (mk + 0.5) * dz], axis=-1
    ).reshape(-1, 3)

    vertices = np.vstack([corners, centers])
    n_corners = (px + 1) * (py + 1) * (pz + 1)

    def corner_id(i: np.ndarray, j: np.ndarray, k: np.ndarray) -> np.ndarray:
        return (i * (py + 1) + j) * (pz + 1) + k

    def center_id(i: np.ndarray, j: np.ndarray, k: np.ndarray) -> np.ndarray:
        return n_corners + (i * py + j) * pz + k

    tets_list: List[np.ndarray] = []

    # Interior X-faces
    xi, xj, xk = np.meshgrid(
        np.arange(1, px), np.arange(py), np.arange(pz), indexing="ij"
    )
    xi, xj, xk = xi.ravel(), xj.ravel(), xk.ravel()
    _append_bcc_face_tets(
        tets_list,
        center_id(xi - 1, xj, xk),
        center_id(xi, xj, xk),
        corner_id(xi, xj, xk),
        corner_id(xi, xj + 1, xk),
        corner_id(xi, xj + 1, xk + 1),
        corner_id(xi, xj, xk + 1),
    )

    # Interior Y-faces
    yi, yj, yk = np.meshgrid(
        np.arange(px), np.arange(1, py), np.arange(pz), indexing="ij"
    )
    yi, yj, yk = yi.ravel(), yj.ravel(), yk.ravel()
    _append_bcc_face_tets(
        tets_list,
        center_id(yi, yj - 1, yk),
        center_id(yi, yj, yk),
        corner_id(yi, yj, yk),
        corner_id(yi + 1, yj, yk),
        corner_id(yi + 1, yj, yk + 1),
        corner_id(yi, yj, yk + 1),
    )

    # Interior Z-faces
    zi, zj, zk = np.meshgrid(
        np.arange(px), np.arange(py), np.arange(1, pz), indexing="ij"
    )
    zi, zj, zk = zi.ravel(), zj.ravel(), zk.ravel()
    _append_bcc_face_tets(
        tets_list,
        center_id(zi, zj, zk - 1),
        center_id(zi, zj, zk),
        corner_id(zi, zj, zk),
        corner_id(zi + 1, zj, zk),
        corner_id(zi + 1, zj + 1, zk),
        corner_id(zi, zj + 1, zk),
    )

    all_tets = np.vstack(tets_list).astype(np.int32)

    # Filter tets whose barycenter (= circumcenter for isotropic BCC) lies in domain
    barycenters = vertices[all_tets].mean(axis=1)
    eps = 1e-12
    keep = (
        (barycenters[:, 0] >= x0 - eps)
        & (barycenters[:, 0] <= x1 + eps)
        & (barycenters[:, 1] >= y0 - eps)
        & (barycenters[:, 1] <= y1 + eps)
        & (barycenters[:, 2] >= z0 - eps)
        & (barycenters[:, 2] <= z1 + eps)
    )
    if domain_mask_fn is not None:
        keep = keep & np.asarray(domain_mask_fn(barycenters), dtype=bool)

    kept_tets = all_tets[keep]
    if kept_tets.shape[0] == 0:
        raise ValueError("No tetrahedra survived domain_mask_fn / bounds filtering.")

    used_vertices, inverse_vertices = np.unique(kept_tets.ravel(), return_inverse=True)
    compact_vertices = vertices[used_vertices]
    compact_tets = inverse_vertices.reshape(-1, 4).astype(np.int32)

    return from_tets(
        vertices=compact_vertices,
        tets=compact_tets,
        periodic_box=None,
        fallback_barycentric=True,
        advection_coeff=advection_coeff,
    )


def make_bcc_tet_mesh(
    nx: int,
    ny: int,
    nz: int,
    bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]] = (
        (0.0, 1.0),
        (0.0, 1.0),
        (0.0, 1.0),
    ),
    periodic: bool = False,
    domain_mask_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    advection_coeff: float = 2.0 / 3.0,
) -> SimplicialMesh3D:
    """Create a strictly well-centered 3D Body-Centered Cubic (BCC) tetrahedral mesh.

    For an isotropic lattice (dx == dy == dz), every tet is a congruent disphenoid
    whose circumcenter coincides with its barycenter and every face circumcenter
    lies strictly inside its face, guaranteeing zero barycentric fallbacks.
    """
    if periodic:
        return _build_periodic_bcc_mesh(nx, ny, nz, bounds, advection_coeff)
    return _build_bounded_bcc_mesh(nx, ny, nz, bounds, domain_mask_fn, advection_coeff)


def get_barycentric_lookup_cache(
    mesh: SimplicialMesh3D,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute and cache tet anchors p0, centroids, and inverse edge matrices inv_M."""
    if mesh._bary_lookup_cache is not None:
        return mesh._bary_lookup_cache

    verts = mesh.vertices
    tets = mesh.tets
    period = mesh.periodic_box

    p0 = verts[tets[:, 0]]
    e1 = wrap_minimum_image(verts[tets[:, 1]] - p0, period)
    e2 = wrap_minimum_image(verts[tets[:, 2]] - p0, period)
    e3 = wrap_minimum_image(verts[tets[:, 3]] - p0, period)

    centroids = p0 + 0.25 * (e1 + e2 + e3)
    edge_basis = np.stack([e1, e2, e3], axis=2)  # (N_t, 3, 3)
    inv_M = np.linalg.inv(edge_basis)

    mesh._bary_lookup_cache = (p0, centroids, inv_M)
    return mesh._bary_lookup_cache


def get_torch_mesh_cache(
    mesh: SimplicialMesh3D,
    device: torch.device,
    dtype: torch.dtype,
) -> TorchMeshCache:
    """Return cached PyTorch tensor views of mesh geometry for `(device, dtype)`."""
    key = (device, dtype)
    cached = mesh._torch_cache.get(key)
    if cached is not None:
        return cached

    p0_np, _, inv_M_np = get_barycentric_lookup_cache(mesh)

    # Precompute volume-weighted tet-to-vertex averaging weights: (N_t, 4)
    vertex_vol_sum = np.zeros(mesh.n_vertices, dtype=np.float64)
    for local_v in range(4):
        np.add.at(vertex_vol_sum, mesh.tets[:, local_v], mesh.tet_volumes)
    vertex_tet_weights_np = mesh.tet_volumes[:, None] / np.maximum(
        vertex_vol_sum[mesh.tets], 1e-15
    )

    periodic_tensor = (
        None
        if mesh.periodic_box is None
        else torch.as_tensor(mesh.periodic_box, dtype=dtype, device=device)
    )

    entry = TorchMeshCache(
        vertices=torch.as_tensor(mesh.vertices, dtype=dtype, device=device),
        tets=torch.as_tensor(mesh.tets, dtype=torch.long, device=device),
        tet_faces=torch.as_tensor(mesh.tet_faces, dtype=torch.long, device=device),
        tet_face_signs=torch.as_tensor(mesh.tet_face_signs, dtype=dtype, device=device),
        face_normals=torch.as_tensor(mesh.face_normals, dtype=dtype, device=device),
        face_areas=torch.as_tensor(mesh.face_areas, dtype=dtype, device=device),
        face_circumcenters=torch.as_tensor(mesh.face_circumcenters, dtype=dtype, device=device),
        tet_volumes=torch.as_tensor(mesh.tet_volumes, dtype=dtype, device=device),
        vel_recon_matrix=torch.as_tensor(mesh.vel_recon_matrix, dtype=dtype, device=device),
        bary_p0=torch.as_tensor(p0_np, dtype=dtype, device=device),
        bary_inv_M=torch.as_tensor(inv_M_np, dtype=dtype, device=device),
        vertex_tet_weights=torch.as_tensor(vertex_tet_weights_np, dtype=dtype, device=device),
        periodic_box=periodic_tensor,
    )
    mesh._torch_cache[key] = entry
    return entry
