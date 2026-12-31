"""Differentiable 3D Simplicial Energy-Preserving Fluid Integrators (Mullen et al., 2009).

Public API re-exports across all submodules:
- Mesh & Voronoi dual: SimplicialMesh3D, from_tets, make_bcc_tet_mesh
- DEC operators & BCs: BoundarySpec3D, DECOperators3D, build_dec_operators_3d
- Explicit DEC operators & Jacobians: compute_divergence_3d, compute_vorticity_3d,
  advection_3d, viscous_laplacian_3d, evaluate_kinetic_energy,
  advection_linear_operator_3d, advection_vorticity_coupling_3d,
  advection_diag_jacobian_3d, advection_full_jacobian_3d
- Solvers & projection: SaddlePointSolverCache3D, project_div_free_3d
- Integrators: StepResult, ImplicitMidpointIntegrator3D,
  VariationalTrapezoidalIntegrator3D, HybridLinearIntegrator3D, adaptive_cfl_dt_3d
- Transport: reconstruct_tet_velocities, project_velocity_to_fluxes,
  body_force_to_fluxes, locate_tets_barycentric, advect_particles_rk4
"""

from .advection import (
    advection_3d,
    advection_diag_jacobian_3d,
    advection_full_jacobian_3d,
    advection_linear_operator_3d,
    advection_vorticity_coupling_3d,
    compute_divergence_3d,
    compute_vorticity_3d,
    evaluate_kinetic_energy,
    viscous_laplacian_3d,
)
from .dec import BoundarySpec3D, DECOperators3D, build_dec_operators_3d
from .gpu_solver import GPUSaddlePointSolverCache3D
from .integrators import (
    HybridLinearIntegrator3D,
    ImplicitMidpointIntegrator3D,
    StepResult,
    VariationalTrapezoidalIntegrator3D,
    adaptive_cfl_dt_3d,
)
from .mesh import SimplicialMesh3D, from_tets, make_bcc_tet_mesh
from .scalar_transport import (
    TetScalarAdvector3D,
    reconstruct_tet_vorticity,
    sample_voxel_field_to_tets,
    sample_voxel_velocity_to_fluxes,
    tet_metrics,
)
from .solvers import SaddlePointSolverCache3D, project_div_free_3d
from .transport import (
    advect_particles_rk4,
    body_force_to_fluxes,
    locate_tets_barycentric,
    project_velocity_to_fluxes,
    reconstruct_tet_velocities,
)

__all__ = [
    "SimplicialMesh3D",
    "from_tets",
    "make_bcc_tet_mesh",
    "BoundarySpec3D",
    "DECOperators3D",
    "build_dec_operators_3d",
    "compute_divergence_3d",
    "compute_vorticity_3d",
    "advection_3d",
    "viscous_laplacian_3d",
    "evaluate_kinetic_energy",
    "advection_linear_operator_3d",
    "advection_vorticity_coupling_3d",
    "advection_diag_jacobian_3d",
    "advection_full_jacobian_3d",
    "SaddlePointSolverCache3D",
    "GPUSaddlePointSolverCache3D",
    "project_div_free_3d",
    "TetScalarAdvector3D",
    "reconstruct_tet_vorticity",
    "sample_voxel_field_to_tets",
    "sample_voxel_velocity_to_fluxes",
    "tet_metrics",
    "StepResult",
    "ImplicitMidpointIntegrator3D",
    "VariationalTrapezoidalIntegrator3D",
    "HybridLinearIntegrator3D",
    "adaptive_cfl_dt_3d",
    "reconstruct_tet_velocities",
    "project_velocity_to_fluxes",
    "body_force_to_fluxes",
    "locate_tets_barycentric",
    "advect_particles_rk4",
]
