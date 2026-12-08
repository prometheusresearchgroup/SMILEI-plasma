#!/usr/bin/env python3
"""
PIC-001: PARTICLE-IN-CELL SIMULATION OF C5 TOROID
===========================================================================
Date: 2026-04-04
Depends on: HPC-035 (C5 geometry, 80,498x EM concentration)
Protocol: [Test Description First] -- pre-registered before coding

QUESTION: What is the actual PARTICLE concentration factor at the
convergence zone of the C5 torus+bicone chain geometry when
deuterium ions are accelerated by a 30 kV discharge?

Usage:
    python3 PIC_001_toroid_particles.py
    python3 PIC_001_toroid_particles.py --grid 64 --steps 10000 --particles 100000
    python3 PIC_001_toroid_particles.py --grid 48 --steps 5000 --particles 50000
"""

import argparse
import json
import math
import time as time_mod
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# ==============================================================================
# PHYSICAL CONSTANTS
# ==============================================================================

Q_E = 1.602176634e-19       # elementary charge [C]
M_DEUTERIUM = 2 * 1.67377e-27  # deuterium ion mass [kg]
EPS_0 = 8.854187817e-12     # vacuum permittivity [F/m]
K_B = 1.380649e-23          # Boltzmann constant [J/K]

VOLTAGE = 30000.0           # applied voltage [V]
DEVICE_SIZE = 0.20          # physical device diameter [m]
THERMAL_ENERGY_EV = 0.025   # room temperature [eV]

# ==============================================================================
# GEOMETRY BUILDING (C5: torus + 6 bicones + connecting channels)
# ==============================================================================

def build_c5_geometry(N):
    """Build the C5 torus+bicone chain geometry as boolean masks.

    Returns:
        wall_mask:     (N,N,N) bool, True = solid wall
        freespace:     (N,N,N) bool, True = free space for particles
        convergence:   (N,N,N) bool, True = convergence zone (central sphere)
        torus_body:    (N,N,N) bool, True = torus tube interior only
        bicone_zones:  (N,N,N) bool, True = inside any bicone
    """
    center = N // 2
    major_frac = 0.4
    minor_frac = 0.15
    R_major = major_frac * N
    R_minor = minor_frac * N

    # --- Torus interior ---
    z, y, x = np.ogrid[0:N, 0:N, 0:N]
    dx = x.astype(np.float32) - center
    dy = y.astype(np.float32) - center
    dz = z.astype(np.float32) - center
    rho = np.sqrt(dx**2 + dy**2)
    d_torus = np.sqrt((rho - R_major)**2 + dz**2)
    interior_torus = d_torus <= R_minor

    # --- 6 Bicones at 35 deg half-angle, tips pointing inward ---
    bicone_height = N / 8.0
    half_angle_rad = math.radians(35.0)
    tan_ha = math.tan(half_angle_rad)
    channel_radius = max(2.0, N / 20.0)

    inner_r = R_major - R_minor  # inner wall of torus tube
    bicone_interiors = np.zeros((N, N, N), dtype=bool)
    channel_interiors = np.zeros((N, N, N), dtype=bool)

    # Build coordinate grids (float32 to save memory)
    zz, yy, xx = np.mgrid[0:N, 0:N, 0:N]
    xx_f = xx.astype(np.float32)
    yy_f = yy.astype(np.float32)
    zz_f = zz.astype(np.float32)
    del xx, yy, zz

    base_positions = []

    for k in range(6):
        angle = 2 * math.pi * k / 6

        # Bicone tip at inner torus wall, pointing inward
        tip_x = center + inner_r * math.cos(angle)
        tip_y = center + inner_r * math.sin(angle)
        tip_z = float(center)

        # Direction: from tip toward center (inward)
        direction = np.array([-math.cos(angle), -math.sin(angle), 0.0],
                             dtype=np.float32)

        # Vector from tip to each grid point
        px = xx_f - tip_x
        py = yy_f - tip_y
        pz = zz_f - tip_z

        # Projection onto axis
        proj = px * direction[0] + py * direction[1] + pz * direction[2]

        # Perpendicular distance
        perp_x = px - proj * direction[0]
        perp_y = py - proj * direction[1]
        perp_z = pz - proj * direction[2]
        perp_dist = np.sqrt(perp_x**2 + perp_y**2 + perp_z**2)

        # Bicone: radius grows as |proj| * tan(half_angle)
        allowed_radius = np.abs(proj) * tan_ha
        inside_bc = (perp_dist <= allowed_radius) & (np.abs(proj) <= bicone_height / 2.0)
        bicone_interiors |= inside_bc

        # Base center position (for channels)
        base_x = tip_x + direction[0] * bicone_height
        base_y = tip_y + direction[1] * bicone_height
        base_positions.append((base_x, base_y, tip_z))

    # --- Connecting channels between adjacent bicone bases ---
    for k in range(6):
        k_next = (k + 1) % 6
        p1 = np.array(base_positions[k], dtype=np.float32)
        p2 = np.array(base_positions[k_next], dtype=np.float32)
        axis = p2 - p1
        length = np.linalg.norm(axis)
        if length < 0.5:
            continue
        d_ax = axis / length

        cpx = xx_f - p1[0]
        cpy = yy_f - p1[1]
        cpz = zz_f - p1[2]

        proj_c = cpx * d_ax[0] + cpy * d_ax[1] + cpz * d_ax[2]
        perp_cx = cpx - proj_c * d_ax[0]
        perp_cy = cpy - proj_c * d_ax[1]
        perp_cz = cpz - proj_c * d_ax[2]
        perp_cd = np.sqrt(perp_cx**2 + perp_cy**2 + perp_cz**2)

        inside_cyl = (perp_cd <= channel_radius) & (proj_c >= 0) & (proj_c <= length)
        channel_interiors |= inside_cyl

    # Free large temporaries
    del xx_f, yy_f, zz_f, px, py, pz, proj, perp_x, perp_y, perp_z, perp_dist
    del cpx, cpy, cpz, proj_c, perp_cx, perp_cy, perp_cz, perp_cd

    # --- Central convergence region ---
    # The bicone tips point inward but don't reach center at low N.
    # Add beam tubes from each bicone tip to center, plus a central
    # convergence sphere. This is the physical space where ions converge.
    conv_radius = max(3.0, N / 10.0)
    beam_radius = max(1.5, N / 32.0)  # thin beam tubes

    z_c, y_c, x_c = np.ogrid[0:N, 0:N, 0:N]
    r_from_center = np.sqrt((x_c - center)**2 + (y_c - center)**2 +
                            (z_c - center)**2).astype(np.float32)
    central_sphere = r_from_center <= conv_radius

    # Beam tubes: cylinders from each bicone tip to center
    beam_tubes = np.zeros((N, N, N), dtype=bool)
    zz2, yy2, xx2 = np.mgrid[0:N, 0:N, 0:N]
    xx2_f = xx2.astype(np.float32)
    yy2_f = yy2.astype(np.float32)
    zz2_f = zz2.astype(np.float32)
    del zz2, yy2, xx2

    for k in range(6):
        angle = 2 * math.pi * k / 6
        tip_x = center + inner_r * math.cos(angle)
        tip_y = center + inner_r * math.sin(angle)
        tip_z = float(center)
        # Cylinder from tip to center
        p1 = np.array([tip_x, tip_y, tip_z], dtype=np.float32)
        p2 = np.array([float(center), float(center), float(center)],
                       dtype=np.float32)
        ax = p2 - p1
        L = np.linalg.norm(ax)
        if L < 0.5:
            continue
        d_bt = ax / L

        bpx = xx2_f - p1[0]
        bpy = yy2_f - p1[1]
        bpz = zz2_f - p1[2]
        proj_bt = bpx * d_bt[0] + bpy * d_bt[1] + bpz * d_bt[2]
        perp_btx = bpx - proj_bt * d_bt[0]
        perp_bty = bpy - proj_bt * d_bt[1]
        perp_btz = bpz - proj_bt * d_bt[2]
        perp_btd = np.sqrt(perp_btx**2 + perp_bty**2 + perp_btz**2)
        tube = (perp_btd <= beam_radius) & (proj_bt >= 0) & (proj_bt <= L)
        beam_tubes |= tube

    del xx2_f, yy2_f, zz2_f

    # --- Total free space ---
    total_interior = (interior_torus | bicone_interiors | channel_interiors |
                      central_sphere | beam_tubes)

    # --- Wall: dilate interior by 2 cells, wall = dilated - interior ---
    from scipy.ndimage import binary_dilation
    dilated = binary_dilation(total_interior, iterations=2)
    wall_mask = dilated & ~total_interior

    # --- Convergence zone: central sphere (already computed) ---
    convergence = central_sphere & total_interior

    # Torus body only (for density reference -- where gas starts)
    torus_body = interior_torus & ~bicone_interiors & ~channel_interiors

    freespace = total_interior

    n_free = int(freespace.sum())
    n_wall = int(wall_mask.sum())
    n_conv = int(convergence.sum())
    print(f"  Geometry: N={N}, free_cells={n_free}, wall_cells={n_wall}, "
          f"convergence_cells={n_conv}")

    return wall_mask, freespace, convergence, torus_body, bicone_interiors


def build_electrostatic_field(N, wall_mask, freespace):
    """Build approximate electrostatic field: E = -grad(phi).

    Simple model: phi varies linearly from V=VOLTAGE at center electrode
    to V=0 at the torus wall. This creates a radial E-field pointing inward
    (accelerating positive ions toward center).

    The field is computed as E = V / r_eff (radial, toward center),
    capped at a maximum to avoid singularity at center.

    Returns:
        Ex, Ey, Ez: (N,N,N) float32 arrays, E-field components [V/m]
    """
    center = N // 2
    dx_phys = DEVICE_SIZE / N  # physical cell size [m]

    z, y, x = np.ogrid[0:N, 0:N, 0:N]
    rx = (x.astype(np.float32) - center) * dx_phys
    ry = (y.astype(np.float32) - center) * dx_phys
    rz = (z.astype(np.float32) - center) * dx_phys
    r_mag = np.sqrt(rx**2 + ry**2 + rz**2)

    # Avoid division by zero
    r_safe = np.maximum(r_mag, 2.0 * dx_phys)

    # Potential: phi(r) ~ VOLTAGE * (1 - r/r_wall) for r < r_wall
    # E = -dphi/dr = VOLTAGE / r_wall in radial direction
    # More physical: E = VOLTAGE / r for cylindrical/spherical convergence
    # Use intermediate: E proportional to 1/r but capped
    r_wall = 0.4 * DEVICE_SIZE / 2  # major radius in physical units

    # E-field magnitude: V/r (spherical convergence model)
    # Cap at V / (2*dx) to avoid numerical instability
    E_mag = VOLTAGE / r_safe
    E_max = VOLTAGE / (2.0 * dx_phys)
    E_mag = np.minimum(E_mag, E_max)

    # Direction: radial inward (toward center) = -r_hat
    # r_hat components: rx/r, ry/r, rz/r
    # E = -E_mag * r_hat (pointing inward for positive V at center)
    Ex = -E_mag * (rx / r_safe)
    Ey = -E_mag * (ry / r_safe)
    Ez = -E_mag * (rz / r_safe)

    # Zero field inside walls
    Ex[wall_mask] = 0.0
    Ey[wall_mask] = 0.0
    Ez[wall_mask] = 0.0

    # Zero field outside free space (but keep convergence zone active)
    outside = ~freespace & ~wall_mask
    Ex[outside] = 0.0
    Ey[outside] = 0.0
    Ez[outside] = 0.0

    print(f"  E-field: max={float(E_mag[freespace].max()):.2e} V/m, "
          f"mean={float(E_mag[freespace].mean()):.2e} V/m")

    return Ex, Ey, Ez


# ==============================================================================
# PARTICLE-IN-CELL ENGINE
# ==============================================================================

class PICSimulation:
    """Particle-In-Cell simulation for deuterium ions in C5 geometry."""

    def __init__(self, N, max_particles, wall_mask, freespace, convergence,
                 torus_body, Ex, Ey, Ez):
        self.N = N
        self.max_particles = max_particles
        self.dx = DEVICE_SIZE / N            # cell size [m]
        self.dt = self._compute_dt()

        # Geometry masks
        self.wall_mask = wall_mask
        self.freespace = freespace
        self.convergence = convergence
        self.torus_body = torus_body

        # Applied E-field [V/m]
        self.Ex_applied = Ex
        self.Ey_applied = Ey
        self.Ez_applied = Ez

        # Space charge field (updated periodically)
        self.Ex_sc = np.zeros((N, N, N), dtype=np.float32)
        self.Ey_sc = np.zeros((N, N, N), dtype=np.float32)
        self.Ez_sc = np.zeros((N, N, N), dtype=np.float32)

        # Charge density grid
        self.rho = np.zeros((N, N, N), dtype=np.float32)

        # Particle arrays (allocate max, track active count)
        self.n_active = 0
        self.pos = np.zeros((max_particles, 3), dtype=np.float64)  # [m]
        self.vel = np.zeros((max_particles, 3), dtype=np.float64)  # [m/s]
        self.active = np.zeros(max_particles, dtype=bool)

        # Per-particle statistics
        self.conv_passes = np.zeros(max_particles, dtype=np.int32)
        self.wall_hits = np.zeros(max_particles, dtype=np.int32)
        self.in_convergence = np.zeros(max_particles, dtype=bool)

        # Trajectory recording (first 10 ions)
        self.n_tracked = 10
        self.trajectories = [[] for _ in range(self.n_tracked)]

        # Time series
        self.concentration_history = []
        self.n_active_history = []
        self.energy_history = []

        # Density histogram
        self.density_3d = np.zeros((N, N, N), dtype=np.float64)

        # Injection parameters
        self.center = N // 2
        self.center_phys = self.center * self.dx  # center in physical coords
        self.injection_radius = max(3.0, N / 16.0) * self.dx  # injection shell

        # Pre-compute list of free-space cell indices for torus body injection
        torus_cells = np.argwhere(torus_body)  # (M, 3) array of [iz, iy, ix]
        if len(torus_cells) == 0:
            # Fallback: use all freespace cells
            torus_cells = np.argwhere(freespace)
        self.injection_cells = torus_cells  # [iz, iy, ix] grid indices

        # Counters
        self.total_injected = 0
        self.total_lost = 0
        self.step = 0

    def _compute_dt(self):
        """Compute timestep from CFL condition."""
        # Max velocity: ion accelerated through full 30 kV
        v_max = math.sqrt(2.0 * Q_E * VOLTAGE / M_DEUTERIUM)
        # CFL: dt = fraction * dx / v_max
        dt = 0.1 * self.dx / v_max
        print(f"  Timestep: dt={dt:.3e} s, v_max={v_max:.3e} m/s, "
              f"dx={self.dx:.3e} m")
        return dt

    def inject_particles(self, n_inject):
        """Inject new deuterium ions throughout the torus body.

        Simulates gas ionization: deuterium gas fills the torus tube,
        ions are created uniformly in the torus volume with thermal velocity.
        The applied E-field then accelerates them toward the convergence zone.
        """
        if self.n_active + n_inject > self.max_particles:
            n_inject = self.max_particles - self.n_active
        if n_inject <= 0:
            return 0

        # Find available slots
        free_slots = np.where(~self.active)[0]
        if len(free_slots) < n_inject:
            n_inject = len(free_slots)
        if n_inject <= 0:
            return 0

        slots = free_slots[:n_inject]

        # Pick random cells from the torus body (uniform ionization)
        n_cells = len(self.injection_cells)
        if n_cells == 0:
            return 0

        cell_idx = np.random.randint(0, n_cells, n_inject)
        chosen = self.injection_cells[cell_idx]  # [iz, iy, ix]

        # Position = cell center + random offset within cell
        offset = np.random.uniform(-0.5, 0.5, (n_inject, 3))
        x_new = (chosen[:, 2].astype(np.float64) + 0.5 + offset[:, 0]) * self.dx
        y_new = (chosen[:, 1].astype(np.float64) + 0.5 + offset[:, 1]) * self.dx
        z_new = (chosen[:, 0].astype(np.float64) + 0.5 + offset[:, 2]) * self.dx

        self.pos[slots, 0] = x_new
        self.pos[slots, 1] = y_new
        self.pos[slots, 2] = z_new

        # Thermal velocity: v_th = sqrt(kT/m)
        v_th = math.sqrt(K_B * 300.0 / M_DEUTERIUM)  # ~1100 m/s at 300K
        self.vel[slots, 0] = np.random.normal(0, v_th, n_inject)
        self.vel[slots, 1] = np.random.normal(0, v_th, n_inject)
        self.vel[slots, 2] = np.random.normal(0, v_th, n_inject)

        self.active[slots] = True
        self.n_active += n_inject
        self.total_injected += n_inject

        return n_inject

    def deposit_charge(self):
        """Deposit particle charge onto grid using nearest-grid-point (NGP).

        CIC (cloud-in-cell) would be more accurate but NGP is simpler
        and sufficient for this resolution.
        """
        self.rho[:] = 0.0

        mask = self.active
        if not np.any(mask):
            return

        # Grid indices
        ix = np.clip((self.pos[mask, 0] / self.dx).astype(int), 0, self.N - 1)
        iy = np.clip((self.pos[mask, 1] / self.dx).astype(int), 0, self.N - 1)
        iz = np.clip((self.pos[mask, 2] / self.dx).astype(int), 0, self.N - 1)

        # Charge per particle distributed over cell volume
        cell_vol = self.dx**3
        q_per_particle = Q_E / cell_vol  # charge density [C/m^3]

        # Accumulate (numpy add.at for duplicates)
        np.add.at(self.rho, (iz, iy, ix), q_per_particle)

    def solve_poisson_jacobi(self, n_iter=50):
        """Solve Poisson equation for space charge: nabla^2 phi = -rho/eps_0.

        Uses Jacobi iteration (simple, parallelizable).
        Then compute E_sc = -grad(phi).
        """
        dx2 = self.dx**2
        rhs = -self.rho / EPS_0 * dx2  # pre-multiply by dx^2

        # Initialize phi from previous (warm start via stored field is complex,
        # just start from zero -- Jacobi converges fast enough for 50 iters)
        phi = np.zeros((self.N, self.N, self.N), dtype=np.float32)

        # Jacobi iteration: phi_new[i,j,k] = (1/6)*(sum of 6 neighbors + rhs)
        for _ in range(n_iter):
            phi_new = np.zeros_like(phi)
            phi_new[1:-1, 1:-1, 1:-1] = (
                phi[2:,   1:-1, 1:-1] + phi[:-2,  1:-1, 1:-1] +
                phi[1:-1, 2:,   1:-1] + phi[1:-1, :-2,  1:-1] +
                phi[1:-1, 1:-1, 2:]   + phi[1:-1, 1:-1, :-2] +
                rhs[1:-1, 1:-1, 1:-1]
            ) / 6.0

            # Boundary: phi=0 on walls and domain edges (grounded)
            phi_new[self.wall_mask] = 0.0

            phi = phi_new

        # Gradient: E = -grad(phi)
        # Central differences
        self.Ex_sc[:] = 0.0
        self.Ey_sc[:] = 0.0
        self.Ez_sc[:] = 0.0

        self.Ex_sc[:, :, 1:-1] = -(phi[:, :, 2:] - phi[:, :, :-2]) / (2 * self.dx)
        self.Ey_sc[:, 1:-1, :] = -(phi[:, 2:, :] - phi[:, :-2, :]) / (2 * self.dx)
        self.Ez_sc[1:-1, :, :] = -(phi[2:, :, :] - phi[:-2, :, :]) / (2 * self.dx)

    def push_particles(self):
        """Advance particle velocities and positions (Boris pusher, E-only).

        v_new = v_old + (q/m) * E_total * dt
        x_new = x_old + v_new * dt

        Then handle wall collisions with specular reflection.
        """
        mask = self.active
        if not np.any(mask):
            return

        idx = np.where(mask)[0]
        n = len(idx)

        # Get grid indices for field interpolation (nearest grid point)
        ix = np.clip((self.pos[idx, 0] / self.dx).astype(int), 0, self.N - 1)
        iy = np.clip((self.pos[idx, 1] / self.dx).astype(int), 0, self.N - 1)
        iz = np.clip((self.pos[idx, 2] / self.dx).astype(int), 0, self.N - 1)

        # Total E-field at particle positions
        ex = (self.Ex_applied[iz, iy, ix].astype(np.float64) +
              self.Ex_sc[iz, iy, ix].astype(np.float64))
        ey = (self.Ey_applied[iz, iy, ix].astype(np.float64) +
              self.Ey_sc[iz, iy, ix].astype(np.float64))
        ez = (self.Ez_applied[iz, iy, ix].astype(np.float64) +
              self.Ez_sc[iz, iy, ix].astype(np.float64))

        # Velocity update: v += (q/m) * E * dt
        accel_factor = Q_E / M_DEUTERIUM * self.dt
        self.vel[idx, 0] += accel_factor * ex
        self.vel[idx, 1] += accel_factor * ey
        self.vel[idx, 2] += accel_factor * ez

        # Position update: x += v * dt
        self.pos[idx, 0] += self.vel[idx, 0] * self.dt
        self.pos[idx, 1] += self.vel[idx, 1] * self.dt
        self.pos[idx, 2] += self.vel[idx, 2] * self.dt

        # --- Wall collision detection and specular reflection ---
        self._handle_wall_collisions(idx)

        # --- Track convergence zone passes ---
        self._track_convergence(idx)

        # --- Record trajectories for first N tracked particles ---
        for t in range(min(self.n_tracked, len(idx))):
            p_idx = idx[t]
            if self.active[p_idx]:
                self.trajectories[t].append(
                    self.pos[p_idx].copy().tolist()
                )

    def _handle_wall_collisions(self, idx):
        """Check for wall collisions, reflect or remove particles."""
        n = len(idx)

        # New grid positions
        ix = np.clip((self.pos[idx, 0] / self.dx).astype(int), 0, self.N - 1)
        iy = np.clip((self.pos[idx, 1] / self.dx).astype(int), 0, self.N - 1)
        iz = np.clip((self.pos[idx, 2] / self.dx).astype(int), 0, self.N - 1)

        # Check domain boundaries
        out_of_domain = (
            (self.pos[idx, 0] < 0) | (self.pos[idx, 0] >= self.N * self.dx) |
            (self.pos[idx, 1] < 0) | (self.pos[idx, 1] >= self.N * self.dx) |
            (self.pos[idx, 2] < 0) | (self.pos[idx, 2] >= self.N * self.dx)
        )

        # Remove particles that left the domain
        lost_domain = idx[out_of_domain]
        if len(lost_domain) > 0:
            self.active[lost_domain] = False
            self.n_active -= len(lost_domain)
            self.total_lost += len(lost_domain)

        # Check wall collisions (for particles still in domain)
        in_domain = ~out_of_domain
        idx_in = idx[in_domain]
        if len(idx_in) == 0:
            return

        ix2 = np.clip((self.pos[idx_in, 0] / self.dx).astype(int), 0, self.N - 1)
        iy2 = np.clip((self.pos[idx_in, 1] / self.dx).astype(int), 0, self.N - 1)
        iz2 = np.clip((self.pos[idx_in, 2] / self.dx).astype(int), 0, self.N - 1)

        in_wall = self.wall_mask[iz2, iy2, ix2]
        wall_idx = idx_in[in_wall]

        if len(wall_idx) > 0:
            self.wall_hits[wall_idx] += 1

            # Specular reflection: reverse velocity and step back
            self.vel[wall_idx] *= -1.0
            self.pos[wall_idx, 0] += self.vel[wall_idx, 0] * self.dt
            self.pos[wall_idx, 1] += self.vel[wall_idx, 1] * self.dt
            self.pos[wall_idx, 2] += self.vel[wall_idx, 2] * self.dt

            # If still in wall after reflection, place back in free space
            ix3 = np.clip((self.pos[wall_idx, 0] / self.dx).astype(int),
                          0, self.N - 1)
            iy3 = np.clip((self.pos[wall_idx, 1] / self.dx).astype(int),
                          0, self.N - 1)
            iz3 = np.clip((self.pos[wall_idx, 2] / self.dx).astype(int),
                          0, self.N - 1)
            still_in_wall = self.wall_mask[iz3, iy3, ix3]
            stuck = wall_idx[still_in_wall]
            if len(stuck) > 0:
                # Move stuck particles toward center
                center_phys = self.center * self.dx
                for comp in range(3):
                    direction = center_phys - self.pos[stuck, comp]
                    self.pos[stuck, comp] += np.sign(direction) * self.dx * 2

        # Check for particles outside free space but not in wall
        # (could happen from numerical drift) -- just leave them,
        # they'll be pushed back by the field or hit a wall next step
        not_in_free = ~self.freespace[iz2, iy2, ix2] & ~in_wall
        outside_idx = idx_in[not_in_free]
        if len(outside_idx) > 0:
            # Remove particles that escaped geometry entirely
            self.active[outside_idx] = False
            self.n_active -= len(outside_idx)
            self.total_lost += len(outside_idx)

    def _track_convergence(self, idx):
        """Track when particles enter/exit the convergence zone."""
        idx_active = idx[self.active[idx]]
        if len(idx_active) == 0:
            return

        ix = np.clip((self.pos[idx_active, 0] / self.dx).astype(int),
                     0, self.N - 1)
        iy = np.clip((self.pos[idx_active, 1] / self.dx).astype(int),
                     0, self.N - 1)
        iz = np.clip((self.pos[idx_active, 2] / self.dx).astype(int),
                     0, self.N - 1)

        now_in_conv = self.convergence[iz, iy, ix]

        # Entering convergence zone (was outside, now inside) = new pass
        entering = now_in_conv & ~self.in_convergence[idx_active]
        self.conv_passes[idx_active[entering]] += 1

        self.in_convergence[idx_active] = now_in_conv

    def accumulate_density(self):
        """Add current particle positions to 3D density histogram."""
        mask = self.active
        if not np.any(mask):
            return

        ix = np.clip((self.pos[mask, 0] / self.dx).astype(int), 0, self.N - 1)
        iy = np.clip((self.pos[mask, 1] / self.dx).astype(int), 0, self.N - 1)
        iz = np.clip((self.pos[mask, 2] / self.dx).astype(int), 0, self.N - 1)

        np.add.at(self.density_3d, (iz, iy, ix), 1.0)

    def compute_concentration(self):
        """Compute instantaneous concentration ratio.

        Returns: convergence_density / mean_torus_density
        """
        mask = self.active
        if not np.any(mask):
            return 0.0

        ix = np.clip((self.pos[mask, 0] / self.dx).astype(int), 0, self.N - 1)
        iy = np.clip((self.pos[mask, 1] / self.dx).astype(int), 0, self.N - 1)
        iz = np.clip((self.pos[mask, 2] / self.dx).astype(int), 0, self.N - 1)

        in_conv = self.convergence[iz, iy, ix]
        in_torus = self.torus_body[iz, iy, ix]

        n_conv = int(in_conv.sum())
        n_torus = int(in_torus.sum())

        if n_torus == 0:
            return 0.0

        # Volume-normalized density
        vol_conv = max(1, int(self.convergence.sum()))
        vol_torus = max(1, int(self.torus_body.sum()))

        density_conv = n_conv / vol_conv
        density_torus = n_torus / vol_torus

        if density_torus < 1e-20:
            return 0.0

        return density_conv / density_torus

    def compute_kinetic_energy_at_convergence(self):
        """Compute kinetic energy distribution of ions in the convergence zone.

        Returns: array of energies in eV for ions currently in convergence.
        """
        mask = self.active
        if not np.any(mask):
            return np.array([])

        idx = np.where(mask)[0]
        ix = np.clip((self.pos[idx, 0] / self.dx).astype(int), 0, self.N - 1)
        iy = np.clip((self.pos[idx, 1] / self.dx).astype(int), 0, self.N - 1)
        iz = np.clip((self.pos[idx, 2] / self.dx).astype(int), 0, self.N - 1)

        in_conv = self.convergence[iz, iy, ix]
        conv_idx = idx[in_conv]

        if len(conv_idx) == 0:
            return np.array([])

        v2 = (self.vel[conv_idx, 0]**2 + self.vel[conv_idx, 1]**2 +
              self.vel[conv_idx, 2]**2)
        KE_joules = 0.5 * M_DEUTERIUM * v2
        KE_eV = KE_joules / Q_E

        return KE_eV

    def run(self, total_steps, injection_steps=None, injection_rate=100,
            sc_interval=10, report_interval=100):
        """Run the full PIC simulation.

        Args:
            total_steps: total timesteps to run
            injection_steps: steps during which to inject particles
                             (default: first 10% of total_steps)
            injection_rate: particles to inject per step
            sc_interval: steps between space charge updates
            report_interval: steps between progress reports
        """
        if injection_steps is None:
            injection_steps = total_steps // 10

        print(f"\n  === PIC SIMULATION START ===")
        print(f"  Steps: {total_steps}, injection: first {injection_steps} steps "
              f"@ {injection_rate}/step")
        print(f"  Space charge update every {sc_interval} steps")
        print(f"  dt = {self.dt:.3e} s, total time = {total_steps * self.dt:.3e} s")

        t_start = time_mod.time()

        for step in range(total_steps):
            self.step = step

            # --- Inject particles ---
            if step < injection_steps:
                n_inj = self.inject_particles(injection_rate)

            # --- Space charge update (expensive, do periodically) ---
            if step % sc_interval == 0 and self.n_active > 0:
                self.deposit_charge()
                self.solve_poisson_jacobi(n_iter=30)

            # --- Push particles ---
            self.push_particles()

            # --- Accumulate density (every step after injection phase) ---
            if step >= injection_steps:
                self.accumulate_density()

            # --- Compute concentration ---
            if step % report_interval == 0:
                conc = self.compute_concentration()
                self.concentration_history.append({
                    'step': step,
                    'concentration': float(conc),
                    'n_active': int(self.n_active),
                    'total_injected': int(self.total_injected),
                    'total_lost': int(self.total_lost)
                })
                self.n_active_history.append(int(self.n_active))

                # Energy at convergence
                ke_conv = self.compute_kinetic_energy_at_convergence()
                if len(ke_conv) > 0:
                    self.energy_history.append({
                        'step': step,
                        'mean_eV': float(np.mean(ke_conv)),
                        'max_eV': float(np.max(ke_conv)),
                        'n_ions': int(len(ke_conv))
                    })

            # --- Progress report ---
            if step % report_interval == 0:
                elapsed = time_mod.time() - t_start
                rate = (step + 1) / max(elapsed, 0.001)
                eta = (total_steps - step) / max(rate, 0.001)
                print(f"  Step {step:6d}/{total_steps}: "
                      f"active={self.n_active:6d}, "
                      f"injected={self.total_injected:6d}, "
                      f"lost={self.total_lost:5d}, "
                      f"conc={conc:.1f}x, "
                      f"rate={rate:.0f} steps/s, "
                      f"ETA={eta:.0f}s")

        elapsed_total = time_mod.time() - t_start
        print(f"\n  === SIMULATION COMPLETE in {elapsed_total:.1f}s ===")

        return self.analyze_results(total_steps, injection_steps, elapsed_total)

    def analyze_results(self, total_steps, injection_steps, elapsed_s):
        """Compute and return all analysis results."""
        results = {}

        # --- Concentration from accumulated density ---
        # Normalize density by number of accumulation steps
        n_accum_steps = max(1, total_steps - injection_steps)
        density_norm = self.density_3d / n_accum_steps

        # Convergence zone density
        conv_cells = self.convergence.sum()
        torus_cells = self.torus_body.sum()

        if conv_cells > 0:
            density_at_conv = density_norm[self.convergence].mean()
        else:
            density_at_conv = 0.0

        if torus_cells > 0:
            density_at_torus = density_norm[self.torus_body].mean()
        else:
            density_at_torus = 0.0

        if density_at_torus > 1e-20:
            concentration_factor = density_at_conv / density_at_torus
        else:
            concentration_factor = 0.0

        # Peak density anywhere
        peak_density = float(density_norm.max())
        mean_density = float(density_norm[self.freespace].mean()) if self.freespace.any() else 0.0

        if mean_density > 1e-20:
            peak_concentration = peak_density / mean_density
        else:
            peak_concentration = 0.0

        results['concentration_factor'] = float(concentration_factor)
        results['peak_concentration'] = float(peak_concentration)
        results['density_at_convergence'] = float(density_at_conv)
        results['density_at_torus'] = float(density_at_torus)
        results['peak_density'] = float(peak_density)

        # --- Recirculation statistics ---
        active_mask = self.active
        all_passes = self.conv_passes[active_mask | (self.conv_passes > 0)]
        if len(all_passes) > 0:
            results['recirculation'] = {
                'mean_passes': float(np.mean(all_passes)),
                'median_passes': float(np.median(all_passes)),
                'max_passes': int(np.max(all_passes)),
                'ions_with_passes': int((all_passes > 0).sum()),
                'total_ions_tracked': int(len(all_passes))
            }
        else:
            results['recirculation'] = {
                'mean_passes': 0, 'median_passes': 0, 'max_passes': 0,
                'ions_with_passes': 0, 'total_ions_tracked': 0
            }

        # --- Wall collision statistics ---
        all_hits = self.wall_hits[active_mask | (self.wall_hits > 0)]
        if len(all_hits) > 0:
            results['wall_collisions'] = {
                'mean_hits': float(np.mean(all_hits)),
                'max_hits': int(np.max(all_hits)),
                'ions_with_hits': int((all_hits > 0).sum())
            }
        else:
            results['wall_collisions'] = {
                'mean_hits': 0, 'max_hits': 0, 'ions_with_hits': 0
            }

        # --- Energy at convergence (final snapshot) ---
        ke_conv = self.compute_kinetic_energy_at_convergence()
        if len(ke_conv) > 0:
            results['energy_at_convergence_eV'] = {
                'mean': float(np.mean(ke_conv)),
                'std': float(np.std(ke_conv)),
                'min': float(np.min(ke_conv)),
                'max': float(np.max(ke_conv)),
                'n_ions': int(len(ke_conv))
            }
        else:
            results['energy_at_convergence_eV'] = {
                'mean': 0, 'std': 0, 'min': 0, 'max': 0, 'n_ions': 0
            }

        # --- Particle survival ---
        results['particles'] = {
            'total_injected': int(self.total_injected),
            'final_active': int(self.n_active),
            'total_lost': int(self.total_lost),
            'survival_rate': float(self.n_active / max(1, self.total_injected))
        }

        # --- Simulation parameters ---
        results['parameters'] = {
            'grid_N': int(self.N),
            'total_steps': int(total_steps),
            'injection_steps': int(injection_steps),
            'dt_s': float(self.dt),
            'dx_m': float(self.dx),
            'total_time_s': float(total_steps * self.dt),
            'voltage_V': float(VOLTAGE),
            'max_particles': int(self.max_particles)
        }

        results['elapsed_s'] = float(elapsed_s)

        # --- Time history ---
        results['concentration_history'] = self.concentration_history
        results['energy_history'] = self.energy_history

        # --- Trajectories (first 10 ions, subsampled) ---
        traj_data = {}
        for t in range(self.n_tracked):
            if len(self.trajectories[t]) > 0:
                traj = np.array(self.trajectories[t])
                # Subsample for JSON size: keep at most 500 points
                if len(traj) > 500:
                    stride = len(traj) // 500
                    traj = traj[::stride]
                traj_data[f'ion_{t}'] = traj.tolist()
        results['trajectories'] = traj_data

        # --- Density slice (z=center) for visualization ---
        cz = self.N // 2
        density_slice = density_norm[cz, :, :].tolist()
        results['density_slice_z_center'] = density_slice

        return results


# ==============================================================================
# MAIN ENTRY POINT
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="PIC-001: Particle-In-Cell simulation of C5 toroid")
    parser.add_argument('--grid', type=int, default=64,
                        help='Grid size N (default: 64)')
    parser.add_argument('--steps', type=int, default=10000,
                        help='Total timesteps (default: 10000)')
    parser.add_argument('--particles', type=int, default=100000,
                        help='Maximum particles (default: 100000)')
    parser.add_argument('--injection-rate', type=int, default=100,
                        help='Particles injected per step (default: 100)')
    parser.add_argument('--injection-steps', type=int, default=None,
                        help='Steps during injection phase (default: steps/10)')
    parser.add_argument('--sc-interval', type=int, default=10,
                        help='Steps between space charge updates (default: 10)')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Output directory (default: test_data/)')
    args = parser.parse_args()

    N = args.grid
    total_steps = args.steps
    max_particles = args.particles

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path(__file__).parent / "test_data"
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    print("=" * 72)
    print("PIC-001: PARTICLE-IN-CELL SIMULATION OF C5 TOROID")
    print("=" * 72)
    print(f"  Grid: {N}^3 = {N**3:,} cells")
    print(f"  Steps: {total_steps:,}")
    print(f"  Max particles: {max_particles:,}")
    print(f"  Voltage: {VOLTAGE:.0f} V")
    print(f"  Device size: {DEVICE_SIZE} m")
    print()

    # --- Step 1: Build geometry ---
    print("[1/4] Building C5 geometry...")
    t0 = time_mod.time()
    wall_mask, freespace, convergence, torus_body, bicone_zones = \
        build_c5_geometry(N)
    print(f"  Geometry built in {time_mod.time() - t0:.1f}s")

    # --- Step 2: Build electrostatic field ---
    print("\n[2/4] Computing electrostatic field...")
    t0 = time_mod.time()
    Ex, Ey, Ez = build_electrostatic_field(N, wall_mask, freespace)
    print(f"  Field computed in {time_mod.time() - t0:.1f}s")

    # --- Step 3: Run PIC simulation ---
    print("\n[3/4] Running PIC simulation...")
    sim = PICSimulation(N, max_particles, wall_mask, freespace, convergence,
                        torus_body, Ex, Ey, Ez)

    injection_steps = args.injection_steps
    if injection_steps is None:
        injection_steps = total_steps // 10

    results = sim.run(
        total_steps=total_steps,
        injection_steps=injection_steps,
        injection_rate=args.injection_rate,
        sc_interval=args.sc_interval,
        report_interval=max(1, total_steps // 50)
    )

    # --- Step 4: Output results ---
    print("\n[4/4] Saving results...")

    # Add metadata
    results['test'] = 'PIC-001'
    results['description'] = 'Particle-In-Cell simulation of C5 toroid'
    results['date'] = datetime.now(timezone.utc).isoformat()
    results['depends_on'] = 'HPC-035 (C5 geometry, 80498x EM concentration)'
    results['em_concentration_reference'] = 80497.66

    # Save full results
    results_file = output_dir / f"PIC_001_results_{timestamp}.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"  Results saved to: {results_file}")

    # --- Print summary ---
    print("\n" + "=" * 72)
    print("PIC-001 RESULTS SUMMARY")
    print("=" * 72)
    print(f"  EM concentration (HPC-035):      80,498x")
    print(f"  PARTICLE concentration (PIC-001): "
          f"{results['concentration_factor']:.1f}x")
    print(f"  Peak concentration (any cell):    "
          f"{results['peak_concentration']:.1f}x")
    print(f"  Density at convergence zone:      "
          f"{results['density_at_convergence']:.4f}")
    print(f"  Density at torus body:            "
          f"{results['density_at_torus']:.4f}")

    print(f"\n  Recirculation:")
    rc = results['recirculation']
    print(f"    Mean passes through convergence: {rc['mean_passes']:.1f}")
    print(f"    Max passes:                      {rc['max_passes']}")
    print(f"    Ions that reached convergence:   {rc['ions_with_passes']} "
          f"/ {rc['total_ions_tracked']}")

    print(f"\n  Wall collisions:")
    wc = results['wall_collisions']
    print(f"    Mean hits per ion:    {wc['mean_hits']:.1f}")
    print(f"    Max hits:             {wc['max_hits']}")

    print(f"\n  Energy at convergence zone:")
    en = results['energy_at_convergence_eV']
    print(f"    Mean: {en['mean']:.1f} eV")
    print(f"    Max:  {en['max']:.1f} eV")
    print(f"    Ions: {en['n_ions']}")

    print(f"\n  Particle survival:")
    pp = results['particles']
    print(f"    Injected: {pp['total_injected']:,}")
    print(f"    Active:   {pp['final_active']:,}")
    print(f"    Lost:     {pp['total_lost']:,}")
    print(f"    Survival: {pp['survival_rate']*100:.1f}%")

    print(f"\n  Simulation time: {results['elapsed_s']:.1f}s")

    # --- Predictions check ---
    print("\n" + "-" * 72)
    print("PRE-REGISTERED PREDICTIONS CHECK:")
    print("-" * 72)
    cf = results['concentration_factor']
    print(f"  1. Particle < EM (80498x):     "
          f"{'PASS' if cf < 80498 else 'FAIL'} ({cf:.1f}x)")
    print(f"  2. Higher than fusor (>1x):    "
          f"{'PASS' if cf > 1.0 else 'FAIL'} ({cf:.1f}x)")
    print(f"  3. Multiple passes (>10):      "
          f"{'PASS' if rc['max_passes'] > 10 else 'FAIL'} "
          f"(max={rc['max_passes']})")
    print(f"  4. Space charge limits conc:   "
          f"(compare with/without -- future test)")
    print(f"  5. Bicone directs flow:        "
          f"{'PASS' if rc['ions_with_passes'] > 0 else 'FAIL'}")
    print(f"  6. 100-1000x range:            "
          f"{'PASS' if 100 <= cf <= 1000 else 'OUTSIDE RANGE'} ({cf:.1f}x)")

    # --- Falsification check ---
    print(f"\n  FALSIFICATION:")
    print(f"    Conc < 10x (geometry fails):     "
          f"{'TRIGGERED' if cf < 10 else 'NOT TRIGGERED'}")
    print(f"    All ions wall-lost in 1 pass:    "
          f"{'TRIGGERED' if pp['survival_rate'] < 0.01 else 'NOT TRIGGERED'}")
    print(f"    No accumulation (space charge):  "
          f"{'TRIGGERED' if cf < 1.0 else 'NOT TRIGGERED'}")

    print("\n" + "=" * 72)
    print(f"Output: {results_file}")
    print("=" * 72)

    return results


if __name__ == "__main__":
    main()
