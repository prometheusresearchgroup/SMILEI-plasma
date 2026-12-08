"""
Smilei input deck: C5 Torus + Bicone Chain with Deuterium ions
===========================================================================
Particle-In-Cell simulation of the fusion resonant toroid.

This is a Smilei "namelist" — a Python script that Smilei interprets
to set up the simulation. It defines the geometry, species, fields,
and diagnostics.

The C5 geometry:
  - Torus with major radius 0.08m, minor radius 0.015m
  - 6 bicone concentrators at 35° half-angle
  - Connecting channels between bicone bases
  - Convergence zone at center (~1 cm radius)
  - 30 kV applied between center electrode and torus wall

Species:
  - Deuterium ions (D+): created by ionization in the discharge
  - Electrons: created alongside ions to maintain quasi-neutrality

Physics included by Smilei automatically:
  - Full electromagnetic PIC (Maxwell + particle pusher)
  - Space charge (self-consistent fields)
  - Coulomb collisions (if enabled)
  - Binary collisions and ionization (if enabled)
"""

import math
import numpy as np

# ==============================================================================
# PHYSICAL PARAMETERS
# ==============================================================================

# Device dimensions (meters)
L_device = 0.20       # 20 cm total extent
R_major = 0.08        # torus major radius
R_minor = 0.015       # torus minor radius
bicone_angle = 35.0   # half-angle in degrees
voltage = 30000.0     # 30 kV

# Gas parameters
n_gas = 2.4e20        # deuterium density at 1 Pa, 300 K (m^-3)
T_electron = 2.0      # initial electron temperature (eV)
T_ion = 0.025         # initial ion temperature (eV) — room temp

# Simulation grid
Lx = L_device
Ly = L_device
Lz = L_device

# Resolution: ~1 mm per cell
dx = 0.001  # 1 mm
nx = int(Lx / dx)
ny = int(Ly / dx)
nz = int(Lz / dx)

# Time parameters
# Timestep from CFL: dt < dx / (c * sqrt(3))
# For electrostatic: dt < dx / v_max where v_max ~ 1.7e6 m/s (30 keV deuterium)
c = 3.0e8
dt_cfl = 0.5 * dx / c  # electromagnetic CFL
t_total = 1.0e-7       # 100 ns — enough for many ion transit times
n_steps = int(t_total / dt_cfl)

print(f"Grid: {nx} x {ny} x {nz} = {nx*ny*nz:.1e} cells")
print(f"Timestep: {dt_cfl:.2e} s")
print(f"Total steps: {n_steps}")
print(f"Total time: {t_total:.2e} s")


# ==============================================================================
# SMILEI MAIN BLOCK
# ==============================================================================

Main(
    geometry = "3Dcartesian",
    interpolation_order = 2,

    cell_length = [dx, dx, dx],
    grid_length = [Lx, Ly, Lz],

    number_of_patches = [4, 4, 4],  # parallelization patches

    timestep = dt_cfl,
    simulation_time = t_total,

    EM_boundary_conditions = [
        ["silver-muller"],  # absorbing boundaries
        ["silver-muller"],
        ["silver-muller"],
    ],

    solve_poisson = True,  # self-consistent electrostatics

    random_seed = 42,

    print_every = n_steps // 100,  # progress every 1%
)


# ==============================================================================
# C5 TORUS GEOMETRY AS DENSITY PROFILE
# ==============================================================================

# In Smilei, we define the geometry through the particle density profile.
# Particles exist where density > 0 (inside the torus free space).
# We use a Python function to define the C5 shape.

center_x = Lx / 2
center_y = Ly / 2
center_z = Lz / 2

def in_torus(x, y, z):
    """Return True if (x,y,z) is inside the torus free space."""
    dx_ = x - center_x
    dy_ = y - center_y
    dz_ = z - center_z

    # Distance from z-axis in xy-plane
    rho = math.sqrt(dx_**2 + dy_**2)

    # Distance from torus ring
    d_torus = math.sqrt((rho - R_major)**2 + dz_**2)

    return d_torus < R_minor

def in_bicone(x, y, z, tip_angle_rad, tip_x, tip_y, tip_z, dir_x, dir_y):
    """Return True if point is inside a bicone."""
    dx_ = x - tip_x
    dy_ = y - tip_y
    dz_ = z - tip_z

    # Project onto bicone axis
    axis_len = math.sqrt(dir_x**2 + dir_y**2)
    if axis_len < 1e-10:
        return False
    ax = dir_x / axis_len
    ay = dir_y / axis_len

    proj = dx_ * ax + dy_ * ay

    # Perpendicular distance
    perp_x = dx_ - proj * ax
    perp_y = dy_ - proj * ay
    perp_dist = math.sqrt(perp_x**2 + perp_y**2 + dz_**2)

    # Bicone: radius = |proj| * tan(angle)
    allowed = abs(proj) * math.tan(tip_angle_rad)

    height = L_device / 8
    return perp_dist < allowed and abs(proj) < height / 2

def density_profile(x, y, z):
    """Density profile for the C5 toroid interior.
    Returns n_gas inside the free space, 0 in walls.
    """
    # Check torus
    if in_torus(x, y, z):
        return n_gas

    # Check 6 bicones
    angle_rad = math.radians(bicone_angle)
    inner_r = R_major - R_minor

    for k in range(6):
        theta = 2 * math.pi * k / 6
        tip_x = center_x + inner_r * math.cos(theta)
        tip_y = center_y + inner_r * math.sin(theta)
        dir_x = -math.cos(theta)
        dir_y = -math.sin(theta)

        if in_bicone(x, y, z, angle_rad, tip_x, tip_y, center_z, dir_x, dir_y):
            return n_gas

    # Check convergence sphere
    dr = math.sqrt((x - center_x)**2 + (y - center_y)**2 + (z - center_z)**2)
    if dr < 0.01:  # 1 cm convergence sphere
        return n_gas

    return 0.0  # wall / outside


# ==============================================================================
# SPECIES: DEUTERIUM IONS
# ==============================================================================

Species(
    name = "deuterium",
    position_initialization = "random",
    momentum_initialization = "maxwell-juettner",
    particles_per_cell = 8,
    mass = 2.0 * 1836.15267,  # deuterium mass in electron masses
    charge = 1.0,
    number_density = density_profile,
    temperature = [T_ion],  # eV
    boundary_conditions = [
        ["reflective"],
        ["reflective"],
        ["reflective"],
    ],
)


# ==============================================================================
# SPECIES: ELECTRONS
# ==============================================================================

Species(
    name = "electron",
    position_initialization = "random",
    momentum_initialization = "maxwell-juettner",
    particles_per_cell = 8,
    mass = 1.0,
    charge = -1.0,
    number_density = density_profile,
    temperature = [T_electron],  # eV
    boundary_conditions = [
        ["reflective"],
        ["reflective"],
        ["reflective"],
    ],
)


# ==============================================================================
# EXTERNAL FIELD: 30 kV APPLIED VOLTAGE
# ==============================================================================

# Applied electric field: radial, from torus wall toward center
# E = V / r (simplified spherical convergence)

def applied_Ex(x, y, z):
    dx_ = x - center_x
    r = math.sqrt(dx_**2 + (y - center_y)**2 + (z - center_z)**2)
    r = max(r, 0.005)  # cap at 5 mm to avoid singularity
    return -voltage * dx_ / (r * r)  # pointing toward center

def applied_Ey(x, y, z):
    dy_ = y - center_y
    r = math.sqrt((x - center_x)**2 + dy_**2 + (z - center_z)**2)
    r = max(r, 0.005)
    return -voltage * dy_ / (r * r)

def applied_Ez(x, y, z):
    dz_ = z - center_z
    r = math.sqrt((x - center_x)**2 + (y - center_y)**2 + dz_**2)
    r = max(r, 0.005)
    return -voltage * dz_ / (r * r)

ExternalField(
    field = "Ex",
    profile = applied_Ex,
)

ExternalField(
    field = "Ey",
    profile = applied_Ey,
)

ExternalField(
    field = "Ez",
    profile = applied_Ez,
)


# ==============================================================================
# COLLISIONS (Coulomb)
# ==============================================================================

Collisions(
    species1 = ["deuterium"],
    species2 = ["electron"],
    coulomb_log = 10.0,
)

Collisions(
    species1 = ["deuterium"],
    species2 = ["deuterium"],
    coulomb_log = 10.0,
)


# ==============================================================================
# DIAGNOSTICS
# ==============================================================================

# Particle density map
DiagFields(
    every = n_steps // 50,  # 50 snapshots
)

# Ion density
DiagProbe(
    every = n_steps // 50,
    origin = [0, Ly/2, Lz/2],
    corners = [[Lx, Ly/2, Lz/2]],
    number = [nx],
    fields = ["Rho_deuterium", "Ex", "Ey", "Ez"],
)

# 2D slice through midplane
DiagProbe(
    every = n_steps // 20,
    origin = [0, 0, Lz/2],
    corners = [[Lx, 0, Lz/2], [0, Ly, Lz/2]],
    number = [nx, ny],
    fields = ["Rho_deuterium", "Rho_electron"],
)

# Particle binning: energy spectrum at convergence
DiagParticleBinning(
    deposited_quantity = "weight",
    every = n_steps // 10,
    species = ["deuterium"],
    axes = [
        ["ekin", 0, 100000, 200],  # 0 to 100 keV, 200 bins
    ],
)

# Track 100 particles for trajectory visualization
DiagTrackParticles(
    species = "deuterium",
    every = n_steps // 1000,
    attributes = ["x", "y", "z", "px", "py", "pz"],
    filter = lambda particles: particles.id < 100,
)

# Scalar diagnostics (total energy, particle count, etc.)
DiagScalar(
    every = n_steps // 200,
    vars = [
        "Uelm",           # EM field energy
        "Ukin_deuterium",  # ion kinetic energy
        "Ukin_electron",   # electron kinetic energy
        "Ntot_deuterium",  # total ion count
        "Ntot_electron",   # total electron count
    ],
)
