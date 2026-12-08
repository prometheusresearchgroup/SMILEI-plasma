"""
Smilei input deck: FINALIZED C5 TOROID DESIGN
==============================================================================
NdFeB magnets (1.5T) + UV electron source + pulsed injection
Dual fuel ready: D-D or p-B11

Smilei uses NORMALIZED UNITS:
  Length: c/ω_pe (electron skin depth)
  Time: 1/ω_pe
  Velocity: c
  Electric field: m_e × c × ω_pe / e
  Magnetic field: m_e × ω_pe / e
  Density: n₀ (reference density)

Reference density: n₀ = 2.4e20 m⁻³ (deuterium at 1 Pa, 300K)
ω_pe = sqrt(n₀ × e² / (m_e × ε₀)) = 2.77e10 rad/s
c/ω_pe = 0.01083 m = 1.083 cm (skin depth)

Device: 20 cm = 18.47 skin depths
Tube radius: 1.5 cm = 1.385 skin depths
"""

import math
import numpy as np

# ==============================================================================
# REFERENCE PARAMETERS
# ==============================================================================

n0 = 2.4e20        # reference density (m^-3) — D2 at 1 Pa
e = 1.602e-19
m_e = 9.109e-31
eps0 = 8.854e-12
c = 3.0e8
mu0 = 4 * math.pi * 1e-7

omega_pe = math.sqrt(n0 * e**2 / (m_e * eps0))  # 2.77e10 rad/s
skin_depth = c / omega_pe                         # 0.01083 m = 1.083 cm

# Normalized B-field: B_norm = m_e * omega_pe / e
B_norm = m_e * omega_pe / e  # = 0.0001576 T
# So 1.5 T = 1.5 / B_norm = 9515 normalized units
B_target = 1.5  # Tesla
B_normalized = B_target / B_norm

# Normalized E-field: E_norm = m_e * c * omega_pe / e
E_norm = m_e * c * omega_pe / e  # = 47.27 V/m
# 50 kV across 10 cm = 500,000 V/m = 500000 / E_norm normalized
V_applied = 50000  # volts
gap = 0.10  # meters (center to wall)
E_applied = V_applied / gap  # 500,000 V/m
E_normalized = E_applied / E_norm

print(f"Normalization:")
print(f"  omega_pe = {omega_pe:.3e} rad/s")
print(f"  skin depth = {skin_depth*100:.3f} cm")
print(f"  B_norm = {B_norm:.4e} T  →  1.5 T = {B_normalized:.1f} normalized")
print(f"  E_norm = {E_norm:.2f} V/m  →  500 kV/m = {E_normalized:.1f} normalized")

# ==============================================================================
# GEOMETRY IN NORMALIZED UNITS
# ==============================================================================

# Device: 20 cm = 18.47 skin depths — TOO LARGE for full 3D.
# START WITH 2D AXISYMMETRIC (r-z plane through the torus center)
# This captures the torus cross-section and the bicone focusing.

# For 2D: simulate a slice through the torus.
# r-axis: 0 to R_major + 2*R_minor
# z-axis: -R_minor to +R_minor (one torus tube cross-section)

R_major_m = 0.08   # 8 cm
R_minor_m = 0.015  # 1.5 cm

R_major = R_major_m / skin_depth   # ~7.39
R_minor = R_minor_m / skin_depth   # ~1.385

# 2D grid: cover r = 0 to 12 skin depths, z = -3 to +3 skin depths
Lr = 12.0   # radial extent in skin depths
Lz = 6.0    # axial extent (centered on z=0)

# Resolution: ~20 cells per skin depth
dr = 0.05
dz = 0.05
nr = int(Lr / dr)
nz = int(Lz / dz)

# Timestep
dt = 0.95 * min(dr, dz) / math.sqrt(2)  # 2D CFL

# Simulation time: ~1000 plasma periods
# Plasma period = 2π/ω_pe = 2π normalized time units
t_sim = 2000.0  # normalized time
n_steps = int(t_sim / dt)

print(f"\n2D Grid:")
print(f"  Lr = {Lr:.1f}, Lz = {Lz:.1f} skin depths")
print(f"  nr = {nr}, nz = {nz}  ({nr*nz:,} cells)")
print(f"  dr = dz = {dr}")
print(f"  dt = {dt:.4f}")
print(f"  Steps = {n_steps}")
print(f"  R_major = {R_major:.2f}, R_minor = {R_minor:.2f} (skin depths)")


# ==============================================================================
# SMILEI BLOCKS
# ==============================================================================

Main(
    geometry = "2Dcartesian",   # r-z plane
    interpolation_order = 2,

    cell_length = [dr, dz],
    grid_length = [Lr, Lz],

    number_of_patches = [8, 4],

    timestep = dt,
    simulation_time = t_sim,

    EM_boundary_conditions = [
        ["silver-muller", "silver-muller"],  # r boundaries
        ["silver-muller", "silver-muller"],  # z boundaries
    ],

    random_seed = 42,
    print_every = n_steps // 50,
)


# ==============================================================================
# TORUS CROSS-SECTION AS DENSITY PROFILE
# ==============================================================================

# In the 2D r-z plane, the torus appears as a circular cross-section
# centered at (r = R_major, z = 0) with radius R_minor.

# Also include the bicone: a V-shape extending from the torus
# toward r = 0 (the convergence zone at the axis).

bicone_half_angle = math.radians(35.0)
tan_ba = math.tan(bicone_half_angle)

def torus_density(x, y):
    """Density profile for the torus cross-section in r-z plane.
    x = r (radial), y = z (axial).
    Returns 1.0 inside the torus/bicone, 0.0 outside.
    """
    # Torus tube cross-section
    dr_torus = x - R_major
    dz_torus = y - Lz/2  # center z at Lz/2
    dist = math.sqrt(dr_torus**2 + dz_torus**2)

    if dist < R_minor:
        return 1.0

    # Bicone: extends from inner torus wall toward the axis
    inner_wall_r = R_major - R_minor
    if x < inner_wall_r:
        # Distance along bicone axis (radial inward)
        axial_dist = inner_wall_r - x
        # Allowed z-extent at this radial position
        allowed_z = axial_dist * tan_ba
        dz_from_center = abs(y - Lz/2)
        if dz_from_center < allowed_z and axial_dist < R_major * 0.5:
            return 1.0

    return 0.0


# ==============================================================================
# SPECIES: DEUTERIUM IONS
# ==============================================================================

Species(
    name = "deuterium",
    position_initialization = "random",
    momentum_initialization = "maxwell-juettner",
    particles_per_cell = 16,
    mass = 2.0 * 1836.15267,  # deuterium in electron masses
    charge = 1.0,
    number_density = torus_density,
    mean_velocity = [0.0, 0.0, 0.0],
    temperature = [0.003],  # ~0.025 eV / 8.2 eV (normalized temp) — room temp
    boundary_conditions = [
        ["reflective", "reflective"],
        ["reflective", "reflective"],
    ],
)


# ==============================================================================
# SPECIES: ELECTRONS
# ==============================================================================

Species(
    name = "electron",
    position_initialization = "random",
    momentum_initialization = "maxwell-juettner",
    particles_per_cell = 16,
    mass = 1.0,
    charge = -1.0,
    number_density = torus_density,
    mean_velocity = [0.0, 0.0, 0.0],
    temperature = [0.25],  # ~2 eV in normalized units
    boundary_conditions = [
        ["reflective", "reflective"],
        ["reflective", "reflective"],
    ],
)


# ==============================================================================
# UV ELECTRON SOURCE: thermal electrons at convergence
# ==============================================================================

# Model as a low-density electron population near the axis (r ~ 0)
# These represent photoelectrons generated by UV hitting surfaces

def uv_electron_density(x, y):
    """Low-density electron source near the convergence axis."""
    # Convergence zone: r < 1 skin depth, near z = Lz/2
    dz = abs(y - Lz/2)
    if x < 1.5 and dz < 1.0:
        return 0.1  # 10% of main density — modest electron injection
    return 0.0

Species(
    name = "uv_electrons",
    position_initialization = "random",
    momentum_initialization = "maxwell-juettner",
    particles_per_cell = 4,
    mass = 1.0,
    charge = -1.0,
    number_density = uv_electron_density,
    temperature = [0.012],  # ~0.1 eV — cool photoelectrons
    boundary_conditions = [
        ["reflective", "reflective"],
        ["reflective", "reflective"],
    ],
)


# ==============================================================================
# EXTERNAL MAGNETIC FIELD: TOROIDAL (NdFeB Halbach)
# ==============================================================================

# In the 2D r-z plane, the toroidal B-field is OUT OF THE PLANE (B_y in 2D).
# It exists inside the torus tube and confines ions to the tube center.

def B_toroidal(x, y):
    """Toroidal magnetic field — exists inside the torus tube only."""
    dr_t = x - R_major
    dz_t = y - Lz/2
    dist = math.sqrt(dr_t**2 + dz_t**2)
    if dist < R_minor:
        return B_normalized  # 1.5 T in normalized units
    return 0.0

ExternalField(
    field = "Bz",  # out-of-plane in 2D = toroidal direction
    profile = B_toroidal,
)


# ==============================================================================
# EXTERNAL ELECTRIC FIELD: 50 kV RADIAL
# ==============================================================================

# Radial electric field pointing from torus wall toward axis (inward).
# Accelerates ions toward the convergence zone.

def E_radial(x, y):
    """Radial electric field — accelerates ions inward."""
    if x < 0.5:
        return 0.0  # avoid singularity at axis
    # 1/r dependence: stronger near center
    E_at_r = E_normalized * (R_major / max(x, 0.5))
    # Only inside the torus and bicone region
    if torus_density(x, y) > 0:
        return -E_at_r  # negative = pointing inward (toward r=0)
    return 0.0

ExternalField(
    field = "Ex",  # radial direction in 2D
    profile = E_radial,
)


# ==============================================================================
# COLLISIONS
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

Collisions(
    species1 = ["electron"],
    species2 = ["electron"],
    coulomb_log = 10.0,
)


# ==============================================================================
# DIAGNOSTICS
# ==============================================================================

# Field snapshot
DiagFields(
    every = n_steps // 20,
)

# Ion density along r-axis at z = center
DiagProbe(
    every = n_steps // 50,
    origin = [0.0, Lz/2],
    corners = [[Lr, Lz/2]],
    number = [nr],
    fields = ["Rho_deuterium", "Rho_electron", "Ex", "Bz"],
)

# 2D density map
DiagProbe(
    every = n_steps // 20,
    origin = [0.0, 0.0],
    corners = [[Lr, 0.0], [0.0, Lz]],
    number = [nr, nz],
    fields = ["Rho_deuterium", "Rho_electron"],
)

# Ion energy spectrum
DiagParticleBinning(
    deposited_quantity = "weight",
    every = n_steps // 10,
    species = ["deuterium"],
    axes = [
        ["ekin", 0, 0.1, 200],  # 0 to ~800 keV in normalized units
    ],
)

# Scalars
DiagScalar(
    every = n_steps // 100,
    vars = [
        "Uelm", "Ukin_deuterium", "Ukin_electron",
        "Ntot_deuterium", "Ntot_electron",
    ],
)

# Track 50 ions
DiagTrackParticles(
    species = "deuterium",
    every = n_steps // 500,
    attributes = ["x", "y", "px", "py"],
    filter = lambda particles: particles.id < 50,
)

print(f"\nInput deck ready.")
print(f"Run with: mpirun -np 4 /root/Smilei/smilei smilei_c5_finalized.py")
