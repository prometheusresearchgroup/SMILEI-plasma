"""
Smilei 2D Comparison: Diamond Filtering + f|t Pulse Timing
==============================================================================
TEST ID: SMILEI-2D-DIAMOND-PULSE-001
Date: 2026-04-05

2×2 matrix test on existing Hetzner (8 cores):
  Config A: Multi-mode  + Continuous  (baseline)
  Config B: Single-mode + Continuous  (diamond filtering only)
  Config C: Multi-mode  + f|t pulsed  (timing only)
  Config D: Single-mode + f|t pulsed  (full design)

Set the CONFIG variable below (or via environment: SMILEI_CONFIG=A)

All configs inject IDENTICAL total energy (protocol: Energy Normalization Gate).

Normalization: reference density chosen so skin depth = 1 cm.
"""

import math
import os

# ==============================================================================
# CONFIG SELECTION
# ==============================================================================

CONFIG = os.environ.get("SMILEI_CONFIG", "A")
assert CONFIG in ("A", "B", "C", "D"), f"Invalid config: {CONFIG}. Use A, B, C, or D."

DIAMOND = CONFIG in ("B", "D")   # single-mode (diamond filtering)
PULSED  = CONFIG in ("C", "D")   # f|t pulse timing

print(f"")
print(f"========================================")
print(f"  CONFIG {CONFIG}")
print(f"  Diamond filtering: {'YES' if DIAMOND else 'NO'}")
print(f"  f|t pulsed timing: {'YES' if PULSED else 'NO'}")
print(f"========================================")
print(f"")

# ==============================================================================
# NORMALIZATION — skin depth = 1 cm
# ==============================================================================

c_SI   = 2.998e8
e_SI   = 1.602e-19
m_e_SI = 9.109e-31
eps0   = 8.854e-12

target_skin = 0.01          # 1 cm
omega_ref   = c_SI / target_skin                        # 2.998e10 rad/s
n_ref       = omega_ref**2 * m_e_SI * eps0 / e_SI**2    # 2.828e17 m⁻³

n_plasma_SI = 2.4e20
n_actual    = n_plasma_SI / n_ref   # 848.6

B_norm = m_e_SI * omega_ref / e_SI      # 0.1706 T
E_norm = m_e_SI * c_SI * omega_ref / e_SI

# ==============================================================================
# DEVICE PARAMETERS
# ==============================================================================

R_major = 8.0       # skin depths = 8 cm
R_minor = 1.5       # skin depths = 1.5 cm (tube radius)
R_channel = 0.5

# ECR-matched B-field
tube_diameter_m = 2 * R_minor * target_skin     # 0.03 m
f_TE11 = 1.841 * c_SI / (math.pi * tube_diameter_m)   # 5.856 GHz
B_target = 2 * math.pi * m_e_SI * f_TE11 / e_SI       # 0.2094 T
B_normalized = B_target / B_norm                        # 1.227

omega_drive = 2 * math.pi * f_TE11
omega_drive_norm = omega_drive / omega_ref              # 1.227

# f|t pulse timing
m_d = 2 * 1.673e-27
E_ion_target = 20e3 * e_SI
v_ion = math.sqrt(2 * E_ion_target / m_d)
half_circuit_m = math.pi * R_major * target_skin
t_bounce = half_circuit_m / v_ion
convergence_crossing = 0.02 / v_ion

t_bounce_norm = t_bounce * omega_ref        # 5448
pulse_width_norm = convergence_crossing * omega_ref  # 434
duty_cycle = pulse_width_norm / t_bounce_norm        # 0.080

# Pulsed amplitude scaling: match time-averaged power to continuous
# Continuous: power ∝ A²
# Pulsed: power ∝ A_pulse² × duty_cycle → A_pulse = A / √duty_cycle
# So pulsed amplitude = 1/√0.08 ≈ 3.54× continuous amplitude
pulse_amp_scale = 1.0 / math.sqrt(duty_cycle) if PULSED else 1.0

print(f"n_actual     = {n_actual:.1f} × n_ref")
print(f"B_target     = {B_target:.4f} T = {B_normalized:.3f} norm")
print(f"f_drive      = {f_TE11/1e9:.3f} GHz (ω = {omega_drive_norm:.4f} norm)")
print(f"t_bounce     = {t_bounce*1e9:.1f} ns = {t_bounce_norm:.0f} norm")
print(f"pulse_width  = {convergence_crossing*1e9:.1f} ns = {pulse_width_norm:.0f} norm")
print(f"duty_cycle   = {duty_cycle*100:.1f}%")
print(f"pulse_amp    = {pulse_amp_scale:.3f}× (energy normalized)")

# ==============================================================================
# 2D GRID (r-z cross-section)
# ==============================================================================

Lr = 20.0       # radial extent (skin depths)
Lz = 5.0        # axial extent (centered on torus midplane)

dx = 0.05       # 0.5 mm per cell (v2 resolution)
dz = 0.05

Nx = int(Lr / dx)   # 400
Nz = int(Lz / dz)   # 100

dt = 0.95 * min(dx, dz) / math.sqrt(2.0)   # 2D CFL
t_sim = 12000.0     # ~400 ns, 2.2 bounces
n_steps = int(t_sim / dt)

# Domain center references
center_r = Lr / 2.0   # torus center at r = 10 skin depths
center_z = Lz / 2.0   # z center at 2.5

# Bicone
bicone_half_angle = 35.0
tan_bicone = math.tan(math.radians(bicone_half_angle))
inner_wall_R = R_major - R_minor  # 6.5 skin depths from axis

tube_cells = int(2 * R_minor / dx)
phys_ns = t_sim / omega_ref * 1e9
n_bounces = t_sim / t_bounce_norm

print(f"")
print(f"Grid:     {Nx} × {Nz} = {Nx*Nz:,} cells")
print(f"dx = dz = {dx} skin depths = {dx*target_skin*1000:.2f} mm")
print(f"Tube:     {tube_cells} cells across diameter")
print(f"dt        = {dt:.6f}")
print(f"Steps     = {n_steps:,}")
print(f"Sim time  = {phys_ns:.0f} ns = {n_bounces:.1f} bounces")

# ==============================================================================
# GEOMETRY FUNCTIONS
# ==============================================================================

def plasma_density(x, y):
    """
    2D torus cross-section + bicone in r-z plane.
    x = radial coordinate, y = axial (z) coordinate.
    Returns n_actual inside plasma, 0 outside.
    """
    dr = x - center_r
    dz = y - center_z
    dist = math.sqrt(dr*dr + dz*dz)

    # Inside torus tube
    if dist < R_minor:
        return n_actual

    # Bicone: extends from inner torus wall toward axis (r = 0)
    if x < (center_r - R_minor) and x > 0.5:
        axial_dist = (center_r - R_minor) - x
        allowed_z = axial_dist * tan_bicone
        if abs(dz) < allowed_z and axial_dist < inner_wall_R * 0.7:
            return n_actual

    return 0.0


def uv_density(x, y):
    """
    UV photoelectrons from tungsten bicone tip.
    In 2D, the tip is at the inner end of the bicone reach,
    near the convergence zone (small r).
    """
    tip_r = (center_r - R_minor) - inner_wall_R * 0.7
    if tip_r < 0.5:
        tip_r = 0.5
    dist = math.sqrt((x - tip_r)**2 + (y - center_z)**2)
    if dist < 0.5:
        return n_actual * 0.1
    return 0.0


# ==============================================================================
# MAGNETIC FIELD
# ==============================================================================

def Bz_profile(x, y):
    """
    Toroidal B-field (0.209 T). In 2D r-z, the toroidal direction
    is OUT OF THE PLANE → Bz component.
    Only inside the torus tube.
    """
    dr = x - center_r
    dz = y - center_z
    if math.sqrt(dr*dr + dz*dz) < R_minor:
        return B_normalized
    return 0.0


# ==============================================================================
# EM DRIVE — ANTENNA TIME PROFILES
# ==============================================================================

def _single_mode_continuous(t):
    """Pure ECR frequency, constant amplitude. (Diamond + continuous)"""
    return math.sin(omega_drive_norm * t)


def _multi_mode_continuous(t):
    """
    ECR + 2nd harmonic, energy-matched to single-mode.
    Models unfiltered cavity with multiple modes.
    Amplitude split: A/√2 at each frequency → total energy = A².
    """
    inv_sqrt2 = 0.7071067811865476
    return (inv_sqrt2 * math.sin(omega_drive_norm * t)
          + inv_sqrt2 * math.sin(2.0 * omega_drive_norm * t))


def _single_mode_pulsed(t):
    """
    Pure ECR frequency, f|t pulsed envelope.
    ON during convergence crossing, OFF during transit.
    Amplitude scaled up by 1/√duty_cycle to match total energy.
    """
    phase = t % t_bounce_norm
    if phase < pulse_width_norm:
        return pulse_amp_scale * math.sin(omega_drive_norm * t)
    return 0.0


def _multi_mode_pulsed(t):
    """
    ECR + 2nd harmonic, f|t pulsed, energy-matched.
    """
    phase = t % t_bounce_norm
    if phase < pulse_width_norm:
        inv_sqrt2 = 0.7071067811865476
        return pulse_amp_scale * (
            inv_sqrt2 * math.sin(omega_drive_norm * t)
          + inv_sqrt2 * math.sin(2.0 * omega_drive_norm * t))
    return 0.0


# Select the antenna profile based on config
_antenna_profiles = {
    "A": _multi_mode_continuous,
    "B": _single_mode_continuous,
    "C": _multi_mode_pulsed,
    "D": _single_mode_pulsed,
}
antenna_time = _antenna_profiles[CONFIG]

print(f"Antenna:  {antenna_time.__doc__.strip().split(chr(10))[0]}")


def antenna_space(x, y):
    """
    Antenna location: inner torus wall, near the bicone entrance.
    Injects current into the tube to excite the TE11 mode.
    """
    target_x = center_r - R_minor  # inner wall
    dist = math.sqrt((x - target_x)**2 + (y - center_z)**2)
    if dist < 0.5:
        return 1.0
    return 0.0


# ==============================================================================
# SMILEI MAIN
# ==============================================================================

Main(
    geometry = "2Dcartesian",
    interpolation_order = 2,
    cell_length = [dx, dz],
    grid_length = [Lr, Lz],
    number_of_patches = [16, 4],
    timestep = dt,
    simulation_time = t_sim,
    EM_boundary_conditions = [
        ["silver-muller", "silver-muller"],
        ["silver-muller", "silver-muller"],
    ],
    random_seed = 42,
    reference_angular_frequency_SI = omega_ref,
    print_every = max(1, n_steps // 200),
)

# ==============================================================================
# SPECIES
# ==============================================================================

# Deuterium ions (reactant)
Species(
    name = "deuterium",
    position_initialization = "random",
    momentum_initialization = "maxwell-juettner",
    particles_per_cell = 16,
    atomic_number = 1,
    mass = 3670.5,
    charge = 1.0,
    number_density = plasma_density,
    mean_velocity = [0.0, 0.0, 0.0],
    temperature = [0.003],
    boundary_conditions = [
        ["reflective", "reflective"],
        ["reflective", "reflective"],
    ],
    pusher = "boris",
)

# Bulk electrons
Species(
    name = "electron",
    position_initialization = "random",
    momentum_initialization = "maxwell-juettner",
    particles_per_cell = 16,
    mass = 1.0,
    charge = -1.0,
    number_density = plasma_density,
    mean_velocity = [0.0, 0.0, 0.0],
    temperature = [0.25],
    boundary_conditions = [
        ["reflective", "reflective"],
        ["reflective", "reflective"],
    ],
    pusher = "boris",
)

# UV photoelectrons (from tungsten tip)
Species(
    name = "uv_electrons",
    position_initialization = "random",
    momentum_initialization = "maxwell-juettner",
    particles_per_cell = 8,
    mass = 1.0,
    charge = -1.0,
    number_density = uv_density,
    mean_velocity = [0.0, 0.0, 0.0],
    temperature = [0.012],
    boundary_conditions = [
        ["reflective", "reflective"],
        ["reflective", "reflective"],
    ],
    pusher = "boris",
)

# He-3 fusion product (starts empty)
Species(
    name = "helium3",
    position_initialization = "random",
    momentum_initialization = "maxwell-juettner",
    particles_per_cell = 0,
    atomic_number = 2,
    mass = 5497.9,
    charge = 2.0,
    number_density = 0.,
    boundary_conditions = [
        ["reflective", "reflective"],
        ["reflective", "reflective"],
    ],
    pusher = "boris",
)

# Neutron fusion product (starts empty)
Species(
    name = "neutron",
    position_initialization = "random",
    momentum_initialization = "maxwell-juettner",
    particles_per_cell = 0,
    atomic_number = 0,
    mass = 1838.7,
    charge = 0.,
    number_density = 0.,
    boundary_conditions = [
        ["reflective", "reflective"],
        ["reflective", "reflective"],
    ],
    pusher = "boris",
)

# ==============================================================================
# EXTERNAL FIELDS
# ==============================================================================

ExternalField(field = "Bz", profile = Bz_profile)

# ==============================================================================
# ANTENNA (EM drive)
# ==============================================================================

Antenna(
    field = "Jz",
    space_profile = antenna_space,
    time_profile = antenna_time,
)

# ==============================================================================
# COLLISIONS + D-D FUSION
# ==============================================================================

# D-D with fusion reaction
Collisions(
    species1 = ["deuterium"],
    species2 = ["deuterium"],
    coulomb_log = 10.0,
    nuclear_reaction = ["helium3", "neutron"],
    debug_every = max(1, n_steps // 100),
)

Collisions(
    species1 = ["deuterium"],
    species2 = ["electron"],
    coulomb_log = 10.0,
)

Collisions(
    species1 = ["electron"],
    species2 = ["electron"],
    coulomb_log = 10.0,
)

Collisions(
    species1 = ["deuterium"],
    species2 = ["uv_electrons"],
    coulomb_log = 10.0,
)

Collisions(
    species1 = ["electron"],
    species2 = ["uv_electrons"],
    coulomb_log = 10.0,
)

# ==============================================================================
# DIAGNOSTICS
# ==============================================================================

# Scalars — every 0.5%
DiagScalar(
    every = max(1, n_steps // 200),
    vars = [
        "Uelm",
        "Ukin_deuterium", "Ukin_electron", "Ukin_uv_electrons",
        "Ukin_helium3", "Ukin_neutron",
        "Ntot_deuterium", "Ntot_electron", "Ntot_uv_electrons",
        "Ntot_helium3", "Ntot_neutron",
    ],
)

# 2D field snapshots — every 5%
DiagFields(
    every = max(1, n_steps // 20),
    fields = ["Rho_deuterium", "Rho_electron", "Ex", "Ey", "Bz"],
)

# Radial probe through center — every 2%
DiagProbe(
    every = max(1, n_steps // 50),
    origin = [0.0, center_z],
    corners = [[Lr, center_z]],
    number = [Nx],
    fields = ["Rho_deuterium", "Rho_electron", "Ex", "Bz"],
)

# Ion energy spectrum — every 5%
DiagParticleBinning(
    deposited_quantity = "weight",
    every = max(1, n_steps // 20),
    species = ["deuterium"],
    axes = [
        ["ekin", 0, 0.1, 200],
    ],
)

# He-3 count (fusion monitor) — every 2%
DiagParticleBinning(
    deposited_quantity = "weight",
    every = max(1, n_steps // 50),
    species = ["helium3"],
    axes = [
        ["x", 0, Lr, 10],
    ],
)

# Track 50 deuterium ions
DiagTrackParticles(
    species = "deuterium",
    every = max(1, n_steps // 500),
    attributes = ["x", "y", "px", "py"],
    filter = lambda particles: particles.id < 50,
)

# ==============================================================================
# CHECKPOINTING
# ==============================================================================

Checkpoints(
    dump_step = max(1, n_steps // 10),
    dump_minutes = 0,
    exit_after_dump = False,
    keep_n_dumps = 2,
)

# ==============================================================================
# SUMMARY
# ==============================================================================

est_filled = int(Nx * Nz * 0.30)
est_particles = est_filled * 16 * 3

print(f"")
print(f"=== CONFIG {CONFIG} READY ===")
print(f"Grid:       {Nx}×{Nz} = {Nx*Nz:,} cells ({est_filled:,} filled)")
print(f"Particles:  ~{est_particles:,}")
print(f"Steps:      {n_steps:,}")
print(f"Time:       {phys_ns:.0f} ns ({n_bounces:.1f} bounces)")
print(f"Diamond:    {'YES (single-mode)' if DIAMOND else 'NO (multi-mode)'}")
print(f"Pulsed:     {'YES (f|t at bounce freq)' if PULSED else 'NO (continuous)'}")
print(f"")
print(f"Run: SMILEI_CONFIG={CONFIG} mpirun -np 8 /root/Smilei/smilei smilei_2d_comparison.py")
