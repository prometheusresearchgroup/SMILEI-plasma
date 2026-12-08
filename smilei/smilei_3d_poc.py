"""
Smilei 3D Proof-of-Concept: C5 Toroid Fusion Resonant Device
==============================================================================
TEST ID: SMILEI-3D-POC-001
Date: 2026-04-05

Full 3D PIC simulation of the C5 toroid geometry. Production-grade.

Design principles:
  - Geometry provides confinement and concentration (80,498x EM, HPC-035)
  - Diamond walls filter to single resonant mode (0.942 coherence, HPC-036)
  - B-field is CONSTRUCTIVE: ECR-matched to tube TE11 waveguide mode
  - EM pulses follow f|t timing: fire at convergence, wait through transit
  - UV on tungsten tips → photoelectrons → neutralize space charge
  - D-D fusion tracked natively by Smilei (D(d,n)He³)

NORMALIZATION (critical — v2 approach):
  Reference density is CHOSEN so that skin depth = 1 cm.
  This makes the 20 cm device fit in 20 skin depths.
  The actual plasma density is expressed as a MULTIPLE of n_ref.

  n_ref = 2.828e17 m⁻³  (gives c/ω_ref = 1 cm)
  ω_ref = 3.0e10 rad/s
  n_actual = 2.4e20 / n_ref = 848.6 (in normalized units)

  B_norm = m_e × ω_ref / e = 0.1706 T
  E_norm = m_e × c × ω_ref / e = 5.117e7 V/m

  Time: 1 normalized unit = 1/ω_ref = 33.33 ps
  Length: 1 normalized unit = c/ω_ref = 1.0 cm

HPC data informing this design:
  HPC-035: C5 geometry 80,498x concentration, 2 modes (2.985/8.321 GHz)
           Alternating hot tips (0,2,4) / cold tips (1,3,5)
  HPC-036: Diamond walls 0.942 coherence, zero modes (single filter)
  HPC-038: Octahedral voids carry 99.96% of resonant energy

CONFIGURABLE: Grid resolution and simulation time are parameterized.
  Set GRID_N and T_SIM at the top for your hardware:
    Scout run:      GRID_N=64,  T_SIM=6000   (~1 day,  9 cells/tube)
    Standard:       GRID_N=96,  T_SIM=6000   (~4 days, 14 cells/tube, 1 bounce)
    Convincing:     GRID_N=128, T_SIM=15000  (needs 32+ cores, 19 cells/tube, 3 bounces)
    Production:     GRID_N=200, T_SIM=30000  (needs HPC cluster, 28 cells/tube, 5 bounces)
"""

import math

# ==============================================================================
# USER-CONFIGURABLE PARAMETERS
# ==============================================================================

GRID_N  = 200       # cells per skin depth along x and y (200 for production)
GRID_NZ = 60        # cells along z (tube cross-section direction)
T_SIM   = 30000.0   # normalized simulation time (30000 ≈ 1 µs ≈ 5.5 bounces)
MPI_PROCS = 8       # number of MPI processes (adjust patches below)

# ==============================================================================
# NORMALIZATION — REFERENCE DENSITY CHOSEN FOR GRID CONVENIENCE
# ==============================================================================

c_SI     = 2.998e8
e_SI     = 1.602e-19
m_e_SI   = 9.109e-31
eps0     = 8.854e-12

# Choose reference so skin depth = 1 cm = 0.01 m
target_skin = 0.01  # 1 cm
omega_ref   = c_SI / target_skin                            # 2.998e10 rad/s
n_ref       = omega_ref**2 * m_e_SI * eps0 / e_SI**2        # 2.828e17 m⁻³

# Actual plasma density as multiple of reference
n_plasma_SI = 2.4e20    # D₂ at ~1 Pa, 300K
n_actual    = n_plasma_SI / n_ref   # ~848.6 in normalized units

# Normalization factors
B_norm   = m_e_SI * omega_ref / e_SI           # 0.1706 T
E_norm   = m_e_SI * c_SI * omega_ref / e_SI    # 5.117e7 V/m

# ==============================================================================
# DEVICE PARAMETERS — ALL DERIVED FROM GEOMETRY
# ==============================================================================

# Torus dimensions (in cm → skin depths, since 1 skin depth = 1 cm)
R_major = 8.0       # 8 cm = 8 skin depths
R_minor = 1.5       # 1.5 cm = 1.5 skin depths (tube radius, 3 cm diameter)
R_channel = 0.5     # 0.5 cm channel radius

# ECR-matched magnetic field
# Tube diameter 3 cm → TE11 cutoff = 1.841 × c / (π × d)
tube_diameter_m = 2 * R_minor * target_skin  # 0.03 m
f_TE11   = 1.841 * c_SI / (math.pi * tube_diameter_m)     # 5.856 GHz
B_target = 2 * math.pi * m_e_SI * f_TE11 / e_SI           # 0.2094 T
B_normalized = B_target / B_norm                            # 1.227

# EM drive frequency (= ECR = TE11)
omega_drive     = 2 * math.pi * f_TE11                     # 3.679e10 rad/s
omega_drive_norm = omega_drive / omega_ref                  # 1.227

# f|t pulse timing — from ion bounce physics
m_d = 2 * 1.673e-27         # deuterium mass [kg]
E_ion_target = 20e3 * e_SI  # target 20 keV
v_ion = math.sqrt(2 * E_ion_target / m_d)
half_circuit_m = math.pi * R_major * target_skin   # half torus circumference [m]
t_bounce = half_circuit_m / v_ion                   # ~181.6 ns
convergence_crossing = 0.02 / v_ion                 # ~14.5 ns (2 cm zone)

t_bounce_norm = t_bounce * omega_ref                # ~5448
pulse_width_norm = convergence_crossing * omega_ref # ~434

print(f"=== SMILEI 3D POC — C5 TOROID (PRODUCTION) ===")
print(f"Reference: n_ref = {n_ref:.3e} m⁻³, skin = {target_skin*100:.0f} cm")
print(f"Actual density: {n_actual:.1f} × n_ref = {n_plasma_SI:.1e} m⁻³")
print(f"B_target = {B_target:.4f} T → {B_normalized:.3f} normalized (ECR @ {f_TE11/1e9:.2f} GHz)")
print(f"ω_drive = {omega_drive_norm:.4f} normalized")
print(f"R_major = {R_major:.1f}, R_minor = {R_minor:.1f} skin depths")
print(f"")
print(f"=== f|t PULSE TIMING ===")
print(f"Ion v at 20 keV = {v_ion:.3e} m/s")
print(f"Half-circuit = {t_bounce*1e9:.1f} ns = {t_bounce_norm:.0f} normalized")
print(f"Pulse width  = {convergence_crossing*1e9:.1f} ns = {pulse_width_norm:.0f} normalized")
print(f"Duty cycle   = {convergence_crossing/t_bounce*100:.1f}%")

# ==============================================================================
# 3D GRID
# ==============================================================================

Lx = 20.0    # 20 skin depths = 20 cm (covers full torus diameter + padding)
Ly = 20.0
Lz = 6.0     # 6 skin depths = 6 cm (covers tube diameter in z)

dx = Lx / GRID_N
dy = Ly / GRID_N
dz = Lz / GRID_NZ

Nx = GRID_N
Ny = GRID_N
Nz = GRID_NZ

dt = 0.95 * min(dx, dy, dz) / math.sqrt(3.0)
n_steps = int(T_SIM / dt)

# Patch decomposition — must evenly divide grid
# For 8 MPI: 4×2×1 or 2×2×2 or 8×1×1 etc
# Choose based on grid dimensions
n_patches_x = 8
n_patches_y = 8
n_patches_z = 4
# Verify divisibility
assert Nx % n_patches_x == 0, f"Nx={Nx} not divisible by {n_patches_x}"
assert Ny % n_patches_y == 0, f"Ny={Ny} not divisible by {n_patches_y}"
assert Nz % n_patches_z == 0, f"Nz={Nz} not divisible by {n_patches_z}"

cx = Lx / 2.0
cy = Ly / 2.0
cz = Lz / 2.0

# Bicone geometry
bicone_half_angle = 35.0    # degrees (optimal from HPC-027)
tan_bicone = math.tan(math.radians(bicone_half_angle))
inner_wall_R = R_major - R_minor
bicone_reach = inner_wall_R * 0.7   # bicones extend 70% toward center

# 6 bicone positions at 60° intervals
bicone_angles_deg = [0, 60, 120, 180, 240, 300]
bicone_dirs = [(math.cos(math.radians(a)), math.sin(math.radians(a)))
               for a in bicone_angles_deg]

tube_cells = int(2 * R_minor / dx)
phys_time_ns = T_SIM / omega_ref * 1e9
n_bounces = T_SIM / t_bounce_norm

print(f"\n=== GRID ===")
print(f"Grid: {Nx} x {Ny} x {Nz} = {Nx*Ny*Nz:,} cells")
print(f"dx = dy = {dx:.4f}, dz = {dz:.4f} skin depths")
print(f"Resolution: {dx*target_skin*1000:.2f} mm per cell")
print(f"Tube: {tube_cells} cells across diameter")
print(f"dt = {dt:.6f}, Steps = {n_steps:,}")
print(f"Sim time: {T_SIM:.0f} norm = {phys_time_ns:.0f} ns = {n_bounces:.1f} bounces")
print(f"Patches: {n_patches_x}x{n_patches_y}x{n_patches_z}")


# ==============================================================================
# GEOMETRY FUNCTIONS
# ==============================================================================

def torus_density_3d(x, y, z):
    """
    Returns n_actual (=848.6) inside the C5 torus plasma volume.
    Returns 0.0 outside.

    Includes: torus tube, 6 bicone concentrators, connecting channels.
    """
    rx = x - cx
    ry = y - cy
    rz = z - cz
    R_xy = math.sqrt(rx*rx + ry*ry)

    # --- TORUS TUBE ---
    dr_torus = R_xy - R_major
    dist_to_ring = math.sqrt(dr_torus*dr_torus + rz*rz)
    if dist_to_ring < R_minor:
        return n_actual

    # --- BICONE CONCENTRATORS ---
    if R_xy < inner_wall_R and abs(rz) < R_minor * 2.0:
        for (dx_b, dy_b) in bicone_dirs:
            proj = inner_wall_R - (rx * dx_b + ry * dy_b)
            if proj > 0 and proj < bicone_reach:
                perp_xy = abs(rx * dy_b - ry * dx_b)
                allowed_r = proj * tan_bicone
                if perp_xy < allowed_r and abs(rz) < allowed_r:
                    return n_actual

    # --- CONNECTING CHANNELS (along inner torus wall) ---
    if abs(R_xy - inner_wall_R) < R_channel and abs(rz) < R_channel:
        return n_actual

    return 0.0


def uv_photoelectron_density_3d(x, y, z):
    """
    UV photoelectrons from tungsten bicone tips.
    Generated at tip surfaces, flow inward toward convergence.
    Purpose: neutralize positive space charge at convergence zone.
    """
    rx = x - cx
    ry = y - cy
    rz = z - cz

    tip_R = inner_wall_R - bicone_reach

    for (dx_b, dy_b) in bicone_dirs:
        tip_x = tip_R * dx_b
        tip_y = tip_R * dy_b
        dist = math.sqrt((rx - tip_x)**2 + (ry - tip_y)**2 + rz*rz)
        if dist < 0.5:  # ~5 mm around each tip
            return n_actual * 0.1   # 10% of plasma density
    return 0.0


# ==============================================================================
# FIELD PROFILES
# ==============================================================================

def B_toroidal_x(x, y, z):
    """
    Toroidal B-field: tangent to torus ring inside tube.
    Bx = -B₀ × sin(θ) = -B₀ × ry / R_xy
    B₀ = 0.209 T (ECR-matched to tube TE11 at 5.86 GHz)
    """
    rx = x - cx
    ry = y - cy
    rz = z - cz
    R_xy = math.sqrt(rx*rx + ry*ry)
    if R_xy < 0.1:
        return 0.0
    dr_torus = R_xy - R_major
    dist_to_ring = math.sqrt(dr_torus*dr_torus + rz*rz)
    if dist_to_ring < R_minor:
        return -B_normalized * ry / R_xy
    return 0.0


def B_toroidal_y(x, y, z):
    """By = B₀ × cos(θ) = B₀ × rx / R_xy inside tube."""
    rx = x - cx
    ry = y - cy
    rz = z - cz
    R_xy = math.sqrt(rx*rx + ry*ry)
    if R_xy < 0.1:
        return 0.0
    dr_torus = R_xy - R_major
    dist_to_ring = math.sqrt(dr_torus*dr_torus + rz*rz)
    if dist_to_ring < R_minor:
        return B_normalized * rx / R_xy
    return 0.0


# ==============================================================================
# f|t PULSED EM DRIVE — ANTENNA
# ==============================================================================

def antenna_time_profile(t):
    """
    f|t pulsed EM drive at ECR frequency.

    f:  EM pulse oscillating at ω_drive (TE11 = ECR = 5.86 GHz)
        Duration: pulse_width_norm (~434 normalized = ~14.5 ns)
        This is when ions are at convergence — maximum concentration.

    |t: Decoherence interval — antenna OFF.
        Duration: t_bounce_norm - pulse_width_norm (~5014 normalized = ~167 ns)
        Geometry does its work: ions transit through torus, refocus.

    The oscillation frequency is encoded in sin(ω_drive × t).
    The f|t envelope gates it ON/OFF.
    """
    phase = t % t_bounce_norm
    if phase < pulse_width_norm:
        return math.sin(omega_drive_norm * t)
    return 0.0


def antenna_space_profile(x, y, z):
    """
    Antenna source at the inner torus wall near hot tip 0 (angle 0°).
    Injects current into the tube to excite TE11 mode.
    """
    rx = x - cx
    ry = y - cy
    rz = z - cz
    target_x = inner_wall_R
    dist = math.sqrt((rx - target_x)**2 + ry*ry + rz*rz)
    if dist < 0.5:
        return 1.0
    return 0.0


# ==============================================================================
# SMILEI MAIN BLOCK
# ==============================================================================

Main(
    geometry = "3Dcartesian",
    interpolation_order = 2,
    cell_length = [dx, dy, dz],
    grid_length = [Lx, Ly, Lz],
    number_of_patches = [n_patches_x, n_patches_y, n_patches_z],
    timestep = dt,
    simulation_time = T_SIM,
    EM_boundary_conditions = [
        ["silver-muller", "silver-muller"],
        ["silver-muller", "silver-muller"],
        ["silver-muller", "silver-muller"],
    ],
    random_seed = 42,
    reference_angular_frequency_SI = omega_ref,
    print_every = max(1, n_steps // 200),
)

# ==============================================================================
# DIAMOND WALLS — KNOWN LIMITATION
# ==============================================================================
# Smilei does NOT support spatially-varying permittivity.
# Diamond wall (ε_r = 5.7, HPC-036: 0.942 coherence, single-mode filter)
# is NOT directly modeled.
#
# Mitigation:
#   - Single-mode EM drive injects only the resonant frequency
#   - Closed torus geometry provides EM recirculation
#   - Reflective particle boundaries confine species
#   - Silver-Muller absorbs escaping EM at domain boundary
#
# For full diamond wall modeling, use EPOCH or custom dielectric PIC.

# ==============================================================================
# SPECIES
# ==============================================================================

# --- DEUTERIUM IONS (reactant) ---
Species(
    name = "deuterium",
    position_initialization = "random",
    momentum_initialization = "maxwell-juettner",
    particles_per_cell = 8,
    atomic_number = 1,
    mass = 3670.5,             # deuterium in m_e units
    charge = 1.0,
    number_density = torus_density_3d,
    mean_velocity = [0.0, 0.0, 0.0],
    temperature = [0.003],     # ~0.025 eV (room temperature)
    boundary_conditions = [
        ["reflective", "reflective"],
        ["reflective", "reflective"],
        ["reflective", "reflective"],
    ],
    pusher = "boris",
)

# --- BULK ELECTRONS ---
Species(
    name = "electron",
    position_initialization = "random",
    momentum_initialization = "maxwell-juettner",
    particles_per_cell = 8,
    mass = 1.0,
    charge = -1.0,
    number_density = torus_density_3d,
    mean_velocity = [0.0, 0.0, 0.0],
    temperature = [0.25],      # ~2 eV (pre-ionized)
    boundary_conditions = [
        ["reflective", "reflective"],
        ["reflective", "reflective"],
        ["reflective", "reflective"],
    ],
    pusher = "boris",
)

# --- UV PHOTOELECTRONS (from tungsten bicone tips) ---
Species(
    name = "uv_electrons",
    position_initialization = "random",
    momentum_initialization = "maxwell-juettner",
    particles_per_cell = 4,
    mass = 1.0,
    charge = -1.0,
    number_density = uv_photoelectron_density_3d,
    mean_velocity = [0.0, 0.0, 0.0],
    temperature = [0.012],     # ~0.1 eV (cool photoelectrons)
    boundary_conditions = [
        ["reflective", "reflective"],
        ["reflective", "reflective"],
        ["reflective", "reflective"],
    ],
    pusher = "boris",
)

# --- HE-3 (fusion product — starts empty) ---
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
        ["reflective", "reflective"],
    ],
    pusher = "boris",
)

# --- NEUTRON (fusion product — starts empty) ---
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
        ["reflective", "reflective"],
    ],
    pusher = "boris",
)

# ==============================================================================
# EXTERNAL FIELDS
# ==============================================================================

ExternalField(field = "Bx", profile = B_toroidal_x)
ExternalField(field = "By", profile = B_toroidal_y)

# ==============================================================================
# EM PULSED DRIVE (Antenna)
# ==============================================================================

Antenna(
    field = "Jz",
    space_profile = antenna_space_profile,
    time_profile = antenna_time_profile,
)

# ==============================================================================
# COULOMB COLLISIONS + D-D FUSION
# ==============================================================================

# D-D with nuclear reaction: D(d,n)He³
# Smilei natively tracks cross-section, creates He3 + neutron products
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

# Scalars — every 0.5% (energy, particle counts, fusion products)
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

# 3D field snapshots — every 5%
DiagFields(
    every = max(1, n_steps // 20),
    fields = ["Rho_deuterium", "Rho_electron", "Ex", "Ey", "Bx", "By"],
)

# Radial probe through center — every 2%
DiagProbe(
    every = max(1, n_steps // 50),
    origin = [0.0, cy, cz],
    corners = [[Lx, cy, cz]],
    number = [Nx],
    fields = ["Rho_deuterium", "Rho_electron", "Ex", "By"],
)

# Midplane density slice — every 5%
DiagProbe(
    every = max(1, n_steps // 20),
    origin = [0.0, 0.0, cz],
    corners = [[Lx, 0.0, cz], [0.0, Ly, cz]],
    number = [Nx, Ny],
    fields = ["Rho_deuterium", "Rho_electron"],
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

# He-3 production (fusion monitor) — every 2%
DiagParticleBinning(
    deposited_quantity = "weight",
    every = max(1, n_steps // 50),
    species = ["helium3"],
    axes = [
        ["x", 0, Lx, Nx],
    ],
)

# Track 100 deuterium ions
DiagTrackParticles(
    species = "deuterium",
    every = max(1, n_steps // 500),
    attributes = ["x", "y", "z", "px", "py", "pz"],
    filter = lambda particles: particles.id < 100,
)

# ==============================================================================
# CHECKPOINTING (crash recovery for multi-week runs)
# ==============================================================================

Checkpoints(
    dump_step = max(1, n_steps // 20),   # every 5%
    dump_minutes = 0,
    exit_after_dump = False,
    keep_n_dumps = 3,                     # keep last 3 for safety
)

# ==============================================================================
# SUMMARY
# ==============================================================================

fill_frac = 0.15
est_particles = int(Nx * Ny * Nz * fill_frac * 8 * 3)
est_mem_gb = (Nx*Ny*Nz * 96 * 2 + est_particles * 56 * 2) / 1e9

print(f"\n=== SUMMARY ===")
print(f"Grid:        {Nx}x{Ny}x{Nz} = {Nx*Ny*Nz:,} cells")
print(f"Tube:        {tube_cells} cells across diameter")
print(f"Resolution:  {dx*target_skin*1000:.2f} mm per cell")
print(f"Particles:   ~{est_particles:,} (estimated)")
print(f"Memory:      ~{est_mem_gb:.1f} GB (estimated)")
print(f"Steps:       {n_steps:,}")
print(f"Phys time:   {phys_time_ns:.0f} ns = {n_bounces:.1f} ion bounces")
print(f"B-field:     {B_normalized:.3f} norm ({B_target:.4f} T, ECR @ {f_TE11/1e9:.2f} GHz)")
print(f"EM drive:    {f_TE11/1e9:.2f} GHz, f|t pulsed ({pulse_width_norm:.0f} ON / {t_bounce_norm:.0f} period)")
print(f"Species:     D+ (room T), e- (2 eV), UV e- (0.1 eV at tips)")
print(f"Fusion:      D(d,n)He³ tracked natively")
print(f"Walls:       Diamond NOT modeled (Smilei limitation — see notes)")
print(f"Collisions:  D-D(+fusion), D-e, e-e, D-UV, e-UV")
print(f"Checkpoints: every 5% ({n_steps//20} steps), keep last 3")
print(f"")
print(f"Run with: mpirun -np {MPI_PROCS} /root/Smilei/smilei smilei_3d_poc.py")
print(f"")
print(f"To change resolution: edit GRID_N and GRID_NZ at top of file")
print(f"To change duration:   edit T_SIM at top of file")
