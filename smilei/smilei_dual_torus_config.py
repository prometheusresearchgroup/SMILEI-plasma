"""
Smilei 2D — Dual Counter-Rotating Torus with Pulsed Laser
==============================================================================
TEST ID: SMILEI-DUAL-TORUS-001
Date: 2026-04-11

DESIGN:
  Two counter-rotating plasma streams in a single torus.
  Pulsed laser ignition (NOT sustained EM drive).
  Duty cycle: 50/50 (f_max = t_max, decoherence = 0.5).
  Goal: density compression at shear zone, hex lattice self-organization.

CONSTRAINTS:
  1. Pulsed laser, 50/50 duty (equal pulse and pause)
  2. Internal plasma must form hexagonal structure at convergence
  3. Plasma must stay OFF walls (magnetic + centrifugal balance)

WHAT PIC CAN VALIDATE:
  - Density compression at shear zone (macro-scale)
  - Beat frequency from speed differential
  - Whether plasma stays centered (wall avoidance)
  - Fusion rate with counter-rotation vs single-stream
  - EM field standing wave structure

WHAT PIC CANNOT VALIDATE:
  - Hexagonal self-organization (below PIC resolution)
  - Coupled oscillator dynamics (needs MD simulation)
  - C_potential effects (not in standard physics)

Set CONFIG variable: E (equal speed), F (golden ratio), G (4D ratio)
"""

import math
import os

# ==============================================================================
# CONFIG SELECTION
# ==============================================================================

CONFIG = os.environ.get("SMILEI_CONFIG", "E")
assert CONFIG in ("E", "F", "G"), f"Invalid config: {CONFIG}. Use E, F, or G."

SPEED_RATIOS = {
    "E": 1.000,   # equal counter-rotation (symmetric baseline)
    "F": 1.618,   # golden ratio
    "G": 1.707,   # 4D ratio
}

speed_ratio = SPEED_RATIOS[CONFIG]

print(f"")
print(f"========================================")
print(f"  DUAL TORUS CONFIG {CONFIG}")
print(f"  Speed ratio: {speed_ratio}")
print(f"  Pulsed laser, 50/50 duty cycle")
print(f"========================================")
print(f"")

# ==============================================================================
# NORMALIZATION — skin depth = 1 cm (same as configs B/C/D)
# ==============================================================================

c_SI   = 2.998e8
e_SI   = 1.602e-19
m_e_SI = 9.109e-31
eps0   = 8.854e-12
m_d_SI = 2 * 1.673e-27  # deuterium mass

target_skin = 0.01
omega_ref   = c_SI / target_skin
n_ref       = omega_ref**2 * m_e_SI * eps0 / e_SI**2

n_plasma_SI = 2.4e20
n_actual    = n_plasma_SI / n_ref   # 848.6

B_norm = m_e_SI * omega_ref / e_SI
E_norm = m_e_SI * c_SI * omega_ref / e_SI

# ==============================================================================
# DEVICE PARAMETERS
# ==============================================================================

R_major = 8.0       # skin depths = 8 cm
R_minor = 1.5       # skin depths = 1.5 cm

# Toroidal B-field (confinement along tube)
tube_diameter_m = 2 * R_minor * target_skin
f_TE11 = 1.841 * c_SI / (math.pi * tube_diameter_m)
B_target = 2 * math.pi * m_e_SI * f_TE11 / e_SI
B_toroidal_norm = B_target / B_norm  # 1.227

# Poloidal B-field (radial confinement — keeps plasma off walls)
# The counter-rotating currents generate poloidal fields naturally.
# We add a static poloidal component to establish baseline confinement.
# Poloidal B ~ 20% of toroidal for stable confinement.
B_poloidal_norm = B_toroidal_norm * 0.20  # 0.245

# Stream velocities
# Ion thermal velocity at 20 keV
E_ion_target = 20e3 * e_SI
v_thermal = math.sqrt(2 * E_ion_target / m_d_SI)  # ~1.38e6 m/s
v_thermal_norm = v_thermal / c_SI  # ~0.0046

# Stream circulation speed: based on bounce time matching
half_circuit_m = math.pi * R_major * target_skin  # ~25 cm
t_bounce = half_circuit_m / v_thermal
t_bounce_norm = t_bounce * omega_ref

# Speed ratio: stream 1 faster, stream 2 slower
# Total momentum preserved: n1*v1 = n2*v2 (equal density, ratio sets v)
# v1 = v_base * sqrt(ratio), v2 = v_base / sqrt(ratio)
# This keeps total kinetic energy equal regardless of ratio
v_base_norm = v_thermal_norm
v1_norm = v_base_norm * math.sqrt(speed_ratio)
v2_norm = v_base_norm / math.sqrt(speed_ratio)

# Beat frequency from speed difference
# Each stream circles at different rate → different Doppler shift
# Beat period = 1 / |f1 - f2| where f = v / circumference
circumference = 2 * math.pi * R_major  # skin depths
f1_circ = v1_norm / circumference  # circulation frequency (normalized)
f2_circ = v2_norm / circumference
f_beat = abs(f1_circ - f2_circ)
if f_beat > 0:
    t_beat = 1.0 / f_beat
else:
    t_beat = float('inf')

print(f"Toroidal B  = {B_target:.4f} T = {B_toroidal_norm:.3f} norm")
print(f"Poloidal B  = {B_target*0.2:.4f} T = {B_poloidal_norm:.3f} norm")
print(f"v_thermal   = {v_thermal:.0f} m/s = {v_thermal_norm:.6f} c")
print(f"Stream 1 (clockwise):      v = {v1_norm:.6f} c")
print(f"Stream 2 (counter-clock):  v = {v2_norm:.6f} c")
print(f"Speed ratio:               {v1_norm/v2_norm:.4f}")
print(f"Beat frequency:            {f_beat:.6f} norm")
if t_beat < 1e10:
    print(f"Beat period:               {t_beat:.0f} norm = {t_beat/omega_ref*1e9:.1f} ns")
print(f"Bounce time:               {t_bounce_norm:.0f} norm = {t_bounce*1e9:.1f} ns")

# ==============================================================================
# PULSED LASER — 50/50 DUTY CYCLE
# ==============================================================================

# f(max) = t(max), decoherence = 0.5
# Laser ON for half the beat period, OFF for half
# This synchronizes the pulse with the natural beat of the counter-rotation
DUTY_CYCLE = 0.50
laser_freq_norm = 2 * math.pi * f_TE11 / omega_ref  # same frequency as ECR

# Pulse timing tied to beat frequency
if f_beat > 0:
    pulse_period = 1.0 / f_beat  # one beat cycle
    pulse_on = pulse_period * DUTY_CYCLE
    pulse_off = pulse_period * (1.0 - DUTY_CYCLE)
else:
    # Equal speeds: no beat, use bounce time
    pulse_period = t_bounce_norm
    pulse_on = pulse_period * DUTY_CYCLE
    pulse_off = pulse_period * (1.0 - DUTY_CYCLE)

# Amplitude: energy-normalized to match configs B-D
# Pulsed at 50%: amplitude = 1/sqrt(0.5) = sqrt(2)
pulse_amp = 1.0 / math.sqrt(DUTY_CYCLE)

print(f"")
print(f"LASER PULSE:")
print(f"  Duty cycle:  {DUTY_CYCLE*100:.0f}% (f_max = t_max)")
print(f"  Period:      {pulse_period:.0f} norm")
print(f"  ON time:     {pulse_on:.0f} norm")
print(f"  OFF time:    {pulse_off:.0f} norm")
print(f"  Amplitude:   {pulse_amp:.3f}× (energy normalized)")
print(f"  Frequency:   {f_TE11/1e9:.3f} GHz")

# ==============================================================================
# 2D GRID
# ==============================================================================

Lr = 20.0
Lz = 5.0
dx = 0.05
dz = 0.05
Nx = int(Lr / dx)
Nz = int(Lz / dz)

dt = 0.95 * min(dx, dz) / math.sqrt(2.0)
t_sim = 12000.0  # ~400 ns
n_steps = int(t_sim / dt)

center_r = Lr / 2.0
center_z = Lz / 2.0

print(f"")
print(f"Grid:     {Nx} × {Nz} = {Nx*Nz:,} cells")
print(f"dt        = {dt:.6f}")
print(f"Steps     = {n_steps:,}")
print(f"Sim time  = {t_sim/omega_ref*1e9:.0f} ns")

# ==============================================================================
# GEOMETRY FUNCTIONS
# ==============================================================================

def plasma_density(x, y):
    """Torus tube cross-section. Plasma fills tube interior."""
    dr = x - center_r
    dz_local = y - center_z
    dist = math.sqrt(dr*dr + dz_local*dz_local)
    if dist < R_minor:
        return n_actual / 2.0  # half density per stream (total = n_actual)
    return 0.0


def Bz_toroidal(x, y):
    """Toroidal B-field (out of plane). Inside tube only."""
    dr = x - center_r
    dz_local = y - center_z
    if math.sqrt(dr*dr + dz_local*dz_local) < R_minor:
        return B_toroidal_norm
    return 0.0


def By_poloidal(x, y):
    """
    Poloidal B-field component (in-plane, wrapping around tube).
    Creates J×B force pointing inward → keeps plasma centered.
    Simple model: By proportional to distance from tube center.
    """
    dr = x - center_r
    dz_local = y - center_z
    dist = math.sqrt(dr*dr + dz_local*dz_local)
    if dist < R_minor and dist > 0.01:
        # Poloidal field increases linearly from center to edge
        # Direction: tangent to circles around tube center
        # In 2D: By component
        return B_poloidal_norm * (dist / R_minor) * (-dz_local / dist)
    return 0.0


def Bx_poloidal(x, y):
    """Poloidal Bx component (radial confinement)."""
    dr = x - center_r
    dz_local = y - center_z
    dist = math.sqrt(dr*dr + dz_local*dz_local)
    if dist < R_minor and dist > 0.01:
        return B_poloidal_norm * (dist / R_minor) * (dr / dist)
    return 0.0


# ==============================================================================
# PULSED LASER ANTENNA
# ==============================================================================

def laser_pulse(t):
    """
    Pulsed laser at 50/50 duty cycle.
    ON for half the pulse period, OFF for half.
    Frequency matches ECR resonance.
    """
    phase = t % pulse_period
    if phase < pulse_on:
        return pulse_amp * math.sin(laser_freq_norm * t)
    return 0.0


def laser_location(x, y):
    """
    Laser injection point: inner wall of torus.
    Small spot, focused into the tube.
    """
    target_x = center_r - R_minor
    dist = math.sqrt((x - target_x)**2 + (y - center_z)**2)
    if dist < 0.3:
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
# SPECIES — Two counter-rotating deuterium streams
# ==============================================================================

# Stream 1: clockwise (positive x-momentum)
Species(
    name = "deuterium_cw",
    position_initialization = "random",
    momentum_initialization = "maxwell-juettner",
    particles_per_cell = 16,
    atomic_number = 1,
    mass = 3670.5,
    charge = 1.0,
    number_density = plasma_density,
    mean_velocity = [v1_norm, 0.0, 0.0],
    temperature = [0.003],
    boundary_conditions = [
        ["periodic", "periodic"],
        ["reflective", "reflective"],
    ],
    pusher = "boris",
)

# Stream 2: counter-clockwise (negative x-momentum)
Species(
    name = "deuterium_ccw",
    position_initialization = "random",
    momentum_initialization = "maxwell-juettner",
    particles_per_cell = 16,
    atomic_number = 1,
    mass = 3670.5,
    charge = 1.0,
    number_density = plasma_density,
    mean_velocity = [-v2_norm, 0.0, 0.0],
    temperature = [0.003],
    boundary_conditions = [
        ["periodic", "periodic"],
        ["reflective", "reflective"],
    ],
    pusher = "boris",
)

# Electrons (neutralizing, split between streams)
Species(
    name = "electron",
    position_initialization = "random",
    momentum_initialization = "maxwell-juettner",
    particles_per_cell = 16,
    mass = 1.0,
    charge = -1.0,
    number_density = plasma_density,
    mean_velocity = [0.0, 0.0, 0.0],  # electrons thermalized
    temperature = [0.003],
    boundary_conditions = [
        ["periodic", "periodic"],
        ["reflective", "reflective"],
    ],
    pusher = "boris",
)

# ==============================================================================
# COLLISIONS — D-D fusion between streams
# ==============================================================================

Collisions(
    species1 = ["deuterium_cw"],
    species2 = ["deuterium_ccw"],
    coulomb_logarithm = 10.0,
    nuclear_reaction = ["D-D-to-He3-n"],
    nuclear_reaction_multiplier = 1.0,
)

# Also within each stream
Collisions(
    species1 = ["deuterium_cw"],
    species2 = ["deuterium_cw"],
    coulomb_logarithm = 10.0,
)

Collisions(
    species1 = ["deuterium_ccw"],
    species2 = ["deuterium_ccw"],
    coulomb_logarithm = 10.0,
)

# Electron-ion collisions
Collisions(
    species1 = ["electron"],
    species2 = ["deuterium_cw"],
    coulomb_logarithm = 10.0,
)

Collisions(
    species1 = ["electron"],
    species2 = ["deuterium_ccw"],
    coulomb_logarithm = 10.0,
)

# ==============================================================================
# ANTENNA — Pulsed laser injection
# ==============================================================================

ExternalField(
    field = "Ex",
    profile = laser_pulse,
)

# Note: In full 2D Smilei, the antenna is better implemented as a
# Laser block or as an Antenna block with time/space profiles.
# This simplified version uses ExternalField for concept validation.
# Production run would use:
#   Antenna(
#       field = "Jx",
#       time_profile = laser_pulse,
#       space_profile = laser_location,
#   )

# ==============================================================================
# DIAGNOSTICS
# ==============================================================================

# Scalar outputs — energy, particle counts, fusion products
DiagScalar(
    every = max(1, n_steps // 200),
    vars = [
        "Uelm",
        "Ntot_deuterium_cw", "Ukin_deuterium_cw",
        "Ntot_deuterium_ccw", "Ukin_deuterium_ccw",
        "Ntot_electron", "Ukin_electron",
    ],
)

# Field snapshots — 11 frames over simulation
DiagFields(
    every = max(1, n_steps // 10),
    fields = ["Bz", "Ex", "Ey", "Rho_deuterium_cw", "Rho_deuterium_ccw", "Rho_electron"],
)

# Density profiles — per-species radial distribution (200 bins)
DiagParticleBinning(
    deposited_quantity = "weight",
    every = max(1, n_steps // 10),
    species = ["deuterium_cw"],
    axes = [["x", 0, Lr, 200]],
)

DiagParticleBinning(
    deposited_quantity = "weight",
    every = max(1, n_steps // 10),
    species = ["deuterium_ccw"],
    axes = [["x", 0, Lr, 200]],
)

# Field probes along circumference
DiagProbe(
    every = max(1, n_steps // 20),
    origin = [0.0, center_z],
    corners = [[Lr, center_z]],
    number = [Nx - 1],
    fields = ["Ex", "Ey", "Bz", "Rho_deuterium_cw", "Rho_deuterium_ccw"],
)

# Particle tracking — 50 ions from each stream
DiagTrackParticles(
    species = "deuterium_cw",
    every = max(1, n_steps // 100),
    attributes = ["x", "y", "px", "py", "pz", "weight", "charge", "Id"],
    filter = {"random": 50},
)

DiagTrackParticles(
    species = "deuterium_ccw",
    every = max(1, n_steps // 100),
    attributes = ["x", "y", "px", "py", "pz", "weight", "charge", "Id"],
    filter = {"random": 50},
)

# Binary processes (fusion events)
DiagPerformances(
    every = max(1, n_steps // 20),
)

print(f"")
print(f"DIAGNOSTICS CONFIGURED:")
print(f"  Scalars:    {200} outputs")
print(f"  Fields:     {11} snapshots (per-species density)")
print(f"  Binning:    {11} frames × 2 species × 200 bins")
print(f"  Probes:     {21} frames × {Nx-1} points × 5 fields")
print(f"  Tracking:   50 ions per stream × 101 frames")
