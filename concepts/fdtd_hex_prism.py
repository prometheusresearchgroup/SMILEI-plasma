#!/usr/bin/env python3
"""
FDTD — Hexagonal Prism Cavity with Multi-Point Pulsed Injection
Tests internal frequency topology for plasma device design.

Configurations:
  1. Single face injection (baseline)
  2. Two opposing faces
  3. All six faces synchronized (in-phase)
  4. All six faces at 50/50 pulsed
  5. Center injection only (control — matches existing FDTD data)
  6. All six faces, slightly offset frequencies (beat pattern)
"""

import numpy as np
import math
import time
import json
import os

N_GRID = 128
TARGET_PHYS_TIME = 15.0  # longer run for standing wave establishment
INJECT_UNTIL = 12.0
ACCUMULATE_FROM = 8.0

OUTPUT_DIR = '/root/rhetroiluso/project_prometheus/plasma_phasing/fdtd_hex_results'
os.makedirs(OUTPUT_DIR, exist_ok=True)


def make_hex_prism_mask(N, aspect_ratio=2.0):
    """
    Create a hexagonal prism cavity mask.
    Hex cross-section in XY, extended along Z.
    aspect_ratio = length/diameter
    """
    mask = np.zeros((N, N, N), dtype=np.float32)
    c = N // 2
    hex_radius = N * 0.35  # hex fills 70% of grid width

    # Hex prism: extends along Z axis
    z_half = hex_radius * aspect_ratio / 2
    z_min = c - z_half
    z_max = c + z_half

    for i in range(N):
        for j in range(N):
            # Check if (i,j) is inside hexagon centered at (c,c)
            dx = (i - c) / hex_radius
            dy = (j - c) / hex_radius

            # Hexagon test: |x| <= 1, |y| <= sqrt(3)/2, |x| + |y|/sqrt(3) <= 1
            # Using flat-top hex orientation
            ax = abs(dx)
            ay = abs(dy)
            s3 = math.sqrt(3) / 2

            if ax <= 1.0 and ay <= s3 and (ax + ay / math.sqrt(3)) <= 1.0:
                for k in range(N):
                    if z_min <= k <= z_max:
                        mask[i, j, k] = 1.0

    return mask


def get_hex_face_centers(N, hex_radius=None):
    """
    Return the center positions of the 6 hex faces (midpoints of edges
    in the XY cross-section) and the 2 end caps (Z axis).
    """
    c = N // 2
    if hex_radius is None:
        hex_radius = N * 0.35

    # 6 face centers at 60° intervals, at the hex edge midpoints
    faces = []
    for angle_deg in range(0, 360, 60):
        angle = math.radians(angle_deg)
        # Face center is at 86.6% of hex radius (midpoint of flat edge)
        r = hex_radius * 0.866
        fi = int(c + r * math.cos(angle))
        fj = int(c + r * math.sin(angle))
        fk = c  # middle of Z extent
        faces.append((fi, fj, fk, f'face_{angle_deg}'))

    return faces


def run_hex_fdtd(config_name, inject_points, inject_mode='sync', freq_base=5.0,
                 freq_offsets=None, duty_cycle=1.0, mask=None, N=N_GRID):
    """
    Run FDTD on hexagonal prism with specified injection points.

    inject_points: list of (i, j, k, label) tuples
    inject_mode: 'sync' (all in phase), 'offset' (slightly different freqs)
    freq_base: base injection frequency
    freq_offsets: per-point frequency offsets (for beat pattern)
    duty_cycle: 1.0 = continuous, 0.5 = 50/50 pulsed
    """
    c = N // 2
    dx = 2.0 / N
    dt = 0.4 * dx / math.sqrt(3)
    n_steps = int(TARGET_PHYS_TIME / dt)
    inject_steps = int(INJECT_UNTIL / dt)
    acc_start = int(ACCUMULATE_FROM / dt)

    if mask is None:
        mask = make_hex_prism_mask(N)

    u = np.zeros((N, N, N), dtype=np.float32)
    up = np.zeros_like(u)
    energy = np.zeros_like(u)
    acc_count = 0

    # Damping layer
    damp = np.ones((N, N, N), dtype=np.float32)
    margin = max(3, N // 8)
    for i in range(margin):
        f = (i + 1) / margin
        damp[i, :, :] *= f; damp[N - 1 - i, :, :] *= f
        damp[:, i, :] *= f; damp[:, N - 1 - i, :] *= f
        damp[:, :, i] *= f; damp[:, :, N - 1 - i] *= f

    c2 = (dt / dx) ** 2

    if freq_offsets is None:
        freq_offsets = [0.0] * len(inject_points)

    t0 = time.time()

    for ts in range(n_steps):
        tv = ts * dt

        # Injection
        if ts < inject_steps:
            # 50/50 pulsing: check if we're in ON phase
            if duty_cycle < 1.0:
                period = 1.0 / freq_base
                phase_in_period = (tv % period) / period
                inject_on = phase_in_period < duty_cycle
            else:
                inject_on = True

            if inject_on:
                for pi, (fi, fj, fk, label) in enumerate(inject_points):
                    freq = freq_base + freq_offsets[pi]
                    val = 0.05 * math.sin(2 * math.pi * freq * tv)

                    for di in range(-2, 3):
                        for dj in range(-2, 3):
                            for dk in range(-2, 3):
                                ii = fi + di
                                jj = fj + dj
                                kk = fk + dk
                                if 0 <= ii < N and 0 <= jj < N and 0 <= kk < N:
                                    u[ii, jj, kk] += val * math.exp(-(di*di + dj*dj + dk*dk) / 2)

        # Wave equation update
        un = (2 * u[1:-1, 1:-1, 1:-1] - up[1:-1, 1:-1, 1:-1] +
              c2 * (u[2:, 1:-1, 1:-1] + u[:-2, 1:-1, 1:-1] +
                    u[1:-1, 2:, 1:-1] + u[1:-1, :-2, 1:-1] +
                    u[1:-1, 1:-1, 2:] + u[1:-1, 1:-1, :-2] -
                    6 * u[1:-1, 1:-1, 1:-1]))
        un *= mask[1:-1, 1:-1, 1:-1] * damp[1:-1, 1:-1, 1:-1]
        up = u.copy()
        u[1:-1, 1:-1, 1:-1] = un

        if ts >= acc_start:
            energy += u ** 2
            acc_count += 1

    if acc_count > 0:
        energy /= acc_count

    elapsed = time.time() - t0

    # Analysis
    em = energy[mask > 0.5]
    conc = float(np.max(em) / np.mean(em)) if len(em) > 0 and np.mean(em) > 0 else 0

    # MIP projections
    xy_mip = np.max(energy, axis=2)  # top-down (hex cross-section)
    xz_mip = np.max(energy, axis=1)  # side view
    yz_mip = np.max(energy, axis=0)  # front view

    # Center slices
    xy_center = energy[:, :, c]
    xz_center = energy[:, c, :]

    # Hex-specific: angular analysis in XY plane
    n_sectors = 12
    sector_e = np.zeros(n_sectors)
    yi, xi = np.mgrid[0:N, 0:N]
    rr = np.sqrt((xi - c)**2 + (yi - c)**2)
    angles = np.arctan2(yi - c, xi - c)
    r_inner, r_outer = N // 8, N // 3
    ring_mask = (rr >= r_inner) & (rr <= r_outer) & (xy_center > 0)

    for si in range(n_sectors):
        a_lo = -np.pi + si * 2 * np.pi / n_sectors
        a_hi = a_lo + 2 * np.pi / n_sectors
        sec = ring_mask & (angles >= a_lo) & (angles < a_hi)
        if sec.sum() > 0:
            sector_e[si] = float(np.mean(xy_center[sec]))

    if sector_e.max() > 0:
        sector_norm = (sector_e / sector_e.max()).tolist()
    else:
        sector_norm = sector_e.tolist()

    sector_contrast = float(sector_e.max() / (sector_e[sector_e > 0].min() + 1e-15)) if np.any(sector_e > 0) else 1.0

    result = {
        'config': config_name,
        'n_inject_points': len(inject_points),
        'inject_mode': inject_mode,
        'duty_cycle': duty_cycle,
        'freq_base': freq_base,
        'grid': N,
        'concentration': round(conc, 1),
        'sector_contrast': round(sector_contrast, 3),
        'sector_pattern': sector_norm,
        'elapsed_sec': round(elapsed, 1),
        'cavity_cells': int(np.sum(mask)),
    }

    # Save cross-sections
    np.savez_compressed(
        os.path.join(OUTPUT_DIR, f'{config_name}.npz'),
        energy=energy, mask=mask,
        xy_mip=xy_mip, xz_mip=xz_mip, yz_mip=yz_mip,
        xy_center=xy_center, xz_center=xz_center,
    )

    with open(os.path.join(OUTPUT_DIR, f'{config_name}.json'), 'w') as f:
        json.dump(result, f, indent=2)

    return result


# ═══════════════════════════════════════════════════════════════════════
# RUN ALL CONFIGURATIONS
# ═══════════════════════════════════════════════════════════════════════

print("FDTD — HEXAGONAL PRISM CAVITY")
print("Testing internal frequency topology for plasma device design")
print("=" * 70)

N = N_GRID
mask = make_hex_prism_mask(N, aspect_ratio=2.0)
faces = get_hex_face_centers(N)
c = N // 2

print(f"Grid: {N}³, Hex prism cavity: {int(np.sum(mask)):,} cells")
print(f"Face centers: {[(f[0],f[1],f[2]) for f in faces]}")
print(f"Physical time: {TARGET_PHYS_TIME}, accumulate from {ACCUMULATE_FROM}")
print()

configs = [
    # (name, inject_points, mode, freq_base, freq_offsets, duty_cycle)
    ('1_center_only', [(c, c, c, 'center')], 'sync', 5.0, None, 1.0),
    ('2_single_face', [faces[0]], 'sync', 5.0, None, 1.0),
    ('3_two_opposing', [faces[0], faces[3]], 'sync', 5.0, None, 1.0),
    ('4_all_six_continuous', faces, 'sync', 5.0, None, 1.0),
    ('5_all_six_pulsed_50', faces, 'sync', 5.0, None, 0.5),
    ('6_center_pulsed_50', [(c, c, c, 'center')], 'sync', 5.0, None, 0.5),
    ('7_two_opposing_pulsed', [faces[0], faces[3]], 'sync', 5.0, None, 0.5),
    ('8_all_six_beat', faces, 'offset', 5.0, [0, 0.1, 0.2, 0.3, 0.4, 0.5], 1.0),
    ('9_all_six_beat_pulsed', faces, 'offset', 5.0, [0, 0.1, 0.2, 0.3, 0.4, 0.5], 0.5),
    ('10_three_alternate_pulsed', [faces[0], faces[2], faces[4]], 'sync', 5.0, None, 0.5),
]

results = []
for name, points, mode, freq, offsets, duty in configs:
    print(f"  Running {name}...", end=' ', flush=True)
    r = run_hex_fdtd(name, points, mode, freq, offsets, duty, mask=mask, N=N)
    results.append(r)
    print(f"conc={r['concentration']:.1f}  contrast={r['sector_contrast']:.3f}  ({r['elapsed_sec']:.0f}s)")

# Summary
print("\n" + "=" * 70)
print(f"{'Config':35s} {'Inj Pts':>8s} {'Duty':>6s} {'Conc':>8s} {'Contrast':>10s}")
print("-" * 70)
for r in results:
    print(f"{r['config']:35s} {r['n_inject_points']:8d} {r['duty_cycle']:6.0%} "
          f"{r['concentration']:8.1f} {r['sector_contrast']:10.3f}")

# Save summary
with open(os.path.join(OUTPUT_DIR, 'summary.json'), 'w') as f:
    json.dump(results, f, indent=2)

print(f"\nResults saved to {OUTPUT_DIR}/")
