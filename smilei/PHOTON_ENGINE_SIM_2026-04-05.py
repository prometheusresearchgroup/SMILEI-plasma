#!/usr/bin/env python3
"""
PHOTON ENGINE SIMULATOR
Split → Compress → Store → Compress → Extract

4 configurations compared:
  A: Single piezo chamber (baseline)
  B: Toroid + one compression chamber
  C: Toroid + two compression chambers (gentle + aggressive)
  D: Full engine (split + two compressions + toroid)
"""

import math
import numpy as np
import json
import time as time_mod
import argparse
from pathlib import Path
from scipy.ndimage import binary_dilation

C_LIGHT = 3.0e8
MU_0 = 4 * np.pi * 1e-7
EPS_0 = 8.854e-12


class EMFDTD3D:
    def __init__(self, N, dx, dt=None):
        self.N = N; self.dx = dx
        self.dt = dt or (0.99 * dx / (C_LIGHT * np.sqrt(3)))
        self.eps_r = np.ones((N,N,N), dtype=np.float32)
        self.sigma = np.zeros((N,N,N), dtype=np.float32)
        self.Ex = np.zeros((N,N,N), dtype=np.float32)
        self.Ey = np.zeros((N,N,N), dtype=np.float32)
        self.Ez = np.zeros((N,N,N), dtype=np.float32)
        self.Hx = np.zeros((N,N,N), dtype=np.float32)
        self.Hy = np.zeros((N,N,N), dtype=np.float32)
        self.Hz = np.zeros((N,N,N), dtype=np.float32)
        self._compute_coefficients()

    def _compute_coefficients(self):
        dt=self.dt; eps=self.eps_r*EPS_0
        self.Ca=(1-self.sigma*dt/(2*eps))/(1+self.sigma*dt/(2*eps))
        self.Cb=(dt/eps)/(1+self.sigma*dt/(2*eps))/self.dx

    def step(self):
        dt,dx=self.dt,self.dx; ch=dt/(MU_0*dx)
        self.Hx[:,:-1,:-1]-=ch*((self.Ez[:,1:,:-1]-self.Ez[:,:-1,:-1])-(self.Ey[:,:-1,1:]-self.Ey[:,:-1,:-1]))
        self.Hy[:-1,:,:-1]-=ch*((self.Ex[:-1,:,1:]-self.Ex[:-1,:,:-1])-(self.Ez[1:,:,:-1]-self.Ez[:-1,:,:-1]))
        self.Hz[:-1,:-1,:]-=ch*((self.Ey[1:,:-1,:]-self.Ey[:-1,:-1,:])-(self.Ex[:-1,1:,:]-self.Ex[:-1,:-1,:]))
        Ca,Cb=self.Ca,self.Cb
        self.Ex[:,1:,1:]=Ca[:,1:,1:]*self.Ex[:,1:,1:]+Cb[:,1:,1:]*((self.Hz[:,1:,1:]-self.Hz[:,:-1,1:])-(self.Hy[:,1:,1:]-self.Hy[:,1:,:-1]))
        self.Ey[1:,:,1:]=Ca[1:,:,1:]*self.Ey[1:,:,1:]+Cb[1:,:,1:]*((self.Hx[1:,:,1:]-self.Hx[1:,:,:-1])-(self.Hz[1:,:,1:]-self.Hz[:-1,:,1:]))
        self.Ez[1:,1:,:]=Ca[1:,1:,:]*self.Ez[1:,1:,:]+Cb[1:,1:,:]*((self.Hy[1:,1:,:]-self.Hy[:-1,1:,:])-( self.Hx[1:,1:,:]-self.Hx[1:,:-1,:]))

    def total_energy(self):
        return float(0.5*EPS_0*np.sum(self.eps_r*(self.Ex**2+self.Ey**2+self.Ez**2))+0.5*MU_0*np.sum(self.Hx**2+self.Hy**2+self.Hz**2))

    def energy_in_mask(self, mask):
        return float(0.5*EPS_0*np.sum(self.eps_r[mask]*(self.Ex[mask]**2+self.Ey[mask]**2+self.Ez[mask]**2))+0.5*MU_0*np.sum(self.Hx[mask]**2+self.Hy[mask]**2+self.Hz[mask]**2))


def sphere_mask(N, cx, cy, cz, r):
    z,y,x = np.ogrid[0:N,0:N,0:N]
    return ((x-cx)**2+(y-cy)**2+(z-cz)**2) <= r**2


def build_photon_engine(N, config):
    """Build the photon engine geometry.

    config: 'A' (single chamber), 'B' (toroid+1 compress),
            'C' (toroid+2 compress), 'D' (split+toroid+2 compress)
    """
    center = N // 2
    masks = {}

    if config == 'A':
        # Single piezo chamber: a small cube at center
        chamber_size = max(3, N // 16)
        chamber = np.zeros((N,N,N), dtype=bool)
        s = chamber_size
        chamber[center-s:center+s, center-s:center+s, center-s:center+s] = True
        wall = binary_dilation(chamber, iterations=2) & ~chamber

        masks["interior"] = chamber
        masks["wall"] = wall
        masks["piezo1"] = chamber  # the whole chamber is piezo
        masks["piezo2"] = np.zeros((N,N,N), dtype=bool)
        masks["toroid"] = np.zeros((N,N,N), dtype=bool)
        masks["source_pos"] = (center, center, center)

    else:
        # C5 toroid
        major_frac = 0.35  # slightly smaller to fit in grid
        minor_frac = 0.10
        R_major = major_frac * N
        R_minor = minor_frac * N

        z,y,x = np.ogrid[0:N,0:N,0:N]
        dx_ = x.astype(float) - center
        dy_ = y.astype(float) - center
        dz_ = z.astype(float) - center
        rho = np.sqrt(dx_**2 + dy_**2)
        d_torus = np.sqrt((rho - R_major)**2 + dz_**2)
        torus_interior = d_torus <= R_minor
        torus_wall = (d_torus <= R_minor + 2) & ~torus_interior

        # Compression chamber 1: small cavity at bicone tip 0 (top)
        inner_r = R_major - R_minor
        tip0_y = int(center - inner_r)
        ch1_size = max(2, N // 20)  # small chamber
        piezo1 = sphere_mask(N, center, tip0_y, center, ch1_size)
        piezo1 &= ~torus_wall  # don't overlap with torus wall

        # Compression chamber 2: smaller cavity at bicone tip 3 (bottom)
        tip3_y = int(center + inner_r)
        ch2_size = max(2, N // 30)  # smaller chamber (aggressive)
        piezo2 = sphere_mask(N, center, tip3_y, center, ch2_size)
        piezo2 &= ~torus_wall

        # Bicone connections (simplified: small channels connecting chambers to torus)
        # Connect piezo1 to torus
        conn1 = np.zeros((N,N,N), dtype=bool)
        for iy in range(tip0_y, int(center - R_major + R_minor + 2)):
            conn1[:, iy, center-1:center+2] = True
            conn1[center-1:center+2, iy, :] = True
        conn1 &= ~torus_wall

        # Connect piezo2 to torus
        conn2 = np.zeros((N,N,N), dtype=bool)
        for iy in range(int(center + R_major - R_minor - 2), tip3_y + 1):
            conn2[:, iy, center-1:center+2] = True
            conn2[center-1:center+2, iy, :] = True
        conn2 &= ~torus_wall

        total_interior = torus_interior | piezo1 | conn1
        if config in ('C', 'D'):
            total_interior |= piezo2 | conn2

        masks["interior"] = total_interior
        masks["wall"] = torus_wall
        masks["toroid"] = torus_interior
        masks["piezo1"] = piezo1 & total_interior
        masks["piezo2"] = piezo2 & total_interior if config in ('C','D') else np.zeros((N,N,N), dtype=bool)

        # Source: inside the torus ring (NOT at the boundary)
        # Find interior point at the right side of the torus ring
        src_x = int(center + R_major)
        src_found = False
        for offset in range(int(R_minor)):
            test_x = int(center + R_major - offset)
            if 0 <= test_x < N and total_interior[center, center, test_x]:
                masks["source_pos"] = (test_x, center, center)
                src_found = True
                break
        if not src_found:
            masks["source_pos"] = (center, center, center)

    return masks


def run_config(N, steps, config_name, config_type):
    """Run one configuration of the photon engine."""
    print(f"\n{'='*70}")
    print(f"  Config {config_type}: {config_name}")
    print(f"  Grid: {N}³ | Steps: {steps}")
    print(f"{'='*70}")

    dx = 0.2 / N
    sim = EMFDTD3D(N, dx)
    geom = build_photon_engine(N, config_type)

    # Walls: conducting (reflective)
    sim.sigma[geom["wall"]] = 1e7

    # Diamond coating on inner wall surface
    inner_skin = binary_dilation(geom["wall"], iterations=1) & geom["interior"]
    sim.eps_r[inner_skin] = 5.7

    # Piezo chambers: moderate absorption (energy extraction)
    if np.any(geom["piezo1"]):
        sim.sigma[geom["piezo1"]] = 300  # gentle extraction
    if np.any(geom["piezo2"]):
        sim.sigma[geom["piezo2"]] = 1000  # aggressive extraction

    sim._compute_coefficients()

    n_int = int(np.sum(geom["interior"]))
    n_p1 = int(np.sum(geom["piezo1"]))
    n_p2 = int(np.sum(geom["piezo2"]))
    n_tor = int(np.sum(geom["toroid"]))
    print(f"  Interior: {n_int} | Toroid: {n_tor} | Piezo1: {n_p1} | Piezo2: {n_p2}")

    sx, sy, sz = geom["source_pos"]
    print(f"  Source at: ({sx}, {sy}, {sz})")

    f0 = C_LIGHT / (4 * N * dx)  # cavity mode

    # Track energies
    rec = max(1, steps // 200)
    e_total, e_p1, e_p2, e_tor, e_int, ts = [], [], [], [], [], []
    total_injected = 0

    t0 = time_mod.monotonic()

    for step in range(steps):
        sim.step()

        # Continuous source inside the geometry
        t = step * sim.dt
        ramp = min(1.0, step / 50.0)

        # For config D: split = inject at TWO source points
        if config_type == 'D' and step < steps // 2:
            amp = ramp * 0.5 * math.sin(2 * math.pi * f0 * t)
            sim.Ez[sz, sy, sx] += amp
            # Second source at opposite side
            sx2 = N - sx
            if 0 < sx2 < N and geom["interior"][sz, sy, sx2]:
                sim.Ez[sz, sy, sx2] += amp
                total_injected += 2 * abs(amp) * sim.dt
            else:
                total_injected += abs(amp) * sim.dt
        elif step < steps // 2:
            amp = ramp * math.sin(2 * math.pi * f0 * t)
            sim.Ez[sz, sy, sx] += amp
            total_injected += abs(amp) * sim.dt

        if step % rec == 0:
            ts.append(step)
            e_total.append(sim.total_energy())
            e_p1.append(sim.energy_in_mask(geom["piezo1"]) if n_p1 > 0 else 0)
            e_p2.append(sim.energy_in_mask(geom["piezo2"]) if n_p2 > 0 else 0)
            e_tor.append(sim.energy_in_mask(geom["toroid"]) if n_tor > 0 else 0)
            e_int.append(sim.energy_in_mask(geom["interior"]))

        if step % (steps // 5) == 0 and step > 0:
            et = sim.total_energy()
            ep1 = sim.energy_in_mask(geom["piezo1"]) if n_p1 > 0 else 0
            ep2 = sim.energy_in_mask(geom["piezo2"]) if n_p2 > 0 else 0
            print(f"    {100*step//steps}% | E_total={et:.3e} | "
                  f"P1={ep1:.3e} | P2={ep2:.3e}")

    elapsed = time_mod.monotonic() - t0

    # Final measurements
    final_total = sim.total_energy()
    final_p1 = sim.energy_in_mask(geom["piezo1"]) if n_p1 > 0 else 0
    final_p2 = sim.energy_in_mask(geom["piezo2"]) if n_p2 > 0 else 0
    final_tor = sim.energy_in_mask(geom["toroid"]) if n_tor > 0 else 0

    # Peak values
    peak_total = max(e_total) if e_total else 0
    peak_p1 = max(e_p1) if e_p1 else 0
    peak_p2 = max(e_p2) if e_p2 else 0

    # Extraction efficiency: fraction of total energy that reached piezo zones
    extraction = (peak_p1 + peak_p2) / peak_total if peak_total > 0 else 0

    # Energy retained in toroid at end (storage capability)
    retention = final_tor / peak_total if peak_total > 0 else 0

    result = {
        "config": config_name,
        "config_type": config_type,
        "grid_N": N, "steps": steps,
        "elapsed_s": round(elapsed, 1),
        "peak_total": peak_total,
        "peak_piezo1": peak_p1,
        "peak_piezo2": peak_p2,
        "final_toroid": final_tor,
        "extraction_fraction": round(extraction, 6),
        "toroid_retention": round(retention, 6),
        "n_piezo1": n_p1, "n_piezo2": n_p2, "n_toroid": n_tor,
        "energy_series": {"ts": ts[::2], "total": e_total[::2],
                          "p1": e_p1[::2], "p2": e_p2[::2], "toroid": e_tor[::2]},
    }

    print(f"\n  RESULTS:")
    print(f"    Peak total energy: {peak_total:.3e}")
    print(f"    Peak piezo1: {peak_p1:.3e}")
    print(f"    Peak piezo2: {peak_p2:.3e}")
    print(f"    Extraction fraction: {extraction:.4f} ({100*extraction:.2f}%)")
    print(f"    Toroid retention: {retention:.4f}")
    print(f"    Elapsed: {elapsed:.1f}s")

    return result


# ==============================================================================
# RUN
# ==============================================================================

parser = argparse.ArgumentParser()
parser.add_argument("--grid", type=int, default=64)
parser.add_argument("--steps", type=int, default=5000)
args = parser.parse_args()

N = args.grid
steps = args.steps

print("=" * 70)
print("  PHOTON ENGINE SIMULATOR")
print("  Split → Compress → Store → Compress → Extract")
print("=" * 70)

configs = [
    ("A: Single piezo chamber (baseline)", "A"),
    ("B: Toroid + 1 compression", "B"),
    ("C: Toroid + 2 compressions (gentle + aggressive)", "C"),
    ("D: Split + toroid + 2 compressions (full engine)", "D"),
]

results = []
for name, ctype in configs:
    r = run_config(N, steps, name, ctype)
    results.append(r)

# Comparison
print(f"\n\n{'='*70}")
print(f"  COMPARISON")
print(f"{'='*70}")
print(f"\n  {'Config':>50} {'Extraction':>12} {'Retention':>12}")
print(f"  {'-'*75}")
for r in results:
    print(f"  {r['config']:>50} {r['extraction_fraction']:>12.4f} "
          f"{r['toroid_retention']:>12.4f}")

# Best config
best = max(results, key=lambda x: x["extraction_fraction"])
baseline = results[0]["extraction_fraction"]
if baseline > 0:
    improvement = best["extraction_fraction"] / baseline
    print(f"\n  Best: {best['config']}")
    print(f"  Improvement over baseline: {improvement:.1f}x")

# Save
out_dir = Path("results_photon_engine")
out_dir.mkdir(exist_ok=True)
with open(out_dir / "photon_engine_results.json", "w") as f:
    json.dump(results, f, indent=2, default=str)

print(f"\n  Saved: {out_dir / 'photon_engine_results.json'}")
print(f"\n  The photon engine speaks. The geometry extracts.")
