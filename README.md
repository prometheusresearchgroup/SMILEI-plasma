# plasma

Particle-in-cell (PIC) plasma simulations asking one question: **does the geometry of a
containment vessel steer what a plasma does?** Specifically, whether a torus fitted with bicone
concentrators changes heating, energy transfer and fusion yield compared with how the plasma is
driven.

Simulations use [Smilei](https://smileipic.github.io/Smilei/), an open-source PIC code. This repo
holds my input namelists, run scripts, analysis and results — not Smilei itself.
This is simulation work only. No hardware was built.

## What's here

| Folder | Contents |
|---|---|
| `smilei/` | Smilei input namelists (2D comparison, 3D proof-of-concept, C5 torus with deuterium, dual-torus), plus the earlier particle/toroid prototypes and run scripts |
| `results/drive_configs/` | The four-configuration drive comparison (A–D) and its analysis write-ups |
| `results/fuel_runs/` | Runs across fuels (proton, deuterium, argon) |
| `results/config_B_run/` | Scalars, profiling and log from the full config-B run (field dumps excluded — 75 MB of HDF5) |
| `results/test_data/` | Pre-registered test descriptions and per-test result JSON |
| `concepts/` | The design concepts the simulations came from: dual torus, hexagonal cascade and prism, frequency targets, plus an early FDTD hex-prism script |
| `notes/` | Working notes on fuel strategy, resonance drive and the simulation walkthrough |

## Results — honest summary

The drive comparison ran the same torus + bicone geometry under three drive modes
(diamond filter on/off, continuous vs. pulsed):

| Config | Drive | Fusion events (400 ns, normalized) |
|---|---|---:|
| B | diamond + continuous | 34,530 |
| C | no diamond + pulsed | 34,318 (−0.6%) |
| D | diamond + pulsed | 34,304 (−0.7%) |

- **The drive mode changed the outcome by less than 1%.** Energy partitions, crossover times and
  fusion onset were the same across all three runs.
- At the time, I read this as "the geometry is the machine" — you'll see that phrasing in the
  April write-ups in `results/drive_configs/`. **That conclusion is not supported yet.** No
  geometry control (the same plasma in a plain vessel) has been run, so the experiment shows only
  that the drive doesn't matter much, not that the geometry does.
- Results are in Smilei's normalized units. Converting to physical units, and checking that
  conversion, is still to do.
- Some of the April documents talk about patent relevance and device designs. Device designs and
  costings built on these runs are **not** included here, because the simulations don't yet
  justify them.

## Running

Install Smilei per its documentation, then for example:

```bash
mpirun -np 8 smilei smilei/smilei_c5_finalized.py
```

Large 3D runs were done on rented cloud CPU servers.

## Notes

Independent research, no formal physics training; much of the code was written with an AI coding
assistant (Claude) under my direction and review.
