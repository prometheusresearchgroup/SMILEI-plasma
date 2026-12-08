# Config B: Diamond Filtering (single-mode) + Continuous Drive

**Simulation:** Smilei 2D PIC — SMILEI-2D-DIAMOND-PULSE-001
**Completed:** 2026-04-10
**Grid:** 401 × 101, 357,275 iterations

## Key Results
- **Diamond filtering works.** Single-mode ECR drive successfully extracts electron energy.
- **He-3 production:** 34,530 particles (D-D fusion, linear production rate after t≈2000)
- **Deuterium peak KE:** 11.6 keV at t≈660, cooled to 3.4 keV by end
- **Electron energy dump:** 31.6 keV → 2.6 keV (92% transferred to ions/field)
- **EM field absorbed:** 88.8% into plasma
- **Fusion onset:** First products at t≈60 (immediately)

## What This Means
The diamond acts as a frequency filter — single-mode injection creates coherent
energy transfer from electrons to ions. The fact that fusion products appear
immediately and production is LINEAR (not burst) means the coupling is steady-state.

## Remaining Configs
- Config A: CRASHED (HDF5 lock error — needs rerun)
- Config C: f|t pulsed + multi-mode (RUNNING, ~78% as of 2026-04-10 morning)
- Config D: diamond + f|t pulsed (queued after C)

## Files
- `config_B_evolution.png` — time evolution of energy components + He-3 production
- `config_B_fields.png` — final state field/density maps
- `raw_data/` — full Smilei output (Fields, ParticleBinning, scalars, tracked deuterium)
