#!/bin/bash
# Run PIC-001 for all three fuel types
# Deploy to Hetzner and run sequentially

GRID=96
STEPS=20000
PARTICLES=200000

echo "=== PIC-001 MULTI-FUEL RUN ==="
echo "Grid: ${GRID}³, Steps: ${STEPS}, Particles: ${PARTICLES}"
echo ""

# Deuterium is already running. Queue argon and p-B11.
# We modify the mass constant in the script for each fuel.

SCRIPT="/root/PIC_001_toroid_particles.py"

# --- ARGON ---
echo "Setting up ARGON run..."
cp $SCRIPT /root/PIC_001_argon.py
# Argon: mass = 39.948 u = 39.948 * 1.67377e-27 kg
sed -i 's/M_DEUTERIUM = 2 \* 1.67377e-27/M_DEUTERIUM = 39.948 * 1.67377e-27  # ARGON ion mass/' /root/PIC_001_argon.py
# Argon needs less voltage to ionize (15.76 eV) but same 30 kV applied
# Heavier = slower ions = more time to concentrate

# --- PROTON (for p-B11, we track protons; boron is the target) ---
echo "Setting up PROTON (p-B11) run..."
cp $SCRIPT /root/PIC_001_proton.py
# Proton: mass = 1 * 1.67377e-27 kg (lighter than deuterium)
sed -i 's/M_DEUTERIUM = 2 \* 1.67377e-27/M_DEUTERIUM = 1 * 1.67377e-27  # PROTON mass for p-B11/' /root/PIC_001_proton.py
# For p-B11: protons are accelerated, boron is the stationary target
# At 30 kV: each proton gets 30 keV (need ~150 keV for p-B11 resonance)
# The cascade amplifier would boost this

echo ""
echo "Waiting for deuterium run to finish..."
while pgrep -f "PIC_001_toroid_particles.py" > /dev/null 2>&1; do
    sleep 60
done
echo "Deuterium run complete."

echo ""
echo "=== STARTING ARGON RUN ==="
python3 /root/PIC_001_argon.py --grid $GRID --steps $STEPS --particles $PARTICLES \
    --output-dir /root/pic_results_argon > /root/pic_argon_run.log 2>&1
echo "Argon run complete."

echo ""
echo "=== STARTING PROTON (p-B11) RUN ==="
python3 /root/PIC_001_proton.py --grid $GRID --steps $STEPS --particles $PARTICLES \
    --output-dir /root/pic_results_proton > /root/pic_proton_run.log 2>&1
echo "Proton run complete."

echo ""
echo "=== ALL RUNS COMPLETE ==="
echo "Results in:"
echo "  Deuterium: /root/pic_results/ (or default output)"
echo "  Argon: /root/pic_results_argon/"
echo "  Proton: /root/pic_results_proton/"
