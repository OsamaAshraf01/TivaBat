# TivaBat

High-fidelity **MuJoCo + Gymnasium + Stable-Baselines3** simulation engine for training a compact Stage-2 RL obstacle-avoidance controller targeting a **4WD Tiva C microcontroller** robot with 2× L298N H-bridges and a single servo-mounted HC-SR04 ultrasonic sensor.

## Key Features
- **Realistic 4WD Skid-Steer Physics (MuJoCo):** Parameterized chassis/wheel geometry, 3D wheel slip, battery pack voltage sag, 2× L298N current-dependent Darlington drop, motor deadband, and 4 independent motor channels with per-wheel trim.
- **High-Fidelity Servo & Ultrasonic Acoustics:** Finite servo slew rate, command latency, settling delay, backlash, mounting offset, multi-ray ultrasonic cone, specular reflection dropouts on steep smooth walls, blind zone, calibration bias/scale, and noise — all YAML-configurable, toggleable (`baseline_ideal.yaml` vs `default.yaml`), and domain-randomizable.
- **3-Stage Hierarchical Control:**
  - **Stage 1 (*Bat in Flight*):** Max speed with configurable scan angles (default `[0.0]`).
  - **Stage 2 (*Cautious Bat*):** Continuous multi-angle ping-pong sweep with per-ping reactive `(throttle, steering)` control (`stage2_min_speed: 0.30` keeps moving arcs) from a Tiva-C-friendly `2×64` MLP over a masked sweep buffer + action history.
  - **Stage 3 (*Static-Wise Bat*):** Hardcoded open-loop stop → scan right/left (configurable priority angles) → timed in-place rotation toward safe direction, or small-angle retry rotation (preferring right) until clear. Executes live inside RL training episodes with a Stage-3-entry penalty.
- **Procedural 3D Curriculum Arenas:** L1 (open room + pillars/boxes) → L2 (corridors, L/T-junctions, doorways) → L3 (cluttered rooms, thin furniture legs, angled specular walls, U-shaped dead-ends).
- **Colab-First Training:** Designed to run RL training on Google Colab (T4 / A100) via `notebooks/train_colab.ipynb` while keeping local simulation/testing lightweight (no local PyTorch/CUDA required).

## Quick Start

### Lightweight Local Setup (Simulation, Tests & Interactive Viewer)
```bash
uv sync --python 3.12 --extra dev
uv run pytest
```

### Google Colab Training (Recommended for RL)
Open `notebooks/train_colab.ipynb` in Google Colab (T4 or A100 High-RAM runtime). It installs the package with `pip install -e ".[train]"` (reusing Colab's pre-installed GPU PyTorch), trains with PPO/SAC + curriculum, logs to TensorBoard, saves checkpoints to Google Drive, and renders MP4 evaluation videos + telemetry plots.
