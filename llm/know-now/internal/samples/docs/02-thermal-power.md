# Kestrel-X4 Power & Thermal Envelope

Thermal stability governs sustained throughput on sealed fan-assisted industrial enclosures.

## Operating Profiles

| Profile | Average Power | Steady SoC Temp | Inference Workload |
| :--- | :--- | :--- | :--- |
| **IDLE** | 6 W | 42 C | Sensor polling and SQLite housekeeping |
| **CPU-ML** | 14 W | 61 C | Continuous 30 FPS `.tflite` object and audio gating |
| **GPU-VLM** | 24 W | 74 C | Active multimodal Gemma 4 E4B burst decoding |

## Fan Curve & Thermal Throttling Thresholds

- **Active Fan Ramp (`68 C`):** The 12 V PWM enclosure blower engages at 40% duty cycle once SoC junction temperature exceeds `68 C`, ramping linearly to 100% by `80 C`.
- **Thermal Throttling Trigger (`85 C`):** Firmware clamps GPU shader clocks and limits CPU threads to two cores when junction temperature reaches **`85 C`**, reducing VLM decode throughput by roughly 75% to stabilize heat dissipation.
- **Pre-Throttle Operations Alert (`78 C`):** Monitoring software emits a `THERMAL_WARN` event at `78 C` so operators can schedule intake filter inspection before throttling occurs.
- **Emergency Hardware Cutoff (`92 C`):** Watchdog relay drops non-essential compute power rails at `92 C` to protect flash storage and battery packs.
