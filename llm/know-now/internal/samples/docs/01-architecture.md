# Kestrel-X4 Edge Telemetry Appliance Architecture

The **Kestrel-X4** is an autonomous, offline edge telemetry appliance deployed in remote industrial substations and rooftop telecom enclosures. Every inference cycle executes locally on a single Go binary with zero outbound internet dependencies.

## Two-Stage Inference Pipeline

Kestrel-X4 splits machine learning work across two in-process runtimes:

1. **Sensors & Camera Ingestion:** Dual 1080p RTSP feeds and vibration/audio pickups stream frames into a ring buffer at 30 frames per second.
2. **Fast Perception Gate (`litert-go`):** Runs quantized `EfficientDet-Lite0` and `YAMNet` `.tflite` graphs on CPU/NPU in under 12 milliseconds per frame, discarding nominal frames before touching larger models.
3. **Local Evidence Store (`SQLite + FTS5`):** Stores rolling event logs, normalized dense vectors, and captured keyframes on local NVMe storage.
4. **Multimodal Reasoner (`Gemma 4 E4B`):** Invoked only when the perception gate flags an anomaly, inspecting cropped keyframes and log excerpts to produce structured JSON incident tickets for the local Alert & API sink.

## Network & Storage Guarantees

- Outbound public internet access is blocked by enclosure firewall rules (`AIRGAP_MODE=strict`).
- Peak local disk retention covers 14 days of raw event keyframes and 90 days of SQLite FTS5 logs.
- Every local alert payload carries deterministic SHA-256 checksums for downstream SCADA polling.
