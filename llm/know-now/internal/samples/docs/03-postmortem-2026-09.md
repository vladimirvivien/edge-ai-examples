# Incident Postmortem: INC-2026-0914 (Rooftop Node Throttling)

- **Date:** 2026-09-14
- **Affected Unit:** `kestrel-north-07` (rooftop solar substation enclosure)
- **Severity:** High (degraded multimodal triage latency for 12 minutes)

## Timeline & Root Cause

At `14:08 UTC` on September 14, 2026, a severe hailstorm triggered sustained motion and acoustic alerts across both enclosure cameras, keeping the `GPU-VLM` burst pipeline active continuously for 12 minutes.

Because the primary 12 V PWM intake fan bearing had seized on September 11 and the fine-mesh intake filter was clogged with cottonwood debris, enclosure airflow dropped to near zero. Junction temperature climbed past the `78 C` warning mark and breached the **`85 C` thermal throttling limit**, peaking at **`86.4 C`** at `14:16 UTC`.

During throttling, Gemma 4 E4B decode throughput fell from **28 tokens/sec down to 7 tokens/sec**, queuing 19 visual triage requests in SQLite until ambient rain cooled the chassis below `80 C` at `14:20 UTC`. Zero alerts were lost because local SQLite persistence buffered the backlog safely.

## Corrective Actions

1. Replace single-fan assembly on `R4` hardware revisions with dual hot-swappable tachometer-monitored PWM fans.
2. Alert immediately on `fan_rpm == 0` while SoC temperature exceeds `60 C` rather than waiting for `78 C`.
3. Add quarterly compressed-air mesh filter cleaning to the substation maintenance checklist.
