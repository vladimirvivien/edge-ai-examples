# Kestrel-X4 Air-Gapped Deployment & Delta-Sync Runbook

Field units operate behind strict firewall boundaries and periodically synchronize updated `.litertlm` and `.tflite` artifacts over low-bandwidth satellite or private LTE links.

## Pre-Staging Checklist

Before shipping an enclosure to a remote site, populate the local cache directory with:

1. Target-architecture LiteRT and LiteRT-LM shared libraries (`linux/arm64` on field nodes).
2. Verified baseline `.tflite` detectors (`efficientdet_lite0_int8.tflite`) and `.litertlm` reasoning checkpoints (`gemma-4-E2B-it.litertlm`).
3. Compiled GPU/XNNPACK shader caches (`WithCacheDir`) warmed once on identical silicon so cold boots avoid shader compilation spikes.

## HTTP Byte-Range Delta Updates

When rolling out a refreshed LoRA-merged `.litertlm` bundle over a constrained backhaul link:

- Stage the artifact on the local bastion server with HTTP `Range:` support enabled.
- Run `PlanModelSync` first to calculate unchanged section hashes and confirm estimated transfer bytes fit the satellite window.
- Execute `SyncModelCache` with `WithOfflineFallback(true)` so transient link drops retain the last verified working model without interrupting local inference.
- Verify `InspectModel` context bounds and run a 3-prompt smoke check against synthetic fixtures before activating the new symlink.
