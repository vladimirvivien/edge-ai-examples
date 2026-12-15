# Hardware, Accelerators & Offline Runtime Setup

This guide explains how examples in `edge-ai-examples` provision native LiteRT and LiteRT-LM libraries, select hardware accelerators across platforms, and run offline once caches are populated.

## Runtime Provisioning

Both `litert-go` and `litertlm-go` load official prebuilt C shared libraries dynamically via `purego` and `jupiterrider/ffi` without CGO. Examples provision libraries and models explicitly at startup and cache them on disk so subsequent runs do not require network access.

### `litert-go` (`.tflite` Runtime)

- **Native library:** Staged with `libfetch.Fetch(ctx, libfetch.LatestVersion)` (targeting LiteRT `2.4.1+`), or overridden with `LITERT_LIB=/abs/path/to/lib` or `litert.WithLibDir(...)`.
- **Models:** Downloaded from Hugging Face (`owner/repo/model.tflite`) or HTTP(S) URLs with `modelfetch.Fetch(ctx, ref)`, or passed as a local file path.

### `litertlm-go` (`.litertlm` Runtime)

- **Native library:** Staged with `litertlm.FetchLib(ctx, runtime.GOOS, runtime.GOARCH, "")` (defaulting to LiteRT-LM `v0.20.1`, C API `1.1.0`), or overridden with `LITERTLM_LIB=/abs/path/to/lib`.
- **Models:** Downloaded from Hugging Face (for example `litert-community/gemma-4-E2B-it-litert-lm` or `litert-community/gemma-4-E4B-it-litert-lm`) with `litertlm.FetchModel(ctx, ref)`, or passed via `LITERTLM_MODEL=/abs/path/to/model.litertlm`.
- **Gated models:** Models gated under license terms (such as MedGemma 2 under HAI-DEF) require exporting `HF_TOKEN` and passing `litertlm.WithModelAuthToken(os.Getenv("HF_TOKEN"))`.

## Supported Platforms and Accelerators

| Platform | Architecture | CPU Backend | GPU Backend | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Linux** | `amd64`, `arm64` | XNNPACK | Vulkan / OpenCL / WebGPU | `arm64` targets edge boards such as Raspberry Pi 5; Linux V4L2 camera modules require Linux headers/devices |
| **macOS** | `arm64` | XNNPACK | Metal | LiteRT-LM stages `CLiteRTLM_mac.xcframework` with Metal support |
| **Windows** | `amd64`, `arm64` | XNNPACK | WebGPU / Direct3D 12 | `litertlm.FetchLib` stages Windows DXC binaries automatically for GPU shader compilation |

### Selecting Accelerators in Code

In `litert-go`, pass an accelerator bitmask to `litert.Open`. Combining GPU and CPU delegates lets LiteRT offload supported subgraphs to the GPU and fall back to CPU XNNPACK for unsupported ops:

```go
eng, err := litert.Open(ctx, modelPath,
	litert.WithLibDir(libDir),
	litert.WithAccelerator(litert.AccelGPU|litert.AccelCPU),
	litert.WithCPUOptions(litert.CPUOptions{NumThreads: 4}),
	litert.WithGPUOptions(litert.GPUOptions{
		SerializationDir:      cacheDir,
		ModelCacheKey:         "model-key",
		SerializeProgramCache: new(true),
	}),
)
```

In `litertlm-go`, select CPU or GPU backends on `litertlm.New` and enable compiled cache warmup with `WithCacheDir`:

```go
client, err := litertlm.New(ctx,
	litertlm.WithLib(libDir),
	litertlm.WithModel(modelPath),
	litertlm.WithBackend("gpu"),
	litertlm.WithCacheDir(cacheDir),
)
```

When running GPU inference on Windows or Linux, verify that GPU drivers are current. If GPU initialization fails on a host without a supported adapter, switch to CPU mode (`litert.AccelCPU` / `litertlm.WithBackend("cpu")`).

## Offline and Air-Gapped Execution

To run an example with network access disabled:

1. Run the example once on a connected machine (or run the module's prefetch command) so both shared libraries and model artifacts land in the local user cache (`$XDG_CACHE_HOME` / `$HOME/.cache` on Linux, `~/Library/Caches` on macOS, or `$Env:LOCALAPPDATA` on Windows).
2. For air-gapped hosts or containers, copy the staged library and model directories onto the target filesystem and point examples to them with `LITERT_LIB`, `LITERTLM_LIB`, and model path flags.
3. For incremental model updates over constrained links, `litertlm-go` provides `PlanModelSync` and `SyncModelCache(..., litertlm.WithOfflineFallback(true))` to fetch only changed byte ranges and fall back cleanly to cached artifacts when offline.

## Optional Media Tooling (`ffmpeg`)

Video and audio-conversion examples shell out to host `ffmpeg` via `os/exec` instead of linking CGO media codecs. Install `ffmpeg` through your OS package manager (`apt`, `brew`, or `winget`) and verify it is on `PATH`:

```sh
ffmpeg -version
```
