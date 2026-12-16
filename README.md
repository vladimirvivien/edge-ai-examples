# edge-ai-examples

[![CI](https://github.com/vladimirvivien/edge-ai-examples/actions/workflows/ci.yml/badge.svg)](https://github.com/vladimirvivien/edge-ai-examples/actions/workflows/ci.yml)

`edge-ai-examples` is a multi-module Go repository of local AI/ML applications, end-to-end tutorials, fine-tuning pipelines, and proofs of concept built on [litert-go](https://github.com/vladimirvivien/litert-go) and [litertlm-go](https://github.com/vladimirvivien/litertlm-go).

Every Go example compiles with `CGO_ENABLED=0` and runs inference locally without Python services or cloud inference APIs. Core SDK repositories keep single-concept examples with minimal dependencies; this repository houses multi-component applications that combine `.tflite` perception with `.litertlm` generative reasoning or pull in domain Go packages such as SQLite, OpenTelemetry, Kubernetes `client-go`, HTMX, or V4L2 camera bindings.

## Repository Layout

Examples are organized by domain track. Each example lives in its own isolated Go module (`<track>/<name>/go.mod`) so third-party and OS-specific dependencies stay scoped to that program.

| Directory | Focus |
| :--- | :--- |
| `llm/` | Standalone local LLM applications built on `litertlm-go` (RAG, multi-agent orchestration, code review, voice assistants, HTTP gateways, multimodal analysis) |
| `decisions/` | Calibrated, zero-decoding Gemma Decision programs and reusable routing helpers built on `litertlm-go` |
| `media/` | Offline video, photo, audio, webcam, and edge-device applications combining `litert-go` perception with `litertlm-go` reasoning |
| `finetune/` | End-to-end LoRA fine-tuning and `.litertlm` export notebooks paired with Go evaluation and inference harnesses |
| `health/` | Practical MedGemma 2 developer prototypes using synthetic patient fixtures and open-access medical datasets |
| `workflows/` | Multi-step business, document, and industrial perception-to-reasoning pipelines |
| `infra/` | Air-gapped Kubernetes operators, DaemonSets, admission webhooks, OpenTelemetry processors, and `kubectl` plugins |
| `pocs/` | End-to-end architectural and system proofs of concept |
| `docs/` | Shared setup, hardware acceleration, LoRA export, and module authoring guides |
| `scripts/` | Cross-module verification runner shared by `Makefile` and GitHub Actions |

## Examples

| Module | Stack | Summary |
| :--- | :--- | :--- |
| [`llm/know-now`](llm/know-now/README.md) | `litertlm-go`, `modernc.org/sqlite`, `net/http` | Offline multimodal knowledge search program (`know-now`) runnable as a headless CLI or local HTTP server, combining SQLite FTS5, `EmbeddingGemma 2`, incremental directory sync, optional `ffmpeg` short-video indexing, `Gemma 4` tool calling, audio transcription, and Fast vs. Thinking comparison |

## Prerequisites

- **Go `1.27+`** for compiling and running modules with `CGO_ENABLED=0`.
- **Native runtimes and models:** Examples provision official LiteRT (`2.4.1+`) and LiteRT-LM (`v0.20.1+`) shared libraries and open models programmatically at startup via `libfetch` / `modelfetch` (`litert-go`) and `litertlm.FetchLib` / `litertlm.FetchModel` (`litertlm-go`), caching artifacts locally for offline runs.
- **Optional host tools** (required only by modules that declare them in their `README.md`):
  - `ffmpeg` on `PATH` for video decoding, frame extraction, or highlight-reel rendering.
  - A Hugging Face access token (`HF_TOKEN`) for gated model checkpoints such as MedGemma 2.
  - Python / Google Colab for offline LoRA fine-tuning and `litert-torch` `.litertlm` export notebooks under `finetune/`.

See [docs/hardware-and-runtime.md](docs/hardware-and-runtime.md) for platform accelerator setup and offline cache staging.

## Building and Verifying Modules

Run repository-wide checks from the root directory using `make` or `scripts/check-modules.sh`:

```sh
# List discovered Go modules
make list

# Run full local verification (go fix, go fmt, CGO_ENABLED=0 build, go vet, go test -race, golangci-lint)
make all

# Run individual checks
make build
make test
make lint
```

On non-Linux hosts, modules containing a `.linux-only` marker (such as Linux V4L2 camera pipelines) are skipped automatically.

To run an individual example, enter its directory and follow its `README.md`:

```sh
cd <track>/<example>
go run .
```

## Guides

- [Hardware, Accelerators & Offline Runtime Setup](docs/hardware-and-runtime.md) — CPU, GPU, and NPU selection, Windows DXC staging, and offline cache layout.
- [LoRA Fine-Tuning & `.litertlm` Export Guide](docs/lora-and-export.md) — Converting fine-tuned checkpoints to `.litertlm`, configuring runtime LoRA options, and rolling out weight deltas.
- [Authoring & Verifying Example Modules](docs/contributing-examples.md) — Module structure, dependency isolation, synthetic fixture policy, and CI quality gates.

## Related Repositories

- [vladimirvivien/litert-go](https://github.com/vladimirvivien/litert-go) — Go bindings for Google LiteRT (`.tflite` vision, video, audio, embeddings, and custom graphs).
- [vladimirvivien/litertlm-go](https://github.com/vladimirvivien/litertlm-go) — Go bindings for Google LiteRT-LM (`.litertlm` local LLMs, multimodal chat, embeddings, grammar constraints, and tool calling).

## License

Apache License 2.0. See [LICENSE](LICENSE).
