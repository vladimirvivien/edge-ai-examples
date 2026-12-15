# Authoring & Verifying Example Modules

Every example in `edge-ai-examples` is a self-contained Go module under `<track>/<name>/`. Follow this contract when adding or updating a module.

## Module Structure

```text
<track>/<example>/
├── go.mod            # Isolated Go 1.27+ module (github.com/vladimirvivien/edge-ai-examples/<track>/<example>)
├── go.sum
├── README.md         # Purpose, prerequisites, models, flags, and representative output
├── main.go           # Single-file CLI (or cmd/ + internal/ for multi-package applications)
├── main_test.go      # Pure-Go unit tests runnable offline in CI
├── testdata/         # Optional tiny synthetic fixtures only
└── .linux-only       # Optional empty marker file for Linux-only modules (e.g. V4L2)
```

## Dependency and Portability Rules

1. **Isolate dependencies per module:** Keep third-party packages (`modernc.org/sqlite`, `client-go`, `controller-runtime`, `fsnotify`, `go4vl`, OpenTelemetry) inside the specific module's `go.mod`. Do not introduce a root `go.mod` that forces unrelated dependencies across tracks.
2. **Build with `CGO_ENABLED=0`:** Every Go module must compile cleanly with `CGO_ENABLED=0 go build ./...`. Use standard library image/audio packages, `litert-go`, `litertlm-go`, pure-Go drivers such as `modernc.org/sqlite`, and optional host CLI tools such as `ffmpeg`.
3. **Mark OS-specific modules explicitly:** Place an empty `.linux-only` file in any module that requires Linux kernel APIs (such as V4L2) and apply `//go:build linux` tags to Linux-only files. `scripts/check-modules.sh` skips `.linux-only` modules on macOS and Windows automatically.

## Fixtures, Media, and Safety Rules

- **No large binaries in version control:** Do not commit `.litertlm` bundles, multi-megabyte `.tflite` weights, large MP4 videos, or SQLite database files. Fetch models programmatically at runtime and keep committed `testdata/` fixtures small and synthetic.
- **No real user data or secrets:** Use synthetic logs, generated forms, Synthea-style synthetic patient records, and open-access public sample assets.
- **Health prototype disclaimers:** Every module under `health/` must state clearly in its `README.md` and CLI output that it is a developer prototype using synthetic data under Google's HAI-DEF model terms and is not a clinical diagnostic tool.
- **Documentation hygiene:** Keep `README.md` files concrete, factual, and portable. Avoid personal workstation paths, usernames, or internal machine environment values; use `$HOME`, `$Env:USERPROFILE`, or generic `<placeholder>` paths.

## Quality Gates

Before opening a pull request or committing a module, run the full check suite from the repository root:

```sh
make tidy
make all
```

`make all` executes `go fix ./...`, `go fmt ./...`, `CGO_ENABLED=0 go build ./...`, `go vet ./...`, `go test -race ./...`, and `golangci-lint run --config <root>/.golangci.yml ./...` across every discovered module. Unit tests run in CI without downloaded multi-GB models; live model execution should be verified locally (or in Colab for gated/large models) and documented in the module's `README.md`.
