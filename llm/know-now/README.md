# know-now

`know-now` is a local multimodal knowledge search tool compiled into one Go binary. You can run it as a headless CLI (`index`, `search`, `ask`) or launch it as a local HTTP server (`serve`) with an embedded browser UI at `http://localhost:8080` and JSON/SSE API endpoints.

## Architecture

Every indexing, search, and generation step runs inside the Go process using `litertlm-go` and `modernc.org/sqlite`, with no external Python services, remote CDNs, or cloud APIs:

```text
CLI (index | search | ask)  OR  Browser UI / HTTP Clients
   │
   ▼
know-now (Go Server & CLI)
   ├── Ingestion ──► WalkDir delta sync (-dir / UI folders) / Gemma 4 audio ASR / optional ffmpeg 30s video slicing
   ├── Storage   ──► SQLite (modernc.org/sqlite) + FTS5 + float32 vectors + chunk_frames + collections
   └── Query     ──► Hybrid Search (BM25 + Cosine RRF + matched PNGs & video keyframes)
                 └── Agentic Tools (list_sources, search_knowledge, read_document)
                 └── Compare Mode (Fast pass vs. WithThinking pass on identical context)
```

### Modes & Features

- **Headless CLI Mode:** Run `know-now index` to sync directories into SQLite using Go's `filepath.WalkDir`, `know-now search` for sub-second hybrid BM25 + `EmbeddingGemma 2` lookup without loading `Gemma 4`, or `know-now ask` to stream cited answers directly to `stdout`.
- **Local Server Mode:** Run `know-now serve` to host the embedded browser UI and HTTP/SSE API with optional `-config`, runtime folder management (`/api/dirs`), periodic `-sync-interval`, `/healthz` and `/readyz` probes, bearer/header API key auth (`-api-key`), `-headless` mode, `-no-llm` search-only mode, and `POST /api/sync`.
- **Grounded Multimodal Answering:** Combines SQLite FTS5 BM25 keyword scores with dense `EmbeddingGemma 2` cosine similarity via Reciprocal Rank Fusion (RRF), attaches matched diagrams (up to two still images) or video segment keyframes (up to eight frames compacted to `70` visual tokens per frame) directly to `Chat.SendMultiStream`, and renders clickable inline citations (`[1]`, `[img-1]`).
- **Agentic Tools:** Registers typed Go tools (`list_sources`, `search_knowledge`, `read_document`) once on the model client so `Gemma 4` iterates workspace lookups autonomously while live tool traces stream to the UI or stderr.
- **Fast vs. Thinking Comparison:** Runs retrieval once and streams a direct pass followed by a `WithThinking` pass over the same grounded prompt to compare depth, KV token counts, and throughput telemetry side by side.

## Models

On first launch, `know-now` downloads and caches the LiteRT-LM runtime libraries and default models automatically (skipping `Gemma 4` in `search`, `-no-llm`, and text/image-only `index` runs):

| Role | Default Hugging Face Model | Notes |
| :--- | :--- | :--- |
| **Generative VLM / Audio / Tools** | `litert-community/gemma-4-E2B-it-litert-lm` | Text, vision, native audio transcription, thinking, and tool calling. Pass `-get-model litert-community/gemma-4-E4B-it-litert-lm` or `-model` for E4B. |
| **Multimodal Embeddings** | `litert-community/embeddinggemma-2-text-vision-440m-litert-lm` | Projects text passages, PNG/JPEG images, and sampled video keyframes into one shared 768-dimensional vector space for cross-modal retrieval. |

## Quickstart

Run from `llm/know-now/`:

```sh
# 1. Start interactive server indexing files in the current directory
go run . serve -dir .

# 2. Index local folders (depth-limited, SHA-256 delta skip on repeat runs)
go run . index -dir ./docs -dir ./charts -max-depth 4

# 3. Search from the terminal without loading Gemma 4
go run . search -dir ./docs "thermal throttling threshold"

# 4. Ask and stream a cited answer straight to stdout
go run . ask -dir ./docs "What triggers thermal throttling?"
```

Open `http://localhost:8080` when running `serve`; the web UI becomes usable immediately while model provisioning, model loading, and initial directory indexing run asynchronously in the background and update the UI live. Add local folders either via `-dir`, a config file, or directly in the browser UI's **Local folders** form (persisted across restarts in SQLite). Each specified directory path serves directly as its collection identifier in the folder filter, CLI `-dir` scope flags, and SQLite. Indexed files remain in place on disk and are referenced via `source_path` without copying raw files into SQLite. SQLite holds only source metadata, `source_path` pointers, UI-added folder paths, text chunks, FTS5 indexes, embedding vectors, and compact video keyframes.

To enable GPU acceleration on hosts with Metal, WebGPU/D3D12, or Vulkan drivers:

```sh
go run . serve -backend gpu -cache-dir ./.cache -dir .
```

To run strictly offline against pre-staged local artifacts:

```sh
go run . serve \
  -lib /abs/path/to/litertlm/lib \
  -embed-model /abs/path/to/embeddinggemma-2-text-vision-440m.litertlm \
  -model /abs/path/to/gemma-4-E2B-it.litertlm \
  -dir .
```

## Configuration

`know-now` resolves JSON configuration in the following precedence order (`defaults < config file < environment variables < CLI flags`):

1. `-config /path/to/config.json` (fails if missing)
2. `KNOW_NOW_CONFIG` environment variable (fails if missing)
3. `./know-now.json` in the current working directory (optional)
4. User config directory via `os.UserConfigDir()` (`~/.config/know-now/config.json` on Linux, `~/Library/Application Support/know-now/config.json` on macOS, `%AppData%\know-now\config.json` on Windows; optional)

Example `know-now.json`:

```json
{
  "addr": "127.0.0.1:8080",
  "db": "./know-now.db",
  "backend": "cpu",
  "sync_interval": "5m",
  "max_depth": 6,
  "max_queue_depth": 8,
  "request_timeout": "5m",
  "sources": [
    {
      "path": "./runbooks",
      "include": ["*.md", "*.png", "*.log"],
      "exclude": ["draft-*"],
      "max_depth": 4,
      "prune": true
    }
  ]
}
```

### Directory Walk Safeguards

Directory syncing runs via Go's standard library (`filepath.WalkDir` and `filepath.Match`):
- **Depth bounds:** `-max-depth` defaults to `8` (`0` indexes root files only, `-1` allows unlimited depth).
- **Automatic ignores:** Hidden dotfiles/dot-directories (`.git`, `.jj`, `.venv`) plus `node_modules`, `vendor`, `venv`, `__pycache__`, `dist`, `build`, and `target` are skipped immediately via `filepath.SkipDir`.
- **Delta hashing & symlinks:** Symbolic links and files above `max_file_bytes` (25 MiB default, or 100 MiB default for video files) are skipped; unchanged files matching their directory path and SHA-256 content hash are skipped without re-embedding.
- **Optional short video clips:** When `ffmpeg` is available on `PATH`, `.mp4`, `.mov`, `.mkv`, and `.webm` files (capped at 5 minutes) are split into 30-second windows with 4 downscaled JPEG keyframes (`512px` wide) per window plus optional `16 kHz` mono audio segments for `Gemma 4` transcription. Only compact keyframes and transcripts are stored in SQLite (`chunk_frames`), leaving raw video payloads out of the database. If `ffmpeg` is absent, directory sync skips video files cleanly (`skipped_video`).

## Subcommands & Flags

- `know-now serve [flags]` (default): Start HTTP/SSE server and embedded UI. Adds `-addr`, `-headless`, `-api-key`, `-sync-interval`, `-request-timeout`, `-log-format` (`text`|`json`), `-dir`, `-max-depth`, `-prune`, `-no-llm`, `-max-queue-depth`.
- `know-now index [flags]`: Incremental sync of `-dir path` or `-config` sources; exits after indexing (`Gemma 4` loads only when audio files or `ffmpeg`-backed video files are present). Supports `-json`.
- `know-now search [flags] <query>`: Hybrid BM25 + vector search without loading `Gemma 4`. Supports `-dir` (directory scope filter), `-top-k`, `-alpha`, `-dim`, `-json`.
- `know-now ask [flags] <question>`: Grounded or tool-driven streaming answer to `stdout`. Supports `-dir` (directory scope filter), `-mode` (`hybrid`|`agentic`), `-thinking`, `-thinking-budget`, `-visual-budget`, `-max-output-tokens`, `-json`.

Environment variable overrides: `KNOW_NOW_CONFIG`, `KNOW_NOW_ADDR`, `KNOW_NOW_DB`, `KNOW_NOW_API_KEY`, `LITERTLM_LIB`, `LITERTLM_MODEL`, `LITERTLM_EMBED_MODEL`.

## HTTP API Endpoints

| Endpoint | Purpose |
| :--- | :--- |
| `GET /healthz` | Liveness probe (unauthenticated) |
| `GET /readyz` | Readiness probe (`503` while models load or during initial sync, `200` once ready; unauthenticated) |
| `GET /api/status` | Model load state and capabilities, source/chunk counts, indexed folder summaries, and live indexing progress |
| `GET /api/collections` | Indexed directory paths with document/chunk counts |
| `GET /api/dirs` | List configured (`CLI`) and UI-added local folders |
| `POST /api/dirs` | Add and index a local folder (`path`) |
| `DELETE /api/dirs` | Remove a UI-added folder by `?path=...` (optional `prune=true`) |
| `GET /api/sources` | List indexed sources with folder path collection, origin, and file path metadata |
| `DELETE /api/sources/{id}` | Delete an indexed source record from SQLite (leaves files on disk intact) |
| `GET /api/sources/{id}/raw` | Stream the underlying source file directly from disk with HTTP Range support |
| `GET /api/chunks/{id}/frame` | Serve the first stored JPEG keyframe for an indexed video chunk |
| `POST /api/sync` | Trigger incremental directory resync across configured sources |
| `POST /api/search` | Hybrid BM25 + cosine search (`collections`, `source_ids`, `top_k`, `alpha`, `dim`) |
| `POST /api/chat` | SSE grounded or tool-driven streaming answer |
| `POST /api/compare` | SSE sequential Fast vs. Thinking passes over identical evidence |

## Verification

Run the offline pure-Go unit and HTTP/SSE tests from this directory (or `make all` at the repository root):

```sh
CGO_ENABLED=0 go build ./...
go vet ./...
go test -race ./...
golangci-lint run --config ../../.golangci.yml ./...
```
