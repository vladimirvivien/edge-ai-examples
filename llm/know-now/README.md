# know-now

`know-now` is a local multimodal knowledge search tool and aggregation service compiled into one Go binary. You can run it on a workstation to index local folders, query notes and diagrams from the terminal, or host it as an offline HTTP service with an embedded browser UI at `http://localhost:8080`.

## Architecture

Every indexing, search, and generation step runs inside the Go process using `litertlm-go` and `modernc.org/sqlite`, with no external Python services, remote CDNs, or cloud APIs:

```text
Workstation CLI (index | search | ask)  OR  Browser UI / HTTP Clients
   │
   ▼
know-now (Go Server & CLI)
   ├── Ingestion ──► WalkDir delta sync / HTTP upload & upsert / Gemma 4 audio ASR
   ├── Storage   ──► SQLite (modernc.org/sqlite) + FTS5 + float32 vectors + collections
   └── Query     ──► Hybrid Search (BM25 + Cosine RRF + matched PNGs)
                 └── Agentic Tools (list_sources, search_knowledge, read_document)
                 └── Compare Mode (Fast pass vs. WithThinking pass on identical context)
```

### Modes & Features

- **Workstation CLI:** Run `know-now index` to sync directories into SQLite using Go's `filepath.WalkDir`, `know-now search` for sub-second hybrid BM25 + `EmbeddingGemma 2` lookup without loading `Gemma 4`, or `know-now ask` to stream cited answers directly to `stdout`.
- **Service & Knowledge Aggregation:** Run `know-now serve` with `-config`, periodic `-sync-interval`, `/healthz` and `/readyz` probes, bearer/header API key auth (`-api-key`), `-headless` mode, `-no-llm` search-only mode, `POST /api/sync`, and `POST /api/sources/upsert`.
- **Grounded Multimodal Answering:** Combines SQLite FTS5 BM25 keyword scores with dense `EmbeddingGemma 2` cosine similarity via Reciprocal Rank Fusion (RRF), attaches up to two matched images directly to `Chat.SendMultiStream`, and renders clickable inline citations (`[1]`, `[img-1]`).
- **Agentic Tools:** Registers typed Go tools (`list_sources`, `search_knowledge`, `read_document`) once on the model client so `Gemma 4` iterates workspace lookups autonomously while live tool traces stream to the UI or stderr.
- **Fast vs. Thinking Comparison:** Runs retrieval once and streams a direct pass followed by a `WithThinking` pass over the same grounded prompt to compare depth, KV token counts, and throughput telemetry side by side.

## Models

On first launch, `know-now` downloads and caches the LiteRT-LM runtime libraries and default models automatically (skipping `Gemma 4` in `search`, `-no-llm`, and text/image-only `index` runs):

| Role | Default Hugging Face Model | Notes |
| :--- | :--- | :--- |
| **Generative VLM / Audio / Tools** | `litert-community/gemma-4-E2B-it-litert-lm` | Text, vision, native audio transcription, thinking, and tool calling. Pass `-get-model litert-community/gemma-4-E4B-it-litert-lm` or `-model` for E4B. |
| **Multimodal Embeddings** | `litert-community/embeddinggemma-2-text-vision-440m-litert-lm` | Projects text passages and PNG/JPEG images into one shared 768-dimensional vector space for cross-modal retrieval. |

## Quickstart

Run from `llm/know-now/`:

```sh
# 1. Start interactive server preloaded with bundled sample dataset
go run . serve -load-samples

# 2. Index local folders (depth-limited, SHA-256 delta skip on repeat runs)
go run . index -dir runbooks=./docs -dir diagrams=./charts -max-depth 4

# 3. Search from the terminal without loading Gemma 4
go run . search -collection runbooks "thermal throttling threshold"

# 4. Ask and stream a cited answer straight to stdout
go run . ask -collection runbooks "What triggers thermal throttling?"
```

Open `http://localhost:8080` when running `serve`. Passing `-load-samples` preloads the bundled synthetic **Kestrel-X4** sample dataset (four engineering Markdown documents and two generated PNG diagrams).

To enable GPU acceleration on hosts with Metal, WebGPU/D3D12, or Vulkan drivers:

```sh
go run . serve -backend gpu -cache-dir ./.cache -load-samples
```

To run strictly offline against pre-staged local artifacts:

```sh
go run . serve \
  -lib /abs/path/to/litertlm/lib \
  -embed-model /abs/path/to/embeddinggemma-2-text-vision-440m.litertlm \
  -model /abs/path/to/gemma-4-E2B-it.litertlm \
  -load-samples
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
      "collection": "ops",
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
- **Delta hashing & symlinks:** Symbolic links and files above `max_file_bytes` (25 MiB default) are skipped; unchanged files matching `(source_path, content_hash, collection)` are skipped without re-embedding.

## Subcommands & Flags

- `know-now serve [flags]` (default): Start HTTP/SSE server and embedded UI. Adds `-addr`, `-headless`, `-api-key`, `-sync-interval`, `-request-timeout`, `-log-format` (`text`|`json`), `-dir`, `-max-depth`, `-prune`, `-load-samples`, `-no-llm`, `-max-queue-depth`.
- `know-now index [flags]`: Incremental sync of `-dir [collection=]path`, `-config` sources, or `-load-samples`; exits after indexing (`Gemma 4` loads only when audio files are present). Supports `-json`.
- `know-now search [flags] <query>`: Hybrid BM25 + vector search without loading `Gemma 4`. Supports `-collection`, `-top-k`, `-alpha`, `-dim`, `-json`.
- `know-now ask [flags] <question>`: Grounded or tool-driven streaming answer to `stdout`. Supports `-mode` (`hybrid`|`agentic`), `-thinking`, `-thinking-budget`, `-visual-budget`, `-max-output-tokens`, `-collection`, `-json`.

Environment variable overrides: `KNOW_NOW_CONFIG`, `KNOW_NOW_ADDR`, `KNOW_NOW_DB`, `KNOW_NOW_API_KEY`, `LITERTLM_LIB`, `LITERTLM_MODEL`, `LITERTLM_EMBED_MODEL`.

## HTTP API Endpoints

| Endpoint | Purpose |
| :--- | :--- |
| `GET /healthz` | Liveness probe (unauthenticated) |
| `GET /readyz` | Readiness probe (`503` during initial sync, `200` once ready; unauthenticated) |
| `GET /api/status` | Loaded model capabilities, source/chunk counts, and collection summary |
| `GET /api/collections` | Collections and document/chunk counts |
| `GET /api/sources` | List indexed sources with collection, origin, and file path metadata |
| `POST /api/sources/upload` | Multipart upload (`.md`, text/code/logs, PNG/JPEG/WebP/GIF, WAV/MP3/FLAC/M4A) |
| `POST /api/sources/note` | Inline Markdown note ingestion |
| `POST /api/sources/upsert` | Idempotent JSON source push (`id`, `name`, `path`, `collection`, `content`/`content_base64`) |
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
