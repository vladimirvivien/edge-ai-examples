// Package engine defines pure-Go interfaces for embeddings, streaming multimodal
// generation, audio transcription, and prompt construction, backed by litertlm-go.
package engine

import (
	"context"
	"encoding/json"
	"errors"
)

// ErrBusy indicates that the bounded per-model inference queue is full.
var ErrBusy = errors.New("engine: inference queue is full")

// ModelSummary describes the loaded runtime model and supported modalities.
type ModelSummary struct {
	Name                    string   `json:"name"`
	Path                    string   `json:"path,omitempty"`
	Backend                 string   `json:"backend"`
	Modalities              []string `json:"modalities,omitempty"`
	SupportsThinking        bool     `json:"supports_thinking"`
	SupportsFunctionCalling bool     `json:"supports_function_calling"`
	MaxContextTokens        int      `json:"max_context_tokens,omitempty"`
	EmbeddingDimension      int      `json:"embedding_dimension,omitempty"`
	VisionBudgets           []int    `json:"vision_budgets,omitempty"`
}

// ImageInput carries raw encoded image bytes for multimodal prompting.
type ImageInput struct {
	Name string
	MIME string
	Data []byte
}

// ToolHandler describes a tool handler invoked during agentic lookup turns.
type ToolHandler func(ctx context.Context, query string, sourceID string, topK int) (ToolOutput, error)

// AgentTool declares a Go tool exposed to the LLM during agentic mode.
type AgentTool struct {
	Name        string
	Description string
	Kind        string // "search", "read", or "list"
}

// ToolOutput carries serialized tool text returned to the model alongside any
// retrieved hits discovered during the tool call.
type ToolOutput struct {
	Text string `json:"text"`
}

// StreamEvent represents one incremental event emitted during streaming execution.
type StreamEvent struct {
	Type        string     `json:"type"` // "evidence", "tool_call", "tool_result", "token", "done", "error"
	Text        string     `json:"text,omitempty"`
	ToolName    string     `json:"tool_name,omitempty"`
	ToolArgs    string     `json:"tool_args,omitempty"`
	ToolSummary string     `json:"tool_summary,omitempty"`
	Payload     any        `json:"payload,omitempty"`
	Telemetry   *Telemetry `json:"telemetry,omitempty"`
	Citations   []string   `json:"citations,omitempty"`
	Error       string     `json:"error,omitempty"`
}

// Telemetry records token and timing metrics captured from LiteRT-LM.
type Telemetry struct {
	DurationMs       int64   `json:"duration_ms"`
	TokenCount       int     `json:"token_count"`
	TimeToFirstMs    int64   `json:"time_to_first_token_ms"`
	PrefillTokens    int     `json:"prefill_tokens"`
	DecodeTokens     int     `json:"decode_tokens"`
	PrefillTokPerSec float64 `json:"prefill_tok_per_sec"`
	DecodeTokPerSec  float64 `json:"decode_tok_per_sec"`
}

// GenerateRequest configures a single streaming grounded or agentic generation turn.
type GenerateRequest struct {
	SystemPrompt      string
	Prompt            string
	Images            []ImageInput
	Thinking          bool
	ThinkingBudget    int
	VisualTokenBudget int
	MaxOutputTokens   int
	EnableTools       bool
	SearchTool        func(ctx context.Context, query string, topK int) (string, error)
	ReadTool          func(ctx context.Context, sourceID string) (string, error)
	ListTool          func(ctx context.Context) (string, error)
}

// GenerateResult summarizes the completed generation turn.
type GenerateResult struct {
	Text      string    `json:"text"`
	Citations []string  `json:"citations,omitempty"`
	Telemetry Telemetry `json:"telemetry"`
}

// Embedder computes dense vector embeddings for text and images.
type Embedder interface {
	EmbedText(ctx context.Context, text string, dim int) ([]float32, error)
	EmbedBatch(ctx context.Context, texts []string) ([][]float32, error)
	EmbedImage(ctx context.Context, data []byte, mime string) ([]float32, error)
	EmbedImages(ctx context.Context, imgs []ImageInput) ([]float32, error)
	Capabilities() ModelSummary
	Close() error
}

// Generator streams grounded text/multimodal replies and transcribes audio.
type Generator interface {
	GenerateStream(ctx context.Context, req GenerateRequest, emit func(StreamEvent)) (GenerateResult, error)
	TranscribeAudio(ctx context.Context, data []byte, mime string) (string, error)
	Capabilities() ModelSummary
	Close() error
}

// FormatArgs marshals tool arguments concisely for stream trace pills.
func FormatArgs(v any) string {
	b, err := json.Marshal(v)
	if err != nil {
		return "{}"
	}
	return string(b)
}
