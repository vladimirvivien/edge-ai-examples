package kb

import (
	"context"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/vladimirvivien/edge-ai-examples/llm/know-now/internal/engine"
	"github.com/vladimirvivien/edge-ai-examples/llm/know-now/internal/store"
)

type fakeEmbedder struct{}

func (f *fakeEmbedder) Capabilities() engine.ModelSummary {
	return engine.ModelSummary{
		Name:               "fake-embed.litertlm",
		Backend:            "cpu",
		Modalities:         []string{"Text", "Vision"},
		EmbeddingDimension: 4,
	}
}

func (f *fakeEmbedder) Close() error { return nil }

func (f *fakeEmbedder) EmbedText(_ context.Context, text string, _ int) ([]float32, error) {
	return deterministicVec(text), nil
}

func (f *fakeEmbedder) EmbedBatch(_ context.Context, texts []string) ([][]float32, error) {
	out := make([][]float32, len(texts))
	for i, t := range texts {
		out[i] = deterministicVec(t)
	}
	return out, nil
}

func (f *fakeEmbedder) EmbedImage(_ context.Context, data []byte, _ string) ([]float32, error) {
	return []float32{0.1, 0.2, 0.9, float32(len(data)%7) * 0.01}, nil
}

func deterministicVec(text string) []float32 {
	low := strings.ToLower(text)
	v := []float32{0.1, 0.1, 0.1, 0.1}
	if strings.Contains(low, "thermal") || strings.Contains(low, "85c") || strings.Contains(low, "throttle") {
		v[0] = 0.95
	}
	if strings.Contains(low, "architecture") || strings.Contains(low, "diagram") || strings.Contains(low, "kestrel") {
		v[2] = 0.95
	}
	if strings.Contains(low, "voice") || strings.Contains(low, "audio") || strings.Contains(low, "fan") {
		v[3] = 0.95
	}
	return v
}

type fakeGenerator struct {
	mu       sync.Mutex
	requests []engine.GenerateRequest
}

func (f *fakeGenerator) Capabilities() engine.ModelSummary {
	return engine.ModelSummary{
		Name:                    "fake-gemma4.litertlm",
		Backend:                 "cpu",
		Modalities:              []string{"Text", "Vision", "Audio"},
		SupportsThinking:        true,
		SupportsFunctionCalling: true,
		MaxContextTokens:        8192,
		VisionBudgets:           []int{70, 280, 560},
	}
}

func (f *fakeGenerator) Close() error { return nil }

func (f *fakeGenerator) TranscribeAudio(_ context.Context, _ []byte, _ string) (string, error) {
	return "Check fan tachometer on rooftop unit seven when junction hits 78C.", nil
}

func (f *fakeGenerator) GenerateStream(ctx context.Context, req engine.GenerateRequest, emit func(engine.StreamEvent)) (engine.GenerateResult, error) {
	f.mu.Lock()
	f.requests = append(f.requests, req)
	f.mu.Unlock()

	if req.EnableTools && req.SearchTool != nil {
		if emit != nil {
			emit(engine.StreamEvent{
				Type:     "tool_call",
				ToolName: "search_knowledge",
				ToolArgs: `{"query":"thermal throttle","top_k":4}`,
			})
		}
		res, err := req.SearchTool(ctx, "thermal throttle", 4)
		if err != nil {
			return engine.GenerateResult{}, err
		}
		if emit != nil {
			emit(engine.StreamEvent{
				Type:        "tool_result",
				ToolName:    "search_knowledge",
				ToolSummary: res,
			})
		}
	}

	reply := "Thermal throttling begins at 85C [1]."
	if req.Thinking {
		reply = "Reasoned analysis: thermal throttling triggers at 85C [1] and recovers below 80C [2]."
	}
	for _, tok := range strings.SplitAfter(reply, " ") {
		if emit != nil {
			emit(engine.StreamEvent{Type: "token", Text: tok})
		}
	}

	return engine.GenerateResult{
		Text:      reply,
		Citations: engine.ExtractCitations(reply),
		Telemetry: engine.Telemetry{
			DurationMs:       42,
			TokenCount:       128,
			TimeToFirstMs:    12,
			PrefillTokens:    96,
			DecodeTokens:     32,
			PrefillTokPerSec: 180.5,
			DecodeTokPerSec:  24.2,
		},
	}, nil
}

func newTestService(t *testing.T) (*Service, *fakeGenerator) {
	t.Helper()
	st, err := store.Open(filepath.Join(t.TempDir(), "rag.db"))
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	t.Cleanup(func() {
		if closeErr := st.Close(); closeErr != nil {
			t.Errorf("store.Close: %v", closeErr)
		}
	})
	gen := &fakeGenerator{}
	return NewService(st, &fakeEmbedder{}, gen), gen
}

func TestLoadSamplesAndMultimodalAsk(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	svc, gen := newTestService(t)

	loaded, err := svc.LoadSamples(ctx)
	if err != nil {
		t.Fatalf("LoadSamples: %v", err)
	}
	if len(loaded) != 6 {
		t.Fatalf("expected 6 sample sources, got %d", len(loaded))
	}

	// Second call is idempotent.
	loaded2, err := svc.LoadSamples(ctx)
	if err != nil || len(loaded2) != 6 {
		t.Fatalf("idempotent LoadSamples failed: len=%d err=%v", len(loaded2), err)
	}

	// Audio ingest transcribes and indexes transcript.
	audSrc, err := svc.IngestAudio(ctx, "", "memo.wav", "audio/wav", []byte("RIFFFAKEWAVE"))
	if err != nil || audSrc.Kind != "audio" || audSrc.ChunkCount == 0 {
		t.Fatalf("IngestAudio unexpected: %+v err=%v", audSrc, err)
	}

	// Hybrid Ask should match text + architecture diagram image.
	var events []engine.StreamEvent
	res, err := svc.AskStream(ctx, AskRequest{
		Question: "Explain the Kestrel architecture diagram and thermal threshold",
		Mode:     "hybrid",
		TopK:     6,
	}, func(ev engine.StreamEvent) {
		events = append(events, ev)
	})
	if err != nil {
		t.Fatalf("AskStream hybrid failed: %v", err)
	}
	if res.Mode != "hybrid" || len(res.Hits) == 0 || len(res.Citations) == 0 {
		t.Fatalf("unexpected AskResult: %+v", res)
	}

	hasDiagram := false
	for _, img := range gen.requests[len(gen.requests)-1].Images {
		if strings.Contains(img.Name, ".png") {
			hasDiagram = true
		}
	}
	if !hasDiagram {
		t.Fatalf("expected hybrid prompt to attach matched diagram PNG")
	}

	// Agentic Ask runs tools and populates evidence.
	agentRes, err := svc.AskStream(ctx, AskRequest{
		Question: "When does thermal throttle happen?",
		Mode:     "agentic",
	}, nil)
	if err != nil {
		t.Fatalf("AskStream agentic failed: %v", err)
	}
	if agentRes.Mode != "agentic" || len(agentRes.Hits) == 0 {
		t.Fatalf("expected agentic tool search to collect hits, got %+v", agentRes)
	}

	// CompareStream runs both fast and thinking lanes.
	var lanes []string
	err = svc.CompareStream(ctx, AskRequest{
		Question: "When does thermal throttling start?",
	}, func(ev CompareEvent) {
		if ev.Type == "done" {
			lanes = append(lanes, ev.Lane)
		}
	})
	if err != nil {
		t.Fatalf("CompareStream failed: %v", err)
	}
	if len(lanes) != 2 || lanes[0] != "fast" || lanes[1] != "thinking" {
		t.Fatalf("unexpected compare done lanes: %v", lanes)
	}
}
