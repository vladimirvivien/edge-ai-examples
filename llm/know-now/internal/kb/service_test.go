package kb

import (
	"context"
	"errors"
	"fmt"
	"os"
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

func (f *fakeEmbedder) EmbedImages(_ context.Context, imgs []engine.ImageInput) ([]float32, error) {
	if len(imgs) == 0 {
		return nil, fmt.Errorf("fakeEmbedder: empty images")
	}
	return []float32{0.1, 0.2, 0.9, float32(len(imgs)%7) * 0.01}, nil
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

func TestMultimodalIngestAndAsk(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	svc, gen := newTestService(t)

	workspace := t.TempDir()
	docPath := filepath.Join(workspace, "thermal-runbook.md")
	postPath := filepath.Join(workspace, "postmortem.md")
	diagPath := filepath.Join(workspace, "architecture.png")
	if err := os.WriteFile(docPath, []byte("# Thermal Envelope\n\nThermal throttling triggers at 85C junction temperature."), 0o600); err != nil {
		t.Fatalf("WriteFile doc: %v", err)
	}
	if err := os.WriteFile(postPath, []byte("# September Outage\n\nPeak junction reached 92C cutoff."), 0o600); err != nil {
		t.Fatalf("WriteFile postmortem: %v", err)
	}
	if err := os.WriteFile(diagPath, []byte("\x89PNGFAKEARCHITECTURE"), 0o600); err != nil {
		t.Fatalf("WriteFile diagram: %v", err)
	}

	rep, err := svc.SyncDir(ctx, SyncSourceSpec{Path: workspace, Collection: "ops"})
	if err != nil {
		t.Fatalf("SyncDir: %v", err)
	}
	if rep.Indexed != 3 {
		t.Fatalf("expected 3 synced sources, got %+v", rep)
	}

	// Indexing existing -dir files must NOT duplicate them into <db>.files/.
	if _, statErr := os.Stat(svc.FilesDir()); !errors.Is(statErr, os.ErrNotExist) {
		t.Fatalf("expected no managed files dir for -dir-only sync, got err=%v", statErr)
	}

	// Uploaded audio persists to <db>.files/ and transcribes via Gemma 4.
	audSrc, err := svc.IngestAudio(ctx, "", "memo.wav", "audio/wav", []byte("RIFFFAKEWAVE"))
	if err != nil || audSrc.Kind != "audio" || audSrc.ChunkCount == 0 || audSrc.SourcePath == "" {
		t.Fatalf("IngestAudio unexpected: %+v err=%v", audSrc, err)
	}
	if _, statErr := os.Stat(audSrc.SourcePath); statErr != nil {
		t.Fatalf("expected managed audio file on disk at %q: %v", audSrc.SourcePath, statErr)
	}

	// Hybrid Ask reads matched PNG diagram directly from source_path on disk.
	var events []engine.StreamEvent
	res, err := svc.AskStream(ctx, AskRequest{
		Question: "Explain the architecture diagram and thermal throttling threshold",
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
		t.Fatalf("expected hybrid prompt to attach matched diagram PNG from source_path")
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

	// Deleting an uploaded source removes its managed copy; deleting a -dir source leaves the user file intact.
	if delErr := svc.DeleteSource(ctx, audSrc.ID); delErr != nil {
		t.Fatalf("DeleteSource upload: %v", delErr)
	}
	if _, statErr := os.Stat(audSrc.SourcePath); !errors.Is(statErr, os.ErrNotExist) {
		t.Fatalf("expected managed upload file deleted, got err=%v", statErr)
	}
	docSrc, err := svc.store.GetSourceByPath(ctx, docPath)
	if err != nil {
		t.Fatalf("GetSourceByPath doc: %v", err)
	}
	if delErr := svc.DeleteSource(ctx, docSrc.ID); delErr != nil {
		t.Fatalf("DeleteSource dir file: %v", delErr)
	}
	if _, statErr := os.Stat(docPath); statErr != nil {
		t.Fatalf("expected -dir file preserved on disk after DeleteSource: %v", statErr)
	}
}

func TestPendingModelsLifecycle(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	st, err := store.Open(filepath.Join(t.TempDir(), "pending.db"))
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	t.Cleanup(func() {
		if closeErr := st.Close(); closeErr != nil {
			t.Errorf("store.Close: %v", closeErr)
		}
	})

	svc := NewService(st, nil, nil, WithPendingModels(true))

	st0, err := svc.Status(ctx)
	if err != nil {
		t.Fatalf("Status initial: %v", err)
	}
	if !st0.LLMEnabled || !st0.Models.Loading || st0.Models.EmbedderReady || st0.Models.LLMReady ||
		st0.Embedder.Name != "loading" || st0.LLM.Name != "loading" {
		t.Fatalf("unexpected pending Status: %+v", st0)
	}

	if checkErr := svc.CheckChatReady(); !errors.Is(checkErr, ErrModelsLoading) {
		t.Fatalf("expected ErrModelsLoading from CheckChatReady, got %v", checkErr)
	}
	if _, askErr := svc.AskStream(ctx, AskRequest{Question: "thermal?"}, nil); !errors.Is(askErr, ErrModelsLoading) {
		t.Fatalf("expected ErrModelsLoading from AskStream, got %v", askErr)
	}
	if cmpErr := svc.CompareStream(ctx, AskRequest{Question: "thermal?"}, nil); !errors.Is(cmpErr, ErrModelsLoading) {
		t.Fatalf("expected ErrModelsLoading from CompareStream, got %v", cmpErr)
	}
	if _, searchErr := svc.Search(ctx, SearchRequest{Query: "thermal"}); !errors.Is(searchErr, ErrModelsLoading) {
		t.Fatalf("expected ErrModelsLoading from vector Search, got %v", searchErr)
	}
	if _, ingErr := svc.IngestText(ctx, "", "note.md", "text/markdown", "# Note\n\nThermal test."); !errors.Is(ingErr, ErrModelsLoading) {
		t.Fatalf("expected ErrModelsLoading from IngestText, got %v", ingErr)
	}
	if _, syncErr := svc.SyncDir(ctx, SyncSourceSpec{Path: t.TempDir()}); !errors.Is(syncErr, ErrModelsLoading) {
		t.Fatalf("expected ErrModelsLoading from SyncDir, got %v", syncErr)
	}

	// Pure lexical search (alpha=0) still works while models load.
	alphaZero := 0.0
	if _, lexErr := svc.Search(ctx, SearchRequest{Query: "thermal", Alpha: &alphaZero}); lexErr != nil {
		t.Fatalf("expected alpha=0 lexical search to succeed while models load, got %v", lexErr)
	}

	// Load embedder first: ingestion works while CheckChatReady still waits on LLM.
	svc.SetModelStatus("loading_embedder", "Loading EmbeddingGemma 2...")
	svc.SetEmbedder(&fakeEmbedder{})
	if _, ingErr := svc.IngestText(ctx, "", "runbook.md", "text/markdown", "# Runbook\n\nThermal throttling starts at 85C."); ingErr != nil {
		t.Fatalf("IngestText after embedder loaded: %v", ingErr)
	}
	if checkErr := svc.CheckChatReady(); !errors.Is(checkErr, ErrModelsLoading) {
		t.Fatalf("expected ErrModelsLoading while only embedder ready, got %v", checkErr)
	}

	// Load generative model and mark ready.
	svc.SetModelStatus("loading_llm", "Loading Gemma 4...")
	svc.SetGenerator(&fakeGenerator{})
	svc.SetModelsReady()

	stReady, err := svc.Status(ctx)
	if err != nil {
		t.Fatalf("Status ready: %v", err)
	}
	if stReady.Models.Loading || stReady.Models.Phase != "ready" || !stReady.Models.EmbedderReady || !stReady.Models.LLMReady {
		t.Fatalf("unexpected ready Status: %+v", stReady)
	}
	if checkErr := svc.CheckChatReady(); checkErr != nil {
		t.Fatalf("CheckChatReady after models ready: %v", checkErr)
	}
	res, err := svc.AskStream(ctx, AskRequest{Question: "When does thermal throttling start?"}, nil)
	if err != nil || len(res.Hits) == 0 {
		t.Fatalf("AskStream after models ready: res=%+v err=%v", res, err)
	}

	// Verify model setup failure surface.
	svcErr := NewService(st, nil, nil, WithPendingModels(true))
	svcErr.SetModelsError(errors.New("download timeout"))
	stFail, err := svcErr.Status(ctx)
	if err != nil {
		t.Fatalf("Status error: %v", err)
	}
	if stFail.Models.Loading || stFail.Models.Phase != "error" || stFail.Embedder.Name != "unavailable" || stFail.LLM.Name != "unavailable" {
		t.Fatalf("unexpected failed Status: %+v", stFail)
	}
	if checkErr := svcErr.CheckChatReady(); !errors.Is(checkErr, ErrModelsFailed) {
		t.Fatalf("expected ErrModelsFailed from CheckChatReady, got %v", checkErr)
	}
}
