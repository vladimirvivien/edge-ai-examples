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
	"time"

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

	rep, err := svc.SyncDir(ctx, SyncSourceSpec{Path: workspace})
	if err != nil {
		t.Fatalf("SyncDir: %v", err)
	}
	if rep.Indexed != 3 {
		t.Fatalf("expected 3 synced sources, got %+v", rep)
	}

	// Indexing existing -dir files keeps originals in place on disk without duplicating files.
	audPath := filepath.Join(workspace, "memo.wav")
	if writeErr := os.WriteFile(audPath, []byte("RIFFFAKEWAVE"), 0o600); writeErr != nil {
		t.Fatalf("WriteFile audio: %v", writeErr)
	}
	audSrc, err := svc.IngestFile(ctx, audPath, IngestMeta{})
	if err != nil || audSrc.Kind != "audio" || audSrc.ChunkCount == 0 || audSrc.SourcePath != audPath || audSrc.Collection != filepath.Clean(workspace) {
		t.Fatalf("IngestFile audio unexpected: %+v err=%v", audSrc, err)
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

	// Deleting any source removes SQLite records without deleting user files on disk.
	if delErr := svc.DeleteSource(ctx, audSrc.ID); delErr != nil {
		t.Fatalf("DeleteSource audio file: %v", delErr)
	}
	if _, statErr := os.Stat(audPath); statErr != nil {
		t.Fatalf("expected audio file preserved on disk after DeleteSource: %v", statErr)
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
	pendDir := t.TempDir()
	notePath := filepath.Join(pendDir, "note.md")
	if writeErr := os.WriteFile(notePath, []byte("# Note\n\nThermal test."), 0o600); writeErr != nil {
		t.Fatalf("WriteFile note: %v", writeErr)
	}
	if _, ingErr := svc.IngestFile(ctx, notePath, IngestMeta{}); !errors.Is(ingErr, ErrModelsLoading) {
		t.Fatalf("expected ErrModelsLoading from IngestFile, got %v", ingErr)
	}
	if _, syncErr := svc.SyncDir(ctx, SyncSourceSpec{Path: pendDir}); !errors.Is(syncErr, ErrModelsLoading) {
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
	runbookPath := filepath.Join(pendDir, "runbook.md")
	if writeErr := os.WriteFile(runbookPath, []byte("# Runbook\n\nThermal throttling starts at 85C."), 0o600); writeErr != nil {
		t.Fatalf("WriteFile runbook: %v", writeErr)
	}
	if _, ingErr := svc.IngestFile(ctx, runbookPath, IngestMeta{}); ingErr != nil {
		t.Fatalf("IngestFile after embedder loaded: %v", ingErr)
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

func TestAddListRemoveSyncDirs(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	st, err := store.Open(filepath.Join(t.TempDir(), "dirs.db"))
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	t.Cleanup(func() {
		if closeErr := st.Close(); closeErr != nil {
			t.Errorf("store.Close: %v", closeErr)
		}
	})

	cfgDir := t.TempDir()
	uiDir := t.TempDir()
	uiFile := filepath.Join(uiDir, "ops-guide.md")
	if writeErr := os.WriteFile(uiFile, []byte("# Ops\n\nRestart thermal daemon if fan rpm drops."), 0o600); writeErr != nil {
		t.Fatalf("WriteFile uiFile: %v", writeErr)
	}

	svc := NewService(st, &fakeEmbedder{}, &fakeGenerator{},
		WithSyncSources([]SyncSourceSpec{{Path: cfgDir}}),
		WithSyncDefaults(4, 0, true),
	)
	t.Cleanup(func() { _ = svc.Close() })

	// Missing paths and regular files are rejected.
	if _, _, addErr := svc.AddSyncDir(ctx, filepath.Join(uiDir, "missing")); addErr == nil {
		t.Fatalf("expected error for missing directory")
	}
	if _, _, addErr := svc.AddSyncDir(ctx, uiFile); addErr == nil {
		t.Fatalf("expected error when adding regular file instead of directory")
	}

	info, started, err := svc.AddSyncDir(ctx, uiDir)
	if err != nil || !started || info.FromConfig || info.Path != filepath.Clean(uiDir) {
		t.Fatalf("AddSyncDir unexpected: info=%+v started=%v err=%v", info, started, err)
	}

	// Wait until background SyncDir finishes indexing uiFile.
	if waitErr := waitForSourcesCount(ctx, svc, 1); waitErr != nil {
		t.Fatalf("waitForSourcesCount: %v", waitErr)
	}

	cols, err := svc.ListCollections(ctx)
	if err != nil || len(cols) != 1 || cols[0].Name != filepath.Clean(uiDir) {
		t.Fatalf("expected directory path collection in ListCollections, got %+v err=%v", cols, err)
	}

	// Reopening Service loads persisted UI directories from SQLite.
	svc2 := NewService(st, &fakeEmbedder{}, &fakeGenerator{},
		WithSyncSources([]SyncSourceSpec{{Path: cfgDir}}),
	)
	t.Cleanup(func() { _ = svc2.Close() })
	dirs := svc2.ListSyncDirs()
	if len(dirs) != 2 || !dirs[0].FromConfig || dirs[1].FromConfig || dirs[1].Path != filepath.Clean(uiDir) {
		t.Fatalf("unexpected reopened ListSyncDirs: %+v", dirs)
	}

	// CLI/config dirs cannot be removed via RemoveSyncDir.
	if rmErr := svc2.RemoveSyncDir(ctx, cfgDir, true); !errors.Is(rmErr, ErrConfiguredSyncDir) {
		t.Fatalf("expected ErrConfiguredSyncDir removing CLI dir, got %v", rmErr)
	}

	// Removing UI dir with prune=true clears SQLite records while keeping the file on disk.
	if rmErr := svc2.RemoveSyncDir(ctx, uiDir, true); rmErr != nil {
		t.Fatalf("RemoveSyncDir uiDir: %v", rmErr)
	}
	sources, err := svc2.ListSources(ctx)
	if err != nil || len(sources) != 0 {
		t.Fatalf("expected sources pruned after RemoveSyncDir, got %+v err=%v", sources, err)
	}
	if _, statErr := os.Stat(uiFile); statErr != nil {
		t.Fatalf("expected disk file preserved after RemoveSyncDir: %v", statErr)
	}
}

func waitForSourcesCount(ctx context.Context, svc *Service, want int) error {
	for range 200 {
		st, err := svc.Status(ctx)
		if err == nil && !st.Indexing.Active && st.Stats.Sources >= want {
			return nil
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		default:
		}
		time.Sleep(10 * time.Millisecond)
	}
	return fmt.Errorf("timed out waiting for %d indexed sources", want)
}
