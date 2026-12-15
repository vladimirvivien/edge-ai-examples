package server

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"log/slog"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vladimirvivien/edge-ai-examples/llm/know-now/internal/engine"
	"github.com/vladimirvivien/edge-ai-examples/llm/know-now/internal/kb"
	"github.com/vladimirvivien/edge-ai-examples/llm/know-now/internal/store"
)

type stubEmbedder struct {
	err error
}

func (s *stubEmbedder) Capabilities() engine.ModelSummary {
	return engine.ModelSummary{Name: "stub-embed", Backend: "cpu", Modalities: []string{"Text", "Vision"}}
}
func (s *stubEmbedder) Close() error { return nil }
func (s *stubEmbedder) EmbedText(_ context.Context, _ string, _ int) ([]float32, error) {
	if s.err != nil {
		return nil, s.err
	}
	return []float32{0.8, 0.2, 0.1, 0}, nil
}
func (s *stubEmbedder) EmbedBatch(_ context.Context, texts []string) ([][]float32, error) {
	if s.err != nil {
		return nil, s.err
	}
	out := make([][]float32, len(texts))
	for i := range texts {
		out[i] = []float32{0.8, 0.2, 0.1, 0}
	}
	return out, nil
}
func (s *stubEmbedder) EmbedImage(_ context.Context, _ []byte, _ string) ([]float32, error) {
	if s.err != nil {
		return nil, s.err
	}
	return []float32{0.1, 0.2, 0.9, 0}, nil
}

type stubGenerator struct{}

func (s *stubGenerator) Capabilities() engine.ModelSummary {
	return engine.ModelSummary{
		Name:             "stub-gemma4",
		Backend:          "cpu",
		Modalities:       []string{"Text", "Vision", "Audio"},
		SupportsThinking: true,
	}
}
func (s *stubGenerator) Close() error { return nil }
func (s *stubGenerator) TranscribeAudio(_ context.Context, _ []byte, _ string) (string, error) {
	return "Stub transcribed audio memo.", nil
}
func (s *stubGenerator) GenerateStream(ctx context.Context, req engine.GenerateRequest, emit func(engine.StreamEvent)) (engine.GenerateResult, error) {
	if req.EnableTools && req.SearchTool != nil {
		res, err := req.SearchTool(ctx, "throttling", 3)
		if err != nil {
			return engine.GenerateResult{}, err
		}
		if emit != nil {
			emit(engine.StreamEvent{Type: "tool_call", ToolName: "search_knowledge", ToolArgs: `{"query":"throttling"}`})
			emit(engine.StreamEvent{Type: "tool_result", ToolName: "search_knowledge", ToolSummary: res})
		}
	}
	answer := "Answer grounded in [1]."
	if emit != nil {
		emit(engine.StreamEvent{Type: "token", Text: answer})
	}
	return engine.GenerateResult{
		Text:      answer,
		Citations: []string{"[1]"},
		Telemetry: engine.Telemetry{DurationMs: 15, TokenCount: 64, DecodeTokPerSec: 30},
	}, nil
}

func newTestServer(t *testing.T) *httptest.Server {
	t.Helper()
	return newTestServerWith(t, true, Options{}, nil)
}

func newTestServerWith(t *testing.T, withLLM bool, opts Options, kbOpts []kb.ServiceOption) *httptest.Server {
	t.Helper()
	st, err := store.Open(filepath.Join(t.TempDir(), "server.db"))
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	t.Cleanup(func() {
		if closeErr := st.Close(); closeErr != nil {
			t.Errorf("store.Close: %v", closeErr)
		}
	})
	var gen engine.Generator
	if withLLM {
		gen = &stubGenerator{}
	}
	svc := kb.NewService(st, &stubEmbedder{}, gen, kbOpts...)
	srv, err := NewWithOptions(svc, opts)
	if err != nil {
		t.Fatalf("server.NewWithOptions: %v", err)
	}
	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(ts.Close)
	return ts
}

func TestServerRoutesAndSSE(t *testing.T) {
	t.Parallel()
	ts := newTestServer(t)

	// Index HTML & static assets load offline without external CDNs.
	resp, err := http.Get(ts.URL + "/")
	if err != nil {
		t.Fatalf("GET /: %v", err)
	}
	htmlBytes, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK || !strings.Contains(string(htmlBytes), "know-now") {
		t.Fatalf("unexpected index response: status=%d", resp.StatusCode)
	}
	if strings.Contains(string(htmlBytes), "https://") || strings.Contains(string(htmlBytes), "http://") {
		t.Fatalf("embedded UI must not reference external CDN URLs")
	}

	// Load bundled samples.
	resp, err = http.Post(ts.URL+"/api/samples/load", "application/json", nil)
	if err != nil {
		t.Fatalf("POST /api/samples/load: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("load samples status=%d", resp.StatusCode)
	}

	// Upload note via multipart upload.
	var mp bytes.Buffer
	mw := multipart.NewWriter(&mp)
	fw, err := mw.CreateFormFile("file", "custom.md")
	if err != nil {
		t.Fatalf("CreateFormFile: %v", err)
	}
	_, _ = fw.Write([]byte("# Custom\n\nCustom edge note content."))
	_ = mw.WriteField("collection", "field")
	_ = mw.Close()

	resp, err = http.Post(ts.URL+"/api/sources/upload", mw.FormDataContentType(), &mp)
	if err != nil {
		t.Fatalf("POST /api/sources/upload: %v", err)
	}
	var upPayload struct {
		Source store.SourceSummary `json:"source"`
	}
	_ = json.NewDecoder(resp.Body).Decode(&upPayload)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusCreated || upPayload.Source.Name != "custom.md" || upPayload.Source.Collection != "field" {
		t.Fatalf("unexpected upload response: status=%d payload=%+v", resp.StatusCode, upPayload)
	}

	// Upsert direct JSON API source & inspect collections.
	resp, err = http.Post(ts.URL+"/api/sources/upsert", "application/json", strings.NewReader(`{
		"name": "alert.md",
		"path": "infra/alert.md",
		"collection": "ops",
		"content": "# Alert\n\nDirect API pushed alert note."
	}`))
	if err != nil {
		t.Fatalf("POST /api/sources/upsert: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusCreated {
		t.Fatalf("upsert status=%d", resp.StatusCode)
	}

	resp, err = http.Get(ts.URL + "/api/collections")
	if err != nil {
		t.Fatalf("GET /api/collections: %v", err)
	}
	colsBody, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK || !strings.Contains(string(colsBody), `"ops"`) || !strings.Contains(string(colsBody), `"field"`) {
		t.Fatalf("unexpected collections response: status=%d body=%q", resp.StatusCode, string(colsBody))
	}

	// Raw endpoint returns uploaded bytes.
	resp, err = http.Get(ts.URL + "/api/sources/" + upPayload.Source.ID + "/raw")
	if err != nil {
		t.Fatalf("GET raw: %v", err)
	}
	rawBody, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK || !strings.Contains(string(rawBody), "Custom edge note") {
		t.Fatalf("unexpected raw response: status=%d body=%q", resp.StatusCode, string(rawBody))
	}

	// Collection-scoped hybrid search endpoint.
	resp, err = http.Post(ts.URL+"/api/search", "application/json", strings.NewReader(`{"query":"alert","collections":["ops"],"top_k":3}`))
	if err != nil {
		t.Fatalf("POST /api/search: %v", err)
	}
	searchBody, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK || !strings.Contains(string(searchBody), "alert.md") {
		t.Fatalf("search unexpected: status=%d body=%q", resp.StatusCode, string(searchBody))
	}

	// Hybrid & Agentic SSE chat endpoints.
	for _, body := range []string{
		`{"question":"When does thermal throttling start?","mode":"hybrid"}`,
		`{"question":"When does thermal throttling start?","mode":"agentic"}`,
	} {
		resp, err = http.Post(ts.URL+"/api/chat", "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatalf("POST /api/chat: %v", err)
		}
		sseBytes, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusOK || !strings.Contains(string(sseBytes), "event: done") {
			t.Fatalf("unexpected chat SSE response: status=%d body=%q", resp.StatusCode, string(sseBytes))
		}
	}

	// Compare SSE endpoint emits both fast and thinking lanes.
	resp, err = http.Post(ts.URL+"/api/compare", "application/json", strings.NewReader(`{"question":"Explain thermal throttling"}`))
	if err != nil {
		t.Fatalf("POST /api/compare: %v", err)
	}
	cmpBytes, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK ||
		!strings.Contains(string(cmpBytes), `"lane":"fast"`) ||
		!strings.Contains(string(cmpBytes), `"lane":"thinking"`) {
		t.Fatalf("unexpected compare SSE body: %q", string(cmpBytes))
	}
}

func TestServiceModeAuthProbesSyncAndNoLLM(t *testing.T) {
	t.Parallel()

	syncDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(syncDir, "ops-note.md"), []byte("# Ops\n\nPrimary failover runbook."), 0o600); err != nil {
		t.Fatalf("WriteFile sync: %v", err)
	}

	var ready atomic.Bool
	logger := slog.New(slog.NewTextHandler(io.Discard, nil))
	ts := newTestServerWith(t, false, Options{
		Headless:       true,
		APIKey:         "top-secret",
		RequestTimeout: 30 * time.Second,
		Logger:         logger,
		Ready:          ready.Load,
	}, []kb.ServiceOption{
		kb.WithSyncSources([]kb.SyncSourceSpec{{
			Path:       syncDir,
			Collection: "infra",
			MaxDepth:   2,
		}}),
	})

	// Headless disables static UI routes.
	resp, err := http.Get(ts.URL + "/")
	if err != nil {
		t.Fatalf("GET / headless: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound {
		t.Fatalf("expected 404 on / in headless mode, got %d", resp.StatusCode)
	}

	// Probes stay open even when APIKey is configured.
	resp, err = http.Get(ts.URL + "/healthz")
	if err != nil {
		t.Fatalf("GET /healthz: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("/healthz status=%d", resp.StatusCode)
	}

	resp, err = http.Get(ts.URL + "/readyz")
	if err != nil {
		t.Fatalf("GET /readyz warming: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("expected 503 while warming, got %d", resp.StatusCode)
	}

	ready.Store(true)
	resp, err = http.Get(ts.URL + "/readyz")
	if err != nil {
		t.Fatalf("GET /readyz ready: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 when ready, got %d", resp.StatusCode)
	}

	// API routes enforce auth.
	resp, err = http.Get(ts.URL + "/api/status")
	if err != nil {
		t.Fatalf("GET /api/status unauth: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("expected 401 without API key, got %d", resp.StatusCode)
	}

	reqSync, _ := http.NewRequest(http.MethodPost, ts.URL+"/api/sync", nil)
	reqSync.Header.Set("Authorization", "Bearer top-secret")
	resp, err = http.DefaultClient.Do(reqSync)
	if err != nil {
		t.Fatalf("POST /api/sync auth: %v", err)
	}
	syncBody, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK || !strings.Contains(string(syncBody), `"indexed":1`) {
		t.Fatalf("sync response unexpected: status=%d body=%q", resp.StatusCode, string(syncBody))
	}

	// Search works in -no-llm mode while chat returns 503 Service Unavailable.
	reqSearch, _ := http.NewRequest(http.MethodPost, ts.URL+"/api/search", strings.NewReader(`{"query":"failover"}`))
	reqSearch.Header.Set("X-API-Key", "top-secret")
	reqSearch.Header.Set("Content-Type", "application/json")
	resp, err = http.DefaultClient.Do(reqSearch)
	if err != nil {
		t.Fatalf("POST /api/search: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 on search in -no-llm mode, got %d", resp.StatusCode)
	}

	reqChat, _ := http.NewRequest(http.MethodPost, ts.URL+"/api/chat", strings.NewReader(`{"question":"failover"}`))
	reqChat.Header.Set("X-API-Key", "top-secret")
	reqChat.Header.Set("Content-Type", "application/json")
	resp, err = http.DefaultClient.Do(reqChat)
	if err != nil {
		t.Fatalf("POST /api/chat no-llm: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("expected 503 on /api/chat in -no-llm mode, got %d", resp.StatusCode)
	}
}

func TestServerBusyMaps429(t *testing.T) {
	t.Parallel()
	st, err := store.Open(filepath.Join(t.TempDir(), "busy.db"))
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	t.Cleanup(func() { _ = st.Close() })

	svc := kb.NewService(st, &stubEmbedder{err: engine.ErrBusy}, nil)
	srv, err := New(svc)
	if err != nil {
		t.Fatalf("server.New: %v", err)
	}
	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(ts.Close)

	resp, err := http.Post(ts.URL+"/api/search", "application/json", strings.NewReader(`{"query":"test"}`))
	if err != nil {
		t.Fatalf("POST /api/search busy: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusTooManyRequests || resp.Header.Get("Retry-After") != "2" {
		t.Fatalf("expected 429 with Retry-After=2, got status=%d retry=%q", resp.StatusCode, resp.Header.Get("Retry-After"))
	}
}
