package server

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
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
func (s *stubEmbedder) EmbedImages(ctx context.Context, imgs []engine.ImageInput) ([]float32, error) {
	if len(imgs) == 0 {
		return s.EmbedImage(ctx, nil, "")
	}
	return s.EmbedImage(ctx, imgs[0].Data, imgs[0].MIME)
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
	t.Cleanup(func() { _ = svc.Close() })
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
	if !strings.Contains(string(htmlBytes), "pillIndexing") || !strings.Contains(string(htmlBytes), "indexingBanner") {
		t.Fatalf("embedded UI missing indexing progress elements")
	}
	if !strings.Contains(string(htmlBytes), "dirForm") || !strings.Contains(string(htmlBytes), "dirPathInput") ||
		strings.Contains(string(htmlBytes), "dropzone") || strings.Contains(string(htmlBytes), "dirCollectionInput") {
		t.Fatalf("embedded UI should use folder-only local folder controls")
	}

	// Status endpoint exposes idle indexing progress metadata.
	resp, err = http.Get(ts.URL + "/api/status")
	if err != nil {
		t.Fatalf("GET /api/status: %v", err)
	}
	var stPayload kb.Status
	decErr := json.NewDecoder(resp.Body).Decode(&stPayload)
	_ = resp.Body.Close()
	if decErr != nil || resp.StatusCode != http.StatusOK || stPayload.Indexing.Active {
		t.Fatalf("unexpected /api/status response: status=%d err=%v payload=%+v", resp.StatusCode, decErr, stPayload)
	}

	// Upload route is removed.
	resp, err = http.Post(ts.URL+"/api/sources/upload", "application/json", strings.NewReader(`{}`))
	if err != nil {
		t.Fatalf("POST removed upload route: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound && resp.StatusCode != http.StatusMethodNotAllowed {
		t.Fatalf("expected 404/405 for removed upload route, got %d", resp.StatusCode)
	}

	// Reject nonexistent directory in POST /api/dirs.
	missingDir := filepath.Join(t.TempDir(), "does-not-exist")
	badReq, _ := json.Marshal(map[string]string{"path": missingDir})
	resp, err = http.Post(ts.URL+"/api/dirs", "application/json", strings.NewReader(string(badReq)))
	if err != nil {
		t.Fatalf("POST /api/dirs missing: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("expected 400 for missing directory, got %d", resp.StatusCode)
	}

	// Add two local folders via POST /api/dirs.
	fieldDir := t.TempDir()
	fieldFile := filepath.Join(fieldDir, "custom.md")
	if writeErr := os.WriteFile(fieldFile, []byte("# Custom\n\nCustom edge note content."), 0o600); writeErr != nil {
		t.Fatalf("WriteFile custom.md: %v", writeErr)
	}
	opsDir := t.TempDir()
	opsFile := filepath.Join(opsDir, "alert.md")
	if writeErr := os.WriteFile(opsFile, []byte("# Alert\n\nDirect folder indexed alert note."), 0o600); writeErr != nil {
		t.Fatalf("WriteFile alert.md: %v", writeErr)
	}

	for _, dir := range []string{fieldDir, opsDir} {
		payload, _ := json.Marshal(map[string]string{"path": dir})
		resp, err = http.Post(ts.URL+"/api/dirs", "application/json", strings.NewReader(string(payload)))
		if err != nil {
			t.Fatalf("POST /api/dirs %s: %v", dir, err)
		}
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusCreated {
			t.Fatalf("POST /api/dirs %s status=%d", dir, resp.StatusCode)
		}
	}

	// Poll /api/status briefly until background indexing completes for both folders.
	var customID string
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		resp, err = http.Get(ts.URL + "/api/status")
		if err == nil {
			var cur kb.Status
			_ = json.NewDecoder(resp.Body).Decode(&cur)
			_ = resp.Body.Close()
			if !cur.Indexing.Active && cur.Stats.Sources == 2 {
				break
			}
		}
		time.Sleep(20 * time.Millisecond)
	}

	resp, err = http.Get(ts.URL + "/api/dirs")
	if err != nil {
		t.Fatalf("GET /api/dirs: %v", err)
	}
	var dirsPayload struct {
		Dirs []kb.SyncDirInfo `json:"dirs"`
	}
	decErr = json.NewDecoder(resp.Body).Decode(&dirsPayload)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK || decErr != nil || len(dirsPayload.Dirs) != 2 {
		t.Fatalf("unexpected GET /api/dirs: status=%d err=%v payload=%+v", resp.StatusCode, decErr, dirsPayload)
	}
	gotDirs := map[string]bool{}
	for _, d := range dirsPayload.Dirs {
		gotDirs[d.Path] = true
	}
	if !gotDirs[filepath.Clean(fieldDir)] || !gotDirs[filepath.Clean(opsDir)] {
		t.Fatalf("GET /api/dirs missing added folders: %+v", dirsPayload.Dirs)
	}

	resp, err = http.Get(ts.URL + "/api/sources")
	if err != nil {
		t.Fatalf("GET /api/sources: %v", err)
	}
	var listPayload struct {
		Sources []store.SourceSummary `json:"sources"`
	}
	_ = json.NewDecoder(resp.Body).Decode(&listPayload)
	_ = resp.Body.Close()
	for _, s := range listPayload.Sources {
		if s.Name == "custom.md" {
			customID = s.ID
		}
	}
	if customID == "" {
		t.Fatalf("expected custom.md indexed from folder, got %+v", listPayload.Sources)
	}

	resp, err = http.Get(ts.URL + "/api/collections")
	if err != nil {
		t.Fatalf("GET /api/collections: %v", err)
	}
	var colsPayload struct {
		Collections []store.CollectionSummary `json:"collections"`
	}
	decErr = json.NewDecoder(resp.Body).Decode(&colsPayload)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK || decErr != nil || len(colsPayload.Collections) != 2 {
		t.Fatalf("unexpected collections response: status=%d err=%v payload=%+v", resp.StatusCode, decErr, colsPayload)
	}
	gotCols := map[string]bool{}
	for _, c := range colsPayload.Collections {
		gotCols[c.Name] = true
	}
	if !gotCols[filepath.Clean(fieldDir)] || !gotCols[filepath.Clean(opsDir)] {
		t.Fatalf("GET /api/collections missing folder paths: %+v", colsPayload.Collections)
	}

	// Raw endpoint serves disk file directly via http.ServeFile.
	resp, err = http.Get(ts.URL + "/api/sources/" + customID + "/raw")
	if err != nil {
		t.Fatalf("GET raw: %v", err)
	}
	rawBody, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK || !strings.Contains(string(rawBody), "Custom edge note") {
		t.Fatalf("unexpected raw response: status=%d body=%q", resp.StatusCode, string(rawBody))
	}

	// Directory-scoped hybrid search endpoint.
	searchReqBody, _ := json.Marshal(map[string]any{
		"query":       "note",
		"collections": []string{opsDir},
		"top_k":       3,
	})
	resp, err = http.Post(ts.URL+"/api/search", "application/json", strings.NewReader(string(searchReqBody)))
	if err != nil {
		t.Fatalf("POST /api/search: %v", err)
	}
	var searchResp struct {
		Hits []store.Hit `json:"hits"`
	}
	decErr = json.NewDecoder(resp.Body).Decode(&searchResp)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK || decErr != nil || len(searchResp.Hits) != 1 || searchResp.Hits[0].SourceName != "alert.md" {
		t.Fatalf("search unexpected: status=%d err=%v hits=%+v", resp.StatusCode, decErr, searchResp.Hits)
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

	// Removing a UI folder with prune=true cleans indexed records while keeping files on disk.
	reqRmDir, _ := http.NewRequest(http.MethodDelete, ts.URL+"/api/dirs?path="+url.QueryEscape(fieldDir)+"&prune=true", nil)
	resp, err = http.DefaultClient.Do(reqRmDir)
	if err != nil {
		t.Fatalf("DELETE /api/dirs: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("DELETE /api/dirs status=%d", resp.StatusCode)
	}
	if _, statErr := os.Stat(fieldFile); statErr != nil {
		t.Fatalf("expected original file on disk preserved after DELETE /api/dirs: %v", statErr)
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
			Path:     syncDir,
			MaxDepth: 2,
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

func TestServerVideoRawAndChunkFrameRoutes(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	st, err := store.Open(filepath.Join(t.TempDir(), "video.db"))
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	t.Cleanup(func() { _ = st.Close() })

	vidPath := filepath.Join(t.TempDir(), "rack-walkthrough.mp4")
	vidBytes := []byte("FAKE-MP4-VIDEO-BYTES")
	if writeErr := os.WriteFile(vidPath, vidBytes, 0o600); writeErr != nil {
		t.Fatalf("WriteFile video: %v", writeErr)
	}

	poster := []byte{0xff, 0xd8, 0xff, 0xe0, 0x11, 0x22}
	_, err = st.UpsertSource(ctx, store.SourceInput{
		ID:         "vid-1",
		Name:       "rack-walkthrough.mp4",
		Kind:       "video",
		MIME:       "video/mp4",
		Origin:     "file",
		SourcePath: vidPath,
		SizeBytes:  int64(len(vidBytes)),
		Summary:    "Video segment 00:00-00:30 (rack-walkthrough.mp4)",
		Chunks: []store.ChunkInput{
			{
				Index:     0,
				Heading:   "00:00-00:30",
				Content:   "Video segment 00:00-00:30 (rack-walkthrough.mp4): LED panel test.",
				Embedding: []float32{0.8, 0.2, 0.1, 0},
				Frames: []store.FrameInput{
					{Index: 0, MIME: "image/jpeg", Data: poster},
				},
			},
		},
	})
	if err != nil {
		t.Fatalf("UpsertSource: %v", err)
	}

	_, hits, err := st.GetSourceChunks(ctx, "vid-1")
	if err != nil || len(hits) != 1 {
		t.Fatalf("GetSourceChunks: hits=%+v err=%v", hits, err)
	}
	chunkID := hits[0].ChunkID

	svc := kb.NewService(st, &stubEmbedder{}, &stubGenerator{})
	srv, err := New(svc)
	if err != nil {
		t.Fatalf("server.New: %v", err)
	}
	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(ts.Close)

	// Invalid chunk ID returns 400.
	resp, err := http.Get(ts.URL + "/api/chunks/notanint/frame")
	if err != nil {
		t.Fatalf("GET invalid chunk frame: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("expected 400 for invalid chunk id, got %d", resp.StatusCode)
	}

	// Valid chunk frame returns 200 image/jpeg.
	resp, err = http.Get(ts.URL + "/api/chunks/" + strconvFormatInt(chunkID) + "/frame")
	if err != nil {
		t.Fatalf("GET valid chunk frame: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK || resp.Header.Get("Content-Type") != "image/jpeg" || !bytes.Equal(body, poster) {
		t.Fatalf("unexpected chunk frame response: status=%d ct=%q len=%d", resp.StatusCode, resp.Header.Get("Content-Type"), len(body))
	}

	// Video raw endpoint serves the on-disk video file directly via http.ServeFile.
	resp, err = http.Get(ts.URL + "/api/sources/vid-1/raw")
	if err != nil {
		t.Fatalf("GET raw video file: %v", err)
	}
	rawBody, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK || resp.Header.Get("Content-Type") != "video/mp4" || !bytes.Equal(rawBody, vidBytes) {
		t.Fatalf("unexpected video raw response: status=%d ct=%q len=%d", resp.StatusCode, resp.Header.Get("Content-Type"), len(rawBody))
	}

	// Deleting the video source cascades deletion to chunk_frames without deleting the original -dir file.
	reqDel, _ := http.NewRequest(http.MethodDelete, ts.URL+"/api/sources/vid-1", nil)
	resp, err = http.DefaultClient.Do(reqDel)
	if err != nil {
		t.Fatalf("DELETE vid-1: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("DELETE vid-1 status=%d", resp.StatusCode)
	}

	resp, err = http.Get(ts.URL + "/api/chunks/" + strconvFormatInt(chunkID) + "/frame")
	if err != nil {
		t.Fatalf("GET deleted chunk frame: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusNotFound {
		t.Fatalf("expected 404 after delete cascade, got %d", resp.StatusCode)
	}
	if _, statErr := os.Stat(vidPath); statErr != nil {
		t.Fatalf("expected original -dir video file preserved on disk: %v", statErr)
	}
}

func strconvFormatInt(v int64) string {
	return strconv.FormatInt(v, 10)
}

func TestServerPendingModelsReturns503AndTransitionsReady(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	st, err := store.Open(filepath.Join(t.TempDir(), "pending-server.db"))
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	t.Cleanup(func() {
		if closeErr := st.Close(); closeErr != nil {
			t.Errorf("store.Close: %v", closeErr)
		}
	})

	svc := kb.NewService(st, nil, nil, kb.WithPendingModels(true))
	t.Cleanup(func() { _ = svc.Close() })
	srv, err := New(svc)
	if err != nil {
		t.Fatalf("server.New: %v", err)
	}
	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(ts.Close)

	// Embedded UI loads immediately with model-loading indicators and no external URLs.
	resp, err := http.Get(ts.URL + "/")
	if err != nil {
		t.Fatalf("GET /: %v", err)
	}
	htmlBytes, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	htmlStr := string(htmlBytes)
	if resp.StatusCode != http.StatusOK || !strings.Contains(htmlStr, "pillModels") || !strings.Contains(htmlStr, "modelsBanner") {
		t.Fatalf("unexpected pending index response: status=%d", resp.StatusCode)
	}
	if strings.Contains(htmlStr, "https://") || strings.Contains(htmlStr, "http://") {
		t.Fatalf("embedded UI must not reference external CDN URLs")
	}

	// /api/status reports pending model state.
	resp, err = http.Get(ts.URL + "/api/status")
	if err != nil {
		t.Fatalf("GET /api/status pending: %v", err)
	}
	var stPending kb.Status
	decErr := json.NewDecoder(resp.Body).Decode(&stPending)
	_ = resp.Body.Close()
	if decErr != nil || resp.StatusCode != http.StatusOK || !stPending.LLMEnabled || !stPending.Models.Loading {
		t.Fatalf("unexpected pending /api/status: status=%d err=%v payload=%+v", resp.StatusCode, decErr, stPending)
	}

	// Chat, compare, and vector search reject cleanly with 503 + code=models_loading while loading.
	for _, tc := range []struct {
		path string
		body string
	}{
		{path: "/api/chat", body: `{"question":"hello"}`},
		{path: "/api/compare", body: `{"question":"hello"}`},
		{path: "/api/search", body: `{"query":"thermal"}`},
	} {
		resp, err = http.Post(ts.URL+tc.path, "application/json", strings.NewReader(tc.body))
		if err != nil {
			t.Fatalf("POST %s pending: %v", tc.path, err)
		}
		errBody, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusServiceUnavailable || resp.Header.Get("Retry-After") != "2" ||
			!strings.Contains(string(errBody), `"code":"models_loading"`) {
			t.Fatalf("expected 503 models_loading on %s, got status=%d retry=%q body=%q",
				tc.path, resp.StatusCode, resp.Header.Get("Retry-After"), string(errBody))
		}
	}

	// Adding a local folder succeeds even while models are still loading (indexing queued until ready).
	pendDir := t.TempDir()
	notePath := filepath.Join(pendDir, "note.md")
	if writeErr := os.WriteFile(notePath, []byte("# Thermal\n\nThrottling starts at 85C."), 0o600); writeErr != nil {
		t.Fatalf("WriteFile note.md: %v", writeErr)
	}
	addReq, _ := json.Marshal(map[string]string{"path": pendDir})
	resp, err = http.Post(ts.URL+"/api/dirs", "application/json", strings.NewReader(string(addReq)))
	if err != nil {
		t.Fatalf("POST /api/dirs while loading: %v", err)
	}
	addBody, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusCreated || !strings.Contains(string(addBody), `"indexing":false`) {
		t.Fatalf("expected 201 indexing:false while models loading, got status=%d body=%q", resp.StatusCode, string(addBody))
	}

	// Provision models dynamically and verify endpoints transition to ready.
	svc.SetEmbedder(&stubEmbedder{})
	svc.SetGenerator(&stubGenerator{})
	svc.SetModelsReady()
	if _, syncErr := svc.SyncAll(ctx); syncErr != nil {
		t.Fatalf("SyncAll after models ready: %v", syncErr)
	}

	resp, err = http.Get(ts.URL + "/api/status")
	if err != nil {
		t.Fatalf("GET /api/status ready: %v", err)
	}
	var stReady kb.Status
	decErr = json.NewDecoder(resp.Body).Decode(&stReady)
	_ = resp.Body.Close()
	if decErr != nil || resp.StatusCode != http.StatusOK || stReady.Models.Loading || stReady.Models.Phase != "ready" {
		t.Fatalf("unexpected ready /api/status: status=%d err=%v payload=%+v", resp.StatusCode, decErr, stReady)
	}

	resp, err = http.Post(ts.URL+"/api/chat", "application/json", strings.NewReader(`{"question":"thermal throttling?"}`))
	if err != nil {
		t.Fatalf("POST /api/chat ready: %v", err)
	}
	sseBytes, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK || !strings.Contains(string(sseBytes), "event: done") {
		t.Fatalf("unexpected ready chat response: status=%d body=%q", resp.StatusCode, string(sseBytes))
	}
}
