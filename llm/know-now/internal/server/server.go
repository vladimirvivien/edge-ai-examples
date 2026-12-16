// Package server serves the offline know-now web UI and HTTP/SSE API.
package server

import (
	"context"
	"crypto/subtle"
	"embed"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/vladimirvivien/edge-ai-examples/llm/know-now/internal/engine"
	"github.com/vladimirvivien/edge-ai-examples/llm/know-now/internal/kb"
	"github.com/vladimirvivien/edge-ai-examples/llm/know-now/internal/store"
)

const maxUploadBytes = 100 << 20 // 100 MiB cap per uploaded source file

//go:embed web/*
var embeddedWeb embed.FS

// Options configures optional server middleware, auth, headless mode, and readiness probes.
type Options struct {
	Headless       bool
	APIKey         string
	RequestTimeout time.Duration
	Logger         *slog.Logger
	Ready          func() bool
}

// Server exposes the embedded UI and JSON/SSE API over a kb.Service.
type Server struct {
	svc     *kb.Service
	opts    Options
	handler http.Handler
}

// New constructs a Server with default options wired with all UI and API routes.
func New(svc *kb.Service) (*Server, error) {
	return NewWithOptions(svc, Options{})
}

// NewWithOptions constructs a Server with explicit headless, auth, timeout, logging,
// and readiness options.
func NewWithOptions(svc *kb.Service, opts Options) (*Server, error) {
	webSub, err := fs.Sub(embeddedWeb, "web")
	if err != nil {
		return nil, fmt.Errorf("server: embed web fs: %w", err)
	}

	s := &Server{svc: svc, opts: opts}

	rootMux := http.NewServeMux()
	rootMux.HandleFunc("GET /healthz", s.handleHealthz)
	rootMux.HandleFunc("GET /readyz", s.handleReadyz)

	if !opts.Headless {
		rootMux.HandleFunc("GET /{$}", s.handleIndex)
		rootMux.Handle("GET /static/", http.StripPrefix("/static/", http.FileServerFS(webSub)))
	}

	apiMux := http.NewServeMux()
	apiMux.HandleFunc("GET /api/status", s.handleStatus)
	apiMux.HandleFunc("GET /api/collections", s.handleListCollections)
	apiMux.HandleFunc("GET /api/sources", s.handleListSources)
	apiMux.HandleFunc("POST /api/sources/upload", s.handleUpload)
	apiMux.HandleFunc("POST /api/sources/upsert", s.handleUpsertSource)
	apiMux.HandleFunc("DELETE /api/sources/{id}", s.handleDeleteSource)
	apiMux.HandleFunc("GET /api/sources/{id}/raw", s.handleGetSourceRaw)
	apiMux.HandleFunc("GET /api/chunks/{id}/frame", s.handleGetChunkFrame)
	apiMux.HandleFunc("POST /api/sync", s.handleSync)
	apiMux.HandleFunc("POST /api/search", s.handleSearch)
	apiMux.HandleFunc("POST /api/chat", s.handleChat)
	apiMux.HandleFunc("POST /api/compare", s.handleCompare)

	var apiHandler http.Handler = apiMux
	if opts.RequestTimeout > 0 {
		apiHandler = withTimeoutMiddleware(opts.RequestTimeout, apiHandler)
	}
	if opts.APIKey != "" {
		apiHandler = withAuthMiddleware(opts.APIKey, apiHandler)
	}
	rootMux.Handle("/api/", apiHandler)

	var rootHandler http.Handler = rootMux
	if opts.Logger != nil {
		rootHandler = withLoggingMiddleware(opts.Logger, rootHandler)
	}
	s.handler = rootHandler
	return s, nil
}

// Handler returns the root http.Handler.
func (s *Server) Handler() http.Handler {
	return s.handler
}

func (s *Server) handleHealthz(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
}

func (s *Server) handleReadyz(w http.ResponseWriter, _ *http.Request) {
	if s.opts.Ready != nil && !s.opts.Ready() {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"status": "warming"})
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"status": "ready"})
}

func (s *Server) handleIndex(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/" {
		http.NotFound(w, r)
		return
	}
	raw, err := embeddedWeb.ReadFile("web/index.html")
	if err != nil {
		http.Error(w, "ui asset unavailable", http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	_, _ = w.Write(raw)
}

func (s *Server) handleStatus(w http.ResponseWriter, r *http.Request) {
	st, err := s.svc.Status(r.Context())
	if err != nil {
		writeServiceError(w, http.StatusInternalServerError, err)
		return
	}
	writeJSON(w, http.StatusOK, st)
}

func (s *Server) handleListCollections(w http.ResponseWriter, r *http.Request) {
	cols, err := s.svc.ListCollections(r.Context())
	if err != nil {
		writeServiceError(w, http.StatusInternalServerError, err)
		return
	}
	if cols == nil {
		cols = []store.CollectionSummary{}
	}
	writeJSON(w, http.StatusOK, map[string]any{"collections": cols})
}

func (s *Server) handleListSources(w http.ResponseWriter, r *http.Request) {
	sources, err := s.svc.ListSources(r.Context())
	if err != nil {
		writeServiceError(w, http.StatusInternalServerError, err)
		return
	}
	if sources == nil {
		sources = []store.SourceSummary{}
	}
	writeJSON(w, http.StatusOK, map[string]any{"sources": sources})
}

func (s *Server) handleUpload(w http.ResponseWriter, r *http.Request) {
	r.Body = http.MaxBytesReader(w, r.Body, maxUploadBytes)
	if err := r.ParseMultipartForm(maxUploadBytes); err != nil {
		writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("invalid multipart upload: %v", err))
		return
	}
	if r.MultipartForm != nil {
		defer func() { _ = r.MultipartForm.RemoveAll() }()
	}

	file, header, err := r.FormFile("file")
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "missing multipart field 'file'")
		return
	}
	defer func() { _ = file.Close() }()

	data, err := io.ReadAll(file)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, fmt.Sprintf("read uploaded file: %v", err))
		return
	}
	if len(data) == 0 {
		writeJSONError(w, http.StatusBadRequest, "uploaded file is empty")
		return
	}

	name := filepath.Base(header.Filename)
	summary, err := s.svc.IngestUploaded(r.Context(), name, data, kb.IngestMeta{
		Origin:     "upload",
		Collection: strings.TrimSpace(r.FormValue("collection")),
		Caption:    strings.TrimSpace(r.FormValue("caption")),
	})
	if err != nil {
		writeServiceError(w, http.StatusBadRequest, err)
		return
	}
	writeJSON(w, http.StatusCreated, map[string]any{"source": summary})
}

func (s *Server) handleUpsertSource(w http.ResponseWriter, r *http.Request) {
	var req kb.UpsertRequest
	if err := decodeJSON(r, &req); err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	summary, err := s.svc.UpsertDirect(r.Context(), req)
	if err != nil {
		writeServiceError(w, http.StatusBadRequest, err)
		return
	}
	writeJSON(w, http.StatusCreated, map[string]any{"source": summary})
}

func (s *Server) handleDeleteSource(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	err := s.svc.DeleteSource(r.Context(), id)
	if errors.Is(err, store.ErrNotFound) {
		writeJSONError(w, http.StatusNotFound, "source not found")
		return
	}
	if err != nil {
		writeServiceError(w, http.StatusInternalServerError, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"deleted": id})
}

func (s *Server) handleGetSourceRaw(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	src, err := s.svc.GetSource(r.Context(), id)
	if errors.Is(err, store.ErrNotFound) {
		writeJSONError(w, http.StatusNotFound, "source not found")
		return
	}
	if err != nil {
		writeServiceError(w, http.StatusInternalServerError, err)
		return
	}
	if strings.TrimSpace(src.SourcePath) == "" {
		writeJSONError(w, http.StatusNotFound, "source file missing on disk")
		return
	}
	info, statErr := os.Stat(src.SourcePath)
	if statErr != nil || info.IsDir() {
		writeJSONError(w, http.StatusNotFound, "source file missing on disk")
		return
	}

	mime := src.MIME
	if mime == "" {
		mime = "application/octet-stream"
	}
	safeName := strings.NewReplacer(`"`, "", "\r", "", "\n", "").Replace(filepath.Base(src.Name))
	w.Header().Set("Content-Type", mime)
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("Content-Disposition", fmt.Sprintf(`inline; filename="%s"`, safeName))
	http.ServeFile(w, r, src.SourcePath)
}

func (s *Server) handleGetChunkFrame(w http.ResponseWriter, r *http.Request) {
	chunkID, err := strconv.ParseInt(r.PathValue("id"), 10, 64)
	if err != nil || chunkID <= 0 {
		writeJSONError(w, http.StatusBadRequest, "invalid chunk id")
		return
	}
	mime, data, err := s.svc.GetChunkFirstFrame(r.Context(), chunkID)
	if errors.Is(err, store.ErrNotFound) {
		writeJSONError(w, http.StatusNotFound, "chunk frame not found")
		return
	}
	if err != nil {
		writeServiceError(w, http.StatusInternalServerError, err)
		return
	}
	if mime == "" {
		mime = "image/jpeg"
	}
	w.Header().Set("Content-Type", mime)
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("Cache-Control", "public, max-age=300")
	_, _ = w.Write(data)
}

func (s *Server) handleSync(w http.ResponseWriter, r *http.Request) {
	reports, err := s.svc.SyncAll(r.Context())
	if err != nil {
		writeServiceError(w, http.StatusInternalServerError, err)
		return
	}
	if reports == nil {
		reports = []kb.SyncReport{}
	}
	writeJSON(w, http.StatusOK, map[string]any{"reports": reports})
}

func (s *Server) handleSearch(w http.ResponseWriter, r *http.Request) {
	var req kb.SearchRequest
	if err := decodeJSON(r, &req); err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	hits, err := s.svc.Search(r.Context(), req)
	if err != nil {
		writeServiceError(w, http.StatusBadRequest, err)
		return
	}
	if hits == nil {
		hits = []store.Hit{}
	}
	writeJSON(w, http.StatusOK, map[string]any{"hits": hits})
}

func (s *Server) handleChat(w http.ResponseWriter, r *http.Request) {
	if err := s.svc.CheckChatReady(); err != nil {
		writeServiceError(w, http.StatusServiceUnavailable, err)
		return
	}
	var req kb.AskRequest
	if err := decodeJSON(r, &req); err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	if strings.TrimSpace(req.Question) == "" {
		writeJSONError(w, http.StatusBadRequest, "question is required")
		return
	}

	sse := startSSE(w)
	_, err := s.svc.AskStream(r.Context(), req, func(ev engine.StreamEvent) {
		sse.send(ev.Type, ev)
	})
	if err != nil && !errors.Is(err, context.Canceled) {
		sse.send("error", engine.StreamEvent{
			Type:  "error",
			Error: err.Error(),
		})
	}
}

func (s *Server) handleCompare(w http.ResponseWriter, r *http.Request) {
	if err := s.svc.CheckChatReady(); err != nil {
		writeServiceError(w, http.StatusServiceUnavailable, err)
		return
	}
	var req kb.AskRequest
	if err := decodeJSON(r, &req); err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	if strings.TrimSpace(req.Question) == "" {
		writeJSONError(w, http.StatusBadRequest, "question is required")
		return
	}

	sse := startSSE(w)
	err := s.svc.CompareStream(r.Context(), req, func(ev kb.CompareEvent) {
		sse.send("compare", ev)
	})
	if err != nil && !errors.Is(err, context.Canceled) {
		sse.send("error", engine.StreamEvent{
			Type:  "error",
			Error: err.Error(),
		})
	}
}

func withAuthMiddleware(apiKey string, next http.Handler) http.Handler {
	expected := []byte(apiKey)
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		token := strings.TrimSpace(r.Header.Get("X-API-Key"))
		if token == "" {
			if auth := r.Header.Get("Authorization"); len(auth) > 7 && strings.EqualFold(auth[:7], "Bearer ") {
				token = strings.TrimSpace(auth[7:])
			}
		}
		if subtle.ConstantTimeCompare([]byte(token), expected) != 1 {
			writeJSONError(w, http.StatusUnauthorized, "unauthorized")
			return
		}
		next.ServeHTTP(w, r)
	})
}

func withTimeoutMiddleware(timeout time.Duration, next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		ctx, cancel := context.WithTimeout(r.Context(), timeout)
		defer cancel()
		next.ServeHTTP(w, r.WithContext(ctx))
	})
}

type statusWriter struct {
	http.ResponseWriter
	status int
}

func (w *statusWriter) WriteHeader(code int) {
	w.status = code
	w.ResponseWriter.WriteHeader(code)
}

func (w *statusWriter) Unwrap() http.ResponseWriter {
	return w.ResponseWriter
}

func isQuietPollRequest(r *http.Request, status int) bool {
	if r.Method != http.MethodGet || status >= http.StatusBadRequest {
		return false
	}
	switch r.URL.Path {
	case "/api/status", "/api/sources", "/healthz", "/readyz":
		return true
	default:
		return false
	}
}

func withLoggingMiddleware(logger *slog.Logger, next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		started := time.Now()
		sw := &statusWriter{ResponseWriter: w, status: http.StatusOK}
		next.ServeHTTP(sw, r)
		attrs := []any{
			"method", r.Method,
			"path", r.URL.Path,
			"status", sw.status,
			"duration_ms", time.Since(started).Milliseconds(),
		}
		if isQuietPollRequest(r, sw.status) {
			logger.DebugContext(r.Context(), "http request", attrs...)
			return
		}
		logger.InfoContext(r.Context(), "http request", attrs...)
	})
}

func writeServiceError(w http.ResponseWriter, fallbackCode int, err error) {
	switch {
	case errors.Is(err, kb.ErrModelsLoading):
		w.Header().Set("Retry-After", "2")
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{
			"error": err.Error(),
			"code":  "models_loading",
		})
	case errors.Is(err, kb.ErrModelsFailed):
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{
			"error": err.Error(),
			"code":  "models_failed",
		})
	case errors.Is(err, kb.ErrLLMDisabled):
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{
			"error": err.Error(),
			"code":  "llm_disabled",
		})
	case errors.Is(err, engine.ErrBusy):
		w.Header().Set("Retry-After", "2")
		writeJSONError(w, http.StatusTooManyRequests, err.Error())
	case errors.Is(err, store.ErrNotFound):
		writeJSONError(w, http.StatusNotFound, err.Error())
	default:
		writeJSONError(w, fallbackCode, err.Error())
	}
}

type sseWriter struct {
	mu sync.Mutex
	w  http.ResponseWriter
	rc *http.ResponseController
}

func startSSE(w http.ResponseWriter) *sseWriter {
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.Header().Set("X-Accel-Buffering", "no")
	w.WriteHeader(http.StatusOK)
	rc := http.NewResponseController(w)
	_ = rc.Flush()
	return &sseWriter{w: w, rc: rc}
}

func (s *sseWriter) send(eventName string, payload any) {
	raw, err := json.Marshal(payload)
	if err != nil {
		return
	}
	if eventName == "" {
		eventName = "message"
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	_, _ = fmt.Fprintf(s.w, "event: %s\ndata: %s\n\n", eventName, raw)
	_ = s.rc.Flush()
}

func decodeJSON(r *http.Request, dst any) error {
	defer func() { _ = r.Body.Close() }()
	dec := json.NewDecoder(io.LimitReader(r.Body, 4<<20))
	if err := dec.Decode(dst); err != nil {
		return fmt.Errorf("invalid JSON request body: %w", err)
	}
	return nil
}

func writeJSON(w http.ResponseWriter, code int, payload any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(payload)
}

func writeJSONError(w http.ResponseWriter, code int, msg string) {
	writeJSON(w, code, map[string]string{"error": msg})
}
