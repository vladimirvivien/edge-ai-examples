// Package kb orchestrates document, image, and audio ingestion, hybrid search,
// tool-driven retrieval, and streaming LLM question answering.
package kb

import (
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"

	"github.com/vladimirvivien/edge-ai-examples/llm/know-now/internal/chunk"
	"github.com/vladimirvivien/edge-ai-examples/llm/know-now/internal/engine"
	"github.com/vladimirvivien/edge-ai-examples/llm/know-now/internal/store"
)

const (
	defaultTopK              = 5
	defaultAlpha             = 0.5
	defaultVisualTokenBudget = 280
	maxAttachedImages        = 2
	maxAttachedFrames        = 8
	videoVisualTokenBudget   = 70
)

var (
	// ErrLLMDisabled indicates an operation requiring the generative model was
	// requested while running without a configured generator (-no-llm or search mode).
	ErrLLMDisabled = errors.New("kb: generative model is disabled in search-only mode")

	// ErrModelsLoading indicates local models are still being provisioned or loaded.
	ErrModelsLoading = errors.New("models are not available yet")

	// ErrModelsFailed indicates background model provisioning or loading failed.
	ErrModelsFailed = errors.New("models failed to load")
)

// ModelsStatus describes background model provisioning and runtime load state.
type ModelsStatus struct {
	Loading       bool   `json:"loading"`
	Phase         string `json:"phase"`
	Message       string `json:"message,omitempty"`
	EmbedderReady bool   `json:"embedder_ready"`
	LLMReady      bool   `json:"llm_ready"`
	Error         string `json:"error,omitempty"`
}

// IndexingStatus reports live background indexing progress for UI status polling.
type IndexingStatus struct {
	Active      bool   `json:"active"`
	CurrentPath string `json:"current_path,omitempty"`
	Collection  string `json:"collection,omitempty"`
	Total       int    `json:"total"`
	Processed   int    `json:"processed"`
	Indexed     int    `json:"indexed"`
	Updated     int    `json:"updated"`
	Unchanged   int    `json:"unchanged"`
	LastError   string `json:"last_error,omitempty"`
}

// Status describes loaded models and indexed SQLite workspace counts.
type Status struct {
	LLM         engine.ModelSummary       `json:"llm"`
	LLMEnabled  bool                      `json:"llm_enabled"`
	Embedder    engine.ModelSummary       `json:"embedder"`
	Models      ModelsStatus              `json:"models"`
	Stats       store.Stats               `json:"stats"`
	Collections []store.CollectionSummary `json:"collections,omitempty"`
	SyncSources int                       `json:"sync_sources"`
	Indexing    IndexingStatus            `json:"indexing"`
}

// SearchRequest configures a hybrid search query.
type SearchRequest struct {
	Query       string   `json:"query"`
	SourceIDs   []string `json:"source_ids,omitempty"`
	Collections []string `json:"collections,omitempty"`
	TopK        int      `json:"top_k,omitempty"`
	Alpha       *float64 `json:"alpha,omitempty"`
	Dim         int      `json:"dim,omitempty"`
}

// AskRequest configures a streaming grounded or tool-driven answer call.
type AskRequest struct {
	Question          string   `json:"question"`
	Mode              string   `json:"mode,omitempty"` // "hybrid" (default) | "agentic"
	Thinking          bool     `json:"thinking,omitempty"`
	ThinkingBudget    int      `json:"thinking_budget,omitempty"`
	SourceIDs         []string `json:"source_ids,omitempty"`
	Collections       []string `json:"collections,omitempty"`
	TopK              int      `json:"top_k,omitempty"`
	Alpha             *float64 `json:"alpha,omitempty"`
	Dim               int      `json:"dim,omitempty"`
	VisualTokenBudget int      `json:"visual_token_budget,omitempty"`
	MaxOutputTokens   int      `json:"max_output_tokens,omitempty"`
}

// IngestMeta supplies optional provenance and collection metadata on ingestion.
type IngestMeta struct {
	ID          string `json:"id,omitempty"`
	Origin      string `json:"origin,omitempty"`
	SourcePath  string `json:"source_path,omitempty"`
	ContentHash string `json:"content_hash,omitempty"`
	Collection  string `json:"collection,omitempty"`
	Caption     string `json:"caption,omitempty"`
}

// UpsertRequest declares an idempotent API source upsert payload.
type UpsertRequest struct {
	ID            string `json:"id,omitempty"`
	Name          string `json:"name"`
	Path          string `json:"path,omitempty"`
	Collection    string `json:"collection,omitempty"`
	Kind          string `json:"kind,omitempty"`
	MIME          string `json:"mime,omitempty"`
	Content       string `json:"content,omitempty"`
	ContentBase64 string `json:"content_base64,omitempty"`
	Caption       string `json:"caption,omitempty"`
}

// AskResult captures the completed answer, matched hits, and runtime metrics.
type AskResult struct {
	Text      string           `json:"text"`
	Mode      string           `json:"mode"`
	Hits      []store.Hit      `json:"hits"`
	Citations []string         `json:"citations,omitempty"`
	Telemetry engine.Telemetry `json:"telemetry"`
}

// CompareEvent tags streaming events for side-by-side Fast vs. Thinking runs.
type CompareEvent struct {
	Lane string `json:"lane"` // "shared" | "fast" | "thinking"
	engine.StreamEvent
}

// ServiceOption customizes a Service instance.
type ServiceOption func(*Service)

// WithChunkOptions overrides default chunk size and overlap for text splitting.
func WithChunkOptions(opts chunk.Options) ServiceOption {
	return func(s *Service) {
		s.chunkOpts = opts
	}
}

// WithRetrievalDefaults overrides default TopK, Balance (alpha), Matryoshka dim, and visual budget.
func WithRetrievalDefaults(topK int, alpha float64, dim, visualBudget int) ServiceOption {
	return func(s *Service) {
		if topK > 0 {
			s.defaultTopK = topK
		}
		if alpha >= 0 && alpha <= 1 {
			s.defaultAlpha = alpha
		}
		if dim > 0 {
			s.defaultDim = dim
		}
		if visualBudget > 0 {
			s.defaultVisualBudget = visualBudget
		}
	}
}

// WithSyncSources configures filesystem sources synchronized by SyncAll.
func WithSyncSources(specs []SyncSourceSpec) ServiceOption {
	return func(s *Service) {
		s.syncSources = append([]SyncSourceSpec(nil), specs...)
	}
}

// WithFilesDir overrides the directory where non-filesystem sources (uploads
// and API upserts) are stored on disk.
func WithFilesDir(dir string) ServiceOption {
	return func(s *Service) {
		s.filesDir = filepath.Clean(dir)
	}
}

// WithPendingModels initializes a Service before models are provisioned in the background.
func WithPendingModels(llmEnabled bool) ServiceOption {
	return func(s *Service) {
		s.llmExpected = llmEnabled
		s.modelsState = ModelsStatus{
			Loading: true,
			Phase:   "initializing",
			Message: "Preparing local models...",
		}
	}
}

// Service coordinates SQLite storage, embeddings, and local LLM inference.
type Service struct {
	store               *store.Store
	modelsMu            sync.RWMutex
	embedder            engine.Embedder
	generator           engine.Generator
	llmExpected         bool
	modelsState         ModelsStatus
	filesDir            string
	chunkOpts           chunk.Options
	defaultTopK         int
	defaultAlpha        float64
	defaultDim          int
	defaultVisualBudget int
	syncSources         []SyncSourceSpec
	syncMu              sync.Mutex
	indexStateMu        sync.RWMutex
	indexOps            int
	indexState          IndexingStatus
	videoExtractor      videoExtractorFunc
	ffmpegAvailable     func() bool
}

// SetModelStatus updates the current background model provisioning or loading phase.
func (s *Service) SetModelStatus(phase, message string) {
	s.modelsMu.Lock()
	defer s.modelsMu.Unlock()
	s.modelsState.Loading = true
	s.modelsState.Phase = phase
	s.modelsState.Message = message
	s.modelsState.Error = ""
}

// SetEmbedder attaches the loaded embedding client to the service.
func (s *Service) SetEmbedder(emb engine.Embedder) {
	s.modelsMu.Lock()
	defer s.modelsMu.Unlock()
	s.embedder = emb
	s.modelsState.EmbedderReady = emb != nil
}

// SetGenerator attaches the loaded generative model client to the service.
func (s *Service) SetGenerator(gen engine.Generator) {
	s.modelsMu.Lock()
	defer s.modelsMu.Unlock()
	s.generator = gen
	s.modelsState.LLMReady = gen != nil
}

// SetModelsReady marks background model provisioning and loading as complete.
func (s *Service) SetModelsReady() {
	s.modelsMu.Lock()
	defer s.modelsMu.Unlock()
	s.modelsState.Loading = false
	s.modelsState.Phase = "ready"
	s.modelsState.Message = ""
	s.modelsState.Error = ""
	s.modelsState.EmbedderReady = s.embedder != nil
	s.modelsState.LLMReady = s.generator != nil
}

// SetModelsError records a background model provisioning or loading failure.
func (s *Service) SetModelsError(err error) {
	s.modelsMu.Lock()
	defer s.modelsMu.Unlock()
	s.modelsState.Loading = false
	s.modelsState.Phase = "error"
	s.modelsState.Message = "Model setup failed"
	if err != nil {
		s.modelsState.Error = err.Error()
	} else {
		s.modelsState.Error = "unknown error"
	}
	s.modelsState.EmbedderReady = s.embedder != nil
	s.modelsState.LLMReady = s.generator != nil
}

// CloseModels closes any loaded generator and embedder clients.
func (s *Service) CloseModels() error {
	s.modelsMu.Lock()
	gen := s.generator
	emb := s.embedder
	s.generator = nil
	s.embedder = nil
	s.modelsState.LLMReady = false
	s.modelsState.EmbedderReady = false
	s.modelsMu.Unlock()

	var errs []error
	if gen != nil {
		if err := gen.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	if emb != nil {
		if err := emb.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	return errors.Join(errs...)
}

func (s *Service) modelsLoadingErrorLocked() error {
	if msg := strings.TrimSpace(s.modelsState.Message); msg != "" {
		return fmt.Errorf("%w (%s); please wait a moment and try again", ErrModelsLoading, msg)
	}
	return fmt.Errorf("%w; please wait a moment and try again", ErrModelsLoading)
}

func (s *Service) getEmbedder() (engine.Embedder, error) {
	s.modelsMu.RLock()
	defer s.modelsMu.RUnlock()
	if s.embedder != nil {
		return s.embedder, nil
	}
	if s.modelsState.Error != "" {
		return nil, fmt.Errorf("%w: %s", ErrModelsFailed, s.modelsState.Error)
	}
	return nil, s.modelsLoadingErrorLocked()
}

func (s *Service) getGenerator() (engine.Generator, error) {
	s.modelsMu.RLock()
	defer s.modelsMu.RUnlock()
	if s.generator != nil {
		return s.generator, nil
	}
	if !s.llmExpected {
		return nil, ErrLLMDisabled
	}
	if s.modelsState.Error != "" {
		return nil, fmt.Errorf("%w: %s", ErrModelsFailed, s.modelsState.Error)
	}
	return nil, s.modelsLoadingErrorLocked()
}

// CheckChatReady verifies both generative and embedding models are loaded before streaming chat.
func (s *Service) CheckChatReady() error {
	if _, err := s.getGenerator(); err != nil {
		return err
	}
	if _, err := s.getEmbedder(); err != nil {
		return err
	}
	return nil
}

func (s *Service) beginIndexOp(reset bool, collection, currentPath string) {
	s.indexStateMu.Lock()
	defer s.indexStateMu.Unlock()
	if s.indexOps == 0 || reset {
		s.indexState = IndexingStatus{
			Active:      true,
			Collection:  collection,
			CurrentPath: currentPath,
		}
	} else {
		s.indexState.Active = true
		if collection != "" {
			s.indexState.Collection = collection
		}
		if currentPath != "" {
			s.indexState.CurrentPath = currentPath
		}
	}
	s.indexOps++
}

func (s *Service) setIndexTotal(total int) {
	s.indexStateMu.Lock()
	defer s.indexStateMu.Unlock()
	s.indexState.Total = total
}

func (s *Service) setIndexCurrent(collection, currentPath string) {
	s.indexStateMu.Lock()
	defer s.indexStateMu.Unlock()
	s.indexState.Collection = collection
	s.indexState.CurrentPath = currentPath
}

func (s *Service) addIndexProgress(processed, indexed, updated, unchanged int) {
	s.indexStateMu.Lock()
	defer s.indexStateMu.Unlock()
	s.indexState.Processed += processed
	s.indexState.Indexed += indexed
	s.indexState.Updated += updated
	s.indexState.Unchanged += unchanged
}

func (s *Service) endIndexOp(err error) {
	s.indexStateMu.Lock()
	defer s.indexStateMu.Unlock()
	if s.indexOps > 0 {
		s.indexOps--
	}
	if err != nil && !errors.Is(err, context.Canceled) {
		s.indexState.LastError = err.Error()
	}
	if s.indexOps == 0 {
		s.indexState.Active = false
		s.indexState.CurrentPath = ""
	}
}

func (s *Service) indexingSnapshot() IndexingStatus {
	s.indexStateMu.RLock()
	defer s.indexStateMu.RUnlock()
	return s.indexState
}

func (s *Service) canExtractVideo() bool {
	if s.videoExtractor != nil {
		return true
	}
	if s.ffmpegAvailable != nil {
		return s.ffmpegAvailable()
	}
	return HasFFmpeg()
}

// NewService constructs a knowledge Service. gen may be nil for search-only mode.
func NewService(st *store.Store, emb engine.Embedder, gen engine.Generator, opts ...ServiceOption) *Service {
	s := &Service{
		store:               st,
		embedder:            emb,
		generator:           gen,
		llmExpected:         gen != nil,
		filesDir:            managedFilesDir(st.Path()),
		defaultTopK:         defaultTopK,
		defaultAlpha:        defaultAlpha,
		defaultVisualBudget: defaultVisualTokenBudget,
		modelsState: ModelsStatus{
			Loading:       false,
			Phase:         "ready",
			EmbedderReady: emb != nil,
			LLMReady:      gen != nil,
		},
	}
	for _, opt := range opts {
		if opt != nil {
			opt(s)
		}
	}
	s.modelsState.EmbedderReady = s.embedder != nil
	s.modelsState.LLMReady = s.generator != nil
	return s
}

// FilesDir returns the directory used to store uploaded and API-upserted source files.
func (s *Service) FilesDir() string {
	return s.filesDir
}

func managedFilesDir(dbPath string) string {
	trimmed := strings.TrimSpace(dbPath)
	if trimmed == "" || trimmed == ":memory:" || strings.HasPrefix(trimmed, "file:") {
		return filepath.Join(os.TempDir(), "know-now-files")
	}
	clean := filepath.Clean(trimmed)
	ext := filepath.Ext(clean)
	base := strings.TrimSuffix(clean, ext)
	if base == "" {
		base = clean
	}
	return base + ".files"
}

// Status returns runtime model capabilities and current store counts.
func (s *Service) Status(ctx context.Context) (Status, error) {
	stats, err := s.store.Stats(ctx)
	if err != nil {
		return Status{}, err
	}
	cols, err := s.store.ListCollections(ctx)
	if err != nil {
		return Status{}, err
	}

	s.modelsMu.RLock()
	emb := s.embedder
	gen := s.generator
	llmExpected := s.llmExpected
	ms := s.modelsState
	s.modelsMu.RUnlock()

	embedSummary := engine.ModelSummary{Name: "loading", Backend: "pending"}
	if emb != nil {
		embedSummary = emb.Capabilities()
	} else if ms.Phase == "error" {
		embedSummary = engine.ModelSummary{Name: "unavailable", Backend: "error"}
	}

	llmSummary := engine.ModelSummary{Name: "disabled", Backend: "none"}
	if llmExpected {
		switch {
		case gen != nil:
			llmSummary = gen.Capabilities()
		case ms.Phase == "error":
			llmSummary = engine.ModelSummary{Name: "unavailable", Backend: "error"}
		default:
			llmSummary = engine.ModelSummary{Name: "loading", Backend: "pending"}
		}
	}

	return Status{
		LLM:         llmSummary,
		LLMEnabled:  llmExpected,
		Embedder:    embedSummary,
		Models:      ms,
		Stats:       stats,
		Collections: cols,
		SyncSources: len(s.syncSources),
		Indexing:    s.indexingSnapshot(),
	}, nil
}

// HasLLM reports whether a generative language model is enabled for this service.
func (s *Service) HasLLM() bool {
	s.modelsMu.RLock()
	defer s.modelsMu.RUnlock()
	return s.llmExpected
}

// ListCollections returns indexed source and chunk counts grouped by collection.
func (s *Service) ListCollections(ctx context.Context) ([]store.CollectionSummary, error) {
	return s.store.ListCollections(ctx)
}

// ListSources returns all indexed sources.
func (s *Service) ListSources(ctx context.Context) ([]store.SourceSummary, error) {
	return s.store.ListSources(ctx)
}

// DeleteSource deletes a source and its chunks by ID, cleaning up any
// managed uploaded/API copy on disk without touching indexed -dir files.
func (s *Service) DeleteSource(ctx context.Context, id string) error {
	src, err := s.store.GetSource(ctx, id)
	if err != nil {
		return err
	}
	if err := s.store.DeleteSource(ctx, id); err != nil {
		return err
	}
	s.removeManagedFile(src)
	return nil
}

// GetSource returns metadata and on-disk SourcePath for id.
func (s *Service) GetSource(ctx context.Context, id string) (store.SourceSummary, error) {
	return s.store.GetSource(ctx, id)
}

// GetChunkFirstFrame returns the first keyframe JPEG stored for chunkID.
func (s *Service) GetChunkFirstFrame(ctx context.Context, chunkID int64) (mime string, data []byte, err error) {
	return s.store.GetChunkFirstFrame(ctx, chunkID)
}

// IngestText splits Markdown/plain text, embeds each passage, and saves it.
func (s *Service) IngestText(ctx context.Context, id, name, mime, content string) (store.SourceSummary, error) {
	return s.ingestTextWithMeta(ctx, name, mime, content, IngestMeta{ID: id})
}

func (s *Service) ingestTextWithMeta(ctx context.Context, name, mime, content string, meta IngestMeta) (store.SourceSummary, error) {
	if strings.TrimSpace(content) == "" {
		return store.SourceSummary{}, fmt.Errorf("kb: text content is empty")
	}
	if mime == "" {
		mime = "text/plain; charset=utf-8"
	}
	raw := []byte(content)
	id := meta.ID
	if id == "" {
		id = makeSourceID(name, raw)
	}
	hash := meta.ContentHash
	if hash == "" {
		hash = sha256Hex(raw)
	}

	pieces := chunk.SplitText(content, s.chunkOpts)
	if len(pieces) == 0 {
		return store.SourceSummary{}, fmt.Errorf("kb: no indexable chunks found in %q", name)
	}

	embedTexts := make([]string, len(pieces))
	for i, p := range pieces {
		if p.Heading != "" {
			embedTexts[i] = p.Heading + "\n" + p.Text
		} else {
			embedTexts[i] = p.Text
		}
	}

	emb, err := s.getEmbedder()
	if err != nil {
		return store.SourceSummary{}, err
	}

	vecs, err := emb.EmbedBatch(ctx, embedTexts)
	if err != nil {
		return store.SourceSummary{}, fmt.Errorf("kb: embed chunks for %q: %w", name, err)
	}
	if len(vecs) != len(pieces) {
		return store.SourceSummary{}, fmt.Errorf("kb: embedding count mismatch (%d vs %d)", len(vecs), len(pieces))
	}

	chunksIn := make([]store.ChunkInput, len(pieces))
	for i, p := range pieces {
		chunksIn[i] = store.ChunkInput{
			Index:     p.Index,
			Heading:   p.Heading,
			Content:   p.Text,
			Embedding: vecs[i],
		}
	}

	summary := previewText(pieces[0].Text, 120)
	return s.upsertSourceWithDisk(ctx, store.SourceInput{
		ID:          id,
		Name:        name,
		Kind:        "text",
		MIME:        mime,
		SizeBytes:   int64(len(raw)),
		Summary:     summary,
		Origin:      meta.Origin,
		SourcePath:  meta.SourcePath,
		ContentHash: hash,
		Collection:  meta.Collection,
		Chunks:      chunksIn,
	}, raw)
}

// IngestImage embeds raw image bytes into the shared multimodal vector space and stores them.
func (s *Service) IngestImage(ctx context.Context, id, name, mime string, data []byte, caption string) (store.SourceSummary, error) {
	return s.ingestImageWithMeta(ctx, name, mime, data, IngestMeta{ID: id, Caption: caption})
}

func (s *Service) ingestImageWithMeta(ctx context.Context, name, mime string, data []byte, meta IngestMeta) (store.SourceSummary, error) {
	if len(data) == 0 {
		return store.SourceSummary{}, fmt.Errorf("kb: image %q is empty", name)
	}
	if mime == "" {
		mime = "image/png"
	}
	id := meta.ID
	if id == "" {
		id = makeSourceID(name, data)
	}
	hash := meta.ContentHash
	if hash == "" {
		hash = sha256Hex(data)
	}

	emb, err := s.getEmbedder()
	if err != nil {
		return store.SourceSummary{}, err
	}

	vec, err := emb.EmbedImage(ctx, data, mime)
	if err != nil {
		return store.SourceSummary{}, fmt.Errorf("kb: embed image %q: %w", name, err)
	}

	desc := strings.TrimSpace(meta.Caption)
	if desc == "" {
		desc = fmt.Sprintf("Visual source %s (%s)", name, mime)
	}

	return s.upsertSourceWithDisk(ctx, store.SourceInput{
		ID:          id,
		Name:        name,
		Kind:        "image",
		MIME:        mime,
		SizeBytes:   int64(len(data)),
		Summary:     previewText(desc, 120),
		Origin:      meta.Origin,
		SourcePath:  meta.SourcePath,
		ContentHash: hash,
		Collection:  meta.Collection,
		Chunks: []store.ChunkInput{
			{
				Index:     0,
				Heading:   "Image: " + name,
				Content:   desc,
				Embedding: vec,
			},
		},
	}, data)
}

// IngestAudio transcribes spoken audio via Gemma 4, chunks the transcript, and embeds it.
func (s *Service) IngestAudio(ctx context.Context, id, name, mime string, data []byte) (store.SourceSummary, error) {
	return s.ingestAudioWithMeta(ctx, name, mime, data, IngestMeta{ID: id})
}

func (s *Service) ingestAudioWithMeta(ctx context.Context, name, mime string, data []byte, meta IngestMeta) (store.SourceSummary, error) {
	gen, err := s.getGenerator()
	if err != nil {
		return store.SourceSummary{}, err
	}
	emb, embErr := s.getEmbedder()
	if embErr != nil {
		return store.SourceSummary{}, embErr
	}
	if len(data) == 0 {
		return store.SourceSummary{}, fmt.Errorf("kb: audio %q is empty", name)
	}
	if mime == "" {
		mime = "audio/wav"
	}
	id := meta.ID
	if id == "" {
		id = makeSourceID(name, data)
	}
	hash := meta.ContentHash
	if hash == "" {
		hash = sha256Hex(data)
	}

	transcript, err := gen.TranscribeAudio(ctx, data, mime)
	if err != nil {
		return store.SourceSummary{}, fmt.Errorf("kb: transcribe audio %q: %w", name, err)
	}
	if strings.TrimSpace(transcript) == "" {
		transcript = "(no spoken words transcribed)"
	}

	pieces := chunk.SplitText(transcript, s.chunkOpts)
	if len(pieces) == 0 {
		pieces = []chunk.Piece{{Index: 0, Heading: "Transcript", Text: transcript}}
	}

	embedTexts := make([]string, len(pieces))
	for i, p := range pieces {
		embedTexts[i] = p.Text
	}
	vecs, err := emb.EmbedBatch(ctx, embedTexts)
	if err != nil {
		return store.SourceSummary{}, fmt.Errorf("kb: embed transcript for %q: %w", name, err)
	}

	chunksIn := make([]store.ChunkInput, len(pieces))
	for i, p := range pieces {
		heading := p.Heading
		if heading == "" {
			heading = "Audio Transcript: " + name
		}
		chunksIn[i] = store.ChunkInput{
			Index:     p.Index,
			Heading:   heading,
			Content:   p.Text,
			Embedding: vecs[i],
		}
	}

	return s.upsertSourceWithDisk(ctx, store.SourceInput{
		ID:          id,
		Name:        name,
		Kind:        "audio",
		MIME:        mime,
		SizeBytes:   int64(len(data)),
		Summary:     previewText(transcript, 120),
		Origin:      meta.Origin,
		SourcePath:  meta.SourcePath,
		ContentHash: hash,
		Collection:  meta.Collection,
		Chunks:      chunksIn,
	}, data)
}

// IngestUploaded dispatches raw uploaded bytes according to filename extension.
func (s *Service) IngestUploaded(ctx context.Context, name string, data []byte, meta IngestMeta) (sum store.SourceSummary, retErr error) {
	if len(data) == 0 {
		return store.SourceSummary{}, fmt.Errorf("kb: file %q is empty", name)
	}
	kind, mime, ok := ClassifyFile(name)
	if !ok {
		return store.SourceSummary{}, fmt.Errorf("kb: unsupported file extension for %q", filepath.Base(name))
	}
	if meta.Origin == "" {
		meta.Origin = "upload"
	}
	if _, err := s.getEmbedder(); err != nil {
		return store.SourceSummary{}, err
	}
	if kind == "audio" || (kind == "video" && s.HasLLM()) {
		if _, err := s.getGenerator(); err != nil {
			return store.SourceSummary{}, err
		}
	}
	baseName := filepath.Base(name)
	s.beginIndexOp(false, meta.Collection, baseName)
	defer func() {
		s.endIndexOp(retErr)
	}()
	return s.ingestByKind(ctx, baseName, kind, mime, data, meta)
}

// UpsertDirect ingests a source pushed directly through the HTTP upsert API.
func (s *Service) UpsertDirect(ctx context.Context, req UpsertRequest) (store.SourceSummary, error) {
	name := strings.TrimSpace(req.Name)
	if name == "" && strings.TrimSpace(req.Path) != "" {
		name = filepath.Base(req.Path)
	}
	if name == "" {
		return store.SourceSummary{}, fmt.Errorf("kb: upsert requires name or path")
	}

	var data []byte
	switch {
	case req.ContentBase64 != "":
		raw, err := base64.StdEncoding.DecodeString(req.ContentBase64)
		if err != nil {
			return store.SourceSummary{}, fmt.Errorf("kb: invalid content_base64: %w", err)
		}
		data = raw
	case req.Content != "":
		data = []byte(req.Content)
	default:
		return store.SourceSummary{}, fmt.Errorf("kb: upsert requires content or content_base64")
	}

	kind := strings.ToLower(strings.TrimSpace(req.Kind))
	mime := strings.TrimSpace(req.MIME)
	if kind == "" || mime == "" {
		cKind, cMIME, ok := ClassifyFile(name)
		if !ok {
			if kind == "" {
				kind = "text"
			}
			if mime == "" {
				mime = "text/plain; charset=utf-8"
			}
		} else {
			if kind == "" {
				kind = cKind
			}
			if mime == "" {
				mime = cMIME
			}
		}
	}

	id := strings.TrimSpace(req.ID)
	if id == "" {
		if strings.TrimSpace(req.Path) != "" {
			id = pathSourceID(req.Path)
		} else {
			id = makeSourceID(name, data)
		}
	}

	return s.ingestByKind(ctx, name, kind, mime, data, IngestMeta{
		ID:          id,
		Origin:      "api",
		SourcePath:  req.Path,
		ContentHash: sha256Hex(data),
		Collection:  req.Collection,
		Caption:     req.Caption,
	})
}

func (s *Service) ingestVideoWithMeta(ctx context.Context, name, mime string, data []byte, meta IngestMeta) (store.SourceSummary, error) {
	if len(data) == 0 {
		return store.SourceSummary{}, fmt.Errorf("kb: video %q is empty", name)
	}
	if !s.canExtractVideo() {
		return store.SourceSummary{}, ErrFFmpegMissing
	}
	if mime == "" {
		mime = "video/mp4"
	}
	id := meta.ID
	if id == "" {
		id = makeSourceID(name, data)
	}
	hash := meta.ContentHash
	if hash == "" {
		hash = sha256Hex(data)
	}
	meta.ID = id
	meta.ContentHash = hash

	createdManaged, err := s.ensureDiskSource(&meta, id, name, data)
	if err != nil {
		return store.SourceSummary{}, err
	}
	sum, inErr := s.ingestVideoPathWithMeta(ctx, name, mime, meta.SourcePath, int64(len(data)), meta)
	if inErr != nil {
		if createdManaged != "" {
			_ = os.Remove(createdManaged)
		}
		return store.SourceSummary{}, inErr
	}
	return sum, nil
}

func (s *Service) ingestVideoPathWithMeta(ctx context.Context, name, mime, videoPath string, sizeBytes int64, meta IngestMeta) (store.SourceSummary, error) {
	emb, err := s.getEmbedder()
	if err != nil {
		return store.SourceSummary{}, err
	}
	gen, genErr := s.getGenerator()
	if genErr != nil && !errors.Is(genErr, ErrLLMDisabled) {
		return store.SourceSummary{}, genErr
	}

	extractor := s.videoExtractor
	if extractor == nil {
		extractor = extractVideoWithFFmpeg
	}
	if mime == "" {
		mime = "video/mp4"
	}

	segments, err := extractor(ctx, videoPath, gen != nil)
	if err != nil {
		return store.SourceSummary{}, err
	}
	if len(segments) == 0 {
		return store.SourceSummary{}, fmt.Errorf("kb: no video segments extracted from %q", name)
	}

	chunksIn := make([]store.ChunkInput, 0, len(segments))
	for _, seg := range segments {
		if len(seg.Frames) == 0 {
			continue
		}
		vec, embErr := emb.EmbedImages(ctx, seg.Frames)
		if embErr != nil {
			return store.SourceSummary{}, fmt.Errorf("kb: embed frames for %q [%s]: %w", name, seg.Heading, embErr)
		}

		content := fmt.Sprintf("Visual video segment %s (%s)", seg.Heading, name)
		if gen != nil && len(seg.AudioWAV) > 0 {
			transcript, trErr := gen.TranscribeAudio(ctx, seg.AudioWAV, "audio/wav")
			if trErr != nil {
				if ctxErr := ctx.Err(); ctxErr != nil {
					return store.SourceSummary{}, ctxErr
				}
			} else if trimmed := strings.TrimSpace(transcript); trimmed != "" {
				content = fmt.Sprintf("Video segment %s (%s): %s", seg.Heading, name, trimmed)
			}
		}

		framesIn := make([]store.FrameInput, len(seg.Frames))
		for fi, fr := range seg.Frames {
			framesIn[fi] = store.FrameInput{
				Index: fi,
				MIME:  fr.MIME,
				Data:  fr.Data,
			}
		}

		chunksIn = append(chunksIn, store.ChunkInput{
			Index:     seg.Index,
			Heading:   seg.Heading,
			Content:   content,
			Embedding: vec,
			Frames:    framesIn,
		})
	}
	if len(chunksIn) == 0 || len(chunksIn[0].Frames) == 0 {
		return store.SourceSummary{}, fmt.Errorf("kb: no indexable video frames found in %q", name)
	}

	prev, prevErr := s.store.GetSource(ctx, meta.ID)
	src, err := s.store.UpsertSource(ctx, store.SourceInput{
		ID:          meta.ID,
		Name:        name,
		Kind:        "video",
		MIME:        mime,
		SizeBytes:   sizeBytes,
		Summary:     previewText(chunksIn[0].Content, 120),
		Origin:      meta.Origin,
		SourcePath:  meta.SourcePath,
		ContentHash: meta.ContentHash,
		Collection:  meta.Collection,
		Chunks:      chunksIn,
	})
	if err != nil {
		return store.SourceSummary{}, err
	}
	if prevErr == nil && prev.SourcePath != "" && prev.SourcePath != src.SourcePath {
		s.removeManagedFile(prev)
	}
	return src, nil
}

func (s *Service) upsertSourceWithDisk(ctx context.Context, in store.SourceInput, data []byte) (store.SourceSummary, error) {
	prev, prevErr := s.store.GetSource(ctx, in.ID)

	meta := IngestMeta{
		Origin:     in.Origin,
		SourcePath: in.SourcePath,
	}
	createdManaged, err := s.ensureDiskSource(&meta, in.ID, in.Name, data)
	if err != nil {
		return store.SourceSummary{}, err
	}
	in.Origin = meta.Origin
	in.SourcePath = meta.SourcePath

	src, err := s.store.UpsertSource(ctx, in)
	if err != nil {
		if createdManaged != "" {
			_ = os.Remove(createdManaged)
		}
		return store.SourceSummary{}, err
	}
	if prevErr == nil && prev.SourcePath != "" && prev.SourcePath != src.SourcePath {
		s.removeManagedFile(prev)
	}
	return src, nil
}

func (s *Service) ensureDiskSource(meta *IngestMeta, id, name string, data []byte) (createdManaged string, err error) {
	if meta.Origin == "file" && meta.SourcePath != "" {
		return "", nil
	}
	if meta.Origin == "" {
		meta.Origin = "upload"
	}
	managedPath, writeErr := s.writeManagedFile(id, name, data)
	if writeErr != nil {
		return "", writeErr
	}
	meta.SourcePath = managedPath
	return managedPath, nil
}

func (s *Service) writeManagedFile(id, name string, data []byte) (string, error) {
	if strings.TrimSpace(s.filesDir) == "" {
		return "", fmt.Errorf("kb: managed files directory is not configured")
	}
	if err := os.MkdirAll(s.filesDir, 0o755); err != nil {
		return "", fmt.Errorf("kb: create managed files dir: %w", err)
	}
	dest := filepath.Clean(filepath.Join(s.filesDir, sanitizeFileID(id)+safeExt(name)))
	if !isPathWithin(s.filesDir, dest) {
		return "", fmt.Errorf("kb: unsafe managed file path %q", dest)
	}
	if err := os.WriteFile(dest, data, 0o600); err != nil {
		return "", fmt.Errorf("kb: write managed file %q: %w", name, err)
	}
	return dest, nil
}

func (s *Service) removeManagedFile(src store.SourceSummary) {
	if src.Origin == "file" || strings.TrimSpace(src.SourcePath) == "" {
		return
	}
	if !isPathWithin(s.filesDir, src.SourcePath) {
		return
	}
	_ = os.Remove(src.SourcePath)
}

func isPathWithin(baseDir, targetPath string) bool {
	absBase, err := filepath.Abs(baseDir)
	if err != nil {
		return false
	}
	absTarget, err := filepath.Abs(targetPath)
	if err != nil {
		return false
	}
	rel, err := filepath.Rel(absBase, absTarget)
	if err != nil {
		return false
	}
	return rel != "." && rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator))
}

func sanitizeFileID(id string) string {
	var b strings.Builder
	for _, r := range id {
		switch {
		case (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '-' || r == '_':
			b.WriteRune(r)
		default:
			b.WriteByte('_')
		}
	}
	out := strings.Trim(b.String(), "_")
	if out == "" {
		return "source"
	}
	return out
}

func safeExt(name string) string {
	ext := filepath.Ext(filepath.Base(name))
	if len(ext) > 16 || strings.ContainsAny(ext, `/\:*?"<>| `) {
		return ""
	}
	return ext
}

func (s *Service) ingestByKind(ctx context.Context, name, kind, mime string, data []byte, meta IngestMeta) (store.SourceSummary, error) {
	switch kind {
	case "text":
		return s.ingestTextWithMeta(ctx, name, mime, string(data), meta)
	case "image":
		return s.ingestImageWithMeta(ctx, name, mime, data, meta)
	case "audio":
		return s.ingestAudioWithMeta(ctx, name, mime, data, meta)
	case "video":
		return s.ingestVideoWithMeta(ctx, name, mime, data, meta)
	default:
		return store.SourceSummary{}, fmt.Errorf("kb: unsupported source kind %q", kind)
	}
}

// Search runs hybrid BM25 + dense vector retrieval over the knowledge store.
func (s *Service) Search(ctx context.Context, req SearchRequest) ([]store.Hit, error) {
	if strings.TrimSpace(req.Query) == "" {
		return nil, fmt.Errorf("kb: search query is empty")
	}
	topK := req.TopK
	if topK <= 0 {
		topK = s.defaultTopK
	}
	alpha := s.defaultAlpha
	if req.Alpha != nil {
		alpha = *req.Alpha
	}
	if alpha < 0 {
		alpha = 0
	}
	if alpha > 1 {
		alpha = 1
	}
	dim := req.Dim
	if dim <= 0 {
		dim = s.defaultDim
	}

	var queryVec []float32
	if alpha > 0 {
		emb, err := s.getEmbedder()
		if err != nil {
			return nil, err
		}
		vec, err := emb.EmbedText(ctx, req.Query, 0)
		if err != nil {
			return nil, fmt.Errorf("kb: embed search query: %w", err)
		}
		queryVec = vec
	}

	return s.store.HybridSearch(ctx, store.SearchOptions{
		Query:       req.Query,
		QueryVec:    queryVec,
		SourceIDs:   req.SourceIDs,
		Collections: req.Collections,
		TopK:        topK,
		Alpha:       alpha,
		Dim:         dim,
	})
}

// AskStream executes either Hybrid lookup or Agentic Tool-Calling and streams events.
func (s *Service) AskStream(ctx context.Context, req AskRequest, emit func(engine.StreamEvent)) (AskResult, error) {
	gen, err := s.getGenerator()
	if err != nil {
		return AskResult{}, err
	}
	if _, embErr := s.getEmbedder(); embErr != nil {
		return AskResult{}, embErr
	}
	if strings.TrimSpace(req.Question) == "" {
		return AskResult{}, fmt.Errorf("kb: question is empty")
	}
	mode := req.Mode
	if mode == "" {
		mode = "hybrid"
	}

	if mode == "agentic" {
		return s.askAgenticStream(ctx, gen, req, emit)
	}
	return s.askHybridStream(ctx, gen, req, emit)
}

func (s *Service) askHybridStream(ctx context.Context, gen engine.Generator, req AskRequest, emit func(engine.StreamEvent)) (AskResult, error) {
	hits, err := s.Search(ctx, SearchRequest{
		Query:       req.Question,
		SourceIDs:   req.SourceIDs,
		Collections: req.Collections,
		TopK:        req.TopK,
		Alpha:       req.Alpha,
		Dim:         req.Dim,
	})
	if err != nil {
		return AskResult{}, err
	}

	emitSafe(emit, engine.StreamEvent{
		Type:    "evidence",
		Payload: hits,
	})

	groundedImgs, imgInputs, hasVideo, err := s.loadHitImages(ctx, hits)
	if err != nil {
		return AskResult{}, err
	}

	sysPrompt, userPrompt := engine.BuildHybridPrompt(req.Question, hits, groundedImgs)
	budget := req.VisualTokenBudget
	if budget <= 0 {
		budget = s.defaultVisualBudget
	}
	if hasVideo && (budget <= 0 || budget > videoVisualTokenBudget) {
		budget = videoVisualTokenBudget
	}

	res, err := gen.GenerateStream(ctx, engine.GenerateRequest{
		SystemPrompt:      sysPrompt,
		Prompt:            userPrompt,
		Images:            imgInputs,
		Thinking:          req.Thinking,
		ThinkingBudget:    req.ThinkingBudget,
		VisualTokenBudget: budget,
		MaxOutputTokens:   req.MaxOutputTokens,
	}, emit)
	if err != nil {
		return AskResult{}, err
	}

	tel := res.Telemetry
	emitSafe(emit, engine.StreamEvent{
		Type:      "done",
		Text:      res.Text,
		Citations: res.Citations,
		Telemetry: &tel,
	})

	return AskResult{
		Text:      res.Text,
		Mode:      "hybrid",
		Hits:      hits,
		Citations: res.Citations,
		Telemetry: res.Telemetry,
	}, nil
}

func (s *Service) askAgenticStream(ctx context.Context, gen engine.Generator, req AskRequest, emit func(engine.StreamEvent)) (AskResult, error) {
	sysPrompt, userPrompt := engine.BuildAgenticPrompt(req.Question, req.SourceIDs)
	topKDefault := req.TopK
	if topKDefault <= 0 {
		topKDefault = 4
	}

	var mu sync.Mutex
	collected := make(map[int64]store.Hit)

	recordHits := func(newHits []store.Hit) {
		if len(newHits) == 0 {
			return
		}
		mu.Lock()
		for _, h := range newHits {
			if prev, ok := collected[h.ChunkID]; !ok || h.Score > prev.Score {
				collected[h.ChunkID] = h
			}
		}
		snapshot := mapToSortedHits(collected)
		mu.Unlock()
		emitSafe(emit, engine.StreamEvent{
			Type:    "evidence",
			Payload: snapshot,
		})
	}

	searchTool := func(callCtx context.Context, query string, topK int) (string, error) {
		k := topK
		if k <= 0 {
			k = topKDefault
		}
		hits, searchErr := s.Search(callCtx, SearchRequest{
			Query:       query,
			SourceIDs:   req.SourceIDs,
			Collections: req.Collections,
			TopK:        k,
			Alpha:       req.Alpha,
			Dim:         req.Dim,
		})
		if searchErr != nil {
			return "", searchErr
		}
		recordHits(hits)
		return formatToolHits(hits), nil
	}

	readTool := func(callCtx context.Context, sourceID string) (string, error) {
		src, chunks, readErr := s.store.GetSourceChunks(callCtx, sourceID)
		if readErr != nil {
			return "", readErr
		}
		recordHits(chunks)
		return formatSourcePassages(src, chunks), nil
	}

	listTool := func(callCtx context.Context) (string, error) {
		list, listErr := s.store.ListSources(callCtx)
		if listErr != nil {
			return "", listErr
		}
		colFilter := make(map[string]struct{}, len(req.Collections))
		for _, c := range req.Collections {
			colFilter[c] = struct{}{}
		}
		var b strings.Builder
		matched := 0
		for _, item := range list {
			if len(colFilter) > 0 {
				if _, ok := colFilter[item.Collection]; !ok {
					continue
				}
			}
			matched++
			fmt.Fprintf(&b, "- id=%s name=%s collection=%s kind=%s chunks=%d summary=%q\n",
				item.ID, item.Name, item.Collection, item.Kind, item.ChunkCount, item.Summary)
		}
		if matched == 0 {
			return "No matching sources found in current scope.", nil
		}
		return b.String(), nil
	}

	res, err := gen.GenerateStream(ctx, engine.GenerateRequest{
		SystemPrompt:    sysPrompt,
		Prompt:          userPrompt,
		Thinking:        req.Thinking,
		ThinkingBudget:  req.ThinkingBudget,
		MaxOutputTokens: req.MaxOutputTokens,
		EnableTools:     true,
		SearchTool:      searchTool,
		ReadTool:        readTool,
		ListTool:        listTool,
	}, emit)
	if err != nil {
		return AskResult{}, err
	}

	mu.Lock()
	finalHits := mapToSortedHits(collected)
	mu.Unlock()

	tel := res.Telemetry
	emitSafe(emit, engine.StreamEvent{
		Type:      "done",
		Text:      res.Text,
		Citations: res.Citations,
		Telemetry: &tel,
	})

	return AskResult{
		Text:      res.Text,
		Mode:      "agentic",
		Hits:      finalHits,
		Citations: res.Citations,
		Telemetry: res.Telemetry,
	}, nil
}

// CompareStream executes retrieval once and runs Fast and Thinking passes sequentially
// over the identical grounded context so users can inspect latency vs. depth side-by-side.
func (s *Service) CompareStream(ctx context.Context, req AskRequest, emit func(CompareEvent)) error {
	gen, err := s.getGenerator()
	if err != nil {
		return err
	}
	if _, embErr := s.getEmbedder(); embErr != nil {
		return embErr
	}
	if strings.TrimSpace(req.Question) == "" {
		return fmt.Errorf("kb: question is empty")
	}

	hits, err := s.Search(ctx, SearchRequest{
		Query:       req.Question,
		SourceIDs:   req.SourceIDs,
		Collections: req.Collections,
		TopK:        req.TopK,
		Alpha:       req.Alpha,
		Dim:         req.Dim,
	})
	if err != nil {
		return err
	}

	emitCompare(emit, CompareEvent{
		Lane: "shared",
		Type: "evidence", Payload: hits,
	})

	groundedImgs, imgInputs, hasVideo, err := s.loadHitImages(ctx, hits)
	if err != nil {
		return err
	}

	sysPrompt, userPrompt := engine.BuildHybridPrompt(req.Question, hits, groundedImgs)
	budget := req.VisualTokenBudget
	if budget <= 0 {
		budget = s.defaultVisualBudget
	}
	if hasVideo && (budget <= 0 || budget > videoVisualTokenBudget) {
		budget = videoVisualTokenBudget
	}

	lanes := []struct {
		name     string
		thinking bool
	}{
		{name: "fast", thinking: false},
		{name: "thinking", thinking: true},
	}

	for _, lane := range lanes {
		laneName := lane.name
		res, genErr := gen.GenerateStream(ctx, engine.GenerateRequest{
			SystemPrompt:      sysPrompt,
			Prompt:            userPrompt,
			Images:            imgInputs,
			Thinking:          lane.thinking,
			ThinkingBudget:    req.ThinkingBudget,
			VisualTokenBudget: budget,
			MaxOutputTokens:   req.MaxOutputTokens,
		}, func(ev engine.StreamEvent) {
			emitCompare(emit, CompareEvent{Lane: laneName, StreamEvent: ev})
		})
		if genErr != nil {
			emitCompare(emit, CompareEvent{
				Lane: laneName,
				Type: "error", Error: genErr.Error(),
			})
			return genErr
		}
		tel := res.Telemetry
		emitCompare(emit, CompareEvent{
			Lane:      laneName,
			Type:      "done",
			Text:      res.Text,
			Citations: res.Citations,
			Telemetry: &tel,
		})
	}
	return nil
}

func (s *Service) loadHitImages(ctx context.Context, hits []store.Hit) ([]engine.GroundedImage, []engine.ImageInput, bool, error) {
	seenSources := make(map[string]struct{})
	seenChunks := make(map[int64]struct{})
	var grounded []engine.GroundedImage
	var inputs []engine.ImageInput
	stillCount := 0
	hasVideo := false

	appendVisual := func(sourceID, name, mime string, data []byte) {
		if len(data) == 0 || len(inputs) >= maxAttachedFrames {
			return
		}
		tag := fmt.Sprintf("[img-%d]", len(grounded)+1)
		grounded = append(grounded, engine.GroundedImage{
			Tag:      tag,
			SourceID: sourceID,
			Name:     name,
			MIME:     mime,
			Data:     data,
		})
		inputs = append(inputs, engine.ImageInput{
			Name: name,
			MIME: mime,
			Data: data,
		})
	}

	for _, h := range hits {
		if len(inputs) >= maxAttachedFrames {
			break
		}
		switch h.Kind {
		case "image":
			if stillCount >= maxAttachedImages {
				continue
			}
			if _, dup := seenSources[h.SourceID]; dup {
				continue
			}
			seenSources[h.SourceID] = struct{}{}
			if strings.TrimSpace(h.SourcePath) == "" {
				continue
			}
			data, readErr := os.ReadFile(h.SourcePath)
			if readErr != nil {
				if errors.Is(readErr, os.ErrNotExist) {
					continue
				}
				return nil, nil, false, readErr
			}
			if len(data) > 0 {
				mime := h.MIME
				if mime == "" {
					mime = "image/png"
				}
				stillCount++
				appendVisual(h.SourceID, h.SourceName, mime, data)
			}
		case "video":
			if _, dup := seenChunks[h.ChunkID]; dup {
				continue
			}
			seenChunks[h.ChunkID] = struct{}{}
			frames, err := s.store.GetChunkFrames(ctx, h.ChunkID)
			if err != nil {
				return nil, nil, false, err
			}
			for _, f := range frames {
				if len(inputs) >= maxAttachedFrames {
					break
				}
				label := fmt.Sprintf("%s @ %s (frame %d)", h.SourceName, h.Heading, f.Index+1)
				appendVisual(h.SourceID, label, f.MIME, f.Data)
				hasVideo = true
			}
		}
	}
	return grounded, inputs, hasVideo, nil
}

func emitSafe(emit func(engine.StreamEvent), ev engine.StreamEvent) {
	if emit != nil {
		emit(ev)
	}
}

func emitCompare(emit func(CompareEvent), ev CompareEvent) {
	if emit != nil {
		emit(ev)
	}
}

func formatToolHits(hits []store.Hit) string {
	if len(hits) == 0 {
		return "No matching passages found."
	}
	var b strings.Builder
	for i, h := range hits {
		fmt.Fprintf(&b, "[%d] source_id=%s name=%s collection=%s kind=%s heading=%q score=%.4f\n%s\n\n",
			i+1, h.SourceID, h.SourceName, h.Collection, h.Kind, h.Heading, h.Score, h.Content)
	}
	return b.String()
}

func formatSourcePassages(src store.SourceSummary, chunks []store.Hit) string {
	var b strings.Builder
	fmt.Fprintf(&b, "Source %s (%s, kind=%s):\n", src.Name, src.ID, src.Kind)
	const maxChars = 4000
	for _, ch := range chunks {
		part := fmt.Sprintf("- [%d] %s: %s\n", ch.ChunkIndex+1, ch.Heading, ch.Content)
		if b.Len()+len(part) > maxChars {
			b.WriteString("...(truncated)\n")
			break
		}
		b.WriteString(part)
	}
	return b.String()
}

func mapToSortedHits(m map[int64]store.Hit) []store.Hit {
	out := make([]store.Hit, 0, len(m))
	for _, h := range m {
		out = append(out, h)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Score != out[j].Score {
			return out[i].Score > out[j].Score
		}
		return out[i].ChunkID < out[j].ChunkID
	})
	return out
}

func sha256Hex(raw []byte) string {
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}

func pathSourceID(path string) string {
	sum := sha256.Sum256([]byte(filepath.Clean(path)))
	return "file-" + hex.EncodeToString(sum[:8])
}

func makeSourceID(name string, raw []byte) string {
	base := strings.TrimSuffix(filepath.Base(name), filepath.Ext(name))
	var slug strings.Builder
	for _, r := range strings.ToLower(base) {
		switch {
		case r >= 'a' && r <= 'z', r >= '0' && r <= '9':
			slug.WriteRune(r)
		case r == '-' || r == '_' || r == ' ':
			slug.WriteByte('-')
		}
		if slug.Len() >= 24 {
			break
		}
	}
	prefix := strings.Trim(slug.String(), "-")
	if prefix == "" {
		prefix = "src"
	}
	sum := sha256.Sum256(raw)
	return prefix + "-" + hex.EncodeToString(sum[:4])
}

func previewText(s string, maxLen int) string {
	one := strings.Join(strings.Fields(s), " ")
	if len(one) <= maxLen {
		return one
	}
	return one[:maxLen-3] + "..."
}
