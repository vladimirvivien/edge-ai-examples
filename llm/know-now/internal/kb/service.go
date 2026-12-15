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
	"path/filepath"
	"sort"
	"strings"
	"sync"

	"github.com/vladimirvivien/edge-ai-examples/llm/know-now/internal/chunk"
	"github.com/vladimirvivien/edge-ai-examples/llm/know-now/internal/engine"
	"github.com/vladimirvivien/edge-ai-examples/llm/know-now/internal/samples"
	"github.com/vladimirvivien/edge-ai-examples/llm/know-now/internal/store"
)

const (
	defaultTopK              = 5
	defaultAlpha             = 0.5
	defaultVisualTokenBudget = 280
	maxAttachedImages        = 2
)

// ErrLLMDisabled indicates an operation requiring the generative model was
// requested while running without a configured generator (-no-llm or search mode).
var ErrLLMDisabled = errors.New("kb: generative model is disabled in search-only mode")

// Status describes loaded models and indexed SQLite workspace counts.
type Status struct {
	LLM         engine.ModelSummary       `json:"llm"`
	LLMEnabled  bool                      `json:"llm_enabled"`
	Embedder    engine.ModelSummary       `json:"embedder"`
	Stats       store.Stats               `json:"stats"`
	Collections []store.CollectionSummary `json:"collections,omitempty"`
	SyncSources int                       `json:"sync_sources"`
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

// Service coordinates SQLite storage, embeddings, and local LLM inference.
type Service struct {
	store               *store.Store
	embedder            engine.Embedder
	generator           engine.Generator
	chunkOpts           chunk.Options
	defaultTopK         int
	defaultAlpha        float64
	defaultDim          int
	defaultVisualBudget int
	syncSources         []SyncSourceSpec
	syncMu              sync.Mutex
}

// NewService constructs a knowledge Service. gen may be nil for search-only mode.
func NewService(st *store.Store, emb engine.Embedder, gen engine.Generator, opts ...ServiceOption) *Service {
	s := &Service{
		store:               st,
		embedder:            emb,
		generator:           gen,
		defaultTopK:         defaultTopK,
		defaultAlpha:        defaultAlpha,
		defaultVisualBudget: defaultVisualTokenBudget,
	}
	for _, opt := range opts {
		if opt != nil {
			opt(s)
		}
	}
	return s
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
	llmSummary := engine.ModelSummary{Name: "disabled", Backend: "none"}
	if s.generator != nil {
		llmSummary = s.generator.Capabilities()
	}
	return Status{
		LLM:         llmSummary,
		LLMEnabled:  s.generator != nil,
		Embedder:    s.embedder.Capabilities(),
		Stats:       stats,
		Collections: cols,
		SyncSources: len(s.syncSources),
	}, nil
}

// HasLLM reports whether a generative language model is configured.
func (s *Service) HasLLM() bool {
	return s.generator != nil
}

// ListCollections returns indexed source and chunk counts grouped by collection.
func (s *Service) ListCollections(ctx context.Context) ([]store.CollectionSummary, error) {
	return s.store.ListCollections(ctx)
}

// ListSources returns all indexed sources.
func (s *Service) ListSources(ctx context.Context) ([]store.SourceSummary, error) {
	return s.store.ListSources(ctx)
}

// DeleteSource deletes a source and its chunks by ID.
func (s *Service) DeleteSource(ctx context.Context, id string) error {
	return s.store.DeleteSource(ctx, id)
}

// GetSourceRaw returns stored raw bytes and MIME metadata for source id.
func (s *Service) GetSourceRaw(ctx context.Context, id string) (mime, name string, data []byte, err error) {
	return s.store.GetSourceRaw(ctx, id)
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

	vecs, err := s.embedder.EmbedBatch(ctx, embedTexts)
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
	return s.store.UpsertSource(ctx, store.SourceInput{
		ID:          id,
		Name:        name,
		Kind:        "text",
		MIME:        mime,
		RawBytes:    raw,
		Summary:     summary,
		Origin:      meta.Origin,
		SourcePath:  meta.SourcePath,
		ContentHash: hash,
		Collection:  meta.Collection,
		Chunks:      chunksIn,
	})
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

	vec, err := s.embedder.EmbedImage(ctx, data, mime)
	if err != nil {
		return store.SourceSummary{}, fmt.Errorf("kb: embed image %q: %w", name, err)
	}

	desc := strings.TrimSpace(meta.Caption)
	if desc == "" {
		desc = fmt.Sprintf("Visual source %s (%s)", name, mime)
	}

	return s.store.UpsertSource(ctx, store.SourceInput{
		ID:          id,
		Name:        name,
		Kind:        "image",
		MIME:        mime,
		RawBytes:    data,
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
	})
}

// IngestAudio transcribes spoken audio via Gemma 4, chunks the transcript, and embeds it.
func (s *Service) IngestAudio(ctx context.Context, id, name, mime string, data []byte) (store.SourceSummary, error) {
	return s.ingestAudioWithMeta(ctx, name, mime, data, IngestMeta{ID: id})
}

func (s *Service) ingestAudioWithMeta(ctx context.Context, name, mime string, data []byte, meta IngestMeta) (store.SourceSummary, error) {
	if s.generator == nil {
		return store.SourceSummary{}, ErrLLMDisabled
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

	transcript, err := s.generator.TranscribeAudio(ctx, data, mime)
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
	vecs, err := s.embedder.EmbedBatch(ctx, embedTexts)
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

	return s.store.UpsertSource(ctx, store.SourceInput{
		ID:          id,
		Name:        name,
		Kind:        "audio",
		MIME:        mime,
		RawBytes:    data,
		Summary:     previewText(transcript, 120),
		Origin:      meta.Origin,
		SourcePath:  meta.SourcePath,
		ContentHash: hash,
		Collection:  meta.Collection,
		Chunks:      chunksIn,
	})
}

// IngestUploaded dispatches raw uploaded bytes according to filename extension.
func (s *Service) IngestUploaded(ctx context.Context, name string, data []byte, meta IngestMeta) (store.SourceSummary, error) {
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
	return s.ingestByKind(ctx, filepath.Base(name), kind, mime, data, meta)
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

func (s *Service) ingestByKind(ctx context.Context, name, kind, mime string, data []byte, meta IngestMeta) (store.SourceSummary, error) {
	switch kind {
	case "text":
		return s.ingestTextWithMeta(ctx, name, mime, string(data), meta)
	case "image":
		return s.ingestImageWithMeta(ctx, name, mime, data, meta)
	case "audio":
		return s.ingestAudioWithMeta(ctx, name, mime, data, meta)
	default:
		return store.SourceSummary{}, fmt.Errorf("kb: unsupported source kind %q", kind)
	}
}

// LoadSamples loads the bundled Kestrel-X4 Markdown docs and PNG diagrams idempotently.
func (s *Service) LoadSamples(ctx context.Context) ([]store.SourceSummary, error) {
	existingList, err := s.store.ListSources(ctx)
	if err != nil {
		return nil, err
	}
	existing := make(map[string]store.SourceSummary, len(existingList))
	for _, src := range existingList {
		existing[src.ID] = src
	}

	docs, err := samples.Docs()
	if err != nil {
		return nil, err
	}
	diagrams, err := samples.Diagrams()
	if err != nil {
		return nil, err
	}

	var loaded []store.SourceSummary
	for _, d := range docs {
		if src, ok := existing[d.ID]; ok {
			loaded = append(loaded, src)
			continue
		}
		src, inErr := s.ingestTextWithMeta(ctx, d.Name, "text/markdown", d.Content, IngestMeta{
			ID:         d.ID,
			Origin:     "sample",
			Collection: "samples",
		})
		if inErr != nil {
			return nil, fmt.Errorf("load sample doc %s: %w", d.Name, inErr)
		}
		loaded = append(loaded, src)
	}

	for _, img := range diagrams {
		if src, ok := existing[img.ID]; ok {
			loaded = append(loaded, src)
			continue
		}
		src, inErr := s.ingestImageWithMeta(ctx, img.Name, img.MIME, img.Data, IngestMeta{
			ID:         img.ID,
			Origin:     "sample",
			Collection: "samples",
			Caption:    img.Caption,
		})
		if inErr != nil {
			return nil, fmt.Errorf("load sample diagram %s: %w", img.Name, inErr)
		}
		loaded = append(loaded, src)
	}

	return loaded, nil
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
		vec, err := s.embedder.EmbedText(ctx, req.Query, 0)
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
	if s.generator == nil {
		return AskResult{}, ErrLLMDisabled
	}
	if strings.TrimSpace(req.Question) == "" {
		return AskResult{}, fmt.Errorf("kb: question is empty")
	}
	mode := req.Mode
	if mode == "" {
		mode = "hybrid"
	}

	if mode == "agentic" {
		return s.askAgenticStream(ctx, req, emit)
	}
	return s.askHybridStream(ctx, req, emit)
}

func (s *Service) askHybridStream(ctx context.Context, req AskRequest, emit func(engine.StreamEvent)) (AskResult, error) {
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

	groundedImgs, imgInputs, err := s.loadHitImages(ctx, hits)
	if err != nil {
		return AskResult{}, err
	}

	sysPrompt, userPrompt := engine.BuildHybridPrompt(req.Question, hits, groundedImgs)
	budget := req.VisualTokenBudget
	if budget <= 0 {
		budget = s.defaultVisualBudget
	}

	res, err := s.generator.GenerateStream(ctx, engine.GenerateRequest{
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

func (s *Service) askAgenticStream(ctx context.Context, req AskRequest, emit func(engine.StreamEvent)) (AskResult, error) {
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

	res, err := s.generator.GenerateStream(ctx, engine.GenerateRequest{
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
	if s.generator == nil {
		return ErrLLMDisabled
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

	groundedImgs, imgInputs, err := s.loadHitImages(ctx, hits)
	if err != nil {
		return err
	}

	sysPrompt, userPrompt := engine.BuildHybridPrompt(req.Question, hits, groundedImgs)
	budget := req.VisualTokenBudget
	if budget <= 0 {
		budget = s.defaultVisualBudget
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
		res, genErr := s.generator.GenerateStream(ctx, engine.GenerateRequest{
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

func (s *Service) loadHitImages(ctx context.Context, hits []store.Hit) ([]engine.GroundedImage, []engine.ImageInput, error) {
	seen := make(map[string]struct{})
	var grounded []engine.GroundedImage
	var inputs []engine.ImageInput

	for _, h := range hits {
		if h.Kind != "image" {
			continue
		}
		if _, dup := seen[h.SourceID]; dup {
			continue
		}
		seen[h.SourceID] = struct{}{}
		mime, name, data, err := s.store.GetSourceRaw(ctx, h.SourceID)
		if err != nil {
			return nil, nil, err
		}
		if len(data) == 0 {
			continue
		}
		tag := fmt.Sprintf("[img-%d]", len(grounded)+1)
		grounded = append(grounded, engine.GroundedImage{
			Tag:      tag,
			SourceID: h.SourceID,
			Name:     name,
			MIME:     mime,
			Data:     data,
		})
		inputs = append(inputs, engine.ImageInput{
			Name: name,
			MIME: mime,
			Data: data,
		})
		if len(grounded) >= maxAttachedImages {
			break
		}
	}
	return grounded, inputs, nil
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
