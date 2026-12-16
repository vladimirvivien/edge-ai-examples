package engine

import (
	"context"
	"fmt"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/vladimirvivien/litertlm-go/pkg/litertlm"
)

const defaultMaxQueueDepth = 8

// Config configures a LiteRT-LM embedder or generator instance.
type Config struct {
	LibDir        string
	ModelPath     string
	Backend       string
	VisionBackend string
	AudioBackend  string
	MaxTokens     int
	MaxQueueDepth int
	CacheDir      string
}

type boundedGate struct {
	sem     chan struct{}
	waiting atomic.Int64
	limit   int64
}

func newBoundedGate(maxQueueDepth int) *boundedGate {
	return &boundedGate{
		sem:   make(chan struct{}, 1),
		limit: int64(maxQueueDepth),
	}
}

func (g *boundedGate) acquire(ctx context.Context) (func(), error) {
	select {
	case g.sem <- struct{}{}:
		return func() { <-g.sem }, nil
	default:
	}

	cur := g.waiting.Add(1)
	if g.limit > 0 && cur > g.limit {
		g.waiting.Add(-1)
		return nil, ErrBusy
	}
	defer g.waiting.Add(-1)

	select {
	case g.sem <- struct{}{}:
		return func() { <-g.sem }, nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

type agentCtxKey struct{}

type agentHooks struct {
	mu     sync.Mutex
	emit   func(StreamEvent)
	search func(ctx context.Context, query string, topK int) (string, error)
	read   func(ctx context.Context, sourceID string) (string, error)
	list   func(ctx context.Context) (string, error)
}

func (h *agentHooks) emitSafe(ev StreamEvent) {
	if h == nil || h.emit == nil {
		return
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	h.emit(ev)
}

// LiteRTEmbedder wraps litertlm.EmbeddingClient with concurrency serialization.
type LiteRTEmbedder struct {
	client  *litertlm.EmbeddingClient
	summary ModelSummary
	gate    *boundedGate
}

// NewLiteRTEmbedder inspects an embedding .litertlm file and opens an EmbeddingClient.
func NewLiteRTEmbedder(ctx context.Context, cfg Config) (*LiteRTEmbedder, error) {
	backend := cfg.Backend
	if backend == "" {
		backend = "cpu"
	}
	if cfg.LibDir != "" {
		if err := litertlm.Load(cfg.LibDir, backend, ""); err != nil {
			return nil, fmt.Errorf("load litert-lm library: %w", err)
		}
		litertlm.SetMinLogLevel(litertlm.LogQuiet)
	}

	caps, err := litertlm.InspectModel(cfg.ModelPath)
	if err != nil {
		return nil, fmt.Errorf("inspect embedding model %q: %w", cfg.ModelPath, err)
	}
	if caps.ModelType != litertlm.ModelTypeEmbedding {
		return nil, fmt.Errorf("model %q has ModelType=%s; an Embedding .litertlm model is required", cfg.ModelPath, caps.ModelType)
	}

	opts := []litertlm.Option{
		litertlm.WithModel(cfg.ModelPath),
		litertlm.WithBackend(backend),
	}
	if cfg.LibDir != "" {
		opts = append(opts, litertlm.WithLib(cfg.LibDir))
	}
	if cfg.CacheDir != "" {
		opts = append(opts, litertlm.WithCacheDir(cfg.CacheDir))
	}
	if caps.SupportsModality(litertlm.ModalityVision) {
		vb := cfg.VisionBackend
		if vb == "" {
			vb = "cpu"
		}
		opts = append(opts, litertlm.WithVisionBackend(vb))
	}
	if caps.SupportsModality(litertlm.ModalityAudio) {
		ab := cfg.AudioBackend
		if ab == "" {
			ab = "cpu"
		}
		opts = append(opts, litertlm.WithAudioBackend(ab))
	}

	client, err := litertlm.NewEmbeddingClient(ctx, opts...)
	if err != nil {
		return nil, fmt.Errorf("open embedding client: %w", err)
	}

	queueDepth := cfg.MaxQueueDepth
	if queueDepth < 0 {
		queueDepth = 0
	} else if cfg.MaxQueueDepth == 0 {
		queueDepth = defaultMaxQueueDepth
	}

	return &LiteRTEmbedder{
		client:  client,
		summary: modelSummaryFromCaps(cfg.ModelPath, backend, caps),
		gate:    newBoundedGate(queueDepth),
	}, nil
}

func (e *LiteRTEmbedder) acquire(ctx context.Context) (func(), error) {
	return e.gate.acquire(ctx)
}

// Capabilities returns metadata about the loaded embedding model.
func (e *LiteRTEmbedder) Capabilities() ModelSummary { return e.summary }

// Close releases the underlying EmbeddingClient.
func (e *LiteRTEmbedder) Close() error {
	if e == nil || e.client == nil {
		return nil
	}
	return e.client.Close()
}

// EmbedText embeds a single text string, optionally truncated to dim via Matryoshka output size.
func (e *LiteRTEmbedder) EmbedText(ctx context.Context, text string, dim int) ([]float32, error) {
	release, err := e.acquire(ctx)
	if err != nil {
		return nil, err
	}
	defer release()

	opts := []litertlm.EmbeddingOption{
		litertlm.WithNormalize(true),
		litertlm.WithOverflowStrategy(litertlm.OverflowChunkAndAverage),
	}
	if dim > 0 {
		opts = append(opts, litertlm.WithOutputSize(dim))
	}
	return e.client.Embed(ctx, text, opts...)
}

// EmbedBatch embeds multiple text chunks in one batch call.
func (e *LiteRTEmbedder) EmbedBatch(ctx context.Context, texts []string) ([][]float32, error) {
	if len(texts) == 0 {
		return nil, nil
	}
	release, err := e.acquire(ctx)
	if err != nil {
		return nil, err
	}
	defer release()

	return e.client.EmbedBatch(ctx, texts,
		litertlm.WithNormalize(true),
		litertlm.WithOverflowStrategy(litertlm.OverflowChunkAndAverage),
	)
}

// EmbedImage embeds encoded image bytes into the shared multimodal vector space.
func (e *LiteRTEmbedder) EmbedImage(ctx context.Context, data []byte, mime string) ([]float32, error) {
	return e.EmbedImages(ctx, []ImageInput{{MIME: mime, Data: data}})
}

// EmbedImages embeds one or more encoded images (such as sampled video keyframes)
// into a single vector in the shared multimodal space.
func (e *LiteRTEmbedder) EmbedImages(ctx context.Context, imgs []ImageInput) ([]float32, error) {
	if !hasModality(e.summary.Modalities, "Vision") {
		return nil, fmt.Errorf("embedding model %s does not support vision inputs", e.summary.Name)
	}
	if len(imgs) == 0 {
		return nil, fmt.Errorf("engine: EmbedImages requires at least one image")
	}
	release, err := e.acquire(ctx)
	if err != nil {
		return nil, err
	}
	defer release()

	parts := make([]litertlm.Part, 0, len(imgs))
	for _, img := range imgs {
		mime := img.MIME
		if mime == "" {
			mime = "image/jpeg"
		}
		parts = append(parts, litertlm.ImageWithMIME(img.Data, mime))
	}
	return e.client.EmbedMulti(ctx, parts,
		litertlm.WithNormalize(true),
	)
}

// LiteRTGenerator wraps a single litertlm.Client, enforcing single-active-session
// execution across streaming hybrid Q&A, tool calls, and audio transcription.
type LiteRTGenerator struct {
	client     *litertlm.Client
	summary    ModelSummary
	agentTools []litertlm.ToolDefinition
	gate       *boundedGate
}

// NewLiteRTGenerator inspects a generative .litertlm model, opens a Client,
// and registers workspace lookup tools once for the lifetime of the client.
func NewLiteRTGenerator(ctx context.Context, cfg Config) (*LiteRTGenerator, error) {
	backend := cfg.Backend
	if backend == "" {
		backend = "cpu"
	}
	maxTokens := cfg.MaxTokens
	if maxTokens <= 0 {
		maxTokens = 8192
	}

	if cfg.LibDir != "" {
		if err := litertlm.Load(cfg.LibDir, backend, ""); err != nil {
			return nil, fmt.Errorf("load litert-lm library: %w", err)
		}
		litertlm.SetMinLogLevel(litertlm.LogQuiet)
	}

	caps, err := litertlm.InspectModel(cfg.ModelPath)
	if err != nil {
		return nil, fmt.Errorf("inspect LLM %q: %w", cfg.ModelPath, err)
	}
	if caps.ModelType == litertlm.ModelTypeEmbedding {
		return nil, fmt.Errorf("model %q is an Embedding model; a generative LLM .litertlm model is required", cfg.ModelPath)
	}

	sampler := litertlm.DefaultSamplerParams()
	sampler.Type = litertlm.SamplerTopP
	sampler.Temperature = 0.7
	sampler.TopP = 0.95
	sampler.TopK = 64

	opts := []litertlm.Option{
		litertlm.WithModel(cfg.ModelPath),
		litertlm.WithBackend(backend),
		litertlm.WithMaxTokens(maxTokens),
		litertlm.WithBenchmarkEnabled(),
		litertlm.WithDefaultSampler(sampler),
	}
	if cfg.LibDir != "" {
		opts = append(opts, litertlm.WithLib(cfg.LibDir))
	}
	if cfg.CacheDir != "" {
		opts = append(opts, litertlm.WithCacheDir(cfg.CacheDir))
	}
	if caps.SupportsModality(litertlm.ModalityVision) {
		vb := cfg.VisionBackend
		if vb == "" {
			vb = "cpu"
		}
		opts = append(opts, litertlm.WithVisionBackend(vb))
	}
	if caps.SupportsModality(litertlm.ModalityAudio) {
		ab := cfg.AudioBackend
		if ab == "" {
			ab = "cpu"
		}
		opts = append(opts, litertlm.WithAudioBackend(ab))
	}

	client, err := litertlm.New(ctx, opts...)
	if err != nil {
		return nil, fmt.Errorf("open LLM client: %w", err)
	}

	queueDepth := cfg.MaxQueueDepth
	if queueDepth < 0 {
		queueDepth = 0
	} else if cfg.MaxQueueDepth == 0 {
		queueDepth = defaultMaxQueueDepth
	}

	gen := &LiteRTGenerator{
		client:  client,
		summary: modelSummaryFromCaps(cfg.ModelPath, backend, caps),
		gate:    newBoundedGate(queueDepth),
	}

	if err = gen.registerTools(); err != nil {
		_ = client.Close()
		return nil, err
	}

	return gen, nil
}

type searchToolArgs struct {
	Query string `json:"query" description:"Keyword or semantic search query to match against workspace documents and diagrams"`
	TopK  int    `json:"top_k" description:"Maximum number of ranked passages to return (1-8)"`
}

type readDocArgs struct {
	SourceID string `json:"source_id" description:"Exact source_id returned by list_sources or search_knowledge"`
}

type listSourcesArgs struct{}

func (g *LiteRTGenerator) registerTools() error {
	searchTool, err := litertlm.RegisterTool(
		g.client,
		"search_knowledge",
		"Search indexed workspace documents, diagrams, and transcripts using hybrid keyword and semantic retrieval.",
		func(ctx context.Context, args searchToolArgs) (string, error) {
			hooks, _ := ctx.Value(agentCtxKey{}).(*agentHooks)
			if hooks == nil || hooks.search == nil {
				return "", fmt.Errorf("search tool unavailable outside active agent turn")
			}
			topK := args.TopK
			if topK <= 0 {
				topK = 4
			}
			hooks.emitSafe(StreamEvent{
				Type:     "tool_call",
				ToolName: "search_knowledge",
				ToolArgs: FormatArgs(map[string]any{"query": args.Query, "top_k": topK}),
			})
			res, callErr := hooks.search(ctx, args.Query, topK)
			summary := summarizeLines(res, 140)
			if callErr != nil {
				summary = callErr.Error()
			}
			hooks.emitSafe(StreamEvent{
				Type:        "tool_result",
				ToolName:    "search_knowledge",
				ToolSummary: summary,
			})
			return res, callErr
		},
		litertlm.WithToolPolicy(litertlm.ToolPolicyInformOnError),
	)
	if err != nil {
		return fmt.Errorf("register search_knowledge: %w", err)
	}

	readTool, err := litertlm.RegisterTool(
		g.client,
		"read_document",
		"Read all passages of a specific workspace source by source_id.",
		func(ctx context.Context, args readDocArgs) (string, error) {
			hooks, _ := ctx.Value(agentCtxKey{}).(*agentHooks)
			if hooks == nil || hooks.read == nil {
				return "", fmt.Errorf("read tool unavailable outside active agent turn")
			}
			hooks.emitSafe(StreamEvent{
				Type:     "tool_call",
				ToolName: "read_document",
				ToolArgs: FormatArgs(map[string]any{"source_id": args.SourceID}),
			})
			res, callErr := hooks.read(ctx, args.SourceID)
			summary := summarizeLines(res, 140)
			if callErr != nil {
				summary = callErr.Error()
			}
			hooks.emitSafe(StreamEvent{
				Type:        "tool_result",
				ToolName:    "read_document",
				ToolSummary: summary,
			})
			return res, callErr
		},
		litertlm.WithToolPolicy(litertlm.ToolPolicyInformOnError),
	)
	if err != nil {
		return fmt.Errorf("register read_document: %w", err)
	}

	listTool, err := litertlm.RegisterTool(
		g.client,
		"list_sources",
		"List all indexed documents, diagrams, and audio transcripts currently in the workspace.",
		func(ctx context.Context, _ listSourcesArgs) (string, error) {
			hooks, _ := ctx.Value(agentCtxKey{}).(*agentHooks)
			if hooks == nil || hooks.list == nil {
				return "", fmt.Errorf("list tool unavailable outside active agent turn")
			}
			hooks.emitSafe(StreamEvent{
				Type:     "tool_call",
				ToolName: "list_sources",
				ToolArgs: "{}",
			})
			res, callErr := hooks.list(ctx)
			summary := summarizeLines(res, 140)
			if callErr != nil {
				summary = callErr.Error()
			}
			hooks.emitSafe(StreamEvent{
				Type:        "tool_result",
				ToolName:    "list_sources",
				ToolSummary: summary,
			})
			return res, callErr
		},
		litertlm.WithToolPolicy(litertlm.ToolPolicyInformOnError),
	)
	if err != nil {
		return fmt.Errorf("register list_sources: %w", err)
	}

	g.agentTools = []litertlm.ToolDefinition{searchTool, readTool, listTool}
	return nil
}

func (g *LiteRTGenerator) acquire(ctx context.Context) (func(), error) {
	return g.gate.acquire(ctx)
}

// Capabilities returns metadata about the loaded generative model.
func (g *LiteRTGenerator) Capabilities() ModelSummary { return g.summary }

// Close releases the underlying LiteRT-LM Client.
func (g *LiteRTGenerator) Close() error {
	if g == nil || g.client == nil {
		return nil
	}
	return g.client.Close()
}

// GenerateStream executes one streaming hybrid or agentic turn and emits tokens/telemetry.
func (g *LiteRTGenerator) GenerateStream(ctx context.Context, req GenerateRequest, emit func(StreamEvent)) (GenerateResult, error) {
	release, err := g.acquire(ctx)
	if err != nil {
		return GenerateResult{}, err
	}
	defer release()

	started := time.Now()

	chatOpts := []litertlm.ChatOption{}
	if strings.TrimSpace(req.SystemPrompt) != "" {
		chatOpts = append(chatOpts, litertlm.WithSystemPrompt(req.SystemPrompt))
	}
	thinkingBudget := 0
	if req.Thinking {
		thinkingBudget = req.ThinkingBudget
		if thinkingBudget <= 0 {
			thinkingBudget = 128
		}
		chatOpts = append(chatOpts,
			litertlm.WithThinking(litertlm.ThinkingConfig{
				Enabled:     true,
				TokenBudget: thinkingBudget,
			}),
			litertlm.WithFilterChannelContentFromKVCache(true),
		)
	}

	callCtx := ctx
	if req.EnableTools && len(g.agentTools) > 0 {
		chatOpts = append(chatOpts,
			litertlm.WithTool(g.agentTools...),
			litertlm.WithMaxToolHops(5),
		)
		hooks := &agentHooks{
			emit:   emit,
			search: req.SearchTool,
			read:   req.ReadTool,
			list:   req.ListTool,
		}
		callCtx = context.WithValue(ctx, agentCtxKey{}, hooks)
	}

	chat, err := g.client.NewChat(callCtx, chatOpts...)
	if err != nil {
		return GenerateResult{}, fmt.Errorf("open chat: %w", err)
	}
	defer func() { _ = chat.Close() }()

	maxOut := req.MaxOutputTokens
	if maxOut <= 0 {
		maxOut = 768
	}
	if req.Thinking && maxOut < thinkingBudget+384 {
		maxOut = thinkingBudget + 384
	}
	runOpts := []litertlm.RuntimeOption{
		litertlm.WithMaxOutputTokens(maxOut),
	}
	if len(req.Images) > 0 && req.VisualTokenBudget > 0 {
		runOpts = append(runOpts, litertlm.WithVisualTokenBudget(req.VisualTokenBudget))
	}

	var textBuf strings.Builder
	var seqErr error

	if len(req.Images) > 0 && hasModality(g.summary.Modalities, "Vision") {
		// Multimodal Gemma 4 rule: place image parts before text prompt.
		parts := make([]litertlm.Part, 0, len(req.Images)+1)
		for _, img := range req.Images {
			parts = append(parts, litertlm.ImageWithMIME(img.Data, img.MIME))
		}
		parts = append(parts, litertlm.Text(req.Prompt))
		for chunk, stepErr := range chat.SendMultiStream(callCtx, parts, runOpts...) {
			if stepErr != nil {
				seqErr = stepErr
				break
			}
			if chunk.Text != "" {
				textBuf.WriteString(chunk.Text)
				if emit != nil {
					emit(StreamEvent{Type: "token", Text: chunk.Text})
				}
			}
		}
	} else {
		for chunk, stepErr := range chat.SendStream(callCtx, req.Prompt, runOpts...) {
			if stepErr != nil {
				seqErr = stepErr
				break
			}
			if chunk.Text != "" {
				textBuf.WriteString(chunk.Text)
				if emit != nil {
					emit(StreamEvent{Type: "token", Text: chunk.Text})
				}
			}
		}
	}

	if seqErr != nil {
		return GenerateResult{}, fmt.Errorf("stream generation: %w", seqErr)
	}

	text := textBuf.String()
	tel := collectTelemetry(chat, time.Since(started))
	return GenerateResult{
		Text:      text,
		Citations: ExtractCitations(text),
		Telemetry: tel,
	}, nil
}

// TranscribeAudio transcribes spoken audio bytes into text using Gemma 4's native audio encoder.
func (g *LiteRTGenerator) TranscribeAudio(ctx context.Context, data []byte, mime string) (string, error) {
	if !hasModality(g.summary.Modalities, "Audio") {
		return "", fmt.Errorf("model %s does not support native audio inputs; choose an audio-capable Gemma 4 model", g.summary.Name)
	}
	release, err := g.acquire(ctx)
	if err != nil {
		return "", err
	}
	defer release()

	// Gemma 4 best practice: place text instruction before audio part.
	parts := []litertlm.Part{
		litertlm.Text("Transcribe the spoken audio verbatim into clean plain text."),
		litertlm.AudioWithMIME(data, mime),
	}
	text, err := g.client.GenerateMulti(ctx, parts, litertlm.WithMaxOutputTokens(512))
	if err != nil {
		return "", fmt.Errorf("audio transcription: %w", err)
	}
	return strings.TrimSpace(text), nil
}

func collectTelemetry(chat *litertlm.Chat, wall time.Duration) Telemetry {
	tel := Telemetry{
		DurationMs: wall.Milliseconds(),
	}
	if n, err := chat.TokenCount(); err == nil {
		tel.TokenCount = n
	}
	conv := chat.Conversation()
	if conv == 0 {
		return tel
	}
	bi, err := conv.BenchmarkInfo()
	if err != nil || bi == 0 {
		return tel
	}
	defer bi.Delete()

	snap := bi.Snapshot()
	if snap == nil {
		return tel
	}
	tel.TimeToFirstMs = snap.TimeToFirstToken.Milliseconds()
	for _, c := range snap.PrefillTokenCounts {
		tel.PrefillTokens += c
	}
	for _, c := range snap.DecodeTokenCounts {
		tel.DecodeTokens += c
	}
	if len(snap.PrefillTokensPerSec) > 0 {
		tel.PrefillTokPerSec = snap.PrefillTokensPerSec[len(snap.PrefillTokensPerSec)-1]
	}
	if len(snap.DecodeTokensPerSec) > 0 {
		tel.DecodeTokPerSec = snap.DecodeTokensPerSec[len(snap.DecodeTokensPerSec)-1]
	}
	return tel
}

func modelSummaryFromCaps(path, backend string, caps *litertlm.ModelCapabilities) ModelSummary {
	out := ModelSummary{
		Name:    filepath.Base(path),
		Path:    path,
		Backend: backend,
	}
	if caps == nil {
		return out
	}
	mods := make([]string, 0, len(caps.SupportedModalities))
	for _, m := range caps.SupportedModalities {
		mods = append(mods, m.String())
	}
	out.Modalities = mods
	out.SupportsThinking = caps.SupportsThinking
	out.SupportsFunctionCalling = caps.SupportsFunctionCalling
	out.MaxContextTokens = caps.MaxContextTokens
	out.EmbeddingDimension = caps.EmbeddingDimension
	out.VisionBudgets = append([]int(nil), caps.VisionSignatureLengths...)
	return out
}

func hasModality(mods []string, target string) bool {
	for _, m := range mods {
		if strings.EqualFold(m, target) {
			return true
		}
	}
	return false
}

func summarizeLines(s string, maxLen int) string {
	one := strings.Join(strings.Fields(s), " ")
	if len(one) <= maxLen {
		return one
	}
	return one[:maxLen-3] + "..."
}
