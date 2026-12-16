// Command know-now runs a local multimodal knowledge search and answering tool
// and aggregation service backed by SQLite FTS5, EmbeddingGemma 2, and Gemma 4.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/vladimirvivien/litertlm-go/pkg/litertlm"

	"github.com/vladimirvivien/edge-ai-examples/llm/know-now/internal/chunk"
	"github.com/vladimirvivien/edge-ai-examples/llm/know-now/internal/config"
	"github.com/vladimirvivien/edge-ai-examples/llm/know-now/internal/engine"
	"github.com/vladimirvivien/edge-ai-examples/llm/know-now/internal/kb"
	"github.com/vladimirvivien/edge-ai-examples/llm/know-now/internal/server"
	"github.com/vladimirvivien/edge-ai-examples/llm/know-now/internal/store"
)

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintf(os.Stderr, "know-now: %v\n", err)
		os.Exit(1)
	}
}

type stringListFlag []string

func (s *stringListFlag) String() string {
	return strings.Join(*s, ",")
}

func (s *stringListFlag) Set(val string) error {
	*s = append(*s, val)
	return nil
}

type cliOverrides struct {
	configPath     string
	addr           string
	dbPath         string
	libPath        string
	getLib         string
	modelPath      string
	getModel       string
	embedPath      string
	getEmbed       string
	backend        string
	visionBackend  string
	audioBackend   string
	maxTokens      int
	maxQueueDepth  int
	cacheDir       string
	logLevel       string
	logFormat      string
	headless       bool
	noLLM          bool
	apiKey         string
	syncInterval   string
	requestTimeout string
	maxDepth       int
	prune          bool
	topK           int
	alpha          float64
	dim            int
	visualBudget   int
	dirs           stringListFlag
	collections    stringListFlag
	mode           string
	thinking       bool
	thinkingBudget int
	maxOutputTok   int
	jsonOut        bool
}

func run(args []string) error {
	subcmd, rest := splitSubcommand(args)
	switch subcmd {
	case "help", "-h", "--help":
		printRootUsage(os.Stdout)
		return nil
	case "serve", "index", "search", "ask":
	default:
		return fmt.Errorf("unknown subcommand %q (expected serve, index, search, or ask)", subcmd)
	}

	cfg, ov, positional, visited, err := parseSubcommand(subcmd, rest)
	if err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}

	level, err := parseLogLevel(cfg.LogLevel)
	if err != nil {
		return err
	}
	litertlm.SetMinLogLevel(level)

	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer cancel()

	switch subcmd {
	case "serve":
		return runServe(ctx, cfg)
	case "index":
		return runIndex(ctx, cfg, ov.jsonOut)
	case "search":
		return runSearch(ctx, cfg, ov, visited, positional)
	case "ask":
		return runAsk(ctx, cfg, ov, visited, positional)
	default:
		return nil
	}
}

func splitSubcommand(args []string) (subcmd string, rest []string) {
	if len(args) == 0 || strings.HasPrefix(args[0], "-") {
		return "serve", args
	}
	switch args[0] {
	case "serve", "index", "search", "ask", "help":
		return args[0], args[1:]
	default:
		return args[0], args[1:]
	}
}

func parseSubcommand(subcmd string, args []string) (config.Config, cliOverrides, []string, map[string]bool, error) {
	fs := flag.NewFlagSet("know-now "+subcmd, flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	fs.Usage = func() { printSubcommandUsage(os.Stderr, subcmd, fs) }

	defaults := config.Defaults()
	ov := cliOverrides{
		addr:           defaults.Addr,
		dbPath:         defaults.DBPath,
		getLib:         defaults.GetLib,
		getModel:       defaults.GetModel,
		getEmbed:       defaults.GetEmbed,
		backend:        defaults.Backend,
		visionBackend:  defaults.VisionBackend,
		audioBackend:   defaults.AudioBackend,
		maxTokens:      defaults.MaxTokens,
		maxQueueDepth:  defaults.MaxQueueDepth,
		logLevel:       defaults.LogLevel,
		logFormat:      defaults.LogFormat,
		requestTimeout: defaults.RequestTimeout,
		maxDepth:       defaults.MaxDepth,
		topK:           defaults.TopK,
		alpha:          defaults.Alpha,
		dim:            defaults.Dim,
		visualBudget:   defaults.VisualTokenBudget,
		mode:           "hybrid",
	}

	// Shared storage, runtime, and retrieval flags.
	fs.StringVar(&ov.configPath, "config", "", "path to JSON config file (overrides KNOW_NOW_CONFIG, ./know-now.json, and user config dir)")
	fs.StringVar(&ov.dbPath, "db", defaults.DBPath, "SQLite database path")
	fs.StringVar(&ov.libPath, "lib", "", "directory holding LiteRT-LM shared libraries")
	fs.StringVar(&ov.getLib, "get-lib", defaults.GetLib, "LiteRT-LM shared library release to fetch when -lib is empty")
	fs.StringVar(&ov.embedPath, "embed-model", "", "path to embedding .litertlm model file")
	fs.StringVar(&ov.getEmbed, "get-embed-model", defaults.GetEmbed, "Hugging Face or URL embedding model to fetch when -embed-model is empty")
	fs.StringVar(&ov.backend, "backend", defaults.Backend, "primary inference backend (cpu | gpu | npu)")
	fs.StringVar(&ov.visionBackend, "vision-backend", defaults.VisionBackend, "vision encoder backend (cpu | gpu | npu)")
	fs.StringVar(&ov.audioBackend, "audio-backend", defaults.AudioBackend, "audio encoder backend (cpu | gpu | npu)")
	fs.IntVar(&ov.maxTokens, "max-tokens", defaults.MaxTokens, "total engine KV cache token budget")
	fs.StringVar(&ov.cacheDir, "cache-dir", "", "optional directory for compiled shader/XNNPACK caches")
	fs.StringVar(&ov.logLevel, "loglevel", defaults.LogLevel, "LiteRT-LM log severity floor (verbose | debug | info | warning | error | fatal | quiet)")
	fs.Var(&ov.collections, "collection", "collection name for -dir fallback or query scoping (repeatable or comma-separated)")

	if subcmd == "serve" || subcmd == "index" || subcmd == "ask" {
		fs.StringVar(&ov.modelPath, "model", "", "path to generative .litertlm model file")
		fs.StringVar(&ov.getModel, "get-model", defaults.GetModel, "Hugging Face or URL generative model to fetch when -model is empty")
		fs.BoolVar(&ov.noLLM, "no-llm", false, "disable generative model (search/indexing without Gemma 4)")
		fs.IntVar(&ov.maxQueueDepth, "max-queue-depth", defaults.MaxQueueDepth, "max queued callers per model engine before HTTP 429 (0 = unlimited)")
	}
	if subcmd == "serve" || subcmd == "index" {
		fs.Var(&ov.dirs, "dir", "directory or [collection=]path to index or sync (repeatable)")
		fs.IntVar(&ov.maxDepth, "max-depth", defaults.MaxDepth, "max subdirectory recursion depth (0 = root files only, -1 = unlimited)")
		fs.BoolVar(&ov.prune, "prune", false, "remove indexed file entries whose source files were deleted")
	}
	if subcmd == "serve" {
		fs.StringVar(&ov.addr, "addr", defaults.Addr, "HTTP listen address")
		fs.BoolVar(&ov.headless, "headless", false, "disable embedded browser UI and expose API routes only")
		fs.StringVar(&ov.apiKey, "api-key", "", "require Bearer/X-API-Key token on /api/* endpoints")
		fs.StringVar(&ov.syncInterval, "sync-interval", "", "periodic directory resync interval (e.g. 5m)")
		fs.StringVar(&ov.requestTimeout, "request-timeout", defaults.RequestTimeout, "HTTP request timeout for /api/* routes (0 disables)")
		fs.StringVar(&ov.logFormat, "log-format", defaults.LogFormat, "structured server log format (text | json)")
	}
	if subcmd == "search" || subcmd == "ask" {
		fs.IntVar(&ov.topK, "top-k", defaults.TopK, "maximum ranked passages to return")
		fs.Float64Var(&ov.alpha, "alpha", defaults.Alpha, "hybrid balance [0..1] (0 = BM25 only, 1 = cosine only)")
		fs.IntVar(&ov.dim, "dim", defaults.Dim, "Matryoshka embedding truncation dimension (0 = full)")
	}
	if subcmd == "ask" {
		fs.StringVar(&ov.mode, "mode", "hybrid", "answering mode (hybrid | agentic)")
		fs.BoolVar(&ov.thinking, "thinking", false, "enable Gemma 4 reasoning tokens")
		fs.IntVar(&ov.thinkingBudget, "thinking-budget", 0, "max reasoning tokens when -thinking is set (0 = default 128)")
		fs.IntVar(&ov.visualBudget, "visual-budget", defaults.VisualTokenBudget, "visual tokens per matched image (70 | 280 | 560)")
		fs.IntVar(&ov.maxOutputTok, "max-output-tokens", 0, "maximum visible response tokens (0 = default 768)")
	}
	if subcmd == "index" || subcmd == "search" || subcmd == "ask" {
		fs.BoolVar(&ov.jsonOut, "json", false, "emit structured JSON output to stdout")
	}

	if err := fs.Parse(args); err != nil {
		return config.Config{}, cliOverrides{}, nil, nil, err
	}

	visited := make(map[string]bool)
	fs.Visit(func(f *flag.Flag) {
		visited[f.Name] = true
	})

	cfg, _, err := config.Load(ov.configPath)
	if err != nil {
		return config.Config{}, cliOverrides{}, nil, nil, err
	}

	applyVisitedFlags(&cfg, &ov, visited)
	if valErr := cfg.Validate(); valErr != nil {
		return config.Config{}, cliOverrides{}, nil, nil, valErr
	}

	return cfg, ov, fs.Args(), visited, nil
}

func applyVisitedFlags(cfg *config.Config, ov *cliOverrides, visited map[string]bool) {
	if visited["addr"] {
		cfg.Addr = ov.addr
	}
	if visited["db"] {
		cfg.DBPath = ov.dbPath
	}
	if visited["lib"] {
		cfg.LibPath = ov.libPath
	}
	if visited["get-lib"] {
		cfg.GetLib = ov.getLib
	}
	if visited["model"] {
		cfg.ModelPath = ov.modelPath
	}
	if visited["get-model"] {
		cfg.GetModel = ov.getModel
	}
	if visited["embed-model"] {
		cfg.EmbedPath = ov.embedPath
	}
	if visited["get-embed-model"] {
		cfg.GetEmbed = ov.getEmbed
	}
	if visited["backend"] {
		cfg.Backend = ov.backend
	}
	if visited["vision-backend"] {
		cfg.VisionBackend = ov.visionBackend
	}
	if visited["audio-backend"] {
		cfg.AudioBackend = ov.audioBackend
	}
	if visited["max-tokens"] {
		cfg.MaxTokens = ov.maxTokens
	}
	if visited["max-queue-depth"] {
		cfg.MaxQueueDepth = ov.maxQueueDepth
	}
	if visited["cache-dir"] {
		cfg.CacheDir = ov.cacheDir
	}
	if visited["loglevel"] {
		cfg.LogLevel = ov.logLevel
	}
	if visited["log-format"] {
		cfg.LogFormat = ov.logFormat
	}
	if visited["headless"] {
		cfg.Headless = ov.headless
	}
	if visited["no-llm"] {
		cfg.NoLLM = ov.noLLM
	}
	if visited["api-key"] {
		cfg.APIKey = ov.apiKey
	}
	if visited["sync-interval"] {
		cfg.SyncInterval = ov.syncInterval
	}
	if visited["request-timeout"] {
		cfg.RequestTimeout = ov.requestTimeout
	}
	if visited["max-depth"] {
		cfg.MaxDepth = ov.maxDepth
	}
	if visited["prune"] {
		cfg.PruneMissing = ov.prune
	}
	if visited["top-k"] {
		cfg.TopK = ov.topK
	}
	if visited["alpha"] {
		cfg.Alpha = ov.alpha
	}
	if visited["dim"] {
		cfg.Dim = ov.dim
	}
	if visited["visual-budget"] {
		cfg.VisualTokenBudget = ov.visualBudget
	}

	cols := expandCollections(ov.collections)
	defaultCol := "default"
	if len(cols) > 0 {
		defaultCol = cols[0]
	}
	for _, rawDir := range ov.dirs {
		col, path := parseDirFlag(rawDir, defaultCol)
		cfg.Sources = append(cfg.Sources, config.SourceConfig{
			Path:       path,
			Collection: col,
		})
	}
}

func parseDirFlag(raw, fallbackCollection string) (collection, path string) {
	trimmed := strings.TrimSpace(raw)
	if col, p, ok := strings.Cut(trimmed, "="); ok && strings.TrimSpace(p) != "" {
		c := strings.TrimSpace(col)
		if c == "" {
			c = fallbackCollection
		}
		return c, strings.TrimSpace(p)
	}
	return fallbackCollection, trimmed
}

func expandCollections(vals []string) []string {
	var out []string
	seen := make(map[string]struct{})
	for _, raw := range vals {
		for part := range strings.SplitSeq(raw, ",") {
			col := strings.TrimSpace(part)
			if col == "" {
				continue
			}
			if _, ok := seen[col]; ok {
				continue
			}
			seen[col] = struct{}{}
			out = append(out, col)
		}
	}
	return out
}

func buildSyncSpecs(cfg config.Config) []kb.SyncSourceSpec {
	specs := make([]kb.SyncSourceSpec, 0, len(cfg.Sources))
	for _, src := range cfg.Sources {
		if strings.TrimSpace(src.Path) == "" {
			continue
		}
		depth := cfg.MaxDepth
		if src.MaxDepth != nil {
			depth = *src.MaxDepth
		}
		maxBytes := cfg.MaxFileBytes
		if src.MaxFileBytes > 0 {
			maxBytes = src.MaxFileBytes
		}
		prune := cfg.PruneMissing
		if src.Prune != nil {
			prune = *src.Prune
		}
		col := strings.TrimSpace(src.Collection)
		if col == "" {
			col = "default"
		}
		specs = append(specs, kb.SyncSourceSpec{
			Path:         filepath.Clean(src.Path),
			Collection:   col,
			Include:      src.Include,
			Exclude:      src.Exclude,
			MaxDepth:     depth,
			MaxFileBytes: maxBytes,
			Prune:        prune,
		})
	}
	return specs
}

func runServe(ctx context.Context, cfg config.Config) error {
	logger := buildLogger(cfg.LogFormat)
	syncSpecs := buildSyncSpecs(cfg)
	needLLM := !cfg.NoLLM

	logger.Info("Loading SQLite store", "detail", cfg.DBPath)
	st, err := store.Open(cfg.DBPath)
	if err != nil {
		return err
	}
	defer func() { _ = st.Close() }()

	svc := newKBService(st, nil, nil, cfg, syncSpecs, kb.WithPendingModels(needLLM))
	defer func() { _ = svc.CloseModels() }()

	syncCtx, cancelSync := context.WithCancel(ctx)
	var bgWG sync.WaitGroup
	defer func() {
		cancelSync()
		bgWG.Wait()
	}()

	reqTimeout, err := cfg.RequestTimeoutDuration()
	if err != nil {
		return err
	}
	syncEvery, err := cfg.SyncIntervalDuration()
	if err != nil {
		return err
	}

	var ready atomic.Bool
	srv, err := server.NewWithOptions(svc, server.Options{
		Headless:       cfg.Headless,
		APIKey:         cfg.APIKey,
		RequestTimeout: reqTimeout,
		Logger:         logger,
		Ready:          ready.Load,
	})
	if err != nil {
		return err
	}

	ln, err := net.Listen("tcp", cfg.Addr)
	if err != nil {
		return fmt.Errorf("listen %s: %w", cfg.Addr, err)
	}

	httpSrv := &http.Server{
		Addr:              cfg.Addr,
		Handler:           srv.Handler(),
		ReadHeaderTimeout: 10 * time.Second,
	}

	errCh := make(chan error, 1)
	go func() {
		logger.Info("know-now listening", "url", displayURL(cfg.Addr), "headless", cfg.Headless, "llm_enabled", needLLM)
		serveErr := httpSrv.Serve(ln)
		if serveErr != nil && !errors.Is(serveErr, http.ErrServerClosed) {
			errCh <- serveErr
			return
		}
		errCh <- nil
	}()

	bgWG.Go(func() {
		if provErr := provisionModels(syncCtx, cfg, needLLM, svc, logger); provErr != nil {
			if errors.Is(provErr, context.Canceled) {
				return
			}
			svc.SetModelsError(provErr)
			logger.Error("model provisioning failed", "error", provErr)
			return
		}

		if len(syncSpecs) == 0 {
			ready.Store(true)
			return
		}

		logger.Info("background directory sync started", "sources", len(syncSpecs))
		reports, syncErr := svc.SyncAll(syncCtx)
		if syncErr != nil {
			if errors.Is(syncErr, context.Canceled) {
				return
			}
			logger.Warn("initial directory sync failed", "error", syncErr)
		} else {
			for _, rep := range reports {
				logger.Info("initial sync", "path", rep.Path, "collection", rep.Collection,
					"indexed", rep.Indexed, "updated", rep.Updated, "unchanged", rep.Unchanged, "pruned", rep.Pruned)
			}
			ready.Store(true)
		}

		if syncEvery <= 0 {
			return
		}
		ticker := time.NewTicker(syncEvery)
		defer ticker.Stop()
		for {
			select {
			case <-syncCtx.Done():
				return
			case <-ticker.C:
				periodicReports, periodicErr := svc.SyncAll(syncCtx)
				if periodicErr != nil {
					if errors.Is(periodicErr, context.Canceled) {
						return
					}
					logger.Warn("periodic sync failed", "error", periodicErr)
					continue
				}
				for _, rep := range periodicReports {
					logger.Info("periodic sync", "path", rep.Path, "collection", rep.Collection,
						"indexed", rep.Indexed, "updated", rep.Updated, "unchanged", rep.Unchanged, "pruned", rep.Pruned)
				}
				ready.Store(true)
			}
		}
	})

	select {
	case <-ctx.Done():
		shutCtx, shutCancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer shutCancel()
		_ = httpSrv.Shutdown(shutCtx)
		return <-errCh
	case serveErr := <-errCh:
		return serveErr
	}
}

func runIndex(ctx context.Context, cfg config.Config, jsonOut bool) error {
	syncSpecs := buildSyncSpecs(cfg)
	if len(syncSpecs) == 0 {
		return fmt.Errorf("index requires at least one -dir source or configured source (e.g. -dir .)")
	}

	needLLM := !cfg.NoLLM && (kb.ContainsAudioFiles(syncSpecs) || (kb.HasFFmpeg() && kb.ContainsVideoFiles(syncSpecs)))
	st, embedder, generator, err := openStack(ctx, cfg, needLLM, nil)
	if err != nil {
		return err
	}
	defer func() { _ = st.Close() }()
	defer func() { _ = embedder.Close() }()
	if generator != nil {
		defer func() { _ = generator.Close() }()
	}

	svc := newKBService(st, embedder, generator, cfg, syncSpecs)

	reports, err := svc.SyncAll(ctx)
	if err != nil {
		return err
	}

	if jsonOut {
		return encodeJSONStdout(map[string]any{
			"reports": reports,
		})
	}

	for _, rep := range reports {
		fmt.Printf("%s (collection=%s): scanned=%d indexed=%d updated=%d unchanged=%d pruned=%d skipped_depth=%d skipped_audio=%d skipped_video=%d skipped_large=%d\n",
			rep.Path, rep.Collection, rep.Scanned, rep.Indexed, rep.Updated, rep.Unchanged,
			rep.Pruned, rep.SkippedDepth, rep.SkippedAudio, rep.SkippedVideo, rep.SkippedLarge)
	}
	return nil
}

func runSearch(ctx context.Context, cfg config.Config, ov cliOverrides, visited map[string]bool, positional []string) error {
	query := strings.TrimSpace(strings.Join(positional, " "))
	if query == "" {
		return fmt.Errorf("search requires a non-empty query argument")
	}

	// Never load Gemma 4 for search-only terminal queries.
	st, embedder, _, err := openStack(ctx, cfg, false, nil)
	if err != nil {
		return err
	}
	defer func() { _ = st.Close() }()
	defer func() { _ = embedder.Close() }()

	svc := newKBService(st, embedder, nil, cfg, nil)

	var alphaPtr *float64
	if visited["alpha"] {
		a := ov.alpha
		alphaPtr = &a
	}
	hits, err := svc.Search(ctx, kb.SearchRequest{
		Query:       query,
		Collections: expandCollections(ov.collections),
		TopK:        cfg.TopK,
		Alpha:       alphaPtr,
		Dim:         cfg.Dim,
	})
	if err != nil {
		return err
	}

	if ov.jsonOut {
		return encodeJSONStdout(map[string]any{
			"query": query,
			"hits":  hits,
		})
	}

	if len(hits) == 0 {
		fmt.Println("No matching sources found.")
		return nil
	}
	for i, h := range hits {
		loc := h.SourceName
		if h.SourcePath != "" {
			loc = h.SourcePath
		}
		fmt.Printf("[%d] score=%.4f cos=%.3f [%s] %s (%s)\n",
			i+1, h.Score, h.Cosine, h.Collection, h.Heading, loc)
		fmt.Printf("    %s\n\n", singleLinePreview(h.Content, 180))
	}
	return nil
}

func runAsk(ctx context.Context, cfg config.Config, ov cliOverrides, visited map[string]bool, positional []string) error {
	if cfg.NoLLM {
		return kb.ErrLLMDisabled
	}
	question := strings.TrimSpace(strings.Join(positional, " "))
	if question == "" {
		return fmt.Errorf("ask requires a non-empty question argument")
	}

	st, embedder, generator, err := openStack(ctx, cfg, true, nil)
	if err != nil {
		return err
	}
	defer func() { _ = st.Close() }()
	defer func() { _ = embedder.Close() }()
	defer func() { _ = generator.Close() }()

	svc := newKBService(st, embedder, generator, cfg, nil)

	var alphaPtr *float64
	if visited["alpha"] {
		a := ov.alpha
		alphaPtr = &a
	}

	emitFn := func(ev engine.StreamEvent) {
		if ov.jsonOut {
			return
		}
		switch ev.Type {
		case "token":
			fmt.Print(ev.Text)
		case "tool_call":
			fmt.Fprintf(os.Stderr, "[tool] %s(%s)\n", ev.ToolName, ev.ToolArgs)
		case "tool_result":
			fmt.Fprintf(os.Stderr, "[result] %s: %s\n", ev.ToolName, ev.ToolSummary)
		}
	}

	res, err := svc.AskStream(ctx, kb.AskRequest{
		Question:          question,
		Mode:              ov.mode,
		Thinking:          ov.thinking,
		ThinkingBudget:    ov.thinkingBudget,
		Collections:       expandCollections(ov.collections),
		TopK:              cfg.TopK,
		Alpha:             alphaPtr,
		Dim:               cfg.Dim,
		VisualTokenBudget: cfg.VisualTokenBudget,
		MaxOutputTokens:   ov.maxOutputTok,
	}, emitFn)
	if err != nil {
		return err
	}

	if ov.jsonOut {
		return encodeJSONStdout(res)
	}
	fmt.Println()
	if len(res.Citations) > 0 {
		fmt.Fprintf(os.Stderr, "Citations: %s\n", strings.Join(res.Citations, ", "))
	}
	fmt.Fprintf(os.Stderr, "Telemetry: wall=%dms ttft=%dms tokens=%d decode=%.1f tok/s\n",
		res.Telemetry.DurationMs, res.Telemetry.TimeToFirstMs, res.Telemetry.TokenCount, res.Telemetry.DecodeTokPerSec)
	return nil
}

func openStack(ctx context.Context, cfg config.Config, needLLM bool, logger *slog.Logger) (*store.Store, engine.Embedder, engine.Generator, error) {
	libDir, embedPath, modelPath, err := resolveArtifacts(ctx, cfg, needLLM, logger, nil)
	if err != nil {
		return nil, nil, nil, err
	}

	queueDepth := cfg.MaxQueueDepth
	if queueDepth == 0 {
		queueDepth = -1 // 0 in config means unlimited waiting
	}

	logMsg := func(msg, detail string) {
		if logger != nil {
			logger.Info(msg, "detail", detail)
		} else {
			fmt.Fprintf(os.Stderr, "%s (%s)...\n", msg, detail)
		}
	}

	logMsg("Loading SQLite store", cfg.DBPath)
	st, err := store.Open(cfg.DBPath)
	if err != nil {
		return nil, nil, nil, err
	}

	logMsg("Loading embedding model", embedPath)
	embedder, err := engine.NewLiteRTEmbedder(ctx, engine.Config{
		LibDir:        libDir,
		ModelPath:     embedPath,
		Backend:       cfg.Backend,
		VisionBackend: cfg.VisionBackend,
		AudioBackend:  cfg.AudioBackend,
		MaxQueueDepth: queueDepth,
		CacheDir:      cfg.CacheDir,
	})
	if err != nil {
		_ = st.Close()
		return nil, nil, nil, err
	}

	var generator engine.Generator
	if needLLM {
		logMsg("Loading generative model", modelPath)
		gen, genErr := engine.NewLiteRTGenerator(ctx, engine.Config{
			LibDir:        libDir,
			ModelPath:     modelPath,
			Backend:       cfg.Backend,
			VisionBackend: cfg.VisionBackend,
			AudioBackend:  cfg.AudioBackend,
			MaxTokens:     cfg.MaxTokens,
			MaxQueueDepth: queueDepth,
			CacheDir:      cfg.CacheDir,
		})
		if genErr != nil {
			_ = embedder.Close()
			_ = st.Close()
			return nil, nil, nil, genErr
		}
		generator = gen
	}

	return st, embedder, generator, nil
}

func provisionModels(ctx context.Context, cfg config.Config, needLLM bool, svc *kb.Service, logger *slog.Logger) error {
	libDir, embedPath, modelPath, err := resolveArtifacts(ctx, cfg, needLLM, logger, svc.SetModelStatus)
	if err != nil {
		return err
	}

	queueDepth := cfg.MaxQueueDepth
	if queueDepth == 0 {
		queueDepth = -1 // 0 in config means unlimited waiting
	}

	svc.SetModelStatus("loading_embedder", "Loading EmbeddingGemma 2...")
	if logger != nil {
		logger.Info("Loading embedding model", "detail", embedPath)
	}
	embedder, err := engine.NewLiteRTEmbedder(ctx, engine.Config{
		LibDir:        libDir,
		ModelPath:     embedPath,
		Backend:       cfg.Backend,
		VisionBackend: cfg.VisionBackend,
		AudioBackend:  cfg.AudioBackend,
		MaxQueueDepth: queueDepth,
		CacheDir:      cfg.CacheDir,
	})
	if err != nil {
		return err
	}
	svc.SetEmbedder(embedder)

	if needLLM {
		svc.SetModelStatus("loading_llm", "Loading Gemma 4...")
		if logger != nil {
			logger.Info("Loading generative model", "detail", modelPath)
		}
		gen, genErr := engine.NewLiteRTGenerator(ctx, engine.Config{
			LibDir:        libDir,
			ModelPath:     modelPath,
			Backend:       cfg.Backend,
			VisionBackend: cfg.VisionBackend,
			AudioBackend:  cfg.AudioBackend,
			MaxTokens:     cfg.MaxTokens,
			MaxQueueDepth: queueDepth,
			CacheDir:      cfg.CacheDir,
		})
		if genErr != nil {
			return genErr
		}
		svc.SetGenerator(gen)
	}

	svc.SetModelsReady()
	if logger != nil {
		logger.Info("models ready", "llm_enabled", needLLM)
	}
	return nil
}

func newKBService(st *store.Store, emb engine.Embedder, gen engine.Generator, cfg config.Config, specs []kb.SyncSourceSpec, extraOpts ...kb.ServiceOption) *kb.Service {
	opts := []kb.ServiceOption{
		kb.WithChunkOptions(chunk.Options{MaxChars: cfg.ChunkSize, OverlapChars: cfg.ChunkOverlap}),
		kb.WithRetrievalDefaults(cfg.TopK, cfg.Alpha, cfg.Dim, cfg.VisualTokenBudget),
		kb.WithSyncSources(specs),
	}
	opts = append(opts, extraOpts...)
	return kb.NewService(st, emb, gen, opts...)
}

func resolveArtifacts(ctx context.Context, cfg config.Config, needLLM bool, logger *slog.Logger, onProgress func(phase, msg string)) (libDir, embedPath, modelPath string, err error) {
	status := func(phase, msg string) {
		if onProgress != nil {
			onProgress(phase, msg)
		}
		if logger != nil {
			logger.Info(msg)
		} else {
			fmt.Fprintln(os.Stderr, msg)
		}
	}

	libDir = cfg.LibPath
	if libDir == "" && cfg.GetLib != "" {
		status("staging_lib", fmt.Sprintf("Staging LiteRT-LM shared libraries (%s)...", cfg.GetLib))
		libDir, err = litertlm.FetchLib(ctx, "", "", cfg.GetLib)
		if err != nil {
			return "", "", "", fmt.Errorf("fetch library: %w", err)
		}
	}

	embedPath = cfg.EmbedPath
	if embedPath == "" && cfg.GetEmbed != "" {
		status("staging_embedder", fmt.Sprintf("Staging embedding model (%s)...", cfg.GetEmbed))
		embedPath, err = litertlm.FetchModel(ctx, cfg.GetEmbed)
		if err != nil {
			return "", "", "", fmt.Errorf("fetch embedding model: %w", err)
		}
	}
	if embedPath == "" {
		return "", "", "", fmt.Errorf("embedding model required via -embed-model, -get-embed-model, or LITERTLM_EMBED_MODEL")
	}

	if needLLM {
		modelPath = cfg.ModelPath
		if modelPath == "" && cfg.GetModel != "" {
			status("staging_llm", fmt.Sprintf("Staging generative model (%s)...", cfg.GetModel))
			modelPath, err = litertlm.FetchModel(ctx, cfg.GetModel)
			if err != nil {
				return "", "", "", fmt.Errorf("fetch model: %w", err)
			}
		}
		if modelPath == "" {
			return "", "", "", fmt.Errorf("generative model required via -model, -get-model, or LITERTLM_MODEL")
		}
	}

	return libDir, embedPath, modelPath, nil
}

func buildLogger(format string) *slog.Logger {
	opts := &slog.HandlerOptions{Level: slog.LevelInfo}
	if strings.EqualFold(strings.TrimSpace(format), "json") {
		return slog.New(slog.NewJSONHandler(os.Stderr, opts))
	}
	return slog.New(slog.NewTextHandler(os.Stderr, opts))
}

func encodeJSONStdout(v any) error {
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(v)
}

func singleLinePreview(s string, maxLen int) string {
	one := strings.Join(strings.Fields(s), " ")
	if len(one) <= maxLen {
		return one
	}
	return one[:maxLen-3] + "..."
}

func parseLogLevel(raw string) (litertlm.LogLevel, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "verbose", "0":
		return litertlm.LogVerbose, nil
	case "debug", "1":
		return litertlm.LogDebug, nil
	case "info", "2":
		return litertlm.LogInfo, nil
	case "warning", "warn", "3":
		return litertlm.LogWarning, nil
	case "error", "4":
		return litertlm.LogError, nil
	case "fatal", "5":
		return litertlm.LogFatal, nil
	case "quiet", "1000", "":
		return litertlm.LogQuiet, nil
	default:
		return litertlm.LogQuiet, fmt.Errorf("unsupported -loglevel %q", raw)
	}
}

func displayURL(addr string) string {
	if strings.HasPrefix(addr, ":") {
		return "http://localhost" + addr
	}
	if after, ok := strings.CutPrefix(addr, "0.0.0.0:"); ok {
		return "http://localhost:" + after
	}
	return "http://" + addr
}

func printRootUsage(w io.Writer) {
	_, _ = fmt.Fprintln(w, `know-now — local multimodal knowledge base and aggregation service

Usage:
  know-now [serve] [flags]      Start the HTTP server and embedded web UI (default)
  know-now index   [flags]      Index local directories into SQLite and exit
  know-now search  [flags] <q>  Run hybrid BM25 + EmbeddingGemma 2 lookup without loading Gemma 4
  know-now ask     [flags] <q>  Stream a grounded or tool-driven answer to stdout

Run "know-now <subcommand> -h" for subcommand-specific flags.`)
}

func printSubcommandUsage(w io.Writer, subcmd string, fs *flag.FlagSet) {
	_, _ = fmt.Fprintf(w, "Usage: know-now %s [flags]\n\nFlags:\n", subcmd)
	fs.PrintDefaults()
}
