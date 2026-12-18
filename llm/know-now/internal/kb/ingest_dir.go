package kb

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/vladimirvivien/edge-ai-examples/llm/know-now/internal/store"
)

const (
	defaultMaxFileBytes = int64(25 << 20)
	defaultMaxDirDepth  = 8
)

// SyncDirInfo describes a configured or UI-added local directory synced by know-now.
type SyncDirInfo struct {
	Path       string `json:"path"`
	FromConfig bool   `json:"from_config"`
}

// SyncSourceSpec configures incremental stdlib WalkDir synchronization for one directory or file.
type SyncSourceSpec struct {
	Path         string
	Include      []string
	Exclude      []string
	MaxDepth     int // <0 unlimited, 0 = root directory files only, >0 max subdirectory depth
	MaxFileBytes int64
	Prune        bool
}

// SyncReport summarizes files scanned, updated, skipped, and pruned for one source.
type SyncReport struct {
	Path         string `json:"path"`
	Scanned      int    `json:"scanned"`
	Indexed      int    `json:"indexed"`
	Updated      int    `json:"updated"`
	Unchanged    int    `json:"unchanged"`
	SkippedDepth int    `json:"skipped_depth"`
	SkippedAudio int    `json:"skipped_audio"`
	SkippedVideo int    `json:"skipped_video"`
	SkippedLarge int    `json:"skipped_large"`
	SkippedOther int    `json:"skipped_other"`
	Pruned       int    `json:"pruned"`
}

// ClassifyFile maps a filename extension to its ingestion kind ("text", "image", "audio", "video")
// and canonical MIME type.
func ClassifyFile(name string) (kind, mime string, ok bool) {
	switch strings.ToLower(filepath.Ext(name)) {
	case ".md", ".markdown":
		return "text", "text/markdown; charset=utf-8", true
	case ".txt", ".json", ".yaml", ".yml", ".csv", ".log", ".go", ".sql", ".toml", ".sh", ".py", ".ts", ".js", ".xml", ".ini", ".conf":
		return "text", "text/plain; charset=utf-8", true
	case ".png":
		return "image", "image/png", true
	case ".jpg", ".jpeg":
		return "image", "image/jpeg", true
	case ".webp":
		return "image", "image/webp", true
	case ".gif":
		return "image", "image/gif", true
	case ".wav":
		return "audio", "audio/wav", true
	case ".mp3":
		return "audio", "audio/mpeg", true
	case ".ogg":
		return "audio", "audio/ogg", true
	case ".flac":
		return "audio", "audio/flac", true
	case ".m4a":
		return "audio", "audio/mp4", true
	case ".aac":
		return "audio", "audio/aac", true
	case ".mp4":
		return "video", "video/mp4", true
	case ".mov":
		return "video", "video/quicktime", true
	case ".mkv":
		return "video", "video/x-matroska", true
	case ".webm":
		return "video", "video/webm", true
	default:
		return "", "", false
	}
}

// ContainsAudioFiles reports whether any file matching the configured sync specs is audio,
// allowing batch indexers to skip loading Gemma 4 when only text or images are present.
func ContainsAudioFiles(specs []SyncSourceSpec) bool {
	return containsKindFiles(specs, "audio")
}

// ContainsVideoFiles reports whether any file matching the configured sync specs is video,
// allowing batch indexers to load Gemma 4 only when video audio-track transcription is possible.
func ContainsVideoFiles(specs []SyncSourceSpec) bool {
	return containsKindFiles(specs, "video")
}

func containsKindFiles(specs []SyncSourceSpec, targetKind string) bool {
	found := false
	for _, spec := range specs {
		var rep SyncReport
		_ = walkSourceFiles(context.Background(), spec, &rep, func(w walkedFile) error {
			if w.kind == targetKind {
				found = true
				return fs.SkipAll
			}
			return nil
		})
		if found {
			return true
		}
	}
	return false
}

// IngestFile reads and indexes a local file at path with explicit provenance metadata.
func (s *Service) IngestFile(ctx context.Context, path string, meta IngestMeta) (store.SourceSummary, error) {
	absPath, err := normalizeSyncPath(path)
	if err != nil {
		return store.SourceSummary{}, err
	}
	kind, mime, ok := ClassifyFile(absPath)
	if !ok {
		return store.SourceSummary{}, fmt.Errorf("kb: unsupported file extension for %q", filepath.Base(absPath))
	}

	if meta.Origin == "" {
		meta.Origin = "file"
	}
	if meta.SourcePath == "" {
		meta.SourcePath = absPath
	}
	if meta.ID == "" {
		meta.ID = pathSourceID(meta.SourcePath)
	}
	if strings.TrimSpace(meta.Collection) == "" {
		meta.Collection = filepath.Dir(absPath)
	}

	if kind == "video" {
		if !s.canExtractVideo() {
			return store.SourceSummary{}, ErrFFmpegMissing
		}
		info, statErr := os.Stat(absPath)
		if statErr != nil {
			return store.SourceSummary{}, fmt.Errorf("kb: stat file %q: %w", absPath, statErr)
		}
		if info.Size() == 0 {
			return store.SourceSummary{}, fmt.Errorf("kb: file %q is empty", filepath.Base(absPath))
		}
		if meta.ContentHash == "" {
			hash, hashErr := sha256File(absPath)
			if hashErr != nil {
				return store.SourceSummary{}, fmt.Errorf("kb: hash file %q: %w", absPath, hashErr)
			}
			meta.ContentHash = hash
		}
		return s.ingestVideoPathWithMeta(ctx, filepath.Base(absPath), mime, absPath, info.Size(), meta)
	}

	data, err := os.ReadFile(absPath)
	if err != nil {
		return store.SourceSummary{}, fmt.Errorf("kb: read file %q: %w", absPath, err)
	}
	if len(data) == 0 {
		return store.SourceSummary{}, fmt.Errorf("kb: file %q is empty", filepath.Base(absPath))
	}
	if meta.ContentHash == "" {
		meta.ContentHash = sha256Hex(data)
	}
	return s.ingestByKind(ctx, filepath.Base(absPath), kind, mime, data, meta)
}

func normalizeSyncPath(raw string) (string, error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return "", fmt.Errorf("kb: directory path is empty")
	}
	if trimmed == "~" || strings.HasPrefix(trimmed, "~/") || strings.HasPrefix(trimmed, `~\`) {
		home, err := os.UserHomeDir()
		if err != nil {
			return "", fmt.Errorf("kb: resolve home directory: %w", err)
		}
		rest := strings.TrimPrefix(trimmed[1:], "/")
		rest = strings.TrimPrefix(rest, `\`)
		if rest == "" {
			trimmed = home
		} else {
			trimmed = filepath.Join(home, rest)
		}
	}
	absPath, err := filepath.Abs(trimmed)
	if err != nil {
		return "", fmt.Errorf("kb: resolve directory %q: %w", raw, err)
	}
	return filepath.Clean(absPath), nil
}

func sameSyncPath(a, b string) bool {
	ca := filepath.Clean(a)
	cb := filepath.Clean(b)
	if runtime.GOOS == "windows" {
		return strings.EqualFold(ca, cb)
	}
	return ca == cb
}

func syncPathKey(p string) string {
	c := filepath.Clean(p)
	if runtime.GOOS == "windows" {
		return strings.ToLower(c)
	}
	return c
}

func (s *Service) newUISyncSpec(absPath string) SyncSourceSpec {
	return SyncSourceSpec{
		Path:         filepath.Clean(absPath),
		MaxDepth:     s.defaultMaxDepth,
		MaxFileBytes: s.defaultMaxFileBytes,
		Prune:        s.defaultPrune,
	}
}

func (s *Service) snapshotSyncSpecs() []SyncSourceSpec {
	s.syncSourcesMu.RLock()
	defer s.syncSourcesMu.RUnlock()

	seen := make(map[string]struct{}, len(s.syncSources)+len(s.uiSyncSources))
	out := make([]SyncSourceSpec, 0, len(s.syncSources)+len(s.uiSyncSources))
	for _, spec := range s.syncSources {
		key := syncPathKey(spec.Path)
		seen[key] = struct{}{}
		out = append(out, spec)
	}
	for _, spec := range s.uiSyncSources {
		key := syncPathKey(spec.Path)
		if _, dup := seen[key]; dup {
			continue
		}
		seen[key] = struct{}{}
		out = append(out, spec)
	}
	return out
}

// ListSyncDirs returns configured and UI-added local directories synced by know-now.
func (s *Service) ListSyncDirs() []SyncDirInfo {
	s.syncSourcesMu.RLock()
	defer s.syncSourcesMu.RUnlock()

	seen := make(map[string]struct{}, len(s.syncSources)+len(s.uiSyncSources))
	out := make([]SyncDirInfo, 0, len(s.syncSources)+len(s.uiSyncSources))
	for _, spec := range s.syncSources {
		key := syncPathKey(spec.Path)
		seen[key] = struct{}{}
		out = append(out, SyncDirInfo{
			Path:       spec.Path,
			FromConfig: true,
		})
	}
	for _, spec := range s.uiSyncSources {
		key := syncPathKey(spec.Path)
		if _, dup := seen[key]; dup {
			continue
		}
		seen[key] = struct{}{}
		out = append(out, SyncDirInfo{
			Path:       spec.Path,
			FromConfig: false,
		})
	}
	return out
}

// SyncSourceCount returns the total number of configured and UI-added directories.
func (s *Service) SyncSourceCount() int {
	return len(s.snapshotSyncSpecs())
}

// AddSyncDir validates a local directory, persists it in SQLite, and triggers background
// indexing immediately if runtime models are loaded.
func (s *Service) AddSyncDir(ctx context.Context, rawPath string) (info SyncDirInfo, indexingStarted bool, err error) {
	absPath, err := normalizeSyncPath(rawPath)
	if err != nil {
		return SyncDirInfo{}, false, err
	}
	fi, statErr := os.Stat(absPath)
	if statErr != nil {
		return SyncDirInfo{}, false, fmt.Errorf("kb: directory %q: %w", absPath, statErr)
	}
	if !fi.IsDir() {
		return SyncDirInfo{}, false, fmt.Errorf("kb: %q is not a directory", absPath)
	}

	if _, upErr := s.store.UpsertSyncDir(ctx, absPath); upErr != nil {
		return SyncDirInfo{}, false, upErr
	}

	spec := s.newUISyncSpec(absPath)
	fromConfig := false
	modelsReady := true
	if _, embErr := s.getEmbedder(); embErr != nil {
		modelsReady = false
	} else if s.HasLLM() {
		if _, genErr := s.getGenerator(); genErr != nil {
			modelsReady = false
		}
	}

	s.syncSourcesMu.Lock()
	for _, cfgSpec := range s.syncSources {
		if sameSyncPath(cfgSpec.Path, absPath) {
			fromConfig = true
			spec = cfgSpec
			break
		}
	}
	if !fromConfig {
		replaced := false
		for i, cur := range s.uiSyncSources {
			if sameSyncPath(cur.Path, absPath) {
				s.uiSyncSources[i] = spec
				replaced = true
				break
			}
		}
		if !replaced {
			s.uiSyncSources = append(s.uiSyncSources, spec)
		}
	}
	if modelsReady && !s.closing {
		indexingStarted = true
		s.bgWG.Go(func() {
			_, _ = s.SyncDir(s.bgCtx, spec)
		})
	}
	s.syncSourcesMu.Unlock()

	return SyncDirInfo{
		Path:       absPath,
		FromConfig: fromConfig,
	}, indexingStarted, nil
}

// RemoveSyncDir removes a UI-added local directory and optionally deletes its indexed
// records from SQLite without deleting files on disk.
func (s *Service) RemoveSyncDir(ctx context.Context, rawPath string, pruneSources bool) error {
	absPath, err := normalizeSyncPath(rawPath)
	if err != nil {
		return err
	}

	s.syncSourcesMu.Lock()
	for _, cfgSpec := range s.syncSources {
		if sameSyncPath(cfgSpec.Path, absPath) {
			s.syncSourcesMu.Unlock()
			return ErrConfiguredSyncDir
		}
	}
	filtered := s.uiSyncSources[:0]
	for _, cur := range s.uiSyncSources {
		if !sameSyncPath(cur.Path, absPath) {
			filtered = append(filtered, cur)
		}
	}
	s.uiSyncSources = filtered
	s.syncSourcesMu.Unlock()

	if delErr := s.store.DeleteSyncDir(ctx, absPath); delErr != nil {
		return delErr
	}

	if pruneSources {
		existing, listErr := s.store.ListSourcesByOriginPrefix(ctx, "file", absPath)
		if listErr != nil {
			return listErr
		}
		for _, item := range existing {
			if srcDelErr := s.store.DeleteSource(ctx, item.ID); srcDelErr != nil {
				return srcDelErr
			}
		}
	}
	return nil
}

// SyncAll runs SyncDir sequentially across all configured and UI-added directories.
func (s *Service) SyncAll(ctx context.Context) ([]SyncReport, error) {
	specs := s.snapshotSyncSpecs()
	if len(specs) == 0 {
		return nil, nil
	}
	if _, err := s.getEmbedder(); err != nil {
		return nil, err
	}
	if s.HasLLM() {
		if _, err := s.getGenerator(); err != nil {
			return nil, err
		}
	}
	s.syncMu.Lock()
	defer s.syncMu.Unlock()

	s.beginIndexOp(true, "")
	var syncErr error
	defer func() {
		s.endIndexOp(syncErr)
	}()

	s.setIndexTotal(countSyncFiles(ctx, specs))

	reports := make([]SyncReport, 0, len(specs))
	for _, spec := range specs {
		rep, err := s.syncDirLocked(ctx, spec)
		if err != nil {
			syncErr = err
			return reports, syncErr
		}
		reports = append(reports, rep)
	}
	return reports, nil
}

// SyncDir incrementally indexes supported files under spec.Path using Go's stdlib
// filepath.WalkDir with depth caps, ignore rules, and SHA-256 content-hash checks.
func (s *Service) SyncDir(ctx context.Context, spec SyncSourceSpec) (SyncReport, error) {
	if _, err := s.getEmbedder(); err != nil {
		return SyncReport{}, err
	}
	if s.HasLLM() {
		if _, err := s.getGenerator(); err != nil {
			return SyncReport{}, err
		}
	}
	s.syncMu.Lock()
	defer s.syncMu.Unlock()

	s.beginIndexOp(true, "")
	var syncErr error
	defer func() {
		s.endIndexOp(syncErr)
	}()

	s.setIndexTotal(countSyncFiles(ctx, []SyncSourceSpec{spec}))

	rep, err := s.syncDirLocked(ctx, spec)
	if err != nil {
		syncErr = err
		return rep, syncErr
	}
	return rep, nil
}

func countSyncFiles(ctx context.Context, specs []SyncSourceSpec) int {
	total := 0
	for _, spec := range specs {
		if strings.TrimSpace(spec.Path) == "" {
			continue
		}
		var scratch SyncReport
		_ = walkSourceFiles(ctx, spec, &scratch, func(walkedFile) error {
			total++
			return nil
		})
	}
	return total
}

func (s *Service) syncDirLocked(ctx context.Context, spec SyncSourceSpec) (SyncReport, error) {
	if strings.TrimSpace(spec.Path) == "" {
		return SyncReport{}, fmt.Errorf("kb: sync source path is empty")
	}
	absRoot, err := normalizeSyncPath(spec.Path)
	if err != nil {
		return SyncReport{}, err
	}
	fi, statErr := os.Stat(absRoot)
	if statErr != nil {
		return SyncReport{}, fmt.Errorf("kb: stat sync path %q: %w", absRoot, statErr)
	}
	collection := absRoot
	if !fi.IsDir() {
		collection = filepath.Dir(absRoot)
	}

	report := SyncReport{
		Path: absRoot,
	}

	seen := make(map[string]struct{})
	err = walkSourceFiles(ctx, spec, &report, func(w walkedFile) error {
		seen[w.absPath] = struct{}{}
		s.setIndexCurrent(w.rel)

		if w.kind == "audio" {
			if _, genErr := s.getGenerator(); genErr != nil {
				if errors.Is(genErr, ErrLLMDisabled) {
					report.SkippedAudio++
					s.addIndexProgress(1, 0, 0, 0)
					return nil
				}
				return genErr
			}
		}
		if w.kind == "video" {
			if !s.canExtractVideo() {
				report.SkippedVideo++
				s.addIndexProgress(1, 0, 0, 0)
				return nil
			}
			hash, hashErr := sha256File(w.absPath)
			if hashErr != nil {
				return fmt.Errorf("kb: hash %q: %w", w.absPath, hashErr)
			}
			existing, lookupErr := s.store.GetSourceByPath(ctx, w.absPath)
			if lookupErr == nil && existing.ContentHash == hash && existing.Collection == collection {
				report.Unchanged++
				s.addIndexProgress(1, 0, 0, 1)
				return nil
			}
			id := pathSourceID(w.absPath)
			if existing.ID != "" {
				id = existing.ID
			}
			if _, inErr := s.ingestVideoPathWithMeta(ctx, w.name, w.mime, w.absPath, w.size, IngestMeta{
				ID:          id,
				Origin:      "file",
				SourcePath:  w.absPath,
				ContentHash: hash,
				Collection:  collection,
			}); inErr != nil {
				return fmt.Errorf("kb: ingest %q: %w", w.absPath, inErr)
			}
			if lookupErr == nil {
				report.Updated++
				s.addIndexProgress(1, 0, 1, 0)
			} else {
				report.Indexed++
				s.addIndexProgress(1, 1, 0, 0)
			}
			return nil
		}

		data, readErr := os.ReadFile(w.absPath)
		if readErr != nil {
			return fmt.Errorf("kb: read %q: %w", w.absPath, readErr)
		}
		if len(strings.TrimSpace(string(data))) == 0 && w.kind == "text" {
			report.SkippedOther++
			s.addIndexProgress(1, 0, 0, 0)
			return nil
		}
		if len(data) == 0 {
			report.SkippedOther++
			s.addIndexProgress(1, 0, 0, 0)
			return nil
		}

		hash := sha256Hex(data)
		existing, lookupErr := s.store.GetSourceByPath(ctx, w.absPath)
		if lookupErr == nil {
			if existing.ContentHash == hash && existing.Collection == collection {
				report.Unchanged++
				s.addIndexProgress(1, 0, 0, 1)
				return nil
			}
		}

		id := pathSourceID(w.absPath)
		if existing.ID != "" {
			id = existing.ID
		}
		_, inErr := s.ingestByKind(ctx, w.name, w.kind, w.mime, data, IngestMeta{
			ID:          id,
			Origin:      "file",
			SourcePath:  w.absPath,
			ContentHash: hash,
			Collection:  collection,
		})
		if inErr != nil {
			return fmt.Errorf("kb: ingest %q: %w", w.absPath, inErr)
		}
		if lookupErr == nil {
			report.Updated++
			s.addIndexProgress(1, 0, 1, 0)
		} else {
			report.Indexed++
			s.addIndexProgress(1, 1, 0, 0)
		}
		return nil
	})
	if err != nil {
		return report, err
	}

	if spec.Prune {
		existingList, listErr := s.store.ListSourcesByOriginPrefix(ctx, "file", absRoot)
		if listErr != nil {
			return report, listErr
		}
		for _, item := range existingList {
			if _, ok := seen[filepath.Clean(item.SourcePath)]; ok {
				continue
			}
			if delErr := s.store.DeleteSource(ctx, item.ID); delErr != nil {
				return report, delErr
			}
			report.Pruned++
		}
	}

	return report, nil
}

type walkedFile struct {
	absPath string
	rel     string
	name    string
	kind    string
	mime    string
	size    int64
}

func walkSourceFiles(ctx context.Context, spec SyncSourceSpec, report *SyncReport, fn func(walkedFile) error) error {
	absRoot, err := normalizeSyncPath(spec.Path)
	if err != nil {
		return err
	}
	if _, statErr := os.Stat(absRoot); statErr != nil {
		return fmt.Errorf("kb: stat sync path %q: %w", absRoot, statErr)
	}

	return filepath.WalkDir(absRoot, func(path string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if ctxErr := ctx.Err(); ctxErr != nil {
			return ctxErr
		}

		rel, relErr := filepath.Rel(absRoot, path)
		if relErr != nil {
			return relErr
		}

		if d.IsDir() {
			if rel == "." {
				return nil
			}
			if isIgnoredDirName(d.Name()) {
				return filepath.SkipDir
			}
			depth := dirDepth(rel)
			if spec.MaxDepth >= 0 && depth > spec.MaxDepth {
				report.SkippedDepth++
				return filepath.SkipDir
			}
			return nil
		}

		// Do not follow symlinks or hidden dotfiles discovered inside walked directories.
		if d.Type()&fs.ModeSymlink != 0 {
			report.SkippedOther++
			return nil
		}
		if rel != "." && strings.HasPrefix(d.Name(), ".") {
			report.SkippedOther++
			return nil
		}

		slashRel := filepath.ToSlash(rel)
		if len(spec.Exclude) > 0 && matchesAnyGlob(spec.Exclude, d.Name(), slashRel) {
			report.SkippedOther++
			return nil
		}
		if len(spec.Include) > 0 && !matchesAnyGlob(spec.Include, d.Name(), slashRel) {
			report.SkippedOther++
			return nil
		}

		kind, mime, ok := ClassifyFile(d.Name())
		if !ok {
			report.SkippedOther++
			return nil
		}

		info, infoErr := d.Info()
		if infoErr != nil {
			return infoErr
		}
		if info.Size() == 0 {
			report.SkippedOther++
			return nil
		}
		if info.Size() > maxBytesForKind(spec.MaxFileBytes, kind) {
			report.SkippedLarge++
			return nil
		}

		report.Scanned++
		return fn(walkedFile{
			absPath: filepath.Clean(path),
			rel:     slashRel,
			name:    d.Name(),
			kind:    kind,
			mime:    mime,
			size:    info.Size(),
		})
	})
}

func dirDepth(rel string) int {
	clean := filepath.Clean(rel)
	if clean == "." || clean == "" {
		return 0
	}
	return strings.Count(clean, string(filepath.Separator)) + 1
}

func isIgnoredDirName(name string) bool {
	if strings.HasPrefix(name, ".") {
		return true
	}
	switch name {
	case "node_modules", "vendor", "venv", "__pycache__", "dist", "build", "target":
		return true
	default:
		return false
	}
}

func maxBytesForKind(configured int64, kind string) int64 {
	if configured <= 0 || (configured == defaultMaxFileBytes && kind == "video") {
		if kind == "video" {
			return defaultMaxVideoBytes
		}
		return defaultMaxFileBytes
	}
	return configured
}

func matchesAnyGlob(patterns []string, baseName, relPath string) bool {
	for _, raw := range patterns {
		pat := strings.TrimSpace(raw)
		if pat == "" {
			continue
		}
		if ok, _ := filepath.Match(pat, baseName); ok {
			return true
		}
		if ok, _ := filepath.Match(pat, relPath); ok {
			return true
		}
	}
	return false
}
