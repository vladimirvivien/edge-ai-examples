package kb

import (
	"context"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"

	"github.com/vladimirvivien/edge-ai-examples/llm/know-now/internal/store"
)

const defaultMaxFileBytes = int64(25 << 20)

// SyncSourceSpec configures incremental stdlib WalkDir synchronization for one directory or file.
type SyncSourceSpec struct {
	Path         string
	Collection   string
	Include      []string
	Exclude      []string
	MaxDepth     int // <0 unlimited, 0 = root directory files only, >0 max subdirectory depth
	MaxFileBytes int64
	Prune        bool
}

// SyncReport summarizes files scanned, updated, skipped, and pruned for one source.
type SyncReport struct {
	Path         string `json:"path"`
	Collection   string `json:"collection"`
	Scanned      int    `json:"scanned"`
	Indexed      int    `json:"indexed"`
	Updated      int    `json:"updated"`
	Unchanged    int    `json:"unchanged"`
	SkippedDepth int    `json:"skipped_depth"`
	SkippedAudio int    `json:"skipped_audio"`
	SkippedLarge int    `json:"skipped_large"`
	SkippedOther int    `json:"skipped_other"`
	Pruned       int    `json:"pruned"`
}

// ClassifyFile maps a filename extension to its ingestion kind ("text", "image", "audio")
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
	default:
		return "", "", false
	}
}

// ContainsAudioFiles reports whether any file matching the configured sync specs is audio,
// allowing batch indexers to skip loading Gemma 4 when only text or images are present.
func ContainsAudioFiles(specs []SyncSourceSpec) bool {
	found := false
	for _, spec := range specs {
		var rep SyncReport
		_ = walkSourceFiles(context.Background(), spec, &rep, func(w walkedFile) error {
			if w.kind == "audio" {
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
	absPath, err := filepath.Abs(path)
	if err != nil {
		return store.SourceSummary{}, fmt.Errorf("kb: resolve file %q: %w", path, err)
	}
	kind, mime, ok := ClassifyFile(absPath)
	if !ok {
		return store.SourceSummary{}, fmt.Errorf("kb: unsupported file extension for %q", filepath.Base(absPath))
	}
	data, err := os.ReadFile(absPath)
	if err != nil {
		return store.SourceSummary{}, fmt.Errorf("kb: read file %q: %w", absPath, err)
	}
	if len(data) == 0 {
		return store.SourceSummary{}, fmt.Errorf("kb: file %q is empty", filepath.Base(absPath))
	}

	if meta.Origin == "" {
		meta.Origin = "file"
	}
	if meta.SourcePath == "" {
		meta.SourcePath = filepath.Clean(absPath)
	}
	if meta.ID == "" {
		meta.ID = pathSourceID(meta.SourcePath)
	}
	if meta.ContentHash == "" {
		meta.ContentHash = sha256Hex(data)
	}
	return s.ingestByKind(ctx, filepath.Base(absPath), kind, mime, data, meta)
}

// SyncAll runs SyncDir sequentially across all configured SyncSources.
func (s *Service) SyncAll(ctx context.Context) ([]SyncReport, error) {
	reports := make([]SyncReport, 0, len(s.syncSources))
	for _, spec := range s.syncSources {
		rep, err := s.SyncDir(ctx, spec)
		if err != nil {
			return reports, err
		}
		reports = append(reports, rep)
	}
	return reports, nil
}

// SyncDir incrementally indexes supported files under spec.Path using Go's stdlib
// filepath.WalkDir with depth caps, ignore rules, and SHA-256 content-hash checks.
func (s *Service) SyncDir(ctx context.Context, spec SyncSourceSpec) (SyncReport, error) {
	s.syncMu.Lock()
	defer s.syncMu.Unlock()

	if strings.TrimSpace(spec.Path) == "" {
		return SyncReport{}, fmt.Errorf("kb: sync source path is empty")
	}
	absRoot, err := filepath.Abs(spec.Path)
	if err != nil {
		return SyncReport{}, fmt.Errorf("kb: resolve sync path %q: %w", spec.Path, err)
	}
	collection := strings.TrimSpace(spec.Collection)
	if collection == "" {
		collection = "default"
	}

	report := SyncReport{
		Path:       filepath.Clean(absRoot),
		Collection: collection,
	}

	seen := make(map[string]struct{})
	err = walkSourceFiles(ctx, spec, &report, func(w walkedFile) error {
		seen[w.absPath] = struct{}{}

		if w.kind == "audio" && s.generator == nil {
			report.SkippedAudio++
			return nil
		}

		data, readErr := os.ReadFile(w.absPath)
		if readErr != nil {
			return fmt.Errorf("kb: read %q: %w", w.absPath, readErr)
		}
		if len(strings.TrimSpace(string(data))) == 0 && w.kind == "text" {
			report.SkippedOther++
			return nil
		}
		if len(data) == 0 {
			report.SkippedOther++
			return nil
		}

		hash := sha256Hex(data)
		existing, lookupErr := s.store.GetSourceByPath(ctx, w.absPath)
		if lookupErr == nil {
			if existing.ContentHash == hash && existing.Collection == collection {
				report.Unchanged++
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
		} else {
			report.Indexed++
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
	absRoot, err := filepath.Abs(spec.Path)
	if err != nil {
		return fmt.Errorf("kb: resolve sync path %q: %w", spec.Path, err)
	}
	if _, statErr := os.Stat(absRoot); statErr != nil {
		return fmt.Errorf("kb: stat sync path %q: %w", absRoot, statErr)
	}
	maxBytes := spec.MaxFileBytes
	if maxBytes <= 0 {
		maxBytes = defaultMaxFileBytes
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
		if info.Size() > maxBytes {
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
