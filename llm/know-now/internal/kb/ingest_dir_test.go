package kb

import (
	"context"
	"encoding/base64"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/vladimirvivien/edge-ai-examples/llm/know-now/internal/engine"
	"github.com/vladimirvivien/edge-ai-examples/llm/know-now/internal/store"
)

type countingEmbedder struct {
	fakeEmbedder
	batchCalls      int
	imageCalls      int
	multiImageCalls int
}

func (c *countingEmbedder) EmbedBatch(ctx context.Context, texts []string) ([][]float32, error) {
	c.batchCalls++
	return c.fakeEmbedder.EmbedBatch(ctx, texts)
}

func (c *countingEmbedder) EmbedImage(ctx context.Context, data []byte, mime string) ([]float32, error) {
	c.imageCalls++
	return c.fakeEmbedder.EmbedImage(ctx, data, mime)
}

func (c *countingEmbedder) EmbedImages(ctx context.Context, imgs []engine.ImageInput) ([]float32, error) {
	c.multiImageCalls++
	return c.fakeEmbedder.EmbedImages(ctx, imgs)
}

func newTestKBWithCounter(t *testing.T, withLLM bool, opts ...ServiceOption) (*Service, *countingEmbedder) {
	t.Helper()
	st, err := store.Open(filepath.Join(t.TempDir(), "kb.db"))
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	t.Cleanup(func() { _ = st.Close() })

	emb := &countingEmbedder{}
	if !withLLM {
		return NewService(st, emb, nil, opts...), emb
	}
	return NewService(st, emb, &fakeGenerator{}, opts...), emb
}

func writeFileTree(t *testing.T, root string, files map[string]string) {
	t.Helper()
	for rel, body := range files {
		p := filepath.Join(root, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatalf("MkdirAll %s: %v", p, err)
		}
		if err := os.WriteFile(p, []byte(body), 0o600); err != nil {
			t.Fatalf("WriteFile %s: %v", p, err)
		}
	}
}

func TestSyncDirDepthLimitsIgnoresAndGlobs(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	root := t.TempDir()
	writeFileTree(t, root, map[string]string{
		"d0.md":               "# Root\n\nRoot level thermal specification 85C.",
		"d1/note.md":          "# Depth 1\n\nFan ramps smoothly at 68C.",
		"d1/diagram.png":      "FAKEPNG",
		"d1/d2/deep.md":       "# Depth 2\n\nShould be skipped when MaxDepth=1.",
		"d1/d2/d3/deeper.md":  "# Depth 3\n\nIncluded only when unlimited.",
		".git/config":         "core = ignored",
		".jj/working":         "ignored",
		"node_modules/pkg.md": "# Node module ignored",
		"d1/skip.log":         "excluded by glob",
		"d1/oversized.txt":    strings.Repeat("x", 2048),
		"d1/unsupported.bin":  "binary ignored",
		"d1/voice.wav":        "RIFFAUDIO",
	})

	// Depth 0 only scans root files.
	svc0, _ := newTestKBWithCounter(t, false)
	rep0, err := svc0.SyncDir(ctx, SyncSourceSpec{
		Path:       root,
		Collection: "ops",
		MaxDepth:   0,
	})
	if err != nil {
		t.Fatalf("SyncDir depth=0: %v", err)
	}
	if rep0.Indexed != 1 || rep0.SkippedDepth == 0 {
		t.Fatalf("unexpected depth=0 report: %+v", rep0)
	}

	// Depth 1 without LLM: reads d0.md, d1/note.md, d1/diagram.png; skips deep.md, skipped_audio, large, exclude glob.
	svc1, emb1 := newTestKBWithCounter(t, false)
	spec := SyncSourceSpec{
		Path:         root,
		Collection:   "infra",
		Exclude:      []string{"*.log"},
		MaxDepth:     1,
		MaxFileBytes: 1024,
		Prune:        true,
	}
	rep1, err := svc1.SyncDir(ctx, spec)
	if err != nil {
		t.Fatalf("SyncDir depth=1: %v", err)
	}
	if rep1.Indexed != 3 || rep1.SkippedAudio != 1 || rep1.SkippedLarge != 1 || rep1.SkippedDepth == 0 {
		t.Fatalf("unexpected depth=1 report: %+v", rep1)
	}
	prevCalls := emb1.batchCalls + emb1.imageCalls

	// Re-syncing unchanged files should skip embedding via SHA-256 delta check.
	repUnchanged, err := svc1.SyncDir(ctx, spec)
	if err != nil {
		t.Fatalf("SyncDir unchanged: %v", err)
	}
	if repUnchanged.Unchanged != 3 || repUnchanged.Indexed != 0 || repUnchanged.Updated != 0 {
		t.Fatalf("expected 3 unchanged on repeat sync, got %+v", repUnchanged)
	}
	if emb1.batchCalls+emb1.imageCalls != prevCalls {
		t.Fatalf("unchanged re-sync triggered embeddings")
	}

	// Modify one file and remove another, then re-sync with Prune=true.
	writeFileTree(t, root, map[string]string{
		"d1/note.md": "# Depth 1 Updated\n\nThermal emergency cutoff is 92C.",
	})
	if remErr := os.Remove(filepath.Join(root, "d1", "diagram.png")); remErr != nil {
		t.Fatalf("Remove: %v", remErr)
	}
	repPruned, err := svc1.SyncDir(ctx, spec)
	if err != nil {
		t.Fatalf("SyncDir update+prune: %v", err)
	}
	if repPruned.Updated != 1 || repPruned.Unchanged != 1 || repPruned.Pruned != 1 {
		t.Fatalf("expected 1 updated, 1 unchanged, 1 pruned; got %+v", repPruned)
	}

	// Unlimited depth with Include glob picks up depth 3 Markdown when LLM enabled.
	svcUnlim, _ := newTestKBWithCounter(t, true)
	repUnlim, err := svcUnlim.SyncDir(ctx, SyncSourceSpec{
		Path:       root,
		Collection: "deep",
		Include:    []string{"*.md"},
		MaxDepth:   -1,
	})
	if err != nil {
		t.Fatalf("SyncDir unlimited: %v", err)
	}
	if repUnlim.Indexed != 4 {
		t.Fatalf("expected all 4 non-ignored .md files at unlimited depth, got %+v", repUnlim)
	}

	if !ContainsAudioFiles([]SyncSourceSpec{{Path: root, MaxDepth: 1}}) {
		t.Fatalf("expected ContainsAudioFiles to detect d1/voice.wav at depth 1")
	}
	if ContainsAudioFiles([]SyncSourceSpec{{Path: root, MaxDepth: 0}}) {
		t.Fatalf("did not expect audio files at depth 0")
	}
}

type blockingEmbedder struct {
	fakeEmbedder
	startedOnce sync.Once
	started     chan struct{}
	release     chan struct{}
}

func (b *blockingEmbedder) EmbedBatch(ctx context.Context, texts []string) ([][]float32, error) {
	b.startedOnce.Do(func() {
		close(b.started)
	})
	select {
	case <-b.release:
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	return b.fakeEmbedder.EmbedBatch(ctx, texts)
}

func TestSyncDirReportsLiveIndexingStatus(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	st, err := store.Open(filepath.Join(t.TempDir(), "live.db"))
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	t.Cleanup(func() { _ = st.Close() })

	root := t.TempDir()
	writeFileTree(t, root, map[string]string{
		"a.md": "# Alpha\n\nThermal spec alpha.",
		"b.md": "# Beta\n\nThermal spec beta.",
	})

	emb := &blockingEmbedder{
		started: make(chan struct{}),
		release: make(chan struct{}),
	}
	svc := NewService(st, emb, nil)

	type syncOutcome struct {
		rep SyncReport
		err error
	}
	doneCh := make(chan syncOutcome, 1)
	go func() {
		rep, syncErr := svc.SyncDir(ctx, SyncSourceSpec{
			Path:       root,
			Collection: "docs",
		})
		doneCh <- syncOutcome{rep: rep, err: syncErr}
	}()

	select {
	case <-emb.started:
	case <-time.After(5 * time.Second):
		close(emb.release)
		t.Fatalf("timed out waiting for SyncDir to enter EmbedBatch")
	}

	stLive, err := svc.Status(ctx)
	if err != nil {
		close(emb.release)
		t.Fatalf("Status during active sync: %v", err)
	}
	if !stLive.Indexing.Active || stLive.Indexing.Total != 2 || stLive.Indexing.Collection != "docs" || stLive.Indexing.CurrentPath == "" {
		close(emb.release)
		t.Fatalf("unexpected active indexing status: %+v", stLive.Indexing)
	}

	close(emb.release)

	var out syncOutcome
	select {
	case out = <-doneCh:
	case <-time.After(5 * time.Second):
		t.Fatalf("timed out waiting for SyncDir completion")
	}
	if out.err != nil || out.rep.Indexed != 2 {
		t.Fatalf("unexpected SyncDir outcome: rep=%+v err=%v", out.rep, out.err)
	}

	stDone, err := svc.Status(ctx)
	if err != nil {
		t.Fatalf("Status after sync: %v", err)
	}
	if stDone.Indexing.Active || stDone.Indexing.Total != 2 || stDone.Indexing.Processed != 2 ||
		stDone.Indexing.Indexed != 2 || stDone.Indexing.CurrentPath != "" || stDone.Indexing.LastError != "" {
		t.Fatalf("unexpected post-sync indexing status: %+v", stDone.Indexing)
	}
}

func TestSearchOnlyAndCollections(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	svc, _ := newTestKBWithCounter(t, false)

	// Status reports LLMEnabled=false cleanly.
	st, err := svc.Status(ctx)
	if err != nil || st.LLMEnabled || st.LLM.Name != "disabled" {
		t.Fatalf("unexpected search-only Status: %+v err=%v", st, err)
	}

	// AskStream, CompareStream, and IngestAudio reject cleanly with ErrLLMDisabled.
	if _, askErr := svc.AskStream(ctx, AskRequest{Question: "hello"}, nil); !errors.Is(askErr, ErrLLMDisabled) {
		t.Fatalf("expected ErrLLMDisabled on AskStream, got %v", askErr)
	}
	if cmpErr := svc.CompareStream(ctx, AskRequest{Question: "hello"}, nil); !errors.Is(cmpErr, ErrLLMDisabled) {
		t.Fatalf("expected ErrLLMDisabled on CompareStream, got %v", cmpErr)
	}
	if _, audErr := svc.IngestAudio(ctx, "", "a.wav", "audio/wav", []byte("RIFF")); !errors.Is(audErr, ErrLLMDisabled) {
		t.Fatalf("expected ErrLLMDisabled on IngestAudio, got %v", audErr)
	}

	// UpsertDirect ingests into separate collections and supports base64 binary images.
	if _, upErr := svc.UpsertDirect(ctx, UpsertRequest{
		Name:       "runbook.md",
		Path:       "ops/runbook.md",
		Collection: "ops",
		Content:    "# Kestrel Runbook\n\nThermal throttling threshold is 85C.",
	}); upErr != nil {
		t.Fatalf("UpsertDirect ops: %v", upErr)
	}
	if _, upErr := svc.UpsertDirect(ctx, UpsertRequest{
		Name:          "arch.png",
		Path:          "eng/arch.png",
		Collection:    "eng",
		ContentBase64: base64.StdEncoding.EncodeToString([]byte("PNGDATA")),
		Caption:       "Architecture topology diagram showing thermal telemetry path.",
	}); upErr != nil {
		t.Fatalf("UpsertDirect eng image: %v", upErr)
	}

	opsHits, err := svc.Search(ctx, SearchRequest{
		Query:       "thermal",
		Collections: []string{"ops"},
		TopK:        5,
	})
	if err != nil || len(opsHits) != 1 || opsHits[0].Collection != "ops" {
		t.Fatalf("collection-scoped Search unexpected: hits=%+v err=%v", opsHits, err)
	}

	cols, err := svc.ListCollections(ctx)
	if err != nil || len(cols) != 2 || cols[0].Name != "eng" || cols[1].Name != "ops" {
		t.Fatalf("ListCollections unexpected: %+v err=%v", cols, err)
	}
}
