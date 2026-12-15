package store

import (
	"context"
	"database/sql"
	"errors"
	"math"
	"path/filepath"
	"sync"
	"testing"
)

func openTestStore(t *testing.T) *Store {
	t.Helper()
	dbPath := filepath.Join(t.TempDir(), "test.db")
	st, err := Open(dbPath)
	if err != nil {
		t.Fatalf("Open(%q) failed: %v", dbPath, err)
	}
	t.Cleanup(func() {
		if closeErr := st.Close(); closeErr != nil {
			t.Errorf("Store.Close failed: %v", closeErr)
		}
	})
	return st
}

func TestBuildFTSQuery(t *testing.T) {
	t.Parallel()

	cases := []struct {
		raw  string
		want string
	}{
		{raw: "", want: ""},
		{raw: "?!@#$", want: ""},
		{raw: "a AND OR NOT NEAR", want: ""},
		{raw: "CGO_ENABLED=0 e2b-it?", want: `"cgo"* OR "enabled"* OR "e2b"* OR "it"*`},
		{raw: "Thermal throttling 85C", want: `"thermal"* OR "throttling"* OR "85c"*`},
	}

	for _, tc := range cases {
		if got := BuildFTSQuery(tc.raw); got != tc.want {
			t.Fatalf("BuildFTSQuery(%q) = %q, want %q", tc.raw, got, tc.want)
		}
	}
}

func TestCosineSimilarityAndMatryoshka(t *testing.T) {
	t.Parallel()

	a := []float32{1, 0, 0, 0}
	b := []float32{1, 0, 1, 1}

	// Leading 2 dims are identical; full 4 dims diverge.
	prefixSim := CosineSimilarity(a, b, 2)
	if math.Abs(prefixSim-1.0) > 1e-6 {
		t.Fatalf("Matryoshka dim=2 CosineSimilarity = %v, want 1.0", prefixSim)
	}
	fullSim := CosineSimilarity(a, b, 0)
	if fullSim >= 0.7 {
		t.Fatalf("full CosineSimilarity = %v, expected < 0.7", fullSim)
	}

	blob := EncodeFloat32s(b)
	decoded := DecodeFloat32s(blob)
	if len(decoded) != len(b) || decoded[2] != 1 {
		t.Fatalf("float32 round-trip mismatch: %v", decoded)
	}
}

func TestStoreCRUDAndHybridSearch(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	st := openTestStore(t)

	_, err := st.UpsertSource(ctx, SourceInput{
		ID:      "doc-thermal",
		Name:    "thermal.md",
		Kind:    "text",
		MIME:    "text/markdown",
		Summary: "Thermal thresholds",
		Chunks: []ChunkInput{
			{
				Index:     0,
				Heading:   "Throttling",
				Content:   "Thermal throttling triggers at 85C junction temperature.",
				Embedding: []float32{0.9, 0.1, 0, 0},
			},
			{
				Index:     1,
				Heading:   "Fan Curve",
				Content:   "PWM fan ramps at 68C.",
				Embedding: []float32{0.5, 0.5, 0, 0},
			},
		},
	})
	if err != nil {
		t.Fatalf("UpsertSource doc-thermal: %v", err)
	}

	_, err = st.UpsertSource(ctx, SourceInput{
		ID:       "img-arch",
		Name:     "arch.png",
		Kind:     "image",
		MIME:     "image/png",
		RawBytes: []byte{0x89, 'P', 'N', 'G'},
		Summary:  "Pipeline diagram",
		Chunks: []ChunkInput{
			{
				Index:     0,
				Heading:   "Image: arch.png",
				Content:   "System pipeline architecture diagram.",
				Embedding: []float32{0, 0.1, 0.9, 0},
			},
		},
	})
	if err != nil {
		t.Fatalf("UpsertSource img-arch: %v", err)
	}

	stats, err := st.Stats(ctx)
	if err != nil || stats.Sources != 2 || stats.Chunks != 3 {
		t.Fatalf("unexpected stats: %+v err=%v", stats, err)
	}

	// Verify raw retrieval.
	mime, name, data, err := st.GetSourceRaw(ctx, "img-arch")
	if err != nil || mime != "image/png" || name != "arch.png" || len(data) != 4 {
		t.Fatalf("GetSourceRaw mismatch: mime=%q name=%q len=%d err=%v", mime, name, len(data), err)
	}

	// Lexical-only search (Alpha=0).
	lexHits, err := st.HybridSearch(ctx, SearchOptions{
		Query: "85C throttling?!",
		TopK:  3,
		Alpha: 0,
	})
	if err != nil || len(lexHits) == 0 || lexHits[0].SourceID != "doc-thermal" {
		t.Fatalf("lexical search unexpected: hits=%+v err=%v", lexHits, err)
	}

	// Vector-only search (Alpha=1) should match image embedding cleanly.
	vecHits, err := st.HybridSearch(ctx, SearchOptions{
		Query:    "diagram",
		QueryVec: []float32{0, 0.1, 0.9, 0},
		TopK:     3,
		Alpha:    1,
	})
	if err != nil || len(vecHits) == 0 || vecHits[0].SourceID != "img-arch" {
		t.Fatalf("vector search unexpected: hits=%+v err=%v", vecHits, err)
	}

	// Filtered balanced search (Alpha=0.5).
	filtered, err := st.HybridSearch(ctx, SearchOptions{
		Query:     "throttling",
		QueryVec:  []float32{0.9, 0.1, 0, 0},
		SourceIDs: []string{"doc-thermal"},
		TopK:      5,
		Alpha:     0.5,
	})
	if err != nil || len(filtered) != 2 {
		t.Fatalf("filtered hybrid search unexpected: hits=%+v err=%v", filtered, err)
	}

	// Upsert same source ID replaces prior chunks and FTS rows cleanly.
	_, err = st.UpsertSource(ctx, SourceInput{
		ID:      "doc-thermal",
		Name:    "thermal.md",
		Kind:    "text",
		MIME:    "text/markdown",
		Summary: "Updated",
		Chunks: []ChunkInput{
			{
				Index:     0,
				Heading:   "Updated",
				Content:   "Emergency cutoff triggers at 92C.",
				Embedding: []float32{0.2, 0.8, 0, 0},
			},
		},
	})
	if err != nil {
		t.Fatalf("re-upsert failed: %v", err)
	}
	oldHits, err := st.HybridSearch(ctx, SearchOptions{Query: "85C", Alpha: 0, TopK: 5})
	if err != nil || len(oldHits) != 0 {
		t.Fatalf("expected stale FTS row removed, got %+v err=%v", oldHits, err)
	}

	// Delete cascades cleanly.
	if delErr := st.DeleteSource(ctx, "doc-thermal"); delErr != nil {
		t.Fatalf("DeleteSource failed: %v", delErr)
	}
	if !errors.Is(st.DeleteSource(ctx, "missing"), ErrNotFound) {
		t.Fatalf("expected ErrNotFound for missing source")
	}
}

func TestStoreConcurrentAccess(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	st := openTestStore(t)

	_, err := st.UpsertSource(ctx, SourceInput{
		ID:   "concurrent-1",
		Name: "notes.md",
		Kind: "text",
		MIME: "text/markdown",
		Chunks: []ChunkInput{
			{Index: 0, Heading: "Note", Content: "Offline search concurrency test.", Embedding: []float32{1, 0}},
		},
	})
	if err != nil {
		t.Fatalf("UpsertSource: %v", err)
	}

	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			for range 5 {
				if _, searchErr := st.HybridSearch(ctx, SearchOptions{
					Query:    "concurrency",
					QueryVec: []float32{1, 0},
					Alpha:    0.5,
					TopK:     3,
				}); searchErr != nil {
					t.Errorf("HybridSearch failed: %v", searchErr)
				}
			}
		})
	}
	wg.Wait()
}

func TestLegacyMigration(t *testing.T) {
	t.Parallel()
	dbPath := filepath.Join(t.TempDir(), "legacy.db")
	rawDB, err := sql.Open("sqlite", buildDSN(dbPath))
	if err != nil {
		t.Fatalf("sql.Open legacy: %v", err)
	}
	const legacySchema = `
CREATE TABLE sources (
	id         TEXT PRIMARY KEY,
	name       TEXT NOT NULL,
	kind       TEXT NOT NULL,
	mime       TEXT NOT NULL,
	size_bytes INTEGER NOT NULL,
	raw_bytes  BLOB,
	summary    TEXT NOT NULL,
	created_at TEXT NOT NULL
);
CREATE TABLE chunks (
	id          INTEGER PRIMARY KEY AUTOINCREMENT,
	source_id   TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
	chunk_index INTEGER NOT NULL,
	heading     TEXT NOT NULL,
	content     TEXT NOT NULL,
	embedding   BLOB NOT NULL,
	dim         INTEGER NOT NULL
);
CREATE VIRTUAL TABLE chunks_fts USING fts5(content, heading, content='chunks', content_rowid='id');
`
	if _, execErr := rawDB.Exec(legacySchema); execErr != nil {
		t.Fatalf("legacy schema: %v", execErr)
	}
	if _, insErr := rawDB.Exec(`INSERT INTO sources VALUES ('legacy-1', 'old.md', 'text', 'text/markdown', 4, X'61626364', 'old summary', '2026-01-01T00:00:00Z')`); insErr != nil {
		t.Fatalf("legacy insert: %v", insErr)
	}
	_ = rawDB.Close()

	st, err := Open(dbPath)
	if err != nil {
		t.Fatalf("Open migrated db: %v", err)
	}
	defer func() { _ = st.Close() }()

	items, err := st.ListSources(context.Background())
	if err != nil || len(items) != 1 || items[0].Collection != "default" || items[0].Origin != "upload" {
		t.Fatalf("migrated sources unexpected: %+v err=%v", items, err)
	}
}

func TestProvenanceCollectionsAndPathPrefix(t *testing.T) {
	t.Parallel()
	ctx := context.Background()
	st := openTestStore(t)

	rootDir := filepath.Join(t.TempDir(), "docs")
	siblingDir := rootDir + "2"

	_, err := st.UpsertSource(ctx, SourceInput{
		ID:          "src-runbook",
		Name:        "runbook.md",
		Kind:        "text",
		MIME:        "text/markdown",
		Origin:      "file",
		SourcePath:  filepath.Join(rootDir, "runbook.md"),
		ContentHash: "hash-aaa",
		Collection:  "ops",
		Chunks: []ChunkInput{
			{Index: 0, Heading: "Runbook", Content: "Restart Kestrel daemon on overheat.", Embedding: []float32{0.9, 0.1}},
		},
	})
	if err != nil {
		t.Fatalf("UpsertSource ops: %v", err)
	}

	_, err = st.UpsertSource(ctx, SourceInput{
		ID:          "src-sibling",
		Name:        "other.md",
		Kind:        "text",
		MIME:        "text/markdown",
		Origin:      "file",
		SourcePath:  filepath.Join(siblingDir, "other.md"),
		ContentHash: "hash-bbb",
		Collection:  "personal",
		Chunks: []ChunkInput{
			{Index: 0, Heading: "Other", Content: "Restart personal laptop backup daemon.", Embedding: []float32{0.85, 0.15}},
		},
	})
	if err != nil {
		t.Fatalf("UpsertSource personal: %v", err)
	}

	got, err := st.GetSourceByPath(ctx, filepath.Join(rootDir, "runbook.md"))
	if err != nil || got.ContentHash != "hash-aaa" || got.Collection != "ops" {
		t.Fatalf("GetSourceByPath unexpected: %+v err=%v", got, err)
	}
	if _, missErr := st.GetSourceByPath(ctx, filepath.Join(rootDir, "missing.md")); !errors.Is(missErr, ErrNotFound) {
		t.Fatalf("expected ErrNotFound, got %v", missErr)
	}

	// Prefix must match rootDir without bleeding into rootDir+"2".
	prefixed, err := st.ListSourcesByOriginPrefix(ctx, "file", rootDir)
	if err != nil || len(prefixed) != 1 || prefixed[0].ID != "src-runbook" {
		t.Fatalf("ListSourcesByOriginPrefix leaked sibling dir: %+v err=%v", prefixed, err)
	}

	cols, err := st.ListCollections(ctx)
	if err != nil || len(cols) != 2 || cols[0].Name != "ops" || cols[1].Name != "personal" {
		t.Fatalf("ListCollections unexpected: %+v err=%v", cols, err)
	}

	opsHits, err := st.HybridSearch(ctx, SearchOptions{
		Query:       "daemon",
		QueryVec:    []float32{0.9, 0.1},
		Collections: []string{"ops"},
		Alpha:       0.5,
		TopK:        5,
	})
	if err != nil || len(opsHits) != 1 || opsHits[0].Collection != "ops" {
		t.Fatalf("collection-filtered HybridSearch unexpected: %+v err=%v", opsHits, err)
	}
}
