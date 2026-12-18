// Package store persists ingested sources, text passages, FTS5 lexical indexes,
// and dense float32 embeddings in SQLite using modernc.org/sqlite.
package store

import (
	"context"
	"database/sql"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"net/url"
	"path/filepath"
	"sort"
	"strings"
	"time"
	"unicode"

	_ "modernc.org/sqlite" // Register pure-Go SQLite database/sql driver.
)

const rrfK = 60.0

// ErrNotFound reports a missing source or chunk record.
var ErrNotFound = errors.New("store: not found")

// Store wraps a SQLite database storing source pointers, chunks, embeddings, and FTS5 index rows.
type Store struct {
	db     *sql.DB
	dbPath string
}

// SourceInput describes a document, image, audio, or video source to store atomically.
type SourceInput struct {
	ID          string
	Name        string
	Kind        string // "text", "image", "audio", or "video"
	MIME        string
	SizeBytes   int64
	Summary     string
	Origin      string // "file"
	SourcePath  string
	ContentHash string
	Collection  string
	Chunks      []ChunkInput
}

// FrameInput carries a compact keyframe extracted for a video chunk.
type FrameInput struct {
	Index int
	MIME  string
	Data  []byte
}

// ChunkInput pairs a passage with its normalized embedding vector.
type ChunkInput struct {
	Index     int
	Heading   string
	Content   string
	Embedding []float32
	Frames    []FrameInput
}

// SourceSummary describes an indexed source returned for workspace listings.
type SourceSummary struct {
	ID          string `json:"id"`
	Name        string `json:"name"`
	Kind        string `json:"kind"`
	MIME        string `json:"mime"`
	SizeBytes   int64  `json:"size_bytes"`
	ChunkCount  int    `json:"chunk_count"`
	Summary     string `json:"summary"`
	Origin      string `json:"origin"`
	SourcePath  string `json:"source_path,omitempty"`
	ContentHash string `json:"content_hash,omitempty"`
	Collection  string `json:"collection"`
	CreatedAt   string `json:"created_at"`
	UpdatedAt   string `json:"updated_at,omitempty"`
}

// CollectionSummary summarizes indexed sources and chunks grouped by collection.
type CollectionSummary struct {
	Name    string `json:"name"`
	Sources int    `json:"sources"`
	Chunks  int    `json:"chunks"`
}

// SearchOptions configures hybrid BM25 + dense vector retrieval.
type SearchOptions struct {
	Query       string
	QueryVec    []float32
	SourceIDs   []string
	Collections []string
	Kind        string
	TopK        int
	Alpha       float64 // [0, 1]: 0 = lexical only, 1 = vector only, 0.5 = balanced RRF
	Dim         int     // Optional Matryoshka truncation prefix length (0 = full vector)
}

// Hit represents a ranked retrieval result across lexical and vector stages.
type Hit struct {
	ChunkID     int64   `json:"chunk_id"`
	SourceID    string  `json:"source_id"`
	SourceName  string  `json:"source_name"`
	Origin      string  `json:"origin,omitempty"`
	SourcePath  string  `json:"source_path,omitempty"`
	Collection  string  `json:"collection,omitempty"`
	Kind        string  `json:"kind"`
	MIME        string  `json:"mime"`
	ChunkIndex  int     `json:"chunk_index"`
	Heading     string  `json:"heading"`
	Content     string  `json:"content"`
	Score       float64 `json:"score"`
	LexicalRank int     `json:"lexical_rank,omitempty"`
	VectorRank  int     `json:"vector_rank,omitempty"`
	Cosine      float64 `json:"cosine,omitempty"`
}

// Stats holds aggregate counts across the local knowledge store.
type Stats struct {
	Sources int `json:"sources"`
	Chunks  int `json:"chunks"`
}

// Open opens or initializes the SQLite knowledge store at dbPath.
func Open(dbPath string) (*Store, error) {
	if strings.TrimSpace(dbPath) == "" {
		return nil, fmt.Errorf("store: empty database path")
	}
	dsn := buildDSN(dbPath)
	db, err := sql.Open("sqlite", dsn)
	if err != nil {
		return nil, fmt.Errorf("store: open %q: %w", dbPath, err)
	}
	// Single open connection avoids SQLITE_BUSY under concurrent Go goroutines
	// and ensures TempDir cleanup succeeds promptly on Windows.
	db.SetMaxOpenConns(1)

	if pingErr := db.Ping(); pingErr != nil {
		_ = db.Close()
		return nil, fmt.Errorf("store: ping %q: %w", dbPath, pingErr)
	}
	if migErr := migrate(db); migErr != nil {
		_ = db.Close()
		return nil, fmt.Errorf("store: migrate: %w", migErr)
	}
	return &Store{db: db, dbPath: dbPath}, nil
}

// Path returns the database path or DSN passed to Open.
func (s *Store) Path() string {
	if s == nil {
		return ""
	}
	return s.dbPath
}

func buildDSN(dbPath string) string {
	params := url.Values{}
	params.Add("_pragma", "journal_mode(WAL)")
	params.Add("_pragma", "busy_timeout(5000)")
	params.Add("_pragma", "foreign_keys(ON)")
	if strings.Contains(dbPath, "?") {
		return dbPath + "&" + params.Encode()
	}
	return dbPath + "?" + params.Encode()
}

func migrate(db *sql.DB) error {
	const schema = `
CREATE TABLE IF NOT EXISTS sources (
	id           TEXT PRIMARY KEY,
	name         TEXT NOT NULL,
	kind         TEXT NOT NULL,
	mime         TEXT NOT NULL,
	size_bytes   INTEGER NOT NULL,
	summary      TEXT NOT NULL,
	origin       TEXT NOT NULL DEFAULT 'file',
	source_path  TEXT NOT NULL DEFAULT '',
	content_hash TEXT NOT NULL DEFAULT '',
	collection   TEXT NOT NULL DEFAULT 'default',
	created_at   TEXT NOT NULL,
	updated_at   TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS chunks (
	id          INTEGER PRIMARY KEY AUTOINCREMENT,
	source_id   TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
	chunk_index INTEGER NOT NULL,
	heading     TEXT NOT NULL,
	content     TEXT NOT NULL,
	embedding   BLOB NOT NULL,
	dim         INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source_id, chunk_index);

CREATE TABLE IF NOT EXISTS chunk_frames (
	chunk_id    INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
	frame_index INTEGER NOT NULL,
	mime        TEXT NOT NULL,
	data        BLOB NOT NULL,
	PRIMARY KEY (chunk_id, frame_index)
);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
	content,
	heading,
	content='chunks',
	content_rowid='id'
);

CREATE TABLE IF NOT EXISTS sync_dirs (
	path       TEXT PRIMARY KEY,
	created_at TEXT NOT NULL
);

CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
	INSERT INTO chunks_fts(rowid, content, heading) VALUES (new.id, new.content, new.heading);
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
	INSERT INTO chunks_fts(chunks_fts, rowid, content, heading) VALUES('delete', old.id, old.content, old.heading);
END;

CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
	INSERT INTO chunks_fts(chunks_fts, rowid, content, heading) VALUES('delete', old.id, old.content, old.heading);
	INSERT INTO chunks_fts(rowid, content, heading) VALUES (new.id, new.content, new.heading);
END;
`
	if _, err := db.Exec(schema); err != nil {
		return err
	}
	if err := ensureSourceColumns(db); err != nil {
		return err
	}
	const indexes = `
CREATE INDEX IF NOT EXISTS idx_sources_collection ON sources(collection);
CREATE INDEX IF NOT EXISTS idx_sources_path ON sources(source_path);
`
	_, err := db.Exec(indexes)
	return err
}

func ensureSourceColumns(db *sql.DB) error {
	rows, err := db.Query(`PRAGMA table_info(sources)`)
	if err != nil {
		return err
	}
	existing := make(map[string]bool)
	for rows.Next() {
		var cid, notnull, pk int
		var name, colType string
		var dflt sql.NullString
		if scanErr := rows.Scan(&cid, &name, &colType, &notnull, &dflt, &pk); scanErr != nil {
			_ = rows.Close()
			return scanErr
		}
		existing[name] = true
	}
	if rowErr := rows.Err(); rowErr != nil {
		_ = rows.Close()
		return rowErr
	}
	_ = rows.Close()

	migrations := []struct {
		col string
		ddl string
	}{
		{"origin", `ALTER TABLE sources ADD COLUMN origin TEXT NOT NULL DEFAULT 'file'`},
		{"source_path", `ALTER TABLE sources ADD COLUMN source_path TEXT NOT NULL DEFAULT ''`},
		{"content_hash", `ALTER TABLE sources ADD COLUMN content_hash TEXT NOT NULL DEFAULT ''`},
		{"collection", `ALTER TABLE sources ADD COLUMN collection TEXT NOT NULL DEFAULT 'default'`},
		{"updated_at", `ALTER TABLE sources ADD COLUMN updated_at TEXT NOT NULL DEFAULT ''`},
	}
	for _, m := range migrations {
		if existing[m.col] {
			continue
		}
		if _, execErr := db.Exec(m.ddl); execErr != nil {
			return fmt.Errorf("add column sources.%s: %w", m.col, execErr)
		}
	}
	return nil
}

// Close releases the underlying SQLite connection.
func (s *Store) Close() error {
	if s == nil || s.db == nil {
		return nil
	}
	return s.db.Close()
}

// UpsertSource inserts or replaces a source and all of its embedded chunks atomically.
func (s *Store) UpsertSource(ctx context.Context, in SourceInput) (SourceSummary, error) {
	if strings.TrimSpace(in.ID) == "" {
		return SourceSummary{}, fmt.Errorf("store: UpsertSource: empty source ID")
	}
	if strings.TrimSpace(in.Name) == "" {
		return SourceSummary{}, fmt.Errorf("store: UpsertSource: empty source name")
	}
	if in.Kind == "" {
		return SourceSummary{}, fmt.Errorf("store: UpsertSource: empty source kind")
	}

	now := time.Now().UTC().Format(time.RFC3339)
	sizeBytes := max(in.SizeBytes, 0)
	origin := strings.TrimSpace(in.Origin)
	if origin == "" {
		origin = "file"
	}
	sourcePath := ""
	if strings.TrimSpace(in.SourcePath) != "" {
		sourcePath = filepath.Clean(in.SourcePath)
	}
	collection := strings.TrimSpace(in.Collection)
	switch {
	case collection != "":
		collection = filepath.Clean(collection)
	case sourcePath != "":
		collection = filepath.Dir(sourcePath)
	default:
		collection = "default"
	}

	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return SourceSummary{}, fmt.Errorf("store: UpsertSource begin: %w", err)
	}
	defer func() { _ = tx.Rollback() }()

	createdAt := now
	var priorCreated string
	if scanErr := tx.QueryRowContext(ctx, `SELECT created_at FROM sources WHERE id = ?`, in.ID).Scan(&priorCreated); scanErr == nil && priorCreated != "" {
		createdAt = priorCreated
	}

	if _, delErr := tx.ExecContext(ctx, `DELETE FROM sources WHERE id = ?`, in.ID); delErr != nil {
		return SourceSummary{}, fmt.Errorf("store: UpsertSource delete prior: %w", delErr)
	}

	if _, insErr := tx.ExecContext(ctx, `
		INSERT INTO sources(
			id, name, kind, mime, size_bytes, summary,
			origin, source_path, content_hash, collection, created_at, updated_at
		) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
		in.ID, in.Name, in.Kind, in.MIME, sizeBytes, in.Summary,
		origin, sourcePath, in.ContentHash, collection, createdAt, now,
	); insErr != nil {
		return SourceSummary{}, fmt.Errorf("store: UpsertSource insert source: %w", insErr)
	}

	stmt, stmtErr := tx.PrepareContext(ctx, `
		INSERT INTO chunks(source_id, chunk_index, heading, content, embedding, dim)
		VALUES (?, ?, ?, ?, ?, ?)`)
	if stmtErr != nil {
		return SourceSummary{}, fmt.Errorf("store: UpsertSource prepare chunk: %w", stmtErr)
	}
	defer func() { _ = stmt.Close() }()

	frameStmt, frameStmtErr := tx.PrepareContext(ctx, `
		INSERT INTO chunk_frames(chunk_id, frame_index, mime, data)
		VALUES (?, ?, ?, ?)`)
	if frameStmtErr != nil {
		return SourceSummary{}, fmt.Errorf("store: UpsertSource prepare frame: %w", frameStmtErr)
	}
	defer func() { _ = frameStmt.Close() }()

	for _, ch := range in.Chunks {
		blob := EncodeFloat32s(ch.Embedding)
		res, chErr := stmt.ExecContext(ctx,
			in.ID, ch.Index, ch.Heading, ch.Content, blob, len(ch.Embedding),
		)
		if chErr != nil {
			return SourceSummary{}, fmt.Errorf("store: UpsertSource insert chunk %d: %w", ch.Index, chErr)
		}
		if len(ch.Frames) == 0 {
			continue
		}
		chunkID, idErr := res.LastInsertId()
		if idErr != nil {
			return SourceSummary{}, fmt.Errorf("store: UpsertSource chunk %d id: %w", ch.Index, idErr)
		}
		for _, f := range ch.Frames {
			mime := f.MIME
			if mime == "" {
				mime = "image/jpeg"
			}
			if _, fErr := frameStmt.ExecContext(ctx, chunkID, f.Index, mime, f.Data); fErr != nil {
				return SourceSummary{}, fmt.Errorf("store: UpsertSource insert chunk %d frame %d: %w", ch.Index, f.Index, fErr)
			}
		}
	}

	if commitErr := tx.Commit(); commitErr != nil {
		return SourceSummary{}, fmt.Errorf("store: UpsertSource commit: %w", commitErr)
	}

	return SourceSummary{
		ID:          in.ID,
		Name:        in.Name,
		Kind:        in.Kind,
		MIME:        in.MIME,
		SizeBytes:   sizeBytes,
		ChunkCount:  len(in.Chunks),
		Summary:     in.Summary,
		Origin:      origin,
		SourcePath:  sourcePath,
		ContentHash: in.ContentHash,
		Collection:  collection,
		CreatedAt:   createdAt,
		UpdatedAt:   now,
	}, nil
}

// DeleteSource deletes a source and cascades its chunks and FTS5 entries.
func (s *Store) DeleteSource(ctx context.Context, id string) error {
	res, err := s.db.ExecContext(ctx, `DELETE FROM sources WHERE id = ?`, id)
	if err != nil {
		return fmt.Errorf("store: DeleteSource %q: %w", id, err)
	}
	affected, err := res.RowsAffected()
	if err != nil {
		return fmt.Errorf("store: DeleteSource rows: %w", err)
	}
	if affected == 0 {
		return ErrNotFound
	}
	return nil
}

// ListSources returns every indexed source ordered newest first, then by name.
func (s *Store) ListSources(ctx context.Context) ([]SourceSummary, error) {
	return s.querySources(ctx, "", nil, `ORDER BY s.created_at DESC, s.name ASC`)
}

// GetSourceByPath returns the indexed source matching sourcePath or ErrNotFound.
func (s *Store) GetSourceByPath(ctx context.Context, sourcePath string) (SourceSummary, error) {
	clean := filepath.Clean(sourcePath)
	items, err := s.querySources(ctx, `WHERE s.source_path = ?`, []any{clean}, `LIMIT 1`)
	if err != nil {
		return SourceSummary{}, err
	}
	if len(items) == 0 {
		return SourceSummary{}, ErrNotFound
	}
	return items[0], nil
}

// ListSourcesByOriginPrefix returns indexed sources matching origin whose SourcePath
// equals or lives inside pathPrefix.
func (s *Store) ListSourcesByOriginPrefix(ctx context.Context, origin, pathPrefix string) ([]SourceSummary, error) {
	items, err := s.querySources(ctx, `WHERE s.origin = ? AND s.source_path != ''`, []any{origin}, `ORDER BY s.source_path ASC`)
	if err != nil {
		return nil, err
	}
	cleanPrefix := filepath.Clean(pathPrefix)
	if cleanPrefix == "" || cleanPrefix == "." {
		return items, nil
	}
	sep := string(filepath.Separator)
	dirPrefix := cleanPrefix
	if !strings.HasSuffix(dirPrefix, sep) {
		dirPrefix += sep
	}

	var matched []SourceSummary
	for _, item := range items {
		p := filepath.Clean(item.SourcePath)
		if p == cleanPrefix || strings.HasPrefix(p, dirPrefix) {
			matched = append(matched, item)
		}
	}
	return matched, nil
}

// ListCollections returns source and chunk counts grouped by collection name.
func (s *Store) ListCollections(ctx context.Context) ([]CollectionSummary, error) {
	rows, err := s.db.QueryContext(ctx, `
		SELECT s.collection, COUNT(DISTINCT s.id) AS src_cnt, COUNT(c.id) AS chunk_cnt
		FROM sources s
		LEFT JOIN chunks c ON c.source_id = s.id
		GROUP BY s.collection
		ORDER BY s.collection ASC
	`)
	if err != nil {
		return nil, fmt.Errorf("store: ListCollections: %w", err)
	}
	defer func() { _ = rows.Close() }()

	var out []CollectionSummary
	for rows.Next() {
		var item CollectionSummary
		if scanErr := rows.Scan(&item.Name, &item.Sources, &item.Chunks); scanErr != nil {
			return nil, fmt.Errorf("store: ListCollections scan: %w", scanErr)
		}
		out = append(out, item)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("store: ListCollections rows: %w", err)
	}
	return out, nil
}

func (s *Store) querySources(ctx context.Context, whereSQL string, args []any, orderSQL string) ([]SourceSummary, error) {
	query := `
		SELECT s.id, s.name, s.kind, s.mime, s.size_bytes,
		       COUNT(c.id) AS chunk_count, s.summary,
		       s.origin, s.source_path, s.content_hash, s.collection, s.created_at, s.updated_at
		FROM sources s
		LEFT JOIN chunks c ON c.source_id = s.id
		` + whereSQL + `
		GROUP BY s.id
		` + orderSQL
	rows, err := s.db.QueryContext(ctx, query, args...)
	if err != nil {
		return nil, fmt.Errorf("store: querySources: %w", err)
	}
	defer func() { _ = rows.Close() }()

	var out []SourceSummary
	for rows.Next() {
		var item SourceSummary
		if scanErr := rows.Scan(
			&item.ID, &item.Name, &item.Kind, &item.MIME,
			&item.SizeBytes, &item.ChunkCount, &item.Summary,
			&item.Origin, &item.SourcePath, &item.ContentHash, &item.Collection,
			&item.CreatedAt, &item.UpdatedAt,
		); scanErr != nil {
			return nil, fmt.Errorf("store: querySources scan: %w", scanErr)
		}
		out = append(out, item)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("store: querySources rows: %w", err)
	}
	return out, nil
}

// GetSource returns the indexed metadata and on-disk SourcePath for id, or ErrNotFound.
func (s *Store) GetSource(ctx context.Context, id string) (SourceSummary, error) {
	items, err := s.querySources(ctx, `WHERE s.id = ?`, []any{id}, `LIMIT 1`)
	if err != nil {
		return SourceSummary{}, err
	}
	if len(items) == 0 {
		return SourceSummary{}, ErrNotFound
	}
	return items[0], nil
}

// GetChunkFrames returns all stored keyframes for chunkID ordered by frame_index.
func (s *Store) GetChunkFrames(ctx context.Context, chunkID int64) ([]FrameInput, error) {
	rows, err := s.db.QueryContext(ctx, `
		SELECT frame_index, mime, data
		FROM chunk_frames
		WHERE chunk_id = ?
		ORDER BY frame_index ASC`, chunkID)
	if err != nil {
		return nil, fmt.Errorf("store: GetChunkFrames %d: %w", chunkID, err)
	}
	defer func() { _ = rows.Close() }()

	var frames []FrameInput
	for rows.Next() {
		var f FrameInput
		if scanErr := rows.Scan(&f.Index, &f.MIME, &f.Data); scanErr != nil {
			return nil, fmt.Errorf("store: GetChunkFrames scan: %w", scanErr)
		}
		frames = append(frames, f)
	}
	if rowErr := rows.Err(); rowErr != nil {
		return nil, fmt.Errorf("store: GetChunkFrames rows: %w", rowErr)
	}
	return frames, nil
}

// GetChunkFirstFrame returns the first keyframe stored for chunkID or ErrNotFound.
func (s *Store) GetChunkFirstFrame(ctx context.Context, chunkID int64) (mime string, data []byte, err error) {
	err = s.db.QueryRowContext(ctx, `
		SELECT mime, data
		FROM chunk_frames
		WHERE chunk_id = ?
		ORDER BY frame_index ASC
		LIMIT 1`, chunkID,
	).Scan(&mime, &data)
	if errors.Is(err, sql.ErrNoRows) {
		return "", nil, ErrNotFound
	}
	if err != nil {
		return "", nil, fmt.Errorf("store: GetChunkFirstFrame %d: %w", chunkID, err)
	}
	return mime, data, nil
}

// GetSourceChunks returns the metadata and all stored chunks for a source ID.
func (s *Store) GetSourceChunks(ctx context.Context, sourceID string) (SourceSummary, []Hit, error) {
	var src SourceSummary
	err := s.db.QueryRowContext(ctx, `
		SELECT id, name, kind, mime, size_bytes, summary,
		       origin, source_path, content_hash, collection, created_at, updated_at
		FROM sources WHERE id = ?`, sourceID,
	).Scan(
		&src.ID, &src.Name, &src.Kind, &src.MIME, &src.SizeBytes, &src.Summary,
		&src.Origin, &src.SourcePath, &src.ContentHash, &src.Collection, &src.CreatedAt, &src.UpdatedAt,
	)
	if errors.Is(err, sql.ErrNoRows) {
		return SourceSummary{}, nil, ErrNotFound
	}
	if err != nil {
		return SourceSummary{}, nil, fmt.Errorf("store: GetSourceChunks source %q: %w", sourceID, err)
	}

	rows, err := s.db.QueryContext(ctx, `
		SELECT id, chunk_index, heading, content
		FROM chunks
		WHERE source_id = ?
		ORDER BY chunk_index ASC`, sourceID)
	if err != nil {
		return SourceSummary{}, nil, fmt.Errorf("store: GetSourceChunks chunks %q: %w", sourceID, err)
	}
	defer func() { _ = rows.Close() }()

	var hits []Hit
	for rows.Next() {
		h := Hit{
			SourceID:   src.ID,
			SourceName: src.Name,
			Origin:     src.Origin,
			SourcePath: src.SourcePath,
			Collection: src.Collection,
			Kind:       src.Kind,
			MIME:       src.MIME,
		}
		if scanErr := rows.Scan(&h.ChunkID, &h.ChunkIndex, &h.Heading, &h.Content); scanErr != nil {
			return SourceSummary{}, nil, fmt.Errorf("store: GetSourceChunks scan: %w", scanErr)
		}
		hits = append(hits, h)
	}
	if err := rows.Err(); err != nil {
		return SourceSummary{}, nil, fmt.Errorf("store: GetSourceChunks rows: %w", err)
	}
	src.ChunkCount = len(hits)
	return src, hits, nil
}

// Stats returns total source and chunk counts.
func (s *Store) Stats(ctx context.Context) (Stats, error) {
	var st Stats
	if err := s.db.QueryRowContext(ctx, `SELECT COUNT(*) FROM sources`).Scan(&st.Sources); err != nil {
		return Stats{}, fmt.Errorf("store: Stats sources: %w", err)
	}
	if err := s.db.QueryRowContext(ctx, `SELECT COUNT(*) FROM chunks`).Scan(&st.Chunks); err != nil {
		return Stats{}, fmt.Errorf("store: Stats chunks: %w", err)
	}
	return st, nil
}

// HybridSearch executes lexical BM25 and dense cosine similarity search and
// merges candidate rankings via weighted Reciprocal Rank Fusion (RRF).
func (s *Store) HybridSearch(ctx context.Context, opts SearchOptions) ([]Hit, error) {
	topK := opts.TopK
	if topK <= 0 {
		topK = 5
	}
	alpha := opts.Alpha
	if alpha < 0 {
		alpha = 0
	}
	if alpha > 1 {
		alpha = 1
	}
	weightVec := alpha
	weightLex := 1.0 - alpha
	candLimit := max(topK*4, 24)

	candidates := make(map[int64]*Hit)

	if weightLex > 0 {
		ftsQuery := BuildFTSQuery(opts.Query)
		if ftsQuery != "" {
			if err := s.runLexicalSearch(ctx, ftsQuery, opts.SourceIDs, opts.Collections, opts.Kind, candLimit, candidates); err != nil {
				return nil, err
			}
		}
	}

	if weightVec > 0 && len(opts.QueryVec) > 0 {
		if err := s.runVectorSearch(ctx, opts.QueryVec, opts.SourceIDs, opts.Collections, opts.Kind, opts.Dim, candLimit, candidates); err != nil {
			return nil, err
		}
	}

	if len(candidates) == 0 {
		return nil, nil
	}

	ranked := make([]Hit, 0, len(candidates))
	for _, h := range candidates {
		var score float64
		if h.LexicalRank > 0 {
			score += weightLex * (1.0 / (rrfK + float64(h.LexicalRank)))
		}
		if h.VectorRank > 0 {
			score += weightVec * (1.0 / (rrfK + float64(h.VectorRank)))
		}
		h.Score = score
		ranked = append(ranked, *h)
	}

	sort.Slice(ranked, func(i, j int) bool {
		if ranked[i].Score != ranked[j].Score {
			return ranked[i].Score > ranked[j].Score
		}
		if ranked[i].Cosine != ranked[j].Cosine {
			return ranked[i].Cosine > ranked[j].Cosine
		}
		return ranked[i].ChunkID < ranked[j].ChunkID
	})

	if len(ranked) > topK {
		ranked = ranked[:topK]
	}
	return ranked, nil
}

func (s *Store) runLexicalSearch(
	ctx context.Context,
	ftsQuery string,
	sourceIDs []string,
	collections []string,
	kind string,
	limit int,
	candidates map[int64]*Hit,
) error {
	whereExtra, args := buildFilterClause(sourceIDs, collections, kind)
	queryArgs := make([]any, 0, len(args)+2)
	queryArgs = append(queryArgs, ftsQuery)
	queryArgs = append(queryArgs, args...)
	queryArgs = append(queryArgs, limit)

	sqlQuery := `
		SELECT c.id, c.source_id, s.name, s.origin, s.source_path, s.collection,
		       s.kind, s.mime, c.chunk_index, c.heading, c.content
		FROM chunks_fts f
		JOIN chunks c ON c.id = f.rowid
		JOIN sources s ON s.id = c.source_id
		WHERE chunks_fts MATCH ?` + whereExtra + `
		ORDER BY bm25(chunks_fts) ASC
		LIMIT ?`

	rows, err := s.db.QueryContext(ctx, sqlQuery, queryArgs...)
	if err != nil {
		return fmt.Errorf("store: lexical search: %w", err)
	}
	defer func() { _ = rows.Close() }()

	rank := 0
	for rows.Next() {
		rank++
		var h Hit
		if scanErr := rows.Scan(
			&h.ChunkID, &h.SourceID, &h.SourceName, &h.Origin, &h.SourcePath, &h.Collection,
			&h.Kind, &h.MIME, &h.ChunkIndex, &h.Heading, &h.Content,
		); scanErr != nil {
			return fmt.Errorf("store: lexical scan: %w", scanErr)
		}
		h.LexicalRank = rank
		candidates[h.ChunkID] = &h
	}
	if err := rows.Err(); err != nil {
		return fmt.Errorf("store: lexical rows: %w", err)
	}
	return nil
}

func (s *Store) runVectorSearch(
	ctx context.Context,
	queryVec []float32,
	sourceIDs []string,
	collections []string,
	kind string,
	dim int,
	limit int,
	candidates map[int64]*Hit,
) error {
	whereExtra, args := buildFilterClause(sourceIDs, collections, kind)
	sqlQuery := `
		SELECT c.id, c.source_id, s.name, s.origin, s.source_path, s.collection,
		       s.kind, s.mime, c.chunk_index, c.heading, c.content, c.embedding
		FROM chunks c
		JOIN sources s ON s.id = c.source_id
		WHERE 1=1` + whereExtra

	rows, err := s.db.QueryContext(ctx, sqlQuery, args...)
	if err != nil {
		return fmt.Errorf("store: vector search: %w", err)
	}
	defer func() { _ = rows.Close() }()

	type scored struct {
		hit Hit
		sim float64
	}
	var all []scored
	for rows.Next() {
		var h Hit
		var blob []byte
		if scanErr := rows.Scan(
			&h.ChunkID, &h.SourceID, &h.SourceName, &h.Origin, &h.SourcePath, &h.Collection,
			&h.Kind, &h.MIME, &h.ChunkIndex, &h.Heading, &h.Content, &blob,
		); scanErr != nil {
			return fmt.Errorf("store: vector scan: %w", scanErr)
		}
		vec := DecodeFloat32s(blob)
		if len(vec) == 0 {
			continue
		}
		sim := CosineSimilarity(queryVec, vec, dim)
		all = append(all, scored{hit: h, sim: sim})
	}
	if err := rows.Err(); err != nil {
		return fmt.Errorf("store: vector rows: %w", err)
	}

	sort.Slice(all, func(i, j int) bool {
		if all[i].sim != all[j].sim {
			return all[i].sim > all[j].sim
		}
		return all[i].hit.ChunkID < all[j].hit.ChunkID
	})

	if len(all) > limit {
		all = all[:limit]
	}

	for i, item := range all {
		rank := i + 1
		if existing, ok := candidates[item.hit.ChunkID]; ok {
			existing.VectorRank = rank
			existing.Cosine = item.sim
			continue
		}
		h := item.hit
		h.VectorRank = rank
		h.Cosine = item.sim
		candidates[h.ChunkID] = &h
	}
	return nil
}

func buildFilterClause(sourceIDs, collections []string, kind string) (string, []any) {
	var b strings.Builder
	var args []any
	appendIn := func(col string, vals []string) {
		if len(vals) == 0 {
			return
		}
		b.WriteString(" AND ")
		b.WriteString(col)
		b.WriteString(" IN (")
		for i, v := range vals {
			if i > 0 {
				b.WriteString(", ")
			}
			b.WriteByte('?')
			args = append(args, v)
		}
		b.WriteByte(')')
	}
	appendIn("c.source_id", sourceIDs)
	appendIn("s.collection", collections)
	if kind != "" {
		b.WriteString(" AND s.kind = ?")
		args = append(args, kind)
	}
	return b.String(), args
}

// BuildFTSQuery sanitizes free-form user queries into safe FTS5 prefix terms
// joined with OR, stripping operators and punctuation that would trigger syntax errors.
func BuildFTSQuery(raw string) string {
	var tokens []string
	var cur strings.Builder
	seen := make(map[string]struct{})

	flush := func() {
		if cur.Len() == 0 {
			return
		}
		tok := strings.ToLower(cur.String())
		cur.Reset()
		if len(tok) < 2 {
			return
		}
		switch tok {
		case "and", "or", "not", "near":
			return
		}
		if _, dup := seen[tok]; dup {
			return
		}
		seen[tok] = struct{}{}
		tokens = append(tokens, `"`+tok+`"*`)
	}

	for _, r := range raw {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			cur.WriteRune(r)
		} else {
			flush()
		}
	}
	flush()

	return strings.Join(tokens, " OR ")
}

// EncodeFloat32s packs a float32 slice into little-endian IEEE-754 bytes.
func EncodeFloat32s(v []float32) []byte {
	if len(v) == 0 {
		return nil
	}
	buf := make([]byte, len(v)*4)
	for i, f := range v {
		binary.LittleEndian.PutUint32(buf[i*4:(i+1)*4], math.Float32bits(f))
	}
	return buf
}

// DecodeFloat32s unpacks little-endian IEEE-754 bytes into a float32 slice.
func DecodeFloat32s(b []byte) []float32 {
	if len(b) < 4 || len(b)%4 != 0 {
		return nil
	}
	out := make([]float32, len(b)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4 : (i+1)*4]))
	}
	return out
}

// SyncDirRecord describes a UI-added local directory persisted in SQLite.
type SyncDirRecord struct {
	Path      string `json:"path"`
	CreatedAt string `json:"created_at"`
}

// UpsertSyncDir inserts or updates a local directory to index in SQLite.
func (s *Store) UpsertSyncDir(ctx context.Context, path string) (SyncDirRecord, error) {
	trimmed := strings.TrimSpace(path)
	if trimmed == "" {
		return SyncDirRecord{}, fmt.Errorf("store: UpsertSyncDir: empty path")
	}
	cleanPath := filepath.Clean(trimmed)
	now := time.Now().UTC().Format(time.RFC3339)

	if _, err := s.db.ExecContext(ctx, `
		INSERT INTO sync_dirs(path, created_at)
		VALUES (?, ?)
		ON CONFLICT(path) DO NOTHING`,
		cleanPath, now,
	); err != nil {
		return SyncDirRecord{}, fmt.Errorf("store: UpsertSyncDir: %w", err)
	}

	var rec SyncDirRecord
	if err := s.db.QueryRowContext(ctx, `
		SELECT path, created_at FROM sync_dirs WHERE path = ?`, cleanPath,
	).Scan(&rec.Path, &rec.CreatedAt); err != nil {
		return SyncDirRecord{}, fmt.Errorf("store: UpsertSyncDir readback: %w", err)
	}
	return rec, nil
}

// ListSyncDirs returns all UI-added directories ordered by creation time and path.
func (s *Store) ListSyncDirs(ctx context.Context) ([]SyncDirRecord, error) {
	rows, err := s.db.QueryContext(ctx, `
		SELECT path, created_at
		FROM sync_dirs
		ORDER BY created_at ASC, path ASC`)
	if err != nil {
		return nil, fmt.Errorf("store: ListSyncDirs: %w", err)
	}
	defer func() { _ = rows.Close() }()

	var out []SyncDirRecord
	for rows.Next() {
		var rec SyncDirRecord
		if scanErr := rows.Scan(&rec.Path, &rec.CreatedAt); scanErr != nil {
			return nil, fmt.Errorf("store: ListSyncDirs scan: %w", scanErr)
		}
		out = append(out, rec)
	}
	if rowErr := rows.Err(); rowErr != nil {
		return nil, fmt.Errorf("store: ListSyncDirs rows: %w", rowErr)
	}
	return out, nil
}

// DeleteSyncDir removes a persisted UI directory by path or returns ErrNotFound.
func (s *Store) DeleteSyncDir(ctx context.Context, path string) error {
	trimmed := strings.TrimSpace(path)
	if trimmed == "" {
		return ErrNotFound
	}
	res, err := s.db.ExecContext(ctx, `DELETE FROM sync_dirs WHERE path = ?`, filepath.Clean(trimmed))
	if err != nil {
		return fmt.Errorf("store: DeleteSyncDir: %w", err)
	}
	n, _ := res.RowsAffected()
	if n == 0 {
		return ErrNotFound
	}
	return nil
}

// CosineSimilarity computes normalized cosine similarity over the leading dim
// dimensions (or min(len(a), len(b)) when dim <= 0). Enables Matryoshka prefix slicing
// at query time without re-indexing stored embeddings.
func CosineSimilarity(a, b []float32, dim int) float64 {
	n := min(len(a), len(b))
	if dim > 0 && dim < n {
		n = dim
	}
	if n == 0 {
		return 0
	}
	var dot, normA, normB float64
	for i := range n {
		va := float64(a[i])
		vb := float64(b[i])
		dot += va * vb
		normA += va * va
		normB += vb * vb
	}
	denom := math.Sqrt(normA) * math.Sqrt(normB)
	if denom == 0 {
		return 0
	}
	return dot / denom
}
