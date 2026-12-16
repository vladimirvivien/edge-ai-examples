package kb

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/vladimirvivien/edge-ai-examples/llm/know-now/internal/engine"
	"github.com/vladimirvivien/edge-ai-examples/llm/know-now/internal/store"
)

func TestVideoClassifyAndFormattingHelpers(t *testing.T) {
	t.Parallel()

	for _, ext := range []string{".mp4", ".mov", ".mkv", ".webm", ".MP4"} {
		kind, mime, ok := ClassifyFile("clip" + ext)
		if !ok || kind != "video" || !strings.HasPrefix(mime, "video/") {
			t.Fatalf("ClassifyFile(clip%s) = (%q, %q, %v), want video", ext, kind, mime, ok)
		}
	}

	if got := formatTimeRange(0, 30); got != "00:00-00:30" {
		t.Fatalf("formatTimeRange(0, 30) = %q, want 00:00-00:30", got)
	}
	if got := formatTimeRange(90, 120); got != "01:30-02:00" {
		t.Fatalf("formatTimeRange(90, 120) = %q, want 01:30-02:00", got)
	}

	tmp := t.TempDir()
	for i := range 6 {
		name := filepath.Join(tmp, "frame_000"+string(rune('0'+i))+".jpg")
		payload := []byte{0xff, 0xd8, 0xff, 0xe0, byte(i)}
		if err := os.WriteFile(name, payload, 0o600); err != nil {
			t.Fatalf("WriteFile %s: %v", name, err)
		}
	}
	// Also write a 100-byte WAV for segment 0 and ensure attachSegmentAudio attaches it.
	wav := append([]byte("RIFF0000WAVEfmt "), make([]byte, 64)...)
	if err := os.WriteFile(filepath.Join(tmp, "audio_0000.wav"), wav, 0o600); err != nil {
		t.Fatalf("WriteFile wav: %v", err)
	}

	segs, err := groupVideoFrames(tmp)
	if err != nil {
		t.Fatalf("groupVideoFrames: %v", err)
	}
	if len(segs) != 2 {
		t.Fatalf("expected 2 segments, got %d", len(segs))
	}
	if segs[0].Heading != "00:00-00:30" || len(segs[0].Frames) != 4 {
		t.Fatalf("unexpected seg[0]: %+v", segs[0])
	}
	if segs[1].Heading != "00:30-01:00" || len(segs[1].Frames) != 2 {
		t.Fatalf("unexpected seg[1]: %+v", segs[1])
	}

	if err := attachSegmentAudio(tmp, segs); err != nil {
		t.Fatalf("attachSegmentAudio: %v", err)
	}
	if len(segs[0].AudioWAV) == 0 || len(segs[1].AudioWAV) != 0 {
		t.Fatalf("unexpected audio attachment: seg0=%d seg1=%d", len(segs[0].AudioWAV), len(segs[1].AudioWAV))
	}
}

func TestVideoSkippedWithoutFFmpegAndVisualOnly(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	root := t.TempDir()
	writeFileTree(t, root, map[string]string{
		"notes.md": "# Rack Notes\n\nPrimary airflow check.",
		"clip.mp4": "FAKE-MP4-BYTES",
	})

	// Missing ffmpeg skips video cleanly during SyncDir and rejects upload with ErrFFmpegMissing.
	svcNoFF, _ := newTestKBWithCounter(t, false)
	svcNoFF.ffmpegAvailable = func() bool { return false }

	rep, err := svcNoFF.SyncDir(ctx, SyncSourceSpec{Path: root, Collection: "ops"})
	if err != nil {
		t.Fatalf("SyncDir without ffmpeg: %v", err)
	}
	if rep.Indexed != 1 || rep.SkippedVideo != 1 {
		t.Fatalf("expected 1 indexed and 1 skipped_video, got %+v", rep)
	}
	if _, upErr := svcNoFF.IngestUploaded(ctx, "clip.mp4", []byte("FAKE"), IngestMeta{}); !errors.Is(upErr, ErrFFmpegMissing) {
		t.Fatalf("expected ErrFFmpegMissing on upload, got %v", upErr)
	}
	if !ContainsVideoFiles([]SyncSourceSpec{{Path: root}}) {
		t.Fatalf("expected ContainsVideoFiles to find clip.mp4")
	}

	// Visual-only video indexing works when generator is nil (-no-llm).
	svcVis, embVis := newTestKBWithCounter(t, false)
	svcVis.videoExtractor = syntheticVideoExtractor(false)
	src, err := svcVis.IngestFile(ctx, filepath.Join(root, "clip.mp4"), IngestMeta{Collection: "ops"})
	if err != nil {
		t.Fatalf("IngestFile visual-only video: %v", err)
	}
	if src.Kind != "video" || src.ChunkCount != 2 || src.SizeBytes != int64(len("FAKE-MP4-BYTES")) {
		t.Fatalf("unexpected visual-only SourceSummary: %+v", src)
	}
	if embVis.multiImageCalls != 2 {
		t.Fatalf("expected 2 EmbedImages calls, got %d", embVis.multiImageCalls)
	}
}

func TestVideoIngestionSearchDeltaAndAskClamping(t *testing.T) {
	t.Parallel()
	ctx := context.Background()

	root := t.TempDir()
	videoPayload := strings.Repeat("V", 4096)
	writeFileTree(t, root, map[string]string{
		"rooftop.mp4": videoPayload,
	})

	st, err := store.Open(filepath.Join(t.TempDir(), "video-ask.db"))
	if err != nil {
		t.Fatalf("store.Open: %v", err)
	}
	t.Cleanup(func() { _ = st.Close() })

	emb := &countingEmbedder{}
	gen := &fakeGenerator{}
	extractCount := 0
	svc := NewService(st, emb, gen)
	svc.videoExtractor = func(ctx context.Context, videoPath string, extractAudio bool) ([]videoSegment, error) {
		extractCount++
		return syntheticVideoExtractor(true)(ctx, videoPath, extractAudio)
	}

	rep, err := svc.SyncDir(ctx, SyncSourceSpec{Path: root, Collection: "field"})
	if err != nil {
		t.Fatalf("SyncDir video: %v", err)
	}
	if rep.Indexed != 1 || extractCount != 1 {
		t.Fatalf("expected 1 indexed video and 1 extraction, got rep=%+v extractCount=%d", rep, extractCount)
	}

	// Repeat sync skips extraction via streaming SHA-256 delta check.
	rep2, err := svc.SyncDir(ctx, SyncSourceSpec{Path: root, Collection: "field"})
	if err != nil {
		t.Fatalf("SyncDir repeat: %v", err)
	}
	if rep2.Unchanged != 1 || extractCount != 1 {
		t.Fatalf("expected delta skip on unchanged video, got rep=%+v extractCount=%d", rep2, extractCount)
	}

	// Search by transcribed spoken word matches rooftop.mp4 with timestamp heading.
	hits, err := svc.Search(ctx, SearchRequest{Query: "rooftop unit seven", Collections: []string{"field"}, TopK: 4})
	if err != nil || len(hits) == 0 || hits[0].Kind != "video" {
		t.Fatalf("unexpected video Search hits=%+v err=%v", hits, err)
	}

	// Verify SourcePath points directly to the on-disk file and compact keyframe is stored in chunk_frames.
	srcMeta, err := svc.GetSource(ctx, hits[0].SourceID)
	if err != nil || srcMeta.SourcePath != filepath.Join(root, "rooftop.mp4") || srcMeta.SizeBytes != int64(len(videoPayload)) {
		t.Fatalf("unexpected video SourceSummary: %+v err=%v", srcMeta, err)
	}
	frameMIME, frameData, err := svc.GetChunkFirstFrame(ctx, hits[0].ChunkID)
	if err != nil || frameMIME != "image/jpeg" || len(frameData) == 0 {
		t.Fatalf("expected compact JPEG keyframe stored in chunk_frames, got mime=%q len=%d err=%v", frameMIME, len(frameData), err)
	}

	// AskStream attaches segment keyframes and compacts VisualTokenBudget from 280 to 70.
	res, err := svc.AskStream(ctx, AskRequest{
		Question:          "What did the rooftop inspection show?",
		Collections:       []string{"field"},
		VisualTokenBudget: 280,
	}, nil)
	if err != nil {
		t.Fatalf("AskStream: %v", err)
	}
	if res.Text == "" || len(gen.requests) != 1 {
		t.Fatalf("unexpected AskStream result: %+v reqs=%d", res, len(gen.requests))
	}
	lastReq := gen.requests[0]
	if lastReq.VisualTokenBudget != videoVisualTokenBudget {
		t.Fatalf("expected compacted VisualTokenBudget=%d for video frames, got %d", videoVisualTokenBudget, lastReq.VisualTokenBudget)
	}
	if len(lastReq.Images) == 0 {
		t.Fatalf("expected video keyframes attached to GenerateRequest.Images")
	}

	// Uploaded video persists under <db>.files/ and is cleaned up when deleted.
	upVid, err := svc.IngestUploaded(ctx, "upload-demo.mp4", []byte(videoPayload), IngestMeta{Collection: "uploads"})
	if err != nil || upVid.SourcePath == "" {
		t.Fatalf("IngestUploaded video: %+v err=%v", upVid, err)
	}
	if _, statErr := os.Stat(upVid.SourcePath); statErr != nil {
		t.Fatalf("expected uploaded video stored in filesDir: %v", statErr)
	}
	if delErr := svc.DeleteSource(ctx, upVid.ID); delErr != nil {
		t.Fatalf("DeleteSource uploaded video: %v", delErr)
	}
	if _, statErr := os.Stat(upVid.SourcePath); !errors.Is(statErr, os.ErrNotExist) {
		t.Fatalf("expected uploaded video removed on DeleteSource, got %v", statErr)
	}
}

func syntheticVideoExtractor(withAudio bool) videoExtractorFunc {
	return func(_ context.Context, _ string, extractAudio bool) ([]videoSegment, error) {
		jpg := []byte{0xff, 0xd8, 0xff, 0xe0, 0x01, 0x02, 0x03}
		var wav []byte
		if withAudio && extractAudio {
			wav = []byte("RIFFFAKEWAVEAUDIO")
		}
		return []videoSegment{
			{
				Index:    0,
				StartSec: 0,
				EndSec:   30,
				Heading:  "00:00-00:30",
				Frames: []engine.ImageInput{
					{Name: "frame_0000.jpg", MIME: "image/jpeg", Data: jpg},
					{Name: "frame_0001.jpg", MIME: "image/jpeg", Data: jpg},
					{Name: "frame_0002.jpg", MIME: "image/jpeg", Data: jpg},
					{Name: "frame_0003.jpg", MIME: "image/jpeg", Data: jpg},
				},
				AudioWAV: wav,
			},
			{
				Index:    1,
				StartSec: 30,
				EndSec:   60,
				Heading:  "00:30-01:00",
				Frames: []engine.ImageInput{
					{Name: "frame_0004.jpg", MIME: "image/jpeg", Data: jpg},
				},
			},
		}, nil
	}
}
