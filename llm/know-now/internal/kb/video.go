package kb

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/vladimirvivien/edge-ai-examples/llm/know-now/internal/engine"
)

const (
	videoMaxSeconds      = 300 // 5-minute demo cap
	videoSegmentSeconds  = 30  // 30-second retrieval windows
	videoFramesPerSeg    = 4   // 4 keyframes per 30s window
	videoFrameMaxWidth   = 512 // compact JPEG width in pixels
	defaultMaxVideoBytes = int64(100 << 20)
)

// ErrFFmpegMissing reports that video indexing was requested without ffmpeg on PATH.
var ErrFFmpegMissing = errors.New("kb: video indexing requires ffmpeg on PATH")

type videoSegment struct {
	Index    int
	StartSec int
	EndSec   int
	Heading  string
	Frames   []engine.ImageInput
	AudioWAV []byte
}

type videoExtractorFunc func(ctx context.Context, videoPath string, extractAudio bool) ([]videoSegment, error)

// HasFFmpeg reports whether the ffmpeg binary is available on PATH.
func HasFFmpeg() bool {
	_, err := exec.LookPath("ffmpeg")
	return err == nil
}

func extractVideoWithFFmpeg(ctx context.Context, videoPath string, extractAudio bool) ([]videoSegment, error) {
	ffmpegBin, err := exec.LookPath("ffmpeg")
	if err != nil {
		return nil, ErrFFmpegMissing
	}

	tmpDir, err := os.MkdirTemp("", "know-now-video-*")
	if err != nil {
		return nil, fmt.Errorf("kb: create temp dir for video extraction: %w", err)
	}
	defer func() { _ = os.RemoveAll(tmpDir) }()

	// Decode at most videoMaxSeconds into resized JPEG keyframes sampled across videoSegmentSeconds windows.
	vf := fmt.Sprintf("fps=%d/%d,scale='min(%d,iw)':-2", videoFramesPerSeg, videoSegmentSeconds, videoFrameMaxWidth)
	frameCmd := exec.CommandContext(ctx, ffmpegBin,
		"-v", "error",
		"-t", strconv.Itoa(videoMaxSeconds),
		"-i", videoPath,
		"-vf", vf,
		"-q:v", "5",
		"-start_number", "0",
		filepath.Join(tmpDir, "frame_%04d.jpg"),
	)
	if out, runErr := frameCmd.CombinedOutput(); runErr != nil {
		return nil, fmt.Errorf("kb: ffmpeg frame extract: %w (%s)", runErr, strings.TrimSpace(string(out)))
	}

	segments, err := groupVideoFrames(tmpDir)
	if err != nil {
		return nil, err
	}
	if len(segments) == 0 {
		return nil, fmt.Errorf("kb: no video frames extracted from %q", filepath.Base(videoPath))
	}

	if extractAudio {
		audioCmd := exec.CommandContext(ctx, ffmpegBin,
			"-v", "error",
			"-t", strconv.Itoa(videoMaxSeconds),
			"-i", videoPath,
			"-vn",
			"-ac", "1",
			"-ar", "16000",
			"-c:a", "pcm_s16le",
			"-f", "segment",
			"-segment_time", strconv.Itoa(videoSegmentSeconds),
			"-reset_timestamps", "1",
			filepath.Join(tmpDir, "audio_%04d.wav"),
		)
		// Videos without an audio stream return non-zero here; ignore unless the context expired.
		_ = audioCmd.Run()
		if ctxErr := ctx.Err(); ctxErr != nil {
			return nil, ctxErr
		}
		if attachErr := attachSegmentAudio(tmpDir, segments); attachErr != nil {
			return nil, attachErr
		}
	}

	return segments, nil
}

func groupVideoFrames(dir string) ([]videoSegment, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, fmt.Errorf("kb: read extracted frames dir: %w", err)
	}

	type rawFrame struct {
		num  int
		name string
		data []byte
	}
	var frames []rawFrame
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		name := entry.Name()
		if !strings.HasPrefix(name, "frame_") || !strings.HasSuffix(name, ".jpg") {
			continue
		}
		numStr := strings.TrimSuffix(strings.TrimPrefix(name, "frame_"), ".jpg")
		num, convErr := strconv.Atoi(numStr)
		if convErr != nil || num < 0 {
			continue
		}
		data, readErr := os.ReadFile(filepath.Join(dir, name))
		if readErr != nil {
			return nil, fmt.Errorf("kb: read extracted frame %s: %w", name, readErr)
		}
		if len(data) == 0 {
			continue
		}
		frames = append(frames, rawFrame{num: num, name: name, data: data})
	}
	if len(frames) == 0 {
		return nil, nil
	}

	sort.Slice(frames, func(i, j int) bool {
		return frames[i].num < frames[j].num
	})

	bySeg := make(map[int]*videoSegment)
	segOrder := make([]int, 0)
	for _, f := range frames {
		segIdx := f.num / videoFramesPerSeg
		seg, ok := bySeg[segIdx]
		if !ok {
			startSec := segIdx * videoSegmentSeconds
			endSec := (segIdx + 1) * videoSegmentSeconds
			seg = &videoSegment{
				Index:    segIdx,
				StartSec: startSec,
				EndSec:   endSec,
				Heading:  formatTimeRange(startSec, endSec),
			}
			bySeg[segIdx] = seg
			segOrder = append(segOrder, segIdx)
		}
		seg.Frames = append(seg.Frames, engine.ImageInput{
			Name: f.name,
			MIME: "image/jpeg",
			Data: f.data,
		})
	}

	sort.Ints(segOrder)
	out := make([]videoSegment, len(segOrder))
	for i, segIdx := range segOrder {
		seg := *bySeg[segIdx]
		seg.Index = i
		out[i] = seg
	}
	return out, nil
}

func attachSegmentAudio(dir string, segments []videoSegment) error {
	if len(segments) == 0 {
		return nil
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return fmt.Errorf("kb: read extracted audio dir: %w", err)
	}
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		name := entry.Name()
		if !strings.HasPrefix(name, "audio_") || !strings.HasSuffix(name, ".wav") {
			continue
		}
		numStr := strings.TrimSuffix(strings.TrimPrefix(name, "audio_"), ".wav")
		segIdx, convErr := strconv.Atoi(numStr)
		if convErr != nil || segIdx < 0 || segIdx >= len(segments) {
			continue
		}
		wavBytes, readErr := os.ReadFile(filepath.Join(dir, name))
		if readErr != nil {
			return fmt.Errorf("kb: read extracted audio %s: %w", name, readErr)
		}
		if len(wavBytes) > 44 {
			segments[segIdx].AudioWAV = wavBytes
		}
	}
	return nil
}

func formatMMSS(sec int) string {
	if sec < 0 {
		sec = 0
	}
	return fmt.Sprintf("%02d:%02d", sec/60, sec%60)
}

func formatTimeRange(startSec, endSec int) string {
	return formatMMSS(startSec) + "-" + formatMMSS(endSec)
}

func sha256File(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer func() { _ = f.Close() }()

	h := sha256.New()
	if _, copyErr := io.Copy(h, f); copyErr != nil {
		return "", copyErr
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}
