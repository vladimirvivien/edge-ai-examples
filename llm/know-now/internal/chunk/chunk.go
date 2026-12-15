// Package chunk splits Markdown and plain-text documents into heading-aware,
// overlapping passages for lexical and dense vector indexing.
package chunk

import (
	"strings"
	"unicode"
)

const (
	defaultMaxChars     = 900
	defaultOverlapChars = 150
)

// Options controls passage length and overlap for SplitText.
type Options struct {
	MaxChars     int
	OverlapChars int
}

// Piece is one extracted text passage along with its heading context and
// byte offsets within the normalized input document.
type Piece struct {
	Index     int
	Heading   string
	Text      string
	CharStart int
	CharEnd   int
}

type section struct {
	heading string
	text    string
	offset  int
}

// SplitText breaks content into ordered, non-empty passages while preserving the
// active Markdown heading on each chunk.
func SplitText(content string, opts Options) []Piece {
	normalized := strings.ReplaceAll(content, "\r\n", "\n")
	if strings.TrimSpace(normalized) == "" {
		return nil
	}

	maxChars := opts.MaxChars
	if maxChars <= 0 {
		maxChars = defaultMaxChars
	}
	overlap := opts.OverlapChars
	if overlap < 0 {
		overlap = defaultOverlapChars
	}
	if overlap >= maxChars {
		overlap = maxChars / 4
	}

	sections := splitMarkdownSections(normalized)
	var out []Piece
	for _, sec := range sections {
		if strings.TrimSpace(sec.text) == "" {
			continue
		}
		paragraphs := splitParagraphs(sec.text, sec.offset)
		packed := packParagraphs(paragraphs, sec.heading, maxChars, overlap)
		for _, p := range packed {
			p.Index = len(out)
			out = append(out, p)
		}
	}
	return out
}

func splitMarkdownSections(text string) []section {
	lines := strings.SplitAfter(text, "\n")
	var sections []section
	var curHeading string
	var buf strings.Builder
	secStart := 0
	pos := 0

	flush := func(endPos int) {
		body := strings.TrimSpace(buf.String())
		if body != "" {
			leadingTrim := len(buf.String()) - len(strings.TrimLeftFunc(buf.String(), unicode.IsSpace))
			sections = append(sections, section{
				heading: curHeading,
				text:    body,
				offset:  secStart + leadingTrim,
			})
		}
		buf.Reset()
		secStart = endPos
	}

	for _, line := range lines {
		trimmed := strings.TrimRight(line, "\r\n")
		if heading, ok := parseHeading(trimmed); ok {
			flush(pos)
			curHeading = heading
			secStart = pos + len(line)
		} else {
			buf.WriteString(line)
		}
		pos += len(line)
	}
	flush(pos)
	return sections
}

func parseHeading(line string) (string, bool) {
	trimmed := strings.TrimSpace(line)
	if !strings.HasPrefix(trimmed, "#") {
		return "", false
	}
	hashes := 0
	for hashes < len(trimmed) && trimmed[hashes] == '#' {
		hashes++
	}
	if hashes == 0 || hashes > 4 || hashes >= len(trimmed) || trimmed[hashes] != ' ' {
		return "", false
	}
	title := strings.TrimSpace(trimmed[hashes+1:])
	if title == "" {
		return "", false
	}
	return title, true
}

type span struct {
	text  string
	start int
	end   int
}

func splitParagraphs(text string, baseOffset int) []span {
	var spans []span
	pos := 0
	for pos < len(text) {
		sep := strings.Index(text[pos:], "\n\n")
		var part string
		var nextPos int
		if sep < 0 {
			part = text[pos:]
			nextPos = len(text)
		} else {
			part = text[pos : pos+sep]
			nextPos = pos + sep + 2
		}
		trimmed := strings.TrimSpace(part)
		if trimmed != "" {
			left := len(part) - len(strings.TrimLeftFunc(part, unicode.IsSpace))
			start := baseOffset + pos + left
			spans = append(spans, span{
				text:  trimmed,
				start: start,
				end:   start + len(trimmed),
			})
		}
		pos = nextPos
	}
	return spans
}

func packParagraphs(paragraphs []span, heading string, maxChars, overlap int) []Piece {
	var out []Piece
	var curParts []span

	flushGroup := func() {
		if len(curParts) == 0 {
			return
		}
		var b strings.Builder
		for i, p := range curParts {
			if i > 0 {
				b.WriteString("\n\n")
			}
			b.WriteString(p.text)
		}
		out = append(out, Piece{
			Heading:   heading,
			Text:      b.String(),
			CharStart: curParts[0].start,
			CharEnd:   curParts[len(curParts)-1].end,
		})
		curParts = nil
	}

	curLen := 0
	for _, p := range paragraphs {
		if len(p.text) > maxChars {
			flushGroup()
			curLen = 0
			for _, sub := range splitOversizedSpan(p, maxChars, overlap) {
				out = append(out, Piece{
					Heading:   heading,
					Text:      sub.text,
					CharStart: sub.start,
					CharEnd:   sub.end,
				})
			}
			continue
		}

		addLen := len(p.text)
		if len(curParts) > 0 {
			addLen += 2
		}
		if len(curParts) > 0 && curLen+addLen > maxChars {
			flushGroup()
			curLen = 0
		}
		curParts = append(curParts, p)
		if curLen == 0 {
			curLen = len(p.text)
		} else {
			curLen += 2 + len(p.text)
		}
	}
	flushGroup()
	return out
}

func splitOversizedSpan(p span, maxChars, overlap int) []span {
	var out []span
	text := p.text
	n := len(text)
	start := 0
	for start < n {
		end := start + maxChars
		if end >= n {
			end = n
		} else {
			end = findSplitBoundary(text, start, end)
		}
		pieceText := strings.TrimSpace(text[start:end])
		if pieceText != "" {
			leftTrim := len(text[start:end]) - len(strings.TrimLeftFunc(text[start:end], unicode.IsSpace))
			absStart := p.start + start + leftTrim
			out = append(out, span{
				text:  pieceText,
				start: absStart,
				end:   absStart + len(pieceText),
			})
		}
		if end == n {
			break
		}
		next := end - overlap
		if next <= start {
			next = end
		}
		for next < n && unicode.IsSpace(rune(text[next])) {
			next++
		}
		if next <= start {
			next = start + 1
		}
		start = next
	}
	return out
}

func findSplitBoundary(text string, start, target int) int {
	minCut := start + (target-start)/2
	for i := target; i > minCut; i-- {
		if i < len(text) && unicode.IsSpace(rune(text[i])) {
			if i > 0 && (text[i-1] == '.' || text[i-1] == '!' || text[i-1] == '?' || text[i-1] == '\n') {
				return i
			}
		}
	}
	for i := target; i > minCut; i-- {
		if i < len(text) && unicode.IsSpace(rune(text[i])) {
			return i
		}
	}
	return target
}
