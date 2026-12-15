package engine

import (
	"fmt"
	"regexp"
	"strings"

	"github.com/vladimirvivien/edge-ai-examples/llm/know-now/internal/store"
)

var citationPattern = regexp.MustCompile(`\[(?:img-\d+|\d+)\]`)

// GroundedImage links an indexed image hit to its raw bytes and citation tag.
type GroundedImage struct {
	Tag      string
	SourceID string
	Name     string
	MIME     string
	Data     []byte
}

// BuildHybridPrompt constructs a grounded prompt containing numbered text passages
// and image references, instructing the model to cite inline with [n] / [img-n].
func BuildHybridPrompt(question string, hits []store.Hit, images []GroundedImage) (systemPrompt, userPrompt string) {
	systemPrompt = strings.TrimSpace(`
You are a concise, factual local technical assistant answering strictly from the provided workspace context.
Cite text passages inline using [1], [2], ... and attached images using [img-1], [img-2], ... whenever your answer relies on them.
If the context does not contain the answer, say clearly what is missing without inventing numbers or specs.
`)

	var b strings.Builder
	b.WriteString("Context passages:\n")
	if len(hits) == 0 {
		b.WriteString("(no matching text passages found)\n")
	} else {
		for i, h := range hits {
			idx := i + 1
			heading := h.Heading
			if heading == "" {
				heading = "Document"
			}
			fmt.Fprintf(&b, "[%d] Source: %s (%s) — %s\n%s\n\n",
				idx, h.SourceName, h.SourceID, heading, strings.TrimSpace(h.Content))
		}
	}

	if len(images) > 0 {
		b.WriteString("Attached visual sources (ordered matching attached images):\n")
		for _, img := range images {
			fmt.Fprintf(&b, "- %s: %s (%s)\n", img.Tag, img.Name, img.SourceID)
		}
		b.WriteByte('\n')
	}

	b.WriteString("Question: ")
	b.WriteString(strings.TrimSpace(question))
	b.WriteString("\n\nAnswer concisely and include inline citations like [1] or [img-1].")

	return systemPrompt, b.String()
}

// BuildAgenticPrompt builds the system and user messages for tool-driven RAG.
func BuildAgenticPrompt(question string, scopedSources []string) (systemPrompt, userPrompt string) {
	systemPrompt = strings.TrimSpace(`
You are an agentic local knowledge assistant with tools to inspect the workspace:
- list_sources: inspect available markdown documents, diagrams, and audio transcripts.
- search_knowledge: run hybrid keyword + semantic search across chunks.
- read_document: read all passages of a specific source_id when you need complete detail.

Always search or inspect the workspace tools before answering questions about workspace content.
Keep tool queries focused and cite source names or reference IDs in your final answer.
If a search returns insufficient evidence, refine your query once or state clearly what is missing.
`)

	var b strings.Builder
	if len(scopedSources) > 0 {
		fmt.Fprintf(&b, "Scope limit: restrict answers to these source IDs when possible: %s\n\n",
			strings.Join(scopedSources, ", "))
	}
	b.WriteString(strings.TrimSpace(question))
	return systemPrompt, b.String()
}

// ExtractCitations returns unique inline citation markers ([1], [img-1], ...)
// in order of first appearance.
func ExtractCitations(text string) []string {
	matches := citationPattern.FindAllString(text, -1)
	if len(matches) == 0 {
		return nil
	}
	seen := make(map[string]struct{}, len(matches))
	out := make([]string, 0, len(matches))
	for _, m := range matches {
		if _, ok := seen[m]; ok {
			continue
		}
		seen[m] = struct{}{}
		out = append(out, m)
	}
	return out
}
