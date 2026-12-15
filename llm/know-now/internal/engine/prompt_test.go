package engine

import (
	"slices"
	"strings"
	"testing"

	"github.com/vladimirvivien/edge-ai-examples/llm/know-now/internal/store"
)

func TestBuildHybridPromptAndCitations(t *testing.T) {
	t.Parallel()

	hits := []store.Hit{
		{
			SourceID:   "doc-thermal",
			SourceName: "02-thermal-power.md",
			Heading:    "Thresholds",
			Content:    "Thermal throttling triggers at 85C.",
		},
	}
	imgs := []GroundedImage{
		{
			Tag:      "[img-1]",
			SourceID: "sample-img-thermal",
			Name:     "thermal-power-envelope.png",
		},
	}

	sys, usr := BuildHybridPrompt("When does throttling trigger?", hits, imgs)
	if !strings.Contains(sys, "[1]") || !strings.Contains(usr, "[1] Source: 02-thermal-power.md") {
		t.Fatalf("prompt missing grounded passage: sys=%q usr=%q", sys, usr)
	}
	if !strings.Contains(usr, "[img-1]: thermal-power-envelope.png") {
		t.Fatalf("prompt missing attached image tag: %q", usr)
	}

	gotCites := ExtractCitations("Throttling starts at 85C [1], confirmed by [img-1] and [1].")
	wantCites := []string{"[1]", "[img-1]"}
	if !slices.Equal(gotCites, wantCites) {
		t.Fatalf("ExtractCitations = %v, want %v", gotCites, wantCites)
	}
}

func TestBuildAgenticPrompt(t *testing.T) {
	t.Parallel()

	sys, usr := BuildAgenticPrompt("Summarize the incident.", []string{"doc-1", "doc-2"})
	if !strings.Contains(sys, "search_knowledge") || !strings.Contains(sys, "read_document") {
		t.Fatalf("system prompt missing tool guidance: %q", sys)
	}
	if !strings.Contains(usr, "doc-1, doc-2") {
		t.Fatalf("user prompt missing source scope: %q", usr)
	}
}
