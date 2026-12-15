// Package samples embeds synthetic technical Markdown documents and generates
// clean architectural and thermal PNG diagrams for testing local multimodal RAG.
package samples

import (
	"embed"
	"fmt"
	"io/fs"
	"sort"
	"strings"
)

//go:embed docs/*.md
var embeddedDocs embed.FS

// Doc is a synthetic Markdown document bundled with the workspace.
type Doc struct {
	ID      string
	Name    string
	Content string
}

// Diagram is a synthesized PNG diagram bundled with the workspace.
type Diagram struct {
	ID      string
	Name    string
	MIME    string
	Caption string
	Data    []byte
}

// Docs returns the embedded synthetic Markdown sample documents in sorted order.
func Docs() ([]Doc, error) {
	entries, err := fs.ReadDir(embeddedDocs, "docs")
	if err != nil {
		return nil, fmt.Errorf("read sample docs: %w", err)
	}
	sort.Slice(entries, func(i, j int) bool {
		return entries[i].Name() < entries[j].Name()
	})
	docs := make([]Doc, 0, len(entries))
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".md") {
			continue
		}
		raw, readErr := embeddedDocs.ReadFile("docs/" + e.Name())
		if readErr != nil {
			return nil, fmt.Errorf("read %s: %w", e.Name(), readErr)
		}
		id := "sample-doc-" + strings.TrimSuffix(e.Name(), ".md")
		docs = append(docs, Doc{
			ID:      id,
			Name:    e.Name(),
			Content: string(raw),
		})
	}
	return docs, nil
}

// Diagrams renders the bundled synthetic PNG diagrams for multimodal indexing.
func Diagrams() ([]Diagram, error) {
	archPNG, err := ArchitectureDiagramPNG()
	if err != nil {
		return nil, fmt.Errorf("render architecture diagram: %w", err)
	}
	thermPNG, err := ThermalDiagramPNG()
	if err != nil {
		return nil, fmt.Errorf("render thermal diagram: %w", err)
	}
	return []Diagram{
		{
			ID:      "sample-img-kestrel-architecture",
			Name:    "kestrel-architecture.png",
			MIME:    "image/png",
			Caption: "Kestrel-X4 pipeline architecture diagram showing Sensors/Cam feeds, litert-go gate, SQLite FTS5 store, Gemma 4 E4B reasoner, and SCADA alert API.",
			Data:    archPNG,
		},
		{
			ID:      "sample-img-thermal-envelope",
			Name:    "thermal-power-envelope.png",
			MIME:    "image/png",
			Caption: "Kestrel-X4 thermal and power envelope chart comparing IDLE (6W, 42C), CPU-ML (14W, 61C), GPU-VLM (24W, 74C), 78C warn, 85C throttle limit, and 92C cutoff.",
			Data:    thermPNG,
		},
	}, nil
}
