package samples

import (
	"bytes"
	"image/png"
	"strings"
	"testing"
)

func TestDocsAndDiagrams(t *testing.T) {
	t.Parallel()

	docs, err := Docs()
	if err != nil {
		t.Fatalf("Docs() failed: %v", err)
	}
	if len(docs) != 4 {
		t.Fatalf("expected 4 sample docs, got %d", len(docs))
	}
	for _, d := range docs {
		if d.ID == "" || d.Name == "" || strings.TrimSpace(d.Content) == "" {
			t.Fatalf("invalid doc entry: %+v", d)
		}
	}

	diagrams, err := Diagrams()
	if err != nil {
		t.Fatalf("Diagrams() failed: %v", err)
	}
	if len(diagrams) != 2 {
		t.Fatalf("expected 2 sample diagrams, got %d", len(diagrams))
	}
	for _, d := range diagrams {
		if d.MIME != "image/png" || len(d.Data) == 0 {
			t.Fatalf("invalid diagram metadata: %s", d.Name)
		}
		img, err := png.Decode(bytes.NewReader(d.Data))
		if err != nil {
			t.Fatalf("png.Decode(%s) failed: %v", d.Name, err)
		}
		if img.Bounds().Dx() < 400 || img.Bounds().Dy() < 200 {
			t.Fatalf("unexpected diagram dimensions %v for %s", img.Bounds(), d.Name)
		}
	}
}
