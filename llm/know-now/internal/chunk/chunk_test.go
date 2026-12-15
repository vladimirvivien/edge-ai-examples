package chunk

import (
	"strings"
	"testing"
)

func TestSplitText(t *testing.T) {
	t.Parallel()

	longPara := strings.Repeat("telemetry packet validation succeeds under load. ", 30)

	cases := []struct {
		name      string
		input     string
		opts      Options
		wantMin   int
		checkFunc func(t *testing.T, got []Piece)
	}{
		{
			name:    "empty input",
			input:   "   \n\t\r\n  ",
			wantMin: 0,
			checkFunc: func(t *testing.T, got []Piece) {
				t.Helper()
				if len(got) != 0 {
					t.Fatalf("expected 0 pieces, got %d", len(got))
				}
			},
		},
		{
			name: "markdown headings preserved",
			input: "# Overview\r\n\r\nKestrel runs offline.\r\n\r\n" +
				"## Thermal Limits\r\n\r\nThrottling starts at 85C.\r\n",
			opts:    Options{MaxChars: 500, OverlapChars: 50},
			wantMin: 2,
			checkFunc: func(t *testing.T, got []Piece) {
				t.Helper()
				if got[0].Heading != "Overview" || !strings.Contains(got[0].Text, "Kestrel runs offline.") {
					t.Fatalf("unexpected piece 0: %+v", got[0])
				}
				if got[1].Heading != "Thermal Limits" || !strings.Contains(got[1].Text, "85C") {
					t.Fatalf("unexpected piece 1: %+v", got[1])
				}
				for i, p := range got {
					if p.Index != i {
						t.Fatalf("piece %d has Index=%d", i, p.Index)
					}
					if p.CharEnd <= p.CharStart {
						t.Fatalf("invalid char span on piece %d: %+v", i, p)
					}
				}
			},
		},
		{
			name:    "oversized paragraph splits with overlap",
			input:   "# Long Section\n\n" + longPara,
			opts:    Options{MaxChars: 240, OverlapChars: 60},
			wantMin: 4,
			checkFunc: func(t *testing.T, got []Piece) {
				t.Helper()
				for i, p := range got {
					if p.Heading != "Long Section" {
						t.Fatalf("piece %d lost heading: %q", i, p.Heading)
					}
					if len(p.Text) > 240 {
						t.Fatalf("piece %d exceeded MaxChars (%d > 240)", i, len(p.Text))
					}
				}
			},
		},
		{
			name: "overlap clamped safely",
			input: "Single paragraph that is reasonably long enough to split across multiple chunks " +
				"when max chars is small and overlap exceeds max chars.",
			opts:    Options{MaxChars: 50, OverlapChars: 200},
			wantMin: 2,
			checkFunc: func(t *testing.T, got []Piece) {
				t.Helper()
				for i, p := range got {
					if len(p.Text) > 50 {
						t.Fatalf("piece %d exceeded MaxChars: %d", i, len(p.Text))
					}
				}
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got := SplitText(tc.input, tc.opts)
			if len(got) < tc.wantMin {
				t.Fatalf("got %d pieces, want at least %d", len(got), tc.wantMin)
			}
			if tc.checkFunc != nil {
				tc.checkFunc(t, got)
			}
		})
	}
}
