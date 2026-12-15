package main

import (
	"os"
	"path/filepath"
	"testing"
)

func TestSplitSubcommandAndDirParsing(t *testing.T) {
	t.Parallel()

	sub, rest := splitSubcommand(nil)
	if sub != "serve" || len(rest) != 0 {
		t.Fatalf("empty args: got %q %v", sub, rest)
	}
	sub, rest = splitSubcommand([]string{"-addr", ":9090"})
	if sub != "serve" || len(rest) != 2 {
		t.Fatalf("flag-first defaults to serve: got %q %v", sub, rest)
	}
	sub, rest = splitSubcommand([]string{"search", "-top-k", "3", "thermal"})
	if sub != "search" || len(rest) != 3 {
		t.Fatalf("explicit search subcommand: got %q %v", sub, rest)
	}

	col, p := parseDirFlag(`ops=C:\var\docs`, "default")
	if col != "ops" || p != `C:\var\docs` {
		t.Fatalf("parseDirFlag with collection: got col=%q path=%q", col, p)
	}
	col, p = parseDirFlag(`C:\var\docs`, "notes")
	if col != "notes" || p != `C:\var\docs` {
		t.Fatalf("parseDirFlag without collection: got col=%q path=%q", col, p)
	}
}

func TestConfigAndVisitedFlagPrecedence(t *testing.T) {
	tmp := t.TempDir()
	t.Chdir(tmp)
	for _, k := range []string{"KNOW_NOW_CONFIG", "KNOW_NOW_ADDR", "KNOW_NOW_DB", "KNOW_NOW_API_KEY", "LITERTLM_LIB", "LITERTLM_MODEL", "LITERTLM_EMBED_MODEL"} {
		t.Setenv(k, "")
	}

	cfgFile := filepath.Join(tmp, "know-now.json")
	if err := os.WriteFile(cfgFile, []byte(`{
		"addr": "127.0.0.1:9090",
		"max_depth": 2,
		"top_k": 7,
		"sources": [{"path": "./docs", "collection": "eng"}]
	}`), 0o600); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}

	// Unvisited defaults must NOT overwrite values from know-now.json, while visited -max-depth 0 overrides it.
	cfg, _, _, _, err := parseSubcommand("serve", []string{"-config", cfgFile, "-max-depth", "0", "-dir", "ops=./runbooks"})
	if err != nil {
		t.Fatalf("parseSubcommand: %v", err)
	}
	if cfg.Addr != "127.0.0.1:9090" || cfg.TopK != 7 {
		t.Fatalf("default flag values clobbered config file: addr=%q top_k=%d", cfg.Addr, cfg.TopK)
	}
	if cfg.MaxDepth != 0 {
		t.Fatalf("explicit -max-depth 0 failed to override: got %d", cfg.MaxDepth)
	}
	if len(cfg.Sources) != 2 || cfg.Sources[1].Collection != "ops" {
		t.Fatalf("expected appended -dir source, got %+v", cfg.Sources)
	}
}
