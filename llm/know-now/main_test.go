package main

import (
	"os"
	"path/filepath"
	"testing"
)

func TestSplitSubcommand(t *testing.T) {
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
		"sources": [{"path": "./docs"}]
	}`), 0o600); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}

	// Unvisited defaults must NOT overwrite values from know-now.json, while visited -max-depth 0 overrides it.
	cfg, _, _, _, err := parseSubcommand("serve", []string{"-config", cfgFile, "-max-depth", "0", "-dir", "./runbooks"})
	if err != nil {
		t.Fatalf("parseSubcommand serve: %v", err)
	}
	if cfg.Addr != "127.0.0.1:9090" || cfg.TopK != 7 {
		t.Fatalf("default flag values clobbered config file: addr=%q top_k=%d", cfg.Addr, cfg.TopK)
	}
	if cfg.MaxDepth != 0 {
		t.Fatalf("explicit -max-depth 0 failed to override: got %d", cfg.MaxDepth)
	}
	if len(cfg.Sources) != 2 || cfg.Sources[1].Path != "./runbooks" {
		t.Fatalf("expected appended -dir source, got %+v", cfg.Sources)
	}

	// Search -dir scopes retrieval without appending to cfg.Sources.
	searchCfg, searchOv, pos, _, err := parseSubcommand("search", []string{"-config", cfgFile, "-dir", "./runbooks", "thermal"})
	if err != nil {
		t.Fatalf("parseSubcommand search: %v", err)
	}
	if len(searchCfg.Sources) != 1 || len(searchOv.dirs) != 1 || searchOv.dirs[0] != "./runbooks" || len(pos) != 1 || pos[0] != "thermal" {
		t.Fatalf("unexpected search parse result: sources=%+v dirs=%+v pos=%v", searchCfg.Sources, searchOv.dirs, pos)
	}
}
