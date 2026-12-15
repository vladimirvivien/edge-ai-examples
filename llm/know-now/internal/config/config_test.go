package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestDefaultsAndZeroOverrides(t *testing.T) {
	tmp := t.TempDir()
	t.Chdir(tmp)
	clearConfigEnv(t)

	cfgPath := filepath.Join(tmp, "custom.json")
	payload := `{
		"addr": "127.0.0.1:9090",
		"headless": true,
		"no_llm": true,
		"max_depth": 0,
		"alpha": 0,
		"max_queue_depth": 0,
		"chunk_overlap": 0,
		"request_timeout": "2m30s",
		"sync_interval": "15m",
		"sources": [
			{"path": "./notes", "collection": "work"}
		]
	}`
	if err := os.WriteFile(cfgPath, []byte(payload), 0o600); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}

	cfg, loaded, err := Load(cfgPath)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if loaded != cfgPath {
		t.Fatalf("loadedPath = %q, want %q", loaded, cfgPath)
	}
	if cfg.Addr != "127.0.0.1:9090" || !cfg.Headless || !cfg.NoLLM {
		t.Fatalf("unexpected server settings: %+v", cfg)
	}
	if cfg.MaxDepth != 0 || cfg.Alpha != 0 || cfg.MaxQueueDepth != 0 || cfg.ChunkOverlap != 0 {
		t.Fatalf("explicit zero overrides lost: max_depth=%d alpha=%v queue=%d overlap=%d",
			cfg.MaxDepth, cfg.Alpha, cfg.MaxQueueDepth, cfg.ChunkOverlap)
	}
	if cfg.TopK != 5 || cfg.Backend != "cpu" {
		t.Fatalf("unspecified fields should preserve defaults: top_k=%d backend=%q", cfg.TopK, cfg.Backend)
	}
	if d, err := cfg.SyncIntervalDuration(); err != nil || d != 15*time.Minute {
		t.Fatalf("SyncIntervalDuration = %v, err=%v", d, err)
	}
	if d, err := cfg.RequestTimeoutDuration(); err != nil || d != 150*time.Second {
		t.Fatalf("RequestTimeoutDuration = %v, err=%v", d, err)
	}
	if len(cfg.Sources) != 1 || cfg.Sources[0].Collection != "work" {
		t.Fatalf("unexpected sources: %+v", cfg.Sources)
	}
}

func TestResolvePathPrecedence(t *testing.T) {
	t.Parallel()

	tmp := t.TempDir()
	cwd := filepath.Join(tmp, "workdir")
	userDir := filepath.Join(tmp, "usercfg")
	if err := os.MkdirAll(cwd, 0o755); err != nil {
		t.Fatalf("MkdirAll cwd: %v", err)
	}
	if err := os.MkdirAll(filepath.Join(userDir, AppName), 0o755); err != nil {
		t.Fatalf("MkdirAll userDir: %v", err)
	}

	userCfg := filepath.Join(userDir, AppName, "config.json")
	if err := os.WriteFile(userCfg, []byte("{}"), 0o600); err != nil {
		t.Fatalf("WriteFile userCfg: %v", err)
	}

	// Falls back to os.UserConfigDir()/know-now/config.json when cwd file absent.
	got, req, err := resolvePath("", "", cwd, userDir)
	if err != nil || got != userCfg || req {
		t.Fatalf("resolve user config: got=%q req=%v err=%v", got, req, err)
	}

	// ./know-now.json takes precedence over UserConfigDir.
	localCfg := filepath.Join(cwd, AppName+".json")
	if writeErr := os.WriteFile(localCfg, []byte("{}"), 0o600); writeErr != nil {
		t.Fatalf("WriteFile localCfg: %v", writeErr)
	}
	got, req, err = resolvePath("", "", cwd, userDir)
	if err != nil || got != localCfg || req {
		t.Fatalf("resolve local config: got=%q req=%v err=%v", got, req, err)
	}

	// KNOW_NOW_CONFIG beats local/user and is required.
	got, req, err = resolvePath("", "/etc/know-now/prod.json", cwd, userDir)
	if err != nil || got != "/etc/know-now/prod.json" || !req {
		t.Fatalf("resolve env config: got=%q req=%v err=%v", got, req, err)
	}

	// Explicit flag beats everything.
	got, req, err = resolvePath("./explicit.json", "/etc/know-now/prod.json", cwd, userDir)
	if err != nil || got != "./explicit.json" || !req {
		t.Fatalf("resolve explicit config: got=%q req=%v err=%v", got, req, err)
	}
}

func TestEnvOverridesAndErrors(t *testing.T) {
	tmp := t.TempDir()
	t.Chdir(tmp)
	clearConfigEnv(t)

	localCfg := filepath.Join(tmp, AppName+".json")
	if err := os.WriteFile(localCfg, []byte(`{"addr": ":8080", "db": "./from-file.db"}`), 0o600); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	t.Setenv("KNOW_NOW_ADDR", "127.0.0.1:9999")
	t.Setenv("KNOW_NOW_DB", filepath.Join(tmp, "env.db"))
	t.Setenv("KNOW_NOW_API_KEY", "secret-token")
	t.Setenv("LITERTLM_EMBED_MODEL", "/models/embed.litertlm")

	cfg, loaded, err := Load("")
	if err != nil {
		t.Fatalf("Load implicit: %v", err)
	}
	if loaded != localCfg {
		t.Fatalf("loaded = %q, want %q", loaded, localCfg)
	}
	if cfg.Addr != "127.0.0.1:9999" || cfg.APIKey != "secret-token" || cfg.EmbedPath != "/models/embed.litertlm" {
		t.Fatalf("env overrides not applied: %+v", cfg)
	}

	// Missing explicit config fails.
	if _, _, err := Load(filepath.Join(tmp, "missing.json")); err == nil {
		t.Fatalf("expected error for missing explicit config file")
	}

	// Invalid JSON fails.
	badJSON := filepath.Join(tmp, "bad.json")
	if err := os.WriteFile(badJSON, []byte(`{"addr":`), 0o600); err != nil {
		t.Fatalf("WriteFile badJSON: %v", err)
	}
	if _, _, err := Load(badJSON); err == nil || !strings.Contains(err.Error(), "parse config") {
		t.Fatalf("expected parse error for malformed JSON, got %v", err)
	}

	// Invalid duration fails validation.
	badDur := filepath.Join(tmp, "baddur.json")
	if err := os.WriteFile(badDur, []byte(`{"sync_interval": "forever"}`), 0o600); err != nil {
		t.Fatalf("WriteFile badDur: %v", err)
	}
	if _, _, err := Load(badDur); err == nil || !strings.Contains(err.Error(), "sync_interval") {
		t.Fatalf("expected sync_interval error, got %v", err)
	}
}

func clearConfigEnv(t *testing.T) {
	t.Helper()
	for _, key := range []string{
		"KNOW_NOW_CONFIG",
		"KNOW_NOW_ADDR",
		"KNOW_NOW_DB",
		"KNOW_NOW_API_KEY",
		"LITERTLM_LIB",
		"LITERTLM_MODEL",
		"LITERTLM_EMBED_MODEL",
	} {
		t.Setenv(key, "")
	}
}
