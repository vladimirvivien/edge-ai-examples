// Package config loads runtime, storage, retrieval, and source-sync settings
// for know-now from defaults, JSON config files, and environment variables.
package config

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"
)

const (
	// AppName identifies the binary and user configuration directory.
	AppName = "know-now"

	defaultChunkSize     = 900
	defaultChunkOverlap  = 150
	defaultMaxDepth      = 8
	defaultMaxFileBytes  = int64(25 << 20)
	defaultMaxQueueDepth = 8
)

// SourceConfig declares a filesystem directory (or single file) to index and sync.
type SourceConfig struct {
	Path         string   `json:"path"`
	Collection   string   `json:"collection"`
	Include      []string `json:"include,omitempty"`
	Exclude      []string `json:"exclude,omitempty"`
	MaxDepth     *int     `json:"max_depth,omitempty"`
	MaxFileBytes int64    `json:"max_file_bytes,omitempty"`
	Prune        *bool    `json:"prune,omitempty"`
}

// Config captures all runtime, server, CLI, retrieval, and source settings.
type Config struct {
	// Service and server settings.
	Addr           string `json:"addr"`
	Headless       bool   `json:"headless"`
	NoLLM          bool   `json:"no_llm"`
	APIKey         string `json:"api_key"`
	RequestTimeout string `json:"request_timeout"`
	MaxQueueDepth  int    `json:"max_queue_depth"`
	LogFormat      string `json:"log_format"`

	// Storage and chunking settings.
	DBPath       string `json:"db"`
	ChunkSize    int    `json:"chunk_size"`
	ChunkOverlap int    `json:"chunk_overlap"`

	// Model and runtime settings.
	LibPath       string `json:"lib"`
	GetLib        string `json:"get_lib"`
	ModelPath     string `json:"model"`
	GetModel      string `json:"get_model"`
	EmbedPath     string `json:"embed_model"`
	GetEmbed      string `json:"get_embed_model"`
	Backend       string `json:"backend"`
	VisionBackend string `json:"vision_backend"`
	AudioBackend  string `json:"audio_backend"`
	MaxTokens     int    `json:"max_tokens"`
	CacheDir      string `json:"cache_dir"`
	LogLevel      string `json:"loglevel"`

	// Retrieval defaults.
	TopK              int     `json:"top_k"`
	Alpha             float64 `json:"alpha"`
	Dim               int     `json:"dim"`
	VisualTokenBudget int     `json:"visual_token_budget"`

	// Knowledge aggregation and directory sync settings.
	LoadSamples  bool           `json:"load_samples"`
	SyncInterval string         `json:"sync_interval"`
	MaxDepth     int            `json:"max_depth"`
	MaxFileBytes int64          `json:"max_file_bytes"`
	PruneMissing bool           `json:"prune_missing"`
	Sources      []SourceConfig `json:"sources,omitempty"`
}

// Defaults returns the baseline know-now configuration.
func Defaults() Config {
	return Config{
		Addr:              ":8080",
		Headless:          false,
		NoLLM:             false,
		RequestTimeout:    "5m",
		MaxQueueDepth:     defaultMaxQueueDepth,
		LogFormat:         "text",
		DBPath:            "./know-now.db",
		ChunkSize:         defaultChunkSize,
		ChunkOverlap:      defaultChunkOverlap,
		GetLib:            "v0.20.1",
		GetModel:          "litert-community/gemma-4-E2B-it-litert-lm",
		GetEmbed:          "litert-community/embeddinggemma-2-text-vision-440m-litert-lm",
		Backend:           "cpu",
		VisionBackend:     "cpu",
		AudioBackend:      "cpu",
		MaxTokens:         8192,
		LogLevel:          "quiet",
		TopK:              5,
		Alpha:             0.5,
		Dim:               0,
		VisualTokenBudget: 280,
		LoadSamples:       false,
		SyncInterval:      "",
		MaxDepth:          defaultMaxDepth,
		MaxFileBytes:      defaultMaxFileBytes,
		PruneMissing:      false,
	}
}

// ResolvePath locates the configuration file following standard precedence:
// 1. explicit -config flag (required)
// 2. KNOW_NOW_CONFIG env var (required)
// 3. ./know-now.json if present (optional)
// 4. os.UserConfigDir()/know-now/config.json if present (optional)
func ResolvePath(explicit string) (path string, required bool, err error) {
	cwd, cwdErr := os.Getwd()
	if cwdErr != nil {
		cwd = "."
	}
	userDir, _ := os.UserConfigDir()
	return resolvePath(explicit, os.Getenv("KNOW_NOW_CONFIG"), cwd, userDir)
}

func resolvePath(explicit, envPath, cwd, userDir string) (path string, required bool, err error) {
	if trimmed := strings.TrimSpace(explicit); trimmed != "" {
		return trimmed, true, nil
	}
	if trimmed := strings.TrimSpace(envPath); trimmed != "" {
		return trimmed, true, nil
	}

	localPath := filepath.Join(cwd, AppName+".json")
	if isRegularFile(localPath) {
		return localPath, false, nil
	}
	if strings.TrimSpace(userDir) != "" {
		userPath := filepath.Join(userDir, AppName, "config.json")
		if isRegularFile(userPath) {
			return userPath, false, nil
		}
	}
	return "", false, nil
}

// Load resolves and reads the optional JSON configuration, overlays environment
// variables, and validates field constraints. Returned loadedPath is empty when
// only built-in defaults and environment variables were used.
func Load(explicitPath string) (cfg Config, loadedPath string, err error) {
	cfg = Defaults()

	path, required, err := ResolvePath(explicitPath)
	if err != nil {
		return Config{}, "", err
	}
	if path != "" {
		raw, readErr := os.ReadFile(path)
		if readErr != nil {
			if required || !errors.Is(readErr, os.ErrNotExist) {
				return Config{}, "", fmt.Errorf("read config %q: %w", path, readErr)
			}
		} else {
			if len(strings.TrimSpace(string(raw))) > 0 {
				if jsonErr := json.Unmarshal(raw, &cfg); jsonErr != nil {
					return Config{}, "", fmt.Errorf("parse config %q: %w", path, jsonErr)
				}
			}
			loadedPath = path
		}
	}

	applyEnv(&cfg, os.Getenv)

	if valErr := cfg.Validate(); valErr != nil {
		return Config{}, "", valErr
	}
	return cfg, loadedPath, nil
}

func applyEnv(cfg *Config, getenv func(string) string) {
	if v := strings.TrimSpace(getenv("KNOW_NOW_ADDR")); v != "" {
		cfg.Addr = v
	}
	if v := strings.TrimSpace(getenv("KNOW_NOW_DB")); v != "" {
		cfg.DBPath = v
	}
	if v := strings.TrimSpace(getenv("KNOW_NOW_API_KEY")); v != "" {
		cfg.APIKey = v
	}
	if v := strings.TrimSpace(getenv("LITERTLM_LIB")); v != "" {
		cfg.LibPath = v
	}
	if v := strings.TrimSpace(getenv("LITERTLM_MODEL")); v != "" {
		cfg.ModelPath = v
	}
	if v := strings.TrimSpace(getenv("LITERTLM_EMBED_MODEL")); v != "" {
		cfg.EmbedPath = v
	}
}

// Validate checks duration strings and numeric bounds.
func (c Config) Validate() error {
	if _, err := c.SyncIntervalDuration(); err != nil {
		return err
	}
	if _, err := c.RequestTimeoutDuration(); err != nil {
		return err
	}
	if c.Alpha < 0 || c.Alpha > 1 {
		return fmt.Errorf("config: alpha %.2f must be in [0, 1]", c.Alpha)
	}
	if c.MaxDepth < -1 {
		return fmt.Errorf("config: max_depth %d must be >= -1", c.MaxDepth)
	}
	if c.MaxQueueDepth < 0 {
		return fmt.Errorf("config: max_queue_depth %d must be >= 0", c.MaxQueueDepth)
	}
	switch strings.ToLower(strings.TrimSpace(c.LogFormat)) {
	case "", "text", "json":
	default:
		return fmt.Errorf("config: unsupported log_format %q (use text or json)", c.LogFormat)
	}
	return nil
}

// SyncIntervalDuration parses SyncInterval, returning 0 when empty.
func (c Config) SyncIntervalDuration() (time.Duration, error) {
	raw := strings.TrimSpace(c.SyncInterval)
	if raw == "" || raw == "0" {
		return 0, nil
	}
	d, err := time.ParseDuration(raw)
	if err != nil {
		return 0, fmt.Errorf("config: invalid sync_interval %q: %w", c.SyncInterval, err)
	}
	if d < 0 {
		return 0, fmt.Errorf("config: sync_interval %q must be non-negative", c.SyncInterval)
	}
	return d, nil
}

// RequestTimeoutDuration parses RequestTimeout, returning 0 when disabled or empty.
func (c Config) RequestTimeoutDuration() (time.Duration, error) {
	raw := strings.TrimSpace(c.RequestTimeout)
	if raw == "" || raw == "0" {
		return 0, nil
	}
	d, err := time.ParseDuration(raw)
	if err != nil {
		return 0, fmt.Errorf("config: invalid request_timeout %q: %w", c.RequestTimeout, err)
	}
	if d < 0 {
		return 0, fmt.Errorf("config: request_timeout %q must be non-negative", c.RequestTimeout)
	}
	return d, nil
}

func isRegularFile(path string) bool {
	info, err := os.Stat(path)
	return err == nil && !info.IsDir()
}
