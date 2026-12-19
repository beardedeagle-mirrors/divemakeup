package ui

import (
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/egoist/mygo/ui"

	"github.com/web-casa/divemakeup/internal/config"
)

// LocalLLMSnapshot represents the live status of Dive Makeup's embedded managed llama-server
// runtime plus discovered external local engines (Ollama / LM Studio).
type LocalLLMSnapshot struct {
	PackageFlavor     string            `json:"package_flavor"` // "thin" or "bundled"
	RuntimeInstalled  bool              `json:"runtime_installed"`
	Running           bool              `json:"running"`
	LoopbackBaseURL   string            `json:"loopback_base_url"`
	LoadedModelID     string            `json:"loaded_model_id"`
	ServedAlias       string            `json:"served_alias"`
	AcceleratorLabel  string            `json:"accelerator_label"`
	DownloadedModels  []string          `json:"downloaded_models"`
	DownloadingID     string            `json:"downloading_id"`
	DownloadPercent   int               `json:"download_percent"`
	DownloadStatus    string            `json:"download_status"`
	OllamaReachable   bool              `json:"ollama_reachable"`
	OllamaModels      []string          `json:"ollama_models"`
	LMStudioReachable bool              `json:"lmstudio_reachable"`
	LMStudioModels    []string          `json:"lmstudio_models"`
	ErrorText         string            `json:"error_text"`
	LauncherConnected bool              `json:"launcher_connected"`
	ModelPaths        map[string]string `json:"model_paths,omitempty"`
}

// LocalLLMUISection holds reactive signals and callbacks for the Control Center -> Local Engine view.
type LocalLLMUISection struct {
	Enabled          *ui.Signal[bool]
	RuntimeMode      *ui.Signal[string]
	ActiveModelID    *ui.Signal[string]
	OllamaModel      *ui.Signal[string]
	LMStudioModel    *ui.Signal[string]
	CustomGGUFPath   *ui.Signal[string]
	CustomMMProjPath *ui.Signal[string]
	ShowAdvanced     *ui.Signal[bool]
	Accelerator      *ui.Signal[string]
	MirrorEnabled    *ui.Signal[bool]
	Port             int
	ContextSize      int

	Status        *ui.Signal[*LocalLLMSnapshot]
	Busy          *ui.Signal[bool]
	StatusMessage *ui.Signal[string]
	StatusError   *ui.Signal[bool]

	OnRefreshStatus  func(ctx context.Context) (LocalLLMSnapshot, error)
	OnDownloadModel  func(ctx context.Context, modelID string, useMirror bool) (LocalLLMSnapshot, error)
	OnCancelDownload func(ctx context.Context) (LocalLLMSnapshot, error)
	OnStartEngine    func(ctx context.Context, modelID string, customGGUF, customMMProj string, accel config.LocalAccelerator, port, contextSize int) (LocalLLMSnapshot, error)
	OnStopEngine     func(ctx context.Context) (LocalLLMSnapshot, error)

	// snapGen enforces strictly monotonic last-writer-wins snapshot ordering across concurrent probes
	// (openControlCenter vs manual Refresh vs live download poller; ZCode P1-2).
	snapGen    atomic.Uint64
	pollMu     sync.Mutex
	pollCancel context.CancelFunc
}

// NewLocalLLMUISection initializes reactive signals from cfg.
func NewLocalLLMUISection(cfg config.Config) *LocalLLMUISection {
	initSnap := &LocalLLMSnapshot{
		PackageFlavor:   "thin",
		LoopbackBaseURL: cfg.LocalLLM.LoopbackBaseURL(),
	}
	hasCustomPaths := strings.TrimSpace(cfg.LocalLLM.CustomGGUFPath) != "" || strings.TrimSpace(cfg.LocalLLM.CustomMMProjPath) != ""
	return &LocalLLMUISection{
		Enabled:          ui.NewSignal(cfg.LocalLLM.Enabled),
		RuntimeMode:      ui.NewSignal(string(cfg.LocalLLM.EffectiveRuntimeMode())),
		ActiveModelID:    ui.NewSignal(cfg.LocalLLM.EffectiveModelID()),
		OllamaModel:      ui.NewSignal(strings.TrimSpace(cfg.LocalLLM.OllamaModel)),
		LMStudioModel:    ui.NewSignal(strings.TrimSpace(cfg.LocalLLM.LMStudioModel)),
		CustomGGUFPath:   ui.NewSignal(strings.TrimSpace(cfg.LocalLLM.CustomGGUFPath)),
		CustomMMProjPath: ui.NewSignal(strings.TrimSpace(cfg.LocalLLM.CustomMMProjPath)),
		ShowAdvanced:     ui.NewSignal(hasCustomPaths),
		Accelerator:      ui.NewSignal(string(cfg.LocalLLM.EffectiveAccelerator())),
		MirrorEnabled:    ui.NewSignal(cfg.LocalLLM.MirrorEnabled),
		Port:             cfg.LocalLLM.EffectivePort(),
		ContextSize:      cfg.LocalLLM.EffectiveContextSize(),
		Status:           ui.NewSignal(initSnap),
		Busy:             ui.NewSignal(false),
		StatusMessage:    ui.NewSignal(""),
		StatusError:      ui.NewSignal(false),
	}
}

// SyncFromConfig updates local LLM UI signals symmetrically from cfg.
func (sec *LocalLLMUISection) SyncFromConfig(cfg config.Config) {
	if sec == nil {
		return
	}
	sec.Enabled.Set(cfg.LocalLLM.Enabled)
	sec.RuntimeMode.Set(string(cfg.LocalLLM.EffectiveRuntimeMode()))
	sec.ActiveModelID.Set(cfg.LocalLLM.EffectiveModelID())
	if sec.OllamaModel != nil {
		sec.OllamaModel.Set(strings.TrimSpace(cfg.LocalLLM.OllamaModel))
	}
	if sec.LMStudioModel != nil {
		sec.LMStudioModel.Set(strings.TrimSpace(cfg.LocalLLM.LMStudioModel))
	}
	sec.CustomGGUFPath.Set(strings.TrimSpace(cfg.LocalLLM.CustomGGUFPath))
	sec.CustomMMProjPath.Set(strings.TrimSpace(cfg.LocalLLM.CustomMMProjPath))
	if sec.ShowAdvanced != nil {
		sec.ShowAdvanced.Set(strings.TrimSpace(cfg.LocalLLM.CustomGGUFPath) != "" || strings.TrimSpace(cfg.LocalLLM.CustomMMProjPath) != "")
	}
	sec.Accelerator.Set(string(cfg.LocalLLM.EffectiveAccelerator()))
	sec.MirrorEnabled.Set(cfg.LocalLLM.MirrorEnabled)
	sec.Port = cfg.LocalLLM.EffectivePort()
	sec.ContextSize = cfg.LocalLLM.EffectiveContextSize()
}

// ApplyToConfig writes local LLM UI signals into cfg cleanly.
func (sec *LocalLLMUISection) ApplyToConfig(cfg *config.Config) {
	if sec == nil || cfg == nil {
		return
	}
	cfg.LocalLLM.Enabled = sec.Enabled.Get()
	cfg.LocalLLM.RuntimeMode = config.LocalRuntimeMode(strings.TrimSpace(sec.RuntimeMode.Get()))
	cfg.LocalLLM.ActiveModelID = strings.TrimSpace(sec.ActiveModelID.Get())
	if sec.OllamaModel != nil {
		cfg.LocalLLM.OllamaModel = strings.TrimSpace(sec.OllamaModel.Get())
	}
	if sec.LMStudioModel != nil {
		cfg.LocalLLM.LMStudioModel = strings.TrimSpace(sec.LMStudioModel.Get())
	}
	cfg.LocalLLM.CustomGGUFPath = strings.TrimSpace(sec.CustomGGUFPath.Get())
	cfg.LocalLLM.CustomMMProjPath = strings.TrimSpace(sec.CustomMMProjPath.Get())
	cfg.LocalLLM.Accelerator = config.LocalAccelerator(strings.TrimSpace(sec.Accelerator.Get()))
	cfg.LocalLLM.MirrorEnabled = sec.MirrorEnabled.Get()
	if sec.Port >= 1024 && sec.Port <= 65535 {
		cfg.LocalLLM.Port = sec.Port
	}
	if sec.ContextSize >= 1024 && sec.ContextSize <= 131072 {
		cfg.LocalLLM.ContextSize = sec.ContextSize
	}
}

// EffectiveMode returns the normalized active local runtime mode (embedded / ollama / lmstudio).
func (sec *LocalLLMUISection) EffectiveMode() config.LocalRuntimeMode {
	if sec == nil || sec.RuntimeMode == nil {
		return config.LocalRuntimeEmbedded
	}
	switch config.LocalRuntimeMode(strings.TrimSpace(sec.RuntimeMode.Get())) {
	case config.LocalRuntimeOllama:
		return config.LocalRuntimeOllama
	case config.LocalRuntimeLMStudio:
		return config.LocalRuntimeLMStudio
	default:
		return config.LocalRuntimeEmbedded
	}
}

// ResolvedEndpointAndModel resolves the loopback BaseURL, effective model ID, and live reachability
// for the requested local runtime mode without mutating any signals (safe during render and clicks).
func (sec *LocalLLMUISection) ResolvedEndpointAndModel(mode config.LocalRuntimeMode) (baseURL, model string, online bool) {
	if sec == nil {
		switch mode {
		case config.LocalRuntimeOllama:
			return "http://127.0.0.1:11434/v1", config.DefaultOllamaVisionModel, false
		case config.LocalRuntimeLMStudio:
			return "http://127.0.0.1:1234/v1", config.DefaultOllamaVisionModel, false
		default:
			return "http://127.0.0.1:18492/v1", config.DefaultOllamaVisionModel, false
		}
	}
	snap := sec.Snapshot()
	switch mode {
	case config.LocalRuntimeOllama:
		baseURL = "http://127.0.0.1:11434/v1"
		online = snap.OllamaReachable
		if sec.OllamaModel != nil {
			model = strings.TrimSpace(sec.OllamaModel.Get())
		}
		if model == "" && len(snap.OllamaModels) > 0 {
			model = strings.TrimSpace(snap.OllamaModels[0])
		}
		return baseURL, model, online
	case config.LocalRuntimeLMStudio:
		baseURL = "http://127.0.0.1:1234/v1"
		online = snap.LMStudioReachable
		if sec.LMStudioModel != nil {
			model = strings.TrimSpace(sec.LMStudioModel.Get())
		}
		if model == "" && len(snap.LMStudioModels) > 0 {
			model = strings.TrimSpace(snap.LMStudioModels[0])
		}
		return baseURL, model, online
	default:
		port := sec.Port
		if port < 1024 || port > 65535 {
			port = config.DefaultEmbeddedLocalPort
		}
		baseURL = "http://127.0.0.1:" + itoaPort(port) + "/v1"
		if snap.Running && strings.TrimSpace(snap.LoopbackBaseURL) != "" {
			baseURL = strings.TrimRight(strings.TrimSpace(snap.LoopbackBaseURL), "/")
		}
		online = snap.Running
		if snap.Running && strings.TrimSpace(snap.ServedAlias) != "" {
			model = strings.TrimSpace(snap.ServedAlias)
		} else if spec, ok := config.LookupLocalModel(strings.TrimSpace(sec.ActiveModelID.Get())); ok {
			model = spec.ServedModelName
		} else {
			model = config.DefaultOllamaVisionModel
		}
		return baseURL, model, online
	}
}

func itoaPort(p int) string {
	if p <= 0 {
		return "18492"
	}
	var buf [12]byte
	i := len(buf)
	for p > 0 {
		i--
		buf[i] = byte('0' + p%10)
		p /= 10
	}
	return string(buf[i:])
}

// normalizeClosedLocalErrorCode extracts a safe closed local_llm_err:* code from raw so that
// StatusMessage NEVER stores presigned URLs, paths, stderr, OR already-translated text (fixing
// Pi P1-1 / ZCode P1-1 double-localization!). Render layers call localizeLocalLLMError ONCE.
func normalizeClosedLocalErrorCode(raw string) string {
	s := strings.TrimSpace(raw)
	if s == "" {
		return ""
	}
	low := strings.ToLower(s)
	switch {
	case strings.Contains(low, "local_llm_err:canceled") || strings.Contains(low, "context canceled"):
		return "local_llm_err:canceled"
	case strings.Contains(low, "local_llm_err:disallowed_host") || strings.Contains(low, "disallowed download host"):
		return "local_llm_err:disallowed_host"
	case strings.Contains(low, "local_llm_err:too_many_redirects"):
		return "local_llm_err:too_many_redirects"
	case strings.Contains(low, "local_llm_err:sha256_required"):
		return "local_llm_err:sha256_required"
	case strings.Contains(low, "local_llm_err:sha256_mismatch") || strings.Contains(low, "sha-256 mismatch"):
		return "local_llm_err:sha256_mismatch"
	case strings.Contains(low, "local_llm_err:http_status:"):
		return "local_llm_err:http_status"
	case strings.Contains(low, "local_llm_err:network_timeout") || strings.Contains(low, "deadline exceeded"):
		return "local_llm_err:network_timeout"
	case strings.Contains(low, "local_llm_err:network_unreachable"):
		return "local_llm_err:network_unreachable"
	case strings.Contains(low, "local_llm_err:symlink_blocked"):
		return "local_llm_err:symlink_blocked"
	case strings.Contains(low, "local_llm_err:disk_io"):
		return "local_llm_err:disk_io"
	case strings.Contains(low, "local_llm_err:unsupported_platform"):
		return "local_llm_err:unsupported_platform"
	case strings.Contains(low, "local_llm_err:runtime_missing"):
		return "local_llm_err:runtime_missing"
	case strings.Contains(low, "local_llm_err:model_missing") || strings.Contains(low, "local_llm_err:unknown_model"):
		return "local_llm_err:model_missing"
	case strings.Contains(low, "local_llm_err:invalid_gguf_path"):
		return "local_llm_err:invalid_gguf_path"
	case strings.Contains(low, "local_llm_err:port_unavailable"):
		return "local_llm_err:port_unavailable"
	case strings.Contains(low, "local_llm_err:invalid_accelerator") ||
		strings.Contains(low, "local_llm_err:process_start_failed") ||
		strings.Contains(low, "local_llm_err:process_exited") ||
		strings.Contains(low, "local_llm_err:health_timeout") ||
		strings.Contains(low, "local_llm_err:token_persist_failed"):
		return "local_llm_err:process_start_failed"
	case strings.Contains(low, "local_llm_err:download_in_progress"):
		return "local_llm_err:download_in_progress"
	case strings.Contains(low, "local_llm_err:manager_closed"):
		return "local_llm_err:manager_closed"
	default:
		return "local_llm_err:internal"
	}
}

// localizeLocalLLMError translates closed local_llm_err:* codes (or any unexpected error) into a
// crisp single-line localized message. Strictly refuses to echo raw URLs, query parameters, paths,
// or child stderr into the UI (Codex P1-6). Call ONLY ONCE at render time!
func localizeLocalLLMError(lang Language, raw string) string {
	switch normalizeClosedLocalErrorCode(raw) {
	case "", "local_llm_err:canceled":
		return ""
	case "local_llm_err:disallowed_host":
		return v050Label(lang, "local_err_disallowed_host")
	case "local_llm_err:too_many_redirects":
		return v050Label(lang, "local_err_redirects")
	case "local_llm_err:sha256_required", "local_llm_err:sha256_mismatch":
		return v050Label(lang, "local_err_sha256")
	case "local_llm_err:http_status":
		return v050Label(lang, "local_err_http")
	case "local_llm_err:network_timeout":
		return v050Label(lang, "local_err_timeout")
	case "local_llm_err:network_unreachable":
		return v050Label(lang, "local_err_network")
	case "local_llm_err:symlink_blocked":
		return v050Label(lang, "local_err_symlink")
	case "local_llm_err:disk_io":
		return v050Label(lang, "local_err_disk")
	case "local_llm_err:unsupported_platform":
		return v050Label(lang, "local_intel_mac_hint")
	case "local_llm_err:runtime_missing":
		return v050Label(lang, "local_err_runtime_missing")
	case "local_llm_err:model_missing":
		return v050Label(lang, "local_err_model_missing")
	case "local_llm_err:invalid_gguf_path":
		return v050Label(lang, "local_err_gguf_path")
	case "local_llm_err:port_unavailable":
		return v050Label(lang, "local_err_port")
	case "local_llm_err:process_start_failed":
		return v050Label(lang, "local_err_start_failed")
	case "local_llm_err:download_in_progress":
		return v050Label(lang, "local_err_download_busy")
	default:
		return v050Label(lang, "local_err_generic")
	}
}

// Snapshot returns the current non-nil LocalLLMSnapshot.
func (sec *LocalLLMUISection) Snapshot() LocalLLMSnapshot {
	if sec == nil || sec.Status == nil {
		return LocalLLMSnapshot{PackageFlavor: "thin"}
	}
	if p := sec.Status.Get(); p != nil {
		return *p
	}
	return LocalLLMSnapshot{PackageFlavor: "thin"}
}

// NextSnapshotGen allocates a monotonic snapshot generation token before launching an async probe.
func (sec *LocalLLMUISection) NextSnapshotGen() uint64 {
	if sec == nil {
		return 0
	}
	return sec.snapGen.Add(1)
}

// SetSnapshot atomically advances snapGen and publishes a copy of snap on the UI thread.
func (sec *LocalLLMUISection) SetSnapshot(snap LocalLLMSnapshot) {
	if sec == nil || sec.Status == nil {
		return
	}
	sec.snapGen.Add(1)
	cp := snap
	sec.Status.Set(&cp)
}

// SetSnapshotIfLatest publishes snap on the UI thread ONLY if gen matches the latest issued probe,
// preventing slower stale probes from overwriting fresher snapshots (ZCode P1-2).
func (sec *LocalLLMUISection) SetSnapshotIfLatest(gen uint64, snap LocalLLMSnapshot) bool {
	if sec == nil || sec.Status == nil {
		return false
	}
	if gen != 0 && sec.snapGen.Load() != gen {
		return false
	}
	cp := snap
	sec.Status.Set(&cp)
	return true
}

// StopPolling cancels any active live-download status polling goroutine cleanly (e.g. on Settings hide/close).
func (sec *LocalLLMUISection) StopPolling() {
	if sec == nil {
		return
	}
	sec.pollMu.Lock()
	cancel := sec.pollCancel
	sec.pollCancel = nil
	sec.pollMu.Unlock()
	if cancel != nil {
		cancel()
	}
}

// StartDownloadPolling polls OnRefreshStatus every 500ms while a download is active so the UI
// displays live 0%..100% progress and exits automatically once the download finishes or cancels.
func (sec *LocalLLMUISection) StartDownloadPolling(post func(func())) {
	if sec == nil || sec.OnRefreshStatus == nil || post == nil {
		return
	}
	sec.StopPolling()
	pollCtx, cancel := context.WithCancel(context.Background())
	sec.pollMu.Lock()
	sec.pollCancel = cancel
	sec.pollMu.Unlock()

	go func() {
		defer func() {
			cancel()
			sec.pollMu.Lock()
			if sec.pollCancel != nil {
				sec.pollCancel = nil
			}
			sec.pollMu.Unlock()
		}()
		ticker := time.NewTicker(500 * time.Millisecond)
		defer ticker.Stop()
		for {
			select {
			case <-pollCtx.Done():
				return
			case <-ticker.C:
				gen := sec.NextSnapshotGen()
				reqCtx, reqCancel := context.WithTimeout(pollCtx, 3*time.Second)
				next, err := sec.OnRefreshStatus(reqCtx)
				reqCancel()
				if err != nil {
					if pollCtx.Err() != nil {
						return
					}
					continue
				}
				done := next.DownloadingID == ""
				post(func() {
					prev := sec.Snapshot()
					next.OllamaReachable = prev.OllamaReachable
					next.OllamaModels = prev.OllamaModels
					next.LMStudioReachable = prev.LMStudioReachable
					next.LMStudioModels = prev.LMStudioModels
					sec.SetSnapshotIfLatest(gen, next)
					if next.ErrorText != "" {
						sec.StatusError.Set(true)
						sec.StatusMessage.Set(normalizeClosedLocalErrorCode(next.ErrorText))
					} else if done {
						sec.StatusError.Set(false)
						sec.StatusMessage.Set("")
					}
				})
				if done {
					return
				}
			}
		}
	}()
}

// ProbeExternalLocalServers performs fast, pure-Go loopback-only HTTP discovery of local Ollama
// (127.0.0.1:11434) and LM Studio (127.0.0.1:1234) servers with zero os/exec calls.
func ProbeExternalLocalServers(ctx context.Context) (ollamaOK bool, ollamaModels []string, lmOK bool, lmModels []string) {
	c := &http.Client{Timeout: 800 * time.Millisecond}
	ollamaOK, ollamaModels = probeOllamaLoopback(ctx, c)
	lmOK, lmModels = probeLMStudioLoopback(ctx, c)
	return ollamaOK, ollamaModels, lmOK, lmModels
}

func probeOllamaLoopback(ctx context.Context, c *http.Client) (bool, []string) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, "http://127.0.0.1:11434/api/tags", nil)
	if err != nil {
		return false, nil
	}
	resp, err := c.Do(req)
	if err != nil {
		return false, nil
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return false, nil
	}
	var parsed struct {
		Models []struct {
			Name string `json:"name"`
		} `json:"models"`
	}
	if json.NewDecoder(resp.Body).Decode(&parsed) != nil {
		return false, nil
	}
	var models []string
	for _, m := range parsed.Models {
		if name := strings.TrimSpace(m.Name); name != "" {
			models = append(models, name)
		}
	}
	return true, models
}

func probeLMStudioLoopback(ctx context.Context, c *http.Client) (bool, []string) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, "http://127.0.0.1:1234/v1/models", nil)
	if err != nil {
		return false, nil
	}
	resp, err := c.Do(req)
	if err != nil {
		return false, nil
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return false, nil
	}
	var parsed struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if json.NewDecoder(resp.Body).Decode(&parsed) != nil {
		return false, nil
	}
	var models []string
	for _, m := range parsed.Data {
		if id := strings.TrimSpace(m.ID); id != "" {
			models = append(models, id)
		}
	}
	return true, models
}
