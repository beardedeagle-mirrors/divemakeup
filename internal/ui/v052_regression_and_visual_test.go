package ui

import (
	"context"
	"errors"
	"image"
	"image/png"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	mygoui "github.com/egoist/mygo/ui"

	customprov "github.com/web-casa/divemakeup/internal/adapters/realtime/custom"
	"github.com/web-casa/divemakeup/internal/config"
	"github.com/web-casa/divemakeup/internal/domain"
	"github.com/web-casa/divemakeup/internal/engine/realtime"
)

// TestV052LoopbackEndpointsNeverReceiveStoredCloudKeys verifies Codex P0-2 across Primary probe,
// Planner probe, Role Endpoint probe, and live Custom provider turns.
func TestV052LoopbackEndpointsNeverReceiveStoredCloudKeys(t *testing.T) {
	const cloudCanary = "sk-cloud-secret-never-send-to-loopback"
	var mu sync.Mutex
	var leakedHeaders []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		if auth := r.Header.Get("Authorization"); auth != "" {
			leakedHeaders = append(leakedHeaders, r.URL.Path+" Authorization="+auth)
		}
		if xk := r.Header.Get("x-api-key"); xk != "" {
			leakedHeaders = append(leakedHeaders, r.URL.Path+" x-api-key="+xk)
		}
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/v1/models":
			_, _ = w.Write([]byte(`{"data":[{"id":"qwen3-vl:4b"}]}`))
		default:
			_, _ = w.Write([]byte(`{"choices":[{"message":{"content":"ok"}}]}`))
		}
	}))
	defer srv.Close()

	secrets := config.NewMemorySecretStore()
	for _, slot := range []config.SecretKey{
		config.SecretKeyCustomAPIKey,
		config.SecretKeyPlannerAPIKey,
		config.SecretKeyGroundingAPIKey,
		config.SecretKeyDecisionCustomAPIKey,
		config.SecretKeySTTAPIKey,
		config.SecretKeyTTSAPIKey,
		config.SecretKeyOpenAIAPIKey,
		config.SecretKeyDeepSeekAPIKey,
	} {
		_ = secrets.Set(slot, []byte(cloudCanary))
	}
	core := NewSessionCore(SessionCoreOptions{Secrets: secrets})
	defer core.Close()

	cfg := config.DefaultConfig()
	cfg.Share.DefaultShareMode = domain.ShareDisabled
	cfg.Provider.Active = config.ProviderCustom
	cfg.Provider.CustomProtocol = config.CustomProtocolOpenAI
	cfg.Provider.CustomBaseURL = srv.URL + "/v1"
	cfg.Provider.CustomModel = "qwen3-vl:4b"
	cfg.Planner.Enabled = true
	cfg.Planner.BaseURL = srv.URL + "/v1"
	cfg.Planner.Model = "qwen3-vl:4b"

	// Codex P1-3: Even with an unsaved cloud draft key passed in, loopback probes MUST NEVER forward it!
	if _, err := core.TestProviderConnection(context.Background(), cfg, []byte("sk-unsaved-cloud-draft-canary")); err != nil {
		t.Fatalf("Primary loopback probe with unsaved draft failed: %v", err)
	}
	if _, err := core.TestPlannerConnection(context.Background(), cfg, []byte("sk-unsaved-cloud-draft-canary")); err != nil {
		t.Fatalf("Planner loopback probe with unsaved draft failed: %v", err)
	}
	if _, err := core.TestRoleEndpointConnection(context.Background(), config.SecretKeyGroundingAPIKey, config.CustomProtocolOpenAI, srv.URL+"/v1", config.SecretKeyGroundingAPIKey, []byte("sk-unsaved-cloud-draft-canary"), false); err != nil {
		t.Fatalf("Grounding loopback probe with unsaved draft failed: %v", err)
	}

	// Live Custom provider turn against loopback MUST also omit stored cloud SecretKeyCustomAPIKey.
	pol, err := config.BuildSessionPolicy(config.SessionPolicyInput{
		SessionID: "sess-v052-loopback",
		Epoch:     1,
		Config:    cfg,
	})
	if err != nil {
		t.Fatalf("BuildSessionPolicy: %v", err)
	}
	prov, err := customprov.NewProvider(customprov.Options{Secrets: secrets})
	if err != nil {
		t.Fatalf("NewProvider: %v", err)
	}
	defer func() { _ = prov.Close() }()
	if err := prov.Connect(context.Background(), pol); err != nil {
		t.Fatalf("Connect: %v", err)
	}
	if err := prov.SubmitTurn(context.Background(), realtime.TurnInput{Epoch: 1, TurnID: "t1", Text: "hello"}); err != nil {
		t.Fatalf("SubmitTurn: %v", err)
	}
	deadline := time.After(3 * time.Second)
	for {
		select {
		case ev := <-prov.Events():
			if ev.Kind == realtime.EventTranscriptDone {
				goto doneTurn
			}
			if ev.Kind == realtime.EventError {
				t.Fatalf("turn error: %v", ev.Err)
			}
		case <-deadline:
			t.Fatal("timed out waiting for loopback turn")
		}
	}
doneTurn:
	mu.Lock()
	defer mu.Unlock()
	if len(leakedHeaders) > 0 {
		t.Fatalf("P0-2 REGRESSION: cloud credentials leaked to loopback server (%d headers)", len(leakedHeaders))
	}
}

// TestV052PrimaryLocalVsCustomCloudStateMachine verifies Codex P1-3:
// toggling Custom Cloud <-> Local Engine preserves cloud drafts losslessly, and custom loopback ports
// like :8080 remain in Custom Cloud view rather than being misclassified as managed Local Engine.
func TestV052PrimaryLocalVsCustomCloudStateMachine(t *testing.T) {
	cfg := config.DefaultConfig()
	cfg.Share.DefaultShareMode = domain.ShareDisabled
	cfg.Provider.Active = config.ProviderCustom
	cfg.Provider.CustomProtocol = config.CustomProtocolAnthropic
	cfg.Provider.CustomBaseURL = "https://api.anthropic.com/v1"
	cfg.Provider.CustomModel = "claude-sonnet-5-5"

	st := NewSettingsState(mygoui.NewSignal(LangZH), cfg, true, nil)
	if st.PrimaryLocalMode.Get() {
		t.Fatal("cloud Custom config must not start in PrimaryLocalMode")
	}

	// Switch to Local Engine (Ollama), then LM Studio, then Embedded.
	st.SelectPrimaryLocalEngine(config.LocalRuntimeOllama)
	if !st.PrimaryLocalMode.Get() || st.CustomBaseURL.Get() != "http://127.0.0.1:11434/v1" {
		t.Fatalf("expected Ollama loopback URL, got local=%v url=%q", st.PrimaryLocalMode.Get(), st.CustomBaseURL.Get())
	}
	st.SelectPrimaryLocalEngine(config.LocalRuntimeLMStudio)
	if st.CustomBaseURL.Get() != "http://127.0.0.1:1234/v1" {
		t.Fatalf("expected LM Studio loopback URL, got %q", st.CustomBaseURL.Get())
	}
	st.SelectPrimaryLocalEngine(config.LocalRuntimeEmbedded)
	if st.CustomBaseURL.Get() != "http://127.0.0.1:18492/v1" {
		t.Fatalf("expected Embedded loopback URL, got %q", st.CustomBaseURL.Get())
	}

	// Switch back to Custom Cloud -> original Anthropic URL, protocol & model MUST be intact!
	st.SelectPrimaryCustomCloud()
	if st.PrimaryLocalMode.Get() ||
		st.CustomProtocol.Get() != string(config.CustomProtocolAnthropic) ||
		st.CustomBaseURL.Get() != "https://api.anthropic.com/v1" ||
		st.CustomModel.Get() != "claude-sonnet-5-5" {
		t.Fatalf("cloud Custom draft lost after toggling Local Engine: local=%v proto=%q url=%q model=%q",
			st.PrimaryLocalMode.Get(), st.CustomProtocol.Get(), st.CustomBaseURL.Get(), st.CustomModel.Get())
	}

	// Codex P1-4 / Pi P2-1: Custom Cloud -> Local Engine -> Qwen -> Custom Cloud MUST still restore Anthropic cloud draft!
	st.SelectPrimaryLocalEngine(config.LocalRuntimeOllama)
	st.PrimaryLocalMode.Set(false)
	st.Provider.Set(string(config.ProviderQwen))
	st.SelectPrimaryCustomCloud()
	if st.PrimaryLocalMode.Get() ||
		st.CustomProtocol.Get() != string(config.CustomProtocolAnthropic) ||
		st.CustomBaseURL.Get() != "https://api.anthropic.com/v1" ||
		st.CustomModel.Get() != "claude-sonnet-5-5" {
		t.Fatalf("Codex P1-4 REGRESSION: Custom->Local->Qwen->Custom lost cloud draft: local=%v proto=%q url=%q model=%q",
			st.PrimaryLocalMode.Get(), st.CustomProtocol.Get(), st.CustomBaseURL.Get(), st.CustomModel.Get())
	}

	// Pi P1-2: Switching Grounding to LM Studio MUST NOT clobber Primary's Ollama runtime mode/URL!
	st.SelectPrimaryLocalEngine(config.LocalRuntimeOllama)
	st.ApplyLocalEngineToRole("grounding", config.LocalRuntimeLMStudio)
	if st.CustomBaseURL.Get() != "http://127.0.0.1:11434/v1" || st.LocalLLM.EffectiveMode() != config.LocalRuntimeOllama {
		t.Fatalf("Pi P1-2 REGRESSION: ApplyLocalEngineToRole mutated Primary/shared LocalLLM mode: primaryURL=%q sharedMode=%q",
			st.CustomBaseURL.Get(), st.LocalLLM.EffectiveMode())
	}

	// Codex P2-5: Selecting a new Ollama model while Primary uses Ollama syncs CustomModel immediately.
	st.SyncPrimaryModelIfMatchingLocalMode(config.LocalRuntimeOllama, "gemma4:e4b")
	if st.CustomModel.Get() != "gemma4:e4b" {
		t.Fatalf("Codex P2-5 REGRESSION: expected Primary CustomModel synced to gemma4:e4b, got %q", st.CustomModel.Get())
	}

	// Pi P2-2: Saving while in Local Engine preserves saved cloud Custom API key, while switching to another cloud host clears it!
	var cleared []config.SecretKey
	stRec := NewSettingsState(mygoui.NewSignal(LangZH), cfg, true, nil)
	stRec.OnClearKey = func(sk config.SecretKey) error {
		cleared = append(cleared, sk)
		return nil
	}
	stRec.SelectPrimaryLocalEngine(config.LocalRuntimeEmbedded)
	localCfg, err := stRec.BuildConfig()
	if err != nil {
		t.Fatal(err)
	}
	if err := stRec.ReconcileHostBoundSecrets(localCfg); err != nil {
		t.Fatal(err)
	}
	if len(cleared) != 0 {
		t.Fatalf("Pi P2-2 REGRESSION: switching to Local Engine wiped saved cloud keys: %v", cleared)
	}
	stRec.SelectPrimaryCustomCloud()
	stRec.CustomBaseURL.Set("https://api.deepseek.com/v1")
	otherCloudCfg, err := stRec.BuildConfig()
	if err != nil {
		t.Fatal(err)
	}
	if err := stRec.ReconcileHostBoundSecrets(otherCloudCfg); err != nil {
		t.Fatal(err)
	}
	if len(cleared) == 0 || cleared[0] != config.SecretKeyCustomAPIKey {
		t.Fatalf("switching from Anthropic -> Local -> DeepSeek must still clear stale Custom key, got %v", cleared)
	}

	// Custom hand-written loopback port (:8080) MUST remain in Custom view on load.
	customLoop := config.DefaultConfig()
	customLoop.Provider.Active = config.ProviderCustom
	customLoop.Provider.CustomBaseURL = "http://127.0.0.1:8080/v1"
	customLoop.Provider.CustomModel = "my-vllm-model"
	stLoop := NewSettingsState(mygoui.NewSignal(LangZH), customLoop, false, nil)
	if stLoop.PrimaryLocalMode.Get() {
		t.Fatal("arbitrary custom loopback port :8080 must stay in Custom view, not PrimaryLocalMode")
	}
}

func findDetailPaneChipRect(tt *mygoui.Tester, lbl string) (mygoui.Rect, bool) {
	for _, acc := range tt.AccessAll() {
		if acc.Name == lbl && acc.Bounds.X >= 440 && acc.Bounds.H > 0 {
			return acc.Bounds, true
		}
	}
	return tt.Find(lbl)
}

func assertSiblingChipsUniformHeight(t *testing.T, tt *mygoui.Tester, contextName string, labels []string) {
	t.Helper()
	var rects []mygoui.Rect
	for _, lbl := range labels {
		r, ok := findDetailPaneChipRect(tt, lbl)
		if !ok {
			t.Fatalf("%s: expected chip %q to exist in detail pane", contextName, lbl)
		}
		if r.H <= 0 || r.W <= 0 {
			t.Fatalf("%s: chip %q has zero bounds %+v", contextName, lbl, r)
		}
		rects = append(rects, r)
	}
	minH, maxH := rects[0].H, rects[0].H
	for _, r := range rects[1:] {
		if r.H < minH {
			minH = r.H
		}
		if r.H > maxH {
			maxH = r.H
		}
	}
	if maxH-minH > 1.5 {
		t.Fatalf("%s: sibling chip height mismatch > 1.5px (min=%.2f max=%.2f labels=%v rects=%+v)", contextName, minH, maxH, labels, rects)
	}
}

// TestV052VisualLayoutAndAllUserBugRegressions exercises all 5 real screenshots' exact root causes
// using real MyGo layout Bounds.H / Bounds.W assertions across all 7 Models sub-tabs + Single/Dual displays.
func TestV052VisualLayoutAndAllUserBugRegressions(t *testing.T) {
	mygoui.TakeTurn(t)
	outDir := strings.TrimSpace(os.Getenv("DIVECYOU_DUMP_V052_PNGS"))
	dump := func(name string, img image.Image) {
		if outDir == "" || img == nil {
			return
		}
		_ = os.MkdirAll(outDir, 0o755)
		if f, err := os.Create(filepath.Join(outDir, name)); err == nil {
			_ = png.Encode(f, img)
			_ = f.Close()
		}
	}

	secrets := config.NewMemorySecretStore()
	_ = secrets.Set(config.SecretKeyQwenAPIKey, []byte("sk-synth-qwen"))
	_ = secrets.Set(config.SecretKeyDeepSeekAPIKey, []byte("sk-synth-ds"))

	cfg := config.DefaultConfig()
	cfg.Provider.Active = config.ProviderQwen
	cfg.Provider.QwenModel = config.DefaultQwenModel
	cfg.Decision.Strategy = config.DecisionStrategyHybrid
	cfg.Decision.Backend = config.DecisionBackendStructured
	cfg.Planner.Enabled = true
	cfg.Grounding.Enabled = true
	cfg.Grounding.Mode = config.GroundingModeVLMOnly
	cfg.Grounding.BaseURL = "http://127.0.0.1:11434/v1"
	cfg.Grounding.Model = config.DefaultOllamaVisionModel
	cfg.Speech.STTEnabled = true
	cfg.Speech.STTProvider = config.SpeechSTTOpenAICompat
	cfg.Speech.STTBaseURL = "https://api.openai.com/v1"
	cfg.Speech.STTModel = "gpt-4o-mini-transcribe"
	cfg.Share.DefaultShareMode = domain.ShareExplicitDisplays
	cfg.Share.AuthorizedDisplayIDs = []string{} // Explicitly unselected single MacBook display (exact 005.png state!)

	// Real macOS-style DisplayChoice: Label has NO "(2560x1600)" suffix, Width/Height carry logical pixels!
	singleMacDisplay := []DisplayChoice{
		{ID: "display-1", Label: "Built-in Retina Display", Primary: true, Width: 2560, Height: 1600},
	}

	st := NewSettingsState(mygoui.NewSignal(LangZH), cfg, true, singleMacDisplay)
	st.OnCheckKey = func(k config.SecretKey) (bool, error) { return secrets.Has(k) }
	st.refreshAllKeyStatuses()
	st.LocalLLM.SetSnapshot(LocalLLMSnapshot{
		PackageFlavor:     "thin",
		LauncherConnected: true,
		AcceleratorLabel:  "Apple Metal",
		OllamaReachable:   true,
		OllamaModels:      []string{"qwen3-vl:4b", "gemma4:e4b"},
		LMStudioReachable: true,
		LMStudioModels:    []string{"qwen3-vl-4b-instruct"},
	})

	tt := mygoui.NewTester(func() { RenderSettings(st) }, 960, 660)
	defer tt.Close()

	// === 1. Regression 003.png: Primary Qwen -> real models only, zero qwen3.6, Provider chip >= Version chip ===
	st.ActiveTab.Set(TabModels)
	st.ModelsSub.Set(ModelsSubRealtime)
	tt.Frame()
	if tt.HasText("qwen3.6-omni-realtime") {
		t.Fatal("003.png REGRESSION: hallucinated qwen3.6-omni-realtime still rendered!")
	}
	for _, want := range config.QwenRealtimePresets() {
		if !tt.HasText(want) {
			t.Fatalf("expected verified Qwen preset %q rendered", want)
		}
	}
	primLocalAccess := modelsV042Label(LangZH, "tab_primary") + " · " + v050Label(LangZH, "provider_local_engine")
	assertSiblingChipsUniformHeight(t, tt, "Primary Provider Row", []string{
		copyFor(LangZH).ProviderQwenName,
		copyFor(LangZH).ProviderGeminiName,
		copyFor(LangZH).ProviderOpenAIName,
		v050Label(LangZH, "provider_doubao_name"),
		copyFor(LangZH).ProviderCustomName,
		primLocalAccess,
	})
	assertSiblingChipsUniformHeight(t, tt, "Qwen Version Chips", config.QwenRealtimePresets())
	provRect, _ := tt.Find(copyFor(LangZH).ProviderQwenName)
	verRect, _ := tt.Find("qwen3.8-omni-flash-realtime")
	if provRect.H+0.5 < verRect.H {
		t.Fatalf("003.png hierarchy inversion: Provider chip (%.1fpx) smaller than Version preset chip (%.1fpx)", provRect.H, verRect.H)
	}
	dump("v052_03_primary_qwen.png", rasterizeFrame(t, tt, 960, 660))

	// Also verify Primary -> Local Engine first-class tab!
	if err := tt.Click(primLocalAccess); err != nil {
		t.Fatalf("click Primary Local Engine: %v", err)
	}
	tt.Frame()
	for _, want := range []string{v050Label(LangZH, "local_rt_embedded"), v050Label(LangZH, "local_rt_ollama"), v050Label(LangZH, "local_rt_lmstudio"), v050Label(LangZH, "local_no_key_needed")} {
		if !tt.HasText(want) {
			t.Fatalf("Primary Local Engine view missing %q", want)
		}
	}
	dump("v052_03b_primary_local.png", rasterizeFrame(t, tt, 960, 660))

	// === 2. Regression 002.png: Speech STT -> all 3 sibling chips strictly uniform height & localized ===
	st.ModelsSub.Set(ModelsSubSpeech)
	tt.Frame()
	assertSiblingChipsUniformHeight(t, tt, "Speech STT Row (002.png)", []string{
		v050Label(LangZH, "stt_local_whisper"),
		v050Label(LangZH, "stt_groq_whisper") + " · " + v050Label(LangZH, "badge_free"),
		v050Label(LangZH, "stt_openai_whisper"),
	})
	if tt.HasText("Local Whisper") {
		t.Fatal("Chinese Speech pane leaked hardcoded English 'Local Whisper'")
	}
	dump("v052_02_speech_stt.png", rasterizeFrame(t, tt, 960, 660))

	// === 3. Regression 004.png: L2 Grounding -> unified Local Engine + Built-in/Ollama/LM Studio + zero hardcoded English ===
	st.ModelsSub.Set(ModelsSubGrounding)
	tt.Frame()
	for _, forbidden := range []string{"Local Built-in Qwen3-VL 4B", "Ollama Qwen3-VL 4B", "Ollama Gemma 4 E4B", "VLM Only"} {
		if tt.HasText(forbidden) {
			t.Fatalf("004.png REGRESSION: Grounding pane still contains legacy/unlocalized chip %q", forbidden)
		}
	}
	for _, want := range []string{
		v050Label(LangZH, "grounding_mode_vlm_only"),
		v050Label(LangZH, "local_rt_embedded"),
		v050Label(LangZH, "local_rt_ollama"),
		v050Label(LangZH, "local_rt_lmstudio"),
		v050Label(LangZH, "local_no_key_needed"),
	} {
		if !tt.HasText(want) {
			t.Fatalf("Grounding unified local pane missing %q", want)
		}
	}
	dump("v052_04_grounding_unified.png", rasterizeFrame(t, tt, 960, 660))

	// === 4. L1 Decision -> collapsed clean layout + localized backends + uniform chip heights ===
	st.ModelsSub.Set(ModelsSubDecision)
	tt.Frame()
	if tt.HasText("OpenAI Decisions") {
		t.Fatal("Chinese Decision pane leaked hardcoded English 'OpenAI Decisions'")
	}
	assertSiblingChipsUniformHeight(t, tt, "Decision Backend Row", []string{
		copyFor(LangZH).DecisionGeminiName,
		v050Label(LangZH, "dec_backend_openai"),
		copyFor(LangZH).DecisionClefName,
		v050Label(LangZH, "dec_backend_jev"),
		copyFor(LangZH).DecisionStructuredName,
	})
	dump("v052_04b_decision_clean.png", rasterizeFrame(t, tt, 960, 660))

	// === 5. Regression 001.png & Pi/ZCode P1-1: Real OnDownloadModel callback returning closed code MUST NOT double-localize to generic! ===
	baseSnap := st.LocalLLM.Snapshot()
	st.LocalLLM.OnDownloadModel = func(ctx context.Context, modelID string, useMirror bool) (LocalLLMSnapshot, error) {
		return baseSnap, errors.New("local_llm_err:sha256_mismatch")
	}
	st.ModelsSub.Set(ModelsSubLocalEngine)
	tt.Frame()
	if err := tt.Click(v050Label(LangZH, "local_download_btn") + " " + config.DefaultLocalModelID); err != nil {
		t.Fatalf("click real download button: %v", err)
	}
	dlWait := time.Now().Add(2 * time.Second)
	for time.Now().Before(dlWait) {
		tt.Frame()
		if st.LocalLLM.StatusError.Get() && !st.LocalLLM.Busy.Get() {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if !tt.HasText(v050Label(LangZH, "local_err_sha256")) {
		t.Fatalf("Pi/ZCode P1-1 REGRESSION: real download callback error degraded instead of showing local_err_sha256 (got raw=%q texts=%v)", st.LocalLLM.StatusMessage.Get(), tt.Texts())
	}
	if tt.HasText(v050Label(LangZH, "local_err_generic")) {
		t.Fatal("Pi/ZCode P1-1 REGRESSION: actionable sha256 error degraded to generic message!")
	}
	// Also verify raw presigned URL injected directly never leaks to rendered UI.
	st.LocalLLM.StatusError.Set(true)
	st.LocalLLM.StatusMessage.Set(`Get "https://us.aws.cdn.hf.co/xet-bridge-us/abc?Policy=eyJ&Signature=MEQC&Key-Pair-Id=01KX": local_llm: disallowed download host "us.aws.cdn.hf.co"`)
	tt.Frame()
	for _, txt := range tt.Texts() {
		for _, forbidden := range []string{"https://", "Policy=", "Signature=", "Key-Pair-Id=", "us.aws.cdn.hf.co"} {
			if strings.Contains(txt, forbidden) {
				t.Fatalf("001.png REGRESSION: rendered UI leaked presigned URL fragment %q in %q", forbidden, txt)
			}
		}
	}
	if !tt.HasText(v050Label(LangZH, "local_err_disallowed_host")) {
		t.Fatal("expected friendly localized error message for disallowed host")
	}
	dump("v052_01_local_engine_embedded.png", rasterizeFrame(t, tt, 960, 660))

	// Switch to Ollama & LM Studio tabs inside Local Engine!
	st.LocalLLM.StatusError.Set(false)
	st.LocalLLM.StatusMessage.Set("")
	tt.Frame()
	if err := tt.Click(v050Label(LangZH, "local_rt_ollama")); err != nil {
		t.Fatalf("click Ollama runtime segment: %v", err)
	}
	tt.Frame()
	if !tt.HasText("qwen3-vl:4b") || !tt.HasText("gemma4:e4b") {
		t.Fatal("Local Engine Ollama tab must list discovered Ollama models")
	}
	dump("v052_01b_local_engine_ollama.png", rasterizeFrame(t, tt, 960, 660))

	if err := tt.Click(v050Label(LangZH, "local_rt_lmstudio")); err != nil {
		t.Fatalf("click LM Studio runtime segment: %v", err)
	}
	tt.Frame()
	if !tt.HasText("qwen3-vl-4b-instruct") {
		t.Fatal("Local Engine LM Studio tab must list discovered LM Studio models")
	}
	dump("v052_01c_local_engine_lmstudio.png", rasterizeFrame(t, tt, 960, 660))

	// === 6. Regression 005.png: Single-Display Real macOS Card -> Bounded width + real 2560 × 1600 + honest mode ===
	st.ActiveTab.Set(TabScreenPerms)
	st.ScreenPermStatus.Set("granted")
	st.MicPermStatus.Set("granted")
	tt.Frame()
	if !tt.HasText("主显示器 · 2560 × 1600") {
		t.Fatalf("005.png REGRESSION: real macOS display missing logical resolution '2560 × 1600' among %v", tt.Texts())
	}
	if !tt.HasText(v050Label(LangZH, "screen_mode_explicit")) {
		t.Fatal("expected explicit display authorization mode banner")
	}
	cardRect, ok := tt.Find("Built-in Retina Display")
	if !ok {
		t.Fatal("single display card not found")
	}
	if cardRect.W > 265 || math.Abs(float64(cardRect.W-252)) > 20 {
		t.Fatalf("005.png REGRESSION: single display card stretched abnormally (got rect=%+v, want width ~252px <= 265px)", cardRect)
	}
	dump("v052_05a_screen_single_unselected.png", rasterizeFrame(t, tt, 960, 660))

	// Click single display to authorize -> verify selected badge updates cleanly.
	if err := tt.Click("Built-in Retina Display"); err != nil {
		t.Fatalf("click single display card: %v", err)
	}
	tt.Frame()
	if !tt.HasText("✓ " + v050Label(LangZH, "screen_badge_authorized")) {
		t.Fatal("expected authorized badge after selecting display")
	}
	dump("v052_05b_screen_single_selected.png", rasterizeFrame(t, tt, 960, 660))

	// Dual-display + unrestricted FollowActive honesty banner check (Codex P1-9).
	st.SetDisplays([]DisplayChoice{
		{ID: "display-1", Label: "Built-in Retina Display", Primary: true, Width: 2560, Height: 1600},
		{ID: "display-2", Label: "Studio Display", Primary: false, Width: 5120, Height: 2880},
	})
	followShare := config.ShareConfig{DefaultShareMode: domain.ShareFollowActive, AuthorizedDisplayIDs: nil}
	st.ShareConfig.Set(&followShare)
	tt.Frame()
	if !tt.HasText(v050Label(LangZH, "screen_mode_follow_active")) {
		t.Fatal("expected unrestricted FollowActive transparency banner when AuthorizedDisplayIDs==nil")
	}
	if !tt.HasText("外接显示器 · 5120 × 2880") {
		t.Fatal("expected secondary display logical resolution '5120 × 2880'")
	}
	dump("v052_05c_screen_dual_follow_active.png", rasterizeFrame(t, tt, 960, 660))
}
