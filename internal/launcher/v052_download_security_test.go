package launcher

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/web-casa/divemakeup/internal/config"
)

func TestV052DownloadHostAllowlistAndStrictBypassRejection(t *testing.T) {
	allowed := []string{
		"https://huggingface.co/Qwen/Qwen3-VL/resolve/main/model.gguf",
		"https://us.aws.cdn.hf.co/xet-bridge-us/abc/file.gguf",
		"https://eu.aws.cdn.hf.co/xet-bridge-eu/abc/file.gguf",
		"https://cas-bridge.xethub.hf.co/chunk/1",
		"https://transfer.xethub.hf.co/chunk/2",
		"https://cdn-lfs.hf.co/repos/1",
		"https://cdn-lfs-us-1.hf.co/repos/2",
		"https://hf-mirror.com/Qwen/model.gguf",
		"https://cdn-lfs-us-1.hf-mirror.com/repos/3",
		"https://us.cdn.hf-mirror.com/repos/4",
		"https://cas-bridge.xethub.hf-mirror.com/chunk/5",
		"https://github.com/ggml-org/llama.cpp/releases/download/b13435/a.tar.gz",
		"https://objects.githubusercontent.com/github-production-release-asset/1",
		"https://release-assets.githubusercontent.com/github-production-release-asset/2",
		"https://github-releases.githubusercontent.com/3",
		"https://us.aws.cdn.hf.co:443/xet-bridge-us/ok",
	}
	for _, u := range allowed {
		if err := validateAllowedDownloadURL(u); err != nil {
			t.Errorf("expected allowed asset URL %q accepted, got %v", u, err)
		}
	}

	rejected := []string{
		"http://us.aws.cdn.hf.co/plain-http",
		"https://us.aws.cdn.hf.co:8443/non-443",
		"https://user:pass@us.aws.cdn.hf.co/userinfo",
		"https://space.hf.co/arbitrary-subdomain",
		"https://evilhf.co/suffix-spoof",
		"https://hf.co.evil.com/domain-spoof",
		"https://s3.amazonaws.com/bucket/file.gguf",
		"https://127.0.0.1/loopback.gguf",
		"https://[::1]/loopback-v6.gguf",
		"https://bad..cdn.hf.co/double-dot",
		"https://-bad.cdn.hf.co/leading-hyphen",
	}
	for _, u := range rejected {
		if err := validateAllowedDownloadURL(u); err == nil {
			t.Errorf("expected disallowed URL %q rejected fail-closed", u)
		}
	}
}

func TestV052DownloadSymlinkGuardsAndExistingFileSHA256Reverification(t *testing.T) {
	goodBody := []byte("verified-v052-gguf-payload")
	goodSum := sha256.Sum256(goodBody)
	goodHex := hex.EncodeToString(goodSum[:])

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write(goodBody)
	}))
	defer srv.Close()

	dir := t.TempDir()
	mgr := NewLocalLLMManager(t.TempDir(), dir, nil, nil)

	// 1. Codex P0-1: Pre-planted .part symlink MUST NOT be followed or truncated (we use os.CreateTemp).
	victimPath := filepath.Join(dir, "victim.txt")
	if err := os.WriteFile(victimPath, []byte("precious-untouched"), 0o600); err != nil {
		t.Fatal(err)
	}
	dst := filepath.Join(dir, "model.gguf")
	if err := os.Symlink(victimPath, dst+".part"); err == nil {
		if err := mgr.downloadFileAtomic(context.Background(), srv.URL+"/ok", dst, goodHex, 0, 1); err != nil {
			t.Fatalf("downloadFileAtomic failed with pre-planted .part symlink: %v", err)
		}
		gotVictim, _ := os.ReadFile(victimPath)
		if string(gotVictim) != "precious-untouched" {
			t.Fatalf("P0-1 REGRESSION: pre-planted .part symlink target was overwritten!")
		}
	}

	// 2. Codex P0-1: Tampered existing file MUST NOT be skipped as valid!
	if err := os.WriteFile(dst, []byte("tampered-corrupt-bytes"), 0o600); err != nil {
		t.Fatal(err)
	}
	ok, err := verifyRegularFileSHA256(dst, goodHex)
	if err != nil || ok {
		t.Fatalf("expected tampered existing file to fail SHA-256 check, got ok=%v err=%v", ok, err)
	}
	if err := mgr.downloadFileAtomic(context.Background(), srv.URL+"/ok", dst, goodHex, 0, 1); err != nil {
		t.Fatalf("re-download over tampered file failed: %v", err)
	}
	ok, err = verifyRegularFileSHA256(dst, goodHex)
	if err != nil || !ok {
		t.Fatalf("expected verified re-downloaded file to pass SHA-256 check, got ok=%v err=%v", ok, err)
	}

	// 3. Codex P0-1: Existing symlink at destination path MUST fail closed!
	symDst := filepath.Join(dir, "symlink-dest.gguf")
	if err := os.Symlink(victimPath, symDst); err == nil {
		if _, err := verifyRegularFileSHA256(symDst, goodHex); !errors.Is(err, errLocalSymlinkBlocked) {
			t.Fatalf("expected errLocalSymlinkBlocked on symlink existing file, got %v", err)
		}
		if err := mgr.downloadFileAtomic(context.Background(), srv.URL+"/ok", symDst, goodHex, 0, 1); !errors.Is(err, errLocalSymlinkBlocked) {
			t.Fatalf("expected errLocalSymlinkBlocked on symlink destination, got %v", err)
		}
	}
}

func TestV052ClosedErrorCodesNeverLeakPresignedURLsOrChildStderr(t *testing.T) {
	// 1. Presigned AWS/Xet URL inside *url.Error MUST collapse to a closed code with ZERO query/signature leakage.
	presigned := "https://us.aws.cdn.hf.co/xet-bridge-us/69ccf/file.gguf?Expires=1797623482&Policy=eyJTdGF0ZW1lbnQi&Signature=MEQCIABrJyllvafxlkqd46&Key-Pair-Id=01KXEF4KZ1B6FV465"
	urlErr := &url.Error{
		Op:  "Get",
		URL: presigned,
		Err: fmt.Errorf("%w: \"us.aws.cdn.hf.co\"", errLocalDisallowedHost),
	}
	code := classifyLocalLLMError(urlErr)
	if code != "local_llm_err:disallowed_host" {
		t.Fatalf("expected closed code local_llm_err:disallowed_host, got %q", code)
	}
	for _, forbidden := range []string{"https://", "Policy=", "Signature=", "Key-Pair-Id=", "us.aws.cdn.hf.co"} {
		if strings.Contains(code, forbidden) {
			t.Fatalf("closed error code leaked forbidden fragment %q", forbidden)
		}
	}

	// 2. Child stderr canary MUST NEVER leak into Status().ErrorText or Start() error (Codex P1-6).
	if runtime.GOOS == "windows" {
		return
	}
	cacheDir := t.TempDir()
	binDir := filepath.Join(cacheDir, "bin")
	modelsDir := filepath.Join(cacheDir, "models")
	_ = os.MkdirAll(binDir, 0o700)
	_ = os.MkdirAll(modelsDir, 0o700)
	const stderrCanary = "sk-canary-stderr-secret-leak-998877"
	script := "#!/bin/sh\necho 'fatal: " + stderrCanary + "' >&2\nexit 1\n"
	binPath := filepath.Join(binDir, llamaServerBinaryName())
	if err := os.WriteFile(binPath, []byte(script), 0o700); err != nil {
		t.Fatal(err)
	}
	gguf := filepath.Join(modelsDir, "fake.gguf")
	if err := os.WriteFile(gguf, []byte("gguf"), 0o600); err != nil {
		t.Fatal(err)
	}

	mgr := NewLocalLLMManager(t.TempDir(), cacheDir, nil, nil)
	st, err := mgr.Start(context.Background(), "", gguf, "", config.LocalAccelCPU, 0, 4096)
	if err == nil {
		t.Fatal("expected Start to fail for exiting stub binary")
	}
	if err.Error() != "local_llm_err:process_exited" || st.ErrorText != "local_llm_err:process_exited" {
		t.Fatalf("expected closed code local_llm_err:process_exited, got err=%q status=%q", err.Error(), st.ErrorText)
	}
	if strings.Contains(err.Error(), stderrCanary) || strings.Contains(st.ErrorText, stderrCanary) {
		t.Fatal("P1-6 REGRESSION: child stderr canary leaked into IPC/UI error")
	}
}

func TestV052RuntimeExtractionBlocksPrePlantedSymlinkAndStartVerifiesCuratedSHA256(t *testing.T) {
	// 1. Codex P1-2 / Pi P2-3 / ZCode P2-1: extractLlamaRuntimeArchive MUST reject pre-planted symlink in bin dir!
	tmp := t.TempDir()
	victim := filepath.Join(tmp, "victim.txt")
	if err := os.WriteFile(victim, []byte("untouched-victim"), 0o600); err != nil {
		t.Fatal(err)
	}
	binDir := filepath.Join(tmp, "bin")
	_ = os.MkdirAll(binDir, 0o700)
	srvName := llamaServerBinaryName()
	if err := os.Symlink(victim, filepath.Join(binDir, srvName)); err == nil {
		var buf bytes.Buffer
		gz := gzip.NewWriter(&buf)
		tw := tar.NewWriter(gz)
		payload := []byte("fake-llama-server-binary")
		_ = tw.WriteHeader(&tar.Header{Name: "build/bin/" + srvName, Mode: 0o755, Size: int64(len(payload))})
		_, _ = tw.Write(payload)
		_ = tw.Close()
		_ = gz.Close()
		arcPath := filepath.Join(tmp, "rt.tar.gz")
		_ = os.WriteFile(arcPath, buf.Bytes(), 0o600)

		err := extractLlamaRuntimeArchive(arcPath, "tar.gz", binDir)
		if !errors.Is(err, errLocalSymlinkBlocked) {
			t.Fatalf("expected errLocalSymlinkBlocked on pre-planted bin symlink, got %v", err)
		}
		got, _ := os.ReadFile(victim)
		if string(got) != "untouched-victim" {
			t.Fatal("REGRESSION: extractLlamaRuntimeArchive truncated pre-planted symlink target!")
		}
	}

	// 2. Codex P1-1: Start() MUST reject tampered curated model files via SHA-256 verification!
	cacheDir := t.TempDir()
	rtBinDir := filepath.Join(cacheDir, "bin")
	modelsDir := filepath.Join(cacheDir, "models")
	_ = os.MkdirAll(rtBinDir, 0o700)
	_ = os.MkdirAll(modelsDir, 0o700)
	_ = os.WriteFile(filepath.Join(rtBinDir, srvName), []byte("#!/bin/sh\nexit 0\n"), 0o700)
	spec, ok := config.LookupLocalModel(config.DefaultLocalModelID)
	if !ok {
		t.Fatal("default local model missing")
	}
	_ = os.WriteFile(filepath.Join(modelsDir, spec.GGUFFile), []byte("corrupted-gguf"), 0o600)
	if spec.MMProjFile != "" {
		_ = os.WriteFile(filepath.Join(modelsDir, spec.MMProjFile), []byte("corrupted-mmproj"), 0o600)
	}
	mgr := NewLocalLLMManager(t.TempDir(), cacheDir, nil, nil)
	st, err := mgr.Start(context.Background(), spec.ID, "", "", config.LocalAccelCPU, 0, 4096)
	if err == nil || err.Error() != "local_llm_err:sha256_mismatch" || st.ErrorText != "local_llm_err:sha256_mismatch" {
		t.Fatalf("expected Start() to fail closed with local_llm_err:sha256_mismatch on tampered model, got err=%v status=%q", err, st.ErrorText)
	}
}
