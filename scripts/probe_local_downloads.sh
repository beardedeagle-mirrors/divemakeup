#!/usr/bin/env bash
# Pre-release hop-by-hop download URL & redirect allowlist probe (Codex P1-7 / P2-11).
# Runs outside deterministic offline unit tests to verify every curated runtime & model URL
# in internal/config/local_llm.go returns HTTP 200 and that EVERY redirect hop passes the
# exact narrow asset host allowlist — without ever printing presigned URL query strings.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

python3 - <<'PY'
import re
import sys
import urllib.parse
import urllib.request

src = open("internal/config/local_llm.go", encoding="utf-8").read()
urls = sorted(set(re.findall(r'https://[^\s"`]+', src)))
if not urls:
    print("FAIL: no curated download URLs found in internal/config/local_llm.go", file=sys.stderr)
    sys.exit(1)

# Must stay in sync with isAllowedAssetHost in internal/launcher/local_llm.go.
def is_allowed_host(host: str) -> bool:
    host = host.lower().rstrip(".")
    if host in {
        "huggingface.co",
        "hf.co",
        "hf-mirror.com",
        "github.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
        "github-releases.githubusercontent.com",
    }:
        return True
    for root in ("hf.co", "huggingface.co", "hf-mirror.com"):
        if host.endswith(".cdn." + root) or host.endswith(".xethub." + root):
            return True
        if host.endswith("." + root):
            prefix = host[: -(len(root) + 1)]
            if "." not in prefix and prefix.startswith("cdn-lfs"):
                return True
    return False

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

opener = urllib.request.build_opener(NoRedirect)
failures = 0

# Go http.Client CheckRedirect rejects at len(via) >= 10 (at most 9 redirects = 10 requests).
for initial in urls:
    cur = initial
    hops = []
    for hop in range(10):
        parsed = urllib.parse.urlsplit(cur)
        host = (parsed.hostname or "").lower()
        port = parsed.port
        safe_label = f"{parsed.scheme}://{host}"
        if parsed.scheme != "https" or parsed.username or parsed.password or (port not in (None, 443)) or not is_allowed_host(host):
            print(f"FAIL [DISALLOWED HOP {hop}] {safe_label} (from {urllib.parse.urlsplit(initial).hostname}{urllib.parse.urlsplit(initial).path})")
            failures += 1
            break
        hops.append(safe_label)
        req = urllib.request.Request(cur, method="HEAD", headers={"User-Agent": "DiveMakeup-Probe/0.5.2"})
        try:
            with opener.open(req, timeout=20) as resp:
                code = resp.status
                loc = resp.headers.get("Location")
        except urllib.error.HTTPError as e:
            code = e.code
            loc = e.headers.get("Location")
            if code == 405:
                # Some CDN edges disallow HEAD; fall back to 1-byte Range GET.
                req2 = urllib.request.Request(cur, method="GET", headers={"User-Agent": "DiveMakeup-Probe/0.5.2", "Range": "bytes=0-0"})
                try:
                    with opener.open(req2, timeout=20) as resp2:
                        code = resp2.status
                        loc = resp2.headers.get("Location")
                except urllib.error.HTTPError as e2:
                    code = e2.code
                    loc = e2.headers.get("Location")
        except Exception as e:
            print(f"FAIL [NET] {safe_label}: {type(e).__name__}")
            failures += 1
            break
        if code in (301, 302, 303, 307, 308) and loc:
            cur = urllib.parse.urljoin(cur, loc)
            continue
        if code in (200, 206):
            print(f"PASS [{code}] {' -> '.join(hops)}")
        else:
            print(f"FAIL [HTTP {code}] {' -> '.join(hops)}")
            failures += 1
        break
    else:
        print(f"FAIL [TOO MANY REDIRECTS] {' -> '.join(hops)}")
        failures += 1

print(f"\nProbed {len(urls)} curated download URLs: {len(urls) - failures} passed, {failures} failed.")
sys.exit(1 if failures else 0)
PY
