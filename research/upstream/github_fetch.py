#!/usr/bin/env python3
"""Read-only snapshot of public GitHub issue/PR metadata for dynamicslab/pysindy (MASTER_PLAN 4.1 B).

    python research/upstream/github_fetch.py --out research/upstream/github/

Uses unauthenticated GET requests to https://api.github.com with a generic User-Agent
("sindy-audit") and no credentials or personal identifiers. Nothing is ever posted or modified.
Each response page is saved as the parsed JSON re-serialized with sorted keys (``issues_state-all_page-NNN.json``) together with
``manifest.json`` (query URLs, retrieval time, HTTP status, rate-limit headers). If the API is
unreachable or rate-limited the failure is recorded in the manifest and the script stops cleanly.

This is the only networked step of the inventory. ``inventory.py`` reads the saved snapshot
offline, so regeneration stays deterministic for a fixed snapshot.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "https://api.github.com"
REPO = "dynamicslab/pysindy"
UA = "sindy-audit"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/vnd.github+json",
                                               "X-GitHub-Api-Version": "2022-11-28"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()
    except Exception as e:  # unreachable
        return None, {}, repr(e).encode()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-pages", type=int, default=30)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"repo": REPO, "user_agent": UA, "authenticated": False, "method": "GET only (read-only)",
                "started": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "requests": []}
    for page in range(1, a.max_pages + 1):
        url = (f"{API}/repos/{REPO}/issues?state=all&per_page=100&page={page}"
               "&sort=created&direction=asc")
        status, headers, body = get(url)
        rl = {k: headers.get(k) for k in ("X-RateLimit-Limit", "X-RateLimit-Remaining", "X-RateLimit-Reset",
                                          "x-ratelimit-limit", "x-ratelimit-remaining", "x-ratelimit-reset")
              if headers.get(k) is not None}
        entry = {"query": url, "retrieved": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                 "http_status": status, "rate_limit": rl}
        if status != 200:
            entry["error"] = body[:500].decode(errors="replace")
            manifest["requests"].append(entry)
            manifest["stopped"] = f"non-200 response on page {page}"
            break
        data = json.loads(body)
        fname = f"issues_state-all_page-{page:03d}.json"
        (out / fname).write_text(json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
        entry.update({"file": fname, "items": len(data)})
        manifest["requests"].append(entry)
        remaining = int(rl.get("X-RateLimit-Remaining") or rl.get("x-ratelimit-remaining") or 0)
        if len(data) < 100:
            manifest["stopped"] = f"last page {page} ({len(data)} items)"
            break
        if remaining < 5:
            manifest["stopped"] = f"rate limit nearly exhausted after page {page} (remaining={remaining})"
            break
        time.sleep(1.0)
    manifest["finished"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "requests"}, indent=1))
    print(sum(r.get("items", 0) for r in manifest["requests"]), "items")


if __name__ == "__main__":
    main()
