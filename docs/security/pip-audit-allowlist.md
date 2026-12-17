# pip-audit allowlist — per-CVE justification

**Policy (2026-12-17, audit follow-up).** The CI security-audit step
(`.github/workflows/ci.yml`, job `lint-and-type-check`) runs `pip-audit` against
the resolved environment of `pip install -e ".[dev]"` and **fails the build on
any unsuppressed vulnerability** — there is no `|| true`. Every `--ignore-vuln`
entry in CI must have an entry here stating: the advisory, why it is not fixed
by an upgrade, the real exposure in this codebase, and the remediation path.
Entries are **removed** as soon as a dependency upgrade fixes them; stale
entries (vulnerabilities no longer detected, duplicate IDs, alias IDs never
reported by pip-audit) are pruned.

Last full audit: 2026-12-17, Python 3.12, `pip-audit 2.10.1`, environment of
`pip install -e ".[dev]"` (162 distributions). Raw report basis:
`pip-audit --desc --format=json`.

---

## 1. Vulnerabilities fixed by the 2026-12-17 constraint bumps (no longer suppressed)

These were detected on 2026-12-17 and are fixed by raising constraints in
`pyproject.toml` / `requirements.txt`. They must **never** re-enter the
allowlist; if they reappear in CI, treat it as a regression.

| Package | Was | Now | Advisories fixed |
|---|---|---|---|
| pillow | 11.3.0 (`>=10,<12`) | `>=13.0,<14.0` | All Pillow advisories detected 2026-12-17: CVE-2026-96638, CVE-2026-96640, CVE-2026-96778, CVE-2026-112390/112391/112393/112395/112399/112400/112401/112404/112406, CVE-2026-112891/112892/112893/112894/112895/112897/112899/112900, CVE-2026-128066, CVE-2026-128067, GHSA-78g4-xqwv-q3g8, PYSEC-2026-165, PYSEC-2026-2249…2257, PYSEC-2026-2874, PYSEC-2026-3451/3453/3454, PYSEC-2026-3493…3496, PYSEC-2026-4326…4343, PYSEC-2026-4363 |
| opentelemetry-api | 1.44.0 | `>=1.45.2,<1.46` | CVE-2026-114603 (ReDoS in `TraceState.from_header`), CVE-2026-126360 (ReDoS in `traceparent` extraction). Exposure was real: the web app parses inbound HTTP headers. Upper bound `<1.46` kept (1.46.0 breaks FastAPI 0.165.1). OTel lockstep packages (sdk, semantic-conventions, exporters) resolve to matching versions via chromadb's `>=1.2` constraints. |
| aiohttp (transitive) | 3.14.3 | floor `>=3.14.4,<4.0` | PYSEC-2026-4365…4371, PYSEC-2026-4389/4391…4400 (17 advisories: cookie handling, request smuggling, WebSocket/multipart DoS, decompression bombs) |
| certifi (transitive) | 2026.7.22 | floor `>=2026.10.18` | PYSEC-2026-4320 (compromised eMudhra intermediate CA roots removed from bundle) |
| multidict (transitive) | 6.8.0 | floor `>=6.9.1,<7.0` | PYSEC-2026-4244 (C-extension reference leak → unbounded memory growth from remote clients) |
| filelock (transitive) | 4.0.0 | floor `>=4.3.0,<5.0` | ~40 CVEs (CVE-2026-112907…112940, CVE-2026-144333…144405): lock-file races, symlink/permission issues in shared directories |
| oauthlib (transitive) | 3.3.1 | floor `>=4.0.1,<5.0` | PYSEC-2026-4114 (PKCE timing side-channel), CVE-2026-49272 (device-code grant bearer-token issue). Reached only via `requests-oauthlib` ← `kubernetes` ← chromadb; ISAAC's embedded ChromaDB never exercises Kubernetes auth. |
| soupsieve (transitive) | 2.9.2 | floor `>=4.0.0,<5.0` | CVE-2026-126190/126191/126192/126193 (CSS-selector ReDoS / O(n²) matching). Note: ISAAC's only BeautifulSoup usage (`skills/connectors/web_fetch.py`) uses `find()`/`get_text()`, never CSS selectors — the vulnerable matcher was not reachable even before the bump. |

Also pruned from the old CI allowlist: `PYSEC-2026-128066` (never reported by
pip-audit; alias of the Pillow `CVE-2026-128066`, now fixed by the bump), the
duplicated `PYSEC-2026-2252` entry, and every entry above.

---

## 2. Allowed suppressions (justified, per CVE)

### chromadb 1.5.9 — no fixed release exists

ISAAC uses ChromaDB **only embedded**: `chromadb.PersistentClient(path=...)` in
`src/isaac/memory/episodic.py`, `semantic.py`, `skill_library.py`, with the
bundled local ONNX MiniLM embedding model (`src/isaac/memory/embeddings.py`).
There is no Chroma server client, no remote model loading, and no RBAC provider
anywhere in `src/`.

| ID | Advisory | Why not fixed | Real exposure | Remediation path |
|---|---|---|---|---|
| PYSEC-2026-311 | Pre-auth RCE via malicious model repository (`trust_remote_code`) when loading a model from a repo | No fixed chromadb release; upstream fix not released as of 2026-12-17 | **Not reachable**: ISAAC never loads models from remote repositories — embeddings are the bundled local ONNX model | Re-audit when a fixed chromadb ships; keep embedded-only usage |
| PYSEC-2026-3814 | Authenticated RCE via malicious model repository (`trust_remote_code`) | Same as above | **Not reachable** (same reason) | Same as above |
| PYSEC-2026-3815 | `SimpleRBACAuthorizationProvider` ignores tenant/database/collection scope | Same as above | **Not reachable**: requires a Chroma *server* running the SimpleRBAC provider; ISAAC runs embedded, no auth provider configured | Same as above |
| PYSEC-2026-3813 | Missing authorization validation lets any authenticated user read/write any tenant's collection (server mode) | Same as above | **Not reachable** (server-mode + auth only; embedded has no auth layer) | Same as above |

The optional `chromadb` service in `docker-compose.yml` (profile `chromadb`,
not in the default stack) runs a stock Chroma server image; the agent's code
paths still use `PersistentClient`. If a server deployment is ever adopted,
enable authentication and re-review 3813/3815 first.

### orjson 3.12.0 — no fixed release exists

ISAAC never imports `orjson` directly (verified: no `import orjson` in
`src/`). It is pulled in by `chromadb` (local persistence), `langgraph-sdk` and
`langsmith` (LangGraph Platform / LangSmith — neither is configured or used;
no `LANGSMITH_*` settings exist in the codebase).

| ID | Advisory | Why not fixed | Real exposure | Remediation path |
|---|---|---|---|---|
| PYSEC-2026-4403 | Decoder key-cache collision (64-bit hash) reuses a cached key without string comparison | No fixed release | Low: requires attacker-supplied JSON with colliding keys reaching `orjson.loads`; in this install only chromadb local state files (user-owned) are parsed | Remove when upstream ships a fix |
| PYSEC-2026-4404 | `dumps()` compact list serializer can write past reserved space (release builds) | No fixed release | Low: ISAAC does not serialize attacker-controlled structures with orjson directly | Same |
| PYSEC-2026-4405 | `loads()` reads buffer of a released `memoryview` | No fixed release | Not reachable: requires the application to pass a released memoryview; ISAAC never calls `orjson` directly | Same |
| PYSEC-2026-4406 | Nested-array `dumps()` can write `]` past buffer end (release builds) | No fixed release | Low (same as 4404) | Same |

### langchain / langgraph 0.x line — fixes exist only in 1.x majors (migration required)

The whole agent core is built on `langgraph 0.6` / `langchain-core 0.3`
(`pyproject.toml` caps `<1.0`). Fixed versions exist only in the 1.x line:
`langchain-core 1.2.x`, `langgraph 1.0.x`, `langgraph-checkpoint 4.x`,
`langgraph-sdk 0.3/0.4`, `langchain-openai 1.1`, `langchain-anthropic 1.4`.
These are breaking migrations (API and packaging changes across the 1.0
boundary) and are tracked as a product migration, not an audit hotfix. The
exposure analysis below is what justifies carrying them in the interim.

| ID | Package | Advisory | Why not fixed now | Real exposure | Remediation path |
|---|---|---|---|---|---|
| PYSEC-2026-2556 | langchain-anthropic 0.3.22 | Path resolution escapes intended root in file-search components | Fix only in 1.4.6 (major migration) | **Not reachable**: ISAAC uses `ChatAnthropic` strictly as an LLM client; no langchain file-search tools are registered | langchain 1.x migration |
| PYSEC-2026-2193 | langchain-core 0.3.86 | `prompts.loading` reads files from paths embedded in deserialized config dicts without validation | Fix only in 1.2.22 | Low: prompts load from ISAAC's own skills directory; no deserialization of untrusted prompt configs | langchain 1.x migration |
| PYSEC-2026-2562 | langchain-core 0.3.86 | SSRF: `ChatOpenAI.get_num_tokens_from_messages()` fetches arbitrary `image_url`s | Fix only in 1.2.11 | **Not reachable**: ISAAC never calls `get_num_tokens_from_messages` (verified by grep over `src/`) | langchain 1.x migration |
| PYSEC-2026-76 | langchain-openai 0.3.35 | SSRF via TOCTOU in `_url_to_size()` (image token counting) | Fix only in 1.1.14 | **Not reachable** (same reason as PYSEC-2026-2562) | langchain 1.x migration |
| PYSEC-2026-83 | langgraph 0.6.11 | msgpack checkpoint deserialization reconstructs Python objects (RCE if checkpoint store is attacker-writable) | Fix only in 1.0.10; `langgraph-checkpoint`/`langgraph-sdk` pins block partial fixes | **Not reachable in default config**: `build_graph()` compiles with `checkpointer=None` (`src/isaac/core/graph.py`); no persistent checkpoint store ships | langgraph 1.x migration |
| PYSEC-2026-2573 | langgraph-checkpoint 3.0.1 | `JsonPlusSerializer` reconstructs objects from JSON checkpoints (RCE on at-rest modification) | Fix only in 4.1.1; blocked by `langgraph`/`langgraph-prebuilt` pin `<4.0.0` | **Not reachable in default config** (no persistent checkpoints) | langgraph 1.x migration |
| PYSEC-2026-2574 | langgraph-checkpoint 3.0.1 | RCE in caching layer when a `BaseCache` backend is enabled via `CachePolicy` | Fix only in 4.0.0; same pin | **Not reachable**: ISAAC enables no cache backends / `CachePolicy` | langgraph 1.x migration |
| PYSEC-2026-2194 | langgraph-sdk 0.2.15 | Caller-supplied identifiers interpolated into URL templates unsanitized | Fix in 0.3.15, blocked by `langgraph` 0.6 pin `langgraph-sdk<0.3.0` | **Not reachable**: the SDK talks to LangGraph Platform; ISAAC runs graphs locally, no platform API configured | langgraph 1.x migration |
| PYSEC-2026-2575 | langgraph-sdk 0.2.15 | Same URL-template injection, second code path | Fix in 0.3.15; same pin | **Not reachable** (same reason) | Same |
| PYSEC-2026-4240 | langgraph-sdk 0.2.15 | `actions=` argument misapplied on resource-scoped auth decorators | Fix in 0.4.4; same pin | **Not reachable**: SDK auth decorators are Platform-only; unused | Same |

### pytest (dev extra) — see decision note

PYSEC-2026-1845 (predictable `/tmp/pytest-of-{user}` directories on UNIX;
local DoS / privilege escalation on multi-user machines) is fixed in pytest
9.0.3. **Decision 2026-12-17:** pytest was raised to `>=9.0.3,<10` together
with `pytest-asyncio>=1.0,<2.0` (pytest 9 requires it), and the full suite was
re-run green; the entry is therefore **not** in the CI allowlist. If this entry
ever reappears here, it means the pytest-9 migration was reverted: exposure is
test-time-only (pytest never ships), CI runners are ephemeral and single-user,
and local exposure requires a multi-user UNIX host.

---

## 3. Rules for updating this file

1. Run the audit exactly as CI does (fresh `pip install -e ".[dev]"`, then
   `pip-audit --desc --format=json`) before adding or removing entries.
2. Prefer fixing: raise the constraint, bump the lockfile, drop the entry.
3. A suppression without an entry here is a CI bug — remove the flag, do not
   add a comment.
4. Re-verify the exposure analysis whenever the affected code path changes
   (e.g. enabling a persistent checkpointer invalidates the "not reachable"
   claim for PYSEC-2026-83/2573/2574).