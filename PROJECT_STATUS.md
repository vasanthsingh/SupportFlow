# Project status

Last updated: 2026-12-15

## Test results (actually run, 2026-12-15, Windows 11, Python 3.12.10, Node 24, MongoDB 8.2 standalone)

| Check | Result |
|---|---|
| `ruff check app tests` | clean |
| `python -m pytest` | **101 passed** (53 unit/API + 10 chaos experiments + 38 evaluation scenarios), about 2 min |
| `python -m app.evaluation` | **38/38 scenarios**, every metric 100 % (simulation provider, see caveat below) |
| `CHAOS_ENABLED=true python -m app.chaos` | **10/10 experiments** passed, recovery verified |
| `npm run build` (tsc + vite) | clean |
| `npm test` (Vitest) | 5 passed |
| Manual end-to-end | API + embedded worker + Vite proxy: cookie login, CSRF, investigation resolved by the worker, 52 SSE events streamed, live overview numbers |

## Live configuration (verified 2026-12-15)

- Google Gemini `gemini-3.5-flash-lite` with `gemini-embedding-001` (768 dimensions), on a MongoDB Atlas cluster (MongoDB 8.0) using Atlas Vector Search.
- Seeding Atlas created the vector index automatically. Semantic search returns the right policies; for example, "my parcel is late" returns the Shipping Policy first.
- A delayed-order ticket was resolved by Gemini in 36 s with a grounded reply.
- A refund ticket hit Gemini 503 errors on three calls. It fell back to the deterministic playbook (marked degraded), went through approval, and issued and verified the refund.
- The 38-scenario Gemini benchmark was started but interrupted before any scenario finished, while Gemini was overloaded. It still needs to be re-run.

## Completed

- **Agent harness:**
  - lifecycle state machine;
  - plan dependency graph with replanning;
  - tool registry with schemas, permissions, risk, retry and idempotency;
  - executor (parallel reads, sequential writes, timeouts, breakers, duplicate detection, idempotency keys);
  - approval gate;
  - crash recovery with verifiers and restoration of succeeded calls;
  - operator retry;
  - execution limits;
  - resilient LLM wrapper with schema validation.
- **Support agent:**
  - phased planner (triage → investigate → act → respond);
  - Gemini and simulation providers, with a degraded-mode fallback;
  - grounding checks;
  - data scoping;
  - 23 tools on a MongoDB-backed simulated store.
- **The five required workflows**, plus subscription, cancellation, lost package, authorization hold, injection and gift-card cases.
- **Knowledge base:** upload (.txt/.md/.pdf), chunking, embeddings, a local cosine adapter and an Atlas `$vectorSearch` adapter behind one interface, source references, soft delete and re-index.
- **MongoDB:** 20+ collections with `$jsonSchema` validators, unique, compound, partial and TTL indexes, idempotent initialization, and a seed script.
- **Security:**
  - JWT cookie with CSRF, and Bearer tokens;
  - argon2 password hashing;
  - RBAC for four roles, enforced by the API;
  - tool-level permissions;
  - prompt-injection detection;
  - rate limiting;
  - redaction;
  - audit log.
- **Reliability:**
  - MongoDB job queue with leases, heartbeats, dead-letter and graceful shutdown;
  - health endpoints;
  - OpenTelemetry tracing and JSON logs;
  - SLIs and SLOs computed from stored metrics.
- **Chaos framework:** 10 experiments in isolated databases, seeded, machine-readable results, guarded from production.
- **Evaluation framework:** 38 scenarios graded from stored records, and a markdown benchmark report.
- **Dashboard:** 9 pages plus login. All data comes from the API; SSE drives the live monitor. It also includes a ticket simulator, approval controls, knowledge upload, settings with versioning, and user management.
- **MongoDB Atlas:** the `vectorSearch` index is created or resized automatically (seed and API startup); tests and labs stay on local databases.
- **Repository:** README, docs/architecture.md, `.env.example`, `.gitignore`, and a GitHub Actions CI with a MongoDB service.

## In progress / remaining

- Run against the user's Atlas cluster once `MONGODB_URI` is set. The index logic is unit-tested with a fake collection but not yet against a live cluster.

- Benchmark the Gemini path with a real API key and add the results next to the simulation benchmark.
- Optional: Playwright browser tests for the dashboard. They were left out to keep the project small; the API and UI logic are covered by pytest and Vitest.

## Known limitations

- The simulation provider is heuristic. The evaluation scenarios and the heuristics were written together, so 100 % shows the harness enforces its rules, not that a model generalises.
- The Gemini integration (structured output, embeddings, error mapping) is implemented but was not exercised against the live API in this environment, because no key was available.
- Offline embeddings are a hashing embedding, which is lexical rather than semantic.
- The design targets a standalone MongoDB: there are no multi-document transactions, and consistency relies on single-document atomic updates and unique indexes.
- The rate limiter is in-memory, so it applies per process.
- By request, there is no Docker, no Redis and no Playwright.

## Architecture decisions

| Decision | Reason |
|---|---|
| MongoDB only (spec v2), not PostgreSQL/pgvector | The second specification required MongoDB as the sole primary database |
| MongoDB-backed job queue instead of Redis/Celery | One fewer service to run; leases, a unique active-job index and dead-lettering give durability and duplicate prevention |
| Custom harness, no LangChain/LangGraph | The harness is the point of the project; LangGraph would not add a clear benefit here |
| Phased planner with model proposals plus validation | The model proposes, and code validates (registered tools, schemas, dependencies, eligibility before refunds) |
| Deterministic simulation provider | Runs and is tested without a key; clearly labelled; it is the same code path Gemini falls back to |
| Business-rule failures are not "errors" for SLOs or breakers | Refusing an ineligible refund is correct behaviour, not unreliability |
| Fewer, larger files | Requested, to keep the project easy to learn and explain |
