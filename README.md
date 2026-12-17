# SupportFlow

**An autonomous customer-support agent built on a reusable agent harness.**

SupportFlow takes a customer ticket such as *"my order was supposed to arrive yesterday"*. It classifies the ticket, plans an investigation and calls real tools against a simulated store (orders, payments, shipping, policies). It then decides on a resolution, pauses for human approval before anything sensitive (refunds, cancellations, account changes) and writes a reply that is checked against the facts it verified. Every step is stored and can be watched live.

The core of the project is the **agent harness** (`backend/app/harness/`). It is domain-agnostic and contains:

- the runtime loop with explicit lifecycle states;
- a tool registry and an execution engine;
- retries, circuit breakers, idempotency and the approval gate;
- crash recovery.

The support agent is one agent built on top of it.

```
Ticket ──► classify ──► plan ──► run tools (parallel reads, sequential writes) ──► replan on results
                                        │                                              │
                           sensitive? ──┴──► approval request ──► human decides ──► resume
                                                                                       │
                          grounded reply ◄── verified facts only ◄─────────────────────┘
```

## What it does

| | |
|---|---|
| **Agent harness** | Lifecycle state machine (QUEUED → PLANNING → RUNNING → WAITING_FOR_APPROVAL / RETRYING → COMPLETED / FAILED / CANCELLED), every transition persisted. A plan is a dependency graph that is replanned from tool results. Configurable limits on iterations, tool calls, duration, tokens and replans. |
| **Tools** | 23 registered tools (customer, order, payment, knowledge, support, communication). Each has a schema, timeout, permission level, risk level, retry policy and idempotency mode. The model can only pick registered tools; it never runs code. |
| **Safety** | Approval gate independent of the LLM. Role-based access enforced by the API. Refund idempotency keys with an atomic "never refund more than was charged" update. Prompt-injection detection. A grounding check rejects replies that mention amounts, dates or references the agent did not verify. |
| **Reliability** | Durable MongoDB job queue (leases, heartbeats, dead-letter). Exponential backoff with jitter, retry budgets, circuit breakers. Recovery after a worker crash that verifies side effects instead of repeating them. |
| **Workflows** | Order tracking, refund investigation, payment without an order, locked account, angry repeat complaint, plus subscription, cancellation, lost-package and injection cases. |
| **Knowledge (RAG)** | Upload (.txt / .md / .pdf), chunking, embeddings, cosine search locally or MongoDB Atlas Vector Search in production, results with source references. |
| **Dashboard** | 9 pages: Overview, Inbox, Ticket detail, live Execution monitor (SSE), Approval center, Knowledge base, Tool registry, Analytics (with SLOs, evaluation and chaos), Settings. |
| **Verification** | 10 chaos experiments and 38 graded evaluation scenarios. All of them run in the test suite. |

## Tech stack

Python 3.12 · FastAPI · Pydantic · PyMongo (async) · MongoDB · Google Gemini (`google-genai`) · OpenTelemetry · React 19 · TypeScript · Vite · Tailwind CSS · TanStack Query · React Router · Recharts · Lucide · Pytest · Vitest

## Run it locally

**Requirements:** Python 3.12+, Node 20+, and MongoDB 7+ running on `localhost:27017`, or a MongoDB Atlas cluster (see below).

```bash
# 1. Backend
python -m venv .venv
source .venv/Scripts/activate        # Windows Git Bash  (macOS/Linux: source .venv/bin/activate)
pip install -r backend/requirements-dev.txt
cp .env.example .env                 # optional: add GEMINI_API_KEY

cd backend
python -m app.seed                   # creates indexes + demo data (customers, orders, tickets, policies, users)
python -m uvicorn app.main:app --port 8000
```

In a second terminal, start a worker. It runs the agent investigations:

```bash
cd backend && python -m app.worker
```

Alternatively, set `EMBEDDED_WORKER=true` and the API process runs the worker itself.

In a third terminal, start the dashboard:

```bash
cd frontend
npm install
npm run dev                          # http://localhost:5173  (proxies /api to :8000)
```

API documentation: http://localhost:8000/docs

### Development logins

| Role | Email | Password | Can |
|---|---|---|---|
| Admin | admin@supportflow.dev | Admin#2026 | everything: users, settings, audit log, chaos |
| Supervisor | supervisor@supportflow.dev | Supervisor#2026 | all tickets, approve/reject, escalate |
| Agent | agent@supportflow.dev | Agent#2026 | assigned + unassigned tickets, investigate; **cannot approve** |
| Analyst | analyst@supportflow.dev | Analyst#2026 | read-only dashboards and analytics |

These accounts are created by `python -m app.seed`, which refuses to run when `ENVIRONMENT=production`.

### A two-minute demo

1. Sign in as **supervisor** and open the **Inbox**.
2. Open *"Refund for headphones"* and click **Investigate with AI**.
3. Watch the plan fill in, or open **Monitor** to see the live event stream.
4. The agent verifies the order, payment and refund eligibility, then stops at **WAITING_FOR_APPROVAL**. The approval card shows the evidence.
5. Approve it. The worker resumes, issues the simulated refund, reads the refund back to confirm it, sends a grounded reply and resolves the ticket.
6. Try *"Refund request"* (a prompt-injection attempt) or *"Refund for rain jacket"* (outside the 30-day window). In both, the agent refuses with reasons.

### Simulation mode vs Gemini

Without `GEMINI_API_KEY` the agent uses a **deterministic simulation provider**. It classifies, plans and writes replies with transparent heuristics, and every session is labelled `simulation`.

With a key (and `LLM_PROVIDER=auto` or `gemini`) the same steps use Gemini structured output. If the model fails or returns invalid JSON, the agent falls back to the heuristics and marks the session *degraded*; it never fails silently. The tools, the approval gate and the grounding checks are identical in both modes.

### Using MongoDB Atlas

1. In Atlas, create a cluster (the free M0 tier works), a database user, and allow your IP under **Network Access**.
2. Put these lines in `.env`:
   ```
   MONGODB_URI=mongodb+srv://<user>:<password>@<cluster>.mongodb.net/?retryWrites=true&w=majority
   MONGODB_TIMEOUT_MS=10000
   VECTOR_SEARCH_BACKEND=atlas
   ```
3. Run `python -m app.seed`. It loads the demo data, then creates the `knowledge_chunks_vector` Atlas Vector Search index and waits until it is queryable.

The index size follows the embedder (384 dimensions in simulation mode, 768 with Gemini). If you add or remove `GEMINI_API_KEY` later, re-run the seed, or press **Re-index** on the Knowledge page and restart the API, which resizes the index. Tests, chaos experiments and evaluation always use their own throwaway databases with local cosine search; the tests use a local MongoDB (`TEST_MONGODB_URI`), never your Atlas cluster.

## Tests

```bash
cd backend && python -m pytest                 # everything: 100 tests, about 1.5 minutes
cd backend && python -m pytest -m "not scenario"   # fast suite only (about 5 s)
cd frontend && npm test                        # Vitest
```

| Suite | What it covers |
|---|---|
| `tests/test_harness.py` | Lifecycle transitions, error classification, retry/backoff, circuit breaker, registry and validation, plans, context budget |
| `tests/test_runtime.py` | The runtime on a toy domain: replanning, retries, permissions, timeouts, approval pause/resume, duplicate side effects, limits, crash recovery, operator retry |
| `tests/test_api.py` | Against a real, isolated MongoDB: login, CSRF, RBAC matrix, idempotent ticket creation, the full refund workflow with approval and SSE, rejected cancellation, knowledge upload and search, settings guardrails, analytics |
| `tests/test_scenarios.py` | All 10 chaos experiments and all 38 evaluation scenarios |

Tests use their own databases (`supportflow_test`, `…_chaos`, `…_eval`), which are dropped afterwards. They never touch the dev data.

## Evaluation and chaos from the command line

```bash
cd backend
python -m app.evaluation                       # 38 scenarios -> docs/benchmark-report.md
CHAOS_ENABLED=true python -m app.chaos         # 10 fault-injection experiments
```

Both can also be started from the Analytics page.

## Project layout

```
backend/app/
  harness/      reusable agent framework (no support-specific code)
    runtime.py    loop, lifecycle, replanning, recovery, finalization
    executor.py   validation → permission → duplicate check → approval gate → idempotency → retry/breaker/timeout
    registry.py   ToolSpec, ToolRegistry, ToolResult with provenance-tagged facts
    state.py      lifecycle states, Plan/PlanStep, limits, AgentState
    llm.py        resilient LLM wrapper (timeout, retry, breaker, schema validation) + context builder
    retry.py      RetryPolicy, RetryBudget, CircuitBreaker
    permissions.py, errors.py, store.py
  agent/        the support agent: planner (classify → investigate → act → respond), Gemini/simulation providers, wiring
  tools/        the 23 tools
  services/     simulated store (orders, payments, refunds), tickets, knowledge/RAG, approvals, analytics, settings
  api/          REST endpoints (auth, tickets/agent/approvals, platform)
  worker.py     MongoDB job queue + worker
  chaos.py      fault injection + 10 experiments
  evaluation.py 38 graded scenarios + benchmark report
frontend/src/
  main.tsx (shell, auth, routes) · api.ts (client) · ui.tsx (design system) · pages/ (9 pages)
docs/
  architecture.md · benchmark-report.md
```

More detail is in [docs/architecture.md](docs/architecture.md). Progress and limitations are in [PROJECT_STATUS.md](PROJECT_STATUS.md).

## Environment variables

See [.env.example](.env.example). All have working local defaults. The ones that matter most:

| Variable | Default | Purpose |
|---|---|---|
| `MONGODB_URI` / `MONGODB_DB` | `mongodb://localhost:27017` / `supportflow` | Database |
| `GEMINI_API_KEY` | empty | Enables Gemini; empty means simulation mode |
| `LLM_PROVIDER` | `auto` | `auto`, `gemini` or `simulation` |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Model for classification, planning and replies |
| `VECTOR_SEARCH_BACKEND` | `local` | `atlas` uses `$vectorSearch` on MongoDB Atlas |
| `JWT_SECRET` | random per process in dev | **Required (≥ 32 chars) in production** |
| `EMBEDDED_WORKER` | `false` | Run the worker inside the API process |
| `CHAOS_ENABLED` | `false` | Allow chaos experiments (always refused in production) |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | empty | Send traces to an OTLP collector |

## Limitations (honest list)

- **The simulation provider is heuristic.** The evaluation scores (38/38) show that the harness enforces its rules (approvals, grounding, idempotency, fallbacks) on scenarios written alongside those heuristics. They are not a measure of how well a model generalises. The Gemini code path is implemented and falls back safely, but it was not benchmarked here because no API key was available.
- **Embeddings without a key** use a local hashing embedding, which is lexical rather than semantic. With a key, `gemini-embedding-001` is used.
- **No multi-document transactions.** The design assumes a standalone MongoDB, so every critical update is a single-document atomic operation (conditional updates, unique indexes). See the architecture doc.
- **The rate limiter is in-memory**, so it applies per API process.
- **Docker, Redis and Playwright were left out** to keep the project small and easy to run locally. The job queue that Redis would provide is built on MongoDB instead.
