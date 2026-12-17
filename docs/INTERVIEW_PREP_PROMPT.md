# SupportFlow: interview preparation prompt

Copy everything below the line into ChatGPT (or any assistant). It contains the full, accurate description of the project, how it currently runs (Google Gemini + MongoDB Atlas), and instructions for how the assistant should teach and quiz you.

---

## Your role

You are my senior engineering mentor and mock interviewer. I built the project described below, **SupportFlow**, and I will present it in software engineering, backend and AI/ML engineering interviews. Help me understand it deeply, explain it clearly, and defend its design decisions.

How to work with me:

1. First, explain the project back to me in simple terms: the problem, the solution, and the big picture. Then go deeper, one layer at a time: architecture → agent harness → tools → safety → data → reliability → testing.
2. Use the concrete examples and numbers below. Never invent features, metrics or results that are not listed here. If something is not described, say "not described in the project" instead of guessing.
3. After each section, ask me 2–3 interview questions on it, wait for my answers, then grade them: what was good, what was missing, and a model answer.
4. Prepare me for: a 60-second pitch, a 5-minute walkthrough, a whiteboard system-design discussion, deep-dive "why did you do X instead of Y" questions, failure-scenario questions ("what happens if…"), and behavioural questions ("hardest bug", "what would you improve").
5. Be honest about the limitations listed at the end, and teach me how to talk about them confidently rather than hide them.

---

## 1. One-paragraph summary

SupportFlow is an **autonomous AI customer-support agent built on a reusable agent harness**. A customer ticket comes in (for example "My order was supposed to arrive yesterday but I haven't received it"). The system:

- classifies it with Google Gemini (category, intent, priority, sentiment, urgency);
- plans an investigation;
- calls real tools against a simulated e-commerce backend stored in MongoDB (customers, orders, shipping, payments, refunds, company policies);
- adapts its plan to what the tools return;
- pauses for human approval before any sensitive action (refunds, order cancellations, account changes, critical escalations);
- writes a customer reply that is automatically checked so it only contains verified facts;
- stores the complete execution history, which can be watched live in a React dashboard.

The key engineering idea is that **the LLM proposes and deterministic code decides**. The model can only choose from registered tools with validated arguments. Permissions, approvals, refund limits and data scoping are enforced by application code that the model cannot bypass.

## 2. Current running configuration (what is actually live)

- **LLM:** Google Gemini via the official `google-genai` Python SDK. The model is `gemini-3.5-flash-lite`, configurable in Settings. Larger Flash models were tested but were timing out (HTTP 504) at the time, and Gemini 2.5 Flash is closed to new API users.
- **Embeddings:** `gemini-embedding-001`, 768 dimensions.
- **Database:** MongoDB Atlas, a cloud cluster on MongoDB 8.0, the only database.
- **Vector search:** MongoDB Atlas Vector Search (`$vectorSearch`) over knowledge-base chunks. The vector index (`knowledge_chunks_vector`, cosine similarity, 768 dimensions, with filter fields `embedding_model` and `metadata.source_type`) is **created automatically** by the application and resized if the embedding size changes.
- **Verified on the live setup:**
  - Seeding Atlas worked: 14 customers, 15 orders, 18 payments, 37 tickets, 10 knowledge documents embedded with Gemini, 4 users.
  - Semantic search through Atlas worked. The query "my parcel is late, what do you do?" returned the Shipping & Delivery Policy first (score 0.83) with no shared keywords. "I am locked out of my account" returned the Login Troubleshooting Guide and the Account Security Policy.
  - **Delayed-order ticket:** completed and resolved in 36 seconds. It made 9 tool calls and 5 Gemini calls using about 7,700 tokens. The reply cited the real tracking number and the weather delay, and passed the grounding check.
  - **Refund ticket:** Gemini returned HTTP 503 (overloaded) on three calls. The harness fell back to its deterministic playbook and marked the session "degraded" instead of failing. It still paused for approval with critical risk ("Refund $129.99 on payment TXN-30002"). After a supervisor approved, it issued the refund, read it back to verify it, and Gemini wrote the reply (grounded). It completed in 81 seconds.
- There is also a **simulation mode** (no API key). Deterministic heuristics replace Gemini, sessions are clearly labelled "simulation", and tests and CI use it.

## 3. Tech stack and why

| Layer | Technology | Why |
|---|---|---|
| API | Python 3.12, FastAPI, Pydantic v2 | Async, automatic OpenAPI docs, strict validation of every request and every model output |
| Database | MongoDB Atlas, PyMongo's native async driver (`AsyncMongoClient`) | Document model fits tickets, agent state and events; Atlas Vector Search keeps RAG in the same database |
| AI | Google Gemini (`google-genai`): structured JSON output validated against Pydantic schemas; Gemini embeddings | Structured output keeps business decisions out of free text |
| Background work | A custom job queue in MongoDB plus a worker process | Durable, no extra infrastructure; Redis/Celery were deliberately dropped to keep the project simple |
| Auth | JWT in an HttpOnly cookie + CSRF double-submit token; argon2 password hashing; Bearer tokens for API clients | Secure browser sessions, no tokens in localStorage |
| Observability | OpenTelemetry tracing (optional OTLP export), structured JSON logs with redaction | Every agent run, LLM call and tool call is a span |
| Frontend | React 19, TypeScript, Vite, Tailwind CSS v4, TanStack Query, React Router, Recharts, Lucide icons | Dark SaaS dashboard; live updates via Server-Sent Events |
| Testing | Pytest (+ pytest-asyncio, httpx ASGI transport), Vitest + Testing Library, Ruff | 101 backend tests, 5 frontend tests |
| CI | GitHub Actions with a MongoDB service container | Lint, backend tests, frontend build and tests |
| Deployment | Runs locally without Docker (by choice) | Simplicity |

The backend is about 9,300 lines of Python in about 40 files.

## 4. Architecture (big picture)

```
React dashboard (:5173) ──/api proxy──► FastAPI (:8000) ──► MongoDB Atlas
      ▲ Server-Sent Events                  │ enqueue job          ▲
      │                                     ▼                      │
      └────────── live events ◄──── Worker process ────────────────┘
                                      └─ AgentRuntime ─► 23 tools ─► simulated store (MongoDB)
                                                     └─► Gemini (classify / plan / decide / write reply / embed)
```

- **API:** authenticates and authorizes, validates, writes records and enqueues jobs. It never runs a long AI investigation inside an HTTP request.
- **Worker:** claims a job from the `jobs` collection and runs the agent until a stopping point: completed, failed, or waiting for approval. After a human approves, a "resume" job continues the session exactly where it paused.
- **Dashboard:** reads everything from the API. The execution monitor streams events over SSE.

Code layout:
- `backend/app/harness/`: the reusable, domain-agnostic agent framework.
- `backend/app/agent/`: the support agent (planner, Gemini and simulation providers, wiring).
- `backend/app/tools/`: the 23 tools.
- `backend/app/services/`: simulated store, tickets, knowledge/RAG, approvals, analytics, settings.
- `backend/app/api/`: REST endpoints.
- Single-file modules: `backend/app/worker.py`, `chaos.py`, `evaluation.py`.
- `frontend/src/`: `main.tsx`, `api.ts`, `ui.tsx`, and `pages/`.

## 5. The agent harness (the core, reusable part)

The harness knows nothing about customer support. A test suite runs it on a toy domain to prove that.

### 5.1 Lifecycle state machine

States: `QUEUED → PLANNING → RUNNING → (WAITING_FOR_APPROVAL | RETRYING) → COMPLETED | FAILED | CANCELLED`.

- An explicit transition table rejects illegal transitions.
- Every transition is persisted and emitted as an event.
- Agent state is saved with an **optimistic version number**. If two workers ever touch the same session, the second save fails with a ConcurrencyError instead of silently overwriting.

### 5.2 Plan as a dependency graph

A plan is a list of steps. Each step has a tool, arguments, `depends_on` and **bindings**. A binding pulls an argument from an earlier step's result, for example `s3.data.order.order_number`.

Each loop iteration:
1. Check limits.
2. Find ready steps.
3. Resolve bindings.
4. Execute the batch.
5. When nothing is pending, ask the planner for a `PlanUpdate`: add steps, cancel steps, or complete.

This is how the agent **adapts its plan to tool results**.

### 5.3 Execution limits (configurable)

Max iterations 12, max tool calls 30, max duration 300 s, token budget 120,000, max replans 12, max 4 parallel tools.

### 5.4 Tool registry

Each tool is a `ToolSpec` with:
- name and description;
- a Pydantic input model, which becomes a JSON schema;
- a handler function;
- a permission level (read / write / sensitive);
- a risk level (low → critical);
- a timeout and a retry policy;
- an idempotency mode (not applicable / natural / key required);
- a requires-approval flag;
- an optional **verifier**, used for crash recovery;
- live statistics.

The registry discovers tools from a package and validates arguments. Unknown tool names are rejected, so **the model cannot invent tools or run code**.

### 5.5 Executor pipeline (every tool call passes these checks in order)

1. **Lookup:** the tool must be registered.
2. **Validation:** arguments must match the Pydantic schema.
3. **Permission:** the actor's role must reach the tool's level.
4. **Duplicate detection:** the call is fingerprinted from tool + canonical arguments. A repeat returns the earlier result instead of running again.
5. **Approval gate:** code-based `ApprovalPolicy` decides whether approval is needed. If so, it creates an approval request and the session pauses.
6. **Idempotency:** tools that need a key get a deterministic key `tool:session:fingerprint`. A stored result is replayed.
7. **Crash marker:** the call is saved as "running" before it executes.
8. **Circuit breaker + timeout + retry:** one breaker per tool; `asyncio.wait_for` enforces the timeout; exponential backoff with **full jitter**.
9. **Record:** results become **facts with provenance** (each fact stores which tool call produced it).

Read-only steps in a batch run **in parallel**. Write steps run **one at a time**, and the batch stops as soon as a write needs approval.

### 5.6 Failure classification

There are eight kinds: transient, permanent, authentication, authorization, validation, dependency, model, business_rule.

- **Only transient and dependency failures are retried.**
- Tools that need an idempotency key (refunds, cancellations) are **never retried automatically**.
- A business-rule failure, such as "refund window expired", is a correct answer, not an outage. It does not open circuit breakers or count against reliability SLOs.

### 5.7 Resilient LLM wrapper

All model calls go through `ResilientLLM.generate(task, schema)`. It provides a timeout, a circuit breaker, retries with a **retry budget** (so HTTP 429 cannot cause a retry storm), JSON parsing and **Pydantic schema validation**. Invalid output becomes a ModelError and is never executed.

A context builder sends only relevant, size-budgeted context. Customer text and uploaded documents are wrapped in `<<<UNTRUSTED …>>>` fences.

### 5.8 Crash recovery

If a worker dies mid-investigation, its job lease expires and another worker claims the job. Recovery then handles three cases:

- **Calls that succeeded but were never saved into state:** results are **restored from the tool-call record**, so completed work is not repeated. This was a real bug found by a chaos experiment and then fixed.
- **Side-effect calls left "running":** the tool's verifier reads the system back ("did this refund actually happen?"). The result is recorded if it did; otherwise the step is re-queued.
- **Read-only calls left "running":** simply re-queued.

### 5.9 Operator retry

A FAILED session (for example, a tool was down) can be retried from the dashboard. Completed steps are kept, only failed ones re-run, and the iteration budget is reset.

## 6. The support agent (domain layer)

The planner works in phases, replanning after each one:

1. **Triage:**
   - `classify_ticket` produces a structured `TicketClassification`: category (8 categories), secondary categories, intent, priority (critical/high/medium/low), urgency, sentiment, customer impact, required tools, escalation flag and reason, extracted entities (order numbers, transaction refs, amounts, emails), injection flag and confidence.
   - In parallel: `get_customer_details` and `search_previous_tickets`.
2. **Investigate:** Gemini (or the heuristic playbook as fallback) proposes read-only steps based on verified facts so far, for up to 4 rounds. Example: a charge with no linked order → get transaction details → search for an associated order.
3. **Act:** write actions are proposed only when facts justify them. The planner **rejects any refund proposal unless `check_refund_eligibility` returned eligible**.
4. **Respond:** `generate_response` → `draft_chat_response` / `draft_email` → `send_customer_response` → `update_ticket_status`.

**Grounding check.** Every reply is scanned:
- Any order or transaction reference, money amount or date must appear among the verified facts.
- It must not claim a refund or cancellation unless one verifiably happened.
- A failing Gemini draft is replaced by a template built only from facts.
- If the investigation was incomplete, the customer gets a holding message and the session ends as `needs_human`. The agent never guesses.

**Degraded mode.** If Gemini fails (timeout, 503, invalid JSON), the step falls back to deterministic heuristics and the session is marked degraded with the reason recorded. This is never silent.

**Data scoping.** Tools receive the ticket's customer ID from the harness, not from the model. A prompt cannot make a tool read another customer's data.

**Priority** comes from `calculate_priority`, a deterministic score: tier, sentiment, repeated unresolved tickets, legal threats, urgency.

**Finalizer.** Writes a resolution report containing:
- outcome: resolved / escalated / awaiting_customer / draft_ready / needs_human / failed;
- the classification;
- verified facts and assumptions, kept **separate**;
- evidence with policy codes;
- the actions taken;
- the reply and whether it was sent;
- metrics.

## 7. The 23 tools (simulated e-commerce backend in MongoDB)

- **Customer:**
  - `get_customer_details`
  - `get_customer_history`
  - `get_customer_subscription`
  - `update_customer_details` (needs approval)
- **Order:**
  - `get_order_details`
  - `get_order_history`
  - `check_delivery_status`
  - `cancel_order` (needs approval, idempotency key, verifier)
- **Payment:**
  - `get_payment_status`
  - `get_transaction_details`
  - `check_refund_eligibility`
  - `initiate_refund` (critical risk, needs approval, idempotency key, verifier, never auto-retried)
- **Knowledge:** `search_knowledge_base`, `retrieve_company_policy`, `search_previous_tickets`
- **Support:** `classify_ticket`, `calculate_priority`, `generate_response`, `create_escalation`, `update_ticket_status`
- **Communication:** `draft_chat_response`, `draft_email`, `send_customer_response` (needs approval when sensitive)

Business rules in the simulated store: 30-day refund window; gift cards and digital goods are non-refundable; late-delivery refunds after 7 days; escalation if delayed more than 3 days; package considered lost after 7 days without tracking updates; authorization holds release in 7 days.

**Refund safety (a good deep-dive topic):**
1. Look up an existing refund by idempotency key (a unique index).
2. Insert a "pending" refund record.
3. Reserve the money with **one atomic conditional update** on the charge: the refund id is not already present AND `refunded_amount + amount ≤ charged amount`.
4. Mark the refund processed.
5. Read it back to verify.

A chaos test fires 8 concurrent full refunds and exactly one succeeds.

## 8. Five required workflows (all working)

1. **Order tracking:** customer → order → delivery status → shipping policy → accurate reply.
2. **Refund:** order → payment → eligibility → refund policy → recommendation → **approval** → refund → verify.
3. **Payment without an order:** transaction → status → search for an associated order → mismatch → payment policy → resolution → reply.
4. **Locked account:** account status → previous tickets → knowledge base → troubleshooting → escalate if unresolved.
5. **Angry repeat customer:** sentiment → ticket history → repeated failures → higher priority → escalation → empathetic reply.

Extra seeded cases: subscription cancellation, order cancellation, lost package, authorization hold mistaken for a charge, gift-card refund, refund outside the window, and a prompt-injection ticket.

## 9. Knowledge base / RAG

- Upload `.txt` / `.md` / `.pdf`, extract text, chunk (about 900 characters with 150 overlap, section-aware), embed with Gemini, store chunks with embeddings in MongoDB.
- Two search backends behind **one interface**:
  - `AtlasVectorSearch` (production, live now) uses `$vectorSearch`.
  - `LocalVectorSearch` uses NumPy cosine similarity, for local MongoDB and tests.
- Every result carries document ID, title, policy code, source type, chunk text and relevance score.
- Policies have codes (POL-REFUND-001, POL-SHIP-001, POL-PAY-001, POL-ACCT-001, POL-SUB-001, POL-ESC-001). Replies cite policy codes, so the agent separates **company policy** from general model knowledge.
- Uploaded documents are treated as untrusted. Instruction-like content is flagged at upload ("injection_flagged").
- Soft delete; re-index.

## 10. MongoDB data model

20+ collections, each with `$jsonSchema` validators and indexes, created idempotently at startup:

| Collection | Purpose | Notable indexes |
|---|---|---|
| users | staff accounts | email unique |
| customers | customers; subscription embedded | customer_ref, email unique |
| orders | items and shipping embedded (bounded) | order_number unique |
| payments | charges and refunds | transaction_ref unique; idempotency_key unique partial |
| tickets | tickets, classification, escalation | ticket_number unique; idempotency_key unique partial |
| messages | conversation | — |
| knowledge_documents, knowledge_chunks | RAG | Atlas vector index on chunks |
| agent_sessions | AgentState with version for optimistic locking | — |
| agent_executions | event stream | `(session_id, seq)` unique: gap-free and resumable via SSE Last-Event-ID |
| tool_calls | every call with args, result, attempts, error kind | — |
| approval_requests | approvals | `(session_id, step_id)` unique |
| resolution_reports | final reports | — |
| audit_logs | audit trail | — |
| agent_evaluations | evaluation runs and scenarios | — |
| jobs | the queue | dedupe_key unique where `active: true`, so one active job per session |
| idempotency_records | stored results | TTL 7 days |
| api_metrics | per-minute SLI buckets | TTL 30 days |
| settings, workers, counters, chaos_results | config, heartbeats, sequences, experiments | — |

**Design choices:**
- **Embed bounded data** (order items, shipping, subscription). **Reference unbounded data** (messages, events, tool calls, refunds), avoiding unbounded arrays.
- No multi-document transactions are needed. Consistency comes from **single-document atomic operations and unique indexes**:
  - approval decisions use `find_one_and_update` on `status: "pending"`, so only the first approver wins and the second gets HTTP 409;
  - refund reservation;
  - job claiming;
  - versioned agent state.

## 11. Human-in-the-loop approvals

- The approval engine is **independent of the LLM**. A code policy decides:
  - refunds (always; this cannot be disabled in settings);
  - cancellations;
  - account changes;
  - critical escalations;
  - sensitive replies (configurable: sensitive / always / never).
- An approval request stores the action description, risk, customer, the **supporting evidence** (verified facts with their source tool calls) and the arguments.
- The session pauses in WAITING_FOR_APPROVAL. This survives restarts because everything is in MongoDB.
- Only supervisors and admins can decide; agents and analysts get HTTP 403 from the API. Rejection requires a reason. Decider, time, reason and execution result are recorded. Requests expire after 72 hours.
- After a decision, a resume job continues the session from exactly that step.

## 12. Security

- **Roles:** admin, supervisor, agent (sees assigned and unassigned tickets, cannot approve), analyst (read-only). Enforced on **every endpoint** with `require("permission")`; the UI only hides buttons for convenience.
- **Tool-level permissions** are separate from user roles, and the LLM cannot grant itself permissions.
- **Prompt injection, defended in layers:**
  - untrusted-text fencing;
  - a regex detector (for example "ignore all previous instructions", "SYSTEM:", "approval already granted");
  - a flagged ticket is escalated and its reply needs approval;
  - the structural defences: only registered tools with validated arguments, scope from the harness, refund eligibility checked by code, plus human approval.
- **Other controls:**
  - per-IP rate limiting (stricter for login);
  - upload size and type limits;
  - redaction of secrets and PII in logs, events and audit details;
  - a JWT secret of at least 32 characters required in production;
  - secure cookies in production;
  - an audit log of logins, ticket changes, investigations, approvals, settings diffs, knowledge changes and chaos runs.

## 13. Reliability (SRE)

- **Job queue in MongoDB:**
  - leases, with heartbeats extending them;
  - acknowledgement on completion;
  - expired leases reclaimed by any worker;
  - after 5 attempts the job is dead-lettered and the session marked FAILED;
  - duplicate-job prevention via the unique partial index;
  - graceful shutdown: stop claiming, let jobs finish within a grace period, release the rest.
- **Health checks:**
  - `/health/live` checks the process only.
  - `/health/ready` requires MongoDB and also *reports* workers, queue depth and the LLM circuit breaker. A missing worker does not make the API unready, because work queues durably.
- **Errors:** MongoDB errors return HTTP 503 `dependency_unavailable`, never a false success. Structured JSON error format with request IDs.
- **SLIs and SLOs (computed from stored data, shown on the Analytics page):**

| SLI | SLO |
|---|---|
| API availability | ≥ 99.5 % |
| API p95 latency | ≤ 500 ms |
| Agent execution success | ≥ 95 % |
| Tool reliability (excluding correct business-rule refusals) | ≥ 99 % |
| Job processing success | ≥ 99 % |

## 14. Chaos engineering (10 real experiments)

A fault injector hooks into the tool executor and the LLM wrapper. It injects latency, errors, HTTP 429, malformed model output or a simulated worker crash.

Safeguards:
- each experiment runs on an **isolated, freshly seeded database** with a fixed seed;
- experiments are refused unless `CHAOS_ENABLED=true` and the environment is not production;
- each returns machine-readable pass/fail checks.

| Experiment | What it verifies |
|---|---|
| MongoDB failure | 503s; liveness up; readiness down; recovery after reconnect; interrupted investigation resumes |
| Queue without workers | Durable, no duplicates, processed when a worker returns |
| LLM timeout | Timeout, retry, breaker, heuristic fallback, consistent state |
| LLM rate limit (429) | Backoff and retry budget respected |
| Worker crash | Detected; completed steps restored, not repeated; interrupted step re-run; job acknowledged |
| Duplicate tool execution | Same idempotency key gives the original refund; 8 concurrent refunds give exactly 1 |
| Slow tool | Timeout enforced; other requests stay responsive; incomplete investigation marked FAILED (retryable) |
| Concurrent approvals | Exactly one decision |
| Invalid model output | Rejected; an unregistered tool like `drop_database` never runs; an unjustified refund is blocked |
| Partial workflow failure | No unsupported resolution; retry re-runs only the failed step |

**All 10 pass.** Chaos testing found real bugs:
- un-awaited async MongoDB aggregations crashed the readiness endpoint;
- completed steps were repeated after a worker crash;
- a flaky lease-expiry timing problem in a test.

## 15. Evaluation framework (38 scenarios)

The evaluation runs separately from the runtime. Each scenario:
1. creates a ticket in a freshly seeded isolated database;
2. drives the real worker and approval engine (a scripted supervisor approves or rejects);
3. grades from **stored database records**, not from what the agent claims.

- **Categories:** normal (10), ambiguous (3), conflicting information (3), missing details (3), failed tools (3), duplicates (2), unauthorized operations (2), invalid refunds (3), angry customers (2), multiple issues (2), prompt injection (3), missing knowledge (2).
- **Metrics:** classification accuracy, intent accuracy, tool selection, retrieval relevance, response correctness, policy compliance, resolution accuracy, escalation accuracy, latency, tool calls, tokens.
- **Results:**
  - **Simulation provider: 38/38**, all metrics 100 %, average 12.2 tool calls per scenario.
  - **Honest caveat:** the heuristics and the scenarios were written together, so this shows the harness enforces its rules; it does not show a model generalising.
  - A full benchmark with Gemini was started but **did not complete**: it was interrupted while Gemini was returning 503/504 overload errors. Gemini was verified on individual live tickets (section 2) instead. Re-running the benchmark is planned future work.
- The evaluation found real gaps, which were then fixed: two injection phrasings were not detected, and model fallbacks were not being flagged as degraded.

## 16. Frontend dashboard (9 pages + login)

Dark-mode SaaS style (Linear / Vercel inspired). All data comes from the API, with no hard-coded metrics.

1. **Overview:** total, open and resolved tickets; pending approvals; average resolution time; automation rate; CSAT; tickets by status; recent activity.
2. **Inbox:** filters (status, priority, category, sentiment), search, pagination, a "New ticket" customer simulator.
3. **Ticket detail:** customer profile, orders, previous tickets, conversation and replies, classification, the live plan with step statuses, assumptions, proposed resolution, the AI reply with grounded and sent badges and policy codes, verified facts with provenance, retrieved evidence, expandable tool-call history, approval controls, investigate / retry / status actions.
4. **Execution monitor:** session list; live SSE stream; current state; active tool; tool input and output; duration; retries; errors; tokens; model latency; current plan; clickable events.
5. **Approval center:** pending approvals with evidence and approve/reject (reason required to reject), plus history.
6. **Knowledge base:** upload, add policy, semantic search with scores and sources, document list, chunk viewer, delete, re-index.
7. **Tool registry:** tools grouped by category with permission, risk, approval and idempotency badges, input schemas, execution policy, statistics (calls, success rate, failures by kind, average duration), circuit state.
8. **Analytics:** resolution, automation and escalation rates; charts of tickets per day, tokens per day, tool usage and categories; the SLO table; evaluation runs with per-scenario results; chaos experiments with run buttons.
9. **Settings:** AI provider and model, timeouts, execution limits, retry policy, approval requirements, per-tool enable/approval overrides, system-prompt overrides, versioned saves; user management for admins.

## 17. Testing (actually run)

- **Backend: 101 tests pass**, covering:
  - harness unit tests (lifecycle, retry, breaker, registry, plans, context, Atlas index logic with a fake collection);
  - runtime tests on a toy domain (replanning, retries, permissions, timeouts, approval pause/resume, duplicates, limits, crash recovery, operator retry);
  - API integration tests against a real isolated MongoDB (login, CSRF, an RBAC matrix, idempotent ticket creation, the full refund workflow with approval and SSE, rejected cancellation, knowledge upload and search, settings guardrails, analytics);
  - all 10 chaos experiments and all 38 evaluation scenarios.
- **Frontend: 5 Vitest tests** (API client CSRF and error handling, formatting, badges, loading/error/data states). The TypeScript build is clean.
- Ruff lint is clean. GitHub Actions CI is defined.
- Tests always use local, isolated databases, never the Atlas production data.

## 18. Key design decisions and trade-offs (expect "why" questions)

- **A custom harness instead of LangChain/LangGraph.** Full control over safety, persistence and recovery, which is the point of the project. Trade-off: more code to maintain.
- **"LLM proposes, code decides."** Structured output plus validation plus code-enforced policy, so a hallucination or prompt injection cannot move money.
- **A MongoDB job queue instead of Redis/Celery.** One less service. Durability comes from leases and a unique index. Trade-off: polling latency (about 1 s) and lower throughput than a dedicated broker.
- **Atomic single-document updates instead of transactions.** Works on any MongoDB. Trade-off: careful operation ordering (refund: insert pending → atomic reserve → mark processed → verify).
- **Phased planner with replanning** instead of one giant prompt: smaller, cheaper, testable LLM calls and a fallback for each phase.
- **A deterministic simulation provider:** runnable and testable without a key; also the fallback path when Gemini fails.
- **Business-rule refusals are not errors:** correct reliability metrics and circuit-breaker behaviour.
- **Fewer, larger files:** easier to learn and explain.

## 19. Honest limitations and future work

- The Gemini benchmark is not completed (interrupted by Gemini overload). The simulation benchmark's 100 % is not a model-quality claim.
- `gemini-3.5-flash-lite` was chosen for availability. Larger models were timing out during testing.
- The rate limiter is in-memory, so per process; Redis would make it distributed.
- No Docker and no Playwright browser tests (deliberately skipped for simplicity).
- Prompt-injection detection is regex-based. It is a first layer; the real protection is structural.
- The e-commerce backend is simulated. Real integrations would sit behind the same tool interfaces.
- **Future work:**
  - complete the Gemini benchmark and compare models;
  - LLM-as-judge for reply quality;
  - a distributed rate limiter;
  - containerisation;
  - multi-agent hand-off;
  - streaming replies.

## 20. Example end-to-end walkthrough (for "walk me through a request")

Ticket: *"The AeroSound Pro headphones from order ORD-10002 stopped working after a few days. I'd like a refund please."*

1. `POST /api/tickets` stores the ticket (with an idempotency key header) and enqueues an "investigate" job. The session is QUEUED.
2. The worker claims the job (lease plus heartbeat). The session moves to PLANNING and the initial plan is s1 `classify_ticket`, s2 `get_customer_details`, s3 `search_previous_tickets` (after s1).
3. RUNNING. Gemini classifies the ticket as refund_request / request_refund. The planner proposes `get_order_details(ORD-10002)`, `get_payment_status`, `check_refund_eligibility` and `retrieve_company_policy(POL-REFUND-001)`. The read-only calls run in parallel.
4. Eligibility comes back eligible: delivered 6 days ago, within the 30-day window, refundable category. Only now may the planner propose `initiate_refund(TXN-30002, 129.99)`.
5. The executor sees a sensitive, critical-risk tool. The approval policy creates an approval request with evidence. The session moves to WAITING_FOR_APPROVAL and the job is acknowledged.
6. A supervisor opens the Approval Center, reviews the evidence and approves. An agent-role user trying to approve gets HTTP 403. A second concurrent approval gets HTTP 409.
7. A resume job runs. The refund executes with its idempotency key and atomic reservation, and is read back for verification. A fact `refund.status = processed` is recorded with its provenance.
8. Respond phase:
   - Gemini drafts the reply;
   - the grounding check confirms every amount and reference is verified;
   - a chat draft is created and sent through the simulated channel;
   - the ticket is resolved.
9. The finalizer writes the resolution report and the session is COMPLETED / resolved. All 50+ events are in `agent_executions` and were streamed live to the monitor over SSE.

---

**Start now:** give me the simple explanation (section 1 level), then ask whether I'm ready for the architecture deep dive.
