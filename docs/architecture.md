# SupportFlow architecture

This document explains how SupportFlow is built and why. Read it alongside the code: every section names the file that implements it.

## 1. System overview

```
 React dashboard (Vite, :5173) ──/api proxy──►  FastAPI (:8000)  ──►  MongoDB
        ▲  SSE: /agent/sessions/{id}/events          │  enqueue job        ▲
        │                                            ▼                     │
        └──────────────── events ◄─────────  Worker (python -m app.worker) ─┘
                                               └─ AgentRuntime ─► tools ─► simulated store (MongoDB)
                                                              └─► Gemini / simulation provider
```

- The **API** validates and authorizes requests and enqueues work. It never runs a long agent investigation inside a request.
- The **worker** claims jobs from the `jobs` collection and runs `AgentRuntime.run(session_id)` until the next stopping point: done, failed, or waiting for approval.
- **MongoDB** is the only datastore. It holds domain data, agent state, execution events, the job queue, idempotency records and metrics.
- The **dashboard** reads everything through the REST API and streams live execution events over Server-Sent Events.

## 2. The agent harness (`backend/app/harness/`)

The harness knows nothing about customer support. `tests/test_runtime.py` runs it on a toy domain to prove that.

### Lifecycle (`state.py`)

```
QUEUED → PLANNING → RUNNING ⇄ PLANNING (replan)
                     │  ├─► WAITING_FOR_APPROVAL ─► RUNNING (approved or rejected; resumed by a new job)
                     │  └─► RETRYING ─► RUNNING                (operator retry of a FAILED session)
                     └─► COMPLETED | FAILED | CANCELLED
```

- Transitions are checked against `ALLOWED_TRANSITIONS`. Each transition is persisted and emitted as a `state_transition` event.
- The chaos suite replays these events and checks that every one was legal.
- State is saved with an optimistic `version` check. If two workers ever touch one session, the second gets a `ConcurrencyError` and does not overwrite the first.

### The loop (`runtime.py`)

1. `_enter` resumes from whatever state was persisted:
   - QUEUED: create the initial plan.
   - WAITING_FOR_APPROVAL: read the decision.
   - An active state left behind by a dead worker: recover.
2. `_loop` repeats until the plan is complete. Each pass:
   - checks the limits (iterations, tool calls, duration, token budget, replans);
   - takes the steps whose dependencies are satisfied;
   - resolves argument bindings such as `s3.data.order.order_number`;
   - hands the batch to the executor.
3. When no steps are pending, the **planner** is asked for a `PlanUpdate`. It can add steps, cancel steps, or declare the plan complete. Added steps are validated: the tool must be registered, the arguments must be valid, and the dependencies must exist.
4. `_finalize` calls the domain `Finalizer`, which writes the resolution report and updates the ticket. It then moves the session to COMPLETED or FAILED.

### Executor pipeline (`executor.py`)

Each step passes through these checks in order. Any check can stop it.

| Stage | Purpose |
|---|---|
| Registry lookup | Unknown tool → `UnknownToolError` (the model cannot invent tools) |
| Argument validation | Pydantic model per tool → `ToolValidationError` |
| Permission | `ToolPermissionPolicy`: the actor's role must reach the tool's level (read / write / sensitive) |
| Duplicate detection | A fingerprint of tool + canonical args. A repeat call reuses the earlier result instead of running again. |
| Approval gate | `ApprovalPolicy` decides. If approval is needed, it creates an approval request and the session pauses. The gate is code, not model output. |
| Idempotency | `key_required` tools (refunds, cancellations) get a deterministic key `tool:session:fingerprint`; a stored result is replayed |
| Crash marker | The tool call is saved as `running` before it executes, so a crash can be detected afterwards |
| Breaker + timeout + retry | One circuit breaker per tool. `asyncio.wait_for` enforces the timeout. Retries apply only to transient and dependency failures, with full jitter. Key-required tools are never retried automatically. |
| Record | Facts are stamped with `source_tool` and `source_call_id` (provenance). Stats and events are recorded. |

- Read-only steps in a batch run **in parallel**, up to `max_parallel_tools`.
- Writes run **one at a time**. A batch stops as soon as a write needs approval.

### Failure classification (`errors.py`)

There are eight kinds: transient, permanent, authentication, authorization, validation, dependency, model, and business_rule. Only **transient** and **dependency** failures are retried. A business-rule failure, such as "refund window expired", is a correct answer, not an outage. It does not count against reliability SLOs or open a circuit breaker.

### Crash recovery (`runtime.py::_recover`)

When a worker dies mid-run, the job's lease expires and another worker claims it. Recovery then handles three cases:

- **Calls that succeeded but whose state was never saved.** Their results are restored from the `tool_calls` record, so completed work is not repeated.
- **Calls left `running` that have side effects.** The tool's **verifier** reads the system back. Did the refund or cancellation actually happen? If it did, the result is recorded. If not, the step is re-queued.
- **Read-only calls left `running`.** They are simply re-queued.

The `worker-crash` chaos experiment kills a worker during an investigation and checks all three cases.

### LLM wrapper (`llm.py`)

`ResilientLLM.generate(task, schema)` is the only path to a model. It adds:

- a timeout and a circuit breaker;
- retries with a retry budget, so a 429 cannot turn into a retry storm;
- JSON parsing and **Pydantic schema validation**. Invalid output becomes a `ModelError`; it is never executed.

`ContextBuilder` gives the model only the relevant, budgeted context. Customer text and uploaded documents are wrapped in `<<<UNTRUSTED …>>>` fences.

## 3. The support agent (`backend/app/agent/`)

`SupportPlanner` works in phases. It replans after each one:

1. **Triage.** `classify_ticket` produces a structured `TicketClassification` (category, intent, priority, urgency, sentiment, impact, escalation, entities, injection flag). In parallel it calls `get_customer_details` and `search_previous_tickets`.
2. **Investigate.** The model, or the heuristic playbook, proposes read-only steps from the verified facts so far. There are up to 4 rounds, so the plan adapts. Example: a charge with no `order_id` leads to `get_transaction_details`, then searching for an associated order.
3. **Act.** Write actions are proposed only when the facts justify them. The planner itself rejects a refund proposal unless `check_refund_eligibility` returned eligible.
4. **Respond.** `generate_response` → `draft_chat_response` / `draft_email` → `send_customer_response` → `update_ticket_status`.

**Grounding.**

- Every reply is checked by `grounding_violations`. Any order or transaction reference, amount or date in the reply must appear among the verified facts. The reply must not claim a refund or cancellation unless one verifiably happened.
- A failing model draft is replaced by a template built only from facts.
- If the investigation was incomplete (for example, a tool was down), the customer receives a holding message and the session ends as `needs_human`. The agent does not guess.

**Data scoping.** Tools receive a `scope` (ticket id, customer id) from the harness, not from the model. A tool cannot read another customer's orders, even if the ticket text asks it to.

## 4. Tools (`backend/app/tools/`)

| Category | Tools | Notes |
|---|---|---|
| customer | get_customer_details, get_customer_history, get_customer_subscription, **update_customer_details** | update needs approval |
| order | get_order_details, get_order_history, check_delivery_status, **cancel_order** | cancel: approval, idempotency key, verifier |
| payment | get_payment_status, get_transaction_details, check_refund_eligibility, **initiate_refund** | refund: critical risk, approval, idempotency key, verifier, never auto-retried |
| knowledge | search_knowledge_base, retrieve_company_policy, search_previous_tickets | results carry document id, title, policy code, score |
| support | classify_ticket, calculate_priority, generate_response, create_escalation, update_ticket_status | priority is scored from data, not from model judgement |
| communication | draft_chat_response, draft_email, **send_customer_response** | send needs approval when sensitive (configurable) |

**Refund safety** (`services/commerce.py::initiate_refund`):

1. Look up an existing refund by idempotency key.
2. Insert a `pending` refund. The key has a unique index.
3. Reserve the amount with **one conditional atomic update** on the charge: the refund id is not already present, and `refunded_amount + amount ≤ amount`.
4. Mark the refund processed.
5. Read it back to verify.

In the chaos suite, eight concurrent full refunds produce exactly one success.

## 5. MongoDB design (`backend/app/db.py`)

Collections have `$jsonSchema` validators (validationLevel `moderate`) and are created idempotently by `initialize_database`.

| Collection | Key fields | Indexes |
|---|---|---|
| users | email, role, password_hash (argon2), active | email unique |
| customers | customer_ref, tier, account_status, subscription (embedded) | customer_ref, email unique |
| orders | order_number, customer_id, status, items (embedded, bounded), shipping (embedded) | order_number unique; (customer_id, placed_at) |
| payments | transaction_ref, kind charge/refund, parent_payment_id, refunded_amount, refund_ids, idempotency_key | transaction_ref unique; idempotency_key unique (partial) |
| tickets | ticket_number, customer_id, status, category, priority, classification, escalation, latest_session_id | ticket_number unique; (status, priority, created_at); idempotency_key unique (partial) |
| messages | ticket_id, author_type, kind (message/draft/internal_note), status | (ticket_id, created_at) |
| knowledge_documents | title, source_type, policy_code, content, checksum, injection_flagged, deleted_at (soft delete) | policy_code unique (partial) |
| knowledge_chunks | document_id, chunk_index, text, embedding, embedding_model, metadata | (document_id, chunk_index) unique; Atlas vector index in production |
| agent_sessions | ticket_id, status, state (AgentState), version, event_seq, outcome, metrics | (ticket_id, created_at); status |
| agent_executions | session_id, seq, type, payload (redacted) | (session_id, seq) unique: a gap-free event stream |
| tool_calls | session_id, step_id, tool, args, status, attempts, result, error_kind, idempotency_key, approval_id | (session_id, started_at); (tool, status) |
| approval_requests | session_id, step_id, tool, args, risk, evidence, status, decided_by, executed | (session_id, step_id) unique; (status, requested_at) |
| resolution_reports | session_id, outcome, classification, verified_facts, assumptions, evidence, actions, response | session_id unique |
| audit_logs | actor, action, resource_type/id, details (redacted), ip | created_at; (resource_type, resource_id) |
| agent_evaluations | kind run/scenario, run_id, summary / grades | run_id |
| jobs | type, session_id, status, lease_owner, lease_expires_at, attempts, dedupe_key, active | dedupe_key unique where active: one active job per session |
| idempotency_records | key, result | key unique; TTL 7 days |
| api_metrics | per-minute bucket of request counts and a latency histogram | bucket unique; TTL 30 days |
| settings, workers, counters, chaos_results | runtime config (versioned), worker heartbeats, sequences, experiment results | |

**Design choices:**

- Embedding is used only for bounded data: order items, shipping and the customer's subscription.
- Anything that grows without limit lives in its own collection with a reference: messages, events, tool calls and refunds.
- No transactions are used, so the project runs on a standalone `mongod`. Consistency comes from single-document atomic updates and unique indexes, including:
  - approval decisions: `find_one_and_update` on `status: "pending"`;
  - refund reservation;
  - job claiming;
  - versioned session state.

## 6. Reliability

| Concern | Mechanism |
|---|---|
| Durable work | `jobs` collection. A claim sets a lease, a heartbeat extends it, `done` acknowledges it. Expired leases are reclaimed by any worker. After `JOB_MAX_ATTEMPTS` the job moves to `dead` (dead-letter) and the session to FAILED. |
| Duplicate tasks | A unique partial index on `dedupe_key` where `active: true`. Investigating twice returns the existing session. |
| Graceful shutdown | The worker stops claiming, lets the current jobs finish within a grace period and releases unfinished leases. |
| Dependency failures | MongoDB errors become HTTP 503 `dependency_unavailable`; a write never reports false success. The LLM and each tool have timeouts, budgeted retries and circuit breakers. |
| Health | `/health/live` is the process only. `/health/ready` needs MongoDB and also *reports* workers, queue depth and the LLM breaker. A missing worker does not make the API unready, because work queues durably. |
| Observability | OpenTelemetry spans for the agent run, planning, each tool and each LLM call (OTLP exporter optional). JSON logs with trace ids. Redaction of secrets, tokens and PII in logs, events and audit details. |

### SLIs and initial SLOs (`services/analytics.py`, shown on the Analytics page)

| SLI | Objective | Why this target |
|---|---|---|
| API availability (non-5xx / all requests) | ≥ 99.5 % | A single-instance internal tool without redundancy; 99.5 % allows about 3.6 h of failure a month while still flagging real problems |
| API latency p95 | ≤ 500 ms | Dashboard reads are simple indexed queries; agent work is asynchronous, so request latency should stay low |
| Agent execution success (COMPLETED / terminal) | ≥ 95 % | Some FAILED sessions are correct (tools down, investigation incomplete → needs a human); 95 % separates "working as designed" from regressions |
| Tool reliability (success / success + infrastructure failures) | ≥ 99 % | Business-rule and validation refusals are excluded. Only transient, dependency, permanent and model failures count. |
| Job processing success (done / done + dead) | ≥ 99 % | A dead-lettered job means a customer waited for nothing; it should be rare |

These are starting points measured from the local, simulated system. They should be revisited once real traffic exists.

## 7. Chaos engineering (`backend/app/chaos.py`)

- A `FaultInjector` hooks into the tool executor and the LLM wrapper. It can inject latency, errors, HTTP 429s, malformed model output or a simulated worker crash.
- Experiments run in an isolated database (`<db>_chaos`) that is reseeded for every run.
- A fixed seed makes runs reproducible.
- Experiments are refused unless `CHAOS_ENABLED=true` and `ENVIRONMENT` is not production.
- Each experiment returns machine-readable checks.

| Experiment | Verified |
|---|---|
| mongodb-failure | API returns 503 rather than false success; liveness stays up; readiness reports MongoDB down; recovery after reconnect; the interrupted investigation resumes |
| queue-without-worker | Tasks queue durably (no duplicates, not lost); readiness reports missing workers; processing resumes when a worker returns |
| llm-timeout | Timeout enforced, retried, breaker opens, then heuristic fallback; the session completes degraded with consistent state |
| llm-rate-limit | Backoff applied, retry budget caps attempts, no retry storm |
| worker-crash | Crash detected; completed steps restored, not re-run; the interrupted step re-run; the job is acknowledged after recovery |
| duplicate-tool-execution | Same key gives the original refund; 8 concurrent refunds give exactly one |
| slow-tool | Tool timeout enforced, other requests stay responsive, the incomplete investigation is marked FAILED (retryable) |
| concurrent-approvals | Two approvers at once: exactly one decision recorded, the other gets HTTP 409 |
| invalid-model-output | Non-JSON or invalid plans are rejected; unregistered tools and unjustified refunds never run; errors recorded |
| partial-workflow-failure | One tool fails mid-investigation, no unsupported resolution; an operator retry re-runs only the failed step |

## 8. Security

- **Authentication.**
  - Browsers use a JWT in an HttpOnly, SameSite=Lax cookie (Secure in production) plus a double-submit CSRF token on every write.
  - API clients use a Bearer token.
  - Passwords are hashed with argon2.
  - In production a JWT secret of at least 32 characters is required.
- **Authorization.** `ROLE_PERMISSIONS` is checked on every endpoint (`require("approvals:decide")` and so on). The UI only hides buttons for convenience.
- **Tool-level permissions are separate.** The agent acts with a fixed service role. Approval policy decides sensitive actions. Settings can tighten tools but can never remove approval from refunds.
- **Prompt injection.**
  - Untrusted text is fenced, and a regex detector flags injection attempts in tickets and in uploaded documents.
  - A flagged ticket is escalated, and its reply needs approval.
  - The bigger defence is structural: the model can only propose registered tools with validated arguments; scope comes from the harness; money moves only after an independent eligibility check **and** a human approval.
- **Abuse limits.** Per-client-IP rate limits (stricter for login), upload size and type limits, execution limits, idempotency keys.
- **Audit.** Logins, ticket changes, investigations, approvals, settings changes (with a diff), knowledge changes and chaos runs are written to `audit_logs`.

## 9. Evaluation (`backend/app/evaluation.py`)

There are 38 scenarios. They cover normal requests, ambiguous ones, conflicting information, missing details, failed tools, duplicates, unauthorized operations, invalid refunds, angry customers, multiple issues, prompt injection and missing knowledge.

- Each scenario creates a ticket in a freshly seeded isolated database and drives the real worker and approval engine (a scripted supervisor approves or rejects).
- It then grades the **stored records**: tool calls, the resolution report, processed refunds, ticket state and approval records.
- Metrics: classification, intent, tool selection, retrieval relevance, response correctness, policy compliance, resolution, escalation, latency, tool calls and tokens.

The report is written to `docs/benchmark-report.md`. Note its caveat: with the simulation provider, a perfect score shows the harness enforces its rules. It does not show that a model generalises.
