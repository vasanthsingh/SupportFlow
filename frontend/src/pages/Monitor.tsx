import { useQuery } from "@tanstack/react-query";
import { Radio } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useParams } from "react-router";

import { api, type ExecutionEvent, type SessionSummary } from "../api";
import { ago, Badge, Card, cx, Empty, Json, num, PageHeader, Query, Stat } from "../ui";
import { PlanList } from "./TicketDetail";

const TERMINAL = ["COMPLETED", "FAILED", "CANCELLED"];

/** Server-Sent Events from GET /api/agent/sessions/{id}/events (the stream replays history, then follows live). */
function useEventStream(sessionId: string | undefined) {
  const [events, setEvents] = useState<ExecutionEvent[]>([]);
  const [live, setLive] = useState(false);
  useEffect(() => {
    setEvents([]);
    if (!sessionId) return;
    const source = new EventSource(`/api/agent/sessions/${sessionId}/events`);
    source.onopen = () => setLive(true);
    source.onmessage = (e) => {
      const ev = JSON.parse(e.data) as ExecutionEvent;
      setEvents((prev) => (prev.some((p) => p.seq === ev.seq) ? prev : [...prev, ev]));
    };
    source.addEventListener("end", () => { setLive(false); source.close(); });
    source.onerror = () => setLive(false); // EventSource reconnects by itself using Last-Event-ID
    return () => source.close();
  }, [sessionId]);
  return { events, live };
}

export default function Monitor() {
  const { id } = useParams();
  const navigate = useNavigate();
  const sessions = useQuery({
    queryKey: ["sessions"],
    queryFn: () => api<{ items: SessionSummary[] }>("/agent/sessions", { query: { limit: 40 } }),
    refetchInterval: 5_000,
  });
  const selected = id ?? sessions.data?.items[0]?.id;
  return (
    <>
      <PageHeader title="Agent execution monitor" subtitle="Live state, plan, tool calls and model usage per session (Server-Sent Events)" />
      <div className="grid gap-6 xl:grid-cols-[300px_1fr]">
        <Card title="Sessions" pad={false} className="max-h-[calc(100vh-140px)] overflow-y-auto">
          <Query q={sessions}>
            {(d) => d.items.length === 0 ? <Empty title="No agent sessions yet" hint="Investigate a ticket to start one." /> : (
              <ul className="divide-y divide-zinc-800/70">
                {d.items.map((s) => (
                  <li key={s.id}>
                    <button onClick={() => navigate(`/monitor/${s.id}`)}
                      className={cx("w-full px-4 py-2.5 text-left hover:bg-zinc-900/60", s.id === selected && "bg-zinc-800/50")}>
                      <div className="flex items-center gap-2">
                        <span className="font-mono text-xs text-zinc-300">{s.ticket_number}</span>
                        <Badge>{s.status}</Badge>
                        {s.degraded && <Badge tone="amber">degraded</Badge>}
                      </div>
                      <div className="mt-0.5 flex justify-between text-[11px] text-zinc-500">
                        <span>{s.outcome ?? s.phase ?? ""}</span><span>{ago(s.updated_at)}</span>
                      </div>
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </Query>
        </Card>
        {selected ? <SessionView key={selected} id={selected} /> : <Card><Empty title="Select a session" /></Card>}
      </div>
    </>
  );
}

function SessionView({ id }: { id: string }) {
  const { events, live } = useEventStream(id);
  const session = useQuery({
    queryKey: ["session", id],
    queryFn: () => api(`/agent/sessions/${id}`),
    refetchInterval: (q) => (TERMINAL.includes((q.state.data as any)?.status) ? false : 1500),
  });
  const [picked, setPicked] = useState<number | null>(null);

  const derived = useMemo(() => {
    let status = "QUEUED";
    let active: ExecutionEvent | null = null;
    let retries = 0, tokens = 0, llmCalls = 0, llmLatency = 0;
    const errors: ExecutionEvent[] = [];
    for (const e of events) {
      if (e.type === "state_transition") status = e.payload.to;
      if (e.type === "tool_started") active = e;
      if (["tool_completed", "tool_failed"].includes(e.type) && active?.payload.step_id === e.payload.step_id) active = null;
      if (e.type === "tool_retry") retries++;
      if (["tool_failed", "tool_rejected", "session_error", "limit_exceeded"].includes(e.type) || (e.type === "llm_call" && !e.payload.ok)) errors.push(e);
      if (e.type === "llm_call") { tokens += e.payload.total_tokens; llmCalls++; llmLatency += e.payload.latency_ms; }
    }
    if (TERMINAL.includes(status) || status === "WAITING_FOR_APPROVAL") active = null;
    const first = events[0]?.created_at, last = events.at(-1)?.created_at;
    const elapsed = first && last ? (new Date(last).getTime() - new Date(first).getTime()) / 1000 : 0;
    return { status, active, retries, tokens, llmCalls, llmLatency, errors, elapsed };
  }, [events]);

  const s: any = session.data;
  const focus = picked !== null ? events.find((e) => e.seq === picked) : derived.active ?? events.at(-1);
  return (
    <div className="min-w-0 space-y-6">
      <div className="flex flex-wrap items-center gap-3 text-xs text-zinc-500">
        <span className="font-mono">session {id}</span>
        {s && <Link className="text-indigo-300 hover:underline" to={`/tickets/${s.ticket_id}`}>{s.ticket_number} · {s.subject}</Link>}
        <span className={cx("ml-auto flex items-center gap-1.5", live ? "text-emerald-400" : "text-zinc-500")}>
          <Radio className="size-3.5" />{live ? "live" : "stream closed"}
        </span>
      </div>
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <Stat label="Execution state" value={<Badge>{s?.status ?? derived.status}</Badge>} hint={s?.outcome ?? s?.phase} />
        <Stat label="Active tool" value={<span className="font-mono text-base">{derived.active?.payload.tool ?? "—"}</span>} />
        <Stat label="Duration" value={`${num(s?.metrics?.active_seconds ?? derived.elapsed, 2)} s`} hint="active execution time" />
        <Stat label="Tool calls / retries" value={`${s?.state?.tool_calls ?? "—"} / ${derived.retries}`} />
        <Stat label="Tokens" value={num(s?.state?.usage?.total_tokens ?? derived.tokens)}
          hint={s?.provider === "simulation" ? "estimated (simulation provider)" : s?.provider} />
        <Stat label="Model calls" value={num(derived.llmCalls)} />
        <Stat label="Avg model latency" value={derived.llmCalls ? `${num(derived.llmLatency / derived.llmCalls, 1)} ms` : "—"} />
        <Stat label="Errors" value={num(derived.errors.length)} />
      </div>
      <div className="grid gap-6 2xl:grid-cols-2">
        <Card title={`Current plan${s?.state?.plan ? ` (revision ${s.state.plan.revision})` : ""}`}>
          {s?.state?.plan?.steps?.length ? <PlanList steps={s.state.plan.steps} /> : <Empty title="No plan yet" />}
        </Card>
        <Card title={focus ? `Event #${focus.seq} · ${focus.type}` : "Event detail"}>
          {focus ? <Json value={focus.payload} className="max-h-96" /> : <Empty title="Waiting for events" />}
        </Card>
      </div>
      <Card title={`Event stream (${events.length})`} pad={false}>
        {events.length === 0 ? <Empty title="No events yet" /> : (
          <ol className="max-h-[420px] divide-y divide-zinc-800/70 overflow-y-auto font-mono text-xs">
            {[...events].reverse().map((e) => (
              <li key={e.seq}>
                <button onClick={() => setPicked(e.seq)} className={cx("flex w-full gap-3 px-4 py-1.5 text-left hover:bg-zinc-900/60", picked === e.seq && "bg-zinc-800/50")}>
                  <span className="w-8 text-zinc-600">{e.seq}</span>
                  <span className={cx("w-40 shrink-0", e.type.includes("fail") || e.type.includes("error") || e.type.includes("reject") ? "text-rose-300"
                    : e.type.startsWith("approval") ? "text-amber-300" : e.type === "state_transition" ? "text-violet-300" : "text-zinc-300")}>{e.type}</span>
                  <span className="truncate text-zinc-500">{summarize(e)}</span>
                  <span className="ml-auto shrink-0 text-zinc-600">{new Date(e.created_at).toLocaleTimeString()}</span>
                </button>
              </li>
            ))}
          </ol>
        )}
      </Card>
    </div>
  );
}

function summarize(e: ExecutionEvent): string {
  const p = e.payload ?? {};
  switch (e.type) {
    case "state_transition": return `${p.from} → ${p.to}${p.reason ? ` (${p.reason})` : ""}`;
    case "tool_started": return `${p.step_id} ${p.tool}(${JSON.stringify(p.args)})`;
    case "tool_completed": return `${p.step_id} ${p.tool}: ${p.summary ?? "ok"} · ${p.duration_ms} ms`;
    case "tool_failed": return `${p.step_id} ${p.tool}: ${p.error_kind} — ${p.error}`;
    case "tool_retry": return `${p.tool} attempt ${p.attempt} after ${p.error_kind}, waiting ${p.delay_s}s`;
    case "llm_call": return `${p.task} via ${p.provider} · ${p.total_tokens} tokens · ${p.latency_ms} ms${p.ok ? "" : ` · ${p.error_kind}`}`;
    case "plan_created": return `${p.plan?.steps?.length ?? 0} steps`;
    case "plan_updated": return `${p.trigger}: +${p.added_steps?.length ?? 0} steps${p.reason ? ` — ${p.reason}` : ""}`;
    case "approval_requested": return `${p.tool} needs approval (${p.risk}): ${p.reason}`;
    case "approval_resolved": return `${p.status} by ${p.decided_by ?? "?"}`;
    case "session_finalized": return `${p.outcome}: ${p.summary ?? ""}`;
    default: return JSON.stringify(p).slice(0, 160);
  }
}
