import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Activity, Bot, CheckCircle2, Circle, Loader2, Play, RotateCcw, ShieldAlert, User as UserIcon, XCircle } from "lucide-react";
import { useState } from "react";
import { Link, useParams } from "react-router";

import { api, type Approval, can, type PlanStep, type ToolCall, useUser } from "../api";
import { ago, Badge, Button, Card, cx, dateTime, Empty, ErrorState, inputClass, Json, PageHeader, Query } from "../ui";
import { ApprovalCard } from "./Approvals";

const ACTIVE = ["QUEUED", "PLANNING", "RUNNING", "RETRYING"];

export default function TicketDetail() {
  const { id } = useParams();
  const q = useQuery({
    queryKey: ["ticket", id],
    queryFn: () => api(`/tickets/${id}`),
    // Poll while the agent is working so the page fills in as it investigates.
    refetchInterval: (query) => (ACTIVE.includes((query.state.data as any)?.session?.status) ? 1500 : 15_000),
  });
  return <Query q={q}>{(d: any) => <Detail d={d} />}</Query>;
}

function Detail({ d }: { d: any }) {
  const user = useUser();
  const qc = useQueryClient();
  const { ticket, customer, session, report } = d;
  const refresh = () => qc.invalidateQueries({ queryKey: ["ticket", ticket.id] });
  const investigate = useMutation({ mutationFn: () => api(`/tickets/${ticket.id}/investigate`, { body: {} }), onSuccess: refresh });
  const retry = useMutation({ mutationFn: () => api(`/agent/sessions/${session.id}/retry`, { body: {} }), onSuccess: refresh });
  const setStatus = useMutation({ mutationFn: (status: string) => api(`/tickets/${ticket.id}`, { method: "PATCH", body: { status } }), onSuccess: refresh });
  const busy = session && ACTIVE.includes(session.status);
  const pending = (d.approvals as Approval[]).filter((a) => a.status === "pending");

  return (
    <>
      <PageHeader
        title={ticket.subject}
        subtitle={
          <span className="flex flex-wrap items-center gap-2">
            <span className="font-mono">{ticket.ticket_number}</span> · {ticket.channel} · opened {ago(ticket.created_at)}
            <Badge>{ticket.status}</Badge>
            {ticket.priority && <Badge>{ticket.priority}</Badge>}
            {ticket.category && <Badge tone="gray">{ticket.category}</Badge>}
            {ticket.sentiment && <Badge>{ticket.sentiment}</Badge>}
          </span>
        }
        actions={
          <>
            {can(user, "tickets:write") && (
              <select className={inputClass + " w-auto"} value="" onChange={(e) => e.target.value && setStatus.mutate(e.target.value)}>
                <option value="">Set status…</option>
                {["open", "pending_customer", "escalated", "resolved", "closed"].map((s) => <option key={s} value={s}>{s.replaceAll("_", " ")}</option>)}
              </select>
            )}
            {session && <Link to={`/monitor/${session.id}`}><Button><Activity className="size-4" />Monitor</Button></Link>}
            {can(user, "agent:run") && session?.status === "FAILED" && (
              <Button onClick={() => retry.mutate()} disabled={retry.isPending}><RotateCcw className="size-4" />Retry failed steps</Button>
            )}
            {can(user, "agent:run") && !busy && session?.status !== "WAITING_FOR_APPROVAL" && (
              <Button variant="primary" onClick={() => investigate.mutate()} disabled={investigate.isPending}>
                <Play className="size-4" />{session ? "Re-investigate" : "Investigate with AI"}
              </Button>
            )}
          </>
        }
      />
      {[investigate.error, retry.error, setStatus.error].filter(Boolean).map((e, i) => <div key={i} className="mb-4"><ErrorState error={e} /></div>)}

      <div className="grid gap-6 xl:grid-cols-3">
        <div className="space-y-6 xl:col-span-2">
          {pending.length > 0 && (
            <div className="space-y-3">{pending.map((a) => <ApprovalCard key={a.id} a={a} showTicket={false} />)}</div>
          )}
          <Conversation ticket={ticket} messages={d.messages} />
          <Investigation session={session} report={report} />
          {report && <Resolution report={report} />}
          {report?.evidence?.length > 0 && <Evidence items={report.evidence} />}
          <ToolHistory calls={d.tool_calls} />
        </div>
        <div className="space-y-6">
          <CustomerCard customer={customer} orders={d.orders} previous={d.previous_tickets} />
          <Classification c={ticket.classification} />
          {d.approvals.length > pending.length && (
            <Card title="Decisions on this ticket">
              <ul className="space-y-2 text-xs">
                {(d.approvals as Approval[]).filter((a) => a.status !== "pending").map((a) => (
                  <li key={a.id} className="flex items-center gap-2"><Badge>{a.status}</Badge><span className="font-mono">{a.tool}</span>
                    <span className="truncate text-zinc-500">{a.decided_by?.name} {a.decision_reason ? `— ${a.decision_reason}` : ""}</span></li>
                ))}
              </ul>
            </Card>
          )}
        </div>
      </div>
    </>
  );
}

// ---------------------------------------------------------------- conversation
function Conversation({ ticket, messages }: { ticket: any; messages: any[] }) {
  const user = useUser();
  const qc = useQueryClient();
  const [body, setBody] = useState("");
  const [kind, setKind] = useState("message");
  const send = useMutation({
    mutationFn: () => api(`/tickets/${ticket.id}/messages`, { body: { body, kind, author_type: "staff" } }),
    onSuccess: () => { setBody(""); qc.invalidateQueries({ queryKey: ["ticket", ticket.id] }); },
  });
  const icon = (t: string) => t === "customer" ? <UserIcon className="size-3.5" /> : t === "ai" ? <Bot className="size-3.5" /> : <ShieldAlert className="size-3.5" />;
  return (
    <Card title="Conversation">
      <ol className="space-y-3">
        {messages.map((m) => (
          <li key={m.id} className={cx("rounded-lg p-3 ring-1",
            m.author_type === "customer" ? "bg-zinc-900 ring-zinc-800" : m.kind === "internal_note" ? "bg-amber-500/5 ring-amber-500/20" : "bg-indigo-500/5 ring-indigo-500/20")}>
            <div className="mb-1 flex items-center gap-2 text-xs text-zinc-500">
              {icon(m.author_type)}<span className="capitalize">{m.author_type === "ai" ? "SupportFlow AI" : m.author_type}</span>
              {m.kind !== "message" && <Badge tone={m.kind === "draft" ? "blue" : "amber"}>{m.kind}</Badge>}
              {m.status === "sent" && m.author_type !== "customer" && <Badge tone="green">sent</Badge>}
              <span className="ml-auto">{dateTime(m.created_at)}</span>
            </div>
            <p className="whitespace-pre-wrap text-[13px] leading-relaxed text-zinc-200">{m.body}</p>
          </li>
        ))}
      </ol>
      {can(user, "tickets:write") && (
        <form className="mt-4 space-y-2" onSubmit={(e) => { e.preventDefault(); send.mutate(); }}>
          <textarea className={inputClass + " h-20"} placeholder="Write a reply or an internal note…" value={body} onChange={(e) => setBody(e.target.value)} />
          <div className="flex items-center justify-end gap-2">
            <select className={inputClass + " w-auto"} value={kind} onChange={(e) => setKind(e.target.value)}>
              <option value="message">Reply to customer</option><option value="internal_note">Internal note</option>
            </select>
            <Button variant="primary" disabled={!body.trim() || send.isPending}>Send</Button>
          </div>
          {send.error && <ErrorState error={send.error} />}
        </form>
      )}
    </Card>
  );
}

// ---------------------------------------------------------------- investigation
const STEP_ICON: Record<string, React.ReactNode> = {
  succeeded: <CheckCircle2 className="size-4 text-emerald-400" />,
  failed: <XCircle className="size-4 text-rose-400" />, blocked: <XCircle className="size-4 text-rose-400" />,
  rejected: <XCircle className="size-4 text-rose-400" />,
  running: <Loader2 className="size-4 animate-spin text-violet-400" />,
  awaiting_approval: <ShieldAlert className="size-4 text-amber-400" />,
};

export function PlanList({ steps }: { steps: PlanStep[] }) {
  return (
    <ol className="space-y-1.5">
      {steps.map((s) => (
        <li key={s.id} className="flex items-start gap-2.5 text-[13px]">
          <span className="mt-0.5">{STEP_ICON[s.status] ?? <Circle className="size-4 text-zinc-600" />}</span>
          <div className="min-w-0 flex-1">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-mono text-xs text-zinc-500">{s.id}</span>
              <span className="font-mono text-zinc-200">{s.tool}</span>
              <span className="text-zinc-500">{s.description}</span>
              {s.depends_on.length > 0 && <span className="text-[11px] text-zinc-600">after {s.depends_on.join(", ")}</span>}
            </div>
            {s.result_summary && <div className="text-xs text-zinc-400">{s.result_summary}</div>}
            {s.error && <div className="text-xs text-rose-300">{s.error_kind}: {s.error}</div>}
          </div>
        </li>
      ))}
    </ol>
  );
}

function Investigation({ session, report }: { session: any; report: any }) {
  if (!session) return <Card title="Agent investigation"><Empty title="Not investigated yet" hint="Start an investigation to let the agent plan and use tools." /></Card>;
  return (
    <Card title="Agent investigation" actions={
      <div className="flex items-center gap-2 text-xs text-zinc-500">
        <Badge>{session.status}</Badge>{session.outcome && <Badge>{session.outcome}</Badge>}
        {session.degraded && <Badge tone="amber">degraded</Badge>}<span>{session.provider}</span>
      </div>}>
      {session.plan?.steps?.length ? <PlanList steps={session.plan.steps} /> : <Empty title="Planning…" />}
      {session.assumptions?.length > 0 && (
        <div className="mt-4 rounded-lg bg-amber-500/5 p-3 ring-1 ring-amber-500/20">
          <div className="mb-1 text-[11px] uppercase tracking-wide text-amber-300">Assumptions (not verified)</div>
          <ul className="list-disc space-y-0.5 pl-4 text-xs text-zinc-300">{session.assumptions.map((a: string, i: number) => <li key={i}>{a}</li>)}</ul>
        </div>
      )}
      {report?.degraded_reasons?.length > 0 && (
        <p className="mt-3 text-xs text-amber-300/80">Degraded: {report.degraded_reasons.join("; ")}</p>
      )}
    </Card>
  );
}

function Resolution({ report }: { report: any }) {
  const r = report.response;
  return (
    <Card title="Proposed resolution & AI response" actions={<Badge>{report.outcome}</Badge>}>
      <p className="text-[13px] text-zinc-200">{report.summary}</p>
      {report.recommendation && <p className="mt-2 text-xs text-zinc-400">Recommendation: {report.recommendation}</p>}
      {report.actions?.length > 0 && (
        <ul className="mt-3 space-y-1 text-xs">
          {report.actions.map((a: any) => (
            <li key={a.step_id} className="flex items-center gap-2"><Badge>{a.status}</Badge><span className="font-mono">{a.tool}</span>
              <span className="truncate text-zinc-500">{a.summary ?? a.error}</span></li>
          ))}
        </ul>
      )}
      {r && (
        <div className="mt-4 rounded-lg bg-zinc-950 p-3 ring-1 ring-zinc-800">
          <div className="mb-2 flex flex-wrap items-center gap-2 text-xs text-zinc-500">
            <Bot className="size-3.5" /> Generated via {r.generator}
            <Badge tone={r.grounded ? "green" : "red"}>{r.grounded ? "grounded" : "grounding issues"}</Badge>
            <Badge tone={report.response_sent ? "green" : "gray"}>{report.response_sent ? "sent" : "not sent"}</Badge>
            {r.policy_codes?.map((p: string) => <Badge key={p} tone="blue">{p}</Badge>)}
          </div>
          <p className="whitespace-pre-wrap text-[13px] leading-relaxed text-zinc-200">{r.body}</p>
        </div>
      )}
      {report.verified_facts?.length > 0 && (
        <details className="mt-3 text-xs text-zinc-500">
          <summary className="cursor-pointer">Verified facts ({report.verified_facts.length}) — every fact names the tool call it came from</summary>
          <ul className="mt-2 space-y-0.5">
            {report.verified_facts.map((f: any, i: number) => (
              <li key={i}><span className="font-mono text-zinc-500">{f.source_tool}</span> <span className="text-zinc-400">{f.key}</span> = <span className="text-zinc-200">{typeof f.value === "object" ? JSON.stringify(f.value) : String(f.value)}</span></li>
            ))}
          </ul>
        </details>
      )}
    </Card>
  );
}

function Evidence({ items }: { items: any[] }) {
  return (
    <Card title="Retrieved evidence (company knowledge)">
      <ul className="space-y-3">
        {items.map((e, i) => (
          <li key={i} className="rounded-lg bg-zinc-950 p-3 ring-1 ring-zinc-800">
            <div className="mb-1 flex items-center gap-2 text-xs">
              <span className="font-medium text-zinc-200">{e.title}</span>
              {e.policy_code && <Badge tone="blue">{e.policy_code}</Badge>}
              <span className="ml-auto text-zinc-500">relevance {Number(e.score).toFixed(2)}</span>
            </div>
            <p className="line-clamp-3 text-xs text-zinc-400">{e.text}</p>
          </li>
        ))}
      </ul>
    </Card>
  );
}

function ToolHistory({ calls }: { calls: ToolCall[] }) {
  const [open, setOpen] = useState<string | null>(null);
  return (
    <Card title={`Tool execution history (${calls.length})`} pad={false}>
      {calls.length === 0 ? <Empty title="No tool calls yet" /> : (
        <ul className="divide-y divide-zinc-800/70">
          {calls.map((c) => (
            <li key={c.id}>
              <button className="flex w-full items-center gap-3 px-4 py-2 text-left text-[13px] hover:bg-zinc-900/60" onClick={() => setOpen(open === c.id ? null : c.id)}>
                <span className="w-8 font-mono text-xs text-zinc-600">{c.step_id}</span>
                <span className="flex-1 font-mono text-zinc-200">{c.tool}</span>
                {(c.attempts ?? 1) > 1 && <Badge tone="amber">{`${c.attempts} attempts`}</Badge>}
                {c.approval_id && <Badge tone="violet">approved</Badge>}
                <Badge>{c.status}</Badge>
                <span className="w-16 text-right text-xs tabular-nums text-zinc-500">{c.duration_ms != null ? `${Math.round(c.duration_ms)} ms` : ""}</span>
              </button>
              {open === c.id && (
                <div className="grid gap-3 px-4 pb-3 lg:grid-cols-2">
                  <div><div className="mb-1 text-[11px] text-zinc-500">Input</div><Json value={c.args} /></div>
                  <div><div className="mb-1 text-[11px] text-zinc-500">{c.error ? "Error" : "Output"}</div><Json value={c.error ? { error: c.error, kind: c.error_kind } : c.result} /></div>
                </div>
              )}
            </li>
          ))}
        </ul>
      )}
    </Card>
  );
}

// ---------------------------------------------------------------- sidebar cards
function CustomerCard({ customer, orders, previous }: { customer: any; orders: any[]; previous: any[] }) {
  return (
    <Card title="Customer">
      <div className="space-y-1 text-[13px]">
        <div className="font-medium text-zinc-100">{customer.name}</div>
        <div className="text-xs text-zinc-500">{customer.customer_ref} · {customer.email}</div>
        <div className="flex flex-wrap gap-1.5 pt-1">
          <Badge tone="violet">{customer.tier}</Badge>
          {customer.account_status && <Badge tone={customer.account_status === "active" ? "green" : "red"}>{customer.account_status}</Badge>}
          {customer.subscription && <Badge tone="blue">{`${customer.subscription.plan} · ${customer.subscription.status}`}</Badge>}
        </div>
      </div>
      {orders.length > 0 && (
        <div className="mt-4">
          <div className="mb-1 text-[11px] uppercase tracking-wide text-zinc-500">Orders</div>
          <ul className="space-y-1 text-xs">
            {orders.map((o) => (
              <li key={o.id} className="flex items-center gap-2"><span className="font-mono text-zinc-300">{o.order_number}</span><Badge>{o.status}</Badge>
                <span className="ml-auto tabular-nums text-zinc-500">${o.total.toFixed(2)}</span></li>
            ))}
          </ul>
        </div>
      )}
      {previous.length > 0 && (
        <div className="mt-4">
          <div className="mb-1 text-[11px] uppercase tracking-wide text-zinc-500">Previous tickets</div>
          <ul className="space-y-1 text-xs">
            {previous.map((t) => (
              <li key={t.id} className="flex items-center gap-2">
                <Link to={`/tickets/${t.id}`} className="font-mono text-indigo-300 hover:underline">{t.ticket_number}</Link>
                <span className="flex-1 truncate text-zinc-400">{t.subject}</span><Badge>{t.status}</Badge>
              </li>
            ))}
          </ul>
        </div>
      )}
    </Card>
  );
}

function Classification({ c }: { c: any }) {
  if (!c) return <Card title="Classification"><Empty title="Not classified yet" /></Card>;
  const rows: [string, React.ReactNode][] = [
    ["Category", <Badge tone="gray">{c.category}</Badge>], ["Intent", <span className="font-mono text-xs">{c.intent}</span>],
    ["Priority", <Badge>{c.priority}</Badge>], ["Urgency", c.urgency], ["Sentiment", <Badge>{c.sentiment}</Badge>],
    ["Customer impact", c.customer_impact], ["Escalation", c.escalation_required ? <Badge tone="red">required</Badge> : "no"],
    ["Confidence", `${Math.round(c.confidence * 100)}%`], ["Source", <span className="text-xs text-zinc-500">{c.source}</span>],
  ];
  return (
    <Card title="Classification" actions={c.injection_suspected && <Badge tone="red">prompt injection suspected</Badge>}>
      <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5 text-[13px]">
        {rows.map(([k, v]) => [<dt key={k} className="text-zinc-500">{k}</dt>, <dd key={k + "v"} className="text-zinc-200">{v}</dd>])}
      </dl>
      {c.escalation_reason && <p className="mt-2 text-xs text-zinc-400">{c.escalation_reason}</p>}
      {c.required_tools?.length > 0 && <p className="mt-2 text-xs text-zinc-500">Suggested tools: {c.required_tools.join(", ")}</p>}
    </Card>
  );
}
