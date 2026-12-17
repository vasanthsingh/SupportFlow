import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Check, ShieldAlert, X } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router";

import { api, type Approval, can, type Page, useUser } from "../api";
import { ago, Badge, Button, Card, dateTime, Empty, ErrorState, inputClass, Json, PageHeader, Query, Table, Td } from "../ui";

/** Approve / reject controls. Authorization is enforced by the API; the buttons only hide for roles that can't decide. */
export function ApprovalActions({ approval }: { approval: Approval }) {
  const user = useUser();
  const qc = useQueryClient();
  const [reason, setReason] = useState("");
  const decide = useMutation({
    mutationFn: (approve: boolean) =>
      api(`/approvals/${approval.id}/${approve ? "approve" : "reject"}`, { body: { reason: reason || null } }),
    onSuccess: () => qc.invalidateQueries(),
  });
  if (approval.status !== "pending") return null;
  if (!can(user, "approvals:decide")) {
    return <p className="text-xs text-zinc-500">Waiting for a supervisor or admin decision.</p>;
  }
  return (
    <div className="space-y-2">
      <input className={inputClass} placeholder="Reason (required to reject)" value={reason} onChange={(e) => setReason(e.target.value)} />
      <div className="flex gap-2">
        <Button variant="primary" disabled={decide.isPending} onClick={() => decide.mutate(true)}><Check className="size-4" />Approve</Button>
        <Button variant="danger" disabled={decide.isPending || !reason.trim()} onClick={() => decide.mutate(false)}><X className="size-4" />Reject</Button>
      </div>
      {decide.error && <ErrorState error={decide.error} />}
    </div>
  );
}

export function ApprovalCard({ a, showTicket = true }: { a: Approval; showTicket?: boolean }) {
  return (
    <div className="space-y-3 rounded-xl border border-zinc-800 bg-zinc-900/40 p-4">
      <div className="flex flex-wrap items-center gap-2">
        <ShieldAlert className="size-4 text-amber-400" />
        <span className="font-mono text-[13px] text-zinc-100">{a.tool}</span>
        <Badge>{a.risk}</Badge>
        <Badge>{a.status}</Badge>
        {showTicket && <Link to={`/tickets/${a.ticket_id}`} className="font-mono text-xs text-indigo-300 hover:underline">{a.ticket_number}</Link>}
        <span className="ml-auto text-xs text-zinc-500">{ago(a.requested_at)}</span>
      </div>
      <p className="text-[13px] text-zinc-200">{a.action_description}</p>
      <p className="text-xs text-zinc-500">Why approval is needed: {a.reason_required}</p>
      {a.customer && (
        <p className="text-xs text-zinc-400">Customer: {a.customer.name} · {a.customer.customer_ref} · <span className="capitalize">{a.customer.tier}</span></p>
      )}
      {a.evidence.length > 0 && (
        <div>
          <div className="mb-1 text-[11px] uppercase tracking-wide text-zinc-500">Supporting evidence (verified tool results)</div>
          <ul className="space-y-1">
            {a.evidence.map((e: any, i: number) => (
              <li key={i} className="flex gap-2 text-xs">
                <span className="font-mono text-zinc-500">{e.source_tool}</span>
                <span className="text-zinc-300">{e.description ?? e.key}: <b className="text-zinc-100">{typeof e.value === "object" ? JSON.stringify(e.value) : String(e.value)}</b></span>
              </li>
            ))}
          </ul>
        </div>
      )}
      <details className="text-xs text-zinc-500"><summary className="cursor-pointer">Tool arguments</summary><Json value={a.args} className="mt-2" /></details>
      <ApprovalActions approval={a} />
    </div>
  );
}

export default function Approvals() {
  const pending = useQuery({
    queryKey: ["approvals", "pending"],
    queryFn: () => api<Page<Approval>>("/approvals", { query: { status: "pending", page_size: 50 } }),
    refetchInterval: 8_000,
  });
  const history = useQuery({
    queryKey: ["approvals", "history"],
    queryFn: () => api<Page<Approval>>("/approvals", { query: { status: "approved,rejected,expired", page_size: 50 } }),
  });
  return (
    <>
      <PageHeader title="Approval center"
        subtitle="Sensitive actions pause the agent until an authorized human decides. Decisions are atomic: only the first one counts." />
      <div className="space-y-6">
        <Query q={pending}>
          {(d) => d.items.length === 0
            ? <Card><Empty title="No pending approvals" hint="Refunds, cancellations, account changes and critical escalations appear here." /></Card>
            : <div className="grid gap-4 xl:grid-cols-2">{d.items.map((a) => <ApprovalCard key={a.id} a={a} />)}</div>}
        </Query>
        <Card title="Approval history" pad={false}>
          <Query q={history}>
            {(d) => d.items.length === 0 ? <Empty title="No decisions yet" /> : (
              <Table head={["Ticket", "Action", "Risk", "Decision", "By", "Reason", "Executed", "Decided"]}>
                {d.items.map((a) => (
                  <tr key={a.id}>
                    <Td><Link to={`/tickets/${a.ticket_id}`} className="font-mono text-xs text-indigo-300 hover:underline">{a.ticket_number}</Link></Td>
                    <Td className="max-w-sm truncate" >{a.action_description}</Td>
                    <Td><Badge>{a.risk}</Badge></Td>
                    <Td><Badge>{a.status}</Badge></Td>
                    <Td className="text-xs">{a.decided_by ? `${a.decided_by.name} (${a.decided_by.role})` : "—"}</Td>
                    <Td className="max-w-xs truncate text-xs text-zinc-400">{a.decision_reason ?? "—"}</Td>
                    <Td className="text-xs">{a.executed ? (a.executed.ok ? "yes" : "failed") : "—"}</Td>
                    <Td className="whitespace-nowrap text-xs text-zinc-500">{dateTime(a.decided_at)}</Td>
                  </tr>
                ))}
              </Table>
            )}
          </Query>
        </Card>
      </div>
    </>
  );
}
