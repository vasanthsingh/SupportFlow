import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Plus, Search } from "lucide-react";
import { useState } from "react";
import { useNavigate, useSearchParams } from "react-router";

import { api, can, type Page, type Ticket, useUser } from "../api";
import { ago, Badge, Button, Card, Empty, ErrorState, Field, inputClass, Modal, PageHeader, Query, Table, Td } from "../ui";

const FILTERS = {
  status: ["open", "investigating", "pending_customer", "escalated", "resolved", "closed"],
  priority: ["critical", "high", "medium", "low"],
  category: ["order_tracking", "payment_issue", "refund_request", "account_problem", "technical_issue",
    "subscription_issue", "product_complaint", "general_enquiry"],
  sentiment: ["very_negative", "negative", "neutral", "positive"],
} as const;

export default function Tickets() {
  const user = useUser();
  const navigate = useNavigate();
  const [params, setParams] = useSearchParams();
  const [creating, setCreating] = useState(false);
  const [search, setSearch] = useState(params.get("search") ?? "");
  const page = Number(params.get("page") ?? 1);
  const query = Object.fromEntries(params.entries());

  const q = useQuery({
    queryKey: ["tickets", query],
    queryFn: () => api<Page<Ticket & { customer_name: string }>>("/tickets", { query: { page_size: 20, ...query } }),
    placeholderData: keepPreviousData,
    refetchInterval: 10_000,
  });

  const set = (key: string, value: string) => {
    const next = new URLSearchParams(params);
    if (value) next.set(key, value); else next.delete(key);
    if (key !== "page") next.delete("page");
    setParams(next);
  };

  return (
    <>
      <PageHeader title="Ticket inbox" subtitle={q.data ? `${q.data.total} tickets` : undefined}
        actions={can(user, "tickets:write") && <Button variant="primary" onClick={() => setCreating(true)}><Plus className="size-4" />New ticket</Button>} />
      <div className="mb-4 flex flex-wrap items-center gap-2">
        <form className="relative w-64" onSubmit={(e) => { e.preventDefault(); set("search", search.trim()); }}>
          <Search className="absolute left-2.5 top-2 size-4 text-zinc-600" />
          <input className={inputClass + " pl-8"} placeholder="Search subject or ticket #" value={search} onChange={(e) => setSearch(e.target.value)} />
        </form>
        {Object.entries(FILTERS).map(([key, values]) => (
          <select key={key} className={inputClass + " w-auto capitalize"} value={params.get(key) ?? ""} onChange={(e) => set(key, e.target.value)}>
            <option value="">All {key === "status" ? "statuses" : key === "category" ? "categories" : key + "s"}</option>
            {values.map((v) => <option key={v} value={v}>{v.replaceAll("_", " ")}</option>)}
          </select>
        ))}
        {params.size > 0 && <Button variant="ghost" onClick={() => { setSearch(""); setParams({}); }}>Clear</Button>}
      </div>
      <Card pad={false}>
        <Query q={q}>
          {(data) => data.items.length === 0 ? <Empty title="No tickets match these filters" /> : (
            <>
              <Table head={["Ticket", "Customer", "Subject", "Category", "Priority", "Sentiment", "Assigned", "Status", "Created"]}>
                {data.items.map((t) => (
                  <tr key={t.id} className="cursor-pointer hover:bg-zinc-900/60" onClick={() => navigate(`/tickets/${t.id}`)}>
                    <Td className="font-mono text-xs text-zinc-500">{t.ticket_number}</Td>
                    <Td className="whitespace-nowrap">{t.customer_name}</Td>
                    <Td className="max-w-xs truncate text-zinc-100">{t.subject}</Td>
                    <Td>{t.category ? <Badge tone="gray">{t.category}</Badge> : <span className="text-zinc-600">—</span>}</Td>
                    <Td>{t.priority ? <Badge>{t.priority}</Badge> : "—"}</Td>
                    <Td>{t.sentiment ? <Badge>{t.sentiment}</Badge> : "—"}</Td>
                    <Td className="whitespace-nowrap text-xs text-zinc-400">{t.assigned_to ? "Staff" : t.assigned_agent ?? "—"}</Td>
                    <Td><Badge>{t.status}</Badge></Td>
                    <Td className="whitespace-nowrap text-xs text-zinc-500">{ago(t.created_at)}</Td>
                  </tr>
                ))}
              </Table>
              <div className="flex items-center justify-between border-t border-zinc-800 px-4 py-2 text-xs text-zinc-500">
                <span>Page {data.page} of {data.pages}</span>
                <div className="flex gap-1">
                  <Button variant="ghost" disabled={page <= 1} onClick={() => set("page", String(page - 1))}>Previous</Button>
                  <Button variant="ghost" disabled={page >= data.pages} onClick={() => set("page", String(page + 1))}>Next</Button>
                </div>
              </div>
            </>
          )}
        </Query>
      </Card>
      {creating && <NewTicket onClose={() => setCreating(false)} />}
    </>
  );
}

/** Ticket simulator: submits a ticket as a seeded customer (the real POST /api/tickets endpoint). */
function NewTicket({ onClose }: { onClose: () => void }) {
  const qc = useQueryClient();
  const navigate = useNavigate();
  const customers = useQuery({ queryKey: ["customers"], queryFn: () => api("/customers") });
  const [form, setForm] = useState({ customer_id: "", subject: "", body: "", channel: "web", investigate: true });
  const create = useMutation({
    mutationFn: () => api("/tickets", { body: form }),
    onSuccess: (r: any) => {
      qc.invalidateQueries({ queryKey: ["tickets"] });
      navigate(`/tickets/${r.ticket.id}`);
    },
  });
  const selected = customers.data?.items.find((c: any) => c.id === form.customer_id);
  return (
    <Modal title="New ticket (customer simulator)" onClose={onClose}>
      <form className="space-y-3" onSubmit={(e) => { e.preventDefault(); create.mutate(); }}>
        <Field label="Customer" hint={selected?.story}>
          <select className={inputClass} required value={form.customer_id} onChange={(e) => setForm({ ...form, customer_id: e.target.value })}>
            <option value="">Select a customer…</option>
            {customers.data?.items.map((c: any) => <option key={c.id} value={c.id}>{c.customer_ref} · {c.name} ({c.tier})</option>)}
          </select>
        </Field>
        <Field label="Subject">
          <input className={inputClass} required minLength={3} value={form.subject} onChange={(e) => setForm({ ...form, subject: e.target.value })} />
        </Field>
        <Field label="Message">
          <textarea className={inputClass + " h-28"} required minLength={5} value={form.body} onChange={(e) => setForm({ ...form, body: e.target.value })} />
        </Field>
        <div className="flex items-center gap-4">
          <select className={inputClass + " w-auto"} value={form.channel} onChange={(e) => setForm({ ...form, channel: e.target.value })}>
            {["web", "email", "chat"].map((c) => <option key={c}>{c}</option>)}
          </select>
          <label className="flex items-center gap-2 text-[13px] text-zinc-400">
            <input type="checkbox" checked={form.investigate} onChange={(e) => setForm({ ...form, investigate: e.target.checked })} />
            Start AI investigation
          </label>
        </div>
        {create.error && <ErrorState error={create.error} />}
        <div className="flex justify-end gap-2 pt-2">
          <Button type="button" variant="ghost" onClick={onClose}>Cancel</Button>
          <Button variant="primary" disabled={create.isPending}>Create ticket</Button>
        </div>
      </form>
    </Modal>
  );
}
