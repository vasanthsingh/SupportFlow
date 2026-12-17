import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Save, UserPlus } from "lucide-react";
import { useEffect, useState } from "react";

import { api, can, useUser } from "../api";
import { Badge, Button, Card, ErrorState, Field, inputClass, Modal, PageHeader, Query, Table, Td } from "../ui";

export default function Settings() {
  const user = useUser();
  const q = useQuery({ queryKey: ["settings"], queryFn: () => api("/settings") });
  return (
    <>
      <PageHeader title="Settings" subtitle="Agent runtime configuration. Changes are versioned and audited; refunds can never be configured to skip approval." />
      <Query q={q}>{(d: any) => <SettingsForm data={d} editable={can(user, "settings:write")} />}</Query>
      {can(user, "users:manage") && <div className="mt-6"><Users /></div>}
    </>
  );
}

function SettingsForm({ data, editable }: { data: any; editable: boolean }) {
  const qc = useQueryClient();
  const [s, setS] = useState<any>(data.settings);
  const [saved, setSaved] = useState(false);
  useEffect(() => setS(data.settings), [data.settings]);
  const save = useMutation({
    mutationFn: () => api("/settings", { method: "PUT", body: { settings: s, expected_version: data.settings.version } }),
    onSuccess: () => { setSaved(true); qc.invalidateQueries({ queryKey: ["settings"] }); setTimeout(() => setSaved(false), 2500); },
  });
  const set = (path: string[], value: unknown) => setS((prev: any) => {
    const next = structuredClone(prev);
    let o = next;
    path.slice(0, -1).forEach((k) => (o = o[k] ??= {}));
    o[path.at(-1)!] = value;
    return next;
  });
  const numberInput = (path: string[], step = 1) => (
    <input type="number" step={step} disabled={!editable} className={inputClass}
      value={path.reduce((o, k) => o?.[k], s) ?? ""} onChange={(e) => set(path, Number(e.target.value))} />
  );
  const env = data.environment;

  return (
    <form className="space-y-6" onSubmit={(e) => { e.preventDefault(); save.mutate(); }}>
      <div className="grid gap-6 xl:grid-cols-2">
        <Card title="AI model">
          <div className="grid grid-cols-2 gap-3">
            <Field label="Provider" hint={`Effective: ${data.effective_provider}${data.gemini_configured ? "" : " · GEMINI_API_KEY not set"}`}>
              <select className={inputClass} disabled={!editable} value={s.llm_provider} onChange={(e) => set(["llm_provider"], e.target.value)}>
                <option value="auto">auto (Gemini if a key is set)</option><option value="gemini">gemini</option><option value="simulation">simulation (deterministic)</option>
              </select>
            </Field>
            <Field label="Gemini model" hint={`Default from environment: ${env.gemini_model}`}>
              <input className={inputClass} disabled={!editable} placeholder={env.gemini_model} value={s.gemini_model ?? ""}
                onChange={(e) => set(["gemini_model"], e.target.value || null)} />
            </Field>
            <Field label="Model timeout (s)">{numberInput(["llm_timeout_s"], 1)}</Field>
            <Field label="Model max attempts">{numberInput(["llm_max_attempts"])}</Field>
          </div>
          <p className="mt-3 text-xs text-zinc-500">Embeddings: {env.embedding_model} · vector search: {env.vector_search_backend} · environment: {env.environment}</p>
        </Card>
        <Card title="Execution limits">
          <div className="grid grid-cols-3 gap-3">
            <Field label="Max iterations">{numberInput(["limits", "max_iterations"])}</Field>
            <Field label="Max tool calls">{numberInput(["limits", "max_tool_calls"])}</Field>
            <Field label="Max duration (s)">{numberInput(["limits", "max_duration_s"])}</Field>
            <Field label="Token budget">{numberInput(["limits", "token_budget"], 1000)}</Field>
            <Field label="Max replans">{numberInput(["limits", "max_replans"])}</Field>
            <Field label="Parallel read tools">{numberInput(["limits", "max_parallel_tools"])}</Field>
          </div>
        </Card>
        <Card title="Retry policy (tools)">
          <div className="grid grid-cols-2 gap-3">
            <Field label="Max attempts" hint="Only transient/dependency failures are retried; key-required tools (refunds, cancellations) never are">
              {numberInput(["tool_max_attempts"])}
            </Field>
            <Field label="Base delay (s)" hint="Exponential backoff with full jitter">{numberInput(["tool_base_delay_s"], 0.1)}</Field>
          </div>
        </Card>
        <Card title="Approval requirements & execution">
          <div className="grid grid-cols-2 gap-3">
            <Field label="Customer replies need approval">
              <select className={inputClass} disabled={!editable} value={s.response_approval_mode} onChange={(e) => set(["response_approval_mode"], e.target.value)}>
                <option value="sensitive">when sensitive (escalations, injection, VIP)</option><option value="always">always</option><option value="never">never</option>
              </select>
            </Field>
            <Field label="Escalations need approval at">
              <select className={inputClass} disabled={!editable} value={s.escalation_approval_severity} onChange={(e) => set(["escalation_approval_severity"], e.target.value)}>
                <option value="critical">critical severity</option><option value="high">high and above</option><option value="never">never</option>
              </select>
            </Field>
          </div>
          <label className="mt-3 flex items-center gap-2 text-[13px] text-zinc-300">
            <input type="checkbox" disabled={!editable} checked={s.auto_investigate_new_tickets} onChange={(e) => set(["auto_investigate_new_tickets"], e.target.checked)} />
            Investigate new tickets automatically
          </label>
        </Card>
      </div>

      <Card title="Tool permissions" pad={false}>
        <Table head={["Tool", "Enabled", "Requires approval"]}>
          {data.tools.map((name: string) => {
            const o = s.tool_overrides?.[name] ?? {};
            const value = o.requires_approval === true ? "yes" : o.requires_approval === false ? "no" : "default";
            return (
              <tr key={name}>
                <Td className="font-mono text-xs">{name}</Td>
                <Td><input type="checkbox" disabled={!editable} checked={o.enabled ?? true}
                  onChange={(e) => set(["tool_overrides", name], { ...o, enabled: e.target.checked })} /></Td>
                <Td>
                  <select className={inputClass + " w-40"} disabled={!editable} value={value}
                    onChange={(e) => set(["tool_overrides", name], { ...o, requires_approval: e.target.value === "default" ? null : e.target.value === "yes" })}>
                    <option value="default">tool default</option><option value="yes">always</option>
                    {name !== "initiate_refund" && <option value="no">never</option>}
                  </select>
                </Td>
              </tr>
            );
          })}
        </Table>
      </Card>

      <Card title="System prompts" actions={<span className="text-xs text-zinc-500">Empty = built-in default</span>}>
        <div className="space-y-4">
          {Object.entries(data.default_prompts as Record<string, string>).map(([key, def]) => (
            <Field key={key} label={key}>
              <textarea className={inputClass + " h-24 font-mono text-xs"} disabled={!editable} placeholder={def}
                value={s.prompts?.[key] ?? ""} onChange={(e) => set(["prompts", key], e.target.value)} />
            </Field>
          ))}
        </div>
      </Card>

      {editable && (
        <div className="sticky bottom-4 flex items-center justify-end gap-3 rounded-xl border border-zinc-800 bg-zinc-900/90 p-3 backdrop-blur">
          {save.error && <div className="flex-1"><ErrorState error={save.error} /></div>}
          {saved && <span className="text-xs text-emerald-300">Saved (version {data.settings.version})</span>}
          <span className="text-xs text-zinc-500">version {data.settings.version}</span>
          <Button variant="primary" disabled={save.isPending}><Save className="size-4" />Save settings</Button>
        </div>
      )}
    </form>
  );
}

function Users() {
  const qc = useQueryClient();
  const me = useUser();
  const q = useQuery({ queryKey: ["users"], queryFn: () => api("/users") });
  const [creating, setCreating] = useState(false);
  const patch = useMutation({
    mutationFn: ({ id, body }: { id: string; body: any }) => api(`/users/${id}`, { method: "PATCH", body }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["users"] }),
  });
  return (
    <Card title="Users & roles" pad={false} actions={<Button onClick={() => setCreating(true)}><UserPlus className="size-4" />Add user</Button>}>
      {patch.error && <div className="p-3"><ErrorState error={patch.error} /></div>}
      <Query q={q}>
        {(d: any) => (
          <Table head={["Name", "Email", "Role", "Status", ""]}>
            {d.items.map((u: any) => (
              <tr key={u.id}>
                <Td>{u.name}</Td>
                <Td className="text-zinc-400">{u.email}</Td>
                <Td>
                  <select className={inputClass + " w-36"} value={u.role} disabled={u.id === me?.id}
                    onChange={(e) => patch.mutate({ id: u.id, body: { role: e.target.value } })}>
                    {d.roles.map((r: string) => <option key={r}>{r}</option>)}
                  </select>
                </Td>
                <Td><Badge tone={u.active ? "green" : "gray"}>{u.active ? "active" : "disabled"}</Badge></Td>
                <Td>{u.id !== me?.id && (
                  <Button variant="ghost" onClick={() => patch.mutate({ id: u.id, body: { active: !u.active } })}>{u.active ? "Disable" : "Enable"}</Button>
                )}</Td>
              </tr>
            ))}
          </Table>
        )}
      </Query>
      {creating && <NewUser onClose={() => setCreating(false)} />}
    </Card>
  );
}

function NewUser({ onClose }: { onClose: () => void }) {
  const qc = useQueryClient();
  const [f, setF] = useState({ name: "", email: "", role: "agent", password: "" });
  const create = useMutation({
    mutationFn: () => api("/users", { body: f }),
    onSuccess: () => { qc.invalidateQueries({ queryKey: ["users"] }); onClose(); },
  });
  return (
    <Modal title="Add user" onClose={onClose}>
      <form className="space-y-3" onSubmit={(e) => { e.preventDefault(); create.mutate(); }}>
        <Field label="Name"><input className={inputClass} required value={f.name} onChange={(e) => setF({ ...f, name: e.target.value })} /></Field>
        <Field label="Email"><input className={inputClass} type="email" required value={f.email} onChange={(e) => setF({ ...f, email: e.target.value })} /></Field>
        <Field label="Role">
          <select className={inputClass} value={f.role} onChange={(e) => setF({ ...f, role: e.target.value })}>
            {["admin", "supervisor", "agent", "analyst"].map((r) => <option key={r}>{r}</option>)}
          </select>
        </Field>
        <Field label="Initial password" hint="At least 10 characters">
          <input className={inputClass} type="password" minLength={10} required value={f.password} onChange={(e) => setF({ ...f, password: e.target.value })} />
        </Field>
        {create.error && <ErrorState error={create.error} />}
        <div className="flex justify-end gap-2"><Button type="button" variant="ghost" onClick={onClose}>Cancel</Button>
          <Button variant="primary" disabled={create.isPending}>Create user</Button></div>
      </form>
    </Modal>
  );
}
