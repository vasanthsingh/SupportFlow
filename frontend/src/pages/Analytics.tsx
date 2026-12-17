import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { FlaskConical, Play, Zap } from "lucide-react";
import { useState } from "react";
import { Area, AreaChart, Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

import { api, can, useUser } from "../api";
import { ago, Badge, Button, Card, chartTooltip, Empty, ErrorState, num, PageHeader, pct, Query, Stat, Table, Td } from "../ui";

const axis = { tick: { fill: "#71717a", fontSize: 11 }, axisLine: false, tickLine: false } as const;

export default function Analytics() {
  const user = useUser();
  const q = useQuery({ queryKey: ["analytics"], queryFn: () => api("/analytics"), refetchInterval: 30_000 });
  return (
    <>
      <PageHeader title="Analytics" subtitle="Resolution, automation, tool and model usage — aggregated from stored sessions and tool calls" />
      <Query q={q}>
        {(d: any) => (
          <div className="space-y-6">
            <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
              <Stat label="Ticket resolution rate" value={pct(d.ticket_resolution_rate)} />
              <Stat label="Automation success rate" value={pct(d.automation_success_rate)} hint="Agent sessions resolved without a human" />
              <Stat label="Escalation rate" value={pct(d.escalation_rate)} />
              <Stat label="Avg execution time" value={d.avg_execution_seconds === null ? "—" : `${num(d.avg_execution_seconds, 2)} s`}
                hint={`${num(d.avg_tool_calls, 1)} tool calls per session`} />
              <Stat label="LLM tokens" value={num(d.llm.total_tokens)} hint={`${num(d.llm.prompt_tokens)} in · ${num(d.llm.completion_tokens)} out`} />
              <Stat label="LLM calls" value={num(d.llm.calls)} hint={d.llm.avg_latency_ms ? `${d.llm.avg_latency_ms} ms average` : undefined} />
              <Stat label="Sessions by provider" value={<span className="text-base">{Object.entries(d.sessions_by_provider).map(([k, v]) => `${k}: ${v}`).join(" · ") || "—"}</span>} />
              <Stat label="Session outcomes" value={<span className="text-base">{Object.entries(d.session_outcomes).map(([k, v]) => `${k.replaceAll("_", " ")} ${v}`).join(" · ") || "—"}</span>} />
            </div>
            <div className="grid gap-6 xl:grid-cols-2">
              <Card title="Tickets per day (30 days)">
                <Chart empty={d.daily_tickets.length === 0}>
                  <AreaChart data={d.daily_tickets}>
                    <CartesianGrid stroke="#27272a" vertical={false} />
                    <XAxis dataKey="date" {...axis} /><YAxis {...axis} allowDecimals={false} width={30} />
                    <Tooltip {...chartTooltip} /><Legend wrapperStyle={{ fontSize: 12 }} />
                    <Area dataKey="created" name="Created" stroke="#818cf8" fill="#818cf833" />
                    <Area dataKey="resolved" name="Resolved" stroke="#34d399" fill="#34d39922" />
                  </AreaChart>
                </Chart>
              </Card>
              <Card title="LLM token usage per day">
                <Chart empty={d.daily_tokens.length === 0}>
                  <BarChart data={d.daily_tokens}>
                    <CartesianGrid stroke="#27272a" vertical={false} />
                    <XAxis dataKey="date" {...axis} /><YAxis {...axis} width={50} />
                    <Tooltip {...chartTooltip} />
                    <Bar dataKey="tokens" name="Tokens" fill="#a78bfa" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </Chart>
              </Card>
              <Card title="Tool usage">
                <Chart empty={d.tool_usage.length === 0} height={Math.max(240, d.tool_usage.length * 22)}>
                  <BarChart data={d.tool_usage} layout="vertical" margin={{ left: 40 }}>
                    <XAxis type="number" {...axis} /><YAxis type="category" dataKey="tool" {...axis} width={170} />
                    <Tooltip {...chartTooltip} /><Legend wrapperStyle={{ fontSize: 12 }} />
                    <Bar dataKey="succeeded" name="Succeeded" stackId="a" fill="#34d399" />
                    <Bar dataKey="failed" name="Failed" stackId="a" fill="#fb7185" radius={[0, 4, 4, 0]} />
                  </BarChart>
                </Chart>
              </Card>
              <Card title="Tickets by category">
                <Chart empty={d.categories.length === 0}>
                  <BarChart data={d.categories}>
                    <XAxis dataKey="category" {...axis} interval={0} angle={-25} textAnchor="end" height={70} />
                    <YAxis {...axis} allowDecimals={false} width={30} /><Tooltip {...chartTooltip} />
                    <Bar dataKey="count" name="Tickets" fill="#60a5fa" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </Chart>
              </Card>
            </div>
            <Slos />
            <Evaluations canRun={can(user, "evaluations:run")} />
            {can(user, "chaos:run") && <Chaos />}
          </div>
        )}
      </Query>
    </>
  );
}

function Chart({ children, empty, height = 240 }: { children: React.ReactElement; empty: boolean; height?: number }) {
  if (empty) return <Empty title="No data yet" />;
  return <div style={{ height }}><ResponsiveContainer>{children}</ResponsiveContainer></div>;
}

function Slos() {
  const q = useQuery({ queryKey: ["slo"], queryFn: () => api("/analytics/slo"), refetchInterval: 30_000 });
  return (
    <Card title="Service level objectives (last 24 h)" pad={false}>
      <Query q={q}>
        {(d: any) => (
          <Table head={["Indicator", "Current", "Objective", "Status"]}>
            {d.slos.map((s: any) => (
              <tr key={s.sli}>
                <Td className="font-mono text-xs">{s.sli}</Td>
                <Td className="tabular-nums">{s.value === null ? "no data" : s.sli.endsWith("_ms") ? `${s.value} ms` : pct(s.value)}</Td>
                <Td className="tabular-nums text-zinc-400">{s.sli.endsWith("_ms") ? `≤ ${s.target} ms` : `≥ ${pct(s.target)}`}</Td>
                <Td>{s.met === null ? <Badge tone="gray">no data</Badge> : <Badge tone={s.met ? "green" : "red"}>{s.met ? "met" : "breached"}</Badge>}</Td>
              </tr>
            ))}
          </Table>
        )}
      </Query>
    </Card>
  );
}

function Evaluations({ canRun }: { canRun: boolean }) {
  const qc = useQueryClient();
  const [open, setOpen] = useState<string | null>(null);
  const runs = useQuery({
    queryKey: ["evaluations"], queryFn: () => api("/evaluations"),
    refetchInterval: (q) => ((q.state.data as any)?.items?.some((r: any) => r.status === "running") ? 3000 : false),
  });
  const start = useMutation({ mutationFn: () => api("/evaluations/run", { body: {} }), onSuccess: () => qc.invalidateQueries({ queryKey: ["evaluations"] }) });
  return (
    <Card title={<span className="flex items-center gap-2"><FlaskConical className="size-4" />Agent evaluation</span>}
      actions={canRun && <Button onClick={() => start.mutate()} disabled={start.isPending}><Play className="size-4" />Run benchmark</Button>}>
      {start.error && <div className="mb-3"><ErrorState error={start.error} /></div>}
      <Query q={runs}>
        {(d: any) => d.items.length === 0 ? <Empty title="No evaluation runs yet" hint="Runs 38 scenarios on an isolated database and grades the stored results." /> : (
          <div className="space-y-3">
            {d.items.map((r: any) => (
              <div key={r.run_id} className="rounded-lg ring-1 ring-zinc-800">
                <button className="flex w-full flex-wrap items-center gap-3 px-3 py-2 text-left text-[13px]" onClick={() => setOpen(open === r.run_id ? null : r.run_id)}>
                  <span className="font-mono text-xs text-zinc-400">{r.run_id}</span>
                  <Badge>{r.status === "completed" ? "completed" : r.status}</Badge>
                  {r.provider && <Badge tone="gray">{r.provider}</Badge>}
                  {r.summary && <span className="text-zinc-200">{r.summary.passed}/{r.summary.scenarios} passed</span>}
                  {r.summary && <span className="text-xs text-zinc-500">avg {r.summary.avg_latency_ms} ms · {r.summary.avg_tool_calls} tool calls</span>}
                  <span className="ml-auto text-xs text-zinc-500">{ago(r.created_at)}</span>
                </button>
                {r.summary && (
                  <div className="flex flex-wrap gap-2 border-t border-zinc-800 px-3 py-2">
                    {Object.entries(r.summary.accuracy).map(([m, a]: [string, any]) => (
                      <span key={m} className="text-xs text-zinc-400">{m.replaceAll("_", " ")} <b className="text-zinc-200">{pct(a.rate)}</b></span>
                    ))}
                  </div>
                )}
                {open === r.run_id && <EvalScenarios runId={r.run_id} />}
              </div>
            ))}
          </div>
        )}
      </Query>
    </Card>
  );
}

function EvalScenarios({ runId }: { runId: string }) {
  const q = useQuery({ queryKey: ["evaluation", runId], queryFn: () => api(`/evaluations/${runId}`) });
  return (
    <div className="border-t border-zinc-800">
      <Query q={q}>
        {(d: any) => (
          <Table head={["ID", "Type", "Scenario", "Outcome", "Tools", "Result"]}>
            {d.scenarios.map((s: any) => {
              const failed = s.grades.filter((g: any) => g.passed === false);
              return (
                <tr key={s.scenario_id}>
                  <Td className="font-mono text-xs">{s.scenario_id}</Td>
                  <Td><Badge tone="gray">{s.kind}</Badge></Td>
                  <Td>{s.title}</Td>
                  <Td>{s.outcome ? <Badge>{s.outcome}</Badge> : "—"}</Td>
                  <Td className="tabular-nums">{s.metrics?.tool_calls ?? "—"}</Td>
                  <Td>{s.passed ? <Badge tone="green">pass</Badge> : (
                    <span title={failed.map((g: any) => `${g.metric}: ${g.detail}`).join("\n") || s.error}><Badge tone="red">fail</Badge>
                      <span className="ml-2 text-xs text-rose-300">{s.error ?? failed.map((g: any) => g.metric).join(", ")}</span></span>
                  )}</Td>
                </tr>
              );
            })}
          </Table>
        )}
      </Query>
    </div>
  );
}

function Chaos() {
  const qc = useQueryClient();
  const experiments = useQuery({ queryKey: ["chaos"], queryFn: () => api("/chaos/experiments"), retry: false });
  const results = useQuery({ queryKey: ["chaos-results"], queryFn: () => api("/chaos/results", { query: { limit: 20 } }), retry: false });
  const [result, setResult] = useState<any>(null);
  const run = useMutation({
    mutationFn: (id: string) => api(`/chaos/experiments/${id}/run`, { body: {} }),
    onSuccess: (r) => { setResult(r); qc.invalidateQueries({ queryKey: ["chaos-results"] }); },
  });
  if (experiments.error) return null; // disabled outside development/test (the API answers 404)
  return (
    <Card title={<span className="flex items-center gap-2"><Zap className="size-4" />Chaos experiments (development only, isolated database)</span>}>
      <Query q={experiments}>
        {(d: any) => (
          <div className="grid gap-2 lg:grid-cols-2">
            {d.items.map((e: any) => (
              <div key={e.id} className="flex items-start gap-3 rounded-lg p-3 ring-1 ring-zinc-800">
                <div className="min-w-0 flex-1">
                  <div className="text-[13px] text-zinc-200">{e.name}</div>
                  <div className="text-xs text-zinc-500">{e.hypothesis}</div>
                </div>
                <Button onClick={() => run.mutate(e.id)} disabled={run.isPending}>{run.isPending && run.variables === e.id ? "Running…" : "Run"}</Button>
              </div>
            ))}
          </div>
        )}
      </Query>
      {run.error && <div className="mt-3"><ErrorState error={run.error} /></div>}
      {result && (
        <div className="mt-4 rounded-lg p-3 ring-1 ring-zinc-800">
          <div className="mb-2 flex items-center gap-2 text-[13px]"><span className="text-zinc-200">{result.name}</span>
            <Badge tone={result.passed ? "green" : "red"}>{result.passed ? "passed" : "failed"}</Badge>
            <span className="text-xs text-zinc-500">{result.duration_ms} ms · {result.faults_injected} faults injected · seed {result.seed}</span></div>
          <ul className="space-y-0.5 text-xs">
            {result.checks.map((c: any, i: number) => (
              <li key={i} className={c.passed ? "text-emerald-300" : "text-rose-300"}>{c.passed ? "✓" : "✗"} {c.name}{c.detail && !c.passed ? ` — ${c.detail}` : ""}</li>
            ))}
          </ul>
        </div>
      )}
      <Query q={results}>
        {(d: any) => d.items.length > 0 && (
          <div className="mt-4 text-xs text-zinc-500">
            Recent runs: {d.items.slice(0, 10).map((r: any, i: number) => (
              <span key={i} className={r.passed ? "text-emerald-400" : "text-rose-400"}>{i > 0 && " · "}{r.experiment_id}</span>
            ))}
          </div>
        )}
      </Query>
    </Card>
  );
}
