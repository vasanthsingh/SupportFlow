import { useQuery } from "@tanstack/react-query";
import { useState } from "react";

import { api } from "../api";
import { Badge, Card, cx, Json, num, PageHeader, pct, Query } from "../ui";

export default function Tools() {
  const q = useQuery({ queryKey: ["tools"], queryFn: () => api("/tools"), refetchInterval: 15_000 });
  const [open, setOpen] = useState<string | null>(null);
  return (
    <>
      <PageHeader title="Tool registry"
        subtitle="Every action the agent can take. The model may only select these; arguments are schema-validated and permission-checked before execution." />
      <Query q={q}>
        {(d: any) => {
          const groups: Record<string, any[]> = {};
          d.items.forEach((t: any) => (groups[t.category] ??= []).push(t));
          return (
            <div className="space-y-6">
              {Object.entries(groups).map(([category, tools]) => (
                <Card key={category} title={<span className="capitalize">{category} tools</span>} pad={false}>
                  <ul className="divide-y divide-zinc-800/70">
                    {tools.map((t) => {
                      const s = t.stats ?? {};
                      return (
                        <li key={t.name}>
                          <button className="grid w-full grid-cols-[1fr_auto] items-center gap-4 px-4 py-3 text-left hover:bg-zinc-900/60 lg:grid-cols-[minmax(0,1fr)_340px]"
                            onClick={() => setOpen(open === t.name ? null : t.name)}>
                            <div className="min-w-0">
                              <div className="flex flex-wrap items-center gap-2">
                                <span className="font-mono text-[13px] text-zinc-100">{t.name}</span>
                                <Badge>{t.permission}</Badge>
                                <Badge tone={t.risk === "critical" || t.risk === "high" ? "red" : t.risk === "medium" ? "amber" : "gray"}>{`risk ${t.risk}`}</Badge>
                                {t.requires_approval && <Badge tone="amber">approval</Badge>}
                                {t.idempotency === "key_required" && <Badge tone="violet">idempotency key</Badge>}
                                {!t.enabled && <Badge tone="gray">disabled</Badge>}
                                {t.circuit && t.circuit.state !== "closed" && <Badge tone="red">{`circuit ${t.circuit.state}`}</Badge>}
                              </div>
                              <p className="mt-0.5 truncate text-xs text-zinc-500">{t.description}</p>
                            </div>
                            <div className="grid grid-cols-4 gap-3 text-right text-xs tabular-nums">
                              <Metric label="calls" value={num(s.calls)} />
                              <Metric label="success" value={pct(s.success_rate)} tone={s.success_rate !== null && s.success_rate < 0.9 ? "text-amber-300" : undefined} />
                              <Metric label="failed" value={num(s.failed ?? 0)} tone={s.failed ? "text-rose-300" : undefined} />
                              <Metric label="avg" value={s.avg_duration_ms != null ? `${num(s.avg_duration_ms, 1)}ms` : "—"} />
                            </div>
                          </button>
                          {open === t.name && (
                            <div className="grid gap-4 px-4 pb-4 lg:grid-cols-2">
                              <div>
                                <div className="mb-1 text-[11px] text-zinc-500">Input schema</div>
                                <Json value={t.input_schema} />
                              </div>
                              <div className="space-y-2 text-xs">
                                <div className="text-[11px] text-zinc-500">Execution policy</div>
                                <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1">
                                  <dt className="text-zinc-500">Timeout</dt><dd>{t.timeout_s}s</dd>
                                  <dt className="text-zinc-500">Retry</dt><dd>{t.retry_policy.max_attempts} attempts, base {t.retry_policy.base_delay_s}s, full jitter</dd>
                                  <dt className="text-zinc-500">Idempotency</dt><dd>{t.idempotency.replaceAll("_", " ")}</dd>
                                  <dt className="text-zinc-500">Read-only</dt><dd>{t.read_only ? "yes (may run in parallel)" : "no (runs sequentially)"}</dd>
                                  <dt className="text-zinc-500">Result verifier</dt><dd>{t.has_verifier ? "yes (used for crash recovery)" : "—"}</dd>
                                  <dt className="text-zinc-500">Duplicates / rejected</dt><dd>{s.duplicates ?? 0} / {s.rejected ?? 0}</dd>
                                  <dt className="text-zinc-500">Retries</dt><dd>{s.retries ?? 0}</dd>
                                </dl>
                                {s.failures_by_kind && Object.keys(s.failures_by_kind).length > 0 && (
                                  <div className="flex flex-wrap gap-1.5 pt-1">
                                    {Object.entries(s.failures_by_kind).map(([k, n]) => <Badge key={k} tone="red">{`${k}: ${n}`}</Badge>)}
                                  </div>
                                )}
                              </div>
                            </div>
                          )}
                        </li>
                      );
                    })}
                  </ul>
                </Card>
              ))}
            </div>
          );
        }}
      </Query>
    </>
  );
}

const Metric = ({ label, value, tone }: { label: string; value: string; tone?: string }) => (
  <div><div className={cx("text-[13px] text-zinc-200", tone)}>{value}</div><div className="text-[10px] uppercase text-zinc-600">{label}</div></div>
);
