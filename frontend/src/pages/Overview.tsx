import { useQuery } from "@tanstack/react-query";
import { Bot, CheckCircle2, Clock, Inbox, Smile, Ticket, TimerReset } from "lucide-react";
import { Link } from "react-router";
import { Bar, BarChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

import { api } from "../api";
import { ago, Badge, Card, chartTooltip, Empty, num, PageHeader, pct, Query, Stat } from "../ui";

export default function Overview() {
  const q = useQuery({ queryKey: ["overview"], queryFn: () => api("/analytics/overview"), refetchInterval: 15_000 });
  return (
    <>
      <PageHeader title="Overview" subtitle="Live numbers computed from the database" />
      <Query q={q}>
        {(d: any) => {
          const statuses = Object.entries(d.tickets_by_status as Record<string, number>).map(([status, n]) => ({ status, n }));
          return (
            <div className="space-y-6">
              <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
                <Stat label="Total tickets" value={num(d.total_tickets)} icon={<Ticket className="size-4" />} />
                <Stat label="Open tickets" value={num(d.open_tickets)} icon={<Inbox className="size-4" />} />
                <Stat label="Resolved tickets" value={num(d.resolved_tickets)} icon={<CheckCircle2 className="size-4" />} />
                <Stat label="Pending approvals" value={num(d.pending_approvals)} icon={<Clock className="size-4" />}
                  hint={d.pending_approvals > 0 ? <Link className="text-amber-300 hover:underline" to="/approvals">Review now →</Link> : "Nothing waiting"} />
                <Stat label="Avg resolution time" value={d.avg_resolution_hours === null ? "—" : `${num(d.avg_resolution_hours, 1)} h`}
                  icon={<TimerReset className="size-4" />} />
                <Stat label="Automation rate" value={pct(d.automation_rate)} hint="Resolved tickets closed by the agent"
                  icon={<Bot className="size-4" />} />
                <Stat label="Customer satisfaction" value={d.csat_average === null ? "—" : `${num(d.csat_average, 2)} / 5`}
                  hint={`${d.csat_responses} survey responses`} icon={<Smile className="size-4" />} />
              </div>
              <div className="grid gap-6 lg:grid-cols-5">
                <Card title="Tickets by status" className="lg:col-span-2">
                  <div className="h-64">
                    <ResponsiveContainer>
                      <BarChart data={statuses} layout="vertical" margin={{ left: 30 }}>
                        <XAxis type="number" hide />
                        <YAxis type="category" dataKey="status" tick={{ fill: "#a1a1aa", fontSize: 12 }} width={110} axisLine={false} tickLine={false} />
                        <Tooltip {...chartTooltip} />
                        <Bar dataKey="n" name="Tickets" fill="#818cf8" radius={[0, 4, 4, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </Card>
                <Card title="Recent activity" className="lg:col-span-3" pad={false}>
                  {d.recent_activity.length === 0 ? <Empty title="No activity yet" /> : (
                    <ul className="divide-y divide-zinc-800/70">
                      {d.recent_activity.map((a: any, i: number) => (
                        <li key={i} className="flex items-center gap-3 px-4 py-2.5 text-[13px]">
                          <Badge tone={a.type === "agent_session" ? "violet" : "gray"}>{a.type === "agent_session" ? "agent" : "audit"}</Badge>
                          {a.session_id
                            ? <Link to={`/monitor/${a.session_id}`} className="flex-1 truncate text-zinc-300 hover:text-white">{a.title}</Link>
                            : <span className="flex-1 truncate text-zinc-300">{a.title}</span>}
                          {a.detail && <span className="truncate text-xs text-zinc-500">{a.detail}</span>}
                          <span className="w-16 text-right text-xs text-zinc-600">{ago(a.at)}</span>
                        </li>
                      ))}
                    </ul>
                  )}
                </Card>
              </div>
            </div>
          );
        }}
      </Query>
    </>
  );
}
