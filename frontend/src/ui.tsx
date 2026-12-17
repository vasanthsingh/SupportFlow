// Small design system shared by every page: cards, badges, tables, states, buttons, formatting helpers.
import { AlertTriangle, Inbox, Loader2 } from "lucide-react";
import type { ReactNode } from "react";

export const cx = (...c: (string | false | null | undefined)[]) => c.filter(Boolean).join(" ");

// ---------------------------------------------------------------- layout primitives
export function PageHeader({ title, subtitle, actions }: { title: string; subtitle?: ReactNode; actions?: ReactNode }) {
  return (
    <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
      <div>
        <h1 className="text-xl font-semibold tracking-tight text-zinc-100">{title}</h1>
        {subtitle && <p className="mt-1 text-sm text-zinc-500">{subtitle}</p>}
      </div>
      {actions && <div className="flex items-center gap-2">{actions}</div>}
    </div>
  );
}

export function Card({ title, actions, children, className, pad = true }: {
  title?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string; pad?: boolean;
}) {
  return (
    <section className={cx("rounded-xl border border-zinc-800/80 bg-zinc-900/40", className)}>
      {title && (
        <header className="flex items-center justify-between gap-2 border-b border-zinc-800/80 px-4 py-3">
          <h2 className="text-[13px] font-medium text-zinc-300">{title}</h2>
          {actions}
        </header>
      )}
      <div className={pad ? "p-4" : ""}>{children}</div>
    </section>
  );
}

export function Stat({ label, value, hint, icon }: { label: string; value: ReactNode; hint?: ReactNode; icon?: ReactNode }) {
  return (
    <div className="rounded-xl border border-zinc-800/80 bg-zinc-900/40 p-4">
      <div className="flex items-center justify-between text-xs text-zinc-500">
        <span>{label}</span>
        <span className="text-zinc-600">{icon}</span>
      </div>
      <div className="mt-2 text-2xl font-semibold tabular-nums text-zinc-100">{value}</div>
      {hint && <div className="mt-1 text-xs text-zinc-500">{hint}</div>}
    </div>
  );
}

// ---------------------------------------------------------------- badges
const TONES: Record<string, string> = {
  gray: "bg-zinc-800/80 text-zinc-300 ring-zinc-700",
  green: "bg-emerald-500/10 text-emerald-300 ring-emerald-500/30",
  red: "bg-rose-500/10 text-rose-300 ring-rose-500/30",
  amber: "bg-amber-500/10 text-amber-300 ring-amber-500/30",
  blue: "bg-sky-500/10 text-sky-300 ring-sky-500/30",
  violet: "bg-violet-500/10 text-violet-300 ring-violet-500/30",
};

const VALUE_TONE: Record<string, string> = {
  // ticket / session / step statuses
  open: "blue", investigating: "violet", pending_customer: "amber", escalated: "red", resolved: "green", closed: "gray",
  queued: "gray", planning: "violet", running: "violet", waiting_for_approval: "amber", retrying: "amber",
  completed: "green", failed: "red", cancelled: "gray", succeeded: "green", pending: "gray", skipped: "gray",
  blocked: "red", rejected: "red", approved: "green", expired: "gray", awaiting_approval: "amber", duplicate: "gray",
  interrupted: "amber", needs_human: "amber", draft_ready: "blue", awaiting_customer: "amber",
  // priority / risk / sentiment
  critical: "red", high: "amber", medium: "blue", low: "gray",
  very_negative: "red", negative: "amber", neutral: "gray", positive: "green",
  read: "green", write: "amber", sensitive: "red",
};

export function Badge({ children, tone }: { children: ReactNode; tone?: string }) {
  const key = typeof children === "string" ? children.toLowerCase() : "";
  const t = TONES[tone ?? VALUE_TONE[key] ?? "gray"];
  return (
    <span className={cx("inline-flex items-center whitespace-nowrap rounded-md px-1.5 py-0.5 text-[11px] font-medium ring-1 ring-inset", t)}>
      {typeof children === "string" ? children.replaceAll("_", " ") : children}
    </span>
  );
}

// ---------------------------------------------------------------- states
export function Loading({ label = "Loading" }: { label?: string }) {
  return (
    <div className="flex items-center justify-center gap-2 py-12 text-sm text-zinc-500">
      <Loader2 className="size-4 animate-spin" /> {label}…
    </div>
  );
}

export function ErrorState({ error }: { error: unknown }) {
  return (
    <div className="flex items-start gap-2 rounded-lg border border-rose-500/30 bg-rose-500/5 p-3 text-sm text-rose-300">
      <AlertTriangle className="mt-0.5 size-4 shrink-0" />
      <span>{error instanceof Error ? error.message : String(error)}</span>
    </div>
  );
}

export function Empty({ title, hint }: { title: string; hint?: ReactNode }) {
  return (
    <div className="flex flex-col items-center justify-center gap-1 py-10 text-center">
      <Inbox className="mb-1 size-5 text-zinc-600" />
      <div className="text-sm text-zinc-400">{title}</div>
      {hint && <div className="text-xs text-zinc-600">{hint}</div>}
    </div>
  );
}

/** Renders loading / error / content for a TanStack Query result. */
export function Query<T>({ q, children }: { q: { data?: T; error: unknown; isLoading: boolean }; children: (data: T) => ReactNode }) {
  if (q.isLoading) return <Loading />;
  if (q.error) return <ErrorState error={q.error} />;
  if (q.data === undefined) return null;
  return <>{children(q.data)}</>;
}

// ---------------------------------------------------------------- controls
export function Button({ children, variant = "secondary", className, ...props }:
  React.ButtonHTMLAttributes<HTMLButtonElement> & { variant?: "primary" | "secondary" | "danger" | "ghost" }) {
  const v = {
    primary: "bg-indigo-500 text-white hover:bg-indigo-400 disabled:bg-indigo-500/40",
    secondary: "bg-zinc-800 text-zinc-200 hover:bg-zinc-700 ring-1 ring-inset ring-zinc-700",
    danger: "bg-rose-600/90 text-white hover:bg-rose-500",
    ghost: "text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200",
  }[variant];
  return (
    <button
      {...props}
      className={cx("inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-[13px] font-medium transition disabled:cursor-not-allowed disabled:opacity-60", v, className)}
    >
      {children}
    </button>
  );
}

export const inputClass =
  "w-full rounded-lg border border-zinc-800 bg-zinc-900 px-3 py-1.5 text-[13px] text-zinc-200 placeholder:text-zinc-600 focus:border-indigo-500 focus:outline-none";

export function Field({ label, children, hint }: { label: string; children: ReactNode; hint?: ReactNode }) {
  return (
    <label className="block space-y-1">
      <span className="text-xs font-medium text-zinc-400">{label}</span>
      {children}
      {hint && <span className="block text-[11px] text-zinc-600">{hint}</span>}
    </label>
  );
}

export function Modal({ title, onClose, children }: { title: string; onClose: () => void; children: ReactNode }) {
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4" onClick={onClose}>
      <div className="w-full max-w-lg rounded-xl border border-zinc-800 bg-zinc-900 p-5 shadow-2xl" onClick={(e) => e.stopPropagation()}>
        <h3 className="mb-4 text-base font-semibold text-zinc-100">{title}</h3>
        {children}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------- table
export function Table({ head, children }: { head: ReactNode[]; children: ReactNode }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-left text-[13px]">
        <thead className="border-b border-zinc-800 text-[11px] uppercase tracking-wide text-zinc-500">
          <tr>{head.map((h, i) => <th key={i} className="px-4 py-2.5 font-medium">{h}</th>)}</tr>
        </thead>
        <tbody className="divide-y divide-zinc-800/70">{children}</tbody>
      </table>
    </div>
  );
}

export const Td = ({ children, className }: { children?: ReactNode; className?: string }) => (
  <td className={cx("px-4 py-2.5 align-middle", className)}>{children}</td>
);

export function Json({ value, className }: { value: unknown; className?: string }) {
  return (
    <pre className={cx("max-h-72 overflow-auto rounded-lg bg-zinc-950 p-3 font-mono text-[11.5px] leading-relaxed text-zinc-400 ring-1 ring-zinc-800", className)}>
      {JSON.stringify(value, null, 2)}
    </pre>
  );
}

// ---------------------------------------------------------------- formatting
export const pct = (v: number | null | undefined) => (v === null || v === undefined ? "—" : `${(v * 100).toFixed(1)}%`);
export const num = (v: number | null | undefined, digits = 0) =>
  v === null || v === undefined ? "—" : v.toLocaleString(undefined, { maximumFractionDigits: digits });

export function ago(iso: string | null | undefined): string {
  if (!iso) return "—";
  const s = (Date.now() - new Date(iso).getTime()) / 1000;
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)}m ago`;
  if (s < 86400) return `${Math.floor(s / 3600)}h ago`;
  return `${Math.floor(s / 86400)}d ago`;
}

export const dateTime = (iso: string | null | undefined) => (iso ? new Date(iso).toLocaleString() : "—");

export const chartTooltip = {
  contentStyle: { background: "#18181b", border: "1px solid #27272a", borderRadius: 8, fontSize: 12 },
  labelStyle: { color: "#a1a1aa" },
  cursor: { fill: "#27272a55" },
};
