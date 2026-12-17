import { createContext, useContext } from "react";

// Thin client for the SupportFlow REST API. Auth is an HttpOnly cookie set by /api/auth/login;
// every non-GET request echoes the CSRF cookie in the x-csrf-token header (double-submit pattern).

export class ApiError extends Error {
  constructor(public status: number, message: string, public code?: string) {
    super(message);
  }
}

function csrfToken(): string | undefined {
  return document.cookie.split("; ").find((c) => c.startsWith("sf_csrf="))?.split("=")[1];
}

type Query = Record<string, string | number | boolean | undefined | null>;

export async function api<T = any>(
  path: string,
  opts: { method?: string; body?: unknown; form?: FormData; query?: Query } = {},
): Promise<T> {
  const method = opts.method ?? (opts.body !== undefined || opts.form ? "POST" : "GET");
  const qs = opts.query
    ? "?" + new URLSearchParams(Object.entries(opts.query).filter(([, v]) => v !== undefined && v !== null && v !== "")
        .map(([k, v]) => [k, String(v)])).toString()
    : "";
  const headers: Record<string, string> = {};
  if (method !== "GET") headers["x-csrf-token"] = csrfToken() ?? "";
  if (opts.body !== undefined) headers["content-type"] = "application/json";
  const res = await fetch(`/api${path}${qs}`, {
    method,
    headers,
    credentials: "same-origin",
    body: opts.form ?? (opts.body !== undefined ? JSON.stringify(opts.body) : undefined),
  });
  if (!res.ok) {
    let message = res.statusText;
    let code: string | undefined;
    try {
      const data = await res.json();
      message = data?.error?.message ?? data?.detail ?? message;
      code = data?.error?.code;
      if (Array.isArray(message)) message = message.map((m: any) => m.msg).join("; ");
    } catch {
      /* not JSON */
    }
    throw new ApiError(res.status, message, code);
  }
  return res.json() as Promise<T>;
}

// ---------------------------------------------------------------- shared types (only what the UI reads)
export interface User { id: string; email: string; name: string; role: string; permissions: string[] }

export interface Ticket {
  id: string; ticket_number: string; subject: string; body?: string; status: string; category?: string | null;
  priority?: string | null; sentiment?: string | null; urgency?: string | null; channel: string; created_at: string;
  updated_at: string; customer_name?: string; customer_tier?: string; assigned_agent?: string; assigned_to?: string | null;
  latest_session_id?: string | null; escalation?: any; classification?: any; latest_outcome?: string | null;
  resolution_summary?: string | null; csat_score?: number | null;
}

export interface Page<T> { items: T[]; total: number; page: number; page_size: number; pages: number }

export interface SessionSummary {
  id: string; ticket_id: string; ticket_number?: string; status: string; outcome?: string | null; provider?: string;
  degraded: boolean; metrics: Record<string, number>; created_at: string; updated_at: string; finished_at?: string | null;
  pending_approval?: any; phase?: string | null;
}

export interface PlanStep {
  id: string; description: string; tool: string; args: Record<string, unknown>; status: string; depends_on: string[]; rationale?: string;
  result_summary?: string | null; error?: string | null; error_kind?: string | null; approval_id?: string | null;
}

export interface ToolCall {
  id: string; tool: string; step_id: string; status: string; args: any; result?: any; error?: string | null;
  error_kind?: string | null; attempts?: number; duration_ms?: number | null; started_at: string; approval_id?: string | null;
  verified?: boolean;
}

export interface Approval {
  id: string; session_id: string; ticket_id: string; ticket_number?: string; tool: string; args: any;
  action_description: string; reason_required: string; risk: string; status: string; requested_at: string;
  customer?: { name?: string; customer_ref?: string; tier?: string }; evidence: any[];
  decided_by?: { name: string; role: string } | null; decided_at?: string | null; decision_reason?: string | null;
  executed?: { ok: boolean; tool_call_id: string; at: string } | null;
}

export interface ExecutionEvent { id: string; seq: number; type: string; payload: any; created_at: string }

export const can = (user: User | undefined, permission: string) => !!user?.permissions.includes(permission);

export const AuthContext = createContext<User | undefined>(undefined);
export const useUser = () => useContext(AuthContext);
