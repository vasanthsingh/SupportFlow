// App shell: data client, auth gate, sidebar layout and routes.
import "./index.css";

import { QueryClient, QueryClientProvider, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Activity, BarChart3, BookOpen, CheckCircle2, Inbox, LayoutDashboard, LogOut, Settings as SettingsIcon, Wrench, Zap,
} from "lucide-react";
import { StrictMode, useState } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Navigate, NavLink, Route, Routes } from "react-router";

import { api, ApiError, AuthContext, can, type User } from "./api";
import Analytics from "./pages/Analytics";
import Approvals from "./pages/Approvals";
import Knowledge from "./pages/Knowledge";
import Monitor from "./pages/Monitor";
import Overview from "./pages/Overview";
import Settings from "./pages/Settings";
import TicketDetail from "./pages/TicketDetail";
import Tickets from "./pages/Tickets";
import Tools from "./pages/Tools";
import { Button, cx, ErrorState, inputClass, Loading } from "./ui";

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 5_000,
      refetchOnWindowFocus: false,
      retry: (count, err) => !(err instanceof ApiError && err.status < 500) && count < 2,
    },
  },
});

// ---------------------------------------------------------------- auth
function Login() {
  const qc = useQueryClient();
  const [email, setEmail] = useState("admin@supportflow.dev");
  const [password, setPassword] = useState("");
  const login = useMutation({
    mutationFn: () => api("/auth/login", { body: { email, password } }),
    onSuccess: () => qc.invalidateQueries(),
  });
  const demo = [["admin", "Admin#2026"], ["supervisor", "Supervisor#2026"], ["agent", "Agent#2026"], ["analyst", "Analyst#2026"]];
  return (
    <div className="flex min-h-screen items-center justify-center p-4">
      <form
        className="w-full max-w-sm space-y-4 rounded-2xl border border-zinc-800 bg-zinc-900/60 p-6"
        onSubmit={(e) => { e.preventDefault(); login.mutate(); }}
      >
        <div className="flex items-center gap-2">
          <div className="flex size-8 items-center justify-center rounded-lg bg-indigo-500"><Zap className="size-4 text-white" /></div>
          <div>
            <div className="font-semibold text-zinc-100">SupportFlow</div>
            <div className="text-xs text-zinc-500">Autonomous support agent harness</div>
          </div>
        </div>
        <input className={inputClass} value={email} onChange={(e) => setEmail(e.target.value)} placeholder="Email" autoComplete="username" />
        <input className={inputClass} type="password" value={password} onChange={(e) => setPassword(e.target.value)} placeholder="Password" autoComplete="current-password" />
        {login.error && <ErrorState error={login.error} />}
        <Button variant="primary" className="w-full justify-center" disabled={login.isPending}>Sign in</Button>
        <div className="space-y-1 border-t border-zinc-800 pt-3 text-xs text-zinc-500">
          <div>Development accounts (seeded):</div>
          <div className="flex flex-wrap gap-1.5">
            {demo.map(([role, pw]) => (
              <button type="button" key={role} className="rounded bg-zinc-800 px-2 py-0.5 text-zinc-300 hover:bg-zinc-700"
                onClick={() => { setEmail(`${role}@supportflow.dev`); setPassword(pw); }}>{role}</button>
            ))}
          </div>
        </div>
      </form>
    </div>
  );
}

// ---------------------------------------------------------------- layout
const NAV = [
  { to: "/", label: "Overview", icon: LayoutDashboard, perm: "analytics:read" },
  { to: "/tickets", label: "Inbox", icon: Inbox },
  { to: "/monitor", label: "Execution monitor", icon: Activity, perm: "executions:read" },
  { to: "/approvals", label: "Approvals", icon: CheckCircle2, perm: "approvals:read" },
  { to: "/knowledge", label: "Knowledge base", icon: BookOpen, perm: "knowledge:read" },
  { to: "/tools", label: "Tool registry", icon: Wrench, perm: "tools:read" },
  { to: "/analytics", label: "Analytics", icon: BarChart3, perm: "analytics:read" },
  { to: "/settings", label: "Settings", icon: SettingsIcon, perm: "settings:read" },
];

function Sidebar({ user }: { user: User }) {
  const qc = useQueryClient();
  const pending = useQuery({
    queryKey: ["approvals", "pending-count"],
    queryFn: () => api("/approvals", { query: { status: "pending", page_size: 1 } }),
    enabled: can(user, "approvals:read"),
    refetchInterval: 10_000,
  });
  const logout = useMutation({ mutationFn: () => api("/auth/logout", { body: {} }), onSuccess: () => qc.clear() });
  return (
    <aside className="sticky top-0 flex h-screen w-56 shrink-0 flex-col border-r border-zinc-800/80 bg-zinc-950 px-3 py-4">
      <div className="mb-6 flex items-center gap-2 px-2">
        <div className="flex size-7 items-center justify-center rounded-lg bg-indigo-500"><Zap className="size-4 text-white" /></div>
        <span className="font-semibold text-zinc-100">SupportFlow</span>
      </div>
      <nav className="flex-1 space-y-0.5">
        {NAV.filter((n) => !n.perm || can(user, n.perm)).map(({ to, label, icon: Icon }) => (
          <NavLink key={to} to={to} end={to === "/"}
            className={({ isActive }) => cx("flex items-center gap-2.5 rounded-lg px-2 py-1.5 text-[13px]",
              isActive ? "bg-zinc-800/80 text-zinc-100" : "text-zinc-400 hover:bg-zinc-900 hover:text-zinc-200")}>
            <Icon className="size-4" />
            <span className="flex-1">{label}</span>
            {to === "/approvals" && pending.data?.total > 0 && (
              <span className="rounded-full bg-amber-500/20 px-1.5 text-[11px] text-amber-300">{pending.data.total}</span>
            )}
          </NavLink>
        ))}
      </nav>
      <div className="border-t border-zinc-800 pt-3">
        <div className="px-2 text-[13px] text-zinc-300">{user.name}</div>
        <div className="flex items-center justify-between px-2 text-xs text-zinc-500">
          <span className="capitalize">{user.role}</span>
          <button title="Sign out" className="rounded p-1 hover:bg-zinc-800 hover:text-zinc-300" onClick={() => logout.mutate()}>
            <LogOut className="size-3.5" />
          </button>
        </div>
      </div>
    </aside>
  );
}

function App() {
  const me = useQuery({ queryKey: ["me"], queryFn: () => api<{ user: User }>("/auth/me"), retry: false });
  if (me.isLoading) return <Loading label="Starting" />;
  if (me.error) {
    if (me.error instanceof ApiError && me.error.status === 401) return <Login />;
    return <div className="p-8"><ErrorState error={me.error} /></div>;
  }
  const user = me.data!.user;
  const home = can(user, "analytics:read") ? <Overview /> : <Navigate to="/tickets" replace />;
  return (
    <AuthContext.Provider value={user}>
      <div className="flex min-h-screen">
        <Sidebar user={user} />
        <main className="min-w-0 flex-1 px-8 py-6">
          <Routes>
            <Route path="/" element={home} />
            <Route path="/tickets" element={<Tickets />} />
            <Route path="/tickets/:id" element={<TicketDetail />} />
            <Route path="/monitor" element={<Monitor />} />
            <Route path="/monitor/:id" element={<Monitor />} />
            <Route path="/approvals" element={<Approvals />} />
            <Route path="/knowledge" element={<Knowledge />} />
            <Route path="/tools" element={<Tools />} />
            <Route path="/analytics" element={<Analytics />} />
            <Route path="/settings" element={<Settings />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </main>
      </div>
    </AuthContext.Provider>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <App />
      </BrowserRouter>
    </QueryClientProvider>
  </StrictMode>,
);
