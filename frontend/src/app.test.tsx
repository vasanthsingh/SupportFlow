import { render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { api, ApiError } from "./api";
import { ago, Badge, pct, Query } from "./ui";

describe("api client", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("sends the CSRF cookie back as a header on writes, not on reads", async () => {
    document.cookie = "sf_csrf=token123";
    const fetchMock = vi.fn().mockImplementation(async () => new Response(JSON.stringify({ ok: true }), { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
    await api("/tickets", { body: { subject: "x" } });
    await api("/tickets", { query: { status: "open", empty: "" } });
    const [writeUrl, write] = fetchMock.mock.calls[0];
    const [readUrl, read] = fetchMock.mock.calls[1];
    expect(writeUrl).toBe("/api/tickets");
    expect(write.method).toBe("POST");
    expect(write.headers["x-csrf-token"]).toBe("token123");
    expect(readUrl).toBe("/api/tickets?status=open");
    expect(read.headers["x-csrf-token"]).toBeUndefined();
  });

  it("raises ApiError with the server's structured message", async () => {
    const body = { error: { code: "business_rule", message: "Refunds always require human approval" } };
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify(body), { status: 422 })));
    const err = await api("/settings", { method: "PUT", body: {} }).catch((e) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(err.status).toBe(422);
    expect(err.code).toBe("business_rule");
    expect(err.message).toBe("Refunds always require human approval");
  });
});

describe("ui", () => {
  it("formats values", () => {
    expect(pct(0.4567)).toBe("45.7%");
    expect(pct(null)).toBe("—");
    expect(ago(new Date().toISOString())).toBe("just now");
    expect(ago(new Date(Date.now() - 3 * 3600_000).toISOString())).toBe("3h ago");
  });

  it("colours status badges and humanises snake_case", () => {
    render(<Badge>waiting_for_approval</Badge>);
    const badge = screen.getByText("waiting for approval");
    expect(badge.className).toContain("amber");
  });

  it("renders loading, error and data states", () => {
    const { rerender } = render(<Query q={{ isLoading: true, error: null }}>{() => <p>data</p>}</Query>);
    expect(screen.getByText(/Loading/)).toBeInTheDocument();
    rerender(<Query q={{ isLoading: false, error: new Error("boom") }}>{() => <p>data</p>}</Query>);
    expect(screen.getByText("boom")).toBeInTheDocument();
    rerender(<Query q={{ isLoading: false, error: null, data: 3 }}>{(n) => <p>value {n}</p>}</Query>);
    expect(screen.getByText("value 3")).toBeInTheDocument();
  });
});
