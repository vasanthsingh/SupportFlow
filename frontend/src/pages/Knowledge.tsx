import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { FilePlus2, RefreshCw, Search, Trash2, Upload } from "lucide-react";
import { useState } from "react";

import { api, can, useUser } from "../api";
import { ago, Badge, Button, Card, Empty, ErrorState, Field, inputClass, Modal, PageHeader, Query, Table, Td } from "../ui";

export default function Knowledge() {
  const user = useUser();
  const qc = useQueryClient();
  const [adding, setAdding] = useState<"upload" | "policy" | null>(null);
  const [viewing, setViewing] = useState<string | null>(null);
  const docs = useQuery({ queryKey: ["knowledge"], queryFn: () => api("/knowledge") });
  const remove = useMutation({ mutationFn: (id: string) => api(`/knowledge/${id}`, { method: "DELETE" }), onSuccess: () => qc.invalidateQueries({ queryKey: ["knowledge"] }) });
  const reindex = useMutation({ mutationFn: () => api("/knowledge/reindex", { body: {} }), onSuccess: () => qc.invalidateQueries({ queryKey: ["knowledge"] }) });
  const writable = can(user, "knowledge:write");

  return (
    <>
      <PageHeader title="Knowledge base" subtitle="Company policies and documentation the agent retrieves (with source references) instead of relying on model knowledge"
        actions={writable && (
          <>
            <Button onClick={() => reindex.mutate()} disabled={reindex.isPending}><RefreshCw className="size-4" />Re-index</Button>
            <Button onClick={() => setAdding("policy")}><FilePlus2 className="size-4" />Add policy</Button>
            <Button variant="primary" onClick={() => setAdding("upload")}><Upload className="size-4" />Upload document</Button>
          </>
        )} />
      {[remove.error, reindex.error].filter(Boolean).map((e, i) => <div key={i} className="mb-4"><ErrorState error={e} /></div>)}
      <div className="space-y-6">
        <SearchBox />
        <Card title="Indexed documents" pad={false}>
          <Query q={docs}>
            {(d: any) => d.items.length === 0 ? <Empty title="No documents" hint="Upload a .txt, .md or .pdf file." /> : (
              <Table head={["Title", "Type", "Policy code", "Chunks", "Flags", "Added", ""]}>
                {d.items.map((doc: any) => (
                  <tr key={doc.id} className="hover:bg-zinc-900/60">
                    <Td><button className="text-left text-zinc-100 hover:underline" onClick={() => setViewing(doc.id)}>{doc.title}</button>
                      <div className="max-w-md truncate text-xs text-zinc-500">{doc.preview}</div></Td>
                    <Td><Badge tone="gray">{doc.source_type}</Badge></Td>
                    <Td>{doc.policy_code ? <Badge tone="blue">{doc.policy_code}</Badge> : <span className="text-zinc-600">—</span>}</Td>
                    <Td className="tabular-nums">{doc.chunk_count}</Td>
                    <Td>{doc.injection_flagged ? <Badge tone="red">instructions detected</Badge> : <span className="text-zinc-600">—</span>}</Td>
                    <Td className="whitespace-nowrap text-xs text-zinc-500">{ago(doc.created_at)}</Td>
                    <Td>{writable && (
                      <button title="Delete (soft)" className="rounded p-1 text-zinc-500 hover:bg-zinc-800 hover:text-rose-300"
                        onClick={() => confirm(`Remove "${doc.title}" from the knowledge base?`) && remove.mutate(doc.id)}>
                        <Trash2 className="size-4" />
                      </button>
                    )}</Td>
                  </tr>
                ))}
              </Table>
            )}
          </Query>
        </Card>
      </div>
      {adding === "upload" && <UploadModal onClose={() => setAdding(null)} />}
      {adding === "policy" && <PolicyModal onClose={() => setAdding(null)} />}
      {viewing && <DocumentModal id={viewing} onClose={() => setViewing(null)} />}
    </>
  );
}

function SearchBox() {
  const [q, setQ] = useState("");
  const [submitted, setSubmitted] = useState("");
  const results = useQuery({
    queryKey: ["knowledge-search", submitted],
    queryFn: () => api("/knowledge/search", { query: { q: submitted, k: 5 } }),
    enabled: submitted.length >= 2,
  });
  return (
    <Card title="Semantic search" actions={results.data && <span className="text-xs text-zinc-500">{results.data.backend} · {results.data.embedding_model}</span>}>
      <form className="relative" onSubmit={(e) => { e.preventDefault(); setSubmitted(q.trim()); }}>
        <Search className="absolute left-2.5 top-2 size-4 text-zinc-600" />
        <input className={inputClass + " pl-8"} placeholder="e.g. can I get a refund after 30 days?" value={q} onChange={(e) => setQ(e.target.value)} />
      </form>
      {submitted.length >= 2 && (
        <div className="mt-4">
          <Query q={results}>
            {(d: any) => d.results.length === 0 ? <Empty title="No matching passages" /> : (
              <ul className="space-y-2">
                {d.results.map((r: any) => (
                  <li key={r.chunk_id ?? `${r.document_id}-${r.chunk_index}`} className="rounded-lg bg-zinc-950 p-3 ring-1 ring-zinc-800">
                    <div className="mb-1 flex items-center gap-2 text-xs">
                      <span className="font-medium text-zinc-200">{r.title}</span>
                      {r.policy_code && <Badge tone="blue">{r.policy_code}</Badge>}
                      <Badge tone="gray">{r.source_type}</Badge>
                      <span className="ml-auto tabular-nums text-zinc-500">score {Number(r.score).toFixed(3)}</span>
                    </div>
                    <p className="text-xs leading-relaxed text-zinc-400">{r.text}</p>
                    <div className="mt-1 font-mono text-[10px] text-zinc-600">source document {r.document_id}</div>
                  </li>
                ))}
              </ul>
            )}
          </Query>
        </div>
      )}
    </Card>
  );
}

const SOURCE_TYPES = ["policy", "faq", "troubleshooting", "product", "shipping", "refund", "general"];

function UploadModal({ onClose }: { onClose: () => void }) {
  const qc = useQueryClient();
  const [file, setFile] = useState<File | null>(null);
  const [meta, setMeta] = useState({ title: "", source_type: "general", policy_code: "" });
  const upload = useMutation({
    mutationFn: () => {
      const form = new FormData();
      form.append("file", file!);
      Object.entries(meta).forEach(([k, v]) => v && form.append(k, v));
      return api("/knowledge/upload", { form });
    },
    onSuccess: () => { qc.invalidateQueries({ queryKey: ["knowledge"] }); onClose(); },
  });
  return (
    <Modal title="Upload document" onClose={onClose}>
      <form className="space-y-3" onSubmit={(e) => { e.preventDefault(); upload.mutate(); }}>
        <Field label="File" hint=".txt, .md or .pdf — text is extracted, chunked and embedded">
          <input type="file" accept=".txt,.md,.pdf" required className="text-[13px] text-zinc-400" onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
        </Field>
        <Field label="Title (optional)"><input className={inputClass} value={meta.title} onChange={(e) => setMeta({ ...meta, title: e.target.value })} /></Field>
        <div className="grid grid-cols-2 gap-3">
          <Field label="Type">
            <select className={inputClass} value={meta.source_type} onChange={(e) => setMeta({ ...meta, source_type: e.target.value })}>
              {SOURCE_TYPES.map((t) => <option key={t}>{t}</option>)}
            </select>
          </Field>
          <Field label="Policy code (optional)"><input className={inputClass} placeholder="POL-XXX-001" value={meta.policy_code} onChange={(e) => setMeta({ ...meta, policy_code: e.target.value })} /></Field>
        </div>
        {upload.error && <ErrorState error={upload.error} />}
        <div className="flex justify-end gap-2"><Button type="button" variant="ghost" onClick={onClose}>Cancel</Button>
          <Button variant="primary" disabled={!file || upload.isPending}>Upload & index</Button></div>
      </form>
    </Modal>
  );
}

function PolicyModal({ onClose }: { onClose: () => void }) {
  const qc = useQueryClient();
  const [form, setForm] = useState({ title: "", policy_code: "", source_type: "policy", content: "" });
  const add = useMutation({
    mutationFn: () => api("/knowledge", { body: { ...form, policy_code: form.policy_code || null } }),
    onSuccess: () => { qc.invalidateQueries({ queryKey: ["knowledge"] }); onClose(); },
  });
  return (
    <Modal title="Add company policy" onClose={onClose}>
      <form className="space-y-3" onSubmit={(e) => { e.preventDefault(); add.mutate(); }}>
        <Field label="Title"><input className={inputClass} required minLength={3} value={form.title} onChange={(e) => setForm({ ...form, title: e.target.value })} /></Field>
        <Field label="Policy code" hint="The agent cites policies by this code, e.g. POL-RETURN-002">
          <input className={inputClass} value={form.policy_code} onChange={(e) => setForm({ ...form, policy_code: e.target.value.toUpperCase() })} />
        </Field>
        <Field label="Policy text"><textarea className={inputClass + " h-40"} required minLength={20} value={form.content} onChange={(e) => setForm({ ...form, content: e.target.value })} /></Field>
        {add.error && <ErrorState error={add.error} />}
        <div className="flex justify-end gap-2"><Button type="button" variant="ghost" onClick={onClose}>Cancel</Button>
          <Button variant="primary" disabled={add.isPending}>Save & index</Button></div>
      </form>
    </Modal>
  );
}

function DocumentModal({ id, onClose }: { id: string; onClose: () => void }) {
  const q = useQuery({ queryKey: ["knowledge", id], queryFn: () => api(`/knowledge/${id}`) });
  return (
    <Modal title={q.data?.document.title ?? "Document"} onClose={onClose}>
      <Query q={q}>
        {(d: any) => (
          <div className="max-h-[60vh] space-y-2 overflow-y-auto">
            <p className="text-xs text-zinc-500">{d.chunks.length} indexed chunks · version {d.document.version}</p>
            {d.chunks.map((c: any) => (
              <div key={c.id} className="rounded-lg bg-zinc-950 p-3 text-xs leading-relaxed text-zinc-400 ring-1 ring-zinc-800">
                <div className="mb-1 font-mono text-[10px] text-zinc-600">chunk {c.chunk_index}</div>{c.text}
              </div>
            ))}
          </div>
        )}
      </Query>
    </Modal>
  );
}
