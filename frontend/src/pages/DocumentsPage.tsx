import * as Dialog from "@radix-ui/react-dialog";
import * as Tabs from "@radix-ui/react-tabs";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  AlertCircle,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  FileText,
  RefreshCw,
  Search,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { toast } from "sonner";
import {
  Button,
  ConfirmDialog,
  CopyButton,
  EmptyState,
  ErrorBanner,
  PageHeader,
  StatusBadge,
  TableSkeleton,
  statusToneFor,
} from "@/components/ui";
import { usePreferences } from "@/hooks/usePreferences";
import { api } from "@/services/api";
import type { DocumentSummary } from "@/types/api";
import {
  formatBytes,
  formatDateTime,
  formatLabel,
  splitHighlightParts,
} from "@/utils/format";

const PAGE_SIZE = 25;
const ACCEPTED_EXTS = ".pdf,.txt,.csv,.png,.jpg,.jpeg";

interface UploadItemState {
  id: string;
  file: File;
  status: "pending" | "uploading" | "done" | "duplicate" | "error";
  progress: number;
  message: string;
}

export default function DocumentsPage() {
  const queryClient = useQueryClient();
  const [searchParams, setSearchParams] = useSearchParams();
  const { prefs, activeCollection } = usePreferences();

  const [searchInput, setSearchInput] = useState("");
  const [debouncedQ, setDebouncedQ] = useState("");
  const [collectionFilter, setCollectionFilter] = useState("");
  const [sourceFilter, setSourceFilter] = useState("");
  const [statusFilter, setStatusFilter] = useState("");
  const [formatFilter, setFormatFilter] = useState("");
  const [sortKey, setSortKey] = useState<"created_at" | "filename" | "page_count" | "chunk_count">("created_at");
  const [sortDir, setSortDir] = useState<"asc" | "desc">("desc");
  const [page, setPage] = useState(0);
  const [selectedDocId, setSelectedDocId] = useState<string | null>(searchParams.get("doc"));
  const [highlightQuery] = useState<string>(searchParams.get("highlight") || "");
  const [uploadOpen, setUploadOpen] = useState(searchParams.get("upload") === "1");
  const [deleteTarget, setDeleteTarget] = useState<DocumentSummary | null>(null);
  const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set());
  const [imgZoom, setImgZoom] = useState(100);

  // Debounce search query
  useEffect(() => {
    const t = window.setTimeout(() => {
      setDebouncedQ(searchInput.trim());
      setPage(0);
    }, 280);
    return () => window.clearTimeout(t);
  }, [searchInput]);

  useEffect(() => {
    if (searchParams.get("upload") === "1") setUploadOpen(true);
    const docParam = searchParams.get("doc");
    if (docParam) setSelectedDocId(docParam);
  }, [searchParams]);

  const docsQ = useQuery({
    queryKey: ["documents", collectionFilter, sourceFilter, statusFilter, debouncedQ, page],
    queryFn: () =>
      api.listDocuments({
        collection_id: collectionFilter || undefined,
        source_type: sourceFilter || undefined,
        status: statusFilter || undefined,
        q: debouncedQ || undefined,
        limit: PAGE_SIZE,
        offset: page * PAGE_SIZE,
      }),
  });

  const detailQ = useQuery({
    queryKey: ["document-detail", selectedDocId],
    queryFn: () => api.getDocument(selectedDocId!),
    enabled: Boolean(selectedDocId),
  });

  const chunksQ = useQuery({
    queryKey: ["document-chunks", selectedDocId],
    queryFn: () => api.getDocumentChunks(selectedDocId!),
    enabled: Boolean(selectedDocId),
  });

  const deleteMut = useMutation({
    mutationFn: (docId: string) => api.deleteDocument(docId),
    onSuccess: (_data, docId) => {
      toast.success("Document deleted and indexes synchronized.");
      setDeleteTarget(null);
      if (selectedDocId === docId) setSelectedDocId(null);
      queryClient.invalidateQueries({ queryKey: ["documents"] });
      queryClient.invalidateQueries({ queryKey: ["dashboard-summary"] });
    },
    onError: (err) => {
      toast.error(err instanceof Error ? err.message : "Failed to delete document.");
    },
  });

  const visibleDocs = useMemo(() => {
    let rows = docsQ.data || [];
    if (formatFilter) rows = rows.filter((d) => d.file_format.toLowerCase() === formatFilter);
    return [...rows].sort((a, b) => {
      const factor = sortDir === "asc" ? 1 : -1;
      if (sortKey === "filename") return factor * a.filename.localeCompare(b.filename);
      if (sortKey === "page_count") return factor * (a.page_count - b.page_count);
      if (sortKey === "chunk_count") return factor * (a.chunk_count - b.chunk_count);
      return factor * (new Date(a.created_at).getTime() - new Date(b.created_at).getTime());
    });
  }, [docsQ.data, formatFilter, sortKey, sortDir]);

  const toggleSort = (k: typeof sortKey) => {
    if (sortKey === k) setSortDir((d) => (d === "asc" ? "desc" : "asc"));
    else {
      setSortKey(k);
      setSortDir("asc");
    }
  };

  const toggleSelect = (id: string) => {
    setSelectedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const densityPad = prefs.tableDensity === "compact" ? "py-1.5" : "py-2.5";

  return (
    <div>
      <PageHeader
        title="Documents"
        meta={
          <StatusBadge tone="neutral">
            {docsQ.data ? `${visibleDocs.length} shown (page ${page + 1})` : "Loading"}
          </StatusBadge>
        }
        subtitle="Manage indexed PDFs, scanned OCR notes, CSV panels, text policies, and benchmark abstracts."
        actions={
          <>
            <Button
              variant="secondary"
              size="sm"
              onClick={() => docsQ.refetch()}
              disabled={docsQ.isFetching}
            >
              <RefreshCw className={`h-3.5 w-3.5 ${docsQ.isFetching ? "animate-spin" : ""}`} />
              Refresh
            </Button>
            <Button variant="primary" size="sm" onClick={() => setUploadOpen(true)}>
              <Upload className="h-3.5 w-3.5" />
              Upload documents
            </Button>
          </>
        }
      />

      {/* Toolbar */}
      <div className="mb-4 flex flex-wrap items-center gap-2.5">
        <div className="relative flex-1 min-w-[200px] max-w-sm">
          <Search className="h-3.5 w-3.5 text-ink-muted absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
          <input
            type="search"
            value={searchInput}
            onChange={(e) => setSearchInput(e.target.value)}
            placeholder="Search by document name..."
            aria-label="Search documents"
            className="h-9 w-full rounded-sm border border-line bg-surface pl-8 pr-3 text-[13px] text-ink placeholder:text-ink-muted focus:border-accent"
          />
        </div>
        <select
          aria-label="Filter by collection"
          value={collectionFilter}
          onChange={(e) => { setCollectionFilter(e.target.value); setPage(0); }}
          className="h-9 rounded-sm border border-line bg-surface px-2.5 text-[13px] text-ink"
        >
          <option value="">All collections</option>
          <option value="synthetic_demo_v2">synthetic_demo_v2</option>
          <option value="synthetic_demo">synthetic_demo</option>
          <option value="policy_demo">policy_demo</option>
          <option value="conflict_demo">conflict_demo</option>
          <option value="uploaded">uploaded</option>
          <option value="nfcorpus">nfcorpus (Benchmark)</option>
        </select>
        <select
          aria-label="Filter by source type"
          value={sourceFilter}
          onChange={(e) => { setSourceFilter(e.target.value); setPage(0); }}
          className="h-9 rounded-sm border border-line bg-surface px-2.5 text-[13px] text-ink"
        >
          <option value="">All sources</option>
          <option value="synthetic_demo">Synthetic demo</option>
          <option value="uploaded">Uploaded</option>
          <option value="nfcorpus">NFCorpus benchmark</option>
        </select>
        <select
          aria-label="Filter by status"
          value={statusFilter}
          onChange={(e) => { setStatusFilter(e.target.value); setPage(0); }}
          className="h-9 rounded-sm border border-line bg-surface px-2.5 text-[13px] text-ink"
        >
          <option value="">All statuses</option>
          <option value="indexed">Indexed</option>
          <option value="failed">Failed</option>
          <option value="ocr_unavailable">OCR unavailable</option>
        </select>
        <select
          aria-label="Filter by file format"
          value={formatFilter}
          onChange={(e) => setFormatFilter(e.target.value)}
          className="h-9 rounded-sm border border-line bg-surface px-2.5 text-[13px] text-ink"
        >
          <option value="">All formats</option>
          <option value="pdf">PDF</option>
          <option value="txt">TXT</option>
          <option value="csv">CSV</option>
          <option value="png">PNG</option>
          <option value="jpg">JPG</option>
          <option value="json">JSON</option>
        </select>
        {(collectionFilter || sourceFilter || statusFilter || formatFilter || searchInput) && (
          <Button
            variant="ghost"
            size="sm"
            onClick={() => {
              setCollectionFilter("");
              setSourceFilter("");
              setStatusFilter("");
              setFormatFilter("");
              setSearchInput("");
              setPage(0);
            }}
          >
            Clear filters
          </Button>
        )}
      </div>

      {selectedIds.size > 0 && (
        <div className="mb-3 flex items-center justify-between rounded-sm border border-teal-200 bg-accent-subtle px-3 py-2 text-[12.5px] text-accent">
          <span>{selectedIds.size} document(s) selected</span>
          <button type="button" onClick={() => setSelectedIds(new Set())} className="underline">
            Clear selection
          </button>
        </div>
      )}

      {docsQ.isError && (
        <ErrorBanner
          message={docsQ.error instanceof Error ? docsQ.error.message : "Failed to load documents."}
          onRetry={() => docsQ.refetch()}
          className="mb-4"
        />
      )}

      {/* Main split: Table + Preview panel */}
      <div className="flex flex-col xl:flex-row gap-5 min-w-0 items-start">
        <div className="flex-1 w-full min-w-0">
          {docsQ.isLoading ? (
            <TableSkeleton rows={8} cols={7} />
          ) : visibleDocs.length === 0 ? (
            <EmptyState
              icon={<FileText className="h-7 w-7" />}
              title="No matching documents"
              description="Adjust your filters or upload a synthetic PDF, CSV, TXT, PNG, or JPG document to index."
              action={
                <Button variant="primary" size="sm" onClick={() => setUploadOpen(true)}>
                  Upload documents
                </Button>
              }
            />
          ) : (
            <>
              <div
                role="region"
                aria-label="Document library table"
                tabIndex={0}
                className="overflow-x-auto rounded-md border border-line bg-surface ct-scroll"
              >
                <table className="w-full text-left border-collapse">
                  <thead className="sticky top-0 z-10 bg-surface-subtle">
                    <tr className="border-b border-line text-[11px] font-semibold uppercase tracking-wider text-ink-secondary">
                      <th scope="col" className="w-9 px-2.5 py-2.5">
                        <span className="sr-only">Select</span>
                      </th>
                      <th
                        scope="col"
                        aria-sort={sortKey === "filename" ? (sortDir === "asc" ? "ascending" : "descending") : undefined}
                        className="p-0"
                      >
                        <button
                          type="button"
                          onClick={() => toggleSort("filename")}
                          className="w-full px-2.5 py-2.5 text-left uppercase tracking-wider hover:text-ink"
                        >
                          Document {sortKey === "filename" ? (sortDir === "asc" ? "↑" : "↓") : ""}
                        </button>
                      </th>
                      <th scope="col" className="px-2.5 py-2.5">Type</th>
                      <th scope="col" className="px-2.5 py-2.5 hidden md:table-cell">Collection</th>
                      <th
                        scope="col"
                        aria-sort={sortKey === "page_count" ? (sortDir === "asc" ? "ascending" : "descending") : undefined}
                        className="p-0 text-right"
                      >
                        <button
                          type="button"
                          onClick={() => toggleSort("page_count")}
                          className="w-full px-2.5 py-2.5 text-right uppercase tracking-wider hover:text-ink"
                        >
                          Pg
                        </button>
                      </th>
                      <th
                        scope="col"
                        aria-sort={sortKey === "chunk_count" ? (sortDir === "asc" ? "ascending" : "descending") : undefined}
                        className="p-0 text-right"
                      >
                        <button
                          type="button"
                          onClick={() => toggleSort("chunk_count")}
                          className="w-full px-2.5 py-2.5 text-right uppercase tracking-wider hover:text-ink"
                        >
                          Chk
                        </button>
                      </th>
                      <th scope="col" className="px-2.5 py-2.5">OCR</th>
                      <th scope="col" className="px-2.5 py-2.5">Status</th>
                      <th scope="col" className="px-2.5 py-2.5 text-right hidden 2xl:table-cell">Added</th>
                      <th scope="col" className="px-2.5 py-2.5 text-right">Del</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-line text-[12.5px]">
                    {visibleDocs.map((doc) => {
                      const active = doc.id === selectedDocId;
                      return (
                        <tr
                          key={doc.id}
                          onClick={() => {
                            setSelectedDocId(doc.id);
                            setSearchParams((prev) => {
                              prev.set("doc", doc.id);
                              return prev;
                            });
                          }}
                          className={`cursor-pointer transition-colors ${
                            active ? "bg-accent-subtle/60" : "hover:bg-canvas"
                          }`}
                        >
                          <td
                            className={`px-2.5 ${densityPad}`}
                            onClick={(e) => {
                              e.stopPropagation();
                              toggleSelect(doc.id);
                            }}
                          >
                            <input
                              type="checkbox"
                              checked={selectedIds.has(doc.id)}
                              onChange={() => {}}
                              aria-label={`Select ${doc.filename}`}
                              className="h-3.5 w-3.5 accent-[#0F766E]"
                            />
                          </td>
                          <td className={`px-2.5 ${densityPad} max-w-[230px]`}>
                            <div className="font-medium text-ink truncate">{doc.filename}</div>
                            <div className="flex items-center gap-1.5 text-[11px] text-ink-muted">
                              <span className="font-mono uppercase">{doc.file_format}</span>
                              <span>·</span>
                              <span className="tabular-nums">{formatBytes(doc.file_size_bytes)}</span>
                              {doc.source_type === "synthetic_demo" && (
                                <span className="text-teal-700 font-medium">Synthetic</span>
                              )}
                              {doc.source_type === "nfcorpus" && <span>Benchmark</span>}
                            </div>
                          </td>
                          <td className={`px-2.5 ${densityPad} text-ink-secondary whitespace-nowrap`}>
                            {formatLabel(doc.document_type)}
                          </td>
                          <td className={`px-2.5 ${densityPad} font-mono text-[11.5px] text-ink-secondary hidden md:table-cell`}>
                            {doc.collection_id}
                            {doc.patient_scope ? ` / ${doc.patient_scope}` : ""}
                          </td>
                          <td className={`px-2.5 ${densityPad} text-right font-mono tabular-nums text-ink`}>
                            {doc.page_count}
                          </td>
                          <td className={`px-2.5 ${densityPad} text-right font-mono tabular-nums text-ink`}>
                            {doc.chunk_count}
                          </td>
                          <td className={`px-2.5 ${densityPad}`}>
                            <StatusBadge tone={doc.ocr_used ? "info" : "neutral"}>
                              {doc.ocr_used ? "OCR" : "Native"}
                            </StatusBadge>
                          </td>
                          <td className={`px-2.5 ${densityPad}`}>
                            <StatusBadge tone={statusToneFor(doc.status)}>
                              {formatLabel(doc.status)}
                            </StatusBadge>
                          </td>
                          <td className={`px-2.5 ${densityPad} text-right text-[11.5px] text-ink-muted whitespace-nowrap hidden 2xl:table-cell`}>
                            {formatDateTime(doc.created_at)}
                          </td>
                          <td
                            className={`px-2.5 ${densityPad} text-right whitespace-nowrap`}
                            onClick={(e) => e.stopPropagation()}
                          >
                            <button
                              type="button"
                              aria-label={`Delete ${doc.filename}`}
                              onClick={() => setDeleteTarget(doc)}
                              className="rounded-sm p-1 text-ink-muted hover:bg-err-subtle hover:text-err transition-colors"
                            >
                              <Trash2 className="h-3.5 w-3.5" />
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              {/* Pagination bar */}
              <div className="mt-3 flex items-center justify-between text-[12.5px] text-ink-secondary">
                <span>
                  Showing {page * PAGE_SIZE + 1}–{page * PAGE_SIZE + visibleDocs.length}
                </span>
                <div className="flex items-center gap-1.5">
                  <Button
                    variant="secondary"
                    size="sm"
                    disabled={page === 0}
                    onClick={() => setPage((p) => Math.max(0, p - 1))}
                  >
                    <ChevronLeft className="h-3.5 w-3.5" /> Prev
                  </Button>
                  <Button
                    variant="secondary"
                    size="sm"
                    disabled={(docsQ.data || []).length < PAGE_SIZE}
                    onClick={() => setPage((p) => p + 1)}
                  >
                    Next <ChevronRight className="h-3.5 w-3.5" />
                  </Button>
                </div>
              </div>
            </>
          )}
        </div>

        {/* Document Preview / Detail Drawer */}
        {selectedDocId && (
          <aside
            aria-label="Document detail inspector"
            className="w-full xl:w-[440px] shrink-0 rounded-md border border-line bg-surface overflow-hidden sticky top-[70px] max-h-[calc(100vh-92px)] flex flex-col"
          >
            <div className="flex items-start justify-between gap-2 border-b border-line px-4 py-3 bg-surface-subtle">
              <div className="min-w-0">
                <div className="font-semibold text-[14px] text-ink truncate">
                  {detailQ.data?.filename || "Loading document..."}
                </div>
                <div className="font-mono text-[11px] text-ink-muted truncate">{selectedDocId}</div>
              </div>
              <button
                type="button"
                aria-label="Close document preview"
                onClick={() => {
                  setSelectedDocId(null);
                  setSearchParams((prev) => {
                    prev.delete("doc");
                    return prev;
                  });
                }}
                className="rounded-sm p-1 text-ink-muted hover:bg-surface hover:text-ink"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            {detailQ.isLoading ? (
              <div className="p-4 space-y-2.5">
                {[1, 2, 3, 4].map((i) => (
                  <div key={i} className="h-5 animate-pulse rounded bg-surface-subtle" />
                ))}
              </div>
            ) : detailQ.isError || !detailQ.data ? (
              <div className="p-4">
                <ErrorBanner
                  message={detailQ.error instanceof Error ? detailQ.error.message : "Could not load document."}
                  onRetry={() => detailQ.refetch()}
                />
              </div>
            ) : (
              <Tabs.Root defaultValue="preview" className="flex-1 flex flex-col min-h-0">
                <Tabs.List className="flex border-b border-line px-2 bg-surface shrink-0">
                  {[
                    { v: "preview", label: "Preview" },
                    { v: "text", label: "Extracted Text" },
                    { v: "chunks", label: `Chunks (${detailQ.data.chunk_count})` },
                    { v: "meta", label: "Metadata" },
                  ].map((t) => (
                    <Tabs.Trigger
                      key={t.v}
                      value={t.v}
                      className="px-3 py-2 text-[12.5px] font-medium text-ink-secondary border-b-2 border-transparent data-[state=active]:border-accent data-[state=active]:text-accent transition-colors"
                    >
                      {t.label}
                    </Tabs.Trigger>
                  ))}
                </Tabs.List>

                <div className="flex-1 overflow-y-auto p-4 ct-scroll">
                  <Tabs.Content value="preview" className="space-y-3 focus:outline-none">
                    {detailQ.data.raw_metadata?.original_file_available ? (
                      (() => {
                        const fmt = detailQ.data.file_format.toLowerCase();
                        const fileUrl = api.documentFileUrl(detailQ.data.id, {
                          collection_id: detailQ.data.collection_id,
                          patient_scope: detailQ.data.patient_scope,
                        });
                        if (fmt === "pdf") {
                          return (
                            <div className="space-y-3">
                              <div className="flex items-center justify-between text-[12px]">
                                <span className="text-ink-secondary">Original PDF preview (read-only, scoped)</span>
                                <a
                                  href={fileUrl}
                                  target="_blank"
                                  rel="noreferrer"
                                  className="text-accent hover:text-accent-hover font-medium"
                                >
                                  Open PDF in new tab
                                </a>
                              </div>
                              <object
                                data={fileUrl}
                                type="application/pdf"
                                aria-label={`PDF preview of ${detailQ.data.filename}`}
                                className="w-full h-[220px] rounded-sm border border-line bg-canvas"
                              >
                                <div className="p-4 text-[12px] text-ink-secondary">
                                  Inline PDF preview is unavailable in this browser engine.{" "}
                                  <a href={fileUrl} target="_blank" rel="noreferrer" className="text-accent underline">
                                    Open original PDF
                                  </a>
                                </div>
                              </object>
                              <div className="space-y-2">
                                <div className="text-[11px] font-semibold uppercase tracking-wider text-ink-muted">
                                  Extracted page text summary
                                </div>
                                {detailQ.data.pages_preview.map((p) => (
                                  <div key={p.page_number} className="rounded-sm border border-line bg-canvas p-2.5 text-[12px]">
                                    <div className="flex items-center justify-between mb-1 font-mono text-[11px] text-ink-muted">
                                      <span>Page {p.page_number}</span>
                                      <span>{p.extraction_method} · {p.char_count} chars</span>
                                    </div>
                                    <p className="text-ink whitespace-pre-wrap break-words line-clamp-5">{p.preview}</p>
                                  </div>
                                ))}
                              </div>
                            </div>
                          );
                        }
                        if (fmt === "png" || fmt === "jpg" || fmt === "jpeg") {
                          return (
                            <div className="space-y-2">
                              <div className="flex items-center justify-between text-[12px]">
                                <span className="text-ink-secondary">Original image ({imgZoom}%)</span>
                                <div className="flex items-center gap-1">
                                  <Button size="sm" variant="secondary" className="h-7 px-2 text-[11.5px]" onClick={() => setImgZoom((z) => Math.max(50, z - 25))}>-</Button>
                                  <Button size="sm" variant="secondary" className="h-7 px-2 text-[11.5px]" onClick={() => setImgZoom(100)}>100%</Button>
                                  <Button size="sm" variant="secondary" className="h-7 px-2 text-[11.5px]" onClick={() => setImgZoom((z) => Math.min(200, z + 25))}>+</Button>
                                </div>
                              </div>
                              <div className="overflow-auto rounded-sm border border-line bg-canvas p-2 max-h-[460px] ct-scroll">
                                <img
                                  src={fileUrl}
                                  alt={`Preview of ${detailQ.data.filename}`}
                                  style={{ width: `${imgZoom}%`, maxWidth: "none" }}
                                  className="block rounded-[2px]"
                                />
                              </div>
                            </div>
                          );
                        }
                        return (
                          <div className="space-y-2">
                            <div className="flex items-center justify-between text-[12px]">
                              <span className="text-ink-secondary">Original text file available</span>
                              <a href={fileUrl} target="_blank" rel="noreferrer" className="text-accent hover:text-accent-hover font-medium">
                                Open raw file
                              </a>
                            </div>
                            {detailQ.data.pages_preview.map((p) => (
                              <div key={p.page_number} className="rounded-sm border border-line bg-surface p-3">
                                <div className="flex items-center justify-between mb-2">
                                  <span className="font-mono text-[11.5px] font-semibold text-ink">Page {p.page_number}</span>
                                  <StatusBadge tone={p.extraction_method === "ocr" ? "info" : "neutral"}>{p.extraction_method}</StatusBadge>
                                </div>
                                <p className="text-[12.5px] text-ink whitespace-pre-wrap break-words leading-relaxed">{p.preview}</p>
                              </div>
                            ))}
                          </div>
                        );
                      })()
                    ) : (
                      <>
                        <div className="rounded-sm border border-line bg-canvas px-3 py-2 text-[12px] text-ink-secondary">
                          Original binary file is not retained for this record (e.g., JSONL corpus abstract). Showing extracted text preview below.
                        </div>
                        {detailQ.data.pages_preview.map((p) => (
                          <div key={p.page_number} className="rounded-sm border border-line bg-surface p-3">
                            <div className="flex items-center justify-between mb-2">
                              <span className="font-mono text-[11.5px] font-semibold text-ink">Page {p.page_number}</span>
                              <div className="flex items-center gap-1.5">
                                <StatusBadge tone={p.extraction_method === "ocr" ? "info" : "neutral"}>
                                  {p.extraction_method}
                                </StatusBadge>
                                <span className="font-mono text-[11px] text-ink-muted">{p.char_count} chars</span>
                              </div>
                            </div>
                            <p className="text-[12.5px] text-ink whitespace-pre-wrap break-words leading-relaxed">
                              {p.preview || "(No extracted characters on this page)"}
                            </p>
                          </div>
                        ))}
                      </>
                    )}
                  </Tabs.Content>

                  <Tabs.Content value="text" className="space-y-3 focus:outline-none">
                    {detailQ.data.pages_preview.map((p) => (
                      <div key={p.page_number}>
                        <div className="flex items-center justify-between mb-1">
                          <span className="font-mono text-[11.5px] text-ink-secondary">Page {p.page_number}</span>
                          <CopyButton text={p.preview} label="Copy" />
                        </div>
                        <pre className="rounded-sm border border-line bg-canvas p-2.5 font-mono text-[11.5px] text-ink whitespace-pre-wrap break-words">
                          {p.preview}
                        </pre>
                      </div>
                    ))}
                  </Tabs.Content>

                  <Tabs.Content value="chunks" className="space-y-2.5 focus:outline-none">
                    {chunksQ.isLoading ? (
                      <div className="h-24 animate-pulse rounded bg-surface-subtle" />
                    ) : (chunksQ.data || []).length === 0 ? (
                      <p className="text-[13px] text-ink-secondary">No chunks persisted for this document.</p>
                    ) : (
                      (chunksQ.data || []).map((c) => (
                        <div key={c.chunk_id} className="rounded-sm border border-line bg-surface p-3">
                          <div className="flex items-center justify-between gap-2 mb-1.5">
                            <span className="font-mono text-[11px] text-ink-muted truncate">{c.chunk_id}</span>
                            <span className="font-mono text-[11px] text-ink-secondary shrink-0">
                              p.{c.page_number} · ~{c.token_estimate} tok
                            </span>
                          </div>
                          <p className="text-[12.5px] text-ink whitespace-pre-wrap break-words leading-relaxed">
                            {splitHighlightParts(c.chunk_text, highlightQuery).map((part, i) =>
                              part.hit ? (
                                <mark key={i} className="bg-amber-100 text-ink px-0.5 rounded-[2px]">
                                  {part.text}
                                </mark>
                              ) : (
                                <span key={i}>{part.text}</span>
                              )
                            )}
                          </p>
                        </div>
                      ))
                    )}
                  </Tabs.Content>

                  <Tabs.Content value="meta" className="space-y-3 focus:outline-none text-[12.5px]">
                    <dl className="divide-y divide-line border border-line rounded-sm">
                      {[
                        ["Source type", detailQ.data.source_type],
                        ["Collection", detailQ.data.collection_id],
                        ["Patient scope", detailQ.data.patient_scope || "None"],
                        ["Document type", detailQ.data.document_type],
                        ["Format", detailQ.data.file_format.toUpperCase()],
                        ["Size", formatBytes(detailQ.data.file_size_bytes)],
                        ["SHA-256", detailQ.data.content_hash],
                      ].map(([k, v]) => (
                        <div key={k} className="grid grid-cols-3 gap-2 px-3 py-2">
                          <dt className="text-ink-secondary">{k}</dt>
                          <dd className="col-span-2 font-mono text-[11.5px] text-ink break-all">{v}</dd>
                        </div>
                      ))}
                    </dl>
                    {detailQ.data.logs.length > 0 && (
                      <div>
                        <h3 className="text-[12px] font-semibold uppercase tracking-wider text-ink-secondary mb-1.5">
                          Ingestion logs
                        </h3>
                        <ul className="space-y-1.5">
                          {detailQ.data.logs.map((l, idx) => (
                            <li key={idx} className="rounded-sm border border-line bg-canvas px-2.5 py-1.5 text-[11.5px]">
                              <span className="font-mono font-medium text-ink">[{l.stage}]</span>{" "}
                              <span className="text-ink-secondary">{l.message}</span>
                            </li>
                          ))}
                        </ul>
                      </div>
                    )}
                  </Tabs.Content>
                </div>
              </Tabs.Root>
            )}
          </aside>
        )}
      </div>

      {/* Upload Dialog */}
      <UploadModal
        open={uploadOpen}
        defaultCollection={activeCollection === "nfcorpus" ? "uploaded" : activeCollection}
        onOpenChange={(v) => {
          setUploadOpen(v);
          if (!v) {
            setSearchParams((prev) => {
              prev.delete("upload");
              return prev;
            });
          }
        }}
        onUploaded={() => {
          queryClient.invalidateQueries({ queryKey: ["documents"] });
          queryClient.invalidateQueries({ queryKey: ["dashboard-summary"] });
        }}
      />

      {/* Delete Confirmation */}
      <ConfirmDialog
        open={Boolean(deleteTarget)}
        onOpenChange={(o) => !o && setDeleteTarget(null)}
        title="Delete document?"
        description={
          deleteTarget
            ? `Permanently delete "${deleteTarget.filename}" and synchronize BM25 + FAISS indexes?`
            : ""
        }
        confirmLabel="Delete document"
        destructive
        loading={deleteMut.isPending}
        onConfirm={() => deleteTarget && deleteMut.mutate(deleteTarget.id)}
      />
    </div>
  );
}

function UploadModal({
  open,
  defaultCollection,
  onOpenChange,
  onUploaded,
}: {
  open: boolean;
  defaultCollection: string;
  onOpenChange: (open: boolean) => void;
  onUploaded: () => void;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [collectionId, setCollectionId] = useState(defaultCollection || "uploaded");
  const [patientScope, setPatientScope] = useState("");
  const [docType, setDocType] = useState("general");
  const [chunkStrategy, setChunkStrategy] = useState("recursive");
  const [dragActive, setDragActive] = useState(false);
  const [items, setItems] = useState<UploadItemState[]>([]);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (open) {
      setCollectionId(defaultCollection || "uploaded");
    }
  }, [open, defaultCollection]);

  const enqueueFiles = (files: FileList | null) => {
    if (!files) return;
    const next: UploadItemState[] = Array.from(files).map((file) => ({
      id: `${file.name}-${file.size}-${Math.random().toString(36).slice(2, 7)}`,
      file,
      status: "pending",
      progress: 0,
      message: "Ready to upload",
    }));
    setItems((prev) => [...prev, ...next]);
  };

  const runUploadItem = async (item: UploadItemState) => {
    setItems((prev) => prev.map((it) => (it.id === item.id ? { ...it, status: "uploading", progress: 5, message: "Uploading..." } : it)));
    const fd = new FormData();
    fd.append("file", item.file);
    fd.append("collection_id", collectionId.trim() || "uploaded");
    if (patientScope.trim()) fd.append("patient_scope", patientScope.trim());
    fd.append("document_type", docType);
    fd.append("chunking_strategy", chunkStrategy);
    try {
      const res = await api.uploadDocument(fd, (pct) => {
        setItems((prev) => prev.map((it) => (it.id === item.id ? { ...it, progress: pct } : it)));
      });
      setItems((prev) =>
        prev.map((it) =>
          it.id === item.id
            ? {
                ...it,
                status: res.duplicate_detected ? "duplicate" : "done",
                progress: 100,
                message: res.message,
              }
            : it
        )
      );
    } catch (err) {
      setItems((prev) =>
        prev.map((it) =>
          it.id === item.id
            ? {
                ...it,
                status: "error",
                message: err instanceof Error ? err.message : "Upload failed",
              }
            : it
        )
      );
    }
  };

  const uploadAllPending = async () => {
    setBusy(true);
    const pending = items.filter((i) => i.status === "pending" || i.status === "error");
    for (const it of pending) {
      await runUploadItem(it);
    }
    setBusy(false);
    onUploaded();
  };

  return (
    <Dialog.Root open={open} onOpenChange={onOpenChange}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-slate-950/40 backdrop-blur-[1px]" />
        <Dialog.Content className="fixed left-1/2 top-1/2 z-50 w-[min(600px,calc(100vw-24px))] max-h-[90vh] overflow-y-auto -translate-x-1/2 -translate-y-1/2 rounded-md border border-line bg-surface p-5 shadow-popover ct-scroll">
          <div className="flex items-start justify-between gap-2 mb-3">
            <div>
              <Dialog.Title className="text-[17px] font-semibold text-ink">Upload documents</Dialog.Title>
              <Dialog.Description className="text-[12.5px] text-ink-secondary">
                Supported: PDF, scanned PDF (OCR), TXT, CSV, PNG, JPG (max 25 MB each).
              </Dialog.Description>
            </div>
            <Dialog.Close asChild>
              <button type="button" aria-label="Close upload modal" className="rounded-sm p-1 text-ink-muted hover:bg-surface-subtle hover:text-ink">
                <X className="h-4 w-4" />
              </button>
            </Dialog.Close>
          </div>

          <div className="mb-4 rounded-sm border border-amber-200 bg-warn-subtle px-3 py-2 text-[12px] text-warn">
            Privacy notice: Do NOT upload real patient health information (PHI) to this local research prototype. Use fictional or synthetic documents only.
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 mb-4">
            <label className="text-[12px] font-medium text-ink-secondary">
              Collection ID
              <input
                value={collectionId}
                onChange={(e) => setCollectionId(e.target.value)}
                className="mt-1 h-9 w-full rounded-sm border border-line bg-surface px-2.5 font-mono text-[12.5px] text-ink"
              />
            </label>
            <label className="text-[12px] font-medium text-ink-secondary">
              Patient scope (optional synthetic ID)
              <input
                value={patientScope}
                onChange={(e) => setPatientScope(e.target.value)}
                placeholder="e.g. SYN-P003"
                className="mt-1 h-9 w-full rounded-sm border border-line bg-surface px-2.5 font-mono text-[12.5px] text-ink"
              />
            </label>
            <label className="text-[12px] font-medium text-ink-secondary">
              Document type
              <select
                value={docType}
                onChange={(e) => setDocType(e.target.value)}
                className="mt-1 h-9 w-full rounded-sm border border-line bg-surface px-2.5 text-[13px] text-ink"
              >
                <option value="general">General</option>
                <option value="discharge_summary">Discharge summary</option>
                <option value="lab_report">Laboratory report</option>
                <option value="prescription_summary">Prescription summary</option>
                <option value="referral_letter">Referral letter</option>
                <option value="insurance_policy">Insurance / policy</option>
              </select>
            </label>
            <label className="text-[12px] font-medium text-ink-secondary">
              Chunking strategy
              <select
                value={chunkStrategy}
                onChange={(e) => setChunkStrategy(e.target.value)}
                className="mt-1 h-9 w-full rounded-sm border border-line bg-surface px-2.5 text-[13px] text-ink"
              >
                <option value="recursive">Recursive</option>
                <option value="fixed">Fixed-size</option>
                <option value="sentence">Sentence-based</option>
              </select>
            </label>
          </div>

          {/* Drop zone */}
          <div
            onDragOver={(e) => { e.preventDefault(); setDragActive(true); }}
            onDragLeave={() => setDragActive(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragActive(false);
              enqueueFiles(e.dataTransfer.files);
            }}
            onClick={() => inputRef.current?.click()}
            className={`cursor-pointer rounded-md border border-dashed px-4 py-7 text-center transition-colors ${
              dragActive ? "border-accent bg-accent-subtle" : "border-line-strong bg-canvas hover:border-accent"
            }`}
          >
            <Upload className="mx-auto h-6 w-6 text-ink-muted mb-2" />
            <p className="text-[13.5px] font-medium text-ink">Drop files here or click to browse</p>
            <p className="text-[12px] text-ink-muted mt-0.5">Duplicate SHA-256 content hashes are detected automatically.</p>
            <input
              ref={inputRef}
              type="file"
              multiple
              accept={ACCEPTED_EXTS}
              className="hidden"
              onChange={(e) => enqueueFiles(e.target.files)}
            />
          </div>

          {items.length > 0 && (
            <ul className="mt-4 divide-y divide-line border border-line rounded-sm max-h-[190px] overflow-y-auto ct-scroll">
              {items.map((it) => (
                <li key={it.id} className="px-3 py-2 text-[12.5px]">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-medium text-ink truncate">{it.file.name}</span>
                    <div className="flex items-center gap-2 shrink-0">
                      {it.status === "done" && <CheckCircle2 className="h-4 w-4 text-ok" />}
                      {it.status === "duplicate" && <StatusBadge tone="warning">Duplicate</StatusBadge>}
                      {it.status === "error" && (
                        <>
                          <AlertCircle className="h-4 w-4 text-err" />
                          <button type="button" onClick={() => runUploadItem(it)} className="text-accent underline text-[12px]">
                            Retry
                          </button>
                        </>
                      )}
                      <span className="font-mono text-[11px] text-ink-muted">{formatBytes(it.file.size)}</span>
                    </div>
                  </div>
                  {it.status === "uploading" && (
                    <div className="mt-1.5 h-1 w-full overflow-hidden rounded bg-surface-subtle">
                      <div className="h-full bg-accent transition-all" style={{ width: `${it.progress}%` }} />
                    </div>
                  )}
                  <div className={`mt-0.5 text-[11.5px] ${it.status === "error" ? "text-err" : "text-ink-muted"}`}>
                    {it.message}
                  </div>
                </li>
              ))}
            </ul>
          )}

          <div className="mt-5 flex justify-end gap-2">
            <Button variant="secondary" size="sm" onClick={() => onOpenChange(false)}>
              Close
            </Button>
            <Button
              variant="primary"
              size="sm"
              disabled={busy || !items.some((i) => i.status === "pending" || i.status === "error")}
              onClick={uploadAllPending}
            >
              {busy ? "Uploading..." : "Upload & index"}
            </Button>
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
