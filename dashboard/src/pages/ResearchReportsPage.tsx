import { useCallback, useEffect, useState } from "react";
import { researchApi } from "../api/client";
import { ApiStatePanel } from "../components/ApiStatePanel";
import { SectionCard } from "../components/SectionCard";
import { StatusBadge } from "../components/StatusBadge";
import type {
  ApiReportCategory,
  ApiReportContentResponse,
  ApiReportDetailResponse,
  ApiReportFormat,
  ApiReportsListResponse,
} from "../types/api";

const CATEGORY_TABS: Array<{ id: ApiReportCategory; label: string }> = [
  { id: "all", label: "All Artifacts" },
  { id: "audit", label: "Dataset Audit Reports" },
  { id: "cleaning", label: "Cleaning Manifests" },
  { id: "split", label: "Split & Demo Docs" },
  { id: "experiment", label: "Model & XAI Reports" },
];

export function ResearchReportsPage() {
  const [filter, setFilter] = useState<ApiReportCategory>("all");
  const [listData, setListData] = useState<ApiReportsListResponse | null>(null);
  const [listLoading, setListLoading] = useState(true);
  const [listError, setListError] = useState<string | null>(null);

  const [selectedId, setSelectedId] = useState<string>("audit-report");
  const [previewFormat, setPreviewFormat] = useState<ApiReportFormat>("md");
  const [detailData, setDetailData] = useState<ApiReportDetailResponse | null>(null);
  const [contentData, setContentData] = useState<ApiReportContentResponse | null>(null);
  const [previewLoading, setPreviewLoading] = useState(true);
  const [previewError, setPreviewError] = useState<string | null>(null);

  const [retryNonce, setRetryNonce] = useState(0);
  const retry = useCallback(() => setRetryNonce((n) => n + 1), []);

  useEffect(() => {
    const controller = new AbortController();
    setListLoading(true);
    setListError(null);
    researchApi
      .getReports(filter, controller.signal)
      .then((res) => setListData(res))
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setListError(err instanceof Error ? err.message : "Failed to load reports list.");
      })
      .finally(() => {
        if (!controller.signal.aborted) setListLoading(false);
      });
    return () => controller.abort();
  }, [filter, retryNonce]);

  useEffect(() => {
    const controller = new AbortController();
    setPreviewLoading(true);
    setPreviewError(null);
    Promise.all([
      researchApi.getReportDetail(selectedId, controller.signal),
      researchApi.getReportContent(selectedId, previewFormat, controller.signal),
    ])
      .then(([det, cont]) => {
        setDetailData(det);
        setContentData(cont);
      })
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        setPreviewError(err instanceof Error ? err.message : "Failed to load report preview.");
      })
      .finally(() => {
        if (!controller.signal.aborted) setPreviewLoading(false);
      });
    return () => controller.abort();
  }, [selectedId, previewFormat, retryNonce]);

  if (listLoading || listError || !listData) {
    return (
      <ApiStatePanel
        loading={listLoading}
        error={listError}
        onRetry={retry}
        title="Research Reports"
      />
    );
  }

  return (
    <>
      <SectionCard
        title="Allowlisted Research Artifacts & Live Report Previews"
        subtitle="Strict server-side allowlist under reports/tables/ and docs/ (no arbitrary file reads)"
        badgeTone="completed"
        badgeLabel={`${listData.total_count} Report(s)`}
        action={
          <div className="filter-tabs" role="tablist" aria-label="Report Categories">
            {CATEGORY_TABS.map((tab) => (
              <button
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={filter === tab.id}
                className={`filter-tab ${filter === tab.id ? "active" : ""}`}
                onClick={() => setFilter(tab.id)}
              >
                {tab.label}
              </button>
            ))}
          </div>
        }
      >
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Artifact</th>
                <th>Repository Path</th>
                <th>Formats</th>
                <th>Milestone</th>
                <th>Status</th>
                <th>Preview</th>
              </tr>
            </thead>
            <tbody>
              {listData.artifacts.map((artifact) => (
                <tr key={artifact.id}>
                  <td>
                    <div style={{ fontWeight: 600 }}>{artifact.title}</div>
                    <div style={{ fontSize: "11.5px", color: "var(--text-secondary)" }}>
                      {artifact.description}
                    </div>
                  </td>
                  <td className="mono" style={{ fontSize: "11.5px" }}>
                    {artifact.repository_path}
                  </td>
                  <td className="mono">
                    {artifact.available_formats.map((f) => f.toUpperCase()).join(" / ")}
                  </td>
                  <td>
                    <span className="stage-code">{artifact.milestone}</span>
                  </td>
                  <td>
                    <StatusBadge tone={artifact.status} label={artifact.status_label} />
                  </td>
                  <td>
                    <button
                      type="button"
                      className={`filter-tab ${selectedId === artifact.id ? "active" : ""}`}
                      onClick={() => {
                        setSelectedId(artifact.id);
                        if (!artifact.available_formats.includes(previewFormat)) {
                          setPreviewFormat(artifact.available_formats[0]);
                        }
                      }}
                    >
                      Inspect
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </SectionCard>

      <div className="grid-asymmetric">
        <SectionCard
          title={detailData ? `Safe Report Content — ${detailData.title}` : "Report Preview"}
          subtitle={contentData ? `${contentData.repository_path} (${contentData.size_bytes.toLocaleString()} bytes)` : ""}
          badgeTone={contentData?.truncated ? "pending" : "completed"}
          badgeLabel={contentData?.truncated ? "Bounded Preview" : "Full File"}
          action={
            detailData ? (
              <div className="filter-tabs" role="group" aria-label="Report Format">
                {detailData.available_formats.map((fmt) => (
                  <button
                    key={fmt}
                    type="button"
                    className={`filter-tab ${previewFormat === fmt ? "active" : ""}`}
                    onClick={() => setPreviewFormat(fmt)}
                  >
                    {fmt.toUpperCase()}
                  </button>
                ))}
              </div>
            ) : undefined
          }
        >
          {previewLoading || previewError || !contentData ? (
            <ApiStatePanel
              loading={previewLoading}
              error={previewError}
              onRetry={retry}
              title="Report Preview"
            />
          ) : (
            <pre className="report-preview">{contentData.content}</pre>
          )}
        </SectionCard>

        <SectionCard
          title="Artifact Integrity & Checksums"
          subtitle="SHA-256 checksums verified by FastAPI repository layer."
          badgeTone={detailData?.exists_on_disk ? "completed" : "disconnected"}
          badgeLabel={detailData?.exists_on_disk ? "Verified on Disk" : "Missing"}
        >
          {detailData ? (
            <div className="stage-list">
              <div className="kv-item">
                <div className="kv-key">Artifact ID &amp; Category</div>
                <div className="kv-val mono">
                  {detailData.id} ({detailData.category})
                </div>
              </div>
              {Object.entries(detailData.sha256_checksums).map(([fmt, sha]) => (
                <div key={fmt} className="kv-item">
                  <div className="kv-key">
                    {fmt.toUpperCase()} SHA-256 ({detailData.file_sizes_bytes[fmt]?.toLocaleString()} bytes)
                  </div>
                  <div className="kv-val mono" style={{ fontSize: "11px", wordBreak: "break-all" }}>
                    {sha}
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <ApiStatePanel loading={previewLoading} error={previewError} title="Checksums" />
          )}
        </SectionCard>
      </div>
    </>
  );
}
