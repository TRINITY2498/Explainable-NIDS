interface ApiStatePanelProps {
  loading?: boolean;
  error?: string | null;
  onRetry?: () => void;
  title?: string;
}

export function ApiStatePanel({
  loading,
  error,
  onRetry,
  title = "Local Research Backend",
}: ApiStatePanelProps) {
  if (loading) {
    return (
      <div className="empty-panel" role="status" aria-live="polite">
        <p className="empty-panel-title">Loading {title}…</p>
        <p className="empty-panel-desc">
          Fetching verified offline artifacts from FastAPI (`127.0.0.1:8000`).
        </p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="empty-panel" role="alert">
        <p className="empty-panel-title" style={{ color: "#f87171" }}>
          Backend Data Unavailable ({title})
        </p>
        <p className="empty-panel-desc">{error}</p>
        {onRetry ? (
          <button
            type="button"
            className="filter-tab active"
            onClick={onRetry}
            style={{ marginTop: "8px" }}
          >
            Retry Request
          </button>
        ) : null}
      </div>
    );
  }

  return null;
}
