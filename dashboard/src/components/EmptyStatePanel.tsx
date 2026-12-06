interface EmptyStatePanelProps {
  title: string;
  description: string;
  contractHint?: string;
  variant?: "chart" | "matrix" | "panel";
}

export function EmptyStatePanel({
  title,
  description,
  contractHint,
  variant = "chart",
}: EmptyStatePanelProps) {
  return (
    <div className="empty-panel">
      <svg
        width="160"
        height="58"
        viewBox="0 0 160 58"
        fill="none"
        aria-hidden="true"
        style={{ opacity: 0.72 }}
      >
        <line x1="8" y1="50" x2="152" y2="50" stroke="#334155" strokeWidth="1" />
        <line x1="8" y1="8" x2="8" y2="50" stroke="#334155" strokeWidth="1" />
        <line x1="8" y1="29" x2="152" y2="29" stroke="#1E293B" strokeDasharray="3 3" strokeWidth="1" />
        {variant === "matrix" ? (
          <>
            <rect x="34" y="14" width="16" height="16" rx="2" stroke="#38BDF8" strokeOpacity="0.35" strokeDasharray="2 2" />
            <rect x="54" y="14" width="16" height="16" rx="2" stroke="#475569" strokeOpacity="0.45" />
            <rect x="74" y="14" width="16" height="16" rx="2" stroke="#475569" strokeOpacity="0.45" />
            <rect x="34" y="32" width="16" height="14" rx="2" stroke="#475569" strokeOpacity="0.45" />
            <rect x="54" y="32" width="16" height="14" rx="2" stroke="#38BDF8" strokeOpacity="0.35" strokeDasharray="2 2" />
            <rect x="74" y="32" width="16" height="14" rx="2" stroke="#475569" strokeOpacity="0.45" />
          </>
        ) : (
          <>
            <rect x="22" y="24" width="14" height="26" rx="2" stroke="#38BDF8" strokeOpacity="0.35" strokeDasharray="2 2" />
            <rect x="48" y="16" width="14" height="34" rx="2" stroke="#818CF8" strokeOpacity="0.35" strokeDasharray="2 2" />
            <rect x="74" y="30" width="14" height="20" rx="2" stroke="#38BDF8" strokeOpacity="0.35" strokeDasharray="2 2" />
            <rect x="100" y="20" width="14" height="30" rx="2" stroke="#818CF8" strokeOpacity="0.35" strokeDasharray="2 2" />
            <rect x="126" y="34" width="14" height="16" rx="2" stroke="#475569" strokeOpacity="0.45" strokeDasharray="2 2" />
          </>
        )}
      </svg>
      <p className="empty-panel-title">{title}</p>
      <p className="empty-panel-desc">{description}</p>
      {contractHint ? <span className="contract-chip">{contractHint}</span> : null}
    </div>
  );
}
