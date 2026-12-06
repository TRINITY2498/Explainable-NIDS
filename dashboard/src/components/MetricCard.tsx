interface MetricCardProps {
  label: string;
  value: string | null;
  emptyText?: string;
  caption: string;
}

export function MetricCard({
  label,
  value,
  emptyText = "—",
  caption,
}: MetricCardProps) {
  const isEmpty = value === null;
  return (
    <div className="metric-card">
      <div className="metric-label">{label}</div>
      <div className={`metric-value tabular-nums ${isEmpty ? "empty" : ""}`}>
        {isEmpty ? emptyText : value}
      </div>
      <div className="metric-caption">{caption}</div>
    </div>
  );
}
