import type { ReactNode } from "react";
import type { StatusTone } from "../types/research";
import { StatusBadge } from "./StatusBadge";

interface SectionCardProps {
  title: string;
  subtitle?: string;
  badgeTone?: StatusTone;
  badgeLabel?: string;
  action?: ReactNode;
  children: ReactNode;
}

export function SectionCard({
  title,
  subtitle,
  badgeTone,
  badgeLabel,
  action,
  children,
}: SectionCardProps) {
  return (
    <section className="card">
      <div className="card-header">
        <div>
          <h2 className="card-title">{title}</h2>
          {subtitle ? <p className="card-subtitle">{subtitle}</p> : null}
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
          {badgeTone && badgeLabel ? (
            <StatusBadge tone={badgeTone} label={badgeLabel} />
          ) : null}
          {action}
        </div>
      </div>
      {children}
    </section>
  );
}
