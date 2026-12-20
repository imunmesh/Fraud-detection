import type { RiskCategory } from "../types/api";

export function formatAmount(val: number): string {
  return new Intl.NumberFormat("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  }).format(val);
}

export function formatInteger(val: number): string {
  return new Intl.NumberFormat("en-US").format(val);
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function formatDateTime(iso: string | null | undefined): string {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString(undefined, {
    year: "numeric",
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function riskBadgeClasses(category: RiskCategory): string {
  switch (category) {
    case "High":
      return "bg-rose-500/15 text-rose-300 border-rose-500/35";
    case "Medium":
      return "bg-amber-500/15 text-amber-300 border-amber-500/35";
    case "Low":
    default:
      return "bg-emerald-500/15 text-emerald-300 border-emerald-500/35";
  }
}

export interface ParsedInvestigationSections {
  summary: string;
  keyIndicators: string[];
  mitigatingSignals: string[];
  nextSteps: string[];
}

export function parseInvestigationMarkdown(markdown: string): ParsedInvestigationSections {
  const sections: ParsedInvestigationSections = {
    summary: "",
    keyIndicators: [],
    mitigatingSignals: [],
    nextSteps: [],
  };

  let active: keyof ParsedInvestigationSections | null = null;
  const lines = markdown.split(/\r?\n/);

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) continue;
    const lower = line.toLowerCase();

    if (lower.startsWith("**summary") || lower.startsWith("## summary")) {
      active = "summary";
      const rest = line.replace(/^\*\*summary\*\*:?/i, "").trim();
      if (rest) sections.summary = rest;
      continue;
    }
    if (lower.startsWith("**key indicators") || lower.startsWith("## key indicators")) {
      active = "keyIndicators";
      continue;
    }
    if (lower.startsWith("**mitigating signals") || lower.startsWith("## mitigating signals")) {
      active = "mitigatingSignals";
      continue;
    }
    if (lower.startsWith("**suggested next steps") || lower.startsWith("## suggested next steps")) {
      active = "nextSteps";
      continue;
    }

    const cleanBullet = line.replace(/^[-*]\s+/, "");
    if (active === "summary") {
      sections.summary = sections.summary ? `${sections.summary} ${cleanBullet}` : cleanBullet;
    } else if (active === "keyIndicators") {
      sections.keyIndicators.push(cleanBullet);
    } else if (active === "mitigatingSignals") {
      sections.mitigatingSignals.push(cleanBullet);
    } else if (active === "nextSteps") {
      sections.nextSteps.push(cleanBullet);
    } else {
      sections.summary = sections.summary ? `${sections.summary} ${line}` : line;
    }
  }

  return sections;
}
