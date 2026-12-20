import { jsPDF } from "jspdf";
import type { ReportListItem, TransactionDetailResponse } from "../types/api";
import { formatAmount, formatDateTime } from "./format";

export function downloadInvestigationPdf(
  report: ReportListItem,
  detail?: TransactionDetailResponse | null
): void {
  const doc = new jsPDF({ unit: "pt", format: "a4" });
  const pageWidth = doc.internal.pageSize.getWidth();
  const margin = 44;
  const maxWidth = pageWidth - margin * 2;
  let y = 50;

  const ensureSpace = (needed = 40) => {
    if (y + needed > doc.internal.pageSize.getHeight() - 50) {
      doc.addPage();
      y = 50;
    }
  };

  const addSectionTitle = (title: string) => {
    ensureSpace(36);
    y += 10;
    doc.setFont("helvetica", "bold");
    doc.setFontSize(11);
    doc.setTextColor(15, 23, 42);
    doc.text(title, margin, y);
    y += 6;
    doc.setDrawColor(203, 213, 225);
    doc.line(margin, y, pageWidth - margin, y);
    y += 14;
  };

  const addParagraph = (text: string, fontSize = 10, color: [number, number, number] = [30, 41, 59]) => {
    doc.setFont("helvetica", "normal");
    doc.setFontSize(fontSize);
    doc.setTextColor(...color);
    const wrapped = doc.splitTextToSize(text, maxWidth) as string[];
    for (const line of wrapped) {
      ensureSpace(16);
      doc.text(line, margin, y);
      y += 14;
    }
  };

  // Header
  doc.setFillColor(11, 16, 27);
  doc.rect(0, 0, pageWidth, 84, "F");
  doc.setFont("helvetica", "bold");
  doc.setFontSize(16);
  doc.setTextColor(248, 250, 252);
  doc.text("FraudShield AI — Investigation Report", margin, 36);
  doc.setFont("helvetica", "normal");
  doc.setFontSize(9.5);
  doc.setTextColor(148, 163, 184);
  doc.text(
    `Transaction #${report.transaction_id}  |  Upload: ${report.upload_id}  |  Generated: ${formatDateTime(report.updated_at)}`,
    margin,
    58
  );

  y = 112;

  addSectionTitle("1. Transaction & Model Assessment");
  addParagraph(
    `Type: ${report.type}   |   Amount: ${formatAmount(report.amount)}   |   Simulation Step: ${report.step}`
  );
  addParagraph(`Origin Account: ${report.nameOrig}   ->   Destination Account: ${report.nameDest}`);
  if (detail) {
    addParagraph(
      `Sender Balance: ${formatAmount(detail.oldbalanceOrg)} -> ${formatAmount(detail.newbalanceOrig)}   |   ` +
        `Receiver Balance: ${formatAmount(detail.oldbalanceDest)} -> ${formatAmount(detail.newbalanceDest)}`
    );
    addParagraph(
      `XGBoost Prob: ${detail.xgb_prob.toFixed(4)}   |   Random Forest Prob: ${detail.rf_prob.toFixed(4)}   |   ` +
        `Isolation Forest Anomaly Score: ${detail.anomaly_score.toFixed(4)}`
    );
  }
  addParagraph(
    `Ensemble Fraud Risk Score: ${report.fraud_risk_score.toFixed(4)} (ranking score, not calibrated probability)   |   ` +
      `Risk Category: ${report.risk_category}   |   Prediction: ${report.predicted_fraud ? "Flagged as Suspicious" : "Not Flagged"}`
  );

  addSectionTitle("2. XGBoost TreeSHAP Top Contributing Factors");
  addParagraph(report.scope_note, 9, [71, 85, 105]);
  y += 4;
  for (const factor of report.top_factors) {
    const sign = factor.shap >= 0 ? "+" : "";
    addParagraph(
      `• ${factor.feature} (${factor.meaning}): value=${factor.value}, SHAP=${sign}${factor.shap.toFixed(4)} (${factor.pushes})`
    );
  }

  addSectionTitle("3. AI Investigation Summary");
  addParagraph(
    `Backend Used: ${report.backend_used ?? "template"}${
      report.fallback_used ? ` (Offline template fallback: ${report.fallback_reason ?? "unavailable"})` : ""
    }`,
    9,
    [71, 85, 105]
  );
  y += 4;
  addParagraph(report.summary);

  if (report.grounding_warnings.length > 0) {
    addSectionTitle("4. Grounding Check Warnings");
    addParagraph(
      `Numbers not traced to single-case JSON: ${report.grounding_warnings.join(", ")}`,
      9.5,
      [180, 83, 9]
    );
  }

  ensureSpace(32);
  y += 12;
  doc.setFontSize(8.5);
  doc.setTextColor(100, 116, 139);
  doc.text(
    "Scope Notice: FraudShield AI performs post-transaction detection and investigation. Risk scores are not proof of fraud.",
    margin,
    y
  );

  doc.save(`fraudshield-report-tx-${report.transaction_id}.pdf`);
}
