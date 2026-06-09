"""
Export utilities: convert ExecutiveReport to Markdown and PDF.
"""

from __future__ import annotations

import io
from datetime import datetime
from typing import Optional

from app.models.schemas import ExecutiveReport, RiskLevel


# ─────────────────────────────────────────────────────────────────────────────
#  Markdown export
# ─────────────────────────────────────────────────────────────────────────────

def export_to_markdown(report: ExecutiveReport) -> str:
    """Render the ExecutiveReport as a well-structured Markdown document."""
    lines: list[str] = []
    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    lines += [
        f"# DocPilot AI – Analysis Report",
        f"",
        f"> Generated on {now}  ",
        f"> Document: **{report.document_name}**  ",
        f"> Type: `{report.document_type.value}`  ",
        f"> Processing time: {report.processing_time_seconds}s",
        f"",
        f"---",
        f"",
        f"## Executive Summary",
        f"",
        report.executive_summary,
        f"",
        f"---",
        f"",
        f"## Risk Score",
        f"",
        f"**{report.risk_score.score}/100** — `{report.risk_score.level.value.upper()}`",
        f"",
        report.risk_score.explanation,
        f"",
        f"### Contributing Factors",
        f"",
    ]
    for factor in report.risk_score.contributing_factors:
        lines.append(f"- {factor}")

    lines += [f"", f"---", f""]

    # Key Data
    if report.key_data:
        lines += [f"## Key Data", f""]
        for k, v in report.key_data.items():
            lines.append(f"- **{k.replace('_', ' ').title()}**: {v}")
        lines += [f"", f"---", f""]

    # Legal
    if report.legal_analysis:
        la = report.legal_analysis
        lines += [
            f"## Legal Analysis",
            f"",
            f"**Overall Risk**: `{la.overall_risk.value.upper()}`",
            f"",
            la.summary,
            f"",
            f"### Key Clauses",
            f"",
        ]
        for clause in la.key_clauses:
            lines.append(f"#### {clause.title}")
            lines.append(f"- Risk: `{clause.risk_level.value}`")
            lines.append(f"- {clause.description}")
            lines.append(f"- *Recommendation*: {clause.recommendation}")
            lines.append(f"")

        if la.obligations:
            lines += [f"### Obligations", f""]
            for o in la.obligations:
                lines.append(f"- {o}")
            lines.append(f"")

        if la.ambiguities:
            lines += [f"### Ambiguities", f""]
            for a in la.ambiguities:
                lines.append(f"- ⚠️ {a}")
            lines.append(f"")

        lines += [f"---", f""]

    # Finance
    if report.finance_analysis:
        fa = report.finance_analysis
        lines += [
            f"## Financial Analysis",
            f"",
            f"**Overall Risk**: `{fa.overall_risk.value.upper()}`",
            f"",
        ]
        if fa.total_amount:
            lines.append(f"- **Total Amount**: {fa.total_amount:,.2f} {fa.currency}")
        if fa.vat_rate:
            lines.append(f"- **VAT Rate**: {fa.vat_rate}%")
        if fa.vat_amount:
            lines.append(f"- **VAT Amount**: {fa.vat_amount:,.2f} {fa.currency}")
        lines += [f"", fa.summary, f""]

        if fa.payment_conditions:
            lines += [f"### Payment Conditions", f""]
            for p in fa.payment_conditions:
                lines.append(f"- {p}")
            lines.append(f"")

        if fa.financial_risks:
            lines += [f"### Financial Risks", f""]
            for r in fa.financial_risks:
                lines.append(f"- 🔴 {r}")
            lines.append(f"")

        lines += [f"---", f""]

    # Sales
    if report.sales_analysis:
        sa = report.sales_analysis
        lines += [
            f"## Commercial Analysis",
            f"",
            f"**Proposal Quality Score**: {sa.proposal_quality_score}/10",
            f"",
            sa.summary,
            f"",
        ]
        if sa.negotiation_opportunities:
            lines += [f"### Negotiation Opportunities", f""]
            for op in sa.negotiation_opportunities:
                lines.append(f"#### {op.area}")
                lines.append(f"- {op.description}")
                lines.append(f"- *Impact*: {op.potential_impact}")
                lines.append(f"")
        lines += [f"---", f""]

    # Tasks / Checklist
    if report.task_analysis:
        ta = report.task_analysis
        lines += [f"## Action Plan", f""]

        if ta.checklist:
            lines += [f"### Checklist", f""]
            for item in ta.checklist:
                lines.append(f"- [ ] {item}")
            lines.append(f"")

        if ta.action_items:
            lines += [f"### Action Items", f""]
            for action in ta.action_items:
                lines.append(f"#### {action.title} `[{action.priority.value.upper()}]`")
                lines.append(f"- {action.description}")
                if action.deadline:
                    lines.append(f"- **Deadline**: {action.deadline}")
                lines.append(f"- **Owner**: {action.owner}")
                lines.append(f"")

        if ta.next_steps:
            lines += [f"### Next Steps", f""]
            for i, step in enumerate(ta.next_steps, 1):
                lines.append(f"{i}. {step}")
            lines.append(f"")

        lines += [f"---", f""]

    # Email
    if report.email_draft:
        email = report.email_draft
        lines += [
            f"## Draft Response Email (Spanish)",
            f"",
            f"**Subject**: {email.subject}",
            f"**To**: {email.recipient}",
            f"",
            f"```",
            email.body,
            f"```",
            f"",
            f"---",
            f"",
        ]

    # Final Recommendation
    lines += [
        f"## Final Recommendation",
        f"",
        report.final_recommendation,
        f"",
        f"---",
        f"",
        f"*Report generated by [DocPilot AI](https://github.com/your-org/docpilot-ai)*",
    ]

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
#  PDF export
# ─────────────────────────────────────────────────────────────────────────────

def export_to_pdf(report: ExecutiveReport) -> bytes:
    """
    Render the ExecutiveReport as a PDF using fpdf2.
    Returns raw PDF bytes.
    """
    try:
        from fpdf import FPDF, XPos, YPos

        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()
        pdf.set_margins(15, 15, 15)

        # Title
        pdf.set_font("Helvetica", "B", 18)
        pdf.set_fill_color(30, 64, 175)
        pdf.set_text_color(255, 255, 255)
        pdf.cell(0, 14, "DocPilot AI – Analysis Report", new_x=XPos.LMARGIN, new_y=YPos.NEXT, fill=True, align="C")
        pdf.ln(4)

        # Metadata
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(80, 80, 80)
        now = datetime.now().strftime("%Y-%m-%d %H:%M")
        pdf.cell(0, 6, f"Document: {report.document_name}  |  Type: {report.document_type.value}  |  Generated: {now}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(4)

        def _section_title(text: str) -> None:
            pdf.set_font("Helvetica", "B", 12)
            pdf.set_text_color(30, 64, 175)
            pdf.cell(0, 8, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.set_draw_color(30, 64, 175)
            pdf.line(pdf.get_x(), pdf.get_y(), pdf.get_x() + 180, pdf.get_y())
            pdf.ln(3)
            pdf.set_text_color(0, 0, 0)
            pdf.set_font("Helvetica", "", 10)

        def _body(text: str) -> None:
            pdf.set_font("Helvetica", "", 10)
            pdf.set_text_color(30, 30, 30)
            pdf.multi_cell(0, 6, text.encode("latin-1", "replace").decode("latin-1"))
            pdf.ln(2)

        def _bullet(text: str) -> None:
            pdf.set_font("Helvetica", "", 10)
            pdf.set_text_color(30, 30, 30)
            clean = f"  - {text}".encode("latin-1", "replace").decode("latin-1")
            pdf.multi_cell(0, 6, clean)

        # Risk Score badge
        score = report.risk_score.score
        color_map = {
            RiskLevel.LOW: (34, 197, 94),
            RiskLevel.MEDIUM: (234, 179, 8),
            RiskLevel.HIGH: (249, 115, 22),
            RiskLevel.CRITICAL: (220, 38, 38),
        }
        r, g, b = color_map.get(report.risk_score.level, (100, 100, 100))
        pdf.set_fill_color(r, g, b)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("Helvetica", "B", 14)
        pdf.cell(60, 12, f"Risk Score: {score}/100", fill=True, align="C")
        pdf.set_text_color(0, 0, 0)
        pdf.ln(16)

        # Executive Summary
        _section_title("Executive Summary")
        _body(report.executive_summary)

        # Risk explanation
        _section_title("Risk Assessment")
        _body(report.risk_score.explanation)
        for f in report.risk_score.contributing_factors:
            _bullet(f)

        # Legal
        if report.legal_analysis:
            _section_title("Legal Analysis")
            _body(report.legal_analysis.summary)
            for clause in report.legal_analysis.key_clauses[:4]:
                _bullet(f"[{clause.risk_level.value.upper()}] {clause.title}: {clause.description}")

        # Finance
        if report.finance_analysis:
            _section_title("Financial Analysis")
            _body(report.finance_analysis.summary)
            if report.finance_analysis.total_amount:
                _bullet(f"Total: {report.finance_analysis.total_amount:,.2f} {report.finance_analysis.currency}")
            for risk in report.finance_analysis.financial_risks[:3]:
                _bullet(f"Risk: {risk}")

        # Tasks
        if report.task_analysis:
            _section_title("Action Plan")
            for item in report.task_analysis.checklist[:8]:
                _bullet(item)

        # Email
        if report.email_draft:
            _section_title("Draft Email (Spanish)")
            _body(f"Subject: {report.email_draft.subject}")
            _body(report.email_draft.body)

        # Recommendation
        _section_title("Final Recommendation")
        _body(report.final_recommendation)

        return bytes(pdf.output())

    except Exception as exc:
        # Fallback: return markdown as UTF-8 bytes if fpdf2 fails
        from app.utils.export import export_to_markdown
        md = export_to_markdown(report)
        return md.encode("utf-8")
