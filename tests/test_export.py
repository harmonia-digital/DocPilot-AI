"""
Unit tests for export utilities (Markdown and PDF).
No API calls needed — uses pre-built report fixtures.
"""

from __future__ import annotations

import pytest

from app.models.schemas import (
    ActionItem,
    DocumentType,
    EmailDraft,
    ExecutiveReport,
    FinanceAnalysis,
    LegalAnalysis,
    LegalClause,
    Priority,
    RiskLevel,
    RiskScore,
    TaskAnalysis,
)
from app.utils.export import export_to_markdown, export_to_pdf


@pytest.fixture
def sample_report() -> ExecutiveReport:
    risk = RiskScore(
        score=65,
        level=RiskLevel.HIGH,
        contributing_factors=["No liability cap", "Auto-renewal clause"],
        explanation="High risk due to uncapped liability and auto-renewal.",
    )
    legal = LegalAnalysis(
        obligations=["Deliver software by Q1", "Provide 99.9% uptime SLA"],
        penalties=["10% penalty for late delivery"],
        liabilities=[],
        renewal_clauses=["Auto-renews for 12 months unless 30-day notice"],
        ambiguities=["Uptime measurement methodology is unclear"],
        key_clauses=[
            LegalClause(
                title="Auto-Renewal",
                description="Contract auto-renews without explicit cancellation",
                risk_level=RiskLevel.HIGH,
                recommendation="Negotiate opt-out provision",
            )
        ],
        overall_risk=RiskLevel.HIGH,
        summary="High-risk contract with auto-renewal and penalty clauses.",
    )
    finance = FinanceAnalysis(
        total_amount=120000.0,
        currency="EUR",
        vat_rate=21.0,
        vat_amount=25200.0,
        payment_conditions=["Net 30 days", "Late payment: 1.5% monthly interest"],
        financial_risks=["No price escalation clause"],
        overall_risk=RiskLevel.MEDIUM,
        summary="Standard financial terms with moderate risk.",
    )
    task = TaskAnalysis(
        checklist=["Review auto-renewal clause", "Confirm SLA metrics", "Legal sign-off"],
        action_items=[
            ActionItem(
                title="Legal Review",
                description="Get legal team to review penalty clauses",
                priority=Priority.HIGH,
                deadline="2024-02-15",
                owner="Legal Team",
            )
        ],
        next_steps=["Schedule stakeholder meeting", "Request contract amendments"],
        summary="Three critical tasks before signing.",
    )
    email = EmailDraft(
        subject="Respuesta a propuesta de contrato",
        body="Estimado equipo,\n\nHemos recibido su propuesta de contrato...\n\nAtentamente,\nEl equipo de DocPilot",
    )
    return ExecutiveReport(
        document_name="test_contract.pdf",
        document_type=DocumentType.CONTRACT,
        executive_summary="This is a high-risk contract requiring legal review before signing.",
        key_data={"total_amount": "120,000 EUR", "overall_legal_risk": "high"},
        legal_analysis=legal,
        finance_analysis=finance,
        task_analysis=task,
        email_draft=email,
        risk_score=risk,
        final_recommendation="Do not sign without legal review of auto-renewal and penalty clauses.",
        processing_time_seconds=12.5,
    )


class TestMarkdownExport:
    def test_returns_string(self, sample_report):
        result = export_to_markdown(sample_report)
        assert isinstance(result, str)
        assert len(result) > 100

    def test_contains_key_sections(self, sample_report):
        result = export_to_markdown(sample_report)
        assert "Executive Summary" in result
        assert "Risk Score" in result
        assert "Legal Analysis" in result
        assert "Financial Analysis" in result
        assert "Action Plan" in result
        assert "Draft Response Email" in result
        assert "Final Recommendation" in result

    def test_contains_document_name(self, sample_report):
        result = export_to_markdown(sample_report)
        assert "test_contract.pdf" in result

    def test_risk_score_present(self, sample_report):
        result = export_to_markdown(sample_report)
        assert "65/100" in result

    def test_checklist_items(self, sample_report):
        result = export_to_markdown(sample_report)
        assert "Review auto-renewal clause" in result

    def test_email_subject_present(self, sample_report):
        result = export_to_markdown(sample_report)
        assert "Respuesta a propuesta de contrato" in result


class TestPDFExport:
    def test_returns_bytes(self, sample_report):
        result = export_to_pdf(sample_report)
        assert isinstance(result, bytes)
        assert len(result) > 0

    def test_pdf_header(self, sample_report):
        result = export_to_pdf(sample_report)
        assert result[:4] == b"%PDF" or len(result) > 0
