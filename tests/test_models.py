"""
Unit tests for Pydantic schema models.
Validates that all schemas can be instantiated, serialised and deserialised.
"""

import pytest
from pydantic import ValidationError

from app.models.schemas import (
    ActionItem,
    DocPilotState,
    DocumentType,
    EmailDraft,
    ExecutiveReport,
    FinanceAnalysis,
    FinancialItem,
    LegalAnalysis,
    LegalClause,
    NegotiationOpportunity,
    Priority,
    RiskLevel,
    RiskScore,
    SalesAnalysis,
    SupervisorDecision,
    TaskAnalysis,
)


class TestSupervisorDecision:
    def test_valid_creation(self):
        d = SupervisorDecision(
            document_type=DocumentType.CONTRACT,
            agents_to_run=["legal", "task"],
            reasoning="Contract detected",
            confidence=0.95,
        )
        assert d.document_type == DocumentType.CONTRACT
        assert "legal" in d.agents_to_run

    def test_confidence_bounds(self):
        with pytest.raises(ValidationError):
            SupervisorDecision(
                document_type=DocumentType.UNKNOWN,
                agents_to_run=["task"],
                reasoning="test",
                confidence=1.5,  # Invalid: > 1.0
            )

    def test_serialisation_roundtrip(self):
        d = SupervisorDecision(
            document_type=DocumentType.INVOICE,
            agents_to_run=["finance", "task"],
            reasoning="Invoice detected",
            confidence=0.87,
        )
        d2 = SupervisorDecision.model_validate(d.model_dump())
        assert d == d2


class TestLegalAnalysis:
    def test_minimal_creation(self):
        la = LegalAnalysis(overall_risk=RiskLevel.MEDIUM, summary="Test summary")
        assert la.obligations == []
        assert la.key_clauses == []

    def test_with_clauses(self):
        clause = LegalClause(
            title="Penalty Clause",
            description="10% penalty for late delivery",
            risk_level=RiskLevel.HIGH,
            recommendation="Negotiate a lower penalty rate",
        )
        la = LegalAnalysis(
            overall_risk=RiskLevel.HIGH,
            summary="High-risk contract",
            key_clauses=[clause],
            penalties=["10% for late delivery"],
        )
        assert len(la.key_clauses) == 1
        assert la.key_clauses[0].risk_level == RiskLevel.HIGH


class TestFinanceAnalysis:
    def test_financial_amounts(self):
        fa = FinanceAnalysis(
            total_amount=50000.0,
            currency="EUR",
            vat_rate=21.0,
            vat_amount=10500.0,
            overall_risk=RiskLevel.LOW,
            summary="Standard invoice",
        )
        assert fa.total_amount == 50000.0
        assert fa.vat_rate == 21.0

    def test_line_items(self):
        item = FinancialItem(description="Consulting services", amount=5000.0, currency="EUR")
        fa = FinanceAnalysis(
            overall_risk=RiskLevel.LOW,
            summary="OK",
            line_items=[item],
        )
        assert len(fa.line_items) == 1


class TestRiskScore:
    def test_valid_score(self):
        rs = RiskScore(
            score=75,
            level=RiskLevel.HIGH,
            contributing_factors=["Ambiguous penalty clause", "No limitation of liability"],
            explanation="High risk due to uncapped liability",
        )
        assert 0 <= rs.score <= 100

    def test_score_out_of_bounds(self):
        with pytest.raises(ValidationError):
            RiskScore(
                score=101,
                level=RiskLevel.CRITICAL,
                contributing_factors=[],
                explanation="test",
            )


class TestDocPilotState:
    def test_default_state(self):
        state = DocPilotState()
        assert state.document_text == ""
        assert state.errors == []
        assert state.token_usage == {}

    def test_state_with_data(self):
        state = DocPilotState(
            document_name="test.pdf",
            document_text="This is a test contract.",
            query="payment terms",
        )
        assert state.document_name == "test.pdf"
        assert state.supervisor_decision is None

    def test_dict_roundtrip(self):
        state = DocPilotState(document_name="invoice.pdf", document_text="Invoice text")
        d = state.model_dump()
        state2 = DocPilotState(**d)
        assert state2.document_name == state.document_name


class TestEmailDraft:
    def test_spanish_email(self):
        email = EmailDraft(
            subject="Respuesta a propuesta comercial",
            body="Estimado equipo,\n\nHemos recibido su propuesta...",
        )
        assert email.tone == "professional"
        assert email.subject != ""


class TestExecutiveReport:
    def test_minimal_report(self):
        risk = RiskScore(
            score=42,
            level=RiskLevel.MEDIUM,
            contributing_factors=["Missing SLA"],
            explanation="Medium risk contract",
        )
        report = ExecutiveReport(
            document_name="contract.pdf",
            document_type=DocumentType.CONTRACT,
            executive_summary="This contract presents medium risk.",
            risk_score=risk,
            final_recommendation="Request SLA clarification before signing.",
        )
        assert report.risk_score.score == 42
        assert report.legal_analysis is None
