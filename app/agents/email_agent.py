"""
Email Agent – drafts a professional response email in Spanish.
"""

from __future__ import annotations

from typing import Optional

from app.agents.base import BaseAgent
from app.logger import get_logger
from app.models.schemas import (
    DocumentType,
    EmailDraft,
    FinanceAnalysis,
    LegalAnalysis,
    RiskScore,
)
from app.prompts.templates import EMAIL_PROMPT

logger = get_logger(__name__)


class EmailAgent(BaseAgent):
    """
    Produces a ready-to-send professional email in Spanish.

    The email acknowledges the document, surfaces the top concerns,
    and proposes next steps — without unconditionally accepting terms.
    """

    def __init__(self) -> None:
        super().__init__(name="email")
        self._chain = self._get_structured_chain(EMAIL_PROMPT, EmailDraft)

    def draft(
        self,
        document_type: DocumentType,
        risk_score: Optional[RiskScore] = None,
        legal: Optional[LegalAnalysis] = None,
        finance: Optional[FinanceAnalysis] = None,
    ) -> EmailDraft:
        """
        Draft a response email based on the document analysis.

        Args:
            document_type: Detected document type from the Supervisor.
            risk_score: Composite risk assessment.
            legal: Legal agent output (optional).
            finance: Finance agent output (optional).

        Returns:
            EmailDraft with subject and body in Spanish.
        """
        key_risks = self._extract_key_risks(risk_score, legal)
        financial_summary = self._extract_financial_summary(finance)
        legal_concerns = self._extract_legal_concerns(legal)

        result: EmailDraft = self._invoke_with_retry(
            self._chain,
            {
                "document_type": document_type.value,
                "key_risks": key_risks,
                "financial_summary": financial_summary,
                "legal_concerns": legal_concerns,
            },
        )

        logger.info("email_agent.complete", subject=result.subject)
        return result

    @staticmethod
    def _extract_key_risks(
        risk_score: Optional[RiskScore],
        legal: Optional[LegalAnalysis],
    ) -> str:
        risks: list[str] = []
        if risk_score:
            risks.extend(risk_score.contributing_factors[:3])
        elif legal:
            risks.extend(legal.ambiguities[:2])
        return "; ".join(risks) if risks else "General review required"

    @staticmethod
    def _extract_financial_summary(finance: Optional[FinanceAnalysis]) -> str:
        if not finance:
            return "Financial terms not yet reviewed"
        amount = f"{finance.total_amount} {finance.currency}" if finance.total_amount else "Amount not specified"
        return f"{amount} — {finance.summary[:200]}"

    @staticmethod
    def _extract_legal_concerns(legal: Optional[LegalAnalysis]) -> str:
        if not legal:
            return "Legal terms not yet reviewed"
        concerns = legal.ambiguities[:2] + [c.description for c in legal.key_clauses[:1]]
        return "; ".join(concerns) if concerns else legal.summary[:200]
