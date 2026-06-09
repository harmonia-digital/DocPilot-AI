"""
Legal Agent – extracts contractual obligations, risks, penalties and clauses.
"""

from __future__ import annotations

from app.agents.base import BaseAgent
from app.logger import get_logger
from app.models.schemas import LegalAnalysis
from app.prompts.templates import LEGAL_PROMPT
from app.rag.pipeline import RAGPipeline

logger = get_logger(__name__)

_LEGAL_QUERIES = [
    "contractual obligations responsibilities duties",
    "penalties liquidated damages termination",
    "liability indemnification limitation",
    "renewal automatic extension notice period",
    "governing law jurisdiction dispute resolution",
    "confidentiality intellectual property warranty",
]


class LegalAgent(BaseAgent):
    """
    Performs deep legal analysis of contract documents.

    Retrieves targeted chunks using domain-specific queries to maximise
    relevance while minimising token consumption.
    """

    def __init__(self) -> None:
        super().__init__(name="legal")
        self._chain = self._get_structured_chain(LEGAL_PROMPT, LegalAnalysis)

    def analyse(self, rag: RAGPipeline) -> LegalAnalysis:
        """
        Run legal analysis on the ingested document.

        Args:
            rag: An already-ingested RAGPipeline instance.

        Returns:
            LegalAnalysis structured output.
        """
        chunks = rag.retrieve_multi_query(_LEGAL_QUERIES)
        context = self._format_context(chunks)

        result: LegalAnalysis = self._invoke_with_retry(
            self._chain, {"context": context}
        )

        logger.info(
            "legal_agent.complete",
            obligations=len(result.obligations),
            risks=len(result.key_clauses),
            overall_risk=result.overall_risk,
        )
        return result
