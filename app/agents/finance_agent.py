"""
Finance Agent – extracts prices, VAT, payment conditions and financial risks.
"""

from __future__ import annotations

from app.agents.base import BaseAgent
from app.logger import get_logger
from app.models.schemas import FinanceAnalysis
from app.prompts.templates import FINANCE_PROMPT
from app.rag.pipeline import RAGPipeline

logger = get_logger(__name__)

_FINANCE_QUERIES = [
    "total price amount cost invoice",
    "VAT tax IVA percentage",
    "payment terms conditions net days",
    "payment deadline due date schedule",
    "penalty interest late payment",
    "budget line items breakdown pricing",
]


class FinanceAgent(BaseAgent):
    """
    Performs financial analysis extracting all monetary and payment data.

    Uses RAG to retrieve only financial-relevant chunks, keeping the
    LLM context focused and costs low.
    """

    def __init__(self) -> None:
        super().__init__(name="finance")
        self._chain = self._get_structured_chain(FINANCE_PROMPT, FinanceAnalysis)

    def analyse(self, rag: RAGPipeline) -> FinanceAnalysis:
        """
        Run financial analysis on the ingested document.

        Args:
            rag: An already-ingested RAGPipeline instance.

        Returns:
            FinanceAnalysis structured output.
        """
        chunks = rag.retrieve_multi_query(_FINANCE_QUERIES)
        context = self._format_context(chunks)

        result: FinanceAnalysis = self._invoke_with_retry(
            self._chain, {"context": context}
        )

        logger.info(
            "finance_agent.complete",
            total=result.total_amount,
            currency=result.currency,
            overall_risk=result.overall_risk,
        )
        return result
