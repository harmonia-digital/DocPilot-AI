"""
Sales Agent – evaluates proposal quality, gaps and negotiation opportunities.
"""

from __future__ import annotations

from app.agents.base import BaseAgent
from app.logger import get_logger
from app.models.schemas import SalesAnalysis
from app.prompts.templates import SALES_PROMPT
from app.rag.pipeline import RAGPipeline

logger = get_logger(__name__)

_SALES_QUERIES = [
    "proposal value proposition offering",
    "scope of work deliverables services",
    "pricing commercial terms discount",
    "customer benefits solution",
    "timeline delivery milestones",
    "competitors differentiation unique selling point",
]


class SalesAgent(BaseAgent):
    """
    Evaluates commercial proposals for quality, gaps and negotiation leverage.
    """

    def __init__(self) -> None:
        super().__init__(name="sales")
        self._chain = self._get_structured_chain(SALES_PROMPT, SalesAnalysis)

    def analyse(self, rag: RAGPipeline) -> SalesAnalysis:
        """
        Run commercial analysis on the ingested document.

        Args:
            rag: An already-ingested RAGPipeline instance.

        Returns:
            SalesAnalysis structured output.
        """
        chunks = rag.retrieve_multi_query(_SALES_QUERIES)
        context = self._format_context(chunks)

        result: SalesAnalysis = self._invoke_with_retry(
            self._chain, {"context": context}
        )

        logger.info(
            "sales_agent.complete",
            quality_score=result.proposal_quality_score,
            opportunities=len(result.negotiation_opportunities),
            overall_risk=result.overall_risk,
        )
        return result
