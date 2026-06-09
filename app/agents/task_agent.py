"""
Task Agent – synthesises all prior analyses into a prioritised action plan.
"""

from __future__ import annotations

from typing import Optional

from app.agents.base import BaseAgent
from app.logger import get_logger
from app.models.schemas import (
    FinanceAnalysis,
    LegalAnalysis,
    SalesAnalysis,
    TaskAnalysis,
)
from app.prompts.templates import TASK_PROMPT

logger = get_logger(__name__)


class TaskAgent(BaseAgent):
    """
    Synthesises legal, finance and sales outputs into actionable tasks.

    Unlike other agents, the Task Agent does NOT retrieve from RAG directly —
    it operates on the structured outputs of prior agents to avoid redundant
    LLM context and minimise token usage.
    """

    def __init__(self) -> None:
        super().__init__(name="task")
        self._chain = self._get_structured_chain(TASK_PROMPT, TaskAnalysis)

    def analyse(
        self,
        legal: Optional[LegalAnalysis] = None,
        finance: Optional[FinanceAnalysis] = None,
        sales: Optional[SalesAnalysis] = None,
    ) -> TaskAnalysis:
        """
        Generate a task plan from prior agent outputs.

        Args:
            legal: Output of the Legal Agent (optional).
            finance: Output of the Finance Agent (optional).
            sales: Output of the Sales Agent (optional).

        Returns:
            TaskAnalysis with action items, checklist and next steps.
        """
        context = self._build_context(legal, finance, sales)
        result: TaskAnalysis = self._invoke_with_retry(
            self._chain, {"context": context}
        )

        logger.info(
            "task_agent.complete",
            action_items=len(result.action_items),
            checklist=len(result.checklist),
        )
        return result

    @staticmethod
    def _build_context(
        legal: Optional[LegalAnalysis],
        finance: Optional[FinanceAnalysis],
        sales: Optional[SalesAnalysis],
    ) -> str:
        """Compose a compact summary context from agent outputs."""
        sections: list[str] = []

        if legal:
            risks = [c.description for c in legal.key_clauses[:3]]
            sections.append(
                f"LEGAL:\n"
                f"- Overall risk: {legal.overall_risk}\n"
                f"- Key risks: {'; '.join(risks) if risks else 'None'}\n"
                f"- Ambiguities: {'; '.join(legal.ambiguities[:3]) if legal.ambiguities else 'None'}\n"
                f"- Summary: {legal.summary}"
            )

        if finance:
            sections.append(
                f"FINANCE:\n"
                f"- Total: {finance.total_amount} {finance.currency}\n"
                f"- Overall risk: {finance.overall_risk}\n"
                f"- Financial risks: {'; '.join(finance.financial_risks[:3]) if finance.financial_risks else 'None'}\n"
                f"- Summary: {finance.summary}"
            )

        if sales:
            ops = [o.area for o in sales.negotiation_opportunities[:3]]
            sections.append(
                f"SALES:\n"
                f"- Quality score: {sales.proposal_quality_score}/10\n"
                f"- Missing info: {'; '.join(sales.missing_information[:3]) if sales.missing_information else 'None'}\n"
                f"- Opportunities: {'; '.join(ops) if ops else 'None'}\n"
                f"- Summary: {sales.summary}"
            )

        return "\n\n".join(sections) if sections else "No prior analysis available."
