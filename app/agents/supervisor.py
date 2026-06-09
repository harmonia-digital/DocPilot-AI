"""
Supervisor Agent – analyses document excerpt and decides which agents to run.
Uses LangGraph conditional edges for real graph-based routing.
"""

from __future__ import annotations

from app.agents.base import BaseAgent
from app.logger import get_logger
from app.models.schemas import SupervisorDecision
from app.prompts.templates import SUPERVISOR_PROMPT

logger = get_logger(__name__)

_SUPERVISOR_MAX_CHARS = 3000  # Keep supervisor context lean


class SupervisorAgent(BaseAgent):
    """
    Routes incoming documents to the appropriate specialised agents.

    The decision is based on the first ~3000 characters of the document
    to keep costs low while still capturing document type signals.
    """

    def __init__(self) -> None:
        super().__init__(name="supervisor")
        self._chain = self._get_structured_chain(SUPERVISOR_PROMPT, SupervisorDecision)

    def decide(self, document_text: str) -> SupervisorDecision:
        """
        Analyse the document excerpt and return a routing decision.

        Args:
            document_text: Full extracted document text.

        Returns:
            SupervisorDecision with agents_to_run and document_type.
        """
        excerpt = document_text[:_SUPERVISOR_MAX_CHARS]
        decision: SupervisorDecision = self._invoke_with_retry(
            self._chain,
            {"document_excerpt": excerpt, "max_chars": _SUPERVISOR_MAX_CHARS},
        )

        logger.info(
            "supervisor.decision",
            doc_type=decision.document_type,
            agents=decision.agents_to_run,
            confidence=decision.confidence,
        )
        return decision
