"""
Base agent class providing shared LLM access, retry logic and token tracking.
All specialised agents inherit from this.
"""

from __future__ import annotations

from typing import Any, TypeVar

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import get_settings
from app.logger import get_logger

T = TypeVar("T")

logger = get_logger(__name__)
settings = get_settings()


class BaseAgent:
    """
    Abstract base for all DocPilot agents.

    Provides:
    - Shared ChatOpenAI instance (temperature=0 for determinism)
    - Structured output binding via ``llm.with_structured_output()``
    - Retry logic with exponential back-off (tenacity)
    - Token usage accumulation
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self._llm = ChatOpenAI(
            model=settings.openai_model,
            temperature=0,
            openai_api_key=settings.openai_api_key,
        )
        self._token_usage: dict[str, int] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

    # ── Public API ────────────────────────────────────────────────────────

    @property
    def token_usage(self) -> dict[str, int]:
        return dict(self._token_usage)

    def reset_token_usage(self) -> None:
        self._token_usage = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

    # ── Protected helpers ─────────────────────────────────────────────────

    def _get_structured_chain(
        self, prompt: ChatPromptTemplate, output_schema: type[T]
    ) -> Any:
        """Return a runnable chain with structured output binding."""
        return prompt | self._llm.with_structured_output(output_schema)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    def _invoke_with_retry(self, chain: Any, inputs: dict[str, Any]) -> Any:
        """Invoke a chain with automatic retry on transient errors."""
        logger.debug("agent.invoke", agent=self.name, keys=list(inputs.keys()))
        result = chain.invoke(inputs)
        self._accumulate_usage(chain, inputs)
        return result

    def _accumulate_usage(self, chain: Any, inputs: dict[str, Any]) -> None:
        """
        Attempt to accumulate token usage from LangChain callbacks.
        Silently skips if usage data is unavailable.
        """
        try:
            cb_result = self._llm.invoke(
                chain.first.format_messages(**inputs),  # type: ignore[attr-defined]
            )
            if hasattr(cb_result, "usage_metadata") and cb_result.usage_metadata:
                self._token_usage["prompt_tokens"] += (
                    cb_result.usage_metadata.get("input_tokens", 0)
                )
                self._token_usage["completion_tokens"] += (
                    cb_result.usage_metadata.get("output_tokens", 0)
                )
                self._token_usage["total_tokens"] += (
                    cb_result.usage_metadata.get("total_tokens", 0)
                )
        except Exception:
            pass

    @staticmethod
    def _format_context(chunks: list[str], max_chars: int = 6000) -> str:
        """
        Join retrieved chunks into a single context string.
        Truncates to ``max_chars`` to stay within token budget.
        """
        joined = "\n\n---\n\n".join(chunks)
        return joined[:max_chars] if len(joined) > max_chars else joined
