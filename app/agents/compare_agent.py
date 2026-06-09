"""
Compare Agent — diffs two ExecutiveReports and highlights key changes
in risk, clauses, financial terms and action items.
"""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from app.config import get_settings
from app.logger import get_logger
from app.models.schemas import ExecutiveReport

logger = get_logger(__name__)
settings = get_settings()

_COMPARE_SYSTEM = """Eres un analista experto en revisión de contratos y documentos empresariales.
Se te proporcionan dos análisis de documentos (versión A y versión B).
Tu tarea es identificar y explicar las diferencias más relevantes entre ambas versiones.

Estructura tu respuesta en estas secciones:
1. **Cambios en el riesgo** — variación en puntuación y nivel
2. **Cambios legales** — cláusulas añadidas, eliminadas o modificadas
3. **Cambios financieros** — variaciones en importes, condiciones de pago, IVA
4. **Cambios en tareas** — nuevas obligaciones o tareas eliminadas
5. **Valoración global** — ¿la versión B es mejor o peor que la A? ¿Por qué?

Sé específico y cita datos concretos. Responde en español."""

_COMPARE_HUMAN = """VERSIÓN A — {name_a}
Tipo: {type_a} | Riesgo: {risk_a}/100 ({level_a})
Resumen legal: {legal_a}
Resumen financiero: {finance_a}
Resumen comercial: {sales_a}
Resumen ejecutivo: {exec_a}

---

VERSIÓN B — {name_b}
Tipo: {type_b} | Riesgo: {risk_b}/100 ({level_b})
Resumen legal: {legal_b}
Resumen financiero: {finance_b}
Resumen comercial: {sales_b}
Resumen ejecutivo: {exec_b}

Identifica y explica todas las diferencias relevantes."""

_COMPARE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", _COMPARE_SYSTEM),
    ("human", _COMPARE_HUMAN),
])


class CompareAgent:
    def __init__(self) -> None:
        self._llm = ChatOpenAI(
            model=settings.openai_model,
            temperature=0,
            openai_api_key=settings.openai_api_key,
        )

    def compare(self, report_a: ExecutiveReport, report_b: ExecutiveReport) -> str:
        """Compare two ExecutiveReports and return a markdown diff analysis."""
        try:
            chain = _COMPARE_PROMPT | self._llm
            response = chain.invoke({
                "name_a":    report_a.document_name,
                "type_a":    report_a.document_type.value,
                "risk_a":    report_a.risk_score.score,
                "level_a":   report_a.risk_score.level.value.upper(),
                "legal_a":   report_a.legal_analysis.summary if report_a.legal_analysis else "N/A",
                "finance_a": report_a.finance_analysis.summary if report_a.finance_analysis else "N/A",
                "sales_a":   report_a.sales_analysis.summary if report_a.sales_analysis else "N/A",
                "exec_a":    report_a.executive_summary,
                "name_b":    report_b.document_name,
                "type_b":    report_b.document_type.value,
                "risk_b":    report_b.risk_score.score,
                "level_b":   report_b.risk_score.level.value.upper(),
                "legal_b":   report_b.legal_analysis.summary if report_b.legal_analysis else "N/A",
                "finance_b": report_b.finance_analysis.summary if report_b.finance_analysis else "N/A",
                "sales_b":   report_b.sales_analysis.summary if report_b.sales_analysis else "N/A",
                "exec_b":    report_b.executive_summary,
            })
            return response.content if hasattr(response, "content") else str(response)
        except Exception as exc:
            logger.error("compare_agent.error", error=str(exc))
            return f"Error al comparar los documentos: {exc}"
