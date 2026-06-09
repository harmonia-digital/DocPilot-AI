"""
LangGraph node functions.
Each node receives and returns the shared DocPilotState dict.
Nodes are pure functions: state in → state out.
"""

from __future__ import annotations

import time
from typing import Any

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from app.agents.email_agent import EmailAgent
from app.agents.finance_agent import FinanceAgent
from app.agents.legal_agent import LegalAgent
from app.agents.sales_agent import SalesAgent
from app.agents.supervisor import SupervisorAgent
from app.agents.task_agent import TaskAgent
from app.config import get_settings
from app.logger import get_logger
from app.models.schemas import (
    DocPilotState,
    ExecutiveReport,
    RiskLevel,
    RiskScore,
)
from app.prompts.templates import EXECUTIVE_PROMPT, RISK_PROMPT
from app.rag.pipeline import RAGPipeline

logger = get_logger(__name__)
settings = get_settings()

# ── Shared singletons (instantiated once per process) ─────────────────────────
_supervisor = SupervisorAgent()
_legal = LegalAgent()
_finance = FinanceAgent()
_sales = SalesAgent()
_task = TaskAgent()
_email = EmailAgent()
_rag = RAGPipeline()

_risk_llm = ChatOpenAI(
    model=settings.openai_model,
    temperature=0,
    openai_api_key=settings.openai_api_key,
)
_executive_llm = ChatOpenAI(
    model=settings.openai_model,
    temperature=0,
    openai_api_key=settings.openai_api_key,
)


# ─────────────────────────────────────────────────────────────────────────────
#  Node: ingest
# ─────────────────────────────────────────────────────────────────────────────

def node_ingest(state: dict[str, Any]) -> dict[str, Any]:
    """Ingest the PDF bytes and build the RAG index."""
    s = DocPilotState(**state)

    if not s.document_text:
        logger.warning("node_ingest.no_text")
        s.errors.append("No hay texto de documento disponible para procesar")
        return s.model_dump()

    # If raw text was passed directly (e.g. from Streamlit after extraction)
    # we still need to build the FAISS index from it.
    # We create a synthetic single-document ingest.
    from langchain_core.documents import Document
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    from langchain_community.vectorstores import FAISS
    from langchain_openai import OpenAIEmbeddings

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    docs = splitter.create_documents(
        [s.document_text],
        metadatas=[{"source": s.document_name}],
    )
    embeddings = OpenAIEmbeddings(
        model=settings.openai_embedding_model,
        openai_api_key=settings.openai_api_key,
    )
    _rag._vectorstore = FAISS.from_documents(docs, embeddings)
    _rag._raw_text = s.document_text

    logger.info("node_ingest.complete", chunks=len(docs))
    return s.model_dump()


# ─────────────────────────────────────────────────────────────────────────────
#  Node: supervisor
# ─────────────────────────────────────────────────────────────────────────────

def node_supervisor(state: dict[str, Any]) -> dict[str, Any]:
    """Run the Supervisor Agent to decide routing."""
    s = DocPilotState(**state)

    try:
        decision = _supervisor.decide(s.document_text)
        s.supervisor_decision = decision
    except Exception as exc:
        logger.error("node_supervisor.error", error=str(exc))
        s.errors.append(f"Error del supervisor: {exc}")

    return s.model_dump()


# ─────────────────────────────────────────────────────────────────────────────
#  Node: legal
# ─────────────────────────────────────────────────────────────────────────────

def node_legal(state: dict[str, Any]) -> dict[str, Any]:
    """Run the Legal Agent."""
    s = DocPilotState(**state)

    try:
        s.legal_analysis = _legal.analyse(_rag)
    except Exception as exc:
        logger.error("node_legal.error", error=str(exc))
        s.errors.append(f"Error del agente legal: {exc}")

    return s.model_dump()


# ─────────────────────────────────────────────────────────────────────────────
#  Node: finance
# ─────────────────────────────────────────────────────────────────────────────

def node_finance(state: dict[str, Any]) -> dict[str, Any]:
    """Run the Finance Agent."""
    s = DocPilotState(**state)

    try:
        s.finance_analysis = _finance.analyse(_rag)
    except Exception as exc:
        logger.error("node_finance.error", error=str(exc))
        s.errors.append(f"Error del agente financiero: {exc}")

    return s.model_dump()


# ─────────────────────────────────────────────────────────────────────────────
#  Node: sales
# ─────────────────────────────────────────────────────────────────────────────

def node_sales(state: dict[str, Any]) -> dict[str, Any]:
    """Run the Sales Agent."""
    s = DocPilotState(**state)

    try:
        s.sales_analysis = _sales.analyse(_rag)
    except Exception as exc:
        logger.error("node_sales.error", error=str(exc))
        s.errors.append(f"Error del agente comercial: {exc}")

    return s.model_dump()


# ─────────────────────────────────────────────────────────────────────────────
#  Node: task
# ─────────────────────────────────────────────────────────────────────────────

def node_task(state: dict[str, Any]) -> dict[str, Any]:
    """Run the Task Agent (always runs)."""
    s = DocPilotState(**state)

    try:
        s.task_analysis = _task.analyse(
            legal=s.legal_analysis,
            finance=s.finance_analysis,
            sales=s.sales_analysis,
        )
    except Exception as exc:
        logger.error("node_task.error", error=str(exc))
        s.errors.append(f"Error del agente de tareas: {exc}")

    return s.model_dump()


# ─────────────────────────────────────────────────────────────────────────────
#  Node: risk_score
# ─────────────────────────────────────────────────────────────────────────────

def node_risk_score(state: dict[str, Any]) -> dict[str, Any]:
    """Calculate composite risk score from all agent outputs."""
    s = DocPilotState(**state)

    try:
        chain = RISK_PROMPT | _risk_llm.with_structured_output(RiskScore)
        result: RiskScore = chain.invoke(
            {
                "legal_risk": s.legal_analysis.overall_risk if s.legal_analysis else "unknown",
                "finance_risk": s.finance_analysis.overall_risk if s.finance_analysis else "unknown",
                "sales_score": s.sales_analysis.proposal_quality_score if s.sales_analysis else 5,
                "legal_concerns": "; ".join(s.legal_analysis.ambiguities[:3]) if s.legal_analysis else "None",
                "financial_risks": "; ".join(s.finance_analysis.financial_risks[:3]) if s.finance_analysis else "None",
            }
        )
        s.risk_score = result
        logger.info("node_risk_score.complete", score=result.score, level=result.level)
    except Exception as exc:
        logger.error("node_risk_score.error", error=str(exc))
        s.errors.append(f"Error en la puntuación de riesgo: {exc}")
        s.risk_score = RiskScore(
            score=50,
            level=RiskLevel.MEDIUM,
            contributing_factors=["Análisis incompleto"],
            explanation="La puntuación de riesgo no pudo calcularse debido a un error.",
        )

    return s.model_dump()


# ─────────────────────────────────────────────────────────────────────────────
#  Node: email
# ─────────────────────────────────────────────────────────────────────────────

def node_email(state: dict[str, Any]) -> dict[str, Any]:
    """Draft the response email in Spanish."""
    s = DocPilotState(**state)

    try:
        doc_type = (
            s.supervisor_decision.document_type
            if s.supervisor_decision
            else "unknown"
        )
        s.email_draft = _email.draft(
            document_type=doc_type,
            risk_score=s.risk_score,
            legal=s.legal_analysis,
            finance=s.finance_analysis,
        )
    except Exception as exc:
        logger.error("node_email.error", error=str(exc))
        s.errors.append(f"Error del agente de email: {exc}")

    return s.model_dump()


# ─────────────────────────────────────────────────────────────────────────────
#  Node: executive_report
# ─────────────────────────────────────────────────────────────────────────────

def node_executive_report(state: dict[str, Any]) -> dict[str, Any]:
    """Assemble the final ExecutiveReport."""
    s = DocPilotState(**state)

    try:
        executive_chain = EXECUTIVE_PROMPT | _executive_llm

        response = executive_chain.invoke(
            {
                "document_name": s.document_name,
                "document_type": s.supervisor_decision.document_type if s.supervisor_decision else "unknown",
                "risk_score": s.risk_score.score if s.risk_score else 0,
                "legal_summary": s.legal_analysis.summary if s.legal_analysis else "N/A",
                "finance_summary": s.finance_analysis.summary if s.finance_analysis else "N/A",
                "sales_summary": s.sales_analysis.summary if s.sales_analysis else "N/A",
            }
        )

        executive_text = response.content if hasattr(response, "content") else str(response)

        # Build key data dict
        key_data: dict = {}
        if s.finance_analysis:
            key_data["total_amount"] = f"{s.finance_analysis.total_amount} {s.finance_analysis.currency}"
            key_data["payment_conditions"] = s.finance_analysis.payment_conditions[:2]
        if s.legal_analysis:
            key_data["overall_legal_risk"] = s.legal_analysis.overall_risk
        if s.sales_analysis:
            key_data["proposal_quality"] = f"{s.sales_analysis.proposal_quality_score}/10"

        s.executive_report = ExecutiveReport(
            document_name=s.document_name,
            document_type=s.supervisor_decision.document_type if s.supervisor_decision else "unknown",
            executive_summary=executive_text,
            key_data=key_data,
            legal_analysis=s.legal_analysis,
            finance_analysis=s.finance_analysis,
            sales_analysis=s.sales_analysis,
            task_analysis=s.task_analysis,
            email_draft=s.email_draft,
            risk_score=s.risk_score or RiskScore(
                score=0,
                level=RiskLevel.LOW,
                contributing_factors=[],
                explanation="",
            ),
            final_recommendation=executive_text,
            token_usage=s.token_usage,
        )

        logger.info(
            "node_executive_report.complete",
            document=s.document_name,
            risk=s.risk_score.score if s.risk_score else "N/A",
        )

    except Exception as exc:
        logger.error("node_executive_report.error", error=str(exc))
        s.errors.append(f"Error en el informe ejecutivo: {exc}")

    return s.model_dump()
