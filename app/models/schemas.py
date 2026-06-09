"""
Pydantic schemas for all agent outputs and the LangGraph state.
Using strict typing and structured output throughout the pipeline.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


# ─────────────────────────────────────────────────────────────────────────────
#  Enums
# ─────────────────────────────────────────────────────────────────────────────


class DocumentType(str, Enum):
    CONTRACT = "contract"
    INVOICE = "invoice"
    PROPOSAL = "proposal"
    BUDGET = "budget"
    REPORT = "report"
    UNKNOWN = "unknown"


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class Priority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    URGENT = "urgent"


# ─────────────────────────────────────────────────────────────────────────────
#  Supervisor
# ─────────────────────────────────────────────────────────────────────────────


class SupervisorDecision(BaseModel):
    """Routing decision produced by the Supervisor Agent."""

    document_type: DocumentType = Field(
        ..., description="Detected document type"
    )
    agents_to_run: list[str] = Field(
        ...,
        description="Ordered list of agent names to execute: legal, finance, sales, task",
    )
    reasoning: str = Field(
        ..., description="Short explanation of why those agents were selected"
    )
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Routing confidence between 0 and 1"
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Legal Agent
# ─────────────────────────────────────────────────────────────────────────────


class LegalClause(BaseModel):
    title: str
    description: str
    risk_level: RiskLevel
    recommendation: str


class LegalAnalysis(BaseModel):
    """Structured output for the Legal Agent."""

    obligations: list[str] = Field(default_factory=list)
    penalties: list[str] = Field(default_factory=list)
    liabilities: list[str] = Field(default_factory=list)
    renewal_clauses: list[str] = Field(default_factory=list)
    ambiguities: list[str] = Field(default_factory=list)
    key_clauses: list[LegalClause] = Field(default_factory=list)
    overall_risk: RiskLevel
    summary: str


# ─────────────────────────────────────────────────────────────────────────────
#  Finance Agent
# ─────────────────────────────────────────────────────────────────────────────


class FinancialItem(BaseModel):
    description: str
    amount: Optional[float] = None
    currency: str = "EUR"
    notes: str = ""


class FinanceAnalysis(BaseModel):
    """Structured output for the Finance Agent."""

    total_amount: Optional[float] = None
    currency: str = "EUR"
    vat_rate: Optional[float] = None
    vat_amount: Optional[float] = None
    payment_conditions: list[str] = Field(default_factory=list)
    payment_deadlines: list[str] = Field(default_factory=list)
    line_items: list[FinancialItem] = Field(default_factory=list)
    financial_risks: list[str] = Field(default_factory=list)
    overall_risk: RiskLevel
    summary: str


# ─────────────────────────────────────────────────────────────────────────────
#  Sales Agent
# ─────────────────────────────────────────────────────────────────────────────


class NegotiationOpportunity(BaseModel):
    area: str
    description: str
    potential_impact: str


class SalesAnalysis(BaseModel):
    """Structured output for the Sales Agent."""

    proposal_quality_score: int = Field(..., ge=0, le=10)
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    negotiation_opportunities: list[NegotiationOpportunity] = Field(
        default_factory=list
    )
    customer_facing_summary: str
    overall_risk: RiskLevel
    summary: str


# ─────────────────────────────────────────────────────────────────────────────
#  Task Agent
# ─────────────────────────────────────────────────────────────────────────────


class ActionItem(BaseModel):
    title: str
    description: str
    priority: Priority
    deadline: Optional[str] = None
    owner: str = "TBD"


class TaskAnalysis(BaseModel):
    """Structured output for the Task Agent."""

    action_items: list[ActionItem] = Field(default_factory=list)
    checklist: list[str] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)
    summary: str


# ─────────────────────────────────────────────────────────────────────────────
#  Email Agent
# ─────────────────────────────────────────────────────────────────────────────


class EmailDraft(BaseModel):
    """Professional email draft in Spanish produced by the Email Agent."""

    subject: str
    recipient: str = "Estimado/a equipo"
    body: str
    tone: str = "professional"


# ─────────────────────────────────────────────────────────────────────────────
#  Risk Score
# ─────────────────────────────────────────────────────────────────────────────


class RiskScore(BaseModel):
    """Composite risk assessment across all agents."""

    score: int = Field(..., ge=0, le=100, description="Risk score 0–100")
    level: RiskLevel
    contributing_factors: list[str]
    explanation: str


# ─────────────────────────────────────────────────────────────────────────────
#  Executive Report
# ─────────────────────────────────────────────────────────────────────────────


class ExecutiveReport(BaseModel):
    """Full executive report combining all agent outputs."""

    document_name: str
    document_type: DocumentType
    executive_summary: str
    key_data: dict[str, Any] = Field(default_factory=dict)
    legal_analysis: Optional[LegalAnalysis] = None
    finance_analysis: Optional[FinanceAnalysis] = None
    sales_analysis: Optional[SalesAnalysis] = None
    task_analysis: Optional[TaskAnalysis] = None
    email_draft: Optional[EmailDraft] = None
    risk_score: RiskScore
    final_recommendation: str
    token_usage: dict[str, int] = Field(default_factory=dict)
    cost_usd: float = 0.0
    processing_time_seconds: float = 0.0


# ─────────────────────────────────────────────────────────────────────────────
#  LangGraph State
# ─────────────────────────────────────────────────────────────────────────────


class DocPilotState(BaseModel):
    """Shared mutable state passed between all LangGraph nodes."""

    # Input
    document_name: str = ""
    document_text: str = ""
    retrieved_chunks: list[str] = Field(default_factory=list)
    query: str = ""

    # Supervisor
    supervisor_decision: Optional[SupervisorDecision] = None

    # Agent outputs
    legal_analysis: Optional[LegalAnalysis] = None
    finance_analysis: Optional[FinanceAnalysis] = None
    sales_analysis: Optional[SalesAnalysis] = None
    task_analysis: Optional[TaskAnalysis] = None
    email_draft: Optional[EmailDraft] = None

    # Risk & Report
    risk_score: Optional[RiskScore] = None
    executive_report: Optional[ExecutiveReport] = None

    # Telemetry
    token_usage: dict[str, int] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)

    class Config:
        arbitrary_types_allowed = True
